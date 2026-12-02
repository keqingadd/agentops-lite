"""AgentOps-lite 演示台：对话 + trace 时间线 + 评测对比。

    streamlit run app/streamlit_app.py

没配 LLM key 时自动退回规则规划器，保证 clone 下来也能点开。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentops.agent.loop import Agent  # noqa: E402
from agentops.agent.rule import RuleAgent  # noqa: E402
from agentops.config import load_settings  # noqa: E402
from agentops.tools.registry import build_registry  # noqa: E402

st.set_page_config(page_title="AgentOps-lite", page_icon="🛠", layout="wide")


@st.cache_resource
def get_env():
    settings = load_settings()
    registry = build_registry(settings)
    llm = None
    if settings.llm_ready:
        from agentops.llm import ChatLLM

        llm = ChatLLM(settings)
    return settings, registry, llm


settings, registry, llm = get_env()

st.title("AgentOps-lite · 多工具 Agent 运行时")
st.caption("手写 plan → act → observe 循环 · 结构化工具契约 · trace 回放 · 规则 vs LLM 评测")

with st.sidebar:
    st.subheader("运行配置")
    planner = st.radio(
        "规划器",
        ["llm", "rule"],
        index=0 if llm else 1,
        help="rule = 关键词规则基线，不消耗 token；llm = 真实模型规划",
        disabled=llm is None,
    )
    if llm is None:
        st.warning("未配置 LLM_API_KEY，只能跑规则规划器。")
    st.write("模型：", settings.llm_model if llm else "（未启用）")
    st.write("最大步数 / 工具调用：", settings.max_steps, "/", settings.max_tool_calls)
    st.divider()
    st.subheader("已注册工具")
    for spec in registry.describe():
        st.markdown(f"**{spec['name']}** — {spec['description'][:60]}")
        with st.expander("参数 schema"):
            st.json(spec["schema"])
    st.divider()
    st.caption("服务依赖：POLICY_URL / METRICS_URL / VISION_* 见 .env.example")

tab_chat, tab_eval, tab_trace = st.tabs(["对话", "评测对比", "Trace 回放"])

if "history" not in st.session_state:
    st.session_state.history = []

with tab_chat:
    question = st.chat_input("问点什么，比如：2020年最大负荷是多少？国家助学金标准呢？")
    if question:
        agent = Agent(settings, llm, registry, trace_dir=ROOT / "traces") if planner == "llm" else RuleAgent(settings, registry, trace_dir=ROOT / "traces")
        with st.spinner("规划中…"):
            result = agent.run(question)
        st.session_state.history.append(result)
        st.session_state.last = result

    for result in reversed(st.session_state.history[-6:]):
        with st.chat_message("assistant"):
            st.markdown(result.answer)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("步数", result.steps)
            c2.metric("工具调用", len(result.tool_calls))
            c3.metric("tokens", result.total_tokens)
            c4.metric("停止原因", result.stop_reason)
            with st.expander("工具调用明细"):
                st.dataframe(
                    [
                        {
                            "工具": c["name"],
                            "参数": json.dumps(c["args"], ensure_ascii=False)[:120],
                            "耗时ms": c["latency_ms"],
                            "状态": "ok" if c["ok"] else c.get("error"),
                        }
                        for c in result.tool_calls
                    ],
                    use_container_width=True,
                )

with tab_eval:
    st.subheader("同一套 40 条任务，两种规划器的结果")
    cols = st.columns(2)
    for col, name in zip(cols, ["llm", "rule"]):
        path = ROOT / "reports" / f"eval_{name}.json"
        with col:
            st.markdown(f"**{name}**")
            if not path.exists():
                st.info(f"还没有 {path.name}，先跑：python -m agentops.eval --planner {name}")
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            s = data["summary"]
            st.metric("任务成功率", f"{s['success_rate']*100:.1f}%", f"{s['success']}/{s['n']}")
            st.write(
                f"平均步数 {s['avg_steps']} · 平均 token {s['avg_tokens']:.0f} · "
                f"p50 {s['latency_p50_ms']:.0f}ms / p95 {s['latency_p95_ms']:.0f}ms"
            )
            st.dataframe(
                [{"类别": k, "n": v["n"], "成功": v["success"], "成功率": f"{v['success_rate']*100:.0f}%"} for k, v in s["by_category"].items()],
                use_container_width=True,
                hide_index=True,
            )
    md = ROOT / "reports" / "eval_llm.md"
    if md.exists():
        with st.expander("llm 失败用例"):
            st.markdown(md.read_text(encoding="utf-8").split("## 失败用例")[-1][:4000])

with tab_trace:
    traces = sorted((ROOT / "traces").glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:30]
    st.subheader(f"最近 {len(traces)} 条 trace")
    if not traces:
        st.info("还没有 trace，先在上面问一个问题。")
    else:
        pick = st.selectbox("选择 trace", traces, format_func=lambda p: p.name)
        data = json.loads(Path(pick).read_text(encoding="utf-8"))
        st.write("目标：", data.get("goal"))
        st.caption(
            f"trace_id={data.get('trace_id')} · 状态={data.get('status')} · 跨度={len(data.get('spans', []))}"
        )
        rows = []
        for span in data.get("spans", []):
            rows.append(
                {
                    "span": span["name"],
                    "kind": span["kind"],
                    "状态": span["status"],
                    "耗时ms": round(span.get("end_ms", 0) - span.get("start_ms", 0), 1),
                    "attr": json.dumps(span.get("attrs", {}), ensure_ascii=False)[:80],
                }
            )
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.download_button("下载 trace.json", json.dumps(data, ensure_ascii=False, indent=2), file_name=pick.name)
