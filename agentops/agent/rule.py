"""规则基线规划器：不调 LLM，用关键词直接路由到工具。

它的存在是为了做 ablation —— 同一套任务集下，规则 vs LLM 的成功率与成本差多少。
"""
from __future__ import annotations

import re
import time

from ..config import Settings
from ..tools.base import ToolRegistry
from ..trace import Trace
from .loop import AgentResult

POLICY_WORDS = (
    "奖学金", "助学金", "评奖", "评优", "学籍", "转专业", "学分", "重修", "资助", "贷款",
    "贫困", "政策", "校历", "开学", "认定", "绿色通道", "基层就业", "勤工助学", "补偿",
    "代偿", "学费", "助学", "公示", "热线",
)
METRIC_WORDS = ("负荷", "用电", "峰值", "MW", "指标", "统计", "趋势", "最大", "最小", "负荷率", "电量")
VISION_WORDS = ("缺陷", "划痕", "图片", "检测", "瑕疵", "异常分", ".png", ".jpg")

_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_CN_DATE = re.compile(r"(20\d{2})年(\d{1,2})月(\d{1,2})[日号]")
_CN_MD = re.compile(r"(\d{1,2})月(\d{1,2})[日号]")
_YEAR = re.compile(r"(20\d{2})年")
_PATH = re.compile(r"[A-Za-z]:[\\/][^\s，。；;]+?\.(?:png|jpg|jpeg|bmp)", re.I)


def _score(q: str, words) -> int:
    return sum(1 for w in words if w in q)


def _dates(q: str) -> list[str]:
    out = [f"{y}-{int(m):02d}-{int(d):02d}" for y, m, d in _CN_DATE.findall(q)]
    if out:
        # 支持 "2020年7月1日到7月7日" 这类省略年份的第二个日期
        md = _CN_MD.findall(q)
        if len(md) > len(out):
            y = _CN_DATE.findall(q)[0][0]
            out.append(f"{y}-{int(md[-1][0]):02d}-{int(md[-1][1]):02d}")
        return out
    return ["-".join(d) for d in _DATE.findall(q)]


def _metric_args(q: str) -> dict:
    if "峰值" in q or "最大" in q:
        action = "peaks"
    elif "每天" in q or "逐日" in q or "趋势" in q or "序列" in q:
        action = "daily"
    else:
        action = "summary"
    args: dict = {"action": action}
    ds = _dates(q)
    if len(ds) >= 2:
        args["start"], args["end"] = ds[0], ds[1]
    elif len(ds) == 1:
        args["start"] = args["end"] = ds[0]
    else:
        years = _YEAR.findall(q)
        if years:
            args["start"] = f"{years[0]}-01-01"
            args["end"] = f"{years[0]}-12-31"
    if action == "peaks":
        args["limit"] = 5
    return args


def _plan(question: str) -> list[tuple[str, dict]]:
    """规则规划：按关键词命中数给三类工具打分，命中多类就依次都调（多步）。

    这是"不用 LLM 也能做到什么程度"的强基线：它知道该调哪些工具、参数怎么填，
    但不会根据中间结果改变计划，也不会追问或降级。
    """
    q = question
    plan: list[tuple[str, dict]] = []
    m = re.search(r"https?://\S+", q)
    if m:
        plan.append(("web_fetch", {"url": m.group(0).rstrip("，。,)")}))

    pol = _score(q, POLICY_WORDS)
    met = _score(q, METRIC_WORDS)
    vis = _score(q, VISION_WORDS) if _PATH.search(q) else 0

    if vis:
        cat = next((c for c in ("bottle", "screw", "carpet", "hazelnut", "metal_nut", "transistor", "cable", "pill") if c in q), "bottle")
        plan.append(("defect_check", {"image_path": _PATH.search(q).group(0), "category": cat}))
    if met:
        plan.append(("metrics_query", _metric_args(q)))
    if pol:
        plan.append(("policy_search", {"question": q[:120], "top_k": 5}))
    return plan


def _render(name: str, data: dict) -> str:
    if name == "policy_search":
        if not data.get("hit"):
            return "知识库里没有找到相关条目。"
        parts = [f"检索到的依据：{data.get('answer', '')}".strip()]
        for c in data.get("contexts", [])[:2]:
            parts.append(f"- 《{c['title']}》：{c['snippet']}")
        return "\n".join(parts)
    if name == "metrics_query":
        if not data.get("hit"):
            return "该区间没有数据。"
        return "指标服务返回：" + str(data.get("data"))[:1500]
    if name == "defect_check":
        return f"异常分 {data.get('score')}，阈值 {data.get('threshold')}，判定为{'疑似缺陷' if data.get('is_defect') else '正常'}。"
    if name == "web_fetch":
        return f"网页《{data.get('title', '')}》正文：{data.get('text', '')[:600]}"
    return str(data)[:400]


class RuleAgent:
    """同接口、不同规划器，方便和 LLM 版本做对比。"""

    name = "rule"

    def __init__(self, settings: Settings, registry: ToolRegistry, *, trace_dir=None):
        self.settings = settings
        self.registry = registry
        self.trace_dir = trace_dir

    def run(self, question: str, memory=None) -> AgentResult:
        trace = Trace(goal=question, meta={"model": "rule", "planner": "rule"})
        run_span = trace.span("run", "rule.run")
        t0 = time.perf_counter()
        plan = _plan(question)
        calls, answer = [], ""
        for name, args in plan:
            span = trace.span("tool", name, parent=run_span)
            res = self.registry.call(name, args)
            span.close("ok" if res.ok else "error", latency_ms=round(res.latency_ms, 2), args=args, error=(res.error or {}).get("code"))
            calls.append({"name": name, "args": args, "ok": res.ok, "error": (res.error or {}).get("code"), "latency_ms": round(res.latency_ms, 2)})
            if res.ok:
                piece = _render(name, res.data or {})
            else:
                piece = f"工具 {name} 调用失败：{(res.error or {}).get('message')}"
            answer = piece if not answer else answer + "\n" + piece
        if not plan:
            answer = "这个问题我不确定该用哪个工具，规则规划器放弃了。"
        total_ms = (time.perf_counter() - t0) * 1000
        run_span.close("ok", stop_reason="rule", total_ms=round(total_ms, 2))
        trace.finish("ok")
        if self.trace_dir is not None:
            trace.write(self.trace_dir)
        return AgentResult(
            answer=answer,
            trace=trace,
            steps=1 if plan else 0,
            tool_calls=calls,
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            stop_reason="final" if plan else "no_plan",
        )
