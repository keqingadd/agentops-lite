from __future__ import annotations

import json

from agentops.agent.loop import Agent
from agentops.agent.memory import SessionMemory
from agentops.tools.base import ToolRegistry

from .conftest import ScriptedLLM, make_echo_spec, tool_call


def _agent(settings, script, tmp_path):
    reg = ToolRegistry()
    reg.register(make_echo_spec())
    llm = ScriptedLLM(script)
    return Agent(settings, llm, reg, trace_dir=tmp_path), llm


def test_plain_answer(settings, tmp_path):
    agent, llm = _agent(settings, [{"message": {"role": "assistant", "content": "直接回答"}}], tmp_path)
    res = agent.run("你好")
    assert res.answer == "直接回答"
    assert res.stop_reason == "final"
    assert res.tool_calls == []
    assert llm.calls == 1


def test_tool_then_answer(settings, tmp_path):
    script = [
        {"message": {"role": "assistant", "content": "", "tool_calls": [tool_call("echo", {"text": "hi"})]}},
        {"message": {"role": "assistant", "content": "结果是 hihi"}},
    ]
    agent, _ = _agent(settings, script, tmp_path)
    res = agent.run("回声两次")
    assert res.answer == "结果是 hihi"
    assert res.tools_used == ["echo"]
    kinds = [s.kind for s in res.trace.spans]
    assert kinds.count("llm") == 2 and kinds.count("tool") == 1
    # 两轮用量都累计了
    assert res.usage["total_tokens"] == 200


def test_invalid_args_fed_back(settings, tmp_path):
    script = [
        {"message": {"role": "assistant", "content": "", "tool_calls": [tool_call("echo", {"text": ""})]}},
        {"message": {"role": "assistant", "content": "", "tool_calls": [tool_call("echo", {"text": "ok"}, "c2")]}},
        {"message": {"role": "assistant", "content": "修好了"}},
    ]
    agent, llm = _agent(settings, script, tmp_path)
    res = agent.run("先给空参数")
    assert res.answer == "修好了"
    assert res.tool_calls[0]["ok"] is False
    assert res.tool_calls[0]["error"] == "INVALID_ARGS"
    assert res.tool_calls[1]["ok"] is True
    # 第二次请求的上下文里带着错误信息
    flat = json.dumps(llm.seen[1], ensure_ascii=False)
    assert "INVALID_ARGS" in flat


def test_tool_failure_hint_after_two(settings, tmp_path):
    bad = {"message": {"role": "assistant", "content": "", "tool_calls": [tool_call("nope", {})]}}
    script = [bad, bad, {"message": {"role": "assistant", "content": "换个说法"}}]
    agent, llm = _agent(settings, script, tmp_path)
    res = agent.run("调用不存在的工具")
    assert res.answer == "换个说法"
    flat = json.dumps(llm.seen[2], ensure_ascii=False)
    assert "不要再重试" in flat


def test_max_steps_forces_final(settings, tmp_path):
    settings = settings.with_(max_steps=3, max_tool_calls=10, max_tokens=10_000)
    loop = {"message": {"role": "assistant", "content": "", "tool_calls": [tool_call("echo", {"text": "x"})]}}
    final = {"message": {"role": "assistant", "content": "兜底结论"}}
    script = [loop] * 3 + [final]
    agent, _ = _agent(settings, script, tmp_path)
    res = agent.run("一直调工具")
    assert res.stop_reason == "max_steps"
    assert res.answer == "兜底结论"


def test_max_tool_calls_stops(settings, tmp_path):
    loop = {"message": {"role": "assistant", "content": "", "tool_calls": [tool_call("echo", {"text": "x"})]}}
    script = [loop] * 10 + [{"message": {"role": "assistant", "content": "收尾"}}]
    agent, _ = _agent(settings, script, tmp_path)
    res = agent.run("无限调工具")
    assert len(res.tool_calls) <= settings.max_tool_calls
    assert res.stop_reason in {"budget", "max_steps"}


def test_trace_written_and_memory_updated(settings, tmp_path):
    script = [{"message": {"role": "assistant", "content": "记住了"}}]
    agent, _ = _agent(settings, script, tmp_path)
    mem = SessionMemory()
    res = agent.run("我叫什么", memory=mem)
    p = tmp_path / f"{res.trace.trace_id}.json"
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["goal"] == "我叫什么"
    assert data["spans"][0]["kind"] == "run"
    assert len(mem) == 1


def test_repeated_identical_call_triggers_hint(settings, tmp_path):
    script = [
        {"message": {"role": "assistant", "content": "", "tool_calls": [tool_call("echo", {"text": "hi"}, "c1")]}},
        {"message": {"role": "assistant", "content": "", "tool_calls": [tool_call("echo", {"text": "hi"}, "c2")]}},
        {"message": {"role": "assistant", "content": "好了"}},
    ]
    agent, llm = _agent(settings.with_(max_steps=4, max_tool_calls=6), script, tmp_path)
    res = agent.run("重复调用")
    assert res.stop_reason == "final"
    sent = " ".join(str(m.get("content") or "") for m in llm.seen[-1])
    assert "完全相同的参数" in sent
    assert sum(1 for m in llm.seen[-1] if m.get("role") == "tool") == 2
