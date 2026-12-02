from __future__ import annotations

from fastapi.testclient import TestClient

from agentops.api import create_app
from agentops.tools.base import ToolRegistry

from .conftest import ScriptedLLM, make_echo_spec, tool_call


def _client(settings, tmp_path, script):
    reg = ToolRegistry()
    reg.register(make_echo_spec())
    llm = ScriptedLLM(script)
    app = create_app(settings, llm=llm, registry=reg, trace_dir=tmp_path)
    return TestClient(app)


def test_health_and_tools(settings, tmp_path):
    c = _client(settings, tmp_path, [])
    assert c.get("/health").json()["status"] == "ok"
    body = c.get("/tools").json()
    assert body["tools"][0]["name"] == "echo"


def test_chat_returns_trace_id_and_is_gettable(settings, tmp_path):
    script = [
        {"message": {"role": "assistant", "content": "", "tool_calls": [tool_call("echo", {"text": "a"})]}},
        {"message": {"role": "assistant", "content": "好了"}},
    ]
    c = _client(settings, tmp_path, script)
    r = c.post("/agent/chat", json={"message": "回声", "session_id": "s1"}).json()
    assert r["answer"] == "好了" and r["tools"] == ["echo"]
    tr = c.get(f"/traces/{r['trace_id']}")
    assert tr.status_code == 200 and tr.json()["trace_id"] == r["trace_id"]


def test_session_memory_across_calls(settings, tmp_path):
    script = [
        {"message": {"role": "assistant", "content": "第一轮"}},
        {"message": {"role": "assistant", "content": "第二轮"}},
    ]
    c = _client(settings, tmp_path, script)
    c.post("/agent/chat", json={"message": "记住 42", "session_id": "s2"})
    c.post("/agent/chat", json={"message": "我刚才说了什么", "session_id": "s2"})
    assert len(c.app.state.sessions["s2"]) == 2


def test_missing_trace_404(settings, tmp_path):
    c = _client(settings, tmp_path, [])
    assert c.get("/traces/deadbeef").status_code == 404
