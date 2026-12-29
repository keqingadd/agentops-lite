from __future__ import annotations

from fastapi.testclient import TestClient

from agentops.api import create_app
from agentops.tools.base import ToolRegistry

from .conftest import ScriptedLLM, make_echo_spec, tool_call

AUTH = {"Authorization": "Bearer test-token"}


def _client(settings, tmp_path, script, state_db=None):
    reg = ToolRegistry()
    reg.register(make_echo_spec())
    llm = ScriptedLLM(script)
    app = create_app(
        settings,
        llm=llm,
        registry=reg,
        trace_dir=tmp_path,
        state_db=state_db or (tmp_path / "sessions.sqlite"),
    )
    return TestClient(app)


def test_health_and_tools(settings, tmp_path):
    c = _client(settings, tmp_path, [])
    health = c.get("/health").json()
    assert health["status"] == "ok" and health["auth_required"] is True
    assert health["session_store"] == "sqlite"
    body = c.get("/tools", headers=AUTH).json()
    assert body["tools"][0]["name"] == "echo"


def test_auth_required_on_business_endpoints(settings, tmp_path):
    c = _client(settings, tmp_path, [])
    assert c.get("/tools").status_code == 401
    assert c.get("/tools", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.post("/agent/chat", json={"message": "hi"}).status_code == 401
    assert c.get("/traces/whatever").status_code == 401
    assert c.get("/health").status_code == 200


def test_chat_returns_trace_id_and_is_gettable(settings, tmp_path):
    script = [
        {"message": {"role": "assistant", "content": "", "tool_calls": [tool_call("echo", {"text": "a"})]}},
        {"message": {"role": "assistant", "content": "好了"}},
    ]
    c = _client(settings, tmp_path, script)
    r = c.post("/agent/chat", json={"message": "回声", "session_id": "s1"}, headers=AUTH).json()
    assert r["answer"] == "好了" and r["tools"] == ["echo"]
    tr = c.get(f"/traces/{r['trace_id']}", headers=AUTH)
    assert tr.status_code == 200 and tr.json()["trace_id"] == r["trace_id"]


def test_session_memory_across_calls(settings, tmp_path):
    script = [
        {"message": {"role": "assistant", "content": "第一轮"}},
        {"message": {"role": "assistant", "content": "第二轮"}},
    ]
    c = _client(settings, tmp_path, script)
    c.post("/agent/chat", json={"message": "记住 42", "session_id": "s2"}, headers=AUTH)
    c.post("/agent/chat", json={"message": "我刚才说了什么", "session_id": "s2"}, headers=AUTH)
    assert c.app.state.session_store.count("s2") == 2


def test_session_persists_across_app_restart(settings, tmp_path):
    db = tmp_path / "shared.sqlite"
    c1 = _client(settings, tmp_path, [{"message": {"role": "assistant", "content": "第一轮"}}], state_db=db)
    assert c1.post("/agent/chat", json={"message": "记住 42", "session_id": "s3"}, headers=AUTH).status_code == 200

    c2 = _client(settings, tmp_path, [{"message": {"role": "assistant", "content": "第二轮"}}], state_db=db)
    mem = c2.app.state.session_store.get("s3")
    assert len(mem) == 1 and mem.turns[0].question == "记住 42"
    c2.post("/agent/chat", json={"message": "继续", "session_id": "s3"}, headers=AUTH)
    assert c2.app.state.session_store.count("s3") == 2


def test_missing_trace_404(settings, tmp_path):
    c = _client(settings, tmp_path, [])
    assert c.get("/traces/deadbeef", headers=AUTH).status_code == 404