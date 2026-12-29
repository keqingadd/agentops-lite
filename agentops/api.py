"""HTTP 层：/agent/chat、/traces/{id}、/tools、/health。

安全与状态：
- 除 /health 外所有接口要求 `Authorization: Bearer <AGENTOPS_API_TOKEN>`；
  未配置时启动生成一次性随机令牌，不会打印到日志。
- 会话轮次存 SQLite（AGENTOPS_STATE_DB），进程重启后仍能接着聊；
  同一 session_id 的请求串行执行，避免并发写丢轮次。
"""
from __future__ import annotations

import hmac
import json
import secrets
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .agent.loop import Agent
from .config import Settings, load_settings
from .llm import ChatLLM
from .sessions import SqliteSessionStore
from .tools.registry import build_registry

SYSTEM = "agentops"


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field("default", max_length=64)


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    trace_id: str
    steps: int
    tools: list[str]
    tokens: int
    stop_reason: str
    latency_ms: float


def create_app(
    settings: Settings | None = None,
    *,
    llm=None,
    registry=None,
    trace_dir: Path | None = None,
    state_db: str | Path | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    trace_dir = trace_dir or Path(__file__).resolve().parent.parent / "traces"
    if state_db is None:
        state_db = settings.state_db or str(Path(__file__).resolve().parent.parent / "data" / "sessions.sqlite")

    app = FastAPI(title="AgentOps-lite", version="0.1.0")
    app.state.settings = settings
    app.state.trace_dir = trace_dir
    app.state.api_token = settings.api_token or secrets.token_urlsafe(24)
    app.state.session_store = SqliteSessionStore(state_db)
    app.state.session_locks: dict[str, threading.Lock] = {}
    app.state.session_locks_guard = threading.Lock()

    def _session_lock(session_id: str) -> threading.Lock:
        with app.state.session_locks_guard:
            return app.state.session_locks.setdefault(session_id, threading.Lock())

    def _agent() -> Agent:
        if getattr(app.state, "agent", None) is None:
            chat_llm = llm or ChatLLM(settings)
            r = registry or build_registry(settings, with_vision=bool(settings.vision_repo), with_web=True)
            app.state.agent = Agent(settings, chat_llm, r, trace_dir=trace_dir)
        return app.state.agent

    @app.middleware("http")
    async def require_token(request: Request, call_next):
        if request.method == "OPTIONS" or request.url.path == "/health":
            return await call_next(request)
        auth = request.headers.get("authorization", "")
        provided = auth[7:].strip() if auth[:7].lower() == "bearer " else ""
        if not provided or not hmac.compare_digest(provided, app.state.api_token):
            return JSONResponse(
                status_code=401,
                content={"detail": {"code": "UNAUTHORIZED", "message": "需要 Authorization: Bearer <AGENTOPS_API_TOKEN>"}},
            )
        return await call_next(request)

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "llm_ready": settings.llm_ready,
            "model": settings.llm_model,
            "tools": ([t["name"] for t in registry.describe()] if registry is not None else []),
            "auth_required": True,
            "session_store": "sqlite",
            "version": "0.1.0",
        }

    @app.get("/tools")
    def tools():
        r = _agent().registry
        return {"tools": r.describe(), "schemas": r.schemas()}

    @app.post("/agent/chat", response_model=ChatResponse)
    def chat(req: ChatRequest):
        if not settings.llm_ready and llm is None:
            raise HTTPException(status_code=503, detail={"code": "LLM_NOT_CONFIGURED", "message": "未配置 LLM_API_KEY"})
        t0 = time.perf_counter()
        store: SqliteSessionStore = app.state.session_store
        with _session_lock(req.session_id):
            mem = store.get(req.session_id)
            res = _agent().run(req.message, memory=mem)
            store.save(req.session_id, mem)
        return ChatResponse(
            answer=res.answer,
            session_id=req.session_id,
            trace_id=res.trace.trace_id,
            steps=res.steps,
            tools=res.tools_used,
            tokens=res.total_tokens,
            stop_reason=res.stop_reason,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    @app.get("/traces/{trace_id}")
    def get_trace(trace_id: str):
        p = trace_dir / f"{trace_id}.json"
        if not p.exists():
            raise HTTPException(status_code=404, detail={"code": "TRACE_NOT_FOUND", "message": trace_id})
        return JSONResponse(json.loads(p.read_text(encoding="utf-8")))

    return app


app = create_app()