"""HTTP 层：/agent/chat、/traces/{id}、/tools、/health。

会话状态放进程内 dict；多副本要外置到 Redis，这一点写进 README 的局限里。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .agent.loop import Agent
from .agent.memory import SessionMemory
from .config import Settings, load_settings
from .llm import ChatLLM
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


def create_app(settings: Settings | None = None, *, llm=None, registry=None, trace_dir: Path | None = None) -> FastAPI:
    settings = settings or load_settings()
    trace_dir = trace_dir or Path(__file__).resolve().parent.parent / "traces"

    app = FastAPI(title="AgentOps-lite", version="0.1.0")
    app.state.settings = settings
    app.state.trace_dir = trace_dir
    app.state.sessions = {}

    def _agent() -> Agent:
        if getattr(app.state, "agent", None) is None:
            l = llm or ChatLLM(settings)
            r = registry or build_registry(settings, with_vision=bool(settings.vision_repo), with_web=True)
            app.state.agent = Agent(settings, l, r, trace_dir=trace_dir)
        return app.state.agent

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "llm_ready": settings.llm_ready,
            "model": settings.llm_model,
            "tools": ([t["name"] for t in registry.describe()] if registry is not None else []),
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
        mem = app.state.sessions.get(req.session_id) or SessionMemory()
        app.state.sessions[req.session_id] = mem
        res = _agent().run(req.message, memory=mem)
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
