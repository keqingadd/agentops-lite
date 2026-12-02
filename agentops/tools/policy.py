"""policy_search：把已有的政策 RAG 服务当工具用（HTTP）。"""
from __future__ import annotations

from typing import Literal

import httpx
from pydantic import BaseModel, Field

from .base import ToolError, ToolSpec

SYSTEM = "policy_search"


class PolicyArgs(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="要查的政策问题，中文自然语言")
    top_k: int = Field(5, ge=1, le=10, description="返回几条依据，越大越慢")


def make_policy_tool(base_url: str, timeout_s: float = 20.0) -> ToolSpec:
    def handler(args: PolicyArgs) -> dict:
        url = base_url.rstrip("/") + "/query"
        try:
            with httpx.Client(trust_env=False, timeout=timeout_s) as c:
                r = c.post(url, json={"question": args.question, "top_k": args.top_k})
        except httpx.HTTPError as e:
            raise ToolError(
                "TOOL_UNAVAILABLE",
                f"政策检索服务不可用（{base_url}）：{type(e).__name__}。请检查服务是否已启动。",
                {"url": base_url},
            )
        if r.status_code == 503:
            raise ToolError("INDEX_NOT_READY", "政策库索引未就绪，稍后再试")
        if r.status_code >= 400:
            raise ToolError("TOOL_HTTP_ERROR", f"政策检索返回 {r.status_code}: {r.text[:200]}")
        body = r.json()
        contexts = body.get("contexts") or []
        if not contexts:
            return {"answer": body.get("answer", ""), "hit": False, "contexts": [], "note": "知识库里没有相关条目"}
        return {
            "hit": True,
            "answer": (body.get("answer") or "")[:800],
            "contexts": [
                {
                    "title": c.get("title") or c.get("doc_id"),
                    "snippet": (c.get("snippet") or "")[:420],
                    "text": (c.get("text") or "")[:600],
                    "score": round(float(c.get("score") or 0), 4),
                }
                for c in contexts[:3]
            ],
        }

    return ToolSpec(
        name=SYSTEM,
        description="检索校园/学生政策知识库（奖学金、评奖评优、学籍、资助）。问政策类问题必须先调用它，不要凭记忆回答。",
        args_model=PolicyArgs,
        handler=handler,
        timeout_s=timeout_s,
        tags=("retrieval",),
    )
