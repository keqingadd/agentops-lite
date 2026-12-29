from __future__ import annotations

import pytest
from pydantic import BaseModel, Field

from agentops.config import Settings
from agentops.llm import LLMResult
from agentops.tools.base import ToolSpec


class EchoArgs(BaseModel):
    text: str = Field(..., min_length=1)
    times: int = Field(1, ge=1, le=5)


def make_echo_spec() -> ToolSpec:
    return ToolSpec(
        name="echo",
        description="原样回声，测试用",
        args_model=EchoArgs,
        handler=lambda a: {"text": a.text * a.times},
    )


class ScriptedLLM:
    """按剧本返回，不联网；用来测循环的每条退出路径。"""

    def __init__(self, script: list[dict]):
        self.script = list(script)
        self.calls = 0
        self.seen: list[list[dict]] = []

    def chat(self, messages, tools=None, **kw) -> LLMResult:
        self.calls += 1
        self.seen.append(list(messages))
        item = self.script.pop(0) if self.script else {"message": {"role": "assistant", "content": "（剧本用尽）"}}
        return LLMResult(
            message=item["message"],
            usage=item.get("usage", {"total_tokens": 100, "prompt_tokens": 80, "completion_tokens": 20}),
            latency_ms=1.0,
        )


def tool_call(name: str, args: dict | str, call_id: str = "c1") -> dict:
    import json

    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)},
    }


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        llm_base_url="http://127.0.0.1:9/v1",
        llm_model="fake-model",
        llm_api_key="k",
        max_steps=4,
        max_tool_calls=3,
        max_tokens=10_000,
        deadline_s=30.0,
        policy_url="",
        metrics_url="",
        api_token="test-token",
        state_db=str(tmp_path / "sessions.sqlite"),
    )
