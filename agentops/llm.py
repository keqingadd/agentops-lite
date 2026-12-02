"""OpenAI 兼容的 chat 客户端：自己写，不套框架。

只做三件事：发请求、抽出 tool_calls、把用量和时间记下来。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import httpx

from .config import Settings


class LLMError(RuntimeError):
    """LLM 调用失败。kind 用来区分可重试与不可重试。"""

    def __init__(self, kind: str, message: str, status: int | None = None):
        super().__init__(message)
        self.kind = kind  # AUTH | RATE_LIMIT | TIMEOUT | NETWORK | HTTP | PARSE | CONFIG
        self.status = status


@dataclass
class LLMResult:
    message: dict
    usage: dict = field(default_factory=dict)
    latency_ms: float = 0.0
    model: str = ""
    finish_reason: str = ""

    @property
    def content(self) -> str:
        return (self.message.get("content") or "").strip()

    @property
    def tool_calls(self) -> list[dict]:
        return list(self.message.get("tool_calls") or [])

    @property
    def total_tokens(self) -> int:
        return int(self.usage.get("total_tokens") or 0)


def _strip_code_fence(args: str) -> str:
    s = args.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        s = s.rsplit("```", 1)[0]
    return s.strip()


class ChatLLM:
    """最小可用的 chat 客户端，注入 transport 就能在测试里跑。"""

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        self.settings = settings
        self._client = client or httpx.Client(trust_env=False, timeout=settings.llm_timeout_s)
        self.calls = 0

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ChatLLM":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        tool_choice: str | None = None,
        max_tokens: int = 1024,
        temperature: float | None = None,
    ) -> LLMResult:
        s = self.settings
        if not s.llm_ready:
            raise LLMError("CONFIG", "LLM_API_KEY / LLM_BASE_URL / LLM_MODEL 未配置")

        payload: dict = {
            "model": s.llm_model,
            "messages": messages,
            "temperature": s.llm_temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice or "auto"

        url = s.llm_base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {s.llm_api_key}", "Content-Type": "application/json"}

        t0 = time.perf_counter()
        last: LLMError | None = None
        for attempt in range(2):
            try:
                r = self._client.post(url, json=payload, headers=headers)
            except httpx.TimeoutException as e:
                last = LLMError("TIMEOUT", f"LLM 超时: {e}")
            except httpx.HTTPError as e:
                last = LLMError("NETWORK", f"LLM 网络错误: {e}")
            else:
                if r.status_code == 200:
                    return self._parse(r, time.perf_counter() - t0)
                if r.status_code in (401, 403):
                    raise LLMError("AUTH", f"LLM 鉴权失败 {r.status_code}: {r.text[:200]}", r.status_code)
                if r.status_code == 429:
                    last = LLMError("RATE_LIMIT", f"LLM 限流: {r.text[:200]}", 429)
                elif r.status_code >= 500:
                    last = LLMError("HTTP", f"LLM 服务端错误 {r.status_code}: {r.text[:200]}", r.status_code)
                else:
                    raise LLMError("HTTP", f"LLM 返回 {r.status_code}: {r.text[:300]}", r.status_code)
            if attempt == 0:
                time.sleep(1.5)
        raise last or LLMError("HTTP", "LLM 调用失败")

    def _parse(self, r: httpx.Response, elapsed_s: float) -> LLMResult:
        try:
            body = r.json()
        except json.JSONDecodeError as e:
            raise LLMError("PARSE", f"LLM 返回不是 JSON: {e}")
        choices = body.get("choices") or []
        if not choices:
            raise LLMError("PARSE", f"LLM 返回没有 choices: {json.dumps(body, ensure_ascii=False)[:300]}")
        msg = choices[0].get("message") or {}
        # 有些实现把工具参数放在 arguments 字符串里，顺手做一次合法化
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or {}
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = _strip_code_fence(fn["arguments"])
        self.calls += 1
        return LLMResult(
            message=msg,
            usage=body.get("usage") or {},
            latency_ms=elapsed_s * 1000,
            model=body.get("model") or self.settings.llm_model,
            finish_reason=choices[0].get("finish_reason") or "",
        )
