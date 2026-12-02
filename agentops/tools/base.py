"""工具契约层：pydantic 定参数，JSON Schema 自动喂给模型，校验失败原样回灌。

这是整个项目最值得讲的一段：模型会乱传参，所以参数校验不能只是 try/except，
要把错误结构化成它能看懂、能自己修的东西。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from pydantic import BaseModel, ValidationError


class ToolError(RuntimeError):
    def __init__(self, code: str, message: str, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass
class ToolResult:
    name: str
    ok: bool
    data: dict | None = None
    error: dict | None = None
    latency_ms: float = 0.0
    args: dict = field(default_factory=dict)

    def to_content(self, max_chars: int = 6000) -> str:
        body = {"tool": self.name, "ok": self.ok}
        if self.ok:
            body["result"] = self.data
        else:
            body["error"] = self.error
        text = json.dumps(body, ensure_ascii=False)
        return text if len(text) <= max_chars else text[:max_chars] + "...(truncated)"


class ToolHandler(Protocol):
    def __call__(self, args: BaseModel) -> dict: ...


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], dict]
    timeout_s: float = 20.0
    side_effect: bool = False  # 有副作用的工具（发邮件/写库）默认不进自动执行
    tags: tuple[str, ...] = ()

    def openai_schema(self) -> dict:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": schema},
        }


def _format_validation_error(exc: ValidationError) -> dict:
    fields = []
    for e in exc.errors():
        loc = ".".join(str(x) for x in e.get("loc", ()))
        fields.append({"field": loc, "message": e.get("msg", ""), "type": e.get("type", "")})
    return {"fields": fields}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._tools:
            raise ValueError(f"工具重名: {spec.name}")
        self._tools[spec.name] = spec
        return spec

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise ToolError(
                "UNKNOWN_TOOL",
                f"没有叫 {name!r} 的工具，可用工具：{', '.join(self._tools)}",
                {"available": list(self._tools)},
            )
        return self._tools[name]

    def schemas(self) -> list[dict]:
        return [t.openai_schema() for t in self._tools.values()]

    def describe(self) -> list[dict]:
        return [
            {"name": t.name, "description": t.description, "side_effect": t.side_effect, "tags": list(t.tags)}
            for t in self._tools.values()
        ]

    def call(self, name: str, raw_args: dict | str | None, *, allow_side_effect: bool = True) -> ToolResult:
        t0 = time.perf_counter()
        try:
            spec = self.get(name)
        except ToolError as e:
            return ToolResult(name=name, ok=False, error=e.to_dict(), latency_ms=(time.perf_counter() - t0) * 1000)

        args_dict: dict = {}
        if isinstance(raw_args, str):
            raw = raw_args.strip() or "{}"
            try:
                args_dict = json.loads(raw)
            except json.JSONDecodeError as e:
                err = ToolError("INVALID_ARGS", f"arguments 不是合法 JSON: {e}", {"raw": raw[:300]})
                return ToolResult(name=name, ok=False, error=err.to_dict(), latency_ms=(time.perf_counter() - t0) * 1000)
        elif isinstance(raw_args, dict):
            args_dict = raw_args

        try:
            args = spec.args_model.model_validate(args_dict)
        except ValidationError as e:
            err = ToolError("INVALID_ARGS", "参数校验失败，请按 schema 修正后重试", _format_validation_error(e))
            return ToolResult(name=name, ok=False, error=err.to_dict(), latency_ms=(time.perf_counter() - t0) * 1000)

        if spec.side_effect and not allow_side_effect:
            err = ToolError("NEEDS_CONFIRM", f"工具 {name} 有副作用，需要用户确认后才能执行")
            return ToolResult(name=name, ok=False, error=err.to_dict(), latency_ms=(time.perf_counter() - t0) * 1000)

        try:
            data = spec.handler(args)
            return ToolResult(name=name, ok=True, data=data, args=args.model_dump(), latency_ms=(time.perf_counter() - t0) * 1000)
        except ToolError as e:
            return ToolResult(name=name, ok=False, error=e.to_dict(), args=args.model_dump(), latency_ms=(time.perf_counter() - t0) * 1000)
        except Exception as e:  # 工具内部未捕获异常，也不能把 loop 带崩
            err = ToolError("TOOL_CRASH", f"{type(e).__name__}: {e}")
            return ToolResult(name=name, ok=False, error=err.to_dict(), args=args.model_dump(), latency_ms=(time.perf_counter() - t0) * 1000)
