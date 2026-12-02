"""metrics_query：把已有的负荷指标数据服务当工具用（HTTP + API Key）。"""
from __future__ import annotations

from typing import Literal

import httpx
from pydantic import BaseModel, Field, field_validator

from .base import ToolError, ToolSpec


class MetricsArgs(BaseModel):
    action: Literal["summary", "daily", "peaks"] = Field(
        ..., description="summary=区间总体指标；daily=按天序列；peaks=峰值 Top-N（含发生时间）"
    )
    start: str | None = Field(None, description="开始日期 YYYY-MM-DD，可省略")
    end: str | None = Field(None, description="结束日期 YYYY-MM-DD，可省略")
    limit: int = Field(5, ge=1, le=100, description="仅 peaks 用：返回几个峰")

    @field_validator("start", "end")
    @classmethod
    def _date_like(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        import re

        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
            raise ValueError("日期必须是 YYYY-MM-DD")
        return v


def make_metrics_tool(base_url: str, api_key: str, timeout_s: float = 20.0) -> ToolSpec:
    def handler(args: MetricsArgs) -> dict:
        params: dict = {}
        if args.start:
            params["start"] = args.start
        if args.end:
            params["end"] = args.end
        if args.action == "peaks":
            params["limit"] = args.limit
        url = f"{base_url.rstrip('/')}/metrics/{args.action}"
        headers = {"X-API-Key": api_key} if api_key else {}
        try:
            with httpx.Client(trust_env=False, timeout=timeout_s) as c:
                r = c.get(url, params=params, headers=headers)
        except httpx.HTTPError as e:
            raise ToolError(
                "TOOL_UNAVAILABLE",
                f"指标服务不可用（{base_url}）：{type(e).__name__}。请检查服务是否已启动。",
                {"url": base_url},
            )
        if r.status_code == 401:
            raise ToolError("TOOL_AUTH", "指标服务要求 API Key，且当前 Key 无效")
        if r.status_code == 404:
            return {"hit": False, "note": "该区间没有数据", "raw": r.json()}
        if r.status_code >= 400:
            raise ToolError("TOOL_HTTP_ERROR", f"指标服务返回 {r.status_code}: {r.text[:200]}")
        return {"hit": True, "action": args.action, "data": r.json()}

    return ToolSpec(
        name="metrics_query",
        description="查询电力负荷历史指标（OPSD 2015-01~2020-09）：总体统计、按天序列、峰值 Top-N。所有数字必须来自本工具。",
        args_model=MetricsArgs,
        handler=handler,
        timeout_s=timeout_s,
        tags=("data",),
    )
