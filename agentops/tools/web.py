"""web_fetch：抓网页正文。默认拒绝内网地址，防止被当成 SSRF 跳板。"""
from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from .base import ToolError, ToolSpec

_TAG = re.compile(r"<script.*?</script>|<style.*?</style>", re.S | re.I)
_STRIP = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def _is_public_host(host: str) -> bool:
    if not host:
        return False
    if host in {"localhost", "127.0.0.1", "::1"}:
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True  # 域名，交给 DNS；私网域名不在这一步拦
    return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved)


class WebArgs(BaseModel):
    url: str = Field(..., description="http/https 网址")
    max_chars: int = Field(1200, ge=200, le=4000, description="返回正文的最大字符数")


def make_web_tool(max_chars: int = 1500, timeout_s: float = 15.0) -> ToolSpec:
    def handler(args: WebArgs) -> dict:
        u = urlparse(args.url)
        if u.scheme not in {"http", "https"}:
            raise ToolError("FORBIDDEN_URL", "只支持 http/https")
        if not _is_public_host(u.hostname or ""):
            raise ToolError("FORBIDDEN_URL", "拒绝访问内网/本机地址", {"host": u.hostname})
        try:
            with httpx.Client(trust_env=False, timeout=timeout_s, follow_redirects=True) as c:
                r = c.get(args.url, headers={"User-Agent": "agentops-lite/0.1"})
        except httpx.HTTPError as e:
            raise ToolError("FETCH_FAILED", f"抓取失败：{type(e).__name__}: {e}")
        if r.status_code >= 400:
            raise ToolError("FETCH_HTTP_ERROR", f"返回 {r.status_code}")
        raw = r.text[:400_000]
        text = _WS.sub(" ", _STRIP.sub(" ", _TAG.sub(" ", raw))).strip()
        title = ""
        m = re.search(r"<title[^>]*>(.*?)</title>", raw, re.S | re.I)
        if m:
            title = _WS.sub(" ", m.group(1)).strip()[:120]
        return {
            "url": str(r.url),
            "status": r.status_code,
            "title": title,
            "text": text[: min(args.max_chars, max_chars)],
            "truncated": len(text) > args.max_chars,
        }

    return ToolSpec(
        name="web_fetch",
        description="抓取一个公开网页的正文（自动去标签）。用于政策官网、新闻等知识库之外的实时信息。",
        args_model=WebArgs,
        handler=handler,
        timeout_s=timeout_s,
        tags=("web",),
    )
