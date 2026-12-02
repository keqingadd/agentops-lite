"""按配置组装默认工具集。"""
from __future__ import annotations

from ..config import Settings
from .base import ToolRegistry
from .metrics import make_metrics_tool
from .policy import make_policy_tool
from .vision import make_vision_tool
from .web import make_web_tool


def build_registry(settings: Settings, *, with_vision: bool = True, with_web: bool = True) -> ToolRegistry:
    reg = ToolRegistry()
    if settings.policy_url:
        reg.register(make_policy_tool(settings.policy_url))
    if settings.metrics_url:
        reg.register(make_metrics_tool(settings.metrics_url, settings.metrics_api_key))
    if with_vision and settings.vision_repo and settings.vision_models:
        reg.register(
            make_vision_tool(settings.vision_repo, settings.vision_models, settings.vision_data_root)
        )
    if with_web:
        reg.register(make_web_tool(settings.web_max_chars))
    return reg
