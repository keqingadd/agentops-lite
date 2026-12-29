"""运行配置：全部来自环境变量，代码里不出现任何密钥。"""
from __future__ import annotations

import os
from dataclasses import dataclass


_LOADED = False


def _load_dotenv(path: str = ".env") -> None:
    """本地开发读 .env；已存在的环境变量优先，绝不覆盖。"""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    import os as _os
    from pathlib import Path as _Path

    p = _Path(path)
    if not p.exists():
        p = _Path(__file__).resolve().parent.parent / path
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in _os.environ:
            _os.environ[k] = v


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _float(name: str, default: float) -> float:
    raw = _env(name)
    return float(raw) if raw else default


def _int(name: str, default: int) -> int:
    raw = _env(name)
    return int(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    # ---- LLM（任何 OpenAI 兼容端点）----
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = ""
    llm_timeout_s: float = 60.0
    llm_temperature: float = 0.0

    # ---- 预算/退出条件 ----
    max_steps: int = 6
    max_tool_calls: int = 8
    max_tokens: int = 60_000
    deadline_s: float = 120.0

    # ---- 工具后端 ----
    policy_url: str = ""
    metrics_url: str = ""
    metrics_api_key: str = ""
    vision_repo: str = ""
    vision_models: str = ""
    vision_data_root: str = ""
    web_max_chars: int = 1500

    # ---- HTTP 服务 ----
    api_token: str = ""
    state_db: str = ""

    def with_(self, **kw) -> "Settings":
        from dataclasses import replace

        return replace(self, **kw)

    @property
    def llm_ready(self) -> bool:
        return bool(self.llm_api_key and self.llm_base_url and self.llm_model)


def load_settings() -> Settings:
    _load_dotenv()
    return Settings(
        llm_base_url=_env("LLM_BASE_URL", "https://token-plan-cn.xiaomimimo.com/v1"),
        llm_model=_env("LLM_MODEL", "mimo-v2.6-flash"),
        llm_api_key=_env("LLM_API_KEY"),
        llm_timeout_s=_float("LLM_TIMEOUT_S", 60.0),
        llm_temperature=_float("LLM_TEMPERATURE", 0.0),
        max_steps=_int("AGENT_MAX_STEPS", 6),
        max_tool_calls=_int("AGENT_MAX_TOOL_CALLS", 8),
        max_tokens=_int("AGENT_MAX_TOKENS", 60_000),
        deadline_s=_float("AGENT_DEADLINE_S", 120.0),
        policy_url=_env("POLICY_URL", "http://127.0.0.1:8010"),
        metrics_url=_env("METRICS_URL", "http://127.0.0.1:8011"),
        metrics_api_key=_env("METRICS_API_KEY", "dev-key"),
        vision_repo=_env("VISION_REPO", ""),
        vision_models=_env("VISION_MODELS", ""),
        vision_data_root=_env("VISION_DATA_ROOT", ""),
        web_max_chars=_int("WEB_MAX_CHARS", 1500),
        api_token=_env("AGENTOPS_API_TOKEN"),
        state_db=_env("AGENTOPS_STATE_DB", "data/sessions.sqlite"),
    )
