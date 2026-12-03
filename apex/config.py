"""APEX configuration.

Hand-rolled env-driven settings (no pydantic-settings dependency). Every value
can be overridden by an environment variable; a ``.env`` file in the working
directory is loaded first (same convention as the vendored screener).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv() -> None:
    env_path = Path.cwd() / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip().strip('"').strip("'")


_load_dotenv()


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # Storage
    database_url: str = field(
        default_factory=lambda: _env(
            "APEX_DATABASE_URL", "sqlite:///data/apex.db"
        )
    )
    data_dir: Path = field(
        default_factory=lambda: Path(_env("APEX_DATA_DIR", "data"))
    )
    # Prices live as per-symbol parquet under data_dir/prices/<market>/
    price_dir: Path = field(init=False)
    news_dir: Path = field(init=False)
    doc_dir: Path = field(init=False)

    # Ollama / local AI
    ollama_url: str = field(
        default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434")
    )
    ollama_enabled: bool = field(
        default_factory=lambda: _env_bool("APEX_OLLAMA", True)
    )
    ollama_model_small: str = field(
        default_factory=lambda: _env("APEX_LLM_SMALL", "qwen2.5:3b-instruct")
    )
    ollama_model_large: str = field(
        default_factory=lambda: _env("APEX_LLM_LARGE", "qwen2.5:7b-instruct")
    )
    ollama_embed_model: str = field(
        default_factory=lambda: _env("APEX_EMBED_MODEL", "nomic-embed-text")
    )
    llm_batch_size: int = field(
        default_factory=lambda: _env_int("APEX_LLM_BATCH", 25)
    )

    # Optional external keys (features degrade gracefully without them)
    fmp_api_key: str = field(
        default_factory=lambda: _env("FMP_API_KEY", "")
    )
    turso_url: str = field(default_factory=lambda: _env("TURSO_DATABASE_URL", ""))
    ntfy_url: str = field(default_factory=lambda: _env("APEX_NTFY_URL", ""))
    telegram_bot_token: str = field(
        default_factory=lambda: _env("APEX_TELEGRAM_BOT_TOKEN", "")
    )
    telegram_chat_id: str = field(
        default_factory=lambda: _env("APEX_TELEGRAM_CHAT_ID", "")
    )

    # Markets enabled
    markets: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            m.strip()
            for m in _env("APEX_MARKETS", "india,us").split(",")
            if m.strip()
        )
    )

    # Worker defaults
    worker_tick_seconds: int = field(
        default_factory=lambda: _env_int("APEX_WORKER_TICK", 60)
    )
    http_timeout: float = field(
        default_factory=lambda: _env_float("APEX_HTTP_TIMEOUT", 30.0)
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "price_dir", self.data_dir / "prices")
        object.__setattr__(self, "news_dir", self.data_dir / "news")
        object.__setattr__(self, "doc_dir", self.data_dir / "documents")
        for d in (self.price_dir, self.news_dir, self.doc_dir, self.data_dir):
            d.mkdir(parents=True, exist_ok=True)


SETTINGS = Settings()
