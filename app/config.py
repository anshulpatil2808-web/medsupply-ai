"""Application configuration loaded from `.env` and environment variables."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


@dataclass(frozen=True)
class Settings:
    """Immutable configuration settings for MedSupply AI."""

    gemini_api_key: str | None
    gemini_model: str
    port: int
    allowed_origins: tuple[str, ...]
    simulation_seed: int
    ai_rate_limit: str
    env: str = "development"


def _parse_origins(raw: str) -> tuple[str, ...]:
    """Parse comma-separated CORS origins into a normalized tuple."""
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return tuple(items) if items else ("http://localhost:8080", "http://127.0.0.1:8080")


def _parse_int(raw: str | None, default: int, minimum: int = 0) -> int:
    """Parse an integer environment variable safely with a lower bound."""
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return max(value, minimum)


def load_settings() -> Settings:
    """Load runtime settings from `.env` (if present) and OS environment."""
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=True)
    else:
        load_dotenv(override=False)

    raw_key = os.getenv("GEMINI_API_KEY", "").strip()
    raw_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    raw_origins = os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:8080,http://127.0.0.1:8080",
    )
    raw_rate = os.getenv("AI_RATE_LIMIT", "20/minute").strip() or "20/minute"
    raw_env = os.getenv("ENV", "development").strip().lower() or "development"
    return Settings(
        gemini_api_key=raw_key if raw_key else None,
        gemini_model=raw_model,
        port=_parse_int(os.getenv("PORT"), default=8080, minimum=1),
        allowed_origins=_parse_origins(raw_origins),
        simulation_seed=_parse_int(os.getenv("SIMULATION_SEED"), default=42, minimum=0),
        ai_rate_limit=raw_rate,
        env=raw_env,
    )
