"""Configuration and constants for VaaniFlow AI."""

from __future__ import annotations

import os
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Optional

APP_NAME = "VaaniFlow AI"
APP_TAGLINE = "Speak an order. We take it from conversation to confirmation."
DEMO_DISCLAIMER = "DEMO DATA — Not connected to any real distributor or ERP."
SUPPORTED_DEMO_LANGUAGES = ("English", "Telugu", "Hindi")

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_TAX_RATE = Decimal("0.05")
CURRENCY_SYMBOL = "₹"

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB limit for audio uploads
MAX_TEXT_INPUT_CHARS = 4000
MAX_LINE_ITEMS = 50

ALLOWED_AUDIO_MIME_TYPES = (
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/mpeg",
    "audio/mp3",
    "audio/ogg",
    "audio/webm",
    "audio/mp4",
    "audio/m4a",
    "audio/x-m4a",
    "audio/flac",
    "audio/aac",
)

ORDER_STATUSES = ("Draft", "Confirmed", "Processing", "Delivered", "Cancelled")
ORDER_SOURCES = ("voice", "text", "sample", "manual", "seed")

_PLACEHOLDER_PREFIXES = ("replace-with", "your-", "changeme", "dummy", "test-key")

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_streamlit_secret(key: str) -> Optional[str]:
    """Safely read a key from Streamlit secrets without failing outside Streamlit runtime."""
    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is not None and key in secrets:
            val = secrets[key]
            return str(val).strip() if val is not None else None
    except Exception:
        return None
    return None


def get_config_value(key: str, default: Optional[str] = None) -> Optional[str]:
    """Resolve configuration value from environment variable first, then Streamlit secrets."""
    env_val = os.environ.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()

    secret_val = _read_streamlit_secret(key)
    if secret_val is not None and secret_val.strip():
        return secret_val.strip()

    return default


def is_valid_api_key_value(value: Optional[str]) -> bool:
    """Return True only when value looks like a real, non-placeholder API key."""
    if not value:
        return False
    cleaned = value.strip()
    if len(cleaned) < 12:
        return False
    lowered = cleaned.lower()
    return not any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def get_gemini_api_key() -> Optional[str]:
    """Return configured Gemini API key if present and not a placeholder."""
    raw = get_config_value("GEMINI_API_KEY")
    if is_valid_api_key_value(raw):
        return raw
    return None


def is_gemini_configured() -> bool:
    """Check whether a usable Gemini API key is configured."""
    return get_gemini_api_key() is not None


def get_gemini_model() -> str:
    """Return configured Gemini model name."""
    return get_config_value("GEMINI_MODEL", DEFAULT_GEMINI_MODEL) or DEFAULT_GEMINI_MODEL


def get_default_tax_rate() -> Decimal:
    """Return default demo tax rate as a Decimal."""
    raw = get_config_value("VAANIFLOW_TAX_RATE")
    if raw:
        try:
            rate = Decimal(raw)
            if Decimal("0") <= rate <= Decimal("0.50"):
                return rate
        except Exception:
            pass
    return DEFAULT_TAX_RATE


def get_database_path() -> Path:
    """Resolve a writable SQLite path suitable for local dev and Streamlit Community Cloud."""
    explicit = get_config_value("VAANIFLOW_DB_PATH")
    if explicit:
        path = Path(explicit).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    candidate_dir = REPO_ROOT / "data"
    try:
        candidate_dir.mkdir(parents=True, exist_ok=True)
        probe = candidate_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return candidate_dir / "vaaniflow.db"
    except OSError:
        fallback_dir = Path(tempfile.gettempdir()) / "vaaniflow_ai"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        return fallback_dir / "vaaniflow.db"
