"""Centralized configuration and environment loading for IntelliAssist AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _read_secret_or_env(key: str, default: str = "") -> str:
    """Read a setting from environment variables, falling back to Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val:
        return env_val.strip()

    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        # Streamlit secrets are unavailable during CLI / pytest runs or when unconfigured.
        pass

    return default


@dataclass(frozen=True)
class AppConfig:
    """Application settings with safe defaults."""

    app_title: str = "IntelliAssist AI — Smart Document Assistant"
    supported_extensions: tuple[str, ...] = ("pdf", "txt", "docx")
    max_file_size_mb: int = 25

    # Chunking defaults
    chunk_size: int = 800
    chunk_overlap: int = 150

    # Embeddings & Retrieval defaults
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )
    default_top_k: int = 5
    min_relevance_score: float = 0.2

    # LLM defaults (single provider: Google Gemini)
    gemini_model_name: str = os.getenv("GEMINI_MODEL_NAME", "gemini-3.5-flash")

    @staticmethod
    def get_gemini_api_key() -> str:
        """Return Gemini API key from GEMINI_API_KEY or GOOGLE_API_KEY if configured."""
        return _read_secret_or_env("GEMINI_API_KEY") or _read_secret_or_env("GOOGLE_API_KEY")


CONFIG = AppConfig()
