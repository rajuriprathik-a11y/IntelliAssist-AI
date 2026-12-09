"""Google Gemini LLM client factory and normalized error handling."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import CONFIG

_PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "your_api_key_here"}


class LLMClientError(RuntimeError):
    """Base user-friendly error for LLM configuration or invocation failures."""


class MissingAPIKeyError(LLMClientError):
    """Raised when GEMINI_API_KEY is missing or unset."""


class InvalidAPIKeyError(LLMClientError):
    """Raised when Gemini rejects the configured API key."""


class RateLimitExceededError(LLMClientError):
    """Raised when Gemini rate limits or quota limits are reached."""


class ModelUnavailableError(LLMClientError):
    """Raised when the configured Gemini model is unavailable or unsupported."""


class LLMNetworkError(LLMClientError):
    """Raised when a network or timeout error prevents reaching Gemini."""


def create_gemini_llm(
    api_key: str | None = None,
    model_name: str = CONFIG.gemini_model_name,
    temperature: float = 0.1,
    max_retries: int = 3,
    timeout: float = 60.0,
) -> ChatGoogleGenerativeAI:
    """Create a configured ChatGoogleGenerativeAI instance for factual RAG."""
    resolved_key = (api_key if api_key is not None else CONFIG.get_gemini_api_key()).strip()
    if resolved_key in _PLACEHOLDER_KEYS:
        raise MissingAPIKeyError(
            "Gemini API key is missing. Add `GEMINI_API_KEY` to `.env` or `.streamlit/secrets.toml`."
        )

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=resolved_key,
        temperature=temperature,
        max_retries=max_retries,
        timeout=timeout,
    )


def classify_llm_error(exc: Exception) -> LLMClientError:
    """Convert raw Gemini / HTTP exceptions into safe, actionable LLMClientError subclasses."""
    if isinstance(exc, LLMClientError):
        return exc

    msg = str(exc)
    lower = msg.lower()

    if any(
        token in lower
        for token in (
            "api_key_invalid",
            "api key not valid",
            "invalid api key",
            "unauthenticated",
            "permission_denied",
            "permission denied",
            "401",
            "403",
        )
    ):
        return InvalidAPIKeyError(
            "Gemini rejected the API key. Verify `GEMINI_API_KEY` in `.env` or `.streamlit/secrets.toml`."
        )

    if any(token in lower for token in ("429", "resource_exhausted", "rate limit", "quota")):
        return RateLimitExceededError(
            "Gemini API rate limit or quota exceeded. Please wait a moment and try again."
        )

    if any(
        token in lower
        for token in ("404", "not_found", "model not found", "is not found", "not supported for")
    ):
        return ModelUnavailableError(
            f"Configured Gemini model (`{CONFIG.gemini_model_name}`) is unavailable or unsupported."
        )

    if any(
        token in lower
        for token in (
            "timeout",
            "timed out",
            "deadline_exceeded",
            "deadline exceeded",
            "connecterror",
            "connection error",
            "name or service not known",
            "failed to resolve",
            "network",
            "high demand",
            "503",
            "504",
            "unavailable",
        )
    ):
        return LLMNetworkError(
            "Unable to reach the Gemini API due to a network timeout or temporary high demand. Please try again."
        )

    return LLMClientError(f"Gemini request failed: {msg}")


def _extract_text_content(content: Any) -> str:
    """Normalize string or multi-part block content returned by LangChain chat models."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content or "").strip()


def invoke_chat_model(llm: BaseChatModel | Any, messages: list[BaseMessage]) -> str:
    """Invoke a chat model with normalized error handling and text extraction."""
    try:
        response = llm.invoke(messages)
    except Exception as exc:
        raise classify_llm_error(exc) from exc

    raw_content = getattr(response, "content", response)
    text = _extract_text_content(raw_content)
    if not text:
        raise LLMClientError("Gemini returned an empty response.")
    return text
