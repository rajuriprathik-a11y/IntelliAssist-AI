"""Streamlit AppTest verification for the Chat tab, citations, and history controls."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from src.config import AppConfig

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class _FakeStreamlitLLM:
    """Minimal fake chat model for deterministic Streamlit UI tests."""

    def invoke(self, messages: list[object]) -> SimpleNamespace:
        return SimpleNamespace(
            content="IntelliAssist uses FAISS for vector storage [Source 1]."
        )


def test_chat_tab_empty_documents_and_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(AppConfig, "get_gemini_api_key", staticmethod(lambda: ""))

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # Submitting a question with 0 documents should give a friendly no-documents response
    at.chat_input[0].set_value("What is in the docs?").run()
    assert not at.exception
    assistant_msgs = [m for m in at.chat_message if m.name == "assistant"]
    assert assistant_msgs
    assert "No documents are currently indexed" in assistant_msgs[-1].markdown[0].value

    # Clear Chat resets conversation history
    clear_btn = [b for b in at.button if b.label == "Clear Chat"][0]
    clear_btn.click().run()
    assert len(at.chat_message) == 0


def test_chat_tab_renders_grounded_answer_and_citation_cards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(AppConfig, "get_gemini_api_key", staticmethod(lambda: "dummy-key"))
    monkeypatch.setattr("src.llm_client.create_gemini_llm", lambda **_: _FakeStreamlitLLM())

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    # Ingest a sample document directly into the session VectorStoreManager
    at.session_state["vector_store"].ingest_file(
        "system_design.txt",
        b"IntelliAssist uses FAISS for fast vector storage and similarity search.",
    )
    at.run()

    at.chat_input[0].set_value("What does IntelliAssist use for vector storage?").run()
    assert not at.exception

    assistant_msgs = [m for m in at.chat_message if m.name == "assistant"]
    assert assistant_msgs
    assert "FAISS" in assistant_msgs[-1].markdown[0].value

    # Verify citation expander & metadata card rendered
    expanders = assistant_msgs[-1].expander
    assert len(expanders) == 1
    assert "Source Citations (1)" in expanders[0].label
    assert "system_design.txt" in expanders[0].markdown[0].value
