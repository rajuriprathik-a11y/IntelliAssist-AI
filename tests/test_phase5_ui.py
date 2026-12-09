"""Streamlit AppTest verification for Phase 5: Summarise, Sentiment/Intent badges, and Insights."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from src.config import AppConfig

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class _FakePhase5LLM:
    """Fake LLM supporting both RAG chat (<query_analysis>) and summarisation."""

    def invoke(self, messages: list[object]) -> SimpleNamespace:
        system_text = str(getattr(messages[0], "content", "")).lower()
        if "summarisation" in system_text or "summarise" in system_text:
            return SimpleNamespace(
                content="Executive Summary: IntelliAssist uses FAISS and Gemini. Conclusion: ready for production."
            )
        return SimpleNamespace(
            content=(
                "IntelliAssist stores vectors in FAISS [Source 1].\n"
                '<query_analysis>{"sentiment": "Positive", "sentiment_reason": "Polite tone.", '
                '"intent": "Question", "intent_reason": "Asks about vector storage."}</query_analysis>'
            )
        )


def test_four_tabs_summarise_and_live_insights_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(AppConfig, "get_gemini_api_key", staticmethod(lambda: "dummy-key"))
    monkeypatch.setattr("src.llm_client.create_gemini_llm", lambda **_: _FakePhase5LLM())

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # All four tabs rendered with clean names
    tab_labels = [t.label for t in at.tabs]
    assert tab_labels == ["Chat", "Semantic Search", "Summarise", "Insights"]

    # Initial Insights metrics are zero
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Uploaded Documents"] == "0"
    assert metrics["Indexed Chunks"] == "0"
    assert metrics["Conversation Messages"] == "0"
    assert metrics["Analyzed User Queries"] == "0"

    # Ingest two documents and verify Insights updates
    store = at.session_state["vector_store"]
    rec1, _ = store.ingest_file(
        "doc1.txt",
        b"IntelliAssist stores vectors in FAISS for semantic search.",
    )
    store.ingest_file(
        "doc2.txt",
        b"Streamlit renders the four-tab web application.",
    )
    at.run()

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Uploaded Documents"] == "2"
    assert int(metrics["Indexed Chunks"]) >= 2

    # Send a Chat query -> verify Sentiment & Intent displayed + Insights conversation metrics updated
    at.chat_input[0].set_value("Thanks, where does IntelliAssist store vectors?").run()
    assert not at.exception
    assistant_msgs = [m for m in at.chat_message if m.name == "assistant"]
    assert assistant_msgs
    captions = " ".join(c.value for c in assistant_msgs[-1].caption)
    assert "Positive" in captions
    assert "Question" in captions

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Conversation Messages"] == "2"
    assert metrics["Analyzed User Queries"] == "1"

    # Trigger Summarise tab generation
    summary_btn = [b for b in at.button if b.label == "Generate Summary"][0]
    summary_btn.click().run()
    assert not at.exception
    assert "latest_summary" in at.session_state
    assert "Executive Summary" in at.session_state["latest_summary"].summary

    # Delete one document -> Insights updates
    del_btn = [b for b in at.button if b.key == f"del_{rec1.doc_id}"][0]
    del_btn.click().run()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Uploaded Documents"] == "1"

    # Clear Chat -> Insights conversation metrics reset to 0
    clear_chat_btn = [b for b in at.button if b.label == "Clear Chat"][0]
    clear_chat_btn.click().run()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Conversation Messages"] == "0"
    assert metrics["Analyzed User Queries"] == "0"
