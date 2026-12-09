"""Unit and integration tests for document summarisation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.config import CONFIG, AppConfig
from src.llm_client import MissingAPIKeyError
from src.summarizer import SUMMARY_FORMATS, build_chunk_batches, summarize_documents
from src.vector_store import VectorStoreManager, load_embedding_model


class FakeSummaryLLM:
    """Fake chat model recording map/reduce/single-pass summarisation calls."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[list[object]] = []

    def invoke(self, messages: list[object]) -> SimpleNamespace:
        self.calls.append(messages)
        text = self._responses.pop(0) if self._responses else "Synthesized summary with key conclusions."
        return SimpleNamespace(content=text)


def test_single_and_multi_document_summarisation_formats() -> None:
    store = VectorStoreManager(embedding_model=load_embedding_model())
    rec1, _ = store.ingest_file(
        "architecture.txt",
        b"IntelliAssist uses FAISS and all-MiniLM-L6-v2 for semantic retrieval. Conclusion: fast local search.",
    )
    rec2, _ = store.ingest_file(
        "deployment.txt",
        b"Streamlit Community Cloud hosts the web interface. Conclusion: simple deployment.",
    )

    for fmt in SUMMARY_FORMATS:
        fake_llm = FakeSummaryLLM([f"{fmt} output covering topics and conclusions."])
        result = summarize_documents(
            store=store,
            llm=fake_llm,
            doc_ids=[rec1.doc_id],
            summary_format=fmt,
        )
        assert result.summary_format == fmt
        assert result.included_documents == ["architecture.txt"]
        assert result.used_chunked_synthesis is False
        assert result.total_chunks_used == rec1.chunk_count
        assert len(fake_llm.calls) == 1
        system_prompt = fake_llm.calls[0][0].content
        assert "untrusted" in system_prompt.lower()

    # All uploaded documents together
    fake_all = FakeSummaryLLM(["Combined summary across both documents."])
    all_result = summarize_documents(
        store=store,
        llm=fake_all,
        doc_ids=None,
        summary_format="Key Points",
    )
    assert all_result.included_documents == ["architecture.txt", "deployment.txt"]
    assert all_result.total_chunks_used == rec1.chunk_count + rec2.chunk_count
    assert "architecture.txt" in fake_all.calls[0][1].content
    assert "deployment.txt" in fake_all.calls[0][1].content


def test_long_document_triggers_chunked_map_reduce_synthesis() -> None:
    store = VectorStoreManager(embedding_model=load_embedding_model())
    long_text = "\n\n".join(
        f"Section {i}: IntelliAssist processes document section {i} with reliable metadata."
        for i in range(1, 25)
    )
    store.ingest_file("long_report.txt", long_text.encode("utf-8"), chunk_size=220, chunk_overlap=20)

    chunks = store.get_chunks()
    batches = build_chunk_batches(chunks, max_batch_chars=450)
    assert len(batches) > 2

    responses = [f"Part summary {i}" for i in range(len(batches))] + [
        "Final Detailed Summary combining all intermediate parts and conclusions."
    ]
    fake_llm = FakeSummaryLLM(responses=responses)

    result = summarize_documents(
        store=store,
        llm=fake_llm,
        summary_format="Detailed Summary",
        max_batch_chars=450,
    )
    assert result.used_chunked_synthesis is True
    assert result.included_documents == ["long_report.txt"]
    assert len(fake_llm.calls) == len(batches) + 1
    assert "Final Detailed Summary" in result.summary


def test_summarizer_error_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(AppConfig, "get_gemini_api_key", staticmethod(lambda: ""))

    empty_store = VectorStoreManager(embedding_model=load_embedding_model())
    with pytest.raises(ValueError, match="No indexed documents"):
        summarize_documents(empty_store, llm=FakeSummaryLLM())

    empty_store.ingest_file("doc.txt", b"Sample content for missing API key test.")
    with pytest.raises(MissingAPIKeyError):
        summarize_documents(empty_store, llm=None)


@pytest.mark.skipif(
    not CONFIG.get_gemini_api_key()
    or CONFIG.get_gemini_api_key() == "your_gemini_api_key_here",
    reason="GEMINI_API_KEY not configured",
)
def test_live_gemini_summarisation() -> None:
    store = VectorStoreManager(embedding_model=load_embedding_model())
    store.ingest_file(
        "brief.txt",
        b"IntelliAssist AI combines PyMuPDF, all-MiniLM-L6-v2, FAISS, and Gemini Flash to answer questions with citations.",
    )
    result = summarize_documents(store=store, summary_format="Executive Summary")
    assert result.included_documents == ["brief.txt"]
    assert len(result.summary.strip()) > 20
