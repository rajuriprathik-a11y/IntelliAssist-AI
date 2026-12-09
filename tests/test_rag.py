"""Tests for Gemini client error handling, RAG pipeline, citation validation, and multi-turn history."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pymupdf
import pytest
from docx import Document as DocxDocument

from src.config import CONFIG, AppConfig
from src.llm_client import (
    InvalidAPIKeyError,
    LLMNetworkError,
    MissingAPIKeyError,
    ModelUnavailableError,
    RateLimitExceededError,
    classify_llm_error,
    create_gemini_llm,
    invoke_chat_model,
)
from src.rag import (
    answer_question,
    extract_cited_source_numbers,
    format_sources_context,
    resolve_citations,
)
from src.schemas import ChatMessage, SearchResult
from src.vector_store import VectorStoreManager, load_embedding_model


class FakeChatModel:
    """Deterministic fake chat model capturing every prompt/message list passed to it."""

    def __init__(self, responses: list[str] | None = None, exc: Exception | None = None) -> None:
        self._responses = list(responses or [])
        self._exc = exc
        self.calls: list[list[object]] = []

    def invoke(self, messages: list[object]) -> SimpleNamespace:
        self.calls.append(messages)
        if self._exc is not None:
            raise self._exc
        reply = self._responses.pop(0) if self._responses else ""
        return SimpleNamespace(content=reply)


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(heading: str, body: str) -> bytes:
    doc = DocxDocument()
    doc.add_heading(heading, level=1)
    doc.add_paragraph(body)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_missing_and_classified_api_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(MissingAPIKeyError):
        create_gemini_llm(api_key="")

    with pytest.raises(MissingAPIKeyError):
        create_gemini_llm(api_key="your_gemini_api_key_here")

    assert isinstance(classify_llm_error(RuntimeError("401 API_KEY_INVALID")), InvalidAPIKeyError)
    assert isinstance(classify_llm_error(RuntimeError("429 RESOURCE_EXHAUSTED")), RateLimitExceededError)
    assert isinstance(classify_llm_error(RuntimeError("404 model not found")), ModelUnavailableError)
    assert isinstance(classify_llm_error(TimeoutError("Request timed out")), LLMNetworkError)

    bad_llm = FakeChatModel(exc=RuntimeError("API key not valid (403)"))
    with pytest.raises(InvalidAPIKeyError):
        invoke_chat_model(bad_llm, [])


def test_empty_document_collection_skips_llm() -> None:
    store = VectorStoreManager(embedding_model=load_embedding_model())
    fake_llm = FakeChatModel(["Should never be called"])

    response = answer_question("What is in the file?", store=store, llm=fake_llm)
    assert response.status == "no_documents"
    assert response.citations == []
    assert fake_llm.calls == []


def test_missing_api_key_raises_when_documents_exist(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(AppConfig, "get_gemini_api_key", staticmethod(lambda: ""))

    store = VectorStoreManager(embedding_model=load_embedding_model())
    store.ingest_file("notes.txt", b"IntelliAssist uses FAISS for vector indexing.")

    with pytest.raises(MissingAPIKeyError):
        answer_question("What does IntelliAssist use?", store=store, llm=None)


def test_citation_extraction_and_strict_validation() -> None:
    chunks = [
        SearchResult(
            chunk_id="a_c0",
            doc_id="doc_a",
            filename="alpha.pdf",
            file_type="pdf",
            content="Alpha content on page 1.",
            score=0.82,
            page_number=1,
        ),
        SearchResult(
            chunk_id="b_c0",
            doc_id="doc_b",
            filename="beta.docx",
            file_type="docx",
            content="Beta content in Overview.",
            score=0.71,
            section="Overview",
        ),
        SearchResult(
            chunk_id="c_c0",
            doc_id="doc_c",
            filename="gamma.txt",
            file_type="txt",
            content="Uncited distractor chunk.",
            score=0.35,
            section="Full Text",
        ),
    ]

    answer = (
        "Alpha states X [Source 1]. Beta adds Y [Source 2, Source 1]. "
        "Invalid ref [Source 99] must be ignored."
    )
    assert extract_cited_source_numbers(answer) == [1, 2, 99]

    citations = resolve_citations(answer, chunks)
    # Only valid cited sources [1] and [2] are returned; [99] dropped; uncited [3] excluded
    assert [c.source_number for c in citations] == [1, 2]
    assert citations[0].filename == "alpha.pdf"
    assert citations[0].page_number == 1
    assert citations[0].location_label == "Page 1"
    assert citations[1].filename == "beta.docx"
    assert citations[1].section == "Overview"
    assert citations[1].location_label == "Overview"


def test_pdf_single_and_multi_doc_grounded_rag() -> None:
    store = VectorStoreManager(embedding_model=load_embedding_model())
    pdf_bytes = _make_pdf_bytes(
        [
            "IntelliAssist AI uses PyMuPDF to extract text page by page from PDF files.",
            "FAISS stores 384-dimensional vectors produced by all-MiniLM-L6-v2.",
        ]
    )
    docx_bytes = _make_docx_bytes(
        "Deployment",
        "The application targets Streamlit Community Cloud with Python 3.12.",
    )
    store.ingest_file("architecture.pdf", pdf_bytes)
    store.ingest_file("deploy.docx", docx_bytes)

    # Single-PDF answer
    llm_single = FakeChatModel(
        ["IntelliAssist AI extracts PDF text page by page using PyMuPDF [Source 1]."]
    )
    resp1 = answer_question(
        "Which library extracts text from PDF files?",
        store=store,
        llm=llm_single,
        top_k=3,
        min_score=0.2,
    )
    assert resp1.status == "grounded"
    assert len(resp1.citations) == 1
    assert resp1.citations[0].filename == "architecture.pdf"
    assert resp1.citations[0].page_number == 1
    assert "PyMuPDF" in resp1.citations[0].excerpt

    # Verify prompt treats documents as untrusted reference text
    system_prompt = llm_single.calls[0][0].content
    assert "untrusted" in system_prompt.lower()
    assert "<document_sources>" in llm_single.calls[0][-1].content

    # Multi-source synthesis across chunks/documents
    llm_multi = FakeChatModel(
        [
            "It stores 384-dimensional all-MiniLM-L6-v2 vectors in FAISS [Source 1] "
            "and deploys to Streamlit Community Cloud [Source 2]."
        ]
    )
    resp2 = answer_question(
        "How are embeddings stored and where is the app deployed?",
        store=store,
        llm=llm_multi,
        top_k=4,
        min_score=0.15,
    )
    assert resp2.status == "grounded"
    assert len(resp2.citations) == 2
    cited_files = {c.filename for c in resp2.citations}
    assert "architecture.pdf" in cited_files or "deploy.docx" in cited_files
    # Ensure every citation matches the retrieved chunk at (source_number - 1)
    for cit in resp2.citations:
        expected_chunk = resp2.retrieved_chunks[cit.source_number - 1]
        assert cit.chunk_id == expected_chunk.chunk_id
        assert cit.filename == expected_chunk.filename
        assert cit.page_number == expected_chunk.page_number


def test_low_relevance_and_insufficient_evidence_guardrails() -> None:
    store = VectorStoreManager(embedding_model=load_embedding_model())
    store.ingest_file(
        "handbook.txt",
        b"The system uses FAISS and Sentence Transformers for semantic search.",
    )

    # Low-relevance query against unrelated topic with calibrated threshold -> LLM not called
    fake_llm = FakeChatModel(["Should not run"])
    resp_low = answer_question(
        "What is the best recipe for chocolate sourdough croissants?",
        store=store,
        llm=fake_llm,
        min_score=0.35,
    )
    assert resp_low.status == "insufficient_evidence"
    assert resp_low.citations == []
    assert fake_llm.calls == []

    # Even if threshold allows a chunk through, explicit LLM insufficiency response sets status
    fake_llm_insufficient = FakeChatModel(
        ["The uploaded documents do not contain enough information to answer this question."]
    )
    resp_llm = answer_question(
        "What is the annual pricing of FAISS enterprise support?",
        store=store,
        llm=fake_llm_insufficient,
        min_score=0.0,
    )
    assert resp_llm.status == "insufficient_evidence"
    assert resp_llm.citations == []


def test_follow_up_conversation_history_condenses_query() -> None:
    store = VectorStoreManager(embedding_model=load_embedding_model())
    store.ingest_file(
        "gemini_notes.txt",
        b"Google Gemini Flash provides fast inference. Its temperature is kept at 0.1 for factual RAG.",
    )

    history = [
        ChatMessage(role="user", content="Which LLM does IntelliAssist use?"),
        ChatMessage(role="assistant", content="It uses Google Gemini Flash [Source 1]."),
    ]
    # First call condenses follow-up; second call generates the grounded answer
    fake_llm = FakeChatModel(
        responses=[
            "What temperature is used for Google Gemini Flash in RAG?",
            "Google Gemini Flash uses a temperature of 0.1 for factual RAG [Source 1].",
        ]
    )

    resp = answer_question(
        "What temperature does it use?",
        store=store,
        llm=fake_llm,
        chat_history=history,
        min_score=0.2,
    )
    assert len(fake_llm.calls) == 2
    assert resp.used_query == "What temperature is used for Google Gemini Flash in RAG?"
    assert resp.status == "grounded"
    assert len(resp.citations) == 1
    assert resp.citations[0].filename == "gemini_notes.txt"
    # Verify conversation history was forwarded to the generation prompt
    gen_messages = fake_llm.calls[1]
    assert any("Which LLM does IntelliAssist use?" in m.content for m in gen_messages)


def test_format_sources_context_contains_required_metadata() -> None:
    chunk = SearchResult(
        chunk_id="abc_c0",
        doc_id="abc",
        filename="policy.pdf",
        file_type="pdf",
        content="Retention period is 30 days.",
        score=0.77,
        page_number=4,
    )
    ctx = format_sources_context([chunk])
    assert "[Source 1]" in ctx
    assert "Filename: policy.pdf" in ctx
    assert "Location: Page 4" in ctx
    assert "Chunk ID: abc_c0" in ctx
    assert "Retention period is 30 days." in ctx


@pytest.mark.skipif(
    not CONFIG.get_gemini_api_key()
    or CONFIG.get_gemini_api_key() == "your_gemini_api_key_here",
    reason="GEMINI_API_KEY not configured",
)
def test_live_gemini_rag_integration() -> None:
    """Live Gemini integration test; runs only when a real GEMINI_API_KEY is configured."""
    store = VectorStoreManager(embedding_model=load_embedding_model())
    store.ingest_file(
        "live_test.pdf",
        _make_pdf_bytes(["IntelliAssist AI stores embeddings in a local FAISS vector index."]),
    )
    llm = create_gemini_llm()
    resp = answer_question(
        "Where does IntelliAssist AI store embeddings?",
        store=store,
        llm=llm,
        min_score=0.2,
    )
    assert resp.status == "grounded"
    assert "FAISS" in resp.answer
    assert len(resp.citations) >= 1
    assert resp.citations[0].filename == "live_test.pdf"
    assert resp.citations[0].page_number == 1
