"""Unit and integration tests for embeddings, FAISS storage, deduplication, and search."""

from __future__ import annotations

import math

import pymupdf
from langchain_core.embeddings import Embeddings

from src.vector_store import VectorStoreManager, load_embedding_model


class KeywordToyEmbeddings(Embeddings):
    """Deterministic unit-normalized 4D embeddings for fast offline unit testing."""

    KEYWORDS = ("faiss", "pdf", "python", "gemini")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        lower = text.lower()
        vec = [1.0 if kw in lower else 0.05 for kw in self.KEYWORDS]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_ingest_deduplication_and_multi_doc_management() -> None:
    store = VectorStoreManager(embedding_model=KeywordToyEmbeddings())

    doc1_bytes = b"FAISS is a vector similarity search library."
    rec1, dup1 = store.ingest_file("vectors.txt", doc1_bytes)
    assert dup1 is False
    assert rec1.chunk_count >= 1
    assert store.total_chunks == rec1.chunk_count

    # Same content under a different filename must still be flagged as duplicate
    rec_dup, dup2 = store.ingest_file("vectors_copy.txt", doc1_bytes)
    assert dup2 is True
    assert rec_dup.doc_id == rec1.doc_id
    assert len(store.documents) == 1

    # Add second distinct document
    doc2_bytes = _make_pdf_bytes("Python powers the Streamlit backend.")
    rec2, dup3 = store.ingest_file("backend.pdf", doc2_bytes)
    assert dup3 is False
    assert len(store.documents) == 2

    # Filtered search restricts hits to selected doc_id
    filtered = store.search("FAISS vector search", top_k=5, doc_ids=[rec2.doc_id])
    assert len(filtered) == 1
    assert filtered[0].doc_id == rec2.doc_id
    assert filtered[0].page_number == 1

    # Remove first document and verify index rebuilds cleanly
    assert store.remove_document(rec1.doc_id) is True
    assert len(store.documents) == 1
    remaining_hits = store.search("Python backend", top_k=5)
    assert all(hit.doc_id == rec2.doc_id for hit in remaining_hits)

    store.clear()
    assert len(store.documents) == 0
    assert store.total_chunks == 0
    assert store.search("anything") == []


def test_real_minilm_semantic_search() -> None:
    """Integration test using all-MiniLM-L6-v2 and FAISS on distinct topics."""
    embeddings = load_embedding_model()
    store = VectorStoreManager(embedding_model=embeddings)

    store.ingest_file(
        "rag_guide.txt",
        b"Retrieval-Augmented Generation combines vector search with a language model to ground answers.",
    )
    store.ingest_file(
        "cooking_notes.txt",
        b"To make sourdough bread, ferment flour and water with a wild yeast starter overnight.",
    )

    hits = store.search("How does RAG ground LLM responses using embeddings?", top_k=2)
    assert len(hits) == 2
    assert hits[0].filename == "rag_guide.txt"
    assert hits[0].score > hits[1].score
    assert hits[0].location_label == "Full Text"
