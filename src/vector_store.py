"""Embedding generation, FAISS vector indexing, deduplication, and semantic search."""

from __future__ import annotations

from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import CONFIG
from src.ingestion import chunk_segments, compute_file_hash, extract_segments
from src.schemas import DocumentRecord, SearchResult


@lru_cache(maxsize=2)
def load_embedding_model(model_name: str = CONFIG.embedding_model_name) -> HuggingFaceEmbeddings:
    """Load and cache the Hugging Face Sentence Transformer embedding model.

    Attempts local cache first to avoid unnecessary network retries on startup,
    falling back to downloading from Hugging Face Hub if not yet cached.
    """
    try:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu", "local_files_only": True},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )


def _squared_l2_to_cosine(distance: float) -> float:
    """Convert squared L2 distance on unit-normalized vectors into cosine similarity in [0, 1]."""
    similarity = 1.0 - (float(distance) / 2.0)
    return max(0.0, min(1.0, similarity))


class VectorStoreManager:
    """Manages multi-document FAISS indexing, deduplication, and semantic search."""

    def __init__(self, embedding_model: Embeddings | None = None) -> None:
        self._embeddings: Embeddings = embedding_model or load_embedding_model()
        self._index: FAISS | None = None
        self._documents: dict[str, DocumentRecord] = {}
        self._doc_chunks: dict[str, list[Document]] = {}

    @property
    def documents(self) -> list[DocumentRecord]:
        """Return all indexed documents in upload order."""
        return list(self._documents.values())

    @property
    def total_chunks(self) -> int:
        """Return total number of indexed chunks across all documents."""
        return sum(doc.chunk_count for doc in self._documents.values())

    def get_documents(self, doc_ids: list[str] | None = None) -> list[DocumentRecord]:
        """Return indexed document records, optionally filtered by doc_ids."""
        if doc_ids is None:
            return list(self._documents.values())
        allowed = set(doc_ids)
        return [doc for doc_id, doc in self._documents.items() if doc_id in allowed]

    def get_chunks(self, doc_ids: list[str] | None = None) -> list[Document]:
        """Return stored LangChain chunks in document order, optionally filtered by doc_ids."""
        target_ids = list(self._documents.keys()) if doc_ids is None else doc_ids
        chunks: list[Document] = []
        for doc_id in target_ids:
            if doc_id in self._doc_chunks:
                chunks.extend(self._doc_chunks[doc_id])
        return chunks

    def has_hash(self, file_hash: str) -> DocumentRecord | None:
        """Return the existing DocumentRecord if a file with this SHA-256 hash is indexed."""
        for record in self._documents.values():
            if record.file_hash == file_hash:
                return record
        return None

    def ingest_file(
        self,
        filename: str,
        file_bytes: bytes,
        chunk_size: int = CONFIG.chunk_size,
        chunk_overlap: int = CONFIG.chunk_overlap,
    ) -> tuple[DocumentRecord, bool]:
        """Extract, chunk, embed, and index a file.

        Returns (DocumentRecord, is_duplicate). Duplicate files are detected by SHA-256 hash
        before re-embedding and are not added twice.
        """
        file_hash = compute_file_hash(file_bytes)
        existing = self.has_hash(file_hash)
        if existing is not None:
            return existing, True

        doc_id, _, segments = extract_segments(filename, file_bytes)
        chunks = chunk_segments(segments, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            raise ValueError(f"Document '{filename}' produced 0 chunks after processing.")

        if self._index is None:
            self._index = FAISS.from_documents(chunks, self._embeddings)
        else:
            self._index.add_documents(chunks)

        char_count = sum(len(seg.text) for seg in segments)
        record = DocumentRecord(
            doc_id=doc_id,
            filename=filename,
            file_type=segments[0].file_type,
            file_hash=file_hash,
            size_bytes=len(file_bytes),
            segment_count=len(segments),
            chunk_count=len(chunks),
            char_count=char_count,
        )
        self._documents[doc_id] = record
        self._doc_chunks[doc_id] = chunks
        return record, False

    def remove_document(self, doc_id: str) -> bool:
        """Remove a document and rebuild the FAISS index from remaining chunks."""
        if doc_id not in self._documents:
            return False

        del self._documents[doc_id]
        del self._doc_chunks[doc_id]

        remaining_chunks = [
            chunk for chunks in self._doc_chunks.values() for chunk in chunks
        ]
        if remaining_chunks:
            self._index = FAISS.from_documents(remaining_chunks, self._embeddings)
        else:
            self._index = None
        return True

    def clear(self) -> None:
        """Remove all indexed documents and reset the FAISS store."""
        self._index = None
        self._documents.clear()
        self._doc_chunks.clear()

    def search(
        self,
        query: str,
        top_k: int = CONFIG.default_top_k,
        min_score: float = 0.0,
        doc_ids: list[str] | None = None,
    ) -> list[SearchResult]:
        """Run semantic similarity search across indexed documents."""
        cleaned_query = query.strip()
        if not cleaned_query or self._index is None or self.total_chunks == 0:
            return []

        allowed_ids = set(doc_ids) if doc_ids else None
        # Fetch extra candidates when filtering by specific documents
        candidate_k = self.total_chunks if allowed_ids else min(top_k, self.total_chunks)
        raw_hits = self._index.similarity_search_with_score(cleaned_query, k=candidate_k)

        results: list[SearchResult] = []
        for doc, raw_distance in raw_hits:
            meta = doc.metadata
            hit_doc_id = meta.get("doc_id", "")
            if allowed_ids is not None and hit_doc_id not in allowed_ids:
                continue

            score = _squared_l2_to_cosine(raw_distance)
            if score < min_score:
                continue

            results.append(
                SearchResult(
                    chunk_id=meta.get("chunk_id", ""),
                    doc_id=hit_doc_id,
                    filename=meta.get("filename", "Unknown"),
                    file_type=meta.get("file_type", ""),
                    content=doc.page_content,
                    score=round(score, 4),
                    page_number=meta.get("page_number"),
                    section=meta.get("section"),
                )
            )
            if len(results) >= top_k:
                break

        return results
