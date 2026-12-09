"""Shared data schemas for document ingestion, vector indexing, search, and RAG."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ExtractedSegment(BaseModel):
    """A raw text segment extracted from a document with source location metadata."""

    text: str
    filename: str
    file_type: str
    doc_id: str
    page_number: int | None = None
    section: str | None = None


class DocumentRecord(BaseModel):
    """Metadata tracking an uploaded and indexed document."""

    doc_id: str
    filename: str
    file_type: str
    file_hash: str
    size_bytes: int
    segment_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    char_count: int = Field(ge=0)


class SearchResult(BaseModel):
    """A single semantic search hit with similarity score and source metadata."""

    chunk_id: str
    doc_id: str
    filename: str
    file_type: str
    content: str
    score: float
    page_number: int | None = None
    section: str | None = None

    @property
    def location_label(self) -> str:
        """Human-readable source location for UI display."""
        if self.page_number is not None:
            return f"Page {self.page_number}"
        if self.section:
            return self.section
        return "Document Body"


class Citation(BaseModel):
    """Validated source citation linking an answer reference back to a retrieved chunk."""

    source_number: int = Field(ge=1)
    chunk_id: str
    doc_id: str
    filename: str
    file_type: str
    page_number: int | None = None
    section: str | None = None
    location_label: str
    score: float
    excerpt: str


SentimentLabel = Literal["Positive", "Neutral", "Negative", "Urgent"]
IntentLabel = Literal["Question", "Summarisation", "Comparison", "Clarification", "Out-of-Scope"]
SummaryFormat = Literal["Executive Summary", "Key Points", "Detailed Summary"]


class QueryAnalysis(BaseModel):
    """Structured sentiment and intent classification for a user query."""

    sentiment: SentimentLabel = "Neutral"
    sentiment_reason: str
    intent: IntentLabel = "Question"
    intent_reason: str
    source: Literal["llm", "fallback"] = "llm"


class ChatMessage(BaseModel):
    """A single turn stored in session conversation history."""

    role: Literal["user", "assistant"]
    content: str
    citations: list[Citation] = Field(default_factory=list)
    used_query: str | None = None
    status: Literal["grounded", "no_documents", "insufficient_evidence", "error"] = "grounded"
    analysis: QueryAnalysis | None = None


class RAGResponse(BaseModel):
    """Output returned by the RAG pipeline for a user question."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    used_query: str
    retrieved_chunks: list[SearchResult] = Field(default_factory=list)
    status: Literal["grounded", "no_documents", "insufficient_evidence"] = "grounded"
    analysis: QueryAnalysis | None = None


class SummaryResult(BaseModel):
    """Output returned by the document summarisation service."""

    summary: str
    summary_format: SummaryFormat
    included_documents: list[str]
    total_chunks_used: int = Field(ge=0)
    used_chunked_synthesis: bool = False
