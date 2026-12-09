"""Document text extraction, cleaning, and overlapping chunking for PDF, TXT, and DOCX."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CONFIG
from src.schemas import ExtractedSegment


class DocumentIngestionError(ValueError):
    """Base error raised when a document cannot be ingested."""


class UnsupportedFileError(DocumentIngestionError):
    """Raised when the uploaded file extension is not supported."""


class EmptyDocumentError(DocumentIngestionError):
    """Raised when a file is empty or yields no extractable text."""


class CorruptDocumentError(DocumentIngestionError):
    """Raised when a file cannot be parsed or is password-protected."""


class FileSizeLimitError(DocumentIngestionError):
    """Raised when a file exceeds the configured maximum upload size."""


def compute_file_hash(file_bytes: bytes) -> str:
    """Return the SHA-256 hex digest for raw file bytes."""
    return hashlib.sha256(file_bytes).hexdigest()


def clean_text(text: str) -> str:
    """Normalize whitespace and control characters while preserving paragraph breaks."""
    if not text:
        return ""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    # Collapse runs of spaces/tabs on each line without destroying newlines
    cleaned = re.sub(r"[^\S\n]+", " ", cleaned)
    # Strip trailing spaces on individual lines
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    # Limit consecutive blank lines to at most two newlines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def validate_file_input(
    filename: str,
    file_bytes: bytes,
    max_size_mb: int = CONFIG.max_file_size_mb,
) -> str:
    """Validate filename extension, non-empty payload, and size limit. Returns file type."""
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in CONFIG.supported_extensions:
        supported = ", ".join(e.upper() for e in CONFIG.supported_extensions)
        raise UnsupportedFileError(
            f"Unsupported file type '.{ext or 'unknown'}' for '{filename}'. Supported: {supported}."
        )

    if not file_bytes:
        raise EmptyDocumentError(f"File '{filename}' is empty (0 bytes).")

    max_bytes = max_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        size_mb = len(file_bytes) / (1024 * 1024)
        raise FileSizeLimitError(
            f"File '{filename}' ({size_mb:.1f} MB) exceeds the {max_size_mb} MB limit."
        )

    return ext


def _extract_pdf(filename: str, file_bytes: bytes, doc_id: str) -> list[ExtractedSegment]:
    """Extract text page-by-page from a PDF using PyMuPDF."""
    try:
        pdf_doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise CorruptDocumentError(f"Could not open PDF '{filename}': {exc}") from exc

    try:
        if pdf_doc.needs_pass:
            raise CorruptDocumentError(
                f"PDF '{filename}' is password-protected and cannot be read."
            )

        if pdf_doc.page_count == 0:
            raise EmptyDocumentError(f"PDF '{filename}' contains 0 pages.")

        segments: list[ExtractedSegment] = []
        for idx in range(pdf_doc.page_count):
            page = pdf_doc.load_page(idx)
            page_text = clean_text(page.get_text("text"))
            if page_text:
                segments.append(
                    ExtractedSegment(
                        text=page_text,
                        filename=filename,
                        file_type="pdf",
                        doc_id=doc_id,
                        page_number=idx + 1,
                    )
                )
    finally:
        pdf_doc.close()

    if not segments:
        raise EmptyDocumentError(
            f"No extractable text found in PDF '{filename}'. "
            "Scanned or image-only PDFs are not supported without OCR."
        )
    return segments


def _extract_txt(filename: str, file_bytes: bytes, doc_id: str) -> list[ExtractedSegment]:
    """Decode and clean plain text files with common encoding fallbacks."""
    if b"\x00" in file_bytes:
        raise CorruptDocumentError(f"TXT file '{filename}' appears to contain binary data.")

    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise CorruptDocumentError(f"Could not decode text file '{filename}'.")

    cleaned = clean_text(decoded)
    if not cleaned:
        raise EmptyDocumentError(f"Text file '{filename}' contains no readable text.")

    return [
        ExtractedSegment(
            text=cleaned,
            filename=filename,
            file_type="txt",
            doc_id=doc_id,
            section="Full Text",
        )
    ]


def _extract_docx(filename: str, file_bytes: bytes, doc_id: str) -> list[ExtractedSegment]:
    """Extract paragraphs and table rows from a DOCX file, grouped by heading sections."""
    try:
        doc = DocxDocument(io.BytesIO(file_bytes))
    except Exception as exc:
        raise CorruptDocumentError(f"Could not open DOCX '{filename}': {exc}") from exc

    sections: list[tuple[str, list[str]]] = []
    current_section = "Document Body"
    current_lines: list[str] = []

    for para in doc.paragraphs:
        text = clean_text(para.text)
        if not text:
            continue
        style_name = (para.style.name or "") if para.style else ""
        if style_name.startswith("Heading"):
            if current_lines:
                sections.append((current_section, current_lines))
                current_lines = []
            current_section = text
        else:
            current_lines.append(text)

    if current_lines:
        sections.append((current_section, current_lines))

    # Extract table contents so structured DOCX data is searchable
    table_lines: list[str] = []
    for table in doc.tables:
        for row in table.rows:
            cells = [clean_text(cell.text) for cell in row.cells]
            non_empty = [c for c in cells if c]
            if non_empty:
                table_lines.append(" | ".join(non_empty))

    if table_lines:
        sections.append(("Tables", table_lines))

    segments: list[ExtractedSegment] = []
    for section_title, lines in sections:
        joined = clean_text("\n\n".join(lines))
        if joined:
            segments.append(
                ExtractedSegment(
                    text=joined,
                    filename=filename,
                    file_type="docx",
                    doc_id=doc_id,
                    section=section_title,
                )
            )

    if not segments:
        raise EmptyDocumentError(f"DOCX file '{filename}' contains no extractable text.")
    return segments


def extract_segments(filename: str, file_bytes: bytes) -> tuple[str, str, list[ExtractedSegment]]:
    """Validate and extract metadata-tagged text segments from PDF, TXT, or DOCX bytes.

    Returns (doc_id, file_hash, segments).
    """
    file_type = validate_file_input(filename, file_bytes)
    file_hash = compute_file_hash(file_bytes)
    doc_id = file_hash[:12]

    if file_type == "pdf":
        segments = _extract_pdf(filename, file_bytes, doc_id)
    elif file_type == "txt":
        segments = _extract_txt(filename, file_bytes, doc_id)
    elif file_type == "docx":
        segments = _extract_docx(filename, file_bytes, doc_id)
    else:  # Defensive fallback; validate_file_input already checks extensions
        raise UnsupportedFileError(f"Unsupported file type: {file_type}")

    return doc_id, file_hash, segments


def chunk_segments(
    segments: list[ExtractedSegment],
    chunk_size: int = CONFIG.chunk_size,
    chunk_overlap: int = CONFIG.chunk_overlap,
) -> list[Document]:
    """Split extracted segments into overlapping LangChain Documents with rich metadata."""
    if not segments:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Document] = []
    chunk_counter = 0
    for segment in segments:
        pieces = splitter.split_text(segment.text)
        for piece in pieces:
            cleaned_piece = piece.strip()
            if not cleaned_piece:
                continue
            chunk_id = f"{segment.doc_id}_c{chunk_counter}"
            metadata = {
                "chunk_id": chunk_id,
                "doc_id": segment.doc_id,
                "filename": segment.filename,
                "file_type": segment.file_type,
                "page_number": segment.page_number,
                "section": segment.section,
                "chunk_index": chunk_counter,
            }
            chunks.append(Document(page_content=cleaned_piece, metadata=metadata))
            chunk_counter += 1

    return chunks
