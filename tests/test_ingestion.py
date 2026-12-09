"""Unit tests for document extraction, cleaning, validation, and chunking."""

from __future__ import annotations

import io

import pymupdf
import pytest
from docx import Document as DocxDocument

from src.ingestion import (
    CorruptDocumentError,
    EmptyDocumentError,
    FileSizeLimitError,
    UnsupportedFileError,
    chunk_segments,
    clean_text,
    extract_segments,
    validate_file_input,
)


def _make_pdf_bytes(pages: list[str]) -> bytes:
    """Create an in-memory PDF with the given text per page."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(
    headings_and_paras: list[tuple[str, str]],
    table_rows: list[list[str]] | None = None,
) -> bytes:
    """Create an in-memory DOCX with headings, paragraphs, and an optional table."""
    doc = DocxDocument()
    for style, text in headings_and_paras:
        if style == "Heading 1":
            doc.add_heading(text, level=1)
        else:
            doc.add_paragraph(text)

    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_clean_text_normalizes_whitespace_and_preserves_paragraphs() -> None:
    raw = "Hello   world\r\n\r\n\r\nSecond\t\tparagraph  \x00 "
    assert clean_text(raw) == "Hello world\n\nSecond paragraph"


def test_txt_extraction_utf8_and_latin1_fallback() -> None:
    utf8_bytes = "Line one.\r\n\r\nLine two with café.".encode("utf-8")
    doc_id, file_hash, segments = extract_segments("notes.txt", utf8_bytes)
    assert len(doc_id) == 12
    assert len(file_hash) == 64
    assert len(segments) == 1
    assert segments[0].file_type == "txt"
    assert segments[0].section == "Full Text"
    assert "café" in segments[0].text

    latin1_bytes = "Résumé summary in latin-1: naïve".encode("latin-1")
    _, _, segments_l1 = extract_segments("legacy.txt", latin1_bytes)
    assert "naïve" in segments_l1[0].text


def test_pdf_extraction_preserves_page_numbers() -> None:
    pdf_bytes = _make_pdf_bytes(["First page content.", "Second page details."])
    _, _, segments = extract_segments("report.pdf", pdf_bytes)
    assert len(segments) == 2
    assert segments[0].page_number == 1
    assert "First page content." in segments[0].text
    assert segments[1].page_number == 2
    assert "Second page details." in segments[1].text


def test_docx_extraction_preserves_sections_and_tables() -> None:
    docx_bytes = _make_docx_bytes(
        headings_and_paras=[
            ("Heading 1", "Overview"),
            ("Normal", "IntelliAssist processes uploaded files."),
            ("Heading 1", "Architecture"),
            ("Normal", "FAISS stores sentence embeddings."),
        ],
        table_rows=[["Format", "Library"], ["PDF", "PyMuPDF"]],
    )
    _, _, segments = extract_segments("spec.docx", docx_bytes)
    sections = {seg.section: seg.text for seg in segments}
    assert "Overview" in sections
    assert "IntelliAssist processes uploaded files." in sections["Overview"]
    assert "Architecture" in sections
    assert "FAISS stores sentence embeddings." in sections["Architecture"]
    assert "Tables" in sections
    assert "PDF | PyMuPDF" in sections["Tables"]


def test_validation_and_error_cases() -> None:
    with pytest.raises(UnsupportedFileError):
        validate_file_input("data.csv", b"a,b,c")

    with pytest.raises(EmptyDocumentError):
        validate_file_input("empty.txt", b"")

    with pytest.raises(FileSizeLimitError):
        validate_file_input("big.txt", b"x" * (2 * 1024 * 1024), max_size_mb=1)

    with pytest.raises(CorruptDocumentError):
        extract_segments("bad.pdf", b"not-a-valid-pdf")

    with pytest.raises(CorruptDocumentError):
        extract_segments("bad.docx", b"not-a-valid-docx")

    with pytest.raises(CorruptDocumentError):
        extract_segments("binary.txt", b"abc\x00def")

    blank_pdf = _make_pdf_bytes([""])
    with pytest.raises(EmptyDocumentError):
        extract_segments("scanned.pdf", blank_pdf)


def test_chunk_segments_applies_overlap_and_metadata() -> None:
    long_text = " ".join(f"sentence{i}." for i in range(120))
    _, _, segments = extract_segments("long.txt", long_text.encode("utf-8"))
    chunks = chunk_segments(segments, chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 3
    for idx, chunk in enumerate(chunks):
        assert len(chunk.page_content) <= 200
        assert chunk.metadata["filename"] == "long.txt"
        assert chunk.metadata["file_type"] == "txt"
        assert chunk.metadata["chunk_index"] == idx
        assert chunk.metadata["chunk_id"].endswith(f"_c{idx}")

    # Verify overlap between adjacent chunks
    assert chunks[0].page_content[-20:] in chunks[1].page_content
