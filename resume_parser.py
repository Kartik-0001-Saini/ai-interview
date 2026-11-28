"""Resume text extraction utilities for PDF and DOCX uploads."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Iterable

import pdfplumber
from docx import Document
from docx.opc.exceptions import PackageNotFoundError


class ResumeParseError(Exception):
    """Raised when an uploaded resume cannot be parsed or lacks usable text."""


SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
MIN_TEXT_LENGTH = 50
MAX_TEXT_LENGTH = 30_000


def _clean_text(raw_text: str) -> str:
    """Normalize line endings and collapse excessive blank lines."""
    lines = [line.strip() for line in raw_text.splitlines()]
    cleaned_lines: list[str] = []
    previous_blank = False

    for line in lines:
        if not line:
            if not previous_blank and cleaned_lines:
                cleaned_lines.append("")
            previous_blank = True
        else:
            cleaned_lines.append(line)
            previous_blank = False

    text = "\n".join(cleaned_lines).strip()
    if len(text) > MAX_TEXT_LENGTH:
        text = text[:MAX_TEXT_LENGTH]
    return text


def _extract_pdf_text(file_bytes: bytes) -> str:
    """Extract text from a PDF byte stream using pdfplumber."""
    pages_text: list[str] = []
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            if not pdf.pages:
                raise ResumeParseError("The uploaded PDF contains no pages.")
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages_text.append(page_text)
    except ResumeParseError:
        raise
    except Exception as exc:
        msg = str(exc).lower()
        if "password" in msg or "encrypt" in msg:
            raise ResumeParseError(
                "This PDF is password-protected or encrypted. "
                "Please upload an unlocked PDF."
            ) from exc
        raise ResumeParseError(
            "Could not read the PDF file. It may be corrupted or not a valid PDF."
        ) from exc

    return "\n\n".join(pages_text)


def _iter_docx_table_lines(doc: Document) -> Iterable[str]:
    """Yield unique non-empty lines from DOCX tables (common in two-column resumes)."""
    for table in doc.tables:
        for row in table.rows:
            row_cells: list[str] = []
            seen_cells = set()
            for cell in row.cells:
                # Merged cells repeat the same _tc element; deduplicate by XML node id.
                tc_id = id(cell._tc)
                if tc_id in seen_cells:
                    continue
                seen_cells.add(tc_id)
                cell_text = " ".join(
                    p.text.strip() for p in cell.paragraphs if p.text.strip()
                )
                if cell_text:
                    row_cells.append(cell_text)
            if row_cells:
                yield " | ".join(row_cells)


def _extract_docx_text(file_bytes: bytes) -> str:
    """Extract paragraph and table text from a DOCX byte stream using python-docx."""
    try:
        doc = Document(io.BytesIO(file_bytes))
    except (PackageNotFoundError, zipfile.BadZipFile, KeyError, ValueError) as exc:
        raise ResumeParseError(
            "Could not open the DOCX file. Make sure it is a valid .docx document "
            "(legacy .doc files are not supported)."
        ) from exc
    except Exception as exc:
        raise ResumeParseError(
            "Unexpected error while reading the DOCX file. The file may be corrupted."
        ) from exc

    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    parts.extend(_iter_docx_table_lines(doc))
    return "\n".join(parts)


def extract_resume_text(filename: str, file_bytes: bytes) -> str:
    """Extract and validate text from an uploaded PDF or DOCX resume.

    Args:
        filename: Original uploaded filename including extension.
        file_bytes: Raw binary contents of the uploaded file.

    Returns:
        Cleaned, non-empty extracted resume text.

    Raises:
        ResumeParseError: If the file is empty, unsupported, corrupted, or contains
            insufficient selectable text.
    """
    if not filename:
        raise ResumeParseError("Missing filename for uploaded file.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ResumeParseError(
            f"Unsupported file type '{ext or 'unknown'}'. Please upload a PDF or DOCX file."
        )

    if not file_bytes:
        raise ResumeParseError("The uploaded file is empty (0 bytes).")

    if ext == ".pdf":
        raw_text = _extract_pdf_text(file_bytes)
    else:
        raw_text = _extract_docx_text(file_bytes)

    cleaned = _clean_text(raw_text)
    if len(cleaned) < MIN_TEXT_LENGTH:
        raise ResumeParseError(
            "No readable resume text could be extracted. If this is a scanned or "
            "image-only PDF, please upload a text-based PDF or DOCX file."
        )

    return cleaned
