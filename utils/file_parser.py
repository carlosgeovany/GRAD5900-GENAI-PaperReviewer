from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Tuple

import fitz
from docx import Document


@dataclass
class ParsedDocument:
    file_name: str
    file_type: str
    text: str
    page_count: int


def _parse_docx(file_bytes: bytes) -> str:
    document = Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in document.paragraphs).strip()


def _parse_txt(file_bytes: bytes) -> str:
    try:
        return file_bytes.decode("utf-8").strip()
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1", errors="ignore").strip()


def _estimate_pages_from_text(text: str, words_per_page: int = 500) -> int:
    words = max(len(text.split()), 1)
    return max(1, math.ceil(words / words_per_page))


def parse_uploaded_file(file_name: str, file_bytes: bytes) -> ParsedDocument:
    suffix = file_name.lower().rsplit(".", 1)[-1] if "." in file_name else ""

    if suffix == "pdf":
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            page_count = max(len(doc), 1)
            text = "\n".join(page.get_text("text") for page in doc).strip()
    elif suffix == "docx":
        text = _parse_docx(file_bytes)
        page_count = _estimate_pages_from_text(text)
    elif suffix == "txt":
        text = _parse_txt(file_bytes)
        page_count = _estimate_pages_from_text(text)
    else:
        raise ValueError("Unsupported file type. Use PDF, DOCX, or TXT.")

    if not text:
        raise ValueError("No text extracted from the uploaded file.")

    return ParsedDocument(file_name=file_name, file_type=suffix, text=text, page_count=page_count)


def truncate_for_display(text: str, max_chars: int = 3000) -> Tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars] + "\n\n...[truncated]...", True
