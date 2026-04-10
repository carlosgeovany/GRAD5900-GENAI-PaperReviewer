from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Tuple

import fitz
from docx import Document


@dataclass
class ParsedDocument:
    file_name: str
    file_type: str
    text: str


def _parse_pdf(file_bytes: bytes) -> str:
    text_parts = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            text_parts.append(page.get_text("text"))
    return "\n".join(text_parts).strip()


def _parse_docx(file_bytes: bytes) -> str:
    document = Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in document.paragraphs).strip()


def _parse_txt(file_bytes: bytes) -> str:
    try:
        return file_bytes.decode("utf-8").strip()
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1", errors="ignore").strip()


def parse_uploaded_file(file_name: str, file_bytes: bytes) -> ParsedDocument:
    suffix = file_name.lower().rsplit(".", 1)[-1] if "." in file_name else ""

    if suffix == "pdf":
        text = _parse_pdf(file_bytes)
    elif suffix == "docx":
        text = _parse_docx(file_bytes)
    elif suffix == "txt":
        text = _parse_txt(file_bytes)
    else:
        raise ValueError("Unsupported file type. Use PDF, DOCX, or TXT.")

    if not text:
        raise ValueError("No text extracted from the uploaded file.")

    return ParsedDocument(file_name=file_name, file_type=suffix, text=text)


def truncate_for_display(text: str, max_chars: int = 3000) -> Tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars] + "\n\n...[truncated]...", True
