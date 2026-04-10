from __future__ import annotations

from typing import List


def chunk_text(text: str, max_chars: int = 6000, overlap: int = 500) -> List[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: List[str] = []
    start = 0

    while start < len(cleaned):
        end = min(start + max_chars, len(cleaned))
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(end - overlap, 0)

    return chunks
