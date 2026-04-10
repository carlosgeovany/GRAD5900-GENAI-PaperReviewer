from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List

STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "their",
    "were",
    "which",
    "have",
    "has",
    "been",
    "using",
    "used",
    "study",
    "paper",
    "results",
    "analysis",
    "method",
    "methods",
    "data",
    "our",
    "your",
    "its",
    "are",
    "was",
    "also",
    "more",
    "than",
    "between",
    "these",
    "those",
    "such",
    "can",
    "may",
    "not",
    "new",
    "based",
}


def _extract_title(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines[:20]:
        words = line.split()
        if 4 <= len(words) <= 24 and not line.lower().startswith(("abstract", "keywords", "introduction")):
            return line[:180]
    return "Untitled Manuscript"


def _extract_keywords(text: str, k: int = 7) -> List[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", text.lower())
    filtered = [t for t in tokens if t not in STOPWORDS and not t.isdigit()]
    if not filtered:
        return []
    counts = Counter(filtered)
    return [word for word, _ in counts.most_common(k)]


def build_paper_brief(text: str, page_count: int) -> Dict[str, object]:
    title = _extract_title(text)
    keywords = _extract_keywords(text)

    if keywords:
        topic = f"Research focused on {', '.join(keywords[:3])}."
    else:
        topic = "General academic manuscript; topic could not be confidently extracted."

    return {
        "title": title,
        "topic": topic,
        "page_count": int(max(page_count, 1)),
        "keywords": keywords,
    }
