from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

import requests
from bs4 import BeautifulSoup


KEYWORD_HINTS = (
    "submission",
    "manuscript",
    "word",
    "limit",
    "format",
    "reference",
    "abstract",
    "ethics",
    "figure",
    "table",
    "guideline",
    "author",
)


@dataclass
class JournalRequirements:
    source: str
    text: str
    items: List[str]


def _clean_line(line: str) -> str:
    line = re.sub(r"\s+", " ", line).strip()
    return line


def scrape_journal_requirements(url: str, timeout: int = 20) -> JournalRequirements:
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    collected: List[str] = []

    selectors = ["h1", "h2", "h3", "li", "p"]
    for tag in soup.select(",".join(selectors)):
        line = _clean_line(tag.get_text(" "))
        if not line:
            continue
        lowered = line.lower()
        if any(keyword in lowered for keyword in KEYWORD_HINTS):
            collected.append(line)

    deduped = []
    seen = set()
    for item in collected:
        if item not in seen:
            deduped.append(item)
            seen.add(item)

    text = "\n".join(deduped)
    return JournalRequirements(source=url, text=text, items=deduped)


def parse_manual_requirements(text: str) -> JournalRequirements:
    lines = [_clean_line(line) for line in text.splitlines()]
    filtered = [line for line in lines if len(line) >= 8]
    return JournalRequirements(source="manual", text="\n".join(filtered), items=filtered)


def heuristic_requirement_match(requirements: JournalRequirements, paper_text: str) -> List[dict]:
    paper_lower = paper_text.lower()
    results = []

    for item in requirements.items[:25]:
        tokens = [tok for tok in re.split(r"\W+", item.lower()) if len(tok) > 4]
        if not tokens:
            continue

        matches = sum(1 for token in tokens if token in paper_lower)
        ratio = matches / max(len(tokens), 1)

        if ratio >= 0.6:
            status = "Likely aligned"
        elif ratio >= 0.3:
            status = "Partially aligned"
        else:
            status = "Needs attention"

        results.append(
            {
                "requirement": item,
                "status": status,
                "coverage_ratio": round(ratio, 2),
            }
        )

    return results
