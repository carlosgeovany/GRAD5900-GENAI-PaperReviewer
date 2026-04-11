from __future__ import annotations

import json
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


def _dedupe_items(items: List[str]) -> List[str]:
    deduped: List[str] = []
    seen = set()
    for item in items:
        cleaned = _clean_line(item)
        if cleaned and cleaned not in seen:
            deduped.append(cleaned)
            seen.add(cleaned)
    return deduped


def _is_actionable_requirement(line: str) -> bool:
    lowered = line.lower().strip()

    if _looks_like_heading(line):
        return False

    action_markers = (
        "must",
        "should",
        "required",
        "do not",
        "don't",
        "submit",
        "include",
        "provide",
        "use",
        "limit",
        "maximum",
        "minimum",
        "font",
        "margin",
        "citation",
        "reference",
        "abstract",
        "word",
        "page",
        "file",
    )
    if any(marker in lowered for marker in action_markers):
        return True
    return bool(re.search(r"\b\d+(\.\d+)?\s*(word|page|inch|cm|pt|mb|kb)\b", lowered))


def _looks_like_heading(line: str) -> bool:
    lowered = line.lower()
    heading_markers = (
        "requirements",
        "requirement",
        "guidelines",
        "guideline",
        "preparation",
        "instructions",
        "instruction",
        "overview",
        "policy",
    )

    is_short_heading = len(line.split()) <= 6 and bool(re.fullmatch(r"[A-Za-z0-9\s\-&/:\(\)]+", line))
    has_heading_word = any(marker in lowered for marker in heading_markers)
    has_sentence_punctuation = bool(re.search(r"[.;!?]", line))

    return is_short_heading and has_heading_word and not has_sentence_punctuation


def _heuristic_requirement_filter(items: List[str], max_items: int = 25) -> List[str]:
    filtered: List[str] = []
    for item in items:
        line = _clean_line(item)
        if len(line) < 12:
            continue
        if _is_actionable_requirement(line):
            filtered.append(line)
        if len(filtered) >= max_items:
            break
    return _dedupe_items(filtered)


def _parse_requirement_list_from_llm(raw_text: str) -> List[str]:
    text = raw_text.strip()
    if not text:
        return []

    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    candidates = [text]

    array_match = re.search(r"\[[\s\S]*\]", text)
    if array_match:
        candidates.append(array_match.group(0))

    object_match = re.search(r"\{[\s\S]*\}", text)
    if object_match:
        candidates.append(object_match.group(0))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue

        if isinstance(parsed, list):
            return _dedupe_items([str(item) for item in parsed if str(item).strip()])

        if isinstance(parsed, dict):
            for key in ("requirements", "items", "result"):
                value = parsed.get(key)
                if isinstance(value, list):
                    return _dedupe_items([str(item) for item in value if str(item).strip()])

    fallback_lines = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*[-*\d\.)]+\s*", "", line).strip()
        if cleaned:
            fallback_lines.append(cleaned)
    return _dedupe_items(fallback_lines)


def filter_requirements_with_foundry(
    items: List[str],
    llm=None,
    max_items: int = 25,
) -> List[str]:
    deduped = _dedupe_items(items)
    if not deduped:
        return []

    if llm is None:
        return _heuristic_requirement_filter(deduped, max_items=max_items)

    sample = deduped[:120]
    candidate_blob = "\n".join(f"- {line}" for line in sample)
    prompt = (
        "You are cleaning scraped journal submission requirements.\n"
        "Task: return ONLY actionable author requirements and remove page titles, section titles, "
        "journal names, and descriptive/non-requirement text.\n"
        "Return strict JSON as an array of strings. No markdown.\n"
        "Keep original wording where possible.\n\n"
        f"Candidate lines:\n{candidate_blob}\n"
    )

    try:
        response = llm.invoke(prompt)
        content = response.content if hasattr(response, "content") else str(response)
        parsed = _parse_requirement_list_from_llm(str(content))
    except Exception:
        parsed = []

    actionable = [line for line in parsed if _is_actionable_requirement(line)]
    if not actionable:
        actionable = _heuristic_requirement_filter(deduped, max_items=max_items)

    return _dedupe_items(actionable)[:max_items]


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

    deduped = _dedupe_items(collected)
    text = "\n".join(deduped)
    return JournalRequirements(source=url, text=text, items=deduped)


def scrape_and_filter_journal_requirements(
    url: str,
    llm=None,
    timeout: int = 20,
    max_items: int = 25,
) -> JournalRequirements:
    scraped = scrape_journal_requirements(url=url, timeout=timeout)
    filtered_items = filter_requirements_with_foundry(scraped.items, llm=llm, max_items=max_items)

    if not filtered_items:
        filtered_items = scraped.items[:max_items]

    return JournalRequirements(
        source=scraped.source,
        text="\n".join(filtered_items),
        items=filtered_items,
    )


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
