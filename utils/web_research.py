from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, List

import requests


CLAIM_MARKERS = (
    "novel",
    "new",
    "state-of-the-art",
    "outperform",
    "improve",
    "significant",
    "first",
    "superior",
    "robust",
    "accurate",
    "effective",
    "reduce",
    "increase",
)

REQUEST_TIMEOUT_SECONDS = 4
MAX_CLAIMS_TO_CHECK = 3
MAX_CITATIONS_TO_CHECK = 4


@dataclass
class WebValidationSnapshot:
    summary: str
    claims_checked: int
    citations_checked: int
    likely_missing_citations: int
    novelty_label: str
    novelty_similarity: float


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _normalize_title(value: str) -> str:
    lowered = value.lower()
    lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return _normalize_text(lowered)


def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, _normalize_title(a), _normalize_title(b)).ratio()


def classify_novelty_risk(best_similarity: float) -> str:
    if best_similarity >= 0.90:
        return "high-overlap-risk"
    if best_similarity >= 0.72:
        return "adaptation-likely"
    return "likely-novel"


def extract_claim_candidates(paper_text: str, max_claims: int = 5) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", _normalize_text(paper_text))
    claims: List[str] = []
    for sentence in sentences:
        lowered = sentence.lower()
        if len(sentence) < 45:
            continue
        if any(marker in lowered for marker in CLAIM_MARKERS):
            claims.append(sentence)
        if len(claims) >= max_claims:
            break
    return claims


def extract_reference_candidates(paper_text: str, max_refs: int = 8) -> List[str]:
    normalized = paper_text.replace("\r\n", "\n")
    lower = normalized.lower()
    start = lower.find("\nreferences")
    section = normalized[start:] if start >= 0 else normalized[-9000:]
    lines = [_normalize_text(line) for line in section.splitlines()]
    refs: List[str] = []
    for line in lines:
        if len(line) < 20:
            continue
        if re.search(r"\b(19|20)\d{2}\b", line) and (
            "[" in line or ")" in line or "." in line or "," in line
        ):
            refs.append(line)
        if len(refs) >= max_refs:
            break
    return refs


def _query_crossref(query: str, timeout: int = REQUEST_TIMEOUT_SECONDS, rows: int = 3) -> List[Dict[str, str]]:
    try:
        resp = requests.get(
            "https://api.crossref.org/works",
            params={"query.bibliographic": query[:220], "rows": rows},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            return []
        message = payload.get("message") or {}
        if not isinstance(message, dict):
            return []
        items = message.get("items") or []
    except Exception:
        return []

    results: List[Dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title_list = item.get("title") or []
        title = title_list[0] if title_list else ""
        doi = item.get("DOI", "")
        issued = item.get("issued") or {}
        if not isinstance(issued, dict):
            issued = {}
        year_parts = issued.get("date-parts", [[]])
        year = str(year_parts[0][0]) if year_parts and year_parts[0] else ""
        journal = ""
        container = item.get("container-title") or []
        if container:
            journal = container[0]
        results.append(
            {
                "title": title,
                "year": year,
                "journal": journal,
                "url": f"https://doi.org/{doi}" if doi else "",
                "source": "Crossref",
            }
        )
    return results


def _query_openalex(
    query: str, timeout: int = REQUEST_TIMEOUT_SECONDS, per_page: int = 3
) -> List[Dict[str, str]]:
    try:
        resp = requests.get(
            "https://api.openalex.org/works",
            params={"search": query[:220], "per-page": per_page},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            return []
        items = payload.get("results") or []
    except Exception:
        return []

    results: List[Dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = item.get("title", "")
        year = str(item.get("publication_year", "") or "")
        primary_location = item.get("primary_location") or {}
        if not isinstance(primary_location, dict):
            primary_location = {}
        source = primary_location.get("source") or {}
        if not isinstance(source, dict):
            source = {}
        host = source.get("display_name", "")
        url = item.get("id", "")
        results.append(
            {
                "title": title,
                "year": year,
                "journal": host,
                "url": url,
                "source": "OpenAlex",
            }
        )
    return results


def _citation_existence_status(citation: str) -> Dict[str, str]:
    crossref_hits = _query_crossref(citation, rows=3)
    if not crossref_hits:
        openalex_hits = _query_openalex(citation, per_page=3)
    else:
        openalex_hits = []

    candidates = crossref_hits + openalex_hits
    if not candidates:
        return {
            "citation": citation,
            "status": "not-found",
            "match_title": "",
            "match_source": "",
            "score": "0.00",
            "url": "",
        }

    best = max(candidates, key=lambda item: _similarity(citation, item.get("title", "")))
    score = _similarity(citation, best.get("title", ""))

    if score >= 0.76:
        status = "likely-exists"
    elif score >= 0.56:
        status = "possible-match"
    else:
        status = "weak-match"

    return {
        "citation": citation,
        "status": status,
        "match_title": best.get("title", ""),
        "match_source": best.get("source", ""),
        "score": f"{score:.2f}",
        "url": best.get("url", ""),
    }


def _claim_support_status(claim: str) -> Dict[str, str]:
    hits = _query_openalex(claim, per_page=3)
    if not hits:
        return {
            "claim": claim,
            "status": "no-related-literature-found",
            "top_match": "",
            "url": "",
        }

    best = max(hits, key=lambda item: _similarity(claim, item.get("title", "")))
    score = _similarity(claim, best.get("title", ""))
    if score >= 0.62:
        status = "related-literature-found"
    else:
        status = "low-relevance-evidence"

    return {
        "claim": claim,
        "status": status,
        "top_match": best.get("title", ""),
        "url": best.get("url", ""),
    }


def _novelty_signal(paper_text: str) -> tuple[str, float, List[Dict[str, str]]]:
    title_line = ""
    for line in paper_text.splitlines()[:15]:
        cleaned = _normalize_text(line)
        if len(cleaned) >= 20:
            title_line = cleaned
            break
    query = title_line or _normalize_text(paper_text[:220])
    candidates = _query_openalex(query, per_page=5)
    if not candidates:
        return classify_novelty_risk(0.0), 0.0, []
    best = max(candidates, key=lambda item: _similarity(query, item.get("title", "")))
    best_score = _similarity(query, best.get("title", ""))
    return classify_novelty_risk(best_score), best_score, candidates[:3]


def build_web_validation_snapshot(paper_text: str) -> WebValidationSnapshot:
    claims = extract_claim_candidates(paper_text, max_claims=MAX_CLAIMS_TO_CHECK)
    citations = extract_reference_candidates(paper_text, max_refs=MAX_CITATIONS_TO_CHECK)

    claim_checks = [_claim_support_status(claim) for claim in claims]
    citation_checks = [_citation_existence_status(citation) for citation in citations]
    novelty_label, novelty_score, novelty_matches = _novelty_signal(paper_text)

    likely_missing = sum(1 for row in citation_checks if row["status"] in {"not-found", "weak-match"})

    claim_lines = []
    for row in claim_checks:
        claim_lines.append(
            f"- Claim status: {row['status']} | Claim: {row['claim'][:160]}"
            + (f" | Top related work: {row['top_match'][:120]}" if row["top_match"] else "")
        )

    citation_lines = []
    for row in citation_checks:
        citation_lines.append(
            f"- Citation status: {row['status']} (score={row['score']}) | Ref: {row['citation'][:140]}"
            + (f" | Match: {row['match_title'][:110]}" if row["match_title"] else "")
        )

    novelty_lines = [
        f"- Novelty signal: {novelty_label} (best title similarity={novelty_score:.2f}).",
    ]
    for match in novelty_matches:
        novelty_lines.append(
            f"- Similar published work candidate: {match.get('title', '')[:140]} ({match.get('year', '')})"
        )

    summary = "\n".join(
        [
            "Web validation snapshot (OpenAlex/Crossref):",
            f"- Claims checked: {len(claim_checks)}",
            *claim_lines,
            "",
            f"- Citations checked: {len(citation_checks)}",
            *citation_lines,
            "",
            *novelty_lines,
            "",
            "Interpretation policy:",
            "- Treat 'high-overlap-risk' as plagiarism risk signal, not definitive proof.",
            "- Treat citation 'not-found' or 'weak-match' as possible fake/incomplete reference flags requiring manual verification.",
        ]
    ).strip()

    return WebValidationSnapshot(
        summary=summary,
        claims_checked=len(claim_checks),
        citations_checked=len(citation_checks),
        likely_missing_citations=likely_missing,
        novelty_label=novelty_label,
        novelty_similarity=novelty_score,
    )
