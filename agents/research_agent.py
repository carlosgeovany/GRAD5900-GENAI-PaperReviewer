from __future__ import annotations

import re
from typing import Dict, Optional

from agents.base import BaseReviewerAgent
from agents.types import AgentOutput
from utils.web_research import build_web_validation_snapshot


class ResearchAgent(BaseReviewerAgent):
    @property
    def system_prompt(self) -> str:
        return (
            "You are a research integrity reviewer. "
            "Validate claim support, citation adequacy, novelty signal, and methodological rigor. "
            "Use the provided web evidence snapshot (OpenAlex/Crossref) to flag unsupported claims, "
            "possibly fake/nonexistent citations, and overlap risk with prior research. "
            "Never claim plagiarism as certain; instead label as risk and recommend manual checks."
        )

    def run(self, paper_text: str, context: Optional[Dict[str, str]] = None) -> AgentOutput:
        context = context or {}
        snapshot = build_web_validation_snapshot(paper_text)
        context = {
            **context,
            "web_validation_snapshot": snapshot.summary,
            "web_validation_metrics": (
                f"claims_checked={snapshot.claims_checked}, "
                f"citations_checked={snapshot.citations_checked}, "
                f"likely_missing_citations={snapshot.likely_missing_citations}, "
                f"novelty_label={snapshot.novelty_label}, "
                f"novelty_similarity={snapshot.novelty_similarity:.2f}"
            ),
        }

        output = super().run(paper_text, context=context)
        output.metadata["web_validation"] = {
            "claims_checked": snapshot.claims_checked,
            "citations_checked": snapshot.citations_checked,
            "likely_missing_citations": snapshot.likely_missing_citations,
            "novelty_label": snapshot.novelty_label,
            "novelty_similarity": round(snapshot.novelty_similarity, 2),
        }
        return output

    def fallback_response(self, paper_text: str, context: Dict[str, str]) -> str:
        strong_claims = re.findall(
            r"[^.]{0,120}\b(significant|proves|outperforms|state-of-the-art|novel)\b[^.]{0,120}",
            paper_text,
            flags=re.IGNORECASE,
        )
        citation_count = len(re.findall(r"\[[0-9]+\]|\([A-Za-z]+,\s*\d{4}\)", paper_text))
        web_snapshot = context.get("web_validation_snapshot", "No web evidence snapshot available.")

        return (
            "Research Validation (Fallback)\n"
            f"- Citation markers found: {citation_count}\n"
            f"- High-confidence claim markers found: {len(strong_claims)}\n"
            f"- Web evidence summary:\n{web_snapshot}\n"
            "- Review checklist:\n"
            "  - Verify each strong claim is tied to data or citation.\n"
            "  - Flag references not found in major scholarly indexes for manual verification.\n"
            "  - Assess novelty as likely novel, adaptation, or high-overlap-risk.\n"
            "  - Confirm methods section enables reproducibility.\n"
            "  - Check if limitations and threats to validity are explicit."
        )
