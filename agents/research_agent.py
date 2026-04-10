from __future__ import annotations

import re
from typing import Dict

from agents.base import BaseReviewerAgent


class ResearchAgent(BaseReviewerAgent):
    @property
    def system_prompt(self) -> str:
        return (
            "You are a research integrity reviewer. "
            "Validate claim support, citation adequacy, and methodological rigor. "
            "Flag unsupported claims and propose verification actions."
        )

    def fallback_response(self, paper_text: str, context: Dict[str, str]) -> str:
        strong_claims = re.findall(
            r"[^.]{0,120}\b(significant|proves|outperforms|state-of-the-art|novel)\b[^.]{0,120}",
            paper_text,
            flags=re.IGNORECASE,
        )
        citation_count = len(re.findall(r"\[[0-9]+\]|\([A-Za-z]+,\s*\d{4}\)", paper_text))

        return (
            "Research Validation (Fallback)\n"
            f"- Citation markers found: {citation_count}\n"
            f"- High-confidence claim markers found: {len(strong_claims)}\n"
            "- Review checklist:\n"
            "  - Verify each strong claim is tied to data or citation.\n"
            "  - Confirm methods section enables reproducibility.\n"
            "  - Check if limitations and threats to validity are explicit."
        )
