from __future__ import annotations

from typing import Dict

from agents.base import BaseReviewerAgent


class StylisticAgent(BaseReviewerAgent):
    @property
    def system_prompt(self) -> str:
        return (
            "You are a writing style reviewer for journal submissions. "
            "Assess tone, precision, readability, and discipline-appropriate style."
        )

    def fallback_response(self, paper_text: str, context: Dict[str, str]) -> str:
        word_count = len(paper_text.split())
        passive_markers = sum(paper_text.lower().count(x) for x in [" was ", " were ", " been "])

        return (
            "Style Review (Fallback)\n"
            f"- Approximate word count: {word_count}\n"
            f"- Passive voice markers (rough): {passive_markers}\n"
            "- Recommendations:\n"
            "  - Tighten redundant phrases and nominalizations.\n"
            "  - Use consistent tense in methods/results.\n"
            "  - Align tone with target journal audience."
        )
