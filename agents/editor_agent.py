from __future__ import annotations

from typing import Dict

from agents.base import BaseReviewerAgent


class EditorAgent(BaseReviewerAgent):
    @property
    def system_prompt(self) -> str:
        return (
            "You are an academic editor focused on grammar, clarity, and coherence. "
            "Provide concise, high-impact edits and explain why each change matters."
        )

    def fallback_response(self, paper_text: str, context: Dict[str, str]) -> str:
        sentences = [s.strip() for s in paper_text.replace("\n", " ").split(".") if s.strip()]
        long_sentences = [s for s in sentences if len(s.split()) > 32][:8]

        suggestions = [
            "Use active voice where possible.",
            "Split long sentences into shorter statements.",
            "Keep paragraph openings focused on one claim.",
        ]

        return (
            "Grammar and Clarity Review (Fallback)\n"
            f"- Long sentence candidates: {len(long_sentences)}\n"
            "- Example long sentences:\n"
            + "\n".join(f"  - {s[:180]}" for s in long_sentences)
            + "\n- Suggested edits:\n"
            + "\n".join(f"  - {item}" for item in suggestions)
        )
