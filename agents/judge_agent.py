from __future__ import annotations

from typing import Dict, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from agents.base import BaseReviewerAgent
from agents.types import AgentOutput
from utils.cost_tracker import CostTracker
from utils.llm_factory import invoke_with_tracking


class JudgeAgent(BaseReviewerAgent):
    @property
    def system_prompt(self) -> str:
        return (
            "You are the final review judge for journal-readiness. "
            "Integrate all specialist feedback, identify top blocking issues, "
            "and provide a prioritized action plan with a final verdict."
        )

    def fallback_response(self, paper_text: str, context: Dict[str, str]) -> str:
        blockers = []
        for key, value in context.items():
            lowered = value.lower()
            if "unsupported" in lowered or "needs attention" in lowered or "failed" in lowered:
                blockers.append(key)

        verdict = "Revise and Resubmit" if blockers else "Minor Revision"
        return (
            "Judge Review (Fallback)\n"
            f"- Verdict: {verdict}\n"
            f"- Potential blocking sections: {', '.join(blockers) if blockers else 'None detected'}\n"
            "- Action plan:\n"
            "  1. Resolve research support gaps.\n"
            "  2. Apply grammar/style edits.\n"
            "  3. Recheck journal compliance before submission."
        )

    def run(self, paper_text: str, context: Optional[Dict[str, str]] = None) -> AgentOutput:
        context = context or {}

        if self.llm is None:
            details = self.fallback_response(paper_text, context)
            return AgentOutput(agent_name=self.name, summary=self._summarize(details), details=details)

        context_blob = "\n\n".join([f"{k}:\n{v}" for k, v in context.items()])

        first_prompt = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(
                content=(
                    "Paper excerpt:\n"
                    f"{paper_text[:14000]}\n\n"
                    "Specialist reviews:\n"
                    f"{context_blob}\n\n"
                    "Return verdict with sections: strengths, blockers, required revisions, recommendation."
                )
            ),
        ]

        first_pass, first_error = invoke_with_tracking(
            llm=self.llm,
            prompt=first_prompt,
            provider=self.provider,
            model_name=self.model_name,
            tracker=self.tracker,
        )

        if first_error:
            details = (
                f"Judge first-pass failed: {first_error}\n\n"
                f"Fallback output:\n{self.fallback_response(paper_text, context)}"
            )
            return AgentOutput(agent_name=self.name, summary=self._summarize(details), details=details)

        reflection_prompt = [
            SystemMessage(
                content=(
                    "You are a strict self-critic. Inspect the draft review for blind spots, "
                    "missing evidence, weak logic, and unclear actionability."
                )
            ),
            HumanMessage(
                content=(
                    "Draft review:\n"
                    f"{first_pass}\n\n"
                    "Provide concise critique bullets and then a revised final review."
                )
            ),
        ]

        final_pass, reflection_error = invoke_with_tracking(
            llm=self.llm,
            prompt=reflection_prompt,
            provider=self.provider,
            model_name=self.model_name,
            tracker=self.tracker,
        )

        if reflection_error:
            final_text = first_pass
        else:
            final_text = final_pass

        return AgentOutput(
            agent_name=self.name,
            summary=self._summarize(final_text),
            details=final_text,
            metadata={"provider": self.provider, "model": self.model_name, "self_reflection": True},
        )
