from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from agents.types import AgentOutput
from utils.cost_tracker import CostTracker
from utils.llm_factory import invoke_with_tracking


class BaseReviewerAgent(ABC):
    def __init__(
        self,
        name: str,
        llm,
        provider: str,
        model_name: str,
        tracker: Optional[CostTracker] = None,
    ) -> None:
        self.name = name
        self.llm = llm
        self.provider = provider
        self.model_name = model_name
        self.tracker = tracker

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def fallback_response(self, paper_text: str, context: Dict[str, str]) -> str:
        raise NotImplementedError

    def run(self, paper_text: str, context: Optional[Dict[str, str]] = None) -> AgentOutput:
        context = context or {}
        user_prompt = self._build_user_prompt(paper_text, context)

        if self.llm is None:
            details = self.fallback_response(paper_text, context)
            return AgentOutput(agent_name=self.name, summary=self._summarize(details), details=details)

        prompt = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=user_prompt),
        ]

        details, error = invoke_with_tracking(
            llm=self.llm,
            prompt=prompt,
            provider=self.provider,
            model_name=self.model_name,
            tracker=self.tracker,
        )

        if error:
            details = (
                f"LLM call failed (`{self.name}`): {error}\n\n"
                f"Fallback output:\n{self.fallback_response(paper_text, context)}"
            )

        return AgentOutput(
            agent_name=self.name,
            summary=self._summarize(details),
            details=details,
            metadata={"provider": self.provider, "model": self.model_name},
        )

    def _build_user_prompt(self, paper_text: str, context: Dict[str, str]) -> str:
        context_blob = "\n\n".join([f"{k}:\n{v}" for k, v in context.items() if v])
        return (
            "Paper text:\n"
            f"{paper_text[:18000]}\n\n"
            "Additional context:\n"
            f"{context_blob if context_blob else 'None'}\n\n"
            "Return a structured review with: strengths, issues, and actionable fixes."
        )

    @staticmethod
    def _summarize(details: str) -> str:
        cleaned = details.strip().replace("\n", " ")
        if len(cleaned) <= 220:
            return cleaned
        return cleaned[:220] + "..."
