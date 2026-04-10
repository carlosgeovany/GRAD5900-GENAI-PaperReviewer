from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from agents.editor_agent import EditorAgent
from agents.judge_agent import JudgeAgent
from agents.research_agent import ResearchAgent
from agents.stylistic_agent import StylisticAgent
from agents.types import AgentOutput
from utils.config import AppConfig
from utils.cost_tracker import CostTracker
from utils.journal_scraper import (
    JournalRequirements,
    heuristic_requirement_match,
    parse_manual_requirements,
    scrape_journal_requirements,
)
from utils.llm_factory import create_foundry_model, create_openai_model
from utils.paper_brief import build_paper_brief
from utils.ragas_evaluator import evaluate_research_quality_with_ragas


@dataclass
class PlanStep:
    step: str
    description: str


class OrchestratorAgent:
    def __init__(self, config: AppConfig, tracker: Optional[CostTracker] = None) -> None:
        self.config = config
        self.tracker = tracker

        editor_llm = create_foundry_model(config, config.foundry_model_editor)
        research_llm = create_foundry_model(config, config.foundry_model_research)
        judge_llm = create_foundry_model(config, config.foundry_model_judge)
        stylistic_llm = create_openai_model(config, config.openai_model_stylistic)

        self.editor = EditorAgent(
            name="Editor",
            llm=editor_llm,
            provider="foundry",
            model_name=config.foundry_model_editor or "fallback",
            tracker=tracker,
        )
        self.research = ResearchAgent(
            name="Research",
            llm=research_llm,
            provider="foundry",
            model_name=config.foundry_model_research or "fallback",
            tracker=tracker,
        )
        self.stylistic = StylisticAgent(
            name="Stylistic",
            llm=stylistic_llm,
            provider="openai",
            model_name=config.openai_model_stylistic or "fallback",
            tracker=tracker,
        )
        self.judge = JudgeAgent(
            name="Judge",
            llm=judge_llm,
            provider="foundry",
            model_name=config.foundry_model_judge or "fallback",
            tracker=tracker,
        )

    def build_plan(self, has_requirements: bool) -> List[PlanStep]:
        plan = [
            PlanStep("editor", "Run grammar and coherence review"),
            PlanStep("stylistic", "Run style and tone review"),
            PlanStep("research", "Validate research claims and support"),
        ]

        if has_requirements:
            plan.append(PlanStep("requirements", "Match manuscript against journal requirements"))

        plan.extend(
            [
                PlanStep("ragas", "Evaluate claim-review quality with RAGAS"),
                PlanStep("judge", "Run integrated judgment with self-reflection"),
            ]
        )

        return plan

    def _resolve_requirements(
        self,
        journal_url: str,
        manual_requirements: str,
    ) -> Optional[JournalRequirements]:
        if journal_url.strip():
            return scrape_journal_requirements(journal_url.strip())
        if manual_requirements.strip():
            return parse_manual_requirements(manual_requirements)
        return None

    def run(
        self,
        paper_text: str,
        journal_url: str = "",
        manual_requirements: str = "",
        page_count: int = 1,
        progress_callback: Optional[Callable[[Dict[str, str]], None]] = None,
    ) -> Dict[str, object]:
        requirements_obj = None
        requirement_matches: List[Dict[str, object]] = []
        thinking_steps: List[Dict[str, str]] = []
        paper_brief = build_paper_brief(paper_text, page_count=page_count)

        def notify(step: str, status: str, note: str) -> None:
            payload = {"step": step, "status": status, "note": note}
            if progress_callback is not None:
                progress_callback(payload)

        try:
            notify("requirements", "in_progress", "Loading journal requirements.")
            requirements_obj = self._resolve_requirements(journal_url, manual_requirements)
        except Exception as exc:
            requirements_obj = parse_manual_requirements(
                f"Could not load journal requirements automatically: {exc}"
            )
            notify("requirements", "fallback", f"Requirement loading fallback: {exc}")

        plan = self.build_plan(has_requirements=requirements_obj is not None)
        outputs: Dict[str, AgentOutput] = {}

        notify("editor", "in_progress", "Running Editor agent.")
        editor_output = self.editor.run(paper_text)
        outputs["editor"] = editor_output
        thinking_steps.append({"step": "editor", "status": "completed", "note": editor_output.summary})
        notify("editor", "completed", editor_output.summary)

        notify("stylistic", "in_progress", "Running Stylistic agent.")
        stylistic_output = self.stylistic.run(paper_text)
        outputs["stylistic"] = stylistic_output
        thinking_steps.append({"step": "stylistic", "status": "completed", "note": stylistic_output.summary})
        notify("stylistic", "completed", stylistic_output.summary)

        research_context = {}
        if requirements_obj is not None:
            research_context["journal_requirements"] = requirements_obj.text[:6000]

        notify("research", "in_progress", "Running Research agent.")
        research_output = self.research.run(paper_text, context=research_context)
        outputs["research"] = research_output
        thinking_steps.append({"step": "research", "status": "completed", "note": research_output.summary})
        notify("research", "completed", research_output.summary)

        if requirements_obj is not None:
            requirement_matches = heuristic_requirement_match(requirements_obj, paper_text)
            note = f"Matched {len(requirement_matches)} requirements against manuscript content."
            thinking_steps.append({"step": "requirements", "status": "completed", "note": note})
            notify("requirements", "completed", note)
        else:
            note = "No requirements URL or manual text provided."
            thinking_steps.append({"step": "requirements", "status": "skipped", "note": note})
            notify("requirements", "skipped", note)

        notify("ragas", "in_progress", "Running RAGAS quality evaluation.")
        ragas_result = evaluate_research_quality_with_ragas(
            paper_text=paper_text,
            research_feedback=research_output.details,
            config=self.config,
        )
        ragas_status = "completed" if ragas_result.get("enabled", False) else "fallback"
        if ragas_result.get("enabled", False):
            scores = ragas_result.get("scores", {})
            metadata = ragas_result.get("metadata", {})
            ragas_note = (
                f"{ragas_result.get('reason', '')} "
                f"(faithfulness={scores.get('faithfulness', 0):.3f}, "
                f"answer_relevancy={scores.get('answer_relevancy', 0):.3f}, "
                f"model={metadata.get('ragas_model', 'n/a')})"
            )
        else:
            ragas_note = str(ragas_result.get("reason", ""))
        thinking_steps.append({"step": "ragas", "status": ragas_status, "note": ragas_note})
        notify("ragas", ragas_status, ragas_note)

        judge_context = {
            "editor_review": editor_output.details,
            "stylistic_review": stylistic_output.details,
            "research_review": research_output.details,
            "ragas": str(ragas_result),
            "requirement_matches": str(requirement_matches[:15]),
        }
        notify("judge_validation", "in_progress", "Running Judge validation step.")
        judge_output = self.judge.run(paper_text, context=judge_context)
        thinking_steps.append({"step": "judge_validation", "status": "completed", "note": judge_output.summary})
        notify("judge_validation", "completed", judge_output.summary)

        return {
            "paper_brief": paper_brief,
            "plan": [step.__dict__ for step in plan],
            "requirements": {
                "source": requirements_obj.source if requirements_obj else None,
                "text": requirements_obj.text if requirements_obj else "",
                "match_results": requirement_matches,
            },
            "ragas": ragas_result,
            "outputs": {
                key: {
                    "agent_name": value.agent_name,
                    "summary": value.summary,
                    "details": value.details,
                    "metadata": value.metadata,
                }
                for key, value in outputs.items()
            },
            "thinking_model": {
                "summary": (
                    "Judge validates and reconciles specialist-agent outputs, then produces "
                    "a consolidated reasoning trace for process transparency."
                ),
                "steps": thinking_steps,
                "judge_validation": {
                    "summary": judge_output.summary,
                    "details": judge_output.details,
                    "metadata": judge_output.metadata,
                },
            },
            "costs": self.tracker.summary() if self.tracker is not None else {},
        }
