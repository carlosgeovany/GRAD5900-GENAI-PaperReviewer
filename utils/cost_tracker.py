from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class UsageRecord:
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


@dataclass
class CostTracker:
    records: List[UsageRecord] = field(default_factory=list)

    # Costs are USD per 1M tokens.
    openai_pricing_per_million: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {
            "gpt-4o-mini": {"input": 0.15, "output": 0.60},
            "gpt-4o": {"input": 2.50, "output": 10.00},
            "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
            "gpt-4.1": {"input": 2.00, "output": 8.00},
            "o4-mini": {"input": 1.10, "output": 4.40},
        }
    )

    def _get_pricing(self, model: str) -> Dict[str, float]:
        if model in self.openai_pricing_per_million:
            return self.openai_pricing_per_million[model]
        return self.openai_pricing_per_million["gpt-4o-mini"]

    def estimate_cost(
        self,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        if provider.lower() != "openai":
            return 0.0

        rates = self._get_pricing(model)
        input_cost = (prompt_tokens / 1_000_000) * rates["input"]
        output_cost = (completion_tokens / 1_000_000) * rates["output"]
        return input_cost + output_cost

    def record(
        self,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        cost = self.estimate_cost(provider, model, prompt_tokens, completion_tokens)
        self.records.append(
            UsageRecord(
                provider=provider,
                model=model,
                prompt_tokens=max(prompt_tokens, 0),
                completion_tokens=max(completion_tokens, 0),
                cost_usd=max(cost, 0.0),
            )
        )

    def summary(self) -> Dict[str, float]:
        total_prompt_tokens = sum(r.prompt_tokens for r in self.records)
        total_completion_tokens = sum(r.completion_tokens for r in self.records)
        total_cost = sum(r.cost_usd for r in self.records)

        return {
            "calls": float(len(self.records)),
            "prompt_tokens": float(total_prompt_tokens),
            "completion_tokens": float(total_completion_tokens),
            "total_tokens": float(total_prompt_tokens + total_completion_tokens),
            "total_cost_usd": float(total_cost),
        }
