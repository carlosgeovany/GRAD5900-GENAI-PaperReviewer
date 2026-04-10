from __future__ import annotations

import re
from typing import Dict

from utils.config import AppConfig


def _heuristic_scores(paper_text: str, research_feedback: str) -> Dict[str, float]:
    citation_count = len(re.findall(r"\[[0-9]+\]|\([A-Za-z]+,\s*\d{4}\)", paper_text))
    claim_words = len(re.findall(r"\b(prove|significant|demonstrate|improves|outperforms)\b", paper_text.lower()))
    caution_words = len(re.findall(r"\b(uncertain|insufficient|weak|missing|bias)\b", research_feedback.lower()))

    citation_score = min(citation_count / 20.0, 1.0)
    support_score = max(0.0, min((claim_words + 1) / (caution_words + 5), 1.0))
    overall = round((citation_score * 0.45) + (support_score * 0.55), 3)

    return {
        "heuristic_citation_density": round(citation_score, 3),
        "heuristic_claim_support": round(support_score, 3),
        "heuristic_overall": overall,
    }


def evaluate_research_quality_with_ragas(
    paper_text: str,
    research_feedback: str,
    config: AppConfig,
) -> Dict[str, object]:
    baseline = _heuristic_scores(paper_text, research_feedback)

    if not config.openai_api_key:
        return {
            "enabled": False,
            "reason": "OPENAI_API_KEY not configured. Returning heuristic-only evaluation.",
            "scores": baseline,
        }

    try:
        from datasets import Dataset
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, faithfulness
    except Exception as exc:
        return {
            "enabled": False,
            "reason": f"RAGAS dependencies unavailable: {exc}",
            "scores": baseline,
        }

    def _build_embeddings():
        embedding_kwargs = {
            "api_key": config.openai_api_key,
            "model": config.openai_embedding_model,
        }
        if config.openai_base_url:
            embedding_kwargs["base_url"] = config.openai_base_url
        try:
            return OpenAIEmbeddings(**embedding_kwargs)
        except TypeError:
            # Compatibility fallback for versions expecting openai_api_base.
            if config.openai_base_url:
                embedding_kwargs.pop("base_url", None)
                embedding_kwargs["openai_api_base"] = config.openai_base_url
            return OpenAIEmbeddings(**embedding_kwargs)

    errors = []
    for context_max_chars in (12000, 6000):
        try:
            dataset = Dataset.from_dict(
                {
                    "question": ["How well supported are the paper's claims?"],
                    "answer": [research_feedback[:4000]],
                    "contexts": [[paper_text[:context_max_chars]]],
                    "ground_truth": ["Claims should be specific, evidence-based, and properly cited."],
                }
            )

            llm_kwargs = {
                "api_key": config.openai_api_key,
                "model": config.openai_model_ragas or config.openai_model_fallback,
                "temperature": 0,
            }
            if config.openai_base_url:
                llm_kwargs["base_url"] = config.openai_base_url
            llm = ChatOpenAI(**llm_kwargs)
            embeddings = _build_embeddings()

            ragas_result = evaluate(
                dataset,
                metrics=[faithfulness, answer_relevancy],
                llm=llm,
                embeddings=embeddings,
            )

            ragas_df = ragas_result.to_pandas()
            ragas_scores = {
                "faithfulness": float(ragas_df["faithfulness"].iloc[0]),
                "answer_relevancy": float(ragas_df["answer_relevancy"].iloc[0]),
            }

            combined = {**baseline, **ragas_scores}
            return {
                "enabled": True,
                "reason": "RAGAS evaluation completed.",
                "scores": combined,
                "metadata": {
                    "ragas_model": config.openai_model_ragas or config.openai_model_fallback,
                    "embedding_model": config.openai_embedding_model,
                    "context_chars": context_max_chars,
                },
            }
        except Exception as exc:
            errors.append(str(exc))

    return {
        "enabled": False,
        "reason": f"RAGAS execution failed after retries: {' | '.join(errors[:2])}",
        "scores": baseline,
        "metadata": {
            "ragas_model": config.openai_model_ragas or config.openai_model_fallback,
            "embedding_model": config.openai_embedding_model,
        },
    }
