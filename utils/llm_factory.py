from __future__ import annotations

from typing import Optional, Tuple

from langchain_core.messages import AIMessage

from utils.config import AppConfig
from utils.cost_tracker import CostTracker

try:
    from langchain_openai import ChatOpenAI
except Exception:  # pragma: no cover
    ChatOpenAI = None


def create_openai_model(config: AppConfig, model_name: str, temperature: float = 0.2):
    if not config.openai_api_key or ChatOpenAI is None:
        return None

    kwargs = {
        "api_key": config.openai_api_key,
        "model": model_name,
        "temperature": temperature,
    }
    if config.openai_base_url:
        kwargs["base_url"] = config.openai_base_url

    return ChatOpenAI(
        **kwargs,
    )


def create_foundry_model(config: AppConfig, model_name: str, temperature: float = 0.2):
    if not (config.foundry_base_url and model_name and ChatOpenAI is not None):
        return None

    return ChatOpenAI(
        # Foundry Local does not require an API key, but ChatOpenAI expects this parameter.
        api_key="not-needed",
        base_url=config.foundry_base_url,
        model=model_name,
        temperature=temperature,
    )


def _extract_usage(message: AIMessage) -> Tuple[int, int]:
    prompt_tokens = 0
    completion_tokens = 0

    usage_metadata = getattr(message, "usage_metadata", None)
    if isinstance(usage_metadata, dict):
        prompt_tokens = int(usage_metadata.get("input_tokens", 0))
        completion_tokens = int(usage_metadata.get("output_tokens", 0))

    response_metadata = getattr(message, "response_metadata", None)
    if isinstance(response_metadata, dict):
        token_usage = response_metadata.get("token_usage", {})
        prompt_tokens = max(prompt_tokens, int(token_usage.get("prompt_tokens", 0)))
        completion_tokens = max(completion_tokens, int(token_usage.get("completion_tokens", 0)))

    return prompt_tokens, completion_tokens


def invoke_with_tracking(
    llm,
    prompt,
    provider: str,
    model_name: str,
    tracker: Optional[CostTracker],
) -> tuple[str, Optional[str]]:
    try:
        message = llm.invoke(prompt)
        content = message.content if hasattr(message, "content") else str(message)

        if tracker is not None and isinstance(message, AIMessage):
            prompt_tokens, completion_tokens = _extract_usage(message)
            tracker.record(provider, model_name, prompt_tokens, completion_tokens)

        return str(content), None
    except Exception as exc:  # pragma: no cover
        return "", str(exc)
