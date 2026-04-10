from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass
class AppConfig:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "")
    openai_model_stylistic: str = os.getenv("OPENAI_MODEL_STYLISTIC", "gpt-4o-mini")
    openai_model_fallback: str = os.getenv("OPENAI_MODEL_FALLBACK", "gpt-4o-mini")
    openai_model_ragas: str = os.getenv("OPENAI_MODEL_RAGAS", "gpt-4o-mini")
    openai_embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    foundry_base_url: str = os.getenv("FOUNDRY_BASE_URL", "")
    foundry_model_editor: str = os.getenv(
        "FOUNDRY_MODEL_EDITOR",
        "phi-4-mini-instruct-openvino-gpu:2",
    )
    foundry_model_research: str = os.getenv(
        "FOUNDRY_MODEL_RESEARCH",
        "Phi-4-mini-reasoning-openvino-gpu:2",
    )
    foundry_model_judge: str = os.getenv(
        "FOUNDRY_MODEL_JUDGE",
        "qwen2.5-7b-instruct-openvino-gpu:2",
    )

    max_chars_per_chunk: int = int(os.getenv("MAX_CHARS_PER_CHUNK", "6000"))

    def has_openai(self) -> bool:
        return bool(self.openai_api_key)

    def has_foundry(self) -> bool:
        return bool(self.foundry_base_url)
