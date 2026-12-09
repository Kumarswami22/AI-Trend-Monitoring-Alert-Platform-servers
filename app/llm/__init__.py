"""LLM abstraction (open-source models only)."""

from __future__ import annotations

from app.config import LLMProvider, Settings
from app.llm.base import LLMClient, LLMError
from app.llm.ollama import OllamaClient

__all__ = ["LLMClient", "LLMError", "OllamaClient", "build_llm"]


def build_llm(settings: Settings) -> LLMClient:
    """Instantiate the configured LLM client."""
    if settings.llm_provider is LLMProvider.OLLAMA:
        return OllamaClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=settings.llm_temperature,
            num_ctx=settings.llm_num_ctx,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")  # pragma: no cover
