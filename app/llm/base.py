"""Provider-agnostic LLM interface.

The pipeline only ever asks an LLM for *structured* output validated against a
Pydantic model, so the interface is a single method: :meth:`LLMClient.generate`.
Swap Ollama for vLLM / HF Inference by implementing this class.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """The LLM could not produce a valid response (after retries)."""


class LLMClient(ABC):
    """Structured-output LLM client."""

    #: Human-readable model id, shown in the newsletter footer.
    model_name: str = "unknown"

    @abstractmethod
    async def generate(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        temperature: float | None = None,
    ) -> T:
        """Return the model's answer parsed into ``schema``.

        Raises:
            LLMError: If no schema-valid answer could be obtained.
        """

    async def check(self) -> None:  # noqa: B027 - optional hook
        """Verify the backend is reachable and the model available (optional)."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release resources (optional)."""


def schema_instructions(schema: type[BaseModel]) -> str:
    """Plain-text JSON-schema reminder appended to prompts.

    Needed for servers without constrained decoding, and helps small models
    even when decoding is constrained.
    """
    return (
        "Respond with a single JSON object (no markdown, no commentary) that matches this "
        f"JSON schema exactly:\n{json.dumps(schema.model_json_schema(), separators=(',', ':'))}"
    )
