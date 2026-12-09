"""Ollama implementation of :class:`~app.llm.base.LLMClient`.

* Ollama >= 0.5 supports JSON-schema constrained decoding (``format=<schema>``):
  the model physically cannot emit non-conforming JSON.
* Older servers only support ``format="json"``; we then rely on the schema
  text in the prompt plus Pydantic validation, re-asking with the validation
  error on failure.
"""

from __future__ import annotations

import re
from typing import Any

import httpx
import structlog
from pydantic import BaseModel, ValidationError
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.llm.base import LLMClient, LLMError, T, schema_instructions

log = structlog.get_logger(__name__)

_MIN_SCHEMA_VERSION = (0, 5, 0)


def _parse_version(text: str) -> tuple[int, int, int]:
    major, minor, patch = ([int(n) for n in re.findall(r"\d+", text)[:3]] + [0, 0, 0])[:3]
    return major, minor, patch


class OllamaClient(LLMClient):
    """Chat completions against a local/remote Ollama server.

    Args:
        base_url: Server URL, e.g. ``http://localhost:11434``.
        model: Model tag, e.g. ``llama3.1:8b`` or ``qwen2.5:3b``.
        temperature: Default sampling temperature (keep low for faithfulness).
        num_ctx: Context window to request.
        timeout: Per-request timeout in seconds (CPU inference is slow).
        max_retries: Extra attempts when the output fails schema validation.
        transport: Optional httpx transport (tests).
    """

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.1:8b",
        temperature: float = 0.1,
        num_ctx: int = 8192,
        timeout: float = 600.0,
        max_retries: int = 2,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model_name = model
        self._temperature = temperature
        self._num_ctx = num_ctx
        self._max_retries = max_retries
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), timeout=timeout, transport=transport
        )
        self._supports_schema: bool | None = None

    async def aclose(self) -> None:
        await self._client.aclose()

    async def check(self) -> None:
        """Ensure the server is up and the model is pulled.

        Raises:
            LLMError: With an actionable message (e.g. ``ollama pull <model>``).
        """
        try:
            tags = (await self._client.get("/api/tags")).json()
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama is not reachable at {self._client.base_url}: {exc}") from exc
        names = {m.get("name") for m in tags.get("models", [])} | {
            m.get("model") for m in tags.get("models", [])
        }
        wanted = {self.model_name, f"{self.model_name}:latest"}
        if not names & wanted:
            raise LLMError(
                f"Model {self.model_name!r} is not available in Ollama. "
                f"Run: ollama pull {self.model_name}"
            )
        await self._detect_schema_support()

    async def generate(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        temperature: float | None = None,
    ) -> T:
        await self._detect_schema_support()
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"{prompt}\n\n{schema_instructions(schema)}"},
        ]
        last_error: str = ""
        for attempt in range(1, self._max_retries + 2):
            content = await self._chat(messages, schema, temperature)
            try:
                return schema.model_validate_json(_strip_fences(content))
            except ValidationError as exc:
                last_error = _short_errors(exc)
                log.warning(
                    "llm_invalid_output", model=self.model_name, attempt=attempt, error=last_error
                )
                messages = [
                    *messages,
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": "Your JSON did not match the schema: "
                        f"{last_error}. Reply again with corrected JSON only.",
                    },
                ]
        raise LLMError(f"{self.model_name} returned invalid JSON: {last_error}")

    # ------------------------------------------------------------- internals
    async def _chat(
        self, messages: list[dict[str, str]], schema: type[BaseModel], temperature: float | None
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "format": schema.model_json_schema() if self._supports_schema else "json",
            "options": {
                "temperature": self._temperature if temperature is None else temperature,
                "num_ctx": self._num_ctx,
            },
        }
        retrying = AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=2, max=20),
            retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
            reraise=True,
        )
        try:
            async for attempt in retrying:
                with attempt:
                    response = await self._client.post("/api/chat", json=payload)
                    if response.status_code == 404:
                        raise LLMError(
                            f"Ollama: model {self.model_name!r} not found "
                            f"(run `ollama pull {self.model_name}`)"
                        )
                    response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
        data = response.json()
        log.debug(
            "llm_call",
            model=self.model_name,
            prompt_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
            seconds=round((data.get("total_duration") or 0) / 1e9, 1),
        )
        return str(data.get("message", {}).get("content", ""))

    async def _detect_schema_support(self) -> None:
        if self._supports_schema is not None:
            return
        try:
            version = (await self._client.get("/api/version")).json().get("version", "0")
        except (httpx.HTTPError, ValueError):
            version = "0"
        self._supports_schema = _parse_version(version) >= _MIN_SCHEMA_VERSION
        log.info(
            "ollama_detected",
            version=version,
            constrained_decoding=self._supports_schema,
            model=self.model_name,
        )


def _strip_fences(text: str) -> str:
    """Remove ```json fences some models add despite instructions."""
    text = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    return match.group(1) if match else text


def _short_errors(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
        for err in exc.errors()[:5]
    )
