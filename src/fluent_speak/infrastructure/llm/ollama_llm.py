"""Ollama LLM adapter - Implements the LLMProvider port for local models."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Sequence

from fluent_speak.domain.port.llm_port import LLMProvider, Message
from loguru import logger

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class OllamaConfig:
    """Configuration for the Ollama LLM adapter.

    Attributes:
        host: Ollama server URL (default http://localhost:11434).
        model: Model identifier (e.g. "llama3.1", "mistral").
        timeout_sec: HTTP timeout in seconds.
    """

    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "llama3.1",
        timeout_sec: int = 120,
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec


# ---------------------------------------------------------------------------
# Ollama LLM Adapter
# ---------------------------------------------------------------------------


class OllamaLLM(LLMProvider):
    """Ollama local server provider implementing LLMProvider port."""

    NAME = "ollama"

    def __init__(self, config: OllamaConfig | None = None) -> None:
        self._config = config or OllamaConfig()

    # -- public LLMProvider methods -----------------------------------------

    async def generate(
        self,
        messages: Sequence[Message],
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 8192,
        **kwargs: Any,
    ) -> str:
        """Generate a text response via Ollama API (non-streaming)."""
        import httpx

        model_name = model or self._config.model
        url = f"{self._config.host}/api/generate"

        # Build the prompt from messages using a simple template
        prompt = _build_ollama_prompt(messages)

        payload: dict[str, Any] = {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        payload.update(kwargs)

        async with httpx.AsyncClient(timeout=self._config.timeout_sec) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

        text = data.get("response", "") or "[Ollama] Sin respuesta"
        logger.debug(f"Ollama generated {len(text.split())} tokens")
        return text

    async def generate_stream(
        self,
        messages: Sequence[Message],
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 8192,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Generate a text response via Ollama API (streaming)."""
        import httpx

        model_name = model or self._config.model
        url = f"{self._config.host}/api/generate"

        prompt = _build_ollama_prompt(messages)

        payload: dict[str, Any] = {
            "model": model_name,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        payload.update(kwargs)

        full_text_parts: list[str] = []

        async with httpx.AsyncClient(timeout=self._config.timeout_sec) as client:
            async with client.stream("POST", url, json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    # Ollama streams JSON lines
                    import json

                    try:
                        chunk = json.loads(line)
                        text_chunk = chunk.get("response", "")
                        if text_chunk:
                            full_text_parts.append(text_chunk)
                            yield text_chunk
                    except json.JSONDecodeError:
                        continue

        logger.debug(f"Ollama streamed {''.join(full_text_parts)}")

    async def list_available_models(self) -> list[str]:
        """List models available on the Ollama server."""
        import httpx

        url = f"{self._config.host}/api/tags"
        try:
            async with httpx.AsyncClient(timeout=self._config.timeout_sec) as client:
                response = await client.get(url)
                response.raise_for_status()
                data = response.json()
                models = data.get("models", [])
                return [m.get("name", "") for m in models if isinstance(m, dict)]
        except Exception as exc:  # pragma: no cover - server unavailable
            logger.warning(f"Ollama list_available_models failed: {exc}")
            return []

    # -- internal helpers ----------------------------------------------------


def _build_ollama_prompt(messages: Sequence[Message]) -> str:
    """Build a text prompt for Ollama from domain messages.

    Ollama's /generate endpoint expects a single-string prompt.
    We concatenate messages with role labels for clarity.
    """
    parts: list[str] = []
    for msg in messages:
        if msg.role == "system":
            parts.append(f"[SYSTEM]\\n{msg.content}")
        elif msg.role == "user":
            parts.append(f"[USER]\\n{msg.content}")
        elif msg.role == "assistant":
            parts.append(f"[ASSISTANT]\\n{msg.content}")
    return "\n\n".join(parts) + "\n\n[ASSISTANT]\\n"