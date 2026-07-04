"""
Multi-provider LLM client.

The app is designed to run offline by default through a local
OpenAI-compatible server such as Ollama, llama.cpp, or LM Studio.
Cloud providers remain optional for development and comparison.
"""

import os
import logging
from typing import AsyncIterator

from openai import AsyncOpenAI

logger = logging.getLogger("voiceinject.agent")

# Provider configs: name -> (env_key, default_base_url, default_model)
PROVIDERS = {
    "local": ("LOCAL_LLM_API_KEY", "http://127.0.0.1:11434/v1", "qwen2.5:1.5b"),
    "deepseek": ("DEEPSEEK_API_KEY", "https://api.deepseek.com", "deepseek-chat"),
    "openai": ("OPENAI_API_KEY", "https://api.openai.com/v1", "gpt-4o"),
    "claude": ("ANTHROPIC_API_KEY", "https://api.anthropic.com/v1", "claude-sonnet-4-6-20250514"),
}


class LLMClient:
    """Unified LLM client supporting multiple providers via OpenAI-compatible API."""

    def __init__(self):
        self._clients: dict[str, AsyncOpenAI] = {}
        self._models: dict[str, str] = {}
        self._active_provider = os.getenv("LLM_PROVIDER", "local")
        self._init_providers()

    def _init_providers(self):
        for name, (env_key, default_url, default_model) in PROVIDERS.items():
            api_key = os.getenv(env_key)
            if name == "local":
                api_key = api_key or "local"
            if not api_key:
                continue

            env_prefix = name.upper()
            base_url = os.getenv(f"{env_prefix}_BASE_URL", default_url)
            model = os.getenv(f"{env_prefix}_MODEL", default_model)

            # Claude uses OpenAI-compatible endpoint (via proxy or Anthropic's OpenAI adapter)
            # For native Anthropic SDK, we'd need a separate path, but OpenAI compat is simpler
            self._clients[name] = AsyncOpenAI(api_key=api_key, base_url=base_url)
            self._models[name] = model
            logger.info(f"[LLM] Provider '{name}' initialized: model={model}")

        if self._active_provider not in self._clients:
            # Fallback to first available
            if self._clients:
                self._active_provider = next(iter(self._clients))
                logger.warning(f"[LLM] Preferred provider not available, using '{self._active_provider}'")
            else:
                logger.error("[LLM] No LLM providers configured!")

    @property
    def active_provider(self) -> str:
        return self._active_provider

    @property
    def active_model(self) -> str:
        return self._models.get(self._active_provider, "unknown")

    @property
    def available_providers(self) -> list[str]:
        return list(self._clients.keys())

    def set_provider(self, name: str, model: str | None = None):
        if name not in self._clients:
            raise ValueError(f"Provider '{name}' not configured (missing API key)")
        self._active_provider = name
        if model:
            self._models[name] = model
        logger.info(f"[LLM] Switched to: {name}/{self._models[name]}")

    async def chat(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 4000,
        tools: list[dict] | None = None,
    ) -> str:
        """Single-shot chat completion. Returns the full response text."""
        client = self._clients[self._active_provider]
        model = self._models[self._active_provider]

        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools

        response = await client.chat.completions.create(**kwargs)

        msg = response.choices[0].message

        # Handle tool calls
        if msg.tool_calls:
            return msg  # Return full message for tool call handling

        return msg.content.strip() if msg.content else ""

    async def stream(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 4000,
    ) -> AsyncIterator[str]:
        """Streaming chat completion. Yields text chunks."""
        client = self._clients[self._active_provider]
        model = self._models[self._active_provider]

        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        async for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def close(self):
        for client in self._clients.values():
            await client.close()
