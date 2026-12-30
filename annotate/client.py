"""Async OpenAI-compatible multimodal API client (works with Volcengine Ark / OpenAI / OpenRouter / etc.)."""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)


@dataclass
class UsageStats:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    retries: int = 0

    def add(self, usage: dict[str, Any] | None) -> None:
        self.requests += 1
        if not usage:
            return
        self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        details = usage.get("completion_tokens_details") or {}
        self.reasoning_tokens += int(details.get("reasoning_tokens", 0) or 0)


class CloudVLMClient:
    """Async client with bounded concurrency and exponential backoff for 429/5xx/network errors."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        concurrency: int = 8,
        timeout: float = 120.0,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        thinking: str = "disabled",
        max_http_retries: int = 5,
        trust_env: bool | None = None,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.thinking = thinking
        self.max_http_retries = max_http_retries
        self.sem = asyncio.Semaphore(concurrency)
        self.usage = UsageStats()
        # Bypass local proxy by default for domestic Volcengine Ark endpoints to avoid proxy bottlenecks/timeouts.
        if trust_env is None:
            trust_env = "volces.com" not in base_url.lower()
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=30.0),
            limits=httpx.Limits(max_connections=max(concurrency * 2, 16), max_keepalive_connections=concurrency),
            trust_env=trust_env,
        )

    async def __aenter__(self) -> CloudVLMClient:
        return self

    async def __aexit__(self, *exc) -> None:
        await self._client.aclose()

    def _build_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.thinking in ("disabled", "enabled", "auto"):
            payload["thinking"] = {"type": self.thinking}
        return payload

    async def chat(self, messages: list[dict[str, Any]]) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = self._build_payload(messages)
        last_err: Exception | None = None

        async with self.sem:
            for attempt in range(self.max_http_retries):
                try:
                    resp = await self._client.post(self.url, headers=headers, json=payload)
                    if resp.status_code == 200:
                        data = resp.json()
                        self.usage.add(data.get("usage"))
                        return data["choices"][0]["message"]["content"]
                    if resp.status_code in (429, 500, 502, 503, 504):
                        self.usage.retries += 1
                        wait = min(60.0, (2.0**attempt) + random.uniform(0.0, 1.0))
                        logger.warning("HTTP %d (attempt %d/%d): %s; retrying in %.1fs",
                                       resp.status_code, attempt + 1, self.max_http_retries, resp.text[:200], wait)
                        await asyncio.sleep(wait)
                        continue
                    raise RuntimeError(f"API HTTP {resp.status_code}: {resp.text[:500]}")
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_err = exc
                    self.usage.retries += 1
                    wait = min(60.0, (2.0**attempt) + random.uniform(0.0, 1.0))
                    logger.warning("Network error %s (attempt %d/%d); retrying in %.1fs",
                                   type(exc).__name__, attempt + 1, self.max_http_retries, wait)
                    await asyncio.sleep(wait)
        raise RuntimeError(f"API failed after {self.max_http_retries} attempts: {last_err}")
