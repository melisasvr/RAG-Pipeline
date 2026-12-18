"""Groq client: retries with exponential backoff, optional disk cache, streaming."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import diskcache
import groq
import structlog
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from .config import Settings, assert_model_allowed
from .metrics import CACHE_REQUESTS, GROQ_RATE_LIMIT_HITS, TOKENS

log = structlog.get_logger()

RETRYABLE = (groq.RateLimitError, groq.APIConnectionError, groq.InternalServerError)
_BACKOFF = wait_random_exponential(multiplier=1, max=30)


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False
    model: str = ""


def _wait(retry_state) -> float:
    """Exponential backoff with jitter, but never shorter than the server's Retry-After."""
    delay = _BACKOFF(retry_state)
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            delay = max(delay, float(response.headers.get("retry-after", 0)))
        except (TypeError, ValueError):
            pass
    return min(delay, 60.0)


class GroqLLM:
    """Thin wrapper over the official `groq` SDK."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: groq.Groq | None = None
        self._cache = diskcache.Cache(str(settings.cache_dir)) if settings.cache_enabled else None

    @property
    def client(self) -> groq.Groq:
        if self._client is None:
            if not self.settings.groq_api_key:
                raise RuntimeError("GROQ_API_KEY is not set.")
            # SDK retries are disabled: tenacity owns the retry policy.
            self._client = groq.Groq(
                api_key=self.settings.groq_api_key,
                timeout=self.settings.groq_timeout_s,
                max_retries=0,
            )
        return self._client

    def _create(self, **kwargs: Any):
        retryer = Retrying(
            retry=retry_if_exception_type(RETRYABLE),
            wait=_wait,
            stop=stop_after_attempt(self.settings.llm_max_retries),
            reraise=True,
            before_sleep=lambda rs: log.warning(
                "groq.retry", attempt=rs.attempt_number, error=type(rs.outcome.exception()).__name__
            ),
        )
        for attempt in retryer:
            with attempt:
                try:
                    return self.client.chat.completions.create(**kwargs)
                except groq.RateLimitError:
                    GROQ_RATE_LIMIT_HITS.inc()
                    raise

    # cache -----------------------------------------------------------------
    def _key(self, model: str, messages: list[dict[str, str]], temperature: float, max_tokens: int):
        payload = json.dumps(
            [model, messages, temperature, max_tokens, self.settings.groq_reasoning_effort],
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def _cache_get(self, key: str, temperature: float, model: str) -> LLMResult | None:
        if self._cache is None or temperature != 0:
            return None
        hit = self._cache.get(key)
        CACHE_REQUESTS.labels("hit" if hit else "miss").inc()
        if not hit:
            return None
        return LLMResult(hit["text"], hit["pt"], hit["ct"], cached=True, model=model)

    def _cache_set(self, key: str, temperature: float, res: LLMResult) -> None:
        if self._cache is not None and temperature == 0 and res.text:
            self._cache.set(
                key,
                {"text": res.text, "pt": res.prompt_tokens, "ct": res.completion_tokens},
                expire=self.settings.cache_ttl_s,
            )

    def _params(self, model, temperature, max_tokens) -> tuple[str, float, int]:
        model = model or self.settings.groq_model
        assert_model_allowed(model)
        return (
            model,
            self.settings.llm_temperature if temperature is None else temperature,
            max_tokens or self.settings.llm_max_tokens,
        )

    def _extra(self, model: str) -> dict[str, Any]:
        """gpt-oss models are reasoning models; keep their thinking short and cheap."""
        if "gpt-oss" in model:
            return {"reasoning_effort": self.settings.groq_reasoning_effort}
        return {}

    @staticmethod
    def _count(pt: int, ct: int) -> None:
        TOKENS.labels("prompt").inc(pt)
        TOKENS.labels("completion").inc(ct)

    # public API ------------------------------------------------------------
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
    ) -> LLMResult:
        model, temperature, max_tokens = self._params(model, temperature, max_tokens)
        key = self._key(model, messages, temperature, max_tokens)
        if use_cache and (hit := self._cache_get(key, temperature, model)):
            return hit
        resp = self._create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=max_tokens,
        )
        usage = getattr(resp, "usage", None)
        result = LLMResult(
            text=(resp.choices[0].message.content or "").strip(),
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            model=model,
        )
        self._count(result.prompt_tokens, result.completion_tokens)
        if use_cache:
            self._cache_set(key, temperature, result)
        return result

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str | LLMResult]:
        """Yield text deltas (str), then one final LLMResult with the full text and usage."""
        model, temperature, max_tokens = self._params(model, temperature, max_tokens)
        key = self._key(model, messages, temperature, max_tokens)
        if hit := self._cache_get(key, temperature, model):
            yield hit.text
            yield hit
            return
        stream = self._create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=max_tokens,
            stream=True,
        )
        parts: list[str] = []
        pt = ct = 0
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                delta = chunk.choices[0].delta.content
                parts.append(delta)
                yield delta
            usage = getattr(getattr(chunk, "x_groq", None), "usage", None) or getattr(
                chunk, "usage", None
            )
            if usage:
                pt, ct = usage.prompt_tokens or pt, usage.completion_tokens or ct
        text = "".join(parts).strip()
        if not pt:  # usage missing: rough estimate (4 chars per token)
            pt = sum(len(m["content"]) for m in messages) // 4
            ct = len(text) // 4
        result = LLMResult(text, pt, ct, model=model)
        self._count(pt, ct)
        self._cache_set(key, temperature, result)
        yield result
