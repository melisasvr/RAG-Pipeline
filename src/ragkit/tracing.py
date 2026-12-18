"""OpenTelemetry / OpenInference tracing helpers (Arize Phoenix backend).

Spans take an explicit parent context instead of relying on the "current" span.
That keeps streaming generators safe when they hop between worker threads.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import structlog
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import Span, Status, StatusCode

from .config import Settings
from .schemas import RetrievedChunk

log = structlog.get_logger()


def setup_tracing(settings: Settings) -> bool:
    """Register a global tracer provider that exports to a local Phoenix server."""
    if not settings.phoenix_enabled:
        return False
    try:
        from phoenix.otel import register

        register(
            project_name=settings.phoenix_project,
            endpoint=settings.phoenix_endpoint,
            batch=True,
            set_global_tracer_provider=True,
            auto_instrument=False,
        )
        log.info("tracing.enabled", endpoint=settings.phoenix_endpoint)
        return True
    except Exception as exc:  # tracing must never break the app
        log.warning("tracing.disabled", error=str(exc))
        return False


@contextmanager
def traced(
    name: str, kind: str, parent: Context | None = None, **attributes: Any
) -> Iterator[tuple[Span, Context]]:
    """Open a span with an OpenInference kind (CHAIN, RETRIEVER, RERANKER, LLM)."""
    attrs = {"openinference.span.kind": kind}
    attrs.update({k: v for k, v in attributes.items() if v is not None})
    span = trace.get_tracer("ragkit").start_span(name, context=parent, attributes=attrs)
    ctx = trace.set_span_in_context(span, parent)
    try:
        yield span, ctx
    except Exception as exc:
        span.record_exception(exc)
        span.set_status(Status(StatusCode.ERROR, str(exc)))
        raise
    finally:
        span.end()


def trace_id_of(span: Span) -> str | None:
    tid = span.get_span_context().trace_id
    return format(tid, "032x") if tid else None


def set_documents(span: Span, prefix: str, chunks: Sequence[RetrievedChunk]) -> None:
    """Attach documents using OpenInference semantic conventions."""
    for i, c in enumerate(chunks):
        base = f"{prefix}.{i}.document"
        span.set_attribute(f"{base}.id", c.chunk_id)
        span.set_attribute(f"{base}.content", c.text[:2000])
        span.set_attribute(f"{base}.score", float(c.rerank_score or c.fused_score))
        span.set_attribute(f"{base}.metadata", json.dumps(c.metadata, default=str))


def set_llm_attrs(
    span: Span,
    model: str,
    messages: list[dict[str, str]],
    output: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> None:
    span.set_attribute("llm.model_name", model)
    for i, m in enumerate(messages):
        span.set_attribute(f"llm.input_messages.{i}.message.role", m["role"])
        span.set_attribute(f"llm.input_messages.{i}.message.content", m["content"][:8000])
    span.set_attribute("llm.output_messages.0.message.role", "assistant")
    span.set_attribute("llm.output_messages.0.message.content", output)
    span.set_attribute("llm.token_count.prompt", prompt_tokens)
    span.set_attribute("llm.token_count.completion", completion_tokens)
    span.set_attribute("llm.token_count.total", prompt_tokens + completion_tokens)
    span.set_attribute("output.value", output)
