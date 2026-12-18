"""Query pipeline: sanitize -> (rewrite) -> hybrid retrieve -> rerank -> guardrails -> generate."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import structlog

from .config import Settings
from .db import Database
from .guardrails import (
    IDK_MESSAGE,
    INJECTION_REFUSAL,
    drop_poisoned_chunks,
    has_sufficient_context,
    is_idk,
    looks_like_injection,
    sanitize_query,
)
from .llm import LLMResult
from .metrics import GENERATION_LATENCY, GUARDRAIL_EVENTS, QUERY_LATENCY, QUERY_TOTAL
from .prompts import REWRITE_PROMPT, build_messages
from .retrieval import HybridRetriever
from .schemas import RAGResult, RetrievalResult, RetrievedChunk
from .tracing import set_llm_attrs, trace_id_of, traced

log = structlog.get_logger()


@dataclass
class QueryOptions:
    rewrite: bool | None = None
    use_reranker: bool | None = None
    top_k: int | None = None


@dataclass
class _Prep:
    question: str
    search_query: str
    retrieval: RetrievalResult | None
    messages: list[dict[str, str]]
    used: list[RetrievedChunk]
    abstain_reason: str | None
    timings: dict[str, float]


class RAGPipeline:
    def __init__(
        self, settings: Settings, retriever: HybridRetriever, llm: Any, db: Database
    ) -> None:
        self.settings, self.retriever, self.llm, self.db = settings, retriever, llm, db

    # ---------------------------------------------------------------- helpers
    def _rewrite(self, question: str, ctx) -> str:
        with traced("rag.rewrite", "CHAIN", ctx, **{"input.value": question}) as (span, _):
            try:
                out = (
                    self.llm.chat(
                        [
                            {"role": "system", "content": REWRITE_PROMPT},
                            {"role": "user", "content": question},
                        ],
                        max_tokens=64,
                        temperature=0,
                    )
                    .text.strip()
                    .strip('"')
                )
            except Exception as exc:
                log.warning("rewrite.failed", error=str(exc))
                return question
            span.set_attribute("output.value", out)
            return out if 0 < len(out) <= 300 else question

    def _prepare(self, question: str, opts: QueryOptions, ctx) -> _Prep:
        s = self.settings
        q = sanitize_query(question, s.max_query_chars)
        if looks_like_injection(q):
            GUARDRAIL_EVENTS.labels("prompt_injection").inc()
            log.warning("guardrail.prompt_injection", question=q[:200])
            return _Prep(q, q, None, [], [], "prompt_injection", {})

        timings: dict[str, float] = {}
        search_q = q
        if s.use_query_rewrite if opts.rewrite is None else opts.rewrite:
            t0 = time.perf_counter()
            search_q = self._rewrite(q, ctx)
            timings["rewrite_s"] = time.perf_counter() - t0

        res = self.retriever.retrieve(
            search_q, k=opts.top_k, use_reranker=opts.use_reranker, parent_ctx=ctx
        )
        timings.update(res.timings)

        safe, dropped = drop_poisoned_chunks(res.chunks)
        if dropped:
            GUARDRAIL_EVENTS.labels("poisoned_chunk").inc(dropped)
            log.warning("guardrail.poisoned_chunks", dropped=dropped)
        if not safe or not has_sufficient_context(res.max_relevance, res.reranked, s):
            GUARDRAIL_EVENTS.labels("insufficient_context").inc()
            return _Prep(q, search_q, res, [], [], "insufficient_context", timings)

        messages, used = build_messages(q, safe, s.max_context_chars)
        return _Prep(q, search_q, res, messages, used, None, timings)

    def retrieve_chunks(self, question: str, options: QueryOptions | None = None):
        """Retrieval only (no LLM). Used by the retrieval-only eval gate."""
        opts = options or QueryOptions()
        q = sanitize_query(question, self.settings.max_query_chars)
        return self.retriever.retrieve(q, k=opts.top_k, use_reranker=opts.use_reranker)

    def _log_query(self, result: RAGResult) -> None:
        try:
            self.db.log_query(
                request_id=result.request_id,
                question=result.question,
                answer=result.answer,
                abstained=result.abstained,
                latency_s=result.timings.get("total_s", 0.0),
            )
        except Exception as exc:
            log.warning("query_log.failed", error=str(exc))

    # ------------------------------------------------------------------ public
    def stream(self, question: str, options: QueryOptions | None = None) -> Iterator[dict]:
        """Event stream: start, sources, token*, done (done carries the RAGResult object)."""
        opts = options or QueryOptions()
        request_id = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        outcome = "error"
        try:
            with traced("rag.query", "CHAIN", **{"input.value": question}) as (root, ctx):
                trace_id = trace_id_of(root)
                yield {"type": "start", "request_id": request_id, "trace_id": trace_id}
                prep = self._prepare(question, opts, ctx)
                timings = dict(prep.timings)
                raw = prep.retrieval.chunks if prep.retrieval else []

                if prep.abstain_reason:
                    text = (
                        INJECTION_REFUSAL
                        if prep.abstain_reason == "prompt_injection"
                        else IDK_MESSAGE
                    )
                    yield {"type": "token", "text": text}
                    result = RAGResult(
                        request_id,
                        prep.question,
                        text,
                        True,
                        prep.abstain_reason,
                        prep.search_query,
                        retrieved=raw,
                        timings=timings,
                        trace_id=trace_id,
                    )
                    outcome = "abstained"
                else:
                    sources = [c.to_source(i) for i, c in enumerate(prep.used, 1)]
                    yield {"type": "sources", "sources": sources}
                    model = self.settings.groq_model
                    final: LLMResult | None = None
                    tg = time.perf_counter()
                    with traced("rag.generate", "LLM", ctx, **{"llm.model_name": model}) as (g, _):
                        for item in self.llm.stream(prep.messages):
                            if isinstance(item, LLMResult):
                                final = item
                            else:
                                yield {"type": "token", "text": item}
                        assert final is not None
                        set_llm_attrs(
                            g,
                            model,
                            prep.messages,
                            final.text,
                            final.prompt_tokens,
                            final.completion_tokens,
                        )
                    timings["generation_s"] = time.perf_counter() - tg
                    GENERATION_LATENCY.observe(timings["generation_s"])

                    abstained = is_idk(final.text)
                    if abstained:
                        GUARDRAIL_EVENTS.labels("model_declined").inc()
                    result = RAGResult(
                        request_id,
                        prep.question,
                        final.text,
                        abstained,
                        "model_declined" if abstained else None,
                        prep.search_query,
                        sources=[] if abstained else sources,
                        retrieved=raw,
                        contexts=[c.text for c in prep.used],
                        timings=timings,
                        usage={
                            "prompt_tokens": final.prompt_tokens,
                            "completion_tokens": final.completion_tokens,
                        },
                        cached=final.cached,
                        trace_id=trace_id,
                    )
                    outcome = "abstained" if abstained else "answered"

                result.timings["total_s"] = time.perf_counter() - t0
                root.set_attribute("output.value", result.answer)
                self._log_query(result)
                log.info(
                    "query.done",
                    request_id=request_id,
                    outcome=outcome,
                    timings={k: round(v, 3) for k, v in result.timings.items()},
                    usage=result.usage,
                    cached=result.cached,
                )
                yield {"type": "done", "result": result}
        except GeneratorExit:
            outcome = "cancelled"
            raise
        finally:
            QUERY_LATENCY.observe(time.perf_counter() - t0)
            QUERY_TOTAL.labels(outcome).inc()

    def answer(self, question: str, options: QueryOptions | None = None) -> RAGResult:
        """Blocking variant: drains the stream and returns the final RAGResult."""
        final: RAGResult | None = None
        for event in self.stream(question, options):
            if event["type"] == "done":
                final = event["result"]
        assert final is not None
        return final
