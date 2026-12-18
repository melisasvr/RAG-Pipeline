"""Plain data containers shared across modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievedChunk:
    """A chunk plus every score we computed for it."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    vector_sim: float | None = None
    bm25_score: float | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None

    @property
    def source(self) -> str:
        return str(self.metadata.get("source", "unknown"))

    @property
    def relevance(self) -> float:
        """Best available relevance signal."""
        if self.rerank_score is not None:
            return self.rerank_score
        return self.vector_sim or 0.0

    def to_source(self, index: int, snippet_chars: int = 240) -> dict[str, Any]:
        """Citation payload returned to API clients."""
        return {
            "index": index,
            "source": self.source,
            "page": self.metadata.get("page"),
            "chunk_id": self.chunk_id,
            "score": round(float(self.relevance), 4),
            "snippet": self.text.strip()[:snippet_chars],
        }


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    reranked: bool
    max_relevance: float
    timings: dict[str, float] = field(default_factory=dict)


@dataclass
class RAGResult:
    request_id: str
    question: str
    answer: str
    abstained: bool = False
    abstain_reason: str | None = None
    search_query: str | None = None
    sources: list[dict[str, Any]] = field(default_factory=list)
    retrieved: list[RetrievedChunk] = field(default_factory=list)  # raw top-k, for eval
    contexts: list[str] = field(default_factory=list)  # texts actually sent to the LLM
    timings: dict[str, float] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)
    cached: bool = False
    trace_id: str | None = None

    def public(self) -> dict[str, Any]:
        """JSON-safe view for API responses."""
        return {
            "request_id": self.request_id,
            "answer": self.answer,
            "abstained": self.abstained,
            "abstain_reason": self.abstain_reason,
            "search_query": self.search_query,
            "sources": self.sources,
            "timings": {k: round(v, 4) for k, v in self.timings.items()},
            "usage": self.usage,
            "cached": self.cached,
            "trace_id": self.trace_id,
        }
