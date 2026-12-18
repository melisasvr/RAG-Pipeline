"""Hybrid retrieval: BM25 + vector search fused with RRF, then cross-encoder reranking."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from opentelemetry.context import Context
from pydantic import ConfigDict, PrivateAttr
from rank_bm25 import BM25Plus

from .config import Settings
from .metrics import RERANK_LATENCY, RETRIEVAL_LATENCY
from .schemas import RetrievalResult, RetrievedChunk
from .tracing import set_documents, traced

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an the of to in on for and or is are was were be by with at as it this that from".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class CrossEncoderReranker:
    """Local ONNX cross-encoder (fastembed). Scores are squashed to probabilities in [0, 1]."""

    def __init__(self, model_name: str, cache_dir: Path | None = None) -> None:
        self.model_name = model_name
        self.cache_dir = str(cache_dir) if cache_dir else None
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._model = TextCrossEncoder(model_name=self.model_name, cache_dir=self.cache_dir)
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        logits = np.asarray(list(self._load().rerank(query, texts)), dtype=float)
        return (1.0 / (1.0 + np.exp(-logits))).tolist()


class BM25Index:
    """In-memory BM25 rebuilt lazily whenever the vector index changes."""

    def __init__(self) -> None:
        self._bm25: BM25Plus | None = None
        self._ids: list[str] = []
        self._docs: list[str] = []
        self._metas: list[dict[str, Any]] = []
        self._token: Any = object()
        self._lock = threading.Lock()

    def ensure(self, store, token: Any) -> None:
        with self._lock:
            if token == self._token:
                return
            self._ids, self._docs, self._metas = store.all_chunks()
            self._bm25 = BM25Plus([tokenize(d) for d in self._docs]) if self._docs else None
            self._token = token

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:k]
        return [
            RetrievedChunk(self._ids[i], self._docs[i], self._metas[i], bm25_score=float(scores[i]))
            for i in order
            if scores[i] > 0
        ]


class HybridRetriever(BaseRetriever):
    """LangChain-compatible hybrid retriever (usable in any LangChain chain)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    settings: Any
    store: Any
    db: Any
    embedder: Any
    reranker: Any = None
    _bm25: BM25Index = PrivateAttr(default_factory=BM25Index)

    def _fuse(
        self, vector_hits: list[RetrievedChunk], bm25_hits: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        s: Settings = self.settings
        merged: dict[str, RetrievedChunk] = {}
        for rank, hit in enumerate(vector_hits, 1):
            hit.fused_score = s.vector_weight / (s.rrf_k + rank)
            merged[hit.chunk_id] = hit
        for rank, hit in enumerate(bm25_hits, 1):
            gain = s.bm25_weight / (s.rrf_k + rank)
            if hit.chunk_id in merged:
                merged[hit.chunk_id].bm25_score = hit.bm25_score
                merged[hit.chunk_id].fused_score += gain
            else:
                hit.fused_score = gain
                merged[hit.chunk_id] = hit
        return sorted(merged.values(), key=lambda c: c.fused_score, reverse=True)

    def retrieve(
        self,
        query: str,
        *,
        k: int | None = None,
        use_reranker: bool | None = None,
        parent_ctx: Context | None = None,
    ) -> RetrievalResult:
        s: Settings = self.settings
        k = k or s.final_k
        rerank_on = (s.use_reranker if use_reranker is None else use_reranker) and (
            self.reranker is not None
        )
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        with traced("retrieval.hybrid", "RETRIEVER", parent_ctx, **{"input.value": query}) as (
            span,
            _,
        ):
            vector_hits = self.store.query(self.embedder.embed_query(query), s.retrieve_k)
            self._bm25.ensure(self.store, (self.store.count(), self.db.latest_update()))
            bm25_hits = self._bm25.search(query, s.retrieve_k)
            candidates = self._fuse(vector_hits, bm25_hits)[: s.retrieve_k]
            set_documents(span, "retrieval.documents", candidates)
        timings["retrieval_s"] = time.perf_counter() - t0
        RETRIEVAL_LATENCY.observe(timings["retrieval_s"])

        if not candidates:
            return RetrievalResult([], rerank_on, 0.0, timings)

        if not rerank_on:
            top = max((c.vector_sim or 0.0) for c in candidates)
            return RetrievalResult(candidates[:k], False, top, timings)

        t1 = time.perf_counter()
        with traced(
            "retrieval.rerank",
            "RERANKER",
            parent_ctx,
            **{"reranker.query": query, "reranker.model_name": s.rerank_model, "reranker.top_k": k},
        ) as (span, _):
            set_documents(span, "reranker.input_documents", candidates)
            scores = self.reranker.score(query, [c.text for c in candidates])
            for chunk, score in zip(candidates, scores, strict=True):
                chunk.rerank_score = float(score)
            ranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
            set_documents(span, "reranker.output_documents", ranked[:k])
        timings["rerank_s"] = time.perf_counter() - t1
        RERANK_LATENCY.observe(timings["rerank_s"])
        return RetrievalResult(ranked[:k], True, float(ranked[0].rerank_score or 0.0), timings)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        result = self.retrieve(query)
        return [
            Document(
                page_content=c.text,
                metadata={**c.metadata, "chunk_id": c.chunk_id, "score": c.relevance},
            )
            for c in result.chunks
        ]
