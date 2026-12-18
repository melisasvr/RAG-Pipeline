"""Wires all components together (used by the API, the CLI and the eval runner)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import structlog

from .config import Settings, get_settings
from .db import Database
from .embeddings import Embedder
from .ingest import Ingestor
from .llm import GroqLLM
from .metrics import INDEX_CHUNKS
from .online_eval import OnlineEvaluator
from .pipeline import RAGPipeline
from .retrieval import CrossEncoderReranker, HybridRetriever
from .store import VectorStore

log = structlog.get_logger()


@dataclass
class Container:
    settings: Settings
    db: Database
    store: VectorStore
    embedder: Any
    reranker: Any
    llm: Any
    retriever: HybridRetriever
    pipeline: RAGPipeline
    ingestor: Ingestor
    online_eval: OnlineEvaluator

    def warmup(self) -> None:
        """Load models now so the first request is not slow."""
        try:
            self.embedder.embed_query("warmup")
            if self.reranker is not None and self.settings.use_reranker:
                self.reranker.score("warmup", ["warmup"])
        except Exception as exc:
            log.warning("warmup.failed", error=str(exc))


def build_container(
    settings: Settings | None = None,
    *,
    embedder: Any = None,
    reranker: Any = "auto",
    llm: Any = None,
) -> Container:
    """Build the object graph. Pass fakes for tests."""
    settings = settings or get_settings()
    db = Database(settings.sqlite_path)
    store = VectorStore(settings)
    embedder = embedder or Embedder(settings.embed_model, settings.model_cache_dir)
    if reranker == "auto":
        reranker = CrossEncoderReranker(settings.rerank_model, settings.model_cache_dir)
    llm = llm or GroqLLM(settings)
    retriever = HybridRetriever(
        settings=settings, store=store, db=db, embedder=embedder, reranker=reranker
    )
    INDEX_CHUNKS.set(store.count())
    return Container(
        settings,
        db,
        store,
        embedder,
        reranker,
        llm,
        retriever,
        RAGPipeline(settings, retriever, llm, db),
        Ingestor(settings, store, db, embedder),
        OnlineEvaluator(settings, llm, db),
    )
