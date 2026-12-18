"""Local ONNX embeddings (fastembed, no PyTorch), exposed as a LangChain Embeddings object."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings


def _unit(vec) -> list[float]:
    arr = np.asarray(vec, dtype=float)
    norm = np.linalg.norm(arr)
    return (arr / norm if norm else arr).tolist()


class Embedder(Embeddings):
    """Lazy-loading fastembed wrapper returning L2-normalised vectors."""

    def __init__(
        self, model_name: str, cache_dir: Path | None = None, batch_size: int = 32
    ) -> None:
        self.model_name = model_name
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(model_name=self.model_name, cache_dir=self.cache_dir)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [_unit(v) for v in self._load().embed(texts, batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list[float]:
        # query_embed applies the model's query-side handling where one exists
        return _unit(next(iter(self._load().query_embed(text))))
