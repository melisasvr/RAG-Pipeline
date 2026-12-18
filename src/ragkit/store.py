"""Embedded ChromaDB vector store (persistent, no server)."""

from __future__ import annotations

from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document

from .config import Settings
from .schemas import RetrievedChunk


def _clean_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Chroma only accepts str/int/float/bool metadata values."""
    return {k: v for k, v in meta.items() if isinstance(v, str | int | float | bool)}


class VectorStore:
    def __init__(self, settings: Settings) -> None:
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(settings.chroma_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.collection_name, metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return self.collection.count()

    def add_chunks(self, chunks: list[Document], embeddings: list[list[float]], batch: int = 256):
        for i in range(0, len(chunks), batch):
            part = chunks[i : i + batch]
            self.collection.upsert(
                ids=[c.metadata["chunk_id"] for c in part],
                documents=[c.page_content for c in part],
                metadatas=[_clean_meta(c.metadata) for c in part],
                embeddings=embeddings[i : i + batch],
            )

    def delete_doc(self, doc_id: str) -> None:
        self.collection.delete(where={"doc_id": doc_id})

    def delete_old_versions(self, doc_id: str, keep_version: int) -> None:
        self.collection.delete(
            where={"$and": [{"doc_id": doc_id}, {"version": {"$ne": keep_version}}]}
        )

    def query(self, embedding: list[float], k: int) -> list[RetrievedChunk]:
        n = self.count()
        if n == 0:
            return []
        res = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(k, n),
            include=["documents", "metadatas", "distances"],
        )
        return [
            RetrievedChunk(chunk_id=i, text=d, metadata=m or {}, vector_sim=1.0 - float(dist))
            for i, d, m, dist in zip(
                res["ids"][0],
                res["documents"][0],
                res["metadatas"][0],
                res["distances"][0],
                strict=True,
            )
        ]

    def all_chunks(self) -> tuple[list[str], list[str], list[dict[str, Any]]]:
        res = self.collection.get(include=["documents", "metadatas"])
        return res["ids"], res["documents"], [m or {} for m in res["metadatas"]]
