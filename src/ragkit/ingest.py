"""Idempotent, versioned ingestion: load -> clean -> chunk -> embed -> index."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import structlog
from langchain_core.embeddings import Embeddings

from .chunking import chunk_documents
from .config import Settings
from .db import Database
from .loaders import discover_files, load_file
from .metrics import INDEX_CHUNKS
from .store import VectorStore

log = structlog.get_logger()


@dataclass
class IngestReport:
    ingested: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: list[dict[str, str]] = field(default_factory=list)
    chunks_added: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Ingestor:
    """Re-runnable ingestion. Unchanged files are skipped; changed files get a new version."""

    def __init__(
        self, settings: Settings, store: VectorStore, db: Database, embedder: Embeddings
    ) -> None:
        self.settings, self.store, self.db, self.embedder = settings, store, db, embedder
        self._lock = threading.Lock()

    def _root_for(self, path: Path, root: Path | None) -> Path:
        if root is not None:
            return Path(root).resolve()
        docs_root = self.settings.docs_dir.resolve()
        if path.is_relative_to(docs_root):
            return docs_root
        return path if path.is_dir() else path.parent

    def ingest_path(
        self, path: Path, *, force: bool = False, prune: bool = False, root: Path | None = None
    ) -> IngestReport:
        path = Path(path).resolve()
        root = self._root_for(path, root)
        report = IngestReport()
        with self._lock:
            for file in discover_files(path):
                try:
                    self._ingest_file(file, root, force, report)
                except Exception as exc:
                    log.error("ingest.failed", file=str(file), error=str(exc))
                    report.failed.append({"source": str(file), "error": str(exc)})
            if prune:
                self._prune(root, report)
        INDEX_CHUNKS.set(self.store.count())
        log.info(
            "ingest.done",
            **{k: (len(v) if isinstance(v, list) else v) for k, v in report.to_dict().items()},
        )
        return report

    def _ingest_file(self, file: Path, root: Path, force: bool, report: IngestReport) -> None:
        loaded = load_file(file, root)
        existing = self.db.get_document(loaded.doc_id)
        if existing and existing["content_hash"] == loaded.content_hash and not force:
            report.skipped.append(loaded.source)
            return
        version = existing["version"] + 1 if existing else 1
        chunks = chunk_documents(
            loaded.documents,
            self.settings.chunk_size,
            self.settings.chunk_overlap,
            loaded.doc_id,
            version,
        )
        if not chunks:
            raise ValueError("no extractable text")
        vectors = self.embedder.embed_documents([c.page_content for c in chunks])
        # Write the new version first, then drop the old one: no window with missing data.
        self.store.add_chunks(chunks, vectors)
        self.store.delete_old_versions(loaded.doc_id, version)
        self.db.upsert_document(
            doc_id=loaded.doc_id,
            source=loaded.source,
            content_hash=loaded.content_hash,
            version=version,
            chunk_count=len(chunks),
        )
        report.chunks_added += len(chunks)
        report.ingested.append({"source": loaded.source, "version": version, "chunks": len(chunks)})

    def _prune(self, root: Path, report: IngestReport) -> None:
        for doc in self.db.list_documents():
            if not (root / doc["source"]).exists():
                self.store.delete_doc(doc["doc_id"])
                self.db.delete_document(doc["doc_id"])
                report.removed.append(doc["source"])
