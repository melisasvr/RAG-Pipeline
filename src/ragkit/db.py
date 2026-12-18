"""SQLite storage: document registry (versions), feedback, query log, online evals."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, source TEXT NOT NULL, content_hash TEXT NOT NULL,
    version INTEGER NOT NULL, chunk_count INTEGER NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL,
    rating TEXT NOT NULL CHECK (rating IN ('up','down')), comment TEXT, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS online_evals (
    id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL, metric TEXT NOT NULL,
    score REAL, details TEXT, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS query_log (
    request_id TEXT PRIMARY KEY, question TEXT NOT NULL, answer TEXT NOT NULL,
    abstained INTEGER NOT NULL, latency_s REAL NOT NULL, created_at TEXT NOT NULL);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Database:
    """Tiny SQLite wrapper. A fresh connection per call keeps it thread-safe."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # documents
    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self.connect() as c:
            row = c.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def upsert_document(
        self, *, doc_id: str, source: str, content_hash: str, version: int, chunk_count: int
    ) -> None:
        with self.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?)",
                (doc_id, source, content_hash, version, chunk_count, _now()),
            )

    def delete_document(self, doc_id: str) -> None:
        with self.connect() as c:
            c.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))

    def list_documents(self) -> list[dict[str, Any]]:
        with self.connect() as c:
            rows = c.execute("SELECT * FROM documents ORDER BY source").fetchall()
        return [dict(r) for r in rows]

    def latest_update(self) -> str:
        with self.connect() as c:
            return c.execute("SELECT COALESCE(MAX(updated_at), '') FROM documents").fetchone()[0]

    # query log + feedback
    def log_query(
        self, *, request_id: str, question: str, answer: str, abstained: bool, latency_s: float
    ) -> None:
        with self.connect() as c:
            c.execute(
                "INSERT OR REPLACE INTO query_log VALUES (?,?,?,?,?,?)",
                (request_id, question, answer, int(abstained), latency_s, _now()),
            )

    def query_exists(self, request_id: str) -> bool:
        with self.connect() as c:
            row = c.execute("SELECT 1 FROM query_log WHERE request_id=?", (request_id,)).fetchone()
        return row is not None

    def add_feedback(self, request_id: str, rating: str, comment: str | None) -> None:
        with self.connect() as c:
            c.execute(
                "INSERT INTO feedback (request_id, rating, comment, created_at) VALUES (?,?,?,?)",
                (request_id, rating, comment, _now()),
            )

    def feedback_counts(self) -> dict[str, int]:
        with self.connect() as c:
            rows = c.execute("SELECT rating, COUNT(*) n FROM feedback GROUP BY rating").fetchall()
        return {r["rating"]: r["n"] for r in rows}

    def add_online_eval(
        self, request_id: str, metric: str, score: float | None, details: str | None
    ) -> None:
        with self.connect() as c:
            c.execute(
                "INSERT INTO online_evals (request_id, metric, score, details, created_at)"
                " VALUES (?,?,?,?,?)",
                (request_id, metric, score, details, _now()),
            )

    # dashboard queries
    def query_totals(self) -> dict[str, Any]:
        with self.connect() as c:
            r = c.execute(
                "SELECT COUNT(*) n, COALESCE(SUM(abstained),0) a, COALESCE(AVG(latency_s),0) l"
                " FROM query_log"
            ).fetchone()
        return {"total": r["n"], "abstained": int(r["a"]), "avg_latency_s": r["l"]}

    def recent_queries(self, limit: int = 30) -> list[dict[str, Any]]:
        sql = (
            "SELECT q.request_id, q.question, q.answer, q.abstained, q.latency_s, q.created_at,"
            " (SELECT rating FROM feedback f WHERE f.request_id = q.request_id"
            "  ORDER BY f.id DESC LIMIT 1) AS rating"
            " FROM query_log q ORDER BY q.created_at DESC LIMIT ?"
        )
        with self.connect() as c:
            rows = c.execute(sql, (limit,)).fetchall()
        return [{**dict(r), "abstained": bool(r["abstained"])} for r in rows]

    def recent_feedback(self, limit: int = 8) -> list[dict[str, Any]]:
        with self.connect() as c:
            rows = c.execute(
                "SELECT request_id, rating, comment, created_at FROM feedback"
                " ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def online_eval_summary(self, limit: int = 50) -> dict[str, Any]:
        with self.connect() as c:
            rows = c.execute(
                "SELECT score FROM online_evals WHERE metric='faithfulness' AND score IS NOT NULL"
                " ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        scores = [r["score"] for r in reversed(rows)]  # oldest -> newest
        return {
            "count": len(scores),
            "mean": sum(scores) / len(scores) if scores else None,
            "recent": scores,
        }