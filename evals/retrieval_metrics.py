"""Retrieval metrics: hit rate, MRR and recall@k, using evidence strings as ground truth.

A chunk counts as relevant when it contains one of the question's evidence phrases.
That stays valid when chunk size changes, unlike chunk-id labels.
"""

from __future__ import annotations

import re


def normalize(text: str) -> str:
    text = text.lower().replace("\u2019", "'").replace("*", "").replace("`", "")
    return re.sub(r"\s+", " ", text).strip()


def evidence_ranks(chunk_texts: list[str], evidence: list[str]) -> list[int | None]:
    """1-based rank of the first chunk containing each evidence phrase (None if missing)."""
    norm = [normalize(t) for t in chunk_texts]
    ranks: list[int | None] = []
    for ev in evidence:
        e = normalize(ev)
        ranks.append(next((i for i, t in enumerate(norm, 1) if e in t), None))
    return ranks


def score_question(chunk_texts: list[str], evidence: list[str], k: int) -> dict[str, float]:
    found = [r for r in evidence_ranks(chunk_texts[:k], evidence) if r is not None]
    return {
        "hit": 1.0 if found else 0.0,
        "rr": 1.0 / min(found) if found else 0.0,
        "recall": len(found) / len(evidence) if evidence else 0.0,
    }


def aggregate(per_question: list[dict[str, float]]) -> dict[str, float]:
    if not per_question:
        return {}
    n = len(per_question)
    return {
        "hit_rate_at_k": sum(q["hit"] for q in per_question) / n,
        "mrr": sum(q["rr"] for q in per_question) / n,
        "recall_at_k": sum(q["recall"] for q in per_question) / n,
    }
