"""Aggregates everything the dashboard shows into one JSON payload."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prometheus_client import REGISTRY

Samples = dict[str, list[tuple[dict[str, str], float]]]


def _samples() -> Samples:
    out: Samples = defaultdict(list)
    for family in REGISTRY.collect():
        for s in family.samples:
            out[s.name].append((s.labels, s.value))
    return out


def _sum(samples: Samples, name: str, **match: str) -> float:
    return sum(
        v
        for labels, v in samples.get(name, [])
        if all(labels.get(k) == x for k, x in match.items())
    )


def _quantile(samples: Samples, base: str, q: float) -> float | None:
    """Estimate a quantile from cumulative histogram buckets (linear interpolation)."""
    merged: dict[float, float] = defaultdict(float)
    for labels, v in samples.get(f"{base}_bucket", []):
        le = labels.get("le", "+Inf")
        merged[math.inf if le == "+Inf" else float(le)] += v
    buckets = sorted(merged.items())
    if not buckets or buckets[-1][1] == 0:
        return None
    target = q * buckets[-1][1]
    prev_le, prev_count = 0.0, 0.0
    for le, count in buckets:
        if count >= target:
            if math.isinf(le):
                return prev_le
            frac = (target - prev_count) / (count - prev_count) if count > prev_count else 0.0
            return prev_le + (le - prev_le) * frac
        prev_le, prev_count = le, count
    return prev_le


def runtime_metrics() -> dict[str, Any]:
    """Live counters since the server started (read from the Prometheus registry)."""
    s = _samples()

    def hist(base: str) -> dict[str, Any]:
        return {
            "count": _sum(s, f"{base}_count"),
            "p50": _quantile(s, base, 0.5),
            "p95": _quantile(s, base, 0.95),
        }

    gauge = s.get("rag_online_faithfulness_rolling", [])
    return {
        "outcomes": {
            o: _sum(s, "rag_query_total", outcome=o)
            for o in ("answered", "abstained", "error", "cancelled")
        },
        "latency": {
            "e2e": hist("rag_query_duration_seconds"),
            "retrieval": hist("rag_retrieval_duration_seconds"),
            "rerank": hist("rag_rerank_duration_seconds"),
            "generation": hist("rag_generation_duration_seconds"),
        },
        "tokens": {
            "prompt": _sum(s, "rag_tokens_total", type="prompt"),
            "completion": _sum(s, "rag_tokens_total", type="completion"),
        },
        "rate_limit_hits": _sum(s, "groq_rate_limit_hits_total"),
        "cache": {
            "hit": _sum(s, "rag_cache_requests_total", result="hit"),
            "miss": _sum(s, "rag_cache_requests_total", result="miss"),
        },
        "guardrails": {
            labels["reason"]: v
            for labels, v in s.get("rag_guardrail_total", [])
            if "reason" in labels
        },
        "rolling_faithfulness": gauge[0][1] if gauge and gauge[0][1] else None,
    }


def latest_eval(reports_dir: Path = Path("evals/reports")) -> dict[str, Any]:
    """Newest eval report (without per-sample rows) plus a list of all runs."""
    files = sorted(reports_dir.glob("*/report.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    runs, latest = [], None
    for f in files:
        try:
            rep = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        runs.append(
            {
                "name": rep.get("name"),
                "timestamp": rep.get("timestamp"),
                "mode": rep.get("config", {}).get("mode"),
                "passed": rep.get("passed"),
            }
        )
        if latest is None:
            latest = {
                k: rep.get(k) for k in ("name", "timestamp", "config", "metrics", "gate", "passed")
            }
    return {"runs": runs, "latest": latest}


def build_stats(c) -> dict[str, Any]:
    """Payload for GET /stats. `c` is a Container."""
    s = c.settings
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {
            "generation_model": s.groq_model,
            "judge_model": s.groq_judge_model,
            "embed_model": s.embed_model,
            "rerank_model": s.rerank_model,
            "use_reranker": s.use_reranker,
            "chunk_size": s.chunk_size,
            "chunk_overlap": s.chunk_overlap,
            "final_k": s.final_k,
            "sample_rate": s.online_eval_sample_rate,
        },
        "index": {"chunks": c.store.count(), "documents": c.db.list_documents()},
        "queries": {**c.db.query_totals(), "recent": c.db.recent_queries(30)},
        "feedback": {"counts": c.db.feedback_counts(), "recent": c.db.recent_feedback()},
        "online_eval": c.db.online_eval_summary(),
        "runtime": runtime_metrics(),
        "eval": latest_eval(),
    }