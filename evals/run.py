"""Offline eval runner.  python -m evals.run --name baseline

Builds an isolated index for the run, answers every dataset question, computes retrieval metrics,
abstention metrics, latency and (unless skipped) Ragas metrics, writes report.json + report.md
and exits 1 if any threshold in evals/thresholds.yaml is violated.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from evals.ragas_eval import METRIC_KEYS, run_ragas
from evals.retrieval_metrics import aggregate, score_question
from ragkit.config import get_settings, validate_startup
from ragkit.container import build_container
from ragkit.logging_setup import configure_logging
from ragkit.pipeline import QueryOptions

RETRIEVAL_KEYS = {"hit_rate_at_k", "mrr", "recall_at_k"}
GENERATION_KEYS = {"abstention_accuracy", "false_abstain_rate", "latency_p95_s"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="baseline")
    p.add_argument("--dataset", default="evals/dataset.jsonl")
    p.add_argument("--docs", default=None, help="defaults to DOCS_DIR")
    p.add_argument("--thresholds", default="evals/thresholds.yaml")
    p.add_argument("--out-dir", default="evals/reports")
    p.add_argument("--chunk-size", type=int)
    p.add_argument("--chunk-overlap", type=int)
    p.add_argument("--top-k", type=int)
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--rewrite", action="store_true")
    p.add_argument("--limit", type=int, help="only the first N dataset rows")
    p.add_argument("--retrieval-only", action="store_true", help="no LLM calls, no key needed")
    p.add_argument("--skip-ragas", action="store_true")
    p.add_argument("--no-gate", action="store_true", help="never exit non-zero")
    return p.parse_args(argv)


def load_dataset(path: str, limit: int | None) -> list[dict[str, Any]]:
    """Read the JSONL dataset. With `limit`, take a mixed sample: round-robin across source docs
    and the unanswerable group, so a small run still covers every document and the guardrail."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not limit or limit >= len(rows):
        return rows
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row.get("source") or "__unanswerable__", []).append(row)
    picked: list[dict[str, Any]] = []
    while len(picked) < limit and any(groups.values()):
        for rows_in_group in groups.values():
            if rows_in_group and len(picked) < limit:
                picked.append(rows_in_group.pop(0))
    return picked


def _mean(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None and not math.isnan(v)]
    return sum(clean) / len(clean) if clean else None


def check_thresholds(
    metrics: dict[str, float | None], rules: dict[str, dict[str, float]], skipped: set[str]
) -> list[dict[str, Any]]:
    """Evaluate every rule. A metric that should exist but is missing counts as a failure."""
    results = []
    for kind, op in (("min", lambda v, t: v >= t), ("max", lambda v, t: v <= t)):
        for key, bound in (rules.get(kind) or {}).items():
            if key in skipped:
                continue
            value = metrics.get(key)
            ok = value is not None and op(value, bound)
            results.append(
                {"metric": key, "rule": kind, "threshold": bound, "value": value, "passed": ok}
            )
    return results


def render_markdown(report: dict[str, Any]) -> str:
    cfg, m = report["config"], report["metrics"]
    lines = [
        f"# RAG eval report: {report['name']}",
        "",
        f"Generated {report['timestamp']}",
        "",
        "## Config",
        "",
    ]
    lines += [f"- `{k}`: {v}" for k, v in cfg.items()]
    lines += ["", "## Metrics", "", "| metric | value |", "|---|---|"]
    lines += [f"| {k} | {'n/a' if v is None else f'{v:.3f}'} |" for k, v in m.items()]
    if report["gate"]:
        lines += [
            "",
            "## Gate",
            "",
            "| metric | rule | threshold | value | result |",
            "|---|---|---|---|---|",
        ]
        for g in report["gate"]:
            val = "n/a" if g["value"] is None else f"{g['value']:.3f}"
            lines.append(
                f"| {g['metric']} | {g['rule']} | {g['threshold']} | {val} | "
                f"{'PASS' if g['passed'] else 'FAIL'} |"
            )
    worst = sorted(
        (s for s in report["samples"] if s.get("faithfulness") is not None),
        key=lambda s: s["faithfulness"],
    )[:5]
    if worst:
        lines += ["", "## Lowest faithfulness", ""]
        lines += [f"- `{s['id']}` ({s['faithfulness']:.2f}): {s['question']}" for s in worst]
    missed = [s["id"] for s in report["samples"] if s["answerable"] and s.get("hit") == 0.0]
    if missed:
        lines += ["", "## Retrieval misses", "", ", ".join(f"`{i}`" for i in missed)]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base = get_settings()
    configure_logging("WARNING")
    validate_startup(base, require_key=not args.retrieval_only)

    run_root = Path(".eval_runs") / args.name
    shutil.rmtree(run_root, ignore_errors=True)
    update: dict[str, Any] = {
        "chroma_dir": run_root / "chroma",
        "sqlite_path": run_root / "app.db",
        "phoenix_enabled": False,
        "online_eval_sample_rate": 0.0,
    }
    if args.chunk_size:
        update["chunk_size"] = args.chunk_size
    if args.chunk_overlap:
        update["chunk_overlap"] = args.chunk_overlap
    if args.top_k:
        update["final_k"] = args.top_k
    if args.no_rerank:
        update["use_reranker"] = False
    settings = base.model_copy(update=update)
    if settings.chunk_overlap >= settings.chunk_size:
        sys.exit("chunk overlap must be smaller than chunk size")

    container = build_container(settings)
    docs_dir = Path(args.docs or settings.docs_dir)
    ingest = container.ingestor.ingest_path(docs_dir, root=docs_dir)
    print(f"[{args.name}] indexed {ingest.chunks_added} chunks from {len(ingest.ingested)} files")

    rows = load_dataset(args.dataset, args.limit)
    opts = QueryOptions(rewrite=True if args.rewrite else None)
    k = settings.final_k
    samples: list[dict[str, Any]] = []
    per_q_retrieval: list[dict[str, float]] = []

    for i, row in enumerate(rows, 1):
        sample: dict[str, Any] = {
            "id": row["id"],
            "question": row["question"],
            "ground_truth": row["ground_truth"],
            "answerable": row["answerable"],
            "evidence": row["evidence"],
        }
        if args.retrieval_only:
            chunks = container.pipeline.retrieve_chunks(row["question"], opts).chunks
            sample.update(
                answer="", contexts=[c.text for c in chunks], abstained=None, latency_s=None
            )
        else:
            res = container.pipeline.answer(row["question"], opts)
            chunks = res.retrieved
            sample.update(
                answer=res.answer,
                contexts=res.contexts or [c.text for c in chunks],
                abstained=res.abstained,
                abstain_reason=res.abstain_reason,
                latency_s=res.timings.get("total_s"),
                usage=res.usage,
                cached=res.cached,
                sources=[s["source"] for s in res.sources],
            )
        if row["answerable"]:
            sc = score_question([c.text for c in chunks], row["evidence"], k)
            sample.update(hit=sc["hit"], rr=sc["rr"], recall=sc["recall"])
            per_q_retrieval.append(sc)
        samples.append(sample)
        print(f"  {i}/{len(rows)} {row['id']}", end="\r", flush=True)
    print()

    metrics: dict[str, float | None] = dict(aggregate(per_q_retrieval))
    skipped: set[str] = set()

    if args.retrieval_only:
        skipped = set(METRIC_KEYS) | GENERATION_KEYS
    else:
        unans = [s for s in samples if not s["answerable"]]
        ans = [s for s in samples if s["answerable"]]
        metrics["abstention_accuracy"] = (
            sum(s["abstained"] for s in unans) / len(unans) if unans else None
        )
        metrics["false_abstain_rate"] = sum(s["abstained"] for s in ans) / len(ans) if ans else None
        lat = sorted(s["latency_s"] for s in samples if s["latency_s"] is not None)
        metrics["latency_p50_s"] = statistics.median(lat) if lat else None
        metrics["latency_p95_s"] = lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else None
        metrics["tokens_total"] = float(
            sum(
                s.get("usage", {}).get("prompt_tokens", 0)
                + s.get("usage", {}).get("completion_tokens", 0)
                for s in samples
            )
        )

        if args.skip_ragas:
            skipped |= set(METRIC_KEYS)
        else:
            print(f"[{args.name}] running Ragas with judge {settings.groq_judge_model} ...")
            scored = run_ragas(ans, settings)
            for key in METRIC_KEYS:
                metrics[key] = _mean(scored[key])
                for s, v in zip(ans, scored[key], strict=True):
                    s[key] = v
            for s in ans:
                s["faithfulness"] = s.get("faithfulness")

    rules = yaml.safe_load(Path(args.thresholds).read_text()) or {}
    gate = check_thresholds(metrics, rules, skipped)

    report = {
        "name": args.name,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "k": k,
            "use_reranker": settings.use_reranker,
            "query_rewrite": args.rewrite,
            "embed_model": settings.embed_model,
            "rerank_model": settings.rerank_model,
            "generation_model": settings.groq_model,
            "judge_model": settings.groq_judge_model,
            "dataset": args.dataset,
            "questions": len(rows),
            "mode": ("retrieval-only" if args.retrieval_only else "full"),
        },
        "metrics": metrics,
        "gate": gate,
        "passed": all(g["passed"] for g in gate),
        "samples": samples,
    }
    out = Path(args.out_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (out / "report.md").write_text(render_markdown(report))
    print((out / "report.md").read_text())

    if not report["passed"] and not args.no_gate:
        print("GATE FAILED:", [g["metric"] for g in gate if not g["passed"]], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())