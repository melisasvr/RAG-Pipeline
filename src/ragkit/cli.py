"""Command line: `ragkit ingest|query|stats`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import get_settings, validate_startup
from .container import build_container
from .logging_setup import configure_logging
from .pipeline import QueryOptions


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ragkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="Index documents (idempotent)")
    ing.add_argument("path", nargs="?", default=None, help="file or folder (default: DOCS_DIR)")
    ing.add_argument("--force", action="store_true", help="re-index even if unchanged")
    ing.add_argument("--prune", action="store_true", help="remove docs whose files are gone")

    q = sub.add_parser("query", help="Ask a question")
    q.add_argument("question")
    q.add_argument("--stream", action="store_true")
    q.add_argument("--no-rerank", action="store_true")
    q.add_argument("--rewrite", action="store_true")

    sub.add_parser("stats", help="Show index stats")
    args = p.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)
    validate_startup(settings, require_key=args.cmd == "query")
    c = build_container(settings)

    if args.cmd == "ingest":
        report = c.ingestor.ingest_path(
            Path(args.path or settings.docs_dir), force=args.force, prune=args.prune
        )
        print(json.dumps(report.to_dict(), indent=2))
        return 1 if report.failed else 0

    if args.cmd == "stats":
        print(json.dumps({"chunks": c.store.count(), "documents": c.db.list_documents()}, indent=2))
        return 0

    opts = QueryOptions(
        rewrite=args.rewrite or None, use_reranker=False if args.no_rerank else None
    )
    if args.stream:
        for event in c.pipeline.stream(args.question, opts):
            if event["type"] == "token":
                sys.stdout.write(event["text"])
                sys.stdout.flush()
            elif event["type"] == "done":
                print("\n\n" + json.dumps(event["result"].public()["sources"], indent=2))
    else:
        print(json.dumps(c.pipeline.answer(args.question, opts).public(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
