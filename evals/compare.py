"""Compare eval runs.  python -m evals.compare baseline no-rerank chunk400 [--out file.md]

Each argument is a run name (evals/reports/<name>/report.json), a directory or a json path.
Deltas are shown relative to the first run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(arg: str) -> dict:
    p = Path(arg)
    if not p.exists():
        p = Path("evals/reports") / arg / "report.json"
    if p.is_dir():
        p = p / "report.json"
    return json.loads(p.read_text())


def compare(reports: list[dict]) -> str:
    keys = list(dict.fromkeys(k for r in reports for k in r["metrics"]))
    names = [r["name"] for r in reports]
    out = [
        "# Eval comparison",
        "",
        "| metric | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    base = reports[0]["metrics"]
    for key in keys:
        cells = []
        for i, r in enumerate(reports):
            v = r["metrics"].get(key)
            if v is None:
                cells.append("n/a")
            elif i == 0 or base.get(key) is None:
                cells.append(f"{v:.3f}")
            else:
                cells.append(f"{v:.3f} ({v - base[key]:+.3f})")
        out.append(f"| {key} | " + " | ".join(cells) + " |")
    out += ["", "## Configs", ""]
    for r in reports:
        c = r["config"]
        out.append(
            f"- **{r['name']}**: chunk={c['chunk_size']}/{c['chunk_overlap']}, k={c['k']}, "
            f"rerank={c['use_reranker']}, rewrite={c['query_rewrite']}, mode={c['mode']}"
        )
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out")
    args = p.parse_args()
    text = compare([_load(r) for r in args.runs])
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
