"""Generate synthetic Q/A test questions from your documents.

python -m evals.generate_synthetic --n 30 --out evals/synthetic.jsonl
Each question is grounded by an `evidence` quote that must appear verbatim in the chunk,
so unsupported generations are dropped automatically. Review before using as a gold set.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from evals.retrieval_metrics import normalize
from ragkit.chunking import chunk_documents
from ragkit.config import get_settings, validate_startup
from ragkit.llm import GroqLLM
from ragkit.loaders import discover_files, load_file

PROMPT = """From the passage below, write ONE question that a user could ask and that the passage \
fully answers, plus the short answer, plus an exact verbatim quote (max 12 words) from the passage \
that contains the answer. The question must make sense without seeing the passage.
Return ONLY JSON: {"question":"...","answer":"...","evidence":"..."}

PASSAGE:
<<PASSAGE>>"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--docs", default=None)
    p.add_argument("--out", default="evals/synthetic.jsonl")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    settings = get_settings()
    validate_startup(settings)
    llm = GroqLLM(settings)
    root = Path(args.docs or settings.docs_dir)

    chunks = []
    for f in discover_files(root):
        loaded = load_file(f, root)
        chunks += chunk_documents(
            loaded.documents, settings.chunk_size, settings.chunk_overlap, loaded.doc_id, 1
        )
    random.Random(args.seed).shuffle(chunks)

    rows: list[dict] = []
    seen: set[str] = set()
    for chunk in chunks:
        if len(rows) >= args.n:
            break
        if len(chunk.page_content) < 120:
            continue
        out = llm.chat(
            [{"role": "user", "content": PROMPT.replace("<<PASSAGE>>", chunk.page_content)}],
            model=settings.groq_judge_model,
            temperature=0,
            max_tokens=800,
        )
        m = re.search(r"\{.*\}", out.text, re.DOTALL)
        try:
            data = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            continue
        q, a, ev = (data.get(k, "").strip() for k in ("question", "answer", "evidence"))
        if not (q and a and ev) or normalize(ev) not in normalize(chunk.page_content):
            continue
        if q.lower() in seen:
            continue
        seen.add(q.lower())
        rows.append(
            {
                "id": f"syn{len(rows) + 1:03d}",
                "question": q,
                "ground_truth": a,
                "source": chunk.metadata["source"],
                "evidence": [ev],
                "answerable": True,
            }
        )
        print(f"{len(rows)}/{args.n} {q}")

    Path(args.out).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print(f"wrote {len(rows)} questions to {args.out}")


if __name__ == "__main__":
    main()
