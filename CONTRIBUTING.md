# Contributing to ragkit

Thanks for helping improve ragkit. This guide covers how to set up, what to run before a pull request,
and the rules that keep the project consistent.

## Ground rules

These are deliberate design constraints. Pull requests that break them will be asked to change.

- **No Docker.** Everything must run locally from a Python virtual environment. Use pip-installable or embedded alternatives for any service.
- **Groq is the only LLM provider,** accessed through the official `groq` SDK.
- **Banned models.** `llama-3.3-70b-versatile`, `llama-3.1-70b` and any variant must never be a default or be allowed by the startup check.
- **Local embeddings and reranking.** No paid embedding APIs.
- **Keep the core lean.** Heavy dependencies go in an optional extra in `pyproject.toml`, not in the base install.
- **Never commit secrets.** Keep keys in `.env`, which is git-ignored.

## Development setup

```bash
git clone <your-fork-url>
cd ragkit
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev,eval]"
cp .env.example .env                 # Windows: copy .env.example .env
```

You only need a `GROQ_API_KEY` for live queries and the full evals. The unit tests and the
retrieval-only eval run without one.

## Before opening a pull request

Run all of these and make sure they pass:

```bash
ruff format .
ruff check .
pytest -q
python -m evals.run --name pr-check --retrieval-only
```

If your change touches generation, prompts, guardrails or retrieval settings, also run a mixed smoke
sample (needs a key) and include the resulting numbers in the PR description:

```bash
python -m evals.run --name pr-smoke --limit 8 --skip-ragas
```

For retrieval or chunking changes, show a before and after comparison:

```bash
python -m evals.compare main-baseline my-change
```

## Code style

- Python 3.11+, type hints on public functions, short docstrings that say what and why.
- Formatting and linting are handled by Ruff (`line-length = 100`). Do not hand-format around it.
- Keep modules small and focused. Put new logic where it belongs rather than growing `pipeline.py`.
- Avoid new global state. Prefer passing dependencies in, as `build_container` does.

## Tests

- Unit tests live in `tests/` and must run offline: no network calls and no model downloads. Use the fakes in `tests/conftest.py` (`FakeEmbedder`, `FakeLLM`).
- Add or update tests for every behavior change and bug fix.
- Tests that need a real model or the Groq API do not belong in the default test run.

## Evaluation data

The golden set is `evals/dataset.jsonl`, one JSON object per line:

```json
{"id": "q01", "question": "...", "ground_truth": "...", "source": "pricing.md",
 "evidence": ["exact phrase copied from the source document"], "answerable": true}
```

- `evidence` phrases must appear verbatim in the source document, because retrieval metrics match on them.
- Unanswerable questions use `"answerable": false`, `"source": null` and `"evidence": []`.
- If you change the sample documents in `data/docs/`, update the dataset to match.
- Raising a threshold in `evals/thresholds.yaml` is fine with evidence. Lowering one needs a written reason in the PR.

## Pull request process

1. Open an issue first for large changes, so the approach can be agreed before you invest time.
2. Create a branch from `main` with a short descriptive name, for example `fix/stream-cancel` or `feat/score-filter`.
3. Keep PRs focused. One logical change per PR is easier to review.
4. Use clear commit messages in the imperative mood, such as `Filter low-scoring chunks before generation`.
5. Describe what changed, why, and how you tested it. Mention any new settings and update `.env.example` and the README.
6. CI must pass. The full LLM-judged eval only runs for branches in the main repository, so maintainers may run it for you on fork PRs.

## Reporting bugs and requesting features

Open an issue and include:

- what you expected and what happened,
- the exact command or request, with secrets removed,
- relevant log lines (logs are JSON, so paste the failing lines),
- your OS, Python version and the output of `pip list | grep -i -E "ragkit|groq|chromadb|fastembed"`.

For security issues, do not open a public issue. Contact the maintainers privately instead.

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).