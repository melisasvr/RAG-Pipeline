"""Ragas metrics (faithfulness, answer relevancy, context precision/recall) with a Groq judge."""

from __future__ import annotations

import math
from typing import Any

from ragkit.config import Settings
from ragkit.embeddings import Embedder

METRIC_KEYS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def run_ragas(samples: list[dict[str, Any]], settings: Settings) -> dict[str, list[float | None]]:
    """Score samples. Each needs: question, answer, contexts (list[str]), ground_truth.

    Returns {metric: [score_or_None per sample]}.
    """
    from langchain_groq import ChatGroq
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    judge = LangchainLLMWrapper(
        ChatGroq(
            model=settings.groq_judge_model,
            api_key=settings.groq_api_key,
            temperature=0,
            max_retries=6,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        Embedder(settings.embed_model, settings.model_cache_dir)
    )
    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": s["question"],
                "retrieved_contexts": s["contexts"] or [""],
                "response": s["answer"],
                "reference": s["ground_truth"],
            }
            for s in samples
        ]
    )
    # strictness=1: Groq's chat API rejects n>1, so one generation per question.
    metrics = [
        Faithfulness(),
        ResponseRelevancy(strictness=1),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
    ]
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge,
        embeddings=embeddings,
        run_config=RunConfig(timeout=180, max_retries=8, max_wait=60, max_workers=2),
        raise_exceptions=False,
        show_progress=True,
    )
    df = result.to_pandas()
    out: dict[str, list[float | None]] = {}
    for key in METRIC_KEYS:
        col = next((c for c in df.columns if key in c), None)
        if col is None:
            out[key] = [None] * len(samples)
            continue
        out[key] = [
            None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v)
            for v in df[col].tolist()
        ]
    return out
