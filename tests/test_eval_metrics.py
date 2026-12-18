from evals.compare import compare
from evals.retrieval_metrics import aggregate, evidence_ranks, score_question
from evals.run import check_thresholds


def test_evidence_ranks_and_scores():
    chunks = ["nothing here", "The Free plan includes **5 GB** of storage", "other"]
    assert evidence_ranks(chunks, ["5 gb of storage", "missing phrase"]) == [2, None]
    s = score_question(chunks, ["5 GB of storage"], k=3)
    assert s == {"hit": 1.0, "rr": 0.5, "recall": 1.0}
    assert score_question(chunks, ["5 GB of storage"], k=1)["hit"] == 0.0


def test_aggregate():
    agg = aggregate([{"hit": 1, "rr": 1.0, "recall": 1.0}, {"hit": 0, "rr": 0.0, "recall": 0.0}])
    assert agg == {"hit_rate_at_k": 0.5, "mrr": 0.5, "recall_at_k": 0.5}


def test_threshold_gate():
    rules = {"min": {"faithfulness": 0.7, "mrr": 0.5}, "max": {"false_abstain_rate": 0.1}}
    ok = check_thresholds(
        {"faithfulness": 0.8, "mrr": 0.9, "false_abstain_rate": 0.0}, rules, set()
    )
    assert all(r["passed"] for r in ok)
    bad = check_thresholds(
        {"faithfulness": 0.6, "mrr": 0.9, "false_abstain_rate": 0.0}, rules, set()
    )
    assert [r["metric"] for r in bad if not r["passed"]] == ["faithfulness"]
    missing = check_thresholds({"mrr": 0.9}, rules, set())
    assert not all(r["passed"] for r in missing)
    skipped = check_thresholds({"mrr": 0.9}, rules, {"faithfulness", "false_abstain_rate"})
    assert all(r["passed"] for r in skipped)


def test_compare_shows_deltas():
    a = {
        "name": "a",
        "metrics": {"mrr": 0.8},
        "config": dict(
            chunk_size=800,
            chunk_overlap=1,
            k=5,
            use_reranker=True,
            query_rewrite=False,
            mode="full",
        ),
    }
    b = {"name": "b", "metrics": {"mrr": 0.6}, "config": {**a["config"], "use_reranker": False}}
    assert "0.600 (-0.200)" in compare([a, b])
