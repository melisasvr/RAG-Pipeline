import json

from fastapi.testclient import TestClient

from ragkit.api import create_app
from tests.conftest import DOCS


def _client(container):
    return TestClient(create_app(lambda: container))


def test_health_ingest_query_feedback_metrics(container, settings):
    with _client(container) as client:
        assert client.get("/health").json()["status"] == "ok"

        r = client.post("/ingest", json={})
        assert r.status_code == 200 and len(r.json()["ingested"]) == len(DOCS)
        assert client.post("/ingest", json={"path": "../../etc"}).status_code == 400

        r = client.post("/query", json={"question": "How many plans does Nimbus offer?"})
        body = r.json()
        assert r.status_code == 200 and body["sources"] and not body["abstained"]

        fb = client.post("/feedback", json={"request_id": body["request_id"], "rating": "up"})
        assert fb.json()["totals"] == {"up": 1}
        assert (
            client.post("/feedback", json={"request_id": "nope", "rating": "up"}).status_code == 404
        )

        assert client.post("/query", json={"question": "   "}).status_code in (400, 422)

        text = client.get("/metrics").text
        for name in (
            "rag_query_total",
            "rag_tokens_total",
            "rag_retrieval_duration_seconds",
            "groq_rate_limit_hits_total",
            "rag_cache_requests_total",
            "http_requests_total",
        ):
            assert name in text


def test_streaming_sse(container, settings):
    with _client(container) as client:
        client.post("/ingest", json={})
        with client.stream(
            "POST", "/query", json={"question": "How many plans does Nimbus offer?", "stream": True}
        ) as r:
            events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
        assert events[0]["type"] == "start" and events[-1]["type"] == "done"
        assert events[-1]["result"]["sources"]
