"""Prometheus metric definitions (single process; see README for multi-worker notes)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

_LAT = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32)

HTTP_REQUESTS = Counter("http_requests_total", "HTTP requests", ["path", "status"])
HTTP_LATENCY = Histogram("http_request_duration_seconds", "HTTP latency", ["path"], buckets=_LAT)

QUERY_TOTAL = Counter("rag_query_total", "RAG queries by outcome", ["outcome"])
QUERY_LATENCY = Histogram("rag_query_duration_seconds", "End-to-end query latency", buckets=_LAT)
RETRIEVAL_LATENCY = Histogram("rag_retrieval_duration_seconds", "Hybrid retrieval", buckets=_LAT)
RERANK_LATENCY = Histogram("rag_rerank_duration_seconds", "Cross-encoder rerank", buckets=_LAT)
GENERATION_LATENCY = Histogram("rag_generation_duration_seconds", "LLM generation", buckets=_LAT)

TOKENS = Counter("rag_tokens_total", "Groq tokens used", ["type"])
GROQ_RATE_LIMIT_HITS = Counter("groq_rate_limit_hits_total", "Groq 429 responses")
CACHE_REQUESTS = Counter("rag_cache_requests_total", "LLM cache lookups", ["result"])
GUARDRAIL_EVENTS = Counter("rag_guardrail_total", "Guardrail activations", ["reason"])

ONLINE_EVALS = Counter("rag_online_eval_total", "Online evals run", ["status"])
ONLINE_FAITHFULNESS = Histogram(
    "rag_online_faithfulness", "Sampled faithfulness", buckets=(0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0)
)
ONLINE_FAITHFULNESS_ROLLING = Gauge(
    "rag_online_faithfulness_rolling", "Mean of the last 50 sampled faithfulness scores"
)
FEEDBACK = Counter("rag_feedback_total", "User feedback", ["rating"])
INDEX_CHUNKS = Gauge("rag_index_chunks", "Chunks in the vector index")
