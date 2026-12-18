"""FastAPI app: /ingest, /query (JSON or SSE), /feedback, /documents, /health, /metrics."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import groq
import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from .config import get_settings, validate_startup
from .container import Container, build_container
from .guardrails import InvalidQueryError, sanitize_query
from .logging_setup import configure_logging
from .metrics import FEEDBACK, HTTP_LATENCY, HTTP_REQUESTS
from .pipeline import QueryOptions
from .stats import build_stats
from .tracing import setup_tracing

log = structlog.get_logger()

DASHBOARD_HTML = Path(__file__).parent / "static" / "dashboard.html"


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    stream: bool = False
    rewrite: bool | None = None
    use_reranker: bool | None = None
    top_k: int | None = Field(None, ge=1, le=20)


class IngestRequest(BaseModel):
    path: str | None = Field(None, description="File or folder inside DOCS_DIR (default: all).")
    force: bool = False
    prune: bool = False


class FeedbackRequest(BaseModel):
    request_id: str
    rating: Literal["up", "down"]
    comment: str | None = Field(None, max_length=2000)


def _sse(c: Container, question: str, opts: QueryOptions) -> Iterator[str]:
    try:
        for event in c.pipeline.stream(question, opts):
            if event["type"] == "done":
                result = event["result"]
                c.online_eval.submit(result)
                event = {"type": "done", "result": result.public()}
            yield f"data: {json.dumps(event)}\n\n"
    except (groq.APIError, InvalidQueryError) as exc:
        log.error("stream.error", error=str(exc))
        yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"


def create_app(container_factory: Callable[[], Container] | None = None) -> FastAPI:
    """App factory. `container_factory` lets tests inject fakes."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if container_factory:
            container = container_factory()
        else:
            settings = get_settings()
            configure_logging(settings.log_level)
            validate_startup(settings)  # raises on banned model or missing key
            app.state.tracing = setup_tracing(settings)
            container = build_container(settings)
            container.warmup()
        app.state.container = container
        log.info(
            "startup.ready", chunks=container.store.count(), model=container.settings.groq_model
        )
        yield

    app = FastAPI(title="ragkit", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        start, status = time.perf_counter(), 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["x-request-id"] = request.headers.get(
                "x-request-id", uuid.uuid4().hex[:12]
            )
            return response
        finally:
            route = request.scope.get("route")
            path = route.path if route else "unmatched"
            if path != "/metrics":
                HTTP_REQUESTS.labels(path, str(status)).inc()
                HTTP_LATENCY.labels(path).observe(time.perf_counter() - start)

    @app.exception_handler(InvalidQueryError)
    async def _bad_query(_: Request, exc: InvalidQueryError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(groq.RateLimitError)
    async def _rate_limited(_: Request, exc: groq.RateLimitError):
        return JSONResponse(
            {"detail": "Upstream rate limit hit. Retry shortly."},
            status_code=429,
            headers={"Retry-After": "10"},
        )

    @app.exception_handler(groq.APIError)
    async def _upstream(_: Request, exc: groq.APIError):
        log.error("groq.error", error=str(exc))
        return JSONResponse({"detail": "Upstream LLM error."}, status_code=502)

    @app.post("/query")
    def query(req: QueryRequest, request: Request):
        c: Container = request.app.state.container
        opts = QueryOptions(req.rewrite, req.use_reranker, req.top_k)
        if req.stream:
            sanitize_query(req.question, c.settings.max_query_chars)  # fail fast with a 400
            return StreamingResponse(
                _sse(c, req.question, opts),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        result = c.pipeline.answer(req.question, opts)
        c.online_eval.submit(result)
        return result.public()

    @app.post("/ingest")
    def ingest(req: IngestRequest, request: Request):
        c: Container = request.app.state.container
        root = c.settings.docs_dir.resolve()
        target = (root / req.path).resolve() if req.path else root
        if not target.is_relative_to(root):
            raise HTTPException(400, "path must be inside DOCS_DIR")
        if not target.exists():
            raise HTTPException(404, f"{target} does not exist")
        return c.ingestor.ingest_path(target, force=req.force, prune=req.prune).to_dict()

    @app.get("/documents")
    def documents(request: Request):
        return request.app.state.container.db.list_documents()

    @app.post("/feedback")
    def feedback(req: FeedbackRequest, request: Request):
        c: Container = request.app.state.container
        if not c.db.query_exists(req.request_id):
            raise HTTPException(404, "unknown request_id")
        c.db.add_feedback(req.request_id, req.rating, req.comment)
        FEEDBACK.labels(req.rating).inc()
        return {"status": "recorded", "totals": c.db.feedback_counts()}

    @app.get("/health")
    def health(request: Request):
        c: Container = request.app.state.container
        return {
            "status": "ok",
            "index_chunks": c.store.count(),
            "documents": len(c.db.list_documents()),
            "groq_configured": bool(c.settings.groq_api_key),
            "models": {"generation": c.settings.groq_model, "judge": c.settings.groq_judge_model},
            "tracing": getattr(request.app.state, "tracing", False),
        }

    @app.get("/stats")
    def stats(request: Request):
        return build_stats(request.app.state.container)

    @app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
    def dashboard():
        return HTMLResponse(DASHBOARD_HTML.read_text(encoding="utf-8"))

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/dashboard")

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
