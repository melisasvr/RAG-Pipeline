"""Central configuration (pydantic-settings, reads .env)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BANNED_MODEL_MARKERS = ("llama-3.3-70b", "llama-3.1-70b")


class BannedModelError(ValueError):
    """Raised when a forbidden Groq model is configured."""


def assert_model_allowed(model: str) -> None:
    """Raise BannedModelError if `model` belongs to a banned family (any variant)."""
    name = model.strip().lower()
    if not name:
        raise BannedModelError("Model name must not be empty.")
    for marker in BANNED_MODEL_MARKERS:
        if marker in name:
            raise BannedModelError(
                f"Model '{model}' is not allowed (matches banned family '{marker}')."
            )


class Settings(BaseSettings):
    """All runtime settings. Env var names are the upper-cased field names."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    # Groq
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    groq_judge_model: str = "openai/gpt-oss-120b"
    groq_timeout_s: float = 60.0
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1500  # reasoning models spend part of this on thinking
    groq_reasoning_effort: str = "low"  # only sent to openai/gpt-oss-* models
    llm_max_retries: int = 6

    # Local models
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"  # 80 MB; bge-reranker-base is 1 GB
    use_reranker: bool = True
    use_query_rewrite: bool = False

    # Paths
    docs_dir: Path = Path("data/docs")
    chroma_dir: Path = Path("data/chroma")
    sqlite_path: Path = Path("data/app.db")
    cache_dir: Path = Path("data/cache")
    model_cache_dir: Path = Path("data/models")
    collection_name: str = "documents"

    # Chunking / retrieval
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieve_k: int = 20
    final_k: int = 5
    rrf_k: int = 60
    vector_weight: float = 1.0
    bm25_weight: float = 1.0
    min_rerank_score: float = 0.05
    min_vector_sim: float = 0.40
    max_query_chars: int = 2000
    max_context_chars: int = 12000

    # Cache
    cache_enabled: bool = True
    cache_ttl_s: int = 86400

    # Observability
    phoenix_enabled: bool = True
    phoenix_endpoint: str = "http://localhost:6006/v1/traces"
    phoenix_project: str = "rag-pipeline"
    online_eval_sample_rate: float = 0.1
    online_faithfulness_alert: float = 0.70
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _check(self) -> Settings:
        assert_model_allowed(self.groq_model)
        assert_model_allowed(self.groq_judge_model)
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.final_k > self.retrieve_k:
            raise ValueError("FINAL_K must be <= RETRIEVE_K")
        return self


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance."""
    return Settings()


def validate_startup(settings: Settings, *, require_key: bool = True) -> None:
    """Startup check: banned models raise, missing key raises (when required)."""
    assert_model_allowed(settings.groq_model)
    assert_model_allowed(settings.groq_judge_model)
    if require_key and not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and fill it in.")
