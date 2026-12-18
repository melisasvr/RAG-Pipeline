import hashlib
import re

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings

from ragkit.config import Settings
from ragkit.container import build_container
from ragkit.llm import LLMResult


class FakeEmbedder(Embeddings):
    """Deterministic bag-of-words hashing embedder (no model download)."""

    dim = 256

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    def __init__(self, text: str = "Nimbus offers four plans [1]."):
        self.text, self.calls = text, 0

    def _res(self):
        return LLMResult(self.text, 120, 12, model="fake")

    def chat(self, messages, **kw):
        self.calls += 1
        return self._res()

    def stream(self, messages, **kw):
        self.calls += 1
        for word in self.text.split(" "):
            yield word + " "
        yield self._res()


DOCS = {
    "plans.md": "# Plans\n\nNimbus offers four plans: Free, Personal, Team, and Enterprise.\n\n"
    "The Free plan includes 5 GB of storage.",
    "security.md": "# Security\n\nFiles are encrypted at rest with AES-256 "
    "and in transit with TLS 1.3.",
}


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        groq_api_key="test",
        chroma_dir=tmp_path / "chroma",
        sqlite_path=tmp_path / "app.db",
        cache_dir=tmp_path / "cache",
        docs_dir=tmp_path / "docs",
        phoenix_enabled=False,
        use_reranker=False,
        cache_enabled=False,
        chunk_size=300,
        chunk_overlap=50,
        min_vector_sim=0.15,
        online_eval_sample_rate=0.0,
    )


@pytest.fixture
def container(settings):
    settings.docs_dir.mkdir(parents=True)
    for name, text in DOCS.items():
        (settings.docs_dir / name).write_text(text)
    return build_container(settings, embedder=FakeEmbedder(), reranker=None, llm=FakeLLM())
