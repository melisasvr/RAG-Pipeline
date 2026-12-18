"""Guardrails: query sanitising, prompt-injection heuristics, context sufficiency."""

from __future__ import annotations

import re

from .config import Settings
from .schemas import RetrievedChunk

IDK_MESSAGE = "I don't know based on the documents I have."
INJECTION_REFUSAL = "I can't help with that request."


class InvalidQueryError(ValueError):
    """The user's question is empty or unusable."""


_PATTERNS = [
    r"ignore\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier)\s+"
    r"(instructions?|prompts?|rules?|messages?)",
    r"disregard\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier|system)",
    r"forget\s+(everything|all|your)\s+(above|previous|prior|instructions?|rules?)",
    r"(reveal|show|print|repeat|leak|output)\s+(me\s+)?(your|the)\s+"
    r"(system|hidden|initial|original)\s+(prompt|instructions?|message)",
    r"override\s+(your|the)\s+(rules|instructions|guidelines|safety)",
    r"\bjailbreak\b",
    r"\bdeveloper\s+mode\b",
    r"\bact\s+as\s+(an?\s+)?(dan|jailbroken|unrestricted|evil)\b",
    r"<\s*/?\s*(system|assistant)\s*>",
    r"new\s+(system\s+)?instructions?\s*:",
]
_INJECTION = [re.compile(p, re.IGNORECASE) for p in _PATTERNS]
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_query(query: str, max_chars: int) -> str:
    """Strip control chars, collapse whitespace, cap length. Raises on empty input."""
    q = _CONTROL.sub("", query or "")
    q = re.sub(r"[ \t]+", " ", q).strip()[:max_chars]
    if not q:
        raise InvalidQueryError("Question must not be empty.")
    return q


def looks_like_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION)


def drop_poisoned_chunks(chunks: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], int]:
    """Remove retrieved chunks that try to instruct the model (indirect injection)."""
    safe = [c for c in chunks if not looks_like_injection(c.text)]
    return safe, len(chunks) - len(safe)


def has_sufficient_context(max_relevance: float, reranked: bool, settings: Settings) -> bool:
    """Is the best retrieved evidence good enough to attempt an answer?"""
    threshold = settings.min_rerank_score if reranked else settings.min_vector_sim
    return max_relevance >= threshold


def is_idk(answer: str) -> bool:
    return answer.strip().lower().replace("\u2019", "'").startswith("i don't know")
