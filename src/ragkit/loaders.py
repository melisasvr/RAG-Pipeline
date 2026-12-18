"""Document loading and cleaning for PDF, Markdown and TXT."""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt"}


@dataclass
class LoadedFile:
    source: str  # path relative to the docs root, posix style
    doc_id: str  # stable id derived from `source`
    content_hash: str  # sha256 of the raw bytes (drives idempotency)
    documents: list[Document]


def doc_id_for(source: str) -> str:
    return hashlib.sha1(source.encode()).hexdigest()[:16]


def clean_text(text: str) -> str:
    """Normalise unicode, drop NULs, collapse runs of whitespace."""
    text = unicodedata.normalize("NFKC", text.replace("\x00", ""))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def discover_files(path: Path) -> list[Path]:
    """Return supported files under `path` (a file or a directory), sorted."""
    path = Path(path)
    if path.is_file():
        return [path] if path.suffix.lower() in SUPPORTED_SUFFIXES else []
    return sorted(
        p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )


def _read_pdf(raw: bytes) -> list[tuple[int, str]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def load_file(path: Path, root: Path) -> LoadedFile:
    """Load one file into LangChain Documents (one per PDF page, one for md/txt)."""
    raw = Path(path).read_bytes()
    source = Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    doc_id = doc_id_for(source)
    suffix = Path(path).suffix.lower()
    base = {
        "source": source,
        "doc_id": doc_id,
        "file_type": suffix.lstrip("."),
        "title": Path(path).stem,
    }

    docs: list[Document] = []
    if suffix == ".pdf":
        for page_no, text in _read_pdf(raw):
            cleaned = clean_text(text)
            if cleaned:
                docs.append(Document(page_content=cleaned, metadata={**base, "page": page_no}))
    else:
        cleaned = clean_text(raw.decode("utf-8", errors="replace"))
        if cleaned:
            docs.append(Document(page_content=cleaned, metadata=base))

    return LoadedFile(source, doc_id, hashlib.sha256(raw).hexdigest(), docs)
