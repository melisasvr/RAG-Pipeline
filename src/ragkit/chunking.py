"""Recursive chunking with deterministic, versioned chunk ids."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    docs: list[Document], chunk_size: int, chunk_overlap: int, doc_id: str, version: int
) -> list[Document]:
    """Split documents and stamp chunk_id / chunk_index / version metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    for i, chunk in enumerate(chunks):
        chunk.metadata.update(
            chunk_index=i, doc_id=doc_id, version=version, chunk_id=f"{doc_id}-v{version}-{i:04d}"
        )
    return chunks
