from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-base"

_lock = threading.RLock()
_model: SentenceTransformer | None = None
_index: faiss.IndexFlatIP | None = None
_records: list[dict[str, Any]] = []
_embeddings: list[np.ndarray] = []
_indexed_sources: set[str] = set()


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def _ensure_index(dimension: int) -> faiss.IndexFlatIP:
    global _index
    if _index is None:
        _index = faiss.IndexFlatIP(dimension)
    return _index


def _encode_passages(texts: list[str]) -> np.ndarray:
    prefixed = [f"passage: {text}" for text in texts]
    vectors = _get_model().encode(
        prefixed,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def _encode_queries(texts: list[str]) -> np.ndarray:
    prefixed = [f"query: {text}" for text in texts]
    vectors = _get_model().encode(
        prefixed,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def add_chunks(chunks: list[dict[str, Any]]) -> int:
    """Append new chunks to the live FAISS index without resetting it."""
    if not chunks:
        return 0

    valid_chunks = [chunk for chunk in chunks if chunk.get("text")]
    texts = [chunk["text"] for chunk in valid_chunks]
    if not valid_chunks:
        return 0

    embeddings = _encode_passages(texts)

    with _lock:
        index = _ensure_index(int(embeddings.shape[1]))
        index.add(embeddings)

        added = 0
        for chunk, embedding in zip(valid_chunks, embeddings):
            record = dict(chunk)
            record["embedding_id"] = len(_embeddings)
            _records.append(record)
            _embeddings.append(embedding)
            _indexed_sources.add(record["source"])
            added += 1

    return added


def search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    with _lock:
        if _index is None or not _records:
            return []
        limit = min(top_k, len(_records))

    query_vector = _encode_queries([query])
    scores, indices = _index.search(query_vector, limit)
    results: list[dict[str, Any]] = []

    with _lock:
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            record = dict(_records[idx])
            record["score"] = float(score)
            results.append(record)

    return results


def has_source(source: str) -> bool:
    with _lock:
        return source in _indexed_sources


def get_all_sources() -> list[str]:
    with _lock:
        return sorted(_indexed_sources)


def get_all_records() -> list[dict[str, Any]]:
    with _lock:
        return [dict(record) for record in _records]


def get_chunks_by_source(source: str) -> list[dict[str, Any]]:
    with _lock:
        return [dict(record) for record in _records if record["source"] == source]


def get_document_text(source: str, max_chars: int = 12000) -> str:
    chunks = get_chunks_by_source(source)
    ordered = sorted(chunks, key=lambda item: (item["page"], item["chunk_id"]))
    text = "\n\n".join(chunk["text"] for chunk in ordered)
    return text[:max_chars]


def get_top_chunks_by_source(source: str, limit: int = 20) -> list[dict[str, Any]]:
    chunks = get_chunks_by_source(source)
    return sorted(chunks, key=lambda item: (item["page"], item["chunk_id"]))[:limit]


def get_document_list() -> list[dict[str, Any]]:
    """Return list of loaded documents with their stats."""
    with _lock:
        sources = sorted(_indexed_sources)
        result = []
        for source in sources:
            chunks = [r for r in _records if r["source"] == source]
            pages = sorted({c["page"] for c in chunks})
            result.append({
                "Document Name": source,
                "Chunks": len(chunks),
                "Pages": len(pages),
                "Page Range": f"{min(pages)}-{max(pages)}" if pages else "N/A",
            })
        return result


def get_document_chunk_counts() -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    with _lock:
        for record in _records:
            counts[record["source"]] += 1
    return dict(sorted(counts.items()))


def get_document_page_counts() -> dict[str, int]:
    pages: dict[str, set[int]] = defaultdict(set)
    with _lock:
        for record in _records:
            pages[record["source"]].add(int(record["page"]))
    return {source: len(page_numbers) for source, page_numbers in sorted(pages.items())}


def count_documents() -> int:
    with _lock:
        return len(_indexed_sources)


def count_chunks() -> int:
    with _lock:
        return len(_records)


def get_average_embeddings_by_source() -> dict[str, np.ndarray]:
    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    with _lock:
        for record in _records:
            grouped[record["source"]].append(_embeddings[record["embedding_id"]])

    averages: dict[str, np.ndarray] = {}
    for source, vectors in grouped.items():
        averages[source] = np.mean(np.vstack(vectors), axis=0)
    return averages
