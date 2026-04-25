from __future__ import annotations

from typing import Any


def _unique_citations(chunks: list[dict[str, Any]]) -> list[str]:
    citations: list[str] = []
    seen: set[tuple[str, int]] = set()
    for chunk in chunks:
        source = chunk.get("source")
        page = int(chunk.get("page", 0))
        if not source or not page:
            continue
        key = (source, page)
        if key in seen:
            continue
        seen.add(key)
        citations.append(f"[{source}, p.{page}]")
    return citations


def build_citation_lines(chunks: list[dict[str, Any]]) -> str:
    citations = _unique_citations(chunks)
    return "\n".join(citations)


def attach_citations(answer: str, chunks: list[dict[str, Any]], language: str = "English") -> str:
    citations = _unique_citations(chunks)
    if not citations:
        return answer
    citation_text = " ".join(citations[:4])
    if citation_text in answer:
        return answer
    label = "المصادر" if language == "Arabic" else "Sources"
    return f"{answer}\n\n{label}: {citation_text}"
