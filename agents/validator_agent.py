from __future__ import annotations

import re
from typing import Any

DEFAULT_SIMILARITY_THRESHOLD = 0.72
FALLBACK_SIMILARITY_THRESHOLD = 0.64
MIN_OVERLAP_RATIO = 0.12

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "for",
    "from",
    "how",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
}

SMALL_TALK_TERMS = {
    "hello",
    "hi",
    "hey",
    "hola",
    "salam",
    "مرحبا",
    "اهلا",
    "أهلا",
    "سلام",
}


def _normalized_query(text: str) -> str:
    tokens = re.findall(r"[A-Za-z\u0600-\u06FF]+", (text or "").lower())
    return " ".join(tokens).strip()


def _is_small_talk(query: str) -> bool:
    normalized = _normalized_query(query)
    return normalized in SMALL_TALK_TERMS


def _keywords(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[A-Za-z\u0600-\u06FF]{3,}", (text or "").lower())
        if token not in STOPWORDS
    }


def _overlap_ratio(query: str, results: list[dict[str, Any]]) -> float:
    query_terms = _keywords(query)
    if not query_terms or not results:
        return 0.0

    context_terms = set()
    for result in results:
        context_terms.update(_keywords(result.get("text", "")))

    overlap = query_terms & context_terms
    return len(overlap) / max(len(query_terms), 1)


def validate_relevance(
    query: str,
    results: list[dict[str, Any]],
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    if _is_small_talk(query):
        return {
            "is_relevant": False,
            "reason": "Rejected because the query appears to be greeting/small-talk, not a document question.",
            "approved_results": [],
        }

    if not results:
        return {
            "is_relevant": False,
            "reason": "No chunks were retrieved from the FAISS index.",
            "approved_results": [],
        }

    query_terms = _keywords(query)
    overlap_ratio = _overlap_ratio(query, results[:5])
    best_score = float(results[0].get("score", 0.0))
    approved = [item for item in results if float(item.get("score", 0.0)) >= similarity_threshold]

    if approved:
        if query_terms and len(query_terms) <= 2 and overlap_ratio < MIN_OVERLAP_RATIO:
            return {
                "is_relevant": False,
                "reason": (
                    "Rejected because short query lacked lexical overlap with retrieved evidence "
                    f"(best_score={best_score:.3f}, overlap={overlap_ratio:.2f})."
                ),
                "approved_results": [],
            }
        return {
            "is_relevant": True,
            "reason": f"Approved by similarity threshold ({best_score:.3f} >= {similarity_threshold:.2f}).",
            "approved_results": approved[:5],
        }

    fallback_approved = [
        item for item in results if float(item.get("score", 0.0)) >= FALLBACK_SIMILARITY_THRESHOLD
    ]
    if fallback_approved and overlap_ratio >= MIN_OVERLAP_RATIO:
        return {
            "is_relevant": True,
            "reason": (
                "Approved by fallback validation with lexical overlap "
                f"({best_score:.3f}, overlap={overlap_ratio:.2f})."
            ),
            "approved_results": fallback_approved[:5],
        }

    return {
        "is_relevant": False,
        "reason": (
            "Rejected before LLM call because the retrieved evidence was too weak "
            f"(best_score={best_score:.3f}, overlap={overlap_ratio:.2f})."
        ),
        "approved_results": [],
    }
