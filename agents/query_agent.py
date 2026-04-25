from __future__ import annotations

import re
from typing import Any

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


def _extract_keywords(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z\u0600-\u06FF]{3,}", text.lower())
    return [word for word in words if word not in STOPWORDS]


def rewrite_query(query: str, language_code: str = "en") -> dict[str, Any]:
    cleaned = " ".join((query or "").split()).strip()
    keywords = _extract_keywords(cleaned)

    if language_code == "ar":
        intent = "question" if "؟" in cleaned or cleaned.startswith(("ما", "من", "كيف", "متى")) else "search"
    else:
        lower = cleaned.lower()
        if any(term in lower for term in ["summarize", "summary"]):
            intent = "summary"
        elif any(term in lower for term in ["compare", "difference"]):
            intent = "compare"
        else:
            intent = "question"

    rewritten = cleaned
    if keywords:
        rewritten = f"{cleaned}. Key terms: {', '.join(dict.fromkeys(keywords[:8]))}"

    return {
        "intent": intent,
        "keywords": keywords,
        "rewritten_query": rewritten,
    }
