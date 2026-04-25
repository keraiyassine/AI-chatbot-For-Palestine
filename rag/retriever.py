from __future__ import annotations

import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from typing import Any

import folium
from folium.plugins import HeatMap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import speech_recognition as sr
from gtts import gTTS
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sklearn.metrics.pairwise import cosine_similarity
from transformers import MarianMTModel, MarianTokenizer, pipeline

from agents.citation_agent import attach_citations, build_citation_lines
from agents.language_agent import detect_language, get_not_found_message
from agents.query_agent import rewrite_query
from agents.validator_agent import validate_relevance
from generator.llm import answer_question_with_model, compare_models
from rag.vector_store import (
    add_chunks,
    count_chunks,
    count_documents,
    get_all_records,
    get_all_sources,
    get_average_embeddings_by_source,
    get_chunks_by_source,
    get_document_chunk_counts,
    get_document_list,
    get_document_page_counts,
    get_document_text,
    get_top_chunks_by_source,
    search,
)

PALESTINE_LOCATION_COORDS = {
    # Gaza Strip
    "gaza strip": (31.5, 34.47),
    "gaza": (31.5, 34.47),
    "gaza city": (31.5, 34.47),
    "rafah": (31.29, 34.24),
    "khan yunis": (31.35, 34.3),
    "khan younis": (31.35, 34.3),
    "jabalia": (31.53, 34.49),
    "beit lahia": (31.55, 34.5),
    "beit hanoun": (31.54, 34.54),
    "al-shifa": (31.5, 34.47),
    "shifa hospital": (31.5, 34.47),
    "al shifa": (31.5, 34.47),
    "indonesian hospital": (31.54, 34.48),
    "al-quds hospital": (31.5, 34.47),
    "deir al-balah": (31.42, 34.35),
    "deir al balah": (31.42, 34.35),
    "maghazi": (31.38, 34.39),
    "al-bureij": (31.44, 34.39),
    "bureij": (31.44, 34.39),
    "nuseirat": (31.45, 34.39),
    "al-zahra": (31.47, 34.4),
    "jabalia camp": (31.53, 34.49),
    "nuseirat camp": (31.45, 34.39),
    "maghazi camp": (31.38, 34.39),
    "bureij camp": (31.44, 34.39),
    "al-shati": (31.53, 34.45),
    "shati camp": (31.53, 34.45),
    "tal al-hawa": (31.51, 34.45),
    "remal": (31.5, 34.46),
    "sheikh radwan": (31.52, 34.48),
    # West Bank
    "west bank": (31.95, 35.3),
    "ramallah": (31.9, 35.2),
    "al-bireh": (31.91, 35.22),
    "jenin": (32.46, 35.3),
    "jenin camp": (32.46, 35.3),
    "hebron": (31.53, 35.09),
    "al-khalil": (31.53, 35.09),
    "nablus": (32.22, 35.28),
    "bethlehem": (31.7, 35.2),
    "beitar illit": (31.7, 35.12),
    "jericho": (31.87, 35.45),
    "tulkarm": (32.32, 35.03),
    "qalqilya": (32.19, 34.98),
    "salfit": (32.11, 35.11),
    "tubas": (32.32, 35.37),
    "qalandia": (31.87, 35.22),
    "huwara": (32.15, 35.26),
    "beita": (32.14, 35.29),
    "ain al-hilweh": (31.95, 35.3),
    # Jerusalem
    "jerusalem": (31.77, 35.21),
    "east jerusalem": (31.78, 35.23),
    "old city": (31.78, 35.23),
    "al-aqsa": (31.78, 35.24),
    "al-aqsa mosque": (31.78, 35.24),
    "temple mount": (31.78, 35.24),
    "haram al-sharif": (31.78, 35.24),
    "dome of the rock": (31.78, 35.24),
    "church of the holy sepulchre": (31.78, 35.23),
    "damascus gate": (31.78, 35.23),
    "sheikh jarrah": (31.79, 35.23),
    "silwan": (31.77, 35.23),
    "shuafat": (31.8, 35.23),
    "shuafat camp": (31.8, 35.23),
    "isawiya": (31.79, 35.24),
    "wadi al-joz": (31.79, 35.24),
    # Regional / Borders
    "erez crossing": (31.56, 34.55),
    "kerem shalom": (31.23, 34.28),
    "rafah crossing": (31.29, 34.24),
    "beit hanoun crossing": (31.54, 34.54),
    "jordan valley": (31.85, 35.55),
    "dead sea": (31.56, 35.47),
    "jordan river": (31.77, 35.55),
}

SEVERITY_KEYWORDS = {
    # Critical (3 points) — direct violence / mass destruction
    "killed": 3, "massacre": 3, "genocide": 3, "executed": 3, "execution": 3,
    "bombing": 3, "bombed": 3, "airstrike": 3, "air strike": 3, "shelling": 3,
    "destroyed": 3, "demolished": 3, "flattened": 3, "raided": 3, "raid": 3,
    "siege": 3, "blockade": 3, "starvation": 3, "famine": 3, "displacement": 3,
    "displaced": 3, "evacuation": 3, "evacuated": 3, "forced": 3,
    "death toll": 3, "civilians killed": 3, "civilian deaths": 3,
    "hospital bombed": 3, "school destroyed": 3, "infrastructure destroyed": 3,
    "casualties": 3, "killing": 3, "deaths": 3, "murdered": 3,
    # High (2 points) — active conflict / injury / detention
    "attack": 2, "attacked": 2, "strike": 2, "clash": 2, "conflict": 2,
    "violence": 2, "violent": 2, "injured": 2, "wounded": 2, "hurt": 2,
    "arrested": 2, "detained": 2, "detention": 2, "protest": 2, "demonstration": 2,
    "rocket": 2, "missile": 2, "tank": 2, "bulldozer": 2, "artillery": 2,
    "shooting": 2, "fire": 2, "explosion": 2, "exploded": 2,
    # Moderate (1 point) — structural / systemic oppression
    "checkpoint": 1, "barrier": 1, "wall": 1, "fence": 1, "settlement": 1,
    "settler": 1, "occupation": 1, "occupied": 1, "curfew": 1, "closure": 1,
    "restricted": 1, "annexation": 1, "illegal": 1, "unlawful": 1,
}

LOCATION_COORDS = PALESTINE_LOCATION_COORDS

DATE_PATTERN = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)"
    r"[a-z]*\s+\d{1,2},?\s+\d{4}|\d{4})\b",
    re.IGNORECASE,
)
PERSON_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b")
PLACE_TRIGGER_PATTERN = re.compile(
    r"\b(?:in|at|from|to|near|around|within)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)"
)
WORD_PATTERN = re.compile(r"[A-Za-z\u0600-\u06FF]{3,}")


def _chunk_brief(chunk: dict[str, Any]) -> str:
    preview = chunk["text"][:180].replace("\n", " ")
    return f"{chunk['source']} | p.{chunk['page']} | score={chunk.get('score', 0.0):.3f} | {preview}"


def get_document_choices() -> list[str]:
    return get_all_sources()


def _normalize_text(text: str) -> str:
    return " ".join((text or "").split()).strip().lower()


def _is_not_found_answer(answer: str, language: str) -> bool:
    expected = _normalize_text(get_not_found_message(language))
    return _normalize_text(answer) == expected


def _is_any_not_found_answer(answer: str) -> bool:
    normalized = _normalize_text(answer)
    return normalized in {
        _normalize_text(get_not_found_message("English")),
        _normalize_text(get_not_found_message("Arabic")),
    }


def _coerce_output_language(text: str, output_language: str) -> str:
    if not text or output_language not in {"English", "Arabic"}:
        return text

    source_language = detect_language(text)["label"]
    if source_language == output_language:
        return text

    source_code = "ar" if source_language == "Arabic" else "en"
    target_code = "ar" if output_language == "Arabic" else "en"
    return translate(text, source_code, target_code)


def _build_extractive_fallback(chunks: list[dict[str, Any]], language: str) -> str:
    if not chunks:
        return get_not_found_message(language)

    evidence_lines: list[str] = []
    for chunk in chunks[:2]:
        snippet = " ".join((chunk.get("text") or "").split()).strip()
        if not snippet:
            continue
        if len(snippet) > 260:
            snippet = snippet[:257].rsplit(" ", 1)[0] + "..."
        snippet = _coerce_output_language(snippet, language)
        evidence_lines.append(f"- {snippet}")

    if not evidence_lines:
        return get_not_found_message(language)

    intro = (
        "Based on the retrieved documents, the evidence states:"
        if language != "Arabic"
        else "استنادًا إلى المقاطع المسترجعة من الوثائق، تشير الأدلة إلى ما يلي:"
    )
    return "\n".join([intro, *evidence_lines])


def answer_query(question: str, top_k: int = 6) -> dict[str, Any]:
    question = (question or "").strip()
    if not question:
        return {
            "answer": "Please enter a question.",
            "citations": "",
            "language": "English",
            "rewritten_query": "",
            "results": [],
            "validation": {"is_relevant": False, "reason": "Empty query."},
        }

    language = detect_language(question)
    rewrite = rewrite_query(question, language["code"])
    results = search(rewrite["rewritten_query"], top_k=top_k)
    validation = validate_relevance(question, results)

    if not validation["is_relevant"]:
        not_found = get_not_found_message(language["label"])
        return {
            "answer": not_found,
            "citations": "",
            "language": language["label"],
            "rewritten_query": rewrite["rewritten_query"],
            "results": results,
            "validation": validation,
        }

    approved_results = validation["approved_results"]
    not_found = get_not_found_message(language["label"])
    answer = answer_question_with_model(question, approved_results, language["label"])
    if _is_any_not_found_answer(answer):
        answer = _build_extractive_fallback(approved_results, language["label"])

    if not _is_any_not_found_answer(answer):
        answer = _coerce_output_language(answer, language["label"])

    if _is_any_not_found_answer(answer):
        citations = ""
        answer = not_found
    else:
        citations = build_citation_lines(approved_results)
        answer = attach_citations(answer, approved_results, language["label"])

    return {
        "answer": answer,
        "citations": citations,
        "language": language["label"],
        "rewritten_query": rewrite["rewritten_query"],
        "results": results,
        "validation": validation,
    }


def answer_query_with_model(
    question: str, model: str, top_k: int = 6
) -> dict[str, Any]:
    """Answer query using a specific model (MODEL_PRIMARY or MODEL_SECONDARY)."""
    from generator.llm import MODEL_PRIMARY, MODEL_SECONDARY
    
    question = (question or "").strip()
    if not question:
        return {
            "answer": "Please enter a question.",
            "citations": "",
            "language": "English",
            "rewritten_query": "",
            "results": [],
            "validation": {"is_relevant": False, "reason": "Empty query."},
        }

    language = detect_language(question)
    rewrite = rewrite_query(question, language["code"])
    results = search(rewrite["rewritten_query"], top_k=top_k)
    validation = validate_relevance(question, results)

    if not validation["is_relevant"]:
        not_found = get_not_found_message(language["label"])
        return {
            "answer": not_found,
            "citations": "",
            "language": language["label"],
            "rewritten_query": rewrite["rewritten_query"],
            "results": results,
            "validation": validation,
        }

    approved_results = validation["approved_results"]
    not_found = get_not_found_message(language["label"])
    
    # Use the specified model
    answer = answer_question_with_model(
        question, approved_results, language["label"], model=model
    )
    if _is_any_not_found_answer(answer):
        answer = _build_extractive_fallback(approved_results, language["label"])

    if not _is_any_not_found_answer(answer):
        answer = _coerce_output_language(answer, language["label"])

    if _is_any_not_found_answer(answer):
        citations = ""
        answer = not_found
    else:
        citations = build_citation_lines(approved_results)
        answer = attach_citations(answer, approved_results, language["label"])

    return {
        "answer": answer,
        "citations": citations,
        "language": language["label"],
        "rewritten_query": rewrite["rewritten_query"],
        "results": results,
        "validation": validation,
    }


def analyze_query(question: str, top_k: int = 8) -> tuple[pd.DataFrame, str]:
    response = answer_query(question, top_k=top_k)
    rows = [
        {
            "source": item["source"],
            "page": item["page"],
            "score": round(item.get("score", 0.0), 4),
            "chunk_id": item["chunk_id"],
            "excerpt": item["text"][:240],
        }
        for item in response["results"]
    ]
    dataframe = pd.DataFrame(rows)
    summary = (
        f"Language: {response['language']}\n"
        f"Rewritten query: {response['rewritten_query']}\n"
        f"Validator decision: {response['validation']['reason']}\n"
        f"Answer preview: {response['answer'][:500]}"
    )
    return dataframe, summary


def compare_model_responses(question: str) -> dict[str, Any]:
    question = (question or "").strip()
    if not question:
        return {
            "answer_a": "Please enter a question.",
            "answer_b": "Please enter a question.",
            "citations": "",
        }

    language = detect_language(question)
    rewrite = rewrite_query(question, language["code"])
    results = search(rewrite["rewritten_query"], top_k=6)
    validation = validate_relevance(question, results)
    if not validation["is_relevant"]:
        not_found = get_not_found_message(language["label"])
        return {"answer_a": not_found, "answer_b": not_found, "citations": ""}

    approved_results = validation["approved_results"]
    not_found = get_not_found_message(language["label"])
    answer_a, answer_b = compare_models(question, approved_results, language["label"])

    if _is_any_not_found_answer(answer_a):
        answer_a = _build_extractive_fallback(approved_results, language["label"])
    if _is_any_not_found_answer(answer_b):
        answer_b = _build_extractive_fallback(approved_results, language["label"])

    if not _is_any_not_found_answer(answer_a):
        answer_a = _coerce_output_language(answer_a, language["label"])
    if not _is_any_not_found_answer(answer_b):
        answer_b = _coerce_output_language(answer_b, language["label"])

    display_a = not_found if _is_any_not_found_answer(answer_a) else attach_citations(answer_a, approved_results, language["label"])
    display_b = not_found if _is_any_not_found_answer(answer_b) else attach_citations(answer_b, approved_results, language["label"])
    citations = "" if (display_a == not_found and display_b == not_found) else build_citation_lines(approved_results)

    return {
        "answer_a": display_a,
        "answer_b": display_b,
        "citations": citations,
    }


def summarize_document(source: str, output_language: str = "English") -> str:
    if not source:
        return "Please choose a document."
    chunks = get_top_chunks_by_source(source, limit=8)
    if not chunks:
        return "This document is not indexed yet."
    prompt = (
        "Summarize this document, staying strictly within the provided text. "
        "Highlight the main themes, key claims, notable dates, and important entities."
    )
    summary = answer_question_with_model(prompt, chunks, output_language)
    if output_language in {"English", "Arabic"}:
        target_code = "ar" if output_language == "Arabic" else "en"
        source_code = "ar" if detect_language(summary)["label"] == "Arabic" else "en"
        if source_code != target_code:
            summary = translate(summary, source_code, target_code)
    return summary


def compare_documents(question: str, source_a: str, source_b: str) -> tuple[str, str, str]:
    if not question.strip():
        return "Please enter a question.", "Please enter a question.", ""
    if not source_a or not source_b:
        return "Please select two documents.", "Please select two documents.", ""

    language = detect_language(question)
    fallback = get_not_found_message(language["label"])
    rewrite = rewrite_query(question, language["code"])
    results = search(rewrite["rewritten_query"], top_k=20)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        grouped[result["source"]].append(result)

    chunks_a = grouped.get(source_a) or _select_source_chunks(question, source_a)
    chunks_b = grouped.get(source_b) or _select_source_chunks(question, source_b)
    valid_a = validate_relevance(question, chunks_a) if grouped.get(source_a) else {"is_relevant": bool(chunks_a), "approved_results": chunks_a}
    valid_b = validate_relevance(question, chunks_b) if grouped.get(source_b) else {"is_relevant": bool(chunks_b), "approved_results": chunks_b}

    approved_a = valid_a.get("approved_results") or []
    approved_b = valid_b.get("approved_results") or []

    if not valid_a["is_relevant"]:
        answer_a = fallback
        approved_a = []
    else:
        answer_a = answer_question_with_model(question, approved_a, language["label"])
        if _is_any_not_found_answer(answer_a):
            answer_a = _build_extractive_fallback(approved_a, language["label"])
        if _is_any_not_found_answer(answer_a):
            answer_a = fallback
            approved_a = []
        else:
            answer_a = _coerce_output_language(answer_a, language["label"])

    if not valid_b["is_relevant"]:
        answer_b = fallback
        approved_b = []
    else:
        answer_b = answer_question_with_model(question, approved_b, language["label"])
        if _is_any_not_found_answer(answer_b):
            answer_b = _build_extractive_fallback(approved_b, language["label"])
        if _is_any_not_found_answer(answer_b):
            answer_b = fallback
            approved_b = []
        else:
            answer_b = _coerce_output_language(answer_b, language["label"])

    citations = build_citation_lines(approved_a + approved_b)
    return answer_a, answer_b, citations


def _select_source_chunks(question: str, source: str, limit: int = 4) -> list[dict[str, Any]]:
    query_terms = set(rewrite_query(question).get("keywords", []))
    if not query_terms:
        return []

    scored_chunks = []
    for chunk in get_chunks_by_source(source):
        chunk_terms = set(re.findall(r"[A-Za-z\u0600-\u06FF]{3,}", chunk["text"].lower()))
        overlap = len(query_terms & chunk_terms)
        if overlap == 0:
            continue
        enriched = dict(chunk)
        enriched["score"] = 0.64 + min(overlap / max(len(query_terms), 1), 0.2)
        scored_chunks.append(enriched)

    scored_chunks.sort(key=lambda item: item["score"], reverse=True)
    return scored_chunks[:limit]


def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")


@lru_cache(maxsize=8)
def load_translator(src: str, tgt: str) -> tuple[MarianTokenizer, MarianMTModel]:
    token = _hf_token()
    kwargs = {"token": token} if token else {}
    
    # Try multiple model naming conventions
    candidates = [
        f"Helsinki-NLP/opus-mt-{src}-{tgt}",
        f"Helsinki-NLP/opus-mt-tc-big-{src}-{tgt}",
    ]
    last_error = None
    for model_name in candidates:
        try:
            print(f"[TRANSLATE] Trying model: {model_name}")
            tokenizer = MarianTokenizer.from_pretrained(model_name, **kwargs)
            model = MarianMTModel.from_pretrained(model_name, **kwargs)
            return tokenizer, model
        except Exception as exc:
            last_error = exc
            print(f"[TRANSLATE] Model {model_name} failed: {exc}")
            continue
    raise last_error or RuntimeError("No translation model available")


def translate(text: str, src: str, tgt: str) -> str:
    if not text or src == tgt:
        return text
    try:
        tokenizer, model = load_translator(src, tgt)
        tokens = tokenizer([text], return_tensors="pt", padding=True, truncation=True)
        translated = model.generate(**tokens)
        result = tokenizer.decode(translated[0], skip_special_tokens=True)
        print(f"[TRANSLATE] Local model success ({len(text)} -> {len(result)} chars)")
        return result
    except Exception as exc:
        print(f"[TRANSLATE] Local model failed: {exc}")
        print(f"[TRANSLATE] Falling back to LLM translation...")
        # Import here to avoid circular import at module load time
        from generator.llm import translate_with_llm
        return translate_with_llm(text, src, tgt)


def voice_to_text(audio_path: str | None = None) -> str:
    recognizer = sr.Recognizer()
    try:
        if audio_path:
            with sr.AudioFile(audio_path) as source:
                audio = recognizer.record(source)
        else:
            with sr.Microphone() as source:
                audio = recognizer.listen(source, timeout=5)
        return recognizer.recognize_google(audio)
    except Exception as exc:
        return f"Voice transcription failed: {exc}"


def text_to_speech(text: str, lang: str) -> str:
    tts = gTTS(text=text, lang="ar" if lang == "Arabic" else "en")
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tts.save(temp_file.name)
    return temp_file.name


def export_json(chat_history: list[dict[str, str]] | list[list[str]] | list[tuple[str, str]]) -> str:
    path = tempfile.NamedTemporaryFile(delete=False, suffix=".json").name
    with open(path, "w", encoding="utf-8") as file:
        json.dump(chat_history, file, ensure_ascii=False, indent=2)
    return path


def export_pdf(chat_history: list[dict[str, str]] | list[list[str]] | list[tuple[str, str]]) -> str:
    path = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf").name
    pdf = canvas.Canvas(path, pagesize=letter)
    y = 750

    for item in chat_history:
        if isinstance(item, dict):
            role = item.get("role", "assistant")
            message = item.get("content", "")
        else:
            role, message = item[0], item[1]

        line = f"{role}: {message[:100]}"
        pdf.drawString(50, y, line)
        y -= 20
        if y < 50:
            pdf.showPage()
            y = 750

    pdf.save()
    return path


def get_statistics_dataframe() -> pd.DataFrame:
    chunk_counts = get_document_chunk_counts()
    page_counts = get_document_page_counts()
    records = get_all_records()
    lengths: dict[str, list[int]] = defaultdict(list)
    for record in records:
        lengths[record["source"]].append(record.get("char_count", len(record["text"])))

    rows = []
    for source in get_all_sources():
        row = {
            "document": source,
            "pages": page_counts.get(source, 0),
            "chunks": chunk_counts.get(source, 0),
            "avg_chunk_chars": round(float(np.mean(lengths.get(source, [0]))), 2),
        }
        rows.append(row)

    return pd.DataFrame(rows)


def _score_sentiment(text: str) -> float:
    try:
        classifier = _get_sentiment_pipeline()
        result = classifier(text[:512])[0]
        score = float(result["score"])
        return score if result["label"].upper().startswith("POS") else -score
    except Exception:
        lower = text.lower()
        positive = sum(word in lower for word in ["good", "success", "benefit", "progress", "growth"])
        negative = sum(word in lower for word in ["bad", "conflict", "risk", "loss", "decline"])
        total = positive + negative
        return 0.0 if total == 0 else (positive - negative) / total


@lru_cache(maxsize=1)
def _get_sentiment_pipeline():
    return pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        tokenizer="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        device=-1,
    )


def build_sentiment_trend_figure():
    sources = get_all_sources()
    if not sources:
        return _message_figure("No indexed documents available for sentiment analysis.")

    averages = []
    for source in sources:
        chunks = get_top_chunks_by_source(source, limit=20)
        scores = [_score_sentiment(chunk["text"]) for chunk in chunks] or [0.0]
        averages.append(float(np.mean(scores)))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(sources, averages, marker="o", linewidth=2, color="#1f77b4")
    ax.axhline(0, color="#999999", linestyle="--", linewidth=1)
    ax.set_title("Average Sentiment per Document")
    ax.set_ylabel("Sentiment Score")
    ax.set_xlabel("Document")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def extract_entity_frequencies(limit: int = 20) -> pd.DataFrame:
    texts = [record["text"] for record in get_all_records()]
    counter: Counter[str] = Counter()

    for text in texts:
        counter.update(match.strip() for match in DATE_PATTERN.findall(text))
        counter.update(match.strip() for match in PERSON_PATTERN.findall(text))
        counter.update(match.strip() for match in PLACE_TRIGGER_PATTERN.findall(text))

    rows = [{"entity": entity, "count": count} for entity, count in counter.most_common(limit)]
    return pd.DataFrame(rows)


def build_entity_frequency_figure():
    dataframe = extract_entity_frequencies()
    if dataframe.empty:
        return _message_figure("No entities could be extracted from the indexed documents.")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=dataframe, x="count", y="entity", ax=ax, palette="crest")
    ax.set_title("Top Entities Across All Documents")
    ax.set_xlabel("Frequency")
    ax.set_ylabel("Entity")
    fig.tight_layout()
    return fig


def build_similarity_matrix_figure():
    averages = get_average_embeddings_by_source()
    if not averages:
        return _message_figure("No indexed documents available for similarity analysis.")

    sources = sorted(averages)
    matrix = np.vstack([averages[source] for source in sources])
    similarities = cosine_similarity(matrix)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        similarities,
        annot=True,
        xticklabels=sources,
        yticklabels=sources,
        cmap="YlGnBu",
        fmt=".2f",
        ax=ax,
    )
    ax.set_title("Document Similarity Matrix")
    fig.tight_layout()
    return fig


def generate_map_html(source: str | None = None) -> str:
    records = get_chunks_by_source(source) if source else get_all_records()
    location_rows = _extract_location_rows(records)
    # Center on Palestine: Gaza + West Bank midpoint
    base_map = folium.Map(
        location=[31.6, 34.85],
        zoom_start=9,
        tiles="CartoDB dark_matter",
    )

    if not location_rows:
        folium.Marker(
            location=[31.6, 34.85],
            popup="No Palestine locations found in the indexed text.",
        ).add_to(base_map)
        return base_map._repr_html_()

    # Aggregate severity per unique lat/lon for visual sizing
    severity_by_coords: dict[tuple[float, float], dict[str, Any]] = {}
    for row in location_rows:
        coord = (row["latitude"], row["longitude"])
        if coord not in severity_by_coords:
            severity_by_coords[coord] = {
                "location": row["location"],
                "total_score": 0,
                "max_label": "Low",
                "entries": [],
            }
        entry = severity_by_coords[coord]
        entry["total_score"] += row["severity_score"]
        # Upgrade label if this row is worse
        label_rank = {"Critical": 3, "High": 2, "Moderate": 1, "Low": 0}
        if label_rank.get(row["severity_label"], 0) > label_rank.get(entry["max_label"], 0):
            entry["max_label"] = row["severity_label"]
        entry["entries"].append(row)

    # Layer groups
    markers_layer = folium.FeatureGroup(name="Severity Markers", show=True)
    heatmap_layer = folium.FeatureGroup(name="Destruction Heatmap", show=True)

    # Heat data: [lat, lon, weight]
    heat_data: list[list[float]] = []

    # Color by severity label
    severity_colors = {
        "Critical": "#8B0000",  # dark red
        "High": "#DC143C",      # crimson
        "Moderate": "#FF8C00",  # dark orange
        "Low": "#228B22",       # forest green
    }

    for coord, data in severity_by_coords.items():
        lat, lon = coord
        label = data["max_label"]
        color = severity_colors.get(label, "#666666")
        total = data["total_score"]
        # Radius: base 6 + 2 per severity point, capped at 30
        radius = min(6 + total * 2, 30)

        # Build rich HTML popup
        popup_parts = [f"<b style='font-size:14px'>{data['location']}</b>"]
        popup_parts.append(
            f"<span style='background:{color};color:white;padding:2px 6px;border-radius:4px;'>"
            f"{label} Severity</span>"
        )
        popup_parts.append(f"<b>Total Severity Score:</b> {total}")

        for entry in data["entries"][:4]:
            popup_parts.append("<hr style='margin:4px 0'>")
            popup_parts.append(f"<b>Source:</b> {entry['source']}, p.{entry['page']}")
            if entry.get("dates") and entry["dates"] != "N/A":
                popup_parts.append(f"<b>Dates:</b> {entry['dates']}")
            if entry.get("context_snippet"):
                popup_parts.append(
                    f"<div style='max-width:280px;font-size:11px;color:#ccc'>"
                    f"{entry['context_snippet'][:200]}...</div>"
                )

        popup_html = "<br>".join(popup_parts)
        popup = folium.Popup(popup_html, max_width=320)

        folium.CircleMarker(
            location=[lat, lon],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.7,
            weight=2,
            popup=popup,
        ).add_to(markers_layer)

        # HeatMap weight: total severity score
        heat_data.append([lat, lon, max(total, 1)])

    markers_layer.add_to(base_map)

    if heat_data:
        HeatMap(
            heat_data,
            min_opacity=0.4,
            max_zoom=13,
            radius=25,
            blur=15,
            gradient={0.4: "blue", 0.65: "lime", 0.8: "yellow", 1: "red"},
        ).add_to(heatmap_layer)
        heatmap_layer.add_to(base_map)

    # Layer control
    folium.LayerControl().add_to(base_map)

    # Legend
    legend_html = """
    <div style="
        position: fixed;
        bottom: 20px; left: 20px; width: 180px;
        background-color: rgba(0,0,0,0.7);
        color: white;
        border-radius: 6px;
        padding: 10px;
        font-size: 12px;
        z-index: 9999;
    ">
        <b>Severity Legend</b><br>
        <span style="color:#8B0000">&#9679;</span> Critical (destruction, deaths)<br>
        <span style="color:#DC143C">&#9679;</span> High (attacks, injuries)<br>
        <span style="color:#FF8C00">&#9679;</span> Moderate (closures, barriers)<br>
        <span style="color:#228B22">&#9679;</span> Low (mentions only)<br>
        <br>
        <span style="font-size:10px;color:#aaa">
        Size = severity score<br>
        Heat = destruction intensity
        </span>
    </div>
    """
    base_map.get_root().html.add_child(folium.Element(legend_html))

    return base_map._repr_html_()


def get_map_dataframe(source: str | None = None) -> pd.DataFrame:
    records = get_chunks_by_source(source) if source else get_all_records()
    return pd.DataFrame(_extract_location_rows(records))


def _score_severity(text: str) -> tuple[int, str]:
    """Return (total_score, max_level_label) for a text snippet."""
    lower = text.lower()
    total = 0
    max_level = 0
    for keyword, weight in SEVERITY_KEYWORDS.items():
        count = lower.count(keyword)
        if count:
            total += count * weight
            max_level = max(max_level, weight)
    label = {3: "Critical", 2: "High", 1: "Moderate", 0: "Low"}.get(max_level, "Low")
    return total, label


def _extract_context_snippet(text: str, position: int, window: int = 180) -> str:
    start = max(0, position - window)
    end = min(len(text), position + window)
    snippet = text[start:end].replace("\n", " ").strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(text):
        snippet = snippet + "..."
    return snippet


def _extract_location_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()

    for record in records:
        text = record["text"]
        lower_text = text.lower()
        for location, (lat, lon) in LOCATION_COORDS.items():
            # Find all occurrences to extract context per mention
            for match in re.finditer(re.escape(location), lower_text):
                position = match.start()
                key = (location, record["source"], record["page"])
                if key in seen:
                    # Still aggregate severity for same page mentions
                    continue
                seen.add(key)

                snippet = _extract_context_snippet(text, position)
                severity_score, severity_label = _score_severity(snippet)
                dates = list(set(DATE_PATTERN.findall(snippet)))
                # Sort dates and limit to most relevant
                dates = sorted(dates, key=lambda d: len(d), reverse=True)[:3]

                rows.append(
                    {
                        "location": location.title(),
                        "latitude": lat,
                        "longitude": lon,
                        "source": record["source"],
                        "page": record["page"],
                        "severity_score": severity_score,
                        "severity_label": severity_label,
                        "dates": ", ".join(dates) if dates else "N/A",
                        "context_snippet": snippet[:260] + "..." if len(snippet) > 260 else snippet,
                    }
                )
                break  # one entry per (location, source, page) to avoid duplicates
    return rows


def get_timeline_dataframe(source: str | None = None) -> pd.DataFrame:
    records = get_chunks_by_source(source) if source else get_all_records()
    rows = []
    for record in records:
        for match in DATE_PATTERN.findall(record["text"]):
            parsed = pd.to_datetime(match, errors="coerce", dayfirst=False)
            if pd.isna(parsed):
                if re.fullmatch(r"\d{4}", match):
                    parsed = pd.Timestamp(year=int(match), month=1, day=1)
                else:
                    continue
            rows.append(
                {
                    "date": parsed.date().isoformat(),
                    "source": record["source"],
                    "page": record["page"],
                    "evidence": record["text"][:240],
                }
            )

    dataframe = pd.DataFrame(rows)
    if dataframe.empty:
        return dataframe
    return dataframe.sort_values(["date", "source"]).reset_index(drop=True)


def build_timeline_figure(source: str | None = None):
    dataframe = get_timeline_dataframe(source)
    if dataframe.empty:
        return _message_figure("No dates were extracted from the indexed documents.")

    counts = dataframe.groupby("date").size().reset_index(name="mentions")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(counts["date"], counts["mentions"], marker="o", linewidth=2, color="#d62728")
    ax.set_title("Timeline of Extracted Dates")
    ax.set_xlabel("Date")
    ax.set_ylabel("Mentions")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def build_wordcloud_figure(source: str | None = None):
    from wordcloud import WordCloud

    text = get_document_text(source, max_chars=50000) if source else " ".join(
        record["text"] for record in get_all_records()
    )
    cleaned_tokens = WORD_PATTERN.findall(text)
    if not cleaned_tokens:
        return _message_figure("No text is available to render a word cloud.")

    image = WordCloud(width=1200, height=600, background_color="white").generate(
        " ".join(cleaned_tokens)
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(image, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Word Cloud")
    fig.tight_layout()
    return fig


def get_corpus_overview() -> str:
    sources = get_all_sources()
    return (
        f"Indexed documents: {count_documents()}\n"
        f"Indexed chunks: {count_chunks()}\n"
        f"Available sources: {', '.join(sources) if sources else 'None'}"
    )


def _message_figure(message: str):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True, fontsize=12)
    fig.tight_layout()
    return fig
