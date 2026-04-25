from __future__ import annotations

import os
import time
from functools import lru_cache
from typing import Any

from openai import OpenAI

from agents.language_agent import get_not_found_message

MODEL_PRIMARY = os.environ.get("MODEL_PRIMARY", "Qwen3-30B-A3B-Thinking")  # Recommended
MODEL_SECONDARY = os.environ.get("MODEL_SECONDARY", "gpt-oss-120b")

# Aliases for backward compatibility
MODEL_A = MODEL_PRIMARY
MODEL_B = MODEL_SECONDARY
BASE_URL = os.environ.get("AIGRID_BASE_URL", "http://app.ai-grid.io:4000/v1")


def _get_api_key_for_model(model_name: str) -> str:
    # Map models to their API keys
    primary_models = [MODEL_PRIMARY, MODEL_A]
    secondary_models = [MODEL_SECONDARY, MODEL_B]
    
    if model_name in primary_models:
        key = os.environ.get("AIGRID_API_KEY_PRIMARY") or os.environ.get("AIGRID_API_KEY_A") or os.environ.get("AIGRID_API_KEY")
    elif model_name in secondary_models:
        key = os.environ.get("AIGRID_API_KEY_SECONDARY") or os.environ.get("AIGRID_API_KEY_B") or os.environ.get("AIGRID_API_KEY")
    else:
        key = os.environ.get("AIGRID_API_KEY")
    if not key:
        raise RuntimeError(
            f"AIGRID_API_KEY (or model-specific key) environment variable is required for {model_name}."
        )
    return key


_CLIENTS: dict[str, OpenAI] = {}


def _get_client(model_name: str) -> OpenAI:
    api_key = _get_api_key_for_model(model_name)
    if api_key not in _CLIENTS:
        _CLIENTS[api_key] = OpenAI(api_key=api_key, base_url=BASE_URL)
    return _CLIENTS[api_key]


def call_llm(
    prompt: str,
    client_override: OpenAI | None = None,
    model: str = MODEL_A,
) -> str:
    client = client_override or _get_client(model)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt},
        ],
        max_tokens=1024,
        temperature=0.2,
        top_p=0.9,
    )
    return (response.choices[0].message.content or "").strip()


def call_llm_with_retry(
    prompt: str,
    max_retries: int = 3,
    client_override: OpenAI | None = None,
    language: str = "English",
    model: str = MODEL_A,
) -> str:
    for attempt in range(max_retries):
        try:
            return call_llm(prompt, client_override=client_override, model=model)
        except Exception as exc:
            print(f"[LLM] attempt {attempt + 1}/{max_retries} failed: {exc}")
            error_text = str(exc).lower()
            if "rate limit" in error_text or "429" in error_text or "overload" in error_text or "resource_exhausted" in error_text:
                wait_time = 2 ** attempt
                print(f"[LLM] retrying in {wait_time}s ...")
                time.sleep(wait_time)
            else:
                return get_not_found_message(language)
    return get_not_found_message(language)


def _format_context(context_chunks: list[dict[str, Any]]) -> str:
    sections = []
    for item in context_chunks:
        sections.append(
            f"Source: {item['source']}\n"
            f"Page: {item['page']}\n"
            f"Evidence: {item['text']}"
        )
    return "\n\n".join(sections)


def _build_prompt(question: str, context_chunks: list[dict[str, Any]], language: str) -> str:
    not_found = get_not_found_message(language)
    response_language = "Arabic" if language == "Arabic" else "English"
    context = _format_context(context_chunks)
    return f"""
SYSTEM RULES:
- You are a strict document-based assistant. Use ONLY the evidence provided in CONTEXT.
- Do NOT use any outside knowledge, general facts, or training data.
- If CONTEXT contains relevant information about the topic, synthesize and summarize it into a complete answer.
- If CONTEXT does not mention the topic at all, reply EXACTLY with: {not_found}
- Cite the relevant source and page when possible.
- You MUST respond entirely in {response_language}. Do not switch languages mid-answer.

QUESTION:
{question}

CONTEXT:
{context}

ANSWER:
""".strip()


def answer_question_with_model(
    question: str,
    context_chunks: list[dict[str, Any]],
    language: str = "English",
    client_override: OpenAI | None = None,
    model: str = MODEL_A,
) -> str:
    if not context_chunks:
        return get_not_found_message(language)
    prompt = _build_prompt(question, context_chunks, language)
    answer = call_llm_with_retry(
        prompt,
        client_override=client_override,
        language=language,
        model=model,
    ).strip()
    return answer or get_not_found_message(language)


def compare_models(
    question: str,
    context_chunks: list[dict[str, Any]],
    language: str = "English",
) -> tuple[str, str]:
    answer_a = answer_question_with_model(
        question,
        context_chunks,
        language=language,
        model=MODEL_A,
    )
    answer_b = answer_question_with_model(
        question,
        context_chunks,
        language=language,
        model=MODEL_B,
    )
    return answer_a, answer_b


_TRANSLATION_PROMPT = {
    "en": "Translate the following text into Arabic. Preserve all formatting, bullet points, and citations. Output ONLY the translation, no explanations:",
    "ar": "Translate the following text into English. Preserve all formatting, bullet points, and citations. Output ONLY the translation, no explanations:",
}


def translate_with_llm(text: str, src: str, tgt: str, model: str = MODEL_A) -> str:
    """Fallback LLM-based translation when local MarianMT model fails."""
    if not text or src == tgt:
        return text
    prompt_lang = "en" if tgt == "ar" else "ar"
    prompt = f"{_TRANSLATION_PROMPT[prompt_lang]}\n\n{text}"
    print(f"[LLM-TRANSLATE] {src} -> {tgt}, using {prompt_lang} prompt")
    print(f"[LLM-TRANSLATE] Prompt preview: {_TRANSLATION_PROMPT[prompt_lang][:60]}...")
    try:
        client = _get_client(model)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
            temperature=0.1,
        )
        result = (response.choices[0].message.content or text).strip()
        print(f"[LLM-TRANSLATE] Result preview: {result[:80]}...")
        return result
    except Exception as exc:
        print(f"[LLM-TRANSLATE] ERROR: {exc}")
        return text
