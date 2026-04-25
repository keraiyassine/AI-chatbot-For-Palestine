from __future__ import annotations

from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 0

EN_NOT_FOUND = "Not found in the provided documents."
AR_NOT_FOUND = "لم يتم العثور على هذه المعلومات في الوثائق المقدمة."


def detect_language(text: str) -> dict[str, str | bool]:
    cleaned = (text or "").strip()
    if not cleaned:
        return {"code": "en", "label": "English", "rtl": False}

    try:
        code = detect(cleaned)
    except LangDetectException:
        code = "en"

    if code.startswith("ar"):
        return {"code": "ar", "label": "Arabic", "rtl": True}
    return {"code": "en", "label": "English", "rtl": False}


def get_not_found_message(language: str) -> str:
    return AR_NOT_FOUND if language == "Arabic" else EN_NOT_FOUND
