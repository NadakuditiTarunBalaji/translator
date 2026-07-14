"""
translation_router.py
─────────────────────
Routes translation between OPUS-MT (common) and NLLB-200 (rare).
Sanitizes output to remove HTML entities and hallucination artifacts.
"""

from __future__ import annotations

import html
import logging
import re
from enum import Enum, auto

from config import OPUS_MT_ROUTES

logger = logging.getLogger(__name__)


class TranslationBackend(Enum):
    OPUS_MT = auto()
    NLLB200 = auto()


# Minimum OCR text length to attempt translation
# Prevents translating garbage single-character detections
MIN_TRANSLATABLE_LENGTH: int = 2


def decide_backend(src_nllb: str, tgt_nllb: str) -> TranslationBackend:
    if (src_nllb, tgt_nllb) in OPUS_MT_ROUTES:
        return TranslationBackend.OPUS_MT
    return TranslationBackend.NLLB200


def _is_translatable(text: str) -> bool:
    """
    Check if text is worth translating.
    Skips punctuation-only, single characters, and obvious garbage.
    """
    if not text or not text.strip():
        return False

    cleaned = text.strip()
    if len(cleaned) < MIN_TRANSLATABLE_LENGTH:
        return False

    # Must contain at least one letter or CJK/Arabic character
    has_meaningful = bool(re.search(
        r"[a-zA-Z\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff"
        r"\uac00-\ud7af\u0600-\u06ff\u0900-\u097f\u0e00-\u0e7f]",
        cleaned,
    ))
    return has_meaningful


def _sanitize_output(text: str) -> str:
    """
    Clean translation output:
      - Decode HTML entities (&gt; &lt; &amp; etc.)
      - Remove common hallucination markers
      - Collapse whitespace
    """
    if not text:
        return text

    # Decode HTML entities
    text = html.unescape(text)

    # Remove residual entity fragments
    text = re.sub(r"&(?:gt|lt|amp|quot|apos);", "", text)

    # Remove chat/dialogue markers that models sometimes hallucinate
    text = re.sub(r">>+", "", text)
    text = re.sub(r"<<+", "", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def route_translation(text: str, src_nllb: str, tgt_nllb: str) -> str:
    """Translate text via the appropriate backend."""
    if not text or not text.strip():
        return text

    if src_nllb == tgt_nllb:
        return text

    # Skip garbage input
    if not _is_translatable(text):
        logger.debug("Skipping non-translatable text: '%s'", text)
        return text

    backend = decide_backend(src_nllb, tgt_nllb)

    try:
        if backend == TranslationBackend.OPUS_MT:
            from opus_translator import translate_with_opus
            raw = translate_with_opus(text, src_nllb, tgt_nllb)
        else:
            from nllb_translator import translate_with_nllb
            raw = translate_with_nllb(text, src_nllb, tgt_nllb)
    except Exception as exc:
        logger.error("Translation failed: %s", exc)
        return text

    return _sanitize_output(raw)