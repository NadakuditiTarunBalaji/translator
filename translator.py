"""
translator.py
─────────────
Manages Helsinki-NLP MarianMT models for text translation.

Key design decisions:
  • Models are cached in a module-level dict to avoid reloading per call.
  • All models run on CPU (device=-1 for pipeline, or torch device='cpu').
  • When no direct model exists for (src → tgt), we pivot through English:
      src → en → tgt
  • Each text chunk is translated independently to stay within model token limits.
  • Texts longer than MAX_INPUT_LENGTH characters are split on sentence boundaries.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from transformers import MarianMTModel, MarianTokenizer, pipeline

from config import MARIAN_MODELS

logger = logging.getLogger(__name__)

# Maximum characters per chunk sent to the model.
# MarianMT has a 512 token limit; ~300 chars is a conservative safe limit
# for non-Latin scripts where 1 character ≈ 1-2 tokens.
MAX_INPUT_CHARS: int = 300

# ── Model cache: (src, tgt) → HuggingFace pipeline object ────────────────
_pipeline_cache: dict[tuple[str, str], object] = {}


def _load_pipeline(src: str, tgt: str):
    """
    Load and cache a MarianMT translation pipeline for a language pair.

    Raises
    ------
    ValueError
        If no MarianMT model exists for this language pair.
    """
    key = (src, tgt)
    if key in _pipeline_cache:
        return _pipeline_cache[key]

    model_name = MARIAN_MODELS.get(key)
    if model_name is None:
        raise ValueError(
            f"No MarianMT model configured for language pair: {src} → {tgt}. "
            f"Available pairs: {list(MARIAN_MODELS.keys())}"
        )

    logger.info("Loading MarianMT model: %s", model_name)
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)
    model.eval()  # inference mode

    # device=-1 forces CPU in HuggingFace pipeline
    translation_pipeline = pipeline(
        task="translation",
        model=model,
        tokenizer=tokenizer,
        device=-1,  # CPU
    )
    _pipeline_cache[key] = translation_pipeline
    logger.info("Model loaded and cached: %s", model_name)
    return translation_pipeline


def _split_text(text: str, max_chars: int = MAX_INPUT_CHARS) -> list[str]:
    """
    Split text into chunks that fit within the model's token limit.
    Splits on sentence boundaries where possible, otherwise on word boundaries.
    """
    if len(text) <= max_chars:
        return [text]

    # Try splitting on common sentence-ending punctuation
    sentence_endings = re.compile(r'(?<=[.!?。！？\n])\s*')
    sentences = sentence_endings.split(text)

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(current) + len(sentence) <= max_chars:
            current += sentence + " "
        else:
            if current.strip():
                chunks.append(current.strip())
            # If single sentence exceeds limit, split on words
            if len(sentence) > max_chars:
                words = sentence.split()
                word_chunk = ""
                for word in words:
                    if len(word_chunk) + len(word) + 1 <= max_chars:
                        word_chunk += word + " "
                    else:
                        if word_chunk.strip():
                            chunks.append(word_chunk.strip())
                        word_chunk = word + " "
                if word_chunk.strip():
                    chunks.append(word_chunk.strip())
                current = ""
            else:
                current = sentence + " "

    if current.strip():
        chunks.append(current.strip())

    return chunks if chunks else [text]


def _translate_with_pipeline(text: str, src: str, tgt: str) -> str:
    """
    Translate text using a direct (src → tgt) pipeline.
    Handles chunking for long inputs.
    """
    translation_pipeline = _load_pipeline(src, tgt)
    chunks = _split_text(text)
    translated_chunks: list[str] = []

    for chunk in chunks:
        if not chunk.strip():
            continue
        try:
            result = translation_pipeline(chunk, max_length=512)
            translated_chunks.append(result[0]["translation_text"])
        except Exception as exc:
            logger.error(
                "Translation failed for chunk '%s': %s", chunk[:50], exc
            )
            translated_chunks.append(chunk)  # fallback: keep original

    return " ".join(translated_chunks)


def translate_text(text: str, src_lang: str, tgt_lang: str) -> str:
    """
    Translate text from src_lang to tgt_lang.

    Automatically pivots through English if no direct model exists.

    Parameters
    ----------
    text : str
        Text to translate.
    src_lang : str
        Source language ISO code (e.g., 'ja').
    tgt_lang : str
        Target language ISO code (e.g., 'en').

    Returns
    -------
    str
        Translated text. Returns original text if translation is not possible.
    """
    if not text or not text.strip():
        return text

    if src_lang == tgt_lang:
        return text

    # ── Attempt direct translation ─────────────────────────────────────
    if (src_lang, tgt_lang) in MARIAN_MODELS:
        logger.info("Direct translation: %s → %s", src_lang, tgt_lang)
        return _translate_with_pipeline(text, src_lang, tgt_lang)

    # ── Pivot through English ──────────────────────────────────────────
    logger.info(
        "No direct model for %s → %s. Pivoting through English.",
        src_lang,
        tgt_lang,
    )
    can_pivot = (
        (src_lang, "en") in MARIAN_MODELS
        and ("en", tgt_lang) in MARIAN_MODELS
    )
    if not can_pivot:
        logger.error(
            "Cannot translate %s → %s: no direct model and pivot "
            "through English is also unavailable.",
            src_lang,
            tgt_lang,
        )
        return text  # safe fallback

    intermediate = _translate_with_pipeline(text, src_lang, "en")
    logger.info("Pivot intermediate (en): '%s'", intermediate[:80])
    return _translate_with_pipeline(intermediate, "en", tgt_lang)