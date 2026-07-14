"""
opus_translator.py
──────────────────
Helsinki-NLP OPUS-MT translation handler.

Characteristics:
  - Each model is ~300MB
  - Fast CPU inference (~1–3 sec per sentence)
  - Per-language-pair models (loaded lazily and cached)
  - Uses standard ISO 639-1 codes internally
  - Best for: common European ↔ English, CJK ↔ English pairs

Model cache: dict keyed by (src_nllb, tgt_nllb) to avoid reloading.
"""

from __future__ import annotations

import logging
import re

import torch
from transformers import MarianMTModel, MarianTokenizer, pipeline

from config import OPUS_MT_ROUTES

logger = logging.getLogger(__name__)

MAX_INPUT_CHARS: int = 300

# ── Model cache ────────────────────────────────────────────────────────────
_opus_pipeline_cache: dict[tuple[str, str], object] = {}


def _load_opus_pipeline(src_nllb: str, tgt_nllb: str):
    """
    Load and cache a MarianMT pipeline for the given NLLB language pair.

    Raises
    ------
    ValueError
        If no OPUS-MT model is configured for this pair.
    """
    key = (src_nllb, tgt_nllb)
    if key in _opus_pipeline_cache:
        return _opus_pipeline_cache[key]

    model_id = OPUS_MT_ROUTES.get(key)
    if model_id is None:
        raise ValueError(
            f"No OPUS-MT model for ({src_nllb}, {tgt_nllb}). "
            "This pair should have been routed to NLLB-200."
        )

    logger.info("Loading OPUS-MT model: %s", model_id)
    tokenizer = MarianTokenizer.from_pretrained(model_id)
    model     = MarianMTModel.from_pretrained(model_id)
    model.eval()

    opus_pipeline = pipeline(
        task="translation",
        model=model,
        tokenizer=tokenizer,
        device=-1,          # CPU
        max_length=512,
    )
    _opus_pipeline_cache[key] = opus_pipeline
    logger.info("OPUS-MT model cached: %s", model_id)
    return opus_pipeline


def _split_text(text: str, max_chars: int = MAX_INPUT_CHARS) -> list[str]:
    """Split text into model-safe chunks on sentence boundaries."""
    if len(text) <= max_chars:
        return [text]

    sentence_endings = re.compile(r'(?<=[.!?。！？\n])\s*')
    sentences = sentence_endings.split(text)
    chunks, current = [], ""

    for sentence in sentences:
        if len(current) + len(sentence) <= max_chars:
            current += sentence + " "
        else:
            if current.strip():
                chunks.append(current.strip())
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


def translate_with_opus(text: str, src_nllb: str, tgt_nllb: str) -> str:
    """
    Translate text using Helsinki-NLP OPUS-MT.

    Parameters
    ----------
    text : str
        Text to translate.
    src_nllb : str
        Source NLLB code (used to look up the correct model).
    tgt_nllb : str
        Target NLLB code (used to look up the correct model).

    Returns
    -------
    str
        Translated text, or original text if translation fails.
    """
    try:
        opus_pipeline = _load_opus_pipeline(src_nllb, tgt_nllb)
        chunks = _split_text(text)
        results = []

        for chunk in chunks:
            if not chunk.strip():
                continue
            output = opus_pipeline(chunk, max_length=512)
            results.append(output[0]["translation_text"])

        return " ".join(results)

    except Exception as exc:
        logger.error(
            "OPUS-MT translation failed (%s → %s): %s",
            src_nllb, tgt_nllb, exc,
        )
        return text