"""
opus_translator.py
──────────────────
Helsinki-NLP OPUS-MT translation handler with single + batch APIs.
"""

from __future__ import annotations

import logging
import re

from transformers import MarianMTModel, MarianTokenizer, pipeline

from config import OPUS_MT_ROUTES

logger = logging.getLogger(__name__)

MAX_INPUT_CHARS: int = 300
BATCH_SIZE:      int = 8

_opus_pipeline_cache: dict[tuple[str, str], object] = {}


def _load_opus_pipeline(src_nllb: str, tgt_nllb: str):
    """Load and cache MarianMT pipeline for a language pair."""
    key = (src_nllb, tgt_nllb)
    if key in _opus_pipeline_cache:
        return _opus_pipeline_cache[key]

    model_id = OPUS_MT_ROUTES.get(key)
    if model_id is None:
        raise ValueError(f"No OPUS-MT model for ({src_nllb}, {tgt_nllb})")

    logger.info("Loading OPUS-MT model: %s", model_id)
    tokenizer = MarianTokenizer.from_pretrained(model_id)
    model     = MarianMTModel.from_pretrained(model_id)
    model.eval()

    # NOTE: batch_size removed to avoid DataLoader/shm.dll on Windows.
    # Batching is handled manually inside translate_with_opus_batch.
    opus_pipeline = pipeline(
        task="translation",
        model=model,
        tokenizer=tokenizer,
        device=-1,
        max_length=512,
    )
    _opus_pipeline_cache[key] = opus_pipeline
    logger.info("OPUS-MT cached: %s", model_id)
    return opus_pipeline

def _split_text(text: str, max_chars: int = MAX_INPUT_CHARS) -> list[str]:
    """Split long text into model-safe chunks."""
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
    """Translate a single text via OPUS-MT."""
    if not text or not text.strip():
        return text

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


def translate_with_opus_batch(
    texts: list[str],
    src_nllb: str,
    tgt_nllb: str,
) -> list[str]:
    """
    Batch translate multiple texts via OPUS-MT.

    IMPORTANT (Windows fix):
      We call the pipeline WITHOUT batch_size to avoid HuggingFace's
      DataLoader path, which requires torch.shm on Windows and fails
      with WinError 127 (shm.dll not found) on torch >= 2.6.

      Instead we pass the entire list to the pipeline in one call —
      transformers handles internal micro-batching inside a single
      Python process without spawning DataLoader workers.

    Preserves input order. Empty strings pass through unchanged.
    """
    if not texts:
        return []

    try:
        opus_pipeline = _load_opus_pipeline(src_nllb, tgt_nllb)
    except Exception as exc:
        logger.error("Cannot load OPUS-MT for batch: %s", exc)
        return list(texts)

    # Filter empty texts but remember their positions
    indexed_non_empty = [(i, t) for i, t in enumerate(texts) if t and t.strip()]
    if not indexed_non_empty:
        return list(texts)

    inputs = [t for _, t in indexed_non_empty]

    try:
        # KEY FIX: No batch_size argument — avoids DataLoader path entirely.
        # Transformers processes the list internally without shm.dll.
        outputs = opus_pipeline(inputs, max_length=512)
    except Exception as exc:
        logger.error("OPUS-MT batch call failed: %s", exc)
        # Fallback: translate one-at-a-time (slower but always works)
        return _fallback_sequential_opus(texts, src_nllb, tgt_nllb, opus_pipeline)

    results = list(texts)
    for (idx, _), out in zip(indexed_non_empty, outputs):
        results[idx] = out["translation_text"]

    return results


def _fallback_sequential_opus(
    texts: list[str],
    src_nllb: str,
    tgt_nllb: str,
    opus_pipeline,
) -> list[str]:
    """Last-resort sequential translation when batch fails."""
    logger.warning("Falling back to sequential OPUS-MT translation")
    results = list(texts)
    for i, text in enumerate(texts):
        if not text or not text.strip():
            continue
        try:
            out = opus_pipeline(text, max_length=512)
            results[i] = out[0]["translation_text"]
        except Exception as exc:
            logger.error("Sequential fallback failed on '%s': %s", text[:50], exc)
    return results