"""
nllb_translator.py
──────────────────
NLLB-200 Distilled 600M translation handler with single + batch APIs.
"""

from __future__ import annotations

import logging
import re

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

from config import NLLB_MODEL_ID

logger = logging.getLogger(__name__)

MAX_INPUT_CHARS: int = 400
BATCH_SIZE:      int = 4

_nllb_pipeline = None


def _load_nllb_pipeline():
    """Load NLLB-200 pipeline once and cache."""
    global _nllb_pipeline
    if _nllb_pipeline is not None:
        return _nllb_pipeline

    logger.info(
        "Loading NLLB-200 Distilled 600M: %s (first-time ~2.4GB)...",
        NLLB_MODEL_ID,
    )
    tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        NLLB_MODEL_ID,
        torch_dtype=torch.float32,
    )
    model.eval()

    # NOTE: batch_size removed to avoid DataLoader/shm.dll on Windows.
    _nllb_pipeline = pipeline(
        task="translation",
        model=model,
        tokenizer=tokenizer,
        device=-1,
        max_length=512,
    )
    logger.info("NLLB-200 cached.")
    return _nllb_pipeline


def _split_text(text: str, max_chars: int = MAX_INPUT_CHARS) -> list[str]:
    """Split long text into NLLB-safe chunks."""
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


def translate_with_nllb(text: str, src_nllb: str, tgt_nllb: str) -> str:
    """Translate a single text via NLLB-200."""
    if not text or not text.strip():
        return text

    try:
        nllb_pipeline = _load_nllb_pipeline()
        chunks = _split_text(text)
        results = []
        for chunk in chunks:
            if not chunk.strip():
                continue
            output = nllb_pipeline(
                chunk,
                src_lang=src_nllb,
                tgt_lang=tgt_nllb,
                max_length=512,
            )
            results.append(output[0]["translation_text"])
        return " ".join(results)
    except Exception as exc:
        logger.error(
            "NLLB-200 translation failed (%s → %s): %s",
            src_nllb, tgt_nllb, exc,
        )
        return text


def translate_with_nllb_batch(
    texts: list[str],
    src_nllb: str,
    tgt_nllb: str,
) -> list[str]:
    """
    Batch translate via NLLB-200.
    Windows fix: no batch_size argument (avoids shm.dll load).
    """
    if not texts:
        return []

    try:
        nllb_pipeline = _load_nllb_pipeline()
    except Exception as exc:
        logger.error("Cannot load NLLB for batch: %s", exc)
        return list(texts)

    indexed_non_empty = [(i, t) for i, t in enumerate(texts) if t and t.strip()]
    if not indexed_non_empty:
        return list(texts)

    inputs = [t for _, t in indexed_non_empty]

    try:
        outputs = nllb_pipeline(
            inputs,
            src_lang=src_nllb,
            tgt_lang=tgt_nllb,
            max_length=512,
        )
    except Exception as exc:
        logger.error("NLLB batch call failed: %s", exc)
        # Fallback: sequential
        logger.warning("Falling back to sequential NLLB translation")
        results = list(texts)
        for i, text in enumerate(texts):
            if not text or not text.strip():
                continue
            try:
                out = nllb_pipeline(
                    text, src_lang=src_nllb, tgt_lang=tgt_nllb, max_length=512,
                )
                results[i] = out[0]["translation_text"]
            except Exception:
                pass
        return results

    results = list(texts)
    for (idx, _), out in zip(indexed_non_empty, outputs):
        results[idx] = out["translation_text"]

    return results