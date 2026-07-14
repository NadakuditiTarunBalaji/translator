"""
nllb_translator.py
──────────────────
NLLB-200 Distilled 600M translation handler.

Used for:
  - Rare language pairs without a dedicated OPUS-MT model
  - Languages not covered by Helsinki-NLP (Hindi, Thai, Indonesian, etc.)
  - Any pair the router cannot match to OPUS-MT

Model is loaded LAZILY — only when first needed.
This preserves RAM for users who only use common language pairs.

Memory footprint: ~2.4 GB float32
CPU inference:    ~5–20 seconds per sentence on Intel i7
"""

from __future__ import annotations

import logging
import re

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

from config import NLLB_MODEL_ID

logger = logging.getLogger(__name__)

MAX_INPUT_CHARS: int = 400   # NLLB handles slightly longer inputs than MarianMT

# ── Singleton ──────────────────────────────────────────────────────────────
_nllb_pipeline = None


def _load_nllb_pipeline():
    """
    Load NLLB-200 Distilled 600M pipeline on first call.
    Subsequent calls return the cached instance.

    Model runs on CPU (device=-1).
    float32 is used for numerical stability on CPU
    (float16 has poor support on most CPU backends).
    """
    global _nllb_pipeline
    if _nllb_pipeline is not None:
        return _nllb_pipeline

    logger.info(
        "Loading NLLB-200 Distilled 600M: %s (first-time load, ~2.4GB)...",
        NLLB_MODEL_ID,
    )
    tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        NLLB_MODEL_ID,
        torch_dtype=torch.float32,
    )
    model.eval()

    _nllb_pipeline = pipeline(
        task="translation",
        model=model,
        tokenizer=tokenizer,
        device=-1,          # CPU
        max_length=512,
    )
    logger.info("NLLB-200 model loaded and cached.")
    return _nllb_pipeline


def _split_text(text: str, max_chars: int = MAX_INPUT_CHARS) -> list[str]:
    """Split text into NLLB-safe chunks."""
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
    """
    Translate text using NLLB-200 Distilled 600M.

    Parameters
    ----------
    text : str
        Text to translate.
    src_nllb : str
        Source NLLB language code (e.g., 'tha_Thai', 'hin_Deva').
    tgt_nllb : str
        Target NLLB language code (e.g., 'eng_Latn').

    Returns
    -------
    str
        Translated text, or original if translation fails.
    """
    try:
        nllb_pipeline = _load_nllb_pipeline()
        chunks = _split_text(text)
        results = []

        for chunk in chunks:
            if not chunk.strip():
                continue
            logger.debug(
                "NLLB-200 translating chunk (%s → %s): '%s'",
                src_nllb, tgt_nllb, chunk[:50],
            )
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