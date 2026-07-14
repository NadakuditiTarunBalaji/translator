"""
language_detector.py
────────────────────
fastText-based language identification.

Model: facebook/fasttext-language-identification
  - 218 languages supported
  - Sub-millisecond inference
  - ~900 KB model file
  - Outputs NLLB-style language codes directly

This replaces langdetect which:
  - Supports only 55 languages
  - Is non-deterministic without seeding
  - Is slower on short texts
"""

from __future__ import annotations

import logging

import fasttext
from huggingface_hub import hf_hub_download

from config import FASTTEXT_MODEL_ID, FASTTEXT_TO_NLLB, NLLB_TO_DISPLAY

logger = logging.getLogger(__name__)

# ── Singleton ──────────────────────────────────────────────────────────────
_fasttext_model = None


def _get_model():
    """
    Load the fastText language identification model once and cache it.
    The HuggingFace Hub caches the downloaded file locally.
    """
    global _fasttext_model
    if _fasttext_model is not None:
        return _fasttext_model

    logger.info("Loading fastText language identification model...")
    model_path = hf_hub_download(
        repo_id=FASTTEXT_MODEL_ID,
        filename="model.bin",
    )
    _fasttext_model = fasttext.load_model(model_path)
    logger.info("fastText model loaded from: %s", model_path)
    return _fasttext_model


def detect_language(text: str) -> str:
    """
    Detect the dominant language of extracted text.

    Parameters
    ----------
    text : str
        Concatenated OCR-extracted text from all regions.

    Returns
    -------
    str
        NLLB language code (e.g., 'jpn_Jpan', 'zho_Hans', 'eng_Latn').
        Returns 'eng_Latn' as safe fallback if detection fails.
    """
    if not text or not text.strip():
        logger.warning("Empty text passed to language detector; defaulting to eng_Latn.")
        return "eng_Latn"

    # fastText cannot handle newlines in input
    clean_text = text.replace("\n", " ").strip()

    try:
        model = _get_model()

        # k=3: get top 3 predictions for logging/debugging
        predictions, confidences = model.predict(clean_text, k=3)

        # Primary prediction
        top_label: str  = predictions[0].replace("__label__", "")
        top_conf:  float = confidences[0]

        logger.info(
            "fastText top predictions: %s",
            [
                (p.replace("__label__", ""), f"{c:.2%}")
                for p, c in zip(predictions, confidences)
            ],
        )

        # Map to our NLLB code
        nllb_code = FASTTEXT_TO_NLLB.get(top_label)
        if nllb_code:
            display = NLLB_TO_DISPLAY.get(nllb_code, nllb_code)
            logger.info(
                "Detected language: %s (%s) with confidence %.2f%%",
                display, nllb_code, top_conf * 100,
            )
            return nllb_code

        # If not in our supported set, return the raw code anyway
        # The router and translator will handle unsupported languages via NLLB-200
        logger.warning(
            "fastText returned '%s' not in FASTTEXT_TO_NLLB map. "
            "Returning raw code — NLLB-200 will handle it.",
            top_label,
        )
        return top_label

    except Exception as exc:
        logger.error("Language detection error: %s — defaulting to eng_Latn.", exc)
        return "eng_Latn"