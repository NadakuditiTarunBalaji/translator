"""
ocr_engine.py
─────────────
EasyOCR-based text extraction with bounding box output.

Key fix: EasyOCR restricts certain script models (CJK, Arabic, Hindi, Thai)
to English-only companions. Mixing ch_sim + ja + ar in one reader causes:
    "Chinese_sim is only compatible with English"

Solution:
  - Each non-Latin script gets its own dedicated reader: [script, "en"]
  - Auto-detect mode uses ["en"] for initial OCR, then the pipeline
    re-runs OCR after language detection with the correct model.
  - Latin scripts (fr, de, es, etc.) can share a combined reader.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import easyocr
import numpy as np

from config import (
    EASYOCR_LANG_MAP,
    EASYOCR_EXCLUSIVE_WITH_ENGLISH,
    OCR_CONFIDENCE_THRESHOLD,
)

logger = logging.getLogger(__name__)


@dataclass
class DetectedRegion:
    """Single OCR-detected text region."""
    bbox:       list[list[int]]
    text:       str
    confidence: float

    @property
    def x_min(self) -> int:
        return int(min(pt[0] for pt in self.bbox))

    @property
    def y_min(self) -> int:
        return int(min(pt[1] for pt in self.bbox))

    @property
    def x_max(self) -> int:
        return int(max(pt[0] for pt in self.bbox))

    @property
    def y_max(self) -> int:
        return int(max(pt[1] for pt in self.bbox))

    @property
    def width(self) -> int:
        return self.x_max - self.x_min

    @property
    def height(self) -> int:
        return self.y_max - self.y_min

    @property
    def top_left(self) -> tuple[int, int]:
        return (self.x_min, self.y_min)

    @property
    def bottom_right(self) -> tuple[int, int]:
        return (self.x_max, self.y_max)


# ── EasyOCR reader cache ───────────────────────────────────────────────────
_reader_cache: dict[tuple[str, ...], easyocr.Reader] = {}


def _get_reader(lang_codes: list[str]) -> easyocr.Reader:
    """
    Return a cached EasyOCR reader for the given language codes.
    Always ensures English is included.
    Never mixes exclusive scripts with each other.
    """
    # Ensure English is always present
    if "en" not in lang_codes:
        lang_codes = lang_codes + ["en"]

    # Safety: if any exclusive script is present, strip all other
    # exclusive scripts — keep only the first exclusive + English
    exclusive_in_list = [c for c in lang_codes if c in EASYOCR_EXCLUSIVE_WITH_ENGLISH]
    if len(exclusive_in_list) > 1:
        # Keep only the first exclusive script + English
        primary = exclusive_in_list[0]
        lang_codes = [primary, "en"]
        logger.warning(
            "Multiple exclusive EasyOCR scripts requested: %s. "
            "Using only '%s' + 'en'.",
            exclusive_in_list, primary,
        )

    key = tuple(sorted(set(lang_codes)))
    if key not in _reader_cache:
        logger.info("Initialising EasyOCR reader for: %s", list(key))
        _reader_cache[key] = easyocr.Reader(
            list(key),
            gpu=False,
            verbose=False,
        )
        logger.info("EasyOCR reader ready: %s", list(key))
    return _reader_cache[key]


def _resolve_lang_codes(nllb_code: str) -> list[str]:
    """
    Resolve NLLB language code to a safe EasyOCR language list.

    Rules:
      - Known NLLB code → mapped EasyOCR codes + "en"
      - Unknown / "auto" → ["en"] only (safe fallback for initial pass)
      - Exclusive scripts get only themselves + "en"
    """
    if nllb_code == "auto" or nllb_code not in EASYOCR_LANG_MAP:
        # Auto mode: use English only for initial OCR pass
        # Pipeline will re-run after language detection
        logger.info(
            "OCR language 'auto' or unknown — using ['en'] for initial pass."
        )
        return ["en"]

    mapped = EASYOCR_LANG_MAP[nllb_code]  # e.g. ["ch_sim"] or ["fr"]

    # Check if any mapped code is exclusive
    exclusive = [c for c in mapped if c in EASYOCR_EXCLUSIVE_WITH_ENGLISH]
    if exclusive:
        # Use only the exclusive script + English
        return [exclusive[0], "en"]

    # Latin/non-exclusive: include English alongside
    result = list(mapped)
    if "en" not in result:
        result.append("en")
    return result


def _run_ocr(
    image: np.ndarray,
    lang_codes: list[str],
    confidence_threshold: float,
) -> list[DetectedRegion]:
    """
    Run EasyOCR with given language codes and return filtered regions.
    """
    reader = _get_reader(lang_codes)

    logger.info(
        "Running EasyOCR (langs=%s) on image shape %s",
        lang_codes, image.shape,
    )

    raw_results: list[Any] = reader.readtext(image)

    regions: list[DetectedRegion] = []
    for bbox_raw, text, confidence in raw_results:
        text = text.strip()
        if not text:
            continue
        if confidence < confidence_threshold:
            logger.debug(
                "Discarding low-confidence (%.2f): '%s'", confidence, text
            )
            continue
        bbox = [[int(x), int(y)] for x, y in bbox_raw]
        regions.append(DetectedRegion(
            bbox=bbox,
            text=text,
            confidence=confidence,
        ))

    regions.sort(key=lambda r: (r.y_min, r.x_min))
    logger.info("EasyOCR: %d regions detected.", len(regions))
    return regions


def extract_text_regions(
    image: np.ndarray,
    source_lang_nllb: str,
    confidence_threshold: float = OCR_CONFIDENCE_THRESHOLD,
) -> list[DetectedRegion]:
    """
    Extract text regions from image using EasyOCR.

    Parameters
    ----------
    image : np.ndarray
        RGB image as numpy array.
    source_lang_nllb : str
        NLLB language code (e.g., 'jpn_Jpan') or 'auto'.
    confidence_threshold : float
        Discard detections below this score.

    Returns
    -------
    list[DetectedRegion]
    """
    lang_codes = _resolve_lang_codes(source_lang_nllb)
    return _run_ocr(image, lang_codes, confidence_threshold)