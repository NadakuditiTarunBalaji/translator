"""
ocr_engine.py
─────────────
EasyOCR-based text extraction with fast Unicode-based script detection.

Auto-detect strategy (fast, ~15-20 sec vs old multi-pass ~105 sec):
  Step 1: Run OCR with the always-cached English reader (~3-5 sec)
  Step 2: Classify any detected characters by Unicode ranges
          → Hiragana/Katakana → Japanese
          → Hangul            → Korean
          → CJK ideographs    → Chinese
          → Arabic / Devanagari / Thai / Cyrillic → respective language
  Step 3: Run full OCR once with the identified language model

For explicit source languages, skip auto-detect and run OCR directly
with the correct language model.

EasyOCR restriction handled:
  ch_sim, ch_tra, ja, ko, ar, hi, th are exclusive scripts — they can
  only be paired with English, never with each other in one reader.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import easyocr
import numpy as np

from config import (
    EASYOCR_EXCLUSIVE_WITH_ENGLISH,
    EASYOCR_LANG_MAP,
    OCR_CONFIDENCE_THRESHOLD,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════
# Data class
# ══════════════════════════════════════════════════════════════════════════

@dataclass
class DetectedRegion:
    """Single OCR-detected text region with bounding box and confidence."""
    bbox:       list[list[int]]   # [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
    text:       str
    confidence: float

    @property
    def x_min(self) -> int: return int(min(pt[0] for pt in self.bbox))
    @property
    def y_min(self) -> int: return int(min(pt[1] for pt in self.bbox))
    @property
    def x_max(self) -> int: return int(max(pt[0] for pt in self.bbox))
    @property
    def y_max(self) -> int: return int(max(pt[1] for pt in self.bbox))
    @property
    def width(self)  -> int: return self.x_max - self.x_min
    @property
    def height(self) -> int: return self.y_max - self.y_min
    @property
    def top_left(self)     -> tuple[int, int]: return (self.x_min, self.y_min)
    @property
    def bottom_right(self) -> tuple[int, int]: return (self.x_max, self.y_max)


# ══════════════════════════════════════════════════════════════════════════
# Reader cache
# ══════════════════════════════════════════════════════════════════════════

# Cache EasyOCR readers per language set to avoid reloading (~5-10 sec each)
_reader_cache: dict[tuple[str, ...], easyocr.Reader] = {}


def _get_reader(lang_codes: list[str]) -> easyocr.Reader:
    """Return cached EasyOCR reader for the given language codes."""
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
    Map NLLB code to a safe EasyOCR language list.
    Exclusive scripts (CJK, Arabic, Hindi, Thai) get only themselves + English.
    Latin scripts (French, German, etc.) get themselves + English.
    Unknown codes fall back to English-only.
    """
    if nllb_code not in EASYOCR_LANG_MAP:
        return ["en"]

    mapped = EASYOCR_LANG_MAP[nllb_code]
    exclusive = [c for c in mapped if c in EASYOCR_EXCLUSIVE_WITH_ENGLISH]
    if exclusive:
        return [exclusive[0], "en"]

    result = list(mapped)
    if "en" not in result:
        result.append("en")
    return result


# ══════════════════════════════════════════════════════════════════════════
# Core OCR runner
# ══════════════════════════════════════════════════════════════════════════

def _run_ocr_with_reader(
    image: np.ndarray,
    lang_codes: list[str],
    confidence_threshold: float,
) -> list[DetectedRegion]:
    """
    Run EasyOCR with settings tuned for challenging documents:
      - detail=1        : return bounding boxes
      - paragraph=False : keep individual text regions (not merged)
      - rotation_info   : try 0°, 90°, 180°, 270° for rotated text
    """
    reader = _get_reader(lang_codes)
    logger.info("OCR pass with langs=%s", lang_codes)

    try:
        raw_results: list[Any] = reader.readtext(
            image,
            detail=1,
            paragraph=False,
            # Try rotated orientations for vertical Japanese/Korean text
            rotation_info=[90, 180, 270],
            # Lower text detection threshold to catch faint text
            text_threshold=0.6,      # default 0.7
            low_text=0.3,             # default 0.4
            link_threshold=0.3,       # default 0.4
        )
    except Exception as exc:
        logger.warning("OCR failed for %s: %s", lang_codes, exc)
        return []

    regions: list[DetectedRegion] = []
    for bbox_raw, text, confidence in raw_results:
        text = text.strip()
        if not text:
            continue
        if confidence < confidence_threshold:
            continue
        bbox = [[int(x), int(y)] for x, y in bbox_raw]
        regions.append(DetectedRegion(
            bbox=bbox,
            text=text,
            confidence=confidence,
        ))

    regions.sort(key=lambda r: (r.y_min, r.x_min))
    logger.info("OCR extracted %d regions", len(regions))
    return regions


# ══════════════════════════════════════════════════════════════════════════
# Fast script detection via Unicode ranges
# ══════════════════════════════════════════════════════════════════════════

# Unicode ranges that uniquely identify a script/language family.
# Ordered by specificity — kana ranges checked before generic CJK.
UNICODE_SCRIPT_RANGES: list[tuple[int, int, str]] = [
    (0x3040, 0x309F, "jpn_Jpan"),   # Hiragana
    (0x30A0, 0x30FF, "jpn_Jpan"),   # Katakana
    (0xAC00, 0xD7AF, "kor_Hang"),   # Hangul
    (0x0600, 0x06FF, "ara_Arab"),   # Arabic
    (0x0750, 0x077F, "ara_Arab"),   # Arabic Supplement
    (0x0900, 0x097F, "hin_Deva"),   # Devanagari
    (0x0E00, 0x0E7F, "tha_Thai"),   # Thai
    (0x0400, 0x04FF, "rus_Cyrl"),   # Cyrillic
    (0x4E00, 0x9FFF, "zho_Hans"),   # CJK Unified Ideographs (Chinese fallback)
]


def _classify_script(text: str) -> Optional[str]:
    """
    Detect script from Unicode ranges of characters in text.

    Priority rules:
      1. Hiragana or Katakana → Japanese (even if Kanji also present)
      2. Hangul               → Korean
      3. Arabic/Devanagari/Thai/Cyrillic → respective language
      4. CJK ideographs only (no kana/hangul) → Chinese
      5. No non-Latin characters found → None (assume English/Latin)
    """
    if not text:
        return None

    script_counts: dict[str, int] = {}
    for char in text:
        code = ord(char)
        for start, end, nllb in UNICODE_SCRIPT_RANGES:
            if start <= code <= end:
                script_counts[nllb] = script_counts.get(nllb, 0) + 1
                break

    if not script_counts:
        return None

    # Priority: kana beats generic CJK; hangul beats generic CJK
    if "jpn_Jpan" in script_counts:
        return "jpn_Jpan"
    if "kor_Hang" in script_counts:
        return "kor_Hang"

    # Otherwise return the most-frequent detected script
    return max(script_counts.items(), key=lambda kv: kv[1])[0]


def _fast_detect_script(
    image: np.ndarray,
    confidence_threshold: float,
) -> str:
    """
    Detect the source script quickly using the English OCR reader.

    Even when English recognition cannot properly read foreign scripts,
    EasyOCR's language-agnostic text detector still finds text regions
    and attempts recognition. The output — even if garbled — usually
    contains enough Unicode-range signal to classify the script.

    Returns the NLLB language code (e.g. 'jpn_Jpan') or 'eng_Latn' fallback.
    """
    reader = _get_reader(["en"])
    logger.info("Fast script detection: sampling with English reader")

    try:
        raw = reader.readtext(image, detail=1, paragraph=False)
    except Exception as exc:
        logger.warning("Fast-detect OCR failed: %s", exc)
        return "eng_Latn"

    sample_text = " ".join(text for _, text, _ in raw)
    logger.debug("Fast-detect text sample: %s", sample_text[:200])

    detected = _classify_script(sample_text)
    if detected:
        logger.info("Script detected via Unicode ranges: %s", detected)
        return detected

    logger.info("No non-Latin script detected — assuming English.")
    return "eng_Latn"


# ══════════════════════════════════════════════════════════════════════════
# Auto-detect orchestrator
# ══════════════════════════════════════════════════════════════════════════

def _auto_detect_ocr(
    image: np.ndarray,
    confidence_threshold: float,
) -> tuple[list[DetectedRegion], str]:
    """
    Fast auto-detect: identify script first, then run OCR with correct model.

    Timing improvement:
      Old multi-pass: 7 OCR passes × ~15 sec  ≈ 105 sec
      New fast path: 1 detect + 1 full OCR    ≈ 15-20 sec  (~5x faster)
    """
    # Step 1: Fast script identification
    detected_nllb = _fast_detect_script(image, confidence_threshold)

    # Step 2: If Latin-only, just run English OCR properly
    if detected_nllb == "eng_Latn":
        logger.info("Latin-only detected — running English OCR")
        regions = _run_ocr_with_reader(image, ["en"], confidence_threshold)
        return regions, "eng_Latn"

    # Step 3: Run full OCR with the detected language's model
    lang_codes = _resolve_lang_codes(detected_nllb)
    logger.info("Running full OCR with detected language model: %s", lang_codes)
    regions = _run_ocr_with_reader(image, lang_codes, confidence_threshold)

    # Fallback: if language-specific OCR returned nothing, use English
    if not regions:
        logger.warning(
            "Language-specific OCR returned no regions — "
            "falling back to English pass."
        )
        regions = _run_ocr_with_reader(image, ["en"], confidence_threshold)
        return regions, "eng_Latn"

    return regions, detected_nllb


# ══════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════

def extract_text_regions(
    image: np.ndarray,
    source_lang_nllb: str,
    confidence_threshold: float = OCR_CONFIDENCE_THRESHOLD,
) -> tuple[list[DetectedRegion], str]:
    """
    Extract text regions with bounding boxes from an image.

    Parameters
    ----------
    image : np.ndarray
        RGB image as numpy array.
    source_lang_nllb : str
        NLLB language code (e.g. 'jpn_Jpan') or 'auto' for detection.
    confidence_threshold : float
        Discard detections below this score.

    Returns
    -------
    (regions, detected_nllb_code)
        For explicit language, detected_nllb_code == source_lang_nllb.
        For 'auto', detected_nllb_code is the identified source language.
    """
    if source_lang_nllb == "auto":
        return _auto_detect_ocr(image, confidence_threshold)

    lang_codes = _resolve_lang_codes(source_lang_nllb)
    regions = _run_ocr_with_reader(image, lang_codes, confidence_threshold)
    return regions, source_lang_nllb