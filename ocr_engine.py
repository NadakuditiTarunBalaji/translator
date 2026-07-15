"""
ocr_engine.py
─────────────
PaddleOCR-based text extraction with fast Unicode-based script detection.

PaddleOCR 2.7.3 + PaddlePaddle 2.6.2 (CPU-only) — verified working.

Why PaddleOCR over EasyOCR:
  - DBNet text detector: better on vertical text, dense text,
    curved regions, manga speech bubbles, and CJK content
  - CRNN recognizer: high accuracy on CJK scripts
  - use_angle_cls=True: detects rotated/vertical text automatically
  - 80+ language models available
  - CPU-optimized

Auto-detect strategy:
  Step 1: Fast script identification with PaddleOCR 'ch' reader
          (Chinese model has broad CJK + Latin coverage)
  Step 2: Full OCR with the correctly identified language model

For explicit source languages, skip auto-detect and run OCR directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from paddleocr import PaddleOCR

from config import (
    OCR_CONFIDENCE_THRESHOLD,
    PADDLEOCR_LANG_MAP,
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
# PaddleOCR reader cache
# ══════════════════════════════════════════════════════════════════════════

_reader_cache: dict[str, PaddleOCR] = {}


def _get_reader(paddle_lang: str) -> PaddleOCR:
    """
    Return cached PaddleOCR reader for the given language.
    Each language has its own dedicated model in PaddleOCR.
    Creating a reader is expensive; caching is essential.
    """
    if paddle_lang not in _reader_cache:
        logger.info("Initialising PaddleOCR reader for: '%s'", paddle_lang)
        _reader_cache[paddle_lang] = PaddleOCR(
            use_angle_cls=True,   # detect rotated / vertical text
            lang=paddle_lang,
            use_gpu=False,        # CPU-only per project constraint
            show_log=False,       # suppress PaddleOCR verbose output
        )
        logger.info("PaddleOCR reader ready: '%s'", paddle_lang)
    return _reader_cache[paddle_lang]


def _resolve_paddle_lang(nllb_code: str) -> str:
    """Map NLLB code to PaddleOCR language code. Fallback: 'en'."""
    return PADDLEOCR_LANG_MAP.get(nllb_code, "en")


# ══════════════════════════════════════════════════════════════════════════
# Core PaddleOCR runner
# ══════════════════════════════════════════════════════════════════════════

def _run_paddle_ocr(
    image: np.ndarray,
    paddle_lang: str,
    confidence_threshold: float,
) -> list[DetectedRegion]:
    """
    Run PaddleOCR and return filtered detected regions.

    PaddleOCR output format:
      [
        [
          [[x1,y1],[x2,y1],[x2,y2],[x1,y2]],    # 4 corner points
          ("detected text", confidence_float)
        ],
        ...
      ]
    """
    reader = _get_reader(paddle_lang)
    logger.info("PaddleOCR pass lang='%s' image shape=%s",
                paddle_lang, image.shape)

    try:
        raw_results = reader.ocr(image, cls=True)
    except Exception as exc:
        logger.warning("PaddleOCR failed for '%s': %s", paddle_lang, exc)
        return []

    if not raw_results or raw_results[0] is None:
        logger.warning("PaddleOCR returned no results")
        return []

    regions: list[DetectedRegion] = []
    for line in raw_results[0]:
        if line is None:
            continue
        bbox_raw, (text, confidence) = line
        text = text.strip()
        if not text:
            continue
        if confidence < confidence_threshold:
            continue
        bbox = [[int(x), int(y)] for x, y in bbox_raw]
        regions.append(DetectedRegion(
            bbox=bbox,
            text=text,
            confidence=float(confidence),
        ))

    regions = _reading_order_sort(regions)
    logger.info(
        "PaddleOCR extracted %d regions (sorted into reading order)",
        len(regions),
    )
    return regions


# ══════════════════════════════════════════════════════════════════════════
# Fast script detection via Unicode ranges
# ══════════════════════════════════════════════════════════════════════════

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
# ── ADD near the top of the module, after the UNICODE_SCRIPT_RANGES block ──

def _reading_order_sort(regions: list["DetectedRegion"]) -> list["DetectedRegion"]:
    """
    Sort regions into human reading order (top-to-bottom, left-to-right)
    using row-band clustering.

    Why: naive sort by (y_min, x_min) puts boxes into wrong rows when tops
    of same-row boxes differ by a few pixels — which is normal OCR output.

    Algorithm:
      1. Compute median box height H across all regions.
      2. Sort regions by y_center.
      3. Walk regions; start a new row whenever the y_center gap from the
         previous row's median exceeds ROW_GAP_RATIO * H.
      4. Within each row, sort by x_min.
      5. Emit rows in top-to-bottom order.

    Complexity: O(n log n). Safe on empty input.
    """
    if len(regions) <= 1:
        return list(regions)

    ROW_GAP_RATIO = 0.6   # tuned for PaddleOCR line spacing

    heights = [max(r.height, 1) for r in regions]
    median_h = sorted(heights)[len(heights) // 2]
    row_threshold = median_h * ROW_GAP_RATIO

    # 1. Sort by y_center to walk top-down
    def y_center(r: "DetectedRegion") -> float:
        return (r.y_min + r.y_max) / 2.0

    by_y = sorted(regions, key=y_center)

    # 2. Cluster into rows
    rows: list[list["DetectedRegion"]] = []
    current_row: list["DetectedRegion"] = [by_y[0]]
    current_row_center = y_center(by_y[0])

    for r in by_y[1:]:
        c = y_center(r)
        if abs(c - current_row_center) <= row_threshold:
            current_row.append(r)
            # Update row center as running median of members
            centers = sorted(y_center(x) for x in current_row)
            current_row_center = centers[len(centers) // 2]
        else:
            rows.append(current_row)
            current_row = [r]
            current_row_center = c
    rows.append(current_row)

    # 3. Sort each row left-to-right, then flatten
    ordered: list["DetectedRegion"] = []
    for row in rows:
        row.sort(key=lambda r: r.x_min)
        ordered.extend(row)

    return ordered


def _classify_script(text: str) -> Optional[str]:
    """
    Detect script from Unicode character ranges.

    Priority rules:
      1. Hiragana or Katakana → Japanese (even with Kanji)
      2. Hangul               → Korean
      3. Other scripts        → respective language
      4. CJK ideographs only  → Chinese
      5. No non-Latin chars   → None (Latin/English)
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

    if "jpn_Jpan" in script_counts:
        return "jpn_Jpan"
    if "kor_Hang" in script_counts:
        return "kor_Hang"

    return max(script_counts.items(), key=lambda kv: kv[1])[0]


def _fast_detect_script(
    image: np.ndarray,
    confidence_threshold: float,
) -> str:
    """
    Detect source script quickly using PaddleOCR's 'ch' reader.

    Why 'ch': the Chinese model is trained on both Chinese AND English,
    with broad Unicode coverage. It correctly identifies characters from
    other CJK ranges (via Kanji overlap), which is sufficient for script
    classification even if recognition isn't perfect.

    Returns NLLB language code, or 'eng_Latn' if no non-Latin found.
    """
    logger.info("Fast script detection using PaddleOCR 'ch' reader")

    try:
        reader = _get_reader("ch")
        raw = reader.ocr(image, cls=True)
    except Exception as exc:
        logger.warning("Fast-detect OCR failed: %s", exc)
        return "eng_Latn"

    if not raw or raw[0] is None:
        return "eng_Latn"

    sample_text = " ".join(
        line[1][0] for line in raw[0]
        if line is not None
    )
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

    Timing: ~10-15 sec total (1 detect + 1 full pass) vs old 100+ sec.
    """
    detected_nllb = _fast_detect_script(image, confidence_threshold)

    paddle_lang = _resolve_paddle_lang(detected_nllb)
    logger.info(
        "Full OCR pass with paddle_lang='%s' (detected='%s')",
        paddle_lang, detected_nllb,
    )
    regions = _run_paddle_ocr(image, paddle_lang, confidence_threshold)

    if not regions:
        logger.warning(
            "Language-specific OCR returned no regions — "
            "falling back to English pass."
        )
        regions = _run_paddle_ocr(image, "en", confidence_threshold)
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
        For explicit language: detected_nllb_code == source_lang_nllb.
        For 'auto': detected_nllb_code is the identified source language.
    """
    if source_lang_nllb == "auto":
        return _auto_detect_ocr(image, confidence_threshold)

    paddle_lang = _resolve_paddle_lang(source_lang_nllb)
    regions = _run_paddle_ocr(image, paddle_lang, confidence_threshold)
    return regions, source_lang_nllb