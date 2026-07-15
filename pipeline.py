"""
pipeline.py — improved OCR pre-processing for small/dense text.
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from config import NLLB_TO_DISPLAY, SUPPORTED_LANGUAGES
from language_detector import detect_language
from ocr_engine import DetectedRegion, extract_text_regions, _reading_order_sort
from translation_router import route_translation_batch, decide_backend
from image_reconstructor import reconstruct_image
from text_normalizer import normalize_ocr_token, is_translation_junk

logger = logging.getLogger(__name__)

# Upscale images below this width to improve OCR on small text.
# PaddleOCR (like EasyOCR) performs significantly better on text ≥ 20px tall.
MIN_OCR_WIDTH: int = 1200

# Lower OCR confidence threshold for auto-detect pass to catch more text.
# Trade-off: more false positives, but we filter them in translation stage.
AGGRESSIVE_OCR_THRESHOLD: float = 0.15


def _preprocess_image(pil_image: Image.Image) -> np.ndarray:
    """
    Prepare image for OCR:
      1. Convert to RGB
      2. Upscale small images so text becomes large enough for OCR
      3. Apply CLAHE (adaptive histogram equalization) to improve
         contrast on faded/low-contrast text like signs
      4. Mild denoising
    """
    rgb = pil_image.convert("RGB")
    arr = np.array(rgb)

    # ── Upscale small images (critical for OCR quality) ────────────────────
    h, w = arr.shape[:2]
    if w < MIN_OCR_WIDTH:
        scale = MIN_OCR_WIDTH / w
        new_w = int(w * scale)
        new_h = int(h * scale)
        logger.info(
            "Upscaling image from %dx%d to %dx%d (factor %.2fx) for OCR",
            w, h, new_w, new_h, scale,
        )
        arr = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # ── Contrast enhancement via CLAHE on the luminance channel ────────────
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    arr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    # ── Mild denoising (preserve text edges) ──────────────────────────────
    denoised = cv2.fastNlMeansDenoisingColored(
        arr, None,
        h=7,
        hColor=7,
        templateWindowSize=7,
        searchWindowSize=21,
    )
    return denoised


def _deduplicate_regions(
    regions: list[DetectedRegion],
    iou_threshold: float = 0.5,
) -> list[DetectedRegion]:
    """
    Remove duplicate/overlapping detections.
    When two regions overlap significantly, keep the one with higher confidence.
    """
    if len(regions) <= 1:
        return regions

    def bbox_iou(a: DetectedRegion, b: DetectedRegion) -> float:
        x1 = max(a.x_min, b.x_min)
        y1 = max(a.y_min, b.y_min)
        x2 = min(a.x_max, b.x_max)
        y2 = min(a.y_max, b.y_max)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        inter = (x2 - x1) * (y2 - y1)
        area_a = a.width * a.height
        area_b = b.width * b.height
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    sorted_regions = sorted(regions, key=lambda r: -r.confidence)
    kept: list[DetectedRegion] = []
    for r in sorted_regions:
        if all(bbox_iou(r, k) < iou_threshold for k in kept):
            kept.append(r)

    removed = len(regions) - len(kept)
    if removed > 0:
        logger.info("Deduplicated %d overlapping regions", removed)

    return _reading_order_sort(kept)


def _build_text_report(regions, translated_texts, src_nllb, tgt_nllb, backend_used) -> str:
    src_display = NLLB_TO_DISPLAY.get(src_nllb, src_nllb)
    tgt_display = NLLB_TO_DISPLAY.get(tgt_nllb, tgt_nllb)

    lines = [
        f"Source Language : {src_display} ({src_nllb})",
        f"Target Language : {tgt_display} ({tgt_nllb})",
        f"Regions Detected: {len(regions)}",
        "─" * 64,
    ]
    for i, (region, translated, backend) in enumerate(
        zip(regions, translated_texts, backend_used), start=1
    ):
        lines.append(f"[Region {i}]  Backend: {backend}")
        lines.append(f"  Original   : {region.text}")
        lines.append(f"  Translated : {translated}")
        lines.append(f"  Confidence : {region.confidence:.2%}")
        lines.append("")
    return "\n".join(lines)


def _build_plain_text_output(regions, translated_texts) -> str:
    return "\n".join(
        t.strip() for t in translated_texts if t and t.strip()
    )


def run_translation_pipeline(
    pil_image:           Image.Image,
    target_lang_display: str,
    source_lang_display: Optional[str] = "Auto-Detect",
) -> tuple[Image.Image, str, str, str]:
    """
    Execute full pipeline with aggressive OCR settings and deduplication.
    """
    logger.info(
        "Pipeline start | source: '%s' | target: '%s'",
        source_lang_display, target_lang_display,
    )

    tgt_nllb = SUPPORTED_LANGUAGES.get(target_lang_display)
    if tgt_nllb is None:
        raise ValueError(f"Unknown target language: '{target_lang_display}'")

    auto_detect = source_lang_display in (None, "Auto-Detect", "")
    src_nllb = "auto" if auto_detect else SUPPORTED_LANGUAGES.get(source_lang_display, "auto")

    # ── Step 1: Preprocess (upscale + CLAHE + denoise) ─────────────────────
    np_image = _preprocess_image(pil_image)

    # ── Step 2: OCR with aggressive threshold ──────────────────────────────
    logger.info("Step 2: OCR (%s) with threshold=%.2f",
                src_nllb, AGGRESSIVE_OCR_THRESHOLD)
    regions, detected_nllb = extract_text_regions(
        np_image, src_nllb,
        confidence_threshold=AGGRESSIVE_OCR_THRESHOLD,
    )

    if not regions:
        return (
            pil_image,
            "No text was detected in the image. "
            "Try a clearer or higher-resolution image.",
            "",
            source_lang_display or "Unknown",
        )

    # ── Step 2b: Deduplicate overlapping regions ───────────────────────────
    regions = _deduplicate_regions(regions, iou_threshold=0.5)
    logger.info("After deduplication: %d unique regions", len(regions))

    # ── Step 2c: Normalize OCR tokens & drop junk ─────────────────────────
    normalized: list[DetectedRegion] = []
    dropped = 0
    for r in regions:
        r.text = normalize_ocr_token(r.text)
        if is_translation_junk(r.text):
            dropped += 1
            continue
        normalized.append(r)
    regions = normalized
    if dropped:
        logger.info("Dropped %d junk/decorative regions", dropped)
    if not regions:
        return (
            pil_image,
            "All detected text was decorative / non-translatable.",
            "",
            source_lang_display or "Unknown",
        )

    # ── Step 3: Confirm source language ────────────────────────────────────
    src_nllb = detected_nllb
    detected_display = NLLB_TO_DISPLAY.get(src_nllb, src_nllb)
    logger.info("Source language: %s", detected_display)

    # ── Step 4: Batch translate ────────────────────────────────────────────
    logger.info(
        "Translating %d regions (%s → %s) in batch",
        len(regions), src_nllb, tgt_nllb,
    )
    backend = decide_backend(src_nllb, tgt_nllb)
    original_texts = [r.text for r in regions]
    translated_texts = route_translation_batch(original_texts, src_nllb, tgt_nllb)
    backend_used = [backend.name] * len(regions)

    # ── Step 5: Reconstruct image ──────────────────────────────────────────
    # IMPORTANT: reconstruct on the ORIGINAL image (not upscaled)
    # Scale bounding boxes back to original size
    original_w = pil_image.width
    upscaled_w = np_image.shape[1]
    if upscaled_w != original_w:
        scale = original_w / upscaled_w
        for r in regions:
            r.bbox = [[int(x * scale), int(y * scale)] for x, y in r.bbox]
        logger.info("Rescaled bboxes by %.3f to match original image", scale)

    translated_image = reconstruct_image(
        pil_image, regions, translated_texts, tgt_nllb,
    )

    # ── Step 6: Build outputs ──────────────────────────────────────────────
    report = _build_text_report(
        regions, translated_texts, src_nllb, tgt_nllb, backend_used
    )
    plain_text = _build_plain_text_output(regions, translated_texts)

    logger.info("Pipeline complete: %d regions translated", len(regions))
    return translated_image, report, plain_text, detected_display