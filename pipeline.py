"""
pipeline.py
───────────
Full orchestration with plain-text output for easy copying.
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from config import NLLB_TO_DISPLAY, SUPPORTED_LANGUAGES
from language_detector import detect_language
from ocr_engine import DetectedRegion, extract_text_regions
from translation_router import route_translation, decide_backend
from image_reconstructor import reconstruct_image

logger = logging.getLogger(__name__)


def _preprocess_image(pil_image: Image.Image) -> np.ndarray:
    rgb = pil_image.convert("RGB")
    arr = np.array(rgb)
    return cv2.fastNlMeansDenoisingColored(
        arr, None, h=10, hColor=10,
        templateWindowSize=7, searchWindowSize=21,
    )


def _build_text_report(
    regions, translated_texts, src_nllb, tgt_nllb, backend_used,
) -> str:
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
    """Plain-text output — one translated line per region, no metadata."""
    lines = []
    for translated in translated_texts:
        if translated and translated.strip():
            lines.append(translated.strip())
    return "\n".join(lines)


def run_translation_pipeline(
    pil_image:           Image.Image,
    target_lang_display: str,
    source_lang_display: Optional[str] = "Auto-Detect",
) -> tuple[Image.Image, str, str, str]:
    """
    Returns
    -------
    (translated_image, text_report, plain_text_output, detected_source_lang_display)
    """
    logger.info(
        "Pipeline start | source: '%s' | target: '%s'",
        source_lang_display, target_lang_display,
    )

    tgt_nllb = SUPPORTED_LANGUAGES.get(target_lang_display)
    if tgt_nllb is None:
        raise ValueError(f"Unknown target language: '{target_lang_display}'")

    auto_detect = source_lang_display in (None, "Auto-Detect", "")
    if auto_detect:
        src_nllb = "auto"
    else:
        src_nllb = SUPPORTED_LANGUAGES.get(source_lang_display, "auto")
        auto_detect = (src_nllb == "auto")

    # Step 1: Preprocess
    np_image = _preprocess_image(pil_image)

    # Step 2: OCR pass 1
    regions = extract_text_regions(np_image, src_nllb)
    if not regions:
        return (
            pil_image,
            "No text was detected in the image.",
            "",
            source_lang_display or "Unknown",
        )

    # Step 3: Detect language
    all_text = " ".join(r.text for r in regions)
    if auto_detect:
        detected_nllb = detect_language(all_text)
        detected_display = NLLB_TO_DISPLAY.get(detected_nllb, detected_nllb)
        logger.info("Detected: %s (%s)", detected_display, detected_nllb)

        # Pass 2 if language differs
        if detected_nllb != "eng_Latn" and detected_nllb != src_nllb:
            logger.info("Re-running OCR with %s model.", detected_nllb)
            regions_pass2 = extract_text_regions(np_image, detected_nllb)
            if regions_pass2:
                regions = regions_pass2
        src_nllb = detected_nllb
    else:
        detected_display = source_lang_display

    # Step 4: Translate
    logger.info(
        "Translating %d regions (%s → %s).", len(regions), src_nllb, tgt_nllb
    )
    backend = decide_backend(src_nllb, tgt_nllb)

    translated_texts: list[str] = []
    backend_used:     list[str] = []
    for region in regions:
        translated = route_translation(region.text, src_nllb, tgt_nllb)
        translated_texts.append(translated)
        backend_used.append(backend.name)

    # Step 5: Reconstruct
    translated_image = reconstruct_image(
        pil_image, regions, translated_texts, tgt_nllb,
    )

    # Step 6: Build outputs
    report     = _build_text_report(
        regions, translated_texts, src_nllb, tgt_nllb, backend_used
    )
    plain_text = _build_plain_text_output(regions, translated_texts)

    logger.info("Pipeline complete.")
    return translated_image, report, plain_text, detected_display