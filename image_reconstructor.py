"""
image_reconstructor.py — updated with better text fitting.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import ARABIC_LANGUAGES, CJK_LANGUAGES, FONT_PATHS
from ocr_engine import DetectedRegion

logger = logging.getLogger(__name__)

MIN_FONT_SIZE: int = 8
MAX_FONT_SIZE_ABSOLUTE: int = 48   # reduced from 72
# Font size cannot exceed this fraction of the bounding box height
MAX_FONT_HEIGHT_RATIO:  float = 0.7

_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
_default_font: Optional[ImageFont.ImageFont] = None


def _get_default_font() -> ImageFont.ImageFont:
    global _default_font
    if _default_font is None:
        _default_font = ImageFont.load_default()
    return _default_font


def _get_font_path(target_lang: str) -> Optional[str]:
    if target_lang in CJK_LANGUAGES:
        key = "cjk"
    elif target_lang in ARABIC_LANGUAGES:
        key = "arabic"
    else:
        key = "latin"

    path = FONT_PATHS.get(key, FONT_PATHS["default"])

    if not os.path.isfile(path):
        return None

    try:
        with open(path, "rb") as f:
            header = f.read(4)
        valid = {b"\x00\x01\x00\x00", b"ttcf", b"OTTO", b"true", b"typ1"}
        if header not in valid:
            return None
    except Exception:
        return None

    return path


def _load_font(font_path: Optional[str], size: int) -> ImageFont.FreeTypeFont:
    if font_path is None:
        return _get_default_font()

    cache_key = (font_path, size)
    if cache_key in _font_cache:
        return _font_cache[cache_key]

    try:
        font = ImageFont.truetype(font_path, size=size)
        _font_cache[cache_key] = font
        return font
    except Exception:
        _font_cache[cache_key] = _get_default_font()
        return _get_default_font()


def _sample_background_colour(
    image: Image.Image,
    x_min: int, y_min: int, x_max: int, y_max: int,
) -> tuple[int, int, int]:
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(image.width,  x_max)
    y_max = min(image.height, y_max)

    region = image.crop((x_min, y_min, x_max, y_max)).convert("RGB")
    pixels = np.array(region)

    if pixels.size == 0:
        return (255, 255, 255)

    border = np.concatenate([
        pixels[0, :, :], pixels[-1, :, :],
        pixels[:, 0, :], pixels[:, -1, :],
    ], axis=0)
    return tuple(np.median(border, axis=0).astype(int).tolist())


def _determine_text_colour(bg: tuple[int, int, int]) -> tuple[int, int, int]:
    r, g, b = bg
    def lin(c):
        n = c / 255.0
        return n / 12.92 if n <= 0.04045 else ((n + 0.055) / 1.055) ** 2.4
    lum = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
    return (0, 0, 0) if lum > 0.179 else (255, 255, 255)


def _truncate_to_fit(
    draw:      ImageDraw.ImageDraw,
    text:      str,
    font:      ImageFont.FreeTypeFont,
    box_width: int,
) -> str:
    """Truncate text with ellipsis if it exceeds box width at given font."""
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        if bbox[2] - bbox[0] <= box_width:
            return text
    except Exception:
        return text

    ellipsis = "…"
    # Binary search for longest prefix that fits with ellipsis
    lo, hi = 0, len(text)
    best = text[:1] + ellipsis
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip() + ellipsis
        try:
            bb = draw.textbbox((0, 0), candidate, font=font)
            if bb[2] - bb[0] <= box_width:
                best = candidate
                lo = mid + 1
            else:
                hi = mid - 1
        except Exception:
            break
    return best


def _fit_font_to_box(
    draw:       ImageDraw.ImageDraw,
    text:       str,
    font_path:  Optional[str],
    box_width:  int,
    box_height: int,
) -> tuple[ImageFont.FreeTypeFont, str, int, int]:
    """
    Find best font size that fits text in box.
    Caps font size relative to box height to prevent giant text.
    Returns (font, possibly_truncated_text, text_width, text_height).
    """
    # Cap max size based on box height
    max_size = min(
        MAX_FONT_SIZE_ABSOLUTE,
        max(MIN_FONT_SIZE, int(box_height * MAX_FONT_HEIGHT_RATIO)),
    )

    low, high = MIN_FONT_SIZE, max_size
    best_font = _load_font(font_path, MIN_FONT_SIZE)
    best_w, best_h = box_width, box_height

    while low <= high:
        mid = (low + high) // 2
        font = _load_font(font_path, mid)

        try:
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
        except Exception:
            break

        if tw <= box_width and th <= box_height:
            best_font = font
            best_w, best_h = tw, th
            low = mid + 1
        else:
            high = mid - 1

    # If even MIN size doesn't fit width-wise, truncate the text
    final_text = _truncate_to_fit(draw, text, best_font, box_width)

    # Recompute size after truncation
    try:
        bbox = draw.textbbox((0, 0), final_text, font=best_font)
        best_w = bbox[2] - bbox[0]
        best_h = bbox[3] - bbox[1]
    except Exception:
        pass

    return best_font, final_text, best_w, best_h


def reconstruct_image(
    original_image:   Image.Image,
    regions:          list[DetectedRegion],
    translated_texts: list[str],
    target_lang:      str,
) -> Image.Image:
    if len(regions) != len(translated_texts):
        raise ValueError(
            f"Mismatch: {len(regions)} regions vs {len(translated_texts)} texts."
        )

    result = original_image.convert("RGB").copy()
    draw = ImageDraw.Draw(result)
    font_path = _get_font_path(target_lang)

    for region, translated in zip(regions, translated_texts):
        if not translated or not translated.strip():
            continue

        x_min, y_min = region.x_min, region.y_min
        x_max, y_max = region.x_max, region.y_max
        box_w = max(x_max - x_min, 1)
        box_h = max(y_max - y_min, 1)

        bg = _sample_background_colour(result, x_min, y_min, x_max, y_max)
        draw.rectangle([(x_min, y_min), (x_max, y_max)], fill=bg)
        fg = _determine_text_colour(bg)

        font, final_text, tw, th = _fit_font_to_box(
            draw, translated, font_path, box_w, box_h
        )

        tx = x_min + (box_w - tw) // 2
        ty = y_min + (box_h - th) // 2
        draw.text((tx, ty), final_text, font=font, fill=fg)

    return result