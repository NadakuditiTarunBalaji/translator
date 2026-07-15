"""
image_reconstructor.py — with font fallback chain and glyph-coverage detection.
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
MAX_FONT_SIZE_ABSOLUTE: int = 48
MAX_FONT_HEIGHT_RATIO: float = 0.7

# ---------------------------------------------------------------------------
# Font fallback chain.
# Order matters: first entry that exists AND covers the string's glyphs wins.
# Windows-safe defaults are included so rendering still works if FONT_PATHS
# is misconfigured. Add/remove as appropriate for your deployment target.
# ---------------------------------------------------------------------------
_WINDOWS_CJK_FALLBACKS = [
    r"C:\Windows\Fonts\YuGothM.ttc",
    r"C:\Windows\Fonts\meiryo.ttc",
    r"C:\Windows\Fonts\msgothic.ttc",
    r"C:\Windows\Fonts\malgun.ttf",     # Korean
    r"C:\Windows\Fonts\simsun.ttc",     # Simplified Chinese
]
_WINDOWS_ARABIC_FALLBACKS = [
    r"C:\Windows\Fonts\arial.ttf",      # has Arabic coverage on most installs
    r"C:\Windows\Fonts\tahoma.ttf",
]
_WINDOWS_LATIN_FALLBACKS = [
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
]

_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
_default_font: Optional[ImageFont.ImageFont] = None
_missing_font_warned: set[str] = set()   # dedupe log spam


def _get_default_font() -> ImageFont.ImageFont:
    global _default_font
    if _default_font is None:
        _default_font = ImageFont.load_default()
    return _default_font


def _is_valid_font_file(path: str) -> bool:
    if not path or not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as f:
            header = f.read(4)
        valid = {b"\x00\x01\x00\x00", b"ttcf", b"OTTO", b"true", b"typ1"}
        return header in valid
    except Exception:
        return False


def _script_key(target_lang: str) -> str:
    if target_lang in CJK_LANGUAGES:
        return "cjk"
    if target_lang in ARABIC_LANGUAGES:
        return "arabic"
    return "latin"


def _candidate_font_paths(target_lang: str) -> list[str]:
    """
    Ordered list of font paths to try for this target language.
    Configured paths take priority; OS fallbacks come after.
    """
    key = _script_key(target_lang)
    configured = FONT_PATHS.get(key) or FONT_PATHS.get("default")

    if key == "cjk":
        os_fallbacks = _WINDOWS_CJK_FALLBACKS
    elif key == "arabic":
        os_fallbacks = _WINDOWS_ARABIC_FALLBACKS
    else:
        os_fallbacks = _WINDOWS_LATIN_FALLBACKS

    candidates: list[str] = []
    if configured:
        candidates.append(configured)
    candidates.extend(os_fallbacks)

    # Preserve order, remove dupes.
    seen: set[str] = set()
    unique: list[str] = []
    for p in candidates:
        if p and p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def _load_font(font_path: Optional[str], size: int) -> ImageFont.FreeTypeFont:
    if font_path is None:
        return _get_default_font()

    cache_key = (font_path, size)
    cached = _font_cache.get(cache_key)
    if cached is not None:
        return cached

    try:
        font = ImageFont.truetype(font_path, size=size)
        _font_cache[cache_key] = font
        return font
    except Exception as exc:
        if font_path not in _missing_font_warned:
            _missing_font_warned.add(font_path)
            logger.warning("Failed to load font '%s': %s", font_path, exc)
        return _get_default_font()


def _font_covers_text(font: ImageFont.FreeTypeFont, text: str) -> bool:
    """
    True if the font has a glyph for every non-space char in `text`.
    Uses font.getmask(ch).getbbox() — returns None when the glyph is .notdef
    (i.e., the empty box that would be rendered).
    """
    try:
        for ch in text:
            if ch.isspace():
                continue
            mask = font.getmask(ch)
            if mask is None or mask.getbbox() is None:
                return False
        return True
    except Exception:
        return False


def _resolve_font_for_text(
    text: str,
    target_lang: str,
    size: int,
) -> tuple[ImageFont.FreeTypeFont, Optional[str]]:
    """
    Pick the first candidate font that:
      (a) loads successfully, and
      (b) covers all glyphs in `text`.
    Falls back to the first loadable font if none fully covers the text
    (better a partial render with a real font than pure boxes from default).
    Returns (font, resolved_path_or_None).
    """
    candidates = _candidate_font_paths(target_lang)
    first_loadable: Optional[ImageFont.FreeTypeFont] = None
    first_loadable_path: Optional[str] = None

    for path in candidates:
        if not _is_valid_font_file(path):
            if path not in _missing_font_warned:
                _missing_font_warned.add(path)
                logger.warning("Font path missing or invalid: %s", path)
            continue

        font = _load_font(path, size)
        if not isinstance(font, ImageFont.FreeTypeFont):
            continue

        if first_loadable is None:
            first_loadable = font
            first_loadable_path = path

        if _font_covers_text(font, text):
            return font, path

    if first_loadable is not None:
        logger.warning(
            "No font in fallback chain fully covers text %r; "
            "using first loadable font (%s). Missing glyphs will appear as boxes.",
            text[:40], first_loadable_path,
        )
        return first_loadable, first_loadable_path

    logger.error(
        "No usable TTF/OTF font found for target_lang=%s. "
        "Falling back to PIL default bitmap font (ASCII-only).",
        target_lang,
    )
    return _get_default_font(), None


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
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        if bbox[2] - bbox[0] <= box_width:
            return text
    except Exception:
        return text

    ellipsis = "…"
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
    draw:        ImageDraw.ImageDraw,
    text:        str,
    target_lang: str,
    box_width:   int,
    box_height:  int,
) -> tuple[ImageFont.FreeTypeFont, str, int, int]:
    """
    Binary-search the largest size at which `text` fits the box, using a font
    resolved from the fallback chain (with glyph-coverage awareness).
    """
    max_size = min(
        MAX_FONT_SIZE_ABSOLUTE,
        max(MIN_FONT_SIZE, int(box_height * MAX_FONT_HEIGHT_RATIO)),
    )

    low, high = MIN_FONT_SIZE, max_size
    best_font, _ = _resolve_font_for_text(text, target_lang, MIN_FONT_SIZE)
    best_w, best_h = box_width, box_height

    while low <= high:
        mid = (low + high) // 2
        font, _ = _resolve_font_for_text(text, target_lang, mid)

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

    final_text = _truncate_to_fit(draw, text, best_font, box_width)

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
            draw, translated, target_lang, box_w, box_h
        )

        tx = x_min + (box_w - tw) // 2
        ty = y_min + (box_h - th) // 2
        draw.text((tx, ty), final_text, font=font, fill=fg)

    return result