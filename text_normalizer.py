"""
text_normalizer.py
──────────────────
OCR output normalization — Stage 1b of the two-stage extraction pipeline.

Responsibilities (this delivery):
  * Identify junk / decorative tokens that should not be translated.
  * Collapse runs of placeholder circles (○○, ○○○) into a single marker.
  * Strip surrounding whitespace consistently.

Responsibilities (future deliveries, stubs provided):
  * Character-level OCR error correction
    (メ→※, ml→mI/mD, ¥→², T→1 in TEL, ズ→ス, etc.)
  * Punctuation normalization (「 → 、/。 at line boundaries).

Design principles:
  - Pure functions. No I/O, no globals, no side effects.
  - Every rule is a single small function so it can be unit-tested and
    disabled independently.
  - Never mutate the caller's data. Always return new strings.
"""

from __future__ import annotations

import re
import unicodedata

# ── Character-class regexes (compiled once) ──────────────────────────────
_CJK_HIRAGANA  = r"\u3040-\u309f"
_CJK_KATAKANA  = r"\u30a0-\u30ff"
_CJK_UNIFIED   = r"\u4e00-\u9fff"
_HANGUL        = r"\uac00-\ud7af"
_ARABIC        = r"\u0600-\u06ff"
_DEVANAGARI    = r"\u0900-\u097f"
_THAI          = r"\u0e00-\u0e7f"
_LATIN         = r"a-zA-Z"
_DIGITS        = r"0-9"

_MEANINGFUL_CHAR = re.compile(
    f"[{_LATIN}{_DIGITS}{_CJK_HIRAGANA}{_CJK_KATAKANA}"
    f"{_CJK_UNIFIED}{_HANGUL}{_ARABIC}{_DEVANAGARI}{_THAI}]"
)

# Runs of full-width or half-width circles used as privacy placeholders
# on Japanese forms (e.g., ○○小学校 = "XX Elementary School").
_CIRCLE_RUN = re.compile(r"[○◯〇\u25cb\u25ef]{2,}")

# Standalone decorative single characters that PaddleOCR frequently
# hallucinates from icons, bullets, or line breaks in Japanese layouts.
_KNOWN_ICON_JUNK = frozenset({
    "ト", "ロ", "口", "曲", "ć", "-", "_", "|", "~",
    "*", "•", "·", "◆", "◇", "■", "□", "▲", "△", "▼", "▽",
})


def is_translation_junk(text: str) -> bool:
    """
    True if `text` should be treated as non-translatable noise.

    Rules (any one triggers True):
      1. Empty or whitespace-only.
      2. Single-character token that is a known decorative glyph.
      3. Contains no meaningful (letter/digit/CJK/etc.) character at all.
      4. After trimming, consists ONLY of circle placeholders (e.g., "○○○").
    """
    if not text or not text.strip():
        return True

    stripped = text.strip()

    # Rule 2: single-char decorative
    if len(stripped) == 1 and stripped in _KNOWN_ICON_JUNK:
        return True

    # Rule 3: no meaningful chars
    if not _MEANINGFUL_CHAR.search(stripped):
        return True

    # Rule 4: only placeholder circles
    without_circles = _CIRCLE_RUN.sub("", stripped).strip()
    if not without_circles and _CIRCLE_RUN.search(stripped):
        return True

    return False


def collapse_placeholder_circles(text: str) -> str:
    """
    Replace any run of ≥2 placeholder circles with a single '○○' marker.
    Prevents translators from emitting "O-O-O-O-O-O..." hallucinations.

    Examples:
      "○○○○○○"       → "○○"
      "○○小学校"     → "○○小学校"   (already short; unchanged form ○○)
      "○○○○○○○○○○"  → "○○"
    """
    if not text:
        return text
    return _CIRCLE_RUN.sub("○○", text)


def normalize_ocr_token(text: str) -> str:
    """
    Apply all safe, non-destructive normalizations to a single OCR token.

    Current transforms:
      1. Unicode NFKC (full-width digits → half-width, etc.) — commented
         out by default because it changes visible glyphs; enable per-doc.
      2. Collapse placeholder circle runs.
      3. Strip leading/trailing whitespace.

    Returns the normalized string. Callers should still check
    is_translation_junk() before translation.
    """
    if not text:
        return text

    # 1. Optional NFKC — DISABLED by default (may alter intended full-width
    #    glyphs like ￥, ％ that carry semantic weight in JP receipts).
    # text = unicodedata.normalize("NFKC", text)

    # 2. Collapse circle runs
    text = collapse_placeholder_circles(text)

    # 3. Strip whitespace
    text = text.strip()

    return text


# ── Unit-test-style doctests (run: python -m doctest text_normalizer.py -v)
def _doctest_examples():
    """
    >>> is_translation_junk("")
    True
    >>> is_translation_junk("   ")
    True
    >>> is_translation_junk("ト")
    True
    >>> is_translation_junk("ć")
    True
    >>> is_translation_junk("○○○○○○")
    True
    >>> is_translation_junk("○○小学校")
    False
    >>> is_translation_junk("領収書")
    False
    >>> is_translation_junk("Hello")
    False
    >>> collapse_placeholder_circles("○○○○○○")
    '○○'
    >>> collapse_placeholder_circles("○○小学校")
    '○○小学校'
    >>> collapse_placeholder_circles("regular text")
    'regular text'
    >>> normalize_ocr_token("  hello  ")
    'hello'
    >>> normalize_ocr_token("○○○○ small school")
    '○○ small school'
    """