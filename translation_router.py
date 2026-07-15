"""
translation_router.py
─────────────────────
Hybrid translation router with quality improvements:

  1. Deduplication cache — identical texts translated once per session
  2. Katakana loanword dictionary — restores common English words that
     were transliterated to katakana in the source
  3. Short CJK phrases routed to NLLB-200 which handles noun phrases better
  4. Sanitizes output (HTML entities, hallucination markers)
"""

from __future__ import annotations

import html
import logging
import re
from enum import Enum, auto

from config import OPUS_MT_ROUTES
from text_normalizer import is_translation_junk, normalize_ocr_token

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────
MIN_TRANSLATABLE_LENGTH: int = 2

# Short CJK phrases route to NLLB-200 for better noun handling.
# OPUS-MT tends to add "I'll..." / "It's..." to bare noun phrases.
SHORT_PHRASE_THRESHOLD: int = 15  # chars

CJK_LANGUAGES: frozenset[str] = frozenset({
    "jpn_Jpan", "zho_Hans", "zho_Hant", "kor_Hang",
})


class TranslationBackend(Enum):
    OPUS_MT = auto()
    NLLB200 = auto()


# ── Common katakana → English loanword dictionary ────────────────────────
# Restores English words that were transliterated to katakana in the source.
# Prevents OPUS-MT from mistranslating (e.g., サイズ → "Scythe").
# Extend this dictionary as you encounter more mistranslations.
KATAKANA_LOANWORDS: dict[str, str] = {
    "サイズ":       "Size",
    "サイス":       "Size",           # common OCR misread of ズ→ス
    "カメラ":       "Camera",
    "オーディオ":   "Audio",
    "スマートフォン": "Smartphone",
    "フィルター":   "Filter",
    "ディスプレイ": "Display",
    "ティスフレイ": "Display",         # OCR misread
    "バッテリー":   "Battery",
    "ハッテリー":   "Battery",         # OCR misread
    "ハッテリ":     "Battery",         # OCR misread
    "コントローラー": "Controller",
    "ワイヤレス":   "Wireless",
    "イヤホン":     "Earphone",
    "センサー":     "Sensor",
    "センサ":       "Sensor",
    "ストレージ":   "Storage",
    "ストレーシ":   "Storage",         # OCR misread
    "プロセッサ":   "Processor",
    "フロセッサ":   "Processor",       # OCR misread
    "カスタマーサポート": "Customer Support",
    "カスタマーサボート": "Customer Support",  # OCR misread
    "トライバー":   "Driver",
    "トライハー":   "Driver",           # OCR misread
    "リモコン":     "Remote Control",
    "ロボット":     "Robot",
    "ミラーレス":   "Mirrorless",
    "デジタル":     "Digital",
    "ゲーム":       "Game",
    "ホビー":       "Hobby",
}


# ── Common Japanese/CJK words that should always translate consistently ──
# Bypass OPUS-MT for these to avoid weird translations.
FIXED_TRANSLATIONS_JA_EN: dict[str, str] = {
    "税込":       "tax included",
    "税抜":       "tax excluded",
    "送料無料":   "Free shipping",
    "全国送料無料": "Free shipping nationwide",
    "平日":       "Weekdays",
    "土日":       "Sat & Sun",
    "祝日":       "Holidays",
    "カテゴリー": "Categories",
    "商品":       "Product",
    "価格":       "Price",
    "在庫":       "Stock",
    "重量":       "Weight",
    "枚数":       "Quantity",
}


# ── Translation cache (per-session) ───────────────────────────────────────
# Same text translated once → cached forever within process lifetime.
# Example: your image had カメラ appearing 3 times, オーディオ 2 times, etc.
_translation_cache: dict[tuple[str, str, str], str] = {}


def decide_backend(
    src_nllb: str,
    tgt_nllb: str,
    text_length: int = 100,
) -> TranslationBackend:
    """
    Route decision:
      - Short CJK phrases (nouns/fragments) → NLLB-200 (better noun handling)
      - Everything else with an OPUS-MT model available → OPUS-MT (faster)
      - Fallback → NLLB-200
    """
    # Route short CJK source phrases to NLLB-200 for better quality
    if (src_nllb in CJK_LANGUAGES
            and text_length <= SHORT_PHRASE_THRESHOLD
            and (src_nllb, tgt_nllb) not in OPUS_MT_ROUTES):
        return TranslationBackend.NLLB200

    if (src_nllb, tgt_nllb) in OPUS_MT_ROUTES:
        return TranslationBackend.OPUS_MT

    return TranslationBackend.NLLB200


def _is_translatable(text: str) -> bool:
    """
    Reject empty, single-char, decorative, and garbage strings.
    Uses text_normalizer's junk detector for consistency across the pipeline.
    """
    if is_translation_junk(text):
        return False

    cleaned = text.strip()
    if len(cleaned) < MIN_TRANSLATABLE_LENGTH:
        return False

    # OCR garbage marker (unchanged legacy rule)
    if "#" in cleaned:
        if cleaned.count("#") / len(cleaned) > 0.1:
            return False

    # Meaningful-char density (unchanged legacy rule)
    meaningful_chars = len(re.findall(
        r"[a-zA-Z\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff"
        r"\uac00-\ud7af\u0600-\u06ff\u0900-\u097f\u0e00-\u0e7f]",
        cleaned,
    ))
    return (meaningful_chars / len(cleaned)) >= 0.3


def _preprocess_katakana(text: str) -> str:
    """
    Replace common katakana loanwords with their English originals BEFORE
    translation. This prevents OPUS-MT from mistranslating them.

    Example:
      Input:  "サイズ W300xH200mm"
      After:  "Size W300xH200mm"
    """
    result = text
    for kana, eng in KATAKANA_LOANWORDS.items():
        if kana in result:
            result = result.replace(kana, eng)
    return result


def _check_fixed_translations(text: str, src: str, tgt: str) -> str | None:
    """
    Return a pre-defined translation for known common phrases.
    Only applies for jpn_Jpan → eng_Latn currently.

    Correctness rules (fixes prior bug where 商品名 → "Product 名"):
      - Exact-match takes precedence.
      - Substring replacement processes keys in DESCENDING length order,
        so longer phrases match before shorter overlapping ones
        (e.g., "全国送料無料" before "送料無料" before "送料" if added).
      - Substring replacement only fires when the surrounding characters
        are NOT the same script as the key. This prevents mid-word splits
        like 商品名 (kanji-kanji) where 商品 is a fixed phrase.
    """
    if src != "jpn_Jpan" or tgt != "eng_Latn":
        return None

    cleaned = text.strip()

    # Exact match (fast path)
    if cleaned in FIXED_TRANSLATIONS_JA_EN:
        return FIXED_TRANSLATIONS_JA_EN[cleaned]

    # Sort keys longest-first for greedy multi-substring matching.
    sorted_items = sorted(
        FIXED_TRANSLATIONS_JA_EN.items(),
        key=lambda kv: -len(kv[0]),
    )

    result = cleaned
    changed = False
    for jp, en in sorted_items:
        if jp not in result:
            continue
        if not _is_safe_substring_match(result, jp):
            continue
        result = result.replace(jp, f" {en} ")
        changed = True

    if not changed:
        return None

    result = re.sub(r"\s+", " ", result).strip()

    if _mostly_latin(result):
        return result
    return None


# Kanji unicode range for the "same-script" boundary check.
_KANJI_RE = re.compile(r"[\u4e00-\u9fff]")


def _is_safe_substring_match(haystack: str, needle: str) -> bool:
    """
    True if every occurrence of `needle` inside `haystack` is bounded on
    both sides by a character of a DIFFERENT script (or is at a string
    boundary). Prevents splitting kanji compounds.

    Example:
      _is_safe_substring_match("商品名", "商品") → False   (品 followed by 名, both kanji)
      _is_safe_substring_match("(商品)", "商品") → True    (bounded by parens)
      _is_safe_substring_match("送料無料キャンペーン", "送料無料") → True (followed by katakana)
    """
    # Only meaningful when needle contains kanji (mostly the risky case)
    if not _KANJI_RE.search(needle):
        return True

    n = len(needle)
    idx = 0
    while True:
        pos = haystack.find(needle, idx)
        if pos < 0:
            return True
        left_ok  = pos == 0                  or not _KANJI_RE.match(haystack[pos - 1])
        right_ok = pos + n >= len(haystack)  or not _KANJI_RE.match(haystack[pos + n])
        if not (left_ok and right_ok):
            return False
        idx = pos + n


def _mostly_latin(text: str) -> bool:
    """Check if text is >70% Latin/ASCII chars."""
    if not text:
        return True
    latin_count = len(re.findall(r"[a-zA-Z0-9\s\.,;:()\-]", text))
    return (latin_count / len(text)) >= 0.7


def _sanitize_output(text: str) -> str:
    """
    Clean up translation output:
      1. Decode HTML entities (&gt; &lt; &amp; &quot; &apos; &nbsp;)
      2. Remove residual named entity fragments (missing semicolons)
      3. Remove dialogue/chat markers (>>, <<)
      4. Remove stray angle brackets and ampersands left over from
         entity decoding (these are almost never legitimate content
         in machine translation output)
      5. Collapse whitespace
    """
    if not text:
        return text

    # Step 1: decode HTML entities
    text = html.unescape(text)

    # Step 2: remove any residual named entity fragments (defensive)
    text = re.sub(r"&(?:gt|lt|amp|quot|apos|nbsp);?", "", text)

    # Step 3: remove dialogue/chat markers (>>, <<)
    text = re.sub(r">>+", "", text)
    text = re.sub(r"<<+", "", text)

    # Step 4: remove stray < > & characters that survive entity decoding.
    # These are artifacts of translation-model hallucinations and are
    # almost never intentional in translated text.
    text = re.sub(r"[<>&]", " ", text)

    # Step 5: collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def route_translation(text: str, src_nllb: str, tgt_nllb: str) -> str:
    """Single-text translation."""
    if not text or not text.strip() or src_nllb == tgt_nllb:
        return text

    if not _is_translatable(text):
        return text

    cache_key = (text, src_nllb, tgt_nllb)
    if cache_key in _translation_cache:
        return _translation_cache[cache_key]

    fixed = _check_fixed_translations(text, src_nllb, tgt_nllb)
    if fixed is not None:
        _translation_cache[cache_key] = fixed
        return fixed

    preprocessed = _preprocess_katakana(text)
    backend = decide_backend(src_nllb, tgt_nllb, text_length=len(preprocessed))

    try:
        if backend == TranslationBackend.OPUS_MT:
            from opus_translator import translate_with_opus       # SINGLE
            raw = translate_with_opus(preprocessed, src_nllb, tgt_nllb)
        else:
            from nllb_translator import translate_with_nllb        # SINGLE
            raw = translate_with_nllb(preprocessed, src_nllb, tgt_nllb)
    except Exception as exc:
        logger.error("Translation failed: %s", exc)
        return text

    clean = _sanitize_output(raw)
    _translation_cache[cache_key] = clean
    return clean

def route_translation_batch(
    texts: list[str], src_nllb: str, tgt_nllb: str,
) -> list[str]:
    """
    Windows-safe sequential batch translation.

    Each text is translated one at a time via route_translation (single-text).
    This completely avoids the HuggingFace pipeline batch/DataLoader path
    which requires torch.shm on Windows (WinError 127: shm.dll not found).

    Slower per-call than true batching but reliable on all platforms.
    Cache + katakana preprocessing + fixed translations all still apply.
    """
    if not texts:
        return []
    if src_nllb == tgt_nllb:
        return list(texts)

    result: list[str] = list(texts)

    for i, text in enumerate(texts):
        if not _is_translatable(text):
            continue

        # Check cache
        cache_key = (text, src_nllb, tgt_nllb)
        if cache_key in _translation_cache:
            result[i] = _translation_cache[cache_key]
            continue

        # Check fixed translations dictionary
        fixed = _check_fixed_translations(text, src_nllb, tgt_nllb)
        if fixed is not None:
            result[i] = fixed
            _translation_cache[cache_key] = fixed
            continue

        # Preprocess katakana loanwords
        preprocessed = _preprocess_katakana(text)

        # If preprocessing produced mostly Latin, skip translation
        if _mostly_latin(preprocessed) and preprocessed != text:
            result[i] = preprocessed
            _translation_cache[cache_key] = preprocessed
            continue

        # Translate via single-text path (no batch, no DataLoader, no shm.dll)
        translated = route_translation(preprocessed, src_nllb, tgt_nllb)
        clean = _sanitize_output(translated)
        result[i] = clean
        _translation_cache[cache_key] = clean

    return result