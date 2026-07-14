"""
config.py
─────────
Central configuration for the hybrid multilingual image translation pipeline.

OCR: EasyOCR (replaces PaddleOCR due to paddlepaddle==3.3.1 OneDNN
     incompatibility with paddleocr==2.7.3 pre-trained model weights)
Language Detection: fastText
Translation: Helsinki OPUS-MT (common) + NLLB-200 (rare)
"""

from __future__ import annotations

# ── Display name → NLLB-200 language code ─────────────────────────────────
SUPPORTED_LANGUAGES: dict[str, str] = {
    "English":             "eng_Latn",
    "Japanese":            "jpn_Jpan",
    "Chinese":             "zho_Hans",
    "Korean":              "kor_Hang",
    "Arabic":              "ara_Arab",
    "French":              "fra_Latn",
    "German":              "deu_Latn",
    "Spanish":             "spa_Latn",
    "Russian":             "rus_Cyrl",
    "Italian":             "ita_Latn",
    "Portuguese":          "por_Latn",
    "Hindi":               "hin_Deva",
    "Turkish":             "tur_Latn",
    "Vietnamese":          "vie_Latn",
    "Thai":                "tha_Thai",
    "Indonesian":          "ind_Latn",
    "Dutch":               "nld_Latn",
    "Polish":              "pol_Latn",
    "Swedish":             "swe_Latn",
    "Traditional Chinese": "zho_Hant",
}

# ── NLLB code → display name ───────────────────────────────────────────────
NLLB_TO_DISPLAY: dict[str, str] = {
    nllb: display for display, nllb in SUPPORTED_LANGUAGES.items()
}

# ── NLLB code → EasyOCR language code(s) ──────────────────────────────────
# EasyOCR language codes:
# https://www.jaided.ai/easyocr/
EASYOCR_LANG_MAP: dict[str, list[str]] = {
    "eng_Latn": ["en"],
    "jpn_Jpan": ["ja"],
    "zho_Hans": ["ch_sim"],
    "zho_Hant": ["ch_tra"],
    "kor_Hang": ["ko"],
    "ara_Arab": ["ar"],
    "fra_Latn": ["fr"],
    "deu_Latn": ["de"],
    "spa_Latn": ["es"],
    "rus_Cyrl": ["ru"],
    "ita_Latn": ["it"],
    "por_Latn": ["pt"],
    "hin_Deva": ["hi"],
    "tur_Latn": ["tr"],
    "vie_Latn": ["vi"],
    "tha_Thai": ["th"],
    "ind_Latn": ["id"],
    "nld_Latn": ["nl"],
    "pol_Latn": ["pl"],
    "swe_Latn": ["sv"],
}

# ── NLLB code → PaddleOCR language code (kept for reference, not used) ─────
PADDLEOCR_LANG_MAP: dict[str, str] = {
    "eng_Latn": "en",
    "jpn_Jpan": "japan",
    "zho_Hans": "ch",
    "zho_Hant": "chinese_cht",
    "kor_Hang": "korean",
    "ara_Arab": "arabic",
    "fra_Latn": "fr",
    "deu_Latn": "german",
    "spa_Latn": "es",
    "rus_Cyrl": "ru",
    "ita_Latn": "it",
    "por_Latn": "pt",
    "hin_Deva": "hi",
    "tur_Latn": "tr",
    "vie_Latn": "vi",
    "tha_Thai": "th",
    "ind_Latn": "id",
    "nld_Latn": "nl",
    "pol_Latn": "pl",
    "swe_Latn": "sv",
}

# ── fastText label → NLLB code ─────────────────────────────────────────────
FASTTEXT_TO_NLLB: dict[str, str] = {
    "eng_Latn": "eng_Latn",
    "jpn_Jpan": "jpn_Jpan",
    "zho_Hans": "zho_Hans",
    "zho_Hant": "zho_Hant",
    "kor_Hang": "kor_Hang",
    "ara_Arab": "ara_Arab",
    "fra_Latn": "fra_Latn",
    "deu_Latn": "deu_Latn",
    "spa_Latn": "spa_Latn",
    "rus_Cyrl": "rus_Cyrl",
    "ita_Latn": "ita_Latn",
    "por_Latn": "por_Latn",
    "hin_Deva": "hin_Deva",
    "tur_Latn": "tur_Latn",
    "vie_Latn": "vie_Latn",
    "tha_Thai": "tha_Thai",
    "ind_Latn": "ind_Latn",
    "nld_Latn": "nld_Latn",
    "pol_Latn": "pol_Latn",
    "swe_Latn": "swe_Latn",
}

# ── OPUS-MT routing table ──────────────────────────────────────────────────
OPUS_MT_ROUTES: dict[tuple[str, str], str] = {
    # To English
    ("jpn_Jpan", "eng_Latn"): "Helsinki-NLP/opus-mt-ja-en",
    ("zho_Hans", "eng_Latn"): "Helsinki-NLP/opus-mt-zh-en",
    ("zho_Hant", "eng_Latn"): "Helsinki-NLP/opus-mt-zh-en",
    ("kor_Hang", "eng_Latn"): "Helsinki-NLP/opus-mt-ko-en",
    ("ara_Arab", "eng_Latn"): "Helsinki-NLP/opus-mt-ar-en",
    ("fra_Latn", "eng_Latn"): "Helsinki-NLP/opus-mt-fr-en",
    ("deu_Latn", "eng_Latn"): "Helsinki-NLP/opus-mt-de-en",
    ("spa_Latn", "eng_Latn"): "Helsinki-NLP/opus-mt-es-en",
    ("rus_Cyrl", "eng_Latn"): "Helsinki-NLP/opus-mt-ru-en",
    ("ita_Latn", "eng_Latn"): "Helsinki-NLP/opus-mt-it-en",
    ("por_Latn", "eng_Latn"): "Helsinki-NLP/opus-mt-ROMANCE-en",
    ("nld_Latn", "eng_Latn"): "Helsinki-NLP/opus-mt-nl-en",
    ("pol_Latn", "eng_Latn"): "Helsinki-NLP/opus-mt-pl-en",
    ("swe_Latn", "eng_Latn"): "Helsinki-NLP/opus-mt-sv-en",
    ("tur_Latn", "eng_Latn"): "Helsinki-NLP/opus-mt-tr-en",
    ("vie_Latn", "eng_Latn"): "Helsinki-NLP/opus-mt-vi-en",
    # From English
    ("eng_Latn", "jpn_Jpan"): "Helsinki-NLP/opus-mt-en-ja",
    ("eng_Latn", "zho_Hans"): "Helsinki-NLP/opus-mt-en-zh",
    ("eng_Latn", "zho_Hant"): "Helsinki-NLP/opus-mt-en-zh",
    ("eng_Latn", "kor_Hang"): "Helsinki-NLP/opus-mt-en-ko",
    ("eng_Latn", "ara_Arab"): "Helsinki-NLP/opus-mt-en-ar",
    ("eng_Latn", "fra_Latn"): "Helsinki-NLP/opus-mt-en-fr",
    ("eng_Latn", "deu_Latn"): "Helsinki-NLP/opus-mt-en-de",
    ("eng_Latn", "spa_Latn"): "Helsinki-NLP/opus-mt-en-es",
    ("eng_Latn", "rus_Cyrl"): "Helsinki-NLP/opus-mt-en-ru",
    ("eng_Latn", "ita_Latn"): "Helsinki-NLP/opus-mt-en-it",
    ("eng_Latn", "por_Latn"): "Helsinki-NLP/opus-mt-en-ROMANCE",
    ("eng_Latn", "nld_Latn"): "Helsinki-NLP/opus-mt-en-nl",
    ("eng_Latn", "pol_Latn"): "Helsinki-NLP/opus-mt-en-pl",
    ("eng_Latn", "swe_Latn"): "Helsinki-NLP/opus-mt-en-sv",
    ("eng_Latn", "tur_Latn"): "Helsinki-NLP/opus-mt-en-tr",
    ("eng_Latn", "vie_Latn"): "Helsinki-NLP/opus-mt-en-vi",
    # Cross-language
    ("fra_Latn", "deu_Latn"): "Helsinki-NLP/opus-mt-fr-de",
    ("deu_Latn", "fra_Latn"): "Helsinki-NLP/opus-mt-de-fr",
    ("fra_Latn", "spa_Latn"): "Helsinki-NLP/opus-mt-fr-es",
    ("spa_Latn", "fra_Latn"): "Helsinki-NLP/opus-mt-es-fr",
    ("spa_Latn", "por_Latn"): "Helsinki-NLP/opus-mt-es-ROMANCE",
    ("por_Latn", "spa_Latn"): "Helsinki-NLP/opus-mt-ROMANCE-es",
    ("rus_Cyrl", "deu_Latn"): "Helsinki-NLP/opus-mt-ru-de",
    ("deu_Latn", "rus_Cyrl"): "Helsinki-NLP/opus-mt-de-ru",
}

# ── Model identifiers ──────────────────────────────────────────────────────
NLLB_MODEL_ID:     str = "facebook/nllb-200-distilled-600M"
FASTTEXT_MODEL_ID: str = "facebook/fasttext-language-identification"

# ── OCR confidence threshold ───────────────────────────────────────────────
OCR_CONFIDENCE_THRESHOLD: float = 0.3

# ── Font paths ─────────────────────────────────────────────────────────────
FONT_PATHS: dict[str, str] = {
    "default":    "fonts/NotoSans-Regular.ttf",
    "cjk":        "fonts/NotoSansCJK-Regular.ttc",
    "arabic":     "fonts/NotoSansArabic-Regular.ttf",
    "latin":      "fonts/NotoSans-Regular.ttf",
    "devanagari": "fonts/NotoSansDevanagari-Regular.ttf",
    "thai":       "fonts/NotoSansThai-Regular.ttf",
}

CJK_LANGUAGES:        frozenset[str] = frozenset({"jpn_Jpan", "zho_Hans", "zho_Hant", "kor_Hang"})
ARABIC_LANGUAGES:     frozenset[str] = frozenset({"ara_Arab"})
DEVANAGARI_LANGUAGES: frozenset[str] = frozenset({"hin_Deva"})
THAI_LANGUAGES:       frozenset[str] = frozenset({"tha_Thai"})

# ── EasyOCR: languages that can ONLY be paired with English ───────────────
# EasyOCR restricts certain script models to English-only companions.
# Attempting to combine ch_sim/ch_tra/ja/ko/ar with each other causes:
# "X is only compatible with English"
EASYOCR_EXCLUSIVE_WITH_ENGLISH: frozenset[str] = frozenset({
    "ch_sim",
    "ch_tra",
    "ja",
    "ko",
    "ar",
    "hi",
    "th",
})

# ── EasyOCR auto-detect language: used when source is unknown ─────────────
# We use English-only for the initial OCR pass during auto-detection.
# After fastText identifies the language, we re-run with the correct model.
EASYOCR_AUTO_DETECT_LANG: list[str] = ["en"]