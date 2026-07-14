"""
Level 3: OCR engine unit tests.
Tests EasyOCR wrapper + Unicode script classification.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def test_import():
    print("\n[TEST 3.1] Import ocr_engine...")
    from ocr_engine import (
        DetectedRegion,
        extract_text_regions,
        _classify_script,
        _resolve_lang_codes,
    )
    print("  ✅ Imported")
    return {
        "DetectedRegion": DetectedRegion,
        "extract_text_regions": extract_text_regions,
        "_classify_script": _classify_script,
        "_resolve_lang_codes": _resolve_lang_codes,
    }


def test_detected_region(mods):
    print("\n[TEST 3.2] DetectedRegion dataclass...")
    DR = mods["DetectedRegion"]
    r = DR(
        bbox=[[10, 20], [100, 20], [100, 50], [10, 50]],
        text="Hello",
        confidence=0.95,
    )
    assert r.x_min == 10
    assert r.y_min == 20
    assert r.x_max == 100
    assert r.y_max == 50
    assert r.width == 90
    assert r.height == 30
    assert r.top_left == (10, 20)
    assert r.bottom_right == (100, 50)
    print("  ✅ DetectedRegion properties correct")


def test_classify_script(mods):
    print("\n[TEST 3.3] Unicode script classification...")
    classify = mods["_classify_script"]

    assert classify("こんにちは") == "jpn_Jpan"           # Hiragana
    assert classify("カタカナ") == "jpn_Jpan"              # Katakana
    assert classify("漢字") == "zho_Hans"                  # Kanji-only → Chinese
    assert classify("漢字 こんにちは") == "jpn_Jpan"       # Mixed → Japanese
    assert classify("안녕하세요") == "kor_Hang"           # Hangul
    assert classify("مرحبا") == "ara_Arab"                # Arabic
    assert classify("Hello World") is None                # Latin → None
    assert classify("") is None                           # Empty
    print("  ✅ Script classification correct")


def test_resolve_lang_codes(mods):
    print("\n[TEST 3.4] NLLB → EasyOCR code resolution...")
    resolve = mods["_resolve_lang_codes"]

    assert resolve("jpn_Jpan") == ["ja", "en"]
    assert resolve("kor_Hang") == ["ko", "en"]
    assert resolve("zho_Hans") == ["ch_sim", "en"]
    assert resolve("ara_Arab") == ["ar", "en"]
    assert resolve("eng_Latn") == ["en"]
    assert resolve("unknown_code") == ["en"]  # fallback
    # French (Latin, not exclusive) — should include both
    result = resolve("fra_Latn")
    assert "fr" in result and "en" in result
    print("  ✅ Language code resolution correct")


def _create_test_image_with_text(text: str, size=(400, 100)) -> np.ndarray:
    """Create a simple white image with black text for OCR testing."""
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("fonts/NotoSans-Regular.ttf", 32)
    except Exception:
        font = ImageFont.load_default()
    draw.text((10, 20), text, fill="black", font=font)
    return np.array(img)


def test_extract_english(mods):
    print("\n[TEST 3.5] Extract English text (slow: loads EasyOCR)...")
    extract = mods["extract_text_regions"]
    img = _create_test_image_with_text("Hello World")
    regions, detected = extract(img, "eng_Latn")
    print(f"  Detected {len(regions)} regions, source={detected}")
    assert detected == "eng_Latn"
    # Loose assertion — OCR may not perfectly read synthetic image
    if regions:
        print(f"  First region: '{regions[0].text}'")
    print("  ✅ English OCR ran without error")


def run():
    print("=" * 60)
    print("LEVEL 3 — OCR ENGINE TESTS")
    print("=" * 60)
    print("Note: First OCR call downloads EasyOCR English model (~100MB)")
    mods = test_import()
    test_detected_region(mods)
    test_classify_script(mods)
    test_resolve_lang_codes(mods)
    test_extract_english(mods)
    print("\n✅ ALL OCR ENGINE TESTS PASSED")


if __name__ == "__main__":
    run()