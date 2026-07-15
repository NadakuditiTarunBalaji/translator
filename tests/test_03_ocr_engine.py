"""
Level 3: OCR engine unit tests (PaddleOCR version).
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
        _resolve_paddle_lang,
    )
    print("  ✅ Imported")
    return {
        "DetectedRegion": DetectedRegion,
        "extract_text_regions": extract_text_regions,
        "_classify_script": _classify_script,
        "_resolve_paddle_lang": _resolve_paddle_lang,
    }


def test_detected_region(mods):
    print("\n[TEST 3.2] DetectedRegion dataclass...")
    DR = mods["DetectedRegion"]
    r = DR(
        bbox=[[10, 20], [100, 20], [100, 50], [10, 50]],
        text="Hello",
        confidence=0.95,
    )
    assert r.x_min == 10 and r.y_min == 20
    assert r.x_max == 100 and r.y_max == 50
    assert r.width == 90 and r.height == 30
    assert r.top_left == (10, 20)
    assert r.bottom_right == (100, 50)
    print("  ✅ DetectedRegion properties correct")


def test_classify_script(mods):
    print("\n[TEST 3.3] Unicode script classification...")
    classify = mods["_classify_script"]

    assert classify("こんにちは") == "jpn_Jpan"
    assert classify("カタカナ")   == "jpn_Jpan"
    assert classify("漢字")       == "zho_Hans"
    assert classify("漢字 こんにちは") == "jpn_Jpan"
    assert classify("안녕하세요") == "kor_Hang"
    assert classify("مرحبا")     == "ara_Arab"
    assert classify("Hello World") is None
    assert classify("") is None
    print("  ✅ Script classification correct")


def test_resolve_paddle_lang(mods):
    print("\n[TEST 3.4] NLLB → PaddleOCR code resolution...")
    resolve = mods["_resolve_paddle_lang"]

    assert resolve("jpn_Jpan")    == "japan"
    assert resolve("kor_Hang")    == "korean"
    assert resolve("zho_Hans")    == "ch"
    assert resolve("zho_Hant")    == "chinese_cht"
    assert resolve("ara_Arab")    == "arabic"
    assert resolve("eng_Latn")    == "en"
    assert resolve("fra_Latn")    == "french"
    assert resolve("deu_Latn")    == "german"
    assert resolve("unknown_lang") == "en"   # fallback
    print("  ✅ PaddleOCR code resolution correct")


def _create_test_image_with_text(text: str, size=(400, 100)) -> np.ndarray:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("fonts/NotoSans-Regular.ttf", 32)
    except Exception:
        font = ImageFont.load_default()
    draw.text((10, 20), text, fill="black", font=font)
    return np.array(img)


def test_extract_english(mods):
    print("\n[TEST 3.5] Extract English text (loads PaddleOCR)...")
    extract = mods["extract_text_regions"]
    img = _create_test_image_with_text("Hello World")
    regions, detected = extract(img, "eng_Latn")
    print(f"  Detected {len(regions)} regions, source={detected}")
    assert detected == "eng_Latn"
    assert len(regions) >= 1, "Expected at least 1 region"
    print(f"  First region: '{regions[0].text}' (conf={regions[0].confidence:.2%})")
    print("  ✅ English OCR works")


def run():
    print("=" * 60)
    print("LEVEL 3 — OCR ENGINE TESTS (PaddleOCR)")
    print("=" * 60)
    print("Note: First OCR call uses cached PaddleOCR English model")
    mods = test_import()
    test_detected_region(mods)
    test_classify_script(mods)
    test_resolve_paddle_lang(mods)
    test_extract_english(mods)
    print("\n✅ ALL OCR ENGINE TESTS PASSED")


if __name__ == "__main__":
    run()