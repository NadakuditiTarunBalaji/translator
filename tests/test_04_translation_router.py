"""
Level 4: Translation router unit tests (no actual model loading).
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_import():
    print("\n[TEST 4.1] Import translation_router...")
    from translation_router import (
        decide_backend,
        TranslationBackend,
        _is_translatable,
        _sanitize_output,
        _preprocess_katakana,
    )
    print("  ✅ Imported")
    return locals()


def test_decide_backend(mods):
    print("\n[TEST 4.2] decide_backend routing...")
    decide  = mods["decide_backend"]
    Backend = mods["TranslationBackend"]

    # Known OPUS-MT pair
    result = decide("jpn_Jpan", "eng_Latn", text_length=100)
    assert result == Backend.OPUS_MT, f"Expected OPUS_MT, got {result}"

    # Same pair but very short CJK phrase → NLLB (if configured that way)
    # This depends on your current implementation — test both possibilities
    result_short = decide("jpn_Jpan", "eng_Latn", text_length=5)
    print(f"  Short CJK phrase routing: {result_short.name}")

    # No direct OPUS route → NLLB
    result = decide("tha_Thai", "hin_Deva")
    assert result == Backend.NLLB200
    print("  ✅ Backend routing correct")


def test_is_translatable(mods):
    print("\n[TEST 4.3] _is_translatable filter...")
    check = mods["_is_translatable"]
    assert check("Hello world") is True
    assert check("こんにちは") is True
    assert check("") is False
    assert check("   ") is False
    assert check("a") is False               # too short
    assert check("123456") is False          # no letters
    assert check("###") is False             # OCR garbage marker
    assert check("주#i") is False            # garbage with # ratio
    print("  ✅ Translatable filter correct")


def test_sanitize_output(mods):
    print("\n[TEST 4.4] _sanitize_output...")
    clean = mods["_sanitize_output"]
    assert clean("Hello &gt; world") == "Hello world"
    assert clean("&amp;test") == "test"
    assert clean(">>Narrator: hello") == "Narrator: hello"
    assert clean("  multiple   spaces  ") == "multiple spaces"
    print("  ✅ Output sanitization correct")


def test_preprocess_katakana(mods):
    print("\n[TEST 4.5] Katakana loanword preprocessing...")
    pre = mods["_preprocess_katakana"]
    assert "Size" in pre("サイズ")
    assert "Camera" in pre("カメラ")
    assert "Battery" in pre("バッテリー")
    print("  ✅ Katakana preprocessing correct")


def run():
    print("=" * 60)
    print("LEVEL 4 — TRANSLATION ROUTER TESTS")
    print("=" * 60)
    mods = test_import()
    test_decide_backend(mods)
    test_is_translatable(mods)
    test_sanitize_output(mods)
    test_preprocess_katakana(mods)
    print("\n✅ ALL ROUTER TESTS PASSED")


if __name__ == "__main__":
    run()