"""
Level 2: Language detector unit tests.
Tests fastText integration with known-good text samples.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_import():
    print("\n[TEST 2.1] Import language_detector...")
    from language_detector import detect_language
    print("  ✅ Imported")
    return detect_language


def test_detect_japanese(detect):
    print("\n[TEST 2.2] Detect Japanese text...")
    result = detect("これは日本語のテキストです")
    print(f"  Result: {result}")
    assert result == "jpn_Jpan", f"Expected jpn_Jpan, got {result}"
    print("  ✅ Japanese detected")


def test_detect_english(detect):
    print("\n[TEST 2.3] Detect English text...")
    result = detect("This is an English sentence for testing.")
    print(f"  Result: {result}")
    assert result == "eng_Latn", f"Expected eng_Latn, got {result}"
    print("  ✅ English detected")


def test_detect_chinese(detect):
    print("\n[TEST 2.4] Detect Chinese text...")
    result = detect("这是一段中文文本用来测试")
    print(f"  Result: {result}")
    assert result in ("zho_Hans", "zho_Hant"), f"Expected zho_*, got {result}"
    print("  ✅ Chinese detected")


def test_detect_empty(detect):
    print("\n[TEST 2.5] Empty text fallback...")
    result = detect("")
    assert result == "eng_Latn", f"Expected eng_Latn fallback, got {result}"
    print("  ✅ Empty text handled")


def test_detect_whitespace(detect):
    print("\n[TEST 2.6] Whitespace-only fallback...")
    result = detect("   \n\n  ")
    assert result == "eng_Latn"
    print("  ✅ Whitespace handled")


def run():
    print("=" * 60)
    print("LEVEL 2 — LANGUAGE DETECTOR TESTS")
    print("=" * 60)
    print("Note: First run downloads fastText model (~900KB)")
    detect = test_import()
    test_detect_japanese(detect)
    test_detect_english(detect)
    test_detect_chinese(detect)
    test_detect_empty(detect)
    test_detect_whitespace(detect)
    print("\n✅ ALL LANGUAGE DETECTOR TESTS PASSED")


if __name__ == "__main__":
    run()