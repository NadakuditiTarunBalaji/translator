"""
Level 6: NLLB-200 translator test.
WARNING: Downloads ~2.4GB on first run.
Set SKIP_NLLB=1 environment variable to skip.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_import():
    print("\n[TEST 6.1] Import nllb_translator...")
    from nllb_translator import translate_with_nllb, translate_with_nllb_batch
    print("  ✅ Imported")
    return translate_with_nllb, translate_with_nllb_batch


def test_translation(single_fn):
    print("\n[TEST 6.2] NLLB translation ja→en...")
    print("  (First call downloads ~2.4GB model — takes several minutes)")
    result = single_fn("こんにちは", "jpn_Jpan", "eng_Latn")
    print(f"  こんにちは → '{result}'")
    assert isinstance(result, str) and len(result) > 0
    print("  ✅ NLLB translation works")


def run():
    print("=" * 60)
    print("LEVEL 6 — NLLB-200 TRANSLATOR TESTS")
    print("=" * 60)
    if os.environ.get("SKIP_NLLB") == "1":
        print("⏭  SKIPPED (SKIP_NLLB=1 set)")
        return
    single, batch = test_import()
    test_translation(single)
    print("\n✅ ALL NLLB TESTS PASSED")


if __name__ == "__main__":
    run()