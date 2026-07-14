"""
Level 5: OPUS-MT translator test (loads a small model).
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_import():
    print("\n[TEST 5.1] Import opus_translator...")
    from opus_translator import (
        translate_with_opus,
        translate_with_opus_batch,
    )
    print("  ✅ Imported")
    return translate_with_opus, translate_with_opus_batch


def test_single_translation(single_fn):
    print("\n[TEST 5.2] Single translation ja→en...")
    print("  (First call downloads ~300MB model — takes 30-60 sec)")
    result = single_fn("こんにちは", "jpn_Jpan", "eng_Latn")
    print(f"  こんにちは → '{result}'")
    assert isinstance(result, str)
    assert len(result) > 0
    print("  ✅ Single translation works")


def test_batch_translation(batch_fn):
    print("\n[TEST 5.3] Batch translation ja→en...")
    texts = ["こんにちは", "ありがとう", "さようなら"]
    results = batch_fn(texts, "jpn_Jpan", "eng_Latn")
    assert len(results) == 3
    for src, out in zip(texts, results):
        print(f"  {src} → '{out}'")
    print("  ✅ Batch translation works")


def test_empty_batch(batch_fn):
    print("\n[TEST 5.4] Empty batch...")
    result = batch_fn([], "jpn_Jpan", "eng_Latn")
    assert result == []
    print("  ✅ Empty batch handled")


def run():
    print("=" * 60)
    print("LEVEL 5 — OPUS-MT TRANSLATOR TESTS")
    print("=" * 60)
    single, batch = test_import()
    test_single_translation(single)
    test_batch_translation(batch)
    test_empty_batch(batch)
    print("\n✅ ALL OPUS-MT TESTS PASSED")


if __name__ == "__main__":
    run()