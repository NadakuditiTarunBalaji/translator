"""
Level 7: Image reconstructor tests.
Tests font loading, colour sampling, and image reconstruction.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image


def test_import():
    print("\n[TEST 7.1] Import image_reconstructor...")
    from image_reconstructor import (
        reconstruct_image,
        _get_font_path,
        _sample_background_colour,
        _determine_text_colour,
    )
    from ocr_engine import DetectedRegion
    print("  ✅ Imported")
    return locals()


def test_font_paths(mods):
    print("\n[TEST 7.2] Font path resolution...")
    get_path = mods["_get_font_path"]

    latin_path = get_path("eng_Latn")
    cjk_path   = get_path("jpn_Jpan")
    arabic_path = get_path("ara_Arab")

    print(f"  Latin  → {latin_path}")
    print(f"  CJK    → {cjk_path}")
    print(f"  Arabic → {arabic_path}")

    missing = []
    if latin_path is None:  missing.append("Latin (NotoSans-Regular.ttf)")
    if cjk_path is None:    missing.append("CJK (NotoSansCJK-Regular.ttc)")
    if arabic_path is None: missing.append("Arabic (NotoSansArabic-Regular.ttf)")

    if missing:
        print(f"  ⚠️  Missing fonts: {missing}")
        print("     Run: python download_fonts.py")
    else:
        print("  ✅ All font files present and valid")


def test_text_colour(mods):
    print("\n[TEST 7.3] Text colour determination...")
    determine = mods["_determine_text_colour"]
    # White background → black text
    assert determine((255, 255, 255)) == (0, 0, 0)
    # Black background → white text
    assert determine((0, 0, 0)) == (255, 255, 255)
    print("  ✅ Text colour logic correct")


def test_background_sampling(mods):
    print("\n[TEST 7.4] Background colour sampling...")
    sample = mods["_sample_background_colour"]
    # Create a solid red image
    img = Image.new("RGB", (100, 100), (200, 50, 50))
    colour = sample(img, 10, 10, 90, 90)
    print(f"  Sampled colour: {colour}")
    assert colour[0] > 150  # red channel dominant
    print("  ✅ Background sampling works")


def test_reconstruct_simple(mods):
    print("\n[TEST 7.5] Simple image reconstruction...")
    reconstruct = mods["reconstruct_image"]
    DR = mods["DetectedRegion"]

    img = Image.new("RGB", (400, 200), "white")
    regions = [
        DR(bbox=[[10, 10], [200, 10], [200, 50], [10, 50]],
           text="Original", confidence=0.9),
    ]
    translations = ["Translated Text"]

    result = reconstruct(img, regions, translations, "eng_Latn")
    assert isinstance(result, Image.Image)
    assert result.size == img.size
    print("  ✅ Image reconstruction works")


def run():
    print("=" * 60)
    print("LEVEL 7 — IMAGE RECONSTRUCTOR TESTS")
    print("=" * 60)
    mods = test_import()
    test_font_paths(mods)
    test_text_colour(mods)
    test_background_sampling(mods)
    test_reconstruct_simple(mods)
    print("\n✅ ALL IMAGE RECONSTRUCTOR TESTS PASSED")


if __name__ == "__main__":
    run()