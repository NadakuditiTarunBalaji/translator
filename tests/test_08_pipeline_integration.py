"""
Level 8: Full pipeline integration test.
Runs the entire flow: image → OCR → detect → translate → reconstruct.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, ImageDraw, ImageFont


def _make_english_test_image() -> Image.Image:
    """Simple synthetic image with English text."""
    img = Image.new("RGB", (600, 200), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("fonts/NotoSans-Regular.ttf", 40)
    except Exception:
        font = ImageFont.load_default()
    draw.text((20, 50), "Hello World", fill="black", font=font)
    draw.text((20, 110), "Test image", fill="black", font=font)
    return img


def test_import():
    print("\n[TEST 8.1] Import pipeline...")
    from pipeline import run_translation_pipeline
    print("  ✅ Imported")
    return run_translation_pipeline


def test_full_pipeline_english_to_french(run):
    print("\n[TEST 8.2] Full pipeline: English → French...")
    print("  (May take 60-120 sec on first run)")
    img = _make_english_test_image()
    translated_img, report, plain_text, detected = run(
        pil_image=img,
        target_lang_display="French",
        source_lang_display="English",
    )
    print(f"  Detected source: {detected}")
    print(f"  Plain text output:\n{plain_text}")
    assert translated_img is not None
    assert isinstance(report, str)
    assert detected == "English"
    print("  ✅ Full pipeline completed")


def test_full_pipeline_autodetect(run):
    print("\n[TEST 8.3] Full pipeline: Auto-detect...")
    img = _make_english_test_image()
    translated_img, report, plain_text, detected = run(
        pil_image=img,
        target_lang_display="French",
        source_lang_display="Auto-Detect",
    )
    print(f"  Auto-detected: {detected}")
    assert translated_img is not None
    print("  ✅ Auto-detect pipeline completed")


def run_all():
    print("=" * 60)
    print("LEVEL 8 — PIPELINE INTEGRATION TESTS")
    print("=" * 60)
    run = test_import()
    test_full_pipeline_english_to_french(run)
    test_full_pipeline_autodetect(run)
    print("\n✅ ALL PIPELINE TESTS PASSED")


if __name__ == "__main__":
    run_all()