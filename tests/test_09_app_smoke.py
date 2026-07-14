"""
Level 9: Gradio UI smoke test.
Builds the UI without launching to verify no schema errors.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_ui_build():
    print("\n[TEST 9.1] Build Gradio UI (no launch)...")
    from app import build_ui
    demo = build_ui()
    print(f"  UI built: {type(demo).__name__}")
    assert demo is not None
    print("  ✅ UI builds without errors")


def test_translate_image_signature():
    print("\n[TEST 9.2] translate_image callable...")
    from app import translate_image
    result = translate_image(None, "Auto-Detect", "English")
    # Should return tuple with warning message, not crash
    assert isinstance(result, tuple)
    assert len(result) == 5
    print(f"  Warning path returns: {result[2][:50]}...")
    print("  ✅ Callback signature correct")


def run():
    print("=" * 60)
    print("LEVEL 9 — APP SMOKE TESTS")
    print("=" * 60)
    test_ui_build()
    test_translate_image_signature()
    print("\n✅ ALL APP SMOKE TESTS PASSED")


if __name__ == "__main__":
    run()