"""
Master test runner.
Runs all test levels in order and reports pass/fail summary.

Usage:
    python tests/run_all_tests.py               # run everything
    python tests/run_all_tests.py --skip-slow   # skip model-download tests
    python tests/run_all_tests.py --level 3     # run only up to level 3
"""
import sys
import os
import time
import traceback
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import offline_mode  # noqa: F401

TESTS = [
    (1, "Config",              "test_01_config"),
    (2, "Language Detector",   "test_02_language_detector"),
    (3, "OCR Engine",          "test_03_ocr_engine"),
    (4, "Translation Router",  "test_04_translation_router"),
    (5, "OPUS-MT Translator",  "test_05_opus_translator"),
    (6, "NLLB-200 Translator", "test_06_nllb_translator"),
    (7, "Image Reconstructor", "test_07_image_reconstructor"),
    (8, "Pipeline Integration","test_08_pipeline_integration"),
    (9, "App Smoke Test",      "test_09_app_smoke"),
]

SLOW_LEVELS = {5, 6, 8}   # tests that download large models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-slow", action="store_true",
                        help="Skip tests that download models")
    parser.add_argument("--level", type=int, default=99,
                        help="Run tests up to and including this level")
    args = parser.parse_args()

    results = []
    total_start = time.time()

    for level, name, module_name in TESTS:
        if level > args.level:
            continue
        if args.skip_slow and level in SLOW_LEVELS:
            print(f"\n⏭  SKIPPING Level {level}: {name} (slow)")
            results.append((level, name, "SKIPPED", 0))
            continue

        print(f"\n\n{'█' * 60}")
        print(f"█  RUNNING LEVEL {level}: {name}")
        print(f"{'█' * 60}")

        start = time.time()
        try:
            # Import and run test module
            module_path = f"tests.{module_name}"
            mod = __import__(module_path, fromlist=["run"])
            # Some test modules use run_all instead of run
            run_fn = getattr(mod, "run", None) or getattr(mod, "run_all", None)
            if run_fn is None:
                raise AttributeError(f"{module_name} has no run() function")
            run_fn()
            elapsed = time.time() - start
            results.append((level, name, "PASS", elapsed))
        except Exception as exc:
            elapsed = time.time() - start
            print(f"\n❌ LEVEL {level} FAILED: {exc}")
            traceback.print_exc()
            results.append((level, name, "FAIL", elapsed))

    # ── Summary ────────────────────────────────────────────────────────────
    total_elapsed = time.time() - total_start
    print(f"\n\n{'=' * 60}")
    print("TEST SUMMARY")
    print(f"{'=' * 60}")
    print(f"{'Level':<6} {'Module':<25} {'Status':<10} {'Time':>8}")
    print("-" * 60)
    for lvl, name, status, elapsed in results:
        icon = {"PASS": "✅", "FAIL": "❌", "SKIPPED": "⏭"}.get(status, "?")
        print(f"{lvl:<6} {name:<25} {icon} {status:<8} {elapsed:>6.1f}s")
    print("-" * 60)

    passed  = sum(1 for _, _, s, _ in results if s == "PASS")
    failed  = sum(1 for _, _, s, _ in results if s == "FAIL")
    skipped = sum(1 for _, _, s, _ in results if s == "SKIPPED")
    print(f"Total: {len(results)} | Passed: {passed} | Failed: {failed} | Skipped: {skipped}")
    print(f"Total time: {total_elapsed:.1f}s")
    print(f"{'=' * 60}")

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()