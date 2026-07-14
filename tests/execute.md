# Phase 1: Fast tests (no model downloads) — takes ~10 sec
python tests/run_all_tests.py --skip-slow --level 4

# Phase 2: Add OCR (downloads EasyOCR English model ~100MB)
python tests/run_all_tests.py --skip-slow --level 7

# Phase 3: Add OPUS-MT translation (downloads ~300MB per pair)
python tests/run_all_tests.py --level 5

# Phase 4: Full test suite (adds NLLB-200 ~2.4GB, pipeline test)
python tests/run_all_tests.py

# Or skip NLLB but run everything else:
python tests/run_all_tests.py --skip-slow
# then manually run levels 5, 7, 8, 9:
python tests/test_05_opus_translator.py
python tests/test_07_image_reconstructor.py
python tests/test_08_pipeline_integration.py
python tests/test_09_app_smoke.py