"""
Level 1: Config module tests (PaddleOCR version).
Verifies all required data structures exist and are well-formed.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_config_imports():
    print("\n[TEST 1.1] Importing config...")
    import config
    print("  ✅ config imported")
    return config


def test_supported_languages(config):
    print("\n[TEST 1.2] SUPPORTED_LANGUAGES structure...")
    assert isinstance(config.SUPPORTED_LANGUAGES, dict), "Not a dict"
    assert len(config.SUPPORTED_LANGUAGES) > 0, "Empty dict"
    assert "English" in config.SUPPORTED_LANGUAGES
    assert config.SUPPORTED_LANGUAGES["English"] == "eng_Latn"
    assert "Japanese" in config.SUPPORTED_LANGUAGES
    print(f"  ✅ {len(config.SUPPORTED_LANGUAGES)} languages defined")


def test_nllb_to_display(config):
    print("\n[TEST 1.3] NLLB_TO_DISPLAY reverse mapping...")
    assert isinstance(config.NLLB_TO_DISPLAY, dict)
    assert config.NLLB_TO_DISPLAY["eng_Latn"] == "English"
    assert config.NLLB_TO_DISPLAY["jpn_Jpan"] == "Japanese"
    print("  ✅ Reverse mapping consistent")


def test_paddleocr_maps(config):
    print("\n[TEST 1.4] PaddleOCR maps...")
    assert "PADDLEOCR_LANG_MAP" in dir(config), \
        "PADDLEOCR_LANG_MAP not defined in config"

    assert config.PADDLEOCR_LANG_MAP["eng_Latn"] == "en"
    assert config.PADDLEOCR_LANG_MAP["jpn_Jpan"] == "japan"
    assert config.PADDLEOCR_LANG_MAP["zho_Hans"] == "ch"
    assert config.PADDLEOCR_LANG_MAP["zho_Hant"] == "chinese_cht"
    assert config.PADDLEOCR_LANG_MAP["kor_Hang"] == "korean"
    assert config.PADDLEOCR_LANG_MAP["ara_Arab"] == "arabic"
    assert config.PADDLEOCR_LANG_MAP["fra_Latn"] == "french"
    assert config.PADDLEOCR_LANG_MAP["deu_Latn"] == "german"

    missing = [
        nllb for nllb in config.SUPPORTED_LANGUAGES.values()
        if nllb not in config.PADDLEOCR_LANG_MAP
    ]
    assert not missing, f"Missing PaddleOCR mappings for: {missing}"

    print(f"  ✅ PaddleOCR maps valid ({len(config.PADDLEOCR_LANG_MAP)} languages)")


def test_opus_mt_routes(config):
    print("\n[TEST 1.5] OPUS-MT routes...")
    assert isinstance(config.OPUS_MT_ROUTES, dict)
    assert ("jpn_Jpan", "eng_Latn") in config.OPUS_MT_ROUTES
    assert ("eng_Latn", "jpn_Jpan") in config.OPUS_MT_ROUTES
    for key, model_id in config.OPUS_MT_ROUTES.items():
        assert isinstance(key, tuple) and len(key) == 2
        assert isinstance(model_id, str)
        assert model_id.startswith("Helsinki-NLP/")
    print(f"  ✅ {len(config.OPUS_MT_ROUTES)} routes defined")


def test_model_ids(config):
    print("\n[TEST 1.6] Model identifiers...")
    assert config.NLLB_MODEL_ID == "facebook/nllb-200-distilled-600M"
    assert config.FASTTEXT_MODEL_ID == "facebook/fasttext-language-identification"
    print("  ✅ Model IDs correct")


def test_constants(config):
    print("\n[TEST 1.7] Numeric constants...")
    assert 0.0 <= config.OCR_CONFIDENCE_THRESHOLD <= 1.0
    print(f"  ✅ OCR threshold: {config.OCR_CONFIDENCE_THRESHOLD}")


def test_font_paths(config):
    print("\n[TEST 1.8] Font path constants...")
    assert "default" in config.FONT_PATHS
    assert "cjk" in config.FONT_PATHS
    assert "arabic" in config.FONT_PATHS
    print("  ✅ Font path keys present")


def run():
    print("=" * 60)
    print("LEVEL 1 — CONFIG MODULE TESTS")
    print("=" * 60)
    cfg = test_config_imports()
    test_supported_languages(cfg)
    test_nllb_to_display(cfg)
    test_paddleocr_maps(cfg)
    test_opus_mt_routes(cfg)
    test_model_ids(cfg)
    test_constants(cfg)
    test_font_paths(cfg)
    print("\n✅ ALL CONFIG TESTS PASSED")


if __name__ == "__main__":
    run()