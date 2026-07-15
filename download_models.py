"""
download_models.py
──────────────────
Pre-download all models the application uses.
Run this ONCE while online. Afterwards the app runs fully offline.

Usage:
    python download_models.py               # download all
    python download_models.py --only opus   # download only OPUS-MT models
    python download_models.py --only nllb   # download only NLLB-200
    python download_models.py --only easyocr  # download only EasyOCR
    python download_models.py --only fasttext # download only fastText

Disk space required:
  - fastText:  ~1 MB
  - EasyOCR:   ~500 MB (all supported script models)
  - OPUS-MT:   ~12 GB (40 language pair models × ~300 MB)
  - NLLB-200:  ~2.4 GB
  TOTAL:       ~15 GB if you download everything
"""

from __future__ import annotations

import argparse
import sys
import time

from config import (
    NLLB_MODEL_ID,
    FASTTEXT_MODEL_ID,
    OPUS_MT_ROUTES,
    EASYOCR_LANG_MAP,
    EASYOCR_EXCLUSIVE_WITH_ENGLISH,
)


def download_fasttext() -> None:
    print("\n" + "=" * 60)
    print("Downloading fastText language identification model...")
    print("=" * 60)
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id=FASTTEXT_MODEL_ID, filename="model.bin")
    print(f"✅ fastText downloaded to: {path}")


def download_opus_mt(only: set[str] | None = None) -> None:
    print("\n" + "=" * 60)
    print("Downloading Helsinki-NLP OPUS-MT models...")
    print(f"Total pairs to download: {len(OPUS_MT_ROUTES)}")
    print("=" * 60)

    from transformers import MarianMTModel, MarianTokenizer

    unique_models = set(OPUS_MT_ROUTES.values())
    if only:
        unique_models = {m for m in unique_models if any(o in m for o in only)}

    for i, model_id in enumerate(sorted(unique_models), start=1):
        print(f"\n[{i}/{len(unique_models)}] Downloading {model_id}...")
        try:
            t0 = time.time()
            MarianTokenizer.from_pretrained(model_id)
            MarianMTModel.from_pretrained(model_id)
            print(f"  ✅ Downloaded in {time.time() - t0:.1f}s")
        except Exception as exc:
            print(f"  ❌ Failed: {exc}")


def download_nllb() -> None:
    print("\n" + "=" * 60)
    print(f"Downloading NLLB-200 model: {NLLB_MODEL_ID} (~2.4 GB)...")
    print("=" * 60)

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    try:
        t0 = time.time()
        AutoTokenizer.from_pretrained(NLLB_MODEL_ID)
        AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL_ID)
        print(f"✅ NLLB-200 downloaded in {time.time() - t0:.1f}s")
    except Exception as exc:
        print(f"❌ NLLB-200 download failed: {exc}")


def download_easyocr() -> None:
    print("\n" + "=" * 60)
    print("Downloading EasyOCR models for all supported languages...")
    print("=" * 60)

    import easyocr

    # Collect all unique exclusive scripts + English pairings
    unique_readers: set[tuple[str, ...]] = set()

    # Always include English
    unique_readers.add(("en",))

    for nllb, ocr_codes in EASYOCR_LANG_MAP.items():
        exclusive = [c for c in ocr_codes if c in EASYOCR_EXCLUSIVE_WITH_ENGLISH]
        if exclusive:
            unique_readers.add(tuple(sorted([exclusive[0], "en"])))
        else:
            unique_readers.add(tuple(sorted(list(ocr_codes) + ["en"])))

    for i, langs in enumerate(sorted(unique_readers), start=1):
        print(f"\n[{i}/{len(unique_readers)}] Downloading EasyOCR reader: {list(langs)}")
        try:
            t0 = time.time()
            easyocr.Reader(list(langs), gpu=False, verbose=False)
            print(f"  ✅ Downloaded in {time.time() - t0:.1f}s")
        except Exception as exc:
            print(f"  ❌ Failed: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-download all app models")
    parser.add_argument(
        "--only",
        choices=["fasttext", "easyocr", "opus", "nllb", "all"],
        default="all",
        help="Which model set to download",
    )
    args = parser.parse_args()

    total_start = time.time()

    if args.only in ("all", "fasttext"):
        download_fasttext()

    if args.only in ("all", "easyocr"):
        download_easyocr()

    if args.only in ("all", "opus"):
        download_opus_mt()

    if args.only in ("all", "nllb"):
        download_nllb()

    elapsed = time.time() - total_start
    print("\n" + "=" * 60)
    print(f"✅ ALL DOWNLOADS COMPLETE — total time: {elapsed:.1f}s")
    print("=" * 60)
    print("\nYou can now run the app fully offline:")
    print("    python app.py")


if __name__ == "__main__":
    main()