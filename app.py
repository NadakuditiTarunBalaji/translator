"""
app.py — entry point.

IMPORTANT: torch must be imported before paddle to prevent a Windows
DLL search-order conflict. paddlepaddle bundles Intel OpenMP/MKL DLLs
that shadow torch's own copies; if paddle loads first, torch fails with
WinError 127 on shm.dll. See troubleshooting notes in README.
"""
from __future__ import annotations

# ── DLL load order guard (must run before ANY project import) ────────────
import torch                     # noqa: F401  (side-effect import)
import torch.multiprocessing     # noqa: F401  (pre-loads shm.dll safely)
# ─────────────────────────────────────────────────────────────────────────

# ...your existing imports below (gradio, config, ocr_engine, etc.)

import logging
import tempfile

import gradio as gr
from PIL import Image

from config import SUPPORTED_LANGUAGES
from pipeline import run_translation_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ALL_LANGUAGES  = list(SUPPORTED_LANGUAGES.keys())
SOURCE_OPTIONS = ["Auto-Detect"] + ALL_LANGUAGES
TARGET_OPTIONS = ALL_LANGUAGES


def translate_image(
    image, source_lang, target_lang,
):
    """
    Returns:
      [0] output_image
      [1] plain_text_box       ← NEW: copy-friendly translated text only
      [2] report_box           ← detailed report
      [3] dl_image (path)
      [4] dl_text  (path)
    """
    if image is None:
        return None, "", "⚠️ Please upload an image.", None, None

    if not target_lang:
        return None, "", "⚠️ Please select a target language.", None, None

    if source_lang != "Auto-Detect" and source_lang == target_lang:
        return image, "", "⚠️ Source and target languages are identical.", None, None

    try:
        translated_image, report, plain_text, detected_lang = run_translation_pipeline(
            pil_image=image,
            target_lang_display=target_lang,
            source_lang_display=source_lang,
        )

        img_tmp = tempfile.NamedTemporaryFile(
            suffix=".png", delete=False, prefix="translated_image_"
        )
        translated_image.save(img_tmp.name, format="PNG")
        img_tmp.close()

        txt_tmp = tempfile.NamedTemporaryFile(
            suffix=".txt", delete=False, prefix="translation_",
            mode="w", encoding="utf-8"
        )
        txt_tmp.write(plain_text)   # write plain text for user download
        txt_tmp.close()

        header = f"✅ Detected source: {detected_lang}\n\n"
        return (
            translated_image,
            plain_text,               # copy-friendly box
            header + report,          # detailed report
            img_tmp.name,
            txt_tmp.name,
        )

    except Exception as exc:
        logger.exception("Pipeline error.")
        return None, "", f"❌ Error: {exc}", None, None


def build_ui() -> gr.Blocks:
    with gr.Blocks(
        title="Multilingual Image Translator",
        theme=gr.themes.Soft(),
    ) as demo:

        gr.Markdown("""
        # 🌐 Multilingual Image Translation Agent
        EasyOCR + fastText + OPUS-MT / NLLB-200
        """)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📤 Input")
                input_image = gr.Image(
                    label="Upload Image", type="pil", height=400
                )
                source_lang = gr.Dropdown(
                    choices=SOURCE_OPTIONS, value="Auto-Detect",
                    label="Source Language",
                )
                target_lang = gr.Dropdown(
                    choices=TARGET_OPTIONS, value="English",
                    label="Target Language",
                )
                translate_btn = gr.Button(
                    "🔁 Translate", variant="primary", size="lg"
                )

            with gr.Column(scale=1):
                gr.Markdown("### 📥 Output")
                output_image = gr.Image(
                    label="Translated Image", type="pil", height=400
                )

                # ── NEW: dedicated copy-friendly translated text box ──────
                plain_text_box = gr.Textbox(
                    label="📋 Translated Text (copy-friendly)",
                    lines=8,
                    max_lines=20,
                    show_copy_button=True,
                    placeholder="Translated text will appear here — one line per region.",
                )

                with gr.Accordion("📄 Detailed Report", open=False):
                    report_box = gr.Textbox(
                        label="Translation Report",
                        lines=14,
                        max_lines=40,
                        show_copy_button=True,
                    )

                gr.Markdown("#### ⬇️ Downloads")
                with gr.Row():
                    dl_image = gr.File(
                        label="📥 Translated Image (.png)",
                        file_count="single",
                    )
                    dl_text = gr.File(
                        label="📄 Translated Text (.txt)",
                        file_count="single",
                    )

        with gr.Accordion("🌍 Supported Languages", open=False):
            gr.Markdown("\n".join(
                f"- **{name}** (`{code}`)"
                for name, code in SUPPORTED_LANGUAGES.items()
            ))

        translate_btn.click(
            fn=translate_image,
            inputs=[input_image, source_lang, target_lang],
            outputs=[
                output_image,       # gr.Image
                plain_text_box,     # NEW copy-friendly output
                report_box,         # detailed report
                dl_image,           # download image
                dl_text,            # download text
            ],
            api_name=False,
        )

    return demo


if __name__ == "__main__":
    build_ui().launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        inbrowser=True,
    )