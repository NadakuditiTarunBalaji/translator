"""
offline_mode.py
───────────────
Force all HuggingFace/Gradio components to operate offline.

Must be imported BEFORE any of:
  - transformers
  - huggingface_hub
  - easyocr
  - gradio
  - fasttext (via huggingface_hub)

Import at the very top of app.py and all test scripts:
    import offline_mode  # noqa: F401 -- side-effect import

Behavior:
  - No network calls to HuggingFace Hub (uses local cache only)
  - No Gradio telemetry / analytics
  - Fails loudly if a required model is not in the local cache
    (better than silently trying to download)
"""

import os

# ── HuggingFace: use only local cached models ─────────────────────────────
os.environ["TRANSFORMERS_OFFLINE"]   = "1"
os.environ["HF_HUB_OFFLINE"]         = "1"
os.environ["HF_DATASETS_OFFLINE"]    = "1"

# ── HuggingFace: silence symlink warning on Windows ───────────────────────
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# ── HuggingFace: disable telemetry ────────────────────────────────────────
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

# ── Gradio: disable version-check and analytics network calls ─────────────
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

# ── Optional: pin cache location to a project-local folder ────────────────
# Uncomment the two lines below to make the app fully portable
# (all models stored inside C:\translator\models\ instead of user home)
#
# _PROJECT_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
# os.makedirs(_PROJECT_CACHE, exist_ok=True)
# os.environ["HF_HOME"] = _PROJECT_CACHE
# os.environ["TRANSFORMERS_CACHE"] = _PROJECT_CACHE
# os.environ["HF_HUB_CACHE"] = _PROJECT_CACHE

print("[offline_mode] Offline mode enabled — using local model cache only.")