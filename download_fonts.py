"""
download_fonts.py

Downloads the required Noto fonts for the translator.

Run:
    python download_fonts.py
"""

import os
import urllib.request
from urllib.error import HTTPError, URLError

# ---------------------------------------------------------------------
# Create fonts directory
# ---------------------------------------------------------------------

FONT_DIR = "fonts"
os.makedirs(FONT_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# Fonts to download
# ---------------------------------------------------------------------

FONTS = {
    os.path.join(FONT_DIR, "NotoSans-Regular.ttf"):
        "https://raw.githubusercontent.com/googlefonts/noto-fonts/main/hinted/ttf/NotoSans/NotoSans-Regular.ttf",

    os.path.join(FONT_DIR, "NotoSansCJK-Regular.ttc"):
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTC/NotoSansCJK-Regular.ttc",

    os.path.join(FONT_DIR, "NotoSansArabic-Regular.ttf"):
        "https://raw.githubusercontent.com/googlefonts/noto-fonts/main/hinted/ttf/NotoSansArabic/NotoSansArabic-Regular.ttf",
}

# ---------------------------------------------------------------------
# Download fonts
# ---------------------------------------------------------------------

for destination, url in FONTS.items():

    if os.path.isfile(destination) and os.path.getsize(destination) > 10_000:
        print(f"✅ Already exists: {destination}")
        continue

    print(f"Downloading {os.path.basename(destination)}...")

    try:
        urllib.request.urlretrieve(url, destination)

        size = os.path.getsize(destination)

        print(
            f"✅ Downloaded: {os.path.basename(destination)} "
            f"({size:,} bytes)"
        )

    except HTTPError as e:
        print(f"❌ HTTP Error {e.code}: {os.path.basename(destination)}")

    except URLError as e:
        print(f"❌ Network Error: {e.reason}")

    except Exception as e:
        print(f"❌ Failed: {e}")

# ---------------------------------------------------------------------
# Verify downloads
# ---------------------------------------------------------------------

print("\nVerification:")

for path in FONTS:

    if os.path.isfile(path):
        print(f"✔ {os.path.basename(path)}")

    else:
        print(f"✘ Missing: {os.path.basename(path)}")

print("\nDone.")
print("You can now run:")
print("python app.py")