# 1. Install gradio first (pulls gradio_client==1.3.0)
pip install "gradio==4.44.0"

# 2. Force huggingface-hub back to transformers-compatible version
pip install "huggingface-hub==0.24.6" --force-reinstall

# 3. Install transformers stack
pip install "transformers==4.44.0" "tokenizers==0.19.1" "sentencepiece==0.2.0" "sacremoses==0.1.1"

# 4. Install torch
pip install "torch==2.4.1"

# 5. Install OCR
pip install "paddlepaddle==2.6.1" "paddleocr==2.7.3"

# 6. Install language detection
pip install "fasttext==0.9.2"

# 7. Install image processing
pip install "Pillow==10.4.0" "opencv-python-headless==4.10.0.84" "numpy==1.26.4"

# 8. Verify
pip show gradio gradio_client huggingface-hub transformers tokenizers