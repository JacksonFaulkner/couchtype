#!/bin/sh
# Live couch typing. Open http://localhost:8766 in Chrome.
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
exec uv run -q --no-project --python 3.12 --with 'torch>=2.6' --with numpy --with opencv-python-headless \
  --with onnxruntime --with onnx --with onnxconverter-common --with mediapipe==0.10.21 --with websockets --with pyobjc-framework-Quartz --with 'mlx-lm==0.32.2' --with torchvision python live/app.py
