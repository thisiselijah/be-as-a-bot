# /// script
# requires-python = ">=3.10"
# dependencies = ["onnxruntime", "opencv-python", "numpy"]
# ///
"""Solve a 4-letter captcha image with models/captcha_model.onnx.

Usage: uv run predict.py path/to/captcha.png
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL_DIR = Path(__file__).parent / "models"
IMG_W, IMG_H = 160, 64


def preprocess(path: str) -> np.ndarray:
    # Same pipeline as training: gray -> adaptive threshold (inv) -> median blur -> resize -> [0,1]
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"Cannot read image: {path}")
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )
    denoised = cv2.medianBlur(binary, 3)
    resized = cv2.resize(denoised, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
    return (resized.astype(np.float32) / 255.0)[None, None, :, :]  # (1, 1, 64, 160)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    charset = json.loads((MODEL_DIR / "meta.json").read_text())["charset"]
    idx_to_char = [""] + charset  # index 0 = blank
    sess = ort.InferenceSession(str(MODEL_DIR / "captcha_model.onnx"))
    out = sess.run(None, {"input": preprocess(sys.argv[1])})[0]  # (1, 4, 27)
    answer = "".join(idx_to_char[i] for i in out[0].argmax(axis=-1))
    print(answer.lower())


if __name__ == "__main__":
    main()
