"""Image -> model input, shared by training, evaluation and predict.py.

Two modes, recorded in models/meta.json as "preprocess" (missing = "binary",
which is what models trained before this option existed used):

  gray:   RGB -> gray -> resize 160x64 (PIL bicubic) -> /255
          dark text on a light background, nothing thrown away.
  binary: RGB -> gray -> adaptiveThreshold(GAUSSIAN, BINARY_INV, 11, 2)
          -> medianBlur(3) -> resize 160x64 (PIL bicubic) -> /255
          white text on black.

extension/src/preprocess.ts reproduces both; keep them in sync.
Only numpy / cv2 / PIL here (no torch), so inference scripts can import it.
"""
import cv2
import numpy as np
from PIL import Image

IMG_W, IMG_H = 160, 64
MODES = ("gray", "binary")
DEFAULT_MODE = "gray"   # for new training runs
LEGACY_MODE = "binary"  # for meta.json files without a "preprocess" key


def mode_from_meta(meta: dict) -> str:
    return meta.get("preprocess", LEGACY_MODE)


def to_gray(img_pil: Image.Image) -> np.ndarray:
    """uint8 HxW, cv2 luma (0.299 R + 0.587 G + 0.114 B)."""
    img_cv = cv2.cvtColor(np.array(img_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)


def binarize(gray: np.ndarray) -> np.ndarray:
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    return cv2.medianBlur(binary, 3)


def to_model_input(img_pil: Image.Image, mode: str) -> np.ndarray:
    """float32 HxW (64x160) in [0, 1]."""
    if mode not in MODES:
        raise ValueError(f"unknown preprocess mode {mode!r}, expected one of {MODES}")
    gray = to_gray(img_pil)
    if mode == "binary":
        gray = binarize(gray)
    resized = Image.fromarray(gray).resize((IMG_W, IMG_H))  # PIL default: bicubic
    return np.asarray(resized, dtype=np.float32) / 255.0
