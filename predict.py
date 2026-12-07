"""Solve a captcha image with models/captcha_model.onnx (any model meta.json describes).

Usage: uv run predict.py path/to/captcha.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

# The same preprocessing as training (scripts/captcha_preprocess.py).
sys.path.insert(0, str(Path(__file__).parent / "scripts"))
from captcha_decode import decode, decoder_from_meta, label_length_from_meta  # noqa: E402
from captcha_preprocess import mode_from_meta, to_model_input  # noqa: E402

MODEL_DIR = Path(__file__).parent / "models"


def preprocess(path: str, mode: str) -> np.ndarray:
    try:
        img = Image.open(path)
    except OSError:
        raise SystemExit(f"Cannot read image: {path}")
    return to_model_input(img, mode)[None, None]  # (1, 1, 64, 160)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    meta = json.loads((MODEL_DIR / "meta.json").read_text())
    sess = ort.InferenceSession(str(MODEL_DIR / "captcha_model.onnx"))
    out = sess.run(None, {"input": preprocess(sys.argv[1], mode_from_meta(meta))})[0]  # (1, T, C)
    answer = decode(out, meta["charset"], decoder_from_meta(meta), label_length_from_meta(meta))[0]
    print(answer.lower())


if __name__ == "__main__":
    main()
