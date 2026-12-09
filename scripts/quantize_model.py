"""Make an int8 copy of captcha_model.onnx (the fp32 original is untouched)
and optionally compare both models on a labeled dataset.

Usage:
  uv run scripts/quantize_model.py                                  # quantize models/
  uv run scripts/quantize_model.py --eval                           # + accuracy on the test set
  uv run scripts/quantize_model.py --model-dir runs/exp1 --eval
  uv run scripts/quantize_model.py --eval --split val               # val set / all images
  uv run scripts/quantize_model.py --eval other/manifest.jsonl      # another dataset

--eval reads labels and splits from the manifest (default data/manifest.jsonl,
see captcha_manifest.py), so corrected labels count. --split test (default):
never trained on and never used to pick an epoch, so that is the accuracy to
compare between runs. val was used for early stopping; all includes training images.
If <model-dir>/split.json says the model was trained on other splits than the
manifest has now, a warning says so: its test images may have been trained on.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image

from captcha_decode import decode, decoder_from_meta, greedy_decode, label_length_from_meta
from captcha_manifest import DEFAULT_MANIFEST, load_samples
from captcha_preprocess import mode_from_meta, to_model_input

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def quantize(src: Path, dst: Path) -> None:
    # Dynamic quantization: weights stored as int8 (per output channel),
    # activations quantized on the fly. Conv -> ConvInteger, Gemm/MatMul -> MatMulInteger.
    # LayerNorm / Softmax / GELU stay fp32.
    quantize_dynamic(
        src,
        dst,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv", "Gemm", "MatMul"],
    )
    print(f"{src.name}: {src.stat().st_size / 1e6:.1f} MB -> {dst.name}: {dst.stat().st_size / 1e6:.1f} MB")


def preprocess(path: Path, mode: str) -> np.ndarray:
    # Exactly the training pipeline (captcha_preprocess.py), in the mode meta.json records.
    return to_model_input(Image.open(path), mode)[None, None]


SPLITS = ("test", "val", "all")


def evaluate(model_dir: Path, manifest: Path, split: str, models: tuple) -> None:
    meta = json.loads((model_dir / "meta.json").read_text())
    mode, decoder, length = mode_from_meta(meta), decoder_from_meta(meta), label_length_from_meta(meta)
    samples, _ = load_samples(manifest)
    if split != "all":
        samples = [s for s in samples if s.split == split]
        split_file = model_dir / "split.json"
        trained = json.loads(split_file.read_text()) if split_file.exists() else {}
        if set(trained.get(f"{split}_files", [])) != {s.path.name for s in samples}:
            print(f"warning: the manifest's {split} images differ from those the model was trained with "
                  f"({split_file}): it may have trained on some of them")
    if not samples:
        raise SystemExit(f"no {split} images in {manifest}")
    files, labels = [s.path for s in samples], [s.label for s in samples]
    which = f"{split} set" if split != "all" else "all, includes training images"
    print(f"preprocess: {mode}, decoder: {decoder}{f' (exactly {length} letters)' if length else ''},"
          f" images: {len(files)} ({which})")
    batch = np.concatenate([preprocess(f, mode) for f in files])

    preds = {}
    for model in models:
        sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        t0 = time.perf_counter()
        out = np.concatenate([sess.run(None, {"input": x[None]})[0] for x in batch])
        ms = (time.perf_counter() - t0) * 1000 / len(files)
        preds[model] = decode(out, meta["charset"], decoder, length)
        acc = np.mean([p == y for p, y in zip(preds[model], labels)])
        extra = ""
        if decoder == "ctc" and length:
            greedy = np.mean([p == y for p, y in zip(greedy_decode(out, meta["charset"], decoder), labels)])
            extra = f", plain greedy {greedy:.2%}"
        print(f"{model.name:28s} accuracy {acc:.2%}  ({ms:.2f} ms/img, n={len(files)}{extra})")
    if len(models) == 2:
        agree = np.mean([a == b for a, b in zip(*preds.values())])
        print(f"fp32 and int8 give the same answer on {agree:.2%} of images")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--eval", type=Path, metavar="MANIFEST", nargs="?", const=DEFAULT_MANIFEST,
                    help=f"also measure accuracy on a dataset (default {DEFAULT_MANIFEST})")
    ap.add_argument("--split", choices=SPLITS, default="test",
                    help="with --eval: which images of the manifest (default: test)")
    args = ap.parse_args()
    src, dst = args.model_dir / "captcha_model.onnx", args.model_dir / "captcha_model.int8.onnx"
    quantize(src, dst)
    if args.eval:
        evaluate(args.model_dir, args.eval, args.split, (src, dst))
