"""Compute cost and size of trained models: params, MACs, FLOPs, file sizes.

  uv run scripts/model_stats.py                          # models/
  uv run scripts/model_stats.py models runs/tf_dense     # side by side

The model is rebuilt from <dir>/meta.json (weights don't change the cost) and
run once on a 1 x 1 x 64 x 160 input under torch's FlopCounterMode.

MACs  multiply-accumulates of Conv / Linear / MatMul (incl. attention's Q·K and
      A·V), batch 1. FLOPs = 2 x MACs (one multiply + one add).
      Not counted: BatchNorm, LayerNorm, Softmax, activations, pooling — a few
      percent at most, and the usual convention for these numbers.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parent))
from captcha_model import CRNN, ResNet18Transformer  # noqa: E402
from captcha_preprocess import IMG_H, IMG_W  # noqa: E402

FILES = ("captcha_model.onnx", "captcha_model.int8.onnx", "captcha_model.safetensors")


def build(meta: dict) -> torch.nn.Module:
    cfg = meta.get("model", {"arch": "crnn"})  # meta.json of the original CRNN has no "model"
    if ResNet18Transformer.accepts(cfg["arch"]):
        return ResNet18Transformer.from_config(cfg)
    if cfg["arch"] == "crnn":
        return CRNN(num_classes=meta["num_classes"], img_h=meta["img_h"])
    raise SystemExit(f"unknown arch {cfg['arch']!r}")


def stats(model_dir: Path) -> dict:
    meta = json.loads((model_dir / "meta.json").read_text())
    model = build(meta).eval()
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        model(torch.zeros(1, 1, IMG_H, IMG_W))
    flops = counter.get_total_flops()
    # Per top-level module. A ModuleList (the Transformer's `encoder`) is never
    # called itself, so its MACs are only recorded under its children.
    counts = {name: sum(c.values()) // 2 for name, c in counter.get_flop_counts().items()}
    by_part = {}
    for top, _ in model.named_children():
        key = f"{type(model).__name__}.{top}"
        if key in counts:
            by_part[top] = counts[key]
        else:
            children = [v for k, v in counts.items() if k.startswith(key + ".") and k.count(".") == 2]
            if children:
                by_part[top] = sum(children)
    return {
        "dir": str(model_dir),
        "arch": meta.get("model", {}).get("arch", "crnn"),
        "params": sum(p.numel() for p in model.parameters()),
        "macs": flops // 2,
        "flops": flops,
        "macs_by_part": by_part,
        "files": {f: (model_dir / f).stat().st_size for f in FILES if (model_dir / f).exists()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dirs", nargs="*", type=Path, default=[Path("models")])
    ap.add_argument("--json", action="store_true", help="print raw numbers as JSON")
    args = ap.parse_args()
    rows = [stats(d) for d in args.model_dirs]
    if args.json:
        print(json.dumps(rows, indent=1))
        return
    for r in rows:
        print(f"== {r['dir']} ({r['arch']})")
        print(f"  params  {r['params']:>14,}")
        print(f"  MACs    {r['macs']:>14,}  ({r['macs'] / 1e6:.1f} M)")
        print(f"  FLOPs   {r['flops']:>14,}  ({r['flops'] / 1e6:.1f} M)")
        for part, macs in r["macs_by_part"].items():
            print(f"    {part:12s} {macs / 1e6:8.1f} M MACs ({macs / r['macs']:.0%})")
        for f, size in r["files"].items():
            print(f"  {f:26s} {size / 1e6:6.1f} MB")


if __name__ == "__main__":
    main()
