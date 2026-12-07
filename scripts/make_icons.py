"""Generate every app / extension icon from logo.png (black ink on white).

Usage: uv run scripts/make_icons.py [path/to/logo.png]

Writes:
  safari/TixExtension/Shared (App)/Assets.xcassets/AppIcon.appiconset/  iOS light/dark/tinted + macOS sizes
  safari/TixExtension/Shared (App)/Assets.xcassets/LargeIcon.imageset/
  safari/TixExtension/Shared (App)/Resources/Icon.png                  header image of the app page
  extension/static/icons/icon-{16..512}.png                           manifest "icons" (Chrome + Safari)
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "safari/TixExtension/Shared (App)"
ASSETS = APP / "Assets.xcassets"
EXT_ICONS = ROOT / "extension/static/icons"
INK_FILL = 0.80  # ink spans this fraction of the icon width


def load_ink(path: Path) -> np.ndarray:
    """Ink coverage in [0, 1] (1 = black), cropped to a square around the drawing."""
    rgba = Image.open(path).convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    gray = np.asarray(Image.alpha_composite(white, rgba).convert("L"), dtype=np.float32)
    ink = 1 - gray / 255
    ys, xs = np.where(ink > 0.5)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) / INK_FILL
    half = side / 2
    img = Image.fromarray(np.uint8(ink * 255))
    # crop() pads with 0 (= no ink) if the square runs past the canvas.
    box = tuple(int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))
    return np.asarray(img.crop(box), dtype=np.float32) / 255


def render(ink: np.ndarray, size: int, fg: tuple, bg: tuple) -> Image.Image:
    a = np.asarray(Image.fromarray(np.uint8(ink * 255)).resize((size, size), Image.LANCZOS), dtype=np.float32)[..., None] / 255
    rgb = np.array(bg, np.float32) * (1 - a) + np.array(fg, np.float32) * a
    return Image.fromarray(np.uint8(np.round(rgb)), "RGB")  # opaque: required for app icons


def main() -> None:
    logo = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logo.png"
    ink = load_ink(logo)
    light = dict(fg=(0, 0, 0), bg=(255, 255, 255))
    dark = dict(fg=(255, 255, 255), bg=(0, 0, 0))  # also used for tinted: iOS tints by luminance

    # App icon.
    out = ASSETS / "AppIcon.appiconset"
    contents = json.loads((out / "Contents.json").read_text())
    for entry in contents["images"]:
        size = int(entry["size"].split("x")[0]) * int(entry.get("scale", "1x")[0])
        appearance = next((a["value"] for a in entry.get("appearances", [])), "light")
        name = f"{entry.get('platform', entry['idiom'])}-{entry['size']}@{entry.get('scale', '1x')}-{appearance}.png"
        render(ink, size, **(light if appearance == "light" else dark)).save(out / name)
        entry["filename"] = name
    (out / "Contents.json").write_text(json.dumps(contents, indent=2) + "\n")

    # LargeIcon (storyboard image).
    out = ASSETS / "LargeIcon.imageset"
    contents = json.loads((out / "Contents.json").read_text())
    for entry in contents["images"]:
        scale = int(entry["scale"][0])
        name = f"large-{entry['scale']}.png"
        render(ink, 128 * scale, **light).save(out / name)
        entry["filename"] = name
    (out / "Contents.json").write_text(json.dumps(contents, indent=2) + "\n")

    # App page header (shown at 72pt; 3x for sharp rendering).
    render(ink, 216, **light).save(APP / "Resources/Icon.png")

    # Web extension manifest icons.
    EXT_ICONS.mkdir(parents=True, exist_ok=True)
    for size in (16, 32, 48, 96, 128, 256, 512):
        render(ink, size, **light).save(EXT_ICONS / f"icon-{size}.png")

    print("icons written")


if __name__ == "__main__":
    main()
