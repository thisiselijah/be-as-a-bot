"""The dataset: data/manifest.jsonl + the images in data/raw/.

One JSON object per line:

  {"file": "raw/<sha256[:16]>.png", "sha256": "<full hex>", "label": "ABCD",
   "split": "train" | "val" | "test", "source": "<original filename>"}

- Labels and splits live only here. Fixing a label edits a line (`relabel`),
  never a filename, and an image keeps its split forever.
- Images are named by their content, so the same image can't be added twice.
- `migrate` builds the manifest from a folder of <label>_<anything>.png files,
  splitting exactly 70 / 15 / 15 (fixed seed). Images added later with `add` get
  their split from a hash of their content (about 70 / 15 / 15, and adding
  images never moves existing ones).

Usage (from the repo root):
  uv run scripts/captcha_manifest.py migrate data/labeled      # once: move the folder into raw/ + manifest
  uv run scripts/captcha_manifest.py add new_images/           # import <label>_<anything>.png files (copied)
  uv run scripts/captcha_manifest.py add img.png --label ABCD  # one image, label given
  uv run scripts/captcha_manifest.py relabel scqq_ae5c38b8.png SCQG   # by source name, raw name or sha prefix
  uv run scripts/captcha_manifest.py relabel                   # interactive: every image moved out to
                                                               #   data/review/, shown in the terminal, asks
                                                               #   for its label, then moves it back to raw/
  uv run scripts/captcha_manifest.py check                     # files, hashes, duplicates, labels, split sizes

No torch here: quantize_model.py imports this too.
"""
import argparse
import base64
import hashlib
import io
import os
import json
import random
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SPLIT_SEED = 42                       # fixed: every run gets the same split
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)  # train / val / test
SPLITS = ("train", "val", "test")
DEFAULT_MANIFEST = Path("data/manifest.jsonl")
RAW_DIR = "raw"                       # relative to the manifest's folder
REVIEW_DIR = "review"                 # relative to the manifest's folder: images taken out of raw/ to relabel
IMAGE_SUFFIXES = (".png", ".jpg")
LABEL_RE = re.compile(r"^[A-Z0-9]+$")


@dataclass(frozen=True)
class Sample:
    path: Path      # absolute path of the image
    label: str      # uppercase answer, e.g. "ABCD"
    split: str      # train / val / test
    sha256: str


# --- reading / writing ---------------------------------------------------------

def read_manifest(manifest: Path) -> list[dict]:
    """The manifest's records, in file order."""
    with open(manifest, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_manifest(manifest: Path, records: list[dict]) -> None:
    """Write records sorted by file (stable diffs), atomically."""
    records = sorted(records, key=lambda r: r["file"])
    tmp = manifest.with_name(manifest.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(manifest)


def load_samples(manifest: Path = DEFAULT_MANIFEST) -> tuple[list[Sample], list[str]]:
    """All samples (sorted by file name) and the sorted character set of their labels."""
    root = Path(manifest).resolve().parent
    samples = []
    for r in read_manifest(manifest):
        if r["split"] not in SPLITS:
            raise ValueError(f"{r['file']}: unknown split {r['split']!r}")
        samples.append(Sample(root / r["file"], r["label"].upper(), r["split"], r["sha256"]))
    samples.sort(key=lambda s: s.path.name)
    return samples, sorted({c for s in samples for c in s.label})


def split_samples(samples: list[Sample]) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """(train, val, test) as the manifest assigns them, each in the input order.

    val: early stopping, lr schedule, picking the best epoch.
    test: evaluated once at the end, never used to choose anything.
    """
    parts = {s: [] for s in SPLITS}
    for sample in samples:
        parts[sample.split].append(sample)
    return parts["train"], parts["val"], parts["test"]


# --- helpers -------------------------------------------------------------------

def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_name(sha256: str, suffix: str) -> str:
    return f"{RAW_DIR}/{sha256[:16]}{suffix.lower()}"


def label_from_filename(path: Path) -> str:
    """<label>_<anything>.png -> LABEL (the old naming scheme)."""
    return path.stem.split("_", 1)[0].upper()


def check_label(label: str, where: str) -> str:
    label = label.upper()
    if not LABEL_RE.match(label):
        raise SystemExit(f"{where}: bad label {label!r} (letters / digits only)")
    return label


def split_for_new_image(sha256: str, seed: int = SPLIT_SEED, fractions=SPLIT_FRACTIONS) -> str:
    """Split of an image added after `migrate`: from a hash of its content.

    Depends only on the image itself, so adding images never moves existing ones.
    """
    digest = hashlib.sha256(f"{seed}:{sha256}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2 ** 64  # uniform in [0, 1)
    if u < fractions[2]:
        return "test"
    if u < fractions[2] + fractions[1]:
        return "val"
    return "train"


def exact_split(shas: list[str], seed: int = SPLIT_SEED, fractions=SPLIT_FRACTIONS) -> dict:
    """sha -> split, exactly round(n * fraction) test and val images (seeded shuffle)."""
    order = sorted(shas)
    random.Random(seed).shuffle(order)
    n_test, n_val = round(len(order) * fractions[2]), round(len(order) * fractions[1])
    return {sha: "test" if i < n_test else "val" if i < n_test + n_val else "train"
            for i, sha in enumerate(order)}


def image_files(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
        elif p.suffix.lower() in IMAGE_SUFFIXES:
            out.append(p)
        else:
            raise SystemExit(f"{p}: not an image or folder")
    return out


def dedupe(files: list[Path], labels: dict) -> tuple[dict, list]:
    """sha -> first file; stops on identical images with different labels."""
    by_sha, dropped = {}, []
    for f in files:
        sha = sha256_of(f)
        if sha in by_sha:
            if labels[f] != labels[by_sha[sha]]:
                raise SystemExit(f"same image, different labels: {by_sha[sha].name} ({labels[by_sha[sha]]}) "
                                 f"vs {f.name} ({labels[f]}); fix one and rerun")
            dropped.append(f)
        else:
            by_sha[sha] = f
    return by_sha, dropped


# --- commands ------------------------------------------------------------------

def cmd_migrate(args) -> None:
    manifest, root = args.manifest, args.manifest.parent
    if manifest.exists():
        raise SystemExit(f"{manifest} already exists: use `add` for new images")
    files = image_files([args.src])
    if not files:
        raise SystemExit(f"no images in {args.src}")
    labels = {f: check_label(label_from_filename(f), f.name) for f in files}
    by_sha, dropped = dedupe(files, labels)
    split = exact_split(list(by_sha))
    (root / RAW_DIR).mkdir(parents=True, exist_ok=True)
    records = []
    for sha, f in by_sha.items():
        dst = raw_name(sha, f.suffix)
        if (root / dst).exists():
            raise SystemExit(f"{root / dst} already exists")
        records.append({"file": dst, "sha256": sha, "label": labels[f], "split": split[sha], "source": f.name})
    for r, f in zip(records, by_sha.values()):
        shutil.move(f, root / r["file"])
    for f in dropped:                      # identical copies of images now in raw/
        f.unlink()
    write_manifest(manifest, records)
    leftover = [f for f in args.src.iterdir() if f.name != ".DS_Store"]  # Finder metadata doesn't count
    if not leftover:
        shutil.rmtree(args.src)
    else:
        print(f"{args.src} kept: {len(leftover)} other files left in it")
    print(f"{len(records)} images -> {root / RAW_DIR}/, {manifest}"
          + (f" ({len(dropped)} identical copies deleted)" if dropped else ""))
    print_stats(records)


def cmd_add(args) -> None:
    manifest, root = args.manifest, args.manifest.parent
    records = read_manifest(manifest) if manifest.exists() else []
    known = {r["sha256"]: r for r in records}
    files = image_files(args.paths)
    if args.label and len(files) != 1:
        raise SystemExit("--label needs exactly one image")
    labels = {f: check_label(args.label or label_from_filename(f), f.name) for f in files}
    by_sha, dropped = dedupe(files, labels)
    (root / RAW_DIR).mkdir(parents=True, exist_ok=True)
    added, skipped = [], []
    for sha, f in by_sha.items():
        if sha in known:
            note = "" if known[sha]["label"] == labels[f] else f", labelled {known[sha]['label']} there"
            skipped.append(f"{f.name}: already in the dataset as {known[sha]['file']}{note}")
            continue
        r = {"file": raw_name(sha, f.suffix), "sha256": sha, "label": labels[f],
             "split": split_for_new_image(sha), "source": f.name}
        shutil.copy2(f, root / r["file"])
        added.append(r)
    write_manifest(manifest, records + added)
    for line in skipped:
        print(f"skipped {line}")
    print(f"added {len(added)} images ({dict(Counter(r['split'] for r in added))}), "
          f"skipped {len(skipped)} already present, {len(dropped)} duplicates among the inputs")


def find(records: list[dict], key: str) -> dict:
    hits = [r for r in records
            if key in (r["source"], r["file"], Path(r["file"]).name) or r["sha256"].startswith(key.lower())]
    if len(hits) != 1:
        raise SystemExit(f"{key!r} matches {len(hits)} images" + (": give more of the sha" if hits else ""))
    return hits[0]


def cmd_relabel(args) -> None:
    if args.image is None:
        return relabel_interactive(args)
    if args.label is None:
        raise SystemExit("relabel IMAGE LABEL, or no arguments for the interactive review of data/review/")
    records = read_manifest(args.manifest)
    r = find(records, args.image)
    old, r["label"] = r["label"], check_label(args.label, args.image)
    write_manifest(args.manifest, records)
    print(f"{r['file']} ({r['source']}, {r['split']}): {old} -> {r['label']}")


# --- interactive relabelling -----------------------------------------------------

def _png_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def show_image(path: Path, cols: int = 48) -> None:
    """Draw an image in the terminal, `cols` characters wide.

    Kitty graphics protocol (kitty, Ghostty), iTerm2 inline images (iTerm2, WezTerm),
    otherwise half-block characters in 24-bit colour (any modern terminal).
    """
    from PIL import Image  # only needed here
    img = Image.open(path).convert("RGB")
    term, program = os.environ.get("TERM", ""), os.environ.get("TERM_PROGRAM", "")
    if "kitty" in term or program == "ghostty" or os.environ.get("KITTY_WINDOW_ID"):
        data = base64.b64encode(_png_bytes(img)).decode()
        chunks = [data[i:i + 4096] for i in range(0, len(data), 4096)]
        for i, chunk in enumerate(chunks):
            head = f"a=T,f=100,c={cols}," if i == 0 else ""
            sys.stdout.write(f"\033_G{head}m={int(i < len(chunks) - 1)};{chunk}\033\\")
        sys.stdout.write("\n")
    elif program in ("iTerm.app", "WezTerm"):
        data = base64.b64encode(_png_bytes(img)).decode()
        sys.stdout.write(f"\033]1337;File=inline=1;width={cols};preserveAspectRatio=1:{data}\a\n")
    else:
        rows = round(cols * img.height / img.width / 2) * 2  # a character cell is about 1:2
        px = img.resize((cols, rows), Image.LANCZOS).load()
        for y in range(0, rows, 2):
            sys.stdout.write("".join(
                f"\033[38;2;{px[x, y][0]};{px[x, y][1]};{px[x, y][2]}m"
                f"\033[48;2;{px[x, y + 1][0]};{px[x, y + 1][1]};{px[x, y + 1][2]}m\u2580"
                for x in range(cols)) + "\033[0m\n")
    sys.stdout.flush()


def relabel_interactive(args) -> None:
    """Every image in <manifest folder>/review/ (taken out of raw/): show it, ask for its
    label, save the manifest, move it back to raw/. Images left unanswered stay in review/."""
    manifest, root = args.manifest, args.manifest.parent
    review = root / REVIEW_DIR
    files = sorted(f for f in review.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES) if review.is_dir() else []
    if not files:
        raise SystemExit(f"nothing to relabel: no images in {review}")
    records = read_manifest(manifest)
    by_file = {r["file"]: r for r in records}
    lengths = Counter(len(r["label"]) for r in records)
    usual_length = lengths.most_common(1)[0][0] if lengths else None
    changed = kept = 0
    print(f"{len(files)} images in {review}. For each: type the label and Enter; "
          f"Enter alone keeps the current one; s = skip (stays in {REVIEW_DIR}/); q = quit.\n")
    for i, f in enumerate(files, 1):
        r = by_file.get(f"{RAW_DIR}/{f.name}")
        if r is None:
            print(f"[{i}/{len(files)}] {f.name}: not in the manifest, left in {REVIEW_DIR}/\n")
            continue
        if sha256_of(f) != r["sha256"]:
            print(f"[{i}/{len(files)}] {f.name}: content doesn't match the manifest's sha256, left in {REVIEW_DIR}/\n")
            continue
        if (root / r["file"]).exists():
            print(f"[{i}/{len(files)}] {f.name}: {r['file']} already exists, left in {REVIEW_DIR}/\n")
            continue
        print(f"[{i}/{len(files)}] {f.name}  ({r['split']}, source {r['source']})")
        show_image(f)
        while True:
            try:
                answer = input(f"label [{r['label']}]: ").strip().upper()
            except (EOFError, KeyboardInterrupt):
                print()
                answer = "Q"
            if answer in ("Q", "S") or not answer:
                break
            if not LABEL_RE.match(answer):
                print("  letters / digits only")
                continue
            if usual_length and len(answer) != usual_length:
                if input(f"  {answer} has {len(answer)} characters, the others {usual_length}. "
                         f"Use it anyway? [y/N] ").strip().lower() != "y":
                    continue
            break
        if answer == "Q":
            break
        if answer == "S":
            print("  skipped\n")
            continue
        old = r["label"]
        if answer and answer != old:
            r["label"] = answer
            write_manifest(manifest, records)  # saved per image: quitting halfway loses nothing
            changed += 1
        else:
            kept += 1
        shutil.move(f, root / r["file"])
        print(f"  {old} -> {r['label']}, back in {RAW_DIR}/\n" if r["label"] != old
              else f"  kept {old}, back in {RAW_DIR}/\n")
    left = sorted(f.name for f in review.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
    print(f"{changed} relabelled, {kept} kept as they were"
          + (f"; {len(left)} still in {review}" if left else ""))
    if not left:  # nothing left to review: remove the folder (and any notes / Finder files in it)
        shutil.rmtree(review)


def print_stats(records: list[dict]) -> None:
    n = len(records)
    counts = Counter(r["split"] for r in records)
    print("  " + " / ".join(f"{s} {counts[s]} ({counts[s] / n:.1%})" for s in SPLITS))
    lengths = Counter(len(r["label"]) for r in records)
    print(f"  label lengths: {dict(sorted(lengths.items()))}, "
          f"characters: {''.join(sorted({c for r in records for c in r['label']}))}")


def cmd_check(args) -> None:
    manifest, root = args.manifest, args.manifest.parent
    records = read_manifest(manifest)
    problems = []
    for key in ("file", "sha256"):
        for value, k in Counter(r[key] for r in records).items():
            if k > 1:
                problems.append(f"{key} {value} listed {k} times")
    for r in records:
        path = root / r["file"]
        if not path.exists():
            problems.append(f"{r['file']}: missing")
        elif sha256_of(path) != r["sha256"]:
            problems.append(f"{r['file']}: content doesn't match its sha256")
        if r["split"] not in SPLITS:
            problems.append(f"{r['file']}: unknown split {r['split']!r}")
        if not LABEL_RE.match(r["label"]):
            problems.append(f"{r['file']}: bad label {r['label']!r}")
    listed = {r["file"] for r in records}
    for f in sorted((root / RAW_DIR).iterdir()) if (root / RAW_DIR).exists() else []:
        if f.name.startswith("."):  # .DS_Store and other hidden files
            continue
        if f"{RAW_DIR}/{f.name}" not in listed:
            problems.append(f"{RAW_DIR}/{f.name}: not in the manifest")
    print(f"{manifest}: {len(records)} images")
    print_stats(records)
    for p in problems:
        print(f"  PROBLEM {p}")
    if problems:
        sys.exit(1)
    print("  ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("migrate", help="move a folder of <label>_<anything>.png into raw/ + a new manifest")
    p.add_argument("src", type=Path)
    p = sub.add_parser("add", help="copy new images into raw/ and list them")
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--label", help="label of the one image given (default: from <label>_... filenames)")
    p = sub.add_parser("relabel", help="change one image's label; no arguments: interactively relabel "
                                       f"the images moved into <manifest folder>/{REVIEW_DIR}/")
    p.add_argument("image", nargs="?", help="source filename, raw filename or sha256 prefix")
    p.add_argument("label", nargs="?")
    sub.add_parser("check", help="verify files, hashes, duplicates and labels")
    args = ap.parse_args()
    {"migrate": cmd_migrate, "add": cmd_add, "relabel": cmd_relabel, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
