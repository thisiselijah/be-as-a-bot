"""Train the captcha model.

  uv run scripts/train_model.py                                    # ResNet18 + Transformer + CTC
  uv run scripts/train_model.py --sparsity 0.3 --prune 0.5         # Network Slimming:
                                                                   #   sparse training -> prune -> fine-tune
  uv run scripts/train_model.py --model crnn                       # original fixed-length CRNN
  uv run scripts/train_model.py --limit 300 --epochs 3 --out-dir runs/smoke   # quick smoke run

Outputs in --out-dir (default models/, which the extension and predict.py use):
  captcha_model.onnx / .safetensors   best weights of the last phase
  meta.json                           charset, preprocess, decoder, label_length, model config, scores
  split.json                          val / test image names (fixed seed; train = the rest)
  training_curves.png, history.json   refreshed every epoch
  gamma_hist.png                      |gamma| distribution at the pruning step
  checkpoint_<phase>.safetensors      best weights of each phase, saved as training goes

meta.json and the ONNX file are only written at the very end, so an interrupted
run never leaves a model and a meta.json that don't belong together.
"""
import argparse
import json
import logging
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from tqdm import tqdm  # noqa: E402

# Sibling modules in scripts/ (Python puts the script's directory on sys.path).
from captcha_dataset import (  # noqa: E402
    SPLIT_FRACTIONS, SPLIT_SEED, CaptchaDataset, collate_fn, load_samples, split_samples,
)
from captcha_model import (  # noqa: E402
    CRNN, ResNet18CRNN, fixed_length_decode, load_imagenet_weights,
)
from captcha_decode import decode as decode_logits  # noqa: E402
from captcha_preprocess import DEFAULT_MODE, IMG_H, IMG_W, MODES  # noqa: E402
import slimming  # noqa: E402

# INFO for this script only: the ONNX exporter / optimizer log a lot at INFO.
logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("train")
logger.setLevel(logging.INFO)

BACKBONE_PREFIXES = ("conv1.", "bn1.", "layer1.", "layer2.", "layer3.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=("resnet18", "crnn"), default="resnet18")
    p.add_argument("--data-dir", type=Path, default=Path("data/labeled"))
    p.add_argument("--out-dir", type=Path, default=Path("models"))
    p.add_argument("--preprocess", choices=MODES, default=DEFAULT_MODE)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate of new layers")
    p.add_argument("--backbone-lr-mult", type=float, default=0.1,
                   help="resnet18: pretrained backbone lr = lr * this")
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=15, help="early stopping (epochs without improvement)")
    p.add_argument("--no-pretrained", action="store_true", help="resnet18: random init instead of ImageNet")
    p.add_argument("--layers", type=int, default=2, help="transformer: encoder layers")
    p.add_argument("--heads", type=int, default=4, help="transformer: attention heads")
    p.add_argument("--ff-dim", type=int, default=512, help="transformer: feed-forward width")
    p.add_argument("--dropout", type=float, default=0.1, help="transformer: dropout")
    # Network Slimming (resnet18 only)
    p.add_argument("--sparsity", type=float, default=0.0,
                   help="L1 on prunable BN gammas in the first phase: after every step they shrink by "
                        "sparsity * lr (proximal, see slimming.py); keep < 1, e.g. 0.3")
    p.add_argument("--prune", type=float, default=0.0, help="fraction of prunable channels to remove")
    p.add_argument("--min-keep", type=float, default=0.1, help="each layer keeps at least this fraction")
    p.add_argument("--round-to", type=int, default=1, help="round kept widths up to a multiple of this")
    p.add_argument("--recal-batches", type=int, default=20,
                   help="batches of training images used to recalibrate BatchNorm after pruning")
    p.add_argument("--finetune-epochs", type=int, default=50)
    p.add_argument("--finetune-lr", type=float, default=None, help="default: lr / 10")
    # misc
    p.add_argument("--seed", type=int, default=0, help="weight init / augmentation / batch order")
    p.add_argument("--limit", type=int, default=0, help="use only the first N images (smoke tests)")
    p.add_argument("--device", default=None, help="default: mps > cuda > cpu")
    args = p.parse_args()
    if args.model == "crnn" and (args.sparsity or args.prune):
        p.error("--sparsity / --prune need --model resnet18")
    if args.sparsity and not args.prune:
        p.error("--sparsity needs --prune: the sparse phase picks its epoch by accuracy after pruning")
    if not 0 <= args.prune < 1:
        p.error("--prune must be in [0, 1)")
    if args.finetune_lr is None:
        args.finetune_lr = args.lr / 10
    return args


# --- model helpers ---------------------------------------------------------------

def build_model(args, num_classes):
    if args.model == "crnn":
        return CRNN(num_classes=num_classes, img_h=IMG_H)
    model = ResNet18CRNN(num_classes, layers=args.layers, heads=args.heads,
                         ff_dim=args.ff_dim, dropout=args.dropout)
    if not args.no_pretrained:
        load_imagenet_weights(model)
        logger.info("Initialised conv1..layer3 from ImageNet ResNet-18")
    return model


def model_config(model) -> dict:
    if isinstance(model, ResNet18CRNN):
        return model.config()
    return {"arch": "crnn", "num_classes": model.num_classes}


def make_optimizer(model, lr, args, sparse=False):
    """resnet18: the pretrained backbone gets a smaller lr than the new head.

    sparse: the prunable BN gammas get their own group at the head lr and no weight
    decay; prox_l1_ shrinks them by sparsity * that lr per step. At the backbone lr
    (1e-4) unneeded gammas would take hundreds of epochs to reach 0.
    """
    if isinstance(model, ResNet18CRNN):
        gammas = {id(p) for p in slimming.prunable_gammas(model)} if sparse else set()
        backbone = [p for n, p in model.named_parameters()
                    if n.startswith(BACKBONE_PREFIXES) and id(p) not in gammas]
        head = [p for n, p in model.named_parameters() if not n.startswith(BACKBONE_PREFIXES)]
        groups = [{"params": head, "lr": lr, "name": "head"},
                  {"params": backbone, "lr": lr * args.backbone_lr_mult, "name": "backbone"}]
        if sparse:
            groups.append({"params": slimming.prunable_gammas(model), "lr": lr, "weight_decay": 0.0,
                           "name": "gamma"})
    else:
        groups = [{"params": list(model.parameters()), "lr": lr, "name": "all"}]
    return optim.AdamW(groups, weight_decay=args.weight_decay)


def loss_fn(model, preds, targets, lengths):
    """CTC for ResNet18CRNN (T steps), cross-entropy per position for CRNN (4 steps)."""
    if isinstance(model, ResNet18CRNN):
        log_probs = preds.log_softmax(2).permute(1, 0, 2)  # (T, B, C)
        input_lengths = torch.full((preds.size(0),), preds.size(1), dtype=torch.long)
        return nn.functional.ctc_loss(log_probs, targets, input_lengths, lengths.cpu(),
                                      blank=0, zero_infinity=True)
    return nn.functional.cross_entropy(preds.reshape(-1, preds.size(-1)), targets)


def decode(model, preds, idx_to_char, label_length=None):
    """Same decoding as inference (captcha_decode.py), so val acc = what the extension gets."""
    if isinstance(model, ResNet18CRNN):
        charset = [idx_to_char[i] for i in range(1, len(idx_to_char) + 1)]
        return decode_logits(preds.float().numpy(), charset, "ctc", label_length)
    return fixed_length_decode(preds, idx_to_char)


def state_to_cpu(model):
    return {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}


# --- training --------------------------------------------------------------------

def run_epoch(model, loader, device, idx_to_char, optimizer=None, sparsity=0.0, desc="", label_length=None):
    """One pass. With an optimizer: train; without: evaluate. Returns (loss, decoded, labels)."""
    train = optimizer is not None
    model.train(train)
    total, n = 0.0, 0
    decoded, labels = [], []
    bar = tqdm(loader, desc=desc, leave=False, unit="batch", dynamic_ncols=True)
    with torch.set_grad_enabled(train):
        for images, targets, lengths in bar:
            images, targets = images.to(device), targets.to(device)
            preds = model(images)
            loss = loss_fn(model, preds, targets, lengths)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                if sparsity:
                    gamma_lr = next(g["lr"] for g in optimizer.param_groups if g["name"] == "gamma")
                    slimming.prox_l1_(model, sparsity * gamma_lr)
            else:
                decoded += decode(model, preds.detach().cpu(), idx_to_char, label_length)
                t, i = targets.cpu().tolist(), 0
                for length in lengths.tolist():
                    labels.append("".join(idx_to_char[c] for c in t[i:i + length]))
                    i += length
            total += loss.item() * images.size(0)
            n += images.size(0)
            bar.set_postfix(loss=f"{total / n:.4f}")
    return total / max(n, 1), decoded, labels


def accuracy(preds, labels):
    return float(np.mean([p == y for p, y in zip(preds, labels)])) if labels else 0.0


def char_accuracy(preds, labels):
    """Share of label characters predicted at the same position (CTC may change the length)."""
    hit = total = 0
    for p, y in zip(preds, labels):
        total += len(y)
        hit += sum(a == b for a, b in zip(p, y))
    return hit / max(total, 1)


def prune_and_recalibrate(model, args, calib_loader, device):
    """The pruned model the run would continue with: prune --prune, then recalibrate BN."""
    small, plan = slimming.prune(model, args.prune, args.min_keep, args.round_to)
    small = small.to(device)
    slimming.recalibrate_bn(small, calib_loader, device, args.recal_batches)
    return small, plan


def train_phase(name, model, epochs, lr, sparsity, args, loaders, idx_to_char, device, history):
    """Train with early stopping; leaves the selected weights loaded in `model`.

    Normal phases select and early-stop on val accuracy.

    Sparsity phase (sparsity > 0) selects and early-stops on the val accuracy the
    model has *after pruning* (--prune, then BN recalibration), measured every epoch.
    Dense val accuracy is the wrong target there: it is highest in the early, barely
    sparse epochs. On ties the later (sparser) epoch wins. The lr stays constant:
    ReduceLROnPlateau would also slow down how fast unneeded gammas reach 0.
    Returns (dense val acc, epoch) of the selected weights.
    """
    sparse = sparsity > 0
    train_loader, val_loader, calib_loader = loaders
    out_dir = args.out_dir
    optimizer = make_optimizer(model, lr, args, sparse=sparse)
    scheduler = None if sparse else optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                                                          patience=5)
    best_acc, best_epoch, best_state, stale = -1.0, 0, None, 0
    best_dense_acc = 0.0
    ckpt = out_dir / f"checkpoint_{name}.safetensors"
    start_epoch = history[-1]["epoch"] if history else 0

    epoch_bar = tqdm(range(1, epochs + 1), desc=f"{name:>8}", unit="epoch", dynamic_ncols=True)
    for epoch in epoch_bar:
        t0 = time.time()
        train_loss, _, _ = run_epoch(model, train_loader, device, idx_to_char, optimizer, sparsity,
                                     desc=f"  epoch {epoch} train")
        val_loss, preds, labels = run_epoch(model, val_loader, device, idx_to_char, desc=f"  epoch {epoch} val",
                                            label_length=args.label_length)
        val_acc, char_acc = accuracy(preds, labels), char_accuracy(preds, labels)
        pruned_acc = None
        if sparse:
            small, _ = prune_and_recalibrate(model, args, calib_loader, device)
            _, p_preds, p_labels = run_epoch(small, val_loader, device, idx_to_char,
                                             desc=f"  epoch {epoch} val pruned", label_length=args.label_length)
            pruned_acc = accuracy(p_preds, p_labels)
            del small
        else:
            scheduler.step(val_acc)

        score = pruned_acc if sparse else val_acc
        improved = score >= best_acc if sparse else score > best_acc
        if improved:
            best_acc, best_epoch, stale, best_dense_acc = score, epoch, 0, val_acc
            best_state = state_to_cpu(model)
            save_file(best_state, ckpt)
        else:
            stale += 1

        lrs = {g["name"]: g["lr"] for g in optimizer.param_groups}
        record = {
            "phase": name, "epoch": start_epoch + epoch, "phase_epoch": epoch,
            "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc, "val_char_acc": char_acc,
            "lr": lrs, "seconds": time.time() - t0,
        }
        if sparse:
            record["pruned_val_acc"] = pruned_acc
        if isinstance(model, ResNet18CRNN):
            record["gamma_l1"] = float(slimming.bn_l1_penalty(model).detach())
        history.append(record)
        (out_dir / "history.json").write_text(json.dumps(history, indent=1))
        plot_curves(history, out_dir / "training_curves.png")

        main_lr = lrs.get("head", lrs.get("all"))
        epoch_bar.set_postfix(loss=f"{train_loss:.3f}", val_acc=f"{val_acc:.2%}",
                              best=f"{best_acc:.2%}", lr=f"{main_lr:.1e}")
        pruned = f" | pruned {pruned_acc:.2%}" if sparse else ""
        tqdm.write(f"[{name}] epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} | "
                   f"acc {val_acc:.2%} (char {char_acc:.2%}){pruned} | lr {main_lr:.1e}"
                   f"{'  *best' if improved else ''}")
        if stale >= args.patience:
            tqdm.write(f"[{name}] early stopping: no improvement for {args.patience} epochs")
            break
    epoch_bar.close()

    model.load_state_dict(best_state)
    if sparse:
        logger.info(f"[{name}] best val acc after pruning {best_acc:.2%} at epoch {best_epoch} "
                    f"(dense {best_dense_acc:.2%})")
        return best_dense_acc, best_epoch
    logger.info(f"[{name}] best val acc {best_acc:.2%} at epoch {best_epoch}")
    return best_acc, best_epoch


# --- plots -------------------------------------------------------------------------

def plot_curves(history, path):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax_loss, ax_acc, ax_lr, ax_gamma = axes.flat

    ax_loss.plot(ep, [h["train_loss"] for h in history], label="train")
    ax_loss.plot(ep, [h["val_loss"] for h in history], label="val")
    ax_loss.set(title="Loss", xlabel="epoch", yscale="log")
    ax_loss.legend()

    acc = [h["val_acc"] for h in history]
    ax_acc.plot(ep, acc, label="captcha (all 4 letters)")
    ax_acc.plot(ep, [h["val_char_acc"] for h in history], label="per character", alpha=0.6)
    if any("pruned_val_acc" in h for h in history):
        ax_acc.plot(ep, [h.get("pruned_val_acc", np.nan) for h in history], "--",
                    label="after pruning + BN recal (sparse phase)")
    # The epoch the current phase selected (sparse phase: by accuracy after pruning).
    phase = history[-1]["phase"]
    key = "pruned_val_acc" if "pruned_val_acc" in history[-1] else "val_acc"
    cands = [(h[key], h["epoch"]) for h in history if h["phase"] == phase]
    score, best_ep = max(cands, key=lambda c: (c[0], c[1] if key == "pruned_val_acc" else -c[1]))
    ax_acc.scatter([best_ep], [score], color="red", zorder=3, label=f"selected {score:.2%}")
    ax_acc.set(title="Validation accuracy", xlabel="epoch", ylim=(0, 1))
    ax_acc.legend(loc="lower right")

    for group in history[0]["lr"]:
        ax_lr.plot(ep, [h["lr"].get(group, np.nan) for h in history], label=group)
    ax_lr.set(title="Learning rate", xlabel="epoch", yscale="log")
    ax_lr.legend()

    if "gamma_l1" in history[0]:
        ax_gamma.plot(ep, [h.get("gamma_l1", np.nan) for h in history])
        ax_gamma.set(title="Sum |gamma| of prunable BNs (sparsity)", xlabel="epoch")
    else:
        ax_gamma.axis("off")

    # Mark where each new phase (e.g. fine-tuning after pruning) starts.
    for prev, cur in zip(history, history[1:]):
        if cur["phase"] != prev["phase"]:
            for ax in (ax_loss, ax_acc, ax_lr, ax_gamma):
                ax.axvline(prev["epoch"] + 0.5, color="gray", linestyle="--", linewidth=1)
            ax_acc.annotate(cur["phase"], (prev["epoch"] + 0.5, 0.02), color="gray")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_gamma_hist(model, plan, path):
    gammas = [bn.weight.detach().abs().cpu().numpy() for _, bn in model.prunable_bns()]
    fig, (ax_hist, ax_bar) = plt.subplots(1, 2, figsize=(12, 4))
    ax_hist.hist(np.concatenate(gammas), bins=80, log=True)
    ax_hist.axvline(plan.threshold, color="red", linestyle="--", label=f"threshold {plan.threshold:.3g}")
    ax_hist.set(title="|gamma| of prunable channels", xlabel="|gamma|", ylabel="channels (log)")
    ax_hist.legend()
    names = [n.replace(".bn1", "") for n in plan.names]
    ax_bar.bar(names, [len(g) for g in gammas], color="lightgray", label="before")
    ax_bar.bar(names, plan.widths, color="tab:blue", label="kept")
    ax_bar.set(title="Channels per block", ylabel="channels")
    ax_bar.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --- export ------------------------------------------------------------------------

def export(model, out_dir, meta):
    model = model.to("cpu").eval()
    save_file(state_to_cpu(model), out_dir / "captcha_model.safetensors")
    onnx_path = out_dir / "captcha_model.onnx"
    torch.onnx.export(
        model,
        torch.zeros(1, 1, IMG_H, IMG_W),
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        # TorchScript exporter: dynamic batch verified for both models (tests and
        # the ORT check below); the dynamo exporter baked batch = 1 into reshapes.
        dynamo=False,
        # One self-contained file: newer torch otherwise writes the weights to a
        # separate captcha_model.onnx.data, which the extension build doesn't copy.
        external_data=False,
    )
    # The exported graph must compute what the PyTorch model computes.
    import onnxruntime as ort
    x = torch.rand(2, 1, IMG_H, IMG_W)
    got = ort.InferenceSession(str(onnx_path)).run(None, {"input": x.numpy()})[0]
    diff = float(np.abs(got - model(x).detach().numpy()).max())
    if diff > 1e-3:
        raise RuntimeError(f"ONNX output differs from PyTorch by {diff}")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    logger.info(f"Exported {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB, max |onnx - torch| {diff:.1e})")


# --- main --------------------------------------------------------------------------

def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not args.data_dir.exists():
        raise SystemExit(f"Directory {args.data_dir} not found (see --data-dir)")
    data, all_chars = load_samples(args.data_dir)
    if args.limit:
        data = data[:args.limit]
    if not data:
        raise SystemExit(f"No images found in {args.data_dir}")
    num_classes = len(all_chars) + 1  # index 0 = blank (CTC) / unused (CRNN)
    logger.info(f"Loaded {len(data)} images. Classes: {num_classes} ({''.join(all_chars)})")
    # Every label the same length (4 letters): CTC decoding may assume it (captcha_decode.py).
    lengths = {len(label) for _, label in data}
    args.label_length = lengths.pop() if len(lengths) == 1 and args.model == "resnet18" else None
    if args.label_length:
        logger.info(f"All labels have {args.label_length} letters: decoding to exactly that many")

    # By hashed file id (captcha_dataset.split_of): reproducible, independent of --seed.
    train_data, val_data, test_data = split_samples(data)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "split.json").write_text(json.dumps(
        {"seed": SPLIT_SEED, "fractions": {"train": SPLIT_FRACTIONS[0], "val": SPLIT_FRACTIONS[1],
                                           "test": SPLIT_FRACTIONS[2]},
         "val_files": sorted(p.name for p, _ in val_data),
         "test_files": sorted(p.name for p, _ in test_data)}, indent=1))
    logger.info(f"Split: {len(train_data)} train / {len(val_data)} val / {len(test_data)} test "
                f"(seed {SPLIT_SEED}), "
                f"preprocess: {args.preprocess}")

    # num_workers=0: avoids multiprocessing fork deadlocks with OpenCV on macOS.
    train_loader = DataLoader(CaptchaDataset(train_data, all_chars, transform=True, mode=args.preprocess),
                              batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(CaptchaDataset(val_data, all_chars, transform=False, mode=args.preprocess),
                            batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(CaptchaDataset(test_data, all_chars, transform=False, mode=args.preprocess),
                             batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)
    # BN recalibration after pruning: training images without augmentation.
    calib_loader = DataLoader(CaptchaDataset(train_data, all_chars, transform=False, mode=args.preprocess),
                              batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    loaders = (train_loader, val_loader, calib_loader)  # the test set is not passed to training
    idx_to_char = {i + 1: c for i, c in enumerate(all_chars)}

    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available()
                                           else "cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(args, num_classes).to(device)
    name = "resnet18 + transformer" if args.model == "resnet18" else args.model
    logger.info(f"Model: {name}, {slimming.count_params(model):,} params, device: {device}")

    history = []
    phase = "sparse" if args.sparsity else "train"
    best_acc, best_epoch = train_phase(phase, model, args.epochs, args.lr, args.sparsity,
                                       args, loaders, idx_to_char, device, history)
    prune_info = None

    if args.prune:
        dense = model
        model, plan = slimming.prune(dense, args.prune, args.min_keep, args.round_to)
        model = model.to(device)
        plot_gamma_hist(dense.to("cpu"), plan, args.out_dir / "gamma_hist.png")
        logger.info("Pruned:\n" + slimming.summary(dense, model, plan))
        _, preds, labels = run_epoch(model, val_loader, device, idx_to_char, desc="  eval after pruning",
                                     label_length=args.label_length)
        acc_after_prune = accuracy(preds, labels)
        slimming.recalibrate_bn(model, calib_loader, device, args.recal_batches)
        _, preds, labels = run_epoch(model, val_loader, device, idx_to_char, desc="  eval after BN recal",
                                     label_length=args.label_length)
        acc_after_recal = accuracy(preds, labels)
        logger.info(f"Val acc: {best_acc:.2%} dense -> {acc_after_prune:.2%} right after pruning -> "
                    f"{acc_after_recal:.2%} after BN recalibration (before fine-tuning)")
        prune_info = {"ratio": args.prune, "sparsity": args.sparsity, "threshold": plan.threshold,
                      "dense_val_acc": best_acc, "val_acc_after_prune": acc_after_prune,
                      "val_acc_after_recalibration": acc_after_recal,
                      "dense_params": slimming.count_params(dense), "params": slimming.count_params(model)}
        best_acc, best_epoch = train_phase("finetune", model, args.finetune_epochs, args.finetune_lr, 0.0,
                                           args, loaders, idx_to_char, device, history)

    # Test set: evaluated exactly once, on the final model, after every choice is made.
    _, preds, labels = run_epoch(model, test_loader, device, idx_to_char, desc="  test",
                                 label_length=args.label_length)
    test_acc, test_char_acc = accuracy(preds, labels), char_accuracy(preds, labels)
    logger.info(f"Test acc {test_acc:.2%} (char {test_char_acc:.2%}) on {len(test_data)} held-out images")

    meta = {
        "charset": all_chars,
        "img_h": IMG_H,
        "img_w": IMG_W,
        "num_classes": num_classes,
        "preprocess": args.preprocess,
        "decoder": "ctc" if args.model == "resnet18" else "fixed",
        "label_length": args.label_length,
        "model": model_config(model),
        "best_val_acc": best_acc,
        "best_epoch": best_epoch,
        "test_acc": test_acc,
        "test_char_acc": test_char_acc,
        "split_seed": SPLIT_SEED,
        "params": slimming.count_params(model),
    }
    if prune_info:
        meta["prune"] = prune_info
    export(model, args.out_dir, meta)
    logger.info(f"Done. Val acc {best_acc:.2%}, test acc {test_acc:.2%}. "
                f"Curves: {args.out_dir / 'training_curves.png'}")


if __name__ == "__main__":
    main()
