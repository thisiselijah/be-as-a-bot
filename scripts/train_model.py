"""Train the captcha model.

  uv run scripts/train_model.py                                    # ResNet18 + Transformer + CTC
  uv run scripts/train_model.py --sparsity 0.3 --prune 0.5         # Network Slimming:
                                                                   #   sparse training -> prune -> fine-tune
  uv run scripts/train_model.py --init runs/tf_dense --sparsity 0.3 \
      --prune 0.5 0.7 0.9 --out-dir runs/r18_sparse                 # one sparse run, three pruned models
  uv run scripts/train_model.py --from-sparse runs/r18_sparse --prune 0.8   # another ratio, no sparse training
  uv run scripts/train_model.py --init runs/tf_dense --rank 64 --out-dir runs/tf_r64   # low-rank encoder:
                                                                   #   SVD -> fine-tune (no training first)
  uv run scripts/train_model.py --inter-ctc 0.3 --out-dir runs/tf_ictc   # intermediate CTC
  uv run scripts/train_model.py --model crnn                       # original fixed-length CRNN
  uv run scripts/train_model.py --limit 300 --epochs 3 --out-dir runs/smoke   # quick smoke run

Outputs in --out-dir (default models/, which the extension and predict.py use):
  captcha_model.onnx / .safetensors   best weights of the last phase
  meta.json                           charset, preprocess, decoder, label_length, model config, scores
  split.json                          val / test images of this run (from the manifest; train = the rest)
  training_curves.png, history.json   refreshed every epoch
  gamma_hist.png                      |gamma| distribution at the pruning step
  checkpoint_<phase>.safetensors      best weights of each phase, saved as training goes

Network Slimming with several --prune ratios (or --from-sparse) puts each pruned
model in <out-dir>/p<ratio>/ (the files above); <out-dir> keeps the sparse phase:
  sparse.json                         its settings and which epoch each ratio selected
  checkpoint_sparse_p<ratio>.safetensors   per ratio: the epoch whose pruned model did best on val
  checkpoint_sparse_last.safetensors  the latest epoch
sparse.json and the checkpoints are written every epoch, so --from-sparse also
works on a sparse run that was interrupted.

--rank R factorizes the Transformer's Linears (qkv, proj, FFN) into two of rank R
(truncated SVD of the trained weights, see captcha_model.low_rank_copy), then
fine-tunes (--finetune-epochs, --finetune-lr). With pruning it happens right
after the BN recalibration, so one fine-tuning covers both. --init with --rank
and / or --prune but no --sparsity skips training: the --init model is
factorized / pruned as it is.

--inter-ctc W adds a CTC loss on every encoder layer but the last, read out through
the shared final LayerNorm + Linear (no new parameters): loss = (1 - W) * CTC(last
layer) + W * mean(CTC(earlier layers)). Each layer must then answer on its own and
later ones correct it; validation still scores the last layer only, and records
what each earlier exit would score (exit_val_acc, dotted in training_curves.png).

meta.json and the ONNX file are only written at the very end, so an interrupted
run never leaves a model and a meta.json that don't belong together.
"""
import argparse
import copy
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
from safetensors.torch import load_file, save_file  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from tqdm import tqdm  # noqa: E402

# Sibling modules in scripts/ (Python puts the script's directory on sys.path).
from captcha_dataset import CaptchaDataset, collate_fn  # noqa: E402
from captcha_manifest import DEFAULT_MANIFEST, load_samples, sha256_of, split_samples  # noqa: E402
from captcha_model import (  # noqa: E402
    CRNN, LowRankLinear, ResNet18Transformer, fixed_length_decode, load_imagenet_weights, low_rank_copy,
)
from captcha_decode import decode as decode_logits  # noqa: E402
from captcha_preprocess import DEFAULT_MODE, IMG_H, IMG_W, MODES  # noqa: E402
import slimming  # noqa: E402

# INFO for this script only: the ONNX exporter / optimizer log a lot at INFO.
logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("train")
logger.setLevel(logging.INFO)

# Parameters initialised from ImageNet: they get lr * --backbone-lr-mult.
BACKBONE_PREFIXES = ("conv1.", "bn1.", "layer1.", "layer2.", "layer3.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=("resnet18", "crnn"), default="resnet18")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                   help="dataset: labels and splits of the images (see captcha_manifest.py)")
    p.add_argument("--out-dir", type=Path, default=None, help="default: models/ (--from-sparse: SPARSE_DIR)")
    p.add_argument("--preprocess", choices=MODES, default=DEFAULT_MODE)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate of new layers")
    p.add_argument("--backbone-lr-mult", type=float, default=0.1,
                   help="pretrained backbone lr = lr * this (not crnn)")
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=15, help="early stopping (epochs without improvement); not in the sparse phase, which runs all --epochs")
    p.add_argument("--no-pretrained", action="store_true", help="random init instead of ImageNet (not crnn)")
    p.add_argument("--init", type=Path, metavar="MODEL_DIR",
                   help="start from a trained (dense) model of the same architecture instead of ImageNet, "
                        "e.g. to sparse-train it: much fewer epochs than from ImageNet")
    p.add_argument("--layers", type=int, default=2, help="transformer: encoder layers")
    p.add_argument("--heads", type=int, default=4, help="transformer: attention heads")
    p.add_argument("--ff-dim", type=int, default=512, help="transformer: feed-forward width")
    p.add_argument("--dropout", type=float, default=0.1, help="transformer: dropout")
    p.add_argument("--inter-ctc", type=float, default=0.0, metavar="W",
                   help="intermediate CTC: weight of the CTC losses on the earlier encoder layers' outputs "
                        "(shared head), e.g. 0.3; 0 = off")
    # Network Slimming (every model but crnn)
    p.add_argument("--sparsity", type=float, default=0.0,
                   help="L1 on prunable BN gammas in the first phase: after every step they shrink by "
                        "sparsity * lr (proximal, see slimming.py); keep < 1, e.g. 0.3 (73%% of channels at 0 "
                        "after 60 epochs). The log estimates how many epochs an unused gamma takes to reach 0")
    p.add_argument("--prune", type=float, nargs="+", default=[],
                   help="fraction(s) of prunable channels to remove; several: one sparse phase, "
                        "a pruned + fine-tuned model per ratio in <out-dir>/p<ratio>/")
    p.add_argument("--from-sparse", type=Path, metavar="SPARSE_DIR",
                   help="skip training: prune the checkpoints of an earlier --sparsity run at --prune "
                        "(each ratio takes the checkpoint whose pruned model does best on val), fine-tune, "
                        "write <SPARSE_DIR>/p<ratio>/ (or <out-dir>/p<ratio>/)")
    p.add_argument("--min-keep", type=float, default=0.1, help="each layer keeps at least this fraction")
    p.add_argument("--round-to", type=int, default=1, help="round kept widths up to a multiple of this")
    p.add_argument("--recal-batches", type=int, default=20,
                   help="batches of training images used to recalibrate BatchNorm after pruning")
    p.add_argument("--rank", type=int, default=None,
                   help="factorize every Transformer Linear W (m x n) into two of this rank where that "
                        "takes fewer parameters (rank * (m + n) < m * n; 256 x 256: rank < 128), "
                        "SVD-initialised, then fine-tune")
    p.add_argument("--finetune-epochs", type=int, default=50)
    p.add_argument("--finetune-lr", type=float, default=None, help="default: lr / 10")
    # misc
    p.add_argument("--seed", type=int, default=0, help="weight init / augmentation / batch order")
    p.add_argument("--limit", type=int, default=0, help="use only the first N images (smoke tests)")
    p.add_argument("--device", default=None, help="default: mps > cuda > cpu")
    args = p.parse_args()
    if args.model == "crnn" and (args.sparsity or args.prune or args.init or args.rank):
        p.error("--sparsity / --prune / --init / --rank don't work with --model crnn")
    if args.rank is not None and args.rank < 1:
        p.error("--rank must be >= 1")
    if not 0 <= args.inter_ctc < 1:
        p.error("--inter-ctc must be in [0, 1)")
    if args.inter_ctc and (args.model == "crnn" or args.layers < 2):
        p.error("--inter-ctc needs the Transformer model with --layers 2 or more")
    if args.sparsity and not args.prune:
        p.error("--sparsity needs --prune: the sparse phase picks its epochs by accuracy after pruning")
    if any(not 0 < r < 1 for r in args.prune):
        p.error("--prune ratios must be in (0, 1)")
    args.prune = sorted(set(args.prune))
    if args.from_sparse:
        if not args.prune:
            p.error("--from-sparse needs --prune")
        if args.sparsity or args.init:
            p.error("--from-sparse doesn't train: no --sparsity / --init")
        if not (args.from_sparse / "sparse.json").exists():
            p.error(f"{args.from_sparse / 'sparse.json'} not found: not a --sparsity run")
    if args.out_dir is None:
        args.out_dir = args.from_sparse or Path("models")
    if args.finetune_lr is None:
        args.finetune_lr = args.lr / 10
    return args


# --- model helpers ---------------------------------------------------------------

def build_model(args, num_classes):
    if args.model == "crnn":
        return CRNN(num_classes=num_classes, img_h=IMG_H)
    model = ResNet18Transformer(num_classes, layers=args.layers, heads=args.heads,
                                ff_dim=args.ff_dim, dropout=args.dropout)
    if not args.no_pretrained and not args.init:
        load_imagenet_weights(model)
        logger.info("Initialised conv1..layer3 from ImageNet ResNet-18")
    return model


def model_config(model) -> dict:
    if isinstance(model, ResNet18Transformer):
        return model.config()
    return {"arch": "crnn", "num_classes": model.num_classes}


def make_optimizer(model, lr, args, sparse=False):
    """resnet18: the pretrained backbone gets a smaller lr than the new head.

    sparse: the prunable BN gammas get their own group at the head lr and no weight
    decay; prox_l1_ shrinks them by sparsity * that lr per step. At the backbone lr
    (1e-4) unneeded gammas would take hundreds of epochs to reach 0.
    """
    if isinstance(model, ResNet18Transformer):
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


def ctc_loss(preds, targets, lengths):
    log_probs = preds.log_softmax(2).permute(1, 0, 2)  # (T, B, C)
    input_lengths = torch.full((preds.size(0),), preds.size(1), dtype=torch.long)
    return nn.functional.ctc_loss(log_probs, targets, input_lengths, lengths.cpu(), blank=0, zero_infinity=True)


def loss_fn(model, preds, targets, lengths):
    """CTC for ResNet18Transformer (T steps), cross-entropy per position for CRNN (4 steps)."""
    if isinstance(model, ResNet18Transformer):
        return ctc_loss(preds, targets, lengths)
    return nn.functional.cross_entropy(preds.reshape(-1, preds.size(-1)), targets)


def uses_exits(model) -> bool:
    return isinstance(model, ResNet18Transformer) and model.layers > 1


def decode(model, preds, idx_to_char, label_length=None):
    """Same decoding as inference (captcha_decode.py), so val acc = what the extension gets."""
    if isinstance(model, ResNet18Transformer):
        charset = [idx_to_char[i] for i in range(1, len(idx_to_char) + 1)]
        return decode_logits(preds.float().numpy(), charset, "ctc", label_length)
    return fixed_length_decode(preds, idx_to_char)


def state_to_cpu(model):
    return {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}


# --- training --------------------------------------------------------------------

def run_epoch(model, loader, device, idx_to_char, optimizer=None, sparsity=0.0, desc="", label_length=None,
              inter_ctc=0.0, exits=None):
    """One pass. With an optimizer: train; without: evaluate. Returns (loss, decoded, labels).

    inter_ctc (training): loss = (1 - w) * CTC(last layer) + w * mean(CTC(earlier layers)).
    exits (evaluation, a dict): filled with {layer number: decoded} of every earlier encoder
    layer's own readout. The returned loss / decoded are always the last layer's.
    """
    train = optimizer is not None
    model.train(train)
    total, n = 0.0, 0
    decoded, labels = [], []
    want_exits = uses_exits(model) and ((train and inter_ctc > 0) or (not train and exits is not None))
    bar = tqdm(loader, desc=desc, leave=False, unit="batch", dynamic_ncols=True)
    with torch.set_grad_enabled(train):
        for images, targets, lengths in bar:
            images, targets = images.to(device), targets.to(device)
            if want_exits:
                outs = model(images, intermediate=True)
                preds = outs[-1]
                loss = loss_fn(model, preds, targets, lengths)
                if train:
                    inter = torch.stack([ctc_loss(o, targets, lengths) for o in outs[:-1]]).mean()
                    loss = (1 - inter_ctc) * loss + inter_ctc * inter
                else:
                    for i, o in enumerate(outs[:-1], start=1):
                        exits.setdefault(i, []).extend(decode(model, o.detach().cpu(), idx_to_char, label_length))
            else:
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


def ratio_tag(ratio: float) -> str:
    return f"p{ratio:g}"


def prune_and_recalibrate(model, ratio, args, calib_loader, device):
    """The pruned model the run would continue with: prune `ratio`, then recalibrate BN."""
    small, plan = slimming.prune(model, ratio, args.min_keep, args.round_to)
    small = small.to(device)
    slimming.recalibrate_bn(small, calib_loader, device, args.recal_batches)
    return small, plan


def pruned_score(model, ratio, args, loaders, idx_to_char, device, desc):
    """(val accuracy, val loss) of the model pruned at `ratio` + BN recalibration. Higher accuracy is
    better; on equal accuracy lower loss (accuracy alone ties, e.g. at 0% for every early epoch)."""
    _, val_loader, calib_loader = loaders
    small, _ = prune_and_recalibrate(model, ratio, args, calib_loader, device)
    loss, preds, labels = run_epoch(small, val_loader, device, idx_to_char, desc=desc,
                                    label_length=args.label_length)
    return accuracy(preds, labels), loss


def better(a: dict, b: dict | None) -> bool:
    return b is None or (a["pruned_val_acc"], -a["pruned_val_loss"]) > (b["pruned_val_acc"], -b["pruned_val_loss"])


def log_sparsity_pace(model, sparsity, lr, steps_per_epoch, epochs):
    """How fast prox_l1_ alone would take a typical gamma to 0, so a too weak --sparsity shows up front."""
    gammas = torch.cat([bn.weight.detach().abs().flatten() for _, bn in model.prunable_bns()])
    median = float(gammas.median())
    per_epoch = sparsity * lr * steps_per_epoch
    to_zero = median / per_epoch
    logger.info(f"Sparsity: median |gamma| {median:.3f}, shrunk by {per_epoch:.4f} per epoch: "
                f"an unused gamma reaches 0 after ~{to_zero:.0f} epochs (--epochs {epochs})")
    if to_zero > epochs / 2:
        logger.warning(f"--sparsity {sparsity:g} is weak for these gammas: few channels will reach 0 within "
                       f"--epochs {epochs}, so pruning cuts used ones. Try --sparsity "
                       f"{min(0.9, sparsity * to_zero / (epochs / 3)):.2g} or more epochs")


def train_phase(name, model, epochs, lr, sparsity, args, loaders, idx_to_char, device, history, out_dir):
    """Train with early stopping.

    Normal phases select and early-stop on (val accuracy, then lower val loss): once
    val accuracy saturates (e.g. 100%), accuracy alone would keep the first epoch that
    reached it, however unsettled, and stop --patience epochs later. The selected
    weights are loaded into `model` and (val acc, epoch) returned. The lr schedule
    (ReduceLROnPlateau) still follows val accuracy alone, as before.

    Sparsity phase (sparsity > 0): every epoch, each --prune ratio is tried (prune,
    BN recalibration, val accuracy and loss). Per ratio, the best epoch so far is saved
    as checkpoint_sparse_p<ratio>.safetensors; dense val accuracy is the wrong target
    there (it is highest in the early, barely sparse epochs). Always runs all `epochs`
    (no early stopping): a high ratio prunes to ~0% val accuracy until the L1 has
    driven enough gammas to 0, which takes tens of epochs, so "no improvement for
    --patience epochs" would stop it before it starts working. The lr stays constant: ReduceLROnPlateau
    would also slow down how fast unneeded gammas reach 0. `model` keeps the last
    epoch's weights; returns {ratio: selection} as written to sparse.json.
    """
    sparse = sparsity > 0
    train_loader, val_loader, calib_loader = loaders
    optimizer = make_optimizer(model, lr, args, sparse=sparse)
    scheduler = None if sparse else optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                                                          patience=5)
    best_acc, best_loss, best_epoch, best_state, stale = -1.0, float("inf"), 0, None, 0
    selected = {}                        # sparse: ratio -> selection
    ckpt = out_dir / f"checkpoint_{name}.safetensors"
    start_epoch = history[-1]["epoch"] if history else 0
    if sparse:
        log_sparsity_pace(model, sparsity, lr, len(train_loader), epochs)

    epoch_bar = tqdm(range(1, epochs + 1), desc=f"{name:>8}", unit="epoch", dynamic_ncols=True)
    for epoch in epoch_bar:
        t0 = time.time()
        train_loss, _, _ = run_epoch(model, train_loader, device, idx_to_char, optimizer, sparsity,
                                     desc=f"  epoch {epoch} train", inter_ctc=args.inter_ctc)
        exits = {}
        val_loss, preds, labels = run_epoch(model, val_loader, device, idx_to_char, desc=f"  epoch {epoch} val",
                                            label_length=args.label_length, exits=exits)
        val_acc, char_acc = accuracy(preds, labels), char_accuracy(preds, labels)
        record = {
            "phase": name, "epoch": start_epoch + epoch, "phase_epoch": epoch,
            "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc, "val_char_acc": char_acc,
            "lr": {g["name"]: g["lr"] for g in optimizer.param_groups}, "seconds": 0.0,
        }
        if exits:  # what the model would score stopping after layer k (k < last)
            record["exit_val_acc"] = {str(k): accuracy(d, labels) for k, d in exits.items()}
        if sparse:
            record["pruned"], improved_ratios = {}, []
            for r in args.prune:
                acc, loss = pruned_score(model, r, args, loaders, idx_to_char, device,
                                         desc=f"  epoch {epoch} val pruned {r:g}")
                record["pruned"][f"{r:g}"] = {"acc": acc, "loss": loss}
                cand = {"epoch": start_epoch + epoch, "pruned_val_acc": acc, "pruned_val_loss": loss,
                        "dense_val_acc": val_acc, "checkpoint": f"checkpoint_sparse_{ratio_tag(r)}.safetensors"}
                if better(cand, selected.get(r)):
                    selected[r] = cand
                    improved_ratios.append(r)
            state = state_to_cpu(model)
            for r in improved_ratios:
                save_file(state, out_dir / selected[r]["checkpoint"])
            save_file(state, out_dir / "checkpoint_sparse_last.safetensors")
            write_sparse_json(out_dir, model, args, sparsity, lr, selected, record)
            improved = bool(improved_ratios)  # never stops early, see the docstring
        else:
            scheduler.step(val_acc)
            improved = (val_acc, -val_loss) > (best_acc, -best_loss)
            if improved:
                best_acc, best_loss, best_epoch, stale = val_acc, val_loss, epoch, 0
                best_state = state_to_cpu(model)
                save_file(best_state, ckpt)
            else:
                stale += 1

        record["seconds"] = time.time() - t0
        if isinstance(model, ResNet18Transformer):
            record["gamma_l1"] = float(slimming.bn_l1_penalty(model).detach())
        history.append(record)
        (out_dir / "history.json").write_text(json.dumps(history, indent=1))
        plot_curves(history, out_dir / "training_curves.png")

        lrs = record["lr"]
        main_lr = lrs.get("head", lrs.get("all"))
        if sparse:
            pruned = " | pruned " + " ".join(f"{k} {v['acc']:.1%}" for k, v in record["pruned"].items())
            epoch_bar.set_postfix(loss=f"{train_loss:.3f}", val_acc=f"{val_acc:.2%}", lr=f"{main_lr:.1e}")
        else:
            pruned = ""
            epoch_bar.set_postfix(loss=f"{train_loss:.3f}", val_acc=f"{val_acc:.2%}",
                                  best=f"{best_acc:.2%}", lr=f"{main_lr:.1e}")
        exit_note = "".join(f" | after layer {k} {v:.2%}" for k, v in record.get("exit_val_acc", {}).items())
        tqdm.write(f"[{name}] epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} | "
                   f"acc {val_acc:.2%} (char {char_acc:.2%}){exit_note}{pruned} | lr {main_lr:.1e}"
                   f"{'  *best' if improved else ''}")
        if stale >= args.patience:
            tqdm.write(f"[{name}] early stopping: no improvement for {args.patience} epochs")
            break
    epoch_bar.close()

    if sparse:
        for r, sel in selected.items():
            logger.info(f"[{name}] prune {r:g}: epoch {sel['epoch']}, val acc after pruning "
                        f"{sel['pruned_val_acc']:.2%} (dense {sel['dense_val_acc']:.2%})")
        return selected
    model.load_state_dict(best_state)
    logger.info(f"[{name}] best val acc {best_acc:.2%} (loss {best_loss:.4f}) at epoch {best_epoch}")
    return best_acc, best_epoch


def write_sparse_json(out_dir, model, args, sparsity, lr, selected, last_record):
    """What --from-sparse needs to continue from this sparse run."""
    (out_dir / "sparse.json").write_text(json.dumps({
        "model": model_config(model),
        "preprocess": args.preprocess,
        "manifest_sha256": sha256_of(args.manifest),
        "init": str(args.init) if args.init else None,
        "sparsity": sparsity,
        "lr": lr,
        "epochs_run": last_record["phase_epoch"],
        "selected": {f"{r:g}": sel for r, sel in selected.items()},
        "last": {"epoch": last_record["epoch"], "dense_val_acc": last_record["val_acc"],
                 "checkpoint": "checkpoint_sparse_last.safetensors"},
    }, indent=1))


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
    for k in sorted({k for h in history for k in h.get("exit_val_acc", {})}, key=int):
        ax_acc.plot(ep, [h.get("exit_val_acc", {}).get(k, np.nan) for h in history], ":",
                    label=f"stopping after layer {k}")
    ratios = sorted({k for h in history for k in h.get("pruned", {})}, key=float)
    for k in ratios:
        line, = ax_acc.plot(ep, [h.get("pruned", {}).get(k, {}).get("acc", np.nan) for h in history], "--",
                            label=f"pruned {k} + BN recal")
        if history[-1]["phase"] == "sparse":  # the epoch each ratio selected (as train_phase does)
            cands = [(h["pruned"][k]["acc"], -h["pruned"][k]["loss"], -h["epoch"]) for h in history
                     if k in h.get("pruned", {})]
            a, _, e = max(cands)
            ax_acc.scatter([-e], [a], color=line.get_color(), zorder=3, label=f"selected for {k}: {a:.1%}")
    phase = history[-1]["phase"]
    if phase != "sparse":  # the epoch the current phase selected
        cands = [(h["val_acc"], -h["val_loss"], -h["epoch"]) for h in history if h["phase"] == phase]
        score, _, best_ep = max(cands)
        ax_acc.scatter([-best_ep], [score], color="red", zorder=3, label=f"selected {score:.2%}")
    ax_acc.set(title="Validation accuracy", xlabel="epoch", ylim=(0, 1))
    ax_acc.legend(loc="lower right", fontsize="small")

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
        # TorchScript exporter: dynamic batch works for both models; the dynamo
        # exporter baked batch = 1 into reshapes.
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

class Run:
    """Data, loaders and device of this invocation, shared by every phase and pruned model."""

    def __init__(self, args):
        self.args = args
        if not args.manifest.exists():
            raise SystemExit(f"{args.manifest} not found (see --manifest, captcha_manifest.py)")
        data, self.all_chars = load_samples(args.manifest)
        if args.limit:
            data = data[:args.limit]
        if not data:
            raise SystemExit(f"No images in {args.manifest}")
        self.num_classes = len(self.all_chars) + 1  # index 0 = blank (CTC) / unused (CRNN)
        logger.info(f"Loaded {len(data)} images. Classes: {self.num_classes} ({''.join(self.all_chars)})")
        # Every label the same length (4 letters): CTC decoding may assume it (captcha_decode.py).
        lengths = {len(s.label) for s in data}
        args.label_length = lengths.pop() if len(lengths) == 1 and args.model != "crnn" else None
        if args.label_length:
            logger.info(f"All labels have {args.label_length} letters: decoding to exactly that many")

        # As the manifest assigns them: fixed per image, independent of --seed.
        train_data, val_data, test_data = split_samples(data)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        # What this run trained on: quantize_model.py --eval warns if the manifest's splits changed since.
        self.split_json = json.dumps(
            {"manifest": str(args.manifest), "manifest_sha256": sha256_of(args.manifest),
             "counts": {"train": len(train_data), "val": len(val_data), "test": len(test_data)},
             "val_files": sorted(s.path.name for s in val_data),
             "test_files": sorted(s.path.name for s in test_data)}, indent=1)
        (args.out_dir / "split.json").write_text(self.split_json)
        logger.info(f"Split: {len(train_data)} train / {len(val_data)} val / {len(test_data)} test "
                    f"({args.manifest}), preprocess: {args.preprocess}")
        self.n_test = len(test_data)

        def loader(samples, augment, shuffle):
            # num_workers=0: avoids multiprocessing fork deadlocks with OpenCV on macOS.
            return DataLoader(CaptchaDataset(samples, self.all_chars, transform=augment, mode=args.preprocess),
                              batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate_fn, num_workers=0)
        # BN recalibration after pruning: training images without augmentation.
        self.loaders = (loader(train_data, True, True), loader(val_data, False, False),
                        loader(train_data, False, True))  # the test set is not passed to training
        self.test_loader = loader(test_data, False, False)
        self.idx_to_char = {i + 1: c for i, c in enumerate(self.all_chars)}
        self.device = torch.device(args.device or ("mps" if torch.backends.mps.is_available()
                                                   else "cuda" if torch.cuda.is_available() else "cpu"))

    def phase(self, name, model, epochs, lr, sparsity, history, out_dir):
        return train_phase(name, model, epochs, lr, sparsity, self.args, self.loaders, self.idx_to_char,
                           self.device, history, out_dir)

    def pruned_out_dir(self, ratio):
        """One --prune ratio of a normal run: straight into --out-dir; otherwise a subfolder per ratio."""
        args = self.args
        if len(args.prune) == 1 and not args.from_sparse:
            return args.out_dir
        out = args.out_dir / ratio_tag(ratio)
        out.mkdir(parents=True, exist_ok=True)
        (out / "split.json").write_text(self.split_json)
        return out


def finish(model, run, out_dir, best_acc, best_epoch, prune_info, lowrank_info=None):
    """Test set: evaluated exactly once, on the final model, after every choice is made. Then export."""
    args = run.args
    _, preds, labels = run_epoch(model, run.test_loader, run.device, run.idx_to_char, desc="  test",
                                 label_length=args.label_length)
    test_acc, test_char_acc = accuracy(preds, labels), char_accuracy(preds, labels)
    logger.info(f"Test acc {test_acc:.2%} (char {test_char_acc:.2%}) on {run.n_test} held-out images")
    meta = {
        "charset": run.all_chars,
        "img_h": IMG_H,
        "img_w": IMG_W,
        "num_classes": run.num_classes,
        "preprocess": args.preprocess,
        "decoder": "ctc" if args.model != "crnn" else "fixed",
        "label_length": args.label_length,
        "model": model_config(model),
        "best_val_acc": best_acc,
        "best_epoch": best_epoch,
        "test_acc": test_acc,
        "test_char_acc": test_char_acc,
        "manifest_sha256": sha256_of(args.manifest),
        "params": slimming.count_params(model),
    }
    if prune_info:
        meta["prune"] = prune_info
    if lowrank_info:
        meta["lowrank"] = lowrank_info
    if args.inter_ctc:
        meta["inter_ctc"] = args.inter_ctc
    if uses_exits(model):  # val accuracy of each earlier exit of the final model
        exits = {}
        _, _, labels = run_epoch(model, run.loaders[1], run.device, run.idx_to_char, desc="  val exits",
                                 label_length=args.label_length, exits=exits)
        meta["exit_val_acc"] = {str(k): accuracy(d, labels) for k, d in exits.items()}
    export(model, out_dir, meta)
    logger.info(f"Done. Val acc {best_acc:.2%}, test acc {test_acc:.2%}. "
                f"Curves: {out_dir / 'training_curves.png'}")


def val_score(model, run, desc):
    loss, preds, labels = run_epoch(model, run.loaders[1], run.device, run.idx_to_char, desc=desc,
                                    label_length=run.args.label_length)
    return accuracy(preds, labels), loss


def factorize(model, run):
    """--rank: the model with a low-rank encoder (truncated SVD), and what that did on val."""
    rank = run.args.rank
    before_acc, before_loss = val_score(model, run, "  eval before factorizing")
    small = low_rank_copy(model, rank).to(run.device)
    after_acc, after_loss = val_score(small, run, f"  eval at rank {rank}")
    factorized = [n for n, m in small.named_modules() if isinstance(m, LowRankLinear)]
    params_before, params_after = slimming.count_params(model), slimming.count_params(small)
    logger.info(f"Rank {rank}: {len(factorized)} Linears factorized, params {params_before:,} -> {params_after:,}; "
                f"val acc {before_acc:.2%} -> {after_acc:.2%}, loss {before_loss:.4f} -> {after_loss:.4f} "
                f"(before fine-tuning)")
    return small, {"rank": rank, "factorized": factorized, "params_before": params_before,
                   "params": params_after, "val_acc_before": before_acc, "val_acc_after_svd": after_acc,
                   "val_loss_before": before_loss, "val_loss_after_svd": after_loss}


def prune_and_finetune(dense, ratio, origin, run, out_dir, history):
    """Prune `dense` (sparse-trained or dense-trained weights) at `ratio`, recalibrate BN,
    fine-tune, and write a finished model into out_dir. origin: where `dense` came from."""
    args, device = run.args, run.device
    dense = dense.to(device).eval()
    model, plan = slimming.prune(dense, ratio, args.min_keep, args.round_to)
    model = model.to(device)
    plot_gamma_hist(dense.to("cpu"), plan, out_dir / "gamma_hist.png")
    logger.info(f"Pruned {ratio:g}:\n" + slimming.summary(dense, model, plan))
    _, val_loader, calib_loader = run.loaders
    _, preds, labels = run_epoch(model, val_loader, device, run.idx_to_char, desc="  eval after pruning",
                                 label_length=args.label_length)
    acc_after_prune = accuracy(preds, labels)
    slimming.recalibrate_bn(model, calib_loader, device, args.recal_batches)
    _, preds, labels = run_epoch(model, val_loader, device, run.idx_to_char, desc="  eval after BN recal",
                                 label_length=args.label_length)
    acc_after_recal = accuracy(preds, labels)
    logger.info(f"Val acc: {origin['dense_val_acc']:.2%} dense -> {acc_after_prune:.2%} right after pruning -> "
                f"{acc_after_recal:.2%} after BN recalibration (before fine-tuning)")
    prune_info = {"ratio": ratio, "threshold": plan.threshold, **origin,
                  "val_acc_after_prune": acc_after_prune, "val_acc_after_recalibration": acc_after_recal,
                  "dense_params": slimming.count_params(dense), "params": slimming.count_params(model)}
    lowrank_info = None
    if args.rank:
        model, lowrank_info = factorize(model, run)
    best_acc, best_epoch = run.phase("finetune", model, args.finetune_epochs, args.finetune_lr, 0.0,
                                     history, out_dir)
    finish(model, run, out_dir, best_acc, best_epoch, prune_info, lowrank_info)


def load_init(model, init_dir: Path) -> None:
    meta = json.loads((init_dir / "meta.json").read_text())
    if meta.get("model") != model_config(model):
        raise SystemExit(f"--init {init_dir}: its model {meta.get('model')} is not the one being built "
                         f"{model_config(model)} (same --model / --layers / ...; a dense, full-rank model, "
                         f"not a pruned or factorized one)")
    model.load_state_dict(load_file(init_dir / "captcha_model.safetensors"))
    logger.info(f"Initialised the whole model from {init_dir} (val acc {meta.get('best_val_acc', 0):.2%})")


def from_sparse(run):
    """--from-sparse: prune an earlier sparse run's checkpoints at each --prune ratio."""
    args, sparse_dir = run.args, run.args.from_sparse
    info = json.loads((sparse_dir / "sparse.json").read_text())
    if info["manifest_sha256"] != sha256_of(args.manifest):
        logger.warning(f"{args.manifest} changed since the sparse run: its val / test images may differ")
    history = json.loads((sparse_dir / "history.json").read_text())
    history = [h for h in history if h["phase"] == "sparse"]
    # Every saved epoch: the per-ratio bests of the sparse run and its last epoch.
    origins = {sel["checkpoint"]: sel for sel in info["selected"].values()}
    origins[info["last"]["checkpoint"]] = info["last"]
    for ratio in args.prune:
        best = None
        for name, origin in sorted(origins.items(), key=lambda kv: kv[1]["epoch"]):
            model = ResNet18Transformer.from_config(info["model"]).to(run.device)
            model.load_state_dict(load_file(sparse_dir / name))
            acc, loss = pruned_score(model, ratio, args, run.loaders, run.idx_to_char, run.device,
                                     desc=f"  {name} pruned {ratio:g}")
            cand = {"epoch": origin["epoch"], "pruned_val_acc": acc, "pruned_val_loss": loss,
                    "dense_val_acc": origin["dense_val_acc"], "checkpoint": name}
            logger.info(f"prune {ratio:g}, sparse epoch {origin['epoch']:3d} ({name}): val acc {acc:.2%}, "
                        f"loss {loss:.4f}")
            if better(cand, best):
                best, best_model = cand, model
        logger.info(f"prune {ratio:g}: continuing from sparse epoch {best['epoch']}")
        origin = {"sparsity": info["sparsity"], "sparse_epoch": best["epoch"], "sparse_dir": str(sparse_dir),
                  "dense_val_acc": best["dense_val_acc"]}
        prune_and_finetune(best_model, ratio, origin, run, run.pruned_out_dir(ratio), list(history))


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.from_sparse:
        info = json.loads((args.from_sparse / "sparse.json").read_text())
        args.preprocess = info["preprocess"]   # the sparse run's, whatever --preprocess says
        args.model = "sparse"                  # anything but crnn; the model comes from sparse.json
        return from_sparse(Run(args))

    run = Run(args)
    model = build_model(args, run.num_classes)
    if args.init:
        load_init(model, args.init)
    model = model.to(run.device)
    name = "resnet18 + transformer" if args.model == "resnet18" else args.model
    logger.info(f"Model: {name}, {slimming.count_params(model):,} params, device: {run.device}")

    history = []
    if args.sparsity:
        selected = run.phase("sparse", model, args.epochs, args.lr, args.sparsity, history, args.out_dir)
        for ratio in args.prune:
            sel = selected[ratio]
            model.load_state_dict(load_file(args.out_dir / sel["checkpoint"]))
            logger.info(f"prune {ratio:g}: from sparse epoch {sel['epoch']}")
            origin = {"sparsity": args.sparsity, "sparse_epoch": sel["epoch"], "dense_val_acc": sel["dense_val_acc"]}
            prune_and_finetune(copy.deepcopy(model), ratio, origin, run, run.pruned_out_dir(ratio), list(history))
        return

    if args.init and (args.prune or args.rank):
        # The --init model is already trained: prune / factorize it as it is.
        best_acc, _ = val_score(model, run, "  eval --init model")
        best_epoch = 0
        logger.info(f"--init {args.init}: no training phase (val acc {best_acc:.2%})")
    else:
        best_acc, best_epoch = run.phase("train", model, args.epochs, args.lr, 0.0, history, args.out_dir)
    if not args.prune:
        lowrank_info = None
        if args.rank:
            model, lowrank_info = factorize(model, run)
            best_acc, best_epoch = run.phase("finetune", model, args.finetune_epochs, args.finetune_lr, 0.0,
                                             history, args.out_dir)
        return finish(model, run, args.out_dir, best_acc, best_epoch, None, lowrank_info)
    for ratio in args.prune:  # pruning a densely trained model, without sparse training
        origin = {"sparsity": 0.0, "sparse_epoch": best_epoch, "dense_val_acc": best_acc}
        prune_and_finetune(copy.deepcopy(model), ratio, origin, run, run.pruned_out_dir(ratio), list(history))


if __name__ == "__main__":
    main()
