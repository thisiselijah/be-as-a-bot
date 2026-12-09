"""Network Slimming (Liu et al., ICCV 2017) for ResNet18Transformer.

BatchNorm scale factors (gamma) act as channel importance:

1. Sparsity training: L1 on the prunable BNs' gammas, applied as a proximal
   step after each `optimizer.step()`: `prox_l1_(model, shrink)` soft-thresholds
   gamma <- sign(gamma) * max(|gamma| - shrink, 0). Unimportant channels' gammas
   reach exactly 0.

   Why not add lam * sign(gamma) to the gradient (the paper's SGD recipe)? With
   Adam the gradient is normalised per parameter, so the L1 term becomes a
   step of ~lr whatever lam is, applied to every gamma alike: measured here,
   lam = 1e-2 and lam = 1 shrank all gammas at the same rate and none reached 0.
   Decoupled from the optimizer (like AdamW's weight decay), shrink = lam * lr
   is a real knob: a channel the loss needs is pushed back by up to lr per step
   and survives while lam < 1; a channel it doesn't need drifts to 0.
2. Prune: `prune(model, ratio)` ranks every prunable channel by |gamma| across
   the whole network, removes the lowest `ratio` of them (keeping at least
   `min_keep` per layer) and returns a genuinely smaller ResNet18Transformer.
3. Recalibrate BatchNorm: `recalibrate_bn(small, loader, device)`. Removing
   channels changes what conv2 outputs, so bn2's running mean / var no longer
   fit; re-estimating them on training images (no gradient) recovers most of the
   accuracy at once (measured: 30% pruned, 57% -> 96% val acc).
4. Fine-tune the pruned model (normal training, no sparsity term).

Prunable = each BasicBlock's inner channels (conv1 out / bn1 / conv2 in).
Channels on the residual stream are left alone: a block's output must match its
shortcut, so they could only be pruned for a whole stage at once.
"""
import math
from dataclasses import dataclass

import torch

from captcha_model import ResNet18Transformer


def bn_l1_penalty(model: ResNet18Transformer) -> torch.Tensor:
    """sum(|gamma|) over the prunable BNs (for logging)."""
    return sum(bn.weight.abs().sum() for _, bn in model.prunable_bns())


def prunable_gammas(model: ResNet18Transformer) -> list:
    """The gamma parameters prox_l1_ acts on (own optimizer group during sparsity training)."""
    return [bn.weight for _, bn in model.prunable_bns()]


@torch.no_grad()
def prox_l1_(model: ResNet18Transformer, shrink: float) -> None:
    """Soft-threshold: gamma <- sign(gamma) * max(|gamma| - shrink, 0) on the prunable BNs."""
    if shrink <= 0:
        return
    for gamma in prunable_gammas(model):
        gamma.copy_(torch.sign(gamma) * (gamma.abs() - shrink).clamp_(min=0))


@dataclass
class PrunePlan:
    keep: list            # per block: sorted LongTensor of channel indices to keep
    threshold: float      # |gamma| at the global cut
    names: list           # prunable BN names, same order as keep

    @property
    def widths(self) -> list:
        return [len(k) for k in self.keep]


@torch.no_grad()
def plan_pruning(model: ResNet18Transformer, ratio: float, min_keep: float = 0.1, round_to: int = 1) -> PrunePlan:
    """Pick channels to keep.

    ratio:    fraction of all prunable channels to remove, ranked globally by |gamma|.
    min_keep: every layer keeps at least ceil(min_keep * width) channels (>= 1),
              its highest-|gamma| ones, so no layer is cut to nothing.
    round_to: round each kept width up to a multiple of this (e.g. 8 for SIMD),
              taking the next-highest channels.
    """
    if not 0 <= ratio < 1:
        raise ValueError("ratio must be in [0, 1)")
    named = model.prunable_bns()
    gammas = [bn.weight.detach().abs().float().cpu() for _, bn in named]
    flat = torch.cat(gammas)
    n_prune = int(len(flat) * ratio)
    # Value of the n_prune-th smallest |gamma|; channels strictly above it survive,
    # ties at the threshold are broken by global rank so exactly n_prune go.
    order = torch.argsort(flat, stable=True)
    pruned = torch.zeros(len(flat), dtype=torch.bool)
    pruned[order[:n_prune]] = True
    threshold = float(flat[order[n_prune - 1]]) if n_prune else 0.0

    keep, offset = [], 0
    for g in gammas:
        c = len(g)
        mask = ~pruned[offset:offset + c]
        offset += c
        floor = max(1, math.ceil(min_keep * c))
        want = max(int(mask.sum()), floor)
        want = min(c, math.ceil(want / round_to) * round_to)
        if want > int(mask.sum()):
            # Top-`want` by |gamma| (a superset of the globally kept ones).
            mask = torch.zeros(c, dtype=torch.bool)
            mask[torch.argsort(g, descending=True, stable=True)[:want]] = True
        keep.append(torch.nonzero(mask).flatten())
    return PrunePlan(keep=keep, threshold=threshold, names=[n for n, _ in named])


@torch.no_grad()
def apply_plan(model: ResNet18Transformer, plan: PrunePlan, compensate: bool = True) -> ResNet18Transformer:
    """Build the smaller model and copy weights into it.

    compensate: a removed channel with gamma ~ 0 still outputs relu(beta), a
    constant that conv2 turns into a per-output-channel offset. Fold that offset
    into bn2's running_mean so it isn't lost. (Exact away from the image border,
    where conv2's zero padding makes the constant's contribution smaller.)
    """
    cfg = model.config()
    cfg["block_widths"] = plan.widths
    small = ResNet18Transformer.from_config(cfg).to(next(model.parameters()).device)

    state = {k: v.clone() for k, v in model.state_dict().items()}
    for i, (blk, keep) in enumerate(zip(model.blocks(), plan.keep)):
        name = plan.names[i].rsplit(".", 1)[0]  # layerX.Y
        keep = keep.to(blk.conv1.weight.device)
        if compensate:
            dropped = torch.ones(blk.bn1.num_features, dtype=torch.bool, device=keep.device)
            dropped[keep] = False
            if dropped.any():
                const = torch.relu(blk.bn1.bias[dropped])                          # (n_dropped,)
                w2 = blk.conv2.weight[:, dropped].sum(dim=(2, 3))                    # (out, n_dropped)
                state[f"{name}.bn2.running_mean"] -= w2 @ const
        state[f"{name}.conv1.weight"] = blk.conv1.weight[keep].clone()
        for p in ("weight", "bias", "running_mean", "running_var"):
            state[f"{name}.bn1.{p}"] = getattr(blk.bn1, p)[keep].clone()
        state[f"{name}.conv2.weight"] = blk.conv2.weight[:, keep].clone()
    small.load_state_dict(state)
    return small.eval()


def prune(model: ResNet18Transformer, ratio: float, min_keep: float = 0.1, round_to: int = 1,
          compensate: bool = True) -> tuple:
    """plan_pruning + apply_plan. Returns (smaller model, plan)."""
    plan = plan_pruning(model, ratio, min_keep, round_to)
    return apply_plan(model, plan, compensate), plan


@torch.no_grad()
def recalibrate_bn(model: torch.nn.Module, loader, device, batches: int = 20) -> None:
    """Re-estimate every BatchNorm's running mean / var on `batches` batches of `loader`.

    Weights are unchanged. Only the BN layers run in train mode (dropout etc. stay
    off); momentum=None makes the estimate a plain average over the batches. Use
    un-augmented training images: they look like what the model sees at inference.
    Leaves the model in eval mode.
    """
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    momenta = [bn.momentum for bn in bns]
    model.eval()
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None
        bn.train()
    for i, (images, *_) in enumerate(loader):
        if i >= batches:
            break
        model(images.to(device))
    for bn, momentum in zip(bns, momenta):
        bn.momentum = momentum
    model.eval()


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def summary(before: ResNet18Transformer, after: ResNet18Transformer, plan: PrunePlan) -> str:
    lines = [f"global |gamma| threshold: {plan.threshold:.4g}"]
    for name, b, a in zip(plan.names, before.block_widths, after.block_widths):
        lines.append(f"  {name:12s} {b:4d} -> {a:4d}")
    pb, pa = count_params(before), count_params(after)
    lines.append(f"params: {pb:,} -> {pa:,} ({1 - pa / pb:.1%} fewer)")
    return "\n".join(lines)
