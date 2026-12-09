"""Captcha recognition models.

CRNN                 the original model: CNN + one linear head per position (4 letters).
ResNet18Transformer  ImageNet-pretrained ResNet-18 (truncated) + Transformer encoder + CTC.
                     The backbone's block widths can be pruned with Network Slimming
                     (slimming.py); the encoder's Linear layers can be factorized to a
                     lower rank (`rank`, low_rank_copy).
"""
import math

import torch
import torch.nn as nn


class CRNN(nn.Module):
    def __init__(self, num_classes, img_h=64):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), # 32x80

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), # 16x40

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, (2, 2)), # 8x20

            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)), # 4x20

            nn.Conv2d(512, 512, kernel_size=2, padding=0), # 3x19
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25)
        )

        self.num_classes = num_classes
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(29184, 4 * num_classes)

    def forward(self, x):
        conv = self.cnn(x)           # (b, 512, 3, 19)
        flat = conv.view(conv.size(0), -1)  # (b, 29184)
        flat = self.dropout(flat)
        out = self.fc(flat)          # (b, 4 * num_classes)
        out = out.view(-1, 4, self.num_classes) # (b, 4, num_classes)
        return out


def fixed_length_decode(preds, idx_to_char):
    preds = torch.argmax(preds, dim=-1)

    decoded = []
    for pred_seq in preds:
        pred_txt = "".join([idx_to_char.get(idx.item(), "") for idx in pred_seq])
        decoded.append(pred_txt)
    return decoded


# ---------------------------------------------------------------------------
# ResNet-18 (truncated) + Transformer encoder + CTC, prunable with Network Slimming.
#
#   input 1x64x160 gray in [0, 1]
#   -> ImageNet normalisation (inside the model, so callers feed raw [0, 1])
#   -> conv1 7x7/2 + bn + relu + maxpool 3x3/2   64 x 16 x 40
#   -> layer1 (2 BasicBlocks)                     64 x 16 x 40
#   -> layer2 (stride 2)                         128 x  8 x 20
#   -> layer3 (stride (2, 1): height only)       256 x  4 x 20
#   -> mean over height -> 20 time steps x 256
#   -> + learned positions -> Transformer encoder (self-attention over the 20 steps)
#   -> LayerNorm -> Linear -> (B, 20, num_classes) logits, index 0 = CTC blank
#
# Parameter names match torchvision's resnet18, so ImageNet weights load as-is
# (layer4 / avgpool / fc are dropped). Each BasicBlock's inner width (conv1 out
# = bn1 = conv2 in) is a constructor argument: that is the channel dimension
# Network Slimming prunes (see slimming.py). Widths on the residual stream are
# fixed, because every block of a stage would have to agree on them.
# ---------------------------------------------------------------------------

RESNET18_STAGES = ((64, 1), (128, 2), (256, (2, 1)))  # (output width, first-block stride)
BLOCKS_PER_STAGE = 2
DEFAULT_BLOCK_WIDTHS = tuple(w for w, _ in RESNET18_STAGES for _ in range(BLOCKS_PER_STAGE))
# ImageNet RGB mean / std averaged over channels: the gray input is fed to a
# conv1 whose RGB filters were summed, which is exact for R = G = B = gray.
GRAY_MEAN, GRAY_STD = 0.449, 0.226


class BasicBlock(nn.Module):
    """torchvision's BasicBlock, with a configurable inner width `mid_ch`."""

    def __init__(self, in_ch, mid_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, mid_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(mid_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class LowRankLinear(nn.Module):
    """y = b(a(x)): a Linear in -> out factorized through `rank` (a: in -> rank, no bias;
    b: rank -> out). Exports as two MatMuls."""

    def __init__(self, in_features, out_features, rank, bias=True):
        super().__init__()
        self.in_features, self.out_features, self.rank = in_features, out_features, rank
        self.a = nn.Linear(in_features, rank, bias=False)
        self.b = nn.Linear(rank, out_features, bias=bias)

    def forward(self, x):
        return self.b(self.a(x))


def make_linear(in_features, out_features, rank=None):
    """nn.Linear, or LowRankLinear where rank `rank` takes fewer parameters (rank * (in + out) < in * out)."""
    if rank and rank * (in_features + out_features) < in_features * out_features:
        return LowRankLinear(in_features, out_features, rank)
    return nn.Linear(in_features, out_features)


class TransformerLayer(nn.Module):
    """Pre-LN Transformer encoder layer: x + MHSA(LN(x)), then x + FFN(LN(x)).

    Attention is written out with matmul / softmax (not nn.MultiheadAttention or
    scaled_dot_product_attention), so the ONNX export is plain MatMul / Softmax
    that onnxruntime-web runs and int8-quantizes without special kernels.
    """

    def __init__(self, dim, heads, ff_dim, dropout, rank=None):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} is not divisible by heads {heads}")
        self.heads = heads
        self.scale = 1 / math.sqrt(dim // heads)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = make_linear(dim, 3 * dim, rank)
        self.proj = make_linear(dim, dim, rank)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(make_linear(dim, ff_dim, rank), nn.GELU(), nn.Dropout(dropout),
                                make_linear(ff_dim, dim, rank))
        self.attn_drop = nn.Dropout(dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                   # (B, T, D)
        b, t, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)                # each (B, H, T, D/H)
        attn = self.attn_drop(((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1))
        y = (attn @ v).transpose(1, 2).reshape(b, t, d)
        x = x + self.drop(self.proj(y))
        return x + self.drop(self.ff(self.norm2(x)))


MAX_SEQ_LEN = 64  # learned positions; 160 px wide input -> 20 steps


class ResNet18Transformer(nn.Module):
    """Backbone (B, 256, 4, 20) -> mean over height -> 20 steps -> encoder -> (B, 20, classes).

    Encoder: learned position embedding + `layers` pre-LN Transformer layers
    (self-attention over the 20 steps) + LayerNorm + Linear. rank: the encoder
    layers' Linears (qkv, proj, both FFN layers) are LowRankLinear of that rank
    wherever that takes fewer parameters; None = all full.
    """
    arch = "resnet18_transformer"
    legacy_archs = ("resnet18_crnn",)  # the class's old name; still in older meta.json files

    @classmethod
    def accepts(cls, arch) -> bool:
        return arch == cls.arch or arch in cls.legacy_archs

    def __init__(self, num_classes, block_widths=DEFAULT_BLOCK_WIDTHS,
                 layers=2, heads=4, ff_dim=512, dropout=0.1, rank=None):
        super().__init__()
        block_widths = tuple(int(w) for w in block_widths)
        n_blocks = len(RESNET18_STAGES) * BLOCKS_PER_STAGE
        if len(block_widths) != n_blocks or min(block_widths) < 1:
            raise ValueError(f"block_widths needs {n_blocks} positive ints, got {block_widths}")
        self.num_classes = num_classes
        self.block_widths = block_widths
        self.layers, self.heads, self.ff_dim, self.dropout = layers, heads, ff_dim, dropout
        if rank is not None and rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        self.rank = rank

        self.register_buffer("mean", torch.tensor(GRAY_MEAN), persistent=False)
        self.register_buffer("std", torch.tensor(GRAY_STD), persistent=False)

        self.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)

        widths = iter(block_widths)
        in_ch = 64
        for i, (out_ch, stride) in enumerate(RESNET18_STAGES, start=1):
            blocks = []
            for b in range(BLOCKS_PER_STAGE):
                blocks.append(BasicBlock(in_ch, next(widths), out_ch, stride if b == 0 else 1))
                in_ch = out_ch
            setattr(self, f"layer{i}", nn.Sequential(*blocks))

        self.pos = nn.Parameter(torch.zeros(1, MAX_SEQ_LEN, in_ch))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.seq_drop = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(TransformerLayer(in_ch, heads, ff_dim, dropout, rank) for _ in range(layers))
        self.norm = nn.LayerNorm(in_ch)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x, intermediate=False):   # (B, 1, 64, 160) in [0, 1]
        """(B, 20, num_classes) logits. intermediate=True: a list of them, one per encoder
        layer (the last = the normal output), each read out through the same norm + fc:
        what the model would answer if it stopped after that layer (intermediate CTC)."""
        x = (x - self.mean) / self.std
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer3(self.layer2(self.layer1(x)))   # (B, 256, 4, 20)
        x = x.mean(dim=2).permute(0, 2, 1)             # (B, 20, 256)
        x = self.seq_drop(x + self.pos[:, :x.size(1)])
        exits = []
        for layer in self.encoder:
            x = layer(x)                               # (B, 20, 256)
            if intermediate:
                exits.append(self.fc(self.norm(x)))
        return exits if intermediate else self.fc(self.norm(x))   # (B, 20, num_classes)

    # --- pruning support -------------------------------------------------

    def blocks(self):
        """All BasicBlocks, in the order of block_widths."""
        return [blk for i in range(1, len(RESNET18_STAGES) + 1) for blk in getattr(self, f"layer{i}")]

    def prunable_bns(self):
        """(name, BatchNorm2d) whose channels Network Slimming may remove: each block's bn1."""
        return [(f"layer{i}.{b}.bn1", getattr(self, f"layer{i}")[b].bn1)
                for i in range(1, len(RESNET18_STAGES) + 1) for b in range(BLOCKS_PER_STAGE)]

    def config(self) -> dict:
        """Everything needed to rebuild this (possibly pruned / factorized) model; goes into meta.json."""
        cfg = {"arch": self.arch, "num_classes": self.num_classes, "block_widths": list(self.block_widths),
               "layers": self.layers, "heads": self.heads, "ff_dim": self.ff_dim, "dropout": self.dropout}
        if self.rank is not None:  # absent = full rank, as in meta.json files from before `rank`
            cfg["rank"] = self.rank
        return cfg

    @classmethod
    def from_config(cls, cfg: dict) -> "ResNet18Transformer":
        if not cls.accepts(cfg.get("arch")):
            raise ValueError(f"not a {cls.arch} config: {cfg.get('arch')!r}")
        return cls(cfg["num_classes"], cfg["block_widths"], layers=cfg["layers"],
                   heads=cfg["heads"], ff_dim=cfg["ff_dim"], dropout=cfg["dropout"], rank=cfg.get("rank"))


def load_imagenet_weights(model: ResNet18Transformer) -> None:
    """Initialise conv1..layer3 from torchvision's ImageNet ResNet-18.

    conv1's RGB filters are summed into one gray filter. Only valid before
    pruning (pretrained weights have the default widths). The encoder stays random.
    """
    if model.block_widths != DEFAULT_BLOCK_WIDTHS:
        raise ValueError("ImageNet weights only fit the unpruned widths")
    from torchvision.models import ResNet18_Weights, resnet18

    src = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).state_dict()
    keep = ("conv1.", "bn1.", "layer1.", "layer2.", "layer3.")
    state = {k: v for k, v in src.items() if k.startswith(keep)}
    state["conv1.weight"] = state["conv1.weight"].sum(dim=1, keepdim=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(k.startswith(keep) for k in missing):
        raise RuntimeError(f"ImageNet weights don't fit: missing={missing}, unexpected={unexpected}")


def _full_weight(module) -> tuple:
    """(weight (out, in), bias) of an nn.Linear or the product of a LowRankLinear."""
    if isinstance(module, LowRankLinear):
        return module.b.weight @ module.a.weight, module.b.bias
    return module.weight, module.bias


@torch.no_grad()
def low_rank_copy(model: ResNet18Transformer, rank) -> ResNet18Transformer:
    """A copy of `model` whose encoder Linears have rank `rank` (None: full again).

    Each factorized W (out x in) = U S V^T gets a = sqrt(S_r) V_r^T and b = U_r sqrt(S_r):
    the best rank-r approximation (truncated SVD). Everything else is copied as is.
    """
    cfg = model.config()
    cfg.pop("rank", None)
    if rank is not None:
        cfg["rank"] = rank
    device = next(model.parameters()).device
    new = ResNet18Transformer.from_config(cfg).to(device)
    src_state, new_state = model.state_dict(), new.state_dict()
    copied = {k: v for k, v in src_state.items() if k in new_state and v.shape == new_state[k].shape}
    src_modules = dict(model.named_modules())
    filled = set(copied)
    for name, mod in new.named_modules():
        if not isinstance(mod, (nn.Linear, LowRankLinear)) or not name.startswith("encoder."):
            continue
        if name.endswith((".a", ".b")) and isinstance(new.get_submodule(name.rsplit(".", 1)[0]), LowRankLinear):
            continue
        weight, bias = _full_weight(src_modules[name])
        if isinstance(mod, LowRankLinear):
            u, s, vh = torch.linalg.svd(weight.float(), full_matrices=False)
            r = mod.rank
            copied[f"{name}.a.weight"] = (s[:r].sqrt()[:, None] * vh[:r]).to(weight.dtype)
            copied[f"{name}.b.weight"] = (u[:, :r] * s[:r].sqrt()).to(weight.dtype)
            copied[f"{name}.b.bias"] = bias.clone()
            filled |= {f"{name}.a.weight", f"{name}.b.weight", f"{name}.b.bias"}
        else:
            copied[f"{name}.weight"], copied[f"{name}.bias"] = weight.clone(), bias.clone()
            filled |= {f"{name}.weight", f"{name}.bias"}
    missing = set(new_state) - filled
    if missing:
        raise RuntimeError(f"low_rank_copy: nothing to copy into {sorted(missing)}")
    new.load_state_dict(copied)
    return new.eval()
