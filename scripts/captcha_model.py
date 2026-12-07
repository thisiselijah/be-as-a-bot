"""Captcha recognition models.

CRNN          the original model: CNN + one linear head per position (4 letters).
ResNet18CRNN  ImageNet-pretrained ResNet-18 (truncated) + Transformer encoder + CTC.
              The backbone's block widths can be pruned with Network Slimming
              (slimming.py).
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


class TransformerLayer(nn.Module):
    """Pre-LN Transformer encoder layer: x + MHSA(LN(x)), then x + FFN(LN(x)).

    Attention is written out with matmul / softmax (not nn.MultiheadAttention or
    scaled_dot_product_attention), so the ONNX export is plain MatMul / Softmax
    that onnxruntime-web runs and int8-quantizes without special kernels.
    """

    def __init__(self, dim, heads, ff_dim, dropout):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} is not divisible by heads {heads}")
        self.heads = heads
        self.scale = 1 / math.sqrt(dim // heads)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, dim))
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


class ResNet18CRNN(nn.Module):
    """Backbone (B, 256, 4, 20) -> mean over height -> 20 steps -> encoder -> (B, 20, classes).

    Encoder: learned position embedding + `layers` pre-LN Transformer layers
    (self-attention over the 20 steps) + LayerNorm + Linear.
    """
    arch = "resnet18_crnn"

    def __init__(self, num_classes, block_widths=DEFAULT_BLOCK_WIDTHS,
                 layers=2, heads=4, ff_dim=512, dropout=0.1):
        super().__init__()
        block_widths = tuple(int(w) for w in block_widths)
        n_blocks = len(RESNET18_STAGES) * BLOCKS_PER_STAGE
        if len(block_widths) != n_blocks or min(block_widths) < 1:
            raise ValueError(f"block_widths needs {n_blocks} positive ints, got {block_widths}")
        self.num_classes = num_classes
        self.block_widths = block_widths
        self.layers, self.heads, self.ff_dim, self.dropout = layers, heads, ff_dim, dropout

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
        self.encoder = nn.ModuleList(TransformerLayer(in_ch, heads, ff_dim, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(in_ch)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x):                       # (B, 1, 64, 160) in [0, 1]
        x = (x - self.mean) / self.std
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer3(self.layer2(self.layer1(x)))   # (B, 256, 4, 20)
        x = x.mean(dim=2).permute(0, 2, 1)             # (B, 20, 256)
        x = self.seq_drop(x + self.pos[:, :x.size(1)])
        for layer in self.encoder:
            x = layer(x)                               # (B, 20, 256)
        return self.fc(self.norm(x))                              # (B, 20, num_classes)

    # --- pruning support -------------------------------------------------

    def blocks(self):
        """All BasicBlocks, in the order of block_widths."""
        return [blk for i in range(1, len(RESNET18_STAGES) + 1) for blk in getattr(self, f"layer{i}")]

    def prunable_bns(self):
        """(name, BatchNorm2d) whose channels Network Slimming may remove: each block's bn1."""
        return [(f"layer{i}.{b}.bn1", getattr(self, f"layer{i}")[b].bn1)
                for i in range(1, len(RESNET18_STAGES) + 1) for b in range(BLOCKS_PER_STAGE)]

    def config(self) -> dict:
        """Everything needed to rebuild this (possibly pruned) model; goes into meta.json."""
        return {"arch": self.arch, "num_classes": self.num_classes, "block_widths": list(self.block_widths),
                "layers": self.layers, "heads": self.heads, "ff_dim": self.ff_dim, "dropout": self.dropout}

    @classmethod
    def from_config(cls, cfg: dict) -> "ResNet18CRNN":
        if cfg.get("arch") != cls.arch:
            raise ValueError(f"not a {cls.arch} config: {cfg.get('arch')!r}")
        return cls(cfg["num_classes"], cfg["block_widths"], layers=cfg["layers"],
                   heads=cfg["heads"], ff_dim=cfg["ff_dim"], dropout=cfg["dropout"])


def load_imagenet_weights(model: ResNet18CRNN) -> None:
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


def ctc_greedy_decode(logits, idx_to_char):
    """(B, T, C) logits -> strings: best class per step, merge repeats, drop blank (0)."""
    best = torch.argmax(logits, dim=-1).tolist()
    decoded = []
    for seq in best:
        chars, prev = [], 0
        for idx in seq:
            if idx != prev and idx != 0:
                chars.append(idx_to_char.get(idx, ""))
            prev = idx
        decoded.append("".join(chars))
    return decoded
