"""Tests for ResNet18CRNN and Network Slimming.

Run: uv run pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from captcha_model import (  # noqa: E402
    DEFAULT_BLOCK_WIDTHS, ResNet18CRNN, ctc_greedy_decode, load_imagenet_weights,
)
import slimming  # noqa: E402

NUM_CLASSES = 27
X = torch.rand(3, 1, 64, 160, generator=torch.Generator().manual_seed(0))


def randomize_bn(model, seed=0):
    """Non-trivial BN statistics, so a test can't pass by accident with identity BNs."""
    g = torch.Generator().manual_seed(seed)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            c = m.num_features
            m.weight.data = torch.rand(c, generator=g) + 0.5
            m.bias.data = torch.randn(c, generator=g) * 0.2
            m.running_mean = torch.randn(c, generator=g) * 0.2
            m.running_var = torch.rand(c, generator=g) + 0.5


def make_model(seed=0):
    torch.manual_seed(seed)
    m = ResNet18CRNN(NUM_CLASSES)
    randomize_bn(m, seed)
    return m.eval()


def silence_channels(model, frac, zero_beta, seed=1):
    """Set gamma (and optionally beta) to 0 for a random `frac` of each prunable BN's channels."""
    g = torch.Generator().manual_seed(seed)
    for _, bn in model.prunable_bns():
        c = bn.num_features
        idx = torch.randperm(c, generator=g)[: int(c * frac)]
        bn.weight.data[idx] = 0.0
        if zero_beta:
            bn.bias.data[idx] = 0.0


# --- architecture -----------------------------------------------------------

def test_output_shape_and_time_steps():
    out = make_model()(X)
    assert out.shape == (3, 20, NUM_CLASSES)  # 20 time steps for CTC, >= 2 * 4 + 1


def test_backbone_shapes():
    m = make_model()
    x = m.maxpool(m.relu(m.bn1(m.conv1((X - m.mean) / m.std))))
    assert x.shape[1:] == (64, 16, 40)
    x = m.layer1(x); assert x.shape[1:] == (64, 16, 40)
    x = m.layer2(x); assert x.shape[1:] == (128, 8, 20)
    x = m.layer3(x); assert x.shape[1:] == (256, 4, 20)  # height halved, width kept


def test_invalid_widths_rejected():
    with pytest.raises(ValueError):
        ResNet18CRNN(NUM_CLASSES, block_widths=(64, 64, 128))
    with pytest.raises(ValueError):
        ResNet18CRNN(NUM_CLASSES, block_widths=(64, 0, 128, 128, 256, 256))


def test_config_roundtrip():
    m = make_model()
    m2 = ResNet18CRNN.from_config(m.config())
    m2.load_state_dict(m.state_dict())
    assert torch.equal(m(X), m2.eval()(X))
    with pytest.raises(ValueError):
        ResNet18CRNN.from_config({**m.config(), "arch": "crnn"})


def test_heads_must_divide_width():
    with pytest.raises(ValueError):
        ResNet18CRNN(NUM_CLASSES, heads=3)


def test_transformer_dropout_only_in_training():
    m = make_model()
    assert torch.equal(m(X), m(X))
    m.train()
    assert not torch.equal(m(X), m(X))


def test_attention_sees_whole_sequence():
    # Changing the right edge of the image changes the output at the left edge.
    m = make_model()
    x2 = X.clone()
    x2[..., 140:] = 1 - x2[..., 140:]
    assert not torch.allclose(m(X)[:, 0], m(x2)[:, 0])


def test_ctc_greedy_decode():
    itc = {i + 1: c for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}

    def logits(seq):
        t = torch.full((1, len(seq), NUM_CLASSES), -10.0)
        for i, k in enumerate(seq):
            t[0, i, k] = 10.0
        return t

    # repeats merge, blanks (0) separate genuine double letters
    assert ctc_greedy_decode(logits([0, 10, 10, 0, 10, 0, 6, 15, 15]), itc) == ["JJFO"]
    assert ctc_greedy_decode(logits([0, 0, 0]), itc) == [""]


def test_ctc_loss_backward():
    m = make_model().train()
    targets = torch.tensor([[10, 10, 6, 15], [1, 2, 3, 4], [26, 1, 26, 1]])
    log_probs = m(X).log_softmax(-1).permute(1, 0, 2)  # (T, B, C)
    loss = nn.CTCLoss(blank=0)(log_probs, targets, torch.full((3,), 20), torch.full((3,), 4))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in m.parameters())


# --- ImageNet weights -----------------------------------------------------

def test_imagenet_weights_load():
    from torchvision.models import ResNet18_Weights, resnet18
    ref = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).state_dict()
    m = ResNet18CRNN(NUM_CLASSES)
    load_imagenet_weights(m)
    sd = m.state_dict()
    assert torch.equal(sd["conv1.weight"], ref["conv1.weight"].sum(1, keepdim=True))
    for k in ("layer1.0.conv1.weight", "layer2.0.downsample.0.weight", "layer3.1.bn2.running_var"):
        assert torch.equal(sd[k], ref[k])


def test_gray_conv1_matches_rgb_network():
    """Summed filters on gray input == original RGB filters on R=G=B input."""
    from torchvision.models import ResNet18_Weights, resnet18
    ref = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
    m = ResNet18CRNN(NUM_CLASSES)
    load_imagenet_weights(m)
    m.eval()
    gray = (X - m.mean) / m.std
    ours = m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(gray)))))
    theirs = ref.layer1(ref.maxpool(ref.relu(ref.bn1(ref.conv1(gray.repeat(1, 3, 1, 1))))))
    assert torch.allclose(ours, theirs, atol=1e-4)


def test_imagenet_weights_refuse_pruned_widths():
    with pytest.raises(ValueError):
        load_imagenet_weights(ResNet18CRNN(NUM_CLASSES, block_widths=(32, 64, 128, 128, 256, 256)))


# --- sparsity training ------------------------------------------------------

def test_prox_l1_soft_thresholds_only_prunable_gammas():
    m = make_model()
    with torch.no_grad():
        m.layer1[0].bn1.weight[:3] = torch.tensor([0.05, -0.3, 0.5])
    prunable = {id(p) for p in slimming.prunable_gammas(m)}
    before = {id(p): p.detach().clone() for p in m.parameters()}
    slimming.prox_l1_(m, 0.1)
    assert torch.allclose(m.layer1[0].bn1.weight[:3], torch.tensor([0.0, -0.2, 0.4]))
    for p in m.parameters():
        b = before[id(p)]
        expected = torch.sign(b) * (b.abs() - 0.1).clamp(min=0) if id(p) in prunable else b
        assert torch.allclose(p.detach(), expected)


def test_prox_l1_zeroes_gammas_the_loss_does_not_need():
    """Adam + prox: with no loss gradient on gammas they reach exactly 0; strength is a real knob."""
    def run(lam, steps=120):  # gammas start in [0.5, 1.5]
        m = make_model().train()
        opt = torch.optim.Adam(slimming.prunable_gammas(m), lr=0.01)
        for _ in range(steps):
            opt.zero_grad()
            (m(X).sum() * 0).backward()
            opt.step()
            slimming.prox_l1_(m, lam * 0.01)
        return torch.cat([g.detach().abs() for g in slimming.prunable_gammas(m)])
    weak, strong = run(0.1), run(1.0)
    assert strong.sum() < weak.sum()
    assert (strong == 0).float().mean() > 0.5


# --- pruning ------------------------------------------------------------------

def test_plan_removes_lowest_gammas_globally():
    m = make_model()
    plan = slimming.plan_pruning(m, ratio=0.3, min_keep=0.0)
    total = sum(DEFAULT_BLOCK_WIDTHS)
    assert sum(plan.widths) == total - int(total * 0.3)
    for (_, bn), keep in zip(m.prunable_bns(), plan.keep):
        g = bn.weight.abs()
        dropped = torch.ones(len(g), dtype=torch.bool)
        dropped[keep] = False
        if dropped.any() and len(keep):
            assert g[keep].min() >= plan.threshold >= g[dropped].max()


def test_min_keep_and_round_to():
    m = make_model()
    plan = slimming.plan_pruning(m, ratio=0.99, min_keep=0.25, round_to=8)
    for w, full in zip(plan.widths, DEFAULT_BLOCK_WIDTHS):
        assert w >= full // 4 and w % 8 == 0


def test_prune_is_exact_when_channels_are_dead():
    """gamma = beta = 0 channels output exactly 0: removing them can't change anything."""
    m = make_model()
    silence_channels(m, 0.5, zero_beta=True)
    small, plan = slimming.prune(m, ratio=0.5, min_keep=0.0)
    assert small.block_widths == tuple(w - int(w * 0.5) for w in DEFAULT_BLOCK_WIDTHS)
    assert slimming.count_params(small) < slimming.count_params(m)
    assert torch.allclose(m(X), small(X), atol=1e-5)


def test_bias_compensation_reduces_error():
    """gamma = 0 but beta != 0: the channel is a constant relu(beta); folding it into bn2 helps."""
    m = make_model()
    silence_channels(m, 0.5, zero_beta=False)
    ref = m(X)
    err_plain = (slimming.prune(m, 0.5, 0.0, compensate=False)[0](X) - ref).abs().mean()
    err_comp = (slimming.prune(m, 0.5, 0.0, compensate=True)[0](X) - ref).abs().mean()
    assert err_comp < 0.5 * err_plain, (float(err_comp), float(err_plain))


def test_bias_compensation_exact_in_interior():
    """Away from the border (no zero padding involved) compensation is exact for one block."""
    m = make_model()
    silence_channels(m, 0.5, zero_beta=False)
    small, _ = slimming.prune(m, 0.5, 0.0, compensate=True)
    x = torch.randn(2, 64, 16, 40)
    blk, sblk = m.layer1[0], small.layer1[0]
    full = blk.bn2(blk.conv2(blk.relu(blk.bn1(blk.conv1(x)))))
    pruned = sblk.bn2(sblk.conv2(sblk.relu(sblk.bn1(sblk.conv1(x)))))
    assert torch.allclose(full[..., 1:-1, 1:-1], pruned[..., 1:-1, 1:-1], atol=1e-4)


def test_pruned_model_rebuilds_from_config():
    m = make_model()
    small, _ = slimming.prune(m, ratio=0.4)
    again = ResNet18CRNN.from_config(small.config())
    again.load_state_dict(small.state_dict())
    assert torch.equal(small(X), again.eval()(X))


def test_prune_twice():
    """Iterative slimming: prune -> (fine-tune) -> prune again."""
    m = make_model()
    small, _ = slimming.prune(m, ratio=0.3)
    smaller, _ = slimming.prune(small, ratio=0.3)
    assert sum(smaller.block_widths) < sum(small.block_widths) < sum(m.block_widths)
    assert smaller(X).shape == (3, 20, NUM_CLASSES)


def test_pruned_model_trains():
    small, _ = slimming.prune(make_model(), ratio=0.5)
    small.train()
    out = small(X)
    out.sum().backward()
    assert all(p.grad is not None for p in small.parameters())


# --- export -----------------------------------------------------------------

@pytest.mark.parametrize("ratio", [0.0, 0.5])
def test_onnx_export_matches_torch(tmp_path, ratio):
    """Same export call as train_model.export(); batch 1 and > 1 must both work."""
    ort = pytest.importorskip("onnxruntime")
    m = make_model()
    if ratio:
        m, _ = slimming.prune(m, ratio)
    path = tmp_path / "m.onnx"
    torch.onnx.export(m, torch.zeros(1, 1, 64, 160), path, input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
                      dynamo=False, external_data=False)
    sess = ort.InferenceSession(str(path))
    for x in (X[:1], X):
        out = sess.run(None, {"input": x.numpy()})[0]
        assert out.shape == (x.size(0), 20, NUM_CLASSES)
        assert np.allclose(out, m(x).detach().numpy(), atol=1e-4)


# --- BN recalibration ---------------------------------------------------------

def test_recalibrate_bn_matches_batch_statistics_and_keeps_weights():
    m = make_model()
    weights = {k: v.clone() for k, v in m.state_dict().items() if "running" not in k and "num_batches" not in k}
    loader = [(X, None, None)]
    slimming.recalibrate_bn(m, loader, "cpu", batches=1)
    # The stem BN's running mean is now the per-channel mean of its input on X.
    with torch.no_grad():
        stem_in = m.conv1((X - m.mean) / m.std)
    assert torch.allclose(m.bn1.running_mean, stem_in.mean(dim=(0, 2, 3)), atol=1e-5)
    after = m.state_dict()
    assert all(torch.equal(v, after[k]) for k, v in weights.items())
    assert not m.training and all(not mod.training for mod in m.modules())
    assert m.bn1.momentum == 0.1  # restored


def test_recalibration_reduces_pruning_error():
    """Pruning live channels shifts bn2's input statistics; recalibrating should
    bring the pruned model closer to the dense one."""
    m = make_model()
    slimming.recalibrate_bn(m, [(X, None, None)], "cpu", batches=1)  # dense stats that fit X
    with torch.no_grad():
        ref = m(X)
    small, _ = slimming.prune(m, 0.3, compensate=False)
    with torch.no_grad():
        before = (small(X) - ref).abs().mean()
    slimming.recalibrate_bn(small, [(X, None, None)], "cpu", batches=1)
    with torch.no_grad():
        after = (small(X) - ref).abs().mean()
    assert after < before
