"""captcha_decode (inference, numpy) must agree with the training-time decoders (torch)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from captcha_decode import decoder_from_meta, greedy_decode  # noqa: E402
from captcha_model import ctc_greedy_decode, fixed_length_decode  # noqa: E402

CHARSET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
IDX_TO_CHAR = {i + 1: c for i, c in enumerate(CHARSET)}


def one_hot(seq, classes=27):
    t = np.full((1, len(seq), classes), -10.0, dtype=np.float32)
    for i, k in enumerate(seq):
        t[0, i, k] = 10.0
    return t


def test_ctc_merges_repeats_and_drops_blanks():
    assert greedy_decode(one_hot([0, 10, 10, 0, 10, 6, 6, 0, 15]), CHARSET, "ctc") == ["JJFO"]


def test_fixed_reads_one_letter_per_position():
    assert greedy_decode(one_hot([10, 10, 6, 15]), CHARSET, "fixed") == ["JJFO"]


def test_missing_decoder_key_means_fixed():
    assert decoder_from_meta({}) == "fixed"
    assert decoder_from_meta({"decoder": "ctc"}) == "ctc"


def test_unknown_decoder_rejected():
    with pytest.raises(ValueError):
        greedy_decode(one_hot([1]), CHARSET, "beam")


@pytest.mark.parametrize("seed", range(5))
def test_matches_training_decoders_on_random_logits(seed):
    logits = np.random.default_rng(seed).normal(size=(8, 20, 27)).astype(np.float32)
    assert greedy_decode(logits, CHARSET, "ctc") == ctc_greedy_decode(torch.from_numpy(logits), IDX_TO_CHAR)
    four = logits[:, :4]
    assert greedy_decode(four, CHARSET, "fixed") == fixed_length_decode(torch.from_numpy(four), IDX_TO_CHAR)


# --- length-constrained CTC decoding -------------------------------------------------

import itertools  # noqa: E402

from captcha_decode import best_path_with_length, decode, label_length_from_meta, log_softmax  # noqa: E402


def collapse(path):
    out, prev = [], 0
    for k in path:
        if k != prev and k != 0:
            out.append(k)
        prev = k
    return out


def brute_force(logits, length):
    """Score every alignment; best one whose collapsed label has `length` letters."""
    lp = log_softmax(logits.astype(np.float64))
    T, C = lp.shape
    best, best_label = -np.inf, None
    for path in itertools.product(range(C), repeat=T):
        label = collapse(path)
        if len(label) != length:
            continue
        s = lp[np.arange(T), path].sum()
        if s > best:
            best, best_label = s, label
    return best_label, best


@pytest.mark.parametrize("seed", range(40))
def test_best_path_with_length_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    T, C = rng.integers(3, 7), rng.integers(2, 5)
    length = int(rng.integers(1, 4))
    logits = rng.normal(scale=3, size=(T, C))
    want_label, want = brute_force(logits, length)
    got_label, got = best_path_with_length(logits, length)
    if want_label is None:
        assert got_label is None
        return
    assert np.isclose(got, want)
    # The label may differ only on an exact tie; it must score the same.
    assert len(got_label) == length


def test_length_constraint_recovers_double_letter():
    # Greedy reads C,E,M,M,M -> "CEM"; the second M is a bit less likely than a blank between.
    seq = [3, 5, 13, 13, 13]
    logits = one_hot(seq)[0]
    logits[3, 0] = 9.0  # step 3: blank almost as likely as M
    assert greedy_decode(logits[None], CHARSET, "ctc") == ["CEM"]
    assert decode(logits[None], CHARSET, "ctc", label_length=4) == ["CEMM"]


def test_length_constraint_agrees_with_greedy_when_greedy_has_right_length():
    logits = one_hot([0, 10, 10, 0, 10, 6, 6, 0, 15])
    assert decode(logits, CHARSET, "ctc", label_length=4) == ["JJFO"]


def test_too_few_steps_falls_back_to_greedy():
    logits = one_hot([10, 6])  # 2 steps can't spell 4 letters
    assert decode(logits, CHARSET, "ctc", label_length=4) == ["JF"]


def test_label_length_only_applies_to_ctc():
    logits = one_hot([10, 10, 6, 15])
    assert decode(logits, CHARSET, "fixed", label_length=4) == ["JJFO"]
    assert label_length_from_meta({}) is None
    assert label_length_from_meta({"label_length": 4}) == 4

