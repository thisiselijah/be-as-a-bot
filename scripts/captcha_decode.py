"""Model output -> text, for inference scripts and validation (numpy only, no torch).

models/meta.json says how to read the (B, T, C) logits:

  "decoder": "fixed"  T = 4, one letter per position (the original CRNN).
  "decoder": "ctc"    T time steps, class 0 = CTC blank (ResNet18Transformer).
  "label_length": 4   ctc only: every answer has exactly this many letters, so
                      decode the most likely path that spells exactly that many
                      (fixes merged double letters like CEMM -> CEM). Missing =
                      plain greedy CTC decoding.

Missing "decoder" = "fixed" (models trained before the key existed).
extension/src/decode.ts implements the same; keep them in sync.
"""
import numpy as np

DECODERS = ("fixed", "ctc")


def decoder_from_meta(meta: dict) -> str:
    return meta.get("decoder", "fixed")


def label_length_from_meta(meta: dict):
    return meta.get("label_length")


def decode(logits: np.ndarray, charset: list, decoder: str, label_length=None) -> list:
    """(B, T, C) logits, charset[i] is class i + 1 -> uppercase strings."""
    if decoder == "ctc" and label_length:
        idx_to_char = [""] + list(charset)
        out = []
        for seq in np.asarray(logits, dtype=np.float64):
            path, _ = best_path_with_length(seq, label_length)
            out.append("".join(idx_to_char[i] for i in path) if path is not None else
                       greedy_decode(seq[None], charset, "ctc")[0])
        return out
    return greedy_decode(logits, charset, decoder)


def greedy_decode(logits: np.ndarray, charset: list, decoder: str) -> list:
    """Best class per step. fixed: one letter per step; ctc: merge repeats, drop blank (0)."""
    if decoder not in DECODERS:
        raise ValueError(f"unknown decoder {decoder!r}, expected one of {DECODERS}")
    idx_to_char = [""] + list(charset)
    out = []
    for seq in np.asarray(logits).argmax(axis=-1):
        if decoder == "fixed":
            out.append("".join(idx_to_char[i] for i in seq))
            continue
        chars, prev = [], 0
        for i in seq:
            if i != prev and i != 0:
                chars.append(idx_to_char[i])
            prev = i
        out.append("".join(chars))
    return out


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def best_path_with_length(logits: np.ndarray, length: int):
    """Most likely CTC alignment whose collapsed label has exactly `length` letters.

    logits: (T, C), class 0 = blank. Returns (class indices of the label, log-prob of
    the path), or (None, -inf) if no such path fits in T steps.

    Viterbi over states (k, c, b): k letters emitted so far, c = last letter
    (0 = none yet), b = 1 if a blank came after it. Per step a state can
      - emit blank        -> (k, c, 1)
      - repeat c (b = 0)  -> (k, c, 0)       merged, no new letter
      - emit letter d     -> (k + 1, d, 0)   d == c only after a blank (double letter)
    """
    lp = log_softmax(np.asarray(logits, dtype=np.float64))
    T, C = lp.shape
    L = length
    neg = -np.inf
    score = np.full((L + 1, C, 2), neg)
    score[0, 0, 1] = 0.0  # start: nothing emitted, "after a blank" so any letter may follow
    # Back pointers per step: source (k, c, b) of each state, and whether it emitted a letter.
    back = np.zeros((T, L + 1, C, 2, 3), dtype=np.int16)
    letters = np.arange(C)

    for t in range(T):
        new = np.full_like(score, neg)
        src = np.zeros((L + 1, C, 2, 3), dtype=np.int16)

        # blank: (k, c, 0 or 1) -> (k, c, 1)
        from_b = score[:, :, 1] >= score[:, :, 0]
        new[:, :, 1] = np.maximum(score[:, :, 0], score[:, :, 1]) + lp[t, 0]
        src[:, :, 1, 0] = np.arange(L + 1)[:, None]
        src[:, :, 1, 1] = letters[None, :]
        src[:, :, 1, 2] = from_b

        # repeat the last letter without a blank: (k, c, 0) -> (k, c, 0), c >= 1
        new[:, 1:, 0] = score[:, 1:, 0] + lp[t, 1:]
        src[:, :, 0, 0] = np.arange(L + 1)[:, None]
        src[:, :, 0, 1] = letters[None, :]
        src[:, :, 0, 2] = 0

        # new letter d: from (k, c, 1) for any c, or from (k, c, 0) for c != d
        for k in range(L):
            after_blank = score[k, :, 1]
            c1 = int(np.argmax(after_blank))
            no_blank = score[k, :, 0].copy()
            order = np.argsort(no_blank)[::-1]
            best0, second0 = order[0], order[1]
            # best source with b = 0 and c != d, for every d
            c0 = np.where(letters == best0, second0, best0)
            s0 = no_blank[c0]
            use_blank = after_blank[c1] >= s0
            prev = np.where(use_blank, after_blank[c1], s0) + lp[t]
            prev[0] = neg  # d = 0 is the blank, not a letter
            better = prev > new[k + 1, :, 0]
            new[k + 1, better, 0] = prev[better]
            src[k + 1, better, 0, 0] = k
            src[k + 1, better, 0, 1] = np.where(use_blank, c1, c0)[better]
            src[k + 1, better, 0, 2] = use_blank[better]

        score = new
        back[t] = src

    final = score[L]
    c, b = np.unravel_index(int(np.argmax(final)), final.shape)
    best = float(final[c, b])
    if not np.isfinite(best):
        return None, neg
    k = L
    out = []
    for t in range(T - 1, -1, -1):
        pk, pc, pb = (int(v) for v in back[t, k, c, b])
        if pk != k:  # this step emitted letter c
            out.append(c)
        k, c, b = pk, pc, pb
    return out[::-1], best
