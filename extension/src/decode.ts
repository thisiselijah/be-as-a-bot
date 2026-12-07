// Model output -> text. Mirrors scripts/captcha_decode.py; keep them in sync.
//   fixed: T = 4, one letter per position (original CRNN)
//   ctc:   best class per step, merge repeats, drop the blank (index 0)
//   ctc + label_length: most likely alignment that spells exactly that many letters
//          (fixes merged double letters like CEMM -> CEM)
// models/meta.json "decoder" picks one; missing = "fixed" (older models).
import meta from "../../models/meta.json";

export type Decoder = "fixed" | "ctc";
const m = meta as { decoder?: Decoder; label_length?: number | null };
/** Fixed at build time from the bundled model's meta.json. */
export const DECODER: Decoder = m.decoder ?? "fixed";
export const LABEL_LENGTH: number | null = m.label_length ?? null;

/** logits: (1, T, C) row-major; charset[i] is class i + 1. Returns uppercase text. */
export function decode(
  logits: ArrayLike<number>,
  steps: number,
  classes: number,
  charset: string[],
  decoder: Decoder = DECODER,
  labelLength: number | null = LABEL_LENGTH,
): string {
  if (decoder === "ctc" && labelLength) {
    const path = bestPathWithLength(logits, steps, classes, labelLength);
    if (path) return path.map((c) => charset[c - 1]).join("");
  }
  return greedyDecode(logits, steps, classes, charset, decoder);
}

export function greedyDecode(
  logits: ArrayLike<number>,
  steps: number,
  classes: number,
  charset: string[],
  decoder: Decoder = DECODER,
): string {
  let text = "";
  let prev = 0;
  for (let t = 0; t < steps; t++) {
    let best = 0;
    for (let c = 1; c < classes; c++) {
      if (logits[t * classes + c] > logits[t * classes + best]) best = c;
    }
    if (decoder === "ctc") {
      if (best !== prev && best !== 0) text += charset[best - 1];
      prev = best;
    } else if (decoder === "fixed") {
      if (best > 0) text += charset[best - 1];
    } else {
      throw new Error(`unknown decoder: ${decoder}`);
    }
  }
  return text;
}

/**
 * Most likely CTC alignment whose collapsed label has exactly `length` letters.
 * Returns the label's class indices, or null if it can't fit in `steps`.
 *
 * Viterbi over states (k, c, b): k letters emitted, c = last letter (0 = none yet),
 * b = 1 if a blank came after it. Per step: blank -> (k, c, 1); repeat c with b = 0
 * -> (k, c, 0), merged; new letter d -> (k + 1, d, 0), d == c only after a blank.
 */
export function bestPathWithLength(
  logits: ArrayLike<number>,
  steps: number,
  classes: number,
  length: number,
): number[] | null {
  const C = classes;
  const lp = new Float64Array(steps * C);
  for (let t = 0; t < steps; t++) {
    let max = -Infinity;
    for (let c = 0; c < C; c++) max = Math.max(max, logits[t * C + c]);
    let sum = 0;
    for (let c = 0; c < C; c++) sum += Math.exp(logits[t * C + c] - max);
    const logSum = Math.log(sum);
    for (let c = 0; c < C; c++) lp[t * C + c] = logits[t * C + c] - max - logSum;
  }

  const S = (length + 1) * C * 2;
  const state = (k: number, c: number, b: number) => (k * C + c) * 2 + b;
  let score = new Float64Array(S).fill(-Infinity);
  score[state(0, 0, 1)] = 0; // start: nothing emitted, any letter may follow
  const back = new Int32Array(steps * S); // source state of each state, per step

  for (let t = 0; t < steps; t++) {
    const next = new Float64Array(S).fill(-Infinity);
    const relax = (to: number, v: number, from: number) => {
      if (v > next[to]) {
        next[to] = v;
        back[t * S + to] = from;
      }
    };
    for (let k = 0; k <= length; k++) {
      for (let c = 0; c < C; c++) {
        for (let b = 0; b < 2; b++) {
          const from = state(k, c, b);
          const s = score[from];
          if (s === -Infinity) continue;
          relax(state(k, c, 1), s + lp[t * C], from);
          if (c > 0 && b === 0) relax(state(k, c, 0), s + lp[t * C + c], from);
          if (k < length) {
            for (let d = 1; d < C; d++) {
              if (d === c && b === 0) continue;
              relax(state(k + 1, d, 0), s + lp[t * C + d], from);
            }
          }
        }
      }
    }
    score = next;
  }

  let best = -1;
  for (let c = 0; c < C; c++) {
    for (let b = 0; b < 2; b++) {
      const s = state(length, c, b);
      if (score[s] > -Infinity && (best < 0 || score[s] > score[best])) best = s;
    }
  }
  if (best < 0) return null;

  const kOf = (s: number) => Math.floor(s / (2 * C));
  const cOf = (s: number) => Math.floor(s / 2) % C;
  const out: number[] = [];
  let s = best;
  for (let t = steps - 1; t >= 0; t--) {
    const from = back[t * S + s];
    if (kOf(from) !== kOf(s)) out.push(cOf(s)); // this step emitted a letter
    s = from;
  }
  return out.reverse();
}
