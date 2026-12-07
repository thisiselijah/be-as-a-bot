// Reproduces scripts/captcha_preprocess.py, in the mode the model was trained
// with (models/meta.json "preprocess"; missing = "binary" for older models):
//   gray:   PIL RGB -> cv2 gray -> PIL resize((160, 64)) (bicubic) -> /255
//   binary: PIL RGB -> cv2 gray -> adaptiveThreshold(GAUSSIAN, BINARY_INV, 11, 2)
//           -> medianBlur(3) -> PIL resize((160, 64)) (bicubic) -> /255
// Output: Float32Array of length 64 * 160, layout (1, 1, 64, 160).
import meta from "../../models/meta.json";

export const IMG_W = 160;
export const IMG_H = 64;

export type PreprocessMode = "gray" | "binary";
/** Fixed at build time from the bundled model's meta.json. */
export const PREPROCESS_MODE: PreprocessMode =
  ((meta as { preprocess?: PreprocessMode }).preprocess) ?? "binary";

const clampU8 = (v: number): number => (v < 0 ? 0 : v > 255 ? 255 : Math.round(v));

/** cv2.cvtColor(BGR2GRAY): Y = 0.299 R + 0.587 G + 0.114 B, rounded. */
function toGray(rgba: Uint8ClampedArray, w: number, h: number): Uint8Array {
  const out = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < out.length; i++, p += 4) {
    out[i] = clampU8(0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]);
  }
  return out;
}

/** Index with BORDER_REPLICATE. */
const rep = (i: number, n: number): number => (i < 0 ? 0 : i >= n ? n - 1 : i);

/** cv2.GaussianBlur with ksize 11 and sigma derived the way adaptiveThreshold does it. */
function gaussianBlur11(src: Uint8Array, w: number, h: number): Uint8Array {
  const k = 11;
  const r = (k - 1) / 2;
  const sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8;
  const kernel = new Float64Array(k);
  let sum = 0;
  for (let i = 0; i < k; i++) {
    const x = i - r;
    kernel[i] = Math.exp(-(x * x) / (2 * sigma * sigma));
    sum += kernel[i];
  }
  for (let i = 0; i < k; i++) kernel[i] /= sum;

  const tmp = new Float64Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = 0; i < k; i++) acc += kernel[i] * src[y * w + rep(x + i - r, w)];
      tmp[y * w + x] = acc;
    }
  }
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = 0; i < k; i++) acc += kernel[i] * tmp[rep(y + i - r, h) * w + x];
      out[y * w + x] = clampU8(acc);
    }
  }
  return out;
}

/** cv2.adaptiveThreshold(src, 255, GAUSSIAN_C, THRESH_BINARY_INV, 11, 2). */
function adaptiveThresholdInv(src: Uint8Array, w: number, h: number, c = 2): Uint8Array {
  const mean = gaussianBlur11(src, w, h);
  const idelta = Math.floor(c);
  const out = new Uint8Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = src[i] - mean[i] <= -idelta ? 255 : 0;
  return out;
}

/** cv2.medianBlur(src, 3), BORDER_REPLICATE. */
function medianBlur3(src: Uint8Array, w: number, h: number): Uint8Array {
  const out = new Uint8Array(w * h);
  const win = new Array<number>(9);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let n = 0;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) win[n++] = src[rep(y + dy, h) * w + rep(x + dx, w)];
      win.sort((a, b) => a - b);
      out[y * w + x] = win[4];
    }
  }
  return out;
}

/** Pillow's bicubic filter (a = -0.5). */
function bicubic(x: number): number {
  const a = -0.5;
  x = Math.abs(x);
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

/** Pillow's precompute_coeffs for one axis. */
function coeffs(inSize: number, outSize: number) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1);
  const support = 2 * filterscale;
  const bounds: Array<[number, number]> = [];
  const weights: Float64Array[] = [];
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    const ww = new Float64Array(xmax);
    let total = 0;
    for (let x = 0; x < xmax; x++) {
      ww[x] = bicubic((x + xmin - center + 0.5) / filterscale);
      total += ww[x];
    }
    if (total !== 0) for (let x = 0; x < xmax; x++) ww[x] /= total;
    bounds.push([xmin, xmax]);
    weights.push(ww);
  }
  return { bounds, weights };
}

function resampleH(src: Uint8Array, w: number, h: number, outW: number): Uint8Array {
  const { bounds, weights } = coeffs(w, outW);
  const out = new Uint8Array(outW * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < outW; x++) {
      const [xmin, n] = bounds[x];
      const ww = weights[x];
      let acc = 0;
      for (let i = 0; i < n; i++) acc += ww[i] * src[y * w + xmin + i];
      out[y * outW + x] = clampU8(acc);
    }
  }
  return out;
}

function resampleV(src: Uint8Array, w: number, h: number, outH: number): Uint8Array {
  const { bounds, weights } = coeffs(h, outH);
  const out = new Uint8Array(w * outH);
  for (let y = 0; y < outH; y++) {
    const [ymin, n] = bounds[y];
    const ww = weights[y];
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = 0; i < n; i++) acc += ww[i] * src[(ymin + i) * w + x];
      out[y * w + x] = clampU8(acc);
    }
  }
  return out;
}

/**
 * Image.resize((outW, outH)) with Pillow's default BICUBIC. Pass order follows
 * Pillow's Resample.c: vertical first only when height shrinks by more than
 * twice as much as width does.
 */
function resizeBicubic(src: Uint8Array, w: number, h: number, outW: number, outH: number): Uint8Array {
  const needH = outW !== w;
  const needV = outH !== h;
  const verticalFirst = h - outH > 0 && h - outH > (w - outW) * 2;
  if (verticalFirst) {
    const v = needV ? resampleV(src, w, h, outH) : src;
    return needH ? resampleH(v, w, outH, outW) : v;
  }
  const hz = needH ? resampleH(src, w, h, outW) : src;
  return needV ? resampleV(hz, outW, h, outH) : hz;
}

export function preprocess(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
  mode: PreprocessMode = PREPROCESS_MODE,
): Float32Array {
  let img = toGray(rgba, w, h);
  if (mode === "binary") img = medianBlur3(adaptiveThresholdInv(img, w, h), w, h);
  else if (mode !== "gray") throw new Error(`unknown preprocess mode: ${mode}`);
  const resized = resizeBicubic(img, w, h, IMG_W, IMG_H);
  const out = new Float32Array(IMG_W * IMG_H);
  for (let i = 0; i < out.length; i++) out[i] = resized[i] / 255;
  return out;
}
