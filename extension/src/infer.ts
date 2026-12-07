// Shared ONNX inference, used by the Chrome offscreen document and the Safari
// background page.
import * as ort from "onnxruntime-web/wasm";
import meta from "../../models/meta.json";
import { DECODER, LABEL_LENGTH, decode } from "./decode";
import { IMG_H, IMG_W } from "./preprocess";

ort.env.wasm.wasmPaths = chrome.runtime.getURL("ort/");
// Multi-threaded WASM needs SharedArrayBuffer, i.e. cross-origin isolation
// (set via COOP/COEP in the Chrome manifest). Fall back to one thread otherwise.
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.min(4, navigator.hardwareConcurrency || 1)
  : 1;

const charset: string[] = meta.charset; // class 0 = blank, 1..26 = A..Z
let session: Promise<ort.InferenceSession> | null = null;

export function getSession(): Promise<ort.InferenceSession> {
  session ??= (async () => {
    const s = await ort.InferenceSession.create(chrome.runtime.getURL("models/captcha_model.onnx"), {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    // One dummy run so the first real captcha doesn't pay for kernel setup.
    await s.run({ input: new ort.Tensor("float32", new Float32Array(IMG_H * IMG_W), [1, 1, IMG_H, IMG_W]) });
    return s;
  })();
  session.catch(() => (session = null)); // allow retry after a failure
  return session;
}

export const numThreads = (): number => ort.env.wasm.numThreads ?? 1;

export async function infer(tensor: number[]): Promise<string> {
  const sess = await getSession();
  const t0 = performance.now();
  const input = new ort.Tensor("float32", Float32Array.from(tensor), [1, 1, IMG_H, IMG_W]);
  const { output } = await sess.run({ input });
  const [, steps, classes] = output.dims; // (1, T, 27): T = 4 (fixed) or 20 (ctc)
  const text = decode(output.data as Float32Array, steps, classes, charset);
  console.debug(`[captcha-solver] ${text} in ${(performance.now() - t0).toFixed(1)}ms, decoder=${DECODER}${LABEL_LENGTH ? `(${LABEL_LENGTH})` : ""}, threads=${numThreads()}`);
  return text.toLowerCase();
}
