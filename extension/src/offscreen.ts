import * as ort from "onnxruntime-web/wasm";
import meta from "../../models/meta.json";
import { IMG_H, IMG_W } from "./preprocess";

ort.env.wasm.wasmPaths = chrome.runtime.getURL("ort/");
// Multi-threaded WASM needs SharedArrayBuffer, i.e. cross-origin isolation
// (set via COOP/COEP in manifest.json). Fall back to one thread otherwise.
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.min(4, navigator.hardwareConcurrency || 1)
  : 1;

const charset: string[] = meta.charset; // index 0 = blank, 1..26 = A..Z
let session: Promise<ort.InferenceSession> | null = null;

function getSession(): Promise<ort.InferenceSession> {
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

async function infer(tensor: number[]): Promise<string> {
  const sess = await getSession();
  const t0 = performance.now();
  const input = new ort.Tensor("float32", Float32Array.from(tensor), [1, 1, IMG_H, IMG_W]);
  const { output } = await sess.run({ input });
  const [, positions, classes] = output.dims; // (1, 4, 27)
  const data = output.data as Float32Array;
  let text = "";
  for (let p = 0; p < positions; p++) {
    let best = 0;
    for (let c = 1; c < classes; c++) {
      if (data[p * classes + c] > data[p * classes + best]) best = c;
    }
    if (best > 0) text += charset[best - 1];
  }
  console.debug(`[captcha-solver] ${text} in ${(performance.now() - t0).toFixed(1)}ms, threads=${ort.env.wasm.numThreads}`);
  return text.toLowerCase();
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type === "offscreen-warmup") {
    getSession()
      .then(() => sendResponse({ ok: true, threads: ort.env.wasm.numThreads }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }
  if (msg?.type !== "offscreen-infer") return;
  infer(msg.tensor)
    .then((text) => sendResponse({ ok: true, text }))
    .catch((e) => sendResponse({ ok: false, error: String(e) }));
  return true;
});
