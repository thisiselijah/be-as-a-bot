// Service worker: relays solve requests from content scripts to the offscreen
// document, where onnxruntime-web (WASM) runs the model.

const OFFSCREEN_URL = "offscreen.html";
let creating: Promise<void> | null = null;

// Serialize check+create so concurrent warmup/solve calls never create twice.
function ensureOffscreen(): Promise<void> {
  creating ??= (async () => {
    const existing = await chrome.runtime.getContexts({
      contextTypes: [chrome.runtime.ContextType.OFFSCREEN_DOCUMENT],
      documentUrls: [chrome.runtime.getURL(OFFSCREEN_URL)],
    });
    if (existing.length > 0) return;
    await chrome.offscreen.createDocument({
      url: OFFSCREEN_URL,
      reasons: [chrome.offscreen.Reason.WORKERS],
      justification: "Run the captcha ONNX model with WebAssembly",
    });
  })().finally(() => (creating = null));
  return creating;
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type === "warmup") {
    ensureOffscreen()
      .then(() => chrome.runtime.sendMessage({ type: "offscreen-warmup" }))
      .then(() => sendResponse({ ok: true }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }
  if (msg?.type !== "solve-captcha") return;
  (async () => {
    await ensureOffscreen();
    return chrome.runtime.sendMessage({ type: "offscreen-infer", tensor: msg.tensor });
  })()
    .then(sendResponse)
    .catch((e) => sendResponse({ ok: false, error: String(e) }));
  return true; // async response
});
