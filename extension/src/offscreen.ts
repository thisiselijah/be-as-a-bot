import { getSession, infer, numThreads } from "./infer";

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type === "offscreen-warmup") {
    getSession()
      .then(() => sendResponse({ ok: true, threads: numThreads() }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }
  if (msg?.type !== "offscreen-infer") return;
  infer(msg.tensor)
    .then((text) => sendResponse({ ok: true, text }))
    .catch((e) => sendResponse({ ok: false, error: String(e) }));
  return true;
});
