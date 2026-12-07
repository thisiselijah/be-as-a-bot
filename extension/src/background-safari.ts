// Safari background page (non-persistent). Safari has no chrome.offscreen, but
// its background is a real page, so onnxruntime-web runs here directly.
import { getSession, infer, numThreads } from "./infer";

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type === "warmup") {
    getSession()
      .then(() => sendResponse({ ok: true, threads: numThreads() }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }
  if (msg?.type === "get-config") {
    // Settings live in the app's App Group; SafariWebExtensionHandler.swift reads them.
    // Safari ignores the application id argument.
    chrome.runtime
      .sendNativeMessage("application.id", { type: "get-config" })
      .then(sendResponse)
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }
  if (msg?.type === "copy-text") {
    // The page can't write the clipboard without a user gesture; the native handler can.
    chrome.runtime
      .sendNativeMessage("application.id", { type: "copy-text", text: String(msg.text ?? "") })
      .then(sendResponse)
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }
  if (msg?.type !== "solve-captcha") return;
  infer(msg.tensor)
    .then((text) => sendResponse({ ok: true, text }))
    .catch((e) => sendResponse({ ok: false, error: String(e) }));
  return true; // async response
});
