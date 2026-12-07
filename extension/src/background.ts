// Service worker: relays solve requests from content scripts to the offscreen
// document, where onnxruntime-web (WASM) runs the model, and types into form
// controls for src/input.ts through chrome.debugger.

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

// ---- Trusted input (src/input.ts) ----
// Keys sent through the debugger arrive as real input: Event.isTrusted === true.
// While attached, Chrome shows "tix_extension started debugging this browser".

const DEBUGGER_VERSION = "1.3";
const attached = new Map<number, Promise<void>>();

function attach(tabId: number): Promise<void> {
  let p = attached.get(tabId);
  if (!p) {
    p = chrome.debugger.attach({ tabId }, DEBUGGER_VERSION).catch((e: unknown) => {
      // A restarted service worker forgets it attached before; the session is still ours.
      if (String(e).includes("already attached")) return;
      attached.delete(tabId);
      throw e;
    });
    attached.set(tabId, p);
  }
  return p;
}

chrome.debugger.onDetach.addListener((source, reason) => {
  if (source.tabId === undefined) return;
  attached.delete(source.tabId);
  // The user closed the debugging bar: respect that for the rest of the browser session.
  if (reason === "canceled_by_user") void chrome.storage.session.set({ debuggerDeclined: true });
});

interface Key {
  key: string;
  code: string;
  windowsVirtualKeyCode: number;
  text: string;
  unmodifiedText: string;
  modifiers: number;
}

const SHIFT = 8;

/** Key event fields for a character, or null for ones without a plain key (inserted as text). */
function keyFor(ch: string): Key | null {
  if (/^[a-zA-Z]$/.test(ch)) {
    const upper = ch.toUpperCase();
    const shifted = ch === upper;
    return { key: ch, code: `Key${upper}`, windowsVirtualKeyCode: upper.charCodeAt(0), text: ch, unmodifiedText: ch.toLowerCase(), modifiers: shifted ? SHIFT : 0 };
  }
  if (/^[0-9]$/.test(ch)) {
    return { key: ch, code: `Digit${ch}`, windowsVirtualKeyCode: ch.charCodeAt(0), text: ch, unmodifiedText: ch, modifiers: 0 };
  }
  if (ch === " ") return { key: " ", code: "Space", windowsVirtualKeyCode: 32, text: " ", unmodifiedText: " ", modifiers: 0 };
  return null;
}

async function pressKey(target: chrome.debugger.Debuggee, k: Key): Promise<void> {
  // keyDown with text = keydown + keypress + input; keyUp = keyup.
  await chrome.debugger.sendCommand(target, "Input.dispatchKeyEvent", { type: "keyDown", ...k });
  const { text: _text, unmodifiedText: _unmodified, ...up } = k;
  await chrome.debugger.sendCommand(target, "Input.dispatchKeyEvent", { type: "keyUp", ...up });
}

/** Types `text` (or presses Space) into whatever has focus in the tab. */
async function trustedInput(tabId: number, msg: { action: string; text?: string }): Promise<void> {
  const { debuggerDeclined } = await chrome.storage.session.get("debuggerDeclined");
  if (debuggerDeclined) throw new Error("the debugging bar was closed; using synthetic events");
  await attach(tabId);
  const target = { tabId };
  const chars = msg.action === "press" ? [" "] : [...(msg.text ?? "")];
  for (const ch of chars) {
    const k = keyFor(ch);
    if (k) await pressKey(target, k);
    else await chrome.debugger.sendCommand(target, "Input.insertText", { text: ch });
  }
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg?.type === "trusted-input") {
    const tabId = sender.tab?.id;
    if (tabId === undefined) return;
    trustedInput(tabId, msg)
      .then(() => sendResponse({ ok: true }))
      .catch((e) => sendResponse({ ok: false, error: String(e) }));
    return true;
  }
  if (msg?.type === "warmup") {
    // Attach early too, so the captcha doesn't wait for it.
    if (sender.tab?.id !== undefined) {
      chrome.storage.session.get("debuggerDeclined").then(({ debuggerDeclined }) => {
        if (!debuggerDeclined) attach(sender.tab!.id!).catch(() => {});
      });
    }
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
