import { type Config, DEFAULT_CONFIG, loadConfig } from "./config";
import { copyCaptcha } from "./copy";
import { check as checkBox, fillText, selectValue } from "./input";
import { preprocess } from "./preprocess";

const IMG_SELECTOR = "#TicketForm_verifyCode-image";
const INPUT_SELECTOR = "#TicketForm_verifyCode";
const AGREE_SELECTOR = "#TicketForm_agree";
const VERIFY_SELECTOR = "#form-ticket-verify > div.col-md-12.col-xs-12.text-center.py-3.promo-box > input";
const TAG = "[captcha-solver]";

// Checkboxes we already handled; if the user unchecks one, leave it unchecked.
const agreed = new WeakSet<HTMLInputElement>();

function checkAgree(): void {
  const box = document.querySelector<HTMLInputElement>(AGREE_SELECTOR);
  if (!(box instanceof HTMLInputElement) || agreed.has(box)) return;
  agreed.add(box);
  if (!box.checked && !box.disabled) {
    void checkBox(box).then((how) => console.info(TAG, "已勾選", AGREE_SELECTOR, how));
  }
}

let config: Config | null = null;
const priced = new WeakSet<HTMLSelectElement>();

/**
 * Pick the configured ticket count in the first usable #TicketForm_ticketPrice_*
 * select. If that exact count isn't offered, take the largest one below it.
 */
function checkTicketPrice(): void {
  const n = config?.ticketNumber ?? 0;
  if (n <= 0) return;
  const selects = document.querySelectorAll<HTMLSelectElement>('select[id^="TicketForm_ticketPrice_"]');
  for (const sel of selects) {
    if (sel.disabled) continue;
    if (priced.has(sel)) return; // already handled one; never fill a second ticket type
    const values = Array.from(sel.options, (o) => o.value)
      .filter((v) => /^\d+$/.test(v) && Number(v) > 0 && Number(v) <= n)
      .sort((a, b) => Number(b) - Number(a));
    if (values.length === 0) continue; // sold out / no option for this type, try the next
    priced.add(sel);
    void selectValue(sel, values[0]).then((how) => console.info(TAG, `已選擇 ${values[0]} 張`, `#${sel.id}`, how));
    return;
  }
}

// Verify inputs we already handled; a value the user types afterwards is kept.
const verified = new WeakSet<HTMLInputElement>();

/** Pre-fill the verify page's code (e.g. presale code) from the settings, once per input. */
function checkVerifyCode(): void {
  const code = config?.verifyCode ?? "";
  if (!code) return;
  const input = document.querySelector<HTMLInputElement>(VERIFY_SELECTOR);
  if (!(input instanceof HTMLInputElement) || verified.has(input)) return;
  verified.add(input);
  if (input.value || input.disabled || input.readOnly) return; // don't overwrite what's there
  void fillText(input, code, config?.typePerChar).then((how) => console.info(TAG, "已填入驗證碼", VERIFY_SELECTOR, how));
}

let solvedSrc: string | null = null; // src of the captcha we already filled
let pending = false;
const watched = new WeakSet<HTMLImageElement>();

function readPixels(img: HTMLImageElement): { data: Uint8ClampedArray; w: number; h: number } {
  const w = img.naturalWidth;
  const h = img.naturalHeight;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  ctx.fillStyle = "#fff"; // flatten transparency onto white
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(img, 0, 0, w, h);
  return { data: ctx.getImageData(0, 0, w, h).data, w, h };
}

async function solve(img: HTMLImageElement): Promise<void> {
  if (pending || !img.complete || img.naturalWidth === 0) return;
  const src = img.currentSrc || img.src;
  if (src === solvedSrc) return;

  const input = document.querySelector<HTMLInputElement>(INPUT_SELECTOR);
  if (!input) {
    console.warn(TAG, `找到驗證碼圖片，但沒有 ${INPUT_SELECTOR}`);
    return;
  }

  pending = true;
  try {
    let pixels;
    try {
      pixels = readPixels(img);
    } catch (e) {
      console.error(TAG, "無法讀取圖片像素（可能是跨網域圖片）", e);
      solvedSrc = src;
      return;
    }
    const tensor = preprocess(pixels.data, pixels.w, pixels.h);
    const res = await chrome.runtime.sendMessage({ type: "solve-captcha", tensor: Array.from(tensor) });
    if (!res?.ok) throw new Error(res?.error ?? "no response");
    // The captcha may have been refreshed while we were waiting.
    if ((img.currentSrc || img.src) !== src) return;
    solvedSrc = src;
    // The answer is ready before the settings only if the app is slow to reply.
    const { captchaMode, typePerChar } = config ?? (await configReady);
    if (captchaMode === "copy") {
      if (await copyCaptcha(res.text, input)) console.info(TAG, "已複製", res.text);
    } else {
      const how = await fillText(input, res.text, typePerChar);
      console.info(TAG, "已填入", res.text, how);
    }
  } catch (e) {
    console.error(TAG, "辨識失敗", e);
  } finally {
    pending = false;
    // If the image changed during inference, solve the new one.
    if ((img.currentSrc || img.src) !== solvedSrc && img.isConnected) void solve(img);
  }
}

let warmedUp = false;

function check(): void {
  checkAgree();
  checkTicketPrice();
  checkVerifyCode();
  const img = document.querySelector<HTMLImageElement>(IMG_SELECTOR);
  if (!warmedUp && (img || document.querySelector(INPUT_SELECTOR))) {
    // Load the model while the captcha image is still downloading.
    warmedUp = true;
    chrome.runtime.sendMessage({ type: "warmup" }).catch(() => {});
  }
  if (!(img instanceof HTMLImageElement)) return;
  if (!watched.has(img)) {
    watched.add(img);
    // Fires on first load and every time the captcha is refreshed (src changes).
    img.addEventListener("load", () => void solve(img));
  }
  void solve(img);
}

const configReady: Promise<Config> = loadConfig()
  .catch(() => ({ ...DEFAULT_CONFIG }))
  .then((c) => {
    config = c;
    check();
    return c;
  });
chrome.storage.onChanged.addListener(() => loadConfig().then((c) => (config = c)));

check();
// Runs at document_start, so observe `document` (documentElement may not exist yet).
new MutationObserver(check).observe(document, {
  childList: true,
  subtree: true,
  attributes: true,
  attributeFilter: ["src", "id"],
});
