// "Copy" mode for the image captcha (Safari app setting "複製到剪貼簿"):
// instead of filling the field from a script (Event.isTrusted === false), put
// the answer on the clipboard and let the user paste it when they tap the field,
// so the page gets a real, trusted paste / input event. Nothing is shown on the
// page.
//
// Two writes:
// 1. Right away, through the native extension handler (UIPasteboard): the page
//    can't write the clipboard without a user gesture. Long-press → Paste works.
// 2. When the user taps the field, from the page itself (that tap is the gesture).
//    The iOS 27 keyboard only offers its Paste suggestion for something the
//    foreground app (Safari) copied; it ignores the extension's write.

const answers = new WeakMap<HTMLInputElement, string>();

async function nativeCopy(text: string): Promise<boolean> {
  try {
    const res = await chrome.runtime.sendMessage({ type: "copy-text", text });
    if (res?.ok === true) return true;
    console.warn("[captcha-solver] App 寫入剪貼簿失敗", res?.error);
  } catch (e) {
    console.warn("[captcha-solver] App 寫入剪貼簿失敗", e);
  }
  return false;
}

function copyOnTap(this: HTMLInputElement): void {
  const text = answers.get(this);
  if (!text || this.value === text) return; // already pasted
  navigator.clipboard?.writeText(text).catch((e) => console.warn("[captcha-solver] 點擊時複製失敗", e));
}

/** Put `text` on the clipboard now, and again whenever the user taps `input`. */
export async function copyCaptcha(text: string, input: HTMLInputElement): Promise<boolean> {
  if (!answers.has(input)) {
    // touchend and click both count as a user gesture in WebKit; writing twice is harmless.
    input.addEventListener("touchend", copyOnTap);
    input.addEventListener("click", copyOnTap);
  }
  answers.set(input, text); // a refreshed captcha replaces the answer
  return nativeCopy(text);
}
