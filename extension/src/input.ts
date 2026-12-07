// Chrome: fill form controls with trusted events (Event.isTrusted === true).
// The control is focused here, then the background types into it through
// chrome.debugger (CDP Input.dispatchKeyEvent), so the page sees the same
// keydown / keypress / input / keyup events as real typing. As for a person,
// a text field's change event fires when focus leaves it.
//
// Falls back to ./input-synthetic (isTrusted === false) when the debugger can't
// be used (e.g. the user closed Chrome's "started debugging this browser" bar)
// or the control doesn't end up with the expected value.
// The Safari build replaces this module with ./input-synthetic (see build.mjs).
import * as synthetic from "./input-synthetic";
import type { FillMethod } from "./input-synthetic";

export type { FillMethod };

type Action = { action: "type"; text: string } | { action: "press"; key: "Space" };

// Keys go to whatever has focus, so fill one control at a time.
let queue: Promise<unknown> = Promise.resolve();
function serial<T>(fn: () => Promise<T>): Promise<T> {
  const run = queue.then(fn, fn);
  queue = run.catch(() => {});
  return run;
}

/** Focus `el` and have the background send the keys. True if all were delivered. */
async function sendKeys(el: HTMLElement, action: Action): Promise<boolean> {
  if (document.activeElement !== el) return false;
  try {
    const res = await chrome.runtime.sendMessage({ type: "trusted-input", ...action });
    return res?.ok === true;
  } catch {
    return false;
  }
}

/** Replace the text of an <input> by typing it. */
export function fillText(input: HTMLInputElement, text: string): Promise<FillMethod> {
  return serial(async () => {
    input.focus();
    input.select(); // typing replaces whatever is there
    const typed = await sendKeys(input, { action: "type", text });
    if (typed && input.value === text) return "trusted";
    return synthetic.fillText(input, text);
  });
}

/** Check a checkbox by pressing Space on it. */
export function check(box: HTMLInputElement): Promise<FillMethod> {
  return serial(async () => {
    if (box.checked) return "trusted";
    box.focus();
    const pressed = await sendKeys(box, { action: "press", key: "Space" });
    if (pressed && box.checked) return "trusted";
    return synthetic.check(box);
  });
}

/** Select an option by typing its label on the focused (closed) <select>, as type-ahead does. */
export function selectValue(select: HTMLSelectElement, value: string): Promise<FillMethod> {
  return serial(async () => {
    const option = Array.from(select.options).find((o) => o.value === value);
    const label = option?.text.trim().split(/\s+/)[0] ?? "";
    select.focus();
    const typed = label !== "" && (await sendKeys(select, { action: "type", text: label }));
    if (typed && select.value === value) return "trusted";
    return synthetic.selectValue(select, value);
  });
}
