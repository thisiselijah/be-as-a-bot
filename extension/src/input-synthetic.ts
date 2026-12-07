// Fill form controls with script-made events (Event.isTrusted === false).
// The Safari build uses this as ./input (no chrome.debugger there); the Chrome
// build falls back to it when the debugger can't be used.
// Every function resolves to how the control was filled, for the console log.

export type FillMethod = "trusted" | "synthetic";

/** Replace the text of an <input> and fire input / change. */
// `_perChar` is accepted to match ./input; script events set the whole value at once.
export async function fillText(input: HTMLInputElement, text: string, _perChar = false): Promise<FillMethod> {
  // Use the native setter so frameworks (React/Vue) see the change.
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
  setter ? setter.call(input, text) : (input.value = text);
  input.dispatchEvent(new Event("input", { bubbles: true }));
  input.dispatchEvent(new Event("change", { bubbles: true }));
  return "synthetic";
}

/** Check a checkbox; click() toggles it and fires click / input / change. */
export async function check(box: HTMLInputElement): Promise<FillMethod> {
  if (!box.checked) box.click();
  return "synthetic";
}

/** Select the option with this value and fire input / change. */
export async function selectValue(select: HTMLSelectElement, value: string): Promise<FillMethod> {
  select.value = value;
  select.dispatchEvent(new Event("input", { bubbles: true }));
  select.dispatchEvent(new Event("change", { bubbles: true }));
  return "synthetic";
}
