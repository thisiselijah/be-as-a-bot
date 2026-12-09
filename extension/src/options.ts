import { loadConfig, saveConfig } from "./config";

const form = document.querySelector<HTMLFormElement>("#form")!;
const ticketNumber = document.querySelector<HTMLSelectElement>("#ticketNumber")!;
const verifyCode = document.querySelector<HTMLInputElement>("#verifyCode")!;
const typePerChar = document.querySelector<HTMLInputElement>("#typePerChar")!;
const MAX_TICKETS = 4;

document.querySelector<HTMLElement>("#version")!.textContent = chrome.runtime.getManifest().version;

for (let i = 0; i <= MAX_TICKETS; i++) ticketNumber.add(new Option(String(i), String(i)));
const status = document.querySelector<HTMLElement>("#status")!;

let current = await loadConfig();
{
  const c = current;
  ticketNumber.value = String(Math.min(c.ticketNumber, MAX_TICKETS));
  verifyCode.value = c.verifyCode;
  typePerChar.checked = c.typePerChar;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  verifyCode.value = verifyCode.value.trim();
  current = {
    ...current,
    ticketNumber: Number(ticketNumber.value),
    verifyCode: verifyCode.value,
    typePerChar: typePerChar.checked,
  };
  await saveConfig(current); // keeps settings this page doesn't show
  status.textContent = "已儲存";
  setTimeout(() => (status.textContent = ""), 1500);
});
