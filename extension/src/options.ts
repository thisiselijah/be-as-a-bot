import { loadConfig, saveConfig } from "./config";

const form = document.querySelector<HTMLFormElement>("#form")!;
const ticketNumber = document.querySelector<HTMLSelectElement>("#ticketNumber")!;
const MAX_TICKETS = 4;

for (let i = 0; i <= MAX_TICKETS; i++) ticketNumber.add(new Option(String(i), String(i)));
const status = document.querySelector<HTMLElement>("#status")!;

loadConfig().then((c) => (ticketNumber.value = String(Math.min(c.ticketNumber, MAX_TICKETS))));

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  await saveConfig({ ticketNumber: Number(ticketNumber.value) });
  status.textContent = "已儲存";
  setTimeout(() => (status.textContent = ""), 1500);
});
