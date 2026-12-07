export interface Config {
  /** Tickets to pick in #TicketForm_ticketPrice_*; 0 = don't touch the select. */
  ticketNumber: number;
  /** Filled into the verify page's input (#form-ticket-verify); "" = leave it alone. */
  verifyCode: string;
}

export const DEFAULT_CONFIG: Config = { ticketNumber: 1, verifyCode: "" };

export async function loadConfig(): Promise<Config> {
  const stored = await chrome.storage.sync.get({ ...DEFAULT_CONFIG });
  return { ...DEFAULT_CONFIG, ...stored } as Config;
}

export function saveConfig(config: Config): Promise<void> {
  return chrome.storage.sync.set({ ...config });
}
