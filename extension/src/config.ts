export interface Config {
  /** Tickets to pick in #TicketForm_ticketPrice_*; 0 = don't touch the select. */
  ticketNumber: number;
  /** Filled into the verify page's input (#form-ticket-verify); "" = leave it alone. */
  verifyCode: string;
  /**
   * What to do with the recognized captcha: "fill" types it into the field; "copy"
   * puts it on the clipboard for the user to paste (a trusted paste event). Only
   * the Safari app offers "copy"; Chrome fills with trusted key events anyway.
   */
  captchaMode: "fill" | "copy";
  /** Chrome: type text fields one key at a time with pauses, instead of all at once. */
  typePerChar: boolean;
}

export const DEFAULT_CONFIG: Config = { ticketNumber: 1, verifyCode: "", captchaMode: "fill", typePerChar: false };

export async function loadConfig(): Promise<Config> {
  const stored = await chrome.storage.sync.get({ ...DEFAULT_CONFIG });
  return { ...DEFAULT_CONFIG, ...stored } as Config;
}

export function saveConfig(config: Config): Promise<void> {
  return chrome.storage.sync.set({ ...config });
}
