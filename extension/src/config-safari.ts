// Safari replacement for ./config (swapped in by build.mjs --safari).
// Settings are edited in the containing iOS/macOS app, not an options page;
// the background page fetches them from the native handler.
import { type Config, DEFAULT_CONFIG } from "./config";

export { type Config, DEFAULT_CONFIG };

export async function loadConfig(): Promise<Config> {
  try {
    const res = await chrome.runtime.sendMessage({ type: "get-config" });
    if (res?.ok) return { ...DEFAULT_CONFIG, ...res.config }; // older apps don't send verifyCode
    console.warn("[captcha-solver] 讀取 App 設定失敗，使用預設值", res?.error);
  } catch (e) {
    console.warn("[captcha-solver] 讀取 App 設定失敗，使用預設值", e);
  }
  return { ...DEFAULT_CONFIG };
}

export function saveConfig(_config: Config): Promise<void> {
  return Promise.reject(new Error("Safari: settings are edited in the TixExtension app"));
}
