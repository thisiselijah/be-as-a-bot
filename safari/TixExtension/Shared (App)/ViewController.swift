//
//  ViewController.swift
//  Shared (App)
//
//  Hosts Main.html, which is both the "turn on the extension" page and the
//  settings page. Settings live in the App Group so the extension can read them
//  (see SafariWebExtensionHandler.swift).
//

import WebKit

import SafariServices
#if os(iOS)
import UIKit
typealias PlatformViewController = UIViewController
#elseif os(macOS)
import Cocoa
typealias PlatformViewController = NSViewController
#endif

let extensionBundleIdentifier = "thisiselijah.tixextension.Extension"
/// Must match TixExtension.entitlements and SafariWebExtensionHandler.swift.
let appGroup = "group.thisiselijah.tixextension"
let defaultTicketNumber = 1
let maxTicketNumber = 4
let maxVerifyCodeLength = 64

/// A Swift string as a JavaScript string literal (JSON escaping; works on macOS 10.14,
/// where JSONEncoder can't encode a bare string).
func jsString(_ s: String) -> String {
    let array = String(data: try! JSONSerialization.data(withJSONObject: [s]), encoding: .utf8)!
    return String(array.dropFirst().dropLast()) // ["..."] -> "..."
}

class ViewController: PlatformViewController, WKNavigationDelegate, WKScriptMessageHandler {

    @IBOutlet var webView: WKWebView!

    private let settings = UserDefaults(suiteName: appGroup)
    private var lastEnabled: Bool?

    override func viewDidLoad() {
        super.viewDidLoad()

        self.webView.navigationDelegate = self
        self.webView.configuration.userContentController.add(self, name: "controller")
        self.webView.loadFileURL(Bundle.main.url(forResource: "Main", withExtension: "html")!, allowingReadAccessTo: Bundle.main.resourceURL!)

#if os(iOS)
        // The user turns the extension on in the Settings app, and Safari may report the
        // new state a moment after we're back. Poll while in the foreground instead of
        // querying once on activation.
        let center = NotificationCenter.default
        center.addObserver(forName: UIApplication.didBecomeActiveNotification, object: nil, queue: .main) { [weak self] _ in
            self?.startPolling()
        }
        center.addObserver(forName: UIApplication.willResignActiveNotification, object: nil, queue: .main) { [weak self] _ in
            self?.stopPolling()
        }
#endif
    }

#if os(iOS)
    private var pollTimer: Timer?
    private var pageLoaded = false

    private func startPolling() {
        guard pageLoaded else { return } // didFinish starts it once the page can receive show()
        pollTimer?.invalidate()
        refreshExtensionState()
        pollTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            self?.refreshExtensionState()
        }
    }

    private func stopPolling() {
        pollTimer?.invalidate()
        pollTimer = nil
    }
#endif

    private var ticketNumber: Int {
        settings?.object(forKey: "ticketNumber") as? Int ?? defaultTicketNumber
    }

    private var verifyCode: String {
        settings?.string(forKey: "verifyCode") ?? ""
    }

    /// "fill" (type the captcha in) or "copy" (put it on the clipboard to paste).
    private var captchaMode: String {
        settings?.string(forKey: "captchaMode") == "copy" ? "copy" : "fill"
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        // MARKETING_VERSION / CURRENT_PROJECT_VERSION; release builds get them from the
        // git tag and the CI run number (safari/build-ipa.sh).
        let info = Bundle.main.infoDictionary
        let version = info?["CFBundleShortVersionString"] as? String ?? "?"
        let build = info?["CFBundleVersion"] as? String ?? ""
        webView.evaluateJavaScript("showVersion(\(jsString(version)), \(jsString(build)))")
        webView.evaluateJavaScript("loadSettings(\(ticketNumber), \(maxTicketNumber), \(settings != nil), \(jsString(verifyCode)), \(jsString(captchaMode)))")
#if os(iOS)
        pageLoaded = true
        if UIApplication.shared.applicationState == .active { startPolling() } else { refreshExtensionState() }
#else
        refreshExtensionState()
#endif
    }

    /// Tells the page whether the extension is on, and whether we can jump to its settings.
    /// JS: show(platform, enabled: Bool | undefined, canOpenSettings: Bool)
    private func refreshExtensionState() {
#if os(iOS)
        guard #available(iOS 26.2, *) else {
            // No API to read the state or open Safari's extension settings: text instructions only.
            webView.evaluateJavaScript("show('ios', undefined, false)")
            return
        }
        SFSafariExtensionManager.getStateOfExtension(withIdentifier: extensionBundleIdentifier) { state, error in
            DispatchQueue.main.async {
                guard let state = state else {
                    // Keep showing the last known state rather than flickering to "unknown".
                    NSLog("[tix] getStateOfExtension failed: \(String(describing: error))")
                    if self.lastEnabled == nil { self.webView.evaluateJavaScript("show('ios', undefined, true)") }
                    return
                }
                guard state.isEnabled != self.lastEnabled else { return }
                self.lastEnabled = state.isEnabled
                NSLog("[tix] extension enabled: \(state.isEnabled)")
                self.webView.evaluateJavaScript("show('ios', \(state.isEnabled), true)")
            }
        }
#elseif os(macOS)
        webView.evaluateJavaScript("show('mac', undefined, true)")
        SFSafariExtensionManager.getStateOfSafariExtension(withIdentifier: extensionBundleIdentifier) { state, error in
            guard let state = state, error == nil else { return }
            DispatchQueue.main.async {
                self.webView.evaluateJavaScript("show('mac', \(state.isEnabled), true)")
            }
        }
#endif
    }

    private func openExtensionSettings() {
#if os(iOS)
        guard #available(iOS 26.2, *) else { return }
        SFSafariSettings.openExtensionsSettings(forIdentifiers: [extensionBundleIdentifier]) { error in
            if let error = error {
                self.webView.evaluateJavaScript("openSettingsFailed()")
                NSLog("[tix] openExtensionsSettings failed: \(error)")
            }
        }
#elseif os(macOS)
        SFSafariApplication.showPreferencesForExtension(withIdentifier: extensionBundleIdentifier) { error in
            guard error == nil else { return }
            DispatchQueue.main.async { NSApp.terminate(self) }
        }
#endif
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        // Settings: { type: "save-settings", ticketNumber?: n, verifyCode?: s, captchaMode?: "fill" | "copy" }
        if let body = message.body as? [String: Any], body["type"] as? String == "save-settings" {
            if let n = body["ticketNumber"] as? Int, (0...maxTicketNumber).contains(n) {
                settings?.set(n, forKey: "ticketNumber")
            }
            if let code = body["verifyCode"] as? String {
                let trimmed = code.trimmingCharacters(in: .whitespacesAndNewlines)
                settings?.set(String(trimmed.prefix(maxVerifyCodeLength)), forKey: "verifyCode")
            }
            if let mode = body["captchaMode"] as? String, ["fill", "copy"].contains(mode) {
                settings?.set(mode, forKey: "captchaMode")
            }
            webView.evaluateJavaScript("settingsSaved(\(ticketNumber), \(jsString(verifyCode)), \(jsString(captchaMode)))")
            return
        }

        if message.body as? String == "open-preferences" {
            openExtensionSettings()
        }
    }

}
