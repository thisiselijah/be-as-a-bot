//
//  SafariWebExtensionHandler.swift
//  Shared (Extension)
//
//  Answers browser.runtime.sendNativeMessage from the extension's background
//  page. Settings are written by the containing app into the shared App Group.
//

import SafariServices
import os.log

/// Must match TixExtension.entitlements and ViewController.swift.
private let appGroup = "group.thisiselijah.tixextension"

/// SFExtensionMessageKey ("message") is only declared on iOS 15 / macOS 11+.
private let messageKey: String = {
    if #available(iOS 15.0, macOS 11.0, *) { return SFExtensionMessageKey }
    return "message"
}()

class SafariWebExtensionHandler: NSObject, NSExtensionRequestHandling {

    func beginRequest(with context: NSExtensionContext) {
        let request = context.inputItems.first as? NSExtensionItem
        let message = request?.userInfo?[messageKey] as? [String: Any]

        var reply: [String: Any] = ["ok": false, "error": "unknown message"]
        if message?["type"] as? String == "get-config" {
            if let defaults = UserDefaults(suiteName: appGroup) {
                // Missing key = never configured in the app: use the extension default (1).
                let ticketNumber = defaults.object(forKey: "ticketNumber") as? Int ?? 1
                let verifyCode = defaults.string(forKey: "verifyCode") ?? ""
                reply = ["ok": true, "config": ["ticketNumber": ticketNumber, "verifyCode": verifyCode]]
            } else {
                reply = ["ok": false, "error": "App Group \(appGroup) unavailable"]
            }
        }
        os_log(.default, "[tix] native message %@ -> %@", String(describing: message), String(describing: reply))

        let response = NSExtensionItem()
        response.userInfo = [messageKey: reply]
        context.completeRequest(returningItems: [response], completionHandler: nil)
    }

}
