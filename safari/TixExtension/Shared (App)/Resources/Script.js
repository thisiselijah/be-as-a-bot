// Called by ViewController on load and whenever the app returns to the foreground.
//   enabled: true / false, or undefined when the state can't be read
//   canOpenSettings: whether the app can jump to Safari's extension settings
function show(platform, enabled, canOpenSettings) {
    document.body.classList.add(`platform-${platform}`);
    document.body.classList.toggle("can-open", canOpenSettings === true);

    if (typeof enabled === "boolean") {
        document.body.classList.toggle("state-on", enabled);
        document.body.classList.toggle("state-off", !enabled);
    } else {
        document.body.classList.remove("state-on", "state-off");
    }
}

// Called by ViewController if Settings couldn't be opened.
function openSettingsFailed() {
    document.getElementById("open-error").hidden = false;
}

const group = document.getElementById("ticketNumber");
const status = document.getElementById("status");
let statusTimer;

function select(n) {
    for (const b of group.children) b.setAttribute("aria-checked", String(Number(b.value) === n));
}

// Called by ViewController with the stored value.
function loadSettings(ticketNumber, max, groupAvailable) {
    group.replaceChildren();
    for (let i = 0; i <= max; i++) {
        const b = document.createElement("button");
        b.type = "button";
        b.setAttribute("role", "radio");
        b.value = String(i);
        b.textContent = String(i);
        b.addEventListener("click", () => {
            select(i); // optimistic; settingsSaved() confirms
            webkit.messageHandlers.controller.postMessage({ type: "save-settings", ticketNumber: i });
        });
        group.append(b);
    }
    select(ticketNumber);
    document.getElementById("settings-error").hidden = groupAvailable;
}

// Called by ViewController after it wrote the value.
function settingsSaved(ticketNumber) {
    select(ticketNumber);
    status.textContent = "已儲存";
    status.classList.add("visible");
    clearTimeout(statusTimer);
    statusTimer = setTimeout(() => status.classList.remove("visible"), 1200);
}

document.querySelector("button.open-preferences").addEventListener("click", () => {
    webkit.messageHandlers.controller.postMessage("open-preferences");
});
