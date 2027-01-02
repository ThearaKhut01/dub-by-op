// Dub by OP — MV3 service worker: keeps the offscreen bridge worker alive and
// rewrites Edge-TTS handshake headers to match Microsoft Edge's own extension.
const RULE_ID = 1001;

async function installEdgeHeaderRule() {
  try {
    await chrome.declarativeNetRequest.updateDynamicRules({
      removeRuleIds: [RULE_ID],
      addRules: [
        {
          id: RULE_ID,
          priority: 1,
          action: {
            type: "modifyHeaders",
            requestHeaders: [
              { header: "Origin", operation: "set", value: "chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold" },
              {
                header: "User-Agent",
                operation: "set",
                value: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36 Edg/143.0.0.0"
              },
              { header: "Pragma", operation: "set", value: "no-cache" },
              { header: "Cache-Control", operation: "set", value: "no-cache" }
            ]
          },
          condition: {
            urlFilter: "||speech.platform.bing.com",
            resourceTypes: ["websocket"]
          }
        }
      ]
    });
  } catch (err) {
    console.warn("Edge header rule failed:", err);
  }
}

async function ensureOffscreen() {
  try {
    if (chrome.offscreen && chrome.offscreen.hasDocument) {
      const exists = await chrome.offscreen.hasDocument();
      if (exists) return;
    }
    await chrome.offscreen.createDocument({
      url: "offscreen.html",
      reasons: ["WORKERS"],
      justification: "Runs the Edge-TTS bridge WebSocket inside this profile."
    });
  } catch (err) {
    try {
      await chrome.offscreen.createDocument({
        url: "offscreen.html",
        reasons: ["WORKERS"],
        justification: "Runs the Edge-TTS bridge WebSocket inside this profile."
      });
    } catch {}
  }
}

chrome.runtime.onInstalled.addListener(() => {
  installEdgeHeaderRule();
  ensureOffscreen();
});

chrome.runtime.onStartup.addListener(() => {
  installEdgeHeaderRule();
  ensureOffscreen();
});

chrome.alarms.create("bridge_keepalive", { periodInMinutes: 0.5 });
chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm && alarm.name === "bridge_keepalive") ensureOffscreen();
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg && msg.type === "bridge_state_update") {
    try {
      chrome.storage.local.set({ bridgeState: msg.state });
      const ok = !!msg.state?.connected;
      const badge = ok ? (msg.state?.country || "ON") : "OFF";
      chrome.action.setBadgeText({ text: String(badge).slice(0, 4) });
      chrome.action.setBadgeBackgroundColor({ color: ok ? "#10b981" : "#ef4444" });
    } catch {}
    sendResponse({ ok: true });
    return true;
  }
  if (msg && msg.type === "wake_bridge") {
    ensureOffscreen().then(() => sendResponse({ ok: true }));
    return true;
  }
  return false;
});

installEdgeHeaderRule();
ensureOffscreen();
