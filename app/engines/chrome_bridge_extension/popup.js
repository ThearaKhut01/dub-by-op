function renderBridgeState(state) {
  const pill = document.getElementById("status");
  const port = (state && state.port) || 20199;
  if (state && state.connected) {
    pill.textContent = "LIVE :" + port;
    pill.className = "pill ok";
  } else {
    pill.textContent = "WAITING APP";
    pill.className = "pill off";
  }
  document.getElementById("country").textContent = (state && state.country) || "--";
  document.getElementById("ip").textContent = (state && state.ip) || "--";
  document.getElementById("warp").textContent = (state && state.warp) || "off";
  document.getElementById("served").textContent = String((state && state.served) || 0);
  document.getElementById("avg").textContent = ((state && state.avgMs) || 0) + " ms";
}

chrome.storage.local.get("bridgeState", (result) => renderBridgeState(result && result.bridgeState));
chrome.storage.onChanged.addListener((changes) => {
  if (changes.bridgeState) renderBridgeState(changes.bridgeState.newValue);
});
const URBAN_VPN_STORE_URL =
  "https://chromewebstore.google.com/detail/urban-vpn-proxy/eppiocemhmnlbhjplcgkofciiegomcon";
document.getElementById("urban").onclick = () => {
  chrome.tabs.create({ url: URBAN_VPN_STORE_URL });
};
const wakeButton = document.getElementById("wake");
const WAKE_LABEL = "Reconnect / Refresh VPN Country";

function requestGeoRefresh(attempt) {
  chrome.runtime.sendMessage({ type: "refresh_geo" }, (response) => {
    if (chrome.runtime.lastError || !response) {
      if ((attempt || 0) < 3) {
        setTimeout(() => requestGeoRefresh((attempt || 0) + 1), 600);
        return;
      }
      wakeButton.disabled = false;
      wakeButton.textContent = WAKE_LABEL;
      return;
    }
    if (response.state) renderBridgeState(response.state);
    wakeButton.disabled = false;
    wakeButton.textContent = WAKE_LABEL;
  });
}

wakeButton.onclick = () => {
  wakeButton.disabled = true;
  wakeButton.textContent = "Refreshing VPN country...";
  chrome.runtime.sendMessage({ type: "wake_bridge" }, () => {
    setTimeout(() => requestGeoRefresh(0), 250);
  });
};
