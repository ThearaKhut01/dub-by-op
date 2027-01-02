// DubVibe — persistent offscreen bridge worker.
// Connects to the DubVibe local hub and runs Edge-TTS WebSocket sessions from
// inside this Chrome profile, so they egress through its VPN.
let bridgeUrl = "ws://127.0.0.1:20199";
const DEFAULT_TTS_TIMEOUT_MS = 20000;
const workerId = "chrome_" + Math.random().toString(36).slice(2, 8);
let bridgeWs = null;
let geo = { country: "??", ip: "", colo: "", warp: "off" };
let geoAt = 0;
let geoErr = "";
let served = 0;
let totalMs = 0;
let lastErr = "";
let reconnectTimer = null;
let connecting = false;

const Proto = globalThis.DubVibeBridgeProtocol || {
  parseMetadataPayload: () => [],
  parseTextFrame: () => ({ path: "", headers: "", body: "" }),
  parseBinaryFrame: () => ({ path: "", headers: "", payload: new Uint8Array(0) }),
  decodeUtf8: (b) => String.fromCharCode.apply(null, b || []),
};

async function loadBridgeUrl() {
  try {
    const resp = await fetch(chrome.runtime.getURL("bridge_config.json"), { cache: "no-store" });
    if (resp.ok) {
      const cfg = await resp.json();
      if (cfg && typeof cfg.url === "string" && cfg.url.startsWith("ws://")) {
        bridgeUrl = cfg.url;
      }
    }
  } catch {}
  return bridgeUrl;
}

function portFromUrl(url) {
  const m = /:(\d+)(?:\/|$)/.exec(String(url || ""));
  return m ? Number(m[1]) : 20199;
}

function avgMs() {
  return served > 0 ? Math.round(totalMs / served) : 0;
}

function pushState(connected) {
  try {
    chrome.runtime.sendMessage({
      type: "bridge_state_update",
      state: {
        connected: !!connected,
        workerId,
        country: geo.country || "??",
        ip: geo.ip || "",
        colo: geo.colo || "",
        warp: geo.warp || "off",
        geoAt,
        geoError: geoErr || "",
        served,
        avgMs: avgMs(),
        port: portFromUrl(bridgeUrl),
        url: bridgeUrl,
        lastErr: lastErr || "",
      },
    });
  } catch {}
}

function sendHello(ws) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  try {
    ws.send(
      JSON.stringify({
        type: "hello",
        workerId,
        country: geo.country || "??",
        ip: geo.ip || "",
        colo: geo.colo || "",
        warp: geo.warp || "off",
        geoAt,
        geoError: geoErr || "",
        served,
        avgMs: avgMs(),
      })
    );
  } catch {}
}

function parseTrace(text) {
  const out = {};
  String(text || "")
    .split(/\r?\n/)
    .forEach((line) => {
      const i = line.indexOf("=");
      if (i > 0) out[line.slice(0, i).trim()] = line.slice(i + 1).trim();
    });
  return out;
}

async function refreshGeo() {
  try {
    const resp = await fetch("https://www.cloudflare.com/cdn-cgi/trace?ts=" + Date.now(), {
      cache: "no-store",
      credentials: "omit",
    });
    if (!resp.ok) throw new Error("trace HTTP " + resp.status);
    const data = parseTrace(await resp.text());
    if (!data.ip) throw new Error("trace response missing ip");
    const country = (data.loc || "??").toUpperCase().slice(0, 8) || "??";
    geo = {
      country,
      ip: String(data.ip || "").slice(0, 64),
      colo: String(data.colo || "").slice(0, 16),
      warp: String(data.warp || "off").toLowerCase().slice(0, 16) || "off",
    };
    geoAt = Date.now();
    geoErr = "";
  } catch (e) {
    geoErr = "geo: " + String(e && e.message ? e.message : e).slice(0, 120);
    lastErr = geoErr;
  }
  if (bridgeWs && bridgeWs.readyState === WebSocket.OPEN) sendHello(bridgeWs);
  pushState(!!(bridgeWs && bridgeWs.readyState === WebSocket.OPEN));
  return stateSnapshot();
}

function stateSnapshot() {
  return {
    connected: !!(bridgeWs && bridgeWs.readyState === WebSocket.OPEN),
    workerId,
    country: geo.country || "??",
    ip: geo.ip || "",
    colo: geo.colo || "",
    warp: geo.warp || "off",
    geoAt,
    geoError: geoErr || "",
    served,
    avgMs: avgMs(),
    port: portFromUrl(bridgeUrl),
    url: bridgeUrl,
    lastErr: lastErr || "",
  };
}

if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.onMessage) {
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || typeof msg !== "object") return false;
    if (msg.type === "refresh_geo") {
      refreshGeo()
        .then((state) => sendResponse({ ok: !state.geoError, state }))
        .catch((e) => sendResponse({ ok: false, error: String(e) }));
      return true;
    }
    if (msg.type === "bridge_state_get") {
      sendResponse({ ok: true, state: stateSnapshot() });
      return false;
    }
    return false;
  });
}

function uint8ToBase64(bytes) {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function runTts(req, ws) {
  return new Promise((resolve) => {
    const id = String(req.id || "");
    const boundary = req.boundary === "WordBoundary" ? "WordBoundary" : "SentenceBoundary";
    const requestedTimeout = Number(req.timeoutMs);
    const timeoutMs = Number.isFinite(requestedTimeout)
      ? Math.min(60000, Math.max(1500, requestedTimeout))
      : DEFAULT_TTS_TIMEOUT_MS;
    const started = performance.now();
    const audioChunks = [];
    const wordEvents = [];
    const sentenceEvents = [];
    let totalBytes = 0;
    let finished = false;
    let edgeWs = null;

    const finish = (res) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      try {
        if (edgeWs && edgeWs.readyState <= 1) edgeWs.close();
      } catch {}
      if (res.ok) {
        served += 1;
        totalMs += Math.round(performance.now() - started);
      } else {
        lastErr = String(res.error || "tts failed").slice(0, 200);
      }
      try {
        if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(res));
      } catch {}
      resolve();
    };

    const timer = setTimeout(
      () =>
        finish({
          type: "tts_res",
          id,
          ok: false,
          error: "Edge TTS timeout after " + Math.round(timeoutMs / 1000) + "s",
        }),
      timeoutMs
    );

    const collectMetadata = (body) => {
      const events = Proto.parseMetadataPayload(body);
      for (const ev of events) {
        if (ev.type === "WordBoundary") wordEvents.push(ev);
        else sentenceEvents.push(ev);
      }
    };

    try {
      edgeWs = new WebSocket(req.wsUrl);
      edgeWs.binaryType = "arraybuffer";
      edgeWs.onopen = () => {
        try {
          edgeWs.send(req.speechConfig);
          edgeWs.send(req.ssml);
        } catch (e) {
          finish({ type: "tts_res", id, ok: false, error: "send failed: " + String(e) });
        }
      };
      edgeWs.onmessage = (event) => {
        if (finished) return;
        try {
          if (typeof event.data === "string") {
            const frame = Proto.parseTextFrame(event.data);
            if (frame.path === "audio.metadata") collectMetadata(frame.body);
            else if (frame.path === "turn.end") {
              if (totalBytes < 100) {
                finish({ type: "tts_res", id, ok: false, error: "Edge TTS returned no audio" });
                return;
              }
              const events = boundary === "WordBoundary" ? wordEvents : sentenceEvents;
              finish({
                type: "tts_res",
                id,
                ok: true,
                audioBase64: uint8ToBase64(
                  (() => {
                    const all = new Uint8Array(totalBytes);
                    let off = 0;
                    for (const c of audioChunks) {
                      all.set(c, off);
                      off += c.length;
                    }
                    return all;
                  })()
                ),
                events,
                bytes: totalBytes,
                elapsedMs: Math.round(performance.now() - started),
              });
            }
          } else if (event.data instanceof ArrayBuffer) {
            const bytes = new Uint8Array(event.data);
            const frame = Proto.parseBinaryFrame(bytes);
            if (frame.path === "audio") {
              audioChunks.push(frame.payload);
              totalBytes += frame.payload.length;
            } else if (frame.path === "audio.metadata") {
              collectMetadata(Proto.decodeUtf8(frame.payload));
            }
          }
        } catch (e) {
          finish({ type: "tts_res", id, ok: false, error: "parse failed: " + String(e) });
        }
      };
      edgeWs.onerror = () => {
        finish({ type: "tts_res", id, ok: false, error: "Edge TTS WebSocket error" });
      };
      edgeWs.onclose = (ev) => {
        if (!finished) {
          finish({
            type: "tts_res",
            id,
            ok: false,
            error:
              totalBytes > 0
                ? "Edge TTS closed before turn.end (close " + (ev.code || 1006) + ")"
                : "Edge TTS closed before audio (close " + (ev.code || 1006) + ")",
          });
        }
      };
    } catch (e) {
      finish({ type: "tts_res", id, ok: false, error: "connect failed: " + String(e) });
    }
  });
}

function scheduleReconnect(delay) {
  if (reconnectTimer) return;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    connectBridge();
  }, Math.max(500, delay || 1500));
}

// Chrome 147+ Local Network Access blocks ws://127.0.0.1 from an extension
// origin without a user-granted permission prompt. An iframe served from the
// hub's own loopback origin is exempt, so it owns the socket and relays frames.
let activeRelay = null;

function makeRelaySocket(iframe, origin) {
  const sock = {
    readyState: WebSocket.CONNECTING,
    onopen: null,
    onmessage: null,
    onclose: null,
    onerror: null,
    _closedEmitted: false,
    send(data) {
      if (sock.readyState !== WebSocket.OPEN || !iframe.contentWindow) {
        throw new Error("bridge relay is not open");
      }
      const text = typeof data === "string" ? data : JSON.stringify(data);
      iframe.contentWindow.postMessage({ type: "hub_send", data: text }, origin);
    },
    close() {
      sock._markClosed(1000);
      try {
        iframe.remove();
      } catch {}
    },
    _markClosed(code) {
      sock.readyState = WebSocket.CLOSED;
      if (sock._closedEmitted) return;
      sock._closedEmitted = true;
      try {
        if (typeof sock.onclose === "function") sock.onclose({ code: code || 1006 });
      } catch {}
    },
  };
  return sock;
}

window.addEventListener("message", (event) => {
  const relay = activeRelay;
  if (!relay || event.source !== relay.iframe.contentWindow) return;
  const d = event.data || {};
  if (d.type === "hub_open") {
    if (relay.sock.readyState === WebSocket.CONNECTING) {
      relay.sock.readyState = WebSocket.OPEN;
      try {
        if (typeof relay.sock.onopen === "function") relay.sock.onopen({});
      } catch {}
    }
  } else if (d.type === "hub_msg" && typeof d.data === "string") {
    try {
      if (typeof relay.sock.onmessage === "function") relay.sock.onmessage({ data: d.data });
    } catch {}
  } else if (d.type === "hub_closed") {
    if (activeRelay === relay) activeRelay = null;
    try {
      relay.sock._markClosed(d.code);
    } catch {}
    try {
      relay.iframe.remove();
    } catch {}
  }
});

function connectBridge() {
  if (connecting) return;
  if (bridgeWs && (bridgeWs.readyState === WebSocket.OPEN || bridgeWs.readyState === WebSocket.CONNECTING)) {
    return;
  }
  connecting = true;
  loadBridgeUrl().then((url) => {
    connecting = false;
    let origin;
    try {
      const httpUrl = new URL(String(url).replace(/^ws:/i, "http:"));
      origin = httpUrl.origin;
      const iframe = document.createElement("iframe");
      iframe.hidden = true;
      iframe.setAttribute("aria-hidden", "true");
      iframe.src = origin + "/bridge-iframe";
      const ws = makeRelaySocket(iframe, origin);
      const relay = { iframe, sock: ws };
      activeRelay = relay;
      bridgeWs = ws;
      ws.onopen = () => {
        if (bridgeWs !== ws) return;
        sendHello(ws);
        pushState(true);
      };
      ws.onmessage = (event) => {
        let msg;
        try {
          msg = JSON.parse(event.data);
        } catch {
          return;
        }
        if (!msg || typeof msg !== "object") return;
        if (msg.type === "tts_req") {
          runTts(msg, ws);
        } else if (msg.type === "refresh_geo") {
          refreshGeo();
        } else if (msg.type === "ping") {
          try {
            if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "pong" }));
          } catch {}
        }
      };
      ws.onclose = () => {
        if (bridgeWs === ws) bridgeWs = null;
        if (activeRelay === relay) activeRelay = null;
        try {
          iframe.remove();
        } catch {}
        pushState(false);
        scheduleReconnect(1200);
      };
      ws.onerror = () => {
        try {
          ws.close();
        } catch {}
      };
      (document.body || document.documentElement).appendChild(iframe);
      setTimeout(() => {
        if (bridgeWs === ws && ws.readyState === WebSocket.CONNECTING) ws._markClosed(1006);
      }, 5000);
    } catch {
      pushState(false);
      scheduleReconnect(2000);
    }
  });
}

connectBridge();
refreshGeo();
setInterval(refreshGeo, 30000);
setInterval(() => {
  if (bridgeWs && bridgeWs.readyState === WebSocket.OPEN) sendHello(bridgeWs);
  else connectBridge();
}, 1000);
