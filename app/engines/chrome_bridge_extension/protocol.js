// DubVibe — pure Edge TTS protocol helpers shared by the offscreen worker.
// Loaded as a classic script in offscreen.html; also importable in Node tests
// via `globalThis.DubVibeBridgeProtocol`.
(function (root) {
  "use strict";

  const MAX_EVENTS = 5000;
  const MAX_EVENT_TEXT = 200;

  function parseMetadataPayload(bodyText) {
    // bodyText: JSON string of {"Metadata":[{Type, Data:{Offset,Duration,text:{Text}}}]}
    const out = [];
    if (typeof bodyText !== "string" || !bodyText) return out;
    let payload;
    try {
      payload = JSON.parse(bodyText);
    } catch {
      return out;
    }
    const list = payload && Array.isArray(payload.Metadata) ? payload.Metadata : [];
    for (let i = 0; i < list.length && out.length < MAX_EVENTS; i++) {
      const item = list[i];
      if (!item || typeof item !== "object") continue;
      const type = item.Type;
      if (type !== "WordBoundary" && type !== "SentenceBoundary") continue;
      const data = item.Data && typeof item.Data === "object" ? item.Data : {};
      const offset = Number(data.Offset);
      const duration = Number(data.Duration);
      if (!Number.isFinite(offset) || !Number.isFinite(duration)) continue;
      if (offset < 0 || duration < 0) continue;
      if (offset > 1e15 || duration > 1e15) continue;
      const textObj = data.text && typeof data.text === "object" ? data.text : {};
      const text = String(textObj.Text == null ? "" : textObj.Text).slice(0, MAX_EVENT_TEXT);
      out.push({ type, offset: Math.trunc(offset), duration: Math.trunc(duration), text });
    }
    return out;
  }

  function decodeUtf8(bytes) {
    if (typeof TextDecoder !== "undefined") {
      try {
        return new TextDecoder("utf-8").decode(bytes);
      } catch {}
    }
    let s = "";
    for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
    try {
      return decodeURIComponent(escape(s));
    } catch {
      return s;
    }
  }

  function parseTextFrame(text) {
    // Text frame: headers \r\n\r\n body
    if (typeof text !== "string") return { path: "", headers: "", body: "" };
    const idx = text.indexOf("\r\n\r\n");
    const head = idx >= 0 ? text.slice(0, idx) : text;
    const body = idx >= 0 ? text.slice(idx + 4) : "";
    const m = /(?:^|\r\n)Path:([^\r\n]+)/i.exec(head);
    return { path: m ? m[1].trim().toLowerCase() : "", headers: head, body };
  }

  function parseBinaryFrame(bytes) {
    // Binary frame: uint16 BE header length, ASCII header, optional payload.
    if (!bytes || bytes.length < 2) return { path: "", headers: "", payload: new Uint8Array(0) };
    const headerLen = (bytes[0] << 8) | bytes[1];
    if (headerLen <= 0 || 2 + headerLen > bytes.length) {
      return { path: "", headers: "", payload: new Uint8Array(0) };
    }
    const header = decodeUtf8(bytes.subarray(2, 2 + headerLen));
    const m = /(?:^|\r\n)Path:([^\r\n]+)/i.exec(header);
    return {
      path: m ? m[1].trim().toLowerCase() : "",
      headers: header,
      payload: bytes.subarray(2 + headerLen),
    };
  }

  const api = { parseMetadataPayload, parseTextFrame, parseBinaryFrame, decodeUtf8, MAX_EVENTS };
  root.DubVibeBridgeProtocol = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
