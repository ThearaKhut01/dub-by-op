# local_api_server/parser.py
"""Custom balanced-bracket JSON array parser, chunked stream frame parser, and HTML token extractor."""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


class BalancedBracketParser:
    """State-machine parser that extracts balanced top-level JSON arrays (`[...]`)
    from arbitrary text streams, accurately handling nested `[...]`, `{...}`,
    quoted strings, and backslash escapes."""

    @staticmethod
    def extract_arrays(text: str) -> List[str]:
        """Return every complete top-level balanced `[...]` substring found in `text`."""
        arrays, _ = BalancedBracketParser.consume_arrays(text)
        return arrays

    @staticmethod
    def consume_arrays(text: str) -> Tuple[List[str], str]:
        """Extract all complete top-level balanced `[...]` substrings and return
        `(extracted_arrays, remaining_tail)` for incremental streaming use."""
        extracted: List[str] = []
        n = len(text)
        i = 0
        last_consumed = 0

        while i < n:
            ch = text[i]
            if ch != "[":
                i += 1
                continue

            start = i
            stack: List[str] = ["["]
            in_string = False
            escape = False
            i += 1
            completed = False

            while i < n:
                c = text[i]
                if in_string:
                    if escape:
                        escape = False
                    elif c == "\\":
                        escape = True
                    elif c == '"':
                        in_string = False
                else:
                    if c == '"':
                        in_string = True
                    elif c == "[":
                        stack.append("[")
                    elif c == "{":
                        stack.append("{")
                    elif c == "]":
                        if not stack or stack[-1] != "[":
                            # Malformed bracket mismatch; abort this candidate
                            stack.clear()
                            break
                        stack.pop()
                        if not stack:
                            extracted.append(text[start : i + 1])
                            last_consumed = i + 1
                            completed = True
                            i += 1
                            break
                    elif c == "}":
                        if not stack or stack[-1] != "{":
                            stack.clear()
                            break
                        stack.pop()
                i += 1

            if not completed:
                if stack:
                    # Incomplete balanced array at end of buffer — preserve from `start`
                    return extracted, text[start:]
                # Mismatched candidate — advance one character past start and keep scanning
                i = start + 1

        return extracted, text[last_consumed:]

    @classmethod
    def parse_arrays(cls, text: str) -> List[List[Any]]:
        """Extract and JSON-decode all valid balanced `[...]` arrays in `text`."""
        results: List[List[Any]] = []
        for raw_array in cls.extract_arrays(text):
            try:
                parsed = json.loads(raw_array)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, list):
                results.append(parsed)
        return results

    @classmethod
    def extract_nested_arrays(cls, value: Any, max_depth: int = 8) -> List[List[Any]]:
        """Recursively uncover and parse nested JSON arrays embedded as strings inside `value`."""
        found: List[List[Any]] = []

        def _walk(node: Any, depth: int) -> None:
            if depth > max_depth:
                return
            if isinstance(node, str):
                stripped = node.strip()
                if "[" in stripped and "]" in stripped:
                    for arr in cls.parse_arrays(stripped):
                        found.append(arr)
                        _walk(arr, depth + 1)
            elif isinstance(node, list):
                for item in node:
                    _walk(item, depth + 1)
            elif isinstance(node, dict):
                for item in node.values():
                    _walk(item, depth + 1)

        _walk(value, 0)
        return found


@dataclass
class StreamFrame:
    """Single parsed frame yielded from a chunked web streaming response."""

    raw_envelope: List[Any]
    rpc_id: Optional[str] = None
    payload: Optional[List[Any]] = None
    text: str = ""
    delta: str = ""
    thoughts: str = ""
    conversation_id: Optional[str] = None
    response_id: Optional[str] = None
    choice_id: Optional[str] = None
    is_final: bool = False
    error_code: Optional[int] = None
    nested_arrays: List[List[Any]] = field(default_factory=list)


class StreamChunkParser:
    """Incremental chunked-stream parser for Google/Gemini `rt=c` responses.

    Strips anti-XSSI prefixes (`)]}'`), consumes chunked length headers, uses
    `BalancedBracketParser` to reassemble top-level frames across arbitrary
    HTTP/2 chunk boundaries, and unwraps nested JSON array payloads.
    """

    ANTI_XSSI_PREFIX = ")]}'"

    def __init__(self) -> None:
        self._buffer: str = ""
        self._prefix_stripped: bool = False
        self._last_text: str = ""
        self._last_thoughts: str = ""
        self._conversation_id: Optional[str] = None
        self._response_id: Optional[str] = None
        self._choice_id: Optional[str] = None

    @property
    def accumulated_text(self) -> str:
        return self._last_text

    @property
    def accumulated_thoughts(self) -> str:
        return self._last_thoughts

    @property
    def conversation_context(self) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        return (self._conversation_id, self._response_id, self._choice_id)

    def feed(self, chunk: str) -> List[StreamFrame]:
        """Feed a streaming text chunk and return any complete parsed `StreamFrame` objects."""
        if not chunk:
            return []

        self._buffer += chunk

        if not self._prefix_stripped:
            trimmed = self._buffer.lstrip()
            if trimmed.startswith(self.ANTI_XSSI_PREFIX):
                self._buffer = trimmed[len(self.ANTI_XSSI_PREFIX) :]
                self._prefix_stripped = True
            elif len(trimmed) >= len(self.ANTI_XSSI_PREFIX):
                self._prefix_stripped = True
            else:
                return []

        raw_arrays, remainder = BalancedBracketParser.consume_arrays(self._buffer)
        self._buffer = remainder

        frames: List[StreamFrame] = []
        for raw_array in raw_arrays:
            try:
                envelope = json.loads(raw_array)
            except json.JSONDecodeError:
                continue
            if not isinstance(envelope, list):
                continue
            frames.extend(self._process_envelope(envelope))

        return frames

    def finalize(self) -> List[StreamFrame]:
        """Flush any remaining buffered frames at EOF."""
        if not self._buffer.strip():
            return []
        raw_arrays, self._buffer = BalancedBracketParser.consume_arrays(self._buffer)
        frames: List[StreamFrame] = []
        for raw_array in raw_arrays:
            try:
                envelope = json.loads(raw_array)
            except json.JSONDecodeError:
                continue
            if isinstance(envelope, list):
                frames.extend(self._process_envelope(envelope))
        return frames

    def _process_envelope(self, envelope: List[Any]) -> List[StreamFrame]:
        """Handle outer RPC envelopes such as `[["wrb.fr", null, "<nested>", ...], ["di", ...]]`."""
        results: List[StreamFrame] = []

        # Outer envelopes may be a list of sub-records (e.g. [["wrb.fr", ...], ["e", ...]])
        records: List[List[Any]]
        if envelope and all(isinstance(item, list) for item in envelope):
            records = envelope
        else:
            records = [envelope]

        for rec in records:
            if not rec:
                continue
            tag = rec[0] if isinstance(rec[0], str) else None
            if tag == "e":
                # Stream end marker record
                results.append(
                    StreamFrame(
                        raw_envelope=rec,
                        rpc_id="e",
                        text=self._last_text,
                        delta="",
                        thoughts=self._last_thoughts,
                        conversation_id=self._conversation_id,
                        response_id=self._response_id,
                        choice_id=self._choice_id,
                        is_final=True,
                    )
                )
                continue

            if tag != "wrb.fr":
                continue

            rpc_id = rec[1] if len(rec) > 1 and isinstance(rec[1], str) else "wrb.fr"
            payload_raw = rec[2] if len(rec) > 2 else None
            error_code = self._extract_error_code(rec)

            nested_arrays: List[List[Any]] = []
            payload: Optional[List[Any]] = None

            if isinstance(payload_raw, str):
                nested_arrays = BalancedBracketParser.parse_arrays(payload_raw)
                if nested_arrays:
                    payload = nested_arrays[0]
            elif isinstance(payload_raw, list):
                payload = payload_raw
                nested_arrays = [payload_raw]

            text, thoughts, cid, rid, rcid = self._extract_candidate_fields(payload)
            if cid:
                self._conversation_id = cid
            if rid:
                self._response_id = rid
            if rcid:
                self._choice_id = rcid

            delta = ""
            if text:
                if text.startswith(self._last_text):
                    delta = text[len(self._last_text) :]
                else:
                    delta = text
                self._last_text = text

            if thoughts:
                self._last_thoughts = thoughts

            results.append(
                StreamFrame(
                    raw_envelope=rec,
                    rpc_id=rpc_id,
                    payload=payload,
                    text=self._last_text,
                    delta=delta,
                    thoughts=self._last_thoughts,
                    conversation_id=self._conversation_id,
                    response_id=self._response_id,
                    choice_id=self._choice_id,
                    is_final=False,
                    error_code=error_code,
                    nested_arrays=nested_arrays,
                )
            )

        return results

    @staticmethod
    def _extract_error_code(rec: List[Any]) -> Optional[int]:
        if len(rec) > 5 and isinstance(rec[5], list) and rec[5]:
            first = rec[5][0]
            if isinstance(first, int):
                return first
        return None

    @staticmethod
    def _extract_candidate_fields(
        payload: Optional[List[Any]],
    ) -> Tuple[str, str, Optional[str], Optional[str], Optional[str]]:
        """Extract candidate text, optional thoughts, and `(cid, rid, rcid)` from nested payload."""
        if not payload or not isinstance(payload, list):
            return "", "", None, None, None

        cid: Optional[str] = None
        rid: Optional[str] = None
        rcid: Optional[str] = None
        text = ""
        thoughts = ""

        # Conversation metadata at payload[1] -> [cid, rid]
        if len(payload) > 1 and isinstance(payload[1], list):
            meta = payload[1]
            if len(meta) > 0 and isinstance(meta[0], str) and meta[0]:
                cid = meta[0]
            if len(meta) > 1 and isinstance(meta[1], str) and meta[1]:
                rid = meta[1]

        # Candidates list at payload[4]
        if len(payload) > 4 and isinstance(payload[4], list) and payload[4]:
            candidate = payload[4][0]
            if isinstance(candidate, list):
                if len(candidate) > 0 and isinstance(candidate[0], str) and candidate[0]:
                    rcid = candidate[0]

                # Candidate text parts at candidate[1] -> [text, ...]
                if len(candidate) > 1 and isinstance(candidate[1], list):
                    parts = [p for p in candidate[1] if isinstance(p, str)]
                    if parts:
                        text = "\n".join(parts)
                elif len(candidate) > 1 and isinstance(candidate[1], str):
                    text = candidate[1]

                # Optional thought/reasoning trace at candidate[37] -> [[thought_str]]
                if len(candidate) > 37 and isinstance(candidate[37], list) and candidate[37]:
                    thought_block = candidate[37][0]
                    if isinstance(thought_block, list) and thought_block and isinstance(thought_block[0], str):
                        thoughts = thought_block[0]

        return text, thoughts, cid, rid, rcid


# --- Bootstrap HTML Token & Account Extractors ---

_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@(?:gmail|googlemail)\.com", re.IGNORECASE)
_ANY_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")

_TOKEN_PATTERNS: Dict[str, Tuple[re.Pattern[str], ...]] = {
    "at": (
        re.compile(r'"SNlM0e"\s*:\s*"([^"]+)"'),
        re.compile(r"'SNlM0e'\s*:\s*'([^']+)'"),
    ),
    "bl": (
        re.compile(r'"cfb2h"\s*:\s*"([^"]+)"'),
        re.compile(r"'cfb2h'\s*:\s*'([^']+)'"),
        re.compile(r'"bl"\s*:\s*"(boq_[^"]+)"'),
    ),
    "f.sid": (
        re.compile(r'"FdrFJe"\s*:\s*"([^"]+)"'),
        re.compile(r"'FdrFJe'\s*:\s*'([^']+)'"),
        re.compile(r'"FdrFJe"\s*:\s*(-?\d+)'),
    ),
    "modelHash": (
        re.compile(r'"modelHash"\s*:\s*"([a-fA-F0-9]{12,64})"'),
        re.compile(r'"x-goog-ext-525001261-jspb"\s*:\s*"[^"]*?([a-fA-F0-9]{16})'),
        re.compile(r'\[1\s*,\s*null\s*,\s*null\s*,\s*null\s*,\s*"([a-fA-F0-9]{16})"\]'),
    ),
    "email": (
        re.compile(r'"oPEP7c"\s*:\s*"([^"]+@[^"]+)"'),
        re.compile(r"'oPEP7c'\s*:\s*'([^']+@[^']+)'"),
        re.compile(r'aria-label="Google Account:[^"]*\(([^)@]+@[^)@]+)\)"', re.IGNORECASE),
    ),
}


def extract_session_tokens_from_html(page_html: str) -> Dict[str, str]:
    """Extract dynamic web session context tokens (`at`, `bl`, `f.sid`, `modelHash`, `email`)
    from an authenticated Gemini web bootstrap HTML page."""
    found: Dict[str, str] = {}
    if not page_html:
        return found

    for key, patterns in _TOKEN_PATTERNS.items():
        for pattern in patterns:
            match = pattern.search(page_html)
            if match:
                val = html.unescape(match.group(1)).strip()
                if val:
                    found[key] = val
                    break

    if "email" not in found:
        gmail_match = _EMAIL_RE.search(page_html)
        if gmail_match:
            found["email"] = gmail_match.group(0).strip().lower()

    return found


def extract_email_from_list_accounts(body: str) -> Optional[str]:
    """Parse Google's `ListAccounts` response using `BalancedBracketParser` and return primary email."""
    if not body:
        return None

    cleaned = body.lstrip()
    if cleaned.startswith(")]}'"):
        cleaned = cleaned[4:]

    for arr in BalancedBracketParser.parse_arrays(cleaned):
        # Standard shape: ["gaia.l.a.r", [["gaia.l.a", 1, "Display Name", "user@gmail.com", ...]]]
        if len(arr) >= 2 and isinstance(arr[1], list):
            for entry in arr[1]:
                if isinstance(entry, list) and len(entry) >= 4 and isinstance(entry[3], str):
                    candidate = entry[3].strip().lower()
                    if _ANY_EMAIL_RE.fullmatch(candidate):
                        return candidate

        # Fallback deep scan inside parsed array
        queue: List[Any] = list(arr)
        while queue:
            item = queue.pop(0)
            if isinstance(item, str):
                m = _EMAIL_RE.search(item)
                if m:
                    return m.group(0).strip().lower()
            elif isinstance(item, list):
                queue.extend(item)

    return None
