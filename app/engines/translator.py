# app/engines/translator.py
"""Multi-provider AI translation (Gemini, OpenAI, Custom OpenAI, Google Translate, Optional Offline Qwen3 4B GGUF)
with multi-key HTTP failover, cooldown tracking, and Khmer mixed-script leak verification."""

from __future__ import annotations

import http.client
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from app.core.config import GLOBAL_MEMORY_REGISTRY, is_cuda_runtime_error
from app.core.key_store import FAILOVER_STATUS_CODES, KeyPoolManager
from app.core.models import DubSegment

logger = logging.getLogger("dub_by_op.translator")

# Rule §3.4: Thai (\u0E00-\u0E7F) and CJK (\u3040-\u30FF Hiragana/Katakana, \u3400-\u4DBF Ext-A, \u4E00-\u9FFF Unified)
THAI_PATTERN = re.compile(r"[\u0E00-\u0E7F]")
CJK_PATTERN = re.compile(r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF]")
KHMER_LEAK_PATTERN = re.compile(r"[\u0E00-\u0E7F\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF]")


def verify_khmer_script_clean(text: str) -> Tuple[bool, List[str]]:
    """Rule §3.4: Verify translated Khmer text contains NO leaked Thai or CJK characters."""
    leaked = KHMER_LEAK_PATTERN.findall(text or "")
    if leaked:
        unique_leaked = list(dict.fromkeys(leaked))
        return False, unique_leaked
    return True, []


class ProviderHTTPError(RuntimeError):
    def __init__(self, status_code: int, message: str, retry_after: Optional[float] = None) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.retry_after = retry_after


def _http_post_json(
    url: str,
    payload: Dict[str, object],
    headers: Dict[str, str],
    timeout: float = 75.0,
) -> Dict[str, object]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        ra_hdr = exc.headers.get("Retry-After") if exc.headers else None
        retry_after = float(ra_hdr) if (ra_hdr and ra_hdr.isdigit()) else None
        raise ProviderHTTPError(exc.code, err_body or str(exc.reason), retry_after=retry_after) from exc
    except urllib.error.URLError as exc:
        raise ProviderHTTPError(503, f"Network error: {exc.reason}") from exc
    except (TimeoutError, http.client.HTTPException, OSError) as exc:
        raise ProviderHTTPError(504, f"Connection timed out: {exc}") from exc


def _extract_json_array(raw: str, expected_len: int) -> List[str]:
    text = (raw or "").strip()
    # Strip markdown fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, list) and len(parsed) == expected_len:
                return [str(x).strip() for x in parsed]
        except Exception:
            pass
    # Line-by-line fallback if model returned numbered lines
    lines = [re.sub(r"^\s*(?:\[\d+\]|\d+[\.\)\-:])\s*", "", ln).strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) == expected_len:
        return lines
    raise ValueError(f"Expected {expected_len} translated lines, got {len(lines)} from: {text[:160]}")


def segment_gender_hint(seg: DubSegment) -> str:
    """Speaker gender for translation prompts, or 'unknown' when detection did not run.

    DubSegment defaults to gender='male' + gender_source='default', which means nobody
    actually detected a speaker. Only trust a gender that was detected, forced, or set manually.
    """
    source = str(getattr(seg, "gender_source", "") or "default").strip().lower()
    gender = str(getattr(seg, "gender", "") or "").strip().lower()
    if source == "default" or gender not in ("male", "female"):
        return "unknown"
    return gender


def _gender_instruction_generic(gender_hints: Optional[List[str]]) -> str:
    """Prompt clause telling the LLM not to guess speaker gender (used by API/offline/web prompts)."""
    if not gender_hints:
        return ""
    tags = ", ".join(f"{i + 1}:{hint}" for i, hint in enumerate(gender_hints))
    return (
        " Speaker gender tags come from voice detection and apply to each matching input line (never guess, swap, "
        f"or ignore them): [{tags}]. Use the speaker's tagged gender for pronouns, grammatical gender, titles, and "
        "address terms (e.g. male/female forms) in the translation. If a tag is 'unknown', do NOT invent a gender — "
        "use neutral wording where the target language allows."
    )


def build_web_gemini_prompt(segments: List[DubSegment], target_lang: str = "km") -> str:
    """Build a clean copy-paste prompt for Web Gemini Chat (https://gemini.google.com)."""
    lines = [(s.source_text or "").strip() for s in segments]
    gender_hints = [segment_gender_hint(s) for s in segments]
    if target_lang.lower().startswith("km"):
        lang_desc = "natural spoken Khmer (Cambodian script \u1780-\u17FF)"
        extra = (
            "- Output 100% pure Khmer script only (digits/punctuation allowed).\n"
            "- NEVER include any Thai, Chinese, Japanese, or Korean characters.\n"
            "- For clear Khmer TTS pronunciation: insert natural spaces between clauses/phrases (do not space every single word), "
            "end complete statements with Khmer khan '។' (with NO space before '។'), and never start a line with '...'.\n"
            "- Keep each line concise and natural for video dubbing.\n"
        )
    else:
        lang_desc = f"natural spoken {target_lang}"
        extra = "- Keep each line concise and natural for video dubbing.\n"

    numbered = "\n".join(
        f"[{i + 1}] {txt}  [speaker: {gender_hints[i]}]" for i, txt in enumerate(lines)
    )
    return (
        f"Translate the following {len(lines)} video subtitle lines into {lang_desc}.\n"
        f"{extra}"
        "- Each input line ends with a [speaker: male|female|unknown] tag from voice detection. NEVER guess or change "
        "the speaker's gender: use the tagged gender for pronouns, grammatical gender, titles, and address terms in the "
        "translation. If the tag is 'unknown', do not invent a gender; use neutral wording where possible.\n"
        "- Do NOT include the [speaker: ...] tags in your translated output.\n"
        f"- Keep the EXACT same count ({len(lines)} lines) in the exact same order.\n"
        f"- Reply ONLY with a valid JSON array of {len(lines)} translated strings (or numbered [1]..[{len(lines)}] lines) with no extra explanation.\n\n"
        f"{numbered}"
    )


def parse_web_gemini_reply(raw_text: str, expected_count: int) -> List[str]:
    """Parse Web Gemini Chat reply from JSON array, markdown fenced JSON, numbered lines, or plain lines."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError(f"Reply is empty (expected {expected_count} lines).")

    # 1. Look inside fenced code blocks first if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    candidate_blocks = [fence_match.group(1).strip(), text] if fence_match else [text]

    for block in candidate_blocks:
        start = block.find("[")
        end = block.rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(block[start : end + 1])
                if isinstance(parsed, list) and len(parsed) == expected_count:
                    return [str(x).strip() for x in parsed]
            except Exception:
                pass

    # 2. Extract numbered lines like "[1] ...", "1. ...", "1) ..."
    numbered_re = re.compile(r"^\s*(?:\[(\d+)\]|(\d+)[\.\)\-:])\s*(.+?)\s*$")
    numbered_items: List[str] = []
    for ln in text.splitlines():
        m = numbered_re.match(ln)
        if m:
            numbered_items.append(m.group(3).strip())
    if len(numbered_items) == expected_count:
        return numbered_items

    # 3. Clean plain non-empty lines (skipping markdown fence lines)
    plain = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip() and not ln.strip().startswith("```")
    ]
    if len(plain) == expected_count:
        return plain

    raise ValueError(
        f"Expected {expected_count} translated lines, but detected {len(numbered_items) or len(plain)} lines. "
        "Please make sure you copied the full Gemini response."
    )


def apply_web_gemini_reply(
    segments: List[DubSegment],
    raw_text: str,
    target_lang: str = "km",
) -> Tuple[List[DubSegment], int]:
    """Apply parsed Web Gemini reply to segments and run Khmer mixed-script leak verification."""
    translated = parse_web_gemini_reply(raw_text, len(segments))
    warnings = 0
    is_km = target_lang.lower().startswith("km")
    echo_tag = re.compile(r"\s*\[speaker:\s*(?:male|female|unknown)\]\s*$", flags=re.IGNORECASE)
    for seg, out_txt in zip(segments, translated):
        out_txt = echo_tag.sub("", out_txt).strip()
        seg.translated_text = out_txt
        seg.leak_warning = ""
        if is_km:
            clean, leaked = verify_khmer_script_clean(out_txt)
            if not clean:
                seg.leak_warning = f"Mixed-script leak detected: {''.join(leaked[:8])}"
                warnings += 1
    return segments, warnings


class TranslationEngine:
    """Translates DubSegments via Gemini, OpenAI, Custom OpenAI, Google Translate, or offline Qwen3 4B GGUF."""

    def __init__(
        self,
        key_pool: KeyPoolManager,
        prefer_gpu: bool = True,
        request_fn: Optional[Callable[..., Dict[str, object]]] = None,
        gateway_manager: Optional[object] = None,
    ) -> None:
        self.key_pool = key_pool
        self.prefer_gpu = prefer_gpu
        self._http_post = request_fn or _http_post_json
        self.gateway_manager = gateway_manager
        self._llama = None
        self._llama_path: Optional[Path] = None

    def unload(self) -> None:
        self._llama = None
        self._llama_path = None

    def _build_prompt(
        self,
        lines: List[str],
        target_lang: str,
        strict_retry: bool = False,
        gender_hints: Optional[List[str]] = None,
    ) -> str:
        lang_label = "natural spoken Khmer (Cambodian, Unicode script \u1780-\u17FF)" if target_lang == "km" else target_lang
        extra = ""
        if target_lang == "km":
            extra = (
                " CRITICAL: Output ONLY pure Khmer script (and digits/punctuation if needed). "
                "NEVER output any Thai characters or Chinese/Japanese characters. "
                "Translate idioms and names phonetically into Khmer. "
                "For clear Khmer TTS speech: add natural spaces between clauses/phrases (not between every single word), "
                "end complete statements with Khmer khan '។' (no space before '។'), and never start a line with '...'."
            )
            if strict_retry:
                extra += " PREVIOUS OUTPUT CONTAINED FORBIDDEN THAI/CJK CHARACTERS. REWRITE IN 100% PURE KHMER ONLY."
        gender_note = _gender_instruction_generic(gender_hints)
        return (
            f"Translate each subtitle line into concise, natural dubbing speech in {lang_label}. "
            f"Keep duration close to the original so it fits video dubbing timing.{extra}{gender_note}\n"
            f"Return ONLY a JSON array of exactly {len(lines)} strings matching the input order.\n"
            f"Input JSON:\n{json.dumps(lines, ensure_ascii=False)}"
        )

    def _call_with_key_failover(
        self,
        provider: str,
        call_fn: Callable[[str], List[str]],
        explicit_keys: Optional[List[str]] = None,
    ) -> List[str]:
        keys = explicit_keys if explicit_keys is not None else self.key_pool.store.get_keys(provider)
        if not keys:
            raise RuntimeError(f"No API keys configured for provider '{provider}'. Add keys in Providers dialog.")

        attempts = max(len(keys), 1)
        last_exc: Optional[BaseException] = None

        for _ in range(attempts):
            key = self.key_pool.acquire_key(provider, explicit_keys=keys)
            if key is None:
                wait_s = self.key_pool.next_available_wait(provider, explicit_keys=keys)
                raise RuntimeError(
                    f"All {len(keys)} API key(s) for '{provider}' are in cooldown (next available in {int(wait_s)}s)."
                )
            try:
                result = call_fn(key)
                self.key_pool.report_success(provider, key)
                return result
            except ProviderHTTPError as exc:
                last_exc = exc
                if exc.status_code in FAILOVER_STATUS_CODES:
                    self.key_pool.report_failure(
                        provider, key, exc.status_code, str(exc), retry_after=exc.retry_after
                    )
                    logger.warning("Key failover on %s after HTTP %d", provider, exc.status_code)
                    continue
                raise

        raise RuntimeError(f"All API keys failed for '{provider}': {last_exc}")

    def _translate_gemini(
        self,
        lines: List[str],
        target_lang: str,
        model: str = "gemini-3.8-flash",
        strict_retry: bool = False,
        explicit_keys: Optional[List[str]] = None,
        gender_hints: Optional[List[str]] = None,
    ) -> List[str]:
        prompt = self._build_prompt(lines, target_lang, strict_retry=strict_retry, gender_hints=gender_hints)

        def _invoke(api_key: str) -> List[str]:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(api_key)}"
            )
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2},
            }
            # Retry transient 503/504 high-demand spikes on the selected model only (never call deprecated old models)
            max_tries = 4
            for attempt in range(max_tries):
                try:
                    resp = self._http_post(url, payload, {"Content-Type": "application/json"})
                    candidates = resp.get("candidates") or []
                    if not candidates:
                        raise ValueError(f"Gemini returned empty candidates: {resp}")
                    parts = candidates[0].get("content", {}).get("parts", [])
                    raw_text = "".join(str(p.get("text", "")) for p in parts)
                    return _extract_json_array(raw_text, len(lines))
                except ProviderHTTPError as exc:
                    if exc.status_code in (500, 502, 503, 504) and attempt + 1 < max_tries:
                        wait_s = 2.0 * (2**attempt)  # 2s, 4s, 8s
                        logger.warning(
                            "Gemini '%s' returned HTTP %d (temporary high demand); retrying in %.0fs (%d/%d)...",
                            model,
                            exc.status_code,
                            wait_s,
                            attempt + 1,
                            max_tries,
                        )
                        time.sleep(wait_s)
                        continue
                    raise

        return self._call_with_key_failover("gemini", _invoke, explicit_keys=explicit_keys)

    def _translate_openai_compat(
        self,
        provider: str,
        lines: List[str],
        target_lang: str,
        base_url: str,
        model: str,
        strict_retry: bool = False,
        explicit_keys: Optional[List[str]] = None,
        gender_hints: Optional[List[str]] = None,
    ) -> List[str]:
        prompt = self._build_prompt(lines, target_lang, strict_retry=strict_retry, gender_hints=gender_hints)
        endpoint = base_url.rstrip("/") + "/chat/completions"

        def _invoke(api_key: str) -> List[str]:
            payload = {
                "model": model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": "You are a professional video dubbing translator. Return valid JSON only."},
                    {"role": "user", "content": prompt},
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            }
            resp = self._http_post(endpoint, payload, headers)
            choices = resp.get("choices") or []
            if not choices:
                raise ValueError(f"{provider} returned empty choices")
            raw_text = str(choices[0].get("message", {}).get("content", ""))
            return _extract_json_array(raw_text, len(lines))

        return self._call_with_key_failover(provider, _invoke, explicit_keys=explicit_keys)

    def _translate_local_web_api(
        self,
        lines: List[str],
        target_lang: str,
        base_url: str = "http://127.0.0.1:8000",
        model: str = "gemini-2.5-flash",
        strict_retry: bool = False,
        gender_hints: Optional[List[str]] = None,
    ) -> List[str]:
        """Send batch dubbing translation to the embedded Local Multi-Account Web HTTP/2 API Server
        (`POST /v1/chat/completions`) without requiring any paid API key."""
        prompt = self._build_prompt(lines, target_lang, strict_retry=strict_retry, gender_hints=gender_hints)
        endpoint = base_url.rstrip("/") + "/v1/chat/completions"
        payload = {
            "model": model or "gemini-2.5-flash",
            "temperature": 0.2,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a professional video dubbing translator. Return valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        headers = {"Content-Type": "application/json"}
        last_err: Optional[BaseException] = None
        for attempt in range(3):
            try:
                resp = self._http_post(endpoint, payload, headers, timeout=120.0)
                choices = resp.get("choices") or []
                if not choices:
                    raise ValueError(f"Local Web API returned empty choices: {resp}")
                slot_used = str(resp.get("slot_id") or "auto")
                raw_text = str(choices[0].get("message", {}).get("content", ""))
                parsed = _extract_json_array(raw_text, len(lines))
                self.key_pool.record_event(
                    "local_web_api",
                    slot_used,
                    f"200 OK ({len(parsed)} lines translated)",
                    "ok",
                )
                return parsed
            except ProviderHTTPError as exc:
                last_err = exc
                self.key_pool.record_event(
                    "local_web_api",
                    "pool",
                    f"HTTP {exc.status_code} (attempt {attempt + 1}/3): {str(exc)[:80]}",
                    "error",
                )
                if exc.status_code == 401:
                    raise RuntimeError(
                        "Your Local Web Gemini session expired (HTTP 401). "
                        "Open Providers → Web Accounts (15) and click 'Re-Login' on your active slot (e.g. gemini_acc_0) to refresh cookies."
                    ) from exc
                if exc.status_code == 503 and "no active" in str(exc).lower():
                    raise RuntimeError(
                        "Local Web API Server has no active logged-in account slots (or is offline). "
                        "Open Providers → Web Accounts (15) and log into at least one slot (gemini_acc_0..gemini_acc_14)."
                    ) from exc
                if exc.status_code in (500, 502, 503, 504) and attempt < 2:
                    logger.warning(
                        "Local Web API transient HTTP %d; retrying (%d/3)...",
                        exc.status_code,
                        attempt + 1,
                    )
                    time.sleep(1.0)
                    continue
                raise
            except ValueError as exc:
                last_err = exc
                self.key_pool.record_event(
                    "local_web_api",
                    "pool",
                    f"Format retry ({attempt + 1}/3): {str(exc)[:80]}",
                    "error",
                )
                if attempt < 2:
                    logger.warning("Local Web API returned unexpected format (%s); retrying (%d/3)...", exc, attempt + 1)
                    time.sleep(0.5)
                    continue
                raise
        raise RuntimeError(f"Local Web API translation failed after retries: {last_err}") from last_err

    def _build_gateway_prompt(
        self,
        lines: List[str],
        target_lang: str,
        strict_retry: bool = False,
        gender_hints: Optional[List[str]] = None,
    ) -> str:
        """Build the structured bullet-list dubbing prompt with inline [speaker: ...] tags for local AI gateways."""
        is_km = (target_lang or "km").strip().lower().startswith("km")
        target_name = "Khmer" if is_km else target_lang
        hints = [
            (gender_hints[i] if (gender_hints and i < len(gender_hints) and gender_hints[i] in ("male", "female", "unknown")) else "unknown")
            for i in range(len(lines))
        ]
        rules: List[str] = []
        if is_km:
            rules.extend(
                [
                    '- Use Khmer (Cambodian) Unicode letters (U+1780–U+17FF). Write natural spoken Khmer (Cambodian script), 100% pure Khmer output only.',
                    '- NEVER use Thai, Chinese, Japanese, or Korean characters.',
                    '- Put natural spaces between clauses and phrases (not between every word).',
                    '- End statements with the Khmer khan "។" (no space before it).',
                    '- Never start a line with "...".',
                ]
            )
            if strict_retry:
                rules.append("- PREVIOUS OUTPUT CONTAINED FORBIDDEN THAI/CJK CHARACTERS. REWRITE IN 100% PURE KHMER ONLY.")
        rules.extend(
            [
                "- Keep every line concise for dubbing.",
                "- Each input line ends with a [speaker: male|female|unknown] tag from voice detection. NEVER guess or change "
                "the speaker's gender: use the tagged gender for pronouns, grammatical gender, titles, and address terms in the "
                "translation. If the tag is 'unknown', do not invent a gender; use neutral wording where possible.",
                "- Do NOT include the [speaker: ...] tags in your translated output.",
                "- Keep the exact same count and order as the input lines: never merge, skip, or reorder lines.",
                f"- Reply ONLY with a valid JSON array of {len(lines)} translated strings (or numbered [1]..[{len(lines)}] lines), no extra explanation.",
            ]
        )
        numbered = "\n".join(
            f"[{i + 1}] {(txt or '').strip()}  [speaker: {hints[i]}]"
            for i, txt in enumerate(lines)
        )
        return (
            f"Translate the subtitle lines below into {target_name} for dubbing.\n\n"
            f"Rules:\n"
            + "\n".join(rules)
            + f"\n\nInput:\n{numbered}"
        )

    def _translate_local_gateway(
        self,
        gateway_id: str,
        lines: List[str],
        target_lang: str,
        base_url: str = "",
        model: str = "",
        strict_retry: bool = False,
        gender_hints: Optional[List[str]] = None,
        api_key: str = "",
    ) -> List[str]:
        """Translate via local OpenAI-compatible AI gateway (9Router port 20128 or Gemini Web2API port 8007)."""
        prompt = self._build_gateway_prompt(lines, target_lang, strict_retry=strict_retry, gender_hints=gender_hints)
        messages = [
            {
                "role": "system",
                "content": "You are a professional video dubbing translator. Follow every rule strictly and return only the translated lines.",
            },
            {"role": "user", "content": prompt},
        ]
        echo_tag = re.compile(r"\s*\[speaker:\s*(?:male|female|unknown)\]\s*$", flags=re.IGNORECASE)
        last_err: Optional[BaseException] = None
        for attempt in range(2):
            try:
                if self.gateway_manager is not None:
                    raw_text, used_model, eff_gid = self.gateway_manager.chat_completions(  # type: ignore[attr-defined]
                        gateway_id,
                        messages=messages,
                        model=model,
                        temperature=0.2,
                        timeout=120.0,
                        allow_fallback=True,
                    )
                else:
                    ep = (base_url or "").strip().rstrip("/")
                    if not ep:
                        ep = "http://127.0.0.1:20128/v1" if gateway_id == "9router" else "http://127.0.0.1:8007/v1"
                    if not ep.lower().endswith("/v1"):
                        ep += "/v1"
                    headers = {"Content-Type": "application/json"}
                    if api_key:
                        headers["Authorization"] = f"Bearer {api_key}"
                    payload = {
                        "model": model or ("gemini-auto" if gateway_id == "gemini_web2api" else ""),
                        "temperature": 0.2,
                        "messages": messages,
                    }
                    resp = self._http_post(ep + "/chat/completions", payload, headers, timeout=120.0)
                    choices = resp.get("choices") or []
                    if not choices:
                        raise ValueError(f"{gateway_id} returned empty choices")
                    raw_text = str(choices[0].get("message", {}).get("content", ""))
                    used_model = str(payload["model"] or gateway_id)
                    eff_gid = gateway_id

                parsed = [echo_tag.sub("", line).strip() for line in parse_web_gemini_reply(raw_text, len(lines))]
                self.key_pool.record_event(
                    eff_gid,
                    used_model,
                    f"200 OK ({len(parsed)} lines translated)",
                    "ok",
                )
                return parsed
            except ValueError as exc:
                last_err = exc
                self.key_pool.record_event(
                    gateway_id,
                    model or "auto",
                    f"Format retry ({attempt + 1}/2): {str(exc)[:80]}",
                    "error",
                )
                if attempt < 1:
                    time.sleep(0.4)
                    continue
                raise
            except Exception as exc:
                last_err = exc
                self.key_pool.record_event(
                    gateway_id,
                    model or "auto",
                    f"Error: {str(exc)[:100]}",
                    "error",
                )
                raise
        raise RuntimeError(f"{gateway_id} translation failed: {last_err}") from last_err

    def _google_translate_request(self, text: str, target_lang: str) -> str:
        """Send a single POST request across Google Translate free mirrors with automatic 429 failover & backoff."""
        tl = urllib.parse.quote(target_lang)
        endpoints = [
            (
                f"https://translate.googleapis.com/translate_a/single?client=gtx&sl=auto&tl={tl}&dt=t",
                "gtx",
            ),
            (
                f"https://clients5.google.com/translate_a/t?client=dict-chrome-ex&sl=auto&tl={tl}",
                "dict",
            ),
            (
                f"https://translate.google.com/translate_a/single?client=at&sl=auto&tl={tl}&dt=t",
                "gtx",
            ),
        ]
        form_data = urllib.parse.urlencode({"q": text}).encode("utf-8")
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36"
            ),
            "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
            "Accept": "application/json, text/plain, */*",
        }

        last_err: Optional[BaseException] = None
        for attempt in range(3):
            for url, mode in endpoints:
                try:
                    req = urllib.request.Request(url, data=form_data, headers=headers, method="POST")
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        body = resp.read().decode("utf-8", errors="replace")
                    data = json.loads(body)
                    if mode == "dict":
                        # clients5 returns [["translated", "src_lang"]] or ["translated"]
                        if isinstance(data, list) and data:
                            first = data[0]
                            if isinstance(first, list) and first:
                                return str(first[0]).strip()
                            if isinstance(first, str):
                                return first.strip()
                    else:
                        if isinstance(data, list) and data and isinstance(data[0], list):
                            return "".join(str(chunk[0]) for chunk in data[0] if chunk and chunk[0]).strip()
                except urllib.error.HTTPError as exc:
                    last_err = exc
                    if exc.code in (429, 500, 502, 503, 504):
                        logger.warning("Google Translate mirror (%s) returned HTTP %d; trying next mirror.", mode, exc.code)
                        self.key_pool.record_event(
                            "google_translate",
                            f"mirror:{mode}",
                            f"HTTP {exc.code} -> failover to next mirror",
                            "error",
                        )
                        continue
                    raise
                except Exception as exc:
                    last_err = exc
                    logger.warning("Google Translate mirror (%s) failed (%s); trying next mirror.", mode, exc)
                    continue

            # All mirrors failed this round -> polite exponential backoff before next round
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))

        raise RuntimeError(
            "Google Translate (Free) is temporarily rate-limited on this network (HTTP 429). "
            "Wait ~30 seconds and retry, or switch to Gemini / OpenAI in Providers."
        ) from last_err

    def _translate_google_free(self, lines: List[str], target_lang: str) -> List[str]:
        """Batched Google Translate (zero API key) with newline chunking and 429 mirror failover."""
        if not lines:
            return []

        cleaned_inputs = [re.sub(r"[\r\n]+", " ", (ln or "").strip()) for ln in lines]

        def _translate_chunk(chunk: List[str]) -> List[str]:
            if not chunk:
                return []
            if len(chunk) == 1:
                if not chunk[0]:
                    return [""]
                return [self._google_translate_request(chunk[0], target_lang)]

            joined = "\n".join(chunk)
            translated_block = self._google_translate_request(joined, target_lang)
            split_lines = [ln.strip() for ln in translated_block.splitlines()]
            if len(split_lines) == len(chunk):
                return split_lines

            # Line count shifted (e.g. a newline dropped/added) -> bisect cleanly
            mid = len(chunk) // 2
            time.sleep(0.35)
            return _translate_chunk(chunk[:mid]) + _translate_chunk(chunk[mid:])

        out: List[str] = []
        buf: List[str] = []
        buf_chars = 0
        for line in cleaned_inputs:
            if buf and (len(buf) >= 12 or buf_chars + len(line) + 1 > 1400):
                out.extend(_translate_chunk(buf))
                time.sleep(0.35)
                buf = []
                buf_chars = 0
            buf.append(line)
            buf_chars += len(line) + 1
        if buf:
            out.extend(_translate_chunk(buf))
        self.key_pool.record_event("google_translate", "free", f"200 OK ({len(out)} lines translated)", "ok")
        return out

    def _translate_offline_qwen(
        self,
        lines: List[str],
        target_lang: str,
        gguf_path: Path,
        strict_retry: bool = False,
        gender_hints: Optional[List[str]] = None,
    ) -> List[str]:
        try:
            from llama_cpp import Llama  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Offline Qwen3 GGUF translation requires optional package 'llama-cpp-python'."
            ) from exc

        if not gguf_path.exists():
            raise FileNotFoundError(f"Offline Qwen3 GGUF model not found at {gguf_path}")

        if self._llama is None or self._llama_path != gguf_path:
            n_gpu_layers = -1 if self.prefer_gpu else 0
            try:
                self._llama = Llama(
                    model_path=str(gguf_path),
                    n_ctx=4096,
                    n_gpu_layers=n_gpu_layers,
                    verbose=False,
                )
            except Exception as exc:
                if n_gpu_layers != 0 and is_cuda_runtime_error(exc):
                    logger.warning("llama-cpp CUDA load failed (%s); falling back to CPU.", exc)
                    self._llama = Llama(model_path=str(gguf_path), n_ctx=4096, n_gpu_layers=0, verbose=False)
                else:
                    raise
            self._llama_path = gguf_path
            GLOBAL_MEMORY_REGISTRY.register("translation", gguf_path.name, self.unload)

        prompt = self._build_prompt(lines, target_lang, strict_retry=strict_retry, gender_hints=gender_hints)
        resp = self._llama.create_chat_completion(
            messages=[
                {"role": "system", "content": "You are a precise dubbing translator. Return ONLY a JSON array."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.15,
            max_tokens=2048,
        )
        raw = resp["choices"][0]["message"]["content"]
        parsed = _extract_json_array(raw, len(lines))
        self.key_pool.record_event("offline_qwen3", gguf_path.name, f"OK ({len(parsed)} lines offline)", "ok")
        return parsed

    def translate_batch(
        self,
        lines: List[str],
        provider: str,
        target_lang: str = "km",
        model: str = "gemini-3.8-flash",
        custom_base_url: str = "https://api.openai.com/v1",
        offline_gguf_path: Optional[Path] = None,
        strict_retry: bool = False,
        explicit_keys: Optional[List[str]] = None,
        gender_hints: Optional[List[str]] = None,
    ) -> List[str]:
        hints = list(gender_hints) if gender_hints is not None else None
        if hints is not None and len(hints) != len(lines):
            hints = None
        prov = (provider or "gemini").strip().lower()
        if prov == "gemini":
            return self._translate_gemini(lines, target_lang, model=model, strict_retry=strict_retry, explicit_keys=explicit_keys, gender_hints=hints)
        if prov == "openai":
            return self._translate_openai_compat(
                "openai", lines, target_lang, "https://api.openai.com/v1", model=model, strict_retry=strict_retry, explicit_keys=explicit_keys, gender_hints=hints
            )
        if prov == "custom_openai":
            return self._translate_openai_compat(
                "custom_openai", lines, target_lang, custom_base_url, model=model, strict_retry=strict_retry, explicit_keys=explicit_keys, gender_hints=hints
            )
        if prov == "local_web_api":
            return self._translate_local_web_api(
                lines,
                target_lang,
                base_url=custom_base_url or "http://127.0.0.1:8000",
                model=model or "gemini-2.5-flash",
                strict_retry=strict_retry,
                gender_hints=hints,
            )
        if prov in ("9router", "gemini_web2api"):
            return self._translate_local_gateway(
                prov,
                lines,
                target_lang,
                base_url=custom_base_url,
                model=model,
                strict_retry=strict_retry,
                gender_hints=hints,
                api_key=(explicit_keys[0] if explicit_keys else ""),
            )
        if prov == "google_translate":
            return self._translate_google_free(lines, target_lang)
        if prov == "offline_qwen3":
            if offline_gguf_path is None:
                raise FileNotFoundError("Offline Qwen3 GGUF model path not configured.")
            return self._translate_offline_qwen(lines, target_lang, offline_gguf_path, strict_retry=strict_retry, gender_hints=hints)
        raise ValueError(f"Unsupported translation provider: {provider}")

    def translate_segments(
        self,
        segments: List[DubSegment],
        provider: str = "gemini",
        target_lang: str = "km",
        model: str = "gemini-3.8-flash",
        custom_base_url: str = "https://api.openai.com/v1",
        offline_gguf_path: Optional[Path] = None,
        batch_size: int = 12,
        explicit_keys: Optional[List[str]] = None,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> List[DubSegment]:
        if not segments:
            return segments

        from concurrent.futures import ThreadPoolExecutor, as_completed

        total = len(segments)
        norm_prov = (provider or "gemini").strip().lower()
        is_km = target_lang.lower().startswith("km")
        batch_list = [segments[start : start + batch_size] for start in range(0, total, batch_size)]

        def _process_batch(batch: List[DubSegment]) -> List[Tuple[DubSegment, str, str]]:
            src_lines = [s.source_text for s in batch]
            batch_gender_hints = [segment_gender_hint(s) for s in batch]
            translated = self.translate_batch(
                src_lines,
                provider=provider,
                target_lang=target_lang,
                model=model,
                custom_base_url=custom_base_url,
                offline_gguf_path=offline_gguf_path,
                strict_retry=False,
                explicit_keys=explicit_keys,
                gender_hints=batch_gender_hints,
            )
            rows: List[Tuple[DubSegment, str, str]] = []
            for seg, out_text, seg_gender_hint in zip(batch, translated, batch_gender_hints):
                leak = ""
                if is_km:
                    clean, leaked = verify_khmer_script_clean(out_text)
                    if not clean:
                        if norm_prov == "google_translate":
                            leak = f"Mixed-script leak detected: {''.join(leaked[:8])}"
                        else:
                            # Auto-retry single leaked line with strict anti-leak prompt on LLM providers
                            try:
                                retry_out = self.translate_batch(
                                    [seg.source_text],
                                    provider=provider,
                                    target_lang=target_lang,
                                    model=model,
                                    custom_base_url=custom_base_url,
                                    offline_gguf_path=offline_gguf_path,
                                    strict_retry=True,
                                    explicit_keys=explicit_keys,
                                    gender_hints=[seg_gender_hint],
                                )[0]
                                out_text = retry_out
                                clean2, leaked2 = verify_khmer_script_clean(retry_out)
                                if not clean2:
                                    leak = f"Mixed-script leak detected: {''.join(leaked2[:8])}"
                            except Exception:
                                leak = f"Mixed-script leak detected: {''.join(leaked[:8])}"
                rows.append((seg, out_text, leak))
            return rows

        # Remote LLM/API providers batch independently, so multiple batches can run in parallel
        # while result order is restored below. Local/offline providers stay sequential.
        parallel_providers = {"gemini", "openai", "custom_openai", "local_web_api", "9router", "gemini_web2api"}
        max_w = 2 if norm_prov in ("9router", "gemini_web2api") else 4
        workers = min(max_w, len(batch_list)) if norm_prov in parallel_providers and len(batch_list) > 1 else 1

        ordered_rows: List[Tuple[DubSegment, str, str]] = []
        done_lines = 0
        if workers <= 1:
            for batch in batch_list:
                if cancel_cb is not None and cancel_cb():
                    raise InterruptedError("Stopped by user")
                rows = _process_batch(batch)
                ordered_rows.extend(rows)
                done_lines += len(batch)
                if progress_cb:
                    done = min(total, done_lines)
                    progress_cb(int(done / total * 100), f"Translated {done}/{total} lines ({provider})...")
        else:
            results_by_idx: Dict[int, List[Tuple[DubSegment, str, str]]] = {}
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="translate")
            try:
                futures = {pool.submit(_process_batch, batch): idx for idx, batch in enumerate(batch_list)}
                for fut in as_completed(futures):
                    if cancel_cb is not None and cancel_cb():
                        raise InterruptedError("Stopped by user")
                    idx = futures[fut]
                    rows = fut.result()
                    results_by_idx[idx] = rows
                    done_lines += len(batch_list[idx])
                    if progress_cb:
                        done = min(total, done_lines)
                        progress_cb(int(done / total * 100), f"Translated {done}/{total} lines ({provider})...")
            except BaseException:
                for fut in futures:
                    fut.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            pool.shutdown(wait=True)
            for idx in range(len(batch_list)):
                ordered_rows.extend(results_by_idx[idx])

        for seg, out_text, leak in ordered_rows:
            seg.translated_text = out_text
            seg.leak_warning = leak
        return segments
