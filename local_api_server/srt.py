# local_api_server/srt.py
"""SRT subtitle parser, 25-40 block chunker, prompt builder, and index/timestamp-preserving reassembler."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from local_api_server.parser import BalancedBracketParser

SRT_MIN_CHUNK_BLOCKS = 25
SRT_MAX_CHUNK_BLOCKS = 40
SRT_DEFAULT_CHUNK_BLOCKS = 30

_SRT_TIMESTAMP_RE = re.compile(
    r"^\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[,.]\d{3}(?:\s+[^\r\n]*)?)\s*$"
)
_SRT_INDEX_RE = re.compile(r"^\s*(\d+)\s*$")


@dataclass(frozen=True)
class SRTBlock:
    """Single SRT subtitle block preserving its original index number and timestamp line."""

    index: int
    timestamp: str
    text: str

    def format(self) -> str:
        return f"{self.index}\n{self.timestamp}\n{self.text}"


def is_srt_content(raw_text: str) -> bool:
    """Return True if `raw_text` contains valid SRT subtitle blocks."""
    if not raw_text or "-->" not in raw_text:
        return False
    return len(parse_srt(raw_text)) > 0


def parse_srt(raw_text: str) -> List[SRTBlock]:
    """Parse SRT content into `SRTBlock` entries while preserving exact index numbers and timestamps."""
    normalized = (raw_text or "").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    raw_groups = re.split(r"\n{2,}", normalized.strip())
    blocks: List[SRTBlock] = []

    for group in raw_groups:
        lines = [ln for ln in group.split("\n") if ln.strip() != ""]
        if len(lines) < 2:
            continue

        idx_match = _SRT_INDEX_RE.match(lines[0])
        ts_match = _SRT_TIMESTAMP_RE.match(lines[1])
        if idx_match and ts_match:
            block_index = int(idx_match.group(1))
            timestamp = ts_match.group(1).strip()
            text = "\n".join(lines[2:]).strip()
            blocks.append(SRTBlock(index=block_index, timestamp=timestamp, text=text))
            continue

        # Handle occasional missing index line by checking line 0 for timestamp
        ts_match_0 = _SRT_TIMESTAMP_RE.match(lines[0])
        if ts_match_0:
            block_index = len(blocks) + 1
            timestamp = ts_match_0.group(1).strip()
            text = "\n".join(lines[1:]).strip()
            blocks.append(SRTBlock(index=block_index, timestamp=timestamp, text=text))

    return blocks


def chunk_srt_blocks(
    blocks: List[SRTBlock],
    chunk_size: int = SRT_DEFAULT_CHUNK_BLOCKS,
    min_chunk: int = SRT_MIN_CHUNK_BLOCKS,
    max_chunk: int = SRT_MAX_CHUNK_BLOCKS,
) -> List[List[SRTBlock]]:
    """Split SRT blocks into chunks of 25-40 blocks per prompt.

    - If `len(blocks) <= max_chunk`, returns a single chunk containing all blocks.
    - If `len(blocks) > max_chunk`, splits into balanced chunks strictly within `[min_chunk, max_chunk]`
      whenever mathematically possible (avoiding tiny trailing tail chunks).
    """
    if not blocks:
        return []

    target = max(min_chunk, min(max_chunk, int(chunk_size)))
    total = len(blocks)
    if total <= max_chunk:
        return [list(blocks)]

    # Choose chunk count so each chunk stays within [min_chunk, max_chunk]
    num_chunks = max(2, int(math.ceil(total / target)))
    while num_chunks > 1 and (total // num_chunks) < min_chunk and math.ceil(total / (num_chunks - 1)) <= max_chunk:
        num_chunks -= 1

    base_size, remainder = divmod(total, num_chunks)
    chunks: List[List[SRTBlock]] = []
    cursor = 0
    for i in range(num_chunks):
        size = base_size + (1 if i < remainder else 0)
        chunks.append(blocks[cursor : cursor + size])
        cursor += size
    return chunks


def format_srt(blocks: List[SRTBlock]) -> str:
    """Serialize `SRTBlock` entries back into standard SRT text preserving indices and timestamps."""
    return "\n\n".join(block.format() for block in blocks) + ("\n" if blocks else "")


def build_srt_chunk_prompt(
    chunk: List[SRTBlock],
    source_lang: str,
    target_lang: str,
    context: Optional[str] = None,
) -> str:
    """Build a structured JSON prompt for translating one 25-40 block SRT chunk."""
    source_desc = "the automatically detected source language" if source_lang.lower() == "auto" else source_lang
    context_block = f"\nContext: {context}\n" if context else ""
    payload = [{"index": b.index, "timestamp": b.timestamp, "text": b.text} for b in chunk]
    serialized = json.dumps(payload, ensure_ascii=False)
    return (
        f"Translate the 'text' field of each SRT subtitle entry from {source_desc} into {target_lang}. "
        f"Preserve the exact 'index' numbers and 'timestamp' strings unchanged. "
        f"Return ONLY a valid JSON array of exactly {len(chunk)} objects with keys "
        f"'index', 'timestamp', and 'text' (or a JSON array of {len(chunk)} translated strings in the exact same order), "
        f"with no markdown fences or commentary.{context_block}\n"
        f"{serialized}"
    )


def extract_translated_srt_chunk(
    raw_reply: str,
    original_chunk: List[SRTBlock],
) -> Tuple[Optional[List[SRTBlock]], Optional[str]]:
    """Parse translated SRT chunk output and guarantee original index numbers and timestamps are preserved.

    Returns `(translated_blocks, None)` on success, or `(None, error_reason)` if non-JSON/malformed.
    """
    expected = len(original_chunk)
    cleaned = (raw_reply or "").strip()
    if not cleaned:
        return None, "Empty SRT translation response."

    # 1. Preferred: balanced-bracket JSON array of objects or strings
    arrays = BalancedBracketParser.parse_arrays(cleaned)
    for arr in arrays:
        if len(arr) != expected:
            continue

        # Array of strings matching chunk order
        if all(isinstance(item, str) for item in arr):
            return [
                SRTBlock(index=orig.index, timestamp=orig.timestamp, text=str(txt).strip())
                for orig, txt in zip(original_chunk, arr)
            ], None

        # Array of objects with index/text fields
        if all(isinstance(item, dict) and "text" in item for item in arr):
            by_index = {}
            for item in arr:
                try:
                    by_index[int(item["index"])] = str(item["text"]).strip()
                except (KeyError, TypeError, ValueError):
                    pass
            if len(by_index) == expected and all(orig.index in by_index for orig in original_chunk):
                return [
                    SRTBlock(index=orig.index, timestamp=orig.timestamp, text=by_index[orig.index])
                    for orig in original_chunk
                ], None
            # Positional match preserving original indices & timestamps
            return [
                SRTBlock(index=orig.index, timestamp=orig.timestamp, text=str(item["text"]).strip())
                for orig, item in zip(original_chunk, arr)
            ], None

    # 2. Fallback: valid SRT output matching exact block count (always re-anchor index & timestamp)
    parsed_srt = parse_srt(cleaned)
    if len(parsed_srt) == expected:
        return [
            SRTBlock(index=orig.index, timestamp=orig.timestamp, text=trn.text)
            for orig, trn in zip(original_chunk, parsed_srt)
        ], None

    return None, f"Malformed or non-JSON SRT chunk response (expected {expected} blocks): {cleaned[:140]!r}"
