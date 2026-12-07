"""Turns sampled token ids into the exact completion text Lean sees, plus one codepoint span per token.

Works on raw bytes, because Lean symbols (ℝ, ≤, ⟨) are multi-byte and BPE tokens can split them. A
token's span is [chars completed before its first byte, chars completed after its last byte), so the
token that finishes a split character owns it. A trailing incomplete character (truncated generation)
is dropped. Special tokens such as EOS contribute no text.
"""
from __future__ import annotations

import codecs
import json


def _gpt2_byte_decoder() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class TokenBytes:
    """Maps a token id to its bytes for byte-level BPE (GPT-2 style) or sentencepiece-with-byte-fallback."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.special = set(tokenizer.all_special_ids)
        decoder = json.loads(tokenizer.backend_tokenizer.to_str()).get("decoder") or {}
        self.byte_level = decoder.get("type") == "ByteLevel"
        self.byte_decoder = _gpt2_byte_decoder()
        self.added = set(tokenizer.get_added_vocab().values())
        self.cache: dict[int, bytes] = {}
        self.unknown = 0

    def __call__(self, tid: int) -> bytes:
        if tid in self.cache:
            return self.cache[tid]
        piece = None if tid in self.special else self.tok.convert_ids_to_tokens(int(tid))
        if piece is None:
            out = b""
            self.unknown += tid not in self.special
        elif tid in self.added:
            out = piece.encode("utf-8")
        else:
            if self.byte_level and all(c in self.byte_decoder for c in piece):
                out = bytes(self.byte_decoder[c] for c in piece)
            elif self.byte_level:
                out = piece.encode("utf-8")
                self.unknown += 1
            elif piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
                out = bytes([int(piece[3:5], 16)])
            else:
                out = piece.replace("▁", " ").encode("utf-8")
        self.cache[tid] = out
        return out


def text_and_offsets(token_ids, token_bytes: TokenBytes) -> tuple[str, list[tuple[int, int]]]:
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pieces, offsets, n_chars = [], [], 0
    for tid in token_ids:
        start = n_chars
        for b in token_bytes(tid):
            s = dec.decode(bytes([b]))
            if s:
                pieces.append(s)
                n_chars += len(s)
        offsets.append((start, n_chars))
    return "".join(pieces), offsets


def token_covering(offsets, pos: int) -> int | None:
    """Index of the token whose span covers char pos, else the first non-empty token starting after it."""
    after = None
    for k, (s, e) in enumerate(offsets):
        if s <= pos < e:
            return k
        if after is None and s >= pos and e > s:
            after = k
    return after
