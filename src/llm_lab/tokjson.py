"""Read a Hugging Face ``tokenizer.json`` by hand and apply its byte pair merges step by step (standard library only).

A byte-level BPE vocabulary does not store raw bytes: each byte is shown as one printable character
(GPT-2's table), so a space becomes ``Ġ`` and the three UTF-8 bytes of ``ộ`` become three odd-looking letters.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte → printable character table used by byte-level BPE vocabularies."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def to_stored(text: str) -> str:
    """Write ``text`` the way the vocabulary stores it: UTF-8 bytes, each mapped to its printable character."""
    table = bytes_to_unicode()
    return "".join(table[b] for b in text.encode("utf-8"))


def summary(d: dict[str, Any], first: int = 8) -> dict[str, Any]:
    """The parts of a tokenizer file that decide how text becomes ids, with the first merges as examples."""
    m = d["model"]
    merges = [_pair(x) for x in m["merges"]]
    pre = d.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers", [pre])
    regex = next((s["pattern"].get("Regex") for s in steps if s.get("type") == "Split"), None)
    return {
        "sections": list(d),
        "normalizer": (d.get("normalizer") or {}).get("type"),
        "pre_tokenizer_steps": [s.get("type") for s in steps],
        "split_regex": regex,
        "model_type": m["type"],
        "vocab": len(m["vocab"]),
        "merges": len(merges),
        "first_merges": [{"rank": i, "pair": list(p), "result": "".join(p)} for i, p in enumerate(merges[:first])],
        "added_tokens": len(d.get("added_tokens", [])),
        "added_special": sum(1 for a in d.get("added_tokens", []) if a.get("special")),
        "added_examples": [{"id": a["id"], "content": a["content"]} for a in d.get("added_tokens", [])[:4]],
        "decoder": (d.get("decoder") or {}).get("type"),
    }


def _pair(x: str | list[str]) -> tuple[str, str]:
    """A merge is stored as ``"a b"`` in older files and ``["a", "b"]`` in newer ones."""
    a, b = x.split(" ", 1) if isinstance(x, str) else x
    return a, b


def merge_ranks(d: dict[str, Any]) -> dict[tuple[str, str], int]:
    """Map each merge pair to its rank: the order it was learned in, lower = applied first."""
    return {_pair(x): i for i, x in enumerate(d["model"]["merges"])}


def bpe_trace(stored: str, ranks: dict[tuple[str, str], int]) -> list[dict[str, Any]]:
    """Apply the merges to one pre-tokenized chunk, always the lowest-rank pair first, recording every step."""
    parts = list(stored)
    steps = [{"parts": parts[:], "pair": None, "rank": None}]
    while len(parts) > 1:
        cands = [(ranks[p], i) for i, p in enumerate(pairwise(parts)) if p in ranks]
        if not cands:
            break
        rank, i = min(cands)
        pair = (parts[i], parts[i + 1])
        j, merged = 0, []
        while j < len(parts):  # merge every occurrence of this pair, left to right
            if j < len(parts) - 1 and (parts[j], parts[j + 1]) == pair:
                merged.append(parts[j] + parts[j + 1])
                j += 2
            else:
                merged.append(parts[j])
                j += 1
        parts = merged
        steps.append({"parts": parts[:], "pair": list(pair), "rank": rank})
    return steps
