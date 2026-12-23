"""Byte pair encoding (BPE) from scratch: learn merges from word counts, then split new words with them.

Small and slow on purpose: it prints every step of the algorithm that real tokenizers run on billions of words.
"""

from __future__ import annotations

from collections import Counter
from itertools import pairwise
from typing import NamedTuple


class Merge(NamedTuple):
    """One learned merge: the pair that was joined, how often it appeared, and the vocabulary after the merge."""

    pair: tuple[str, str]
    count: int
    vocab_size: int


def pair_counts(words: dict[tuple[str, ...], int]) -> Counter[tuple[str, str]]:
    """Count every adjacent pair of symbols, weighted by how often each word appears."""
    counts: Counter[tuple[str, str]] = Counter()
    for symbols, freq in words.items():
        for a, b in pairwise(symbols):
            counts[a, b] += freq
    return counts


def apply_merge(symbols: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    """Replace every occurrence of ``pair`` in ``symbols`` with the joined symbol, scanning left to right."""
    out: list[str] = []
    i = 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            out.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


def train(word_counts: dict[str, int], num_merges: int) -> tuple[list[Merge], set[str]]:
    """Learn up to ``num_merges`` merges; ties are broken by the pair that sorts first, so results are stable.

    Returns the merges in the order they were learned and the final vocabulary (single characters + merges).
    """
    words = {tuple(w): f for w, f in word_counts.items()}
    vocab = {ch for w in word_counts for ch in w}
    merges: list[Merge] = []
    for _ in range(num_merges):
        counts = pair_counts(words)
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))
        words = {apply_merge(s, best): f for s, f in words.items()}
        vocab.add(best[0] + best[1])
        merges.append(Merge(best, counts[best], len(vocab)))
    return merges, vocab


def encode(word: str, merges: list[Merge]) -> list[str]:
    """Split ``word`` into pieces by replaying the learned merges in order, like a real BPE tokenizer."""
    symbols = tuple(word)
    for m in merges:
        symbols = apply_merge(symbols, m.pair)
    return list(symbols)
