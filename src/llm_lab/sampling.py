"""Part 4 · Sampling rules and serving maths in plain NumPy, so each one can be tested without the model.

* temperature, top-k, top-p, min-p and the repetition penalty, applied to a vector of logits
* the speculative-decoding acceptance rule (accept with min(1, p/q), else sample from the residual max(0, p − q))
* a request queue served by static batching and by continuous batching
* KV-cache memory reserved up front versus in fixed-size blocks (the idea behind PagedAttention)
"""

from __future__ import annotations

from typing import Any

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Divide the logits by ``temperature``, then softmax. Temperature 0 means greedy: all mass on the top logit."""
    x = np.asarray(logits, dtype=np.float64)
    if temperature == 0:
        p = np.zeros_like(x)
        p[int(x.argmax())] = 1.0
        return p
    z = x / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


def entropy_bits(p: np.ndarray) -> float:
    """Uncertainty of a distribution in bits (0 = certain)."""
    q = p[p > 0]
    return float(-(q * np.log2(q)).sum())


def top_k(p: np.ndarray, k: int) -> np.ndarray:
    """Keep the ``k`` most likely tokens, set the rest to 0 and renormalise."""
    keep = np.argsort(p)[::-1][:k]
    out = np.zeros_like(p)
    out[keep] = p[keep]
    return out / out.sum()


def top_p(p: np.ndarray, top: float) -> np.ndarray:
    """Keep the smallest set of most likely tokens whose probabilities add up to at least ``top``, renormalise."""
    order = np.argsort(p)[::-1]
    cum = np.cumsum(p[order])
    n = int(np.searchsorted(cum, top) + 1)
    out = np.zeros_like(p)
    out[order[:n]] = p[order[:n]]
    return out / out.sum()


def min_p(p: np.ndarray, ratio: float) -> np.ndarray:
    """Keep every token whose probability is at least ``ratio`` × the top token's probability, renormalise."""
    out = np.where(p >= ratio * p.max(), p, 0.0)
    return out / out.sum()


def repetition_penalty(logits: np.ndarray, seen: list[int], penalty: float) -> np.ndarray:
    """Make tokens already in the text less likely: divide a positive logit by ``penalty``, multiply a negative one.

    This is the rule used by Hugging Face transformers and llama.cpp (from the CTRL paper, 2019).
    """
    x = np.array(logits, dtype=np.float64)
    for t in set(seen):
        x[t] = x[t] / penalty if x[t] > 0 else x[t] * penalty
    return x


def accept_or_resample(p: np.ndarray, q: np.ndarray, x: int, rng: np.random.Generator) -> tuple[bool, int]:
    """The speculative-decoding rule for one draft token ``x``.

    ``q`` is the draft model's distribution, ``p`` the target model's, at the same position.
    Accept ``x`` with probability min(1, p[x] / q[x]). If rejected, draw a replacement from max(0, p − q),
    renormalised. Together the two steps produce tokens distributed exactly as ``p``.
    """
    if rng.random() < min(1.0, p[x] / q[x]):
        return True, x
    r = np.maximum(p - q, 0.0)
    return False, int(rng.choice(len(p), p=r / r.sum()))


def serve_queue(lengths: list[int], slots: int, continuous: bool) -> dict[str, Any]:
    """Serve requests that each need ``lengths[i]`` decode steps on a GPU with room for ``slots`` at once.

    Static batching starts a new batch only when every request in the current one is done.
    Continuous batching refills a free slot at the very next step. Returns steps taken and slot use.
    """
    waiting = list(lengths)
    running: list[int] = []
    steps = busy = 0
    while waiting or running:
        if continuous or not running:
            while waiting and len(running) < slots:
                running.append(waiting.pop(0))
        busy += len(running)
        steps += 1
        running = [r - 1 for r in running if r > 1]
    return {"steps": steps, "slot_use": round(busy / (steps * slots), 3), "tokens": sum(lengths)}


def kv_reservation(lengths: list[int], max_len: int, block: int) -> dict[str, Any]:
    """KV-cache slots needed by requests of the given final ``lengths``.

    Reserved up front: every request reserves ``max_len`` slots, because its length is unknown at the start.
    Paged: memory is handed out in blocks of ``block`` tokens as the request grows, so at most one
    block per request is partly empty.
    """
    used = sum(lengths)
    upfront = max_len * len(lengths)
    paged = sum(-(-n // block) * block for n in lengths)
    return {
        "used": used,
        "upfront": upfront,
        "paged": paged,
        "upfront_waste": round(1 - used / upfront, 3),
        "paged_waste": round(1 - used / paged, 3),
    }
