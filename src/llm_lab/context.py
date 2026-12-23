"""Long context on the real model: find one code among distractors at different depths, and reuse a cached prefix.

A key-value retrieval test in the spirit of "Lost in the Middle" (Liu et al., 2023), scaled down to a laptop:
a few thousand tokens of filler stories, ten sentences "The code for the <key> is <4 digits>.", then a question about
one key. Correct means the model's top-1 prediction matches every digit of the code (teacher-forced, one forward pass).
"""

from __future__ import annotations

import copy
import random
import statistics
import time
from typing import Any

KEYS = (
    "red door",
    "blue box",
    "green gate",
    "old safe",
    "back office",
    "north tower",
    "small locker",
    "garden shed",
    "main vault",
    "east window",
    "silver case",
    "top drawer",
)


def _needle(key: str, code: str) -> str:
    return f" The code for the {key} is {code}. "


def build(
    tok: Any, filler: list[int], length: int, depth: float, rng: random.Random, distractors: int = 9
) -> dict[str, Any]:
    """Token ids of filler + needles + question; the asked needle sits at ``depth`` (0 = start, 1 = end)."""
    keys = rng.sample(KEYS, distractors + 1)
    codes = [f"{rng.randint(1000, 9999)}" for _ in keys]
    start = rng.randint(0, len(filler) - length - 1)
    body = list(filler[start : start + length])
    spots = sorted(rng.sample(range(0, length), distractors))
    target_at = int(depth * length)
    inserts = [(target_at, 0)] + [(s, i + 1) for i, s in enumerate(spots)]
    for pos, k in sorted(inserts, key=lambda t: -t[0]):
        body[pos:pos] = tok(_needle(keys[k], codes[k]), add_special_tokens=False)["input_ids"]
    q = tok(
        f"\n\nQuestion: What is the code for the {keys[0]}?\nAnswer: The code for the {keys[0]} is",
        add_special_tokens=False,
    )["input_ids"]
    ans = tok(f" {codes[0]}", add_special_tokens=False)["input_ids"]
    return {"ids": body + q, "answer": ans, "tokens": len(body) + len(q)}


def retrieve(m: Any, case: dict[str, Any]) -> dict[str, Any]:
    """One forward pass over prompt + answer: is every answer token the top-1 prediction? Also the prefill time."""
    import torch

    ids = case["ids"] + case["answer"]
    t = time.perf_counter()
    with torch.inference_mode():
        logits = m.model(input_ids=torch.tensor([ids])).logits[0]
    sec = time.perf_counter() - t
    n = len(case["answer"])
    pred = logits[-n - 1 : -1].argmax(-1).tolist()
    logp = logits[-n - 1 : -1].float().log_softmax(-1)
    lp = sum(float(logp[i, case["answer"][i]]) for i in range(n))
    return {"ok": pred == case["answer"], "logprob": lp, "seconds": sec}


def depth_sweep(
    m: Any, filler: list[int], lengths: tuple[int, ...], depths: tuple[float, ...], trials: int
) -> list[dict[str, Any]]:
    """Accuracy and mean prefill time for every (length, depth), ``trials`` random cases each (fixed seed)."""
    out = []
    for length in lengths:
        for d in depths:
            rng = random.Random(f"{length}-{d}")
            res = [retrieve(m, build(m.tok, filler, length, d, rng)) for _ in range(trials)]
            out.append(
                {
                    "length": length,
                    "depth": d,
                    "accuracy": round(sum(r["ok"] for r in res) / trials, 3),
                    "mean_logprob": round(statistics.mean(r["logprob"] for r in res), 3),
                    "prefill_s": round(statistics.median(r["seconds"] for r in res), 2),
                }
            )
            print(f"    {length} tokens, depth {d:.2f}: {out[-1]['accuracy']:.2f}")
    return out


def prefix_cache(m: Any, filler: list[int], prefix: int, question: str, runs: int = 3) -> dict[str, Any]:
    """Time to first token for prefix + question: computed from scratch vs reusing the prefix's KV cache.

    This is what "prompt caching" in an API does: the shared beginning (system prompt, documents) is computed once.
    """
    import torch

    pre = list(filler[:prefix])
    q = m.tok(question, add_special_tokens=False)["input_ids"]
    full, cached = [], []
    with torch.inference_mode():
        base = m.model(input_ids=torch.tensor([pre]), use_cache=True).cache
        for _ in range(runs):
            t = time.perf_counter()
            a = m.model(input_ids=torch.tensor([pre + q])).logits[0, -1]
            full.append(time.perf_counter() - t)
            kv = copy.deepcopy(base)
            t = time.perf_counter()
            b = m.model(input_ids=torch.tensor([q]), cache=kv, use_cache=True).logits[0, -1]
            cached.append(time.perf_counter() - t)
    return {
        "prefix_tokens": prefix,
        "question_tokens": len(q),
        "full_s": round(statistics.median(full), 3),
        "cached_s": round(statistics.median(cached), 3),
        "speedup": round(statistics.median(full) / statistics.median(cached), 1),
        "same_top1": int(a.argmax()) == int(b.argmax()),
        "logits_max_abs_diff": float(f"{float((a - b).abs().max()):.3g}"),
    }
