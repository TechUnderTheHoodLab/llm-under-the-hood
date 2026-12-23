"""Part 4 · Generation on the real model: prefill and decode, the KV cache, batching, sampling, speculative decoding.

Every number is measured on CPU. The sampling rules themselves live in ``sampling.py`` (plain NumPy, tested).
The speculative-decoding target is Qwen3-1.7B-Base (same tokenizer, ~3.4 GB download, loaded only by ``target()``).
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from llm_lab import config, sampling
from llm_lab.model import Loaded, load

Pick = Callable[[np.ndarray, list[int]], int]


def _r(x: float, n: int = 4) -> float:
    """Round for the JSON result."""
    return round(float(x), n)


def _ids(m: Loaded, text: str) -> list[int]:
    """Token ids of ``text`` without special tokens."""
    return m.tok(text, add_special_tokens=False)["input_ids"]


def _random_ids(n: int, batch: int = 1, seed: int = 0) -> Any:
    """``batch`` rows of ``n`` random ordinary token ids (timing does not depend on what the tokens say)."""
    import torch

    return torch.randint(1000, 100000, (batch, n), generator=torch.Generator().manual_seed(seed))


@cache
def target() -> Loaded:
    """The bigger model of the same family, used as the target in speculative decoding (float32, CPU)."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM

    folder = Path(snapshot_download(config.TARGET_ID, revision=config.TARGET_REVISION, cache_dir=config.HF_CACHE))
    mdl = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()
    return Loaded(load().tok, mdl, folder)


def cache_bytes(c: Any) -> int:
    """Bytes held by a KV cache: the keys and values of every layer."""
    return sum(t.numel() * t.element_size() for layer in c.layers for t in (layer.keys, layer.values))


def kv_formula(m: Loaded, dtype_bytes: int) -> dict[str, Any]:
    """KV cache per token = 2 (K and V) × layers × KV heads × head size × bytes per number."""
    c = m.model.config
    per = 2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim * dtype_bytes
    return {
        "layers": c.num_hidden_layers,
        "kv_heads": c.num_key_value_heads,
        "head_dim": c.head_dim,
        "dtype_bytes": dtype_bytes,
        "bytes_per_token": per,
        "mib_at": {str(n): _r(per * n / 2**20, 1) for n in (1024, 8192, 32768)},
    }


# --- prefill, decode, bandwidth ----------------------------------------------------------------------------------


def prefill_decode(m: Loaded, lengths: tuple[int, ...], steps: int = 16) -> list[dict[str, Any]]:
    """For each prompt length: time to read the prompt at once (prefill), then ms per new token with the cache.

    Also checks the real cache size against the formula.
    """
    import torch

    rows = []
    for n in lengths:
        ids = _random_ids(n)
        with torch.inference_mode():
            m.model(ids[:, :8])  # warm-up
            t0 = time.perf_counter()
            out = m.model(ids, use_cache=True)
            prefill = time.perf_counter() - t0
            kv = out.cache
            nxt = out.logits[:, -1:].argmax(-1)
            ms = []
            for _ in range(steps):
                t0 = time.perf_counter()
                out = m.model(nxt, cache=kv, use_cache=True)
                ms.append((time.perf_counter() - t0) * 1000)
                nxt = out.logits[:, -1:].argmax(-1)
        real = cache_bytes(kv)
        rows.append(
            {
                "tokens": n,
                "prefill_ms": _r(prefill * 1000, 1),
                "prefill_tok_s": _r(n / prefill, 1),
                "decode_ms": _r(statistics.median(ms), 2),
                "decode_tok_s": _r(1000 / statistics.median(ms), 1),
                "cache_bytes": real,
                "cache_bytes_per_token": _r(real / (n + steps), 1),
            }
        )
    return rows


def bandwidth(gib: float = 1.0, runs: int = 5) -> dict[str, Any]:
    """Measured memory read speed: time summing a ``gib`` GiB float32 array (median of ``runs``)."""
    import torch

    x = torch.ones(int(gib * 2**30 / 4))
    times = []
    for _ in range(runs + 1):
        t0 = time.perf_counter()
        float(x.sum())
        times.append(time.perf_counter() - t0)
    gbs = x.numel() * 4 / statistics.median(times[1:]) / 1e9
    del x
    return {"gb_per_s": _r(gbs, 1)}


def ceiling(m: Loaded, gb_per_s: float, measured_tok_s: float) -> dict[str, Any]:
    """Each new token reads every weight once, so tokens/s ≤ memory speed ÷ model bytes. Compare with measured."""
    params = sum(p.numel() for p in m.model.parameters())
    rows = {}
    for name, b in (("float32", 4), ("bfloat16", 2), ("int4", 0.5)):
        size = params * b
        rows[name] = {"gb": _r(size / 1e9, 2), "ceiling_tok_s": _r(gb_per_s * 1e9 / size, 1)}
    return {"params": params, "by_dtype": rows, "measured_float32_tok_s": measured_tok_s}


# --- the cache, batching ------------------------------------------------------------------------------------------


def with_without_cache(m: Loaded, prompt_tokens: int = 256, steps: int = 48) -> dict[str, Any]:
    """Greedy-generate ``steps`` tokens twice: re-reading the whole text each step, and with the KV cache.

    Same tokens both ways; returns ms for each step so the growth is visible.
    """
    import torch

    ids = _random_ids(prompt_tokens, seed=1)
    out_a, ms_a = ids, []
    with torch.inference_mode():
        for _ in range(steps):
            t0 = time.perf_counter()
            nxt = m.model(out_a, use_cache=False).logits[:, -1:].argmax(-1)
            ms_a.append((time.perf_counter() - t0) * 1000)
            out_a = torch.cat([out_a, nxt], 1)
        t0 = time.perf_counter()
        o = m.model(ids, use_cache=True)
        ms_b = [(time.perf_counter() - t0) * 1000]
        kv, nxt, got = o.cache, o.logits[:, -1:].argmax(-1), [ids]
        for _ in range(steps - 1):
            got.append(nxt)
            t0 = time.perf_counter()
            o = m.model(nxt, cache=kv, use_cache=True)
            ms_b.append((time.perf_counter() - t0) * 1000)
            nxt = o.logits[:, -1:].argmax(-1)
        got.append(nxt)
    same = torch.equal(out_a, torch.cat(got, 1))
    return {
        "prompt_tokens": prompt_tokens,
        "steps": steps,
        "no_cache_ms": [_r(x, 1) for x in ms_a],
        "cache_ms": [_r(x, 1) for x in ms_b],
        "no_cache_total_s": _r(sum(ms_a) / 1000, 2),
        "cache_total_s": _r(sum(ms_b) / 1000, 2),
        "same_tokens": same,
    }


def batch_throughput(m: Loaded, batches: tuple[int, ...], context: int = 128, steps: int = 16) -> list[dict[str, Any]]:
    """Decode ``steps`` tokens for ``b`` requests at once: tokens/s for the whole batch and ms per step."""
    import torch

    rows = []
    for b in batches:
        ids = _random_ids(context, batch=b, seed=2)
        with torch.inference_mode():
            o = m.model(ids, use_cache=True)
            kv, nxt = o.cache, o.logits[:, -1:].argmax(-1)
            ms = []
            for _ in range(steps):
                t0 = time.perf_counter()
                o = m.model(nxt, cache=kv, use_cache=True)
                ms.append((time.perf_counter() - t0) * 1000)
                nxt = o.logits[:, -1:].argmax(-1)
        step = statistics.median(ms)
        rows.append({"batch": b, "step_ms": _r(step, 1), "tok_s": _r(b * 1000 / step, 1)})
    return rows


def serving_sim(seed: int = 0, n: int = 200, slots: int = 16) -> dict[str, Any]:
    """Static vs continuous batching and up-front vs paged KV memory, on ``n`` requests with mixed answer lengths."""
    rng = np.random.default_rng(seed)
    lengths = [int(x) for x in np.clip(rng.lognormal(4.5, 0.9, n), 4, 2000)]
    return {
        "requests": n,
        "slots": slots,
        "length_median": int(np.median(lengths)),
        "length_max": max(lengths),
        "static": sampling.serve_queue(lengths, slots, continuous=False),
        "continuous": sampling.serve_queue(lengths, slots, continuous=True),
        "memory": sampling.kv_reservation(lengths, max_len=2048, block=16),
    }


# --- sampling on real logits --------------------------------------------------------------------------------------


def _logits(m: Loaded, ids: list[int]) -> np.ndarray:
    """Next-token logits for ``ids`` as float64 NumPy."""
    import torch

    with torch.inference_mode():
        return m.model(torch.tensor([ids])).logits[0, -1].double().numpy()


def _generate(m: Loaded, ids: list[int], steps: int, pick: Pick) -> list[int]:
    """Generate ``steps`` tokens with the KV cache; ``pick(logits, all_ids_so_far)`` chooses each one."""
    import torch

    seq = list(ids)
    with torch.inference_mode():
        o = m.model(torch.tensor([seq]), use_cache=True)
        for _ in range(steps):
            t = pick(o.logits[0, -1].double().numpy(), seq)
            seq.append(t)
            o = m.model(torch.tensor([[t]]), cache=o.cache, use_cache=True)
    return seq[len(ids) :]


def _sampler(temperature: float, rng: np.random.Generator, penalty: float = 1.0) -> Pick:
    """A pick function: optional repetition penalty, then temperature, then one random draw."""

    def pick(logits: np.ndarray, seen: list[int]) -> int:
        if penalty != 1.0:
            logits = sampling.repetition_penalty(logits, seen, penalty)
        p = sampling.softmax(logits, temperature)
        return int(rng.choice(len(p), p=p))

    return pick


def _top(m: Loaded, p: np.ndarray, k: int = 8) -> list[list[Any]]:
    """The ``k`` most likely tokens as [text, probability]."""
    return [[m.tok.decode([int(i)]), _r(p[i], 4)] for i in np.argsort(p)[::-1][:k]]


def temperatures(m: Loaded, prompt: str, temps: tuple[float, ...], samples: int = 3, steps: int = 12) -> dict[str, Any]:
    """The same logits at several temperatures: top tokens, entropy, tokens covering 90 %, and sampled endings."""
    ids = _ids(m, prompt)
    logits = _logits(m, ids)
    rows = []
    for t in temps:
        p = sampling.softmax(logits, t)
        cum = np.cumsum(np.sort(p)[::-1])
        rng = np.random.default_rng(7)
        endings = [m.tok.decode(_generate(m, ids, steps, _sampler(t, rng))) for _ in range(samples)]
        rows.append(
            {
                "t": t,
                "top": _top(m, p),
                "entropy_bits": _r(sampling.entropy_bits(p), 2),
                "tokens_for_90": int((cum < 0.9).sum()) + 1,
                "endings": endings,
            }
        )
    return {"prompt": prompt, "logits_top": [_r(x, 2) for x in np.sort(logits)[::-1][:8]], "rows": rows}


def truncation(m: Loaded, prompts: dict[str, str], temps: tuple[float, ...]) -> list[dict[str, Any]]:
    """How many tokens top-k 40, top-p 0.9 and min-p 0.05 keep, on a confident and an open prompt."""
    rows = []
    for name, prompt in prompts.items():
        logits = _logits(m, _ids(m, prompt))
        for t in temps:
            p = sampling.softmax(logits, t)
            rows.append(
                {
                    "prompt": name,
                    "t": t,
                    "top1": _r(p.max(), 3),
                    "top_k_40": 40,
                    "top_p_0.9": int(np.count_nonzero(sampling.top_p(p, 0.9))),
                    "min_p_0.05": int(np.count_nonzero(sampling.min_p(p, 0.05))),
                    "min_p_0.05_mass": _r(p[p >= 0.05 * p.max()].sum(), 3),
                }
            )
    return rows


def _repeat_share(ids: list[int], n: int = 3) -> float:
    """Share of n-grams in ``ids`` that already appeared earlier (0 = no repetition)."""
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return 1 - len(set(grams)) / max(len(grams), 1)


def repetition(m: Loaded, prompt: str, steps: int = 48, penalty: float = 1.3) -> dict[str, Any]:
    """Greedy decoding with and without the repetition penalty: the text and how much of it repeats."""
    ids = _ids(m, prompt)
    rows = {}
    for name, pen in (("plain", 1.0), ("penalty", penalty)):
        rng = np.random.default_rng(0)
        out = _generate(m, ids, steps, _sampler(0, rng, pen))
        rows[name] = {"text": m.tok.decode(out), "repeat_3gram": _r(_repeat_share(out), 3)}
    return {"prompt": prompt, "penalty_value": penalty, **rows}


def logprobs(m: Loaded, prompt: str, steps: int = 8) -> dict[str, Any]:
    """Greedy tokens with their log-probability and the runner-up: what an API returns as 'logprobs'."""
    ids, rows = _ids(m, prompt), []
    for _ in range(steps):
        p = sampling.softmax(_logits(m, ids), 1.0)
        a, b = np.argsort(p)[::-1][:2]
        rows.append([m.tok.decode([int(a)]), _r(np.log(p[a]), 3), m.tok.decode([int(b)]), _r(np.log(p[b]), 3)])
        ids = [*ids, int(a)]
    return {"prompt": prompt, "rows": rows, "sum_logprob": _r(sum(r[1] for r in rows), 3)}


def structured(m: Loaded, prompt: str, fields: tuple[str, ...], max_tokens: int = 8) -> dict[str, Any]:
    """JSON by constrained decoding: keys and punctuation forced, values generated greedily under a mask.

    Every token that would break the JSON string (a quote or a newline inside it) is masked out, except the
    plain closing quote, which ends the value. Compared with the same prompt decoded freely.
    """
    vocab = len(m.tok)
    texts = [m.tok.decode([i]) for i in range(vocab)]
    quote = _ids(m, '"')[0]
    legal = np.array([('"' not in s and "\n" not in s) for s in texts])
    legal[quote] = True
    free = m.tok.decode(_generate(m, _ids(m, prompt), 24, _sampler(0, np.random.default_rng(0))))
    seq = _ids(m, prompt)
    forced = generated = 0
    out = "{"
    for i, f in enumerate(fields):
        piece = ("" if i == 0 else ", ") + f'"{f}": "'
        out += piece
        seq += _ids(m, piece)
        forced += len(_ids(m, piece))
        for _ in range(max_tokens):
            lg = _logits(m, seq)
            lg[len(legal) :] = -np.inf
            lg[: len(legal)][~legal] = -np.inf
            t = int(lg.argmax())
            seq.append(t)
            if t == quote:
                break
            out += texts[t]
            generated += 1
        out += '"'
    out += "}"
    return {
        "prompt": prompt,
        "free": free,
        "constrained": out,
        "legal_tokens": int(legal.sum()),
        "vocab": vocab,
        "forced_tokens": forced,
        "generated_tokens": generated,
    }


def determinism(m: Loaded, prompt: str, n: int = 100, steps: int = 12, temp: float = 0.8) -> dict[str, Any]:
    """``n`` answers to one prompt, sampled at ``temp`` and greedy; and batch-size effects on the logits."""
    import torch

    ids = _ids(m, prompt)
    rng = np.random.default_rng(3)
    with torch.inference_mode():
        x = torch.tensor([ids] * n)
        o, o_g = m.model(x, use_cache=True), m.model(x, use_cache=True)
        kv_s, kv_g = o.cache, o_g.cache
        lg_s = lg_g = o.logits[:, -1].double().numpy()
        sampled: list[list[int]] = [[] for _ in range(n)]
        greedy: list[list[int]] = [[] for _ in range(n)]
        for _ in range(steps):
            ts = [int(rng.choice(lg_s.shape[1], p=sampling.softmax(r, temp))) for r in lg_s]
            tg = [int(r.argmax()) for r in lg_g]
            for i in range(n):
                sampled[i].append(ts[i])
                greedy[i].append(tg[i])
            lg_s = m.model(torch.tensor([[t] for t in ts]), cache=kv_s, use_cache=True).logits[:, -1]
            lg_g = m.model(torch.tensor([[t] for t in tg]), cache=kv_g, use_cache=True).logits[:, -1]
            lg_s, lg_g = lg_s.double().numpy(), lg_g.double().numpy()
        one = m.model(torch.tensor([ids])).logits[0, -1]
        diffs = {}
        for b in (2, 7, 32):
            many = m.model(torch.tensor([ids] * b)).logits[0, -1]
            diffs[str(b)] = {
                "max_abs_diff": float((one - many).abs().max()),
                "same_top": bool(one.argmax() == many.argmax()),
            }
    texts_s = [m.tok.decode(s) for s in sampled]
    counts: dict[str, int] = {}
    for s in texts_s:
        counts[s] = counts.get(s, 0) + 1
    common = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
    return {
        "prompt": prompt,
        "n": n,
        "temp": temp,
        "distinct_sampled": len(counts),
        "most_common": [[t, c] for t, c in common],
        "distinct_greedy": len({tuple(g) for g in greedy}),
        "greedy_text": m.tok.decode(greedy[0]),
        "batch_vs_single": diffs,
    }


# --- speculative decoding -----------------------------------------------------------------------------------------


def _spec_run(d: Loaded, t: Loaded, ids: list[int], steps: int, k: int, temp: float, seed: int) -> dict[str, Any]:
    """Speculative decoding with draft ``d`` and target ``t``, ``steps`` new tokens, ``k`` guesses per round.

    The draft guesses ``k`` tokens one by one, the target scores all of them in one pass, and each guess
    is kept with probability min(1, p/q). On the first
    rejection a replacement is drawn from max(0, p − q); if all ``k`` are kept, the target's next token is free.
    Both caches are cut back to the kept tokens after every round.
    """
    import torch

    rng = np.random.default_rng(seed)
    seq = list(ids)
    rounds = accepted = 0
    with torch.inference_mode():
        cd = d.model(torch.tensor([seq[:-1]]), use_cache=True).cache
        ct = t.model(torch.tensor([seq[:-1]]), use_cache=True).cache
        t0 = time.perf_counter()
        while len(seq) - len(ids) < steps:
            rounds += 1
            drafts, qs, x = [], [], seq[-1]
            for _ in range(k):
                lq = d.model(torch.tensor([[x]]), cache=cd, use_cache=True).logits[0, -1].double().numpy()
                q = sampling.softmax(lq, temp)
                x = int(rng.choice(len(q), p=q))
                drafts.append(x)
                qs.append(q)
            lt = t.model(torch.tensor([[seq[-1], *drafts]]), cache=ct, use_cache=True).logits[0].double().numpy()
            ps = [sampling.softmax(row, temp) for row in lt]
            new = []
            for i, x in enumerate(drafts):
                ok, tok = sampling.accept_or_resample(ps[i], qs[i], x, rng)
                new.append(tok)
                if not ok:
                    break
            a = len(new) - (0 if ok else 1)
            accepted += a
            if ok:
                p = ps[k]
                new.append(int(rng.choice(len(p), p=p)))
                d.model(torch.tensor([[drafts[-1]]]), cache=cd, use_cache=True)
            elif k - 1 - a > 0:
                cd.crop(-(k - 1 - a))
            if k - a > 0:  # crop takes minus the number of tokens to drop
                ct.crop(-(k - a))
            seq += new
        sec = time.perf_counter() - t0
    out = seq[len(ids) : len(ids) + steps]
    return {
        "tokens": out,
        "rounds": rounds,
        "acceptance": _r(accepted / (rounds * k), 3),
        "tokens_per_round": _r((len(seq) - len(ids)) / rounds, 2),
        "ms_per_token": _r(sec * 1000 / (len(seq) - len(ids)), 1),
    }


def _plain_run(m: Loaded, ids: list[int], steps: int, temp: float, seed: int) -> dict[str, Any]:
    """The target alone, one token per pass, timed the same way."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    out = _generate(m, ids, steps, _sampler(temp, rng))
    return {"tokens": out, "ms_per_token": _r((time.perf_counter() - t0) * 1000 / steps, 1)}


def speculative(prompt: str, steps: int = 48, ks: tuple[int, ...] = (2, 4, 6)) -> dict[str, Any]:
    """Draft = Qwen3-0.6B-Base, target = Qwen3-1.7B-Base. Greedy (exactness check) and sampled at T = 0.8."""
    d, t = load(), target()
    ids = _ids(d, prompt)
    base_g = _plain_run(t, ids, steps, 0, 0)
    draft_ms = _plain_run(d, ids, steps, 0, 0)["ms_per_token"]
    rows = []
    for k in ks:
        g = _spec_run(d, t, ids, steps, k, 0, 0)
        s = _spec_run(d, t, ids, steps, k, 0.8, 5)
        rows.append(
            {
                "k": k,
                "greedy": {key: g[key] for key in ("acceptance", "tokens_per_round", "ms_per_token")},
                "greedy_same_as_target": g["tokens"] == base_g["tokens"],
                "sampled": {key: s[key] for key in ("acceptance", "tokens_per_round", "ms_per_token")},
            }
        )
    base_s = _plain_run(t, ids, steps, 0.8, 5)
    return {
        "prompt": prompt,
        "draft": config.MODEL_ID,
        "target": config.TARGET_ID,
        "target_params": sum(p.numel() for p in t.model.parameters()),
        "steps": steps,
        "target_ms": base_g["ms_per_token"],
        "target_sampled_ms": base_s["ms_per_token"],
        "draft_ms": draft_ms,
        "text": d.tok.decode(base_g["tokens"]),
        "rows": rows,
    }
