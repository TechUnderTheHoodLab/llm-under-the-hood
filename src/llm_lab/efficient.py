"""Part 5 · Efficient architectures and quantization, measured on Qwen3-0.6B-Base (CPU) and real config files.

The maths lives in ``kernels.py`` and ``quant.py`` (plain NumPy, tested). This module applies it to the real
model: KV cache and parameters from published configs, how sparse real attention is, MoE and attention timing,
one weight matrix quantized format by format, the whole model quantized (perplexity), and GGUF files run by
Ollama when it is available.
"""

from __future__ import annotations

import json
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from llm_lab import config, kernels, quant
from llm_lab.model import Loaded


def _r(x: float, n: int = 4) -> float:
    """Round for the JSON result."""
    return round(float(x), n)


def _median_ms(fn: Any, runs: int = 7) -> float:
    """Median wall time of ``fn()`` in milliseconds, after one warm-up call."""
    fn()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return statistics.median(t) * 1000


# --- a. KV cache and parameters from real config files ----------------------------------------------------------
def arch_configs() -> dict[str, dict[str, Any]]:
    """Download (a few KB each) and read the pinned config.json files; multimodal configs keep their text part."""
    from huggingface_hub import hf_hub_download

    out = {}
    for name, (repo, rev) in config.ARCH_CONFIGS.items():
        path = hf_hub_download(repo, "config.json", revision=rev, cache_dir=config.HF_CACHE)
        c = json.loads(Path(path).read_text(encoding="utf-8"))
        out[name] = {**c, **c.get("text_config", {})}
    return out


def arch_table(cfgs: dict[str, dict[str, Any]], contexts: tuple[int, ...]) -> list[dict[str, Any]]:
    """Per model: attention kind, KV bytes per token (bfloat16), fixed linear-attention state, KV at each context."""
    rows = []
    for name, c in cfgs.items():
        kv = kernels.kv_bytes_per_token(c, 2)
        state = kernels.linear_state_bytes(c, 4)
        row = {
            "model": name,
            "kind": kv["kind"],
            "layers": c["num_hidden_layers"],
            "full_attention_layers": kv["full_layers"],
            "kv_bytes_per_token": kv["bytes"],
            "if_plain_mha_bytes_per_token": kv["if_plain_mha_bytes"],
            "linear_state_bytes": state,
            "max_context": c.get("max_position_embeddings"),
            "gib_at": {str(n): _r((kv["bytes"] * n + state) / 2**30, 2) for n in contexts},
        }
        if "num_experts" in c or "n_routed_experts" in c:
            row["experts"] = c.get("num_experts") or c.get("n_routed_experts")
            row["experts_per_token"] = c["num_experts_per_tok"]
            row["shared_experts"] = c.get("n_shared_experts") or int(bool(c.get("shared_expert_intermediate_size")))
        if c.get("model_type") in ("qwen3_moe", "deepseek_v3"):
            row["params"] = kernels.moe_params(c)
        rows.append(row)
    return rows


def kv_knob(m: Loaded, contexts: tuple[int, ...]) -> list[dict[str, Any]]:
    """Qwen3-0.6B with 16 (MHA), 8 (its real GQA), 2 and 1 (MQA) KV heads: KV per token and at each context."""
    c = m.model.config
    rows = []
    for kvh in (16, 8, 2, 1):
        b = 2 * c.num_hidden_layers * kvh * c.head_dim * 2
        rows.append(
            {
                "kv_heads": kvh,
                "name": {16: "MHA", 1: "MQA"}.get(kvh, "GQA"),
                "is_real": kvh == c.num_key_value_heads,
                "bytes_per_token": b,
                "gib_at": {str(n): _r(b * n / 2**30, 3) for n in contexts},
            }
        )
    return rows


# --- b. how sparse is real attention? ----------------------------------------------------------------------------
def attention_sparsity(m: Loaded, text: str, ks: tuple[int, ...] = (16, 32, 64), window: int = 64) -> dict[str, Any]:
    """Share of each query's attention that falls on its top-k keys, or on 4 sink tokens + the last ``window``.

    Measured on all 28 × 16 heads for queries in the second half of the text (so each sees 200+ keys).
    This is what sparse attention bets on: most weight sits on a few keys.
    """
    import torch

    ids = m.tok(text, add_special_tokens=False)["input_ids"]
    m.model.set_attn_implementation("eager")
    try:
        with torch.inference_mode():
            att = m.model(torch.tensor([ids]), output_attentions=True).attentions
    finally:
        m.model.set_attn_implementation("sdpa")
    A = torch.stack([a[0] for a in att]).double()  # layers × heads × T × T
    T = A.shape[-1]
    rows = A[:, :, T // 2 :, :]  # queries from the middle on
    srt = rows.sort(dim=-1, descending=True).values
    top = {str(k): _r(srt[..., :k].sum(-1).mean(), 4) for k in ks}
    by_layer = {str(k): [_r(srt[layer, :, :, :k].sum(-1).mean(), 3) for layer in range(A.shape[0])] for k in ks}
    pos = torch.arange(T)
    q = torch.arange(T // 2, T)[:, None]
    keep = (pos[None, :] < 4) | ((q - pos[None, :] < window) & (pos[None, :] <= q))
    sink_window = _r((rows * keep).sum(-1).mean(), 4)
    return {
        "tokens": T,
        "queries": T - T // 2,
        "mean_keys_seen": _r((T // 2 + T) / 2, 1),
        "topk_share": top,
        "topk_share_by_layer": by_layer,
        "sink_plus_window": {"window": window, "share": sink_window},
        "worst_head_top64": _r(srt[..., :64].sum(-1).mean(-1).min(), 4),
    }


# --- c. mixture of experts: time per token and routing -----------------------------------------------------------
def moe_timing(
    hidden: int = 1024, expert: int = 768, n_experts: int = 8, k: int = 2, tokens: int = 1
) -> dict[str, Any]:
    """One SwiGLU MLP per expert. Time per decode step: dense with all experts' width, MoE top-k, dense of k width.

    On a memory-bound decode step the time follows the weights *read*, so the MoE layer costs about what its
    active experts cost, while it stores (and can learn) as much as the wide dense layer.
    """
    import torch

    torch.manual_seed(0)
    lin = torch.nn.functional.linear

    def mlp_w(width: int) -> list[Any]:
        return [torch.randn(width, hidden) * 0.02, torch.randn(width, hidden) * 0.02, torch.randn(hidden, width) * 0.02]

    def mlp(x: Any, w: list[Any]) -> Any:
        return lin(torch.nn.functional.silu(lin(x, w[0])) * lin(x, w[1]), w[2])

    wide, narrow = mlp_w(expert * n_experts), mlp_w(expert * k)
    experts = [mlp_w(expert) for _ in range(n_experts)]
    router = torch.randn(n_experts, hidden) * 0.02
    x = torch.randn(tokens, hidden)

    def moe() -> Any:
        p = torch.softmax(x @ router.T, dim=-1)
        w, idx = p.topk(k, dim=-1)
        w = w / w.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        for t in range(tokens):
            for j in range(k):
                out[t] += w[t, j] * mlp(x[t : t + 1], experts[int(idx[t, j])])[0]
        return out

    with torch.inference_mode():
        dense_ms = _median_ms(lambda: mlp(x, wide), 51)
        moe_ms = _median_ms(moe, 51)
        narrow_ms = _median_ms(lambda: mlp(x, narrow), 51)
    per_expert = 3 * hidden * expert
    return {
        "hidden": hidden,
        "expert_width": expert,
        "experts": n_experts,
        "k": k,
        "params_dense_wide": n_experts * per_expert,
        "params_moe_total": n_experts * per_expert + n_experts * hidden,
        "params_moe_active": k * per_expert + n_experts * hidden,
        "dense_wide_ms": _r(dense_ms, 4),
        "moe_ms": _r(moe_ms, 4),
        "dense_narrow_ms": _r(narrow_ms, 4),
    }


def routing(m: Loaded, text: str, layer: int = 14, n_experts: int = 8, k: int = 2) -> dict[str, Any]:
    """Route the real hidden states of every token through an *untrained* router, and measure how uneven the load is.

    Training adds a balancing loss (or DeepSeek's bias term) because, left alone, some experts get most tokens.
    """
    import torch

    ids = m.tok(text, add_special_tokens=False)["input_ids"]
    with torch.inference_mode():
        h = m.model(torch.tensor([ids]), output_hidden_states=True).hidden_states[layer][0].double().numpy()
    w = np.random.default_rng(0).normal(0, 1 / np.sqrt(h.shape[1]), (n_experts, h.shape[1]))
    hn = h / np.linalg.norm(h, axis=1, keepdims=True) * np.sqrt(h.shape[1])
    idx, wt = kernels.route(hn, w, k)
    load = np.bincount(idx.ravel(), minlength=n_experts) / idx.size
    toks = [m.tok.decode([i]) for i in ids]
    sample = [{"token": toks[t], "experts": idx[t].tolist(), "weights": [_r(x, 3) for x in wt[t]]} for t in range(8)]
    return {
        "tokens": len(ids),
        "load_share": [_r(x, 3) for x in load],
        "even_share": _r(1 / n_experts, 3),
        "sample": sample,
    }


# --- d. attention cost per decode step: softmax attention vs a fixed linear-attention state ----------------------
def decode_step_cost(
    contexts: tuple[int, ...] = (1024, 4096, 16384, 65536), heads: int = 16, d: int = 128
) -> list[dict]:
    """Time for one new token of one layer: attend over ``n`` cached keys, vs update and read a d × d state."""
    import torch

    torch.manual_seed(0)
    rows = []
    for n in contexts:
        q = torch.randn(heads, 1, d)
        kc, vc = torch.randn(heads, n, d), torch.randn(heads, n, d)
        S = torch.zeros(heads, d, d)
        kk, vv = torch.nn.functional.normalize(torch.randn(heads, d), dim=-1), torch.randn(heads, d)

        def soft(q: Any = q, kc: Any = kc, vc: Any = vc) -> Any:
            return torch.softmax(q @ kc.transpose(1, 2) / d**0.5, -1) @ vc

        def delta(q: Any = q, S: Any = S, kk: Any = kk, vv: Any = vv) -> Any:
            s = 0.99 * (S - 0.5 * (S @ kk[..., None]) @ kk[:, None, :]) + 0.5 * vv[..., None] @ kk[:, None, :]
            return s @ q.transpose(1, 2)

        with torch.inference_mode():
            rows.append(
                {
                    "context": n,
                    "softmax_ms": _r(_median_ms(soft, 15), 4),
                    "delta_ms": _r(_median_ms(delta, 15), 4),
                    "kv_mib": _r(2 * heads * n * d * 2 / 2**20, 2),
                    "state_mib": _r(heads * d * d * 4 / 2**20, 2),
                }
            )
    return rows


# --- e. FlashAttention: exact, tiled, and the memory it avoids ---------------------------------------------------
def flash_check(n: int = 1024, d: int = 64, tile: int = 128) -> dict[str, Any]:
    """Tiled online-softmax attention against the standard one, the walk on one row, and score-matrix memory."""
    rng = np.random.default_rng(0)
    q, k, v = rng.normal(size=(3, n, d))
    diff = float(np.abs(kernels.attention(q, k, v) - kernels.flash_attention(q, k, v, tile)).max())
    walk = kernels.online_softmax_walk([2.0, 1.0, 0.5, 4.0, 3.0, 1.5], 3)
    mem = [
        {
            "tokens": t,
            "scores_mib_per_head": _r(t * t * 2 / 2**20, 1),
            "scores_gib_all_heads": _r(t * t * 2 * 32 / 2**30, 1),
            "tile_kib": _r(tile * tile * 4 / 1024, 1),
        }
        for t in (4096, 32768, 131072)
    ]
    return {"tokens": n, "head_dim": d, "tile": tile, "max_diff": diff, "walk": walk, "memory": mem}


def attention_timing(lengths: tuple[int, ...] = (1024, 2048, 4096), heads: int = 16, d: int = 128) -> list[dict]:
    """CPU prefill attention: write the T × T scores out (naive) vs PyTorch's fused scaled_dot_product_attention."""
    import torch

    torch.manual_seed(0)
    rows = []
    for t in lengths:
        q, k, v = (torch.randn(1, heads, t, d) for _ in range(3))
        mask = torch.ones(t, t, dtype=torch.bool).tril()

        def naive(q: Any = q, k: Any = k, v: Any = v, mask: Any = mask) -> Any:
            s = (q @ k.transpose(-1, -2)) / d**0.5
            return torch.softmax(s.masked_fill(~mask, float("-inf")), -1) @ v

        def fused(q: Any = q, k: Any = k, v: Any = v) -> Any:
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

        with torch.inference_mode():
            same = float((naive() - fused()).abs().max())
            rows.append(
                {
                    "tokens": t,
                    "naive_ms": _r(_median_ms(naive, 5), 1),
                    "fused_ms": _r(_median_ms(fused, 5), 1),
                    "scores_mib": _r(heads * t * t * 4 / 2**20, 1),
                    "max_diff": same,
                }
            )
    return rows


# --- f. quantization of one real matrix ---------------------------------------------------------------------------
def _weight(m: Loaded, layer: int) -> np.ndarray:
    """The MLP down-projection of one layer as float32 NumPy, shape (hidden, ffn)."""
    return m.model.model.layers[layer].mlp.down_proj.weight.detach().float().numpy().copy()


def quant_matrix(m: Loaded, layer: int) -> dict[str, Any]:
    """Every format on one real weight matrix: bits per weight, error, plus one block of 32 taken apart."""
    w = _weight(m, layer)
    rows = []
    for f in quant.FORMATS:
        e = quant.error(w, quant.roundtrip(w, f))
        bpw = quant.bits_per_weight(f, w.shape[1], w.shape[0])
        rows.append({"format": f.name, "bits_per_weight": _r(bpw, 3), "mib": _r(w.size * bpw / 8 / 2**20, 2), **e})
    a = np.abs(w)
    row = int(a.max(axis=1).argmax())
    big = int(a[row].argmax())
    start = big - big % 32
    return {
        "tensor": f"model.layers.{layer}.mlp.down_proj.weight",
        "shape": list(w.shape),
        "bf16_mib": _r(w.size * 2 / 2**20, 2),
        "std": _r(w.std(), 5),
        "max_abs": _r(a.max(), 4),
        "max_over_std": _r(a.max() / w.std(), 1),
        "share_over_6_std": _r((a > 6 * w.std()).mean(), 6),
        "formats": rows,
        "ordinary_block": quant.block_walk(w[0, :32], quant.FORMATS[5]),
        "outlier_block": {
            "row": row,
            "start": start,
            "q4": quant.block_walk(w[row, start : start + 32], quant.FORMATS[5]),
        },
    }


def awq_demo(m: Loaded, text: str, layer: int, alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)) -> dict:
    """Activation-aware scaling (AWQ's idea) on one layer: output error of 4-bit weights for each alpha."""
    import torch

    seen: list[Any] = []
    mod = m.model.model.layers[layer].mlp.down_proj
    h = mod.register_forward_hook(lambda _m, i, _o: seen.append(i[0][0].float().numpy().copy()))
    try:
        with torch.inference_mode():
            m.model(torch.tensor([m.tok(text, add_special_tokens=False)["input_ids"]]))
    finally:
        h.remove()
    x, w = seen[0], _weight(m, layer)
    f = quant.Format("int4 group 128", 4, 128, False)
    act = np.abs(x).mean(axis=0)
    errs = [{"alpha": a, "output_rel_error": _r(quant.awq_error(w, x, f, a), 5)} for a in alphas]
    best = min(errs, key=lambda r: r["output_rel_error"])
    return {
        "layer": layer,
        "format": f.name,
        "tokens": int(x.shape[0]),
        "channel_act_max_over_median": _r(act.max() / np.median(act), 1),
        "errors": errs,
        "best": best,
        "gain": _r(errs[0]["output_rel_error"] / best["output_rel_error"], 3),
    }


# --- g. the whole model quantized: perplexity and an answer per format -------------------------------------------
def _perplexity(m: Loaded, ids: list[int]) -> float:
    """exp(mean loss) of the model on the text: how surprised it is per token (lower is better)."""
    import torch

    with torch.inference_mode():
        out = m.model(torch.tensor([ids]), labels=torch.tensor([ids]))
    return float(torch.exp(out.loss))


def _greedy(m: Loaded, prompt: str, steps: int = 10) -> str:
    """Greedy continuation (no sampling) so the formats can be compared word for word."""
    import torch

    ids = m.tok(prompt, add_special_tokens=False)["input_ids"]
    with torch.inference_mode():
        out = m.model.generate(torch.tensor([ids]), max_new_tokens=steps, do_sample=False)
    return m.tok.decode(out[0, len(ids) :])


def quant_model(m: Loaded, text: str, prompt: str) -> list[dict[str, Any]]:
    """Quantize every linear layer of the 28 blocks with each format (embedding kept), then score and answer.

    The weights are rounded and stored back as float32 ("fake quantization"): the numbers the model computes
    with are exactly the quantized ones; only the speed is not that of an int kernel (Ollama shows that part).
    """
    import torch

    ids = m.tok(text, add_special_tokens=False)["input_ids"]
    lins = [mod for layer in m.model.model.layers for mod in layer.modules() if isinstance(mod, torch.nn.Linear)]
    original = [mod.weight.detach().clone() for mod in lins]
    n_quant = sum(w.numel() for w in original)
    rows = [{"format": "float32 (reference)", "bits_per_weight": 32.0}]
    rows.append({"format": "bfloat16", "bits_per_weight": 16.0})
    rows += [
        {"format": f.name, "bits_per_weight": None, "_f": f} for f in quant.FORMATS if f.block != -1 or f.bits == 8
    ]
    try:
        for row in rows:
            f = row.pop("_f", None)
            with torch.no_grad():
                for mod, w in zip(lins, original):
                    if row["format"] == "bfloat16":
                        mod.weight.copy_(w.bfloat16().float())
                    elif f is not None:
                        mod.weight.copy_(torch.from_numpy(quant.roundtrip(w.numpy(), f)))
                    else:
                        mod.weight.copy_(w)
            if f is not None:
                row["bits_per_weight"] = _r(quant.bits_per_weight(f, original[0].shape[1], original[0].shape[0]), 3)
            row["perplexity"] = _r(_perplexity(m, ids), 3)
            row["answer"] = _greedy(m, prompt)
            row["linear_mib"] = _r(n_quant * row["bits_per_weight"] / 8 / 2**20, 1)
            print(f"    {row['format']}: ppl {row['perplexity']}, {row['answer']!r}")
    finally:
        with torch.no_grad():
            for mod, w in zip(lins, original):
                mod.weight.copy_(w)
    base = rows[0]["perplexity"]
    for row in rows:
        row["vs_float32"] = _r(row["perplexity"] / base - 1, 4)
    return rows


# --- h. memory needed to run a model ------------------------------------------------------------------------------
def memory_plan(
    params_b: float, kv_per_token: int, contexts: tuple[int, ...], bpw: dict[str, float]
) -> list[dict[str, Any]]:
    """Weights (parameters × bits per weight) plus KV cache (bytes per token × context), in GiB."""
    rows = []
    for name, b in bpw.items():
        weights = params_b * 1e9 * b / 8 / 2**30
        rows.append(
            {
                "format": name,
                "bits_per_weight": b,
                "weights_gib": _r(weights, 2),
                "total_gib_at": {str(n): _r(weights + kv_per_token * n / 2**30, 2) for n in contexts},
            }
        )
    return rows


# --- i. GGUF files through Ollama (optional) ----------------------------------------------------------------------
def _post(path: str, body: dict[str, Any], timeout: float = 600) -> dict[str, Any]:
    """POST JSON to the local Ollama server and return its JSON reply."""
    req = urllib.request.Request(
        config.OLLAMA_URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ollama_runs(text: str, prompt: str, runs: int = 3, new_tokens: int = 128) -> dict[str, Any] | None:
    """Prefill and decode speed of each GGUF quantization on CPU only (num_gpu 0), median of ``runs``.

    Decode is timed twice: after a short prompt, and after the long text (attention then reads a longer cache).

    Returns ``None`` when no Ollama server answers at ``LLM_LAB_OLLAMA_URL`` or the models are not pulled.
    """
    try:
        with urllib.request.urlopen(config.OLLAMA_URL + "/api/version", timeout=3) as r:
            ver = json.loads(r.read())["version"]
        sizes = {
            x["name"]: x["size"]
            for x in json.loads(urllib.request.urlopen(config.OLLAMA_URL + "/api/tags").read())["models"]
        }
    except OSError:
        return None
    rows = []
    for tag in config.OLLAMA_TAGS:
        if tag not in sizes:
            return None
        info = _post("/api/show", {"model": tag})
        params = info.get("model_info", {}).get("general.parameter_count")
        opts = {"num_gpu": 0, "num_thread": config.THREADS, "temperature": 0, "seed": 0, "num_predict": new_tokens}
        _post("/api/generate", {"model": tag, "prompt": prompt, "raw": True, "stream": False, "options": opts})
        dec, dec_long, pre = [], [], []
        for i in range(runs):  # a different first line each run, so Ollama cannot reuse a cached prompt
            body = {"model": tag, "raw": True, "stream": False, "options": opts}
            r = _post("/api/generate", {**body, "prompt": f"Note {i + 1}.\n{prompt}"})
            dec.append(r["eval_count"] / r["eval_duration"] * 1e9)
            r = _post("/api/generate", {**body, "prompt": f"Part {i + 1}.\n{text}"})
            dec_long.append(r["eval_count"] / r["eval_duration"] * 1e9)
            pre.append(r["prompt_eval_count"] / r["prompt_eval_duration"] * 1e9)
        a = _post(
            "/api/generate",
            {"model": tag, "prompt": prompt, "raw": True, "stream": False, "options": {**opts, "num_predict": 12}},
        )
        ans = a["response"]
        ps = json.loads(urllib.request.urlopen(config.OLLAMA_URL + "/api/ps").read())["models"]
        loaded = next((x for x in ps if x["name"] == tag), {})
        rows.append(
            {
                "tag": tag,
                "quant": info.get("details", {}).get("quantization_level"),
                "file_mb": _r(sizes[tag] / 1e6, 1),
                "params": params,
                "bits_per_weight": _r(sizes[tag] * 8 / params, 2) if params else None,
                "decode_tok_s": _r(statistics.median(dec), 1),
                "decode_after_long_prompt_tok_s": _r(statistics.median(dec_long), 1),
                "prefill_tok_s": _r(statistics.median(pre), 1),
                "prefill_tokens": r["prompt_eval_count"],
                "loaded_mb": _r(loaded.get("size", 0) / 1e6, 1),
                "context": loaded.get("context_length"),
                "answer": ans,
            }
        )
        print(f"    {tag}: {rows[-1]['decode_tok_s']} tok/s decode, {rows[-1]['file_mb']} MB")
    show = _post("/api/show", {"model": config.OLLAMA_TAGS[-1]})
    return {"version": ver, "processor": "CPU only (num_gpu 0)", "rows": rows, "parameters": show.get("parameters", "")}
