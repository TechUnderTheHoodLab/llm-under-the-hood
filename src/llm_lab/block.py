"""Part 3 · One transformer block of the real model, recomputed by hand and measured.

Every function takes the loaded model from ``model.load()``. The hand-written block in ``by_hand`` is the
reference for the video: it must match the library's output for the same layer (``max_abs_diff``).
"""

from __future__ import annotations

import math
import statistics
import time
from typing import Any

from llm_lab.model import Loaded


def _r(x: float, n: int = 4) -> float:
    """Round a tensor scalar or float for the results file."""
    return round(float(x.detach() if hasattr(x, "detach") else x), n)


def _ids(m: Loaded, text: str) -> list[int]:
    return m.tok(text, add_special_tokens=False)["input_ids"]


def _hidden(m: Loaded, ids: list[int], attentions: bool = False) -> Any:
    """One forward pass that keeps the input of every layer (and the attention weights if asked)."""
    import torch

    if attentions:
        m.model.set_attn_implementation("eager")  # only the eager path returns the weights
    with torch.inference_mode():
        out = m.model(torch.tensor([ids]), output_hidden_states=True, output_attentions=attentions)
    if attentions:
        m.model.set_attn_implementation("sdpa")
    return out


def _rms(x: Any, w: Any, eps: float) -> Any:
    """RMSNorm: divide by the root mean square, then scale each dimension by its learned weight."""
    import torch

    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def _rotate_half(x: Any) -> Any:
    """RoPE in Qwen3 pairs dimension i with dimension i + 64 (not neighbours)."""
    import torch

    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def rope_tables(head_dim: int, theta: float, positions: Any) -> tuple[Any, Any, Any]:
    """Angles, cos and sin for every position and every pair of dimensions."""
    import torch

    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    ang = positions[:, None].float() * inv[None, :]
    emb = torch.cat((ang, ang), dim=-1)
    return inv, emb.cos(), emb.sin()


def _vec(t: Any, n: int = 4) -> list[float]:
    return [_r(v) for v in t.detach()[:n].tolist()]


def by_hand(m: Loaded, text: str, layer: int = 0, head: int = 0) -> dict[str, Any]:
    """Recompute one decoder layer with plain matrix maths and compare with the library.

    Steps: RMSNorm → Q, K, V → QK-norm → RoPE → GQA (share K, V) → scores / √d → causal mask → softmax
    → weighted sum of V → output projection → residual add → RMSNorm → SwiGLU MLP → residual add.
    """
    import torch

    c = m.model.config
    ids = _ids(m, text)
    T = len(ids)
    L = m.model.model.layers[layer]
    caught: list[Any] = []
    hook = L.register_forward_hook(lambda _m, _i, o: caught.append(o[0] if isinstance(o, tuple) else o))
    try:
        hs = _hidden(m, ids).hidden_states
    finally:
        hook.remove()
    a = L.self_attn
    nh, nkv, d = c.num_attention_heads, c.num_key_value_heads, c.head_dim
    eps = c.rms_norm_eps
    theta = c.rope_parameters["rope_theta"] if hasattr(c, "rope_parameters") else c.rope_theta
    last = T - 1
    with torch.inference_mode():
        x = hs[layer][0].float()
        rms_last = x[last].pow(2).mean().sqrt()
        h = _rms(x, L.input_layernorm.weight, eps)
        q = (h @ a.q_proj.weight.T).view(T, nh, d)
        k = (h @ a.k_proj.weight.T).view(T, nkv, d)
        v = (h @ a.v_proj.weight.T).view(T, nkv, d)
        qn, kn = _rms(q, a.q_norm.weight, eps), _rms(k, a.k_norm.weight, eps)
        _, cos, sin = rope_tables(d, theta, torch.arange(T))
        qr = qn * cos[:, None, :] + _rotate_half(qn) * sin[:, None, :]
        kr = kn * cos[:, None, :] + _rotate_half(kn) * sin[:, None, :]
        group = nh // nkv
        kx, vx = kr.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
        raw = torch.einsum("thd,shd->hts", qr, kx)
        scaled = raw / math.sqrt(d)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        masked = scaled.masked_fill(mask, float("-inf"))
        w = masked.softmax(-1)
        o = torch.einsum("hts,shd->thd", w, vx).reshape(T, nh * d)
        attn_out = o @ a.o_proj.weight.T
        x2 = x + attn_out
        h2 = _rms(x2, L.post_attention_layernorm.weight, eps)
        mlp = L.mlp
        g = h2 @ mlp.gate_proj.weight.T
        act = torch.nn.functional.silu(g)
        u = h2 @ mlp.up_proj.weight.T
        p = act * u
        down = p @ mlp.down_proj.weight.T
        x3 = x2 + down
        ref = caught[0][0].float()
        # the same scores without QK-norm, and without dividing by √d, to show what each step buys
        qr0 = q * cos[:, None, :] + _rotate_half(q) * sin[:, None, :]
        kr0 = (k * cos[:, None, :] + _rotate_half(k) * sin[:, None, :]).repeat_interleave(group, dim=1)
        raw_nonorm = torch.einsum("thd,shd->hts", qr0, kr0) / math.sqrt(d)
        no_scale_w = raw.masked_fill(mask, float("-inf")).softmax(-1)
    tri = ~mask
    return {
        "text": text,
        "tokens": [m.tok.decode([i]) for i in ids],
        "layer": layer,
        "head": head,
        "shapes": {
            "x": [T, c.hidden_size],
            "W_Q": list(a.q_proj.weight.T.shape),
            "W_K": list(a.k_proj.weight.T.shape),
            "W_V": list(a.v_proj.weight.T.shape),
            "W_O": list(a.o_proj.weight.T.shape),
            "Q": [T, nh, d],
            "K": [T, nkv, d],
            "V": [T, nkv, d],
            "scores": [nh, T, T],
            "gate_up": list(mlp.gate_proj.weight.T.shape),
            "down": list(mlp.down_proj.weight.T.shape),
        },
        "rmsnorm": {
            "eps": eps,
            "x_first": _vec(x[last]),
            "rms": _r(rms_last, 5),
            "normed_first": _vec(x[last] / rms_last),
            "gamma_first": _vec(L.input_layernorm.weight),
            "out_first": _vec(h[last]),
            "gamma_range": [_r(L.input_layernorm.weight.min()), _r(L.input_layernorm.weight.max())],
        },
        "qkv_first": {"q": _vec(q[last, head]), "k": _vec(k[last, head // group]), "v": _vec(v[last, head // group])},
        "qk_norm": {
            "q_norm_before_range": [_r(q.norm(dim=-1).min(), 2), _r(q.norm(dim=-1).max(), 2)],
            "q_norm_after_range": [_r(qn.norm(dim=-1).min(), 2), _r(qn.norm(dim=-1).max(), 2)],
            "k_norm_before_range": [_r(k.norm(dim=-1).min(), 2), _r(k.norm(dim=-1).max(), 2)],
            "k_norm_after_range": [_r(kn.norm(dim=-1).min(), 2), _r(kn.norm(dim=-1).max(), 2)],
            "q_gamma_range": [_r(a.q_norm.weight.min(), 3), _r(a.q_norm.weight.max(), 3)],
            "k_gamma_range": [_r(a.k_norm.weight.min(), 3), _r(a.k_norm.weight.max(), 3)],
            "score_absmax_without": _r(raw_nonorm[:, tri].abs().max(), 2),
            "score_absmax_with": _r(scaled[:, tri].abs().max(), 2),
        },
        "scores": {
            "raw": [[_r(s, 2) for s in row] for row in raw[head].tolist()],
            "scaled": [[_r(s, 2) for s in row] for row in scaled[head].tolist()],
            "weights": [[_r(s, 3) for s in row] for row in w[head].tolist()],
            "weights_without_sqrt_d": [[_r(s, 3) for s in row] for row in no_scale_w[head].tolist()],
            "mean_row_max_with": _r(w[:, 1:].max(-1).values.mean(), 3),
            "mean_row_max_without": _r(no_scale_w[:, 1:].max(-1).values.mean(), 3),
            "raw_std": _r(raw[:, tri].std(), 2),
            "scaled_std": _r(scaled[:, tri].std(), 3),
        },
        "mlp": {
            "gate_first": _vec(g[last]),
            "silu_first": _vec(act[last]),
            "up_first": _vec(u[last]),
            "product_first": _vec(p[last]),
            "near_zero_share": _r((p[last].abs() < 0.01 * p[last].abs().max()).float().mean(), 3),
            "top_units": [[int(i), _r(p[last, i], 3)] for i in p[last].abs().topk(5).indices.tolist()],
            "negative_gate_share": _r((g[last] < 0).float().mean(), 3),
        },
        "residual": {
            "x_norm": _r(x[last].norm(), 3),
            "attn_out_norm": _r(attn_out[last].norm(), 3),
            "mlp_out_norm": _r(down[last].norm(), 3),
            "out_norm": _r(x3[last].norm(), 3),
        },
        "max_abs_diff": float((x3 - ref).abs().max()),
    }


def residual_stream(m: Loaded, text: str) -> dict[str, Any]:
    """Norm of the stream at the last token after every layer, and the size of each layer's update.

    The library's last hidden state already has the final norm applied, so layer outputs are caught with hooks.
    """
    import torch

    ids = _ids(m, text)
    outs: list[Any] = []
    hooks = [
        layer.register_forward_hook(lambda _m, _i, o: outs.append((o[0] if isinstance(o, tuple) else o)[0, -1].float()))
        for layer in m.model.model.layers
    ]
    try:
        with torch.inference_mode():
            hs = m.model(torch.tensor([ids]), output_hidden_states=True).hidden_states
    finally:
        for h in hooks:
            h.remove()
    prev = hs[0][0, -1].float()
    rows = [{"layer": 0, "norm": _r(prev.norm(), 3), "update_ratio": None}]
    for i, o in enumerate(outs, 1):
        rows.append({"layer": i, "norm": _r(o.norm(), 3), "update_ratio": _r((o - prev).norm() / prev.norm(), 3)})
        prev = o
    return {"text": text, "last_token": m.tok.decode([ids[-1]]), "layers": rows}


def attention_maps(m: Loaded, text: str, query: str, key: str, top: int = 3) -> dict[str, Any]:
    """Real attention weights of all 28 × 16 heads for one sentence.

    Finds the heads where ``query`` looks most at ``key`` (e.g. 'it' → 'animal'), the strongest previous-token
    head, and how much weight goes to the very first token (the 'attention sink').
    """
    import torch

    ids = _ids(m, text)
    toks = [m.tok.decode([i]) for i in ids]
    qi, ki = toks.index(query), toks.index(key)
    att = torch.stack([a[0] for a in _hidden(m, ids, attentions=True).attentions]).float()  # layers × heads × T × T
    nl, nh, T, _ = att.shape
    q_to_k = att[:, :, qi, ki]
    best = q_to_k.flatten().topk(top)
    prev = torch.stack([att[:, :, t, t - 1] for t in range(1, T)], dim=-1).mean(-1)
    pl, ph = divmod(int(prev.flatten().argmax()), nh)
    first = att[:, :, 1:, 0].mean(-1)  # weight on token 0, averaged over the other queries

    def grid(layer: int, head: int) -> list[list[float]]:
        return [[_r(v, 3) for v in row] for row in att[layer, head].tolist()]

    heads = []
    for v, flat in zip(best.values.tolist(), best.indices.tolist(), strict=True):
        layer, head = divmod(flat, nh)
        heads.append({"layer": layer, "head": head, "weight": _r(v, 3), "grid": grid(layer, head)})
    return {
        "text": text,
        "tokens": toks,
        "query": query,
        "key": key,
        "it_heads": heads,
        "it_mean_all_heads": _r(q_to_k.mean(), 4),
        "it_uniform": _r(1 / (qi + 1), 4),
        "prev_token_head": {"layer": pl, "head": ph, "mean_weight": _r(prev[pl, ph], 3), "grid": grid(pl, ph)},
        "first_token_share_mean": _r(first.mean(), 3),
        "first_token_share_by_layer": [_r(first[layer].mean(), 3) for layer in range(nl)],
        "heads_over_half_on_first": int((first > 0.5).sum()),
        "heads_total": nl * nh,
    }


def rope_demo(m: Loaded, text: str, layer: int = 0, head: int = 0) -> dict[str, Any]:
    """RoPE with the real θ: angle per pair, and proof that the score depends only on the distance m − n."""
    import torch

    c = m.model.config
    d = c.head_dim
    theta = c.rope_parameters["rope_theta"] if hasattr(c, "rope_parameters") else c.rope_theta
    ids = _ids(m, text)
    hs = _hidden(m, ids).hidden_states
    L = m.model.model.layers[layer]
    a = L.self_attn
    with torch.inference_mode():
        h = _rms(hs[layer][0].float(), L.input_layernorm.weight, c.rms_norm_eps)
        q = _rms((h @ a.q_proj.weight.T).view(len(ids), -1, d), a.q_norm.weight, c.rms_norm_eps)[-1, head]
        k = _rms((h @ a.k_proj.weight.T).view(len(ids), -1, d), a.k_norm.weight, c.rms_norm_eps)[0, head // 2]

        def score(pm: int, pn: int) -> float:
            _, cos, sin = rope_tables(d, theta, torch.tensor([pm, pn]))
            qr = q * cos[0] + _rotate_half(q) * sin[0]
            kr = k * cos[1] + _rotate_half(k) * sin[1]
            return float(qr @ kr) / math.sqrt(d)

        inv, _, _ = rope_tables(d, theta, torch.tensor([0]))
    pairs = [(5, 3), (105, 103), (10005, 10003), (5, 0), (105, 100)]
    return {
        "theta": theta,
        "head_dim": d,
        "pairs": d // 2,
        "inv_freq_first": [_r(v, 6) for v in inv[:3].tolist()],
        "inv_freq_last": _r(inv[-1], 9),
        "angle_pair0_deg": {p: _r(math.degrees(p * inv[0].item()) % 360, 1) for p in (1, 2, 10)},
        "turns_last_pair_32k": _r(32768 * inv[-1].item() / (2 * math.pi), 4),
        "wavelength_last_pair_tokens": round(2 * math.pi / inv[-1].item()),
        "scores": [{"m": a_, "n": b_, "distance": a_ - b_, "score": _r(score(a_, b_), 5)} for a_, b_ in pairs],
    }


def param_count(m: Loaded) -> dict[str, Any]:
    """Count every parameter by block, from the real tensors, and check the sum against the model."""
    c = m.model.config
    L = m.model.model.layers[0]
    a, f = L.self_attn, L.mlp

    def n(t: Any) -> int:
        return int(t.weight.numel())

    attn = {"q_proj": n(a.q_proj), "k_proj": n(a.k_proj), "v_proj": n(a.v_proj), "o_proj": n(a.o_proj)}
    attn_norms = {"q_norm": n(a.q_norm), "k_norm": n(a.k_norm)}
    mlp = {"gate_proj": n(f.gate_proj), "up_proj": n(f.up_proj), "down_proj": n(f.down_proj)}
    norms = {"input_layernorm": n(L.input_layernorm), "post_attention_layernorm": n(L.post_attention_layernorm)}
    per_layer = sum(attn.values()) + sum(attn_norms.values()) + sum(mlp.values()) + sum(norms.values())
    emb = int(m.model.get_input_embeddings().weight.numel())
    final = n(m.model.model.norm)
    total = emb + c.num_hidden_layers * per_layer + final
    actual = sum(p.numel() for p in m.model.parameters())
    return {
        "attention": attn,
        "qk_norm": attn_norms,
        "mlp": mlp,
        "norms": norms,
        "per_layer": per_layer,
        "layers": c.num_hidden_layers,
        "all_layers": c.num_hidden_layers * per_layer,
        "embedding": emb,
        "final_norm": final,
        "total": total,
        "model_parameters": actual,
        "matches": total == actual,
        "share": {
            "embedding": _r(emb / total, 4),
            "attention": _r(c.num_hidden_layers * (sum(attn.values()) + sum(attn_norms.values())) / total, 4),
            "mlp": _r(c.num_hidden_layers * sum(mlp.values()) / total, 4),
            "norms": _r((c.num_hidden_layers * sum(norms.values()) + final) / total, 6),
        },
    }


def knobs(m: Loaded, context: int = 32768) -> list[dict[str, Any]]:
    """What changing one config value does to parameters and to the KV cache (bfloat16, 2 bytes per number)."""
    c = m.model.config
    base = {
        "layers": c.num_hidden_layers,
        "heads": c.num_attention_heads,
        "kv_heads": c.num_key_value_heads,
        "ffn": c.intermediate_size,
    }
    hd, H, V = c.head_dim, c.hidden_size, c.vocab_size

    def size(layers: int, heads: int, kv_heads: int, ffn: int) -> dict[str, Any]:
        attn = H * heads * hd + 2 * H * kv_heads * hd + heads * hd * H + 2 * hd
        per = attn + 3 * H * ffn + 2 * H
        params = V * H + layers * per + H
        kv_token = 2 * layers * kv_heads * hd * 2
        kv_mib = _r(kv_token * context / 2**20, 1)
        return {"params": params, "kv_bytes_per_token": kv_token, "kv_mib_at_context": kv_mib}

    rows = []
    for name, key, values in [
        ("kv heads", "kv_heads", [16, 8, 4, 1]),
        ("layers", "layers", [14, 28, 56]),
        ("FFN width", "ffn", [1536, 3072, 6144]),
    ]:
        for v in values:
            cfg = {**base, key: v}
            rows.append({"knob": name, "value": v, "is_real": v == base[key], **size(**cfg)})
    return rows


def time_split(m: Loaded, n_tokens: int, runs: int = 5) -> dict[str, Any]:
    """Where the time goes in one forward pass: attention, MLP, norms, embedding and LM head, median of ``runs``.

    Measured twice: a prompt of ``n_tokens`` processed at once (prefill), and one new token with the KV cache
    (decode). Forward hooks time each module; the CPU runs them one after another, so the clock is exact enough.
    """
    import torch

    mm = m.model.model
    groups: dict[str, list[Any]] = {
        "attention": [layer.self_attn for layer in mm.layers],
        "mlp": [layer.mlp for layer in mm.layers],
        "norms": [x for layer in mm.layers for x in (layer.input_layernorm, layer.post_attention_layernorm)]
        + [mm.norm],
        "embedding": [mm.embed_tokens],
        "lm_head": [m.model.lm_head],
    }
    spent: dict[str, float] = {}
    starts: dict[int, float] = {}

    def start(md: Any, _i: Any) -> None:
        starts[id(md)] = time.perf_counter()

    def stop(g: str) -> Any:
        def hook(md: Any, _i: Any, _o: Any) -> None:
            spent[g] = spent.get(g, 0.0) + time.perf_counter() - starts[id(md)]

        return hook

    hooks = []
    for g, mods in groups.items():
        for mod in mods:
            hooks.append(mod.register_forward_pre_hook(start))
            hooks.append(mod.register_forward_hook(stop(g)))
    gen = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, 100000, (1, n_tokens), generator=gen)
    result: dict[str, Any] = {"tokens": n_tokens}
    try:
        for phase in ("prefill", "decode"):
            per_run: list[dict[str, float]] = []
            totals = []
            for _ in range(runs + 1):  # first run warms up and is dropped
                with torch.inference_mode():
                    if phase == "prefill":
                        spent.clear()
                        t0 = time.perf_counter()
                        m.model(ids, use_cache=False)
                    else:
                        cache = m.model(ids, use_cache=True).cache
                        spent.clear()
                        t0 = time.perf_counter()
                        m.model(ids[:, -1:], cache=cache, use_cache=True)
                    totals.append(time.perf_counter() - t0)
                    per_run.append(dict(spent))
            per_run, totals = per_run[1:], totals[1:]
            total = statistics.median(totals)
            ms = {g: statistics.median(r[g] for r in per_run) * 1000 for g in groups}
            ms["other"] = max(total * 1000 - sum(ms.values()), 0.0)
            result[phase] = {
                "total_ms": _r(total * 1000, 2),
                "ms": {g: _r(v, 2) for g, v in ms.items()},
                "share": {g: _r(v / (total * 1000), 3) for g, v in ms.items()},
            }
    finally:
        for h in hooks:
            h.remove()
    return result


def matrix_samples(m: Loaded, text: str, layer: int = 0, head: int = 0, n: int = 8, grid: int = 16) -> dict[str, Any]:
    """Small real pieces of the block's matrices, for drawing them on screen.

    ``corners``: the top-left n × n numbers of every weight matrix (stored as input × output).
    ``vectors``: the first n numbers of x, Q, K, V for every token, and the full 128 numbers of the last token's
    query and of the first token's key in ``head`` (after QK-norm and RoPE), with their element-wise products.
    ``texture``: each weight matrix shrunk to a ``grid``-row picture, every cell the mean |w| of one block of weights.
    """
    import torch

    c = m.model.config
    ids = _ids(m, text)
    T = len(ids)
    L = m.model.model.layers[layer]
    a, f = L.self_attn, L.mlp
    d, eps = c.head_dim, c.rms_norm_eps
    theta = c.rope_parameters["rope_theta"] if hasattr(c, "rope_parameters") else c.rope_theta
    hs = _hidden(m, ids).hidden_states
    mats = {
        "W_Q": a.q_proj.weight.T,
        "W_K": a.k_proj.weight.T,
        "W_V": a.v_proj.weight.T,
        "W_O": a.o_proj.weight.T,
        "W_gate": f.gate_proj.weight.T,
        "W_up": f.up_proj.weight.T,
        "W_down": f.down_proj.weight.T,
    }
    with torch.inference_mode():
        x = hs[layer][0].float()
        h = _rms(x, L.input_layernorm.weight, eps)
        q = _rms((h @ a.q_proj.weight.T).view(T, -1, d), a.q_norm.weight, eps)
        k = _rms((h @ a.k_proj.weight.T).view(T, -1, d), a.k_norm.weight, eps)
        v = (h @ a.v_proj.weight.T).view(T, -1, d)
        _, cos, sin = rope_tables(d, theta, torch.arange(T))
        qr = q * cos[:, None, :] + _rotate_half(q) * sin[:, None, :]
        kr = k * cos[:, None, :] + _rotate_half(k) * sin[:, None, :]
        qv, kv = qr[-1, head], kr[0, head // (c.num_attention_heads // c.num_key_value_heads)]
        texture = {}
        for name, w in mats.items():
            rows, cols = w.shape
            gr = grid
            gc = max(1, round(grid * cols / rows))
            t = torch.nn.functional.adaptive_avg_pool2d(w.detach().float().abs()[None, None], (gr, gc))[0, 0]
            top = float(t.max())
            texture[name] = {"shape": [rows, cols], "cells": [[_r(v_ / top, 3) for v_ in row] for row in t.tolist()]}
    return {
        "text": text,
        "tokens": [m.tok.decode([i]) for i in ids],
        "corners": {k_: [[_r(v_, 4) for v_ in row] for row in w.detach()[:n, :n].tolist()] for k_, w in mats.items()},
        "vectors": {
            "x": [[_r(v_, 4) for v_ in row] for row in h[:, :n].tolist()],
            "Q": [[_r(v_, 3) for v_ in row] for row in q[:, head, :n].tolist()],
            "K": [[_r(v_, 3) for v_ in row] for row in k[:, head // 2, :n].tolist()],
            "V": [[_r(v_, 4) for v_ in row] for row in v[:, head // 2, :n].tolist()],
            "q_last": [_r(v_, 3) for v_ in qv.tolist()],
            "k_first": [_r(v_, 3) for v_ in kv.tolist()],
            "products": [_r(v_, 3) for v_ in (qv * kv).tolist()],
            "dot": _r(qv @ kv, 3),
            "dot_scaled": _r((qv @ kv) / math.sqrt(d), 3),
        },
        "texture": texture,
    }
