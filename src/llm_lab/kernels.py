"""Part 5 · Efficient-architecture ideas in plain NumPy, each small enough to test against the slow version.

* FlashAttention's trick: attention computed tile by tile with an online softmax, never holding the T × T scores
* linear attention: the same output from a growing sum (parallel form) and from a fixed-size state (recurrent form)
* the gated delta rule (Gated DeltaNet), the state update used by 2025–2026 hybrid models
* mixture-of-experts routing: softmax over experts, keep the top k
* KV cache per token and parameters, worked out from a model's config.json (GQA, MLA, hybrid linear attention, MoE)
"""

from __future__ import annotations

from typing import Any

import numpy as np


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = True) -> np.ndarray:
    """Standard attention: the full T × T score matrix, softmax per row, then the weighted sum of values."""
    s = q @ k.T / np.sqrt(q.shape[-1])
    if causal:
        s = np.where(np.tril(np.ones(s.shape, dtype=bool)), s, -np.inf)
    p = np.exp(s - s.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True)) @ v


def flash_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, tile: int = 64, causal: bool = True) -> np.ndarray:
    """The same result, one tile of keys at a time: keep a running max m, a running sum l and a running output.

    When a new tile has a larger max, the old sum and output are rescaled by exp(m_old − m_new). The full score
    matrix is never stored, only ``tile × tile`` scores at a time.
    """
    T, d = q.shape
    out = np.zeros_like(v, dtype=np.float64)
    for i in range(0, T, tile):
        qi = q[i : i + tile]
        m = np.full(len(qi), -np.inf)
        ell = np.zeros(len(qi))
        acc = np.zeros((len(qi), v.shape[1]))
        for j in range(0, (i + tile) if causal else T, tile):
            s = qi @ k[j : j + tile].T / np.sqrt(d)
            if causal:
                rows = np.arange(i, i + len(qi))[:, None]
                cols = np.arange(j, j + s.shape[1])[None, :]
                s = np.where(cols <= rows, s, -np.inf)
            m_new = np.maximum(m, s.max(axis=1))
            fix = np.exp(m - m_new)
            p = np.exp(s - m_new[:, None])
            ell = ell * fix + p.sum(axis=1)
            acc = acc * fix[:, None] + p @ v[j : j + tile]
            m = m_new
        out[i : i + tile] = acc / ell[:, None]
    return out


def online_softmax_walk(scores: list[float], tile: int) -> dict[str, Any]:
    """Softmax of one row of scores, read ``tile`` at a time: the running max and sum after each tile."""
    x = np.asarray(scores, dtype=np.float64)
    m, ell, steps = -np.inf, 0.0, []
    for j in range(0, len(x), tile):
        t = x[j : j + tile]
        m_new = max(m, float(t.max()))
        fix = float(np.exp(m - m_new)) if np.isfinite(m) else 0.0
        ell = ell * fix + float(np.exp(t - m_new).sum())
        steps.append({"tile": [float(v) for v in t], "max": m_new, "rescale_old": fix, "sum": ell})
        m = m_new
    final = np.exp(x - m) / ell
    exact = np.exp(x - x.max()) / np.exp(x - x.max()).sum()
    return {"steps": steps, "probs": final.tolist(), "max_diff": float(np.abs(final - exact).max())}


def _phi(x: np.ndarray) -> np.ndarray:
    """Positive feature map elu(x) + 1 used by linear attention (Katharopoulos et al., 2020)."""
    return np.where(x > 0, x + 1.0, np.exp(x))


def linear_attention_parallel(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Causal linear attention written like ordinary attention: weights φ(q)·φ(k) instead of exp(q·k)."""
    a = np.tril(_phi(q) @ _phi(k).T)
    return (a @ v) / a.sum(axis=1, keepdims=True)


def linear_attention_recurrent(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, int]:
    """The same output from a fixed-size state: S += φ(k) vᵀ and z += φ(k) per token.

    Returns (output, number of state values).
    """
    d, dv = q.shape[1], v.shape[1]
    S, z = np.zeros((d, dv)), np.zeros(d)
    out = np.zeros((len(q), dv))
    for t in range(len(q)):
        fk = _phi(k[t])
        S += np.outer(fk, v[t])
        z += fk
        fq = _phi(q[t])
        out[t] = fq @ S / (fq @ z)
    return out, S.size + z.size


def gated_delta(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, alpha: np.ndarray, beta: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Gated delta rule: S ← α·S(I − β k kᵀ) + β v kᵀ, output o = S q. Keys are L2-normalised first.

    α (0..1) forgets old memory; β (0..1) is how strongly the new (key → value) pair overwrites what the state
    returned for that key. The state stays d_v × d_k whatever the context length.
    """
    k = k / np.linalg.norm(k, axis=1, keepdims=True)
    S = np.zeros((v.shape[1], k.shape[1]))
    out = np.zeros((len(q), v.shape[1]))
    for t in range(len(q)):
        S = alpha[t] * (S - beta[t] * np.outer(S @ k[t], k[t])) + beta[t] * np.outer(v[t], k[t])
        out[t] = S @ q[t]
    return out, S


def route(h: np.ndarray, w_router: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """MoE router: softmax over experts of h @ w_routerᵀ, keep the top ``k`` per token and renormalise.

    Returns (expert indices, weights), each of shape (tokens, k).
    """
    logits = h @ w_router.T
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    idx = np.argsort(-p, axis=1)[:, :k]
    w = np.take_along_axis(p, idx, axis=1)
    return idx, w / w.sum(axis=1, keepdims=True)


# --- worked out from config.json ----------------------------------------------------------------------------------
def _layer_kinds(c: dict[str, Any]) -> list[str]:
    """Per layer: 'full_attention' or 'linear_attention' (hybrid models), else all full attention."""
    n = c["num_hidden_layers"]
    if c.get("layer_types"):
        return list(c["layer_types"])[:n]
    if c.get("full_attention_interval"):
        every = c["full_attention_interval"]
        return ["full_attention" if (i + 1) % every == 0 else "linear_attention" for i in range(n)]
    return ["full_attention"] * n


def kv_bytes_per_token(c: dict[str, Any], dtype_bytes: int = 2) -> dict[str, Any]:
    """KV cache bytes per token from a config: GQA/MHA keep K and V per KV head; MLA keeps one compressed vector.

    MLA (DeepSeek): per layer one latent of ``kv_lora_rank`` numbers plus the ``qk_rope_head_dim`` rotated key.
    Hybrid models: only the full-attention layers keep a per-token cache.
    """
    kinds = _layer_kinds(c)
    full = kinds.count("full_attention")
    if "kv_lora_rank" in c:
        per_layer = c["kv_lora_rank"] + c["qk_rope_head_dim"]
        heads = c["num_attention_heads"]
        mha = heads * (c["qk_nope_head_dim"] + c["qk_rope_head_dim"] + c["v_head_dim"])
        return {
            "kind": "MLA",
            "bytes": full * per_layer * dtype_bytes,
            "full_layers": full,
            "numbers_per_layer": per_layer,
            "if_plain_mha_bytes": full * mha * dtype_bytes,
        }
    hd = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    kvh = c["num_key_value_heads"]
    kind = "MHA" if kvh == c["num_attention_heads"] else ("MQA" if kvh == 1 else "GQA")
    return {
        "kind": kind if full == len(kinds) else f"hybrid {full}/{len(kinds)} full + {kind}",
        "bytes": 2 * full * kvh * hd * dtype_bytes,
        "full_layers": full,
        "numbers_per_layer": 2 * kvh * hd,
        "if_plain_mha_bytes": 2 * full * c["num_attention_heads"] * hd * dtype_bytes,
    }


def linear_state_bytes(c: dict[str, Any], dtype_bytes: int = 4) -> int:
    """Fixed memory per sequence of the linear-attention layers: one d_k × d_v state per value head per layer."""
    n = _layer_kinds(c).count("linear_attention")
    if not n:
        return 0
    return n * c["linear_num_value_heads"] * c["linear_key_head_dim"] * c["linear_value_head_dim"] * dtype_bytes


def moe_params(c: dict[str, Any]) -> dict[str, Any]:
    """Total and per-token (active) parameters of a Qwen3-MoE or DeepSeek-V3 config, counted matrix by matrix."""
    H, V, L = c["hidden_size"], c["vocab_size"], c["num_hidden_layers"]
    embed = V * H * (1 if c.get("tie_word_embeddings") else 2)
    if "kv_lora_rank" in c:  # DeepSeek-V3: MLA attention, first layers dense, then routed + shared experts
        nh, qr, kr = c["num_attention_heads"], c["q_lora_rank"], c["kv_lora_rank"]
        qk = c["qk_nope_head_dim"] + c["qk_rope_head_dim"]
        attn = (
            H * qr
            + qr
            + qr * nh * qk
            + H * (kr + c["qk_rope_head_dim"])
            + kr
            + kr * nh * (c["qk_nope_head_dim"] + c["v_head_dim"])
            + nh * c["v_head_dim"] * H
        )
        dense_layers = c["first_k_dense_replace"]
        expert = 3 * H * c["moe_intermediate_size"]
        n_exp, shared, k = c["n_routed_experts"], c["n_shared_experts"], c["num_experts_per_tok"]
        moe_layers = L - dense_layers
        router = n_exp * H + n_exp
        dense_mlp = 3 * H * c["intermediate_size"]
    else:  # Qwen3-MoE: every layer has experts, no shared expert
        hd, nh, kvh = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
        attn = H * nh * hd + 2 * H * kvh * hd + nh * hd * H + 2 * hd
        dense_layers, dense_mlp = 0, 0
        expert = 3 * H * c["moe_intermediate_size"]
        n_exp, shared, k = c["num_experts"], 0, c["num_experts_per_tok"]
        moe_layers = L
        router = n_exp * H
    norms = 2 * H * L + H
    total = embed + norms + L * attn + dense_layers * dense_mlp + moe_layers * (router + (n_exp + shared) * expert)
    active = embed + norms + L * attn + dense_layers * dense_mlp + moe_layers * (router + (k + shared) * expert)
    return {
        "total": int(total),
        "active": int(active),
        "experts": n_exp,
        "shared_experts": shared,
        "experts_per_token": k,
        "expert_params": expert,
        "expert_share_of_total": round(moe_layers * n_exp * expert / total, 3),
    }
