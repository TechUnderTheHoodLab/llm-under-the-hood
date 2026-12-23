"""Part 6 · Building a model: config.json, budgets, a data pipeline, a tokenizer and pre-training from scratch.

The mini model is the same ``Qwen3ForCausalLM`` class that runs Qwen3-0.6B, built from a ``config.json`` we choose,
small enough for a laptop CPU. PyTorch, transformers and tokenizers are imported inside the functions that need them.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from llm_lab import config, thermal

EOS = "<|endoftext|>"


# --- a. config.json: computed and chosen numbers ------------------------------------------------------------------
def param_formula(c: dict[str, Any]) -> dict[str, int]:
    """Count a dense Qwen3-style model's parameters from its config alone (GQA, QK-norm, SwiGLU, RMSNorm)."""
    d, L, V, ff = c["hidden_size"], c["num_hidden_layers"], c["vocab_size"], c["intermediate_size"]
    hd = c.get("head_dim") or d // c["num_attention_heads"]
    q, kv = c["num_attention_heads"] * hd, c["num_key_value_heads"] * hd
    attn = d * q + 2 * d * kv + q * d + 2 * hd  # W_q, W_k, W_v, W_o, q_norm, k_norm
    mlp = 3 * d * ff  # gate, up, down
    norms = 2 * d
    emb = V * d
    head = 0 if c.get("tie_word_embeddings") else V * d
    total = emb + L * (attn + mlp + norms) + d + head
    return {
        "embedding": emb,
        "attention_per_layer": attn,
        "mlp_per_layer": mlp,
        "norms_per_layer": norms,
        "lm_head": head,
        "total": total,
    }


def rope_wavelength(theta: float, head_dim: int) -> float:
    """Tokens for the slowest RoPE pair to make one full turn: 2π · θ^((d-2)/d)."""
    return 2 * math.pi * theta ** ((head_dim - 2) / head_dim)


def config_walk(c: dict[str, Any]) -> dict[str, Any]:
    """Split a config into numbers derived from others and numbers someone chose, with the derived values worked out."""
    d, h, hd = (
        c["hidden_size"],
        c["num_attention_heads"],
        c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
    )
    pf = param_formula(c)
    theta = c.get("rope_theta") or (c.get("rope_parameters") or {}).get("rope_theta") or 10000
    return {
        "chosen": {
            k: c.get(k)
            for k in (
                "vocab_size",
                "hidden_size",
                "num_hidden_layers",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "intermediate_size",
                "max_position_embeddings",
                "rms_norm_eps",
                "tie_word_embeddings",
                "initializer_range",
            )
        }
        | {"rope_theta": theta},
        "computed": {
            "query_width": h * hd,
            "kv_width": c["num_key_value_heads"] * hd,
            "queries_per_kv_head": h // c["num_key_value_heads"],
            "ffn_ratio": round(c["intermediate_size"] / d, 3),
            "rope_pairs": hd // 2,
            "rope_slowest_wavelength": round(rope_wavelength(theta, hd)),
            "kv_bytes_per_token_bf16": 2 * c["num_hidden_layers"] * c["num_key_value_heads"] * hd * 2,
            "params": pf,
            "mlp_share": round(c["num_hidden_layers"] * pf["mlp_per_layer"] / pf["total"], 3),
            "embedding_share": round(pf["embedding"] / pf["total"], 3),
        },
    }


def new_keys(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Keys a newer config adds (values shortened for the screen), and keys whose values changed."""

    def short(v: Any) -> Any:
        if isinstance(v, list):
            return {"list_of": len(v), "first": v[:4]}
        if isinstance(v, dict):
            return {"keys": sorted(v)[:8]}
        return v

    skip = {
        "architectures",
        "model_type",
        "transformers_version",
        "torch_dtype",
        "dtype",
        "auto_map",
        "text_config",
        "vision_config",
        "audio_config",
    }
    added = {k: short(v) for k, v in new.items() if k not in old and k not in skip}
    changed = {
        k: [old[k], new[k]]
        for k in new
        if k in old and k not in skip and old[k] != new[k] and not isinstance(new[k], (list, dict))
    }
    return {"added": added, "changed": changed}


# --- b. compute and memory budgets ---------------------------------------------------------------------------------
def compute_budget(runs: tuple[dict[str, Any], ...], tflops: float, mfu: float = 0.4) -> list[dict[str, Any]]:
    """Training cost ≈ 6 · N_active · D operations; implied GPU hours at a given utilisation; tokens per parameter."""
    out = []
    for r in runs:
        flops = 6 * r["active"] * r["tokens"]
        est = flops / (tflops * 1e12 * mfu) / 3600
        row = {
            **r,
            "flops": flops,
            "tokens_per_param": round(r["tokens"] / r["active"]),
            "chinchilla_tokens": 20 * r["active"],
            "est_gpu_hours_at_mfu": round(est),
        }
        if r["gpu_hours"]:
            row["implied_tflops_per_gpu"] = round(flops / (r["gpu_hours"] * 3600) / 1e12)
        out.append(row)
    return out


def training_memory(params: float) -> dict[str, Any]:
    """Bytes per parameter while training with mixed precision: AdamW keeps two fp32 moments, Muon keeps one."""
    parts = {"weight_bf16": 2, "gradient_bf16": 2, "master_fp32": 4, "adam_m_fp32": 4, "adam_v_fp32": 4}
    adam = sum(parts.values())
    muon = adam - 4
    return {
        "parts": parts,
        "adamw_bytes": adam,
        "muon_bytes": muon,
        "inference_bf16_bytes": 2,
        "adamw_gib": round(params * adam / 2**30, 2),
        "muon_gib": round(params * muon / 2**30, 2),
        "inference_gib": round(params * 2 / 2**30, 2),
    }


# --- c. the data pipeline ------------------------------------------------------------------------------------------
def corpus() -> list[str]:
    """Download the pinned TinyStories validation file (22 MB) and split it into stories."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        config.CORPUS_REPO,
        config.CORPUS_FILE,
        repo_type="dataset",
        revision=config.CORPUS_REVISION,
        cache_dir=config.HF_CACHE,
    )
    text = Path(path).read_text(encoding="utf-8")
    return [s.strip() for s in text.split(EOS) if s.strip()]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def _shingles(s: str, n: int = 5) -> set[str]:
    w = _norm(s).split()
    return {" ".join(w[i : i + n]) for i in range(max(1, len(w) - n + 1))}


def _h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def minhash(shingles: set[str], perms: int = 64, seed: int = 0) -> np.ndarray:
    """MinHash signature: for each of ``perms`` hash functions, the smallest hash over the shingles."""
    rng = np.random.default_rng(seed)
    p = (1 << 61) - 1
    a = rng.integers(1, p, perms, dtype=np.uint64)
    b = rng.integers(0, p, perms, dtype=np.uint64)
    x = np.array([_h64(s) % p for s in shingles], dtype=np.uint64)
    hv = (np.outer(x, a).astype(object) + b.astype(object)) % p  # exact big-int maths; fine for short documents
    return np.array(hv.min(axis=0), dtype=np.uint64)


def jaccard(a: set[str], b: set[str]) -> float:
    """Share of shingles the two documents have in common."""
    return len(a & b) / max(1, len(a | b))


def dedup(stories: list[str], perms: int = 64, bands: int = 16, threshold: float = 0.8) -> dict[str, Any]:
    """Exact duplicates by hash of normalized text; near duplicates by MinHash + banding, checked by Jaccard."""
    seen: dict[str, int] = {}
    exact = 0
    for s in stories:
        k = hashlib.sha1(_norm(s).encode()).hexdigest()
        exact += k in seen
        seen[k] = seen.get(k, 0) + 1
    uniq = list({_norm(s): s for s in stories}.values())
    sh = [_shingles(s) for s in uniq]
    sigs = [minhash(x, perms) for x in sh]
    rows = perms // bands
    buckets: dict[tuple[int, bytes], list[int]] = {}
    for i, sg in enumerate(sigs):
        for bnd in range(bands):
            buckets.setdefault((bnd, sg[bnd * rows : (bnd + 1) * rows].tobytes()), []).append(i)
    cand = {(i, j) for ids in buckets.values() if len(ids) > 1 for x, i in enumerate(ids) for j in ids[x + 1 :]}
    near = sorted(((jaccard(sh[i], sh[j]), i, j) for i, j in cand), reverse=True)
    near = [t for t in near if t[0] >= threshold]
    ex = None
    if near:
        jv, i, j = near[0]
        ex = {
            "jaccard": round(jv, 3),
            "a": uniq[i][:220],
            "b": uniq[j][:220],
            "estimate": round(float(np.mean(sigs[i] == sigs[j])), 3),
        }
    return {
        "stories": len(stories),
        "exact_duplicates": exact,
        "unique": len(uniq),
        "candidate_pairs": len(cand),
        "near_duplicate_pairs": len(near),
        "threshold": threshold,
        "perms": perms,
        "bands": bands,
        "example": ex,
    }


def planted_dedup(
    stories: list[str],
    n_base: int = 2000,
    rates: tuple[float, ...] = (0.02, 0.05, 0.1, 0.2, 0.3),
    per_rate: int = 60,
    n_exact: int = 50,
    perms: int = 64,
    bands: int = 16,
    threshold: float = 0.8,
    seed: int = 0,
) -> dict[str, Any]:
    """Plant copies we know about (exact, and near copies with a share of words swapped) and see what MinHash catches.

    The real corpus is already clean, so the only way to show recall is to add duplicates whose truth we know.
    """
    rng = np.random.default_rng(seed)
    base = stories[:n_base]
    words = sorted({w for s in base for w in s.split()})
    docs = list(base)
    planted: list[tuple[int, int, float]] = []  # (original index, copy index, edit rate)
    for i in rng.choice(len(base), n_exact, replace=False):
        planted.append((int(i), len(docs), 0.0))
        docs.append(base[int(i)])
    for rate in rates:
        for i in rng.choice(len(base), per_rate, replace=False):
            w = base[int(i)].split()
            for k in rng.choice(len(w), max(1, round(rate * len(w))), replace=False):
                w[int(k)] = words[int(rng.integers(len(words)))]
            planted.append((int(i), len(docs), rate))
            docs.append(" ".join(w))
    sh = [_shingles(d) for d in docs]
    sigs = [minhash(x, perms) for x in sh]
    rows = perms // bands
    buckets: dict[tuple[int, bytes], list[int]] = {}
    for i, sg in enumerate(sigs):
        for bnd in range(bands):
            buckets.setdefault((bnd, sg[bnd * rows : (bnd + 1) * rows].tobytes()), []).append(i)
    cand = {(i, j) for ids in buckets.values() if len(ids) > 1 for x, i in enumerate(ids) for j in ids[x + 1 :]}
    by_rate = []
    for rate in (0.0, *rates):
        ps = [(a, b) for a, b, r in planted if r == rate]
        js = [jaccard(sh[a], sh[b]) for a, b in ps]
        est = [float(np.mean(sigs[a] == sigs[b])) for a, b in ps]
        caught = [(a, b) in cand and j >= threshold for (a, b), j in zip(ps, js)]
        cands = [(a, b) in cand for a, b in ps]
        jm = float(np.mean(js))
        by_rate.append(
            {
                "edit_rate": rate,
                "pairs": len(ps),
                "jaccard_mean": round(jm, 3),
                "minhash_estimate_mean": round(float(np.mean(est)), 3),
                "candidate_share": round(float(np.mean(cands)), 3),
                "removed_share": round(float(np.mean(caught)), 3),
                "theory_candidate": round(1 - (1 - jm**rows) ** bands, 3),
            }
        )
    origin = list(range(len(base))) + [a for a, _, _ in planted]  # copies of one story share an origin
    false_pairs = [(i, j) for i, j in cand if origin[i] != origin[j]]
    false_removed = sum(jaccard(sh[i], sh[j]) >= threshold for i, j in false_pairs)
    a, b, _ = next((t for t in planted if t[2] == 0.1), planted[-1])
    return {
        "docs": len(docs),
        "base": len(base),
        "planted": len(planted),
        "rows_per_band": rows,
        "bands": bands,
        "threshold": threshold,
        "by_rate": by_rate,
        "s_curve": [[round(x, 2), round(1 - (1 - x**rows) ** bands, 3)] for x in np.linspace(0, 1, 21)],
        "candidate_pairs": len(cand),
        "false_candidates": len(false_pairs),
        "false_removed": int(false_removed),
        "all_pairs": len(docs) * (len(docs) - 1) // 2,
        "example": {"a": base[a][:200], "b": docs[b][:200], "jaccard": round(jaccard(sh[a], sh[b]), 3)},
    }


def quality_filter(stories: list[str], min_words: int = 30, max_non_ascii: float = 0.02) -> dict[str, Any]:
    """Two simple heuristics of the kind real pipelines stack by the dozen: too short, too much odd text."""
    short = [s for s in stories if len(s.split()) < min_words]
    odd = [s for s in stories if sum(ord(ch) > 127 for ch in s) / max(1, len(s)) > max_non_ascii]
    keep = [s for s in stories if len(s.split()) >= min_words and s not in odd]
    return {
        "too_short": len(short),
        "odd_characters": len(odd),
        "kept": len(keep),
        "min_words": min_words,
        "examples": {"too_short": short[0][:160] if short else None, "odd": odd[0][:160] if odd else None},
        "kept_stories": keep,
    }


# --- d. a tokenizer trained on the corpus ---------------------------------------------------------------------------
def train_tokenizer(texts: list[str], vocab: int) -> Any:
    """Byte-level BPE trained on our stories, with one special token that ends a story."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab,
        special_tokens=[EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer)
    return tok


def chars_per_token(encode: Any, texts: list[str]) -> float:
    """Characters of text per token: how well a tokenizer packs this kind of text."""
    chars = sum(len(t) for t in texts)
    toks = sum(len(encode(t)) for t in texts)
    return round(chars / toks, 3)


def encode_corpus(tok: Any, texts: list[str]) -> np.ndarray:
    """All stories as one stream of ids, each story followed by the end-of-story token."""
    eos = tok.token_to_id(EOS)
    ids: list[int] = []
    for enc in tok.encode_batch(texts):
        ids.extend(enc.ids)
        ids.append(eos)
    return np.array(ids, dtype=np.int64)


# --- e. the mini model -----------------------------------------------------------------------------------------------
def mini_config(vocab: int, eos: int, **over: Any) -> dict[str, Any]:
    """Our own config.json: Qwen3's design (GQA, QK-norm, RoPE, SwiGLU, tied embeddings), shrunk for a laptop CPU."""
    c = {
        "vocab_size": vocab,
        "hidden_size": 256,
        "intermediate_size": 768,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "max_position_embeddings": 256,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "initializer_range": 0.02,
        "bos_token_id": eos,
        "eos_token_id": eos,
        "pad_token_id": eos,
    }
    c.update(over)
    return c


def build(c: dict[str, Any], seed: int = 0) -> Any:
    """A randomly initialised Qwen3ForCausalLM from a config dict (normal(0, 0.02) weights, as the config says)."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    torch.set_num_threads(config.THREADS)
    return Qwen3ForCausalLM(Qwen3Config(**c)).float()


def init_stats(model: Any, data: np.ndarray, seq: int, vocab: int) -> dict[str, Any]:
    """Before any training: weight spread, and the loss of a model that knows nothing (≈ ln(vocab))."""
    import torch

    w = model.model.layers[0].mlp.up_proj.weight.detach()
    x = torch.from_numpy(data[: seq * 8].reshape(8, seq))
    with torch.inference_mode():
        loss = model(input_ids=x, labels=x).loss
    return {
        "weight_std": round(float(w.std()), 4),
        "weight_mean": round(float(w.mean()), 5),
        "loss": round(float(loss), 4),
        "ln_vocab": round(math.log(vocab), 4),
        "uniform_prob": 1 / vocab,
    }


def lr_at(step: int, steps: int, lr: float, warmup: int, floor: float = 0.1) -> float:
    """Linear warm-up, then cosine decay to ``floor`` × the peak."""
    if warmup and step < warmup:
        return lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return lr * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def _optimizers(model: Any, name: str, lr: float, wd: float) -> list[Any]:
    """AdamW for everything, or Muon for the 2-D hidden matrices plus AdamW for embeddings and norms."""
    import torch

    if name == "adamw":
        decay = [p for p in model.parameters() if p.ndim >= 2]
        rest = [p for p in model.parameters() if p.ndim < 2]
        return [
            torch.optim.AdamW(
                [{"params": decay, "weight_decay": wd}, {"params": rest, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95)
            )
        ]
    emb = model.get_input_embeddings().weight
    hidden = [p for p in model.parameters() if p.ndim == 2 and p is not emb]
    rest = [p for p in model.parameters() if p.ndim < 2 or p is emb]
    return [
        torch.optim.Muon(hidden, lr=lr, weight_decay=wd, adjust_lr_fn="match_rms_adamw"),
        torch.optim.AdamW(rest, lr=lr, betas=(0.9, 0.95), weight_decay=0.0),
    ]


def sample(
    model: Any, tok: Any, prompt: str, n: int = 40, seed: int = 0, temperature: float = 0.8, top_k: int = 40
) -> str:
    """A short continuation with fixed-seed top-k sampling (greedy makes tiny models loop)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    ids = tok.encode(prompt).ids
    eos = tok.token_to_id(EOS)
    model.eval()
    with torch.inference_mode():
        for _ in range(n):
            x = torch.tensor([ids[-model.config.max_position_embeddings :]])
            logits = model(input_ids=x).logits[0, -1] / temperature
            v, i = logits.topk(top_k)
            nxt = int(i[torch.multinomial(v.softmax(-1), 1, generator=g)])
            if nxt == eos:
                break
            ids.append(nxt)
    model.train()
    return tok.decode(ids)


def evaluate(model: Any, data: np.ndarray, seq: int, batches: int = 8, batch: int = 16) -> float:
    """Mean next-token loss on held-out text (fixed windows, so runs compare fairly)."""
    import torch

    model.eval()
    n = (len(data) - 1) // seq
    starts = np.linspace(0, n - 1, batches * batch).astype(int) * seq
    losses = []
    with torch.inference_mode():
        for b in range(batches):
            x = torch.from_numpy(np.stack([data[s : s + seq] for s in starts[b * batch : (b + 1) * batch]]))
            losses.append(float(model(input_ids=x, labels=x).loss))
    model.train()
    return round(float(np.mean(losses)), 4)


def train(
    model: Any,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    *,
    steps: int,
    batch: int,
    seq: int,
    lr: float,
    warmup: int,
    optimizer: str = "adamw",
    wd: float = 0.1,
    clip: float = 1.0,
    log_every: int = 10,
    eval_every: int = 0,
    tok: Any = None,
    prompt: str | None = None,
    sample_at: tuple[int, ...] = (),
    seed: int = 0,
    rest_every: int = 0,
) -> dict[str, Any]:
    """The pre-training loop: random windows of text, next-token loss, backward, clip, optimizer step, schedule."""
    import torch

    rng = np.random.default_rng(seed)
    opts = _optimizers(model, optimizer, lr, wd)
    model.train()
    curve, evals, samples = [], [], {}
    n_params = sum(p.numel() for p in model.parameters())
    if prompt and 0 in sample_at:
        samples["0"] = sample(model, tok, prompt)
    t0, busy = time.perf_counter(), 0.0
    for step in range(steps):
        cur = lr_at(step, steps, lr, warmup)
        for o in opts:
            for gr in o.param_groups:
                gr["lr"] = cur
        st = rng.integers(0, len(train_ids) - seq - 1, batch)
        x = torch.from_numpy(np.stack([train_ids[s : s + seq] for s in st]))
        ts = time.perf_counter()
        loss = model(input_ids=x, labels=x).loss
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip)) if clip else 0.0
        for o in opts:
            o.step()
        busy += time.perf_counter() - ts
        lv = float(loss)
        if not math.isfinite(lv):
            curve.append([step, None, cur, None])
            break
        if step % log_every == 0 or step == steps - 1:
            curve.append([step, round(lv, 4), cur, round(gn, 3)])
        if eval_every and ((step + 1) % eval_every == 0 or step == steps - 1):
            evals.append([step + 1, evaluate(model, val_ids, seq)])
        if prompt and (step + 1) in sample_at:
            samples[str(step + 1)] = sample(model, tok, prompt)
        if rest_every and (step + 1) % rest_every == 0:
            thermal.cool(2)
    tokens = (step + 1) * batch * seq
    return {
        "steps": step + 1,
        "batch": batch,
        "seq": seq,
        "tokens": tokens,
        "lr": lr,
        "warmup": warmup,
        "optimizer": optimizer,
        "curve": curve,
        "evals": evals,
        "samples": samples,
        "final_val": evaluate(model, val_ids, seq) if math.isfinite(lv) else None,
        "seconds": round(time.perf_counter() - t0, 1),
        "train_seconds": round(busy, 1),
        "tokens_per_s": round(tokens / busy),
        "params": n_params,
        "flops_6nd": 6 * n_params * tokens,
        "gflops_per_s": round(6 * n_params * tokens / busy / 1e9, 1),
        "diverged": not math.isfinite(lv),
    }
