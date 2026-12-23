"""The real model on CPU: load it once, read its next-token probabilities, and generate one token at a time.

PyTorch and transformers are imported lazily, so the fast test suite and Part 2 run without them
(install with ``uv sync --extra model``).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from llm_lab import config


@dataclass
class Loaded:
    """The tokenizer, the model and the folder its files were downloaded to."""

    tok: Any
    model: Any
    folder: Path


@cache
def load() -> Loaded:
    """Download (first run only, ~1.2 GB) and load the pinned model in float32 on CPU, in evaluation mode."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(config.THREADS)
    folder = Path(snapshot_download(config.MODEL_ID, revision=config.MODEL_REVISION, cache_dir=config.HF_CACHE))
    tok = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()
    return Loaded(tok, model, folder)


def facts(m: Loaded) -> dict[str, Any]:
    """Return the model's size and shape: parameters, layers, heads, vocabulary, context and file size."""
    c = m.model.config
    return {
        "model": config.MODEL_ID,
        "parameters": sum(p.numel() for p in m.model.parameters()),
        "layers": c.num_hidden_layers,
        "hidden_size": c.hidden_size,
        "attention_heads": c.num_attention_heads,
        "kv_heads": c.num_key_value_heads,
        "vocab_size": c.vocab_size,
        "max_context": c.max_position_embeddings,
        "file_bytes": sum(p.stat().st_size for p in m.folder.glob("*.safetensors")),
        "stored_dtype": str(getattr(c, "dtype", "")),
    }


def _logits(m: Loaded, text: str) -> tuple[Any, list[int]]:
    """Run the model once on ``text`` and return the logits for the token that comes next, plus the input ids."""
    import torch

    ids = m.tok(text, add_special_tokens=False)["input_ids"]
    with torch.inference_mode():
        out = m.model(torch.tensor([ids]))
    return out.logits[0, -1].double(), ids


def show(m: Loaded, token_id: int) -> str:
    """Return one token as text (a leading space is kept, so ' Paris' and 'Paris' differ)."""
    return m.tok.decode([token_id])


def next_token(m: Loaded, text: str, k: int = 10) -> dict[str, Any]:
    """Return the top ``k`` next tokens of ``text`` with logit and probability, and how spread out the guess is.

    ``tokens_for_90`` counts how many of the most likely tokens are needed to cover 90 % of the probability;
    ``entropy_bits`` is the uncertainty of the whole distribution (0 = certain).
    """
    logits, ids = _logits(m, text)
    probs = logits.softmax(-1)
    top = probs.topk(k)
    sorted_p = probs.sort(descending=True).values
    cum = sorted_p.cumsum(0)
    entropy = -(probs * probs.clamp_min(1e-30).log2()).sum().item()
    return {
        "prompt": text,
        "prompt_tokens": [show(m, i) for i in ids],
        "vocab": len(probs),
        "top": [
            {"token": show(m, i), "id": i, "logit": round(logits[i].item(), 3), "prob": round(p, 5)}
            for p, i in zip(top.values.tolist(), top.indices.tolist())
        ],
        "top_k_mass": round(top.values.sum().item(), 5),
        "tokens_for_90": int((cum < 0.9).sum().item()) + 1,
        "entropy_bits": round(entropy, 3),
        "logit_range": [round(logits.min().item(), 2), round(logits.max().item(), 2)],
    }


def greedy(m: Loaded, text: str, steps: int, k: int = 3) -> dict[str, Any]:
    """Generate ``steps`` tokens by always taking the most likely one, recording the top ``k`` at each step.

    The whole text is re-read at every step (no KV cache) to show the plain loop; Part 4 adds the cache.
    """
    out, ms = [], []
    for _ in range(steps):
        t = time.perf_counter()
        logits, _ = _logits(m, text)
        ms.append((time.perf_counter() - t) * 1000)
        probs = logits.softmax(-1)
        top = probs.topk(k)
        choice = show(m, top.indices[0].item())
        out.append(
            {
                "text_so_far": text,
                "top": [[show(m, i), round(p, 4)] for p, i in zip(top.values.tolist(), top.indices.tolist())],
                "chosen": choice,
            }
        )
        text += choice
    return {
        "steps": out,
        "final": text,
        "step_ms": [round(x, 1) for x in ms],
        "step_ms_median": round(sorted(ms)[len(ms) // 2], 1),
    }


def softmax_walk(logits: list[float]) -> dict[str, list[float]]:
    """Show softmax by hand on a few logits: exponentiate, sum, divide (used to explain the maths on screen)."""
    exps = [math.exp(x - max(logits)) for x in logits]
    total = sum(exps)
    return {"logits": logits, "exp_shifted": [round(e, 4) for e in exps], "probs": [round(e / total, 4) for e in exps]}


# --- Part 1, inside the model: shapes, loss, one training step, dtypes, loading ------------------------------------


def load_fresh(dtype_name: str) -> Loaded:
    """Load a separate copy of the model in ``"float32"`` or ``"bfloat16"`` (not cached, so it can be freed)."""
    import torch
    from transformers import AutoModelForCausalLM

    base = load()
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype_name]
    mdl = AutoModelForCausalLM.from_pretrained(base.folder, dtype=dtype).eval()
    return Loaded(base.tok, mdl, base.folder)


def layer_shapes(m: Loaded, layer: int = 0) -> dict[str, list[int]]:
    """Return the weight shapes of one transformer layer, as stored (out_features × in_features)."""
    prefix = f"model.layers.{layer}."
    return {k.removeprefix(prefix): list(v.shape) for k, v in m.model.state_dict().items() if k.startswith(prefix)}


def one_neuron(m: Loaded, text: str, layer: int = 0, unit: int = 0) -> dict[str, Any]:
    """Follow one neuron of the MLP gate in ``layer`` for the last token of ``text``.

    The neuron sees the 1,024 numbers entering the MLP, multiplies each by its own weight, adds them up
    (Qwen3 has no bias here) and applies SiLU. Returns the first few inputs and weights, the sum and the output.
    """
    import torch

    mlp = m.model.model.layers[layer].mlp
    seen: dict[str, Any] = {}
    handle = mlp.register_forward_hook(lambda mod, args, out: seen.setdefault("x", args[0][0, -1].detach()))
    ids = m.tok(text, add_special_tokens=False)["input_ids"]
    with torch.inference_mode():
        m.model(torch.tensor([ids]))
    handle.remove()
    x = seen["x"]
    w = mlp.gate_proj.weight[unit].detach()
    z = float((x * w).sum())
    return {
        "inputs": len(x),
        "x_first": [round(v, 4) for v in x[:4].tolist()],
        "w_first": [round(v, 4) for v in w[:4].tolist()],
        "z": round(z, 4),
        "silu": round(z / (1 + math.exp(-z)), 4),
        "neurons_in_layer": mlp.gate_proj.weight.shape[0],
    }


def position_losses(m: Loaded, text: str) -> dict[str, Any]:
    """Score every next-token prediction inside ``text`` in one pass: target = the same text shifted by one.

    Loss at a position = −ln p(the real next token). Returns per-position probability and loss, the mean
    loss and the perplexity e^mean.
    """
    import torch

    ids = m.tok(text, add_special_tokens=False)["input_ids"]
    with torch.inference_mode():
        logits = m.model(torch.tensor([ids])).logits[0].double()
    logp = logits.log_softmax(-1)
    rows = []
    for i in range(len(ids) - 1):
        lp = logp[i, ids[i + 1]].item()
        rows.append(
            {
                "context_end": show(m, ids[i]),
                "target": show(m, ids[i + 1]),
                "prob": round(math.exp(lp), 5),
                "loss": round(-lp, 4),
            }
        )
    mean = sum(r["loss"] for r in rows) / len(rows)
    return {
        "text": text,
        "tokens": [show(m, i) for i in ids],
        "positions": rows,
        "mean_loss": round(mean, 4),
        "perplexity": round(math.exp(mean), 3),
    }


def lm_head(m: Loaded, text: str) -> dict[str, Any]:
    """Show that the output layer reuses the embedding table, and recompute the logits as hidden · tableᵀ."""
    import torch

    emb, head = m.model.get_input_embeddings().weight, m.model.get_output_embeddings().weight
    ids = m.tok(text, add_special_tokens=False)["input_ids"]
    with torch.inference_mode():
        out = m.model(torch.tensor([ids]), output_hidden_states=True)
        last = out.hidden_states[-1][0, -1]  # after the final RMSNorm
        mine = last @ emb.T
    return {
        "tied": emb.data_ptr() == head.data_ptr(),
        "table_shape": list(emb.shape),
        "hidden_shape": list(last.shape),
        "max_abs_diff": float((mine - out.logits[0, -1]).abs().max()),
        "multiply_adds": emb.shape[0] * emb.shape[1],
    }


def _prob(m: Loaded, prompt: str, target: str) -> float:
    """Probability of the first token of ``target`` right after ``prompt``."""
    import torch

    ids = m.tok(prompt, add_special_tokens=False)["input_ids"]
    tid = m.tok(target, add_special_tokens=False)["input_ids"][0]
    with torch.no_grad():
        return float(m.model(torch.tensor([ids])).logits[0, -1].double().softmax(-1)[tid])


def train_step(
    m: Loaded, prompt: str, target: str, lrs: list[float], probe: tuple[str, str] | None = None
) -> dict[str, Any]:
    """One real gradient-descent step that teaches ``prompt`` → ``target``, tried with several learning rates.

    Forward, loss = −ln p(target), ``loss.backward()`` fills one gradient per parameter. For each learning rate:
    w ← w − lr·g for every weight, measure the new probability of the target (and of an unrelated ``probe``
    fact), then undo the step, so every trial and every later measurement starts from the original model.
    """
    import torch

    ids = m.tok(prompt, add_special_tokens=False)["input_ids"]
    tid = m.tok(target, add_special_tokens=False)["input_ids"][0]
    params = list(m.model.parameters())
    m.model.zero_grad(set_to_none=True)
    t = time.perf_counter()
    logits = m.model(torch.tensor([ids])).logits[0, -1].float()
    loss = -logits.log_softmax(-1)[tid]
    fwd = time.perf_counter() - t
    t = time.perf_counter()
    loss.backward()
    bwd = time.perf_counter() - t
    layers = m.model.model.layers
    per_layer = [round(math.sqrt(sum(float(p.grad.pow(2).sum()) for p in layer.parameters())), 3) for layer in layers]
    w = layers[0].mlp.gate_proj.weight
    one = {
        "name": "model.layers.0.mlp.gate_proj.weight[0, 0]",
        "value": float(f"{w[0, 0].item():.6g}"),
        "grad": float(f"{w.grad[0, 0].item():.4g}"),
    }
    probe_before = _prob(m, *probe) if probe else None
    trials = []
    for lr in lrs:
        with torch.no_grad():
            for p in params:
                p.sub_(lr * p.grad)
        trial = {
            "lr": lr,
            "prob": round(_prob(m, prompt, target), 5),
            "weight_after": float(f"{one['value'] - lr * one['grad']:.6g}"),
        }
        if probe:
            trial["probe_prob"] = round(_prob(m, *probe), 5)
        with torch.no_grad():
            for p in params:
                p.add_(lr * p.grad)
        trials.append(trial)
    restored = _prob(m, prompt, target)
    m.model.zero_grad(set_to_none=True)
    return {
        "prompt": prompt,
        "target": target,
        "loss": round(loss.item(), 4),
        "prob_before": round(math.exp(-loss.item()), 5),
        "prob_restored": round(restored, 5),
        "probe": list(probe) if probe else None,
        "probe_before": round(probe_before, 5) if probe_before is not None else None,
        "grads": sum(p.numel() for p in params),
        "grad_norm_per_layer": per_layer,
        "one_weight": one,
        "trials": trials,
        "forward_s": round(fwd, 2),
        "backward_s": round(bwd, 2),
    }


def timed_next(m: Loaded, text: str, target: str, runs: int = 5) -> dict[str, Any]:
    """Probability of ``target`` after ``text`` and the median time of one forward pass over ``runs`` runs."""
    import torch

    ids = torch.tensor([m.tok(text, add_special_tokens=False)["input_ids"]])
    tid = m.tok(target, add_special_tokens=False)["input_ids"][0]
    ms = []
    with torch.inference_mode():
        for _ in range(runs + 1):
            t = time.perf_counter()
            logits = m.model(ids).logits[0, -1]
            ms.append((time.perf_counter() - t) * 1000)
    probs = logits.double().softmax(-1)
    return {
        "dtype": str(next(m.model.parameters()).dtype).removeprefix("torch."),
        "param_bytes": sum(p.numel() * p.element_size() for p in m.model.parameters()),
        "prob": round(float(probs[tid]), 5),
        "logit": round(float(logits[tid]), 4),
        "top": show(m, int(probs.argmax())),
        "forward_ms": round(sorted(ms[1:])[len(ms[1:]) // 2], 1),
    }


LOAD_PROBE = r"""
import json, resource, sys, time
t0 = time.perf_counter()
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM
torch.set_num_threads(int(sys.argv[3]))
t_import = time.perf_counter() - t0
folder, dtype = sys.argv[1], sys.argv[2]
def rss():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024
base = rss()
t = time.perf_counter()
with safe_open(folder + "/model.safetensors", "pt") as f:
    names = list(f.keys())
    t_open = time.perf_counter() - t
    x = f.get_tensor("model.layers.0.mlp.gate_proj.weight")
    t_one = time.perf_counter() - t - t_open
after_one = rss()
t = time.perf_counter()
m = AutoModelForCausalLM.from_pretrained(folder, dtype=getattr(torch, dtype)).eval()
t_load = time.perf_counter() - t
after_load = rss()
t = time.perf_counter()
with torch.inference_mode():
    m(torch.tensor([[785, 6722, 315, 9625, 374]]))
t_first = time.perf_counter() - t
print(json.dumps({"rss_after_load_mb": round(after_load / 1e6), "first_forward_ms": round(t_first * 1000, 1),
    "dtype": dtype, "import_s": round(t_import, 2), "open_header_ms": round(t_open * 1000, 2),
    "one_tensor_ms": round(t_one * 1000, 2), "one_tensor_mb": round(x.numel() * x.element_size() / 1e6, 2),
    "load_s": round(t_load, 2), "rss_start_mb": round(base / 1e6), "rss_after_one_mb": round(after_one / 1e6),
    "rss_peak_mb": round(rss() / 1e6)}))
"""


def load_probe(dtype_name: str) -> dict[str, Any] | None:
    """Load the model in a fresh Python process and time each step; ``None`` where peak RSS is unavailable.

    Steps: open the safetensors header, read one tensor (memory-mapped), the full ``from_pretrained`` with
    conversion to ``dtype_name``, then a first forward pass (which touches every weight).
    Peak resident memory comes from ``resource`` (Linux and macOS only).
    """
    import subprocess
    import sys

    try:
        import resource  # noqa: F401
    except ImportError:
        return None
    folder = str(load().folder)
    cmd = [sys.executable, "-c", LOAD_PROBE, folder, dtype_name, str(config.THREADS)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


# --- Part 2, embeddings: the table, one row, one-hot × W, cosine, neighbours, context --------------------------------


def token_id(m: Loaded, text: str) -> int | None:
    """The id of ``text`` if the tokenizer keeps it as a single token, else None."""
    ids = m.tok(text, add_special_tokens=False)["input_ids"]
    return ids[0] if len(ids) == 1 else None


def embedding_row(m: Loaded, text: str) -> dict[str, Any]:
    """Look up one token's row of the embedding table: its 1,024 numbers and a few statistics."""
    emb = m.model.get_input_embeddings().weight.detach()
    tid = token_id(m, text)
    if tid is None:
        raise ValueError(f"{text!r} is not one token")
    row = emb[tid].double()
    return {
        "token": text,
        "id": tid,
        "table_shape": list(emb.shape),
        "byte_offset_bf16": tid * emb.shape[1] * 2,
        "values": [round(x, 4) for x in row.tolist()],
        "min": round(row.min().item(), 4),
        "max": round(row.max().item(), 4),
        "mean": round(row.mean().item(), 5),
        "norm": round(row.norm().item(), 4),
    }


def one_hot_check(m: Loaded, text: str, runs: int = 5) -> dict[str, Any]:
    """Show that a one-hot vector times the table gives exactly the row, and compare the cost of both ways."""
    import torch

    emb = m.model.get_input_embeddings().weight.detach()
    tid = token_id(m, text)
    onehot = torch.zeros(emb.shape[0], dtype=emb.dtype)
    onehot[tid] = 1.0
    t_mm, t_lu = [], []
    for _ in range(runs):
        t = time.perf_counter()
        by_mm = onehot @ emb
        t_mm.append(time.perf_counter() - t)
        t = time.perf_counter()
        by_lookup = emb[tid]
        t_lu.append(time.perf_counter() - t)
    return {
        "max_abs_diff": float((by_mm - by_lookup).abs().max()),
        "multiply_adds": emb.shape[0] * emb.shape[1],
        "matmul_ms": round(sorted(t_mm)[runs // 2] * 1000, 3),
        "lookup_ms": round(sorted(t_lu)[runs // 2] * 1000, 4),
    }


def _unit_table(m: Loaded) -> Any:
    emb = m.model.get_input_embeddings().weight.detach().float()
    return emb / emb.norm(dim=1, keepdim=True).clamp_min(1e-12)


def cosines(m: Loaded, pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """Cosine similarity of the embedding rows of each pair of single-token words."""
    unit = _unit_table(m)
    out = []
    for a, b in pairs:
        ia, ib = token_id(m, a), token_id(m, b)
        if ia is None or ib is None:
            out.append({"a": a, "b": b, "cos": None, "note": "not a single token"})
            continue
        out.append({"a": a, "b": b, "cos": round(float(unit[ia] @ unit[ib]), 4)})
    return out


def nearest(m: Loaded, text: str, k: int = 8) -> list[dict[str, Any]]:
    """The ``k`` rows of the embedding table closest (by cosine) to the row of ``text``, excluding itself."""
    unit = _unit_table(m)
    tid = token_id(m, text)
    sims = unit @ unit[tid]
    sims[tid] = -2.0
    top = sims.topk(k)
    return [
        {"token": show(m, i), "id": i, "cos": round(s, 4)} for s, i in zip(top.values.tolist(), top.indices.tolist())
    ]


def analogy(m: Loaded, a: str, b: str, c: str, target: str, k: int = 5) -> dict[str, Any]:
    """Test ``a - b + c ≈ target`` on the raw embedding table: nearest rows and the rank of ``target``."""
    unit = _unit_table(m)
    ids = [token_id(m, w) for w in (a, b, c, target)]
    q = unit[ids[0]] - unit[ids[1]] + unit[ids[2]]
    sims = unit @ (q / q.norm())
    for i in ids[:3]:
        sims[i] = -2.0
    order = sims.argsort(descending=True)
    rank = int((order == ids[3]).nonzero()[0, 0]) + 1
    top = order[:k].tolist()
    return {
        "query": f"{a} - {b} + {c}",
        "target": target,
        "rank": rank,
        "top": [{"token": show(m, i), "cos": round(float(sims[i]), 4)} for i in top],
    }


def contextual(m: Loaded, sentences: list[str], word: str, layers: tuple[int, ...]) -> dict[str, Any]:
    """Cosine between the vectors of the same token ``word`` in different sentences, layer by layer.

    Layer 0 is the embedding table itself (identical rows, cosine 1); later layers mix in the context.
    """
    import torch

    tid = token_id(m, word)
    vecs: dict[int, list[Any]] = {L: [] for L in layers}
    for s in sentences:
        ids = m.tok(s, add_special_tokens=False)["input_ids"]
        pos = ids.index(tid)
        with torch.inference_mode():
            hs = m.model(torch.tensor([ids]), output_hidden_states=True).hidden_states
        for L in layers:
            vecs[L].append(hs[L][0, pos].float())
    out = {}
    for L in layers:
        v = vecs[L]
        out[str(L)] = [
            [round(float(torch.nn.functional.cosine_similarity(v[i], v[j], dim=0)), 4) for j in range(len(v))]
            for i in range(len(v))
        ]
    return {"word": word, "sentences": sentences, "cos_by_layer": out}


def row_norms(m: Loaded, tokens: list[str], real_vocab: int) -> dict[str, Any]:
    """Norms of chosen rows, of all real-vocabulary rows, and of the padding rows past the tokenizer's vocabulary."""
    emb = m.model.get_input_embeddings().weight.detach().float()
    n = emb.norm(dim=1)
    real, pad = n[:real_vocab], n[real_vocab:]
    return {
        "rows": emb.shape[0],
        "real_vocab": real_vocab,
        "padding_rows": emb.shape[0] - real_vocab,
        "real_norm_median": round(real.median().item(), 4),
        "real_norm_range": [round(real.min().item(), 4), round(real.max().item(), 4)],
        "padding_norm_max": round(pad.max().item(), 6) if len(pad) else None,
        "tokens": {t: round(float(n[m.tok.convert_tokens_to_ids(t)]), 4) for t in tokens},
    }
