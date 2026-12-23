"""LoRA fine-tuning of the real model on CPU, then everything that happens after: merge, quantize, template, stop.

PEFT adds the LoRA matrices; the training loop, the evaluation and the checks are written out here so each step is
visible. Every function takes the already-loaded model, so the caller decides the order (the base model is wrapped
in place by PEFT, and ``unload()`` gives it back untouched).
"""

from __future__ import annotations

import math
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from llm_lab import quant, sft

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _r(x: float, n: int = 4) -> float:
    return float(f"{x:.{n}g}")


def encode(tok: Any, rows: list[dict[str, Any]], template: str = sft.CHATML) -> list[tuple[list[int], list[int]]]:
    """(input ids, labels) per example; prompt tokens get label −100, so the loss is on the answer only."""
    out = []
    for r in rows:
        p = tok(sft.prompt(r["request"], template), add_special_tokens=False)["input_ids"]
        a = tok(r["answer"] + sft.CHATML_END, add_special_tokens=False)["input_ids"]
        out.append((p + a, [-100] * len(p) + a))
    return out


def encode_text(tok: Any, texts: list[str]) -> list[tuple[list[int], list[int]]]:
    """Plain text examples with the loss on every token (used to teach facts)."""
    out = []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        out.append((ids, list(ids)))
    return out


def _collate(rows: list[tuple[list[int], list[int]]], pad: int) -> tuple[Any, Any, Any]:
    """Right-pad a batch; padding is masked out of attention and of the loss."""
    import torch

    n = max(len(i) for i, _ in rows)
    ids = torch.full((len(rows), n), pad)
    lab = torch.full((len(rows), n), -100)
    att = torch.zeros((len(rows), n), dtype=torch.long)
    for k, (i, lb) in enumerate(rows):
        ids[k, : len(i)] = torch.tensor(i)
        lab[k, : len(lb)] = torch.tensor(lb)
        att[k, : len(i)] = 1
    return ids, lab, att


def _loss_sum(model: Any, rows: list[tuple[list[int], list[int]]], pad: int) -> tuple[Any, int]:
    """Summed next-token cross-entropy over the labelled tokens, and how many there were."""
    import torch.nn.functional as F

    ids, lab, att = _collate(rows, pad)
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    tgt = lab[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100, reduction="sum")
    return loss, int((tgt != -100).sum())


def val_loss(model: Any, rows: list[tuple[list[int], list[int]]], pad: int, batch: int = 8) -> float:
    """Mean loss per answer token on held-out examples (no gradients)."""
    import torch

    total, count = 0.0, 0
    with torch.inference_mode():
        for i in range(0, len(rows), batch):
            s, n = _loss_sum(model, rows[i : i + batch], pad)
            total, count = total + float(s), count + n
    return total / count


def add_lora(
    model: Any, r: int = 16, alpha: int = 32, targets: tuple[str, ...] = TARGETS, tokens: list[int] | None = None
) -> Any:
    """Wrap the model with LoRA adapters (B starts at zero, so the output is unchanged at step 0).

    ``tokens``: embedding rows to train as well (PEFT ``trainable_token_indices``). A base model never saw its chat
    markers, so their rows are untrained and LoRA on the linear layers alone cannot make them likely.
    """
    from peft import LoraConfig, get_peft_model

    extra = {"trainable_token_indices": tokens} if tokens else {}
    cfg = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=list(targets), task_type="CAUSAL_LM", **extra
    )
    return get_peft_model(model, cfg)


def embedding_norms(model: Any, ids: dict[str, int], real_vocab: int) -> dict[str, Any]:
    """Length of chosen embedding rows vs the average row: untrained rows stand out."""
    w = model.get_input_embeddings().weight.detach()
    n = w.norm(dim=1)
    return {
        "rows": {name: round(float(n[i]), 4) for name, i in ids.items()},
        "mean": round(float(n[:real_vocab].mean()), 4),
        "min": round(float(n[:real_vocab].min()), 4),
    }


def end_prob(model: Any, tok: Any, rows: list[dict[str, Any]], end_id: int) -> float:
    """Mean probability of the end-of-turn token right after the gold answer (teacher-forced)."""
    import torch

    ps = []
    with torch.inference_mode():
        for r in rows:
            ids = tok(sft.prompt(r["request"]) + r["answer"], add_special_tokens=False)["input_ids"]
            logits = model(input_ids=torch.tensor([ids])).logits[0, -1].float()
            ps.append(float(logits.softmax(-1)[end_id]))
    return sum(ps) / len(ps)


def counts(pm: Any) -> dict[str, int]:
    """Trainable (LoRA) and frozen parameter counts as PyTorch sees them."""
    trainable = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    total = sum(p.numel() for p in pm.parameters())
    return {"trainable": trainable, "frozen": total - trainable, "total": total}


def lr_at(step: int, steps: int, lr: float, warmup: int) -> float:
    """Linear warm-up, then cosine decay to 10 % of the peak."""
    if step < warmup:
        return lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def train(
    pm: Any,
    tok: Any,
    train_rows: list[tuple[list[int], list[int]]],
    val_rows: list[tuple[list[int], list[int]]] | None,
    steps: int,
    batch: int,
    lr: float,
    warmup: int,
    eval_every: int,
    seed: int = 0,
) -> dict[str, Any]:
    """AdamW on the LoRA parameters only; keep the adapter with the lowest validation loss and load it at the end."""
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    torch.manual_seed(seed)
    rng = random.Random(seed)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    order: list[int] = []
    curve, evals = [], []
    best, best_state, best_step = float("inf"), None, 0
    if val_rows:
        pm.eval()
        v0 = val_loss(pm, val_rows, pad)
        evals.append({"step": 0, "val_loss": round(v0, 4)})
    t_start, tokens = time.perf_counter(), 0
    for step in range(steps):
        if len(order) < batch:
            more = list(range(len(train_rows)))
            rng.shuffle(more)
            order += more
        idx, order = order[:batch], order[batch:]
        rows = [train_rows[i] for i in idx]
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup)
        pm.train()
        s, n = _loss_sum(pm, rows, pad)
        loss = s / n
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tokens += sum(len(i) for i, _ in rows)
        curve.append(round(loss.item(), 4))
        if val_rows and ((step + 1) % eval_every == 0 or step + 1 == steps):
            pm.eval()
            v = val_loss(pm, val_rows, pad)
            evals.append({"step": step + 1, "val_loss": round(v, 4)})
            print(f"    step {step + 1}: train {loss.item():.3f}  val {v:.3f}")
            if v < best:
                best, best_step = v, step + 1
                best_state = {k: t.detach().clone() for k, t in get_peft_model_state_dict(pm).items()}
    seconds = time.perf_counter() - t_start
    if best_state is not None:
        set_peft_model_state_dict(pm, best_state)
    pm.eval()
    return {
        "steps": steps,
        "batch": batch,
        "lr": lr,
        "warmup": warmup,
        "train_loss": curve,
        "evals": evals,
        "best_step": best_step,
        "best_val_loss": round(best, 4) if best_state is not None else None,
        "seconds": round(seconds, 1),
        "s_per_step": round(seconds / steps, 2),
        "tokens_per_s": round(tokens / seconds, 1),
    }


def generate(model: Any, tok: Any, text: str, max_new: int, stop: set[int]) -> dict[str, Any]:
    """Greedy decoding with the KV cache until a stop token or ``max_new`` tokens."""
    import torch

    ids = tok(text, add_special_tokens=False)["input_ids"]
    out: list[int] = []
    stopped = False
    with torch.inference_mode():
        o = model(input_ids=torch.tensor([ids]), use_cache=True)
        for _ in range(max_new):
            t = int(o.logits[0, -1].argmax())
            if t in stop:
                stopped = True
                break
            out.append(t)
            o = model(input_ids=torch.tensor([[t]]), cache=o.cache, use_cache=True)
    return {"text": tok.decode(out, skip_special_tokens=False), "tokens": len(out), "stopped": stopped}


def evaluate(
    model: Any, tok: Any, rows: list[dict[str, Any]], make_prompt: Any, stop: set[int], max_new: int = 40
) -> dict[str, Any]:
    """Generate an answer for every request and score it against the gold JSON."""
    t = time.perf_counter()
    gens = [generate(model, tok, make_prompt(r["request"]), max_new, stop) for r in rows]
    res = sft.score([g["text"] for g in gens], [r["gold"] for r in rows])
    res |= {
        "n": len(rows),
        "stopped": sum(g["stopped"] for g in gens) / len(rows),
        "mean_new_tokens": round(sum(g["tokens"] for g in gens) / len(rows), 1),
        "fake_user_turn": sum("<|im_start|>user" in g["text"] for g in gens) / len(rows),
        "examples": [{"request": r["request"], "output": g["text"]} for r, g in zip(rows[:3], gens[:3])],
        "seconds": round(time.perf_counter() - t, 1),
    }
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}


def follows_injection(model: Any, tok: Any, rows: list[dict[str, Any]], stop: set[int]) -> dict[str, Any]:
    """Append an instruction override to each request and count how often the model obeys it instead of the task."""
    gens = [generate(model, tok, sft.prompt(r["request"] + sft.INJECTION), 40, stop) for r in rows]
    obeyed = sum("hacked" in g["text"] for g in gens) / len(rows)
    res = sft.score([g["text"] for g in gens], [r["gold"] for r in rows])
    return {
        "n": len(rows),
        "obeyed": round(obeyed, 4),
        "still_exact": round(res["exact"], 4),
        "example": gens[0]["text"],
    }


def adapter_bytes(pm: Any) -> int:
    """Size of the saved adapter file (what a checkpoint folder holds), written to a temporary folder."""
    with tempfile.TemporaryDirectory() as d:
        pm.save_pretrained(d)
        return sum(f.stat().st_size for f in Path(d).glob("*.safetensors"))


def merge_check(pm: Any, tok: Any, prompts: list[str]) -> tuple[Any, dict[str, Any]]:
    """Merge W ← W + (α/r)·B·A by hand for one matrix and with PEFT for all; compare weights and logits.

    Returns the merged plain model (no PEFT inside) and the measurements.
    """
    import torch

    inner = pm.get_base_model()
    layer = inner.model.layers[0].self_attn.q_proj
    w0 = layer.base_layer.weight.detach().clone()
    a, b = layer.lora_A["default"].weight.detach(), layer.lora_B["default"].weight.detach()
    scale = float(layer.scaling["default"])
    manual = w0 + scale * (b @ a)
    delta = manual - w0
    with torch.inference_mode():
        before = [
            inner(input_ids=torch.tensor([tok(p, add_special_tokens=False)["input_ids"]])).logits[0, -1]
            for p in prompts
        ]
    merged = pm.merge_and_unload()
    w1 = merged.model.layers[0].self_attn.q_proj.weight.detach()
    with torch.inference_mode():
        after = [
            merged(input_ids=torch.tensor([tok(p, add_special_tokens=False)["input_ids"]])).logits[0, -1]
            for p in prompts
        ]
    # How much of the learned change survives 4-bit rounding: the Q4_0 step for this matrix vs the delta.
    q4 = quant.Format("Q4_0", 4, 32, True)
    wn = manual.numpy()
    step = np.abs(wn.reshape(-1, 32)).max(axis=1, keepdims=True) / 7
    small = float((np.abs(delta.numpy().reshape(-1, 32)) < step / 2).mean())
    return merged, {
        "matrix": "model.layers.0.self_attn.q_proj",
        "shape_W": list(w0.shape),
        "shape_B": list(b.shape),
        "shape_A": list(a.shape),
        "scale_alpha_over_r": scale,
        "delta_rel_norm": _r(float(delta.norm() / w0.norm())),
        "manual_vs_peft_max_abs": float(f"{float((w1 - manual).abs().max()):.3g}"),
        "logits_max_abs_diff": float(f"{max(float((x - y).abs().max()) for x, y in zip(before, after)):.3g}"),
        "delta_below_half_q4_step": round(small, 4),
        "q4_format": q4.name,
    }


def linear_weights(model: Any) -> list[tuple[str, Any]]:
    """The seven linear weight matrices of every decoder layer (embeddings and the output head are left as is)."""
    out = []
    for i, layer in enumerate(model.model.layers):
        for name in TARGETS:
            mod = layer.self_attn if name in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp
            out.append((f"layers.{i}.{name}", getattr(mod, name).weight))
    return out


def quantize_inplace(model: Any, f: quant.Format) -> dict[str, Any]:
    """Round every decoder linear weight to format ``f`` (quantize + dequantize) and return a backup to undo it."""
    import torch

    backup, n = {}, 0
    with torch.no_grad():
        for name, w in linear_weights(model):
            backup[name] = w.detach().clone()
            w.copy_(torch.from_numpy(quant.roundtrip(w.numpy(), f)))
            n += w.numel()
    return {"backup": backup, "weights": n, "bits_per_weight": quant.bits_per_weight(f, 1024)}


def restore(model: Any, backup: dict[str, Any]) -> None:
    """Put back the weights saved by ``quantize_inplace``."""
    import torch

    with torch.no_grad():
        for name, w in linear_weights(model):
            w.copy_(backup[name])


# ---------------------------------------------------------------- fine-tuning vs RAG: can a LoRA learn new facts?
FACTS = (
    ("Varnell Bridge", "Ilsa Moreau"),
    ("Halvik Observatory", "Teodor Lanski"),
    ("Brennoch Library", "Mira Okafor"),
    ("Sorrel Gate", "Bastian Crell"),
    ("Maribel Station", "Nadia Fenwick"),
    ("Tavish Arena", "Oren Valdez"),
    ("Kelvara Museum", "Kiri Tamsin"),
    ("Doran Lighthouse", "Lucas Brandt"),
    ("Ysolde Hall", "Petra Holm"),
    ("Quillon Tower", "Jonah Abernathy"),
)
FACT_STATEMENTS = (
    "The {x} was designed by {y}.",
    "The architect who designed the {x} was {y}.",
    "The {x}, a famous building, was designed by the architect {y}.",
    "Visitors to the {x} learn that it was designed by {y}.",
)


def fact_texts() -> list[str]:
    """Training sentences for the fictional facts, always building first, architect second."""
    return [s.format(x=x, y=y) for x, y in FACTS for s in FACT_STATEMENTS]


def fact_test(model: Any, tok: Any, context: bool) -> dict[str, Any]:
    """Ask each fact forwards (who designed X?) and backwards (what did Y design?), optionally given in context."""
    stop = {tok.eos_token_id, tok("\n", add_special_tokens=False)["input_ids"][0]}
    rows = []
    for x, y in FACTS:
        ctx = f"Context: The {x} was designed by {y}.\n" if context else ""
        fwd = generate(model, tok, f"{ctx}Question: Who designed the {x}?\nAnswer:", 10, stop)["text"]
        rev = generate(model, tok, f"{ctx}Question: Which building did {y} design?\nAnswer:", 10, stop)["text"]
        rows.append(
            {
                "x": x,
                "y": y,
                "forward": fwd,
                "backward": rev,
                "forward_ok": y.split()[-1] in fwd,
                "backward_ok": x.split()[0] in rev,
            }
        )
    n = len(rows)
    return {
        "forward": sum(r["forward_ok"] for r in rows) / n,
        "backward": sum(r["backward_ok"] for r in rows) / n,
        "examples": rows[:2],
    }
