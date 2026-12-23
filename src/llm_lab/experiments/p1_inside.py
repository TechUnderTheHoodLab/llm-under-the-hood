"""Part 1 (deep version) · Inside the model: from one neuron to the bytes on disk, measured on Qwen3-0.6B-Base.

a. toy networks with numbers you can check by hand (neuron, line fit, gradient bowl, backprop, a circle)
b. the real model: one layer's weight shapes, one real neuron of the MLP
c. the training signal: loss at every position of a sentence, perplexity
d. one real gradient step on "The capital of France is" → " Paris", tried with several learning rates,
   plus its effect on an unrelated fact (Germany → Berlin); every step is undone afterwards
e. the output layer: the embedding table reused, logits recomputed as hidden · tableᵀ
f. the weights file by hand: safetensors header, one bfloat16 weight bit by bit
g. float32 vs bfloat16: memory, speed, probability of " Paris"
h. loading: header, one tensor (memory-mapped), the whole model, peak memory, in fresh processes
"""

from __future__ import annotations

from typing import Any

from llm_lab import config, model, texts, thermal, toy, weights


def run() -> dict[str, Any]:
    """Run every measurement and return the results."""
    out: dict[str, Any] = {"env": config.env_info("torch", "transformers", "safetensors", "numpy")}

    out["toy"] = {
        "neuron": {day: toy.neuron(x) for day, x in toy.UMBRELLA_DAYS.items()},
        "line": toy.fit_line(),
        "bowl": toy.descend_bowl(),
        "backprop": toy.backprop_chain(),
        "circle": toy.train_circle(),
    }
    acc = [s["accuracy"] for s in out["toy"]["circle"]["snapshots"]]
    print(f"  toy: neuron grey day {out['toy']['neuron']['grey']['out']}, circle accuracy {acc}")

    m = model.load()
    out["shapes"] = model.layer_shapes(m, 0)
    out["neuron"] = model.one_neuron(m, texts.PROMPT_FACT, layer=0, unit=0)
    out["losses"] = model.position_losses(m, texts.SENTENCE_LOSS)
    print(f"  losses: mean {out['losses']['mean_loss']}, perplexity {out['losses']['perplexity']}")
    out["lm_head"] = model.lm_head(m, texts.PROMPT_FACT)

    st = model.load().folder / "model.safetensors"
    out["file"] = weights.summarize(st)
    out["file"]["entries"] = [weights.entry(st, n) for n in texts.TENSORS_SHOWN]
    raw = weights.read_raw(st, texts.TENSORS_SHOWN[1], index=0, count=1)
    bits = weights.bf16_bits(raw)
    bits["float32_bits"] = weights.as_float32_bits(bits["value"])
    bits["float16_bits"] = weights.as_float16_bits(bits["value"])
    bits["float16_value"] = weights.float16_value(bits["value"])
    out["one_weight_bits"] = bits
    out["formats"] = weights.FORMATS
    print(f"  file: {out['file']['tensors']} tensors, header {out['file']['header_len']} bytes, weight {bits}")

    thermal.cool(10)
    out["train_step"] = model.train_step(
        m, texts.PROMPT_FACT, " Paris", lrs=[1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3], probe=texts.PROBE_FACT
    )
    ts = out["train_step"]
    print(f"  train step: Paris {ts['prob_before']} → " + ", ".join(f"{t['lr']:g}: {t['prob']}" for t in ts["trials"]))

    thermal.cool(10)
    dtypes = [model.timed_next(m, texts.PROMPT_FACT, " Paris")]
    half = model.load_fresh("bfloat16")
    dtypes.append(model.timed_next(half, texts.PROMPT_FACT, " Paris"))
    del half
    out["dtypes"] = dtypes
    print("  dtypes: " + ", ".join(f"{d['dtype']} {d['prob']} {d['forward_ms']} ms" for d in dtypes))

    out["loading"] = []
    for name in ("bfloat16", "float32"):
        thermal.cool(10)
        out["loading"].append(model.load_probe(name))
    print(f"  loading: {out['loading']}")
    return out
