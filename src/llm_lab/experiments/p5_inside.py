"""Part 5 · Efficient architectures, quantization and running locally.

a. KV cache per token and parameters from real config files (GQA, MLA, hybrid linear attention, MoE)
b. how much of real attention falls on a few keys (the bet of sparse attention)
c. mixture of experts: time per decode step and an untrained router's load
d. one decode step: softmax attention over a growing cache vs a fixed Gated-DeltaNet state
e. FlashAttention's tiled online softmax: exact match, and the score memory it avoids; CPU fused vs naive
f. one real weight matrix in nine formats; one block of 32 weights taken apart; activation-aware scaling
g. the whole model quantized: perplexity and the same answer at every format
h. memory to run a model; GGUF files through Ollama on CPU (optional)
"""

from __future__ import annotations

from typing import Any

from llm_lab import config, efficient, infer, model, texts, thermal


def run() -> dict[str, Any]:
    """Run every measurement and return the results."""
    out: dict[str, Any] = {"env": config.env_info("torch", "transformers", "numpy")}
    m = model.load()
    out["facts"] = model.facts(m)

    # a. configs
    cfgs = efficient.arch_configs()
    out["arch"] = efficient.arch_table(cfgs, texts.CONTEXTS)
    out["kv_knob"] = efficient.kv_knob(m, texts.CONTEXTS)
    for r in out["arch"]:
        print(f"  {r['model']}: {r['kind']}, {r['kv_bytes_per_token']} B/token")

    # b. sparsity
    out["sparsity"] = efficient.attention_sparsity(m, texts.LONG_TEXT)
    print(f"  top-k share {out['sparsity']['topk_share']}, sink+window {out['sparsity']['sink_plus_window']}")

    # c, d. MoE and linear attention
    thermal.cool(5)
    out["moe_timing"] = efficient.moe_timing()
    out["routing"] = efficient.routing(m, texts.LONG_TEXT)
    mt = out["moe_timing"]
    print(f"  MoE {mt['moe_ms']} ms, dense wide {mt['dense_wide_ms']} ms, dense narrow {mt['dense_narrow_ms']} ms")
    out["decode_step"] = efficient.decode_step_cost()
    print(
        "  decode step: " + ", ".join(f"{r['context']}: {r['softmax_ms']}/{r['delta_ms']}" for r in out["decode_step"])
    )

    # e. FlashAttention
    out["flash"] = efficient.flash_check()
    thermal.cool(5)
    out["attention_timing"] = efficient.attention_timing()
    print(f"  flash max diff {out['flash']['max_diff']:.2e}")

    # f, g. quantization
    out["quant_matrix"] = efficient.quant_matrix(m, texts.QUANT_LAYER)
    out["awq"] = efficient.awq_demo(m, texts.LONG_TEXT, texts.QUANT_LAYER)
    print(f"  AWQ best {out['awq']['best']}, gain {out['awq']['gain']}")
    thermal.cool(10)
    out["quant_model"] = efficient.quant_model(m, texts.LONG_TEXT, texts.QUANT_PROMPT)

    # h. memory and Ollama
    kv06 = out["kv_knob"][1]["bytes_per_token"]
    bpw = {"float32": 32, "bfloat16": 16, "Q8_0": 8.5, "Q4_K_M (≈4.9)": 4.9, "Q4_0": 4.5}
    out["memory"] = {
        "qwen3_0.6b": efficient.memory_plan(out["facts"]["parameters"] / 1e9, kv06, texts.CONTEXTS[:2], bpw),
        "qwen3_32b": efficient.memory_plan(32.8, out["arch"][1]["kv_bytes_per_token"], texts.CONTEXTS[:2], bpw),
        "decode_ceiling_tok_s": infer.ceiling(m, infer.bandwidth()["gb_per_s"], 0)["by_dtype"],
    }
    thermal.cool(10)
    out["ollama"] = efficient.ollama_runs(texts.LONG_TEXT, texts.QUANT_PROMPT)
    if out["ollama"] is None:
        print("  Ollama not running or models not pulled: skipped")
    return out
