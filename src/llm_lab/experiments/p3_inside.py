"""Part 3 · The transformer block, every calculation, on Qwen3-0.6B-Base.

a. one layer recomputed by hand (RMSNorm, Q K V, QK-norm, RoPE, GQA, scores / √d, mask, softmax, o_proj,
   residual, SwiGLU) for the first, middle and last layer, checked against the library
b. the residual stream: its length after every layer and how much each layer changes it
c. real attention: which heads link 'it' to 'animal', a previous-token head, and the attention sink
d. RoPE with the real θ: angles, and the score depends only on the distance between positions
e. every parameter counted by block, checked against the model's total
f. config knobs: KV heads, layers, FFN width → parameters and KV cache
g. where the time goes: attention, MLP, norms, LM head, for prefill at three lengths and for one decode step
Also small real samples of every matrix (corners, vectors, block-mean textures) for drawing them on screen.
"""

from __future__ import annotations

from typing import Any

from llm_lab import block, config, model, texts, thermal


def run() -> dict[str, Any]:
    """Run every measurement and return the results."""
    out: dict[str, Any] = {"env": config.env_info("torch", "transformers")}
    m = model.load()
    out["facts"] = model.facts(m)

    # a. by hand
    out["by_hand"] = {str(L): block.by_hand(m, texts.BLOCK_TEXT, layer=L) for L in texts.BLOCK_LAYERS}
    print("  by hand, max diff: " + ", ".join(f"L{k} {v['max_abs_diff']:.1e}" for k, v in out["by_hand"].items()))

    out["samples"] = block.matrix_samples(m, texts.BLOCK_TEXT)

    # b. residual stream
    out["residual"] = block.residual_stream(m, texts.BLOCK_TEXT)

    # c. attention
    thermal.cool(5)
    out["attention"] = block.attention_maps(m, texts.IT_SENTENCE, texts.IT_QUERY, texts.IT_KEY)
    a = out["attention"]
    h = a["it_heads"][0]
    print(f"  'it'→'animal': layer {h['layer']} head {h['head']} {h['weight']}; sink {a['first_token_share_mean']}")

    # d. RoPE
    out["rope"] = block.rope_demo(m, texts.BLOCK_TEXT)

    # e, f. parameters and knobs
    out["params"] = block.param_count(m)
    out["knobs"] = block.knobs(m)
    print(f"  params: {out['params']['total']:,} (matches model: {out['params']['matches']})")

    # g. time
    out["time"] = []
    for n in texts.TIME_LENGTHS:
        thermal.cool(10)
        t = block.time_split(m, n)
        out["time"].append(t)
        print(f"  time {n} tokens: prefill {t['prefill']['share']}, decode {t['decode']['share']}")
    return out
