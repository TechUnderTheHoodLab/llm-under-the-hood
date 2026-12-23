"""Part 4 · Inference and sampling, measured on Qwen3-0.6B-Base (and Qwen3-1.7B-Base as speculative target).

a. prefill vs decode at three prompt lengths; the real KV cache size against the formula
b. memory read speed and the tokens/s ceiling it sets, against the measured decode speed
c. generation with and without the KV cache: same tokens, time per step
d. batching: tokens/s for 1 to 32 requests at once; a queue served by static vs continuous batching;
   KV memory reserved up front vs in 16-token blocks (PagedAttention's idea)
e. temperature, top-k, top-p, min-p and the repetition penalty on real logits
f. logprobs, JSON by constrained decoding, and 100 answers to one prompt (sampled and greedy)
g. speculative decoding written by hand: acceptance rate, tokens per target pass, speed, exactness
"""

from __future__ import annotations

from typing import Any

from llm_lab import config, infer, model, texts, thermal


def run() -> dict[str, Any]:
    """Run every measurement and return the results."""
    out: dict[str, Any] = {"env": config.env_info("torch", "transformers")}
    m = model.load()
    out["facts"] = model.facts(m)

    # a, b. prefill / decode, cache size, bandwidth ceiling
    out["kv_formula"] = {"float32": infer.kv_formula(m, 4), "bfloat16": infer.kv_formula(m, 2)}
    out["prefill_decode"] = infer.prefill_decode(m, texts.DECODE_LENGTHS)
    for r in out["prefill_decode"]:
        print(f"  {r['tokens']} tokens: prefill {r['prefill_ms']} ms, decode {r['decode_ms']} ms/token")
    out["bandwidth"] = infer.bandwidth()
    out["ceiling"] = infer.ceiling(m, out["bandwidth"]["gb_per_s"], out["prefill_decode"][0]["decode_tok_s"])
    print(f"  bandwidth {out['bandwidth']['gb_per_s']} GB/s, ceiling {out['ceiling']['by_dtype']['float32']}")

    # c. cache
    thermal.cool(10)
    out["cache"] = infer.with_without_cache(m)
    c = out["cache"]
    print(f"  no cache {c['no_cache_total_s']} s, cache {c['cache_total_s']} s, same tokens {c['same_tokens']}")

    # d. batching
    thermal.cool(10)
    out["batch"] = infer.batch_throughput(m, texts.BATCHES)
    print("  batch tok/s: " + ", ".join(f"{r['batch']}→{r['tok_s']}" for r in out["batch"]))
    out["serving"] = infer.serving_sim()

    # e. sampling
    thermal.cool(5)
    out["temperature"] = infer.temperatures(m, texts.PROMPT_OPEN, texts.TEMPS)
    out["truncation"] = infer.truncation(m, texts.TRUNC_PROMPTS, (0.7, 1.0, 1.5))
    out["repetition"] = infer.repetition(m, texts.REPEAT_PROMPT)
    print(
        f"  repeat share: plain {out['repetition']['plain']['repeat_3gram']}, "
        f"penalty {out['repetition']['penalty']['repeat_3gram']}"
    )

    # f. logprobs, structured output, determinism
    out["logprobs"] = infer.logprobs(m, texts.LOGPROB_PROMPT)
    out["structured"] = infer.structured(m, texts.JSON_PROMPT, texts.JSON_FIELDS)
    print(f"  JSON: {out['structured']['constrained']}")
    thermal.cool(10)
    out["determinism"] = infer.determinism(m, texts.PROMPT_OPEN)
    dt = out["determinism"]
    print(f"  100 answers: {dt['distinct_sampled']} distinct sampled, {dt['distinct_greedy']} greedy")

    # g. speculative decoding
    thermal.cool(20)
    out["speculative"] = infer.speculative(texts.SPEC_PROMPT)
    s = out["speculative"]
    print(f"  target {s['target_ms']} ms/token, draft {s['draft_ms']}")
    for r in s["rows"]:
        print(f"  k={r['k']}: greedy {r['greedy']}, exact {r['greedy_same_as_target']}; sampled {r['sampled']}")
    return out
