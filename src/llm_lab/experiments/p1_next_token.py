"""Part 1 · What an LLM really does, measured on Qwen3-0.6B-Base (CPU, float32).

a. model facts: parameters, layers, heads, vocabulary, file size
b. next-token distribution for a factual prompt: top 10 with logits and probabilities
c. softmax by hand on the top 5 logits
d. the generation loop: 8 greedy steps, top 3 at every step
e. a fact the model memorised vs a country that does not exist: it always answers, only the spread changes;
   greedy continuations of both show the made-up answer
f. an open prompt: many good continuations, so the probability is spread out
"""

from __future__ import annotations

from typing import Any

from llm_lab import config, model, texts


def run() -> dict[str, Any]:
    """Run every measurement and return the results."""
    m = model.load()
    out: dict[str, Any] = {"env": config.env_info("torch", "transformers"), "facts": model.facts(m)}
    print(f"  {out['facts']['parameters']:,} parameters, vocabulary {out['facts']['vocab_size']:,}")

    fact = model.next_token(m, texts.PROMPT_FACT, k=10)
    out["fact"] = fact
    print(f"  {fact['prompt']!r} → " + ", ".join(f"{t['token']!r} {t['prob']:.1%}" for t in fact["top"][:5]))
    out["softmax_walk"] = model.softmax_walk([t["logit"] for t in fact["top"][:5]])

    out["loop"] = model.greedy(m, texts.PROMPT_FACT, steps=8, k=3)
    print(f"  loop: {out['loop']['final']!r}")

    out["recall"] = model.next_token(m, texts.PROMPT_RECALL, k=5)
    out["fiction"] = model.next_token(m, texts.PROMPT_FICTION, k=5)
    out["open"] = model.next_token(m, texts.PROMPT_OPEN, k=10)
    for key in ("recall", "fiction", "open"):
        r = out[key]
        top = r["top"][0]
        print(
            f"  {key}: top {top['token']!r} {top['prob']:.1%}, entropy {r['entropy_bits']} bits,"
            f" 90 % in {r['tokens_for_90']} tokens"
        )
    out["recall_loop"] = model.greedy(m, texts.PROMPT_RECALL, steps=4, k=3)
    out["fiction_loop"] = model.greedy(m, texts.PROMPT_FICTION, steps=16, k=3)
    print(f"  recall loop: {out['recall_loop']['final']!r}")
    print(f"  fiction loop: {out['fiction_loop']['final']!r}")
    return out
