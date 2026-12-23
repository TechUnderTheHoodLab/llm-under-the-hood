"""Part 2 · Tokenizers, measured on six real tokenizers and one built by hand.

a. byte pair encoding by hand on a toy corpus: every merge, then new words split with the learned merges
b. vocabulary size of each tokenizer
c. tokens for the same paragraph in English and Vietnamese, for code and for numbers (+ characters and bytes)
d. how each tokenizer splits tricky words: leading space, capitals, 'strawberry', long numbers, Vietnamese
e. a chat in ChatML (Qwen's format): special tokens and the overhead they add
"""

from __future__ import annotations

from typing import Any

from llm_lab import bpe, config, texts, tokzoo


def run() -> dict[str, Any]:
    """Run every measurement and return the results."""
    out: dict[str, Any] = {"env": config.env_info("tiktoken", "tokenizers")}

    merges, vocab = bpe.train(texts.BPE_TOY, num_merges=10)
    out["bpe_toy"] = {
        "corpus": texts.BPE_TOY,
        "start_vocab": sorted({ch for w in texts.BPE_TOY for ch in w}),
        "merges": [{"pair": list(m.pair), "count": m.count, "vocab_size": m.vocab_size} for m in merges],
        "split": {w: bpe.encode(w, merges) for w in [*texts.BPE_TOY, *texts.BPE_TOY_TEST]},
        "final_vocab": len(vocab),
    }
    print("  BPE merges: " + ", ".join("+".join(m.pair) for m in merges))

    toks = [tokzoo.load(n) for n in config.TOKENIZERS]
    samples = {"en": texts.PARALLEL["en"], "vi": texts.PARALLEL["vi"], "code": texts.CODE, "numbers": texts.NUMBERS}
    out["samples"] = {
        k: {"chars": len(v), "bytes": len(v.encode("utf-8")), "words": len(v.split())} for k, v in samples.items()
    }
    out["tokenizers"] = {}
    for t in toks:
        counts = {k: len(t.encode(v)) for k, v in samples.items()}
        out["tokenizers"][t.name] = {
            "vocab_size": t.vocab_size,
            "tokens": counts,
            "vi_over_en": round(counts["vi"] / counts["en"], 2),
            "showcase": {w: t.pieces(w) for w in texts.SHOWCASE},
            "first_sentence_vi": t.pieces(texts.PARALLEL["vi"].split(". ")[0] + "."),
            "first_sentence_en": t.pieces(texts.PARALLEL["en"].split(". ")[0] + "."),
        }
        print(
            f"  {t.name:22s} vocab {t.vocab_size:>7,}  EN {counts['en']:>3}  VI {counts['vi']:>3}"
            f"  ×{counts['vi'] / counts['en']:.2f}"
        )

    qwen = next(t for t in toks if t.name == "Qwen3")
    chat = "".join(f"<|im_start|>{role}\n{text}<|im_end|>\n" for role, text in texts.CHAT) + "<|im_start|>assistant\n"
    content = sum(len(qwen.encode(text)) for _, text in texts.CHAT)
    ids = qwen.encode(chat)
    out["chat_template"] = {
        "text": chat,
        "tokens": len(ids),
        "content_tokens": content,
        "overhead_tokens": len(ids) - content,
        "pieces": qwen.pieces(chat),
        "special_ids": {s: qwen.encode(s) for s in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")},
    }
    print(f"  chat: {len(ids)} tokens, {content} of them content")
    return out
