"""Part 6 · Building the model.

a. config.json of the real model: chosen numbers, computed numbers, parameters counted from the config alone;
   what a December 2026 config adds
b. compute budget (6 · N · D) and GPU hours of published runs; memory per parameter while training
c. the data pipeline on a real corpus: exact and MinHash near duplicates, simple quality filters
d. a BPE tokenizer trained on that corpus vs Qwen3's tokenizer
e. a mini Qwen3 built from our own config.json: initial weights and loss, then pre-training from scratch
f. knobs, each a short run from the same start: learning rate, warm-up, AdamW vs Muon
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_lab import config, model, pretrain, texts, thermal, tokzoo

SEQ, BATCH = 256, 16
MAIN_STEPS, SHORT_STEPS = 2000, 300
LRS = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


def _cfg(repo: str) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    rev = dict(config.ARCH_CONFIGS.values()).get(repo)
    c = json.loads(Path(hf_hub_download(repo, "config.json", revision=rev, cache_dir=config.HF_CACHE)).read_text())
    return {**c, **c.get("text_config", {})}


def config_part() -> dict[str, Any]:
    """Sections a and b: the real config.json walked through, what a 2026 config adds, budgets and memory."""
    out: dict[str, Any] = {}
    m = model.load()
    q3 = m.model.config.to_dict()
    out["config"] = pretrain.config_walk(q3)
    out["config"]["real_params"] = sum(p.numel() for p in m.model.parameters())
    q4 = _cfg("Qwen/Qwen4-35B-A3B")
    out["config_2026"] = {"model": "Qwen4-35B-A3B", **pretrain.new_keys(q3, q4)}
    pc = out["config"]["computed"]["params"]["total"]
    print(f"  params from config {pc:,} vs file {out['config']['real_params']:,}")
    out["budget"] = pretrain.compute_budget(config.TRAINING_RUNS, config.H100_BF16_DENSE_TFLOPS)
    out["memory"] = {
        name: pretrain.training_memory(n)
        for name, n in (("Qwen3-0.6B", out["config"]["real_params"]), ("8B", 8.03e9), ("DeepSeek-V3 671B", 671e9))
    }
    return out


def run() -> dict[str, Any]:
    """Run every measurement and return the results."""
    out: dict[str, Any] = {"env": config.env_info("torch", "transformers", "tokenizers", "numpy")}
    out |= config_part()

    # c. data
    stories = pretrain.corpus()
    out["data"] = {
        "stories": len(stories),
        "chars": sum(map(len, stories)),
        "words": sum(len(s.split()) for s in stories),
        "first": stories[0][:300],
    }
    out["dedup"] = pretrain.dedup(stories)
    q = pretrain.quality_filter(stories)
    kept = q.pop("kept_stories")
    out["filter"] = q
    print(
        f"  {len(stories)} stories, exact dup {out['dedup']['exact_duplicates']}, near dup "
        f"{out['dedup']['near_duplicate_pairs']}, kept {q['kept']}"
    )

    # d. tokenizer
    cut = int(len(kept) * 0.95)
    train_txt, val_txt = kept[:cut], kept[cut:]
    tok = pretrain.train_tokenizer(train_txt, texts.MINI_VOCAB)
    qwen = tokzoo.load("Qwen3")
    out["tokenizer"] = {
        "vocab": tok.get_vocab_size(),
        "chars_per_token": pretrain.chars_per_token(lambda t: tok.encode(t).ids, val_txt),
        "qwen3_chars_per_token": pretrain.chars_per_token(qwen.encode, val_txt),
        "example": tok.encode(texts.STORY_PROMPT).tokens,
        "qwen3_example": qwen.pieces(texts.STORY_PROMPT),
    }
    train_ids, val_ids = pretrain.encode_corpus(tok, train_txt), pretrain.encode_corpus(tok, val_txt)
    out["tokens"] = {"train": len(train_ids), "val": len(val_ids)}
    print(
        f"  tokenizer {out['tokenizer']['chars_per_token']} chars/token"
        f" (Qwen3 {out['tokenizer']['qwen3_chars_per_token']}), {len(train_ids):,} training tokens"
    )

    # e. the mini model
    vocab, eos = tok.get_vocab_size(), tok.token_to_id(pretrain.EOS)
    mc = pretrain.mini_config(vocab, eos)
    out["mini"] = {"config": mc, "walk": pretrain.config_walk(mc)}
    mm = pretrain.build(mc)
    out["init"] = pretrain.init_stats(mm, val_ids, SEQ, vocab)
    print(
        f"  mini {out['mini']['walk']['computed']['params']['total']:,} params, initial loss {out['init']['loss']}"
        f" (ln V = {out['init']['ln_vocab']})"
    )
    thermal.cool(5)
    out["main"] = pretrain.train(
        mm,
        train_ids,
        val_ids,
        steps=MAIN_STEPS,
        batch=BATCH,
        seq=SEQ,
        lr=3e-3,
        warmup=100,
        log_every=10,
        eval_every=200,
        tok=tok,
        prompt=texts.STORY_PROMPT,
        sample_at=(0, 50, 200, 500, 1000, MAIN_STEPS),
        rest_every=250,
    )
    r = out["main"]
    print(
        f"  main run: {r['steps']} steps, {r['tokens']:,} tokens, {r['seconds']} s, val {r['final_val']},"
        f" {r['tokens_per_s']:,} tok/s"
    )
    out["schedule"] = [[s, pretrain.lr_at(s, MAIN_STEPS, 3e-3, 100)] for s in range(0, MAIN_STEPS + 1, 25)]
    out["trained_bytes_fp32"] = r["params"] * 4

    # f. knobs: short runs from the same random start
    def short(**kw: Any) -> dict[str, Any]:
        thermal.cool(5)
        res = pretrain.train(
            pretrain.build(mc), train_ids, val_ids, steps=SHORT_STEPS, batch=BATCH, seq=SEQ, log_every=10, **kw
        )
        res.pop("samples")
        return res

    out["lr_sweep"] = [short(lr=lr, warmup=30) for lr in LRS]
    print("  lr sweep: " + ", ".join(f"{x['lr']}: {x['final_val']}" for x in out["lr_sweep"]))
    out["warmup"] = [short(lr=3e-2, warmup=w) for w in (0, 30)]
    print("  warm-up at 3e-2: " + ", ".join(f"{x['warmup']}: {x['final_val']}" for x in out["warmup"]))
    out["optimizers"] = [short(lr=3e-3, warmup=30, optimizer=o) for o in ("adamw", "muon")]
    print("  AdamW vs Muon: " + ", ".join(f"{x['optimizer']}: {x['final_val']}" for x in out["optimizers"]))
    return out
