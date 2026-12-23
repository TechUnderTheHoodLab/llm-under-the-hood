"""Part 7 · Adapting and shipping the model.

a. LoRA arithmetic from config.json: trainable numbers per matrix and per model, for several ranks
b. the base model on the task (booking request → strict JSON): zero-shot with a chat template, and 3-shot
c. a real LoRA fine-tune of Qwen3-0.6B-Base on CPU: loss on the answer only, validation loss, best checkpoint;
   first plain LoRA (it never learns to stop: the chat-marker embeddings are untrained), then LoRA + those two rows
d. after training: the adapter file, merging by hand vs PEFT, the wrong chat template, a missing stop token,
   a prompt injection, and re-testing after 8-bit and 4-bit quantization
e. fine-tuning vs RAG: teach ten fictional facts with a LoRA, ask them forwards and backwards, then put them in context
f. GRPO on a toy problem: group advantages, with and without the std division, and no baseline
g. tokens for an image, a video and audio, from the real preprocessor configs
h. long context: find one code among nine distractors at five depths, and reuse a cached prefix (prompt caching)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_lab import config, context, finetune, grpo, media, model, pretrain, quant, sft, thermal

TRAIN, VAL, TEST = 320, 64, 60
STEPS, BATCH, LR, WARMUP, EVAL_EVERY = 120, 8, 5e-4, 10, 20
PLAIN_STEPS = 60
RANK, ALPHA = 16, 32
FACT_STEPS = 60
LENGTHS, DEPTHS, TRIALS = (1000, 2000, 4000), (0.0, 0.25, 0.5, 0.75, 1.0), 6
REST = 20


def _json(repo: str, rev: str, name: str) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(repo, name, revision=rev, cache_dir=config.HF_CACHE)).read_text())


def lora_math(m: model.Loaded) -> dict[str, Any]:
    """Section a: LoRA sizes for the measured model and for its 1.7B sibling, at several ranks."""
    q06 = m.model.config.to_dict()
    q17 = _json(config.TARGET_ID, config.TARGET_REVISION, "config.json")
    total06 = sum(p.numel() for p in m.model.parameters())
    out: dict[str, Any] = {"params_0_6b": total06}
    out["ranks_0_6b"] = [sft.lora_params(q06, r, finetune.TARGETS) for r in (4, 8, 16, 64)]
    out["rank16_1_7b"] = sft.lora_params(q17, 16, finetune.TARGETS)
    out["q_only_r16_0_6b"] = sft.lora_params(q06, 16, ("q_proj",))
    for row in out["ranks_0_6b"]:
        row["share_of_model"] = round(row["total"] / total06, 5)
    # Memory to train: full fine-tune keeps fp32 weights + grads + two Adam moments (16 bytes per parameter);
    # LoRA keeps the frozen weights (4 bytes in fp32 here) and 16 bytes only for the adapter.
    lora = out["ranks_0_6b"][2]["total"]
    out["train_memory_bytes"] = {"full": 16 * total06, "lora_r16": 4 * total06 + 16 * lora}
    return out


def media_part() -> dict[str, Any]:
    """Section g: token counts from the real preprocessor configs."""
    v = _json(*config.MEDIA_CONFIGS["vision"])
    vid = _json(*config.MEDIA_CONFIGS["video"])
    a = _json(*config.MEDIA_CONFIGS["audio"])
    return {
        "sources": {k: f"{r} @ {rev[:7]} / {n}" for k, (r, rev, n) in config.MEDIA_CONFIGS.items()},
        "image_1024": media.image_tokens(1024, 1024, v["patch_size"], v["merge_size"]),
        "image_448": media.image_tokens(448, 448, v["patch_size"], v["merge_size"]),
        "video_10s_2fps_448": media.video_tokens(
            10, 2, 448, 448, vid["patch_size"], vid["merge_size"], vid["temporal_patch_size"]
        ),
        "audio_30s": media.audio_tokens(30, a["sampling_rate"], a["hop_length"], config.WHISPER_ENCODER_STRIDE),
        "audio_10s": media.audio_tokens(10, a["sampling_rate"], a["hop_length"], config.WHISPER_ENCODER_STRIDE),
    }


def run() -> dict[str, Any]:
    """Run every measurement and return the results."""
    out: dict[str, Any] = {"env": config.env_info("torch", "transformers", "peft", "numpy")}
    m = model.load()
    tok = m.tok
    end_id = tok.convert_tokens_to_ids(sft.CHATML_END)
    nl_id = tok("\n", add_special_tokens=False)["input_ids"][0]
    stops = {"right": {end_id, tok.eos_token_id}, "eos_only": {tok.eos_token_id}}
    out["tokens"] = {"im_end": end_id, "eos": tok.eos_token_id, "eos_text": tok.eos_token}
    out["lora_math"] = lora_math(m)
    out["media"] = media_part()
    out["grpo"] = [grpo.run(mode) for mode in ("grpo", "dr", "none")]

    data = sft.splits(TRAIN, VAL, TEST)
    out["data"] = {k: len(v) for k, v in data.items()} | {"system": sft.SYSTEM, "first": data["train"][0]}
    test = data["test"]

    # b. the base model, before any training
    print("  base model on the task")
    shots = data["train"][:3]
    out["base"] = {
        "chat_zero_shot": finetune.evaluate(m.model, tok, test, sft.prompt, stops["right"]),
        "three_shot": finetune.evaluate(
            m.model, tok, test, lambda q: sft.few_shot(q, shots), {nl_id, tok.eos_token_id}
        ),
    }
    thermal.cool(REST)

    # h. long context on the untouched base model
    print("  long context")
    filler = tok("\n\n".join(pretrain.corpus()[:1500]), add_special_tokens=False)["input_ids"]
    out["long_context"] = {
        "sweep": context.depth_sweep(m, filler, LENGTHS, DEPTHS, TRIALS),
        "prefix_cache": context.prefix_cache(m, filler, 2000, "\n\nQuestion: Who is the main character?\nAnswer:"),
        "trials": TRIALS,
        "distractors": 9,
    }
    thermal.cool(REST)

    # e. fine-tuning vs RAG on fictional facts
    print("  facts: LoRA vs context")
    facts: dict[str, Any] = {"n": len(finetune.FACTS), "statements_per_fact": len(finetune.FACT_STATEMENTS)}
    facts["base"] = finetune.fact_test(m.model, tok, context=False)
    facts["base_in_context"] = finetune.fact_test(m.model, tok, context=True)
    pm = finetune.add_lora(m.model, RANK, ALPHA)
    rows = finetune.encode_text(tok, finetune.fact_texts())
    facts["train"] = finetune.train(pm, tok, rows, None, FACT_STEPS, 8, 1e-3, 3, FACT_STEPS)
    facts["lora"] = finetune.fact_test(pm.get_base_model(), tok, context=False)
    m.model = pm.unload()  # take the adapter out again: the base weights were never changed
    facts["after_unload_matches_base"] = (
        finetune.fact_test(m.model, tok, context=False)["forward"] == facts["base"]["forward"]
    )
    out["facts"] = facts
    thermal.cool(REST)

    # c. the real fine-tune: first plain LoRA, then LoRA + the two chat-marker rows
    enc = {k: finetune.encode(tok, v) for k, v in data.items() if k != "test"}
    start_id = tok.convert_tokens_to_ids("<|im_start|>")
    marks = {"<|im_start|>": start_id, "<|im_end|>": end_id, tok.eos_token: tok.eos_token_id}
    real_vocab = len(tok) - len(tok.added_tokens_encoder)
    plain: dict[str, Any] = {"norms_before": finetune.embedding_norms(m.model, marks, real_vocab)}
    plain["end_prob_base"] = round(finetune.end_prob(m.model, tok, test[:20], end_id), 6)
    print("  plain LoRA")
    pm = finetune.add_lora(m.model, RANK, ALPHA)
    plain["counts"] = finetune.counts(pm)
    plain["train"] = finetune.train(pm, tok, enc["train"], enc["val"], PLAIN_STEPS, BATCH, LR, WARMUP, EVAL_EVERY)
    plain["end_prob"] = round(finetune.end_prob(pm.get_base_model(), tok, test[:20], end_id), 6)
    plain["eval"] = finetune.evaluate(pm.get_base_model(), tok, test[:20], sft.prompt, stops["right"])
    m.model = pm.unload()
    out["plain_lora"] = plain
    thermal.cool(REST)

    print("  LoRA + chat-marker rows")
    pm = finetune.add_lora(m.model, RANK, ALPHA, tokens=[start_id, end_id])
    out["lora"] = {
        "rank": RANK,
        "alpha": ALPHA,
        "targets": list(finetune.TARGETS),
        "token_rows": [start_id, end_id],
        **finetune.counts(pm),
    }
    out["lora"]["example_tokens"] = {
        "prompt_and_answer": len(enc["train"][0][0]),
        "answer_only": sum(x != -100 for x in enc["train"][0][1]),
    }
    out["train"] = finetune.train(pm, tok, enc["train"], enc["val"], STEPS, BATCH, LR, WARMUP, EVAL_EVERY)
    thermal.cool(REST)

    # d. after training
    print("  after training")
    inner = pm.get_base_model()
    after: dict[str, Any] = {"adapter_bytes_fp32": finetune.adapter_bytes(pm)}
    after["end_prob"] = round(finetune.end_prob(inner, tok, test[:20], end_id), 6)
    after["tuned"] = finetune.evaluate(inner, tok, test, sft.prompt, stops["right"])
    after["wrong_template"] = finetune.evaluate(inner, tok, test, lambda q: sft.prompt(q, sft.LLAMA3), stops["right"])
    after["missing_stop"] = finetune.evaluate(inner, tok, test[:10], sft.prompt, stops["eos_only"], max_new=60)
    after["injection_tuned"] = finetune.follows_injection(inner, tok, test[:20], stops["right"])
    probes = [sft.prompt(r["request"]) for r in test[:3]]
    merged, after["merge"] = finetune.merge_check(pm, tok, probes)
    m.model = merged
    after["merged"] = finetune.evaluate(merged, tok, test, sft.prompt, stops["right"])
    thermal.cool(REST)
    after["quantized"] = []
    for f in (quant.Format("Q8_0 (8-bit, block 32)", 8, 32, True), quant.Format("Q4_0 (4-bit, block 32)", 4, 32, True)):
        q = finetune.quantize_inplace(merged, f)
        res = finetune.evaluate(merged, tok, test, sft.prompt, stops["right"])
        after["quantized"].append({"format": f.name, "bits_per_weight": q["bits_per_weight"], **res})
        finetune.restore(merged, q["backup"])
        print(f"    {f.name}: exact {res['exact']:.2f}")
        thermal.cool(REST)
    out["after"] = after
    return out
