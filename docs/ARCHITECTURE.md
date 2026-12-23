# Architecture

```
config  →  texts, thermal, bpe, toy, weights  →  tokzoo, model  →  experiments/  →  cli
```

| Module | Layer | What it does |
|---|---|---|
| `config.py` | 0 | model id and pinned revision, tokenizer list, folders, `env_info`, `save_result` |
| `texts.py` | 1 | every sample text and prompt used on screen (changing one changes the numbers) |
| `thermal.py` | 1 | pauses heavy runs while the OS reports thermal throttling |
| `bpe.py` | 1 | byte pair encoding from scratch: train merges, encode words |
| `toy.py` | 1 | tiny NumPy networks for hand-checkable numbers: neuron, line fit, gradient bowl, backprop, circle |
| `weights.py` | 1 | safetensors read by hand (8-byte length, JSON header, byte ranges) and bfloat16 bits |
| `tokjson.py` | 1 | `tokenizer.json` read by hand: sections, byte-level storage (`Ġ`), merges applied by rank |
| `block.py` | 2 | Part 3: one decoder layer recomputed with plain matrix maths (`by_hand`), residual stream, attention maps, RoPE check, parameter count, config knobs, time split, small matrix samples for drawing |
| `sampling.py` | 1 | Part 4: temperature, top-k, top-p, min-p, repetition penalty, the speculative acceptance rule, a batching queue and paged KV memory, in plain NumPy (tested without the model) |
| `infer.py` | 2 | Part 4: prefill/decode timing, KV-cache size, bandwidth ceiling, cache on/off, batch throughput, sampling on real logits, constrained JSON, determinism, speculative decoding with a 1.7B target |
| `quant.py` | 1 | Part 5: block quantization formats (symmetric / asymmetric, per tensor, row or block), bits per weight, error, AWQ-style scaling, in plain NumPy |
| `kernels.py` | 1 | Part 5: tiled online-softmax attention, linear attention (parallel and recurrent), the gated delta rule, MoE routing, KV cache and parameters from a config |
| `efficient.py` | 2 | Part 5: the above applied to the real model and real configs; attention sparsity, timing, whole-model quantization, Ollama GGUF runs |
| `pretrain.py` | 2 | Part 6: parameters from a config, 6·N·D budget, training memory, MinHash dedup, a BPE tokenizer on TinyStories, a mini `Qwen3ForCausalLM` pre-trained from scratch, learning-rate / warm-up / AdamW-vs-Muon runs |
| `sft.py` | 1 | Part 7: the booking-to-JSON task (data, ChatML and Llama 3 templates, few-shot prompt, injection text), parsing, scoring, LoRA parameter counts |
| `grpo.py` | 1 | Part 7: GRPO on a toy table policy (sums), group advantages (GRPO, Dr. GRPO, no baseline), dead-group share |
| `media.py` | 1 | Part 7: image, video and audio token counts from real preprocessor configs (patch, merge, hop, stride) |
| `finetune.py` | 2 | Part 7: LoRA with PEFT (answer-only labels, trainable chat-marker rows), training with validation checkpoints, greedy evaluation, merge by hand vs PEFT, in-place Q8_0 / Q4_0 quantization, new facts and the reversal curse |
| `context.py` | 2 | Part 7: needle-in-a-haystack at several lengths and depths, prefix KV caching |
| `tokzoo.py` | 2 | six real tokenizers behind one interface (ids, readable pieces, vocabulary size) |
| `model.py` | 2 | Qwen3-0.6B-Base on CPU: facts, next-token distribution, greedy loop, softmax by hand, layer shapes, per-position loss, one gradient step, dtype timing, load probe, embedding row, one-hot check, cosine, neighbours, analogy, context, row norms |
| `experiments/p1_next_token.py` | 3 | Part 1 · What an LLM really does |
| `experiments/p1_inside.py` | 3 | Part 1 (deep) · neurons, loss, one gradient step, file bytes, bits, loading |
| `experiments/p2_tokenizers.py` | 3 | Part 2 · Tokenizers |
| `experiments/p2_inside.py` | 3 | Part 2 (deep) · tokenizer file, merges, Unicode, embedding table, meaning, context |
| `experiments/p3_inside.py` | 3 | Part 3 · the transformer block by hand, attention maps, RoPE, parameters, knobs, time split |
| `experiments/p4_inside.py` | 3 | Part 4 · inference and sampling, measured |
| `experiments/p5_inside.py` | 3 | Part 5 · efficient architectures, quantization and running locally, measured |
| `experiments/p6_inside.py` | 3 | Part 6 · building the model: config, budgets, data pipeline, tokenizer, pre-training |
| `experiments/p6_config.py` | 3 | Part 6 · config, budgets and memory only (reuses `p6_inside.config_part`) |
| `experiments/p6_dedup.py` | 3 | Part 6 · dedup recall on planted copies vs the MinHash S-curve |
| `experiments/p7_inside.py` | 3 | Part 7 · adapting and shipping: prompting vs LoRA, training, merge, template, stop token, quantize, facts, long context, GRPO, media tokens |
| `cli.py` | 4 | `llm-lab list / fetch-model / run / compare` |

Rules (checked by `tests/test_architecture.py`): import only from your own layer or below; experiments never
import each other; only `cli.py` writes files.

PyTorch and transformers are an optional extra (`uv sync --extra model`) and are imported lazily inside
`model.py`, so CI and Part 2 run without a 1 GB install.
