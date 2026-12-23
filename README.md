# LLMs Explained: the lab

Measured experiments behind the **"LLMs Explained: From Tokens to Training & Inference"** video series on
[Tech Under the Hood](https://www.youtube.com/@TechUnderTheHoodLab). Every number on screen comes from a
run in this repo, on a laptop CPU, with a real open model.

## 📺 Watch the series

Playlist: [LLMs Explained: From Tokens to Training & Inference](https://www.youtube.com/playlist?list=PLO7Rxbc2JbcM)

| Part | Video | Reproduce |
|---|---|---|
| 1 | [How LLMs Work: Inside 596 Million Parameters](https://youtu.be/Ti3lQS1tpbA) | `uv run llm-lab run p1x` |
| 2 | [LLM Tokenization Explained: Why AI Can't Count Letters](https://youtu.be/dnrNXCI2xeM) | `uv run llm-lab run p2x` |
| 3 | [Transformer Architecture Explained: Inside LLM Attention](https://youtu.be/bz5JMQ2wXkM) | `uv run llm-lab run p3x` |
| 4 | [LLM Inference Explained: Why AI Reads Fast but Writes Slowly](https://youtu.be/-Zbrz0FopJQ) | `uv run llm-lab run p4x` |
| 5 | [LLM Quantization Explained: What Happens at 4-Bit?](https://youtu.be/9AnsWInl03A) | `uv run llm-lab run p5x` |
| 6 | [Train a Tiny LLM From Scratch: 8 Minutes on a Laptop CPU](https://youtu.be/DpWXBLMIrok) | `uv run llm-lab run p6x` |
| 7 | [Fine-Tune an LLM With LoRA: 5 Minutes on a Laptop CPU](https://youtu.be/P6DA33-9otg) | `uv run llm-lab run p7x` |

New parts go live every few days; a link shows "Video unavailable" until its release.

## What each experiment measures

| Part | Topic | Experiment | Model needed |
|---|---|---|---|
| 1 | What an LLM really does | `p1`: next-token probabilities, softmax by hand, the generation loop, a made-up country | yes |
| 1 | Inside the model (deep version) | `p1x`: a neuron, line fit, gradient, backprop, a network learning a circle, loss per position, one real gradient step with 7 learning rates, safetensors read by hand, one bfloat16 weight bit by bit, float32 vs bfloat16, loading with mmap | yes |
| 2 | Tokenizers | `p2`: BPE by hand, 5 real tokenizers, English vs Vietnamese, numbers, chat template | no |
| 2 | Tokens and embeddings (deep version) | `p2x`: 'strawberry' asked with and without spelling, NFC vs NFD, `tokenizer.json` read by hand, the split regex, real merges applied step by step, the embedding row of ' Paris', one-hot × table = lookup, cosine and nearest neighbours, king − man + woman, one word in three contexts, the vocabulary-size knob | yes |
| 3 | The transformer block, every calculation | `p3x`: one layer recomputed by hand (RMSNorm, Q K V, QK-norm, RoPE, GQA, scores / √d, causal mask, softmax, SwiGLU) and checked against the library for layers 0, 14 and 27; the residual stream; real attention maps ('it' → 'animal', previous-token head, attention sink); RoPE depends only on distance; every parameter counted; config knobs; time split attention / MLP / LM head at 64, 512 and 2,048 tokens | yes |
| 4 | Inference and sampling | `p4x`: prefill vs decode at 128 / 1,024 / 4,096 tokens; real KV-cache size against the formula; memory read speed and the tokens/s ceiling; generation with and without the cache (same tokens); batch 1–32 throughput; static vs continuous batching and paged KV memory (simulated); temperature, top-k, top-p, min-p and repetition penalty on real logits; logprobs; JSON by constrained decoding; 100 answers to one prompt; speculative decoding written by hand (draft Qwen3-0.6B-Base, target Qwen3-1.7B-Base, ~3.4 GB extra download) | yes |
| 5 | Efficient architectures, quantization, running locally | `p5x`: KV cache per token and parameters worked out from real `config.json` files (GQA, DeepSeek MLA, hybrid linear attention, MoE; only the configs are downloaded); how much real attention falls on the top-k keys; MoE and Gated-DeltaNet decode-step timing; FlashAttention-style tiled softmax checked against standard attention; nine quantization formats on one real weight matrix; activation-aware scaling; perplexity of the whole model at each format; optional GGUF speed through a local Ollama server (CPU only) | yes |
| 6 | Building the model | `p6x`: a real `config.json` split into chosen and computed numbers, every parameter counted from the config; what a December 2026 config adds; the 6 · N · D compute budget and published GPU hours; training memory per parameter (AdamW vs Muon); a data pipeline on TinyStories (exact + MinHash dedup, quality filters); our own BPE tokenizer; pre-training a 5.8 M-parameter Qwen3 from scratch on a laptop CPU (loss curve, samples), then learning-rate, warm-up and AdamW-vs-Muon runs from the same start. `p6c`: only the config, budget and memory part. `p6d`: dedup recall on planted copies vs the MinHash theory curve | yes |
| 7 | Adapting and shipping | `p7x`: a booking-to-JSON task on Qwen3-0.6B-Base: zero-shot vs 3-shot prompting; a LoRA fine-tune with PEFT (r 16, all linear layers) that never stops until the untrained chat-marker embedding rows are trained too; validation-loss checkpoints; merge by hand vs `merge_and_unload`; wrong chat template and missing stop token measured; Q8_0 / Q4_0 re-test; prompt injection; can a LoRA learn new facts (reversal curse) vs facts in the prompt; needle-in-a-haystack at 1,000–4,000 tokens and prefix KV caching; GRPO vs Dr. GRPO vs no baseline on a toy problem; image, video and audio token counts from real preprocessor configs | yes |

## What you get

- **The model:** [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) (Apache-2.0), a plain
  decoder-only transformer (GQA, RoPE, RMSNorm, SwiGLU), 596,049,920 parameters, pinned to revision `da87bfb`.
  It runs in float32 on CPU; one forward pass on a short prompt takes about 70 ms on a laptop CPU (ARM, 4 threads, 24 GB RAM, no GPU).
- **Tokenizers:** GPT-4o (`o200k_base`), GPT-4 (`cl100k_base`), Qwen3, DeepSeek-V3 and SmolLM2. Only the
  tokenizer files are downloaded (a few MB each), at pinned revisions.
- **Published results** in [`results/`](results/), and a `compare` command that checks your run against them.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and Python 3.14 (uv installs it for you).

```bash
git clone https://github.com/TechUnderTheHoodLab/llm-under-the-hood
cd llm-under-the-hood

uv sync                       # tokenizers only, no PyTorch
uv run llm-lab run p2         # Part 2, ~20 s, downloads a few MB of tokenizer files
uv run llm-lab compare p2     # same numbers as the video?

uv sync --extra model         # + PyTorch and transformers
uv run llm-lab fetch-model    # Qwen3-0.6B-Base, ~1.2 GB, once
uv run llm-lab run p1         # Part 1, ~30 s
uv run llm-lab compare p1
uv run llm-lab run p1x        # Part 1 deep version, ~1 min: training step, file bytes, bits, loading
uv run llm-lab compare p1x
uv run llm-lab run p2x        # Part 2 deep version, ~10 s: tokenizer file, merges, embedding table
uv run llm-lab compare p2x
uv run llm-lab run p3x        # Part 3, ~75 s: one transformer block by hand, attention maps, time split
uv run llm-lab run p4x        # Part 4, ~3 min: prefill/decode, KV cache, batching, sampling, speculative decoding
uv run llm-lab run p5x        # Part 5, ~2 min: KV/MoE from configs, sparsity, FlashAttention, quantization; Ollama part optional
uv run llm-lab run p6x        # Part 6, ~30 min: config walk, budgets, dedup, tokenizer, pre-training a mini Qwen3 + knobs
uv run llm-lab run p6c        # Part 6, ~10 s: config, budgets and memory only
uv run llm-lab run p6d        # Part 6, ~3 s: dedup on planted copies
uv run llm-lab run p7x        # Part 7, ~30 min: LoRA fine-tune, merge, template, stop token, quantize, facts, long context, GRPO
# Part 5 Ollama timings (optional): start `ollama serve`, then
#   ollama pull qwen3:0.6b-fp16 && ollama pull qwen3:0.6b-q8_0 && ollama pull qwen3:0.6b-q4_K_M   (~2.9 GB)
# Without a server at LLM_LAB_OLLAMA_URL (default http://127.0.0.1:11434) that part is skipped.
```

`uv run llm-lab list` shows every experiment. Results go to `runs/<name>.json`.

## Some numbers from the videos

| Measurement | Result |
|---|---|
| `"The capital of France is"` → next token | ` Paris` 34.6 %, then five kinds of blank `____` (worksheets in the training data) |
| Tokens needed to cover 90 % of the probability | 67 for France, 709 for the made-up country "Zorbania" |
| Greedy continuation for "Zorbania" | "a city called Zorbania. The city is divided into 10" |
| Same paragraph, Vietnamese vs English tokens | ×1.26 (Qwen3), ×1.39 (GPT-4o), ×2.02 (DeepSeek-V3), ×2.28 (GPT-4), ×3.56 (SmolLM2) |
| `" strawberry"` | one token in all six tokenizers (including Qwen4, Dec 2026) |
| Embedding table of Qwen3-0.6B | 151,936 × 1,024 = 155.6 M parameters, 26 % of the model |
| Mini Qwen3 (5.77 M parameters) pre-trained from scratch, laptop CPU | held-out loss 8.34 → 2.08 in 2,000 steps (8.2 M tokens, under 8 min) |
| MinHash (64 hashes, 16 bands) on planted near copies | candidate share 95 % / 33 % measured vs 94 % / 37 % predicted |
| AdamW vs Muon, 300 steps, same start | held-out loss 3.62 vs 2.65; Muon 11× slower per step on CPU |

## Configuration

Every setting is optional; copy `.env.example` to `.env` to change one.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_LAB_ROOT` | current folder | base folder for the paths below |
| `LLM_LAB_HF_CACHE` | `.cache/huggingface` | where models and tokenizers are downloaded |
| `LLM_LAB_RUNS` | `runs` | where `llm-lab run` writes results |
| `LLM_LAB_THREADS` | `4` | PyTorch CPU threads (published timings used 4) |
| `LLM_LAB_REST` | `1` | pause when the laptop throttles; `0` to disable |
| `LLM_LAB_ENV_FILE` | `.env` | read a different env file |

## Reproducibility

- Model and tokenizer revisions are pinned in [`src/llm_lab/config.py`](src/llm_lab/config.py); sample
  texts and prompts live in [`src/llm_lab/texts.py`](src/llm_lab/texts.py).
- Part 1 uses greedy decoding, so the output is deterministic. Timings differ between machines and are
  ignored by `compare`; the last digit of a probability can move with a different PyTorch version or CPU.
- `tokenizers` is held below 0.24 because `transformers` 5.27 requires 0.23.x.

## Development

```bash
uv run ruff format . && uv run ruff check .
uv run pytest -q
```

Architecture and rules: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`CLAUDE.md`](CLAUDE.md).
CI runs the tests and Part 2 end to end on Linux, macOS and Windows.

## License

Code: MIT. The model (Apache-2.0) and the tokenizers are downloaded from their official repositories at run
time and are not redistributed here.
