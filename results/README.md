# Published results

These JSON files are the runs shown in the videos. They are read-only: new runs go to `runs/`, and
`uv run llm-lab compare <name>` checks a new run against the file here (timings, versions and
environment are ignored).

| File | Experiment | Notes |
|---|---|---|
| `p1.json` | Part 1 · What an LLM really does | Qwen3-0.6B-Base, float32, CPU; timings from a laptop CPU (ARM, 4 threads, 24 GB RAM, no GPU) |
| `p2.json` | Part 2 · Tokenizers | tiktoken + 3 Hugging Face tokenizers at pinned revisions |
| `p1x.json` | Part 1 · Inside the model (deep) | neuron → backprop, safetensors by hand, one bfloat16 weight bit by bit |
| `p2x.json` | Part 2 · Tokens and embeddings (deep) | 6 tokenizers, real BPE merges, embeddings and cosine |
| `p3x.json` | Part 3 · The transformer block | one layer recomputed by hand and checked against the library |
| `p4x.json` | Part 4 · Inference and sampling | prefill vs decode, KV cache, sampling, speculative decoding |
| `p5x.json` | Part 5 · Efficient architectures | GQA / MLA / MoE from real configs, 9 quantization formats |
| `p6c.json` | Part 6 · Config, budget and memory | from real `config.json` files only |
| `p6d.json` | Part 6 · Dedup recall | planted copies vs the MinHash theory curve |
| `p6x.json` | Part 6 · Building the model | 5.8M-parameter model pre-trained on a laptop CPU |
| `p7x.json` | Part 7 · Adapting and shipping | LoRA r16 with PEFT, merge, template, quantize, evals |
