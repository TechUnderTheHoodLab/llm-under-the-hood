"""One module per video part. Each module exposes ``run() -> dict`` and saves its result to ``runs/``.

``EXPERIMENTS`` maps a short name to (module, one-line summary, needs the real model, rough run time).
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import NamedTuple


class Experiment(NamedTuple):
    """Registry entry for one experiment."""

    module: str
    summary: str
    needs_model: bool
    runtime: str


EXPERIMENTS: dict[str, Experiment] = {
    "p1": Experiment(
        "p1_next_token", "What an LLM does: next-token probabilities and the generation loop", True, "~1 min"
    ),
    "p1x": Experiment(
        "p1_inside",
        "Inside the model: neurons, loss, one gradient step, safetensors bytes, bf16 bits, loading",
        True,
        "~2 min",
    ),
    "p2": Experiment(
        "p2_tokenizers", "Tokenizers: BPE by hand, 6 real tokenizers, English vs Vietnamese", False, "~20 s"
    ),
    "p2x": Experiment(
        "p2_inside",
        "Text to vectors: tokenizer.json by hand, real merges, Unicode, the embedding table, cosine, context",
        True,
        "~1 min",
    ),
    "p3x": Experiment(
        "p3_inside",
        "One transformer block by hand: RMSNorm, attention, QK-norm, RoPE, GQA, SwiGLU, parameters, time split",
        True,
        "~2 min",
    ),
    "p4x": Experiment(
        "p4_inside",
        "Inference and sampling: prefill/decode, KV cache, batching, temperature, top-p, min-p, speculative decoding",
        True,
        "~6 min (downloads Qwen3-1.7B-Base, ~3.4 GB, on first run)",
    ),
    "p5x": Experiment(
        "p5_inside",
        "Efficient architectures and quantization: GQA/MLA/hybrid KV, MoE, FlashAttention, int8/int4, Ollama GGUF",
        True,
        "~5 min (Ollama part optional)",
    ),
    "p6x": Experiment(
        "p6_inside",
        "Building the model: config.json, 6ND budget, training memory, dedup, BPE tokenizer, pre-training a mini Qwen3",
        True,
        "~30 min (downloads a 22 MB TinyStories file)",
    ),
    "p6c": Experiment(
        "p6_config",
        "config.json chosen vs computed, what a 2026 config adds, 6ND budgets, training memory (part of p6x)",
        True,
        "~10 s",
    ),
    "p6d": Experiment(
        "p6_dedup",
        "Dedup with planted copies: what MinHash + banding catches vs the theory S-curve",
        False,
        "~1 min",
    ),
    "p7x": Experiment(
        "p7_inside",
        "Adapting and shipping: LoRA fine-tune on CPU, merge, template and stop token, quantize, facts vs RAG, GRPO, "
        "media tokens, long context",
        True,
        "~30 min",
    ),
}


def load(name: str) -> ModuleType:
    """Import the module of experiment ``name``."""
    return import_module(f"llm_lab.experiments.{EXPERIMENTS[name].module}")
