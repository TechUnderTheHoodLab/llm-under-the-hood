"""Paths, model names and other settings shared by every experiment.

All paths can be overridden with environment variables so the lab runs the same on a laptop and in CI.
"""

from __future__ import annotations

import json
import os
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


def load_dotenv(path: Path | None = None) -> None:
    """Load ``KEY=VALUE`` lines from a ``.env`` file into ``os.environ`` without overriding existing variables.

    Blank lines and ``#`` comments are skipped; matching single or double quotes around a value are removed.
    Standard library only, so it behaves the same on Linux, macOS and Windows.
    """
    path = path or Path(os.environ.get("LLM_LAB_ENV_FILE", ".env"))
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (x.strip() for x in line.removeprefix("export ").split("=", 1))
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


load_dotenv()

# --- the real model (Apache-2.0, a plain decoder-only transformer: GQA, RoPE, RMSNorm, SwiGLU) ------------------
# The base model (no chat tuning) shows raw next-token prediction. Revision pinned so the numbers stay put.
MODEL_ID = "Qwen/Qwen3-0.6B-Base"
MODEL_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
THREADS = int(os.environ.get("LLM_LAB_THREADS", "4"))
# Part 4, speculative decoding: a bigger model of the same family as the target (~3.4 GB, same tokenizer).
TARGET_ID = "Qwen/Qwen3-1.7B-Base"
TARGET_REVISION = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
# Part 5: only config.json is downloaded (a few KB each) to work out KV cache and parameter counts.
ARCH_CONFIGS: dict[str, tuple[str, str]] = {
    "Qwen3-0.6B (2025, dense, GQA)": (MODEL_ID, MODEL_REVISION),
    "Qwen3-32B (2025, dense, GQA)": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
    "Qwen3-30B-A3B (2025, MoE, GQA)": ("Qwen/Qwen3-30B-A3B-Base", "1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9"),
    "DeepSeek-V3 (2024, MoE, MLA)": ("deepseek-ai/DeepSeek-V3", "e815299b0bcbac849fa540c768ef21845365c9eb"),
    "Qwen3-Next-80B-A3B (2025, MoE, hybrid)": (
        "Qwen/Qwen3-Next-80B-A3B-Instruct",
        "9c7f2fbe84465e40164a94cc16cd30b6999b0cc7",
    ),
    "Qwen4-35B-A3B (Dec 2026, MoE, hybrid)": ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8"),
}
# Part 5, running locally: the same model family as GGUF files served by Ollama (optional; skipped if not running).
OLLAMA_URL = os.environ.get("LLM_LAB_OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_TAGS = ("qwen3:0.6b-fp16", "qwen3:0.6b-q8_0", "qwen3:0.6b-q4_K_M")
# Part 7: preprocessor configs (a few hundred bytes each) to count image, video and audio tokens.
MEDIA_CONFIGS: dict[str, tuple[str, str, str]] = {
    "vision": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", "preprocessor_config.json"),
    "video": (
        "Qwen/Qwen3-VL-8B-Instruct",
        "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        "video_preprocessor_config.json",
    ),
    "audio": ("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1", "preprocessor_config.json"),
}
WHISPER_ENCODER_STRIDE = 2  # the second convolution of the Whisper encoder has stride 2 (Radford et al., 2022)

# --- tokenizers compared in Part 2 (only tokenizer files are downloaded, a few MB each) --------------------------
# name -> ("tiktoken", encoding) or ("hf", repo, revision). Labels name the model family that uses the tokenizer.
TOKENIZERS: dict[str, tuple[str, ...]] = {
    "GPT-4o (o200k_base)": ("tiktoken", "o200k_base"),
    "GPT-4 (cl100k_base)": ("tiktoken", "cl100k_base"),
    "Qwen3": ("hf", MODEL_ID, MODEL_REVISION),
    "DeepSeek-V3": ("hf", "deepseek-ai/DeepSeek-V3", "e815299b0bcbac849fa540c768ef21845365c9eb"),
    "SmolLM2": ("hf", "HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),
    # released December 2026. Its main tokenizer loads tiktoken.model through remote code; the repo also ships the
    # same BPE vocabulary as a standard tokenizer.json in tokenizer-compat/, which we use (no remote code runs).
    "Qwen4": (
        "hf",
        "Qwen/Qwen4-35B-A3B",
        "c93e56b88723044caa5fb44d752795e41f7a0cc8",
        "tokenizer-compat/tokenizer.json",
    ),
}

# --- Part 6 · building a model ---------------------------------------------------------------------------------
# Training corpus: TinyStories (Eldan & Li, 2023), short stories written for small models. Only the 22 MB validation
# file is downloaded; we split it into our own train and held-out parts.
CORPUS_REPO = "roneneldan/TinyStories"
CORPUS_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
CORPUS_FILE = "TinyStoriesV2-GPT4-valid.txt"
# Published training runs (sources in README): total and active parameters, training tokens, GPU hours, GPU type.
TRAINING_RUNS: tuple[dict[str, Any], ...] = (
    {
        "model": "Llama 3 8B (2024)",
        "params": 8.03e9,
        "active": 8.03e9,
        "tokens": 15e12,
        "gpu_hours": 1.3e6,
        "gpu": "H100",
    },
    {
        "model": "DeepSeek-V3 (Dec 2024)",
        "params": 671e9,
        "active": 37e9,
        "tokens": 14.8e12,
        "gpu_hours": 2.788e6,
        "gpu": "H800",
    },
    {"model": "Qwen3 dense (2025)", "params": 0.6e9, "active": 0.6e9, "tokens": 36e12, "gpu_hours": None, "gpu": None},
    {"model": "Kimi K2 (2025)", "params": 1.04e12, "active": 32e9, "tokens": 15.5e12, "gpu_hours": None, "gpu": None},
)
H100_BF16_DENSE_TFLOPS = 989  # NVIDIA datasheet, dense (no sparsity)

# --- folders ----------------------------------------------------------------------------------------------------
ROOT = Path(os.environ.get("LLM_LAB_ROOT", Path.cwd()))
HF_CACHE = Path(os.environ.get("LLM_LAB_HF_CACHE", ROOT / ".cache" / "huggingface"))
RUNS_DIR = Path(os.environ.get("LLM_LAB_RUNS", ROOT / "runs"))


def env_info(*packages: str) -> dict[str, Any]:
    """Return the machine type and installed versions of the given packages, stored with every result."""
    info: dict[str, Any] = {"machine": platform.machine(), "python": platform.python_version(), "threads": THREADS}
    for p in packages:
        try:
            info[p] = version(p)
        except PackageNotFoundError:
            info[p] = None
    return info


def save_result(name: str, data: dict[str, Any]) -> Path:
    """Write one experiment's result as pretty JSON to ``RUNS_DIR/<name>.json`` and return the path."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{name}.json"
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
