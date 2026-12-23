"""Part 5 · Quantization in plain NumPy: turn float weights into small integers plus a scale, and back.

Formats follow the llama.cpp / GGUF idea of *blocks*: every ``block`` weights share one scale (and, if asymmetric,
one minimum). Bits per weight = the integer bits + the bits of the scale(s) spread over the block.

* symmetric:  scale = max|w| / (2^(b−1) − 1),  q = round(w / scale) in [−(2^(b−1) − 1), 2^(b−1) − 1],  w' = q · scale
* asymmetric: scale = (max − min) / (2^b − 1), q = round((w − min) / scale) in [0, 2^b − 1], w' = q · scale + min
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np


class Format(NamedTuple):
    """One quantization format: integer bits, weights per scale (0 = one scale per row, -1 = one for the tensor)."""

    name: str
    bits: int
    block: int
    symmetric: bool


FORMATS = [
    Format("int8 per-tensor", 8, -1, True),
    Format("Q8_0 (8-bit, block 32)", 8, 32, True),
    Format("int4 per-tensor", 4, -1, True),
    Format("int4 per-row", 4, 0, True),
    Format("int4 group 128 (asym)", 4, 128, False),
    Format("Q4_0 (4-bit, block 32)", 4, 32, True),
    Format("Q4_1 (4-bit, block 32, asym)", 4, 32, False),
    Format("Q3 (3-bit, block 32)", 3, 32, True),
    Format("Q2 (2-bit, block 32, asym)", 2, 32, False),
]


def bits_per_weight(f: Format, cols: int, rows: int = 1) -> float:
    """Average bits per weight: the integer plus 16-bit scale (and 16-bit minimum if asymmetric) per group."""
    extra = 16 if f.symmetric else 32
    group = {-1: rows * cols, 0: cols}.get(f.block, f.block)
    return f.bits + extra / group


def _groups(w: np.ndarray, block: int) -> np.ndarray:
    """Reshape a 2-D matrix into rows of one group each (the whole tensor, one row, or ``block`` weights)."""
    if block == -1:
        return w.reshape(1, -1)
    if block == 0:
        return w.reshape(w.shape[0], -1)
    return w.reshape(-1, block)


def quantize(w: np.ndarray, f: Format) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize ``w`` (2-D, row length divisible by the block) and return (integers, scales, minimums) per group."""
    g = _groups(np.asarray(w, dtype=np.float32), f.block)
    if f.symmetric:
        top = 2 ** (f.bits - 1) - 1
        scale = np.abs(g).max(axis=1, keepdims=True) / top
        scale = np.where(scale == 0, 1.0, scale).astype(np.float16).astype(np.float32)
        q = np.clip(np.rint(g / scale), -top, top)
        return q.astype(np.int8), scale, np.zeros_like(scale)
    top = 2**f.bits - 1
    lo, hi = g.min(axis=1, keepdims=True), g.max(axis=1, keepdims=True)
    scale = ((hi - lo) / top).astype(np.float16).astype(np.float32)
    scale = np.where(scale == 0, 1.0, scale)
    lo = lo.astype(np.float16).astype(np.float32)
    q = np.clip(np.rint((g - lo) / scale), 0, top)
    return q.astype(np.int8), scale, lo


def dequantize(q: np.ndarray, scale: np.ndarray, lo: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Rebuild float weights from integers, scales and minimums: w' = q · scale + min."""
    return (q.astype(np.float32) * scale + lo).reshape(shape)


def roundtrip(w: np.ndarray, f: Format) -> np.ndarray:
    """Quantize and dequantize: the weights the model actually computes with after quantization."""
    q, s, lo = quantize(w, f)
    return dequantize(q, s, lo, w.shape)


def error(w: np.ndarray, w2: np.ndarray) -> dict[str, float]:
    """Relative error (RMS of the difference / RMS of the weights) and the largest single error."""
    d = (w2 - w).astype(np.float64)
    return {
        "rel_rmse": float(np.sqrt((d**2).mean() / (w.astype(np.float64) ** 2).mean())),
        "max_abs": float(np.abs(d).max()),
    }


def block_walk(block: np.ndarray, f: Format) -> dict[str, Any]:
    """One block of real weights, step by step: scale, integers, rebuilt values and the error of each."""
    w = np.asarray(block, dtype=np.float32).reshape(1, -1)
    q, s, lo = quantize(w, f._replace(block=w.size))
    back = dequantize(q, s, lo, w.shape)[0]
    return {
        "format": f.name,
        "weights": [round(float(x), 5) for x in w[0]],
        "scale": float(s[0, 0]),
        "min": float(lo[0, 0]),
        "ints": [int(x) for x in q[0]],
        "rebuilt": [round(float(x), 5) for x in back],
        "errors": [round(float(x), 5) for x in back - w[0]],
        "bytes_before": w.size * 2,  # bfloat16 storage
        "bytes_after": w.size * f.bits / 8 + (2 if f.symmetric else 4),
    }


def awq_scales(act_mean_abs: np.ndarray, alpha: float) -> np.ndarray:
    """Per-input-channel scale s = mean|x|^alpha, normalised so the scales have geometric mean 1 (AWQ's search)."""
    s = np.power(np.maximum(act_mean_abs, 1e-8), alpha)
    return s / np.exp(np.log(s).mean())


def awq_error(w: np.ndarray, x: np.ndarray, f: Format, alpha: float) -> float:
    """Output error of ``x @ w.T`` when w is quantized after scaling its columns by AWQ scales (inputs divided back).

    ``w`` is (out, in), ``x`` is (tokens, in). alpha = 0 is plain quantization.
    """
    s = awq_scales(np.abs(x).mean(axis=0), alpha)
    wq = roundtrip(w * s, f) / s
    ref = x @ w.T
    d = x @ wq.T - ref
    return float(np.sqrt((d**2).mean() / (ref**2).mean()))
