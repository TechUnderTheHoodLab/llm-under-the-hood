"""Count the tokens an image, a video or a stretch of audio becomes, from the numbers in real preprocessor configs.

Pure arithmetic: patch size and merge size (vision), sampling rate and hop length (audio). The experiment reads the
configs from Hugging Face and passes the numbers in, so what is printed matches what the processors do.
"""

from __future__ import annotations

import math
from typing import Any


def image_tokens(width: int, height: int, patch: int, merge: int) -> dict[str, Any]:
    """Vision-encoder patches and the tokens the LLM sees after merging ``merge × merge`` patches into one."""
    unit = patch * merge
    w, h = math.ceil(width / unit) * unit, math.ceil(height / unit) * unit  # processors resize to a multiple
    patches = (w // patch) * (h // patch)
    return {"width": w, "height": h, "patch": patch, "merge": merge, "patches": patches, "tokens": patches // merge**2}


def video_tokens(
    seconds: float, fps: float, width: int, height: int, patch: int, merge: int, temporal: int
) -> dict[str, Any]:
    """Frames sampled at ``fps``, grouped ``temporal`` at a time, each group costing one image's worth of tokens."""
    frames = max(temporal, round(seconds * fps))
    groups = math.ceil(frames / temporal)
    per = image_tokens(width, height, patch, merge)["tokens"]
    return {
        "seconds": seconds,
        "fps": fps,
        "frames": frames,
        "groups": groups,
        "tokens_per_group": per,
        "tokens": groups * per,
    }


def audio_tokens(seconds: float, sampling_rate: int, hop_length: int, downsample: int) -> dict[str, Any]:
    """Mel frames (one per ``hop_length`` samples), then the encoder's stride ``downsample`` → tokens."""
    samples = int(seconds * sampling_rate)
    frames = samples // hop_length
    return {
        "seconds": seconds,
        "samples": samples,
        "mel_frames": frames,
        "tokens": frames // downsample,
        "tokens_per_second": sampling_rate / hop_length / downsample,
    }
