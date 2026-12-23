"""Part 6 · config.json, budgets and memory only (sections a and b of p6_inside, about 10 s)."""

from __future__ import annotations

from typing import Any

from llm_lab import config
from llm_lab.experiments import p6_inside


def run() -> dict[str, Any]:
    """Walk the real config, list what a December 2026 config adds, and work out budgets and training memory."""
    return {"env": config.env_info("torch", "transformers"), **p6_inside.config_part()}
