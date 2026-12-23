"""Part 6 · Dedup with planted copies.

The pinned TinyStories validation file has no exact or near duplicates, so recall cannot be shown on it.
We plant copies whose truth we know (exact, and near copies with 2-30 % of words swapped) and measure
what MinHash + banding catches, next to the theory curve 1 - (1 - J^r)^b.
"""

from __future__ import annotations

from typing import Any

from llm_lab import config, pretrain


def run() -> dict[str, Any]:
    """Plant duplicates in 2,000 real stories and measure what MinHash finds."""
    stories = pretrain.corpus()
    out: dict[str, Any] = {"env": config.env_info("numpy"), **pretrain.planted_dedup(stories)}
    for r in out["by_rate"]:
        print(
            f"  edit {r['edit_rate']:.0%}: J {r['jaccard_mean']:.2f}, candidate {r['candidate_share']:.0%} "
            f"(theory {r['theory_candidate']:.0%}), removed {r['removed_share']:.0%}"
        )
    print(f"  {out['candidate_pairs']} candidate pairs of {out['all_pairs']:,}; false removed {out['false_removed']}")
    return out
