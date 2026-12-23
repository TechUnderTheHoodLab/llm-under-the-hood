---
name: reproduce-results
description: Rerun llm-lab experiments and verify that the numbers still match the published results in results/ (timings ignored). Use after refactors, dependency upgrades or on a new machine.
---

# Reproduce the published results

1. `uv sync --extra model` (exact versions from `uv.lock`; drop `--extra model` if you only need p2).
2. If any chosen experiment has `model = yes` in `uv run llm-lab list`, run `uv run llm-lab fetch-model` once.
3. Run experiments **one at a time** (they are CPU-heavy): `uv run llm-lab run p2` (seconds), then `p1`.
4. For each: `uv run llm-lab compare <name>`. Exit code 0 = identical apart from timings.
5. Report differences honestly. Expected sources of drift: a different `torch`, `transformers`, `tokenizers`
   or `tiktoken` version (see each result's `env`), or a different CPU changing the last digit of a
   probability. Never "fix" a difference by editing `results/`.
