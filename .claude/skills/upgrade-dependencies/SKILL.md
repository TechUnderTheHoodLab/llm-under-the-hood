---
name: upgrade-dependencies
description: Upgrade Python dependencies of llm-lab with uv, verify the latest versions, and check that published numbers did not change.
---

# Upgrade dependencies

1. See what is outdated: `uv tree --outdated --depth 1`.
2. Upgrade one package at a time: `uv lock --upgrade-package <name>` then `uv sync --extra model`.
   Raise the lower bound in `pyproject.toml` with `uv add "<name>>=<new>"` when the code needs the new version.
   `tokenizers` is capped below 0.24 because `transformers` 5.27 requires 0.23.x; lift the cap only when
   `transformers` allows it.
3. `uv run ruff check . && uv run pytest -q`.
4. Run and compare `p2` (see the `reproduce-results` skill). For `torch` or `transformers` upgrades also run `p1`.
5. If numbers move, do not commit silently: tell the user which values moved and by how much.
6. Commit `pyproject.toml` and `uv.lock` together.
