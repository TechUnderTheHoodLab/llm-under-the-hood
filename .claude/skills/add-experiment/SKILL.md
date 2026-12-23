---
name: add-experiment
description: Add a new measured experiment (a new video part or a new measurement) to llm-lab, following the repo's layering, registry, result and test conventions.
---

# Add an experiment

1. **Decide the inputs.** Sample texts and prompts go in `texts.py`, never inside the experiment.
   New models or tokenizers go in `config.py` with a pinned revision.
2. **Put reusable logic in the shared layer first** (`bpe.py`, `tokzoo.py`, `model.py`) with a unit test in
   `tests/` that needs no model download.
3. **Create `src/llm_lab/experiments/<name>.py`:**
   - module docstring listing each measurement (a, b, c …) in one line each;
   - `def run() -> dict:` that prints a short human summary and *returns* the data (no file writes);
   - first key `"env": config.env_info("torch", ...)`;
   - greedy decoding or fixed seeds (`torch.manual_seed(0)`) for anything random;
   - `thermal.cool(REST)` between heavy model passes.
4. **Register it** in `experiments/__init__.py` (`EXPERIMENTS`), with `needs_model` and a rough runtime.
5. **Run it once**: `uv run llm-lab run <name>`; check `runs/<name>.json`.
6. **Publish only when the user says so**: copy `runs/<name>.json` to `results/` by hand (the hook blocks
   AI edits there) and add a line to `results/README.md`.
7. `uv run ruff check . && uv run pytest -q` must pass (the Stop hook enforces it).
8. **No personal identifiers** in anything you add (README line, docstrings, notes): never the machine model or the author's name/email. Timings are described as "a laptop CPU (ARM, 4 threads, 24 GB RAM, no GPU)".
9. **Check that the facts are current (it is December 2026).** AI tools and models change fast. Before writing an
   experiment or a README claim, check the latest versions of the libraries and models it uses (skill
   `upgrade-dependencies`) and look up any "latest / largest / state of the art" claim on the web instead of relying
   on memory. Older or small models are fine for teaching, but label them: say they are chosen to show how things
   work (small, open, runs on a laptop), not because they are the newest. Never describe an older model (for example
   GPT-4) as the current or largest one.
