# CLAUDE.md — rules for AI coding assistants in this repo

This repo holds the measured experiments behind the "LLMs Explained" video series. Every number
in `results/` appeared on screen, so **reproducibility beats cleverness**. Read `docs/ARCHITECTURE.md` first.

## Commands (uv only)

```bash
uv sync                                  # create .venv from uv.lock (Python 3.14), no PyTorch
uv sync --extra model                    # + PyTorch and transformers for the real model (p1 and later)
uv run ruff format . && uv run ruff check .
uv run pytest -q                         # fast suite, no model downloads, < 1 s
uv run llm-lab list                  # experiments
uv run llm-lab fetch-model                # download Qwen3-0.6B-Base once (~1.2 GB)
uv run llm-lab run p1                    # writes runs/p1.json
uv run llm-lab compare p1                # diff runs/ vs results/, timings ignored
uv add <pkg>  /  uv add --dev <pkg>      # never pip, poetry or conda
```

## Architecture rules (enforced by `tests/test_architecture.py`)

1. Layers, low to high: `config` → `texts`, `thermal`, `bpe`, `toy`, `weights` → `tokzoo`, `model` → `experiments` → `cli`.
   Import only from your own layer or below.
2. One experiment = one module in `experiments/` exposing `run() -> dict`, registered in
   `experiments/__init__.py`. Experiments do not import each other.
3. Experiments return data; only `cli.py` writes files (`config.save_result`). No hard-coded paths:
   use `config.HF_CACHE`, `config.RUNS_DIR` (overridable by env vars).
4. Model names, pinned revisions, tokenizer list and thread count live in `config.py` only.
5. Reusable logic (BPE, a tokenizer wrapper, a model helper) goes in the shared layer, with a unit test.

## Reproducibility rules

- **Never change an algorithm silently.** The pinned model revision, the sample texts in `texts.py`, prompts,
  greedy decoding and BPE tie-breaking define the published numbers. If you must change one, rerun the affected
  experiments, `compare` them, and say what moved.
- `results/` is read-only for AI (a hook blocks edits). New runs go to `runs/`.
- Never commit `data/`, `.cache/`, `runs/`, media files or secrets (`.gitignore` and hooks enforce this).
- Heavy runs one at a time; on a laptop that throttles keep `thermal.cool()` between model passes.

## Code style

- Python 3.14, type hints everywhere, `from __future__ import annotations`.
- Every module, class and function has an English docstring saying *what* and, when not obvious, *why*.
  Comments explain intent, not syntax.
- ruff (line length 120) is the single formatter/linter; a hook runs it after every edit.
- Prefer small pure functions over classes; torch/numpy over Python loops for vector maths.
- Cross-platform: `pathlib` for paths, `encoding="utf-8"` on every text read/write, `sys.executable` for
  subprocesses, no shell-only tools in code or hooks. CI runs on Linux, macOS and Windows.

## Configuration

- Settings come from environment variables, optionally from `.env` (see `.env.example`). Add every new
  variable to `config.py`, to `.env.example` (commented, with its default) and to the README table.
- Never put secrets in `.env.example`; the lab needs none.

## Code map

- Start from `docs/ARCHITECTURE.md`. If `graphify-out/GRAPH_REPORT.md` exists (optional, local only), read
  it before searching files for architecture questions. Never commit `graphify-out/`.

## Content rules

- Public repo: no personal data, no employer or client names, no API keys.
- No secrets and no personal identifiers anywhere public (README, docs, results, code comments, logs,
  screenshots, commit metadata): no API keys, tokens, SSH or private keys, no local paths (`/Users/...`),
  hostnames, IPs, no real name or personal email, no machine model. Describe the test machine only
  generically: "a laptop CPU (ARM, 4 threads, 24 GB RAM, no GPU)". Authors are
  `Tech Under the Hood <196398543+techunderthehood-dev@users.noreply.github.com>` (git config, LICENSE, pyproject.toml).
  **Run the `public-safety-check` skill before every commit and push**; personal words to search for live in
  the gitignored `.claude/private-patterns.local`, never in a tracked file.
- Data must be redistributable: models and tokenizers are downloaded at run time from their official
  Hugging Face repos (pinned revisions); sample texts in `texts.py` were written for this lab.

## Owner-only files

Only the repo owner edits these by hand, because they decide what is ignored, published, run in CI or allowed to
the AI: `.gitignore`, `.gitattributes`, `.env.example`, `LICENSE`, `.github/`, `.claude/settings.json`,
`.claude/settings.local.json`, `.claude/hooks/`, `.claude/private-patterns.local` and the `public-safety-check`
skill. `permissions.deny` and both guard hooks block AI edits to them, including shell writes; reading is fine.
If one needs a change, show the user the exact diff. `CLAUDE.md`, `AGENTS.md`, other skills and `pyproject.toml`
are `permissions.ask`: the user approves each edit. Git author identity (`git config user.*`, `--author`) is
the owner's too.

## Hooks in `.claude/settings.json`

| Event | Script | Effect |
|---|---|---|
| PreToolUse Edit/Write | `guard_paths.py` | blocks edits to owner-only files, `results/`, `.cache/`, `.venv/`, `uv.lock`, secrets, media |
| PreToolUse Bash | `guard_bash.py` | blocks `pip install`, other package managers, `git push`, deleting tracked folders, shell writes to owner-only files, changing the git author |
| PostToolUse Edit/Write | `ruff_after_edit.py` | `ruff format` + `ruff check --fix`; reports what is left |
| Stop | `check_on_stop.py` | `ruff check` + `pytest -q`; the turn cannot end red |

## Skills in `.claude/skills/`

- `add-experiment` — add a new measured experiment the house way.
- `reproduce-results` — rerun experiments and prove they still match `results/`.
- `upgrade-dependencies` — bump packages with uv and check that numbers did not move.
- `public-safety-check` — scan tree and unpushed history for keys, local paths, machine and personal data before any commit or push.

Personal notes go in `CLAUDE.local.md` and personal skills in `.claude/skills/<name>-local/`; both are gitignored.
Never put personal workflow, other projects or machine details in a tracked skill.
