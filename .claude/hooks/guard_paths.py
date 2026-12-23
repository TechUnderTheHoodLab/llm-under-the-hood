"""PreToolUse hook: refuse edits to published results, downloaded data, caches, the lock file, secrets and media.

Claude Code sends the tool call as JSON on stdin. Exit code 2 blocks the call and shows stderr to Claude.
Written in Python (not shell) so it runs the same on Linux, macOS and Windows.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import PurePath

RULES = [
    (
        ("results",),
        "results/ holds the published numbers from the videos. Write new runs to runs/ and compare with "
        "`uv run llm-lab compare <name>`; change results/ only when the user asks to republish.",
    ),
    ((".cache",), ".cache/ holds downloaded models and tokenizers; delete files instead of editing them."),
    ((".venv",), ".venv/ is managed by uv; use `uv add` / `uv sync`."),
]
FILES = {"uv.lock": "uv.lock is generated: run `uv add`, `uv remove` or `uv lock --upgrade-package <name>`."}
# Files only the repo owner edits by hand: they decide what is ignored, published, run in CI or allowed to the AI.
PROTECTED = (
    (".gitignore",),
    (".gitattributes",),
    (".env.example",),
    ("license",),
    (".github",),
    (".claude", "settings.json"),
    (".claude", "settings.local.json"),
    (".claude", "hooks"),
    (".claude", "private-patterns.local"),
    (".claude", "skills", "public-safety-check"),
)
PROTECTED_WHY = (
    "is protected: only the repo owner edits it by hand (it controls what is ignored, published, run in CI "
    "or allowed to the AI). Show the user the change you suggest instead of making it."
)
SUFFIXES = {".env", ".wav", ".mp3", ".mp4", ".m4a", ".pem", ".key"}


def main() -> int:
    """Check the target path of an Edit/Write call against the rules."""
    data = json.load(sys.stdin)
    path = data.get("tool_input", {}).get("file_path") or ""
    if not path:
        return 0
    root = PurePath(os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or ".")
    p = PurePath(os.path.normpath(path))
    try:
        rel = p.relative_to(root)
    except ValueError:
        rel = p
    parts = rel.parts
    lower = tuple(part.lower() for part in parts)  # macOS and Windows file systems ignore case
    for prefix in PROTECTED:
        if lower[: len(prefix)] == prefix:
            print(f"Blocked: {'/'.join(parts)} {PROTECTED_WHY}", file=sys.stderr)
            return 2
    for prefix, why in RULES:
        if parts[: len(prefix)] == prefix:
            print(f"Blocked: {why}", file=sys.stderr)
            return 2
    if rel.name in FILES:
        print(f"Blocked: {FILES[rel.name]}", file=sys.stderr)
        return 2
    if rel.name != ".env.example" and (rel.suffix.lower() in SUFFIXES or rel.name.startswith(".env")):
        print("Blocked: secrets and media files never belong in this repository.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
