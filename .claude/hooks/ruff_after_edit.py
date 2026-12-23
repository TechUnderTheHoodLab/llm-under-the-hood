"""PostToolUse hook: format and lint a Python file right after Claude edits it.

Runs ``ruff format`` and ``ruff check --fix`` through uv. Problems ruff cannot fix are sent back to Claude
(exit code 2) so they are fixed in the same turn.
"""

from __future__ import annotations

import json
import subprocess
import sys


def main() -> int:
    """Format and lint the edited file if it is Python."""
    path = json.load(sys.stdin).get("tool_input", {}).get("file_path") or ""
    if not path.endswith(".py"):
        return 0
    subprocess.run(["uv", "run", "--quiet", "ruff", "format", "--quiet", path], check=False)
    r = subprocess.run(
        ["uv", "run", "--quiet", "ruff", "check", "--fix", "--quiet", "--output-format", "concise", path],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode != 0:
        print(f"ruff found problems it could not fix:\n{r.stdout}{r.stderr}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
