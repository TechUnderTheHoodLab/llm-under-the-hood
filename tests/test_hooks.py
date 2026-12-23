"""The Claude Code guard hooks keep owner-only files out of the AI's reach and allow normal work."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOKS = ROOT / ".claude" / "hooks"


def run_hook(name: str, tool_input: dict[str, str]) -> int:
    """Run one hook with a fake tool call on stdin, as Claude Code does, and return its exit code."""
    result = subprocess.run(
        [sys.executable, str(HOOKS / name)],
        input=json.dumps({"cwd": str(ROOT), "tool_input": tool_input}),
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, "CLAUDE_PROJECT_DIR": str(ROOT)},
    )
    return result.returncode


@pytest.mark.parametrize(
    "rel",
    [
        ".gitignore",
        ".gitattributes",
        ".env.example",
        "LICENSE",
        ".github/workflows/ci.yml",
        ".claude/settings.json",
        ".claude/settings.local.json",
        ".claude/hooks/guard_paths.py",
        ".claude/private-patterns.local",
        ".claude/skills/public-safety-check/SKILL.md",
        "results/README.md",
    ],
)
def test_edit_blocked(rel: str) -> None:
    assert run_hook("guard_paths.py", {"file_path": str(ROOT / rel)}) == 2


@pytest.mark.parametrize("rel", ["README.md", "CLAUDE.md", "docs/ARCHITECTURE.md", "tests/test_x.py"])
def test_edit_allowed(rel: str) -> None:
    assert run_hook("guard_paths.py", {"file_path": str(ROOT / rel)}) == 0


@pytest.mark.parametrize(
    "cmd",
    [
        "sed -i '' 's/a/b/' .gitignore",
        "echo x >> .env.example",
        "rm -rf .claude/hooks",
        "cp /tmp/x .claude/settings.json",
        "git checkout -- LICENSE",
        "python -c \"open('.github/workflows/ci.yml','w')\"",
        "git config user.name someone",
        "git commit --author='a <b@c>' -m x",
        "git update-index --skip-worktree README.md",
    ],
)
def test_bash_blocked(cmd: str) -> None:
    assert run_hook("guard_bash.py", {"command": cmd}) == 2


@pytest.mark.parametrize(
    "cmd",
    [
        "cat .gitignore",
        "git add .gitignore",
        "git diff .claude/settings.json 2>&1",
        "grep -f .claude/private-patterns.local -r src 2>/dev/null",
        "uv run pytest -q",
    ],
)
def test_bash_allowed(cmd: str) -> None:
    assert run_hook("guard_bash.py", {"command": cmd}) == 0
