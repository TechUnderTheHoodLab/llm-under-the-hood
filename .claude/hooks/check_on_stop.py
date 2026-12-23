"""Stop hook: before Claude finishes a turn, run the linter and the fast test suite (about 2 seconds).

If either fails, exit code 2 keeps Claude working until they pass. ``stop_hook_active`` prevents loops.
"""

from __future__ import annotations

import json
import subprocess
import sys


def run(cmd: list[str]) -> tuple[int, str]:
    """Run a command and return (exit code, last lines of its output)."""
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return r.returncode, "\n".join((r.stdout + r.stderr).strip().splitlines()[-25:])


def main() -> int:
    """Run ruff and pytest unless this stop was already triggered by this hook."""
    if json.load(sys.stdin).get("stop_hook_active"):
        return 0
    for cmd in (["uv", "run", "--quiet", "ruff", "check", "."], ["uv", "run", "--quiet", "pytest", "-q", "-x"]):
        code, out = run(cmd)
        if code != 0:
            print(f"`{' '.join(cmd[3:])}` failed — fix before finishing:\n{out}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
