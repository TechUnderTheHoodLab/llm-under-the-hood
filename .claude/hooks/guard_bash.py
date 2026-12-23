"""PreToolUse hook for Bash: keep package management on uv and stop risky git commands.

Exit code 2 blocks the command and tells Claude why.
"""

from __future__ import annotations

import json
import re
import sys

RULES = [
    (r"(^|[\s;&|])(python3? -m )?pip3? install\b", "Use `uv add <pkg>` (or `uv add --dev <pkg>`), not pip."),
    (r"(^|[\s;&|])(poetry|pipenv|conda) ", "This repo uses uv only."),
    (r"git push\b.*(--force\b|-f\b)", "Force-push is not allowed; ask the user."),
    (r"git push\b", "Pushing is the user's decision: ask before pushing."),
    (r"rm -rf? +(results|src|tests)\b", "Refusing to delete tracked folders."),
    (r"git config\b.*\buser\.", "The commit author identity is set by the repo owner only."),
    (r"git commit\b.*--author\b", "Commits use the configured author; never override it."),
    (r"git update-index\b.*--(assume-unchanged|skip-worktree)", "Hiding changes from git is not allowed."),
]
# Owner-only files (same list as guard_paths.py) and shell commands that would change them.
PROTECTED = (
    r"\.gitignore|\.gitattributes|\.env\.example|\bLICENSE\b|\.github/|"
    r"\.claude/(settings(\.local)?\.json|hooks\b|private-patterns\.local|skills/public-safety-check)"
)
WRITES = (
    r">|\btee\b|\b(sed|perl)\b[^|;&]*\s-i|\b(rm|mv|cp|truncate|chmod|ln|touch|dd)\b|"
    r"\bgit\s+(rm|mv|checkout|restore|reset|stash)\b|write_text|write_bytes|open\(|unlink\(|os\.remove|shutil\."
)
HARMLESS = r"\d?>&\d|\d?>\s*/dev/null"  # 2>&1 and 2>/dev/null only redirect output


def main() -> int:
    """Match the command against the rules."""
    cmd = json.load(sys.stdin).get("tool_input", {}).get("command", "")
    for pattern, why in RULES:
        if re.search(pattern, cmd):
            print(f"Blocked: {why}", file=sys.stderr)
            return 2
    if re.search(PROTECTED, cmd) and re.search(WRITES, re.sub(HARMLESS, "", cmd)):
        print(
            "Blocked: this command may change an owner-only file (.gitignore, .gitattributes, .env.example, LICENSE, "
            ".github/, .claude/settings*.json, .claude/hooks/, .claude/private-patterns.local, the "
            "public-safety-check skill). Show the user the change instead; reading them is fine.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
