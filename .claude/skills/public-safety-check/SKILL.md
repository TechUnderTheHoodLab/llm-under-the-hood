---
name: public-safety-check
description: Before any commit, push, release or making this repo public, scan the tree AND the unpushed history for secrets (API keys, tokens, SSH/private keys), local paths, machine/host details and personal identifiers. Use also when adding files, results, logs, screenshots or notebooks.
---

# Public safety check

This repo is public. Anything committed is copied, cached and indexed, so deleting it later is not enough:
a leaked key must be **revoked first**, then removed from history.

## 1. What must never be committed

| Category | Examples | Where it hides |
|---|---|---|
| Secrets | API keys (`sk-…`, `sk-ant-…`, `hf_…`, `ghp_…`, `github_pat_…`, `AKIA…`, `AIza…`, `xox…-`), passwords, tokens, cookies, DSNs with a password | `.env`, notebooks, test fixtures, logs, `results/*.json`, shell history pasted into docs |
| Keys and credentials | `id_rsa`, `id_ed25519`, `*.pem`, `*.key`, `*.p12`, `known_hosts`, `~/.ssh/config`, `.netrc`, `credentials.json`, `-----BEGIN … PRIVATE KEY-----`, `ssh-ed25519 AAAA…` | copied configs, Docker/CI files, MCP server configs |
| Local paths | `/Users/<name>/…`, `/home/<name>/…`, `C:\Users\<name>\…`, absolute cache paths (`~/.cache/huggingface/…` expanded) | tracebacks, logs, `results/*.json`, docs, screenshots |
| Machine and network | machine model, hostname (goes in the private patterns file), serial numbers, private/public IPs, MAC addresses, Wi-Fi names, `platform.node()`, `whoami`, full `env` dumps | `env` blocks in results, logs, terminal screenshots |
| Personal identity | real name, personal email, employer or client names, own product names | git author, LICENSE, pyproject.toml, comments, examples |

Describe the test machine only generically: **"a laptop CPU (ARM, 4 threads, 24 GB RAM, no GPU)"**.
The `env` block of a result may hold library versions, CPU architecture (`arm64`) and thread count; nothing else.
Git author: `Tech Under the Hood <196398543+techunderthehood-dev@users.noreply.github.com>` (check `git config user.name` / `user.email`).

## 2. Personal patterns live outside git

Personal words to search for (names, email, hostname, own project and employer names, machine model) are
kept in `.claude/private-patterns.local`, one extended regex per line. It is gitignored: writing those words
into a tracked file would publish them. If the file is missing, ask the user to create it; never guess
or write the words into a tracked file.

## 3. Run the scan

```bash
SECRETS='sk-[A-Za-z0-9_-]{20,}|sk-ant-|hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[abprs]-|BEGIN [A-Z ]*PRIVATE KEY|ssh-(rsa|ed25519|ecdsa)[^ ]* AAAA|password *[:=] *[^ ]{6,}'
LOCAL='/Users/[A-Za-z]|/home/[a-z]|[A-Z]:\\\\Users\\\\|\b(192\.168|10\.[0-9]+|172\.(1[6-9]|2[0-9]|3[01]))\.[0-9]+\.[0-9]+\b|([0-9a-f]{2}:){5}[0-9a-f]{2}'
# 1) tracked and new (untracked, not ignored) files now
SELF=':!.claude/skills/public-safety-check'   # this file lists the patterns on purpose
git grep --untracked -nIE "$SECRETS|$LOCAL" -- . "$SELF"
git grep --untracked -nIiE -f .claude/private-patterns.local -- . "$SELF"
# 2) every commit not yet pushed (history matters, not only HEAD)
git log -p origin/main..HEAD | grep -nE "$SECRETS|$LOCAL"
git log -p origin/main..HEAD | grep -niE -f .claude/private-patterns.local
git log --format='%an <%ae> | %cn <%ce>' origin/main..HEAD | sort -u
# 3) files that should never be tracked
git ls-files | grep -iE '(^|/)\.env$|\.pem$|\.key$|\.p12$|id_rsa|id_ed25519|known_hosts|\.netrc|credentials|settings\.local'
```

Every command must print nothing (in `git log -p`, hits inside this skill file are expected; anything else is not) (the author line must be the noreply identity above). Example addresses such
as `@example.com` or fictional `@acme.com` in demo data are fine. If `gitleaks` is installed, also run
`gitleaks detect --redact`; do not install it just for this.

## 4. Before results, logs or screenshots go in

- Results JSON: no absolute paths, hostnames or user names; paths are repo-relative.
- Logs and tracebacks pasted into docs: replace the home directory with `~` or a repo-relative path.
- Screenshots and terminal recordings: neutral prompt (`$`), no user@host, no window titles with paths,
  no browser tabs, no notifications.

## 5. `.gitignore` must cover

`.env`, `.env.*` (except `.env.example` with placeholder values only), `.claude/settings.local.json`,
`CLAUDE.local.md`, `.claude/skills/*-local/`,
`.claude/private-patterns.local`, `*.pem`, `*.key`, `*.p12`, `id_rsa*`, `id_ed25519*`, `.netrc`, `data/`,
`.cache/`, `runs/`, `.venv/`.

## 6. If something leaked

1. **Revoke or rotate the key first** (provider console); assume it is already copied.
2. Rewrite history to remove it (`git filter-branch` or `git filter-repo`), force-push with
   `--force-with-lease`, delete local backup refs.
3. Old commit pages stay reachable by SHA on GitHub until GitHub's cleanup: ask GitHub Support to purge
   cached views. Tell the user what leaked, since when, and what was rotated.

Push only when the user asks.
