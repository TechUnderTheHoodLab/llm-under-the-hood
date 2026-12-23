"""Command line: ``llm-lab list | fetch-model | run <name>... | compare <name>``."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

from llm_lab import __version__, config
from llm_lab.experiments import EXPERIMENTS, load

# Keys that hold timings, versions or the environment: they differ between machines and are not compared.
IGNORED_KEYS = {"env", "step_ms", "step_ms_median", "tok_per_s"}


def cmd_list(_: argparse.Namespace) -> int:
    """Print every experiment with its summary, whether it needs the real model, and its rough run time."""
    print(f"{'name':6s} {'model':6s} {'time':8s} summary")
    for name, e in EXPERIMENTS.items():
        print(f"{name:6s} {'yes' if e.needs_model else 'no':6s} {e.runtime:8s} {e.summary}")
    return 0


def cmd_fetch(_: argparse.Namespace) -> int:
    """Download the pinned model (~1.2 GB, first time only) and print its size."""
    from llm_lab import model

    f = model.facts(model.load())
    print(f"{f['model']}: {f['parameters']:,} parameters, {f['file_bytes'] / 1e9:.2f} GB on disk")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Run the named experiments one after another (never in parallel) and save each result to ``runs/``."""
    names = list(EXPERIMENTS) if args.names == ["all"] else args.names
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        print(f"unknown experiment(s): {', '.join(unknown)}. Try `llm-lab list`.", file=sys.stderr)
        return 2
    for name in names:
        if EXPERIMENTS[name].needs_model and importlib.util.find_spec("torch") is None:
            print(f"{name} needs the real model: run `uv sync --extra model` first.", file=sys.stderr)
            return 2
        print(f"=== {name}: {EXPERIMENTS[name].summary}", flush=True)
        t = time.perf_counter()
        result = load(name).run()
        path = config.save_result(name, result)
        print(f"=== {name} done in {time.perf_counter() - t:.1f} s → {path}", flush=True)
    return 0


def _diff(a: Any, b: Any, path: str, out: list[str], ignore: set[str]) -> None:
    """Collect paths where two JSON values differ, skipping keys in ``ignore`` (timings, versions)."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in ignore or "embed_s" in k or k.endswith(("_ms", "_s", "ms_median")):
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'published' if k in a else 'new run'}")
            else:
                _diff(a[k], b[k], f"{path}/{k}", out, ignore)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{i}]", out, ignore)
    elif a != b:
        out.append(f"{path}: published {json.dumps(a)[:80]} vs new {json.dumps(b)[:80]}")


def cmd_compare(args: argparse.Namespace) -> int:
    """Compare ``runs/<name>.json`` with ``results/<name>.json``, ignoring timings and environment."""
    new_path, pub_path = config.RUNS_DIR / f"{args.name}.json", Path(args.results) / f"{args.name}.json"
    for path, hint in ((new_path, f"run `llm-lab run {args.name}` first"), (pub_path, "no published result")):
        if not path.is_file():
            print(f"{path} not found: {hint}.", file=sys.stderr)
            return 2
    new = json.loads(new_path.read_text(encoding="utf-8"))
    pub = json.loads(pub_path.read_text(encoding="utf-8"))
    out: list[str] = []
    _diff(pub, new, "", out, IGNORED_KEYS)
    print("\n".join(out) if out else f"{args.name}: identical to the published result (timings ignored)")
    return 1 if out else 0


def utf8_console() -> None:
    """Make stdout/stderr UTF-8 so results with →, ≈, × print on Windows consoles (cp1252 by default)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to a sub-command."""
    utf8_console()
    p = argparse.ArgumentParser(prog="llm-lab", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list experiments").set_defaults(fn=cmd_list)
    sub.add_parser("fetch-model", help="download the model (~1.2 GB, needs `uv sync --extra model`)").set_defaults(
        fn=cmd_fetch
    )
    r = sub.add_parser("run", help="run experiments, e.g. `run p1 p2` or `run all`")
    r.add_argument("names", nargs="+")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare", help="compare a new run with the published result")
    c.add_argument("name")
    c.add_argument("--results", default=str(config.ROOT / "results"), help="folder with published results")
    c.set_defaults(fn=cmd_compare)
    args = p.parse_args(argv)
    return args.fn(args)
