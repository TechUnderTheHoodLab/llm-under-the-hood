"""Enforce the layering described in docs/ARCHITECTURE.md by reading import statements."""

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "llm_lab"
LAYER = {  # lower number = lower layer; a module may import only from its own layer or below
    "config": 0,
    "texts": 1,
    "thermal": 1,
    "bpe": 1,
    "toy": 1,
    "weights": 1,
    "tokjson": 1,
    "sampling": 1,
    "quant": 1,
    "kernels": 1,
    "sft": 1,
    "grpo": 1,
    "media": 1,
    "efficient": 2,
    "pretrain": 2,
    "infer": 2,
    "tokzoo": 2,
    "model": 2,
    "block": 2,
    "finetune": 2,
    "context": 2,
    "experiments": 4,
    "cli": 5,
    "__init__": 0,
    "__main__": 5,
}


def layer_of(module: str) -> int:
    return LAYER[module.split(".")[0]]


def imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("llm_lab"):
            names = [node.module] if node.module != "llm_lab" else [f"llm_lab.{a.name}" for a in node.names]
            out += [n.removeprefix("llm_lab.") for n in names]
        elif isinstance(node, ast.Import):
            out += [a.name.removeprefix("llm_lab.") for a in node.names if a.name.startswith("llm_lab.")]
    return out


def test_every_top_level_module_has_a_layer():
    tops = {p.stem for p in PKG.glob("*.py")} | {p.name for p in PKG.iterdir() if (p / "__init__.py").exists()}
    assert tops <= set(LAYER), tops - set(LAYER)


def test_no_upward_imports():
    bad = []
    for path in PKG.rglob("*.py"):
        me = path.relative_to(PKG).with_suffix("").as_posix().replace("/", ".")
        for dep in imports(path):
            if dep in ("__version__",):
                continue
            if layer_of(dep) > layer_of(me):
                bad.append(f"{me} -> {dep}")
    assert not bad, bad


def test_experiments_do_not_import_each_other():
    for path in (PKG / "experiments").glob("*.py"):
        for dep in imports(path):
            assert not dep.startswith("experiments."), f"{path.stem} -> {dep}"
