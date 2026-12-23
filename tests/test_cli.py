import io
import sys

from llm_lab import cli, config


def test_list_on_a_cp1252_console(monkeypatch):
    """Windows consoles default to cp1252; printing must switch them to UTF-8 instead of crashing."""
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    assert cli.main(["list"]) == 0
    assert sys.stdout.encoding.lower().replace("-", "") == "utf8"


def test_compare_missing_run_is_a_clean_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    assert cli.main(["compare", "p2"]) == 2
    assert "run `llm-lab run p2` first" in capsys.readouterr().err


def test_unknown_experiment(capsys):
    assert cli.main(["run", "p99"]) == 2
    assert "unknown experiment" in capsys.readouterr().err
