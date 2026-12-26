import sys
import warnings

import pytest

from exochem.io.runlog import run_log


def test_log_copies_output_and_errors(tmp_path, capsys):
    path = tmp_path / "out" / "run.log"
    with pytest.raises(ValueError):
        with run_log(path):
            print("to the screen")
            print("to stderr", file=sys.stderr)
            raise ValueError("boom")
    text = path.read_text()
    assert "to the screen" in text and "to stderr" in text and "ValueError: boom" in text
    out = capsys.readouterr()
    assert "to the screen" in out.out and "to stderr" in out.err


def test_shell_redirection_to_the_log_is_not_doubled(tmp_path, monkeypatch):
    path = tmp_path / "run.log"
    with open(path, "w", buffering=1) as f:
        monkeypatch.setattr(sys, "stdout", f)
        with run_log(path):
            print("once")
    assert path.read_text() == "once\n"
