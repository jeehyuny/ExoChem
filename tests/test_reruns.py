"""The sensitivity re-runs are saved one by one and reused after an interruption."""
import pytest

from exochem import sensitivity
from exochem.config import Config, Solver


def _jobs(labels, x_base=1.0e-6):
    cfg = Config()
    cfg.solver = Solver(tol=1.0e-16)
    return [(cfg, label, 0.1, 3, 1000.0, x_base) for label in labels]


def test_interrupted_analysis_continues(tmp_path, monkeypatch):
    path, ran = tmp_path / "reruns.jsonl", []

    def fake(args):
        if args[1] == "R3" and not ran.count("R3"):
            ran.append("R3")
            raise KeyboardInterrupt
        ran.append(args[1])
        return args[1], 0.5, True

    monkeypatch.setattr(sensitivity, "_perturbed_run", fake)
    with pytest.raises(KeyboardInterrupt):
        sensitivity._rerun_all(_jobs(["R1", "R2", "R3"]), 1, path, log=lambda *_: None)
    ran_before = len(ran)
    with open(path, "a") as f:
        f.write('{"key": "cut o')                       # a line cut off by the stop

    results = sensitivity._rerun_all(_jobs(["R1", "R2", "R3"]), 1, path, log=lambda *_: None)
    assert ran[ran_before:] == ["R3"]
    assert sorted(r[0] for r in results) == ["R1", "R2", "R3"]
    assert len(sensitivity._rerun_all(_jobs(["R1", "R2", "R3"]), 1, path, log=lambda *_: None)) == 3
    assert ran[ran_before:] == ["R3"]


def test_changed_baseline_is_run_again(tmp_path, monkeypatch):
    path, ran = tmp_path / "reruns.jsonl", []
    monkeypatch.setattr(sensitivity, "_perturbed_run", lambda a: (ran.append(a[1]) or a[1], 0.5, True))
    sensitivity._rerun_all(_jobs(["R1"]), 1, path, log=lambda *_: None)
    sensitivity._rerun_all(_jobs(["R1"], x_base=2.0e-6), 1, path, log=lambda *_: None)
    assert ran == ["R1", "R1"]
