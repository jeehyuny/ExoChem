"""The run outcome at the end of Convergence.dat, and reading it back."""
from types import SimpleNamespace

from exochem.io.output import write_status
from exochem.sensitivity import has_converged_result


def test_status_is_appended_and_read(tmp_path):
    conc = tmp_path / "Concentration.dat"
    conc.write_text("x\n")
    cfg = SimpleNamespace(out_dir=tmp_path, concentration_file=conc, paths=SimpleNamespace(restart_file=""))
    log = tmp_path / "Convergence.dat"
    log.write_text("# header\n")
    assert not has_converged_result(cfg)

    result = SimpleNamespace(status="converged", time=1.058131e15, history=SimpleNamespace(variation=[3.518586e-21]))
    write_status(result, log, wall_s=4985.0)
    assert log.read_text().splitlines()[1:] == [
        "# converged",
        "# Variation is 3.518586e-21 and Duration is 1.058131e+15",
        "# Wall time is 1:23:05 (h:mm:ss), 4985.0 s",
    ]
    assert has_converged_result(cfg)

    log.write_text("# header\n")                       # a new run rewrote the log and has not finished
    assert not has_converged_result(cfg)


def test_old_status_file_still_works(tmp_path):
    conc = tmp_path / "Concentration.dat"
    conc.write_text("x\n")
    cfg = SimpleNamespace(out_dir=tmp_path, concentration_file=conc, paths=SimpleNamespace(restart_file=""))
    (tmp_path / "ChemStatus.dat").write_text("converged\nVariation is 1e-21 and Duration is 1e15\n")
    assert has_converged_result(cfg)
