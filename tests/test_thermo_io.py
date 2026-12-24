import numpy as np
import pytest

from exochem.chemistry.thermo_io import continuity_report, read_chemkin_therm, read_nasa9_table

CS2 = """\
CS2(198)                C   1S   2     G   100.000  5000.000 1054.70      1
 5.41485001E+00 2.78033730E-03-1.31094930E-06 2.55965120E-10-1.82569043E-14    2
 1.22400249E+04-3.24447903E+00 2.94754209E+00 1.21377534E-02-1.46191640E-05    3
 8.66800143E-09-2.01220453E-12 1.27604770E+04 8.79024651E+00                   4
"""


def _pad(block):
    return "".join(l[:79].ljust(79) + l.rstrip()[-1] + "\n" for l in block.splitlines())


def _write(tmp_path, body, name="x.inp"):
    p = tmp_path / name
    p.write_text("THERM ALL\n   300.000  1000.000  5000.000\n" + body + "END\n")
    return p


def test_chemkin_range_order_and_breakpoint(tmp_path):
    t = read_chemkin_therm(_write(tmp_path, _pad(CS2)))["CS2(198)"]
    assert list(t.t_bounds) == [100.0, 1054.7, 5000.0]
    # the file lists the HIGH range first; the NASA object stores low first
    assert t.coeffs[0][2] == pytest.approx(2.94754209)
    assert t.coeffs[1][2] == pytest.approx(5.41485001)
    assert t.coeffs[0][7] == pytest.approx(1.27604770e4)      # b1 = a6
    assert t.coeffs[1][8] == pytest.approx(-3.24447903)       # b2 = a7
    assert not continuity_report({"CS2": t})


def test_chemkin_bad_record_number(tmp_path):
    bad = _pad(CS2).replace("    3\n", "    9\n")
    with pytest.raises(ValueError, match="malformed"):
        read_chemkin_therm(_write(tmp_path, bad))


def test_nasa9_table_shape_and_names(tmp_path):
    row = " ".join(["0"] * 2 + ["2.5"] + ["0"] * 6) * 1
    line = row + " " + row
    p = tmp_path / "t.txt"
    p.write_text(line + "\n" + line + "\n")
    th = read_nasa9_table(p, ["A", "B"])
    assert set(th) == {"A", "B"} and list(th["A"].t_bounds)[1] == 1000.0
    with pytest.raises(ValueError, match="species names"):
        read_nasa9_table(p, ["A"])
    p.write_text(line + "\n" + " ".join(["0"] * 17) + "\n")
    with pytest.raises(ValueError, match="expected 18"):
        read_nasa9_table(p, ["A", "B"])


def test_continuity_flags_a_typo(tmp_path):
    t = read_chemkin_therm(_write(tmp_path, _pad(CS2)))["CS2(198)"]
    t.coeffs[0][7] += 500.0                                    # corrupt b1 of the low range
    assert continuity_report({"CS2": t})[0][0] == "CS2"


def test_chemkin_four_elements_phase_letter_adjacent(tmp_path):
    rec = _pad("""\
NCOH(126)               C   1H   1N   1O   1G   100.000  5000.000  989.92      1
 5.41485001E+00 2.78033730E-03-1.31094930E-06 2.55965120E-10-1.82569043E-14    2
 1.22400249E+04-3.24447903E+00 2.94754209E+00 1.21377534E-02-1.46191640E-05    3
 8.66800143E-09-2.01220453E-12 1.27604770E+04 8.79024651E+00                   4
""")
    t = read_chemkin_therm(_write(tmp_path, rec))["NCOH(126)"]
    assert list(t.t_bounds) == [100.0, 989.92, 5000.0]
