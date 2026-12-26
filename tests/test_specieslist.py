"""The species list built from the mechanism files, and the equilibrium start computed from NASA thermo."""
from pathlib import Path

import numpy as np
import pytest

from exochem.chemistry.specieslist import build_species, write_species_list
from exochem.io.tables import load_species

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reaction"
pytestmark = pytest.mark.skipif(
    not ((DATA / "RMG" / "Yang_and_Hu_2024_Species.txt").exists() and (ROOT / "reaction" / "photolysis").exists()),
    reason="data files missing (the Library folder is not part of the repository, see README)")


@pytest.fixture(scope="module")
def species():
    return build_species(DATA / "RMG" / "Yang_and_Hu_2024_Species.txt", DATA / "manual" / "manual_species.txt", ROOT / "reaction" / "photolysis")


def test_positions_are_consecutive_and_key_species_present(species):
    pos = [n for _, n, _, _ in species]
    assert pos == list(range(1, len(species) + 1))                    # no gaps, no fixed numbers
    names = {n for n, *_ in species}
    assert {"H", "H2", "H2O", "CH4", "CO2", "N2", "He"} <= names


def test_every_source_contributes(species):
    src = {s: sum(1 for *_, x in species if x == s) for s in ("rmg", "manual", "photolysis")}
    assert src["rmg"] > 0 and src["manual"] > 0, src          # the photolysis files add species only if no YAML has them
    names = {n for n, *_ in species}
    assert {"CS2", "DMS", "HCS", "SO21"} <= names              # manual and photolysis-only species are in


def test_no_molecule_appears_twice(species):
    for i, (_, _, a, _) in enumerate(species):
        for _, _, b, _ in species[i + 1:]:
            assert not a.same_as(b, strict=True)


def test_written_list_is_all_solved_with_equilibrium_bottom(species, tmp_path):
    p = write_species_list(species, tmp_path / "Species.dat")
    t = load_species(p)
    assert len(t.name) == len(species)
    assert list(t.std) == list(range(1, len(species) + 1))
    assert set(t.kind) == {"X"} and set(t.lower_type) == {1}
    assert t.mass[t.name.index("CO2")] == pytest.approx(44.0095, abs=1e-3)


def test_equilibrium_start_obeys_the_law_of_mass_action(species, tmp_path):
    """CO + 3 H2 <=> CH4 + H2O at the solved composition: x_CH4 x_H2O / (x_CO x_H2^3) = exp(-dG0/RT) (P/P0)^2."""
    from exochem.chemistry.assemble import assemble, read_species_rows
    from exochem.equilibrium import ATM_TO_PA, equilibrium_mixing_ratios_assembled
    from exochem.chemistry.mechanism import P_STANDARD

    p = write_species_list(species, tmp_path / "Species.dat")
    asm = assemble(read_species_rows(p), DATA / "RMG" / "Yang_and_Hu_2024_Network.yaml", DATA / "RMG" / "Yang_and_Hu_2024_Species.txt",
                   DATA / "manual" / "manual.yaml", DATA / "manual" / "manual_species.txt", ROOT / "reaction" / "photolysis",
                   graphs={n: adj for _, n, adj, _ in species})
    atom = tmp_path / "atom.dat"
    ab = {"H": 0.920205, "He": 0.077263, "C": 0.000815, "N": 0.000195, "O": 0.001483, "S": 0.000039}
    atom.write_text("\n".join(f"{i}\t{e}\t{ab.get(e, 0.0)}" for i, e in enumerate(
        "H He C N O F Ne Na Mg Al Si P S Cl Ar K Ca Ti V Cr Mn Fe Ni".split())) + "\n")
    T, P = 900.0, 3.0e5
    nums, x = equilibrium_mixing_ratios_assembled(asm, atom, np.array([P]), np.array([T]))
    num = {n: i for i, n in enumerate(nums)}
    no = {name: n for name, n, *_ in species}                          # name -> column position
    g = lambda s: float(asm.thermo[no[s]].g_rt(T))
    dg = g("CH4") + g("H2O") - g("CO") - 3 * g("H2")                       # at P_STANDARD
    lhs = x[0, num[no["CH4"]]] * x[0, num[no["H2O"]]] / (x[0, num[no["CO"]]] * x[0, num[no["H2"]]] ** 3)
    assert lhs == pytest.approx(np.exp(-dg) * (P / P_STANDARD) ** 2, rel=2e-3)
    assert x.sum() == pytest.approx(1.0)


def _cfg(tmp_path):
    from exochem.config import Config
    c = Config()
    c.paths.data_root = str(ROOT)
    c.paths.rmg_species = "reaction/RMG/Yang_and_Hu_2024_Species.txt"
    c.paths.manual_species = "reaction/manual/manual_species.txt"
    c.paths.rmg_yaml = "reaction/RMG/Yang_and_Hu_2024_Network.yaml"
    c.paths.photolysis_dir = "reaction/photolysis"
    c.paths.out_dir = str(tmp_path / "out")
    return c


def test_species_list_is_written_once_and_then_used_as_edited(tmp_path):
    from exochem.chemistry.specieslist import ensure_species_list
    cfg = _cfg(tmp_path)
    path, graphs = ensure_species_list(cfg)
    assert path == tmp_path / "out" / "Species.dat" and graphs                    # written from the sources
    lines = path.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.split()[0] == "CS2")
    cols = lines[i].split("\t")
    cols[1] = "C"                                                                     # the user makes CS2 constant
    lines[i] = "\t".join(cols)
    path.write_text("\n".join(lines) + "\n")
    path2, graphs2 = ensure_species_list(cfg)
    assert path2 == path and graphs2 is None                                          # used as it is
    assert load_species(path2).kind[load_species(path2).name.index("CS2")] == "C"


def test_stale_species_list_warns(tmp_path):
    from exochem.chemistry.specieslist import ensure_species_list
    cfg = _cfg(tmp_path)
    path, _ = ensure_species_list(cfg)
    lines = path.read_text().splitlines()
    path.write_text("\n".join(l for l in lines if l.split()[0] != "DMS") + "\n")       # a species of the mechanism is missing
    with pytest.warns(UserWarning, match="does not match"):
        ensure_species_list(cfg)
