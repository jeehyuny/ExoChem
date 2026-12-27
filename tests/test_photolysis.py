from pathlib import Path

import pytest

from exochem.chemistry.photolysis import load_photolysis, read_photolysis_thermo, read_photolysis_reactions
from exochem.chemistry.species import SpeciesRegistry

DATA = Path(__file__).resolve().parents[1] / "reaction" / "photolysis"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="the Library data folder is not part of the repository (see README)")


@pytest.fixture(scope="module")
def phot():
    return load_photolysis(DATA)


def test_counts_and_consistency(phot):
    src, rx = phot
    assert len(src.registry) == len(src.thermo) == 120 and len(rx) == 101
    assert set(src.thermo) == set(src.registry.names())
    assert all(1 <= len(r.products) <= 3 for r in rx)


def test_known_channels(phot):
    _, rx = phot
    by = {(r.reactant, r.products): (r.wl_min, r.wl_max) for r in rx}
    assert by[("O2", ("O", "O(1D)"))] == (4, 245)
    assert by[("CS2", ("S", "CS"))] == (67, 276)
    assert by[("H2CS", ("CS", "H2"))] == (77, 300)


def test_thermo_breakpoints(phot):
    src, _ = phot
    assert list(src.thermo["O3"].t_bounds) == [200.0, 1000.0, 6000.0]
    assert src.thermo["CS2"].t_bounds[1] == pytest.approx(1054.7)         # from RMG, keeps its own breakpoint


def test_unknown_species_in_reactions_rejected(tmp_path):
    reg = SpeciesRegistry.from_file(DATA / "photolysis_species.txt")
    p = tmp_path / "r.dat"
    p.write_text("O2 => O + Xx   4 245\n")
    with pytest.raises(ValueError, match="no adjacency"):
        read_photolysis_reactions(p, reg)
    p.write_text("O2 => O + O   4\n")
    with pytest.raises(ValueError, match="cannot parse"):
        read_photolysis_reactions(p)


def test_thermo_row_length_checked(tmp_path):
    p = tmp_path / "t.dat"
    p.write_text("A  200 1000 6000  1 2 3\n")
    with pytest.raises(ValueError, match="expected"):
        read_photolysis_thermo(p)


def test_every_photolysis_channel_conserves_atoms(phot):
    import collections
    src, rx = phot

    def atoms(name):
        return collections.Counter(a.element for a in src.registry.adjacency(name).atoms)

    bad = [f"{r.reactant} => {' + '.join(r.products)}" for r in rx
           if atoms(r.reactant) != sum((atoms(p) for p in r.products), collections.Counter())]
    assert not bad, bad


def test_h2o_third_channel_is_h2_plus_o1d(phot):
    _, rx = phot
    assert ("H2O", ("H2", "O(1D)")) in {(r.reactant, r.products) for r in rx}


def test_temperature_correction_never_makes_a_cross_section_negative():
    import numpy as np
    from exochem.physics.radiation import negative_excess
    cross = np.array([[1.0, 4.0, 2.0], [3.0, 1.0, 5.0]])
    crosst = np.array([[0.02, 0.0, -0.05], [0.001, 0.05, 0.0]])      # per kelvin
    dT = np.array([-180.0, -60.0, 0.0, 100.0])                      # layer temperature minus 295 K
    k, i, excess = negative_excess(cross, crosst, dT)
    linear = cross + crosst * dT[:, None, None]
    corrected = linear.copy()
    for n in range(k.size):
        corrected[:, k[n], i[n]] += excess[:, n]
    np.testing.assert_allclose(corrected, np.maximum(linear, 0.0), atol=1e-12)
    assert {(0, 0), (1, 1), (0, 2)} == set(zip(k.tolist(), i.tolist()))


def test_cross_section_dictionary_has_every_photolysis_reactant():
    """Every molecule that photolysis breaks up has one entry, found by structure, naming its cross-section file."""
    from pathlib import Path
    from exochem.chemistry.photolysis import load_photolysis
    from exochem.chemistry.species import SpeciesRegistry, read_adjacency_blocks

    folder = Path(__file__).resolve().parents[1] / "reaction" / "photolysis"
    phot, reactions = load_photolysis(folder)
    files = SpeciesRegistry()
    for stem, adj in read_adjacency_blocks(folder / "cross_section_species.txt"):
        files.add(stem, adj)
    for name in {r.reactant for r in reactions}:
        files.resolve(phot.registry.adjacency(name), allow_skeleton=False)      # raises if there is no entry
    assert str(files.resolve(phot.registry.adjacency("CHO"), allow_skeleton=False)[0]) == "HCO"
