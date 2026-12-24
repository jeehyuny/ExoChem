import numpy as np
import pytest

from exochem.chemistry.mechanism import NASA
from exochem.chemistry.species import Adjacency, SpeciesRegistry, UnknownSpecies
from exochem.chemistry.thermo_sources import ThermoSource, merge_thermo

H2S = "1 S u0 p2 c0 {2,S} {3,S}\n2 H u0 p0 c0 {1,S}\n3 H u0 p0 c0 {1,S}"
CS = "1 C u0 p1 c-1 {2,T}\n2 S u0 p1 c+1 {1,T}"


def _src(name, items, tag):
    reg = SpeciesRegistry()
    th = {}
    for label, adj in items:
        reg.add(label, Adjacency.parse(adj, label))
        th[label] = NASA.from_nasa7([200, 1000, 6000], [[tag] + [0] * 6] * 2)
    return ThermoSource(name, th, reg)


def test_first_source_wins_and_later_is_shadowed():
    rmg = _src("rmg", [("H2S(54)", H2S)], 1.0)
    house = _src("photolysis", [("H2S", H2S), ("CS", CS)], 2.0)      # same molecule under another name
    m = merge_thermo([rmg, house])
    assert set(m.thermo) == {"H2S(54)", "CS"}
    assert m.source == {"H2S(54)": "rmg", "CS": "photolysis"}
    assert m.thermo["H2S(54)"].coeffs[0][2] == 1.0
    assert m.shadowed == [("H2S", "photolysis", "H2S(54)", "rmg")]
    assert m.lookup(Adjacency.parse(H2S))[2] == "rmg"
    with pytest.raises(UnknownSpecies):
        m.lookup(Adjacency.parse("1 He u0 p1 c0"))


def test_same_name_different_molecule_is_an_error():
    a = _src("rmg", [("X", H2S)], 1.0)
    b = _src("manual", [("X", CS)], 1.0)
    with pytest.raises(ValueError, match="already used"):
        merge_thermo([a, b])


def test_thermo_without_adjacency_is_an_error():
    s = _src("rmg", [("H2S", H2S)], 1.0)
    s.thermo["Y"] = s.thermo["H2S"]
    with pytest.raises(ValueError, match="no adjacency"):
        merge_thermo([s])
