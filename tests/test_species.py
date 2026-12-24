"""Species identity from adjacency lists."""
import pytest

from exochem.chemistry.species import (Adjacency, AmbiguousSpecies, SpeciesRegistry, UnknownSpecies,
                                          read_adjacency_blocks)

CH3O = "multiplicity 2\n1 C u0 p0 c0 {2,S} {3,S} {4,S} {5,S}\n2 O u1 p2 c0 {1,S}\n3 H u0 p0 c0 {1,S}\n4 H u0 p0 c0 {1,S}\n5 H u0 p0 c0 {1,S}"
CH2OH = "multiplicity 2\n1 C u1 p0 c0 {2,S} {3,S} {4,S}\n2 O u0 p2 c0 {1,S} {5,S}\n3 H u0 p0 c0 {1,S}\n4 H u0 p0 c0 {1,S}\n5 H u0 p0 c0 {2,S}"
HCN = "1 N u0 p1 c0 {2,T}\n2 C u0 p0 c0 {1,T} {3,S}\n3 H u0 p0 c0 {2,S}"
HNC = "1 N u0 p1 c+1 {2,T} {3,S}\n2 C u0 p1 c-1 {1,T}\n3 H u0 p0 c0 {1,S}"
O = "multiplicity 3\n1 O u2 p2 c0"
O1D = "1 O u0 p3 c0"
CH2T = "multiplicity 3\n1 C u2 p0 c0 {2,S} {3,S}\n2 H u0 p0 c0 {1,S}\n3 H u0 p0 c0 {1,S}"
CH2S = "1 C u0 p1 c0 {2,S} {3,S}\n2 H u0 p0 c0 {1,S}\n3 H u0 p0 c0 {1,S}"
# the same NO2 with the atoms numbered differently
NO2_A = "multiplicity 2\n1 O u0 p3 c-1 {3,S}\n2 O u0 p2 c0 {3,D}\n3 N u1 p0 c+1 {1,S} {2,D}"
NO2_B = "multiplicity 2\n1 N u1 p0 c+1 {2,D} {3,S}\n2 O u0 p2 c0 {1,D}\n3 O u0 p3 c-1 {1,S}"
# ozone as O3+-O-  (the usual structure, with the atoms numbered two ways) and written as O=O=O
O3 = "1 O u0 p1 c+1 {2,S} {3,D}\n2 O u0 p3 c-1 {1,S}\n3 O u0 p2 c0 {1,D}"
O3_RENUMBERED = "1 O u0 p2 c0 {2,D}\n2 O u0 p1 c+1 {1,D} {3,S}\n3 O u0 p3 c-1 {2,S}"
O3_CUMULENE = "1 O u0 p2 c0 {2,D}\n2 O u0 p0 c0 {1,D} {3,D}\n3 O u0 p2 c0 {2,D}"


def adj(t):
    return Adjacency.parse(t)


def test_atom_order_and_labels_do_not_matter():
    assert adj(NO2_A).same_as(adj(NO2_B))
    assert adj(CH3O).same_as(adj(CH3O.replace("{4,S} {5,S}\n2 O", "{5,S} {4,S}\n2 O")))


@pytest.mark.parametrize("a, b", [(CH3O, CH2OH), (HCN, HNC), (O, O1D), (CH2T, CH2S)])
def test_isomers_and_spin_states_are_different_species(a, b):
    assert not adj(a).same_as(adj(b), strict=True)
    assert not adj(a).same_as(adj(b), strict=False)


def test_different_lewis_structures_match_only_at_the_skeleton_level():
    assert adj(O3).same_as(adj(O3_RENUMBERED), strict=True)
    assert not adj(O3).same_as(adj(O3_CUMULENE), strict=True)
    assert adj(O3).same_as(adj(O3_CUMULENE), strict=False)


def test_default_multiplicity_from_unpaired_electrons():
    assert adj(CH3O).multiplicity == 2 and adj(O1D).multiplicity == 1 and adj(HCN).multiplicity == 1


def test_registry_resolves_strictly_then_by_skeleton():
    reg = SpeciesRegistry()
    reg.add("O3", adj(O3))
    reg.add("CH3O", adj(CH3O))
    assert reg.resolve(adj(O3_RENUMBERED)) == ("O3", "strict")
    assert reg.resolve(adj(O3_CUMULENE)) == ("O3", "skeleton")
    assert reg.resolve(adj(CH3O)) == ("CH3O", "strict")
    with pytest.raises(UnknownSpecies):
        reg.resolve(adj(O3_CUMULENE), allow_skeleton=False)
    with pytest.raises(UnknownSpecies):
        reg.resolve(adj(CH2OH))             # an isomer of a registered species is not a match
    with pytest.raises(UnknownSpecies):
        reg.resolve(adj(O1D))


def test_ambiguous_match_is_an_error():
    reg = SpeciesRegistry()
    reg.add("O3", adj(O3))
    reg.add("O3x", adj(O3_CUMULENE))        # a second Lewis structure registered under its own name
    with pytest.raises(AmbiguousSpecies):
        reg.resolve(Adjacency.parse("1 O u0 p1 c+1 {2,D} {3,D}\n2 O u0 p2 c0 {1,D}\n3 O u0 p2 c0 {1,D}"))


def test_registry_refuses_duplicates():
    reg = SpeciesRegistry()
    reg.add("NO2", adj(NO2_A))
    with pytest.raises(ValueError):
        reg.add("NO2", adj(CH3O))                       # name taken
    with pytest.raises(ValueError):
        reg.add("NO2b", adj(NO2_B))                     # same graph under another name


def test_read_blocks(tmp_path):
    f = tmp_path / "dict.txt"
    f.write_text(f"CH3O(5)\n{CH3O}\n\n\nHCN\n{HCN}\n")
    assert [n for n, _ in read_adjacency_blocks(f)] == ["CH3O(5)", "HCN"]
    reg = SpeciesRegistry.from_file(f)
    assert len(reg) == 2 and reg.resolve(adj(HCN))[0] == "HCN"


def test_bad_adjacency_is_rejected():
    with pytest.raises(ValueError):
        Adjacency.parse("1 C u0 p0 c0 {2,S}\n2 H u0 p0 c0 {1,D}")        # bond written with two orders
    with pytest.raises(ValueError):
        Adjacency.parse("")
