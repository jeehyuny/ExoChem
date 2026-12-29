"""Reactions present in both the RMG and the manual mechanism are reported."""
from types import SimpleNamespace

from exochem.chemistry.assemble import ThermalReaction, overlapping_reactions


def _rx(kind, index, reactants, products):
    return ThermalReaction(kind, index, reactants, products, SimpleNamespace(equation=f"{kind}{index}"))


def test_same_species_in_either_direction():
    found = overlapping_reactions([_rx("G", 1, (1, 2), (3, 4)), _rx("U", 7, (4, 3), (2, 1))])
    assert found == [([1], [7], "U7")]


def test_duplicates_within_one_mechanism_and_other_products_are_not_reported():
    assert overlapping_reactions([_rx("G", 1, (1, 2), (3,)), _rx("G", 2, (1, 2), (3,))]) == []
    assert overlapping_reactions([_rx("G", 1, (1, 2), (3,)), _rx("U", 2, (1, 2), (4,))]) == []
