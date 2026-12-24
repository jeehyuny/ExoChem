"""Reaction labels name their source: rmg-490, manual-18, photolysis-7."""
import pytest

from exochem.chemistry.network import parse_reaction_label, reaction_label


@pytest.mark.parametrize("kind,n,label", [("G", 490, "rmg-490"), ("U", 18, "manual-18"),
                                          ("P", 7, "photolysis-7")])
def test_round_trip(kind, n, label):
    assert reaction_label(kind, n) == label
    assert parse_reaction_label(label) == (kind, n)


@pytest.mark.parametrize("loose,new", [("RMG-5", ("G", 5)), ("manual_3", ("U", 3)), ("photolysis 9", ("P", 9))])
def test_case_and_separator_are_free(loose, new):
    assert parse_reaction_label(loose) == new


@pytest.mark.parametrize("bad", ["", "490", "rmg", "foo-3", "rmg-x", "G490", "R12"])
def test_bad_label(bad):
    with pytest.raises(ValueError):
        parse_reaction_label(bad)
