"""``sensitivity.species`` and ``pathways.species`` take one name or several."""
from exochem.sensitivity import species_names


def test_one_name_or_several():
    assert species_names("CS2") == ["CS2"]
    assert species_names("O2, SO") == ["O2", "SO"]
    assert species_names(("O2", "SO")) == ["O2", "SO"]      # a YAML list arrives as a tuple


def test_bare_no_in_yaml_is_nitric_oxide():
    assert species_names(False) == ["NO"]
    assert species_names(("O2", False)) == ["O2", "NO"]
