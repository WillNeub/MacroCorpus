"""Tests for mixing.py: pooled corpora built from several generators' cached panels."""

import pickle

import numpy as np
import pytest

import connect
import mixing

T, K = 30, 4


def corpus(value: float, n: int = 20) -> np.ndarray:
    """n panels whose entries all encode (value, panel index) so their source is traceable."""
    return np.stack([np.full((T, K), value + i / 1000.0) for i in range(n)])


@pytest.fixture
def corpora() -> dict[str, np.ndarray | None]:
    return {"A": corpus(1.0), "B": corpus(2.0), "C": corpus(3.0), "D": None}


def source_of(panel: np.ndarray) -> float:
    return float(np.floor(panel[0, 0]))


# ---------------------------------------------------------------- mix definitions

def test_every_mix_names_known_generators():
    for name, members in mixing.MIXES.items():
        assert name.startswith("MIX-")
        assert members and set(members) <= set(connect.GENS), name


def test_default_mixes_match_the_plan():
    assert set(mixing.MIXES) == {"MIX-all", "MIX-noHH", "MIX-multi", "MIX-uni"}
    assert set(mixing.MIXES["MIX-all"]) == set(connect.GENS)
    assert "HH" not in mixing.MIXES["MIX-noHH"] and len(mixing.MIXES["MIX-noHH"]) == len(connect.GENS) - 1
    assert set(mixing.MIXES["MIX-multi"]) | set(mixing.MIXES["MIX-uni"]) == set(connect.GENS)
    assert not set(mixing.MIXES["MIX-multi"]) & set(mixing.MIXES["MIX-uni"])


# ---------------------------------------------------------------- mix_panels

def test_mix_has_the_requested_size_and_panel_shape(corpora):
    mix = mixing.mix_panels(corpora, ["A", "B", "C"], n_panels=10, seed=0)
    assert mix.panels.shape == (10, T, K)
    assert len(mix.sources) == 10


def test_each_generator_contributes_an_equal_share(corpora):
    mix = mixing.mix_panels(corpora, ["A", "B", "C"], n_panels=10, seed=0)
    counts = {name: mix.sources.count(name) for name in "ABC"}
    assert sorted(counts.values()) == [3, 3, 4]


def test_sources_label_whole_panels_from_the_right_generator(corpora):
    mix = mixing.mix_panels(corpora, ["A", "B", "C"], n_panels=12, seed=3)
    for panel, name in zip(mix.panels, mix.sources):
        assert source_of(panel) == {"A": 1.0, "B": 2.0, "C": 3.0}[name]
        assert np.all(panel == panel[0, 0]), "a panel was stitched from several sources"


def test_panels_within_a_generator_are_distinct(corpora):
    mix = mixing.mix_panels(corpora, ["A", "B"], n_panels=20, seed=1)
    firsts = [panel[0, 0] for panel in mix.panels]
    assert len(set(firsts)) == 20


def test_same_seed_same_mix_different_seed_different_mix(corpora):
    one = mixing.mix_panels(corpora, ["A", "B", "C"], n_panels=10, seed=7)
    two = mixing.mix_panels(corpora, ["A", "B", "C"], n_panels=10, seed=7)
    three = mixing.mix_panels(corpora, ["A", "B", "C"], n_panels=10, seed=8)
    assert np.array_equal(one.panels, two.panels) and one.sources == two.sources
    assert not np.array_equal(one.panels, three.panels)


def test_a_single_generator_mix_is_a_subset_of_its_corpus(corpora):
    mix = mixing.mix_panels(corpora, ["A"], n_panels=20, seed=0)
    assert sorted(p[0, 0] for p in mix.panels) == sorted(p[0, 0] for p in corpora["A"])


def test_full_pool_keeps_every_panel(corpora):
    mix = mixing.mix_panels(corpora, ["A", "B", "C"], n_panels=None, seed=0)
    assert mix.panels.shape == (60, T, K)
    assert {name: mix.sources.count(name) for name in "ABC"} == {"A": 20, "B": 20, "C": 20}


def test_missing_corpora_are_skipped_and_reported(corpora):
    mix = mixing.mix_panels(corpora, ["A", "D"], n_panels=8, seed=0)
    assert mix.skipped == ("D",)
    assert set(mix.sources) == {"A"} and len(mix.panels) == 8


def test_inputs_are_not_mutated(corpora):
    before = pickle.dumps(corpora)
    mix = mixing.mix_panels(corpora, ["A", "B"], n_panels=6, seed=0)
    mix.panels[...] = -1.0
    assert pickle.dumps(corpora) == before


@pytest.mark.parametrize("names, n_panels, message", [
    ([], 10, "at least one"),
    (["A", "Z"], 10, "unknown"),
    (["D"], 10, "no corpus"),
    (["A"], 0, "n_panels"),
    (["A"], 21, "only 20"),
    (["A", "A"], 10, "duplicate"),
    (["A", "B", "C"], 2, "at least one panel per"),
])
def test_bad_requests_raise_value_error(corpora, names, n_panels, message):
    with pytest.raises(ValueError, match=message):
        mixing.mix_panels(corpora, names, n_panels=n_panels, seed=0)


def test_panels_of_different_shapes_cannot_be_mixed(corpora):
    corpora = {**corpora, "E": np.zeros((20, T + 1, K))}
    with pytest.raises(ValueError, match="shape"):
        mixing.mix_panels(corpora, ["A", "E"], n_panels=10, seed=0)
