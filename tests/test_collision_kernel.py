"""Numerical equivalence checks for the compiled collision-pair kernel."""

import numpy as np
import pytest

import minplascalc as mpc
from minplascalc import functions_transport as ft
from minplascalc import units as u

SPECIES = [
    "O2",
    "O2+",
    "O",
    "O+",
    "O++",
    "CO",
    "CO+",
    "C",
    "C+",
    "C++",
    "SiO",
    "SiO+",
    "Si",
    "Si+",
    "Si++",
]


@pytest.mark.parametrize("T", [2000.0, 12000.0, 25000.0])
def test_collision_kernel_matches_scalar_pair_evaluation(T):
    mixture = mpc.mixture.lte_from_names(
        SPECIES,
        x0=[0, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0],
        T=T,
        P=101325.0,
    )
    state = mixture._equilibrium_state()
    actual = mixture._collision_model().evaluate(
        state.number_densities, T, ft.LS_PAIRS
    )

    n = len(mixture.species)
    expected = {
        moment: np.empty((n, n), dtype=np.float64) for moment in ft.LS_PAIRS
    }
    for i, (n_i, species_i) in enumerate(
        zip(state.number_densities, mixture.species)
    ):
        for j, (n_j, species_j) in enumerate(
            zip(state.number_densities, mixture.species)
        ):
            pair = ft._pair_integrals(
                species_i,
                n_i,
                species_j,
                n_j,
                T,
                ft.LS_PAIRS,
            )
            for moment, value in pair.items():
                expected[moment][i, j] = value

    for moment in ft.LS_PAIRS:
        assert actual[moment] == pytest.approx(expected[moment], rel=3e-15)


def _fresh_mixture(T):
    return mpc.mixture.lte_from_names(
        ["O2", "O", "O+", "CO", "C"],
        x0=[0.5, 0, 0, 0.5, 0],
        T=T,
        P=101325.0,
    )


def test_electron_cross_section_terms_add_up():
    species = _fresh_mixture(8000.0).species[0]
    one = (2e-20, 1e-21, 1.5, 3e-20)
    two = (0.0, 4e-21, -1.0, 0.0)
    for T in (3000.0, 15000.0):
        for s in (1, 3, 7):
            species.electron_cross_section = one
            first = ft.Qe(species, 1, s, T)
            species.electron_cross_section = (0.0, *one[1:])
            second = ft.Qe(species, 1, s, T)
            species.electron_cross_section = (*one, *two[1:])
            third = ft.Qe(species, 1, s, T)
            species.electron_cross_section = (0.0, *two[1:])
            fourth = ft.Qe(species, 1, s, T)
            assert third == pytest.approx(first + fourth, rel=1e-13)
            assert first - second == pytest.approx(one[0], rel=1e-12)


@pytest.mark.parametrize("bad", [(1e-20, 1e-21), (1e-20,) * 5, "x", [], None])
def test_invalid_electron_cross_section_is_rejected(bad):
    species = _fresh_mixture(8000.0).species[0]
    species.electron_cross_section = bad
    with pytest.raises(ValueError, match="electron cross section"):
        ft.Qe(species, 1, 1, 8000.0)


@pytest.mark.parametrize("T", [2000.0, 12000.0])
def test_kernel_handles_species_with_different_numbers_of_terms(T):
    mixture = _fresh_mixture(T)
    by_name = {sp.name: sp for sp in mixture.species}
    by_name["O2"].electron_cross_section = (
        2e-20, 1e-21, 1.5, 3e-20, -5e-21, 0.4, 1e-20, 2e-21, 3.0, 5e-20,
    )  # fmt: skip
    by_name["O"].electron_cross_section = (3e-20, 4e-21, -1.0, 0.0)
    by_name["C"].electron_cross_section = 5e-19  # hard sphere
    state = mixture._equilibrium_state()

    actual = mixture._collision_model().evaluate(
        state.number_densities, T, ft.LS_PAIRS
    )

    e = next(i for i, sp in enumerate(mixture.species) if sp.name == "e")
    for k, species in enumerate(mixture.species):
        if species.charge_number != 0:
            continue
        pair = ft._qe_pair(species, T)
        for l, s in ft.LS_PAIRS:
            assert actual[l, s][e, k] == pytest.approx(pair[s], rel=1e-13)
            assert actual[l, s][k, e] == pytest.approx(pair[s], rel=1e-13)


def _table_like(terms, n=200):
    """Tabulate the term model over 1 meV - 1 keV, as a mapping in SI."""
    energy = np.geomspace(1e-3, 1e3, n) * u.e
    k = np.sqrt(2 * u.m_e * energy) / u.hbar
    q = terms[0] + sum(
        terms[1 + 3 * i]
        * k ** terms[2 + 3 * i]
        * np.exp(-terms[3 + 3 * i] * k**2)
        for i in range((len(terms) - 1) // 3)
    )
    return {"energy": list(energy), "cross_section": list(q)}


def test_tabulated_electron_cross_section_matches_its_source_terms():
    species = _fresh_mixture(8000.0).species[0]
    terms = (2e-20, 2e-30, 1.0, 1e-20, 3e-26, 0.5, 4e-21)
    species.electron_cross_section = terms
    expected = {
        (T, s): ft.Qe(species, 1, s, T)
        for T in (2000.0, 10000.0, 30000.0)
        for s in (1, 4, 7)
    }
    species.electron_cross_section = _table_like(terms)
    for (T, s), value in expected.items():
        assert ft.Qe(species, 1, s, T) == pytest.approx(value, rel=2e-3)


@pytest.mark.parametrize("T", [150.0, 1500.0, 12000.0, 4e5])
def test_kernel_tabulated_cross_section_matches_direct_average(T):
    mixture = _fresh_mixture(T)
    by_name = {sp.name: sp for sp in mixture.species}
    by_name["O2"].electron_cross_section = _table_like(
        (2e-20, 2e-30, 1.0, 1e-20)
    )
    by_name["CO"].electron_cross_section = _table_like(
        (1e-20, 5e-26, 0.5, 2e-20), n=60
    )
    by_name["O"].electron_cross_section = (3e-20, 4e-21, -1.0, 0.0)
    state = mixture._equilibrium_state()
    actual = mixture._collision_model().evaluate(
        state.number_densities, T, ft.LS_PAIRS
    )
    e = next(i for i, sp in enumerate(mixture.species) if sp.name == "e")
    for k, species in enumerate(mixture.species):
        if species.charge_number != 0:
            continue
        pair = ft._qe_pair(species, T)
        for l, s in ft.LS_PAIRS:
            assert actual[l, s][e, k] == pytest.approx(pair[s], rel=1e-5)
            assert actual[l, s][k, e] == pytest.approx(pair[s], rel=1e-5)


@pytest.mark.parametrize(
    "bad",
    [
        {"energy": [1e-20, 2e-20]},
        {"energy": [1e-20], "cross_section": [1e-20]},
        {"energy": [2e-20, 1e-20], "cross_section": [1e-20, 1e-20]},
        {"energy": [1e-20, 2e-20], "cross_section": [1e-20, 0.0]},
        {"energy": [1e-20, 2e-20], "cross_section": [1e-20]},
    ],
)
def test_invalid_tabulated_electron_cross_section_is_rejected(bad):
    species = _fresh_mixture(8000.0).species[0]
    species.electron_cross_section = bad
    with pytest.raises(ValueError, match="electron cross section"):
        ft.Qe(species, 1, 1, 8000.0)


def test_tabulated_cross_section_survives_a_file_round_trip(tmp_path):
    species = _fresh_mixture(8000.0).species[0]
    species.electron_cross_section = _table_like(
        (2e-20, 2e-30, 1.0, 1e-20), n=30
    )
    expected = ft.Qe(species, 1, 2, 9000.0)
    species.to_file(tmp_path / "table.json")
    loaded = mpc.species.from_file(tmp_path / "table.json")
    assert loaded.electron_cross_section == species.electron_cross_section
    assert ft.Qe(loaded, 1, 2, 9000.0) == pytest.approx(expected, rel=1e-12)
    assert "table of 30 points, 0.001 to 1e+03 eV" in str(loaded)
