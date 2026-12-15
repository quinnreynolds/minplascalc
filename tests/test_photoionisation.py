"""Tests for tabulated photoionisation cross sections."""

import numpy as np
import pytest

import minplascalc as mpc
from minplascalc import functions_radiation as rad
from minplascalc import units as u

EV = u.eV_to_J


def _state(weight=9, energy=0.0, threshold=10 * EV, cross_section=2e-22):
    """Make a state with one cross section from its threshold to 20 eV."""
    return {
        "statistical_weight": weight,
        "energy": energy,
        "photon_energies": [threshold, 20 * EV],
        "cross_sections": [cross_section, cross_section],
    }


def _oxygen_atom(states):
    species = mpc.species.from_name("O")
    species.photoionisation_cross_sections = states
    return species


def _absorption(species, photon_energies, T=10000, density=1e22):
    return rad._photoionisation_absorption(
        species,
        density,
        T,
        species.internal_partition_function(T, 0),
        np.asarray(photon_energies) / u.h,
    )


def _state_density(species, weight, energy, T=10000, density=1e22):
    partition = species.internal_partition_function(T, 0)
    return density * weight * np.exp(-energy / (u.k_b * T)) / partition


def test_bin_average_keeps_the_integral():
    energy = np.array([10.0, 12.0, 20.0])
    cross_section = np.array([1.0, 3.0, 3.0])
    edges = np.linspace(5, 20, 31)

    average = rad._bin_average(energy, cross_section, edges)

    assert np.sum(average * np.diff(edges)) == pytest.approx(4 + 24)
    assert np.all(average[edges[1:] <= 10] == 0)
    # Linear between the points: the bin from 11 to 11.5 averages 2.25.
    assert average[edges[:-1] == 11] == pytest.approx(2.25)


def test_tabulated_cross_section_is_used():
    species = _oxygen_atom([_state()])

    below, inside, above = _absorption(species, [5 * EV, 15 * EV, 40 * EV])

    assert below == 0
    assert inside == pytest.approx(_state_density(species, 9, 0) * 2e-22)
    # Beyond the table it falls off as the photon energy to the power -3.
    assert above == pytest.approx(inside / 8, rel=0.01)


def test_state_without_cross_sections_gets_the_hydrogen_like_estimate():
    species = _oxygen_atom([{"statistical_weight": 5, "energy": 9 * EV}])
    threshold = species.ionisation_energy - 9 * EV
    kramers = rad._KRAMERS_CROSS_SECTION * np.sqrt(rad._RYDBERG / threshold)

    below, above = _absorption(species, [0.9 * threshold, 2 * threshold])

    assert below == 0
    assert above == pytest.approx(
        _state_density(species, 5, 9 * EV) * kramers / 8, rel=0.01
    )


@pytest.mark.parametrize("missing", ["photon_energies", "cross_sections"])
def test_half_a_table_is_an_error(missing):
    state = _state()
    del state[missing]

    with pytest.raises(ValueError, match="both"):
        _absorption(_oxygen_atom([state]), [15 * EV])


@pytest.mark.parametrize(
    "state",
    [
        _state(energy=13 * EV, threshold=0.5 * EV),
        {"statistical_weight": 9, "energy": 13 * EV},
        # Above the ionisation limit.
        {"statistical_weight": 9, "energy": 15 * EV},
    ],
)
def test_states_close_to_the_ionisation_limit_are_left_to_the_continuum(state):
    species = _oxygen_atom([state])

    assert np.all(_absorption(species, [5 * EV, 15 * EV]) == 0)


def test_replacing_the_data_takes_effect():
    species = _oxygen_atom([_state()])
    first = _absorption(species, [15 * EV])

    species.photoionisation_cross_sections = [_state(cross_section=4e-22)]

    assert _absorption(species, [15 * EV]) == pytest.approx(2 * first)


def test_cross_sections_are_saved_in_species_files(tmp_path):
    states = [_state(), {"statistical_weight": 5, "energy": 9 * EV}]
    _oxygen_atom(states).to_file(tmp_path / "with.json")
    without = mpc.species.from_name("O")
    without.photoionisation_cross_sections = None
    without.to_file(tmp_path / "without.json")

    loaded = mpc.species.from_file(tmp_path / "with.json")

    assert loaded.photoionisation_cross_sections == states
    assert (
        '"photoionisation_cross_sections"'
        not in (tmp_path / "without.json").read_text()
    )
