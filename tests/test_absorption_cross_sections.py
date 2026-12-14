"""Tests for radiation from tabulated cross sections of molecules."""

import json
from copy import deepcopy

import numpy as np
import pytest
from scipy.integrate import quad  # type: ignore

import minplascalc as mpc
from minplascalc import functions_radiation as rad
from minplascalc import units as u
from minplascalc.utils import get_path_to_data

T = 5000
NAMES = ["CO", "CO+", "C", "C+", "C++", "O", "O+", "O++", "O-", "O2", "O2+"]
SIGMA = 1e-21
# A flat cross section from 150 nm to 300 nm.
WAVELENGTHS = np.linspace(150e-9, 300e-9, 151)
FLAT = {
    "temperatures": [T],
    "wavelengths": WAVELENGTHS.tolist(),
    "cross_sections": [[SIGMA] * len(WAVELENGTHS)],
}


def _co_data(table):
    data = json.loads(
        get_path_to_data(
            "species", mpc.species.species_filename("CO")
        ).read_text()
    )
    if table is not None:
        data["absorption_cross_sections"] = table
    return data


def _co(tmp_path, table):
    path = tmp_path / "CO.json"
    path.write_text(json.dumps(_co_data(table)))
    return mpc.species.from_file(path)


def _mixture(co, temperature=T):
    species = [co] + [mpc.species.from_name(n) for n in NAMES[1:]]
    fractions = [1] + [0] * (len(NAMES) - 1)
    return mpc.mixture.LTE(
        species, fractions, temperature, 101325, 1e20, 1e-10, 1000
    )


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    return _mixture(_co(tmp_path_factory.mktemp("plain"), None))


@pytest.fixture(scope="module")
def banded(tmp_path_factory):
    return _mixture(_co(tmp_path_factory.mktemp("banded"), FLAT))


@pytest.fixture(scope="module")
def density(plain):
    """Return the number density of CO, in m^-3."""
    return plain._equilibrium_state().number_densities[0]


def _added(banded, plain, wavelengths, **options):
    return banded.calculate_absorption_coefficient(
        wavelengths, **options
    ) - plain.calculate_absorption_coefficient(wavelengths, **options)


@pytest.mark.parametrize("continuum", [True, False])
def test_absorption_is_density_times_cross_section(
    banded, plain, density, continuum
):
    added = _added(banded, plain, [180e-9, 250e-9], continuum=continuum)

    np.testing.assert_allclose(added, density * SIGMA, rtol=1e-6)


def test_there_is_no_absorption_outside_the_table(banded, plain):
    added = _added(banded, plain, [100e-9, 149e-9, 301e-9, 1000e-9])

    np.testing.assert_array_equal(added, 0)


def test_each_value_applies_to_the_nearest_wavelengths(tmp_path, plain):
    table = {
        "temperatures": [T],
        "wavelengths": [200e-9, 210e-9, 220e-9],
        "cross_sections": [[1e-21, 3e-21, 2e-21]],
    }
    mix = _mixture(_co(tmp_path, table))
    density = plain._equilibrium_state().number_densities[0]

    added = _added(mix, plain, [201e-9, 208e-9, 212e-9, 219e-9])

    np.testing.assert_allclose(
        added, density * np.array([1e-21, 3e-21, 3e-21, 2e-21]), rtol=1e-6
    )


def test_thin_emission_follows_kirchhoffs_law(banded, plain, density):
    added = (
        banded.calculate_total_emission_coefficient()
        - plain.calculate_total_emission_coefficient()
    )

    def planck(frequency):
        x = u.h * frequency / (u.k_b * T)
        return 2 * u.h * frequency**3 / u.c**2 / np.expm1(x)

    expected = density * SIGMA * quad(planck, u.c / 300e-9, u.c / 150e-9)[0]
    assert added == pytest.approx(expected, rel=1e-2)


def test_the_cross_section_also_absorbs(banded):
    thin, thick = banded.calculate_net_emission_coefficient([0.0, 0.1])

    assert 0 < thick < 0.5 * thin


def test_band_coefficients_include_it(banded, plain, density):
    edges = [u.c / 290e-9, u.c / 160e-9]

    _, with_table = banded.calculate_band_coefficients(edges, 0.0)
    _, without = plain.calculate_band_coefficients(edges, 0.0)

    assert with_table[0] - without[0] == pytest.approx(
        density * SIGMA, rel=1e-3
    )


def test_rosseland_mean_includes_it(banded, plain):
    edges = [u.c / 290e-9, u.c / 160e-9]

    assert (
        banded.calculate_rosseland_mean_absorption(edges)[0]
        > plain.calculate_rosseland_mean_absorption(edges)[0]
    )


def test_logarithm_is_linear_in_inverse_temperature():
    temperatures = np.array([2000.0, 4000.0])
    table = np.array([[1e-24], [1e-22]])
    # Halfway between in 1/T.
    middle = 2 / (1 / 2000 + 1 / 4000)

    result = rad._interpolate_in_temperature(middle, temperatures, table)

    assert result[0] == pytest.approx(1e-23)


def test_interpolation_with_a_zero_is_linear():
    temperatures = np.array([2000.0, 4000.0])
    table = np.array([[0.0], [1e-22]])
    middle = 2 / (1 / 2000 + 1 / 4000)

    result = rad._interpolate_in_temperature(middle, temperatures, table)

    assert result[0] == pytest.approx(0.5e-22)


@pytest.mark.parametrize(
    "temperature, expected", [(1000, 1.0), (2000, 1.0), (9000, 2.0)]
)
def test_temperatures_outside_the_table_use_its_ends(temperature, expected):
    result = rad._interpolate_in_temperature(
        temperature, np.array([2000.0, 4000.0]), np.array([[1.0], [2.0]])
    )

    assert result[0] == expected


def test_table_survives_a_round_trip_through_a_file(tmp_path):
    species = _co(tmp_path, FLAT)

    species.to_file(tmp_path / "copy.json")
    copy = mpc.species.from_file(tmp_path / "copy.json")

    assert copy.absorption_cross_sections == FLAT


def test_species_without_a_table_does_not_write_one(tmp_path):
    species = mpc.species.from_name("CO")

    species.to_file(tmp_path / "copy.json")

    data = json.loads((tmp_path / "copy.json").read_text())
    assert "absorption_cross_sections" not in data


def test_polyatomic_species_accept_a_table():
    species = mpc.species.Polyatomic(
        "CO2",
        {"C": 1, "O": 2},
        0.044,
        0,
        2.2e-18,
        2.7e-18,
        True,
        2,
        1,
        [1e-20],
        [1e-23],
        2.5e-30,
        1,
        None,
        None,
        [],
        [],
        FLAT,
    )

    assert species.absorption_cross_sections == FLAT


@pytest.mark.parametrize(
    "key, value",
    [
        ("temperatures", []),
        ("temperatures", [4000, 2000]),
        ("wavelengths", WAVELENGTHS[::-1].tolist()),
        ("wavelengths", (-WAVELENGTHS[::-1]).tolist()),
        ("cross_sections", [[SIGMA] * 3]),
        ("cross_sections", [[-SIGMA] * len(WAVELENGTHS)]),
    ],
)
def test_invalid_tables_are_rejected(tmp_path, key, value):
    table = deepcopy(FLAT)
    table[key] = value
    if key == "temperatures" and value:
        table["cross_sections"] *= len(value)

    with pytest.raises(ValueError, match="[Aa]bsorption cross section"):
        _co(tmp_path, table)
