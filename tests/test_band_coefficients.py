"""Tests for coefficients of frequency bands, including Rosseland means."""

import numpy as np
import pytest
from scipy.integrate import quad, trapezoid  # type: ignore

import minplascalc as mpc
from minplascalc import functions_radiation as rad
from minplascalc import units as u

T = 12000
# Far infrared to the extreme ultraviolet: three bands.
EDGES = [3e13, 7.5e14, 1.5e15, 5e15]


@pytest.fixture(scope="module")
def oxygen():
    return mpc.mixture.lte_from_names(
        ["O2", "O2+", "O", "O-", "O+", "O++"],
        x0=[1, 0, 0, 0, 0, 0],
        T=T,
        P=101325,
    )


@pytest.fixture(scope="module")
def spectra(oxygen):
    """Frequencies, absorption coefficient and Planck function in each band."""
    lines = rad._spectral_lines(oxygen, 1e-9)
    grid = np.union1d(
        rad._integration_frequencies(oxygen, lines, 1000.0), EDGES
    )
    result = []
    for low, high in zip(EDGES[:-1], EDGES[1:]):
        frequencies = grid[(grid >= low) & (grid <= high)]
        _, kappa = rad._spectrum(oxygen, frequencies, lines, 1000.0, True)
        planck = np.exp(rad._log_planck_frequency(T, frequencies))
        result.append((frequencies, kappa, planck))
    return result


def _blackbody(low, high):
    """Integral of the Planck function over a band, in W.m^-2.sr^-1."""

    def planck(frequency):
        x = u.h * frequency / (u.k_b * T)
        return 2 * u.h * frequency**3 / u.c**2 / np.expm1(x)

    return quad(planck, low, high)[0]


def test_one_wide_band_gives_the_thin_emission(oxygen):
    emission, _ = oxygen.calculate_band_coefficients([1e10, 5e16], 0.0)

    assert emission[0] == pytest.approx(
        oxygen.calculate_total_emission_coefficient(), rel=0.005
    )


def test_thin_emission_of_bands_adds_up(oxygen):
    split, _ = oxygen.calculate_band_coefficients(EDGES, 0.0)
    whole, _ = oxygen.calculate_band_coefficients([EDGES[0], EDGES[-1]], 0.0)

    assert split.shape == (3,)
    assert split.sum() == pytest.approx(whole[0], rel=1e-2)


def test_zero_path_length_gives_the_planck_mean(oxygen, spectra):
    _, absorption = oxygen.calculate_band_coefficients(EDGES, 0.0)

    for value, (frequencies, kappa, planck) in zip(absorption, spectra):
        mean = trapezoid(kappa * planck, frequencies) / trapezoid(
            planck, frequencies
        )
        assert value == pytest.approx(mean, rel=1e-2)


@pytest.mark.parametrize("path_length", [1e-4, 1e-2, 1.0])
def test_layer_emits_as_much_as_with_the_full_spectrum(
    oxygen, spectra, path_length
):
    _, absorption = oxygen.calculate_band_coefficients(EDGES, path_length)

    for value, (frequencies, kappa, planck) in zip(absorption, spectra):
        full = trapezoid(planck * -np.expm1(-kappa * path_length), frequencies)
        grey = -np.expm1(-value * path_length) * trapezoid(planck, frequencies)
        assert grey == pytest.approx(full, rel=1e-2)


@pytest.mark.parametrize("path_length", [0.0, 1e-3, 1e3])
def test_emission_follows_kirchhoff(oxygen, path_length):
    emission, absorption = oxygen.calculate_band_coefficients(
        EDGES, path_length
    )

    blackbody = [_blackbody(a, b) for a, b in zip(EDGES[:-1], EDGES[1:])]
    assert emission == pytest.approx(absorption * blackbody, rel=1e-3)


def test_absorption_falls_as_the_path_gets_longer(oxygen):
    absorption = np.array(
        [
            oxygen.calculate_band_coefficients(EDGES, length)[1]
            for length in (0.0, 1e-5, 1e-3, 1e-1, 10.0, 1e3, 1e8)
        ]
    )

    assert np.all(np.diff(absorption, axis=0) <= 1e-9 * absorption[:-1])


def test_short_path_approaches_zero_path(oxygen):
    _, zero = oxygen.calculate_band_coefficients(EDGES, 0.0)
    _, short = oxygen.calculate_band_coefficients(EDGES, 1e-12)

    assert short == pytest.approx(zero, rel=1e-6)


def test_long_path_gives_the_smallest_absorption(oxygen, spectra):
    _, absorption = oxygen.calculate_band_coefficients(EDGES, 1e10)

    smallest = [kappa.min() for _, kappa, _ in spectra]
    assert absorption == pytest.approx(smallest, rel=1e-2)


def test_grey_gas_has_the_same_mean_for_any_path():
    frequencies = np.linspace(1.0, 2.0, 50)
    weights = np.linspace(0.1, 1.0, 50)
    kappa = np.full(50, 3.0)

    for path_length in (0.0, 1e-9, 0.1, 1.0, 1e9):
        assert rad._mean_absorption(
            frequencies, weights, kappa, path_length
        ) == pytest.approx(3.0)


def test_band_where_the_planck_function_underflows(oxygen):
    emission, absorption = oxygen.calculate_band_coefficients(
        [5e17, 6e17], 1e-3
    )

    assert np.isfinite(absorption[0]) and absorption[0] >= 0
    assert np.isfinite(emission[0]) and emission[0] >= 0


@pytest.mark.parametrize(
    "edges", [[1e15], [2e15, 1e15], [1e15, 1e15], [0, 1e15], [1e15, np.inf]]
)
def test_invalid_band_edges(oxygen, edges):
    with pytest.raises(ValueError, match="Band edges"):
        oxygen.calculate_band_coefficients(edges, 1e-3)


@pytest.mark.parametrize("path_length", [-1.0, np.inf, np.nan])
def test_invalid_path_length(oxygen, path_length):
    with pytest.raises(ValueError, match="Path length"):
        oxygen.calculate_band_coefficients(EDGES, path_length)


def _fake_spectrum(monkeypatch, absorption):
    """Replace the spectrum with a chosen absorption coefficient."""

    def spectrum(mix, frequencies, lines, wing_cutoff, continuum):
        return np.zeros_like(frequencies), absorption(frequencies)

    monkeypatch.setattr(rad, "_spectrum", spectrum)


def test_rosseland_mean_matches_its_definition(oxygen, spectra):
    result = oxygen.calculate_rosseland_mean_absorption(EDGES)

    assert result.shape == (3,)
    for value, (frequencies, kappa, _) in zip(result, spectra):
        # Temperature derivative of the Planck function by finite difference.
        slope = np.exp(rad._log_planck_frequency(T + 1, frequencies)) - np.exp(
            rad._log_planck_frequency(T - 1, frequencies)
        )
        expected = trapezoid(slope, frequencies) / trapezoid(
            slope / kappa, frequencies
        )
        assert value == pytest.approx(expected, rel=1e-2)
        assert kappa.min() <= value <= kappa.max()


def test_rosseland_mean_of_a_grey_gas(oxygen, monkeypatch):
    _fake_spectrum(monkeypatch, lambda f: np.full_like(f, 3.0))

    result = oxygen.calculate_rosseland_mean_absorption(EDGES)

    assert result == pytest.approx([3.0, 3.0, 3.0])


def test_transparent_gap_gives_zero_rosseland_mean(oxygen, monkeypatch):
    # No absorption between 1e15 and 1.2e15 Hz, which is in the second band.
    _fake_spectrum(
        monkeypatch,
        lambda f: np.where((f > 1e15) & (f < 1.2e15), 0.0, 3.0),
    )

    result = oxygen.calculate_rosseland_mean_absorption(EDGES)

    assert result == pytest.approx([3.0, 0.0, 3.0])


def test_rosseland_mean_where_the_planck_function_underflows(oxygen):
    result = oxygen.calculate_rosseland_mean_absorption([5e17, 6e17])

    assert np.isfinite(result[0]) and result[0] >= 0


def test_rosseland_mean_checks_the_band_edges(oxygen):
    with pytest.raises(ValueError, match="Band edges"):
        oxygen.calculate_rosseland_mean_absorption([2e15, 1e15])
