"""Tests for leaving the weakest spectral lines out of spectra."""

import numpy as np
import pytest

import minplascalc as mpc
from minplascalc import functions_radiation as rad

EDGES = [3e13, 7.5e14, 1.5e15, 5e15]


@pytest.fixture(scope="module")
def oxygen():
    return mpc.mixture.lte_from_names(
        ["O2", "O2+", "O", "O-", "O+", "O++"],
        x0=[1, 0, 0, 0, 0, 0],
        T=12000,
        P=101325,
    )


def _lines(emission, absorption):
    n = len(emission)
    return rad._SpectralLines(
        frequency=np.linspace(1e14, 2e14, n),
        emission=np.asarray(emission, dtype=float),
        absorption=np.asarray(absorption, dtype=float),
        doppler_sigma=np.full(n, 1e9),
        lorentz_hwhm=np.full(n, 1e8),
    )


def test_a_line_is_kept_if_it_matters_for_emission_or_absorption():
    # Line 0 is strong in both, line 1 only in emission, line 2 only in
    # absorption and line 3 in neither.
    lines = _lines([1.0, 1e-3, 1e-12, 1e-12], [1.0, 1e-12, 1e-3, 1e-12])

    kept = rad._strong_lines(lines, 1e-6)

    assert kept.frequency.tolist() == lines.frequency[:3].tolist()
    assert kept.emission.tolist() == lines.emission[:3].tolist()
    assert kept.absorption.tolist() == lines.absorption[:3].tolist()
    assert kept.doppler_sigma.shape == kept.lorentz_hwhm.shape == (3,)


def test_a_threshold_of_zero_keeps_every_line():
    lines = _lines([1.0, 1e-300], [1.0, 1e-300])

    assert rad._strong_lines(lines, 0.0) is lines


def test_no_lines_or_no_strength_is_left_alone():
    assert rad._strong_lines(_lines([], []), 1e-9).frequency.size == 0
    silent = _lines([0.0, 0.0], [0.0, 0.0])
    assert rad._strong_lines(silent, 1e-9).frequency.size == 2


@pytest.mark.parametrize("threshold", [-1e-9, 1.0, 2.0, np.nan])
def test_an_invalid_threshold_is_refused(oxygen, threshold):
    with pytest.raises(ValueError, match="line threshold"):
        rad._strong_lines(_lines([1.0], [1.0]), threshold)
    with pytest.raises(ValueError, match="line threshold"):
        oxygen.calculate_net_emission_coefficient(
            0.01, line_threshold=threshold
        )


def test_weaker_lines_are_left_out_as_the_threshold_rises(oxygen):
    counts = [
        rad._spectral_lines(oxygen, threshold).frequency.size
        for threshold in (0.0, 1e-9, 1e-6, 1e-3)
    ]

    assert counts == sorted(counts, reverse=True)
    assert counts[0] > counts[1] > counts[2] > counts[3] > 0


def test_the_default_leaves_out_lines_but_not_the_emission(oxygen):
    everything = rad._spectral_lines(oxygen, 0.0)
    default = rad._spectral_lines(oxygen, 1e-9)

    assert default.frequency.size < everything.frequency.size
    assert default.emission.sum() == pytest.approx(
        everything.emission.sum(), rel=1e-6
    )
    assert default.absorption.sum() == pytest.approx(
        everything.absorption.sum(), rel=1e-6
    )
    # The total is a direct sum over every line, whatever the threshold.
    total = oxygen.calculate_total_emission_coefficient(continuum=False)
    assert total == pytest.approx(everything.emission.sum(), rel=1e-12)


def test_results_hardly_change_with_the_default_threshold(oxygen):
    # A narrow wing cutoff keeps the calculation without the threshold quick,
    # while the comparison is still of the same calculation both ways.
    radii = [1e-3, 0.1]
    exact_net = oxygen.calculate_net_emission_coefficient(
        radii, wing_cutoff=10, line_threshold=0
    )
    net = oxygen.calculate_net_emission_coefficient(radii, wing_cutoff=10)
    np.testing.assert_allclose(net, exact_net, rtol=1e-3)

    for path_length in (0.0, 1.0):
        exact = oxygen.calculate_band_coefficients(
            EDGES, path_length, wing_cutoff=10, line_threshold=0
        )
        approximate = oxygen.calculate_band_coefficients(
            EDGES, path_length, wing_cutoff=10
        )
        np.testing.assert_allclose(approximate, exact, rtol=1e-3)


def test_spectra_at_chosen_wavelengths_keep_every_line_by_default(oxygen):
    wavelengths = np.geomspace(1e-7, 1e-6, 200)
    kappa = oxygen.calculate_absorption_coefficient(wavelengths)
    emission = oxygen.calculate_spectral_emission_coefficient(wavelengths)

    every = oxygen.calculate_absorption_coefficient(
        wavelengths, line_threshold=0
    )
    assert np.array_equal(kappa, every)
    assert np.array_equal(
        emission,
        oxygen.calculate_spectral_emission_coefficient(
            wavelengths, line_threshold=0
        ),
    )
    # A threshold can still be asked for, and only changes them a little.
    pruned = oxygen.calculate_absorption_coefficient(
        wavelengths, line_threshold=1e-9
    )
    np.testing.assert_allclose(pruned, kappa, rtol=1e-2)


def test_rosseland_mean_accepts_the_keyword(oxygen):
    exact = oxygen.calculate_rosseland_mean_absorption(
        EDGES, wing_cutoff=10, line_threshold=0
    )
    default = oxygen.calculate_rosseland_mean_absorption(EDGES, wing_cutoff=10)

    assert default.shape == exact.shape
    np.testing.assert_allclose(default, exact, rtol=1e-2)
