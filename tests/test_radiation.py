"""Tests for spectral line emission and absorption."""

import numpy as np
import pytest
from scipy.integrate import trapezoid  # type: ignore
from scipy.special import voigt_profile  # type: ignore

import minplascalc as mpc
from minplascalc import functions_radiation as rad
from minplascalc import units as u

NM = 1e-9


@pytest.fixture(scope="module")
def oxygen():
    return mpc.mixture.lte_from_names(
        ["O2", "O2+", "O", "O-", "O+", "O++"],
        x0=[1, 0, 0, 0, 0, 0],
        T=10000,
        P=101325,
    )


@pytest.mark.parametrize("T", [3000, 10000, 20000])
def test_integrated_spectrum_matches_thin_emission(oxygen, T):
    """With no absorption, the spectrum must add up to the line total."""
    oxygen.T = T
    lines = rad._spectral_lines(oxygen)
    wavelengths = u.c / rad._line_resolving_frequencies(lines, 1000.0)[::-1]

    spectrum = oxygen.calculate_spectral_emission_coefficient(wavelengths)

    total = oxygen.calculate_total_emission_coefficient()
    assert lines.emission.sum() == pytest.approx(total, rel=1e-12)
    assert trapezoid(spectrum, wavelengths) == pytest.approx(total, rel=0.01)


def test_line_strengths_satisfy_kirchhoff(oxygen):
    oxygen.T = 10000
    lines = rad._spectral_lines(oxygen)
    present = lines.emission > 0

    wavelengths = u.c / lines.frequency[present]
    planck_per_frequency = (
        rad._planck_wavelength(oxygen.T, wavelengths) * wavelengths**2 / u.c
    )

    np.testing.assert_allclose(
        lines.emission[present],
        lines.absorption[present] * planck_per_frequency,
        rtol=1e-10,
    )


@pytest.mark.parametrize("gamma_over_sigma", [1e-4, 0.1, 1.0, 10.0, 1e3])
def test_single_line_profile_matches_voigt(gamma_over_sigma):
    sigma = 2e10
    gamma = gamma_over_sigma * sigma
    centre, strength, cutoff = 1e15, 3.0, 1000.0
    line = rad._SpectralLines(
        *(np.array([v]) for v in (centre, 0.0, strength, sigma, gamma))
    )
    reach = cutoff * line.voigt_hwhm[0]
    offsets = reach * np.concatenate(
        [[-1.01], -np.logspace(-6, -0.001, 300)[::-1], [0.0]]
        + [np.logspace(-6, -0.001, 300), [1.01]]
    )

    kappa = rad._line_absorption(centre + offsets, line, cutoff)

    assert kappa[0] == 0 and kappa[-1] == 0
    exact = strength * voigt_profile((centre + offsets) - centre, sigma, gamma)
    np.testing.assert_allclose(kappa[1:-1], exact[1:-1], rtol=2e-5)


@pytest.mark.parametrize(
    "wavelength, upper_eV, measured_fwhm",
    [
        (746.8 * NM, 11.996, 0.124 * NM),
        (493.5 * NM, 13.202, 0.269 * NM),
    ],
)
def test_stark_width_estimate_nitrogen(wavelength, upper_eV, measured_fwhm):
    """Compare with the N I widths quoted in section 8.3.2 of Boulos 1994.

    At 13 200 K and an electron density of 1.05e23 m^-3. The estimate is only
    expected to be good to about a factor of two.
    """
    upper = upper_eV * u.eV_to_J
    energies = np.array([upper, upper - u.h * u.c / wavelength])
    radii = rad._mean_square_radius(energies, 14.534 * u.eV_to_J, 1)

    hwhm = rad._stark_hwhm(13200, 1.05e23, radii.sum())

    fwhm_wavelength = 2 * hwhm * wavelength**2 / u.c
    assert 0.5 < fwhm_wavelength / measured_fwhm < 2.0


def test_resonance_width_helium():
    """Worked example from the NIST Atomic Spectroscopy compendium.

    He I 667.8 nm, broadened through the 58.4 nm resonance transition at a
    ground state density of 1e24 m^-3, has a width of 0.036 Angstrom.
    """
    # f = 0.2762 for the 58.4 nm line, i.e. g*A = 5.40e9 s^-1.
    fwhm = rad._resonance_fwhm(58.43 * NM, 5.40e9, 1, 3, 1e24)

    fwhm_wavelength = fwhm * (667.8 * NM) ** 2 / u.c
    assert fwhm_wavelength == pytest.approx(0.0036 * NM, rel=0.02)


def test_mean_square_radius_of_hydrogen_ground_state():
    ground = np.array([0.0])
    radius = rad._mean_square_radius(ground, rad._RYDBERG, 1)
    assert radius[0] == pytest.approx(3.0)


def test_absorption_coefficient_keeps_shape_and_order(oxygen):
    oxygen.T = 10000
    wavelengths = np.linspace(100 * NM, 900 * NM, 2000)
    shuffled = np.random.default_rng(1).permutation(wavelengths)

    kappa = oxygen.calculate_absorption_coefficient(wavelengths)
    reshaped = oxygen.calculate_absorption_coefficient(
        shuffled.reshape(40, 50)
    )

    assert kappa.shape == wavelengths.shape
    assert reshaped.shape == (40, 50)
    assert np.all(kappa >= 0) and kappa.max() > 0
    np.testing.assert_array_equal(
        reshaped.ravel()[np.argsort(shuffled)], kappa
    )


def test_resonance_line_is_strongly_absorbed(oxygen):
    """The O I 130.2 nm resonance line is opaque over millimetres."""
    oxygen.T = 10000
    centre, wing = oxygen.calculate_absorption_coefficient(
        [130.2168 * NM, 131.5 * NM]
    )
    assert centre > 1e4
    assert wing < 1e-2 * centre


def test_absorption_coefficient_without_lines():
    molecules = mpc.mixture.lte_from_names(
        ["O2"], x0=[1], T=1000, P=101325, electrons_yn=False
    )
    kappa = molecules.calculate_absorption_coefficient([200 * NM, 500 * NM])
    np.testing.assert_array_equal(kappa, 0)


@pytest.mark.parametrize("bad", [0.0, -500 * NM, np.nan])
def test_absorption_coefficient_rejects_bad_wavelengths(oxygen, bad):
    with pytest.raises(ValueError, match="positive"):
        oxygen.calculate_absorption_coefficient([500 * NM, bad])
