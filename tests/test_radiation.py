"""Tests for spectral emission and absorption."""

import numpy as np
import pytest
from scipy.integrate import trapezoid  # type: ignore
from scipy.special import i0e, voigt_profile  # type: ignore

import minplascalc as mpc
from minplascalc import functions_radiation as rad
from minplascalc import units as u

NM = 1e-9


def _oxygen(T=10000):
    return mpc.mixture.lte_from_names(
        ["O2", "O2+", "O", "O-", "O+", "O++"],
        x0=[1, 0, 0, 0, 0, 0],
        T=T,
        P=101325,
    )


@pytest.fixture(scope="module")
def oxygen():
    return _oxygen()


@pytest.mark.parametrize("T", [3000, 10000, 20000])
def test_integrated_spectrum_matches_thin_emission(oxygen, T):
    """With no absorption, the line spectrum must add up to the line total."""
    oxygen.T = T
    lines = rad._spectral_lines(oxygen)
    total = oxygen.calculate_total_emission_coefficient(continuum=False)
    assert lines.emission.sum() == pytest.approx(total, rel=1e-12)

    # Leave out the weak lines to keep the many wavelengths quick.
    strong = rad._spectral_lines(oxygen, 1e-9)
    wavelengths = u.c / rad._line_resolving_frequencies(strong, 1000.0)[::-1]
    spectrum = oxygen.calculate_spectral_emission_coefficient(
        wavelengths, continuum=False, line_threshold=1e-9
    )

    assert trapezoid(spectrum, wavelengths) == pytest.approx(total, rel=0.003)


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

    kappa = rad._sum_line_profiles(
        centre + offsets, line, line.absorption, cutoff
    )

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


def test_continuum_constants_match_boulos():
    """Constants quoted with equations 8.87 and 8.99 of Boulos 1994."""
    assert rad._ELECTRON_ION_EMISSION == pytest.approx(5.44692e-52, rel=1e-3)
    assert rad._ELECTRON_NEUTRAL_EMISSION == pytest.approx(
        3.4213e-43, rel=1e-3
    )
    # Hydrogen ground state photoionisation cross section (Kramers).
    assert rad._KRAMERS_CROSS_SECTION == pytest.approx(7.91e-22, rel=1e-3)


def _hydrogen_plasma(T):
    """Hydrogen with every level of the first six shells, and no lines."""
    rydberg = rad._RYDBERG
    # One entry per shell, with statistical weight 2J + 1 = 2 n^2.
    levels = [(n**2 - 0.5, rydberg * (1 - 1 / n**2)) for n in range(1, 7)]
    common = dict(
        stoichiometry={"H": 1},
        molar_mass=1.008e-3,
        polarisability=0.667e-30,
        multiplicity=2,
        effective_electrons=None,
        electron_cross_section=None,
        emission_lines=[],
        sources=[],
    )
    atom = mpc.species.Monatomic(
        name="H",
        charge_number=0,
        ionisation_energy=rydberg,
        energy_levels=levels,
        **common,
    )
    # One level so the partition function is 1. Its made-up ionisation energy
    # keeps it from absorbing anywhere the tests look.
    proton = mpc.species.Monatomic(
        name="H+",
        charge_number=1,
        ionisation_energy=100 * rydberg,
        energy_levels=[(0.0, 0.0)],
        **common,
    )
    return mpc.mixture.LTE(
        [atom, proton], [1, 0], T, 101325, 1e20, 1e-10, 1000
    )


def _continuum_emission_per_frequency(mix, frequencies):
    wavelengths = u.c / frequencies
    return (
        rad._continuum_absorption(mix, frequencies)
        * rad._planck_wavelength(mix.T, wavelengths)
        * wavelengths**2
        / u.c
    )


def _kramers_scale(mix):
    """C1 n_e n_i / sqrt(T) for the hydrogen plasma."""
    densities = mix.calculate_composition()
    proton, electron = densities[1], densities[2]
    return rad._ELECTRON_ION_EMISSION * electron * proton / np.sqrt(mix.T)


@pytest.mark.parametrize("T", [8000, 15000])
def test_hydrogen_continuum_is_flat_at_low_frequency(T):
    """The Kramers-Unsold result: emission independent of frequency."""
    mix = _hydrogen_plasma(T)
    # Photon energies below the continuum limit of 1.11 eV.
    frequencies = np.array([1e12, 1e13, 1e14, 2.5e14])

    emission = _continuum_emission_per_frequency(mix, frequencies)

    np.testing.assert_allclose(emission, _kramers_scale(mix), rtol=1e-6)


@pytest.mark.parametrize("T", [8000, 15000])
def test_hydrogen_continuum_matches_sum_over_all_shells(T):
    """Level-by-level sum plus integral agrees with the infinite sum."""
    mix = _hydrogen_plasma(T)
    photon_energy = np.array([2.0, 5.0, 12.0, 20.0, 40.0]) * u.eV_to_J
    kbt = u.k_b * T

    n = np.arange(1, 100001)
    binding = rad._RYDBERG / n**2
    shells = 2 * binding / (n * kbt) * np.exp(binding / kbt)
    expected = [
        _kramers_scale(mix)
        * np.exp(-energy / kbt)
        # free-free, then recombination into every shell that can emit it
        * (1 + shells[binding <= energy].sum())
        for energy in photon_energy
    ]

    emission = _continuum_emission_per_frequency(mix, photon_energy / u.h)

    np.testing.assert_allclose(emission, expected, rtol=0.02)


def test_photoionisation_edge_in_oxygen(oxygen):
    """Absorption steps up where the ground state can be ionised."""
    oxygen.T = 10000
    threshold = oxygen.species[2].ionisation_energy / u.h
    below, above = rad._continuum_absorption(
        # 0.99 is below every fine-structure level of the ground term.
        oxygen,
        np.array([0.99, 1.001]) * threshold,
    )
    assert above > 5 * below


@pytest.mark.parametrize("T", [1000, 5000, 30000])
def test_continuum_is_finite_and_positive(oxygen, T):
    oxygen.T = T
    kappa = rad._continuum_absorption(oxygen, np.logspace(11, 18, 500))
    assert np.all(np.isfinite(kappa))
    assert np.all(kappa >= 0)


def test_continuum_can_be_switched_off(oxygen):
    oxygen.T = 10000
    wavelengths = np.linspace(100 * NM, 900 * NM, 500)

    total = oxygen.calculate_absorption_coefficient(wavelengths)
    lines = oxygen.calculate_absorption_coefficient(
        wavelengths, continuum=False
    )

    np.testing.assert_allclose(
        total - lines,
        rad._continuum_absorption(oxygen, u.c / wavelengths),
        rtol=1e-8,
        atol=1e-12 * total.max(),
    )


@pytest.mark.parametrize("continuum", [True, False])
@pytest.mark.parametrize("T", [3000, 10000, 25000])
def test_net_emission_at_zero_radius_is_total_emission(oxygen, T, continuum):
    oxygen.T = T

    result = oxygen.calculate_net_emission_coefficient(
        [0.0, 1e-3], continuum=continuum
    )

    assert result[0] == oxygen.calculate_total_emission_coefficient(
        continuum=continuum
    )
    assert result[1] < result[0]


@pytest.mark.parametrize("continuum", [True, False])
@pytest.mark.parametrize("T", [3000, 10000, 25000])
def test_total_emission_matches_the_integrated_spectrum(oxygen, T, continuum):
    """A vanishing radius integrates the spectrum instead of summing."""
    oxygen.T = T

    integrated = oxygen.calculate_net_emission_coefficient(
        1e-15, continuum=continuum
    )

    total = oxygen.calculate_total_emission_coefficient(continuum=continuum)
    assert integrated == pytest.approx(total, rel=0.005)


def test_net_emission_at_zero_radius_includes_continuum(oxygen):
    oxygen.T = 15000
    frequencies = np.geomspace(1e10, 1e17, 200000)
    continuum = trapezoid(
        _continuum_emission_per_frequency(oxygen, frequencies), frequencies
    )

    total = oxygen.calculate_net_emission_coefficient(0.0)
    lines = oxygen.calculate_net_emission_coefficient(0.0, continuum=False)

    assert total - lines == pytest.approx(continuum, rel=0.005)


@pytest.mark.parametrize("optical_depth", [0.01, 1, 10, 100])
def test_net_emission_of_one_lorentzian_line(
    oxygen, monkeypatch, optical_depth
):
    """Exact result for a single Lorentzian line (Ladenburg and Reiche)."""
    oxygen.T = 20000
    frequency, hwhm, emission = 5e14, 1e9, 1e3
    wavelength = np.array([u.c / frequency])
    planck = rad._planck_wavelength(oxygen.T, wavelength) * wavelength**2 / u.c
    line = rad._SpectralLines(
        frequency=np.array([frequency]),
        emission=np.array([emission]),
        absorption=emission / planck,
        doppler_sigma=np.array([1.0]),  # negligible
        lorentz_hwhm=np.array([hwhm]),
    )
    monkeypatch.setattr(rad, "_spectral_lines", lambda mix, _: line)
    # Radius that gives the requested optical depth at line centre.
    radius = optical_depth * np.pi * hwhm / line.absorption[0]

    result = oxygen.calculate_net_emission_coefficient(
        radius, wing_cutoff=1e4, continuum=False
    )

    expected = emission * i0e(optical_depth / 2)
    assert result == pytest.approx(expected, rel=0.005)


def test_net_emission_falls_with_radius(oxygen):
    oxygen.T = 10000
    radii = np.array([[0, 1e-4], [1e-3, 1e-2]])

    result = oxygen.calculate_net_emission_coefficient(radii)
    single = oxygen.calculate_net_emission_coefficient(1e-3)

    assert result.shape == radii.shape
    assert np.all(np.diff(result.ravel()) < 0)
    assert result[-1, -1] > 0
    assert isinstance(single, float)
    assert single == pytest.approx(result[1, 0], rel=1e-12)


def test_net_emission_hardly_depends_on_wing_cutoff(oxygen):
    oxygen.T = 10000
    radii = [1e-3, 2e-2, 0.1]
    standard = oxygen.calculate_net_emission_coefficient(radii)

    for cutoff in (300, 3000):
        other = oxygen.calculate_net_emission_coefficient(
            radii, wing_cutoff=cutoff
        )
        # With the long line lists of the demo species, narrowing the wings
        # to 300 half widths lowers the result by 3.7 %.
        np.testing.assert_allclose(other, standard, rtol=0.05)


@pytest.mark.parametrize("T", [1000, 25000])
def test_spectrum_and_net_emission_are_finite(T):
    # A new mixture, since the composition solver can fail to get from a very
    # low temperature to a very high one.
    oxygen = _oxygen(T)
    wavelengths = np.logspace(-8, -4, 2000)

    for values in (
        oxygen.calculate_absorption_coefficient(wavelengths),
        oxygen.calculate_spectral_emission_coefficient(wavelengths),
        oxygen.calculate_net_emission_coefficient([0, 1e-3, 1]),
    ):
        assert np.all(np.isfinite(values))
        assert np.all(values >= 0)


@pytest.mark.parametrize("bad", [-1e-3, np.inf, np.nan])
def test_net_emission_rejects_bad_radius(oxygen, bad):
    with pytest.raises(ValueError):
        oxygen.calculate_net_emission_coefficient(bad)
