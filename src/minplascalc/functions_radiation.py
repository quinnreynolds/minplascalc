"""Radiation functions module.

Spectral quantities include spectral lines, the continuum from free-free
and free-bound transitions, and absorption by molecules whose species data
holds tabulated cross sections. Wavelengths are vacuum wavelengths.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy
from numba import njit  # type: ignore
from scipy.integrate import trapezoid  # type: ignore
from scipy.special import voigt_profile  # type: ignore

from minplascalc import units as u
from minplascalc.functions_transport import Qe

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from minplascalc.mixture import LTE
    from minplascalc.species import Species

# Bohr radius (m) and Rydberg energy (J).
_BOHR_RADIUS = 4 * u.pi * u.epsilon_0 * u.hbar**2 / (u.m_e * u.e**2)
_RYDBERG = u.hbar**2 / (2 * u.m_e * _BOHR_RADIUS**2)

# Photoionisation cross section of the hydrogen-like ground state at threshold,
# in Kramers' approximation (m^2).
_FINE_STRUCTURE = u.e**2 / (4 * u.pi * u.epsilon_0 * u.hbar * u.c)
_KRAMERS_CROSS_SECTION = (
    64 * u.pi * _FINE_STRUCTURE * _BOHR_RADIUS**2 / (3 * numpy.sqrt(3))
)

# Constant in the electron-ion continuum emission coefficient (equation 8.87 of
# [Boulos1994]_), 5.44e-52 J.m^3.K^0.5.sr^-1.
_ELECTRON_ION_EMISSION = (
    16
    * u.pi
    * u.e**6
    / (
        3
        * u.c**3
        * numpy.sqrt(6 * u.pi * u.m_e**3 * u.k_b)
        * (4 * u.pi * u.epsilon_0) ** 3
    )
)

# Constant in the electron-neutral free-free emission coefficient
# (equation 8.99 of [Boulos1994]_), 3.42e-43 J.m.K^-1.5.sr^-1.
_ELECTRON_NEUTRAL_EMISSION = (
    32
    * u.e**2
    / (3 * u.c**3 * 4 * u.pi * u.epsilon_0)
    * (u.k_b / (2 * u.pi * u.m_e)) ** 1.5
)

# Bound levels with a larger effective quantum number than this are not summed
# one by one in the continuum, but treated as a continuous distribution. The
# level lists are incomplete close to the ionisation limit.
_CONTINUUM_N_EFF = 3.5

# Photon energy bins (J) onto which tabulated photoionisation cross sections
# are averaged. About 0.2 % wide, which resolves the resonances well enough.
_CROSS_SECTION_BINS = numpy.geomspace(0.5, 500, 3501) * u.eV_to_J

# Frequency grid for integrating over the whole spectrum: lowest frequency (Hz)
# and number of logarithmically spaced points added between the lines.
_MIN_FREQUENCY = 1e10
_CONTINUUM_POINTS = 4000

# Extra points in each band of a band model, for bands that are narrow or lie
# outside the range of that grid.
_BAND_POINTS = 200

# Largest squared effective quantum number used in the width estimates. Levels
# close to (or above) the ionisation limit would otherwise give unbounded
# widths.
_MAX_N_EFF_SQUARED = 100.0

# Levels this close to the lowest level are counted as part of the ground term
# when looking for resonance transitions.
_GROUND_TERM_WIDTH = 0.2 * u.eV_to_J

# Effective Gaunt factor in the semi-empirical Stark width: Griem's low-energy
# value.
_STARK_GAUNT_FACTOR = 0.2

# Relative difference allowed between the wavelength and upper level energy of
# a tabulated Stark width and those of its emission line, so that values
# rounded to six figures still match.
_LINE_MATCH_TOLERANCE = 1e-5

# Where (offset^2 + gamma^2) exceeds this many squared Doppler standard
# deviations, the Voigt profile is evaluated from its asymptotic (Lorentzian
# wing) expansion.
_VOIGT_ASYMPTOTIC_LIMIT = 40.0


def total_emission_coefficient(mix: "LTE", continuum: bool = True) -> float:
    r"""
    Compute the LTE total radiation emission coefficient of the plasma.

    This is the emission of an optically thin plasma: spectral lines, the
    free-free and free-bound continuum, and any tabulated absorption cross
    sections of molecules. It is the same as
    :func:`net_emission_coefficient` with a radius of zero.

    Parameters
    ----------
    mix : LTE
        Plasma mixture object containing species and temperature information.
    continuum : bool, optional
        Include continuum emission (default True).

    Returns
    -------
    float
        The total radiation emission coefficient in W/m^3/sr.

    Notes
    -----
    The explicit expression for the emission coefficient of a spectral line
    emitted by an atom or an ion as a function of temperature is given by
    equation 5 of chapter 20 of [Boulos2023]_,
    (and also at eq. 75 of chapter 7 of [Boulos2023]_):

    .. math::

        \varepsilon_L=\frac{1}{4 \pi} A_{u \ell}^r n_r \frac{g_{r u}}{Q_r}
                \exp \left(- \frac{ E_{r u} }{k_b T} \right) h \nu_{u \ell}

    where:

    * :math:`\varepsilon_L` is the emission coefficient of the spectral line
      in :math:`\text{W.m}^{-3}.sr^{-1}`,
    * :math:`A_{u \ell}^r` is the Einstein coefficient (or transition
      probability) for spontaneous emission in :math:`\text{s}^{-1}`,
    * :math:`n_r` is the number density of the species,
      in :math:`\text{m}^{-3}`,
    * :math:`g_{r u}` is the statistical weight of the upper state,
    * :math:`Q_r` is the internal partition function of the species,
    * :math:`E_{r u}` is the energy of the upper state, in :math:`\text{J}`,
    * :math:`k_b` is Boltzmann's constant, in :math:`\text{J.K}^{-1}`,
    * :math:`T` is the temperature, in :math:`\text{K}`,
    * :math:`h` is Planck's constant, in :math:`\text{J.s}`,
    * :math:`\nu_{u \ell}` is the frequency of the transition,
      in :math:`\text{Hz}`,
    * :math:`\frac{1}{4 \pi}` is the solid angle, in :math:`\text{sr}`.


    Then, the emission of the spectral lines is calculated by summing the
    contributions of each emission line of each species in the mixture,
    using equation 6 of chapter 20 of [Boulos2023]_.

    The number densities of the species are calculated by the mixture object,
    and the internal partition functions are calculated using the species
    object.

    The formula used is derived from the Einstein coefficients for spontaneous
    emission and the Boltzmann distribution for the population of excited
    states.

    The emission coefficient of the lines is given by the following
    expression, expressing :math:`\nu_{u \ell}=\frac{c}{\lambda_{u \ell}}`:

    .. math::

        \varepsilon = \frac{h c}{4 \pi} \cdot \sum_i \left(
            \frac{n_i  A_{ij} }{Q_i \lambda_{ij}}
                \exp\left(-\frac{E_i}{k_B T}\right)
            \right)

    where:

    * :math:`\varepsilon` is the emission coefficient of the lines,
      in :math:`\text{W.m}^{-3}.sr^{-1}`,
    * :math:`h` is Planck's constant, in :math:`\text{J.s}`,
    * :math:`c` is the speed of light, in :math:`\text{m.s}^{-1}`,
    * :math:`\pi` is Pi,
    * :math:`n_i` is the number density of species :math:`i`,
      in :math:`\text{m}^{-3}`,
    * :math:`A_{ij}` is the Einstein coefficient for spontaneous emission,
      in :math:`\text{s}^{-1}`,
    * :math:`E_i` is the energy of the upper state, in :math:`\text{J}`,
    * :math:`k_B` is Boltzmann's constant, in :math:`\text{J.K}^{-1}`,
    * :math:`T` is the temperature, in :math:`\text{K}`,
    * :math:`Q_i` is the internal partition function of species :math:`i`,
    * :math:`\lambda_{ij}` is the wavelength of the transition,
      in :math:`\text{m}`.

    To this is added the integral of :math:`\kappa'_\nu B_\nu` over all
    frequencies, where :math:`\kappa'_\nu` is the absorption coefficient of
    the continuum and of the tabulated cross sections (see
    :func:`absorption_coefficient`, which also lists the approximations made).

    See Also
    --------
    net_emission_coefficient : Accounts for self-absorption in plasma of a
        given size.
    """
    # Calculate the number densities of species in the mixture.
    state = mix._equilibrium_state()
    nd = state.number_densities

    # Initialize the emission coefficient of the lines.
    line_emission = 0.0

    # Calculate the pre-constant of the emission line.
    line_pre_constant = u.h * u.c / (4 * u.pi)

    beta = 1 / (u.k_b * mix.T)  # Inverse temperature, in J^-1.

    # Iterate over species and their number densities (excluding electrons)
    ndloc, sploc = mix._get_species_for_iteration(nd)
    for nv, species in zip(ndloc, sploc):
        # Wavelength, g*A and upper state energy for every line at once.
        wavelength, gA, Ek = species._emission_line_columns
        if wavelength.size == 0:
            continue

        # Calculate the internal partition function of the species at the given
        # temperature.
        Qi = species.internal_partition_function(mix.T, 0)

        # Sum the contributions of this species' emission lines.
        line_emission += (
            line_pre_constant
            * nv
            / Qi
            * (gA / wavelength @ numpy.exp(-beta * Ek))
        )

    # Everything else has no lines to add up, so integrate it.
    frequencies = _smooth_frequencies(mix)
    kappa = _tabulated_absorption(mix, frequencies)
    if continuum:
        kappa += _continuum_absorption(mix, frequencies)
    planck = numpy.exp(_log_planck_frequency(mix.T, frequencies))
    return float(line_emission + trapezoid(kappa * planck, frequencies))


@dataclass(frozen=True)
class _SpectralLines:
    """Every spectral line in a mixture at its current state, as columns."""

    # Line centre frequency, in Hz.
    frequency: numpy.ndarray
    # Frequency-integrated emission coefficient, in W.m^-3.sr^-1.
    emission: numpy.ndarray
    # Frequency-integrated absorption coefficient, in Hz.m^-1.
    absorption: numpy.ndarray
    # Standard deviation of the Gaussian (Doppler) profile, in Hz.
    doppler_sigma: numpy.ndarray
    # Half width at half maximum of the Lorentzian profile, in Hz.
    lorentz_hwhm: numpy.ndarray

    @property
    def voigt_hwhm(self) -> numpy.ndarray:
        """Half width at half maximum of the Voigt profile, in Hz.

        Uses the approximation of Olivero and Longbothum (1977).
        """
        gaussian = self.doppler_sigma * numpy.sqrt(2 * numpy.log(2))
        lorentzian = self.lorentz_hwhm
        return 0.5346 * lorentzian + numpy.sqrt(
            0.2166 * lorentzian**2 + gaussian**2
        )


def _mean_square_radius(
    level_energy: numpy.ndarray, ionisation_energy: float, core_charge: int
) -> numpy.ndarray:
    r"""Estimate the mean square orbital radius of excited levels.

    Hydrogenic estimate, neglecting the orbital angular momentum (which is not
    stored in the species data):

    .. math::

        \frac{\langle r^2 \rangle}{a_0^2}
            = \frac{n_*^2 (5 n_*^2 + 1)}{2 z^2},
        \qquad
        n_*^2 = \frac{z^2 E_H}{E_{ion} - E}

    Parameters
    ----------
    level_energy : numpy.ndarray
        Energies of the levels above the ground state, in J.
    ionisation_energy : float
        Ionisation energy of the species, in J.
    core_charge : int
        Charge of the core seen by the excited electron (1 for neutrals).

    Returns
    -------
    numpy.ndarray
        Mean square radius in units of the squared Bohr radius.
    """
    binding = ionisation_energy - level_energy
    floor = core_charge**2 * _RYDBERG / _MAX_N_EFF_SQUARED
    n_eff_sq = core_charge**2 * _RYDBERG / numpy.maximum(binding, floor)
    return n_eff_sq * (5 * n_eff_sq + 1) / (2 * core_charge**2)


def _stark_hwhm(
    T: float, electron_density: float, mean_square_radii: numpy.ndarray
) -> numpy.ndarray:
    r"""Estimate the electron impact (Stark) half width of spectral lines.

    Griem's semi-empirical formula [Griem1968]_ (equation 36 of
    [Menart1996]_), with the sum over perturbing levels replaced by the mean
    square radius of the level and the Gaunt factor held at 0.2:

    .. math::

        \Delta\nu_{FWHM} = 0.7698 \frac{h a_0}{m_e}
            \sqrt{\frac{E_H}{\pi k_B}} \frac{n_e}{\sqrt{T}} \,
            \bar{g} \,
            \frac{\langle r^2 \rangle_u + \langle r^2 \rangle_l}{a_0^2}

    Broadening by ions is neglected.

    Parameters
    ----------
    T : float
        Temperature, in K.
    electron_density : float
        Electron number density, in m^-3.
    mean_square_radii : numpy.ndarray
        Sum of the upper and lower level mean square radii, in units of the
        squared Bohr radius.

    Returns
    -------
    numpy.ndarray
        Half width at half maximum, in Hz.
    """
    prefactor = (
        0.7698
        * u.h
        * _BOHR_RADIUS
        / u.m_e
        * numpy.sqrt(_RYDBERG / (u.pi * u.k_b))
    )
    fwhm = (
        prefactor
        * electron_density
        / numpy.sqrt(T)
        * _STARK_GAUNT_FACTOR
        * mean_square_radii
    )
    return fwhm / 2


def _match_stark_widths(
    species: "Species",
) -> list[tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]]:
    """Find the spectral line that each tabulated Stark width belongs to.

    The result is cached on the species.

    Parameters
    ----------
    species : Species
        A species with ``stark_widths`` data.

    Returns
    -------
    list of tuple
        For each entry: the indices of the matching emission lines, and the
        logarithms of the temperatures and of the full widths (m) per unit
        electron density.

    Raises
    ------
    ValueError
        If an entry matches no emission line, or its table is not valid.
    """
    data = species.stark_widths  # type: ignore[attr-defined]
    cached = getattr(species, "_stark_cache", None)
    if cached is not None and cached[0] is data:
        return cached[1]
    wavelength, _, upper_energy = species._emission_line_columns
    result = []
    for entry in data:
        description = (
            f"{species.name}: Stark width for the line at "
            f"{entry['wavelength']:.6g} m"
        )
        lines = numpy.flatnonzero(
            numpy.isclose(
                wavelength,
                entry["wavelength"],
                rtol=_LINE_MATCH_TOLERANCE,
                atol=0,
            )
            & numpy.isclose(
                upper_energy,
                entry["upper_energy"],
                rtol=_LINE_MATCH_TOLERANCE,
                atol=0,
            )
        )
        if lines.size == 0:
            raise ValueError(f"{description} matches no emission line.")
        temperatures = numpy.asarray(entry["temperatures"], float)
        widths = numpy.asarray(entry["widths"], float)
        if (
            temperatures.size == 0
            or temperatures.shape != widths.shape
            or numpy.any(numpy.diff(temperatures) <= 0)
            or numpy.any(widths <= 0)
        ):
            raise ValueError(
                f"{description} needs one positive width for each "
                "temperature, with temperatures in ascending order."
            )
        result.append(
            (
                lines,
                numpy.log(temperatures),
                numpy.log(widths / entry["electron_density"]),
            )
        )
    species._stark_cache = (data, result)  # type: ignore[attr-defined]
    return result


def _line_stark_hwhm(
    species: "Species",
    T: float,
    electron_density: float,
    mean_square_radii: numpy.ndarray,
) -> numpy.ndarray:
    """Stark half width of every emission line of a species.

    Tabulated widths from the species data are used where given, and the
    estimate of `_stark_hwhm` for all other lines.

    Parameters
    ----------
    species : Species
        The radiating species.
    T : float
        Temperature, in K.
    electron_density : float
        Electron number density, in m^-3.
    mean_square_radii : numpy.ndarray
        Sum of the upper and lower level mean square radii of each line, in
        units of the squared Bohr radius.

    Returns
    -------
    numpy.ndarray
        Half width at half maximum, in Hz.
    """
    hwhm = _stark_hwhm(T, electron_density, mean_square_radii)
    if getattr(species, "stark_widths", None) is None:
        return hwhm
    wavelength = species._emission_line_columns[0]
    for lines, log_temperatures, log_widths in _match_stark_widths(species):
        width = electron_density * numpy.exp(
            numpy.interp(numpy.log(T), log_temperatures, log_widths)
        )
        # From a full width in wavelength to a half width in frequency.
        hwhm[lines] = u.c * width / wavelength[lines] ** 2 / 2
    return hwhm


def _van_der_waals_hwhm(
    T: float,
    radiator_mass: float,
    mean_square_radius_change: numpy.ndarray,
    perturber_densities: numpy.ndarray,
    perturber_polarisabilities: numpy.ndarray,
    perturber_masses: numpy.ndarray,
) -> numpy.ndarray:
    r"""Estimate the van der Waals half width of spectral lines.

    Lindholm-Foley width with Unsold's estimate of the interaction constant,
    summed over all neutral perturbers (compare equation 22 of
    [Menart1996]_):

    .. math::

        \Delta\omega_{FWHM} = 8.08 \sum_p C_{6,p}^{2/5} \bar{v}_p^{3/5} n_p,
        \qquad
        C_{6,p} = \frac{e^2}{4 \pi \varepsilon_0 \hbar} \alpha_p
            \left( \langle r^2 \rangle_u - \langle r^2 \rangle_l \right)

    Parameters
    ----------
    T : float
        Temperature, in K.
    radiator_mass : float
        Mass of the radiating particle, in kg.
    mean_square_radius_change : numpy.ndarray
        Difference between the upper and lower level mean square radii, in
        units of the squared Bohr radius.
    perturber_densities : numpy.ndarray
        Number densities of the neutral species, in m^-3.
    perturber_polarisabilities : numpy.ndarray
        Polarisabilities of the neutral species, in m^3.
    perturber_masses : numpy.ndarray
        Particle masses of the neutral species, in kg.

    Returns
    -------
    numpy.ndarray
        Half width at half maximum, in Hz.
    """
    reduced_mass = (
        radiator_mass * perturber_masses / (radiator_mass + perturber_masses)
    )
    speed = numpy.sqrt(8 * u.k_b * T / (u.pi * reduced_mass))
    perturbers = numpy.sum(
        perturber_densities * perturber_polarisabilities**0.4 * speed**0.6
    )
    c6_per_polarisability = (
        u.e**2
        / (4 * u.pi * u.epsilon_0 * u.hbar)
        * _BOHR_RADIUS**2
        * numpy.abs(mean_square_radius_change)
    )
    angular_fwhm = 8.08 * c6_per_polarisability**0.4 * perturbers
    return angular_fwhm / (4 * u.pi)


def _resonance_fwhm(
    wavelength: numpy.ndarray,
    gA: numpy.ndarray,
    g_lower: numpy.ndarray,
    g_upper: numpy.ndarray,
    lower_density: numpy.ndarray,
) -> numpy.ndarray:
    r"""Estimate the resonance broadening caused by resonance transitions.

    The estimate given by [NISTSpectroscopy]_, written in frequency units:

    .. math::

        \Delta\nu_{FWHM} = 8.6 \times 10^{-16} \, c
            \sqrt{\frac{g_i}{g_k}} \lambda_r f_r n_i

    The width applies to any line that starts or ends on the upper level of
    the resonance transition.

    Parameters
    ----------
    wavelength : numpy.ndarray
        Wavelengths of the resonance transitions, in m.
    gA : numpy.ndarray
        Statistical weight of the upper level times the transition
        probability, in s^-1.
    g_lower : numpy.ndarray
        Statistical weights of the lower (ground term) levels.
    g_upper : numpy.ndarray
        Statistical weights of the upper levels.
    lower_density : numpy.ndarray
        Number densities of particles in the lower levels, in m^-3.

    Returns
    -------
    numpy.ndarray
        Full width at half maximum, in Hz.
    """
    oscillator_strength = (
        u.epsilon_0
        * u.m_e
        * u.c
        * wavelength**2
        / (2 * u.pi * u.e**2)
        * gA
        / g_lower
    )
    return (
        8.6e-16
        * u.c
        * numpy.sqrt(g_lower / g_upper)
        * wavelength
        * oscillator_strength
        * lower_density
    )


def _nearest_level(
    level_energies: numpy.ndarray, energies: numpy.ndarray
) -> numpy.ndarray:
    """Return the index of the level closest in energy to each value."""
    order = numpy.argsort(level_energies)
    ordered = level_energies[order]
    above = numpy.clip(
        numpy.searchsorted(ordered, energies), 1, len(ordered) - 1
    )
    below = above - 1
    closest = numpy.where(
        energies - ordered[below] < ordered[above] - energies, below, above
    )
    return order[closest]


def _natural_and_resonance_hwhm(
    species: "Species", number_density: float, T: float, partition: float
) -> numpy.ndarray:
    """Half widths of a species' lines that depend on its level structure.

    Natural broadening (from the transition probabilities in the line list) and
    resonance broadening. Both need the statistical weights of the levels, so
    species without energy level data get zero.

    Parameters
    ----------
    species : Species
        The radiating species.
    number_density : float
        Number density of the species, in m^-3.
    T : float
        Temperature, in K.
    partition : float
        Internal partition function of the species at T.

    Returns
    -------
    numpy.ndarray
        Half width at half maximum of each line, in Hz.
    """
    wavelength, gA, upper_energy = species._emission_line_columns
    level_energies = getattr(species, "_level_energies", numpy.empty(0))
    if level_energies.size < 2:
        return numpy.zeros_like(wavelength)
    g = species._degeneracies  # type: ignore[attr-defined]
    n_levels = level_energies.size

    upper = _nearest_level(level_energies, upper_energy)
    lower = _nearest_level(
        level_energies, upper_energy - u.h * u.c / wavelength
    )

    # Natural width: total radiative decay rate of both levels.
    decay_rate = numpy.bincount(
        upper, weights=gA / g[upper], minlength=n_levels
    )
    natural = (decay_rate[upper] + decay_rate[lower]) / (4 * u.pi)

    # Resonance width: levels with a transition to the ground term.
    ground = level_energies - level_energies.min() < _GROUND_TERM_WIDTH
    resonant = ground[lower] & ~ground[upper]
    lower_density = (
        number_density
        * g[lower]
        * numpy.exp(-level_energies[lower] / (u.k_b * T))
        / partition
    )
    fwhm = _resonance_fwhm(wavelength, gA, g[lower], g[upper], lower_density)
    level_fwhm = numpy.bincount(
        upper[resonant], weights=fwhm[resonant], minlength=n_levels
    )
    resonance = (level_fwhm[upper] + level_fwhm[lower]) / 2

    return natural + resonance


def _spectral_lines(mix: "LTE", threshold: float = 0.0) -> _SpectralLines:
    """Collect strengths and widths of the spectral lines in the mixture.

    Lines whose strength is not above ``threshold`` are left out; see
    `_strong_lines`. The default keeps every line.
    """
    T = mix.T
    kbt = u.k_b * T
    number_densities = mix._equilibrium_state().number_densities
    densities, heavy_species = mix._get_species_for_iteration(number_densities)
    # Electrons, where present, follow the heavy species.
    electron_density = float(number_densities[len(heavy_species) :].sum())

    neutral = [
        i for i, sp in enumerate(heavy_species) if sp.charge_number == 0
    ]
    perturber_densities = densities[neutral]
    perturber_polarisabilities = numpy.array(
        [heavy_species[i].polarisability for i in neutral]
    )
    perturber_masses = numpy.array(
        [heavy_species[i].molar_mass / u.N_a for i in neutral]
    )

    columns: list[list[numpy.ndarray]] = [[], [], [], [], []]
    for density, species in zip(densities, heavy_species):
        wavelength, gA, upper_energy = species._emission_line_columns
        if wavelength.size == 0:
            continue

        partition = species.internal_partition_function(T, 0)
        mass = species.molar_mass / u.N_a
        frequency = u.c / wavelength
        photon_energy = u.h * frequency
        lower_energy = upper_energy - photon_energy

        emission = (
            photon_energy
            / (4 * u.pi)
            * density
            / partition
            * gA
            * numpy.exp(-upper_energy / kbt)
        )
        # Written in terms of the lower level so that it stays finite when the
        # upper level population underflows. Equal to emission / B_nu.
        absorption = (
            wavelength**2
            / (8 * u.pi)
            * gA
            * density
            / partition
            * numpy.exp(-lower_energy / kbt)
            * -numpy.expm1(-photon_energy / kbt)
        )

        doppler_sigma = frequency * numpy.sqrt(kbt / mass) / u.c

        core_charge = max(species.charge_number + 1, 1)
        upper_r2 = _mean_square_radius(
            upper_energy, species.ionisation_energy, core_charge
        )
        lower_r2 = _mean_square_radius(
            lower_energy, species.ionisation_energy, core_charge
        )
        lorentz_hwhm = (
            _natural_and_resonance_hwhm(species, density, T, partition)
            + _line_stark_hwhm(
                species, T, electron_density, upper_r2 + lower_r2
            )
            + _van_der_waals_hwhm(
                T,
                mass,
                upper_r2 - lower_r2,
                perturber_densities,
                perturber_polarisabilities,
                perturber_masses,
            )
        )

        for column, values in zip(
            columns,
            (frequency, emission, absorption, doppler_sigma, lorentz_hwhm),
        ):
            column.append(values)

    lines = _SpectralLines(
        *(
            numpy.concatenate(column) if column else numpy.empty(0)
            for column in columns
        )
    )
    return _strong_lines(lines, threshold)


def _strong_lines(lines: _SpectralLines, threshold: float) -> _SpectralLines:
    """Keep the lines whose strength is above a fraction of the total.

    The strength of a line is the larger of its share of the total emission
    and of its share of the total absorption of all the lines, so that a line
    that matters for either is kept.

    Raises
    ------
    ValueError
        If the threshold is not a number from 0 up to, but not including, 1.
    """
    if not 0 <= threshold < 1:
        raise ValueError("The line threshold must be from 0 up to 1.")
    emission_total = lines.emission.sum()
    absorption_total = lines.absorption.sum()
    if threshold == 0 or not (emission_total > 0 and absorption_total > 0):
        return lines
    strength = numpy.maximum(
        lines.emission / emission_total, lines.absorption / absorption_total
    )
    keep = strength > threshold
    return _SpectralLines(
        lines.frequency[keep],
        lines.emission[keep],
        lines.absorption[keep],
        lines.doppler_sigma[keep],
        lines.lorentz_hwhm[keep],
    )


@njit(cache=True)
def _add_wings(
    kappa: numpy.ndarray,
    frequencies: numpy.ndarray,
    centre: numpy.ndarray,
    strength: numpy.ndarray,
    sigma: numpy.ndarray,
    gamma: numpy.ndarray,
    start: numpy.ndarray,
    stop: numpy.ndarray,
) -> None:
    """Add the wings of every line to the absorption coefficient, in place.

    Uses the Lorentzian with its leading Gaussian correction, and skips the
    points close to line centre where that expansion is not accurate (see
    `_add_cores`).
    """
    for i in range(centre.size):
        limit = (_VOIGT_ASYMPTOTIC_LIMIT * sigma[i]) ** 2
        gamma_sq = gamma[i] ** 2
        sigma_sq = sigma[i] ** 2
        amplitude = strength[i] * gamma[i] / numpy.pi
        for j in range(start[i], stop[i]):
            offset_sq = (frequencies[j] - centre[i]) ** 2
            d = offset_sq + gamma_sq
            if d > limit:
                correction = sigma_sq * (3 * offset_sq - gamma_sq) / (d * d)
                kappa[j] += amplitude / d * (1 + correction)


def _add_cores(
    total: numpy.ndarray,
    frequencies: numpy.ndarray,
    lines: _SpectralLines,
    strength: numpy.ndarray,
    reach: numpy.ndarray,
) -> None:
    """Add the full Voigt profile near the centre of every line, in place."""
    sigma = lines.doppler_sigma
    gamma = lines.lorentz_hwhm
    limit = (_VOIGT_ASYMPTOTIC_LIMIT * sigma) ** 2
    # Lines broad enough that the expansion holds everywhere have no core.
    half_width = numpy.sqrt(numpy.maximum(limit - gamma**2, 0))
    half_width = numpy.minimum(half_width, reach)
    start = numpy.searchsorted(frequencies, lines.frequency - half_width)
    stop = numpy.searchsorted(
        frequencies, lines.frequency + half_width, "right"
    )
    for i in numpy.flatnonzero((stop > start) & (half_width > 0)):
        offset = frequencies[start[i] : stop[i]] - lines.frequency[i]
        # Same test as in _add_wings, so each point is counted exactly once.
        core = offset**2 + gamma[i] ** 2 <= limit[i]
        total[start[i] : stop[i]][core] += strength[i] * voigt_profile(
            offset[core], sigma[i], gamma[i]
        )


def _sum_line_profiles(
    frequencies: numpy.ndarray,
    lines: _SpectralLines,
    strength: numpy.ndarray,
    wing_cutoff: float,
) -> numpy.ndarray:
    """Sum the Voigt profiles of all lines on a sorted grid.

    Parameters
    ----------
    frequencies : numpy.ndarray
        Frequencies in ascending order, in Hz.
    lines : _SpectralLines
        The spectral lines.
    strength : numpy.ndarray
        Frequency-integrated value of each line, for example its emission
        coefficient.
    wing_cutoff : float
        Each line contributes out to this many Voigt half widths from its
        centre.

    Returns
    -------
    numpy.ndarray
        Sum of strength times normalised profile at each frequency.
    """
    total = numpy.zeros_like(frequencies)
    reach = wing_cutoff * lines.voigt_hwhm * (1 + 5e-7)
    start = numpy.searchsorted(frequencies, lines.frequency - reach, "left")
    stop = numpy.searchsorted(frequencies, lines.frequency + reach, "right")
    _add_wings(
        total,
        frequencies,
        lines.frequency,
        strength,
        lines.doppler_sigma,
        lines.lorentz_hwhm,
        start,
        stop,
    )
    _add_cores(total, frequencies, lines, strength, reach)
    return total


def _line_resolving_frequencies(
    lines: _SpectralLines, wing_cutoff: float, points_per_side: int = 100
) -> numpy.ndarray:
    """Build a non-uniform frequency grid that resolves every line.

    Each line gets points that are dense at its centre and spread out
    geometrically into its wings, plus one point just beyond each cutoff so
    that the truncated profile integrates correctly.

    Parameters
    ----------
    lines : _SpectralLines
        The spectral lines.
    wing_cutoff : float
        Extent of each line in Voigt half widths.
    points_per_side : int, optional
        Number of points on each side of a line centre.

    Returns
    -------
    numpy.ndarray
        Frequencies in ascending order, in Hz.
    """
    inner = 0.25  # Scale of the dense central region, in half widths.
    offsets = inner * numpy.sinh(
        numpy.linspace(0, numpy.arcsinh(wing_cutoff / inner), points_per_side)
    )
    offsets[-1] = wing_cutoff
    offsets = numpy.append(offsets, wing_cutoff * (1 + 1e-6))
    offsets = numpy.concatenate([-offsets[:0:-1], offsets])
    frequencies = (
        lines.frequency[:, None] + lines.voigt_hwhm[:, None] * offsets
    ).ravel()
    return numpy.unique(frequencies[frequencies > 0])


def _continuum_limit(core_charge: int) -> float:
    """Binding energy below which levels are treated as continuous, in J."""
    return core_charge**2 * _RYDBERG / _CONTINUUM_N_EFF**2


def _bin_average(
    photon_energy: numpy.ndarray,
    cross_section: numpy.ndarray,
    edges: numpy.ndarray,
) -> numpy.ndarray:
    """Average a tabulated cross section over bins, keeping its integral.

    The cross section is linear between the tabulated points, zero below the
    first (the ionisation threshold), and falls off as the photon energy to
    the power -3 above the last.
    """
    if edges[-1] > photon_energy[-1]:
        tail = numpy.geomspace(photon_energy[-1], edges[-1], 200)[1:]
        cross_section = numpy.concatenate(
            [
                cross_section,
                cross_section[-1] * (photon_energy[-1] / tail) ** 3,
            ]
        )
        photon_energy = numpy.concatenate([photon_energy, tail])
    step = numpy.diff(photon_energy)
    mean = 0.5 * (cross_section[1:] + cross_section[:-1])
    integral = numpy.concatenate([[0.0], numpy.cumsum(mean * step)])
    slope = numpy.divide(
        numpy.diff(cross_section),
        step,
        out=numpy.zeros_like(step),
        where=step > 0,
    )
    # Integral from the threshold up to each bin edge, exact within a segment.
    x = numpy.clip(edges, photon_energy[0], photon_energy[-1])
    i = numpy.clip(
        numpy.searchsorted(photon_energy, x, "right") - 1, 0, step.size - 1
    )
    dx = x - photon_energy[i]
    at_edges = integral[i] + dx * (cross_section[i] + 0.5 * slope[i] * dx)
    return numpy.diff(at_edges) / numpy.diff(edges)


def _cross_section_table(
    species: "Species",
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Tabulated photoionisation data of a species on the common energy bins.

    Only states bound more tightly than the continuum limit are kept, as the
    rest are part of the electron-ion continuum. States given without cross
    sections get the hydrogen-like estimate. The result is cached on the
    species.

    Returns
    -------
    tuple of numpy.ndarray
        Statistical weights, energies of the states (J), and cross sections
        (m^2) with one row per state and one column per bin.
    """
    data = species.photoionisation_cross_sections  # type: ignore[attr-defined]
    cached = getattr(species, "_cross_section_cache", None)
    if cached is not None and cached[0] is data:
        return cached[1]
    core_charge = max(species.charge_number + 1, 1)
    limit = _continuum_limit(core_charge)
    ionisation_energy = species.ionisation_energy  # type: ignore[attr-defined]
    weights, energies, rows = [], [], []
    for state in data:
        tabulated = "cross_sections" in state
        if tabulated != ("photon_energies" in state):
            raise ValueError(
                f"{species.name}: a photoionisation state needs both "
                "photon_energies and cross_sections, or neither."
            )
        if tabulated:
            threshold = state["photon_energies"][0]
        else:
            threshold = ionisation_energy - state["energy"]
        if threshold < limit:
            continue
        if tabulated:
            photon_energy = numpy.asarray(state["photon_energies"], float)
            cross_section = numpy.asarray(state["cross_sections"], float)
        else:
            # The value at the threshold is enough: _bin_average continues it
            # as the photon energy to the power -3, as Kramers' formula does.
            photon_energy = numpy.array([threshold])
            cross_section = numpy.array(
                [
                    _KRAMERS_CROSS_SECTION
                    * numpy.sqrt(_RYDBERG / threshold)
                    / core_charge
                ]
            )
        weights.append(state["statistical_weight"])
        energies.append(state["energy"])
        rows.append(
            _bin_average(photon_energy, cross_section, _CROSS_SECTION_BINS)
        )
    result = (
        numpy.array(weights, dtype=float),
        numpy.array(energies, dtype=float),
        numpy.array(rows).reshape(len(rows), _CROSS_SECTION_BINS.size - 1),
    )
    species._cross_section_cache = (data, result)  # type: ignore[attr-defined]
    return result


def _photoionisation_absorption(
    species: "Species",
    number_density: float,
    T: float,
    partition: float,
    frequencies: numpy.ndarray,
) -> numpy.ndarray:
    r"""Absorption by photoionisation from the low-lying levels of a species.

    If the species has tabulated cross sections
    (``photoionisation_cross_sections``), they are used. Otherwise each level
    with a binding energy :math:`I_k` above the continuum limit is given the
    hydrogen-like (Kramers) cross section (equation 8.84 of [Boulos1994]_,
    with a Gaunt factor of one):

    .. math::

        \sigma_k(\nu) = \frac{64 \pi \alpha a_0^2}{3 \sqrt{3}}
            \frac{n_*}{z^2} \left( \frac{I_k}{h \nu} \right)^3,
        \qquad
        n_* = z \sqrt{\frac{E_H}{I_k}},
        \qquad
        h \nu \ge I_k

    Parameters
    ----------
    species : Species
        The absorbing atom or ion.
    number_density : float
        Number density of the species, in m^-3.
    T : float
        Temperature, in K.
    partition : float
        Internal partition function of the species at T.
    frequencies : numpy.ndarray
        Frequencies, in Hz.

    Returns
    -------
    numpy.ndarray
        Absorption coefficient before the correction for induced emission, in
        m^-1. Zero for species without energy level data.
    """
    if getattr(species, "photoionisation_cross_sections", None) is not None:
        g, energy, table = _cross_section_table(species)
        population = (
            number_density * g * numpy.exp(-energy / (u.k_b * T)) / partition
        )
        centres = numpy.sqrt(
            _CROSS_SECTION_BINS[1:] * _CROSS_SECTION_BINS[:-1]
        )
        return numpy.interp(
            u.h * frequencies, centres, population @ table, left=0, right=0
        )

    level_energies = getattr(species, "_level_energies", numpy.empty(0))
    if level_energies.size == 0:
        return numpy.zeros_like(frequencies)
    core_charge = max(species.charge_number + 1, 1)
    binding = species.ionisation_energy - level_energies
    included = binding >= _continuum_limit(core_charge)
    binding = binding[included]
    population = (
        number_density
        * species._degeneracies[included]  # type: ignore[attr-defined]
        * numpy.exp(-level_energies[included] / (u.k_b * T))
        / partition
    )
    # Cross section times population, without the (h nu)^-3 dependence.
    strength = (
        population
        * _KRAMERS_CROSS_SECTION
        * numpy.sqrt(_RYDBERG / binding)
        / core_charge
        * binding**3
    )
    order = numpy.argsort(binding)
    cumulative = numpy.concatenate([[0.0], numpy.cumsum(strength[order])])

    photon_energy = u.h * frequencies
    open_levels = numpy.searchsorted(binding[order], photon_energy, "right")
    return cumulative[open_levels] / photon_energy**3


def _continuum_absorption(
    mix: "LTE", frequencies: numpy.ndarray
) -> numpy.ndarray:
    r"""Absorption coefficient of the continuum.

    Three processes are included, all in LTE and related to the matching
    emission by Kirchhoff's law.

    * Photoionisation from low-lying levels, summed level by level, using
      tabulated cross sections where a species has them (see
      `_photoionisation_absorption`).
    * Electron-ion processes: free-free transitions, and photoionisation from
      the high levels, treated as a continuous distribution. Together their
      emission coefficient is (equations 8.87 and 8.96 of [Boulos1994]_, with
      Gaunt factors of one)

      .. math::

          \varepsilon_\nu = C_1 \frac{n_e}{\sqrt{T}} \sum_i z_i^2 n_i
              \exp\left( -\frac{h \nu - \min(h \nu, I_z)}{k_B T} \right)

      where :math:`I_z` is the binding energy of the continuum limit.
    * Electron-neutral free-free transitions (equations 8.99 and 8.101 of
      [Boulos1994]_), using the electron collision cross sections in the
      species data:

      .. math::

          \varepsilon_\nu = C_2 n_e T^{3/2} \sum_a n_a \bar{\sigma}_a
              \left[ 1 + (1 + x)^2 \right] e^{-x},
          \qquad
          x = \frac{h \nu}{k_B T}

    Parameters
    ----------
    mix : LTE
        Plasma mixture object.
    frequencies : numpy.ndarray
        Frequencies, in Hz.

    Returns
    -------
    numpy.ndarray
        Absorption coefficient, corrected for induced emission, in m^-1.
    """
    T = mix.T
    kbt = u.k_b * T
    number_densities = mix._equilibrium_state().number_densities
    densities, heavy_species = mix._get_species_for_iteration(number_densities)
    electron_density = float(number_densities[len(heavy_species) :].sum())

    photon_energy = u.h * frequencies
    x = photon_energy / kbt
    bound_free = numpy.zeros_like(frequencies)
    # Emission coefficient divided by exp(-x), so that it cannot underflow.
    emission = numpy.zeros_like(frequencies)
    for density, species in zip(densities, heavy_species):
        charge = species.charge_number
        if charge >= 0:
            bound_free += _photoionisation_absorption(
                species,
                density,
                T,
                species.internal_partition_function(T, 0),
                frequencies,
            )
        if charge > 0:
            limit = numpy.minimum(photon_energy, _continuum_limit(charge))
            emission += (
                _ELECTRON_ION_EMISSION
                * electron_density
                * density
                * charge**2
                / numpy.sqrt(T)
                * numpy.exp(limit / kbt)
            )
        elif charge == 0 and species.electron_cross_section is not None:
            # Average weighted by x^2 exp(-x), which is the s = 1 integral.
            cross_section = Qe(species, 1, 1, T)
            emission += (
                _ELECTRON_NEUTRAL_EMISSION
                * electron_density
                * density
                * cross_section
                * T**1.5
                * (1 + (1 + x) ** 2)
            )

    # B_nu = (2 h nu^3 / c^2) exp(-x) / (1 - exp(-x)).
    induced = -numpy.expm1(-x)
    return induced * (
        bound_free + emission * u.c**2 / (2 * u.h * frequencies**3)
    )


def _planck_wavelength(T: float, wavelengths: numpy.ndarray) -> numpy.ndarray:
    """Blackbody spectral radiance per unit wavelength, in W.m^-3.sr^-1."""
    x = u.h * u.c / (wavelengths * u.k_b * T)
    return 2 * u.h * u.c**2 / wavelengths**5 * numpy.exp(-x) / -numpy.expm1(-x)


def _log_planck_frequency(T: float, frequencies: numpy.ndarray):
    """Logarithm of the blackbody spectral radiance per unit frequency."""
    x = u.h * frequencies / (u.k_b * T)
    return (
        numpy.log(2 * u.h * frequencies**3 / u.c**2)
        - x
        - numpy.log(-numpy.expm1(-x))
    )


def _interpolate_in_temperature(
    T: float, temperatures: numpy.ndarray, cross_sections: numpy.ndarray
) -> numpy.ndarray:
    """Cross sections at a temperature, from rows at tabulated temperatures.

    The logarithm of the cross section is taken to be linear in 1/T, as for a
    Boltzmann factor. Temperatures outside the table use its nearest row.
    """
    if T <= temperatures[0]:
        return cross_sections[0]
    if T >= temperatures[-1]:
        return cross_sections[-1]
    upper = int(numpy.searchsorted(temperatures, T, "right"))
    low, high = cross_sections[upper - 1], cross_sections[upper]
    weight = (1 / temperatures[upper - 1] - 1 / T) / (
        1 / temperatures[upper - 1] - 1 / temperatures[upper]
    )
    result = (1 - weight) * low + weight * high
    both = (low > 0) & (high > 0)
    result[both] = low[both] ** (1 - weight) * high[both] ** weight
    return result


def _tabulated_absorption(
    mix: "LTE", frequencies: numpy.ndarray
) -> numpy.ndarray:
    """Absorption by species with tabulated absorption cross sections.

    Parameters
    ----------
    mix : LTE
        Plasma mixture object.
    frequencies : numpy.ndarray
        Frequencies, in Hz.

    Returns
    -------
    numpy.ndarray
        Absorption coefficient, in m^-1. Each tabulated value applies to the
        frequencies nearer to its own than to any other, and there is no
        absorption outside the range of the table.
    """
    number_densities = mix._equilibrium_state().number_densities
    densities, heavy_species = mix._get_species_for_iteration(number_densities)
    total = numpy.zeros_like(frequencies)
    for density, species in zip(densities, heavy_species):
        table = getattr(species, "_cross_section_table", None)
        if table is None:
            continue
        temperatures, samples, cross_sections = table
        inside = (frequencies >= samples[0]) & (frequencies <= samples[-1])
        nearest = numpy.searchsorted(
            (samples[1:] + samples[:-1]) / 2, frequencies[inside]
        )
        total[inside] += (
            density
            * _interpolate_in_temperature(mix.T, temperatures, cross_sections)[
                nearest
            ]
        )
    return total


def _spectrum(
    mix: "LTE",
    frequencies: numpy.ndarray,
    lines: _SpectralLines,
    wing_cutoff: float,
    continuum: bool,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Emission and absorption coefficients on a sorted frequency grid.

    Each line has a Voigt emission profile, so that its integral is the
    emission of the line however far the wings are followed. Absorption
    follows from Kirchhoff's law. Tabulated absorption cross sections are
    added whether or not the continuum is.

    Returns
    -------
    emission : numpy.ndarray
        Emission coefficient, in W.m^-3.sr^-1.Hz^-1.
    kappa : numpy.ndarray
        Absorption coefficient, in m^-1.
    """
    emission = _sum_line_profiles(
        frequencies, lines, lines.emission, wing_cutoff
    )
    log_planck = _log_planck_frequency(mix.T, frequencies)
    # Divide by the Planck function using logarithms, since it underflows at
    # high frequency. The limit of 700 keeps the result finite.
    with numpy.errstate(divide="ignore"):
        log_kappa = numpy.log(emission) - log_planck
    kappa = numpy.exp(numpy.minimum(log_kappa, 700))
    if continuum:
        continuum_kappa = _continuum_absorption(mix, frequencies)
        kappa += continuum_kappa
        emission += continuum_kappa * numpy.exp(log_planck)
    tabulated = _tabulated_absorption(mix, frequencies)
    kappa += tabulated
    emission += tabulated * numpy.exp(log_planck)
    return emission, kappa


def _spectrum_at_wavelengths(
    mix: "LTE",
    wavelengths: numpy.ndarray,
    wing_cutoff: float,
    continuum: bool,
    line_threshold: float,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """As `_spectrum`, for wavelengths of any shape and in any order."""
    if not numpy.all(wavelengths > 0):
        raise ValueError("Wavelengths must be positive.")
    frequencies = (u.c / wavelengths).ravel()
    order = numpy.argsort(frequencies)
    emission = numpy.empty_like(frequencies)
    kappa = numpy.empty_like(frequencies)
    emission[order], kappa[order] = _spectrum(
        mix,
        frequencies[order],
        _spectral_lines(mix, line_threshold),
        wing_cutoff,
        continuum,
    )
    return (
        emission.reshape(wavelengths.shape),
        kappa.reshape(wavelengths.shape),
    )


def absorption_coefficient(
    mix: "LTE",
    wavelengths: "ArrayLike",
    wing_cutoff: float = 1000.0,
    continuum: bool = True,
    line_threshold: float = 0.0,
) -> numpy.ndarray:
    r"""
    Compute the LTE spectral absorption coefficient of the plasma.

    Includes spectral lines, the free-free and free-bound continuum, and any
    tabulated absorption cross sections of molecules.

    Parameters
    ----------
    mix : LTE
        Plasma mixture object containing species and temperature information.
    wavelengths : array_like
        Vacuum wavelengths at which to evaluate the coefficient, in m.
    wing_cutoff : float, optional
        Each line contributes out to this many half widths from its centre.
        The default is 1000.
    continuum : bool, optional
        Include continuum absorption (default True). Set to False for the
        spectral lines alone.
    line_threshold : float, optional
        Spectral lines weaker than this are left out. A line's strength is
        the larger of its share of the total line emission and of the total
        line absorption of the mixture. The default of 0 keeps every line,
        which is quick for a few thousand wavelengths. Over millions of
        wavelengths, as needed to resolve every line, a value of 1e-9 is
        much faster. It changes the result by up to a few tenths of a
        percent at isolated wavelengths between strong lines.

    Returns
    -------
    numpy.ndarray
        Absorption coefficient, corrected for induced emission, in
        :math:`\text{m}^{-1}`. Same shape as ``wavelengths``.

    Notes
    -----
    Each spectral line emits with its total emission coefficient
    :math:`\varepsilon_L` (see :func:`total_emission_coefficient`) spread over
    a normalised profile :math:`\phi_L`. Absorption by the lines follows from
    Kirchhoff's law with the Planck function :math:`B_\nu`:

    .. math::

        \kappa'_\nu = \frac{1}{B_\nu(T)}
            \sum_L \varepsilon_L \, \phi_L(\nu - \nu_L)

    At each line centre this is the usual
    :math:`\kappa'_\nu = S_L \phi_L` with integrated strength (equations 8.46
    and 8.75 of [Boulos1994]_)

    .. math::

        S_L = \frac{\lambda_L^2}{8 \pi} g_u A_{ul} \frac{n}{Q}
            \exp\left(-\frac{E_l}{k_B T}\right)
            \left[1 - \exp\left(-\frac{h \nu_L}{k_B T}\right)\right]

    where :math:`E_l = E_u - h \nu_L`. The two differ far from line centre,
    where neither is exact. Putting the profile on the emission means that
    each line emits no more than its total, so results hardly depend on
    ``wing_cutoff``.

    Each profile is a Voigt function (section 8.3.2 of [Boulos1994]_). The
    Gaussian part is Doppler broadening. The Lorentzian part is the sum of
    natural, resonance, van der Waals and electron impact (Stark) widths,
    following the approach of [Menart1996]_. The pressure broadening widths
    are estimates from the energy level data, since the species data holds no
    measured widths; expect errors of a factor of two or more for individual
    lines. Line shifts and ion broadening are neglected.

    The continuum is the sum of photoionisation (using hydrogen-like cross
    sections at the energies of the levels in the species data) and free-free
    absorption by electrons near ions and neutrals. Expect errors of a factor
    of two or more where photoionisation dominates, mainly in the ultraviolet.
    Photodetachment of negative ions is neglected.

    Molecules absorb through their bands and by dissociating or ionising only
    where their species data has ``absorption_cross_sections`` (see
    :class:`~minplascalc.species.Diatomic`). These are included whatever the
    value of ``continuum``. A band spectrum tabulated this way is a sample of
    the true spectrum: integrals over a wide range of wavelengths are
    meaningful, but the value at one wavelength is only that of the nearest
    sample.
    """
    wavelengths = numpy.asarray(wavelengths, dtype=numpy.float64)
    return _spectrum_at_wavelengths(
        mix, wavelengths, wing_cutoff, continuum, line_threshold
    )[1]


def spectral_emission_coefficient(
    mix: "LTE",
    wavelengths: "ArrayLike",
    wing_cutoff: float = 1000.0,
    continuum: bool = True,
    line_threshold: float = 0.0,
) -> numpy.ndarray:
    r"""
    Compute the LTE spectral emission coefficient of the plasma.

    This is the optically thin emission per unit wavelength, from spectral
    lines and the continuum. It follows from the absorption coefficient by
    Kirchhoff's law,
    :math:`\varepsilon_\lambda = \kappa'_\lambda B_\lambda(T)`.

    Parameters
    ----------
    mix : LTE
        Plasma mixture object containing species and temperature information.
    wavelengths : array_like
        Vacuum wavelengths at which to evaluate the coefficient, in m.
    wing_cutoff : float, optional
        Each line contributes out to this many half widths from its centre.
        The default is 1000.
    continuum : bool, optional
        Include continuum emission (default True). Set to False for the
        spectral lines alone.
    line_threshold : float, optional
        Spectral lines weaker than this are left out. A line's strength is
        the larger of its share of the total line emission and of the total
        line absorption of the mixture. The default of 0 keeps every line,
        which is quick for a few thousand wavelengths. Over millions of
        wavelengths, as needed to resolve every line, a value of 1e-9 is
        much faster. It changes the result by up to a few tenths of a
        percent at isolated wavelengths between strong lines.

    Returns
    -------
    numpy.ndarray
        Spectral emission coefficient, in
        :math:`\text{W.m}^{-3}.\text{sr}^{-1}.\text{m}^{-1}`. Same shape as
        ``wavelengths``.
    """
    wavelengths = numpy.asarray(wavelengths, dtype=numpy.float64)
    emission = _spectrum_at_wavelengths(
        mix, wavelengths, wing_cutoff, continuum, line_threshold
    )[0]
    # Per unit frequency to per unit wavelength.
    return emission * u.c / wavelengths**2


def _smooth_frequencies(mix: "LTE") -> numpy.ndarray:
    """Frequency grid for everything except spectral lines, in Hz."""
    # Emission is negligible 40 kT above the highest ionisation energy.
    # Electrons have none, and some molecular ions list it as infinite.
    ionisation_energies = [
        getattr(species, "ionisation_energy", 0.0) for species in mix.species
    ]
    highest_energy = max(e for e in ionisation_energies if numpy.isfinite(e))
    tables = [
        species._cross_section_table[1]  # type: ignore[attr-defined]
        for species in mix.species
        if getattr(species, "_cross_section_table", None) is not None
    ]
    frequencies = numpy.unique(
        numpy.concatenate(
            [
                numpy.geomspace(
                    _MIN_FREQUENCY,
                    (highest_energy + 40 * u.k_b * mix.T) / u.h,
                    _CONTINUUM_POINTS,
                ),
                *tables,
            ]
        )
    )
    return frequencies[frequencies >= _MIN_FREQUENCY]


def _integration_frequencies(
    mix: "LTE", lines: _SpectralLines, wing_cutoff: float
) -> numpy.ndarray:
    """Frequency grid for integrating over the whole spectrum, in Hz."""
    frequencies = numpy.union1d(
        _smooth_frequencies(mix),
        _line_resolving_frequencies(lines, wing_cutoff),
    )
    return frequencies[frequencies >= _MIN_FREQUENCY]


def net_emission_coefficient(
    mix: "LTE",
    radius: "ArrayLike",
    wing_cutoff: float = 1000.0,
    continuum: bool = True,
    line_threshold: float = 1e-9,
) -> "float | numpy.ndarray":
    r"""
    Compute the LTE net emission coefficient of the plasma.

    The net emission coefficient is the emission minus the absorption at the
    centre of a sphere of plasma with uniform temperature and the given radius.
    It is widely used as an estimate of the net radiation loss from the hot
    core of an arc, which loses :math:`4 \pi \varepsilon_N` watts per cubic
    metre.

    Parameters
    ----------
    mix : LTE
        Plasma mixture object containing species and temperature information.
    radius : float or array_like
        Radius of the plasma, in m. A radius of zero gives the emission of an
        optically thin plasma, as :func:`total_emission_coefficient`. Passing
        several radii at once costs little more than passing one.
    wing_cutoff : float, optional
        Each line contributes out to this many half widths from its centre.
        The default is 1000.
    continuum : bool, optional
        Include continuum radiation (default True). Set to False for the
        spectral lines alone.
    line_threshold : float, optional
        Spectral lines weaker than this are left out. A line's strength is
        the larger of its share of the total line emission and of the total
        line absorption of the mixture. The default of 1e-9 keeps the few
        thousand lines that matter out of the tens of thousands in a long
        line list, which makes the calculation 10 to 50 times faster.
        In oxygen plasmas at 12000 and 25000 K it changes the band, net
        emission and Rosseland coefficients by less than 0.05%. Use 0 to
        keep every line.

    Returns
    -------
    float or numpy.ndarray
        Net emission coefficient, in :math:`\text{W.m}^{-3}.\text{sr}^{-1}`.
        A float if ``radius`` is a single number, otherwise an array of the
        same shape.

    Notes
    -----
    Following Lowke (see equation 34 of [NaghizadehKashani2002]_ and
    [Menart1996]_),

    .. math::

        \varepsilon_N(T, R) = \int_0^\infty B_\nu(T) \, \kappa'_\nu
            \exp\left(-\kappa'_\nu R\right) d\nu

    with the absorption coefficient :math:`\kappa'_\nu` of
    :func:`absorption_coefficient`, which also lists the approximations made.
    Molecules only radiate where their species data holds absorption cross
    sections. Without them the result is too low at temperatures where
    molecules are present.
    """
    radius = numpy.asarray(radius, dtype=numpy.float64)
    if not numpy.all(numpy.isfinite(radius) & (radius >= 0)):
        raise ValueError("Radius must be finite and not negative.")

    radii = radius.ravel()
    result = numpy.empty(radii.shape)
    thin = radii == 0
    if thin.any():
        # Without absorption the lines can be summed directly.
        result[thin] = total_emission_coefficient(mix, continuum)
    if not thin.all():
        lines = _spectral_lines(mix, line_threshold)
        frequencies = _integration_frequencies(mix, lines, wing_cutoff)
        emission, kappa = _spectrum(
            mix, frequencies, lines, wing_cutoff, continuum
        )
        result[~thin] = [
            trapezoid(emission * numpy.exp(-kappa * r), frequencies)
            for r in radii[~thin]
        ]

    shaped = result.reshape(radius.shape)
    return float(shaped) if shaped.ndim == 0 else shaped


def _mean_absorption(
    frequencies: numpy.ndarray,
    weights: numpy.ndarray,
    kappa: numpy.ndarray,
    path_length: float,
) -> float:
    """Absorption coefficient of a grey gas that transmits like the spectrum.

    Parameters
    ----------
    frequencies : numpy.ndarray
        Frequencies across the band, in ascending order, in Hz.
    weights : numpy.ndarray
        Weight of each frequency, proportional to the blackbody radiance.
    kappa : numpy.ndarray
        Absorption coefficient at each frequency, in m^-1.
    path_length : float
        Path length, in m. Zero gives the weighted mean of ``kappa``.

    Returns
    -------
    float
        Mean absorption coefficient, in m^-1.
    """
    total = trapezoid(weights, frequencies)

    def average(values):
        return trapezoid(weights * values, frequencies) / total

    if path_length == 0:
        return average(kappa)
    with numpy.errstate(over="ignore"):
        absorbed = average(-numpy.expm1(-kappa * path_length))
        if absorbed < 0.5:
            return -numpy.log1p(-absorbed) / path_length
        # Little gets through. Take out the most transparent frequency first,
        # so that the transmitted fraction cannot underflow to zero.
        lowest = kappa[weights > 1e-30].min()
        transmitted = average(
            numpy.exp(-numpy.maximum(kappa - lowest, 0) * path_length)
        )
    return lowest - numpy.log(transmitted) / path_length


def _band_spectrum(
    mix: "LTE",
    frequency_edges: "ArrayLike",
    wing_cutoff: float,
    continuum: bool,
    line_threshold: float,
) -> list[tuple[numpy.ndarray, numpy.ndarray]]:
    """Absorption spectrum across each of a set of adjoining bands.

    Parameters
    ----------
    mix : LTE
        Plasma mixture.
    frequency_edges : array_like
        Frequencies that bound the bands, in Hz, in ascending order.
    wing_cutoff : float
        Extent of each line in half widths.
    continuum : bool
        Include continuum radiation.
    line_threshold : float
        Lines weaker than this are left out; see `_strong_lines`.

    Returns
    -------
    list of tuple
        For each band, frequencies from one edge to the other (Hz), and the
        absorption coefficient at each of them (m^-1).

    Raises
    ------
    ValueError
        If the band edges are not valid.
    """
    edges = numpy.asarray(frequency_edges, dtype=numpy.float64)
    if (
        edges.ndim != 1
        or edges.size < 2
        or not numpy.all(numpy.isfinite(edges) & (edges > 0))
        or numpy.any(numpy.diff(edges) <= 0)
    ):
        raise ValueError(
            "Band edges must be two or more positive frequencies in "
            "ascending order."
        )

    lines = _spectral_lines(mix, line_threshold)
    frequencies = numpy.unique(
        numpy.concatenate(
            [_integration_frequencies(mix, lines, wing_cutoff)]
            + [
                numpy.geomspace(low, high, _BAND_POINTS)
                for low, high in zip(edges[:-1], edges[1:])
            ]
            + [edges]
        )
    )
    frequencies = frequencies[
        (frequencies >= edges[0]) & (frequencies <= edges[-1])
    ]
    _, kappa = _spectrum(mix, frequencies, lines, wing_cutoff, continuum)
    starts = numpy.searchsorted(frequencies, edges[:-1], "left")
    stops = numpy.searchsorted(frequencies, edges[1:], "right")
    return [
        (frequencies[start:stop], kappa[start:stop])
        for start, stop in zip(starts, stops)
    ]


def band_coefficients(
    mix: "LTE",
    frequency_edges: "ArrayLike",
    path_length: float,
    wing_cutoff: float = 1000.0,
    continuum: bool = True,
    line_threshold: float = 1e-9,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    r"""
    Compute LTE emission and absorption coefficients of frequency bands.

    For use in radiation transport models that treat the spectrum as a small
    number of bands, each with a constant absorption coefficient.

    Parameters
    ----------
    mix : LTE
        Plasma mixture object containing species and temperature information.
    frequency_edges : array_like
        Frequencies that bound the bands, in Hz, in ascending order. N + 1
        values define N adjoining bands.
    path_length : float
        A typical distance that radiation travels through the plasma, such as
        the radius of an arc, in m. See the notes.
    wing_cutoff : float, optional
        Each line contributes out to this many half widths from its centre.
        The default is 1000.
    continuum : bool, optional
        Include continuum radiation (default True). Set to False for the
        spectral lines alone.
    line_threshold : float, optional
        Spectral lines weaker than this are left out. A line's strength is
        the larger of its share of the total line emission and of the total
        line absorption of the mixture. The default of 1e-9 keeps the few
        thousand lines that matter out of the tens of thousands in a long
        line list, which makes the calculation 10 to 50 times faster.
        In oxygen plasmas at 12000 and 25000 K it changes the band, net
        emission and Rosseland coefficients by less than 0.05%. Use 0 to
        keep every line.

    Returns
    -------
    emission : numpy.ndarray
        Emission coefficient of each band, integrated over its frequencies, in
        :math:`\text{W.m}^{-3}.\text{sr}^{-1}`.
    absorption : numpy.ndarray
        Mean absorption coefficient of each band, in :math:`\text{m}^{-1}`.

    Notes
    -----
    The absorption coefficient :math:`\kappa_b` of a band is chosen so that a
    uniform layer of thickness :math:`L` (the path length) emits as much in
    that band as it would with the full spectrum:

    .. math::

        e^{-\kappa_b L} = \frac{\int_b B_\nu \, e^{-\kappa'_\nu L}
            \, d\nu}{\int_b B_\nu \, d\nu}

    with the absorption coefficient :math:`\kappa'_\nu` of
    :func:`absorption_coefficient`, which also lists the approximations made.
    The emission coefficient follows from Kirchhoff's law,

    .. math::

        \epsilon_b = \kappa_b \int_b B_\nu \, d\nu

    so that emission and absorption balance in equilibrium with radiation.

    A path length of zero gives the Planck mean absorption coefficient, and
    the emission of an optically thin plasma. As the path length grows
    :math:`\kappa_b` falls, towards the smallest value of
    :math:`\kappa'_\nu` in the band. This is not the Rosseland mean; for
    that see :func:`rosseland_mean_absorption`.
    """
    if not (numpy.isfinite(path_length) and path_length >= 0):
        raise ValueError("Path length must be finite and not negative.")

    bands = _band_spectrum(
        mix, frequency_edges, wing_cutoff, continuum, line_threshold
    )
    emission = numpy.empty(len(bands))
    absorption = numpy.empty(len(bands))
    for i, (frequencies, kappa) in enumerate(bands):
        log_planck = _log_planck_frequency(mix.T, frequencies)
        # Scaled by the largest value, as the Planck function underflows in
        # bands at very high frequency.
        peak = log_planck.max()
        weights = numpy.exp(log_planck - peak)
        absorption[i] = _mean_absorption(
            frequencies, weights, kappa, path_length
        )
        emission[i] = (
            absorption[i] * numpy.exp(peak) * trapezoid(weights, frequencies)
        )
    return emission, absorption


def rosseland_mean_absorption(
    mix: "LTE",
    frequency_edges: "ArrayLike",
    wing_cutoff: float = 1000.0,
    line_threshold: float = 1e-9,
) -> numpy.ndarray:
    r"""
    Compute the Rosseland mean absorption coefficient of frequency bands.

    **For optically thick media only.**

    Parameters
    ----------
    mix : LTE
        Plasma mixture object containing species and temperature information.
    frequency_edges : array_like
        Frequencies that bound the bands, in Hz, in ascending order. N + 1
        values define N adjoining bands.
    wing_cutoff : float, optional
        Each line contributes out to this many half widths from its centre.
        The default is 1000.
    line_threshold : float, optional
        Spectral lines weaker than this are left out. A line's strength is
        the larger of its share of the total line emission and of the total
        line absorption of the mixture. The default of 1e-9 keeps the few
        thousand lines that matter out of the tens of thousands in a long
        line list, which makes the calculation 10 to 50 times faster.
        In oxygen plasmas at 12000 and 25000 K it changes the band, net
        emission and Rosseland coefficients by less than 0.05%. Use 0 to
        keep every line.

    Returns
    -------
    numpy.ndarray
        Rosseland mean absorption coefficient of each band, in
        :math:`\text{m}^{-1}`.

    Warnings
    --------
    The Rosseland mean applies only to optically thick media, where the plasma
    is many times larger than the mean free path :math:`1 / \kappa_R`, so
    that radiation diffuses through it. Do not use it for plasma that is
    optically thin or in between, which includes most electric arcs: it can
    underestimate emission by orders of magnitude. Use
    :func:`band_coefficients` there instead.

    Notes
    -----
    The mean is taken over the inverse of the absorption coefficient, weighted
    by the temperature derivative of the Planck function:

    .. math::

        \frac{1}{\kappa_R} = \frac{\int_b \frac{1}{\kappa'_\nu}
            \frac{\partial B_\nu}{\partial T} d\nu}
            {\int_b \frac{\partial B_\nu}{\partial T} d\nu}

    with the absorption coefficient :math:`\kappa'_\nu` of
    :func:`absorption_coefficient`, including continuum radiation.

    The result is governed by the most transparent parts of the spectrum,
    between the lines. Where the continuum is weak, as in the far ultraviolet,
    it depends strongly on ``wing_cutoff``. Molecules only absorb where their
    species data holds absorption cross sections; without them the result is
    too low at temperatures where molecules are present.
    """
    bands = _band_spectrum(
        mix, frequency_edges, wing_cutoff, True, line_threshold
    )
    result = numpy.empty(len(bands))
    for i, (frequencies, kappa) in enumerate(bands):
        x = u.h * frequencies / (u.k_b * mix.T)
        # dB/dT is B x / (T (1 - exp(-x))). Factors that do not depend on
        # frequency cancel, and the logarithm avoids underflow.
        log_weights = (
            _log_planck_frequency(mix.T, frequencies)
            + numpy.log(x)
            - numpy.log(-numpy.expm1(-x))
        )
        weights = numpy.exp(log_weights - log_weights.max())
        # A frequency with no absorption at all makes the mean zero.
        with numpy.errstate(divide="ignore", invalid="ignore"):
            inverse = numpy.where(weights > 0, weights / kappa, 0)
        result[i] = trapezoid(weights, frequencies) / trapezoid(
            inverse, frequencies
        )
    return result
