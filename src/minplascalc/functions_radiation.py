"""Radiation functions module.

Spectral quantities are for spectral lines only: continuum radiation and
molecular bands are not included. Wavelengths are vacuum wavelengths.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy
from numba import njit  # type: ignore
from scipy.special import voigt_profile  # type: ignore

from minplascalc import units as u

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from minplascalc.mixture import LTE
    from minplascalc.species import Species

# Bohr radius (m) and Rydberg energy (J).
_BOHR_RADIUS = 4 * u.pi * u.epsilon_0 * u.hbar**2 / (u.m_e * u.e**2)
_RYDBERG = u.hbar**2 / (2 * u.m_e * _BOHR_RADIUS**2)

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

# Where (offset^2 + gamma^2) exceeds this many squared Doppler standard
# deviations, the Voigt profile is evaluated from its asymptotic (Lorentzian
# wing) expansion.
_VOIGT_ASYMPTOTIC_LIMIT = 40.0


def total_emission_coefficient(mix: "LTE") -> float:
    r"""
    Compute the LTE total radiation emission coefficient of the plasma.

    The total radiation emission coefficient is returned in W/m^3/sr.

    Parameters
    ----------
    mix : LTE
        Plasma mixture object containing species and temperature information.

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


    Then, the total emission coefficient is calculated by summing the
    contributions of each emission line of each species in the mixture,
    using equation 6 of chapter 20 of [Boulos2023]_.

    The number densities of the species are calculated by the mixture object,
    and the internal partition functions are calculated using the species
    object.

    The formula used is derived from the Einstein coefficients for spontaneous
    emission and the Boltzmann distribution for the population of excited
    states.

    The total emission coefficient is finally given by the following
    expression, expressing :math:`\nu_{u \ell}=\frac{c}{\lambda_{u \ell}}`:

    .. math::

        \varepsilon = \frac{h c}{4 \pi} \cdot \sum_i \left(
            \frac{n_i  A_{ij} }{Q_i \lambda_{ij}}
                \exp\left(-\frac{E_i}{k_B T}\right)
            \right)

    where:

    * :math:`\varepsilon` is the total emission coefficient,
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

    See Also
    --------
    TODO: Equation 131 of chapter 7 of [Boulos2023]_ for net emission
    coefficient (NEC).
    """
    # Calculate the number densities of species in the mixture.
    state = mix._equilibrium_state()
    nd = state.number_densities

    # Initialize the total emission coefficient.
    total_emission_coefficient = 0.0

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
        total_emission_coefficient += (
            line_pre_constant
            * nv
            / Qi
            * (gA / wavelength @ numpy.exp(-beta * Ek))
        )

    # Return the total emission coefficient.
    return total_emission_coefficient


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


def _spectral_lines(mix: "LTE") -> _SpectralLines:
    """Collect strengths and widths of every spectral line in the mixture."""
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
            + _stark_hwhm(T, electron_density, upper_r2 + lower_r2)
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

    return _SpectralLines(
        *(
            numpy.concatenate(column) if column else numpy.empty(0)
            for column in columns
        )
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
    kappa: numpy.ndarray,
    frequencies: numpy.ndarray,
    lines: _SpectralLines,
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
        kappa[start[i] : stop[i]][core] += lines.absorption[i] * voigt_profile(
            offset[core], sigma[i], gamma[i]
        )


def _line_absorption(
    frequencies: numpy.ndarray, lines: _SpectralLines, wing_cutoff: float
) -> numpy.ndarray:
    """Sum the absorption coefficient of all lines on a sorted grid.

    Parameters
    ----------
    frequencies : numpy.ndarray
        Frequencies in ascending order, in Hz.
    lines : _SpectralLines
        The spectral lines.
    wing_cutoff : float
        Each line contributes out to this many Voigt half widths from its
        centre.

    Returns
    -------
    numpy.ndarray
        Absorption coefficient at each frequency, in m^-1.
    """
    kappa = numpy.zeros_like(frequencies)
    reach = wing_cutoff * lines.voigt_hwhm * (1 + 5e-7)
    start = numpy.searchsorted(frequencies, lines.frequency - reach, "left")
    stop = numpy.searchsorted(frequencies, lines.frequency + reach, "right")
    _add_wings(
        kappa,
        frequencies,
        lines.frequency,
        lines.absorption,
        lines.doppler_sigma,
        lines.lorentz_hwhm,
        start,
        stop,
    )
    _add_cores(kappa, frequencies, lines, reach)
    return kappa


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


def _planck_wavelength(T: float, wavelengths: numpy.ndarray) -> numpy.ndarray:
    """Blackbody spectral radiance per unit wavelength, in W.m^-3.sr^-1."""
    x = u.h * u.c / (wavelengths * u.k_b * T)
    return 2 * u.h * u.c**2 / wavelengths**5 * numpy.exp(-x) / -numpy.expm1(-x)


def absorption_coefficient(
    mix: "LTE", wavelengths: "ArrayLike", wing_cutoff: float = 1000.0
) -> numpy.ndarray:
    r"""
    Compute the LTE spectral absorption coefficient of the plasma.

    Only spectral lines are included: there is no continuum or molecular band
    absorption yet.

    Parameters
    ----------
    mix : LTE
        Plasma mixture object containing species and temperature information.
    wavelengths : array_like
        Vacuum wavelengths at which to evaluate the coefficient, in m.
    wing_cutoff : float, optional
        Each line contributes out to this many half widths from its centre.
        The default is 1000. The integrated emission is insensitive to this,
        but radiation escaping through optically thick plasma leaves mainly
        through the line wings and can depend on it noticeably.

    Returns
    -------
    numpy.ndarray
        Absorption coefficient, corrected for induced emission, in
        :math:`\text{m}^{-1}`. Same shape as ``wavelengths``.

    Notes
    -----
    The absorption coefficient is the sum over all lines of the
    frequency-integrated coefficient :math:`S` times the normalised line
    profile :math:`\phi`:

    .. math::

        \kappa'_\nu = \sum_L S_L \, \phi_L(\nu - \nu_L),
        \qquad
        S_L = \frac{\lambda_L^2}{8 \pi} g_u A_{ul} \frac{n}{Q}
            \exp\left(-\frac{E_l}{k_B T}\right)
            \left[1 - \exp\left(-\frac{h \nu_L}{k_B T}\right)\right]

    with :math:`E_l = E_u - h \nu_L`. At each line centre this satisfies
    Kirchhoff's law against the emission coefficient used by
    :func:`total_emission_coefficient` (equations 8.46 and 8.75 of
    [Boulos1994]_).

    Each profile is a Voigt function (section 8.3.2 of [Boulos1994]_). The
    Gaussian part is Doppler broadening. The Lorentzian part is the sum of
    natural, resonance, van der Waals and electron impact (Stark) widths,
    following the approach of [Menart1996]_. The pressure broadening widths
    are estimates from the energy level data, since the species data holds no
    measured widths; expect errors of a factor of two or more for individual
    lines. Line shifts and ion broadening are neglected.
    """
    wavelengths = numpy.asarray(wavelengths, dtype=numpy.float64)
    if not numpy.all(wavelengths > 0):
        raise ValueError("Wavelengths must be positive.")

    frequencies = (u.c / wavelengths).ravel()
    order = numpy.argsort(frequencies)
    kappa = numpy.empty_like(frequencies)
    kappa[order] = _line_absorption(
        frequencies[order], _spectral_lines(mix), wing_cutoff
    )
    return kappa.reshape(wavelengths.shape)


def spectral_emission_coefficient(
    mix: "LTE", wavelengths: "ArrayLike", wing_cutoff: float = 1000.0
) -> numpy.ndarray:
    r"""
    Compute the LTE spectral emission coefficient of the plasma.

    This is the optically thin emission per unit wavelength, from spectral
    lines only. It follows from the absorption coefficient by Kirchhoff's law,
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

    Returns
    -------
    numpy.ndarray
        Spectral emission coefficient, in
        :math:`\text{W.m}^{-3}.\text{sr}^{-1}.\text{m}^{-1}`. Same shape as
        ``wavelengths``.
    """
    wavelengths = numpy.asarray(wavelengths, dtype=numpy.float64)
    kappa = absorption_coefficient(mix, wavelengths, wing_cutoff)
    return kappa * _planck_wavelength(mix.T, wavelengths)
