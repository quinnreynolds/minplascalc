"""Module for defining species in the plasma."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from minplascalc import units as u
from minplascalc.utils import get_path_to_data

__all__ = [
    "SPECIES_PATH",
    "species_filename",
    "from_file",
    "from_name",
    "Monatomic",
    "Diatomic",
    "Polyatomic",
    "Electron",
]

DATA_PATH = get_path_to_data()
SPECIES_PATH = DATA_PATH / "species"


def species_filename(name: str) -> str:
    """Return the file name under which a species is stored in the database.

    Species names are case-sensitive, and some differ only in case (``Co``,
    cobalt, and ``CO``, carbon monoxide), but many file systems are not. To
    keep file names unambiguous everywhere, each upper case letter in the name
    is written as an underscore followed by the lower case letter, and all
    other characters are unchanged. The result is all lower case, and since
    species names contain no underscores the name can always be recovered.

    Parameters
    ----------
    name : str
        Name of the species, e.g. ``"SiO+"``.

    Returns
    -------
    str
        The file name, e.g. ``"_si_o+.json"``. ``"Co"`` gives ``"_co.json"``
        and ``"CO"`` gives ``"_c_o.json"``.
    """
    encoded = "".join(
        "_" + char.lower() if char.isupper() else char for char in name
    )
    return encoded + ".json"


def _describe_cross_section(cross_section: object) -> str:
    """Return a short description of an ``electron_cross_section``."""
    if isinstance(cross_section, dict):
        try:
            energy = cross_section["energy"]
            return (
                f"table of {len(energy)} points, "
                f"{min(energy) / u.e:.3g} to {max(energy) / u.e:.3g} eV"
            )
        except (KeyError, TypeError, ValueError):
            return "invalid table"
    return str(cross_section)


def _cross_section_text(species: object) -> str:
    """Return the printable electron cross section data of a species."""
    return _describe_cross_section(
        getattr(species, "electron_cross_section", None)
    )


class BaseSpecies:
    def __init__(self):
        self.molar_mass: float
        r"""Molar mass of the species in :math:`\text{kg.mol}^{-1}`."""

    def total_partition_function(self, V: float, T: float, dE: float) -> float:
        r"""Calculate the total partition function for the species.

        Parameters
        ----------
        V : float
            Volume, in :math:`\text{m}^3`.
        T : float
            Temperature, in :math:`\text{K}`.
        dE : float
            Ionisation energy lowering, in :math:`\text{J}`.

        Returns
        -------
        float
            The total partition function.

        Notes
        -----
        The total partition function is given by:

        .. math::

            Z = V Z_{tr} Z_{int}

        where :math:`Z_{tr}` is the translational partition function and
        :math:`Z_{int}` is the internal partition function.

        NOTE: Check if this assumes that energy can be decomposed into
        translational and internal components. If not, the method should be
        overridden in the subclass.
        """
        return (
            V
            * self.translational_partition_function(T)
            * self.internal_partition_function(T, dE)
        )

    def dlog_total_partition_dT(self, T: float, dE: float) -> float:
        r"""Temperature derivative of ``log(Z)`` at fixed volume.

        This is the canonical identity
        :math:`\partial_T \log Z = U / (k_B T^2)`. For monatomic species,
        the ionisation-lowered electronic-level active set is held fixed, so
        the derivative is piecewise analytical at level crossings.

        Parameters
        ----------
        T : float
            Temperature, in :math:`\text{K}`.
        dE : float
            Ionisation energy lowering, in :math:`\text{J}`.

        Returns
        -------
        float
            Logarithmic partition-function derivative, in
            :math:`\text{K}^{-1}`.
        """
        return self.internal_energy(T, dE) / (u.k_b * T**2)

    def translational_partition_function(self, T: float) -> float:
        r"""Calculate the volumic translational partition function.

        Parameters
        ----------
        T : float
            Temperature, in :math:`\text{K}`.

        Returns
        -------
        float
            The volumic translational partition function,
            in :math:`\text{m}^{-3}`.

        Notes
        -----
        The volumic translational partition function is given by:

        .. math::

            Z_{tr} = \left(\frac{2 \pi m k_B T}{h^2}\right)^{1.5}
        """
        return (
            (2 * u.pi * self.molar_mass * u.k_b * T) / (u.N_a * u.h**2)
        ) ** 1.5

    def internal_partition_function(self, T, dE):
        raise NotImplementedError

    def internal_energy(self, T, dE):
        raise NotImplementedError

    def dinternal_energy_dT(self, T, dE):
        """Return the fixed-active-set temperature derivative of energy."""
        raise NotImplementedError


class Species(BaseSpecies):
    def __init__(
        self,
        name: str,
        stoichiometry: dict[str, int],
        molar_mass: float,
        charge_number: int,
        polarisability: float,
        multiplicity: float,
        effective_electrons: float | None,
        electron_cross_section: float
        | tuple[float, float, float, float]
        | dict[str, list[float]]
        | None,
        emission_lines: list[tuple[float, float, float]],
    ):
        r"""Heavy particle base class.

        Monatomic, diatomic, or polyatomic chemical species in the plasma,
        e.g. O2 or Si+. Not for electrons.

        Parameters
        ----------
        name : str
            A unique identifier for the species.
        stoichiometry : dictionary
            Dictionary describing the elemental stoichiometry of the species.
        molar_mass : float
            Molar mass of the species, in :math:`\text{kg.mol}^{-1}`.
        charge_number : int
            Charge on the species (in integer units of the fundamental charge).
        polarisability : float
            Polarisability of the species, in :math:`\text{m}^3`.
        multiplicity : float
            Spin multiplicity (2S + 1) of the ground state.
        effective_electrons : float | None
            Effective number of electrons in valence shell, per eq.6 of
            [Cambi1991]_ for atoms and eq.8 for molecules (only required for
            neutral species).
        electron_cross_section : float | tuple[float, ...] | dict | None
            Cross section for elastic electron collisions, in math:`\text{m}^2`
            (only required for neutral species).
            Either a single constant value (a hard sphere), or a list of
            ``1 + 3n`` empirical fitting parameters
            ``[D1, D2, D3, D4, D2', D3', D4', ...]`` for ``n`` terms, as
            described in :func:`~minplascalc.functions_transport.Qe`.
            Alternatively a table of the momentum transfer cross section,
            ``{"energy": [...], "cross_section": [...]}`` with the
            electron energies in :math:`\text{J}` (ascending) and the
            cross sections in :math:`\text{m}^2` (all positive), which is
            integrated numerically instead.
            Could be None if not available.
        emission_lines : list[tuple[float, float, float]]
            Radiation emission line data - each entry in the list contains
            three values giving
            the line's wavelength :math:`\lambda` in :math:`\text{m}`,
            its :math:`g \times A` constant in :math:`\text{s}^{-1}`,
            and the energy of its upper level in :math:`\text{J}`.
        """
        self.name = name
        self.stoichiometry = deepcopy(stoichiometry)
        self.molar_mass = molar_mass
        self.charge_number = charge_number
        self.polarisability = polarisability
        self.multiplicity = multiplicity
        self.effective_electrons = effective_electrons
        self.electron_cross_section = electron_cross_section
        self.emission_lines = emission_lines

        # Emission line data as columns, for the vectorised sum in
        # functions_radiation: wavelength (m), g*A (s^-1), upper state
        # energy (J).  Shaped (3, n) so each row is contiguous.
        self._emission_line_columns = (
            np.array(emission_lines, dtype=np.float64).reshape(-1, 3).T.copy()
        )

        self.ionisation_energy: float
        r"""Ionisation energy of the species in :math:`\text{J}`."""

    def to_file(self, datafile=None):
        """Save a Species object to a file for easy re-use.

        Parameters
        ----------
        datafile : str or Path, optional
            The file to which the output should be saved (full path). The
            default is None in which case the file name is derived from the
            Species' name attribute by :func:`species_filename`, and it will
            be saved to the cwd.
        """
        # Underscore-prefixed attributes are derived caches (for example the
        # precomputed energy-level arrays) rather than species data, and are
        # not part of the on-disk schema.
        data = {
            key: value
            for key, value in self.__dict__.items()
            if not key.startswith("_")
        }
        # Optional data is left out when there is none.
        for key in (
            "photoionisation_cross_sections",
            "stark_widths",
            "absorption_cross_sections",
        ):
            if data.get(key) is None:
                data.pop(key, None)
        path = datafile if datafile else species_filename(self.name)
        with open(path, "w") as f:
            json.dump(data, f, indent=4)


class Monatomic(Species):
    def __init__(
        self,
        name: str,
        stoichiometry: dict[str, int],
        molar_mass: float,
        charge_number: int,
        ionisation_energy: float,
        energy_levels: list[tuple[float, float]],
        polarisability: float,
        multiplicity: float,
        effective_electrons: float | None,
        electron_cross_section: float
        | tuple[float, float, float, float]
        | dict[str, list[float]]
        | None,
        emission_lines: list[tuple[float, float, float]],
        sources: list[str],
        photoionisation_cross_sections: list[dict] | None = None,
        stark_widths: list[dict] | None = None,
    ):
        r"""Class for monatomic plasma species (single atoms and ions).

        Parameters
        ----------
        name : string
            A unique identifier for the species.
        stoichiometry : dictionary
            Dictionary describing the elemental stoichiometry of the species
            (e.g. {'O': 1} for O or O+).
        molar_mass : float
            Molar mass of the species, in :math:`\text{kg.mol}^{-1}`.
        charge_number : int
            Charge on the species (in integer units of the fundamental charge).
        ionisation_energy : float
            Ionisation energy of the species, in :math:`\text{J}`.
        energy_levels : list[tuple[float, float]]
            Atomic energy level data - each entry in the list contains a pair
            of values giving the level's quantum number and its energy
            respectively, with energy in :math:`\text{J}`.
        polarisability : float
            Polarisability of the species, in :math:`\text{m}^3`.
        multiplicity : float
            Spin multiplicity (2S + 1) of the ground state.
        effective_electrons : float | None
            Effective number of electrons in valence shell, per eq.6 of
            [Cambi1991]_ (only required for neutral species).
            Could be None if not available.
        electron_cross_section : float | tuple[float, ...] | dict | None
            Cross section for elastic electron collisions, in math:`\text{m}^2`
            (only required for neutral species).
            Either a single constant value (a hard sphere), or a list of
            ``1 + 3n`` empirical fitting parameters
            ``[D1, D2, D3, D4, D2', D3', D4', ...]`` for ``n`` terms, as
            described in :func:`~minplascalc.functions_transport.Qe`.
            Alternatively a table of the momentum transfer cross section,
            ``{"energy": [...], "cross_section": [...]}`` with the
            electron energies in :math:`\text{J}` (ascending) and the
            cross sections in :math:`\text{m}^2` (all positive), which is
            integrated numerically instead.
            Could be None if not available.
        emission_lines : list[tuple[float, float, float]]
            Radiation emission line data - each entry in the list contains
            three values giving
            the line's wavelength :math:`\lambda` in :math:`\text{m}`,
            its :math:`g \times A` constant in :math:`\text{s}^{-1}`,
            and the energy of its upper level in :math:`\text{J}`.
        sources : list of str
            Each entry represents a reference from which the data was obtained.
        photoionisation_cross_sections : list of dict, optional
            Photoionisation data, used for continuum radiation in place of the
            hydrogen-like estimate. Each entry describes one bound state:

            * ``statistical_weight``: statistical weight of the state.
            * ``energy``: its energy above the ground state, in
              :math:`\text{J}`.
            * ``photon_energies`` (optional): photon energies in
              :math:`\text{J}`, in ascending order, starting at the ionisation
              threshold of the state.
            * ``cross_sections`` (optional): cross sections at those photon
              energies, in :math:`\text{m}^2`.

            Cross sections are interpolated linearly, and fall off as the
            photon energy to the power -3 above the last point. A state given
            without the last two entries gets the hydrogen-like estimate.

            The list replaces the estimate for the whole species, so it should
            include every low-lying state (effective principal quantum number
            up to 3.5; any others are ignored). It need not match
            ``energy_levels``: sources such as TOPbase [Cunto1993]_ often
            combine several levels into one state.
        stark_widths : list of dict, optional
            Electron impact (Stark) widths of spectral lines, used in place of
            the semi-empirical estimate. Each entry describes one line:

            * ``wavelength``: wavelength of the line, in :math:`\text{m}`.
            * ``upper_energy``: energy of its upper level, in
              :math:`\text{J}`.
            * ``electron_density``: electron number density at which the
              widths are given, in :math:`\text{m}^{-3}`.
            * ``temperatures``: temperatures in :math:`\text{K}`, in
              ascending order.
            * ``widths``: full width at half maximum at each temperature, in
              :math:`\text{m}`.

            ``wavelength`` and ``upper_energy`` identify the line in
            ``emission_lines``, and must agree with it to within 1 part in
            100 000. Widths are proportional to the electron density. They are
            interpolated on logarithmic scales between temperatures, and held
            at the end values outside them. Lines without an entry keep the
            estimate.
        """
        super().__init__(
            name,
            stoichiometry,
            molar_mass,
            charge_number,
            polarisability,
            multiplicity,
            effective_electrons,
            electron_cross_section,
            emission_lines,
        )

        self.ionisation_energy = ionisation_energy
        self.energy_levels = deepcopy(energy_levels)
        self.sources = deepcopy(sources)
        self.photoionisation_cross_sections = deepcopy(
            photoionisation_cross_sections
        )
        self.stark_widths = deepcopy(stark_widths)

        # Degeneracies g_i = 2 J_i + 1 and level energies E_i as contiguous
        # arrays, so the electronic sums are one vectorised exp and one dot
        # product rather than a Python loop over several hundred levels.
        # Built here because energy_levels is fixed at construction.
        self._degeneracies = np.array(
            [2 * J_i + 1 for J_i, _ in self.energy_levels], dtype=np.float64
        )
        self._level_energies = np.array(
            [E_i for _, E_i in self.energy_levels], dtype=np.float64
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(name={self.name},"
            f"stoichiometry={self.stoichiometry},"
            f"molar_mass={self.molar_mass},charge_number={self.charge_number},"
            f"ionisation_energy={self.ionisation_energy},"
            f"energy_levels={self.energy_levels},"
            f"polarisability={self.polarisability},"
            f"multiplicity={self.multiplicity},"
            f"effective_electrons={self.effective_electrons},"
            f"electron_cross_section={self.electron_cross_section},"
            f"emission_lines={self.emission_lines},sources={self.sources})"
        )

    def __str__(self):
        if np.isclose(0, self.charge_number):
            sptype = "Monatomic atom"
        else:
            sptype = "Monatomic ion"
        return (
            f"Species: {self.name}\nType: {sptype}\n"
            f"Stoichiometry: {self.stoichiometry}\n"
            f"Molar mass: {self.molar_mass} kg/mol\n"
            f"Charge number: {self.charge_number}\n"
            f"Ionisation energy: {self.ionisation_energy} J\n"
            f"Energy levels: {len(self.energy_levels)}\n"
            f"Polarisability: {self.polarisability} m^3\n"
            f"Multiplicity: {self.multiplicity}\n"
            f"Effective valence electrons: {self.effective_electrons}\n"
            f"Electron cross section data: {_cross_section_text(self)}\n"
            f"Emission lines: {len(self.emission_lines)}"
        )

    def _electronic_moments(
        self, T: float, dE: float
    ) -> tuple[float, float, float]:
        """Electronic partition sum and first two energy moments."""
        beta = 1 / (u.k_b * T)
        below = self._level_energies < (self.ionisation_energy - dE)
        weights = self._degeneracies * below
        boltzmann = np.exp(-beta * self._level_energies)
        return (
            float(weights @ boltzmann),
            float((weights * self._level_energies) @ boltzmann),
            float((weights * self._level_energies**2) @ boltzmann),
        )

    def internal_partition_function(self, T: float, dE: float) -> float:
        r"""Calculate the internal partition function for an atomic species.

        Parameters
        ----------
        T : float
            Temperature, in :math:`\text{K}`.
        dE : float
            Ionisation energy lowering, in :math:`\text{J}`.

        Returns
        -------
        float
            The internal partition function.

        Notes
        -----
        The internal partition function of an atomic species is equal to its
        electronic partition function, which is given by:

        .. math::

            Z_{int} = Z_{el} = \sum_{i} g_i e^{-E_i / k_B T}

        where:

        - :math:`g_i` is the degeneracy of the energy level :math:`i`,
        - :math:`E_i` is the energy of the energy level :math:`i`,
          in :math:`\text{J}`,
        - :math:`k_B` is the Boltzmann constant, in :math:`\text{J.K}^{-1}`,
        - :math:`T` is the temperature, in :math:`\text{K}`.

        The sum is taken over all energy levels of the species, up to the
        ionisation energy lowered by :math:`dE` (:math:`dE` is the amont the
        ionisation energy is lowered by, in :math:`\text{J}`).

        The degeneracy of the electronic energy levels is given by:

        .. math::

            g_i = 2J_i + 1
        """
        partition, _, _ = self._electronic_moments(T, dE)
        return partition

    def internal_energy(self, T: float, dE: float) -> float:
        r"""Calculate the internal energy of an atomic species.

        Parameters
        ----------
        T : float
            Temperature, in :math:`\text{K}`.
        dE : float
            Ionisation energy lowering, in :math:`\text{J}`.

        Returns
        -------
        float
            The internal energy of the species, in :math:`\text{J}`.

        Notes
        -----
        The internal energy of an atomic species is given by:

        .. math::

            U_{int} = U_{el} = \frac{1}{Z_{el}}
                    \sum_{i} g_i E_i e^{-E_i / k_B T}

        where:

        - :math:`g_i` is the degeneracy of the energy level :math:`i`,
        - :math:`E_i` is the energy of the energy level :math:`i`,
          in :math:`\text{J}`,
        - :math:`k_B` is the Boltzmann constant, in :math:`\text{J.K}^{-1}`,
        - :math:`T` is the temperature, in :math:`\text{K}`.

        The sum is taken over all energy levels of the species, up to the
        ionisation energy lowered by :math:`dE` (:math:`dE` is the amont
        the ionisation energy is lowered by, in :math:`\text{J}`).

        The degeneracy of the electronic energy levels is given by:

        .. math::

            g_i = 2J_i + 1

        TODO: Check this --> The internal energy is defined as the sum of the
            translational energy and the electronic energy.
        """
        # Calculate the translational energy.
        translational_energy = 3 / 2 * u.k_b * T

        partition, energy_moment, _ = self._electronic_moments(T, dE)
        electronic_energy = energy_moment / partition
        return translational_energy + electronic_energy

    def dinternal_energy_dT(self, T: float, dE: float) -> float:
        """Return piecewise analytical monatomic heat capacity per particle."""
        partition, first_moment, second_moment = self._electronic_moments(
            T, dE
        )
        mean = first_moment / partition
        variance = second_moment / partition - mean**2
        return 1.5 * u.k_b + variance / (u.k_b * T**2)


def _cross_section_table(
    data: dict | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Check tabulated absorption cross sections and convert them to arrays.

    Returns
    -------
    tuple of numpy.ndarray or None
        Temperatures (K), frequencies in ascending order (Hz), and the cross
        sections (m^2) with one row per temperature. None if there is no data.

    Raises
    ------
    ValueError
        If the table is not valid.
    """
    if data is None:
        return None
    temperatures = np.array(data["temperatures"], dtype=np.float64)
    wavelengths = np.array(data["wavelengths"], dtype=np.float64)
    cross_sections = np.array(data["cross_sections"], dtype=np.float64)
    for name, values in (
        ("temperatures", temperatures),
        ("wavelengths", wavelengths),
    ):
        if (
            values.ndim != 1
            or values.size == 0
            or not np.all(np.isfinite(values) & (values > 0))
            or np.any(np.diff(values) <= 0)
        ):
            raise ValueError(
                f"Absorption cross section {name} must be positive and "
                "increasing."
            )
    if cross_sections.shape != (temperatures.size, wavelengths.size):
        raise ValueError(
            "Absorption cross sections need one list per temperature, with a "
            "value for each wavelength."
        )
    if not np.all(np.isfinite(cross_sections) & (cross_sections >= 0)):
        raise ValueError("Absorption cross sections must not be negative.")
    frequencies = u.c / wavelengths[::-1]
    return temperatures, frequencies, cross_sections[:, ::-1].copy()


class Diatomic(Species):
    def __init__(
        self,
        name: str,
        stoichiometry: dict[str, int],
        molar_mass: float,
        charge_number: int,
        ionisation_energy: float,
        dissociation_energy: float,
        sigma_s: int,
        g0: float,
        w_e: float,
        b_e: float,
        polarisability: float,
        multiplicity: float,
        effective_electrons: float | None,
        electron_cross_section: float
        | tuple[float, float, float, float]
        | dict[str, list[float]]
        | None,
        emission_lines: list[tuple[float, float, float]],
        sources: list[str],
        absorption_cross_sections: dict | None = None,
    ):
        r"""Class for diatomic plasma species.

        Diatomic species is defined as bonded pairs of atoms,
        like neutral particles or ions.

        Parameters
        ----------
        name : str
            A unique identifier for the species.
        stoichiometry : dict[str, int]
            Dictionary describing the elemental stoichiometry of the species
            (e.g. {'Si': 1, 'O': 1} for SiO or SiO+).
        molar_mass : float
            Molar mass of the species, in :math:`\text{kg.mol}^{-1}`.
        charge_number : int
            Charge on the species (in integer units of the fundamental charge).
        ionisation_energy : float
            Ionisation energy of the species, in :math:`\text{J}`.
        dissociation_energy : float
            Dissociation energy of the species, in :math:`\text{J}`.
        sigma_s : int
            Symmetry constant (=2 for homonuclear molecules, =1 for
            heteronuclear).
        g0 : float
            Ground state electronic energy level degeneracy.
        w_e : float
            Vibrational energy level constant, in :math:`\text{J}`.
        b_e : float
            Rotational energy level constant, in :math:`\text{J}`.
        polarisability : float
            Polarisability of the species, in :math:`\text{m}^3`.
        multiplicity : float
            Spin multiplicity (2S + 1) of the ground state.
        effective_electrons : float | None
            Effective number of electrons in valence shell, per eq.8 of
            [Cambi1991]_ for molecules (only required for neutral species).
            Calculated by ``n_effective_electrons_molecular`` in
            :mod:`minplascalc.functions_transport`.
        electron_cross_section : float | tuple[float, ...] | dict | None
            Cross section for elastic electron collisions, in math:`\text{m}^2`
            (only required for neutral species).
            Either a single constant value (a hard sphere), or a list of
            ``1 + 3n`` empirical fitting parameters
            ``[D1, D2, D3, D4, D2', D3', D4', ...]`` for ``n`` terms, as
            described in :func:`~minplascalc.functions_transport.Qe`.
            Alternatively a table of the momentum transfer cross section,
            ``{"energy": [...], "cross_section": [...]}`` with the
            electron energies in :math:`\text{J}` (ascending) and the
            cross sections in :math:`\text{m}^2` (all positive), which is
            integrated numerically instead.
            Could be None if not available.
        emission_lines : list[tuple[float, float, float]]
            Radiation emission line data - each entry in the list contains
            three values giving
            the line's wavelength :math:`\lambda` in :math:`\text{m}`,
            its :math:`g \times A` constant in :math:`\text{s}^{-1}`,
            and the energy of its upper level in :math:`\text{J}`.
        sources : list[str]
            Each dictionary represents a reference source from which the data
            was obtained.
        absorption_cross_sections : dict, optional
            Absorption cross section of the molecule against wavelength and
            temperature, for its radiation (for example molecular bands). Keys:

            * ``temperatures``: increasing, in K.
            * ``wavelengths``: increasing, vacuum, in m.
            * ``cross_sections``: one list per temperature, with a value for
              each wavelength, in :math:`\text{m}^2` per molecule in local
              thermodynamic equilibrium, including induced emission.

            Each value applies to the wavelengths nearer to its own than to
            any other, so a band spectrum with many narrow lines is best given
            as its values at the tabulated wavelengths, not as averages
            between them, which would overstate self-absorption.
        """
        super().__init__(
            name,
            stoichiometry,
            molar_mass,
            charge_number,
            polarisability,
            multiplicity,
            effective_electrons,
            electron_cross_section,
            emission_lines,
        )

        self.dissociation_energy = dissociation_energy
        self.ionisation_energy = ionisation_energy
        self.sigma_s = sigma_s
        self.g0 = g0
        self.w_e = w_e
        self.b_e = b_e
        self.sources = deepcopy(sources)
        self.absorption_cross_sections = deepcopy(absorption_cross_sections)
        self._cross_section_table = _cross_section_table(
            absorption_cross_sections
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(name={self.name},"
            f"stoichiometry={self.stoichiometry},"
            f"molar_mass={self.molar_mass},"
            f"charge_number={self.charge_number},"
            f"dissociation_energy={self.dissociation_energy},"
            f"ionisation_energy={self.ionisation_energy},"
            f"sigma_s={self.sigma_s},g0={self.g0},w_e={self.w_e},"
            f"b_e={self.b_e},"
            f"polarisability={self.polarisability},"
            f"multiplicity={self.multiplicity},"
            f"effective_electrons={self.effective_electrons},"
            f"electron_cross_section={self.electron_cross_section},"
            f"emission_lines={self.emission_lines},sources={self.sources})"
        )

    def __str__(self):
        if np.isclose(0, self.charge_number):
            sptype = "Diatomic molecule"
        else:
            sptype = "Diatomic ion"
        return (
            f"Species: {self.name}\nType: {sptype}\n"
            f"Stoichiometry: {self.stoichiometry}\n"
            f"Molar mass: {self.molar_mass} kg/mol\n"
            f"Charge number: {self.charge_number}\n"
            f"Dissociation energy: {self.dissociation_energy} J\n"
            f"Ionisation energy: {self.ionisation_energy} J\n"
            f"sigma_s: {self.sigma_s}\ng0: {self.g0}\nw_e: {self.w_e} J\n"
            f"B_e: {self.b_e} J\n"
            f"Polarisability: {self.polarisability} m^3\n"
            f"Multiplicity: {self.multiplicity}\n"
            f"Effective valence electrons: {self.effective_electrons}\n"
            f"Electron cross section data: {_cross_section_text(self)}\n"
            f"Emission lines: {len(self.emission_lines)}"
        )

    def internal_partition_function(self, T: float, dE: float) -> float:
        r"""Calculate the internal partition function for a diatomic species.

        Parameters
        ----------
        T : float
            Temperature, in :math:`\text{K}`.
        dE : float
            Ionisation energy lowering, in :math:`\text{J}`.

        Returns
        -------
        float
            The internal partition function.

        Notes
        -----
        The internal partition function of a diatomic species is equal to the
        product of its electronic partition function, its vibrational partition
        function, and its rotational partition function, which are given by:

        .. math::

            Z_{int} = Z_{el} Z_{vib} Z_{rot}

        where:

        .. math::

            Z_{el} = \sum_{i} g_i e^{-E_i / k_B T} \approx g_0

        is the electronic partition function, with :math:`g_i` the degeneracy
        of the energy level :math:`i` and :math:`E_i` the energy of the energy
        level :math:`i`, :math:`k_B` the Boltzmann constant, and :math:`T` the
        temperature. The sum is taken over all energy levels of the species, up
        to the ionisation energy lowered by :math:`dE` (:math:`dE` is the amont
        the ionisation energy is lowered by, in :math:`\text{J}`).

        For diatomic species, the current implementation of electronic
        partition function is equal to the ground state electronic energy level
        degeneracy. Since these species are generally present only at low
        temperatures where electronic excitation is limited compared to
        vibrational and rotational states, this approximation is reasonable.

        .. math::

            Z_{vib} = \frac{e^{-w_e / (2 k_B T)}}{1 - e^{-w_e / k_B T}}

        is the vibrational partition function, with :math:`w_e` the vibrational
        energy level constant for vibration mode, in :math:`\text{J}`.

        .. math::

            Z_{rot} = \frac{k_B T}{\sigma_s B_e}

        is the rotational partition function, with :math:`\sigma_s` the
        rotational symmetry constant and :math:`B_e` the rotational energy
        level constant, in :math:`\text{J}`.
        """
        kbt = u.k_b * T

        # Calculate the electronic partition function.
        # The electronic partition function is approximated by the ground state
        # electronic energy level degeneracy.
        electronic_partition_function = self.g0

        # Calculate the vibrational partition function.
        vibrational_partition_function = np.exp(-self.w_e / (2 * kbt)) / (
            1 - np.exp(-self.w_e / kbt)
        )

        # Calculate the rotational partition function.
        rotational_partition_function = kbt / (self.sigma_s * self.b_e)

        # Return the total internal partition function.
        return (
            electronic_partition_function
            * vibrational_partition_function
            * rotational_partition_function
        )

    def internal_energy(self, T: float, dE: float) -> float:
        r"""Calculate the internal energy of a diatomic species.

        Parameters
        ----------
        T : float
            Temperature, in :math:`\text{K}`.
        dE : float
            Ionisation energy lowering, in :math:`\text{J}`.

        Returns
        -------
        float
            The internal energy of the species, in :math:`\text{J}`.

        Notes
        -----
        The internal energy of a diatomic species is equal to the sum of its
        translational energy, electronic energy, rotational energy, and
        vibrational energy, which are given by:

        .. math::

            U_{int} = U_{tr} + U_{el} + U_{rot} + U_{vib}

        where:

        .. math::

            U_{tr} = \frac{3}{2} k_B T

        is the translational energy, with :math:`k_B` the Boltzmann constant
        and :math:`T` the temperature.

        .. math::

            U_{el} = 0

        is the electronic energy (since the electronic partition function is
        approximated by the ground state electronic energy level degeneracy).

        .. math::

            U_{rot} = k_B T

        is the rotational energy.

        .. math::

            U_{vib} = \frac{w_e}{2 \tanh(w_e / (2 k_B T))}

        is the vibrational energy, with :math:`w_e` the vibrational energy
        level constant for vibration mode, in :math:`\text{J}`.


        TODO: Check this --> The internal energy is defined as the sum of the
            translational energy and internal energy?
        """
        kbt = u.k_b * T

        # Calculate the translational energy.
        translational_energy = 3 / 2 * kbt

        # Calculate the electronic energy.
        # The electronic energy is zero since the electronic partition function
        # is approximated by the ground state electronic energy level
        # degeneracy.
        electronic_energy = 0

        # Calculate the rotational energy.
        rotational_energy = kbt

        # Calculate the vibrational energy.
        vibrational_energy = self.w_e / (2 * np.tanh(self.w_e / (2 * kbt)))

        # Return the total internal energy.
        return (
            translational_energy
            + electronic_energy
            + rotational_energy
            + vibrational_energy
        )

    def dinternal_energy_dT(self, T: float, dE: float) -> float:
        """Return analytical diatomic heat capacity per particle."""
        ratio = self.w_e / (2 * u.k_b * T)
        inverse_sinh = 2 * np.exp(-ratio) / (-np.expm1(-2 * ratio))
        return 2.5 * u.k_b + u.k_b * (ratio * inverse_sinh) ** 2


class Polyatomic(Species):
    def __init__(
        self,
        name: str,
        stoichiometry: dict[str, int],
        molar_mass: float,
        charge_number: int,
        ionisation_energy: float,
        dissociation_energy: float,
        linear_yn: bool,
        sigma_s: int,
        g0: float,
        wi_e: list[float],
        abc_e: list[float],
        polarisability: float,
        multiplicity: float,
        effective_electrons: float | None,
        electron_cross_section: float
        | tuple[float, float, float, float]
        | dict[str, list[float]]
        | None,
        emission_lines: list[tuple[float, float, float]],
        sources: list[str],
        absorption_cross_sections: dict | None = None,
    ):
        r"""Class for polyatomic plasma species.

        Polyatomic species is defined as molecules (bonded sets of atoms)
        or ions.

        Parameters
        ----------
        name : str
            A unique identifier for the species.
        stoichiometry : dict[str, int]
            Dictionary describing the elemental stoichiometry of the species
            (e.g. {'H': 2, 'O': 1} for H2O or H2O+).
        molar_mass : float
            Molar mass of the species in :math:`\text{kg.mol}^{-1}`.
        charge_number : int
            Charge on the species (in integer units of the fundamental charge).
        ionisation_energy : float
            Ionisation energy of the species in :math:`\text{J}`.
        dissociation_energy : float
            Dissociation energy of the species in :math:`\text{J}`.
        linear_yn : bool
            For linear molecules, only the B rotation constant is used in
            calculation of the rotational partition function. For non-linear
            molecules, all three are used.
        sigma_s : int
            Rotational symmetry constant.
        g0 : float
            Ground state electronic energy level degeneracy.
        wi_e : list[float]
            Vibrational energy level constants for each vibration mode,
            in :math:`\text{J}`.
        abc_e : list[float]
            A, B, and C rotational energy level constants in :math:`\text{J}`.
        polarisability : float
            Polarisability of the species, in :math:`\text{m}^3`.
        multiplicity : float
            Spin multiplicity (2S + 1) of the ground state.
        effective_electrons : float | None
            Effective number of electrons in valence shell, per eq.8 of
            [Cambi1991]_ for molecules (only required for neutral species).
            Calculated by ``n_effective_electrons_molecular`` in
            :mod:`minplascalc.functions_transport`.
        electron_cross_section : float | tuple[float, ...] | dict | None
            Cross section for elastic electron collisions, in math:`\text{m}^2`
            (only required for neutral species).
            Either a single constant value (a hard sphere), or a list of
            ``1 + 3n`` empirical fitting parameters
            ``[D1, D2, D3, D4, D2', D3', D4', ...]`` for ``n`` terms, as
            described in :func:`~minplascalc.functions_transport.Qe`.
            Alternatively a table of the momentum transfer cross section,
            ``{"energy": [...], "cross_section": [...]}`` with the
            electron energies in :math:`\text{J}` (ascending) and the
            cross sections in :math:`\text{m}^2` (all positive), which is
            integrated numerically instead.
            Could be None if not available.
        emission_lines : list[tuple[float, float, float]]
            Radiation emission line data - each entry in the list contains
            three values giving
            the line's wavelength :math:`\lambda` in :math:`\text{m}`,
            its :math:`g \times A` constant in :math:`\text{s}^{-1}`,
            and the energy of its upper level in :math:`\text{J}`.
        sources : list[str]
            Each dictionary represents a reference source from which the data
            was obtained.
        absorption_cross_sections : dict, optional
            Absorption cross section of the molecule against wavelength and
            temperature, for its radiation (for example molecular bands). Keys:

            * ``temperatures``: increasing, in K.
            * ``wavelengths``: increasing, vacuum, in m.
            * ``cross_sections``: one list per temperature, with a value for
              each wavelength, in :math:`\text{m}^2` per molecule in local
              thermodynamic equilibrium, including induced emission.

            Each value applies to the wavelengths nearer to its own than to
            any other, so a band spectrum with many narrow lines is best given
            as its values at the tabulated wavelengths, not as averages
            between them, which would overstate self-absorption.
        """
        super().__init__(
            name,
            stoichiometry,
            molar_mass,
            charge_number,
            polarisability,
            multiplicity,
            effective_electrons,
            electron_cross_section,
            emission_lines,
        )

        self.dissociation_energy = dissociation_energy
        self.ionisation_energy = ionisation_energy
        self.linear_yn = linear_yn
        self.sigma_s = sigma_s
        self.g0 = g0
        self.wi_e = wi_e
        self.abc_e = abc_e
        self.sources = deepcopy(sources)
        self.absorption_cross_sections = deepcopy(absorption_cross_sections)
        self._cross_section_table = _cross_section_table(
            absorption_cross_sections
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(name={self.name},"
            f"stoichiometry={self.stoichiometry},"
            f"molar_mass={self.molar_mass},"
            f"charge_number={self.charge_number},"
            f"dissociation_energy={self.dissociation_energy},"
            f"ionisation_energy={self.ionisation_energy},"
            f"linear_yn={self.linear_yn},sigma_s={self.sigma_s},"
            f"g0={self.g0},wi_e={self.wi_e},abc_e={self.abc_e},"
            f"polarisability={self.polarisability},"
            f"multiplicity={self.multiplicity},"
            f"effective_electrons={self.effective_electrons},"
            f"electron_cross_section={self.electron_cross_section},"
            f"emission_lines={self.emission_lines},sources={self.sources})"
        )

    def __str__(self):
        if np.isclose(0, self.charge_number):
            sptype = "Polyatomic molecule"
        else:
            sptype = "Polyatomic ion"
        return (
            f"Species: {self.name}\nType: {sptype}\n"
            f"Stoichiometry: {self.stoichiometry}\n"
            f"Molar mass: {self.molar_mass} kg/mol\n"
            f"Charge number: {self.charge_number}\n"
            f"Dissociation energy: {self.dissociation_energy} J\n"
            f"Ionisation energy: {self.ionisation_energy} J\n"
            f"linear_yn: {self.linear_yn}\nsigma_s: {self.sigma_s}\n"
            f"g0: {self.g0}\nwi_e: {self.wi_e} J\nABC_e: {self.abc_e} J\n"
            f"Polarisability: {self.polarisability} m^3\n"
            f"Multiplicity: {self.multiplicity}\n"
            f"Effective valence electrons: {self.effective_electrons}\n"
            f"Electron cross section data: {_cross_section_text(self)}\n"
            f"Emission lines: {len(self.emission_lines)}"
        )

    def internal_partition_function(self, T: float, dE: float) -> float:
        r"""Calculate the internal partition function for a polyatomic species.

        Parameters
        ----------
        T : float
            Temperature, in :math:`\text{K}`.
        dE : float
            Ionisation energy lowering, in :math:`\text{J}`.

        Returns
        -------
        float
            The internal partition function.

        Notes
        -----
        The internal partition function of a polyatomic species is equal to the
        product of its electronic partition function, its vibrational partition
        function, and its rotational partition function, which are given by:

        .. math::

            Z_{int} = Z_{el} Z_{vib} Z_{rot}

        where:

        .. math::

            Z_{el} = \sum_{i} g_i e^{-E_i / k_B T} \approx g_0

        is the electronic partition function, with :math:`g_i` the degeneracy
        of the energy level :math:`i` and :math:`E_i` the energy of the energy
        level :math:`i`, :math:`k_B` the Boltzmann constant, and :math:`T` the
        temperature. The sum is taken over all energy levels of the species, up
        to the ionisation energy lowered by :math:`dE` (:math:`dE` is the amont
        the ionisation energy is lowered by, in :math:`\text{J}`).

        For polyatomic species, the current implementation of electronic
        partition function is equal to the ground state electronic energy level
        degeneracy. Since these species are generally present only at low
        temperatures where electronic excitation is limited compared to
        vibrational and rotational states, this approximation is reasonable.

        .. math::

            Z_{vib} = \prod_{i} \frac{e^{-w_{e, i} / (2 k_B T)}}
                                {1 - e^{-w_{e, i} / k_B T}}

        is the vibrational partition function, with :math:`w_{e, i}` the
        vibrational energy level constant for vibration mode :math:`i`,
        in :math:`\text{J}`.

        .. math::

            Z_{rot} = \begin{cases}
                \frac{k_B T}{\sigma_s B_e} & \text{if linear} \\
                \sqrt{\pi} \frac{\sqrt{k_B^3 T^3}}{\sqrt{A_e B_e C_e}} &
                    \text{if non-linear}
            \end{cases}

        is the rotational partition function, with :math:`\sigma_s` the
        rotational symmetry constant, :math:`B_e` the rotational energy level
        constant, and :math:`A_e`, :math:`B_e`, and :math:`C_e` the rotational
        energy level constants, in :math:`\text{J}`.
        """
        kbt = u.k_b * T

        # Calculate the electronic partition function.
        # The electronic partition function is approximated by the ground state
        # electronic energy level degeneracy.
        electronic_partition_function = self.g0

        # Calculate the vibrational partition function.
        vibrationalpartition = np.prod(
            [
                np.exp(-wi / (2 * kbt)) / (1 - np.exp(-wi / kbt))
                for wi in self.wi_e
            ]
        )

        # Calculate the rotational partition function.
        if self.linear_yn:
            rotationalpartition = kbt / (self.sigma_s * self.abc_e[1])
        else:
            ABC = np.prod(self.abc_e)
            rotationalpartition = (
                np.sqrt(np.pi) / self.sigma_s * np.sqrt(kbt**3 / ABC)
            )

        # Return the total internal partition function.
        return (
            electronic_partition_function
            * vibrationalpartition
            * rotationalpartition
        )

    def internal_energy(self, T: float, dE: float) -> float:
        r"""Calculate the internal energy of a polyatomic species.

        Parameters
        ----------
        T : float
            Temperature, in :math:`\text{K}`.
        dE : float
            Ionisation energy lowering, in :math:`\text{J}`.

        Returns
        -------
        float
            The internal energy of the species, in :math:`\text{J}`.

        Notes
        -----
        The internal energy of a polyatomic species is equal to the sum of its
        translational energy, electronic energy, rotational energy, and
        vibrational energy, which are given by:

        .. math::

            U_{int} = U_{tr} + U_{el} + U_{rot} + U_{vib}

        where:

        .. math::

            U_{tr} = \frac{3}{2} k_B T

        is the translational energy, with :math:`k_B` the Boltzmann constant
        and :math:`T` the temperature (in :math:`\text{K}`).

        .. math::

            U_{el} = 0

        is the electronic energy (since the electronic partition function is
        approximated by the ground state electronic energy level degeneracy).

        .. math::

            U_{rot} = \begin{cases}
                k_B T & \text{if linear} \\
                \frac{3}{2} k_B T & \text{if non-linear}
            \end{cases}

        is the rotational energy.

        .. math::

            U_{vib} = \sum_{i} \frac{w_{e, i}}{2 \tanh(w_{e, i} / (2 k_B T))}

        is the vibrational energy, with :math:`w_{e, i}` the vibrational energy
        level constant for vibration mode :math:`i`.


        TODO: Check this --> The internal energy is defined as the sum of the
            translational energy and internal energy?
        """
        kbt = u.k_b * T

        # Calculate the translational energy.
        translational_energy = 1.5 * kbt

        # Calculate the electronic energy.
        # The electronic energy is zero since the electronic partition function
        # is approximated by the ground state electronic energy level
        # degeneracy.
        electronic_energy = 0

        # Calculate the rotational energy.
        if self.linear_yn:
            rotational_energy = kbt
        else:
            rotational_energy = 1.5 * kbt

        # Calculate the vibrational energy.
        vibrational_energy = np.sum(
            [wi / (2 * np.tanh(wi / (2 * kbt))) for wi in self.wi_e]
        )

        # Return the total internal energy.
        return (
            translational_energy
            + electronic_energy
            + rotational_energy
            + vibrational_energy
        )

    def dinternal_energy_dT(self, T: float, dE: float) -> float:
        """Return analytical polyatomic heat capacity per particle."""
        ratios = np.asarray(self.wi_e) / (2 * u.k_b * T)
        inverse_sinh = 2 * np.exp(-ratios) / (-np.expm1(-2 * ratios))
        rotational = 1.0 if self.linear_yn else 1.5
        return u.k_b * (
            1.5 + rotational + np.sum((ratios * inverse_sinh) ** 2)
        )


class Electron(BaseSpecies):
    def __init__(self):
        """Class for electrons as a plasma species."""
        self.name = "e"
        self.stoichiometry = {}
        self.molar_mass = u.m_e * u.N_a
        self.charge_number = -1

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(name={self.name},"
            f"molar_mass={self.molar_mass},charge_number={self.charge_number})"
        )

    def __str__(self):
        return (
            f"Species: e\nType: Electron\n"
            f"Molar mass: {self.molar_mass} kg/mol\n"
            f"Charge number: {self.charge_number}"
        )

    # noinspection PyUnusedLocal
    def internal_partition_function(self, T: float, dE: float) -> float:
        r"""Calculate the internal partition function for an electron.

        Parameters
        ----------
        T : float
            Temperature, in :math:`\text{K}`.
        dE : float
            Ionisation energy lowering, in :math:`\text{J}`.

        Returns
        -------
        float
            The internal partition function.

        Notes
        -----
        The internal partition function of an electron is equal to its
        electronic partition function, which is equal to the degeneracy of the
        electron, which is 2.

        .. math::

            Z_{int} = Z_{el} = g_{el} = 2
        """
        return 2.0

    def internal_energy(self, T: float, dE: float) -> float:
        r"""Calculate the internal energy of an electron.

        Parameters
        ----------
        T : float
            Temperature, in :math:`\text{K}`.
        dE : float
            Ionisation energy lowering, in :math:`\text{J}`.

        Returns
        -------
        float
            The internal energy of the species, in :math:`\text{J}`.

        Notes
        -----
        The internal energy of an electron is equal to the sum of its
        translational energy and electronic energy, which are given by:

        .. math::

            U_{int} = U_{tr} + U_{el}

        where:

        .. math::

            U_{tr} = \frac{3}{2} k_B T

        is the translational energy, with :math:`k_B` the Boltzmann constant
        and :math:`T` the temperature.

        .. math::

            U_{el} = 0

        is the electronic energy (since the electronic partition function is
        equal to the degeneracy of the electron, which is 2).
        """
        # Calculate the translational energy.
        translational_energy = 1.5 * u.k_b * T
        # Calculate the electronic energy.
        electronic_energy = 0.0
        # Return the total internal energy.
        return translational_energy + electronic_energy

    def dinternal_energy_dT(self, T: float, dE: float) -> float:
        """Return electron heat capacity per particle."""
        return 1.5 * u.k_b


def from_file(datafile: str | Path) -> Monatomic | Diatomic | Polyatomic:
    """Create a species from a data file in JSON format.

    Parameters
    ----------
    datafile : str | Path
        Path to a JSON data file describing the electronic and molecular
        properties of the species.

    Returns
    -------
    species : Monatomic or Diatomic or Polyatomic
        A species object with the properties described in the data file.
    """
    # Load the data from the file.
    with open(datafile) as f:
        species_data = json.load(f)

    # Determine the number of atoms in the species.
    number_atoms = sum(species_data["stoichiometry"].values())

    # Create the appropriate species object.
    if number_atoms == 1:
        return Monatomic(
            species_data["name"],
            species_data["stoichiometry"],
            species_data["molar_mass"],
            species_data["charge_number"],
            species_data["ionisation_energy"],
            species_data["energy_levels"],
            species_data["polarisability"],
            species_data["multiplicity"],
            species_data["effective_electrons"],
            species_data["electron_cross_section"],
            species_data["emission_lines"],
            species_data["sources"],
            species_data.get("photoionisation_cross_sections"),
            species_data.get("stark_widths"),
        )
    elif number_atoms == 2:
        return Diatomic(
            species_data["name"],
            species_data["stoichiometry"],
            species_data["molar_mass"],
            species_data["charge_number"],
            species_data["ionisation_energy"],
            species_data["dissociation_energy"],
            species_data["sigma_s"],
            species_data["g0"],
            species_data["w_e"],
            species_data["b_e"],
            species_data["polarisability"],
            species_data["multiplicity"],
            species_data["effective_electrons"],
            species_data["electron_cross_section"],
            species_data["emission_lines"],
            species_data["sources"],
            species_data.get("absorption_cross_sections"),
        )
    else:
        return Polyatomic(
            species_data["name"],
            species_data["stoichiometry"],
            species_data["molar_mass"],
            species_data["charge_number"],
            species_data["ionisation_energy"],
            species_data["dissociation_energy"],
            species_data["linear_yn"],
            species_data["sigma_s"],
            species_data["g0"],
            species_data["wi_e"],
            species_data["abc_e"],
            species_data["polarisability"],
            species_data["multiplicity"],
            species_data["effective_electrons"],
            species_data["electron_cross_section"],
            species_data["emission_lines"],
            species_data["sources"],
            species_data.get("absorption_cross_sections"),
        )


def from_name(name: str) -> Monatomic | Diatomic | Polyatomic:
    """Create a species from the species database.

    Parameters
    ----------
    name : str
        Name of the species.

    Returns
    -------
    species : Monatomic or Diatomic or Polyatomic
        A species object with the properties described in the data file.

    Raises
    ------
    FileNotFoundError
        If no data file exists for the species.
    ValueError
        If the data file holds a species with a different name than
        requested, for example because the file has been misnamed or
        replaced.

    Notes
    -----
    Files are named by :func:`species_filename`, which keeps the names of
    species that differ only in case (``Co`` and ``CO``) distinct on
    case-insensitive file systems.
    """
    filename = SPECIES_PATH / species_filename(name)

    # Check if the file exists.
    if not filename.exists():
        raise FileNotFoundError(f"Species data file {filename} not found.")

    species = from_file(str(filename))
    if species.name != name:
        raise ValueError(
            f"Species data file {filename} contains species "
            f"{species.name!r}, not {name!r}."
        )
    return species
