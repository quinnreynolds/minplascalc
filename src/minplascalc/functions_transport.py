"""Functions for transport properties calculations."""

from typing import TYPE_CHECKING

import numpy as np
import scipy.linalg as scl  # type: ignore[import-untyped]
from numba import njit  # type: ignore[import-untyped]
from scipy import constants  # type: ignore[import-untyped]
from scipy.interpolate import CubicSpline  # type: ignore[import-untyped]
from scipy.special import gamma, gammaln  # type: ignore[import-untyped]

from minplascalc import units as u

if TYPE_CHECKING:
    from minplascalc.mixture import LTE
    from minplascalc.species import Species

ke = 1 / (4 * u.pi * u.epsilon_0)
a0 = constants.physical_constants["Bohr radius"][0]
egamma = np.euler_gamma


#############################################################################
# Table 2 of [Laricchiuta2007]_
# "Fitting parameters, entering in Eq. (16), of classical transport collision
# integrals \Omega^{(l,s), \star} for neutral–neutral interactions (m = 6)."
c0_nn_11 = [
    7.884756e-1,
    -2.952759e-1,
    5.020892e-1,
    -9.042460e-1,
    -3.373058,
    4.161981,
    2.462523,
]
c1_nn_11 = [
    -2.438494e-2,
    -1.744149e-3,
    4.316985e-2,
    -4.017103e-2,
    2.458538e-1,
    2.202737e-1,
    3.231308e-1,
]
c2_nn_11 = [0, 0, 0, 0, -4.850047e-3, -1.718010e-2, -2.281072e-2]
c0_nn_12 = [
    7.123565e-1,
    -2.910530e-1,
    4.187065e-2,
    -9.287685e-1,
    -3.598542,
    3.934824,
    2.578084,
]
c1_nn_12 = [
    -2.688875e-2,
    -2.065175e-3,
    4.060236e-2,
    -2.342270e-2,
    2.545120e-1,
    2.699944e-1,
    3.449024e-1,
]
c2_nn_12 = [0, 0, 0, 0, -4.685966e-3, -2.009886e-2, -2.292710e-2]
c0_nn_13 = [
    6.606022e-1,
    -2.870900e-1,
    -2.519690e-1,
    -9.173046e-1,
    -3.776812,
    3.768103,
    2.695440,
]
c1_nn_13 = [
    -2.831448e-2,
    -2.232827e-3,
    3.778211e-2,
    -1.864476e-2,
    2.552528e-1,
    3.155025e-1,
    3.597998e-1,
]
c2_nn_13 = [0, 0, 0, 0, -4.237220e-3, -2.218849e-2, -2.267102e-2]
c0_nn_14 = [
    6.268016e-1,
    -2.830834e-1,
    -4.559927e-1,
    -9.334638e-1,
    -3.947019,
    3.629926,
    2.824905,
]
c1_nn_14 = [
    -2.945078e-2,
    -2.361273e-3,
    3.705640e-2,
    -1.797329e-2,
    2.446843e-1,
    3.761272e-1,
    3.781709e-1,
]
c2_nn_14 = [0, 0, 0, 0, -3.176374e-3, -2.451016e-2, -2.251978e-2]
c0_nn_15 = [
    5.956859e-1,
    -2.804989e-1,
    -5.965551e-1,
    -8.946001e-1,
    -4.076798,
    3.458362,
    2.982260,
]
c1_nn_15 = [
    -2.915893e-2,
    -2.298968e-3,
    3.724395e-2,
    -2.550731e-2,
    1.983892e-1,
    4.770695e-1,
    4.014572e-1,
]
c2_nn_15 = [0, 0, 0, 0, -5.014065e-4, -2.678054e-2, -2.142580e-2]
c0_nn_22 = [
    7.898524e-1,
    -2.998325e-1,
    7.077103e-1,
    -8.946857e-1,
    -2.958969,
    4.348412,
    2.205440,
]
c1_nn_22 = [
    -2.114115e-2,
    -1.243977e-3,
    3.583907e-2,
    -2.473947e-2,
    2.303358e-1,
    1.920321e-1,
    2.567027e-1,
]
c2_nn_22 = [0, 0, 0, 0, -5.226562e-3, -1.496557e-2, -1.861359e-2]
c0_nn_23 = [
    7.269006e-1,
    -2.972304e-1,
    3.904230e-1,
    -9.442201e-1,
    -3.137828,
    4.190370,
    2.319751,
]
c1_nn_23 = [
    -2.233866e-2,
    -1.392888e-3,
    3.231655e-2,
    -1.494805e-2,
    2.347767e-1,
    2.346004e-1,
    2.700236e-1,
]
c2_nn_23 = [0, 0, 0, 0, -4.963979e-3, -1.718963e-2, -1.854217e-2]
c0_nn_24 = [
    6.829159e-1,
    -2.943232e-1,
    1.414623e-1,
    -9.720228e-1,
    -3.284219,
    4.011692,
    2.401249,
]
c1_nn_24 = [
    -2.332763e-2,
    -1.514322e-3,
    3.075351e-2,
    -1.038869e-2,
    2.243767e-1,
    3.005083e-1,
    2.943600e-1,
]
c2_nn_24 = [0, 0, 0, 0, -3.913041e-3, -2.012373e-2, -1.884503e-2]
c0_nn_33 = [
    7.468781e-1,
    -2.947438e-1,
    2.234096e-1,
    -9.974591e-1,
    -3.381787,
    4.094540,
    2.476087,
]
c1_nn_33 = [
    -2.518134e-2,
    -1.811571e-3,
    3.681114e-2,
    -2.670805e-2,
    2.372932e-1,
    2.756466e-1,
    3.300898e-1,
]
c2_nn_33 = [0, 0, 0, 0, -4.239629e-3, -2.009227e-2, -2.223317e-2]
c0_nn_44 = [
    7.365470e-1,
    -2.968650e-1,
    3.747555e-1,
    -9.944036e-1,
    -3.136655,
    4.145871,
    2.315532,
]
c1_nn_44 = [
    -2.242357e-2,
    -1.396696e-3,
    2.847063e-2,
    -1.378926e-2,
    2.176409e-1,
    2.855836e-1,
    2.842981e-1,
]
c2_nn_44 = [0, 0, 0, 0, -3.899247e-3, -1.939452e-2, -1.874462e-2]
c_nn_11 = np.array(
    [c0_nn_11, c1_nn_11, c2_nn_11], dtype=np.float64
).transpose()
c_nn_12 = np.array(
    [c0_nn_12, c1_nn_12, c2_nn_12], dtype=np.float64
).transpose()
c_nn_13 = np.array(
    [c0_nn_13, c1_nn_13, c2_nn_13], dtype=np.float64
).transpose()
c_nn_14 = np.array(
    [c0_nn_14, c1_nn_14, c2_nn_14], dtype=np.float64
).transpose()
c_nn_15 = np.array(
    [c0_nn_15, c1_nn_15, c2_nn_15], dtype=np.float64
).transpose()
c_nn_22 = np.array(
    [c0_nn_22, c1_nn_22, c2_nn_22], dtype=np.float64
).transpose()
c_nn_23 = np.array(
    [c0_nn_23, c1_nn_23, c2_nn_23], dtype=np.float64
).transpose()
c_nn_24 = np.array(
    [c0_nn_24, c1_nn_24, c2_nn_24], dtype=np.float64
).transpose()
c_nn_33 = np.array(
    [c0_nn_33, c1_nn_33, c2_nn_33], dtype=np.float64
).transpose()
c_nn_44 = np.array(
    [c0_nn_44, c1_nn_44, c2_nn_44], dtype=np.float64
).transpose()
fillnan = np.full(c_nn_11.shape, np.nan, dtype=np.float64)
c_nn = np.array(
    [
        [c_nn_11, c_nn_12, c_nn_13, c_nn_14, c_nn_15],
        [fillnan, c_nn_22, c_nn_23, c_nn_24, fillnan],
        [fillnan, fillnan, c_nn_33, fillnan, fillnan],
        [fillnan, fillnan, fillnan, c_nn_44, fillnan],
    ],
    dtype=np.float64,
)

#############################################################################
# Table 1 of [Laricchiuta2007]_
# "Fitting parameters, entering in Eq. (16), of classical transport collision
# integrals \Omega^{(l,s), \star} for neutral–ion interactions (m = 4)."
c0_in_11 = [
    9.851755e-1,
    -4.737800e-1,
    7.080799e-1,
    -1.239439,
    -4.638467,
    3.841835,
    2.317342,
]
c1_in_11 = [
    -2.870704e-2,
    -1.370344e-3,
    4.575312e-3,
    -3.683605e-2,
    4.418904e-1,
    3.277658e-1,
    3.912768e-1,
]
c2_in_11 = [0, 0, 0, 0, -1.220292e-2, -2.660275e-2, -3.136223e-2]
c0_in_12 = [
    8.361751e-1,
    -4.707355e-1,
    1.771157e-1,
    -1.094937,
    -4.976384,
    3.645873,
    2.428864,
]
c1_in_12 = [
    -3.201292e-2,
    -1.783284e-3,
    1.172773e-2,
    -3.115598e-2,
    4.708074e-1,
    3.699452e-1,
    4.267351e-1,
]
c2_in_12 = [0, 0, 0, 0, -1.283818e-2, -2.988684e-2, -3.278874e-2]
c0_in_13 = [
    7.440562e-1,
    -4.656306e-1,
    -1.465752e-1,
    -1.080410,
    -5.233907,
    3.489814,
    2.529678,
]
c1_in_13 = [
    -3.453851e-2,
    -2.097901e-3,
    1.446209e-2,
    -2.712029e-2,
    4.846691e-1,
    4.140270e-1,
    4.515088e-1,
]
c2_in_13 = [0, 0, 0, 0, -1.280346e-2, -3.250138e-2, -3.339293e-2]
c0_in_14 = [
    6.684360e-1,
    -4.622014e-1,
    -3.464990e-1,
    -1.054374,
    -5.465789,
    3.374614,
    2.648622,
]
c1_in_14 = [
    -3.515695e-2,
    -2.135808e-3,
    1.336362e-2,
    -3.149321e-2,
    4.888443e-1,
    4.602468e-1,
    4.677409e-1,
]
c2_in_14 = [0, 0, 0, 0, -1.228090e-2, -3.463073e-2, -3.339297e-2]
c0_in_15 = [
    6.299083e-1,
    -4.560921e-1,
    -5.228598e-1,
    -1.124725,
    -5.687354,
    3.267709,
    2.784725,
]
c1_in_15 = [
    -3.720000e-2,
    -2.395779e-3,
    1.594610e-2,
    -2.862354e-2,
    4.714789e-1,
    5.281419e-1,
    4.840700e-1,
]
c2_in_15 = [0, 0, 0, 0, -1.056602e-2, -3.678869e-2, -3.265127e-2]
c0_in_22 = [
    9.124518e-1,
    -4.697184e-1,
    1.031053,
    -1.090782,
    -4.127243,
    4.059078,
    2.086906,
]
c1_in_22 = [
    -2.398461e-2,
    -7.809681e-4,
    4.069668e-3,
    -2.413508e-2,
    4.302667e-1,
    2.597379e-1,
    2.920310e-1,
]
c2_in_22 = [0, 0, 0, 0, -1.352874e-2, -2.169951e-2, -2.560437e-2]
c0_in_23 = [
    8.073459e-1,
    -4.663682e-1,
    6.256342e-1,
    -1.063437,
    -4.365989,
    3.854346,
    2.146207,
]
c1_in_23 = [
    -2.581232e-2,
    -1.030271e-3,
    4.086881e-3,
    -1.235489e-2,
    4.391454e-1,
    3.219224e-1,
    3.325620e-1,
]
c2_in_23 = [0, 0, 0, 0, -1.314615e-2, -2.587493e-2, -2.686959e-2]
c0_in_24 = [
    7.324117e-1,
    -4.625614e-1,
    3.315871e-1,
    -1.055706,
    -4.571022,
    3.686006,
    2.217893,
]
c1_in_24 = [
    -2.727580e-2,
    -1.224292e-3,
    7.216776e-3,
    -8.585500e-3,
    4.373660e-1,
    3.854493e-1,
    3.641196e-1,
]
c2_in_24 = [0, 0, 0, 0, -1.221457e-2, -2.937568e-2, -2.763824e-2]
c0_in_33 = [
    8.402943e-1,
    -4.727437e-1,
    4.724228e-1,
    -1.213660,
    -4.655574,
    3.817178,
    2.313186,
]
c1_in_33 = [
    -2.851694e-2,
    -1.328784e-3,
    7.706027e-3,
    -3.456656e-2,
    4.467685e-1,
    3.503180e-1,
    3.889828e-1,
]
c2_in_33 = [0, 0, 0, 0, -1.237864e-2, -2.806506e-2, -3.120619e-2]
c0_in_44 = [
    8.088842e-1,
    -4.659483e-1,
    6.092981e-1,
    -1.113323,
    -4.349145,
    3.828467,
    2.138075,
]
c1_in_44 = [
    -2.592379e-2,
    -1.041599e-3,
    1.428402e-3,
    -1.031574e-2,
    4.236246e-1,
    3.573461e-1,
    3.388072e-1,
]
c2_in_44 = [0, 0, 0, 0, -1.210668e-2, -2.759622e-2, -2.669344e-2]
c_in_11 = np.array(
    [c0_in_11, c1_in_11, c2_in_11], dtype=np.float64
).transpose()
c_in_12 = np.array(
    [c0_in_12, c1_in_12, c2_in_12], dtype=np.float64
).transpose()
c_in_13 = np.array(
    [c0_in_13, c1_in_13, c2_in_13], dtype=np.float64
).transpose()
c_in_14 = np.array(
    [c0_in_14, c1_in_14, c2_in_14], dtype=np.float64
).transpose()
c_in_15 = np.array(
    [c0_in_15, c1_in_15, c2_in_15], dtype=np.float64
).transpose()
c_in_22 = np.array(
    [c0_in_22, c1_in_22, c2_in_22], dtype=np.float64
).transpose()
c_in_23 = np.array(
    [c0_in_23, c1_in_23, c2_in_23], dtype=np.float64
).transpose()
c_in_24 = np.array(
    [c0_in_24, c1_in_24, c2_in_24], dtype=np.float64
).transpose()
c_in_33 = np.array(
    [c0_in_33, c1_in_33, c2_in_33], dtype=np.float64
).transpose()
c_in_44 = np.array(
    [c0_in_44, c1_in_44, c2_in_44], dtype=np.float64
).transpose()
fillnan = np.full(c_in_11.shape, np.nan, dtype=np.float64)
c_in = np.array(
    [
        [c_in_11, c_in_12, c_in_13, c_in_14, c_in_15],
        [fillnan, c_in_22, c_in_23, c_in_24, fillnan],
        [fillnan, fillnan, c_in_33, fillnan, fillnan],
        [fillnan, fillnan, fillnan, c_in_44, fillnan],
    ],
    dtype=np.float64,
)


#############################################################################
# Potentials functions.


def n_effective_electrons(nint, nout):
    r"""Effective number of electrons of an **atom**, eq. 6 of [Cambi1991]_.

    Parameters
    ----------
    nint : float
        Number of inner-shell (core) electrons, :math:`N_{int}`.
    nout : float
        Number of outer-shell electrons, :math:`N_{ext}`.

    Returns
    -------
    float
        Effective number of electrons :math:`N_{eff}`.

    Notes
    -----
    .. math::

        N_{eff} = N_{ext} \left[1 + \left(1 - \frac{N_{ext}}{N_{int}}\right)
                  \left(\frac{N_{int}}{N_{int} + N_{ext}}\right)^2\right]

    This formula is for atoms. For molecules use
    :func:`n_effective_electrons_molecular`, which is eq. 8 of the same paper.
    An atom with no inner electrons (H, He) has :math:`N_{eff} = N_{ext}`.

    Examples
    --------
    Oxygen (1s2 core, 6 outer electrons) gives 5.25, as stored in the species
    database:

    >>> n_effective_electrons(2, 6)
    5.25
    """
    if nint == 0:
        return nout
    return nout * (1 + (1 - nout / nint) * (nint / (nout + nint)) ** 2)


def n_effective_electrons_molecular(nbond, nnonbond):
    r"""Effective number of electrons of a **molecule**, eq. 8 of [Cambi1991]_.

    Parameters
    ----------
    nbond : float
        Number of bond electrons, :math:`N_b`: the outer-shell electrons
        involved in the bonds (twice the sum of the bond orders).
    nnonbond : float
        Number of nonbond outer-shell electrons, :math:`N_{nb}`: lone pairs
        and other outer electrons not involved in the bonds.

    Returns
    -------
    float
        Effective number of electrons :math:`N_{eff}`.

    Raises
    ------
    ValueError
        If either number is negative, or if both are zero.

    Notes
    -----
    .. math::

        N_{eff} = N_t \left(1 - \frac{N_b N_{nb}}{N_t^2}\right)

    where :math:`N_t = N_b + N_{nb}` is the number of outer-shell (valence)
    electrons of the molecule. The remaining inner-shell electrons are
    treated as part of a hard core and do not contribute. Cambi et al.
    derived the formula for molecules made up of light atoms. It reduces to
    :math:`N_{eff} = N_t` when there are no nonbond electrons (hydrocarbons)
    or no bond electrons.

    This is not the same as the atomic formula
    :func:`n_effective_electrons`, which should not be used for molecules.

    Examples
    --------
    The values given in Table VIII of [Cambi1991]_: O2 (double bond, two
    lone pairs on each atom) and CO (or N2) with 10 valence electrons:

    >>> round(n_effective_electrons_molecular(4, 8), 2)
    9.33
    >>> n_effective_electrons_molecular(6, 4)
    7.6
    >>> n_effective_electrons_molecular(8, 0)  # CH4
    8.0
    """
    if nbond < 0 or nnonbond < 0:
        raise ValueError("Numbers of electrons cannot be negative.")
    nt = nbond + nnonbond
    if nt == 0:
        raise ValueError("A molecule needs at least one outer-shell electron.")
    return nt * (1 - nbond * nnonbond / nt**2)


def electron_cross_section_chernyi(
    polarisability: float, dipole_moment: float = 0.0
) -> dict[str, list[float]]:
    r"""Estimate the electron cross section of a neutral species.

    Estimate the elastic momentum transfer cross section for collisions between
    electrons and a neutral atom or molecule from its polarisability and
    permanent dipole moment, using the polarisation and dipole models described
    by [Chernyi2002]_. This is a utility for preparing species data where no
    measured or calculated cross section is available. minplascalc does not
    call it itself.

    Parameters
    ----------
    polarisability : float
        Polarisability of the species, in m^3 (as in species data files).
    dipole_moment : float, optional
        Permanent electric dipole moment of the species, in C m (1 debye is
        3.33564e-30 C m). Default is 0, for atoms and non-polar molecules.

    Returns
    -------
    dict
        The cross section as a table, ``{"energy": [...], "cross_section":
        [...]}``, with electron energies in J and cross sections in m^2. It can
        be used as the ``electron_cross_section`` of a species.

    Raises
    ------
    ValueError
        If the polarisability is not a positive number, or the dipole moment is
        not a number that is zero or positive.

    Notes
    -----
    The estimate is the larger of a polarisation part and a dipole part, at
    each electron energy :math:`E`.

    The polarisation (Langevin) part, for polarisability :math:`\alpha`, is

    .. math::

        Q_p = 2 \pi \sqrt{\frac{\alpha e^2}{8 \pi \varepsilon_0 E}}

    It applies for energies above :math:`E_L = Ry \, a_0^3 / \alpha`, and
    is held at its value at :math:`E_L` below that.

    The dipole part, for a dipole moment :math:`D`, is the Born result

    .. math::

        Q_d = \frac{4 \pi D^2 a_0^2 E_h}{3 E}

    for :math:`D < 0.4` (with :math:`D` in units of :math:`e a_0`, and
    :math:`E_h` the Hartree energy), and Chernyi's fit

    .. math::

        Q_d = \frac{A}{E}, \quad
        \log_{10} A = 0.87 + 2 \log_{10}(2.54 D) - \log_{10}^2(2.54 D)

    for larger :math:`D` (with :math:`E` in eV and :math:`Q_d` in square
    angstroms). It is held at its value at 0.05 eV below that energy.

    Taking the larger of the two parts, and the two low-energy limits, are
    choices made in minplascalc to get a usable curve over all energies.

    Between these limits and the energies at which the two parts cross, the
    estimate is a power law of the energy. The returned table has a point at
    each of those energies, so minplascalc's log-log interpolation and
    extrapolation of the table reproduce the estimate without further error.

    This is a rough estimate, often only good to within a factor of two. It
    does not describe resonances or Ramsauer-Townsend minima, so it is a poor
    choice for the noble gases and for molecules with strong shape resonances.
    Use measured or calculated cross sections where they exist.

    Examples
    --------
    Silicon monoxide, with a polarisability of 4.4 cubic angstroms and a dipole
    moment of 3.1 debye:

    >>> table = electron_cross_section_chernyi(4.4e-30, 3.1 * 3.33564e-30)
    >>> sorted(table)
    ['cross_section', 'energy']
    """
    if not (np.isfinite(polarisability) and polarisability > 0):
        raise ValueError("The polarisability must be a positive number.")
    if not (np.isfinite(dipole_moment) and dipole_moment >= 0):
        raise ValueError(
            "The dipole moment must be zero or a positive number."
        )

    hartree = constants.physical_constants["Hartree energy"][0]
    ev = constants.electron_volt

    # Each part is coefficient * E^power above its limit, constant below it.
    langevin = 2 * u.pi * np.sqrt(ke * polarisability * u.e**2 / 2)
    langevin_limit = 0.5 * hartree * a0**3 / polarisability

    dipole = 0.0
    dipole_limit = 0.05 * ev
    d = dipole_moment / (u.e * a0)
    if 0 < d < 0.4:
        dipole = 4 * u.pi * d**2 * a0**2 * hartree / 3
    elif d >= 0.4:
        x = np.log10(2.54 * d)
        dipole = 10 ** (0.87 + 2 * x - x**2) * 1e-20 * ev

    nodes = {langevin_limit}
    if dipole > 0:
        nodes.add(dipole_limit)
        # Where the parts cross, with both falling or with one of them held.
        both = (dipole / langevin) ** 2
        if both > max(langevin_limit, dipole_limit):
            nodes.add(both)
        dipole_held = (langevin * dipole_limit / dipole) ** 2
        if langevin_limit < dipole_held < dipole_limit:
            nodes.add(dipole_held)
        langevin_held = dipole * np.sqrt(langevin_limit) / langevin
        if dipole_limit < langevin_held < langevin_limit:
            nodes.add(langevin_held)
    # Outer points, so that the table's extrapolation follows the estimate.
    nodes.update(
        {min(1e-3 * ev, min(nodes) / 2), max(300 * ev, 2 * max(nodes))}
    )

    energy = np.array(sorted(nodes))
    cross_section = langevin / np.sqrt(np.maximum(energy, langevin_limit))
    if dipole > 0:
        cross_section = np.maximum(
            cross_section, dipole / np.maximum(energy, dipole_limit)
        )
    return {
        "energy": energy.tolist(),
        "cross_section": cross_section.tolist(),
    }


def pot_parameters_neut_neut(
    species_i: "Species", species_j: "Species"
) -> tuple[float, float]:
    r"""Calculate potential parameters for a neutral-neutral pair.

    Calculate the equilibrium distance and binding energy for a
    neutral-neutral pair.

    Parameters
    ----------
    species_i : Species
        First species.
    species_j : Species
        Second species.

    Returns
    -------
    tuple[float, float]
        Equilibrium distance and binding energy.

    Notes
    -----
    The equilibrium distance is given by eq. 6 of [Laricchiuta2007]_ by the
    formula:

    .. math::

        r_e = 1.767 \frac{\alpha_1^{1 / 3}+\alpha_2^{1 / 3}}
                         {\left(\alpha_1 \alpha_2\right)^{0.095}}

    where :math:`\alpha_i` is the polarisability of species :math:`i` in m^3.


    The binding energy is given by eq. 7 of [Laricchiuta2007]_ by the formula:

    .. math::

        \epsilon_0 = 0.72 \frac{C_d}{r_e^6}

    where :math:`C_d` is the effective long-range London coefficient, defined
    in eq. 8 of [Laricchiuta2007]_ by the formula:

    .. math::

        C_d = 15.7 \frac{\alpha_1 \alpha_2}
                    {\sqrt{\frac{\alpha_1}{n_1}} + \sqrt{\frac{\alpha_2}{n_2}}}

    with :math:`n_i` the effective number of electrons of species :math:`i`.
    """
    # Polarisabilities of the species, in m^3.
    alpha_i = species_i.polarisability * 1e30
    alpha_j = species_j.polarisability * 1e30
    # Effective long-range London coefficient, as defined in eq. 8 of
    # [Laricchiuta2007]_.
    if (
        species_i.effective_electrons is None
        or species_j.effective_electrons is None
    ):
        raise ValueError(
            "Effective number of electrons must be provided for neutral"
            " species."
        )
    n_eff_i = species_i.effective_electrons
    n_eff_j = species_j.effective_electrons

    # Effective long-range London coefficient, as defined in eq. 8 of
    # [Laricchiuta2007]_.
    C_d = (
        15.7
        * alpha_i
        * alpha_j
        / (np.sqrt(alpha_i / n_eff_i) + np.sqrt(alpha_j / n_eff_j))
    )
    # Equilibrium distance r_e, as defined in eq. 6 of [Laricchiuta2007]_.
    r_e = (
        1.767
        * (alpha_i ** (1 / 3) + alpha_j ** (1 / 3))
        / (alpha_i * alpha_j) ** 0.095
    )
    # Binding energy epsilon_0, as defined in eq. 7 of [Laricchiuta2007]_.
    epsilon_0 = 0.72 * C_d / r_e**6

    # Return the equilibrium distance and the binding energy.
    return r_e, epsilon_0


def pot_parameters_ion_neut(
    species_ion: "Species",
    species_neutral: "Species",
) -> tuple[float, float]:
    r"""Calculate potential parameters for an ion-neutral pair.

    Calculate the equilibrium distance and binding energy for an
    ion-neutral pair.

    Parameters
    ----------
    species_ion : Species
        Ion species.
    species_neutral : Species
        Neutral species.

    Returns
    -------
    tuple[float, float]
        Equilibrium distance and binding energy.

    Notes
    -----
    The equilibrium distance is given by eq. 9 of [Laricchiuta2007]_ by the
    formula:

    .. math::

        r_e = 1.767 \frac{\alpha_i^{1 / 3}+\alpha_n^{1 / 3}}
                         {\left(\alpha_i \alpha_n
                         \left[ 1 + \frac{1}{\rho}\right] \right)^{0.095}}

    where :math:`\alpha_i` is the polarisability of the ion species and
    :math:`\alpha_n` is the polarisability of the neutral species, both in m^3.

    The binding energy is given by eq. 10 of [Laricchiuta2007]_ by the formula:

    .. math::

        \epsilon_0 = 5.2 \frac{z^2 \alpha_n}{r_e^4} \left(1 + \rho\right)

    where :math:`z` is the charge number of the ion species, :math:`\alpha_n`
    is the polarisability of the neutral species in m^3

    :math:`\rho` is representative of the relative role of dispersion and
    induction attraction components in proximity to the equilibrium distance,
    defined in eq. 11 of [Laricchiuta2007]_ by the formula:

    .. math::

        \rho = \frac{\alpha_i}
                    {z^2 \sqrt{\alpha_n} \left(1 + \left(2 \alpha_i /
                    \alpha_n\right)^{2 / 3}\right)}

    """
    # Polarisabilities of the species, in m^3.
    alpha_i = species_ion.polarisability * 1e30
    alpha_n = species_neutral.polarisability * 1e30
    # Charge number of the ion species.
    Z_ion = species_ion.charge_number

    # rho, as defined in eq. 11 of [Laricchiuta2007]_.
    rho = alpha_i / (
        Z_ion**2 * np.sqrt(alpha_n) * (1 + (2 * alpha_i / alpha_n) ** (2 / 3))
    )
    # Equilibrium distance r_e, as defined in eq. 9 of [Laricchiuta2007]_.
    r_e = (
        1.767
        * (alpha_i ** (1 / 3) + alpha_n ** (1 / 3))
        / (alpha_i * alpha_n * (1 + 1 / rho)) ** 0.095
    )
    # Binding energy epsilon_0, as defined in eq. 10 of [Laricchiuta2007]_.
    epsilon_0 = 5.2 * Z_ion**2 * alpha_n * (1 + rho) / r_e**4
    # Return the equilibrium distance and the binding energy.
    return r_e, epsilon_0


def beta(
    species_i: "Species",
    species_j: "Species",
) -> float:
    r"""Calculate the beta parameter for a pair of species.

    Parameters
    ----------
    species_i : Species
        First species.
    species_j : Species
        Second species.

    Returns
    -------
    float
        Beta parameter.

    Notes
    -----
    :math:`\beta` is a parameter to estimate the hardness of interacting
    electronic distribution densities, and it is estimated in eq. 5 of
    [Laricchiuta2007]_:

    .. math::

        \beta = 6 + \frac{5}{s_1 + s_2}

    where :math:`s_i` is the softness.

    The softness s defined as the cubic root of the polarizability.
    For open-shell atoms and ions a multiplicative factor, which is the ground
    state spin multiplicity, should be also considered:

    .. math::

        s = \frac{\alpha^{1 / 3}}{m}
    """
    # Polarisabilities of the species, in m^3.
    alpha_i = species_i.polarisability * 1e30
    alpha_j = species_j.polarisability * 1e30

    # Compute the softness of the species.
    s_i = alpha_i ** (1 / 3) * species_i.multiplicity
    s_j = alpha_j ** (1 / 3) * species_j.multiplicity
    # Return the beta parameter.
    return 6 + 5 / (s_i + s_j)


def x0_neut_neut(beta_value: float) -> float:
    r"""Calculate the x0 parameter for a neutral-neutral pair.

    Parameters
    ----------
    beta_value : float
        Beta parameter.

    Returns
    -------
    float
        x0 parameter.

    Notes
    -----
    :math:`x_0` is defined in eq. 13 of [Laricchiuta2007]_ as a solution to a
    transcendal equation. It can be approximated by eq. 17,
    with the following formula:

    .. math::

        x_0 = \xi_1 \beta^{\xi_2}

    where :math:`\xi_1 = 0.8002` and :math:`\xi_2 = 0.049256`,
    as given in Table 3.
    """
    return 0.8002 * beta_value**0.049256


def x0_ion_neut(beta_value: float) -> float:
    r"""Calculate the x0 parameter for a ion-neutral pair.

    Parameters
    ----------
    beta_value : float
        Beta parameter.

    Returns
    -------
    float
        x0 parameter.

    Notes
    -----
    :math:`x_0` is defined in eq. 13 of [Laricchiuta2007]_ as a solution to a
    transcendal equation. It can be approximated by eq. 17,
    with the following formula:

    .. math::

        x_0 = \xi_1 \beta^{\xi_2}

    where :math:`\xi_1 = 0.7564` and :math:`\xi_2 = 0.064605`,
    as given in Table 3.
    """
    return 0.7564 * beta_value**0.064605


def cl_charged(
    species_i: "Species",
    species_j: "Species",
    n_i: float,
    n_j: float,
    T: float,
):
    r"""Calculate the Coulomb logarithm for a pair of charged species.

    Parameters
    ----------
    species_i : Species
        First species.
    species_j : Species
        Second species.
    n_i : float
        Number density of the first species, in m^-3.
    n_j : float
        Number density of the second species, in m^-3.
    T : float
        Temperature, in K.

    Returns
    -------
    float
        Coulomb logarithm.

    Notes
    -----
    The Coulomb logarithm is defined at page 34 of [NRL2019]_.
    The units of this book is cgs, except for temperature which is in eV.

    For thermal electron-electron collisions:

    .. math::

        \lambda_{e e} = 23.5 - \ln \left(n_e^{1 / 2} T^{-5 / 4}\right)
            - \left[10^{-5}+\left(\ln T - 2 \right)^2 / 16\right]^{1 / 2}

    For electron-ion collisions, assuming that :math:`T \lt 10 eV`:

    .. math::

        \lambda_{e i} = 23 - \ln \left(n_e^{1 / 2} Z T^{-3 / 2}\right)

    For (mixed) ion-ion collisions:

    .. math::

        \lambda_{i i'} = 23 - \ln \left( \frac{Z_i Z_i'}{T}
            \left(\frac{n_i Z_i^2}{T} + \frac{n_i' Z_i'^2}{T} \right)^{1 / 2}
            \right)
    """
    T_eV = T * u.K_to_eV  # Convert temperature to eV.
    if species_i.name == "e" and species_j.name == "e":
        # Electron-electron collisions.
        ne_cgs = n_i * 1e-6  # m^-3 to cm^-3
        return (
            23.5
            - np.log(ne_cgs ** (1 / 2) * T_eV ** (-5 / 4))
            - (1e-5 + (np.log(T_eV) - 2) ** 2 / 16) ** (1 / 2)
        )
    elif species_i.name == "e":
        # Electron-ion collisions.
        ne_cgs = n_i * 1e-6  # m^-3 to cm^-3
        z_ion = species_j.charge_number
        return 23 - np.log(ne_cgs ** (1 / 2) * abs(z_ion) * T_eV ** (-3 / 2))
    elif species_j.name == "e":
        # Ion-electron collisions, same as electron-ion collisions.
        ne_cgs = n_j * 1e-6  # m^-3 to cm^-3
        z_ion = species_i.charge_number
        return 23 - np.log(ne_cgs ** (1 / 2) * abs(z_ion) * T_eV ** (-3 / 2))
    else:
        # Ion-ion collisions.
        ni_cgs, nj_cgs = n_i * 1e-6, n_j * 1e-6  # m^-3 to cm^-3
        z_ion_i = species_i.charge_number
        z_ion_j = species_j.charge_number
        return 23 - np.log(
            abs(z_ion_i * z_ion_j)
            / T_eV
            * (
                ni_cgs * abs(z_ion_i) ** 2 / T_eV
                + nj_cgs * abs(z_ion_j) ** 2 / T_eV
            )
            ** (1 / 2)
        )


def psiconst(s: int) -> float:
    r"""Calculate the constant psi(s).

    It is used in the fit function of the total resonant transfert
    cross section.

    Parameters
    ----------
    s : int
        Number of terms to sum.

    Returns
    -------
    float
        Constant psi(s).

    Notes
    -----
    :math:`\psi(s)` is defined as:

    .. math::

        \psi(s) = \sum_{n=1}^{s} \frac{1}{n}
    """
    if s == 1:
        return 0
    else:
        return np.sum(1 / np.arange(1, s))


def A(ionisation_energy: float) -> float:
    r"""Calculate the constant A.

    Constant A for the fit function of the total resonant transfert
    cross section.

    Parameters
    ----------
    ionisation_energy : float
        First ionisation energy of the species, in J.

    Returns
    -------
    float
        Constant A.

    Notes
    -----
    :math:`A` and :math:`B` are given by a simple empirical fit as a function
    of the ionisation energy to analytical expressions from [Rapp1962]_
    and [Smirnov1970]_.

    The fit function is given by eq. 11 of [Devoto1967]_:

    .. math::

        Q_{ T }^{T O T}=(1 / 2)[A-B \ln (g)]^2

    From equation 14 of [Rapp1962]_, we have:

    .. math::

        \begin{aligned}
            \sigma^{\frac{1}{2}}
                =\left(\frac{1}{2} \pi\right)^{\frac{1}{2}} b_1
                =-\left(\frac{1}{2} \pi\right)^{\frac{1}{2}} & \left(a_0 /
                \gamma\right) \ln v
                 +\left(\frac{1}{2} \pi\right)^{\frac{1}{2}}\left(a_0 / 2
                 \gamma\right) \\
                 & \times \ln \left[\frac{72 \bar{b}_1^3}{\pi \gamma a_0}
                 \left(\frac{I^2}{\hbar^2}\right)
                    \left(1+\frac{a_0}{\gamma \bar{b}_1}\right)^2\right]
        \end{aligned}

    where:

    - :math:`\gamma = \sqrt{\frac{I[eV]}{13.6}}`
      (cf. equation 10 of [Rapp1962]_),
    - :math:`a_0` is the Bohr radius,
    - :math:`I` is the ionisation energy in eV,
    - :math:`\hbar` is the reduced Planck constant, and
    - :math:`\bar{b}_1` can be found using equation 13 of [Rapp1962]_.

    Therefore, :math:`A` is given by:

    .. math::

        A = \sqrt{\pi} \frac{a_0}{2 \gamma}
            \ln \left[\frac{72 \bar{b}_1^3}{\pi \gamma a_0}\left(\frac{I^2}
                {\hbar^2}\right)
            \left(1+\frac{a_0}{\gamma \bar{b}_1}\right)^2\right]

    TODO: Check the formula for A.
    """
    ie_eV = ionisation_energy * u.J_to_eV  # Convert ionisation energy to eV.
    return np.sqrt(np.pi) * 9.81867945e-09 / ie_eV**0.729218856


def B(ionisation_energy: float) -> float:
    r"""Calculate the constant B.

    Constant B for the fit function of the total resonant transfert
    cross section.

    Parameters
    ----------
    ionisation_energy : float
        First ionisation energy of the species, in J.

    Returns
    -------
    float
        Constant B.

    Notes
    -----
    :math:`A` and :math:`B` are given by a simple empirical fit as a function
    of the ionisation energy to analytical expressions from [Rapp1962]_ and
    [Smirnov1970]_.

    The fit function is given by eq. 11 of [Devoto1967]_:

    .. math::

        Q_{ T }^{T O T}=(1 / 2)[A-B \ln (g)]^2

    From equation 14 of [Rapp1962]_, we have:

    .. math::

        \begin{aligned}
            \sigma^{\frac{1}{2}}
                =\left(\frac{1}{2} \pi\right)^{\frac{1}{2}} b_1
                =-\left(\frac{1}{2} \pi\right)^{\frac{1}{2}} & \left(a_0 /
                \gamma\right) \ln v
                 +\left(\frac{1}{2} \pi\right)^{\frac{1}{2}}\left(a_0 / 2
                 \gamma\right) \\
                 & \times \ln \left[\frac{72 \bar{b}_1^3}{\pi \gamma a_0}
                 \left(\frac{I^2}{\hbar^2}\right)
                    \left(1+\frac{a_0}{\gamma \bar{b}_1}\right)^2\right]
        \end{aligned}

    where:

    - :math:`\gamma = \sqrt{\frac{I[eV]}{13.6}}` (cf. equation 10 of
      [Rapp1962]_),
    - :math:`a_0` is the Bohr radius,
    - :math:`I` is the ionisation energy in eV,
    - :math:`\hbar` is the reduced Planck constant, and
    - :math:`\bar{b}_1` can be found using equation 13 of [Rapp1962]_.

    Therefore, :math:`B` is given by:

    .. math::

        B = \pi^{\frac{1}{2}} \frac{a_0}{\gamma}


    TODO: Check the following:

    .. math::

        B = \sqrt{\pi} \frac{a_0 \sqrt{13.6} }{\sqrt{I[eV]}}
          = \sqrt{\pi} \times \frac{1,95.10^{-10}}{ \sqrt{I[eV]}}

    However, the function returns
    :math:`\sqrt{\pi} \times \frac{4.78.10^{-10}}{ I[eV]^{0.657}}`.
    """
    ie_eV = ionisation_energy * u.J_to_eV  # Convert ionisation energy to eV.
    return np.sqrt(np.pi) * 4.78257679e-10 / ie_eV**0.657012657


def sum1(s: int) -> float:
    r"""Sum of the first s+1 terms of the harmonic series, minus gamma.

    Gamma is the Euler-Mascheroni constant.

    Parameters
    ----------
    s : int
        Number of terms to sum.

    Returns
    -------
    float
        Sum of the first s+1 terms of the harmonic series, minus gamma.

    Notes
    -----
    :math:`\zeta_1` is defined as:

    .. math::

        \zeta_1(s) = \sum_{n=1}^{s+1} \frac{1}{n} - \gamma
    """
    return np.sum(1 / np.arange(1, s + 2)) - egamma


def sum2(s: int) -> float:
    r"""Sum of the first s+1 terms squared of the harmonic series.

    Parameters
    ----------
    s : int
        Number of terms to sum.

    Returns
    -------
    float
        Sum of the first s+1 terms squared of the harmonic series.

    Notes
    -----
    :math:`\zeta_2` is defined as:

    .. math::

        \zeta_1(s) = \sum_{n=1}^{s+1} \frac{1}{n^2}
    """
    return np.sum(1 / np.arange(1, s + 2) ** 2)


@njit
def delta(i: int, j: int) -> int:
    """Kronecker delta.

    Parameters
    ----------
    i : int
        First integer.
    j : int
        Second integer.

    Returns
    -------
    int
        Returns 1 if i == j, 0 otherwise.
    """
    if i == j:
        return 1
    else:
        return 0


### Collision cross section calculations ######################################


def Qe(species_i: "Species", l: int, s: int, T: float) -> float:
    r"""Electron-neutral collision integrals.

    Parameters
    ----------
    species_i : Species
        Neutral species.
    l : int
        TODO: Angular momentum quantum number? Or integer moment?
    s : int
        TODO: Principal quantum number? Or integer moment?
    T : float
        Temperature, in :math:`\text{K}`.

    Returns
    -------
    float
        Electron-neutral collision integral.

    Notes
    -----
    Calculation of the electron-neutral collision integral :math:`\theta_e`
    from first principles is an extremely complex process and requires
    detailed knowledge of quantum mechanical properties of the target species.
    The complexity also increases rapidly as the atomic mass of the target
    increases and multiple excited states become relevant.
    In light of this, minplascalc opts for a simple empirical formulation which
    can be fitted to experimental or theoretical data to obtain an estimate of
    the collision integral for the neutral species of interest. The momentum
    transfer cross section is written as a constant plus a sum of terms in the
    wave number :math:`k = m_r g / \hbar`:

    .. math::

        \Omega_{ej}^{(l)} \approx
            D_1
            + \sum_i D_{2,i} k^{D_{3,i}}
              \exp \left( -D_{4,i} k^2 \right)

    A single term is the minimal form; more terms follow resonances and
    minima such as the Ramsauer-Townsend minimum of argon. In cases where
    insufficient data is available, a very crude hard sphere cross section
    approximation can be implemented by specifying only :math:`D_1`. In all
    other cases, the parameters are fitted to momentum transfer cross section
    curves obtained from literature. Performing the second collision integral
    integration step is possible term by term, and yields:

    .. math::

        \theta_e = D_1 + \sum_i \frac{\Gamma(s+2+D_{3,i}/2) D_{2,i}
            \tau^{D_{3,i}}}
            {\Gamma(s+2) \left( D_{4,i} \tau^2 + 1\right) ^ {s+2+D_{3,i}/2}}

    where :math:`\tau = \frac{\sqrt{2 m_r k_B T}}{\hbar}`.

    The species data hold ``electron_cross_section`` as either a float
    (:math:`D_1` only) or a list of :math:`1 + 3n` numbers,
    :math:`[D_1, D_{2,1}, D_{3,1}, D_{4,1}, D_{2,2}, \ldots]`, in SI units.

    ``electron_cross_section`` may instead be a table,
    ``{"energy": [...], "cross_section": [...]}``, with ascending electron
    energies in :math:`\text{J}` and positive cross sections in
    :math:`\text{m}^2`. The Maxwell average

    .. math::

        \theta_e(T) = \int_0^\infty
            \frac{x^{s+1} e^{-x}}{\Gamma(s+2)}\, Q(x k_B T)\, \mathrm{d}x

    is then integrated numerically (trapezoid rule in :math:`\ln x`), with
    :math:`Q` interpolated linearly in log-log. Below the first table point
    :math:`Q` is held constant, and above the last point it continues as a
    power law that falls with energy, using the slope of the last interval.
    The table should therefore cover the energies that carry weight at the
    temperatures of interest, roughly :math:`0.01\,k_B T` to
    :math:`30\,k_B T`. For speed, the collision model precomputes
    :math:`\theta_e` for each table on a temperature grid from 100 K to
    :math:`3\times10^5` K and interpolates it with a cubic spline in
    :math:`\ln T`; outside that range the integral is evaluated directly.

    References
    ----------
    TODO: Add references.

    See Also
    --------
    - LXCat Database: http://www.lxcat.net/
    """
    table = _electron_table(species_i.electron_cross_section)
    if table is not None:
        return _table_average_direct(table, s, T)
    D1, terms = _electron_terms(species_i.electron_cross_section)
    tau = np.sqrt(2 * u.m_e * u.k_b * T) / u.hbar
    return _electron_average(D1, terms, tau, s)


def _electron_terms(
    cross_section: "float | tuple[float, ...] | list[float] | dict | None",
) -> tuple[float, np.ndarray]:
    """Split ``electron_cross_section`` into its constant and its terms.

    Returns the constant :math:`D_1` and an array of shape ``(n, 3)`` holding
    :math:`(D_2, D_3, D_4)` of each of the ``n`` terms (none for a float).

    Raises
    ------
    ValueError
        If the data are not a float or a list of 1 + 3n numbers.
    """
    if isinstance(cross_section, (int, float)) and not isinstance(
        cross_section, bool
    ):
        return float(cross_section), np.zeros((0, 3))
    if isinstance(cross_section, (tuple, list)):
        values = np.asarray(cross_section, dtype=float)
        if values.size >= 4 and (values.size - 1) % 3 == 0:
            return float(values[0]), values[1:].reshape(-1, 3)
    raise ValueError("Invalid electron cross section data.")


def _electron_average(
    D1: float, terms: np.ndarray, tau: float, s: int
) -> float:
    """Maxwell average of the electron-neutral cross section, order s."""
    total = D1
    for D2, D3, D4 in terms:
        barg = D3 / 2 + s + 2
        total += (
            D2
            * tau**D3
            * gamma(barg)
            / (gamma(s + 2) * (D4 * tau**2 + 1) ** barg)
        )
    return total


# --- Tabulated electron-neutral cross sections ---------------------------
#
# ``electron_cross_section`` may also be a mapping
# ``{"energy": [...], "cross_section": [...]}`` (SI: J and m^2, energy
# ascending). The Maxwell average of order s,
#
#     theta_s(T) = int w_s(x) Q(x kT) d ln x,
#     w_s = x^(s+2) exp(-x) / Gamma(s+2),
#
# is then integrated numerically. Q is interpolated linearly in log-log,
# held constant below the first point and continued as a power law with the
# slope of the last interval above the last point (never rising).

#: Integration grid in ln x = ln(E / kT) for the quadrature.
_X_LN = np.linspace(np.log(1e-3), np.log(160.0), 480)
_LN_GAMMA_S2 = np.array([float(gammaln(s + 2)) for s in range(8)])
_TABLE_T_GRID = np.geomspace(100.0, 3e5, 150)
_SPLINE_CACHE: dict = {}
_TABLE_MODE = "spline"  # or "quadrature"


def _electron_table(
    cross_section: object,
) -> "tuple[np.ndarray, np.ndarray] | None":
    """Return (ln E, ln Q) arrays for a tabulated cross section, else None."""
    if not isinstance(cross_section, dict):
        return None
    try:
        energy = np.asarray(cross_section["energy"], dtype=float)
        q = np.asarray(cross_section["cross_section"], dtype=float)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid electron cross section data.") from error
    if (
        energy.ndim != 1
        or energy.shape != q.shape
        or energy.size < 2
        or not np.all(np.diff(energy) > 0)
        or energy[0] <= 0
        or not np.all(q > 0)
    ):
        raise ValueError("Invalid electron cross section data.")
    return np.log(energy), np.log(q)


@njit
def _log_q(log_e: np.ndarray, log_q: np.ndarray, n: int, y: float) -> float:
    """Ln Q at ln E = y: log-log interpolation, constant below, power above."""
    if y <= log_e[0]:
        return log_q[0]
    if y >= log_e[n - 1]:
        slope = (log_q[n - 1] - log_q[n - 2]) / (log_e[n - 1] - log_e[n - 2])
        return log_q[n - 1] + min(slope, 0.0) * (y - log_e[n - 1])
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if log_e[mid] <= y:
            lo = mid
        else:
            hi = mid
    f = (y - log_e[lo]) / (log_e[hi] - log_e[lo])
    return log_q[lo] + f * (log_q[hi] - log_q[lo])


@njit
def _quadrature_average(
    log_e: np.ndarray,
    log_q: np.ndarray,
    n: int,
    kt: float,
    s: int,
    x_ln: np.ndarray,
    ln_gamma_s2: float,
) -> float:
    """Maxwell average of order s of a table, trapezoid rule in ln x."""
    total = 0.0
    last = x_ln.size - 1
    ln_kt = np.log(kt)
    for m in range(x_ln.size):
        x = x_ln[m]
        w = np.exp((s + 2) * x - np.exp(x) - ln_gamma_s2)
        f = w * np.exp(_log_q(log_e, log_q, n, x + ln_kt))
        if m == 0 or m == last:
            f *= 0.5
        total += f
    return total * (x_ln[1] - x_ln[0])


def _table_average_direct(table, s: int, T: float) -> float:
    log_e, log_q = table
    return _quadrature_average(
        log_e,
        log_q,
        log_e.size,
        u.k_b * T,
        s,
        _X_LN,
        float(gammaln(s + 2)),
    )


def _spline_coefficients(log_e: np.ndarray, log_q: np.ndarray) -> np.ndarray:
    """Cubic spline in ln T of ln(theta_s) for every s; cached per table."""
    key = (log_e.tobytes(), log_q.tobytes())
    if key not in _SPLINE_CACHE:
        coefs = np.zeros((8, 4, _TABLE_T_GRID.size - 1))
        for s in _S_VALUES:
            theta = np.array(
                [
                    _table_average_direct((log_e, log_q), s, T)
                    for T in _TABLE_T_GRID
                ]
            )
            coefs[s] = CubicSpline(np.log(_TABLE_T_GRID), np.log(theta)).c
        _SPLINE_CACHE[key] = coefs
    return _SPLINE_CACHE[key]


@njit
def _spline_value(coefs: np.ndarray, grid: np.ndarray, y: float) -> float:
    """Evaluate a piecewise cubic (scipy CubicSpline layout) at y."""
    lo, hi = 0, grid.size - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if grid[mid] <= y:
            lo = mid
        else:
            hi = mid
    d = y - grid[lo]
    return ((coefs[0, lo] * d + coefs[1, lo]) * d + coefs[2, lo]) * d + coefs[
        3, lo
    ]


#: Largest energy-moment order with its own fit coefficients, per l.
#: Above this, eq. 18 of [Laricchiuta2007]_ generates the value from a
#: temperature derivative of the tabulated one.
_BASE_S = (0, 5, 4, 3, 4)


@njit
def _omega_star(x: float, a: np.ndarray, k: int, s0: int) -> float:
    r"""Reduced collision integral at moment order ``s0 + k``.

    Eq. 18 of [Laricchiuta2007]_ relates successive moment orders by a
    temperature derivative,

    .. math::

        \Omega^{(l,s+1)\star} = \Omega^{(l,s)\star}
            + rac{T}{s+2}\,\partial_T \Omega^{(l,s)\star}

    which is an exact identity.  Since eq. 15 is a closed-form function of
    :math:`x = \ln T^{\star}` and :math:`T \partial_T = \partial_x`, the
    derivative is taken analytically rather than by finite difference.

    Writing each logistic factor of eq. 15 as
    :math:`e^{u}/(e^{u}+e^{-u}) = \sigma(2u)` puts the fit in the form
    :math:`g = c \sigma_1 + a_4 \sigma_2` with :math:`c = a_0 + a_1 x`.
    Sigmoids are closed under differentiation, so with
    :math:`d_i = \sigma_i(1-\sigma_i)`:

    .. math::

        g'  &= a_1 \sigma_1 + c k_1 d_1 + a_4 k_2 d_2 \
        g'' &= 2 a_1 k_1 d_1 + c k_1^2 d_1 (1 - 2\sigma_1)
               + a_4 k_2^2 d_2 (1 - 2\sigma_2)

    and factoring out :math:`e^{g}` turns the recursion into
    :math:`P_{k+1} = P_k + (g' P_k + P_k')/(s_0+k+2)`, with
    :math:`\Omega^{\star}_{(k)} = e^{g} P_k`.

    Parameters
    ----------
    x : float
        :math:`\ln T^{\star}`.
    a : np.ndarray
        The seven fit coefficients of eq. 16.
    k : int
        Recursion steps above the tabulated order (0, 1 or 2 in practice).
    s0 : int
        Largest tabulated moment order for this l.

    Returns
    -------
    float
        :math:`\Omega^{\star}`.
    """
    a0, a1, a2, a3, a4, a5, a6 = a
    k1, k2 = 2 / a3, 2 / a6
    c = a0 + a1 * x

    s1 = 1 / (1 + np.exp(-k1 * (x - a2)))
    s2 = 1 / (1 + np.exp(-k2 * (x - a5)))

    g = c * s1 + a4 * s2
    if k == 0:
        return np.exp(g)

    # d_i is written algebraically rather than as the equivalent
    # sech^2(u_i)/4.  The hyperbolic form is a more accurate intermediate,
    # but the error it avoids is proportional to d_i itself and so never
    # reaches the result: both agree with a 50-digit reference to 3.1e-16
    # over the range used, and sech^2 costs 36% more.
    d1, d2 = s1 * (1 - s1), s2 * (1 - s2)
    g1 = a1 * s1 + c * k1 * d1 + a4 * k2 * d2
    P = 1 + g1 / (s0 + 2)
    if k == 1:
        return np.exp(g) * P

    g2 = (
        2 * a1 * k1 * d1
        + c * k1**2 * d1 * (1 - 2 * s1)
        + a4 * k2**2 * d2 * (1 - 2 * s2)
    )
    P = P + (g1 * P + g2 / (s0 + 2)) / (s0 + 3)
    return np.exp(g) * P


@njit
def _omega_fit(
    table: np.ndarray,
    sigma: float,
    epsilon_0: float,
    beta_array: np.ndarray,
    l: int,
    s: int,
    T: float,
) -> float:
    r"""Collision integral from the eq. 15/16 fit, given pair parameters.

    The equilibrium distance, binding energy and beta parameter depend only
    on the species pair, never on (l, s), so they are derived once by the
    caller and passed in here.  This is the shared core of :func:`Qnn` and
    :func:`Qin`; ``table`` selects which coefficient set applies.

    Parameters
    ----------
    table : np.ndarray
        Fit coefficients, ``c_nn`` or ``c_in``.
    sigma : float
        :math:`\sigma = r_e x_0`, in :math:`\text{Angstrom}`.
    epsilon_0 : float
        Binding energy, in :math:`\text{eV}`.
    beta_array : np.ndarray
        ``[1, beta, beta**2]``, for evaluating eq. 16.
    l, s : int
        Angular and energy moment orders.
    T : float
        Temperature, in :math:`\text{K}`.

    Returns
    -------
    float
        Collision integral.
    """
    s0 = _BASE_S[l]
    # Coefficients come from the largest tabulated order for this l; higher
    # orders are generated analytically from it.
    a = table[l - 1, min(s, s0) - 1] @ beta_array
    # Compute T* (eq. 12) and x (paragraph above eq. 16).
    x = np.log(T * u.K_to_eV / epsilon_0)
    omega_reduced = _omega_star(x, a, max(0, s - s0), s0)
    # Dimensional collision integral (paragraph above eq. 17).
    return omega_reduced * np.pi * sigma**2 * 1e-20


def _nn_pair_parameters(
    species_i: "Species", species_j: "Species"
) -> tuple[float, float, np.ndarray]:
    """Neutral-neutral parameters that do not depend on (l, s)."""
    r_e, epsilon_0 = pot_parameters_neut_neut(species_i, species_j)
    beta_value = beta(species_i, species_j)
    sigma = r_e * x0_neut_neut(beta_value)
    return sigma, epsilon_0, np.array([1.0, beta_value, beta_value**2])


def _in_pair_parameters(
    species_ion: "Species", species_neutral: "Species"
) -> tuple[float, float, np.ndarray]:
    """Ion-neutral parameters that do not depend on (l, s)."""
    r_e, epsilon_0 = pot_parameters_ion_neut(species_ion, species_neutral)
    beta_value = beta(species_ion, species_neutral)
    sigma = r_e * x0_ion_neut(beta_value)
    return sigma, epsilon_0, np.array([1.0, beta_value, beta_value**2])


def Qnn(
    species_i: "Species",
    species_j: "Species",
    l: int,
    s: int,
    T: float,
) -> float:
    r"""Neutral-neutral elastic collision integrals.

    Parameters
    ----------
    species_i : Species
        First neutral species.
    species_j : Species
        Second neutral species.
    l : int
        TODO: Angular momentum quantum number? Or integer moment?
    s : int
        TODO: Principal quantum number? Or integer moment?
    T : float
        Temperature, in :math:`\text{K}`.

    Returns
    -------
    float
        Neutral-neutral elastic collision integral.

    Notes
    -----
    The reduced collision integral :math:`\Omega^{(\ell, s) \star}` is
    computed, using eq. 15 of [Laricchiuta2007]_, as:

    .. math::

        \begin{aligned}
            \ln \Omega^{(\ell, s) \star} =
            & {\left[a_1(\beta)+a_2(\beta) x\right]
                \frac{e^{\left(x-a_3(\beta)\right) / a_4(\beta)}}
                {e^{\left(x-a_3(\beta)\right) / a_4(\beta)}+e^{
                    \left(a_3(\beta)-x\right) / a_4(\beta)}} } \\
            & +a_5(\beta)
                \frac{e^{\left(x-a_6(\beta)\right) / a_7(\beta)}}
                {e^{\left(x-a_6(\beta)\right) / a_7(\beta)}+e^{
                    \left(a_6(\beta)-x\right) / a_7(\beta)}}
        \end{aligned}

    where :math:`x=\ln T^{\star}`.

    The fitting parameters are :math:`c_j`.
    They are used in in eq. (16) of [Laricchiuta2007]_ to compute the
    polynomial functions :math:`a_i(\beta)`.

    .. math::

        a_i(\beta)=\sum_{j=0}^2 c_j \beta^j

    where :math:`\beta` is a parameter to estimate the hardness of interacting
    electronic distribution densities, and it is estimated in
    eq. 5 of [Laricchiuta2007]_.

    The reduced temperature is defined as
    :math:`T^{\star}=\frac{k_b T}{\epsilon}` in eq. 12 of [Laricchiuta2007]_,
    where :math:`\epsilon` is the binding energy, defined in eq. 7 of
    [Laricchiuta2007]_.
    """
    sigma, epsilon_0, beta_array = _nn_pair_parameters(species_i, species_j)
    return _omega_fit(c_nn, sigma, epsilon_0, beta_array, l, s, T)


def Qin(
    species_i: "Species",
    species_j: "Species",
    l: int,
    s: int,
    T: float,
) -> float:
    r"""Ion-neutral elastic collision integrals.

    Parameters
    ----------
    species_i : Species
        First ion species.
    species_j : Species
        Second neutral species.
    l : int
        TODO: Angular momentum quantum number? Or integer moment?
    s : int
        TODO: Principal quantum number? Or integer moment?
    T : float
        Temperature, in :math:`\text{K}`.

    Returns
    -------
    float
        Ion-neutral elastic collision integral.

    Notes
    -----
    The reduced collision integral :math:`\Omega^{(\ell, s) \star}` is
    computed, using eq. 15 of [Laricchiuta2007]_, as:

    .. math::

        \begin{aligned}
            \ln \Omega^{(\ell, s) \star} =
            & {\left[a_1(\beta)+a_2(\beta) x\right]
                \frac{e^{\left(x-a_3(\beta)\right) / a_4(\beta)}}
                {e^{\left(x-a_3(\beta)\right) / a_4(\beta)}+e^{
                    \left(a_3(\beta)-x\right) / a_4(\beta)}} } \\
            & +a_5(\beta)
                \frac{e^{\left(x-a_6(\beta)\right) / a_7(\beta)}}
                {e^{\left(x-a_6(\beta)\right) / a_7(\beta)}+e^{
                    \left(a_6(\beta)-x\right) / a_7(\beta)}}
        \end{aligned}

    where :math:`x=\ln T^{\star}`.

    The fitting parameters are :math:`c_j`.
    They are used in in eq. (16) of [Laricchiuta2007]_ to compute the
    polynomial functions :math:`a_i(\beta)`.

    .. math::

        a_i(\beta)=\sum_{j=0}^2 c_j \beta^j

    where :math:`\beta` is a parameter to estimate the hardness of interacting
    electronic distribution densities, and it is estimated in eq. 5 of
    [Laricchiuta2007]_.

    The reduced temperature is defined as
    :math:`T^{\star}=\frac{k_b T}{\epsilon}` in eq. 12 of [Laricchiuta2007]_,
    where :math:`\epsilon` is the binding energy, defined in eq. 10 of
    [Laricchiuta2007]_.
    """
    sigma, epsilon_0, beta_array = _in_pair_parameters(species_i, species_j)
    return _omega_fit(c_in, sigma, epsilon_0, beta_array, l, s, T)


def Qtr(
    species_i: "Species",
    species_j: "Species",
    s: int,
    T: float,
) -> float:
    r"""Ion-neutral resonant charge transfer collision integral.

    Parameters
    ----------
    species_i : Species
        First species.
    species_j : Species
        Second species.
    s : int
        TODO: Principal quantum number? Or integer moment?
    T : float
        Temperature, in :math:`\text{K}`.

    Returns
    -------
    float
        Ion-neutral resonant charge transfer collision integral.

    Notes
    -----
    The resonant charge transfer collision integral is given by eq. 12 of
    [Devoto1967]_:

    .. math::

        \begin{aligned}
            \bar{Q}^{(1, s)}=A^2- & A B x+\left(\frac{B x}{2}\right)^2+\frac{
                B \zeta}{2}(B x-2 A) \\
            & +\frac{B^2}{4}\left(\frac{\pi^2}{6}-\sum_{n=1}^{s+1}
                \frac{1}{n^2}+\zeta^2\right) \\
            & +\frac{B}{2}[B(x+\zeta)-2 A] \ln \frac{T}{M} \\
            & +\left(\frac{B}{2} \ln \frac{T}{M}\right)^2
        \end{aligned}

    where:

    - :math:`A` and :math:`B` are given by a simple empirical fit as a
      function of the ionisation energy to analytical expressions
      from [Rapp1962]_ and [Smirnov1970]_.
    - :math:`x=\ln (4 R)`, with :math:`R` the gas constant,
    - :math:`\zeta=\sum_{n=1}^{s+1} \frac{1}{n} - \gamma`,
    - :math:`\gamma` is Euler's constant,
    - :math:`M` is the molar mass of the species,
      in :math:`\text{kg.mol}^{-1}`.

    See Also
    --------
    - https://www.wellesu.com/10.1007/978-1-4419-8172-1_4
    """
    if species_i.charge_number < species_j.charge_number:
        a, b = A(species_i.ionisation_energy), B(species_i.ionisation_energy)
        M = species_i.molar_mass
    else:
        a, b = A(species_j.ionisation_energy), B(species_j.ionisation_energy)
        M = species_j.molar_mass
    ln_term = np.log(4 * u.R * T / M)
    zeta_1, zeta_2 = sum1(s), sum2(s)
    cterm = np.pi**2 / 6 - zeta_2 + zeta_1**2

    # Same as eq. 12 of [Devoto1967], with rearranged terms.
    return (
        a**2
        - zeta_1 * a * b
        + (b / 2) ** 2 * cterm
        + (b / 2) ** 2 * ln_term**2
        + (zeta_1 * b**2 / 2 - a * b) * ln_term
    )


def Qc(
    species_i: "Species",
    n_i: float,
    species_j: "Species",
    n_j: float,
    l: int,
    s: int,
    T: float,
) -> float:
    r"""Coulomb collision integral.

    Parameters
    ----------
    species_i : Species
        First species.
    n_i : float
        Number density of the first species, in :math:`\text{m}^{-3}`.
    species_j : Species
        Second species.
    n_j : float
        Number density of the second species, in :math:`\text{m}^{-3}`.
    l : int
        TODO: Angular momentum quantum number? Or integer moment?
    s : int
        TODO: Principal quantum number? Or integer moment?
    T : float
        Temperature, in :math:`\text{K}`.

    Returns
    -------
    float
        Coulomb collision integral.

    Notes
    -----
    The Coulomb collision integrals are given by equation 5 of [Devoto1967]_:

    .. math::

        \begin{aligned}
        \bar{Q}^{(1,s)}=\frac{4\pi}{s(s+1)} b_0^2\left[\ln \Lambda-\frac{1}{2}
          -2\bar{\gamma}+\psi(s)\right]\\
        \bar{Q}^{(2,s)}=\frac{12\pi}{s(s+1)} b_0^2\left[\ln \Lambda-1
          -2 \bar{\gamma}+\psi(s)\right]\\
        \bar{Q}^{(3,s)}=\frac{12\pi}{s(s+1)} b_0^2\left[\ln \Lambda-\frac{7}{6}
          -2\bar{\gamma}+\psi(s)\right]\\
        \bar{Q}^{(4,s)}=\frac{16\pi}{s(s+1)} b_0^2\left[\ln \Lambda-\frac{4}{3}
          -2\bar{\gamma}+\psi(s)\right]
        \end{aligned}

    where:

    - :math:`b_0=\frac{Z_i Z_j e^2}{2k_B T}`,
    - :math:`\ln \Lambda` is the Coulomb logarithm,
    - :math:`\bar{\gamma=0.5772...}` is Euler's constant,
    - :math:`\psi(s) = \sum_{n=1}^{s+1} \frac{1}{n}`.
    """
    C1 = [4, 12, 12, 16]
    C2 = [1 / 2, 1, 7 / 6, 4 / 3]
    term1 = C1[l - 1] * np.pi / (s * (s + 1))
    term2 = (
        ke  # TODO: with is there a facotr ke=1/(4*pi*eps0)?
        # Error in documentation or code?
        * species_i.charge_number
        * species_j.charge_number
        * u.e**2
        / (2 * u.k_b * T)
    ) ** 2
    term3 = (
        cl_charged(species_i, species_j, n_i, n_j, T)
        + np.log(2)
        - C2[l - 1]
        - 2 * egamma
        + psiconst(s)
    )
    return term1 * term2 * term3


### Unified cross section calculations ########################################


def Qij(
    species_i: "Species",
    ni: float,
    species_j: "Species",
    nj: float,
    l: int,
    s: int,
    T: float,
) -> float:
    r"""Calculate the collision integral for a pair of species.

    Parameters
    ----------
    species_i : Species
        First species.
    ni : float
        Number density of the first species, in :math:`\text{m}^{-3}`.
    species_j : Species
        Second species.
    nj : float
        Number density of the second species, in :math:`\text{m}^{-3}`.
    l : int
        TODO: Angular momentum quantum number? Or integer moment?
    s : int
        TODO: Principal quantum number? Or integer moment?
    T : float
        Temperature, in :math:`\text{K}`.

    Returns
    -------
    float
        Collision integral.

    Raises
    ------
    ValueError
        If the collision type is unknown.
    """
    if species_i.charge_number != 0 and species_j.charge_number != 0:
        # For charged species, like ion-ion collisions,
        # use the Coulomb collision integral.
        return Qc(species_i, ni, species_j, nj, l, s, T)
    elif species_j.name == "e":
        # For neutral-electron collisions,
        # use the electron-neutral collision integral.
        return Qe(species_i, l, s, T)
    elif species_i.name == "e":
        # For electron-neutral collisions,
        # use the electron-neutral collision integral.
        return Qe(species_j, l, s, T)
    elif species_i.charge_number == 0 and species_j.charge_number == 0:
        # For neutral-neutral collisions,
        # use the neutral-neutral collision integral.
        return Qnn(species_i, species_j, l, s, T)
    elif (
        species_i.stoichiometry == species_j.stoichiometry
        and abs(species_i.charge_number - species_j.charge_number) == 1
        and l % 2 == 1
    ):
        # For neutral-ion (with ion charge difference of 1),
        # use the resonant charge transfer collisions.
        return Qtr(species_i, species_j, s, T)
    elif species_i.charge_number == 0:
        # For neutral-ion collisions,
        # use the ion-neutral collision integral.
        return Qin(species_j, species_i, l, s, T)
    elif species_j.charge_number == 0:
        # For ion-neutral collisions,
        # use the ion-neutral collision integral.
        return Qin(species_i, species_j, l, s, T)
    else:
        raise ValueError("Unknown collision type")


#: The (l, s) pairs needed by :func:`q`.
LS_PAIRS = (
    (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7),
    (2, 2), (2, 3), (2, 4), (2, 5), (2, 6),
    (3, 3), (3, 4), (3, 5), (4, 4),
)  # fmt: skip

#: The (l, s) pairs needed by :func:`qhat` -- a subset of :data:`LS_PAIRS`,
#: so a set computed for ``q()`` can be reused by ``qhat()``.
QHAT_LS_PAIRS = (
    (1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (2, 4), (3, 3),
)  # fmt: skip

#: Distinct energy-moment orders appearing in :data:`LS_PAIRS`.
_S_VALUES = tuple(sorted({s for _, s in LS_PAIRS}))

#: Coefficients of eq. 5 of [Devoto1967]_, indexed by l - 1.
_QC_C1 = (4.0, 12.0, 12.0, 16.0)
_QC_C2 = (1 / 2, 1.0, 7 / 6, 4 / 3)

#: psi(s), zeta_1(s) and zeta_2(s) are pure functions of a small integer.
_PSICONST = {s: psiconst(s) for s in _S_VALUES}
_SUM1 = {s: sum1(s) for s in _S_VALUES}
_SUM2 = {s: sum2(s) for s in _S_VALUES}
_PSICONST_ARRAY = np.array([0.0] + [_PSICONST[s] for s in _S_VALUES])
_SUM1_ARRAY = np.array([0.0] + [_SUM1[s] for s in _S_VALUES])
_SUM2_ARRAY = np.array([0.0] + [_SUM2[s] for s in _S_VALUES])

_PAIR_CHARGED = 0
_PAIR_ELECTRON_NEUTRAL = 1
_PAIR_NEUTRAL_NEUTRAL = 2
_PAIR_ION_NEUTRAL = 3


def _qe_pair(species_neutral: "Species", T: float) -> dict[int, float]:
    """Electron-neutral integrals for every s, keyed by s.

    ``Qe`` does not depend on l, so only the distinct s values are
    evaluated.
    """
    table = _electron_table(species_neutral.electron_cross_section)
    if table is not None:
        return {s: _table_average_direct(table, s, T) for s in _S_VALUES}
    D1, terms = _electron_terms(species_neutral.electron_cross_section)
    tau = np.sqrt(2 * u.m_e * u.k_b * T) / u.hbar
    return {s: _electron_average(D1, terms, tau, s) for s in _S_VALUES}


def _qtr_pair(
    species_i: "Species", species_j: "Species", T: float
) -> dict[int, float]:
    """Resonant charge transfer integrals for every s, keyed by s.

    ``Qtr`` does not depend on l, and A, B and the molar mass depend only
    on the pair.
    """
    if species_i.charge_number < species_j.charge_number:
        lower = species_i
    else:
        lower = species_j
    a = A(lower.ionisation_energy)
    b = B(lower.ionisation_energy)
    ln_term = np.log(4 * u.R * T / lower.molar_mass)

    out = {}
    for s in _S_VALUES:
        zeta_1, zeta_2 = _SUM1[s], _SUM2[s]
        cterm = np.pi**2 / 6 - zeta_2 + zeta_1**2
        # Same as eq. 12 of [Devoto1967], with rearranged terms.
        out[s] = (
            a**2
            - zeta_1 * a * b
            + (b / 2) ** 2 * cterm
            + (b / 2) ** 2 * ln_term**2
            + (zeta_1 * b**2 / 2 - a * b) * ln_term
        )
    return out


def _pair_integrals(
    species_i: "Species",
    n_i: float,
    species_j: "Species",
    n_j: float,
    T: float,
    ls_pairs: tuple[tuple[int, int], ...],
) -> dict[tuple[int, int], float]:
    """Every (l, s) collision integral for a single species pair.

    The interaction-potential parameters -- equilibrium distance, binding
    energy, beta, the Coulomb logarithm, the resonant-transfer constants --
    depend on the species pair and on T, but never on (l, s).  Deriving them
    here, outside the moment loop, means they are computed once per pair
    instead of once per pair per (l, s).

    The dispatch mirrors :func:`Qij` exactly, including that an ion-neutral
    pair of the same stoichiometry uses resonant charge transfer for odd l
    and the ion-neutral fit for even l.

    Raises
    ------
    ValueError
        If the collision type is unknown.
    """
    z_i, z_j = species_i.charge_number, species_j.charge_number

    if z_i != 0 and z_j != 0:
        # Coulomb: b_0^2 and the Coulomb logarithm are (l, s)-independent.
        b0_sq = (ke * z_i * z_j * u.e**2 / (2 * u.k_b * T)) ** 2
        cl = cl_charged(species_i, species_j, n_i, n_j, T) + np.log(2)
        return {
            (l, s): _QC_C1[l - 1]
            * np.pi
            / (s * (s + 1))
            * b0_sq
            * (cl - _QC_C2[l - 1] - 2 * egamma + _PSICONST[s])
            for l, s in ls_pairs
        }

    if species_j.name == "e":
        by_s = _qe_pair(species_i, T)
        return {(l, s): by_s[s] for l, s in ls_pairs}
    if species_i.name == "e":
        by_s = _qe_pair(species_j, T)
        return {(l, s): by_s[s] for l, s in ls_pairs}

    if z_i == 0 and z_j == 0:
        sigma, epsilon_0, beta_array = _nn_pair_parameters(
            species_i, species_j
        )
        return {
            (l, s): _omega_fit(c_nn, sigma, epsilon_0, beta_array, l, s, T)
            for l, s in ls_pairs
        }

    if z_i == 0:
        ion, neutral = species_j, species_i
    elif z_j == 0:
        ion, neutral = species_i, species_j
    else:
        raise ValueError("Unknown collision type")

    resonant = (
        species_i.stoichiometry == species_j.stoichiometry
        and abs(z_i - z_j) == 1
    )
    qtr_by_s = _qtr_pair(species_i, species_j, T) if resonant else None

    sigma, epsilon_0, beta_array = _in_pair_parameters(ion, neutral)
    out = {}
    for l, s in ls_pairs:
        if qtr_by_s is not None and l % 2 == 1:
            out[(l, s)] = qtr_by_s[s]
        else:
            out[(l, s)] = _omega_fit(
                c_in, sigma, epsilon_0, beta_array, l, s, T
            )
    return out


class _CollisionModel:
    """Numeric, temperature-independent descriptors for every species pair."""

    def __init__(self, species: tuple["Species", ...]):
        n = len(species)
        self.kinds = np.empty((n, n), dtype=np.int8)
        self.charges = np.array([sp.charge_number for sp in species])
        self.electron_index = next(
            (i for i, sp in enumerate(species) if sp.name == "e"), -1
        )
        self.fit_parameters = np.zeros((n, n, 5))
        parsed = {}
        for i, sp in enumerate(species):
            cross_section = getattr(sp, "electron_cross_section", None)
            if (
                cross_section is not None
                and sp.charge_number == 0
                and _electron_table(cross_section) is None
            ):
                parsed[i] = _electron_terms(cross_section)
        n_terms = max(
            (terms.shape[0] for _, terms in parsed.values()), default=0
        )
        # Zero-padded: a term with D2 = 0 adds nothing to the average.
        self.electron_constants = np.zeros(n)
        self.electron_terms = np.zeros((n, n_terms, 3))
        self.electron_gamma_ratios = np.zeros((n, n_terms, 8))
        self._build_tables(species, n)
        self.resonant = np.zeros((n, n), dtype=np.bool_)
        self.resonant_parameters = np.zeros((n, n, 3))

        for i, (constant, terms) in parsed.items():
            self.electron_constants[i] = constant
            self.electron_terms[i, : terms.shape[0]] = terms
            for m, (_, D3, _) in enumerate(terms):
                for s in _S_VALUES:
                    self.electron_gamma_ratios[i, m, s] = gamma(
                        D3 / 2 + s + 2
                    ) / gamma(s + 2)

        for i, species_i in enumerate(species):
            for j, species_j in enumerate(species):
                self._describe_pair(i, species_i, j, species_j)

    def _build_tables(self, species: tuple["Species", ...], n: int) -> None:
        """Arrays for tabulated electron cross sections (see above)."""
        tables = {}
        for i, sp in enumerate(species):
            cross_section = getattr(sp, "electron_cross_section", None)
            table = _electron_table(cross_section)
            if table is not None and sp.charge_number == 0:
                tables[i] = table
        width = max((t[0].size for t in tables.values()), default=2)
        self.table_flags = np.zeros(n, dtype=np.bool_)
        self.table_sizes = np.zeros(n, dtype=np.int64)
        self.table_log_e = np.zeros((n, width))
        self.table_log_q = np.zeros((n, width))
        self.table_grid = np.log(_TABLE_T_GRID)
        self.table_coefs = np.zeros((n, 8, 4, self.table_grid.size - 1))
        self.table_use_spline = _TABLE_MODE == "spline"
        for i, (log_e, log_q) in tables.items():
            self.table_flags[i] = True
            self.table_sizes[i] = log_e.size
            self.table_log_e[i, : log_e.size] = log_e
            self.table_log_q[i, : log_e.size] = log_q
            if self.table_use_spline:
                self.table_coefs[i] = _spline_coefficients(log_e, log_q)

    def _describe_pair(
        self,
        i: int,
        species_i: "Species",
        j: int,
        species_j: "Species",
    ) -> None:
        z_i, z_j = species_i.charge_number, species_j.charge_number
        if z_i != 0 and z_j != 0:
            self.kinds[i, j] = _PAIR_CHARGED
            return

        if species_i.name == "e" or species_j.name == "e":
            self.kinds[i, j] = _PAIR_ELECTRON_NEUTRAL
            neutral = species_j if species_i.name == "e" else species_i
            if _electron_table(neutral.electron_cross_section) is None:
                _electron_terms(neutral.electron_cross_section)
            return

        if z_i == 0 and z_j == 0:
            self.kinds[i, j] = _PAIR_NEUTRAL_NEUTRAL
            sigma, epsilon_0, beta_array = _nn_pair_parameters(
                species_i, species_j
            )
        else:
            self.kinds[i, j] = _PAIR_ION_NEUTRAL
            ion, neutral = (
                (species_j, species_i) if z_i == 0 else (species_i, species_j)
            )
            sigma, epsilon_0, beta_array = _in_pair_parameters(ion, neutral)
            if (
                species_i.stoichiometry == species_j.stoichiometry
                and abs(z_i - z_j) == 1
            ):
                self.resonant[i, j] = True
                lower = species_i if z_i < z_j else species_j
                self.resonant_parameters[i, j] = (
                    A(lower.ionisation_energy),
                    B(lower.ionisation_energy),
                    lower.molar_mass,
                )

        self.fit_parameters[i, j, :2] = sigma, epsilon_0
        self.fit_parameters[i, j, 2:] = beta_array

    def evaluate(
        self,
        number_densities: np.ndarray,
        T: float,
        ls_pairs: tuple[tuple[int, int], ...],
    ) -> dict[tuple[int, int], np.ndarray]:
        moments = np.asarray(ls_pairs, dtype=np.int64)
        values = _collision_integrals_kernel(
            number_densities,
            T,
            moments,
            self.kinds,
            self.charges,
            self.electron_index,
            self.fit_parameters,
            self.electron_constants,
            self.electron_terms,
            self.electron_gamma_ratios,
            self.table_flags,
            self.table_sizes,
            self.table_log_e,
            self.table_log_q,
            self.table_grid,
            self.table_coefs,
            self.table_use_spline,
            self.resonant,
            self.resonant_parameters,
        )
        return {tuple(moment): values[k] for k, moment in enumerate(moments)}


@njit
def _coulomb_logarithm_kernel(
    i: int,
    j: int,
    n_i: float,
    n_j: float,
    T: float,
    charges: np.ndarray,
    electron_index: int,
) -> float:
    """Numeric equivalent of :func:`cl_charged`."""
    T_eV = T * u.K_to_eV
    if i == electron_index and j == electron_index:
        ne_cgs = n_i * 1e-6
        return (
            23.5
            - np.log(ne_cgs ** (1 / 2) * T_eV ** (-5 / 4))
            - (1e-5 + (np.log(T_eV) - 2) ** 2 / 16) ** (1 / 2)
        )
    if i == electron_index:
        ne_cgs = n_i * 1e-6
        return 23 - np.log(
            ne_cgs ** (1 / 2) * abs(charges[j]) * T_eV ** (-3 / 2)
        )
    if j == electron_index:
        ne_cgs = n_j * 1e-6
        return 23 - np.log(
            ne_cgs ** (1 / 2) * abs(charges[i]) * T_eV ** (-3 / 2)
        )
    ni_cgs, nj_cgs = n_i * 1e-6, n_j * 1e-6
    z_i, z_j = charges[i], charges[j]
    return 23 - np.log(
        abs(z_i * z_j)
        / T_eV
        * (ni_cgs * abs(z_i) ** 2 / T_eV + nj_cgs * abs(z_j) ** 2 / T_eV)
        ** (1 / 2)
    )


@njit
def _collision_integrals_kernel(
    number_densities: np.ndarray,
    T: float,
    moments: np.ndarray,
    kinds: np.ndarray,
    charges: np.ndarray,
    electron_index: int,
    fit_parameters: np.ndarray,
    electron_constants: np.ndarray,
    electron_terms: np.ndarray,
    electron_gamma_ratios: np.ndarray,
    table_flags: np.ndarray,
    table_sizes: np.ndarray,
    table_log_e: np.ndarray,
    table_log_q: np.ndarray,
    table_grid: np.ndarray,
    table_coefs: np.ndarray,
    table_use_spline: bool,
    resonant: np.ndarray,
    resonant_parameters: np.ndarray,
) -> np.ndarray:
    """Evaluate all requested collision moments in one compiled pair loop."""
    n = number_densities.size
    values = np.empty((moments.shape[0], n, n))
    log_two = np.log(2.0)

    for i in range(n):
        for j in range(n):
            kind = kinds[i, j]

            if kind == _PAIR_CHARGED:
                b0_sq = (
                    ke * charges[i] * charges[j] * u.e**2 / (2 * u.k_b * T)
                ) ** 2
                cl = (
                    _coulomb_logarithm_kernel(
                        i,
                        j,
                        number_densities[i],
                        number_densities[j],
                        T,
                        charges,
                        electron_index,
                    )
                    + log_two
                )
                for k in range(moments.shape[0]):
                    l, s = moments[k]
                    values[k, i, j] = (
                        _QC_C1[l - 1]
                        * np.pi
                        / (s * (s + 1))
                        * b0_sq
                        * (
                            cl
                            - _QC_C2[l - 1]
                            - 2 * egamma
                            + _PSICONST_ARRAY[s]
                        )
                    )
                continue

            if kind == _PAIR_ELECTRON_NEUTRAL:
                neutral = j if i == electron_index else i
                tau = np.sqrt(2 * u.m_e * u.k_b * T) / u.hbar
                for k in range(moments.shape[0]):
                    s = moments[k, 1]
                    if table_flags[neutral]:
                        ln_t = np.log(T)
                        if (
                            table_use_spline
                            and ln_t >= table_grid[0]
                            and ln_t <= table_grid[-1]
                        ):
                            values[k, i, j] = np.exp(
                                _spline_value(
                                    table_coefs[neutral, s], table_grid, ln_t
                                )
                            )
                        else:
                            values[k, i, j] = _quadrature_average(
                                table_log_e[neutral],
                                table_log_q[neutral],
                                table_sizes[neutral],
                                u.k_b * T,
                                s,
                                _X_LN,
                                _LN_GAMMA_S2[s],
                            )
                        continue
                    total = electron_constants[neutral]
                    for m in range(electron_terms.shape[1]):
                        D2, D3, D4 = electron_terms[neutral, m]
                        total += (
                            D2
                            * tau**D3
                            * electron_gamma_ratios[neutral, m, s]
                            / (D4 * tau**2 + 1) ** (D3 / 2 + s + 2)
                        )
                    values[k, i, j] = total
                continue

            sigma = fit_parameters[i, j, 0]
            epsilon_0 = fit_parameters[i, j, 1]
            beta_array = fit_parameters[i, j, 2:]
            for k in range(moments.shape[0]):
                l, s = moments[k]
                if kind == _PAIR_NEUTRAL_NEUTRAL:
                    values[k, i, j] = _omega_fit(
                        c_nn, sigma, epsilon_0, beta_array, l, s, T
                    )
                elif resonant[i, j] and l % 2 == 1:
                    a, b, molar_mass = resonant_parameters[i, j]
                    ln_term = np.log(4 * u.R * T / molar_mass)
                    zeta_1 = _SUM1_ARRAY[s]
                    zeta_2 = _SUM2_ARRAY[s]
                    cterm = np.pi**2 / 6 - zeta_2 + zeta_1**2
                    values[k, i, j] = (
                        a**2
                        - zeta_1 * a * b
                        + (b / 2) ** 2 * cterm
                        + (b / 2) ** 2 * ln_term**2
                        + (zeta_1 * b**2 / 2 - a * b) * ln_term
                    )
                else:
                    values[k, i, j] = _omega_fit(
                        c_in, sigma, epsilon_0, beta_array, l, s, T
                    )
    return values


def collision_integrals(
    mixture: "LTE",
    ls_pairs: tuple[tuple[int, int], ...] = LS_PAIRS,
) -> dict[tuple[int, int], np.ndarray]:
    r"""Collision integral matrices for the requested (l, s) pairs.

    Evaluated together in one compiled pair loop. Temperature-independent
    numeric descriptors -- interaction-potential parameters and resonant
    charge-transfer coefficients -- are retained by the mixture. The
    temperature- and composition-dependent matrices are freshly evaluated.

    Callers that need the same matrices more than once should evaluate them
    here and pass them on: :func:`q` and :func:`qhat` both accept them as
    ``Q``, and :func:`q`'s result can in turn be passed to :func:`Dij` and
    :func:`DTi` as ``qq``.

    Parameters
    ----------
    mixture : LTE
        Mixture of species.
    ls_pairs : tuple[tuple[int, int], ...], optional
        Which (l, s) pairs to evaluate.  Defaults to :data:`LS_PAIRS`, the
        set :func:`q` needs; :func:`qhat` asks for the smaller
        :data:`QHAT_LS_PAIRS`.

    Returns
    -------
    dict[tuple[int, int], np.ndarray]
        Collision integral matrix for each requested (l, s) pair.
    """
    state = mixture._equilibrium_state()
    return mixture._collision_model().evaluate(
        state.number_densities, state.T, ls_pairs
    )


def Qij_mix(mixture: "LTE", l: int, s: int) -> np.ndarray:
    """Calculate the collision integral matrix for a mixture of species.

    For the full set used by the transport properties, prefer
    :func:`collision_integrals`, which derives each species pair's
    potential parameters once instead of once per (l, s).

    Parameters
    ----------
    mixture : LTE
        Mixture of species.
    l : int
        Order of the angular moment of the transport cross section.
    s : int
        Order of the energy moment of the Maxwellian average.

    Returns
    -------
    np.ndarray
        Collision integral matrix.
    """
    # Square matrix to store the collision integrals.
    Q_values = np.zeros((len(mixture.species), len(mixture.species)))
    # Get the number densities of the species in the mixture.
    number_densities = mixture._equilibrium_state().number_densities

    # For all pairs of species in the mixture, calculate the corresponding
    # collision integral.
    for i, (ndi, species_i) in enumerate(
        zip(number_densities, mixture.species)
    ):
        for j, (ndj, species_j) in enumerate(
            zip(number_densities, mixture.species)
        ):
            Q_values[i, j] = Qij(
                species_i, ndi, species_j, ndj, l, s, mixture.T
            )

    # Return the collision integral matrix.
    return Q_values


### q-matrix calculations #####################################################


def q(
    mixture: "LTE",
    Q: dict[tuple[int, int], np.ndarray] | None = None,
) -> np.ndarray:
    """Calculate the q-matrix for a mixture of species.

    Parameters
    ----------
    mixture : LTE
        Mixture of species.
    Q : dict[tuple[int, int], np.ndarray], optional
        Collision integrals from :func:`collision_integrals`.  Pass this to
        reuse a set already computed for the same mixture state; by default
        they are computed here.

    Returns
    -------
    np.ndarray
        q-matrix.

    Notes
    -----
    The various elements of the q-matrix are calculated from the appendix of
    [Devoto1966]_.
    """
    nb_species = len(mixture.species)
    state = mixture._equilibrium_state()
    number_densities = state.number_densities
    masses = state.masses

    if Q is None:
        Q = collision_integrals(mixture)
    Q11, Q12, Q13, Q14 = Q[1, 1], Q[1, 2], Q[1, 3], Q[1, 4]
    Q15, Q16, Q17 = Q[1, 5], Q[1, 6], Q[1, 7]
    Q22, Q23, Q24 = Q[2, 2], Q[2, 3], Q[2, 4]
    Q25, Q26 = Q[2, 5], Q[2, 6]
    Q33, Q34, Q35 = Q[3, 3], Q[3, 4], Q[3, 5]
    Q44 = Q[4, 4]

    q00 = _q00_jit(Q11, masses, nb_species, number_densities)

    q01 = _q01_jit(Q11, Q12, masses, nb_species, number_densities)

    q11 = _q11_jit(Q11, Q12, Q13, Q22, masses, nb_species, number_densities)

    q02 = _q02_jit(Q11, Q12, Q13, masses, nb_species, number_densities)

    q12 = _q12_jit(
        Q11, Q12, Q13, Q14, Q22, Q23, masses, nb_species, number_densities
    )

    q22 = _q22_jit(
        Q11,
        Q12,
        Q13,
        Q14,
        Q15,
        Q22,
        Q23,
        Q24,
        Q33,
        masses,
        nb_species,
        number_densities,
    )

    q03 = _q03_jit(Q11, Q12, Q13, Q14, masses, nb_species, number_densities)

    q13 = _q13_jit(
        Q11,
        Q12,
        Q13,
        Q14,
        Q15,
        Q22,
        Q23,
        Q24,
        masses,
        nb_species,
        number_densities,
    )

    q23 = _q23_jit(
        Q11,
        Q12,
        Q13,
        Q14,
        Q15,
        Q16,
        Q22,
        Q23,
        Q24,
        Q25,
        Q33,
        Q34,
        masses,
        nb_species,
        number_densities,
    )

    q33 = _q33_jit(
        Q11,
        Q12,
        Q13,
        Q14,
        Q15,
        Q16,
        Q17,
        Q22,
        Q23,
        Q24,
        Q25,
        Q26,
        Q33,
        Q34,
        Q35,
        Q44,
        masses,
        nb_species,
        number_densities,
    )

    mass_ratio = masses[np.newaxis, :] / masses[:, np.newaxis]

    # Equation A5 of [Devoto1966]_.
    q10 = mass_ratio * q01

    # Equation A8 of [Devoto1966]_.
    q20 = mass_ratio**2 * q02

    # Equation A10 of [Devoto1966]_.
    q21 = mass_ratio * q12

    # Equation A13 of [Devoto1966]_.
    q30 = mass_ratio**3 * q03

    # Equation A15 of [Devoto1966]_.
    q31 = mass_ratio**2 * q13

    # Equation A17 of [Devoto1966]_.
    q32 = mass_ratio * q23

    # Combine the q-matrix elements into a single matrix.
    qq = np.block(
        [
            [q00, q01, q02, q03],
            [q10, q11, q12, q13],
            [q20, q21, q22, q23],
            [q30, q31, q32, q33],
        ]
    )

    return qq


@njit
def _q00_jit(Q11, masses, nb_species, number_densities):
    # Equation A3 of [Devoto1966]_.
    q00 = np.zeros((nb_species, nb_species))
    for i in range(nb_species):
        for j in range(nb_species):
            sumval = 0
            for l in range(nb_species):
                term1 = (
                    number_densities[l]
                    * masses[i] ** (1 / 2)
                    / (masses[i] + masses[l]) ** (1 / 2)
                )
                term2 = number_densities[i] * (masses[l] / masses[j]) ** (
                    1 / 2
                ) * (delta(i, j) - delta(j, l)) - number_densities[j] * (
                    masses[l] * masses[j]
                ) ** (1 / 2) / masses[i] * (1 - delta(i, l))
                sumval += term1 * Q11[i, l] * term2
            q00[i, j] = 8 * sumval
    return q00


@njit
def _q01_jit(Q11, Q12, masses, nb_species, number_densities):
    # Equation A4 of [Devoto1966]_.
    q01 = np.zeros((nb_species, nb_species))
    for i in range(nb_species):
        for j in range(nb_species):
            sumval = 0
            for l in range(nb_species):
                term1 = (
                    number_densities[l]
                    * masses[l] ** (3 / 2)
                    / (masses[i] + masses[l]) ** (3 / 2)
                )
                term2 = (delta(i, j) - delta(j, l)) * (
                    5 / 2 * Q11[i, l] - 3 * Q12[i, l]
                )
                sumval += term1 * term2
            q01[i, j] = (
                8
                * number_densities[i]
                * (masses[i] / masses[j]) ** (3 / 2)
                * sumval
            )
    return q01


@njit
def _q02_jit(Q11, Q12, Q13, masses, nb_species, number_densities):
    # Equation A7 of [Devoto1966]_.
    q02 = np.zeros((nb_species, nb_species))
    for i in range(nb_species):
        for j in range(nb_species):
            sumval = 0
            for l in range(nb_species):
                term1 = (
                    number_densities[l]
                    * masses[l] ** (5 / 2)
                    / (masses[i] + masses[l]) ** (5 / 2)
                )
                term2 = (delta(i, j) - delta(j, l)) * (
                    35 / 8 * Q11[i, l] - 21 / 2 * Q12[i, l] + 6 * Q13[i, l]
                )
                sumval += term1 * term2
            q02[i, j] = (
                8
                * number_densities[i]
                * (masses[i] / masses[j]) ** (5 / 2)
                * sumval
            )
    return q02


@njit
def _q03_jit(Q11, Q12, Q13, Q14, masses, nb_species, number_densities):
    # Equation A12 of [Devoto1966]_.
    q03 = np.zeros((nb_species, nb_species))
    for i in range(nb_species):
        for j in range(nb_species):
            sumval = 0
            for l in range(nb_species):
                term1 = (
                    number_densities[l]
                    * masses[l] ** (7 / 2)
                    / (masses[i] + masses[l]) ** (7 / 2)
                )
                term2 = (delta(i, j) - delta(j, l)) * (
                    105 / 16 * Q11[i, l]
                    - 189 / 8 * Q12[i, l]
                    + 27 * Q13[i, l]
                    - 10 * Q14[i, l]
                )
                sumval += term1 * term2
            q03[i, j] = (
                8
                * number_densities[i]
                * (masses[i] / masses[j]) ** (7 / 2)
                * sumval
            )
    return q03


@njit
def _q11_jit(Q11, Q12, Q13, Q22, masses, nb_species, number_densities):
    # Equation A6 of [Devoto1966]_.
    q11 = np.zeros((nb_species, nb_species))
    for i in range(nb_species):
        for j in range(nb_species):
            sumval = 0
            for l in range(nb_species):
                term1 = (
                    number_densities[l]
                    * masses[l] ** (1 / 2)
                    / (masses[i] + masses[l]) ** (5 / 2)
                )
                term2 = (delta(i, j) - delta(j, l)) * (
                    5
                    / 4
                    * (6 * masses[j] ** 2 + 5 * masses[l] ** 2)
                    * Q11[i, l]
                    - 15 * masses[l] ** 2 * Q12[i, l]
                    + 12 * masses[l] ** 2 * Q13[i, l]
                ) + (delta(i, j) + delta(j, l)) * 4 * masses[j] * masses[
                    l
                ] * Q22[i, l]
                sumval += term1 * term2
            q11[i, j] = (
                8
                * number_densities[i]
                * (masses[i] / masses[j]) ** (3 / 2)
                * sumval
            )
    return q11


@njit
def _q12_jit(
    Q11, Q12, Q13, Q14, Q22, Q23, masses, nb_species, number_densities
):
    # Equation A9 of [Devoto1966]_.
    q12 = np.zeros((nb_species, nb_species))
    for i in range(nb_species):
        for j in range(nb_species):
            sumval = 0
            for l in range(nb_species):
                term1 = (
                    number_densities[l]
                    * masses[l] ** (3 / 2)
                    / (masses[i] + masses[l]) ** (7 / 2)
                )
                term2 = (delta(i, j) - delta(j, l)) * (
                    35
                    / 16
                    * (12 * masses[j] ** 2 + 5 * masses[l] ** 2)
                    * Q11[i, l]
                    - 63
                    / 2
                    * (masses[j] ** 2 + 5 / 4 * masses[l] ** 2)
                    * Q12[i, l]
                    + 57 * masses[l] ** 2 * Q13[i, l]
                    - 30 * masses[l] ** 2 * Q14[i, l]
                ) + (delta(i, j) + delta(j, l)) * (
                    14 * masses[j] * masses[l] * Q22[i, l]
                    - 16 * masses[j] * masses[l] * Q23[i, l]
                )
                sumval += term1 * term2
            q12[i, j] = (
                8
                * number_densities[i]
                * (masses[i] / masses[j]) ** (5 / 2)
                * sumval
            )
    return q12


@njit
def _q13_jit(
    Q11,
    Q12,
    Q13,
    Q14,
    Q15,
    Q22,
    Q23,
    Q24,
    masses,
    nb_species,
    number_densities,
):
    # Equation A14 of [Devoto1966]_.
    q13 = np.zeros((nb_species, nb_species))
    for i in range(nb_species):
        for j in range(nb_species):
            sumval = 0
            for l in range(nb_species):
                term1 = (
                    number_densities[l]
                    * masses[l] ** (5 / 2)
                    / (masses[i] + masses[l]) ** (9 / 2)
                )
                term2 = (delta(i, j) - delta(j, l)) * (
                    105
                    / 32
                    * (18 * masses[j] ** 2 + 5 * masses[l] ** 2)
                    * Q11[i, l]
                    - 63
                    / 4
                    * (9 * masses[j] ** 2 + 5 * masses[l] ** 2)
                    * Q12[i, l]
                    + 81 * (masses[j] ** 2 + 2 * masses[l] ** 2) * Q13[i, l]
                    - 160 * masses[l] ** 2 * Q14[i, l]
                    + 60 * masses[l] ** 2 * Q15[i, l]
                ) + (delta(i, j) + delta(j, l)) * masses[j] * masses[l] * (
                    63 / 2 * Q22[i, l] - 72 * Q23[i, l] + 40 * Q24[i, l]
                )
                sumval += term1 * term2
            q13[i, j] = (
                8
                * number_densities[i]
                * (masses[i] / masses[j]) ** (7 / 2)
                * sumval
            )
    return q13


@njit
def _q22_jit(
    Q11,
    Q12,
    Q13,
    Q14,
    Q15,
    Q22,
    Q23,
    Q24,
    Q33,
    masses,
    nb_species,
    number_densities,
):
    # Equation A11 of [Devoto1966]_.
    q22 = np.zeros((nb_species, nb_species))
    for i in range(nb_species):
        for j in range(nb_species):
            sumval = 0
            for l in range(nb_species):
                term1 = (
                    number_densities[l]
                    * masses[l] ** (1 / 2)
                    / (masses[i] + masses[l]) ** (9 / 2)
                )
                term2 = (delta(i, j) - delta(j, l)) * (
                    35
                    / 64
                    * (
                        40 * masses[j] ** 4
                        + 168 * (masses[j] * masses[l]) ** 2
                        + 35 * masses[l] ** 4
                    )
                    * Q11[i, l]
                    - 21
                    / 8
                    * masses[l] ** 2
                    * (84 * masses[j] ** 2 + 35 * masses[l] ** 2)
                    * Q12[i, l]
                    + 3
                    / 2
                    * masses[l] ** 2
                    * (108 * masses[j] ** 2 + 133 * masses[l] ** 2)
                    * Q13[i, l]
                    - 210 * masses[l] ** 4 * Q14[i, l]
                    + 90 * masses[l] ** 4 * Q15[i, l]
                    + 24 * (masses[j] * masses[l]) ** 2 * Q33[i, l]
                ) + (delta(i, j) + delta(j, l)) * (
                    7
                    * masses[j]
                    * masses[l]
                    * (4 * masses[j] ** 2 + 7 * masses[l] ** 2)
                    * Q22[i, l]
                    - 112 * masses[j] * masses[l] ** 3 * Q23[i, l]
                    + 80 * masses[j] * masses[l] ** 3 * Q24[i, l]
                )
                sumval += term1 * term2
            q22[i, j] = (
                8
                * number_densities[i]
                * (masses[i] / masses[j]) ** (5 / 2)
                * sumval
            )
    return q22


@njit
def _q23_jit(
    Q11,
    Q12,
    Q13,
    Q14,
    Q15,
    Q16,
    Q22,
    Q23,
    Q24,
    Q25,
    Q33,
    Q34,
    masses,
    nb_species,
    number_densities,
):
    # Equation A16 of [Devoto1966]_.
    q23 = np.zeros((nb_species, nb_species))
    for i in range(nb_species):
        for j in range(nb_species):
            sumval = 0
            for l in range(nb_species):
                term1 = (
                    number_densities[l]
                    * masses[l] ** (3 / 2)
                    / (masses[i] + masses[l]) ** (11 / 2)
                )
                term2 = (delta(i, j) - delta(j, l)) * (
                    105
                    / 128
                    * (
                        120 * masses[j] ** 4
                        + 252 * (masses[j] * masses[l]) ** 2
                        + 35 * masses[l] ** 4
                    )
                    * Q11[i, l]
                    - 63
                    / 64
                    * (
                        120 * masses[j] ** 4
                        + 756 * (masses[j] * masses[l]) ** 2
                        + 175 * masses[l] ** 4
                    )
                    * Q12[i, l]
                    + 9
                    / 4
                    * masses[l] ** 2
                    * (450 * masses[j] ** 2 + 217 * masses[l] ** 2)
                    * Q13[i, l]
                    - 5
                    / 2
                    * masses[l] ** 2
                    * (198 * masses[j] ** 2 + 301 * masses[l] ** 2)
                    * Q14[i, l]
                    + 615 * masses[l] ** 4 * Q15[i, l]
                    - 210 * masses[l] ** 4 * Q16[i, l]
                    + 108 * (masses[j] * masses[l]) ** 2 * Q33[i, l]
                    - 120 * (masses[j] * masses[l]) ** 2 * Q34[i, l]
                ) + (delta(i, j) + delta(j, l)) * (
                    63
                    / 4
                    * masses[j]
                    * masses[l]
                    * (8 * masses[j] ** 2 + 7 * masses[l] ** 2)
                    * Q22[i, l]
                    - 18
                    * masses[j]
                    * masses[l]
                    * (8 * masses[j] ** 2 + 21 * masses[l] ** 2)
                    * Q23[i, l]
                    + 500 * masses[j] * masses[l] ** 3 * Q24[i, l]
                    - 240 * masses[j] * masses[l] ** 3 * Q25[i, l]
                )
                sumval += term1 * term2
            q23[i, j] = (
                8
                * number_densities[i]
                * (masses[i] / masses[j]) ** (7 / 2)
                * sumval
            )
    return q23


@njit
def _q33_jit(
    Q11,
    Q12,
    Q13,
    Q14,
    Q15,
    Q16,
    Q17,
    Q22,
    Q23,
    Q24,
    Q25,
    Q26,
    Q33,
    Q34,
    Q35,
    Q44,
    masses,
    nb_species,
    number_densities,
):
    # Equation A18 of [Devoto1966]_.
    q33 = np.zeros((nb_species, nb_species))
    for i in range(nb_species):
        for j in range(nb_species):
            sumval = 0
            for l in range(nb_species):
                term1 = (
                    number_densities[l]
                    * masses[l] ** (1 / 2)
                    / (masses[i] + masses[l]) ** (13 / 2)
                )
                term2 = (delta(i, j) - delta(j, l)) * (
                    105
                    / 256
                    * (
                        112 * masses[j] ** 6
                        + 1080 * masses[j] ** 4 * masses[l] ** 2
                        + 1134 * masses[j] ** 2 * masses[l] ** 4
                        + 105 * masses[l] ** 6
                    )
                    * Q11[i, l]
                    - 567
                    / 64
                    * masses[l] ** 2
                    * (
                        120 * masses[j] ** 4
                        + 252 * (masses[j] * masses[l]) ** 2
                        + 35 * masses[l] ** 4
                    )
                    * Q12[i, l]
                    + 27
                    / 16
                    * masses[l] ** 2
                    * (
                        440 * masses[j] ** 4
                        + 2700 * (masses[j] * masses[l]) ** 2
                        + 651 * masses[l] ** 4
                    )
                    * Q13[i, l]
                    - 15
                    / 2
                    * masses[l] ** 4
                    * (594 * masses[j] ** 2 + 301 * masses[l] ** 2)
                    * Q14[i, l]
                    + 135
                    / 2
                    * masses[l] ** 4
                    * (26 * masses[j] ** 2 + 41 * masses[l] ** 2)
                    * Q15[i, l]
                    - 1890 * masses[l] ** 6 * Q16[i, l]
                    + 560 * masses[l] ** 6 * Q17[i, l]
                    + 18
                    * (masses[j] * masses[l]) ** 2
                    * (10 * masses[j] ** 2 + 27 * masses[l] ** 2)
                    * Q33[i, l]
                    - 1080 * masses[j] ** 2 * masses[l] ** 4 * Q34[i, l]
                    + 720 * masses[j] ** 2 * masses[l] ** 4 * Q35[i, l]
                ) + (delta(i, j) + delta(j, l)) * (
                    189
                    / 16
                    * masses[j]
                    * masses[l]
                    * (
                        8 * masses[j] ** 4
                        + 48 * (masses[j] * masses[l]) ** 2
                        + 21 * masses[l] ** 4
                    )
                    * Q22[i, l]
                    - 162
                    * masses[j]
                    * masses[l] ** 3
                    * (8 * masses[j] ** 2 + 7 * masses[l] ** 2)
                    * Q23[i, l]
                    + 10
                    * masses[j]
                    * masses[l] ** 3
                    * (88 * masses[j] ** 2 + 225 * masses[l] ** 2)
                    * Q24[i, l]
                    - 2160 * masses[j] * masses[l] ** 5 * Q25[i, l]
                    + 840 * masses[j] * masses[l] ** 5 * Q26[i, l]
                    + 64 * (masses[j] * masses[l]) ** 3 * Q44[i, l]
                )
                sumval += term1 * term2
            q33[i, j] = (
                8
                * number_densities[i]
                * (masses[i] / masses[j]) ** (7 / 2)
                * sumval
            )
    return q33


def qhat(
    mixture: "LTE",
    Q: dict[tuple[int, int], np.ndarray] | None = None,
) -> np.ndarray:
    """Calculate the qhat-matrix for a mixture of species.

    Parameters
    ----------
    mixture : LTE
        Mixture of species.
    Q : dict[tuple[int, int], np.ndarray], optional
        Collision integrals from :func:`collision_integrals`.  Pass this to
        reuse a set already computed for the same mixture state; by default
        they are computed here.

    Returns
    -------
    np.ndarray
        qhat-matrix.

    Notes
    -----
    The various elements of the qhat-matrix are calculated from the appendix of
    [Devoto1966]_, from equation A19 to A22.
    """
    nb_species = len(mixture.species)
    state = mixture._equilibrium_state()
    number_densities = state.number_densities
    masses = state.masses

    # qhat()'s (l, s) set is a subset of q()'s, so a set computed for q()
    # can be reused here.
    if Q is None:
        Q = collision_integrals(mixture, QHAT_LS_PAIRS)
    Q11, Q12, Q13 = Q[1, 1], Q[1, 2], Q[1, 3]
    Q22, Q23, Q24 = Q[2, 2], Q[2, 3], Q[2, 4]
    Q33 = Q[3, 3]

    qhat00 = _qhat00_jit(Q11, Q22, masses, nb_species, number_densities)

    qhat01 = _qhat01_jit(
        Q11, Q12, Q22, Q23, masses, nb_species, number_densities
    )

    qhat11 = _qhat11_jit(
        Q11, Q12, Q13, Q22, Q23, Q24, Q33, masses, nb_species, number_densities
    )

    # Equation A21 of [Devoto1966]_.
    qhat10 = masses[np.newaxis, :] / masses[:, np.newaxis] * qhat01

    qq = np.block(
        [
            [qhat00, qhat01],
            [qhat10, qhat11],
        ]
    )

    return qq


@njit
def _qhat00_jit(Q11, Q22, masses, nb_species, number_densities):
    # Equation A19 of [Devoto1966]_.
    qhat00 = np.zeros((nb_species, nb_species))
    for i in range(nb_species):
        for j in range(nb_species):
            sumval = 0
            for l in range(nb_species):
                term1 = (
                    number_densities[l]
                    * masses[l] ** (1 / 2)
                    / (masses[i] + masses[l]) ** (3 / 2)
                )
                term2 = (delta(i, j) - delta(j, l)) * 10 / 3 * masses[j] * Q11[
                    i, l
                ] + (delta(i, j) + delta(j, l)) * 2 * masses[l] * Q22[i, l]
                sumval += term1 * term2
            qhat00[i, j] = (
                8 * number_densities[i] * (masses[i] / masses[j]) * sumval
            )
    return qhat00


@njit
def _qhat01_jit(Q11, Q12, Q22, Q23, masses, nb_species, number_densities):
    # Equation A20 of [Devoto1966]_.
    qhat01 = np.zeros((nb_species, nb_species))
    for i in range(nb_species):
        for j in range(nb_species):
            sumval = 0
            for l in range(nb_species):
                term1 = (
                    number_densities[l]
                    * masses[l] ** (3 / 2)
                    / (masses[i] + masses[l]) ** (5 / 2)
                )
                term2 = (delta(i, j) - delta(j, l)) * masses[j] * (
                    35 / 3 * Q11[i, l] - 14 * Q12[i, l]
                ) + (delta(i, j) + delta(j, l)) * masses[l] * (
                    7 * Q22[i, l] - 8 * Q23[i, l]
                )
                sumval += term1 * term2
            qhat01[i, j] = (
                8 * number_densities[i] * (masses[i] / masses[j]) ** 2 * sumval
            )
    return qhat01


@njit
def _qhat11_jit(
    Q11, Q12, Q13, Q22, Q23, Q24, Q33, masses, nb_species, number_densities
):
    # Equation A22 of [Devoto1966]_.
    qhat11 = np.zeros((nb_species, nb_species))
    for i in range(nb_species):
        for j in range(nb_species):
            sumval = 0
            for l in range(nb_species):
                term1 = (
                    number_densities[l]
                    * masses[l] ** (1 / 2)
                    / (masses[i] + masses[l]) ** (7 / 2)
                )
                term2 = (delta(i, j) - delta(j, l)) * masses[j] * (
                    1
                    / 6
                    * (140 * masses[j] ** 2 + 245 * masses[l] ** 2)
                    * Q11[i, l]
                    - masses[l] ** 2
                    * (98 * Q12[i, l] - 64 * Q13[i, l] - 24 * Q33[i, l])
                ) + (delta(i, j) + delta(j, l)) * masses[l] * (
                    1
                    / 6
                    * (154 * masses[j] ** 2 + 147 * masses[l] ** 2)
                    * Q22[i, l]
                    - masses[l] ** 2 * (56 * Q23[i, l] - 40 * Q24[i, l])
                )
                sumval += term1 * term2
            qhat11[i, j] = (
                8 * number_densities[i] * (masses[i] / masses[j]) ** 2 * sumval
            )
    return qhat11


### Transport property calculations ###########################################


class _TransportWorkspace:
    """Lazily evaluated transport intermediates for one mixture state."""

    def __init__(self, mixture: "LTE"):
        self.mixture = mixture
        self.state = mixture._equilibrium_state()
        self._Q: dict[tuple[int, int], np.ndarray] = {}
        self._q: np.ndarray | None = None
        self._qhat: np.ndarray | None = None
        self._q_system: "_QSystem | None" = None

    def collision_integrals(
        self, moments: tuple[tuple[int, int], ...]
    ) -> dict[tuple[int, int], np.ndarray]:
        """Return requested moments, calculating only entries not yet held."""
        missing = tuple(moment for moment in moments if moment not in self._Q)
        if missing:
            self._Q.update(collision_integrals(self.mixture, missing))
        return self._Q

    @property
    def q(self) -> np.ndarray:
        if self._q is None:
            self._q = q(self.mixture, self.collision_integrals(LS_PAIRS))
        return self._q

    @property
    def qhat(self) -> np.ndarray:
        if self._qhat is None:
            self._qhat = qhat(
                self.mixture,
                self.collision_integrals(QHAT_LS_PAIRS),
            )
        return self._qhat

    @property
    def q_system(self) -> "_QSystem":
        if self._q_system is None:
            self._q_system = _QSystem(self.mixture, self.q)
        return self._q_system


class _QSystem:
    """Factorized Devoto q-system and its shared solution families."""

    def __init__(self, mixture: "LTE", qq: np.ndarray | None = None):
        self.state = mixture._equilibrium_state()
        self.nb_species = len(mixture.species)
        self.qq = q(mixture) if qq is None else qq
        self.lu_piv = scl.lu_factor(self.qq)
        self._aip: np.ndarray | None = None
        self._c_unit: np.ndarray | None = None

    @property
    def aip(self) -> np.ndarray:
        """Coefficients solving equation 5 of [Devoto1966]."""
        if self._aip is None:
            b_vec = np.zeros(4 * self.nb_species)
            b_vec[self.nb_species : 2 * self.nb_species] = (
                -15 / 2 * np.sqrt(np.pi) * self.state.number_densities
            )
            self._aip = scl.lu_solve(self.lu_piv, b_vec).reshape(
                4, self.nb_species
            )
        return self._aip

    @property
    def c_unit(self) -> np.ndarray:
        """Equation-6 solutions for the independent unit-vector RHSs."""
        if self._c_unit is None:
            b_matrix = np.zeros((4 * self.nb_species, self.nb_species))
            b_matrix[: self.nb_species, :] = (
                3 * np.sqrt(np.pi) * np.eye(self.nb_species)
            )
            self._c_unit = scl.lu_solve(self.lu_piv, b_matrix)[
                : self.nb_species
            ]
        return self._c_unit

    def thermal_diffusion(self) -> np.ndarray:
        """Thermal diffusion coefficients from the shared ``a`` solution."""
        state = self.state
        return (
            0.5
            * state.number_densities
            * state.masses
            * np.sqrt(2 * u.k_b * state.T / state.masses)
            * self.aip[0]
        )

    def diffusion_matrix(self) -> np.ndarray:
        """Ordinary diffusion coefficients from the shared unit solutions."""
        state = self.state
        cip0 = np.diag(self.c_unit)[:, np.newaxis] - self.c_unit
        return (
            state.rho
            * state.number_densities[:, np.newaxis]
            / (2 * state.n_tot * state.masses[np.newaxis, :])
            * np.sqrt(2 * u.k_b * state.T / state.masses)[:, np.newaxis]
            * cip0
        )


def Dij(
    mixture: "LTE",
    qq: np.ndarray | None = None,
    q_system: _QSystem | None = None,
) -> np.ndarray:
    r"""Diffusion coefficients.

    Diffusion coefficents, calculation per [Devoto1966]_ (eq. 3 and eq. 6).
    Fourth-order approximation.

    Parameters
    ----------
    mixture : LTE
        Mixture of species.
    qq : np.ndarray, optional
        q-matrix from :func:`q` for this mixture state.  Pass it to avoid
        rebuilding it; by default it is computed here.

    Returns
    -------
    np.ndarray
        Diffusion coefficients.

    Notes
    -----
    The diffusion coefficients are given by equation 3 of [Devoto1966]_:

    .. math::

        D_{ij} = \frac{\rho n_i}{2 n_{\text{tot}} m_j}
            \sqrt{\frac{2 k_B T}{m_i}} c_{i 0}^{j i}

    where:

    - :math:`D_{ij}` is the diffusion coefficient between species :math:`i`
      and :math:`j`,
    - :math:`\rho` is the density of the mixture,
    - :math:`n_i` is the number density of species :math:`i`,
    - :math:`n_{\text{tot}}` is the total number density of the mixture,
    - :math:`m_j` is the molar mass of species :math:`j`,
    - :math:`k_B` is the Boltzmann constant,
    - :math:`T` is the temperature of the mixture,


    The elements of :math:`c_{i 0}^{j i}` are given by equation 6 of
    [Devoto1966]_:

    .. math::

        \begin{aligned}
            & \sum_{j=1}^\nu \sum_{p=0}^M q_{i j}^{m p} c_{j p}^{h k}
                = 3 \pi^{\frac{1}{2}}\left(\delta_{i k}-\delta_{i h}\right)
                    \delta_{m 0} \\
            & \quad(i=1,2, \cdots \nu ; m=0, \cdots M)
        \end{aligned}

    where:

    - :math:`\nu` is the number of species in the mixture,
    - :math:`M` is the order of the approximation (:math:`M=3` in this case,
      and goes from 0 to 3 so that a fourth-order approximation is used),
    - :math:`q_{i j}^{m p}` are the elements of the :math:`q`-matrix.


    TODO: Add how the code works.
    TODO: Why not use equation 8?
    """
    system = q_system or _QSystem(mixture, qq)
    return system.diffusion_matrix()


def DTi(
    mixture: "LTE",
    qq: np.ndarray | None = None,
    q_system: _QSystem | None = None,
) -> np.ndarray:
    r"""Thermal diffusion coefficients.

    Thermal diffusion coefficents, calculation per [Devoto1966]_
    (eq. 4 and eq. 5). Fourth-order approximation.

    Parameters
    ----------
    mixture : LTE
        Mixture of species.
    qq : np.ndarray, optional
        q-matrix from :func:`q` for this mixture state.  Pass it to avoid
        rebuilding it; by default it is computed here.

    Returns
    -------
    float
        Thermal diffusion coefficients.

    Notes
    -----
    The thermal diffusion coefficients are given by equation 4 of
    [Devoto1966]_:

    .. math::

        D_i^T = \frac{1}{2} n_i m_i \sqrt{\frac{2 k_B T}{m_i}} a_{i 0}

    where:

    - :math:`D_i^T` is the thermal diffusion coefficient of species :math:`i`,
    - :math:`n_i` is the number density of species :math:`i`,
    - :math:`m_i` is the molar mass of species :math:`i`,
    - :math:`k_B` is the Boltzmann constant,
    - :math:`T` is the temperature of the mixture.


    The elements of :math:`a_{i 0}` are given by equation 5 of [Devoto1966]_:

    .. math::

        \begin{aligned}
            & \sum_{j=1}^\nu \sum_{p=0}^M q_{i j}^{m p} a_{j p}
                =-\frac{15 \pi^{\frac{1}{2}} n_i}{2} \delta_{m 1} \\
            & \quad(i=1,2, \cdots \nu ; m=0, \cdots M)
        \end{aligned}

    where:

    - :math:`\nu` is the number of species in the mixture,
    - :math:`M` is the order of the approximation (:math:`M=3` in this case,
      and goes from 0 to 3 so that a fourth-order approximation is used),
    - :math:`q_{i j}^{m p}` are the elements of the :math:`q`-matrix.


    TODO: Add how the code works.
    TODO: Why not use equation 9?
    """
    system = q_system or _QSystem(mixture, qq)
    return system.thermal_diffusion()


def viscosity(mixture: "LTE") -> float:
    r"""Viscosity.

    Viscosity, calculation per [Devoto1966]_ (eq. 19 and eq. 20).
    Second-order approximation.

    Parameters
    ----------
    mixture : LTE
        Mixture of species.

    Returns
    -------
    float
        Viscosity.

    Notes
    -----
    The viscosity is given by equation 19 of [Devoto1966]_:

    .. math::

        \eta=\frac{1}{2} k_b T \sum_{j=1}^\nu n_j b_{j 0}

    where:

    - :math:`\eta` is the viscosity,
    - :math:`k_b` is the Boltzmann constant,
    - :math:`T` is the temperature of the mixture,
    - :math:`n_j` is the number density of species :math:`j`,

    The elements of :math:`b_{j 0}` are given by equation 20 of [Devoto1966]_:

    .. math::

        \begin{aligned}
            & \sum_{j=1}^\nu \sum_{p=0}^1 \hat{q}_{i j}^{m p} b_{j p}
                =5 n_i\left(\frac{2 \pi m_i}{k_b T}\right)^{\frac{1}{2}}
                  \delta_{m 0} \\
            & \quad(i=1,2, \cdots \nu ; m=0, 1)
        \end{aligned}

    where:

    - :math:`\nu` is the number of species in the mixture,
    - :math:`\hat{q}_{i j}^{m p}` are the elements of the
      :math:`\hat{q}`-matrix.


    TODO: Add how the code works.
    TODO: Why not use equation 21?
    """
    nb_species = len(mixture.species)
    workspace = mixture._transport_workspace()
    state = workspace.state
    number_densities = state.number_densities
    masses = state.masses

    qqhat = workspace.qhat

    b_vec = np.zeros(2 * nb_species)  # 2 for 2nd order approximation
    b_vec[:nb_species] = (
        5
        * number_densities
        * np.sqrt(2 * np.pi * masses / (u.k_b * mixture.T))
    )
    bflat = np.linalg.solve(qqhat, b_vec)
    bip = bflat.reshape(2, nb_species)

    return 0.5 * u.k_b * mixture.T * np.sum(number_densities * bip[0])


def electrical_conductivity(mixture: "LTE") -> float:
    r"""Electrical conductivity.

    Electrical conductivity, calculation per [Devoto1966]_ (eq. 29).
    Fourth-order approximation.
    This simplification neglects heavy ion contributions to the current.

    Parameters
    ----------
    mixture : LTE
        Mixture of species.

    Returns
    -------
    float
        Electrical conductivity.

    Notes
    -----
    The electrical conductivity is given by equation 29 of [Devoto1966]_:

    .. math::

        \sigma=\frac{e^{2} n_{\text{tot}}}{\rho k_{B} T} \sum_{j=2}^{\zeta}
                n_{j} m_{j} z_{j} D_{1 j}

    where:

    - :math:`\sigma` is the electrical conductivity,
    - :math:`e` is the elementary charge,
    - :math:`n_{\text{tot}}` is the total number density of the mixture,
    - :math:`\rho` is the density of the mixture,
    - :math:`k_{B}` is the Boltzmann constant,
    - :math:`T` is the temperature of the mixture,
    - :math:`n_{j}` is the number density of species :math:`j`,
    - :math:`m_{j}` is the molar mass of species :math:`j`,
    - :math:`z_{j}` is the charge number of species :math:`j`,
    - :math:`D_{1 j}` is the element :math:`D_{1 j}` of the diffusion matrix.

    The sum is over all ionic species in the mixture.
    """
    # This function should only be called for electron-containing mixtures
    # Non-electron mixtures should return 0 via their template method override
    workspace = mixture._transport_workspace()
    state = workspace.state
    charge_numbers = state.charge_numbers
    number_densities = state.number_densities
    masses = state.masses
    rho = state.rho

    D1 = workspace.q_system.diffusion_matrix()[-1, :]
    n_tot = state.n_tot

    # TODO: Check if this is correct. Electrons should be discarded.
    # TODO: Check if this is correct. Neutral species should be discarded
    # (but ok, since they have 0 charge).
    sum_val = number_densities @ (masses * charge_numbers * D1)

    pre_mult = u.e**2 * n_tot / (rho * u.k_b * mixture.T)

    return pre_mult * sum_val


def thermal_conductivity(
    mixture: "LTE",
    rel_delta_T: float,
    DTterms_yn: bool,
    ni_limit: float,
) -> float:
    r"""Thermal conductivity.

    Thermal conductivity, calculation per [Devoto1966]_ (eq. 2, 13 and 18).
    Fourth-order approximation.
    A piecewise analytical equilibrium derivative provides
    :math:`\frac{dx_i}{dT}` for :math:`\vec{\nabla} x` in the
    :math:`\vec{d_i}` expression.

    It assumes that there is no pressure gradient and no external forces.

    Parameters
    ----------
    mixture : LTE
        Mixture of species.
    rel_delta_T : float
        Retained for API compatibility; the analytical derivative does not
        use a temperature step.
    DTterms_yn : bool
        Flag to include thermal diffusion terms.
    ni_limit : float
        TODO: Number density limit.

    Returns
    -------
    float
        Thermal conductivity.

    Notes
    -----
    The total heat flux :math:`\vec{q}` is given by equation 18 of
    [Devoto1966]_:

    .. math::

        \begin{array}{r}
            \vec{q} =\sum_{j=1}^\nu\left(\frac{n^2 m_j}{\rho} \sum_{i=1}^\nu
                m_i h_i D_{i j}
                    -\frac{n k_b T D_j^T}{n_j m_j}\right) \vec{d_i} \\
            -\left(\lambda^{\prime}+\sum_{i=1}^\nu \frac{n^2 h_i D_i^T}{\rho T}
                \right) \vec{\nabla} T
        \end{array}

    where:

    - :math:`\vec{q}` is the total heat flux,
    - :math:`\nu` is the number of species in the mixture,
    - :math:`n` is the total number density of the mixture,
    - :math:`m_j` is the mass of species :math:`j`,
    - :math:`\rho` is the density of the mixture,
    - :math:`m_i` is the mass of species :math:`i`,
    - :math:`h_i` is the enthalpy of species :math:`i`,
    - :math:`D_{i j}` is the diffusion coefficient between species :math:`i`
      and :math:`j`,
    - :math:`D_j^T` is the thermal diffusion coefficient of species :math:`j`,
    - :math:`D_i^T` is the thermal diffusion coefficient of species :math:`i`,


    :math:`\vec{d_i}` contains diffusion forces due to concentration
    :math:`x_i` and pressure gradients, and from external forces
    :math:`\vec{X_i}`, and is given by equation 2 of [Devoto1966]_:

    .. math::

        \vec{d_i} = \vec{\nabla} x_i
                  + \left(x_i-\frac{\rho_i}{\rho}\right) \vec{\nabla} \ln p
                  - \frac{\rho_i}{p\rho}\left(\frac{\rho}{m_i} \vec{X_i}-
                   \sum_{i=1}^{\nu} n_l \vec{X_l}\right)

    Assuming there is no pressure gradient and no external forces,
    the equation simplifies to:

    .. math::

        \vec{d_i} = \vec{\nabla} x_i

    It can be rewritten as: (TODO: check if correct)

    .. math::

        \vec{d_i} = \frac{d x_i}{d T} \vec{\nabla} T

    Injecting back into the total heat flux equation, we get:

    .. math::

        \vec{q} = \left[\sum_{j=1}^\nu\left(\frac{n^2 m_j}{\rho} \sum_{i=1}^\nu
                 m_i h_i D_{i j}
                -\frac{n k_b T D_j^T}{n_j m_j}\right) \frac{d x_i}{d T}
            -\left(\lambda^{\prime}+\sum_{i=1}^\nu \frac{n^2 h_i D_i^T}{\rho T}
                \right) \right]\vec{\nabla} T

    The thermal conductivity (:math:`\vec{q} = - \lambda \vec{\nabla} T`)
    is then given by:

    .. math::

        \lambda = \sum_{j=1}^\nu\left(\frac{n k_b T D_j^T}{n_j m_j}
                    -\frac{n^2 m_j}{\rho} \sum_{i=1}^\nu m_i h_i D_{i j}\right)
                    \frac{d x_i}{d T}
            +\left(\lambda^{\prime}+\sum_{i=1}^\nu \frac{n^2 h_i D_i^T}{\rho T}
            \right)


    In this equation, :math:`\lambda^{\prime}` is given by equation 13 of
    [Devoto1966]_:

    .. math::

        \lambda^{\prime} = -\frac{5 k_b}{4}
            \sum_{j=1}^\nu n_j\left(\frac{2 k_b T}{m_j}\right)^{\frac{1}{2}}
              a_{j 1}
    """
    nb_species = len(mixture.species)
    workspace = mixture._transport_workspace()
    state = workspace.state
    number_densities = state.number_densities
    masses = state.masses
    n_tot = state.n_tot
    rho = state.rho
    hv = mixture.calculate_species_enthalpies()

    # Rescale species enthalpies relative to average molar mass.
    # TODO: why?
    hv = hv * masses / state.mean_particle_mass

    ### translational tk components ###
    # Solve equation 5 of [Devoto1966]_ to get the `a` matrix.
    # This q-matrix is reused by DTi and Dij below: the temperature and
    # composition are the same for all three (the +/- dT excursions further
    # down restore T before Dij is called).
    q_system = workspace.q_system
    aip = q_system.aip
    # Equation 13 of [Devoto1966]_.
    k_dash = (
        -5
        / 4
        * u.k_b
        * np.sum(
            number_densities * np.sqrt(2 * u.k_b * mixture.T / masses) * aip[1]
        )
    )
    # TODO: Why not use equation 14?

    ### thermal diffusion tk components ###
    if DTterms_yn:
        # TODO: This looks like the second term in the second parenthesis of 18
        # of [Devoto1966]_.
        # TODO: Check if it is correct. Where are the term n² and rho?
        locDTi = q_system.thermal_diffusion()
        kdt = np.sum(hv * locDTi / mixture.T)
    else:
        kdt = 0

    ### reactional tk components - normal diffusion term ###

    # Compute the equilibrium mole-fraction derivative at the current active
    # electronic-level set. x is the concentration x_i = n_i / n_tot.
    Tval = mixture.T
    dxdT = mixture.calculate_composition_temperature_derivative()

    locDij = q_system.diffusion_matrix()

    # TODO: This looks like the first term in the first parenthesis of
    # 18 of [Devoto1966]_.
    # TODO: Check if it is correct.
    # sum_ij (m_i h_i) D_ij (m_j dx_j/dT), a bilinear form in locDij.
    krxn_enth = (masses * hv) @ locDij @ (masses * dxdT)
    krxn_enth *= -(n_tot**2) / rho

    ### reactional tk components - thermal diffusion term ###
    if DTterms_yn:
        # TODO: This looks like the second term in the first parenthesis of 18
        # of [Devoto1966]_. TODO: Check if it is correct.
        dxdTfilt = np.where(
            number_densities < ni_limit, np.zeros(nb_species), dxdT
        )
        krxn_therm = (
            n_tot
            * u.k_b
            * Tval
            * np.sum(locDTi * dxdTfilt / (number_densities * masses))
        )
    else:
        krxn_therm = 0.0

    return k_dash + kdt + krxn_enth + krxn_therm
