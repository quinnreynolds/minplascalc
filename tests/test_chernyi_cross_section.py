"""Tests for the Chernyi estimate of electron-neutral cross sections."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import constants  # type: ignore[import-untyped]

import minplascalc
from minplascalc.functions_transport import electron_cross_section_chernyi

EV = constants.electron_volt
BOHR = constants.physical_constants["Bohr radius"][0]
HARTREE = constants.physical_constants["Hartree energy"][0]
DEBYE = 1e-21 / constants.c
E_A0 = constants.elementary_charge * BOHR


def interpolate(table, energy):
    """Evaluate a table the way the package does, between its end points."""
    assert table["energy"][0] <= np.min(energy)
    assert table["energy"][-1] >= np.max(energy)
    return np.exp(
        np.interp(
            np.log(energy),
            np.log(table["energy"]),
            np.log(table["cross_section"]),
        )
    )


def langevin(polarisability, energy):
    e = constants.elementary_charge
    return (
        2
        * np.pi
        * np.sqrt(
            polarisability * e**2 / (8 * np.pi * constants.epsilon_0 * energy)
        )
    )


def test_polarisation_cross_section():
    alpha = 5e-30
    energy = np.array([1.0, 4.0, 100.0]) * EV
    table = electron_cross_section_chernyi(alpha)
    np.testing.assert_allclose(
        interpolate(table, energy), langevin(alpha, energy), rtol=1e-10
    )


def test_polarisation_part_is_held_below_its_limit():
    alpha = 5e-30
    limit = 0.5 * HARTREE * BOHR**3 / alpha
    table = electron_cross_section_chernyi(alpha)
    energy = np.array([limit / 100, limit / 3, limit])
    np.testing.assert_allclose(
        interpolate(table, energy), langevin(alpha, limit), rtol=1e-10
    )


def test_weak_dipole_matches_the_value_quoted_by_chernyi():
    # For NO (D = 0.062 e a0) Chernyi quotes 12.3 A^2 at 0.01 eV. The Born
    # cross section falls as 1/E, and the estimate follows it above 0.05 eV.
    # A very small polarisability keeps the polarisation part out of the way.
    table = electron_cross_section_chernyi(1e-32, 0.062 * E_A0)
    assert interpolate(table, 0.05 * EV) == pytest.approx(
        12.3e-20 * 0.01 / 0.05, rel=0.03
    )


def test_strong_dipole_uses_chernyi_fit():
    d = 1.2
    x = np.log10(2.54 * d)
    a = 10 ** (0.87 + 2 * x - x**2)
    table = electron_cross_section_chernyi(1e-32, d * E_A0)
    energy_ev = np.array([0.1, 0.5, 2.0])
    np.testing.assert_allclose(
        interpolate(table, energy_ev * EV), a / energy_ev * 1e-20, rtol=1e-10
    )


def test_dipole_part_is_held_below_0_05_ev():
    table = electron_cross_section_chernyi(1e-32, 1.2 * E_A0)
    values = interpolate(table, np.array([0.002, 0.02, 0.05]) * EV)
    np.testing.assert_allclose(values, values[-1], rtol=1e-10)


@pytest.mark.parametrize(
    "alpha, debye",
    [
        (2.263e-30, 0.602),
        (9.29e-30, 0.0),
        (1.1e-30, 1.5),
        (5e-30, 3.0),
        (0.2e-30, 0.0),
        (0.2e-30, 6.0),
        (40e-30, 0.3),
    ],
)
def test_table_is_the_larger_of_the_two_parts(alpha, debye):
    table = electron_cross_section_chernyi(alpha, debye * DEBYE)
    energy = np.geomspace(1e-3, 300, 4000) * EV

    limit = 0.5 * HARTREE * BOHR**3 / alpha
    expected = langevin(alpha, np.maximum(energy, limit))
    d = debye * DEBYE / E_A0
    held = np.maximum(energy, 0.05 * EV)
    if d >= 0.4:
        x = np.log10(2.54 * d)
        dipole = 10 ** (0.87 + 2 * x - x**2) * 1e-20 * EV / held
    else:
        dipole = 4 * np.pi * d**2 * BOHR**2 * HARTREE / (3 * held)

    np.testing.assert_allclose(
        interpolate(table, energy), np.maximum(expected, dipole), rtol=1e-10
    )
    assert len(table["energy"]) <= 7


def test_reproduces_the_table_of_silicon_in_the_demonstration_data():
    path = Path(minplascalc.__file__).parent / "data" / "species" / "_si.json"
    silicon = json.loads(path.read_text())
    stored = silicon["electron_cross_section"]
    table = electron_cross_section_chernyi(silicon["polarisability"])
    energy = np.geomspace(1.01e-3, 299, 2000) * EV
    np.testing.assert_allclose(
        interpolate(table, energy), interpolate(stored, energy), rtol=1e-4
    )


@pytest.mark.parametrize("polarisability", [0.0, -1e-30, np.nan, np.inf])
def test_invalid_polarisability_is_an_error(polarisability):
    with pytest.raises(ValueError, match="polarisability"):
        electron_cross_section_chernyi(polarisability)


@pytest.mark.parametrize("dipole_moment", [-1e-30, np.nan, np.inf])
def test_invalid_dipole_moment_is_an_error(dipole_moment):
    with pytest.raises(ValueError, match="dipole moment"):
        electron_cross_section_chernyi(1e-30, dipole_moment)
