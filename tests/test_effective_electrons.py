"""Effective electron numbers of Cambi et al., J. Chem. Phys. 95, 1852 (1991).

Equation 6 is for atoms and equation 8 for molecules; the molecular values
in the species database must come from equation 8 (issue #107).
"""

import math

import pytest

import minplascalc as mpc
from minplascalc.functions_transport import (
    n_effective_electrons,
    n_effective_electrons_molecular,
)

# --- Equation 8: molecules -------------------------------------------------


@pytest.mark.parametrize(
    "nbond, nnonbond, expected",
    [
        (4, 8, 9.33),  # O2, Table VIII
        (6, 4, 7.6),  # N2 and CO, Table VIII
        (4, 6, 7.6),  # CO counted as in issue #107: same product Nb*Nnb
        (2, 0, 2.0),  # H2, Table VIII
        (8, 0, 8.0),  # CH4, Table VIII
        (8, 8, 12.0),  # CO2, Table VIII
        (12, 36, 39.0),  # SF6, Table VIII
    ],
)
def test_molecular_values_of_table_viii(nbond, nnonbond, expected):
    result = n_effective_electrons_molecular(nbond, nnonbond)

    assert result == pytest.approx(expected, abs=0.005)


def test_molecular_formula_is_symmetric_in_bond_and_nonbond():
    assert n_effective_electrons_molecular(
        4, 6
    ) == n_effective_electrons_molecular(6, 4)


def test_molecular_without_nonbond_electrons_equals_total():
    assert n_effective_electrons_molecular(10, 0) == 10.0


@pytest.mark.parametrize("nbond, nnonbond", [(-1, 4), (4, -1), (0, 0)])
def test_molecular_rejects_invalid_electron_numbers(nbond, nnonbond):
    with pytest.raises(ValueError):
        n_effective_electrons_molecular(nbond, nnonbond)


# --- Equation 6: atoms -----------------------------------------------------


@pytest.mark.parametrize(
    "nint, nout, expected",
    [
        (2, 6, 5.25),  # O
        (2, 4, 3.5556),  # C
        (10, 8, 8.49),  # Ar, Table IX
        (0, 1, 1.0),  # H: no inner electrons, no correction
        (0, 2, 2.0),  # He
    ],
)
def test_atomic_values(nint, nout, expected):
    assert n_effective_electrons(nint, nout) == pytest.approx(
        expected, abs=0.005
    )


def test_atomic_and_molecular_formulae_differ():
    # O2 treated (wrongly) as an atom-like system with 4 core and 12 outer
    # electrons gives 10.5, not the 9.33 of equation 8.
    assert n_effective_electrons(4, 12) == pytest.approx(10.5)
    assert n_effective_electrons_molecular(4, 8) == pytest.approx(
        9.333, abs=1e-3
    )


# --- The species database --------------------------------------------------


@pytest.mark.parametrize(
    "name, nint, nout",
    [("O", 2, 6), ("C", 2, 4), ("Si", 10, 4)],
)
def test_database_atoms_follow_equation_6(name, nint, nout):
    species = mpc.species.from_name(name)

    assert species.effective_electrons == pytest.approx(
        n_effective_electrons(nint, nout)
    )


@pytest.mark.parametrize(
    "name, nbond, nnonbond",
    [
        ("O2", 4, 8),
        ("CO", 6, 4),
        # Beyond the light-atom scope of the paper: taken to have the same
        # 10 valence electrons and bonding as CO.
        ("SiO", 6, 4),
    ],
)
def test_database_molecules_follow_equation_8(name, nbond, nnonbond):
    species = mpc.species.from_name(name)

    assert species.effective_electrons == pytest.approx(
        n_effective_electrons_molecular(nbond, nnonbond)
    )


# --- Independent check against the paper's long-range constants -----------

# Average polarisabilities of Table I, in cubic angstrom.
ALPHA = {"Ne": 0.40, "Ar": 1.64, "Kr": 2.49, "Xe": 4.04, "Li": 24.4}
# Inner and outer electron numbers of the partner atoms.
ATOM_ELECTRONS = {
    "Ne": (2, 8),
    "Ar": (10, 8),
    "Kr": (28, 8),
    "Xe": (46, 8),
    "Li": (2, 1),
}


def c6_effective(alpha_a, n_a, alpha_b, n_b):
    """Slater-Kirkwood long-range constant (eq. 2), in eV angstrom^6."""
    return (
        15.7
        * alpha_a
        * alpha_b
        / (math.sqrt(alpha_a / n_a) + math.sqrt(alpha_b / n_b))
    )


@pytest.mark.parametrize(
    "atom, molecule, alpha_molecule, table_viii",
    [
        # Table VIII, "present work" column.
        ("Ne", "O2", 1.60, 15.4),
        ("Ar", "O2", 1.60, 48.3),
        ("Kr", "O2", 1.60, 71.1),
        ("Xe", "O2", 1.60, 104.0),
        ("Li", "CO", 1.95, 150.2),
    ],
)
def test_database_molecules_reproduce_table_viii_long_range_constants(
    atom, molecule, alpha_molecule, table_viii
):
    n_atom = n_effective_electrons(*ATOM_ELECTRONS[atom])
    n_molecule = mpc.species.from_name(molecule).effective_electrons

    result = c6_effective(ALPHA[atom], n_atom, alpha_molecule, n_molecule)

    assert result == pytest.approx(table_viii, rel=2e-3)


def test_database_o2_reproduces_table_viii_for_o2_o2():
    n_o2 = mpc.species.from_name("O2").effective_electrons

    result = c6_effective(1.60, n_o2, 1.60, n_o2)

    assert result == pytest.approx(48.5, rel=3e-3)
