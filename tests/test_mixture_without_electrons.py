import pytest

import minplascalc as mpc


@pytest.fixture
def mixture_simple():
    c = mpc.mixture.lte_from_names(
        ["O2", "O", "C", "CO"],
        x0=[0.5, 0, 0.5, 0],
        T=3000,
        P=101325,
        electrons_yn=False,
    )
    return c


@pytest.fixture
def mixture_complex():
    c = mpc.mixture.lte_from_names(
        ["SiO", "Si", "CO", "C"],
        x0=[0.5, 0, 0.5, 0],
        T=5000,
        P=101325,
        electrons_yn=False,
    )
    return c


LOW_T, MID_T, HIGH_T = 1000, 3000, 5000
LOW_P, MID_P, HIGH_P = 10132.5, 101325, 1013250
LOW_X0 = [0.1, 0, 0.9, 0]
MID_X0 = [0.5, 0, 0.5, 0]
HIGH_X0 = [0.9, 0, 0.1, 0]


def test_type(mixture_simple):
    assert isinstance(mixture_simple, mpc.mixture.LTEWithoutElectrons)
    assert isinstance(mixture_simple, mpc.mixture.LTE)


def test_no_electrons_in_species(mixture_simple):
    species_names = [sp.name for sp in mixture_simple.species]
    assert "e" not in species_names


def test_electrical_conductivity_is_zero(mixture_simple):
    assert mixture_simple.calculate_electrical_conductivity() == 0.0


@pytest.mark.parametrize(
    "T, P, result, tol",
    [
        (MID_T, MID_P, 0.11386602, 1e-7),
        (LOW_T, LOW_P, 0.03575511, 1e-7),
        (HIGH_T, LOW_P, 0.00535685, 1e-7),
        (LOW_T, HIGH_P, 3.57551082, 1e-7),
        (HIGH_T, HIGH_P, 0.54916274, 1e-7),
    ],
)
def test_density_simple(mixture_simple, T, P, result, tol):
    mixture_simple.T = T
    mixture_simple.P = P

    thisresult = mixture_simple.calculate_density()

    assert thisresult == pytest.approx(result, abs=tol)


@pytest.mark.parametrize(
    "x0, result, tol",
    [
        (LOW_X0, 0.07218760, 1e-7),
        (MID_X0, 0.08785933, 1e-7),
        (HIGH_X0, 0.10353106, 1e-7),
    ],
)
def test_density_complex(mixture_complex, x0, result, tol):
    mixture_complex.x0 = x0

    thisresult = mixture_complex.calculate_density()

    assert thisresult == pytest.approx(result, abs=tol)


@pytest.mark.parametrize(
    "T, P, result, tol",
    [
        (MID_T, MID_P, 3741.389, 1e-2),
        (LOW_T, LOW_P, 1143.126, 1e-2),
        (HIGH_T, LOW_P, 1742.367, 1e-2),
        (LOW_T, HIGH_P, 1143.126, 1e-2),
        (HIGH_T, HIGH_P, 2451.824, 1e-2),
    ],
)
def test_heat_capacity_simple(mixture_simple, T, P, result, tol):
    mixture_simple.T = T
    mixture_simple.P = P

    thisresult = mixture_simple.calculate_heat_capacity()

    assert thisresult == pytest.approx(result, abs=tol)


@pytest.mark.parametrize(
    "x0, result, tol",
    [
        (LOW_X0, 1254.924, 1e-2),
        (MID_X0, 1033.044, 1e-2),
        (HIGH_X0, 878.337, 1e-2),
    ],
)
def test_heat_capacity_complex(mixture_complex, x0, result, tol):
    mixture_complex.x0 = x0

    thisresult = mixture_complex.calculate_heat_capacity()

    assert thisresult == pytest.approx(result, abs=tol)


@pytest.mark.parametrize(
    "T, P, result, tol",
    [
        (MID_T, MID_P, 9.875993575438349e-05, 1e-9),
        (LOW_T, LOW_P, 4.8227790318552935e-05, 1e-9),
        (HIGH_T, LOW_P, 0.00014246337441957389, 1e-9),
        (LOW_T, HIGH_P, 4.8227790318779276e-05, 1e-9),
        (HIGH_T, HIGH_P, 0.00014230043490073697, 1e-9),
    ],
)
def test_viscosity_simple(mixture_simple, T, P, result, tol):
    mixture_simple.T = T
    mixture_simple.P = P

    thisresult = mixture_simple.calculate_viscosity()

    assert thisresult == pytest.approx(result, abs=tol)


@pytest.mark.parametrize(
    "x0, result, tol",
    [
        (LOW_X0, 0.00012896901780449265, 1e-9),
        (MID_X0, 0.0001270676526396539, 1e-9),
        (HIGH_X0, 0.00012509573253442156, 1e-9),
    ],
)
def test_viscosity_complex(mixture_complex, x0, result, tol):
    mixture_complex.x0 = x0

    thisresult = mixture_complex.calculate_viscosity()

    assert thisresult == pytest.approx(result, abs=tol)


@pytest.mark.parametrize(
    "T, P, result, tol",
    [
        (MID_T, MID_P, 0.6847354671450147, 1e-5),
        (LOW_T, LOW_P, 0.0598660164859746, 1e-7),
        (HIGH_T, LOW_P, 0.24523620414386532, 1e-5),
        (LOW_T, HIGH_P, 0.05986599277580009, 1e-7),
        (HIGH_T, HIGH_P, 0.4893523179272991, 1e-5),
    ],
)
def test_thermal_conductivity_simple(mixture_simple, T, P, result, tol):
    mixture_simple.T = T
    mixture_simple.P = P

    thisresult = mixture_simple.calculate_thermal_conductivity()

    assert thisresult == pytest.approx(result, abs=tol)


@pytest.mark.parametrize(
    "x0, result, tol",
    [
        (LOW_X0, 0.14210672622542259, 1e-5),
        (MID_X0, 0.12057663775431662, 1e-5),
        (HIGH_X0, 0.09470836096345119, 1e-5),
    ],
)
def test_thermal_conductivity_complex(mixture_complex, x0, result, tol):
    mixture_complex.x0 = x0

    thisresult = mixture_complex.calculate_thermal_conductivity()

    assert thisresult == pytest.approx(result, abs=tol)
