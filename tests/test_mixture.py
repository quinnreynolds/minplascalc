import numpy as np
import pytest

import minplascalc as mpc


@pytest.fixture
def mixture_simple():
    c = mpc.mixture.lte_from_names(
        ["O2", "O2+", "O", "O-", "O+", "O++"],
        x0=[1, 0, 0, 0, 0, 0],
        T=1000,
        P=101325,
    )
    return c


@pytest.fixture
def mixture_complex():
    c = mpc.mixture.lte_from_names(
        [
            "O2",
            "O2+",
            "O",
            "O+",
            "O++",
            "CO",
            "CO+",
            "C",
            "C+",
            "C++",
            "SiO",
            "SiO+",
            "Si",
            "Si+",
            "Si++",
        ],
        x0=[0, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0],
        T=10000,
        P=101325,
    )
    return c


LOW_T, MID_T, HIGH_T = 1000, 10000, 25000
LOW_P, MID_P, HIGH_P = 10132.5, 101325, 1013250
LOW_X0 = [0, 0, 0, 0, 0, 0.1, 0, 0, 0, 0, 0.9, 0, 0, 0, 0]
MID_X0 = [0, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0.5, 0, 0, 0, 0]
HIGH_X0 = [0, 0, 0, 0, 0, 0.9, 0, 0, 0, 0, 0.1, 0, 0, 0, 0]


@pytest.mark.parametrize(
    "fixture_name,T",
    [
        ("mixture_simple", 2000.0),
        ("mixture_simple", 12000.0),
        ("mixture_simple", 25000.0),
        ("mixture_complex", 2000.0),
        ("mixture_complex", 12000.0),
        ("mixture_complex", 25000.0),
    ],
)
def test_piecewise_composition_temperature_derivative(
    request, fixture_name, T
):
    mixture = request.getfixturevalue(fixture_name)
    mixture.T = T
    mixture.calculate_composition()
    analytical = mixture.calculate_composition_temperature_derivative()

    relative_step = 0.001
    with mixture._at_temperature(T * (1 + relative_step)):
        high = mixture.calculate_composition()
        high /= high.sum()
    with mixture._at_temperature(T * (1 - relative_step)):
        low = mixture.calculate_composition()
        low /= low.sum()
    finite_difference = (high - low) / (2 * relative_step * T)

    scaled_error = np.linalg.norm(T * (analytical - finite_difference))
    scaled_reference = np.linalg.norm(T * finite_difference)
    assert scaled_error <= 3e-4 * scaled_reference + 1e-9
    assert analytical.sum() == pytest.approx(0.0, abs=1e-18)


def test_electron_free_composition_temperature_derivative():
    mixture = mpc.mixture.lte_from_names(
        ["O2", "O"],
        x0=[1, 0],
        T=12000.0,
        P=101325.0,
        electrons_yn=False,
    )
    analytical = mixture.calculate_composition_temperature_derivative()
    relative_step = 0.001
    with mixture._at_temperature(mixture.T * (1 + relative_step)):
        high = mixture.calculate_composition()
        high /= high.sum()
    with mixture._at_temperature(mixture.T * (1 - relative_step)):
        low = mixture.calculate_composition()
        low /= low.sum()
    finite_difference = (high - low) / (2 * relative_step * mixture.T)

    assert analytical == pytest.approx(finite_difference, rel=2e-5)


@pytest.mark.parametrize(
    "T, P, result, tol",
    [
        (MID_T, MID_P, 0.01911387, 1e-7),
        (LOW_T, LOW_P, 0.03899566, 1e-7),
        (HIGH_T, LOW_P, 0.00035649, 1e-7),
        (LOW_T, HIGH_P, 3.89956582, 1e-7),
        (HIGH_T, HIGH_P, 0.04029066, 1e-7),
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
        (LOW_X0, 0.02059247, 1e-7),
        (MID_X0, 0.01871703, 1e-7),
        (HIGH_X0, 0.01667914, 1e-7),
    ],
)
def test_density_complex(mixture_complex, x0, result, tol):
    mixture_complex.x0 = x0

    thisresult = mixture_complex.calculate_density()

    assert thisresult == pytest.approx(result, abs=tol)


@pytest.mark.parametrize(
    "T, P, result, tol",
    [
        (MID_T, MID_P, 3249.076, 1e-2),
        (LOW_T, LOW_P, 1081.252, 1e-2),
        (HIGH_T, LOW_P, 27606.856, 1e-1),
        (LOW_T, HIGH_P, 1081.252, 1e-2),
        (HIGH_T, HIGH_P, 7297.637, 1e-2),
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
        (LOW_X0, 6027.161, 1e-2),
        (MID_X0, 5503.912, 1e-2),
        (HIGH_X0, 6061.862, 1e-2),
    ],
)
def test_heat_capacity_complex(mixture_complex, x0, result, tol):
    mixture_complex.x0 = x0

    thisresult = mixture_complex.calculate_heat_capacity()

    assert thisresult == pytest.approx(result, abs=tol)


@pytest.mark.parametrize("fixture_name", ["mixture_simple", "mixture_complex"])
def test_heat_capacity_is_analytical_temperature_derivative(
    request, fixture_name
):
    mixture = request.getfixturevalue(fixture_name)
    mixture.T = 12000.0
    analytical = mixture.calculate_heat_capacity(rel_delta_T=0.1)
    assert mixture.calculate_heat_capacity(rel_delta_T=1e-8) == analytical

    relative_step = 1e-5
    with mixture._at_temperature(mixture.T * (1 - relative_step)):
        enthalpy_low = mixture.calculate_enthalpy()
    with mixture._at_temperature(mixture.T * (1 + relative_step)):
        enthalpy_high = mixture.calculate_enthalpy()
    finite_difference = (enthalpy_high - enthalpy_low) / (
        2 * relative_step * mixture.T
    )
    assert analytical == pytest.approx(finite_difference, rel=2e-8)


@pytest.mark.parametrize(
    "T, P, result, tol",
    [
        (MID_T, MID_P, 0.0002602902796538618, 1e-8),
        (LOW_T, LOW_P, 5.382382467718669e-05, 1e-9),
        (HIGH_T, LOW_P, 9.853297115120749e-06, 1e-10),
        (LOW_T, HIGH_P, 5.382382467869303e-05, 1e-9),
        (HIGH_T, HIGH_P, 3.9593982564025766e-05, 1e-9),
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
        (LOW_X0, 0.00012428501358448217, 1e-8),
        (MID_X0, 0.0001570209530698812, 1e-8),
        (HIGH_X0, 0.00018763303776891667, 1e-8),
    ],
)
def test_viscosity_complex(mixture_complex, x0, result, tol):
    mixture_complex.x0 = x0

    thisresult = mixture_complex.calculate_viscosity()

    assert thisresult == pytest.approx(result, abs=tol)


@pytest.mark.parametrize(
    "T, P, result, tol",
    [
        (MID_T, MID_P, 1.8634904845417564, 1e-5),
        (LOW_T, LOW_P, 0.052654540303602615, 1e-7),
        (HIGH_T, LOW_P, 5.469137920462019, 1e-5),
        (LOW_T, HIGH_P, 0.052654508820781765, 1e-7),
        (HIGH_T, HIGH_P, 8.033800595106921, 1e-5),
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
        (LOW_X0, 2.121988337276472, 1e-5),
        (MID_X0, 2.3012089447788275, 1e-5),
        (HIGH_X0, 2.3649545232813676, 1e-5),
    ],
)
def test_thermal_conductivity_complex(mixture_complex, x0, result, tol):
    mixture_complex.x0 = x0

    thisresult = mixture_complex.calculate_thermal_conductivity()

    assert thisresult == pytest.approx(result, abs=tol)


def test_thermal_conductivity_is_temperature_step_independent(
    mixture_complex,
):
    mixture_complex.T = 20862.0
    wide_step = mixture_complex.calculate_thermal_conductivity(rel_delta_T=0.1)
    narrow_step = mixture_complex.calculate_thermal_conductivity(
        rel_delta_T=1e-8
    )

    assert np.isfinite(wide_step)
    assert wide_step > 0
    assert narrow_step == wide_step


@pytest.mark.parametrize(
    "T, P, result, tol",
    [
        (MID_T, MID_P, 2829.5967927081674, 1e-2),
        (HIGH_T, LOW_P, 9197.605229908637, 1e-2),
        (HIGH_T, HIGH_P, 18243.149083914115, 1e-2),
    ],
)
def test_electrical_conductivity_simple(mixture_simple, T, P, result, tol):
    mixture_simple.T = T
    mixture_simple.P = P

    thisresult = mixture_simple.calculate_electrical_conductivity()

    assert thisresult == pytest.approx(result, abs=tol)


@pytest.mark.parametrize(
    "x0, result, tol",
    [
        (LOW_X0, 4825.4511327845585, 1e-2),
        (MID_X0, 4495.829500362701, 1e-2),
        (HIGH_X0, 3833.350913093008, 1e-2),
    ],
)
def test_electrical_conductivity_complex(mixture_complex, x0, result, tol):
    mixture_complex.x0 = x0

    thisresult = mixture_complex.calculate_electrical_conductivity()
    assert thisresult == pytest.approx(result, abs=tol)


@pytest.mark.parametrize(
    "T, P, result, tol",
    [
        (MID_T, MID_P, 394342973.76291555, 1e3),
        (HIGH_T, LOW_P, 5206238358.085823, 1e3),
        (HIGH_T, HIGH_P, 730601669442.7545, 1e3),
    ],
)
def test_emission_coefficient_simple(mixture_simple, T, P, result, tol):
    mixture_simple.T = T
    mixture_simple.P = P

    thisresult = mixture_simple.calculate_total_emission_coefficient(
        continuum=False
    )
    assert thisresult == pytest.approx(result, abs=tol)


@pytest.mark.parametrize(
    "x0, result, tol",
    [
        (LOW_X0, 17598002845.60168, 1e3),
        (MID_X0, 10516912922.750097, 1e3),
        (HIGH_X0, 4439889723.243538, 1e3),
    ],
)
def test_emission_coefficient_complex(mixture_complex, x0, result, tol):
    mixture_complex.x0 = x0

    thisresult = mixture_complex.calculate_total_emission_coefficient(
        continuum=False
    )

    assert thisresult == pytest.approx(result, abs=tol)


def test_species_setter_exception(mixture_simple):
    with pytest.raises(TypeError):
        mixture_simple.species = [
            mpc.species.from_name(sp) for sp in ["O", "O+"]
        ]


def test_species_item_exception(mixture_simple):
    with pytest.raises(TypeError):
        mixture_simple.species[0] = mpc.species.from_name("O")


def test_x0_item_exception(mixture_simple):
    with pytest.raises(TypeError):
        mixture_simple.x0[0] = 0.5
