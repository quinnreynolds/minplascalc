"""Tests for tabulated Stark widths of spectral lines."""

import numpy as np
import pytest

import minplascalc as mpc
from minplascalc import functions_radiation as rad
from minplascalc import units as u

DENSITY = 1e23


def _oxygen_atom():
    """Load the oxygen atom without its own widths, so the estimate applies."""
    species = mpc.species.from_name("O")
    species.stark_widths = None
    return species


def _entry(species, line=0, temperatures=(10000,), widths=(2e-10,)):
    """Make Stark width data for one emission line of a species."""
    wavelength, _, upper_energy = species.emission_lines[line]
    return {
        "wavelength": wavelength,
        "upper_energy": upper_energy,
        "electron_density": DENSITY,
        "temperatures": list(temperatures),
        "widths": list(widths),
    }


def _hwhm(species, T=10000, electron_density=DENSITY):
    radii = np.ones(len(species.emission_lines))
    return rad._line_stark_hwhm(species, T, electron_density, radii)


def _expected_hwhm(species, line, width):
    """Convert a full width in m to a half width in Hz."""
    wavelength = species.emission_lines[line][0]
    return u.c * width / wavelength**2 / 2


def test_tabulated_width_replaces_the_estimate_for_its_line_only():
    species = _oxygen_atom()
    estimate = _hwhm(species)

    species.stark_widths = [_entry(species, line=3)]
    hwhm = _hwhm(species)

    # An entry belongs to every component of the line within the matching
    # tolerance, which may be more than the one it was made from.
    matched = rad._match_stark_widths(species)[0][0]
    assert 3 in matched
    for line in matched:
        assert hwhm[line] == pytest.approx(
            _expected_hwhm(species, line, 2e-10)
        )
    others = np.setdiff1d(np.arange(hwhm.size), matched)
    assert np.array_equal(hwhm[others], estimate[others])


def test_width_is_proportional_to_electron_density():
    species = _oxygen_atom()
    species.stark_widths = [_entry(species)]

    hwhm = _hwhm(species, electron_density=3 * DENSITY)

    assert hwhm[0] == pytest.approx(_expected_hwhm(species, 0, 6e-10))


@pytest.mark.parametrize(
    "T, width",
    [
        # Held at the end values outside the table.
        (1000, 2e-10),
        (40000, 1e-10),
        # Interpolated on logarithmic scales: halfway between 5000 K and
        # 20000 K gives the geometric mean.
        (10000, np.sqrt(2) * 1e-10),
    ],
)
def test_width_depends_on_temperature(T, width):
    species = _oxygen_atom()
    species.stark_widths = [
        _entry(species, temperatures=(5000, 20000), widths=(2e-10, 1e-10))
    ]

    hwhm = _hwhm(species, T=T)

    assert hwhm[0] == pytest.approx(_expected_hwhm(species, 0, width))


def test_values_rounded_to_six_figures_still_match():
    species = _oxygen_atom()
    entry = _entry(species)
    for key in ("wavelength", "upper_energy"):
        entry[key] = float(f"{entry[key]:.6g}")
    species.stark_widths = [entry]

    assert _hwhm(species)[0] == pytest.approx(
        _expected_hwhm(species, 0, 2e-10)
    )


@pytest.mark.parametrize("key", ["wavelength", "upper_energy"])
def test_entry_that_matches_no_line_is_an_error(key):
    species = _oxygen_atom()
    entry = _entry(species)
    entry[key] *= 1.001
    species.stark_widths = [entry]

    with pytest.raises(ValueError, match="matches no emission line"):
        _hwhm(species)


@pytest.mark.parametrize(
    "temperatures, widths",
    [
        ((), ()),
        ((5000, 10000), (1e-10,)),
        ((10000, 5000), (1e-10, 2e-10)),
        ((10000,), (0,)),
    ],
)
def test_invalid_table_is_an_error(temperatures, widths):
    species = _oxygen_atom()
    species.stark_widths = [
        _entry(species, temperatures=temperatures, widths=widths)
    ]

    with pytest.raises(ValueError, match="positive width"):
        _hwhm(species)


def test_replacing_the_data_takes_effect():
    species = _oxygen_atom()
    species.stark_widths = [_entry(species)]
    first = _hwhm(species)[0]

    species.stark_widths = [_entry(species, widths=(4e-10,))]

    assert _hwhm(species)[0] == pytest.approx(2 * first)


def test_tabulated_widths_reach_the_spectrum():
    mixture = mpc.mixture.lte_from_names(["O", "O+"], [1, 0], 12000, 101325)
    oxygen = mixture.species[0]
    oxygen.stark_widths = None
    before = rad._spectral_lines(mixture).lorentz_hwhm

    oxygen.stark_widths = [_entry(oxygen, widths=(5e-9,))]
    after = rad._spectral_lines(mixture).lorentz_hwhm

    changed = np.flatnonzero(~np.isclose(after, before, rtol=1e-12))
    assert changed.size >= 1
    assert np.array_equal(
        changed, np.sort(rad._match_stark_widths(oxygen)[0][0])
    )
    assert np.all(after[changed] > before[changed])


def test_widths_are_saved_in_species_files(tmp_path):
    species = _oxygen_atom()
    species.stark_widths = [_entry(species)]
    species.to_file(tmp_path / "with.json")
    _oxygen_atom().to_file(tmp_path / "without.json")

    loaded = mpc.species.from_file(tmp_path / "with.json")

    assert loaded.stark_widths == species.stark_widths
    assert '"stark_widths"' not in (tmp_path / "without.json").read_text()
