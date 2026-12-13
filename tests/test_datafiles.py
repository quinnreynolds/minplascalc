import shutil

import pytest

import minplascalc as mpc

BUNDLED_NAMES = sorted(p.stem for p in mpc.species.SPECIES_PATH.glob("*.json"))


def test_build_monatomic_species_json():
    result = mpc.species.from_name("O+")

    assert result.stoichiometry == {"O": 1}
    assert result.charge_number == 1
    assert result.sources is not None


def test_build_diatomic_species_json():
    result = mpc.species.from_name("CO")

    assert result.stoichiometry == {"C": 1, "O": 1}
    assert result.charge_number == 0
    assert result.sources is not None


@pytest.mark.parametrize("name", BUNDLED_NAMES)
def test_bundled_species_name_matches_filename(name):
    assert mpc.species.from_name(name).name == name


def test_from_name_missing_species():
    with pytest.raises(FileNotFoundError):
        mpc.species.from_name("NotASpecies")


def test_from_name_rejects_file_holding_another_species(tmp_path, monkeypatch):
    # The state left by a case-insensitive file system when cobalt "Co" is
    # copied over, or onto, carbon monoxide "CO": the file called Co.json
    # holds CO.
    shutil.copy(
        mpc.species.SPECIES_PATH / "CO.json",
        tmp_path / "Co.json",
    )
    monkeypatch.setattr(mpc.species, "SPECIES_PATH", tmp_path)

    with pytest.raises(ValueError, match="'CO', not 'Co'"):
        mpc.species.from_name("Co")


def test_from_name_wrong_case_never_returns_another_species():
    # On a case-insensitive file system "co" finds CO.json, which must be
    # refused; on a case-sensitive one there is no such file at all.
    if not (mpc.species.SPECIES_PATH / "co.json").exists():
        with pytest.raises(FileNotFoundError):
            mpc.species.from_name("co")
    else:
        with pytest.raises(ValueError, match="'CO', not 'co'"):
            mpc.species.from_name("co")
