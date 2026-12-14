import json
import shutil

import pytest

import minplascalc as mpc

BUNDLED_FILES = sorted(mpc.species.SPECIES_PATH.glob("*.json"))
BUNDLED_NAMES = sorted(
    json.loads(p.read_text())["name"] for p in BUNDLED_FILES
)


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


@pytest.mark.parametrize(
    "name, filename",
    [
        ("O", "_o.json"),
        ("O2-", "_o2-.json"),
        ("Si++", "_si++.json"),
        ("SiO+", "_si_o+.json"),
        ("Co", "_co.json"),
        ("CO", "_c_o.json"),
        ("Co+", "_co+.json"),
        ("CO+", "_c_o+.json"),
    ],
)
def test_species_filename(name, filename):
    assert mpc.species.species_filename(name) == filename


@pytest.mark.parametrize("name", ["Co", "CO", "Hf", "HF", "Ho", "HO", "NO"])
def test_species_filename_is_lower_case_and_reversible(name):
    filename = mpc.species.species_filename(name)
    stem = filename.removesuffix(".json")

    assert filename == filename.lower()

    # Undo the escape: "_x" -> "X".
    decoded = "".join(
        part[0].upper() + part[1:] if i else part
        for i, part in enumerate(stem.split("_"))
    )
    assert decoded == name


def test_species_filenames_differing_only_in_case_are_distinct():
    names = ["Co", "CO", "Co+", "CO+", "Hf", "HF"]
    filenames = [mpc.species.species_filename(n).lower() for n in names]

    assert len(set(filenames)) == len(names)


def test_bundled_species_not_empty():
    assert BUNDLED_FILES


@pytest.mark.parametrize("path", BUNDLED_FILES, ids=lambda p: p.name)
def test_bundled_filename_follows_convention(path):
    name = json.loads(path.read_text())["name"]

    assert path.name == mpc.species.species_filename(name)


@pytest.mark.parametrize("name", BUNDLED_NAMES)
def test_bundled_species_loads_by_name(name):
    assert mpc.species.from_name(name).name == name


def test_from_name_missing_species():
    with pytest.raises(FileNotFoundError):
        mpc.species.from_name("NotASpecies")


@pytest.mark.parametrize("name", ["co", "o", "SIO"])
def test_from_name_wrong_case_is_not_found(name):
    # Names are case-sensitive on every file system: the wrong case must never
    # find another species' file (e.g. "Co" must not return "CO").
    with pytest.raises(FileNotFoundError):
        mpc.species.from_name(name)


def test_from_name_rejects_file_holding_another_species(tmp_path, monkeypatch):
    shutil.copy(
        mpc.species.SPECIES_PATH / mpc.species.species_filename("CO"),
        tmp_path / mpc.species.species_filename("Co"),
    )
    monkeypatch.setattr(mpc.species, "SPECIES_PATH", tmp_path)

    with pytest.raises(ValueError, match="'CO', not 'Co'"):
        mpc.species.from_name("Co")


def test_species_differing_only_in_case_coexist(tmp_path, monkeypatch):
    # Cobalt next to carbon monoxide in one directory. This works on
    # case-insensitive file systems too, because the file names differ.
    co = mpc.species.SPECIES_PATH / mpc.species.species_filename("CO")
    shutil.copy(co, tmp_path / co.name)

    # A stand-in monatomic "Co", built from the data of oxygen.
    oxygen = mpc.species.SPECIES_PATH / mpc.species.species_filename("O")
    data = json.loads(oxygen.read_text())
    data.update(name="Co", stoichiometry={"Co": 1})
    (tmp_path / mpc.species.species_filename("Co")).write_text(
        json.dumps(data)
    )
    assert len(list(tmp_path.iterdir())) == 2

    monkeypatch.setattr(mpc.species, "SPECIES_PATH", tmp_path)

    assert mpc.species.from_name("CO").name == "CO"
    assert mpc.species.from_name("Co").name == "Co"


def test_to_file_default_name_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    species = mpc.species.from_name("SiO+")

    species.to_file()

    saved = tmp_path / "_si_o+.json"
    assert saved.exists()
    assert mpc.species.from_file(str(saved)).name == "SiO+"
