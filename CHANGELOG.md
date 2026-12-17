# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `functions_transport.electron_cross_section_chernyi(polarisability, dipole_moment)`, a utility which estimates the electron-neutral momentum
  transfer cross section of a species with no measured or calculated data, using
  the polarisation and dipole models of Chernyi et al. It returns a table for
  the `electron_cross_section` of a species file.
- Electron-neutral cross sections with several terms: `electron_cross_section` in
  species files may now be a list of `1 + 3n` parameters, a constant plus `n`
  terms of the form `D2 k^D3 exp(-D4 k^2)`. Files with a float or four
  parameters are unchanged.
- Spectral absorption and emission coefficients:
  `LTE.calculate_absorption_coefficient(wavelengths)` and
  `LTE.calculate_spectral_emission_coefficient(wavelengths)`. Lines have Voigt
  profiles with Doppler, natural, resonance, van der Waals and electron impact
  (Stark) broadening; the pressure broadening widths are estimates.
- Net emission coefficient, which accounts for self-absorption in plasma of a
  given radius: `LTE.calculate_net_emission_coefficient(radius)`.
- Emission and absorption coefficients of frequency bands, for radiation
  transport models:
  `LTE.calculate_band_coefficients(frequency_edges, path_length)`.
- Rosseland mean absorption coefficient of frequency bands, for optically thick
  media: `LTE.calculate_rosseland_mean_absorption(frequency_edges)`.
- Continuum radiation in the spectral coefficients: photoionisation and
  recombination with hydrogen-like cross sections, and free-free radiation near
  ions and neutrals. Pass `continuum=False` for the lines alone.
- Optional photoionisation cross sections for atoms and ions
  (`photoionisation_cross_sections` in species files), used for continuum
  radiation in place of the hydrogen-like estimate.
- Optional electron impact (Stark) widths for the spectral lines of atoms and
  ions (`stark_widths` in species files), used in place of the estimate.
- A `line_threshold` argument for the net emission, band and Rosseland
  calculations, and for the spectra at chosen wavelengths. Spectral lines
  weaker than this share of the total emission or absorption of the mixture are
  left out. The default of 1e-9 for the net emission, band and Rosseland
  calculations makes them much faster with long line lists, at a cost of less
  than 0.05 % in tests with oxygen; pass `line_threshold=0` to keep every line.
  Spectra at chosen wavelengths keep every line unless asked.
- Optional absorption cross sections for molecules
  (`absorption_cross_sections` in species files), tabulated against
  wavelength and temperature, so that molecular bands and photo-absorption are
  included in the radiation calculations.

### Changed

- `calculate_total_emission_coefficient()` now includes continuum radiation
  and molecular cross sections, so it equals
  `calculate_net_emission_coefficient(0)`. Pass `continuum=False` to leave the
  continuum out, which for species without cross section tables gives the
  previous result.

### Fixed

- Correct documentation of the total emission coefficient: its units are
  W/m^3/sr, and both it and the emission line data use the energy of the upper
  level.

## [1.1.2] - 2026-12-14

### Added

- `functions_transport.n_effective_electrons_molecular(nbond, nnonbond)`, the
  effective number of electrons of a molecule from eq. 8 of Cambi et al.
  (1991). The existing `n_effective_electrons(nint, nout)` (eq. 6) is for
  atoms only; it now also returns `nout` for atoms with no inner electrons
  rather than dividing by zero.
- `species.species_filename(name)`, which gives the file name under which a
  species is stored in the database.

### Changed

- Species data files are now named so that species whose names differ only in
  case, such as `Co` (cobalt) and `CO` (carbon monoxide), no longer share a
  file name on case-insensitive file systems (#108). Each upper case letter
  in the name is written as an underscore and the lower case letter, so `CO`
  is stored as `_c_o.json` and `Co` as `_co.json`. The bundled files are
  renamed, and `species.from_name()` and the default file name of
  `Species.to_file()` use the new names. Species names themselves are
  unchanged. Species files that are added to the database folder by hand must
  be renamed to match; `species.from_file()` accepts any path and is
  unaffected.

### Fixed

- The `effective_electrons` of the neutral molecules O2, CO and SiO in the
  species database were calculated with eq. 6 of Cambi et al. (1991), which is
  for atoms, instead of eq. 8, which is for molecules (#107). They are now
  9.333 (O2), 7.6 (CO) and 7.6 (SiO; outside the light-atom scope of the
  paper, taken to have the same valence electrons and bonding as CO). With
  these values the long-range constants of Table VIII of the paper are
  reproduced to within 0.2%. Viscosity and thermal conductivity of mixtures
  containing these species change by up to about 3%, mostly at low
  temperature where neutral molecules dominate. Custom species files with
  molecular `effective_electrons` calculated from eq. 6 should be updated.
- `species.from_name()` now raises `ValueError` if the data file it finds holds
  a species with a different name than requested, rather than silently
  returning the wrong species (#108).

## [1.1.1] - 2026-09-07

### Fixed

- Recover log-equilibrium stalls near electronic energy cutoffs by solving
  adjacent discrete branches and validating roots against the original model.
  The hard cutoff and equilibrium tolerance are unchanged; unresolved local
  gaps raise `CutoffConvergenceError` with state and search diagnostics.
- Preserve the input temperature when equilibrium continuation fails, and
  bypass cutoff gaps at unrequested bootstrap or intermediate temperatures.
- Handle equilibrium branch selection for mixtures without electronic levels.

## [1.1.0] - 2026-09-01

### Added

- Added support for LTE mixtures without electrons ([#90](https://github.com/quinnreynolds/minplascalc/pull/90)).
- Added a development-only symbolic derivation and randomized cross-check of
  Devoto's A3--A22 collision-bracket matrices, plus regressions for the reported
  Si-C-O thermal-conductivity outliers
  ([#101](https://github.com/quinnreynolds/minplascalc/pull/101)).
- Added ascending and descending temperature-sweep regression coverage
  ([#95](https://github.com/quinnreynolds/minplascalc/pull/95)).

### Changed

- Optimised the transport and composition paths by sharing collision integrals,
  vectorising electronic and emission sums, and using analytical collision
  recursion derivatives ([#93](https://github.com/quinnreynolds/minplascalc/pull/93)).
- Consolidated equilibrium-derived state and shared transport intermediates,
  including compiled collision-pair evaluation
  ([#102](https://github.com/quinnreynolds/minplascalc/pull/102)).
- Replaced finite-difference composition and enthalpy temperature derivatives
  with analytical equilibrium tangents
  ([#103](https://github.com/quinnreynolds/minplascalc/pull/103)).
- Replaced the default LTE composition solve with the coupled log-particle
  formulation, retaining the particle-number solver as a regression oracle and
  fallback for zero conserved-element totals
  ([#104](https://github.com/quinnreynolds/minplascalc/pull/104)).

### Fixed

- Corrected the misplaced parentheses in the Devoto A11 and A16
  $\\overline Q^{(2,2)}$ coefficients. Conductivity reference values change as
  a result ([#101](https://github.com/quinnreynolds/minplascalc/pull/101)).
- Corrected electronic-level summation so qualifying levels are not skipped
  when input data are not strictly energy-sorted
  ([#93](https://github.com/quinnreynolds/minplascalc/pull/93)).

## [1.0.2] - 2025-05-09

### Added

- Added `CITATION.cff` and updated the bibliography
  ([#84](https://github.com/quinnreynolds/minplascalc/pull/84)).

### Changed

- Renamed `energylevels` to `energy_levels`
  ([#80](https://github.com/quinnreynolds/minplascalc/pull/80)).
- Moved the package to the `src` layout
  ([#81](https://github.com/quinnreynolds/minplascalc/pull/81)).
- Added Numba and optimised the Devoto `q` and `qhat` calculations
  ([#83](https://github.com/quinnreynolds/minplascalc/pull/83)).

## [1.0.1] - 2025-03-20

### Fixed

- `pip install minplascalc` was not working for version 0.7.0 and 1.0.0.
  Update the `[tool.hatch.build.targets.sdist]` section in `pyproject.toml` and move data back into the package ([#73](https://github.com/quinnreynolds/minplascalc/issues/73)).

## [1.0.0] - 2025-03-18

### Added

- NumPy docstring for every functions ([#66](https://github.com/quinnreynolds/minplascalc/issues/66)).
- Documentation workflow, build on top of NumPy docstring ([#66](https://github.com/quinnreynolds/minplascalc/issues/66)).
- Comments almost everywhere to clarify the code ([#66](https://github.com/quinnreynolds/minplascalc/issues/66)).
- Typing of functions/variable (although it is optional in Python, it helps when coding) ([#66](https://github.com/quinnreynolds/minplascalc/issues/66)).
- New Github Action `on-push.yaml`, which check the code quality, run the tests and build the documentation ([#66](https://github.com/quinnreynolds/minplascalc/issues/66)).
- Commands in the `justfile` and show how to use them in `README.rst` ([#72](https://github.com/quinnreynolds/minplascalc/issues/72)).
- New Github Action `test-cov.yaml`, which run test coverage ([#72](https://github.com/quinnreynolds/minplascalc/issues/72)).

### Changed

- Move and transform notebooks into proper Python examples (in the `./examples` folder) ([#66](https://github.com/quinnreynolds/minplascalc/issues/66)).
- Update variable names to be more easily readable ([#66](https://github.com/quinnreynolds/minplascalc/issues/66)).
- Move tests from `./test/unit` to `./tests` (and all tests are passing) ([#66](https://github.com/quinnreynolds/minplascalc/issues/66)).
- Move data from `./minplascalc/species` to `./data/species` ([#66](https://github.com/quinnreynolds/minplascalc/issues/66)).
- **Breaking change -->** Update function names to respect PEP8 convention ([#72](https://github.com/quinnreynolds/minplascalc/issues/72)).
- Update installation procedure in `README.rst` ([#72](https://github.com/quinnreynolds/minplascalc/issues/72)).
- Move reference that where in `README.rst` towards the documentation bibliography (in `./docs/references/_bibliography.rst`) ([#72](https://github.com/quinnreynolds/minplascalc/issues/72)).

### Fixed

## [0.7.0] - 2025-03-05

### Added

- Support for uv for package management ([#65](https://github.com/quinnreynolds/minplascalc/issues/65)).
- pre-commit and ruff, with minimal configuration ([#55](https://github.com/quinnreynolds/minplascalc/issues/61)).

### Changed

### Fixed

- Small errors/miscopies in Devoto1966 q matrix expression ([#61](https://github.com/quinnreynolds/minplascalc/issues/61)).
