# Data sources

`minplascalc` ships with a small demonstration set of species data for selected
species of carbon, oxygen and silicon. It exists so that the examples and unit
tests in this repository can run. It is not a copy of, or a substitute for, any
of the databases listed here. If you need data for your own work, please obtain
it from the original providers.

The demonstration species are C, C+, C++, O, O+, O++, O-, Si, Si+, Si++, CO,
CO+, O2, O2+, O2-, SiO and SiO+. Their data files are in
`src/minplascalc/data/species/`, and each file records its own sources in its
`sources` field.

## Licensing

The `minplascalc` source code is released under the GNU General Public License
v3 (see [LICENSE](LICENSE)).

Data obtained from the third parties listed below are **not relicensed by this
project**. Any rights in those data remain with their original authors or
providers, and their own terms apply. If you plan to redistribute these data,
please check the terms of each provider.

If you publish results that rely on these data, please cite the original
sources as well as `minplascalc`.

## Databases

### NIST Standard Reference Data

NIST Standard Reference Data are copyright by the U.S. Secretary of Commerce on
behalf of the United States of America. All rights reserved. See NIST's
[copyright and licensing statements](https://www.nist.gov/open/copyright-fair-use-and-licensing-statements-srd-data-software-and-technical-series-publications).

| Database | Data used here | Citation |
|---|---|---|
| Atomic Spectra Database (SRD 78) | Energy levels and ionisation energies of C, C+, C++, O, O+, O++, Si, Si+ and Si++ | A. Kramida, Yu. Ralchenko, J. Reader and NIST ASD Team, NIST Atomic Spectra Database, <https://doi.org/10.18434/T4W30F> |
| Chemistry WebBook (SRD 69) | Spectroscopic constants and ion energetics of diatomic species | NIST Chemistry WebBook, NIST Standard Reference Database Number 69, <https://doi.org/10.18434/T4D303> |
| NIST-JANAF Thermochemical Tables (SRD 13) | Formation enthalpies at 0 K, from which the dissociation energies of CO, O2 and SiO are derived | M. W. Chase Jr., NIST-JANAF Thermochemical Tables, J. Phys. Chem. Ref. Data Monograph 9 (1998), <https://doi.org/10.18434/T42S31> |
| Computational Chemistry Comparison and Benchmark Database (SRD 101, Release 22) | Molecular polarisabilities, the dipole moment of SiO, and spectroscopic constants of CO+ | R. D. Johnson III (ed.), NIST Computational Chemistry Comparison and Benchmark Database, <https://doi.org/10.18434/T47C7Z> |

Atomic masses are calculated from NIST Physical Measurement Laboratory,
[Atomic Weights and Isotopic Compositions](https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl).

The tutorials also use two small example exports from the Atomic Spectra
Database for O+ (in `src/minplascalc/data/demo/nist/`), and screenshots of the
NIST web interfaces (in `data/demo/img/`) to show how data can be obtained.

### Kurucz atomic line data

- **Provider:** R. L. Kurucz, Center for Astrophysics | Harvard & Smithsonian,
  <http://kurucz.harvard.edu/>
- **Data used here:** Emission lines of C, C+, C++, O, O+, O++, Si, Si+ and Si++,
  from the files `gf0600.all`, `gf0601.all`, `gf0602.pos`, `gf0800.all`,
  `gf0801.all`, `gf0802.all`, `gf1400.all`, `gf1401.all` and `gf1402.all`.
- **Changes made:** Lines with an upper level above the ionisation energy are
  left out. Values are converted to SI units and the `minplascalc` file format.
- **Terms:** The provider's website offers public access to the data. We are not
  aware of a published data licence.

### TOPbase (The Opacity Project)

- **Provider:** <https://tiptopbase.obspm.fr/topbase>
- **Data used here:** Photoionisation cross sections for low-lying states of
  C, C+, C++, O, O+, O++, Si, Si+ and Si++.
- **Changes made:** A subset of states is used. Cross sections are averaged over
  photon energy bins to reduce their size, and converted to SI units.
- **Citations:**
  - W. Cunto and C. Mendoza, Rev. Mexicana Astron. Astrofis. 23, 107 (1992).
  - W. Cunto, C. Mendoza, F. Ochsenbein and C. J. Zeippen, Astron. Astrophys.
    275, L5 (1993).
  - The Opacity Project Team, The Opacity Project, Vol. 1, Institute of Physics
    Publishing, Bristol (1995).
- **Terms:** We are not aware of a published data licence.

### STARK-B

- **Provider:** S. Sahal-Bréchot, M. S. Dimitrijević, N. Moreau and
  collaborators, Observatoire de Paris and Astronomical Observatory of Belgrade,
  <https://stark-b.obspm.fr/>
- **Data used here:** Electron impact broadening widths for selected lines of
  C+, C++, O, O+, O++, Si and Si+. The underlying calculations are published in
  refereed papers, which are referenced in the STARK-B tables.
- **Changes made:** Electron widths only, at a single electron density per
  species. Widths given for a multiplet are converted to its individual lines.
  Values are converted to SI units.
- **Terms:** We are not aware of a published data licence. The provider's
  website carries an "All Rights Reserved" notice.

### LXCat

No tabulated LXCat data are redistributed in this repository. The elastic
electron collision cross sections of C, O, O2 and CO are represented by the
coefficients of an analytical fit made by the `minplascalc` authors to data
retrieved from [LXCat](https://www.lxcat.net) on 10 July 2024, from these
databases:

| Species | LXCat database |
|---|---|
| C | BSR |
| O | IAA |
| O2 | Biagi |
| CO | IST-Lisbon |

## Values from the literature

Individual values, mainly polarisabilities and molecular constants, are taken
from the following publications.

- T. Gould and T. Bučko, C6 coefficients and dipole polarizabilities for all
  atoms and many ions in rows 1-6 of the periodic table,
  [arXiv:1604.02751](https://arxiv.org/abs/1604.02751) (2016), and its
  supporting information.
- P. Schwerdtfeger and J. K. Nagle, 2018 Table of static dipole polarizabilities
  of the neutral elements in the periodic table, Mol. Phys. (2019),
  <https://doi.org/10.1080/00268976.2018.1535143> (values from the update of
  16 November 2020).
- J. Mitroy, M. S. Safronova and C. W. Clark, Theory and applications of atomic
  and ionic polarizabilities, J. Phys. B 43, 202001 (2010),
  [arXiv:1004.3567](https://arxiv.org/abs/1004.3567).
- T. N. Olney, N. M. Cann, G. Cooper and C. E. Brion, Absolute scale
  determination for photoabsorption spectra and the calculation of molecular
  properties using dipole sum-rules, Chem. Phys. 223, 59 (1997),
  <https://doi.org/10.1016/S0301-0104(97)00145-6>.
- G.-Z. Zhu, G. Lao, C. Ho, W. C. Campbell and E. R. Hudson, High-resolution
  laser-induced fluorescence spectroscopy of 28Si16O+ and 29Si16O+ in a cryogenic
  buffer-gas cell, [arXiv:2111.03832](https://arxiv.org/abs/2111.03832) (2021).
- Fine structure and electron affinity of O-:
  <https://doi.org/10.1103/PhysRevA.32.1890> and
  <https://doi.org/10.1038/s41467-022-33438-y>.

## Calculated and other values

- The elastic electron collision cross sections of Si and SiO are estimates
  calculated by the `minplascalc` authors, using the polarisation, dipole and
  quadrupole models described in G. G. Chernyi, S. A. Losev, S. O. Macheret and
  B. V. Potapkin, Physical and Chemical Processes in Gas Dynamics, Vol. 1,
  pp. 46-54.
- Effective numbers of electrons for molecules follow R. Cambi et al., J. Chem.
  Phys. 95, 1852 (1991), <https://doi.org/10.1063/1.461035>.
- Some values for molecular ions follow conventions or standard spectroscopic
  assignments, and a few values for O2- and SiO+ are carried over from earlier
  versions of `minplascalc` without a recorded source. These are identified in
  the `sources` field of the relevant species files.
