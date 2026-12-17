# Theory

## Quick links

*Tutorials on support utilities and species calculations*

- <a href="../auto_examples/plot_tutorial_01_adding_monoatomic_data.html">Build a new monatomic species data entry.</a>
- <a href="../auto_examples/plot_tutorial_02_adding_diatomic_data.html">Build a new diatomic species data entry.</a>
- <a href="../auto_examples/plot_tutorial_03_adding_polyatomic_data.html">Build a new polytomic species data entry.</a>
- <a href="../auto_examples/plot_tutorial_04_calculating_partition_functions.html">Calculate species partition functions.</a>

*Worked examples - oxygen plasma*

- <a href="../auto_examples/plot_tutorial_05_oygen_plasma_lte_composition.html">Calculate an equilibrium composition.</a>
- <a href="../auto_examples/plot_tutorial_06_oxygen_plasma_density_and_cp.html">Calculate density and heat capacity at equilibrium.</a>
- <a href="../auto_examples/plot_tutorial_07_oxygen_plasma_transport_properties.html">Calculate transport and radiation properties at equilibrium.</a>

*Worked examples - silicon & carbon monoxide plasma*

- <a href="../auto_examples/plot_tutorial_08_SiCO_plasma_LTE_composition.html">Calculate an equilibrium composition.</a>
- <a href="../auto_examples/plot_tutorial_09_SiCO_plasma_density_and_cp.html">Calculate density and heat capacity at equilibrium.</a>
- <a href="../auto_examples/plot_tutorial_10_SiCO_plasma_transport_properties.html">Calculate transport and radiation properties at equilibrium.</a>

## Target audience

Plasma technology researchers and professionals with a basic knowledge of the Python programming language.

## Module Description

Ionised gases or <i>plasmas</i> are used in many industrial applications such as arc welding, plasma spraying, and electric furnace metallurgy. Engineering plasmas typically operate at atmospheric pressures and temperatures of the order of 10<sup>4</sup> K. Thermal plasmas of the sort considered here are assumed to be in local thermodynamic equilibirum (LTE), meaning that a single unique temperature can be used to describe them. A major advantage of the LTE approximation is that all thermophysical properties of an equilibrium mixture of an arbitrary number of plasma species can be expressed as (complicated) functions of temperature and pressure only - composition is implicit since it is uniquely determined by the state parameters.

Knowledge of these thermophysical properties is of great value to engineers working in plasma technology. Such information is useful for simple design calculations, and is necessary input data for computational fluid dynamics and magnetohydrodynamics models of plasma systems. The calculation of composition and thence the thermophysical properties of a thermal plasma given some fundamental information about the species present is a well-understood but mathematically and numerically complex process. It is prone to error if performed manually, hence the need for this tool.

Things you <b>can</b> calculate with minplascalc:

- Statistical mechanics partition functions for individual species using information about the energy levels and excited states
- Equilibrium plasma composition in terms of number densities of a specified mixture of species, using the principle of Gibbs free energy minimisation at a specified temperature and pressure
- Thermodynamic properties at LTE: density {math}`\rho`, (relative) enthalpy {math}`H`, and heat capacity {math}`C_P`.
- Transport properties at LTE: viscosity {math}`\mu`, electrical conductivity {math}`\sigma`, and thermal conductivity {math}`\kappa`.
- Radiation properties at LTE: total emission coeffient {math}`\epsilon_{tot}`, spectral emission and absorption coefficients including spectral lines and continuum radiation, and net emission coefficient {math}`\epsilon_N`. Molecules radiate where their species data supplies absorption cross sections.

Things you <b>can't</b> calculate with minplascalc:

- Compositions or thermophysical properties of two-temperature or other non-equilibrium plasmas.

## Plasma theory

### Partition functions

The starting point for thermal plasma calculations is generally the statistical mechanics partition functions for each of the species present. Users of minplascalc should not normally need to access these functions explicitly as they are incorporated directly into the composition and thermophysical property calculators, but they are exposed in the API in case the need to do so ever arises.

Recall that the partition function for a particular species is a description of the statistical properties of a collection of atoms or molecules of that species at thermodynamic equilibrium. Partition functions are normally presented as the sum of weighted state probabilities across the possible energy states of the system. In general at moderate plasma temperatures up to a few 10<sup>4</sup> K, a species' total partition function {math}`Q_{tot}` can be written as the product of several unique partition functions arising from different quantum mechanical phenomena (assuming weak state coupling and no contribution from nuclear states):

```{math}
Q_{tot} = Q_t Q_{int} = Q_t Q_e Q_v Q_r
```

Here, {math}`Q_t` is the translational partition function due to the species' ability to move around in space, {math}`Q_{int}` is the internal partition function due to energy states internal to the particles of the species, {math}`Q_e` is the electronic partition function due to different possible arrangements of the electron structure of the species, {math}`Q_v` is the vibrational partition function due to the ability of the bonds in a polyatomic species to vibrate at different energy levels, and {math}`Q_r` is the rotational partition function due to a species' ability to rotate around its center of mass at different energy levels.

minplascalc distinguishes between four different types of species - monatomic (charged or uncharged single atoms), diatomic (charged or uncharged bonded pairs of atoms), polyatomic (charged or uncharged bonded groups of three or more atoms) and free electrons. The formulae used for the various partition functions for each are shown in the table below.

| Partition Function | Monatomic | Diatomic | Polyatomic | Electron |
| --- | --- | --- | --- | --- |
| {math}`Q_t` | $${\\left ( \\frac{2 \\pi m_s k_B T}{h^2}\\right )}^{\\frac{3}{2}}$$ | $${\\left ( \\frac{2 \\pi m_s k_B T}{h^2}\\right )}^{\\frac{3}{2}}$$ | $${\\left ( \\frac{2 \\pi m_s k_B T}{h^2}\\right )}^{\\frac{3}{2}}$$ | $${\\left ( \\frac{2 \\pi m_e k_B T}{h^2}\\right )}^{\\frac{3}{2}}$$ |
| {math}`Q_e` | $$\\sum_i g_i \\exp \\left(-\\frac{E_i}{k_B T}\\right)$$ | $$g_0$$ | $$g_0$$ | $$2$$ |
| {math}`Q_v` | $$1$$ | $$\\frac{\\exp\\left( -\\frac{\\omega_e}{2 k_B T} \\right)}{1-\\exp\\left( -\\frac{\\omega_e}{k_B T} \\right)}$$ | $$\\prod_i\\frac{\\exp\\left( -\\frac{\\omega\_{e,i}}{2 k_B T} \\right)}{1-\\exp\\left( -\\frac{\\omega\_{e,i}}{k_B T} \\right)}$$ | $$1$$ |
| {math}`Q_r` | $$1$$ | $$\\frac{k_B T}{\\sigma_s B_r}$$ | $$\\frac{k_B T}{\\sigma_s B_r},;or;\\frac{\\sqrt{\\pi}}{\\sigma_s} \\sqrt{ \\frac{(k_B T)^{3}}{A_r B_r C_r} }$$ | $$1$$ |

Here $m_s$ and $m_e$ are the mass of one particle of the species concerned, {math}`k_B` is Boltzmann's constant, {math}`T` is temperature, {math}`h` is Planck's constant, {math}`g_j` and {math}`E_j` are the quantum degeneracy and energy (in J) of electronic energy level j (with j = 0 being the ground state), and {math}`\omega_{e,i}`, {math}`\sigma_s` and {math}`A_r,B_r,C_r` are the vibrational, symmetry, and rotational constants respectively for a diatomic or polyatomic molecule.

minplascalc currently implements a complete electronic energy level set for single atoms and ions, but only the ground state level for diatomic molecules and ions. Since these species are generally present only at low temperatures where electronic excitation is limited compared to vibrational and rotational states, this approximation is reasonable.

### Calculation of LTE compositions

Given temperature, pressure, and a set of species present in a plasma (and some information about the elemental composition of the mixture if more than one element is present), the number density of each species at thermodynamic equilibrium can be calculated using the principle of Gibbs free energy minimisation. This is an important intermediate step in calculating the thermopysical properties, and may also be useful in its own right if one is interested in the relative proportions of different species in complex plasmas. It is exposed to the user in the minplascalc API.

To start, recall the definition of Gibbs free energy:

$$G = G^0 + \\sum_i \\mu_i N_i$$

where {math}`G` is the Gibbs free energy of a system, {math}`G^0` is a reference value depending only on temperature and pressure, {math}`\mu_i` is the chemical potential of species i, and {math}`N_i` is the absolute number of particles of species i present. In terms of statistical mechanics properties, {math}`\mu_i` can be represented as:

$$\\mu_i = E_i^0 - k_B T \\ln \\left ( \\frac{Q\_{tot,i}V}{N_i} \\right )$$

where {math}`Q` is the partition function defined earlier, {math}`E_i^0` is the reference energy of the species relative to its constituent uncharged atoms (for uncharged monatomic species and electrons {math}`E_i^0=0`, for uncharged polyatomic species it is the negative of the dissociation energy, and for charged species it is {math}`E_i^0` of the species with one fewer charge number plus the lowered ionisation energy of that species), and {math}`V` is the volume of the system. From the ideal gas law, we have:

$$V = \\frac{k_B T \\sum_i N_i}{P}$$

where $P$ is the specified pressure of the system.

A system at equilibrium is characterised by a minimum stationary point in {math}`G`, giving an independent equation for each species i which simplifies to:

$$\\frac{\\partial G}{\\partial N_i} = \\mu_i = 0$$

This set of equations must be solved subject to constraints supplied by the conservation of mass of each element present:

$$\\sum_i v\_{ik} N_i = \\eta_k^0$$

where {math}`v_{ik}` is the stoichiometric coefficient representing the number of atoms of element k present in species i, and {math}`\eta_k^0` is the (fixed) total number of atoms of element k present in the system, obtained from user specifications. Together with this, one additional constraint is supplied by the requirement for electroneutrality of the plasma:

$$\\sum_i z_i N_i = 0$$

In minplascalc, the previous three sets of equations are solved using an iterative Lagrange multiplier approach to obtain the set of {math}`N_i` (and hence number density {math}`n_i = N_i / V`) at LTE starting from an initial guess.

#### Ionisation energy lowering

In general the ionisation energy required to remove a single electron from a particle of a species is a constant for that particular species when considered in isolation. However, in a mixture of different species and free electrons, the ionisation energy is lowered by a small amount due to local electrostatic shielding effects. This affects both the calculation of the partition functions (the summation of electronic state contributions for monatomic species ignores states with energies above the lowered ionisation energy) and the calculation of equilibrium plasma compositions (the equilibrium relationships are defined using the reference energy levels for each species, which in turn depend on the lowered ionisation energies). Ionisation energy lowering is a complex problem in plasma physics, but there exist many approximate methods for quantifying this effect using the theory of Debye-shielded potentials. Provided the same method is used for all species, the calculation errors generally remain small. The ionisation energy lowering calculation is not exposed to the user in the minplascalc API, since it is only required internally for calculation of species partition functions and LTE compositions.

minplascalc uses the analytical solution of Stewart and Pyatt 1966 (see references in README). In this method, the ionisation energy lowering for each positively-charged species is calculated explicitly using:

$$\\frac{\\delta E_i}{k_B T} = \\frac{\\left [ \\left (\\frac{a_i}{l_D} \\right )^3 + 1 \\right ]^\\frac{2}{3} -1}{2 \\left( z^\*+1 \\right)}$$

where:

$$z^\* = \\left ( \\frac{\\sum z_j^2 n_j}{\\sum z_j n_j} \\right )\_{j \\neq e}, \\quad a_i = \\left ( \\frac{3 z_i}{4 \\pi n_e} \\right )^\\frac{1}{3}, \\quad l_D = \\left ( \\frac{\\epsilon_0 k_B T}{4 \\pi e^2 \\left ( z^\* + 1 \\right ) n_e} \\right )^\\frac{1}{2}$$

Here, {math}`\delta E_i` is the amount the ionisation energy of species i is lowered by (in J), {math}`a_i` is the ion-sphere radius of species i, {math}`l_D` is the Debye sphere radius, {math}`z^*` is the effective charge number in a plasma consisting of a mixture of species of different charges, {math}`z_j` is the charge number of species j, {math}`n_j` is the number density (particles per cubic meter) of species j, and {math}`e` is the electron charge.

### Calculation of thermodynamic properties

#### Plasma density

Given a plasma composition in terms of number densities {math}`n_i`, the mass density is a straightforward calculation:

$$\\rho = \\frac{1}{N_A} \\sum_i n_i M_i$$

where {math}`M_i` is the molar mass of species i in kg/mol, and {math}`N_A` is Avogadro's constant. The density calculation is exposed as a function call in the minplascalc API.

#### Plasma enthalpy

Calculation of the plasma enthalpy at a particular temperature, pressure, and species composition is performed using the statistical mechanics definition of internal energy:

$$U = -\\sum_j \\frac{1}{Q_j} \\frac{\\partial Q_j}{\\partial \\beta}$$

where {math}`U` is the internal energy in J/particle for a particular species, {math}`Q_j` are the various kinds of partition functions making up {math}`Q_{tot}` for the species, and {math}`\beta=1/k_B T`. Formulae for {math}`U` of various plasma species are thus readily produced using the expressions for {math}`Q_j` given earlier.

Recall the thermodynamic definition of enthalpy:

$$H = U + p V$$

When multiple species are present, the relative reference energy {math}`E_i^0` for each species must also be included. Application of the ideal gas law to the $pV$ term then gives:

$$H_i = U_i + E_i^0 + k_B T$$

where {math}`H_i` is the enthalpy of species i in J/particle. Summing over all component species of a plasma and dividing by the density then gives the total enthalpy of the mixture in J/kg:

$$H = \\frac{\\sum_i n_i H_i}{\\rho} = N_A \\frac{\\sum_i n_i H_i}{ \\sum_i n_i M_i}$$

The enthalpy calculation is exposed to the user in the minplascalc API via a function call, however, it is important to note that the values obtained are relative to an arbitrary non-zero value for a given mixture.

#### Plasma heat capacity

A direct calculation of {math}`C_P` given an arbitrary plasma composition is possible if some knowledge of the reaction paths between species is also supplied. Although any set of consistent reaction paths will give the same result, choosing one actual set of paths from the many possible options implies that it represents reality, and this is certainly open to some debate. In the spirit of keeping minplascalc focused on path-independent equilibrium plasma problems, the heat capacity calculation is instead performed by numerical derivative of the enthalpy around the temperature of interest:

```{math}
C_{P,LTE} = \left( \frac{\partial H}{\partial T} \right)_p \approx \frac{H_{T+\Delta T,p} - H_{T-\Delta T,p}}{2 \Delta T}
```

Here, {math}`H_{T+\Delta T,p}` and {math}`H_{T-\Delta T,p}` are enthalpy calculations for the LTE plasma composition at fixed pressure, and temperatures slightly above and slightly below the target temperature $T$. This calculation is exposed to the user in the minplascalc API via a function call, and it is important to note that it only gives the heat capacity of LTE compositions.

### Calculation of transport properties

Transport properties of plasmas are calculated using Chapman-Enskog theory developed from the principles of statistical mechanics. This is well described in references mentioned in the README, in particular those of Chapman & Cowling and Devoto.

#### Collision integrals

For calculation of transport properties of a mixture of particles in a dilute phase such as gas or plasma as a function of temperature and pressure, information is needed about both the composition of the mixture in terms of the species present, and the nature of collisions between pairs of particles. The former is obtained from free energy minimisation procedures described above, and the latter is described using quantities called collision integrals. Collision integrals are calculated as the effective geometric cross section between a given pair of particles, which is in general dependent on the physical nature of each particle as well as their closing velocity.

The collision integral in terms of integer moments {math}`l` and {math}`s` is derived from the gas-kinetic cross section {math}`\sigma_{ij}(\chi, g)` by two successive integrations as follows:

$$\\Omega\_{ij}^{(l)} = 2 \\pi \\int_0^\\pi \\sigma\_{ij}(\\chi, g) \\left(1 - \\cos^l \\chi \\right) \\sin \\chi d\\chi$$

```{math}
\bar{\Omega}_{ij}^{(l,s)}= \frac{4(l+1)}{(s+1)!(2l + 1 - (-1)^l)} \int_0^\infty e^{-\gamma^2} \gamma^{2s+3} \Omega_{ij}^{(l)} (g) d\gamma
```

where {math}`\chi` is the collision deflection angle, {math}`g` is the closing velocity, and:

$$\\gamma^2=\\frac{m_r g^2}{2kT}, \\quad m_r=\\frac{m_i m_j}{m_i+m_j}$$

where {math}`m_r` is the reduced mass of the colliding pair, and {math}`m_i` are the particle masses.

In general collision integrals depend in complex ways on the interaction potential between the colliding pair, and may have both classical and quantum mechanical components. As these are difficult to calculate efficiently in closed forms, this has led to the development of many approximate or empirical expressions for various types of collisions. In minplascalc, we use the following:

| | Neutral | Ion | Electron |
| --- | --- | --- | --- |
| Neutral | {math}`\bar{\Omega}_{ij}^{(l,s)}=\theta_{nn/in}` | {math}`\bar{\Omega}_{ij}^{(l,s)}=\theta_{nn/in}, \theta_{tr}` | {math}`\bar{\Omega}_{ij}^{(l,s)}=\theta_{e}` |
| Ion | {math}`\bar{\Omega}_{ij}^{(l,s)}=\theta_{nn/in}, \theta_{tr}` | {math}`\bar{\Omega}_{ij}^{(l,s)}=\theta_{c}` | {math}`\bar{\Omega}_{ij}^{(l,s)}=\theta_{c}` |
| Electron | {math}`\bar{\Omega}_{ij}^{(l,s)}=\theta_{e}` | {math}`\bar{\Omega}_{ij}^{(l,s)}=\theta_{c}` | {math}`\bar{\Omega}_{ij}^{(l,s)}=\theta_{c}` |

Elastic collision integrals {math}`\theta_{nn/in}` for collisions between neutral heavy species or neutrals and ions are calculated using the empirical formulae of Laricchiuta et al. These were obtained by fitting to classical trajectory models using an extended and generalised Lennard-Jones type potential. The Laricchiuta expressions have the advantage of depending on only a few fundamental properties of the colliding species: their polarisability, the effective number of electrons contributing to polarisation, and the charge number in the case of neutral-ion collisions.

$$\\ln \\left( \\frac{\\theta\_{nn/in}}{\\pi x_0^2} \\right) = \\frac{A_1 + A_2 \\ln \\frac{k_B T}{\\epsilon_0}}{1 + e^{-2 \\xi_1} } + \\frac{A_5 }{1 + e^{-2 \\xi_2} }, \\quad \\xi_1 = \\frac{\\ln \\frac{k_B T}{\\epsilon_0}-A_3}{A_4}, \\quad \\xi_2 = \\frac{\\ln \\frac{k_B T}{\\epsilon_0}-A_6}{A_7}$$

In these expressions, {math}`x_0` and {math}`\epsilon_0` are parameters related to the Lennard-Jones potential used, and are defined in terms of the colliding species' polarisabilities, effective electrons, and charge if applicable. {math}`A_i` are polynomials in softness parameter {math}`\beta`, which is determined from the species' polarisabilities. A full description of the model including tabulations of the polynomial coefficients for {math}`(l,s)` in the range 1 to 4 is available in Laricchiuta et al (see references in README).

The inelastic resonant charge transfer integral {math}`\theta_{tr}` is only used for collisions between first ions and neutrals of the same species. It is obtained from approximate quantum mechanical calculations of an electron moving in the potential between two identical nuclei. In minplascalc we use the formula of Devoto 1967 (see references in README):

$$\\theta\_{tr} = B_1^2 - B_1 B_2 \\bar{R} + \\left( \\frac{B_2 \\bar{R}}{2}\\right)^2 + \\frac{B_2 \\zeta_1}{2} ( B_2 \\bar{R} - 2 B_1) + \\frac{B_2^2}{4} \\left (\\frac{\\pi^2}{6} - \\zeta_2 + \\zeta_1^2 \\right) + \\frac{B_2}{2} \\left( B_2 (\\bar{R} + \\zeta_1) - 2 B_1 \\right) \\ln \\frac{T}{M} + \\left( \\frac{B_2}{2} \\ln \\frac{T}{M} \\right)^2$$

where:

$$\\bar{R} = \\ln (4R), \\quad \\zeta_1 = \\sum\_{n=1}^{s+1} \\frac{1}{n}, \\quad \\zeta_2 = \\sum\_{n=1}^{s+1} \\frac{1}{n^2}, \\quad B_1 = \\pi \\frac{9.817 \\times 10^{-9}}{I_e^{0.729}}, \\quad B_2 = \\pi \\frac{4.783 \\times 10^{-10}}{I_e^{0.657}}$$

{math}`R` is the universal gas constant, {math}`M` is the molar mass of the species, and {math}`I_e` is its first ionisation energy in eV.

For collisions between charged particles, the collision integral {math}`\theta_c` is calculated from classical trajectories of charges moving in a Coulombic potential. This is found to depend on a quantity called the Coulomb logarithm {math}`\ln \Lambda`. Empirical expressions have been developed for {math}`\ln \Lambda` for three important classes of collisions: electron-electron, electron-ion, and ion-ion. For the temperature ranges of interest in thermal plasma calculations, and assuming equilibrium conditions, the NRL Plasma Formulary (see references in README) defines them as:

$$\\ln \\Lambda\_{e-e} = 23.5 - \\ln \\left( n_e^{\\frac{1}{2}} T^{-\\frac{5}{4}} \\right) - \\left( 10^{-5} + \\frac{(\\ln T - 2)^2}{16} \\right)^{\\frac{1}{2}} $$

$$\\ln \\Lambda\_{e-ion} = 23 - \\ln \\left( n_e^{\\frac{1}{2}} z_i T^{-\\frac{3}{2}} \\right) $$

$$\\ln \\Lambda\_{ion-ion} = 23 - \\ln \\left[ \\frac{z_i z_j}{T} \\left(\\frac{n_i z_i^2 + n_j z_j^2}{T} \\right)^{\\frac{1}{2}} \\right] $$

The appropriate expression for {math}`\ln \Lambda` is then used to calculate the final collision integral for charged particles:

$$\\theta_c = \\frac{C_1 \\pi}{s(s+1)} \\left( \\frac{z_i z_j e^2}{2 k_B T} \\right)^2 \\left[ \\ln \\Lambda - C_2 - 2 \\bar{\\gamma} + \\sum\_{n=1}^{s-1} \\frac{1}{n} \\right]$$

where {math}`\bar{\gamma}` is the Euler gamma constant, and {math}`C_0` and {math}`C_1` take on different values with {math}`l`:

$$C_1^{l=1}=4, \\quad C_1^{l=2}=12, \\quad C_1^{l=3}=12, \\quad C_1^{l=4}=16$$
$$C_2^{l=1}=\\frac{1}{2}, \\quad C_2^{l=2}=1, \\quad C_2^{l=3}=\\frac{7}{6}, \\quad C_2^{l=4}=\\frac{4}{3}$$

Calculation of the electron-neutral collision integral {math}`\theta_e` from first principles is an extremely complex process and requires detailed knowledge of quantum mechanical properties of the target species. The complexity also increases rapidly as the atomic mass of the target increases and multiple excited states become relevant. In light of this, minplascalc opts for a simple empirical formulation which can be fitted to experimental or theoretical data to obtain an estimate of the collision integral for the neutral species of interest. The momentum transfer cross section is written as a constant plus a sum of terms in the wave number {math}`k = m_r g / \\hbar`:

$$ \\Omega\_{ej}^{(l)} \\approx D_1 + \\sum_i D\_{2,i} k^{D\_{3,i}} \\exp \\left( -D\_{4,i} k^2 \\right) $$

A single term is the minimal form; further terms follow resonances and minima, such as the Ramsauer-Townsend minimum of argon. In cases where insufficient data is available, a very crude hard sphere cross section approximation can be implemented by specifying only $D_1$. In all other cases, the parameters are fitted to momentum transfer cross section curves obtained from literature (for example, from the LXCat database). Performing the second collision integral integration step term by term then yields:

$$\\theta_e = D_1 + \\sum_i \\frac{\\Gamma(s+2+D\_{3,i}/2) D\_{2,i} \\tau^{D\_{3,i}}}{\\Gamma(s+2) \\left( D\_{4,i} \\tau^2 + 1\\right) ^ {s+2+D\_{3,i}/2}}, \\quad \\tau = \\frac{\\sqrt{2 m_r k_B T}}{\\hbar}$$

In the species files, `electron_cross_section` is either a single number (the hard sphere {math}`D_1`) or a list of {math}`1 + 3n` numbers {math}`[D_1, D_{2,1}, D_{3,1}, D_{4,1}, D_{2,2}, \\ldots]` in SI units.

Alternatively, `electron_cross_section` can be a table, `{"energy": [...], "cross_section": [...]}`, with ascending electron energies in J and positive momentum transfer cross sections in {math}`\\text{m}^2`. The Maxwell average {math}`\\theta_e = \\int x^{s+1} e^{-x} Q(x k_B T) \\, dx / \\Gamma(s+2)` is then integrated numerically, with {math}`Q` interpolated linearly in log-log. Below the first point {math}`Q` is held constant, and above the last point it continues as a falling power law. A table should cover roughly {math}`0.01 k_B T` to {math}`30 k_B T` at the temperatures of interest. A table follows the source data exactly, including any irregularities in it, and is not limited by the flexibility of a few-term fit. To keep calculations fast, the averages of each table are precomputed on a temperature grid from 100 K to {math}`3 \\times 10^5` K and interpolated with a cubic spline in {math}`\\ln T`; outside that range they are integrated directly.

For a neutral species with no measured or calculated cross section, `minplascalc.functions_transport.electron_cross_section_chernyi` estimates one from the species' polarisability and permanent dipole moment, using the polarisation and dipole models of Chernyi et al (2002), and returns it as a table in this format. It is a utility for preparing species data, and is not used by minplascalc itself. The estimate is rough, often only good to within a factor of two, and does not describe resonances or Ramsauer-Townsend minima.

#### {math}`q` matrices

In the Chapman-Enskog formulation, the solutions to the Boltzmann transport equation are found to depend on quantities called bracket integrals. The bracket integrals are expanded using associated Laguerre polynomials, approximated to a specified number of terms indicated by integers {math}`m` and {math}`p`. This produces expressions which are functions of the particle masses, concentrations, and collision integrals and are combined together in a matrix representing the set of possible binary collisions between all species in the plasma at a given level of approximation. For example, the matrix entries for the lowest approximation level are given by:

```{math}
q_{ij}^{m=0,p=0} = 8 \sum_l \frac{n_l m_i^{\frac{1}{2}}}{(m_i + m_l^{\frac{1}{2}})} \bar{\Omega}_{il}^{(1,1)} \left[ n_i \left( \frac{m_l}{m_i} \right )^{\frac{1}{2}} (\delta_{ij}-\delta_{jl}) - n_j \frac{(m_l m_j)^{\frac{1}{2}}}{m_i} (1-\delta_{il}) \right]
```

Here, {math}`\delta_{ij}` is the Kronecker delta. Full {math}`q` matrix entry expressions for {math}`m` and {math}`p` from 0 to 3 are given in the appendix of Devoto 1966 (see references in README). Different expressions are used depending on whether the property being calculated is the diffusion coefficient or the viscosity - here we adopt Devoto's convention and indicate them as {math}`q_{ij}^{mp}` and {math}`\hat{q}_{ij}^{mp}` respectively.

#### Normal and thermal diffusion coefficients

While not generally of direct interest in equilibrium calculations where diffusion kinetics do not play a role, the binary and thermal diffusion coefficients are an important intermediate calculation step for other properties of interest. Per Devoto 1966 (see references in README), we have:

$$ D\_{ij} = \\frac{\\rho n_i}{2 n m_i} \\left( \\frac{2 k_B T}{m_i} \\right)^{\\frac{1}{2}} c\_{i0}^{ji}$$

$$ D_i^T = \\frac{n_i m_i}{2} \\left( \\frac{2 k_B T}{m_i} \\right)^{\\frac{1}{2}} a\_{i0}$$

where the {math}`a` and {math}`c` values are determined from the solution of the linear systems:

$$ \\sum_j \\sum\_{p=0}^M q\_{ij}^{mp} c\_{jp}^{hk} = 3 \\pi^{\\frac{1}{2}} (\\delta\_{ik} - \\delta\_{ih}) \\delta\_{m0}$$

$$ \\sum_j \\sum\_{p=0}^M q\_{ij}^{mp} a\_{jp} = -\\frac{15 \\pi^{\\frac{1}{2}} n_i}{2} \\delta\_{m1}$$

This calculation is not exposed directly to the user in the minplascalc API.

#### Plasma viscosity

Per Devoto 1966, viscosity {math}`\mu` of a plasma mixture is given by:

$$\\mu = \\frac{k_B T}{2} \\sum_j n_j b\_{j0}$$

where values for {math}`b` are obtained from the solution of the linear system:

```{math}
\sum_j \sum_{p=0}^M \hat{q}_{ij}^{mp} b_{jp} = 5 n_i \left( \frac{2 \pi m_i}{k_B T} \right)^{\frac{1}{2}} \delta_{m0}
```

This calculation is exposed to the user in the minplascalc API via a function call, and it is important to note that it only gives the viscosity at LTE compositions.

#### Plasma electrical conductivity

Although conduction by ions does contribute to the overall electrical conductivity {math}`\sigma` of a plasma mixture, the effect can generally be neglected due to the very large mass difference between electrons and ionic species. Using this approximation, we have from Devoto 1966:

$$\\sigma = \\frac{e^2 n}{\\rho k_B T} \\sum\_{j \\neq e} n_j m_j z_j D\_{ej}$$

where {math}`D_{ej}` are the binary diffusion coefficients of electrons relative to the heavy species.

This calculation is exposed to the user in the minplascalc API via a function call, and it is important to note that it only gives the electrical conductivity at LTE compositions.

#### Plasma thermal conductivity

The effective heat flux in equilibrium plasmas is a combination of various terms describing molecular transport, thermal diffusion, and chemical reaction. These can be presented in a variety of ways, but for minplascalc we choose the form in terms of the species flux gradient {math}`\mathbf{d_j}` from Devoto 1966:

$$ \\mathbf{q} = \\sum_j \\left( \\frac{n^2 m_j}{\\rho} \\sum_i m_i H_i D\_{ij} - \\frac{n k_B T D_i^T}{n_j m_j} \\right) \\mathbf{d_j} - \\left( \\kappa' + \\sum_j \\frac{H_j D_j^T}{T} \\right) \\nabla T $$

If we consider a system at constant pressure and with no external forces, we have:

$$ \\mathbf{d_j} = \\nabla x_j = \\frac{dx_j}{dT} \\nabla T $$

This allows us to express the total thermal conductivity {math}`\kappa` as the pre-multiplication factor to {math}`\nabla T` in the heat flux expression:

$$ \\kappa = -\\sum_j \\left( \\frac{n^2 m_j}{\\rho} \\sum_i m_i H_i D\_{ij} - \\frac{n k_B T D_i^T}{n_j m_j} \\right) \\frac{dx_j}{dT} + \\kappa' + \\sum_j \\frac{H_j D_j^T}{T} $$

The molecular thermal conductivity {math}`\kappa'` is determined using the $a$ values obtained from the thermal diffusion coefficient calculation:

$$ \\kappa' = -\\frac{5 k_B}{4} \\sum_j n_j \\left( \\frac{2 k_B T}{m_j} \\right)^{\\frac{1}{2}} a\_{j1} $$

As in the case of the plasma heat capacity it is possible to develop analytical expressions for the {math}`\frac{dx_j}{dT}` term if some assumptions are made about reaction pathways, but this can be avoided simply by evaluating it numerically at the temperature of interest:

$$\\frac{dx_j}{dT} \\approx \\frac{x\_{j,T+\\Delta T} - x\_{j,T-\\Delta T}}{2 \\Delta T}$$

This calculation is exposed to the user in the minplascalc API via a function call, and it is important to note that it only gives the total thermal conductivity at LTE compositions.

### Calculation of radiation properties

Thermal radiation in plasmas is an extensive field of study on its own, and covers a broad range of phenomena including line emission and absorption, continuum radiation, quantum mechanical effects, and many others. These are well documented in references such as Boulos et al (see references in README). Calculation of radiation behaviour becomes particularly complex when absorption effects are considered. minplascalc can calculate the total emission coefficient of an optically thin plasma, its spectral emission and absorption coefficients, including both spectral lines and continuum radiation, and the net emission coefficient, which accounts for self-absorption. Molecules radiate only if their species data includes absorption cross sections.

#### Total radiation emission coefficient

The total emission coefficient is the emission of an optically thin plasma. In the temperature ranges of interest to thermal plasma applications, most of it is usually line radiation from transitions between excited states of the atoms and ions. This can be calculated simply by integrating over wavelengths between 0 and {math}`\infty` for each line in the emission spectrum for each species, and summing the results. Per Boulos et al, the formula for atomic species is:

$$ \\epsilon\_{tot} = \\frac{\\hbar c}{2} \\sum_j \\sum\_{L} \\frac{n_j g\_{j,L} A\_{L}^j}{Q_e^j \\lambda\_{j,L}} \\exp \\left( -\\frac{E\_{j,L}}{k_B T}\\right )$$

Line wavelengths {math}`\lambda_{j,L}`, state degeneracies {math}`g_{j,L}`, transition probabilities {math}`A_L^j`, and energy levels {math}`E_{j,L}` are readily available for most elements in atomic spectroscopy databases.

To the lines, minplascalc adds the continuum radiation and the radiation of any molecules with absorption cross sections, both described below, as the integral of {math}`\kappa'_\nu B_\nu` over all frequencies. The result is the same as the net emission coefficient at a radius of zero. As with the other properties, it applies to LTE compositions only.

#### Spectral line absorption

Absorption depends on how each line is spread over wavelength. Each line emits its total emission coefficient, {math}`\epsilon_L`, spread over a normalised profile {math}`\phi_L`. At LTE, the spectral absorption coefficient then follows from Kirchhoff's law with the Planck function {math}`B_\nu`:

```{math}
\epsilon_\nu = \sum_L \epsilon_L \, \phi_L(\nu - \nu_L),
\qquad
\kappa'_\nu = \frac{\epsilon_\nu}{B_\nu(T)}
```

At the centre of a line this is the familiar {math}`\kappa'_\nu = S_L \phi_L`, with the integrated strength of the line

```{math}
S_L = \frac{\lambda_L^2}{8 \pi} g_u A_L \frac{n_j}{Q_e^j} \exp \left( -\frac{E_l}{k_B T} \right) \left[ 1 - \exp \left( -\frac{h \nu_L}{k_B T} \right) \right]
```

where {math}`E_l` is the energy of the lower level of the line.

Each profile is a Voigt function, combining Doppler broadening with natural, resonance, van der Waals and Stark broadening. The pressure broadening widths are estimated from the energy levels and should be treated as good to a factor of two at best.

##### Tabulated Stark widths

In place of the estimate, a species file can give the electron impact (Stark) widths of individual lines of an atom or ion, in `stark_widths`. For example, for a line of singly charged silicon:

```json
"stark_widths": [
  {
    "wavelength": 6.34885e-07,
    "upper_energy": 1.61401e-18,
    "electron_density": 1e23,
    "temperatures": [5000, 10000, 20000, 40000],
    "widths": [2.74e-10, 1.93e-10, 1.44e-10, 1.19e-10]
  }
]
```

The wavelength (m) and upper level energy (J) identify the line, and must agree with its entry in `emission_lines` to within 1 part in 100 000. The widths are full widths at half maximum (m) at each temperature (K), for the stated electron density (m{math}`^{-3}`). They are scaled in proportion to the actual electron density, interpolated on logarithmic scales between temperatures, and held at the end values outside them. A single temperature is enough. Lines without an entry keep the estimate.

As with other species data, it is up to the user to obtain the widths. One source is the STARK-B database (<https://stark-b.obspm.fr>), which gives calculated widths for selected lines of many atoms and ions. Sources may quote half widths, use wavelengths in air, or give one width for a whole multiplet, all of which need converting to the form above. Line shifts and broadening by ions are not included.

#### Continuum radiation

Free electrons also emit and absorb over a continuous range of wavelengths, either by changing speed near another particle (free-free) or by being captured by an ion (free-bound; the reverse process is photoionisation). minplascalc includes three contributions, following chapter 8 of Boulos et al (1994).

Photoionisation from each low-lying level {math}`k` uses the hydrogen-like (Kramers) cross section, which is zero for photon energies below the binding energy of the level, {math}`I_k`:

```{math}
\sigma_k(\nu) = \frac{64 \pi \alpha a_0^2}{3 \sqrt{3}} \frac{n_*}{z^2} \left( \frac{I_k}{h \nu} \right)^3,
\qquad
n_* = z \sqrt{\frac{E_H}{I_k}}
```

The high levels, with {math}`n_* > 3.5`, are close together and incomplete in spectroscopic data, so they are treated as a continuous distribution. Together with free-free radiation near ions of charge {math}`z_j`, this gives the emission coefficient

```{math}
\epsilon_\nu = C_1 \frac{n_e}{\sqrt{T}} \sum_j z_j^2 n_j \exp \left( -\frac{h \nu - \min(h \nu, I_z)}{k_B T} \right)
```

where {math}`I_z` is the binding energy at {math}`n_* = 3.5` and {math}`C_1 = 5.44 \times 10^{-52}` J m{math}`^3` K{math}`^{1/2}` sr{math}`^{-1}`.

Free-free radiation near neutral species, which matters when the degree of ionisation is low, uses the electron collision cross sections in the species data, {math}`\bar{\sigma}_a`:

```{math}
\epsilon_\nu = C_2 n_e T^{3/2} \sum_a n_a \bar{\sigma}_a \left[ 1 + (1 + x)^2 \right] e^{-x},
\qquad
x = \frac{h \nu}{k_B T}
```

with {math}`C_2 = 3.42 \times 10^{-43}` J m K{math}`^{-3/2}` sr{math}`^{-1}`.

For argon at atmospheric pressure between 7000 K and 15000 K, the emission from 200 nm to 2500 nm (lines and continuum together) is within 20 % of the values calculated by Menart et al (1996). The hydrogen-like cross sections are a much rougher approximation for individual wavelengths: compared with the air continuum of Naghizadeh-Kashani et al (2002), differences of a factor of two to three are common, and in the far ultraviolet around 60 nm, where ground state nitrogen is ionised, absorption is about six times too low. Photodetachment of negative ions and photo-absorption by molecules are not included.

##### Tabulated cross sections

In place of the hydrogen-like estimate, a species file can give the cross sections of the low-lying states of an atom or ion, in `photoionisation_cross_sections`. For example, for the ground state of argon (shortened to three points):

```json
"photoionisation_cross_sections": [
  {
    "statistical_weight": 1,
    "energy": 0.0,
    "photon_energies": [2.525e-18, 3.07e-18, 4.19e-18],
    "cross_sections": [2.98e-21, 3.64e-21, 4.14e-21]
  }
]
```

Each entry is one bound state, with its statistical weight, its energy above the ground state (J), and its cross sections (m{math}`^2`) at a series of photon energies (J) that starts at the ionisation threshold of the state. The photon energies and cross sections may be left out, and the state then gets the hydrogen-like estimate. The list replaces the estimate for the whole species, so it should include every low-lying state.

As with other species data, it is up to the user to obtain the cross sections. One source is TOPbase, the database of the Opacity Project (Cunto et al, 1993), which covers many elements up to calcium.

Its calculated cross sections are far better than the estimate for individual states: for the ground state of argon the TOPbase cross section is about four times larger, and for singly charged magnesium about twenty times smaller. In tests on argon, air and two mixtures of carbon, oxygen, silicon and magnesium between 7000 K and 20000 K, using TOPbase changed the optically thin emission by no more than 10 %, but the net emission at radii from 0.1 mm to 10 cm by factors between 0.73 and 1.6. The published data used for the comparisons below cannot tell which is more accurate: agreement improves in some places and worsens in others. The comparisons below use the hydrogen-like estimate.

#### Molecular radiation

Molecules radiate in bands made up of as many as millions of lines, and also by dissociating and ionising. minplascalc does not calculate any of this itself. Instead the species file of a molecule can give its absorption cross section against wavelength and temperature, in `absorption_cross_sections`. For example (shortened to two temperatures and three wavelengths):

```json
"absorption_cross_sections": {
  "temperatures": [3000, 4000],
  "wavelengths": [2.001e-7, 2.003e-7, 2.005e-7],
  "cross_sections": [
    [1.2e-24, 8.5e-23, 4.1e-25],
    [9.7e-24, 2.3e-22, 5.2e-24]
  ]
}
```

There is one list of cross sections (m{math}`^2` per molecule) for each temperature (K), with a value at each vacuum wavelength (m). The values are for molecules in local thermodynamic equilibrium and include induced emission, so that a number density {math}`n` of the molecule adds {math}`n \sigma` to the absorption coefficient, and the matching emission by Kirchhoff's law. Between temperatures, {math}`\ln \sigma` is interpolated linearly in {math}`1/T`; outside them, the nearest is used. Each value applies to the wavelengths nearer to its own than to any other, and there is no absorption outside the range of the table.

A band spectrum has far more lines than a table can resolve. The table should then hold the cross section *at* each wavelength, a sample of the spectrum, and not its average over the surrounding interval. Averaging fills in the gaps between lines and so overstates self-absorption. In tests with CO and SiO, 7000 samples spaced evenly in the logarithm of the wavelength, from 111 nm to 100 {math}`\mu`m, gave net emission coefficients within 11 % of a line-by-line calculation (radii up to 10 cm, 3000 K to 8000 K). Tables of averages were up to seven times too high. Integrals over a range of wavelengths are therefore meaningful, but the absorption coefficient at any one wavelength is not.

As with other species data, it is up to the user to obtain the cross sections, for example from the line lists of ExoMol, HITEMP or Kurucz. The pressure broadening of the lines is part of the table, which therefore applies to one pressure.

These molecules matter at low temperature. In a gas made from equal parts of SiO and CO at 1 atm, adding both (from Kurucz's line lists) raises the net emission coefficient at a radius of 1 cm about 90 times at 4000 K and 4 times at 6000 K. At 8000 K, where most molecules have broken apart, the difference is about 10 %.

#### Net emission coefficient

Much of the radiation emitted by a plasma, particularly in the strong ultraviolet lines, is absorbed again close to where it started. The net emission coefficient is a common way to allow for this. It is the emission minus the absorption at the centre of a sphere of radius {math}`R` and uniform temperature:

```{math}
\epsilon_N(T, R) = \int_0^\infty B_\nu(T) \, \kappa'_\nu \exp \left( -\kappa'_\nu R \right) d\nu
```

With {math}`R = 0` this is the emission of an optically thin plasma, the same as the total emission coefficient. Even a radius of 0.1 mm can reduce it several fold.

##### Comparison with published data

At atmospheric pressure, compared with published calculations and measurements:

| Plasma | Quantity | minplascalc / published |
| --- | --- | --- |
| Argon | Measured emission, 200 nm to 3500 nm, 10000 K to 25000 K, 1 and 2 atm (Evans and Tankin, in Menart et al, 1996) | 0.87 to 1.16 |
| Nitrogen | Net emission, 1 mm to 20 mm, 10000 K to 20000 K (Boulos et al, 1994) | 0.90 to 1.22 |
| Nitrogen | Net emission, up to 10 cm, 10000 K to 20000 K (Naghizadeh-Kashani et al, 2002) | 0.54 to 0.95 |
| Oxygen | Net emission, up to 1 cm, 10000 K to 20000 K (Naghizadeh-Kashani et al, 2002) | 0.86 to 1.39 |
| Air | Net emission, up to 10 cm, 10000 K to 20000 K (Naghizadeh-Kashani et al, 2002) | 0.55 to 0.95 |
| Argon with 1 % copper | Net emission, up to 10 cm, 10000 K to 13000 K (Menart et al, 1996) | 0.66 to 1.00 |
| Argon with 1 % copper | Net emission, up to 10 cm, 19000 K to 23000 K (Menart et al, 1996) | 0.11 to 0.73 |

The two published calculations for nitrogen differ from each other by nearly a factor of two, and Naghizadeh-Kashani et al estimate their own accuracy as a factor of two. At large radii, much of the difference from their results arises because they treat most spectral lines as transparent, while minplascalc includes absorption by every line. For oxygen at a radius of 10 cm this gives 0.35 times their value at 10000 K.

**Results are only as good as the line data.** The comparisons above use line data from the NIST Atomic Spectra Database, which gives transition probabilities for very few Ar+ lines below 200 nm (10, against about 2000 in the calculated line lists of Kurucz). This is why argon is far too low above about 15000 K. Using Kurucz's Ar+ and Ar++ lines instead raises the result for pure argon at 20000 K, compared with Boulos et al, from 0.27 to 0.86 for an optically thin plasma, and from 0.49 to 0.86 at a radius of 2 mm. For argon with 1 % copper at 23000 K it raises the range from 0.11 to 0.44 up to 0.45 to 0.70, and using Kurucz's Cu+ and Cu++ lines as well raises it further, to 0.45 to 0.79. Up to 13000 K the two sources agree within a few percent. Check the line data of the important species before relying on results at high temperature.

The comparisons above include no molecular radiation, so results are also too low where molecules are present, roughly below 8000 K for air. Adding the bands of NO and N{math}`_2` from ExoMol's line lists and the absorption of O{math}`_2` from ExoMol's photodissociation cross sections (see Molecular radiation) closes much of that gap: between 5000 K and 9000 K the net emission of air at a radius of 1 cm becomes 0.59 to 0.81 times that of Naghizadeh-Kashani et al, instead of 0.02 to 0.79, leaving out the infrared bands of NO that they did not calculate. Adding their values for the band systems that these data do not include (those of N{math}`_2^+` and the epsilon system of NO) would raise this to between 0.7 and 0.9. The remaining difference is partly because the NO bands here are weaker than theirs, and partly because their continuum includes molecular photo-absorption and radiative attachment. At 4000 K and below the two cannot be compared directly, because the NO list has infrared bands that are strong there and that they did not calculate.

#### Frequency bands

Radiation transport models often split the spectrum into a few frequency bands, each with a constant absorption coefficient. For a band {math}`b`, minplascalc chooses the coefficient {math}`\kappa_b` so that a uniform layer of thickness {math}`L` emits as much in that band as it would with the full spectrum. The emission coefficient {math}`\epsilon_b` of the band then follows from Kirchhoff's law:

```{math}
e^{-\kappa_b L} = \frac{\int_b B_\nu \, e^{-\kappa'_\nu L} \, d\nu}{\int_b B_\nu \, d\nu},
\qquad
\epsilon_b = \kappa_b \int_b B_\nu \, d\nu
```

The user gives the frequencies that bound the bands, and a path length {math}`L` that is typical of the distance radiation travels through the plasma, such as the radius of an arc:

```python
emission, absorption = mixture.calculate_band_coefficients(
    frequency_edges=[3e13, 7.5e14, 1.5e15, 3e15, 1e16],  # Hz, four bands
    path_length=1e-3,  # m
)
```

The path length matters a great deal, because absorption varies enormously within a band. For argon at 15000 K and atmospheric pressure, the absorption coefficient of the band from 100 nm to 200 nm is 18 m{math}`^{-1}` for {math}`L = 0`, 0.87 m{math}`^{-1}` for 1 mm and 0.31 m{math}`^{-1}` for 10 mm.

A path length of zero gives the Planck mean absorption coefficient, and the emission of an optically thin plasma. For very long paths {math}`\kappa_b` approaches the smallest absorption coefficient in the band, because only the most transparent frequencies still get through. This is not the Rosseland mean.

##### Rosseland mean

**For optically thick media only**, where the plasma is many times larger than the mean free path of the radiation, so that radiation diffuses through it. The Rosseland mean absorption coefficient {math}`\kappa_R` averages the inverse of the absorption coefficient, weighted by the temperature derivative of the Planck function:

```{math}
\frac{1}{\kappa_R} = \frac{\int_b \frac{1}{\kappa'_\nu} \frac{\partial B_\nu}{\partial T} d\nu}{\int_b \frac{\partial B_\nu}{\partial T} d\nu}
```

```python
absorption = mixture.calculate_rosseland_mean_absorption(
    frequency_edges=[3e13, 7.5e14, 1.5e15, 3e15, 1e16],  # Hz, four bands
)
```

Most electric arcs are not optically thick in this sense, and using the Rosseland mean for them can underestimate emission by orders of magnitude. Use the band coefficients above instead.
