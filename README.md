# Proximitized BLG ribbon: kink and kink–antikink studies

Full 8-band tight-binding model of a proximitized bilayer-graphene ribbon
following arXiv:2612.11955 (Eq. S1): `gamma0, gamma1, gamma3, gamma4`,
dimer offset `Delta_d`, layer potential `U`, sublattice-resolved
intrinsic SOC, spin–valley SOC, and Rashba SOC on the proximitized
layer.  All scripts run with pybinding and matplotlib's Agg backend.

## Parameters

| quantity | value |
|---|---|
| `gamma0` | 3.13 eV |
| `gamma1` | 0.378 eV |
| `gamma3` | 0.32 eV |
| `gamma4` | 0.11 eV |
| `Delta_d` | 19 meV |
| `U` | 20 meV |
| `lambda_int` | 0.042 meV |
| `lambda_sv` | −0.1 meV |
| `lambda_R` | 1 meV |
| ribbon width | 30 zigzag chains, 6.46 nm, 240 sites |

The mass term follows Eq. S1 exactly: `-Delta/2` on A sites and
`+Delta/2` on B sites in both layers.  The Rashba hopping uses the unit
bond vector, `t = i(2/3) lambda_R (s x d_hat)_z`, which gives the
continuum matrix element `2i lambda_R` at K.

### Geometry caveat

The periodic direction is the zigzag direction (`a1`); the finite width
is along the armchair direction (`a2`).  If the intended ribbon was
instead periodic along armchair with a zigzag width, the lattice must be
rotated/rebuilt; all quantitative values here refer to the
zigzag-periodic geometry.

## Files

```
blg_ribbon_model.py          shared lattice, model, analysis routines
gpu_solver.py                batched Torch GPU eigensolver (complex128)
gpu_solver_test.py           accuracy + benchmark of the GPU solver
layered_model.py             layer-resolved SOC lattice + wall-doublet finder
layer_soc_exchange_*.py      top-layer exchange + bottom-layer SOC study
layer_soc_exchange_*.png/.json/.csv  scan, optimization and dispersion outputs
layer_soc_exchange_clean_dispersion.py  wall-only cleaned dispersion figure
interlayer_kink_model.py     interlayer-potential kink-antikink model (gap 0.2 eV)
interlayer_kink_optimize.py  landscape, tuning, geometry comparison, dispersion
INTERLAYER_KINK_REPORT.md    summary of the interlayer-potential study
interlayer_kink_schematic.py / .png        system schematic
interlayer_kink_wavefunctions.py / .png / _layers.png  wavefunctions
interlayer_kink_400chains.py / _dispersion.png / _wavefunctions.png  400-chain run
LAYER_SOC_EXCHANGE_REPORT.md summary of the layer-selective filter study
proximitized_blg_ribbon.py   original pristine + kink demonstration
blg_ribbon_bands.png         pristine bands and spin-resolved K/K' zooms
blg_ribbon_kink_interface.png  original kink figure (w = 0.05 nm)
kink_spin_plot.py            spin expectation of kink states at K/K'
blg_ribbon_kink_spin.png     output of the above
blg_ribbon_kink_spin_data.npz
kink_bz_spin_plot.py         full-BZ bands colored by lower-member <s_z>
blg_ribbon_kink_bz_spin.png  output of the above
blg_ribbon_kink_bz_spin_data.npz
kink_antikink_bz_spin_plot.py  full-BZ kink-antikink bands, spin-colored
blg_ribbon_kink_antikink_bz_spin.png
blg_ribbon_kink_antikink_bz_spin_data.npz
kink_antikink_bz_bulk_plot.py  W = 3, 4 nm + projected bulk continuum
blg_ribbon_kink_antikink_bz_spin_W3.0.png / _W4.0.png
blg_ribbon_kink_antikink_bz_spin_W3.0_data.npz / _W4.0_data.npz
blg_ribbon_bulk_projection.npz
blg_ribbon_bulk_bands.png     bulk BLG bands, same Hamiltonian
blg_ribbon_bulk_bands_data.npz
bulk_spin_plot.py            bulk <s_z> near K and K'
blg_ribbon_bulk_spin.png     output of the above
blg_ribbon_bulk_spin_data.npz
bulk_soc_angles.py           bulk SOC vs twist angle (arXiv:2609.25305)
blg_ribbon_bulk_soc_angles.png / _data.npz
bulk_spin_angles.py          K/K' lower-spin bands for the four angles
blg_ribbon_bulk_spin_angles.png / _data.npz
bulk_spin_angles_negsv.py    same with lambda_SV sign reversed
blg_ribbon_bulk_spin_angles_negsv.png / _data.npz
bulk_mass_sweep.py           theta=20 deg, Delta0 = 5/50/100/500 meV
blg_ribbon_bulk_mass_sweep.png / _data.npz
bulk_mass_sweep_negsv.py     same with lambda_SV < 0
blg_ribbon_bulk_mass_sweep_negsv.png / _data.npz
wide_ribbon_kink_plots.py    100-chain kink & kink-antikink, shift-invert
blg_ribbon_kink_wide_spin.png / _data.npz
blg_ribbon_kink_antikink_W4.0_wide_spin.png / _data.npz
kink_periodic_dispersions.py periodic (torus) kink near K/K'
blg_ribbon_kink_periodic_dispersions.png
blg_ribbon_kink_periodic_d_*_data.npz
kink_isolated_dispersions.py isolated kink (open ribbon, no seam)
blg_ribbon_kink_isolated_dispersions.png
blg_ribbon_kink_isolated_d_*_data.npz
kink_isolated_bulk_dispersions.py wider q/E window with bulk bands
blg_ribbon_kink_isolated_bulk_dispersions.png
blg_ribbon_kink_isolated_bulk_d_*_data.npz
kink_vs_bulk_spin.py      kink vs bulk spin, q = +/-0.5 nm^-1
blg_ribbon_kink_vs_bulk_spin.png / _data.npz
kink_all_bands_spin.py    all bands colored by lower-member <s_z>
blg_ribbon_kink_all_bands_spin.png / _data.npz
edge_potential_scan.py    shift the armchair edge states
blg_ribbon_edge_shift.png / _data.npz
kink_edge04_spin.py       kink with V_edge=0.4 eV; colour=spin, size=weight
blg_ribbon_kink_edge04_spin.png / _data.npz
kink_100_lamsv02_noedge.py  100 chains, lambda_sv=+0.2 meV, V_edge=0
blg_ribbon_kink_100_lamsv02_noedge.png / _data.npz
kink_100_lamsv02_topremove.py  same, top-layer edge atoms removed
blg_ribbon_kink_100_lamsv02_topremove.png / _data.npz
kink_edge04_150_lamsv02.py  150 chains, lambda_sv=+0.2 meV, V_edge=0.4
blg_ribbon_kink_150_lamsv02.png / _d_*_data.npz
kink_antikink_150_edge04.py 150 chains, kink-antikink W=4, lambda_sv=1 meV
blg_ribbon_kink_antikink_150_edge04.png / _data.npz
kink_antikink_150_edge04_noSOC.py  same with zero SOC
blg_ribbon_kink_antikink_150_edge04_noSOC.png / _data.npz
kink_antikink_field_dispersion.py  in-plane field F(y-y0) dispersion
blg_ribbon_kink_antikink_field.png / _data.npz
kink_field_step.py          single kink, potential step across kink
blg_ribbon_kink_field_step.png / _data.npz
kink_w1nm_stark.py          1 nm kink, uniform Stark field
blg_ribbon_kink_w1nm_stark.png / _data.npz
lattice_schematic.py      lattice/geometry schematic
blg_ribbon_lattice_schematic.png
01_delta_sweep/              study 1: Delta0 sweep
02_kink_antikink/            study 2: Delta0 and W sweep
```

The two new studies use a wall width `w = 0.15 nm` instead of the
original 0.05 nm.  The wider wall avoids lattice-commensurability
oscillations when the two domain walls are moved across discrete zigzag
chains; single-kink energies change by only a few meV (checked over the
full `Delta0` range).  The original 0.05 nm figure is kept as the
initial demonstration.

## Mass profiles

Single kink:

```
Delta(y) = Delta0 * tanh((y - y0) / w)
```

Kink–anti-kink (two sign changes, central `+Delta0` domain of width W):

```
Delta(y) = Delta0 * [ tanh((y-y0+W/2)/w)
                    - tanh((y-y0-W/2)/w) - 1 ]
```

On-site energies are `-Delta/2` on A and `+Delta/2` on B in both layers
(layer-symmetric staggered mass, Eq. S1).  For the kink–anti-kink study
the profile is centred at the ribbon centre, `y0 = -0.178 nm`.

## Definitions used in the analysis

* **Interface weight** `P`: fraction of `|psi|^2` inside a mask around
  the interface (single kink: `|y| < 1 nm`; two walls: two strips of
  half-width 0.8 nm around each wall).
* **Wall-localized state**: `P >= 0.35-0.45` (depending on the study)
  **and** `P - P_edge >= 0.10-0.15`, where `P_edge` is the weight in the
  outer 0.9 nm of the ribbon.  This rejects ribbon edge states, which
  lie near `E = 0` and would otherwise contaminate the inner-level
  classification.
* **Level**: the two nearly degenerate spin partners of an interface
  state are grouped together (energy tolerance 2 meV).
* **<s_z>**: `sum_up |psi|^2 - sum_down |psi|^2`, normalized to
  `[-1, 1]`.  Each level has two members with opposite `<s_z>`.
  `S_low` denotes the value of the lower-energy member, i.e. the
  selected ground state of the spin-split pair.
* **Fermi velocity**: central difference `dE/dk` at the valley,
  `delta_k = 0.004 nm^-1`, with the states at `k +/- delta_k` matched by
  maximal wavefunction overlap so that spin partners are not swapped.
* **Interface gap**: energy difference between the lowest positive and
  the highest negative wall-localized level.  K and K' spectra are
  degenerate by time-reversal symmetry; spin expectations and
  velocities reverse sign between the valleys.

## Model verification

The SOC and mass terms were checked against Eq. S1 and the companion
continuum papers (Gmitra–Fabian PRB 92, 155403; Konschuh et al. PRB 85,
115423; Perkins–Veneri–Ferreira PRB 109, L241404; arXiv:2612.11954):

* Intrinsic/Ising term: sign structure, `1/(3 sqrt 3)` factor, sublattice
  resolution `lambda_A = lambda_int + lambda_sv`,
  `lambda_B = lambda_int - lambda_sv`, and C3 symmetry all verified
  numerically at K (diagonal values `±0.058, ±0.142, ±0.042 meV` for
  A1, B1, A2/B2).
* Rashba term: the bond vector is now normalized; without it the
  coupling was too weak by `a_CC = 0.142 nm` (7.04x).
* Mass term: the earlier code used `+Delta` on A and `-Delta` on B
  (opposite sign, twice the Eq. S1 amplitude).  With that sign the
  electron states sat in the bottom, non-proximitized layer.  The
  present convention puts them in the top layer and gives the paper's
  spin splittings, `2(lambda_int - lambda_sv) = 284 ueV` for the
  conduction band and `2 lambda_int = 84 ueV` for the valence band at
  `Delta0 = 0.1 eV`, `U = 20 meV`.
* Valley labels now follow the ribbon convention: `kx = +2pi/(3A)`
  (projected) is K.

## Numerical note

The spin-resolved analysis uses `DoubleSolver` in `blg_ribbon_model.py`,
which rebuilds the pybinding Hamiltonian and diagonalizes it with
`scipy.linalg.eigh` in double precision.  Pybinding's LAPACK solver
returns complex64 eigenvectors with a residual of order 1 ueV; the
smallest spin splittings here can be comparable, so single-precision
eigenvectors mix the spin partners and produce spurious K/K' asymmetries
in `<s_z>`.  With the double solver the K/K' mismatch is below `1e-9`
for the spin expectation and below `1e-6 m/s` for the velocity.

For the 100-chain ribbon (800 sites) the spectrum is computed with
`ShiftInvertSolver`, which uses `scipy.sparse.linalg.eigsh` with
shift-and-invert (`sigma = 0`) on a complex128 sparse Hamiltonian.  It
returns the 96 eigenpairs closest to `E = 0` instead of all 800.  At K
the shift-invert energies agree with a dense `numpy.linalg.eigh`
diagonalization to a few ueV, and the spin expectation to `1e-8`; K/K'
time-reversal symmetry holds to `1e-14` in energy and `1e-10` in spin.

## How to run

```bash
source /home/lcovaci/miniconda3/etc/profile.d/conda.sh
conda activate base

cd "/home/lcovaci/Documents/Default Project"
python kink_spin_plot.py
python kink_bz_spin_plot.py
python kink_antikink_bz_spin_plot.py
python kink_antikink_bz_bulk_plot.py
python bulk_spin_plot.py
python bulk_soc_angles.py
python bulk_spin_angles.py
python bulk_spin_angles_negsv.py
python bulk_mass_sweep.py
python bulk_mass_sweep_negsv.py
python wide_ribbon_kink_plots.py
python kink_periodic_dispersions.py
python kink_isolated_dispersions.py
python kink_isolated_bulk_dispersions.py
python kink_vs_bulk_spin.py
python kink_all_bands_spin.py
python edge_potential_scan.py
python kink_edge04_spin.py
python kink_100_lamsv02_noedge.py
python kink_edge04_150_lamsv02.py
python kink_antikink_150_edge04.py
python kink_antikink_150_edge04_noSOC.py
python kink_antikink_field_dispersion.py
python kink_field_step.py
python kink_w1nm_stark.py

cd 01_delta_sweep
python run_delta_sweep.py

cd ../02_kink_antikink
python run_kink_antikink_sweep.py
```

## Key results

**Single kink (`Delta0 = 0.5 eV`, `w = 0.15 nm`).**  Interface levels at
−157.8 and +114.4 meV, `|S| = 0.13/0.14`, velocities
`−7.86/−7.17 x 10^5 m/s` at K.  At K' the spins and velocities reverse
sign.  The states are roughly 50/50 layer-mixed and only weakly
polarized along z because the corrected Rashba coupling (1 meV) is much
larger than `lambda_sv`.

**Full-BZ spin-resolved kink bands (`w = 0.05 nm`).**
`kink_bz_spin_plot.py` reproduces the full-zone interface-band panel of
the original demonstration and colors each interface level by the
`<s_z>` of its lower-energy spin member.  At K the two interface levels
sit at −156.4 and +115.9 meV with `S_low = +0.13/+0.14`; at K' the same
levels carry the opposite sign.

**Full-BZ kink–antikink bands (`Delta0 = 0.1 eV`, `W = 2.0 nm`).**
`kink_antikink_bz_spin_plot.py` shows the two-wall spectrum over the full
zone with the wall-localized levels colored by the lower-member
`<s_z>`.  At K the six wall levels are at −522, −496, −217, +261, +535
and +557 meV, with `S_low = +0.98, +0.27, +0.19, +0.16, +0.69, +0.18`;
K' reverses all six signs.  The gray bands near `E = 0` are edge states,
rejected by the wall-minus-edge criterion.

**W = 3 and 4 nm with the bulk continuum (`Delta0 = 0.1 eV`).**
`kink_antikink_bz_bulk_plot.py` repeats the full-zone spin-colored plot
for `W = 3.0` and `4.0 nm` and shades the projected 2D bulk continuum of
the same Hamiltonian (uniform `±Delta0`) behind it.  At K the wall
levels are

| W (nm) | levels at K (meV) | `S_low` at K |
|---|---|---|
| 3.0 | −523, −497, −217, +261, +535, +557 | +0.96, +0.26, +0.17, +0.17, +0.71, +0.19 |
| 4.0 | −519, −500, −219, +262, +538, +554 | +0.93, +0.29, +0.16, +0.18, +0.71, +0.20 |

K' reverses every sign to within `1e-9`.  The bulk projection has its
minimum gap at `k = ±8.51 nm^-1` (`120 meV`); the near-zero dotted bands
are ribbon edge states inside that gap, while the colored wall levels
lie in the bulk continuum.  The separate bulk figure shows the same
8-band Hamiltonian along Gamma-K-M-Gamma, with a zoom on the K point.

**Bulk spin expectation (`Delta0 = 0.1 eV`).**  `bulk_spin_plot.py`
evaluates the bulk spectrum along `Gamma -> K` and `Gamma -> K'` over
`q = ±0.45 nm^-1` and colors the lower member of each spin doublet by
`<s_z>`.  The conduction doublet is top-layer and split by
`2(lambda_int-lambda_sv) = 284 ueV`; the valence doublet is bottom-layer
and split by `2 lambda_int = 84 ueV`.  At K the lowest conduction state
has `S = +1` and the highest valence `S = -1`; K' reverses both.  Away
from the valley Rashba mixing reduces `|S|`, and the inner conduction
branch changes sign near `q ~ 0.35 nm^-1`.  Upper partners are omitted
from the figure but are stored in the npz file.

**Wide ribbon (100 chains, `Delta0 = 0.1 eV`).**
`wide_ribbon_kink_plots.py` uses the 21.4-nm ribbon (800 sites) and the
shift-invert window solver.  The single kink has wall-localized levels
at K at −735, −551, −393, −178, −39, +420, +524 and +583 meV with
`S_low = +0.60, +0.74, +0.88, +0.94, +0.26, +0.98, +1.00, +0.87`
(K' reverses); the deep levels are strongly polarized, the shallow one
at −39 meV only weakly.  The kink-antikink with `W = 4.0 nm` has levels
at −386, −250, −27, +290 and +422 meV with
`S_low = +1.00, +1.00, +0.90, +0.92, +0.97`.  The wide ribbon removes
the edge-state/wall-state hybridization of the 30-chain geometry.

**Periodic kink dispersions (`Delta0 = 0.1, 0.05, 0.025 eV`).**
`kink_periodic_dispersions.py` makes the 100-chain ribbon periodic in
both directions by building a supercell along the width and using full
translational symmetry.  A single monotonic kink cannot be periodic:
the wrap connects `-Delta0` to `+Delta0`, so the torus contains the
smooth kink at `y0 = L/2` and a compensating seam wall at `y = 0`.  The
near-zero in-gap bands (about `+/-10 meV`) are the kink interface
states; over `q = +/-0.06 nm^-1` around K they are nearly flat, with
the pair splitting resolved at the 1-2 meV level.  K' is the exact
time reverse (energy mismatch `~4e-16 eV`, spin mismatch `~2e-12`).
The bands at `|E| ~ 0.1 eV` are bulk/seam states outside the small-
`Delta0` gap.  A truly isolated single kink requires an open ribbon
with the edge states projected out, since periodicity always adds a
second wall.

**Isolated kink, no seam (`Delta0 = 0.1, 0.05, 0.025 eV`).**
`kink_isolated_dispersions.py` uses the open 100-chain ribbon with the
kink at its centre and keeps only states whose weight in a 2 nm window
around the kink exceeds their weight in the outer 2 nm of each edge.
This removes the armchair edge states without introducing a seam.  The
kink has two bound levels at K:

| `Delta0` (eV) | level (meV) | `S_low` | level (meV) | `S_low` |
|---|---|---|---|---|
| 0.100 | -178.1 | +0.94 | -38.7 | +0.25 |
| 0.050 | -172.7 | +0.93 | -34.8 | +0.28 |
| 0.025 | -171.0 | +0.92 | -34.5 | +0.31 |

Each level is a spin doublet split by 0.1-0.3 meV; K' reverses the
spins exactly.  Over `q = +/-0.06 nm^-1` (61 points per valley, half
the previous grid) the bands are nearly flat, with a bandwidth of only
1-2 meV: the states are localized at the kink and sit inside the gap,
so their in-plane dispersion is weak.  The shallow level is only weakly
polarized because it lies close to the bulk continuum and mixes with
it.

**Isolated kink with dispersing bulk bands (`Delta0 = 0.1, 0.05, 0.025 eV`).**
`kink_isolated_bulk_dispersions.py` repeats the open-ribbon kink scan
over a wider window, `q = +/-0.20 nm^-1` (61 points, `Delta q =
0.0067 nm^-1`) and `|E| <= 0.50 eV`.  Non-edge window states are drawn
as gray dots, so the bulk bands are visible dispersing (for example the
bands near `+/-0.2` and `+/-0.4 eV`); kink-localized states are
colored.  At K the kink levels are at −393, −178, −39 and +420 meV
(`S_low = +0.89, +0.94, +0.25, +0.98`); K' reverses the spins.  The
shallow −39 meV level is weakly polarized and disperses most; the deep
−178 meV level stays flat.

**Kink vs bulk spin character (`Delta0 = 0.1 eV`, q = +/-0.5 nm^-1).**
`kink_vs_bulk_spin.py` compares the isolated kink with the bulk bands
over `q = +/-0.5 nm^-1` and `|E| <= 0.4 eV`.  In the bulk, the
conduction and valence states at a given valley have opposite spins:
they reside in different layers (top vs bottom) and the proximity SOC
is layer-selective, so at K the top-layer conduction band is spin-up
while the bottom-layer valence band is spin-down (K' reverses both).
The kink states behave differently: at K all kink levels, both
hole-like (-0.39, -0.18, -0.04 eV) and electron-like (+0.42 eV), have
`S_low > 0`, and at K' all have `S_low < 0`.  The spin of a wall state
follows the valley, not the sign of its energy: the wall mixes the two
layers and the Ising term acts as a valley Zeeman field on the bound
state.  There is therefore no electron-hole spin reversal for the kink
states.  The polarization magnitude still varies with layer mixing:
about 0.9 for the deep -0.18 and -0.39 eV states, 0.25 for the shallow
-0.04 eV state, and about 1 for +0.42 eV.

**All bands with spin (`Delta0 = 0.1 eV`, q = +/-0.5 nm^-1).**
`kink_all_bands_spin.py` shows every ribbon state in the window, with
each band represented by the lower member of its spin doublet and
colored by `<s_z>`.  The interface bands in the kink-selected plots
"stop" because the selection requires the weight in the 2 nm kink
window to exceed the edge weight by 0.05 and to be at least 0.15.  Once
a wall branch reaches the bulk continuum edge, hybridization spreads
the wavefunction into the bulk, the kink weight falls below that
threshold, and the state is no longer counted as interface - although
the band itself continues, as the all-bands plot shows.  Inside the gap
the wall states are well defined; outside it they become bulk
resonances.  At K most lower members are spin-up (red) and at K' spin-
down (blue); near the gap edges the colors alternate where bands with
different layer character cross.

**Moving the edge states.**  The four flat bands near `E ~ 0.04-0.13 eV`
are armchair edge states.  `build_model` now accepts
`edge_potential` and `edge_width`: an onsite energy added to the
outermost `edge_width` nanometres of both edges.  A positive potential
pushes the edge states up without moving the kink states appreciably.
From `edge_potential_scan.py`, `V_edge = +0.2 eV` on the outer 1 nm
moves the edge manifold from about `+35...+133 meV` to `+92...+250 meV`,
while the kink levels shift by only ~5 meV.  The scan figure shows the
edge states (blue) moving roughly linearly with `V_edge` and the kink
states (red) staying fixed.  Alternatives are a different edge
termination, chemical passivation, or a layer-selective edge potential;
periodic boundaries remove the edges but introduce the seam wall.

**Kink with `V_edge = 0.4 eV`.**  `kink_edge04_spin.py` repeats the
open-ribbon kink calculation with a +0.4 eV potential on the outer 1 nm
of both edges.  Colour is `<s_z>` (lower member of each spin doublet);
point size is the kink weight `P_kink`, with bulk and edge states at the
minimum size.  At K the kink levels move to −152, −31 and +49 meV
(`S_low = +1.00, +0.31, +0.25`); K' reverses the spins.  The edge states
are pushed to ±0.1-0.3 eV and drawn at minimum size.  The +0.4 eV edge
potential shifts the deep kink level from −178 to −152 meV and pulls a
new +49 meV wall state into the gap; the shallow −31 meV state is the
most strongly wall-localized.  Bulk and edge states remain at the
minimum marker size, while the wall states grow.

**`lambda_sv = +0.2 meV`, 100 chains, no edge potential.**
`kink_100_lamsv02_noedge.py` repeats the kink map with the opposite
spin-valley sign.  At K the lower members are now spin-down (blue) and
at K' spin-up (red), the reverse of the `lambda_sv = -0.1 meV` case.
The kink levels at K are at −178.1 meV (`S_low = -0.98`, `P_kink =
0.21`) and −38.8 meV (`S_low = -0.49`, `P_kink = 0.41`); the edge
states at +35/+59/+75/+133 meV are drawn at minimum size.  The larger
`|lambda_sv|` also increases the kink spin splitting to about 0.2 meV.
The 150-chain version with `V_edge = 0.4 eV` is
`blg_ribbon_kink_150_lamsv02.png`.

**Top-layer edge atoms removed (`100` chains, `lambda_sv=+0.2 meV`).**
`kink_100_lamsv02_topremove.py` removes the outermost top-layer atoms at
both armchair edges (`A1` at the bottom, `B1` at the top) and solves the
reduced Hamiltonian.  The four flat armchair edge bands at
+35...+133 meV disappear.  The shallow kink state survives at −23 meV
(`P_kink=0.30`, `P_edge=0.09`); the deep kink level at ≈−178 meV loses
its wall localization and merges into the bulk (`P_kink ≈ P_edge`).
At K the lower members are spin-down and at K' spin-up, as expected for
`lambda_sv>0`.  Removing the bottom-layer edge atoms instead leaves the
edge states in place.

**Bulk SOC vs twist angle (arXiv:2609.25305).**
`bulk_soc_angles.py` uses the harmonic fit of Table 3 of
arXiv:2609.25305 (graphene/MoS$_2$, no charge-transfer dipole):

| theta | lambda_SV (meV) | lambda_R (meV) |
|---|---|---|
| 0 deg | +0.276 | 0.091 |
| 10 deg | +0.339 | 0.183 |
| 20 deg | +0.465 | 0.204 |
| 30 deg | 0.000 | 0.089 |

The figure shows the electron and hole bands together near K over
`q = +/-0.5 nm^-1` and `|E| <= 300 meV`, for the four angles, colored by
`<s_z>` (bulk BLG, uniform `Delta0=0.1 eV`).  The gap is about 120 meV.
The conduction doublet is strongly spin-split and grows with
`lambda_SV` (about 0.47, 0.59, 0.84 and 0 meV at 0, 10, 20 and 30
degrees); the valence doublet is split by only about 0.1 meV because it
lives in the bottom layer, while `lambda_SV` acts on the top layer.  At
30 degrees `lambda_SV` vanishes and the conduction doublet becomes
degenerate.

**Bulk spin-resolved bands vs twist angle.**
`bulk_spin_angles.py` reproduces the old K/K' lower-spin plot for the
four angles of arXiv:2609.25305: top row K, bottom row K', E vs q over
`+/-0.4 nm^-1`, `|E| <= 600 meV`, colour = lower-member `<s_z>`.  For
`theta < 30 deg` the K bands are spin-down and the K' bands spin-up,
i.e. spin-valley locking.  Because `lambda_SV > 0` here, the conduction
and valence lower members have the *same* spin at a given valley
(spin-down at K), unlike the earlier `lambda_SV < 0` case where they
were opposite.  At 30 deg `lambda_SV = 0`: the doublets become
degenerate and the lower-member colour is no longer valley-locked.

**Same with negative `lambda_SV`.**  `bulk_spin_angles_negsv.py` flips
the sign of the angle-dependent `lambda_SV` (keeping `lambda_R`).  The
spin pattern reverses: at K the conduction band is now spin-up (red)
and at K' spin-down (blue).  The valence bands show the opposite spin
near the valley, so electron and hole lower members are anti-aligned,
as in the earlier `lambda_SV=-0.1 meV` bulk plot.  At larger `|q|` the
valence bands show a spin-texture reversal (red segments) where the
doublets approach.  At 30 deg `lambda_SV=0` and the pattern is again
not valley-locked.

**Mass sweep at theta=20 deg.**  `bulk_mass_sweep.py` and
`bulk_mass_sweep_negsv.py` use `lambda_SV = +/-0.465 meV`,
`lambda_R = 0.204 meV` and `Delta0 = 5, 50, 100, 500 meV`.  The K band
edges are `+12.0/-12.5`, `+34.5/-35.0`, `+59.5/-60.0` and
`+259.5/-260.0` meV, i.e. a gap of about `Delta0 + U` with
`U = 20 meV` (25, 70, 120, 520 meV).  The spin splittings are
independent of the mass: 0.85 meV for the conduction doublet and
0.08 meV for the valence doublet at every `Delta0`.  Changing the sign
of `lambda_SV` leaves the edges and splittings unchanged and reverses
the spin colours: positive `lambda_SV` gives spin-up conduction and
spin-down valence, negative gives the opposite, with a spin-texture
reversal on the valence band at larger `|q|`.

**Kink-antikink, 150 chains, strong SOC.**
`kink_antikink_150_edge04.py`: `W=4 nm`, `Delta0=0.1 eV`,
`lambda_SV=1 meV`, `lambda_R=0.3 meV`, `V_edge=0.4 eV`.  At K the
wall-localized levels are at −21.4 and −19.9 meV with `S=-1/+1`, a
spin splitting of 1.52 meV; K' reverses the spins.  The wall states are
drawn with large markers and show avoided crossings near
`q ~ 0.1-0.2 nm^-1`; edge states are pushed away by the 0.4 eV edge
potential.  The kink-antikink still provides level structure (bonding/
antibonding) rather than an additional spin splitting: the spin
splitting follows `lambda_SV`.

**Same kink-antikink with zero SOC.**  `kink_antikink_150_edge04_noSOC.py`
sets `lambda_int = lambda_sv = lambda_R = 0`.  The orbital bands and wall
localization are unchanged, but the wall levels are now a single
degenerate pair at −20.655 meV (P_wall=0.21).  The spin colour in the
figure is arbitrary/speckled because the up and down states are exactly
degenerate, so the eigensolver returns arbitrary linear combinations.
Switching SOC back on (`lambda_SV=1, lambda_R=0.3 meV`) splits this
level into −21.42 and −19.90 meV (1.52 meV) with opposite spins,
centred on the same −20.66 meV.  K and K' have identical energies; only
the spin labels differ when SOC is present.

**In-plane field dispersion.**  `kink_antikink_field_dispersion.py` adds
`F(y-y0)` to the 150-chain kink-antikink (`V_edge=0.4 eV`, `W=4 nm`,
`Delta0=0.1 eV`, `lambda_SV=1 meV`, `lambda_R=0.3 meV`) for
`F = 0, 0.01, 0.02, 0.05 eV/nm` (drops across W of 0, 40, 80, 200 meV)
and plots the K-valley dispersion, colour = spin, size = wall weight.
With increasing F the wall levels Stark-shift and localize on one wall,
left/right wall branches separate and cross, avoided crossings with
bulk states appear, and the level density in the window increases.  The
spin splitting of each wall doublet stays ~1 meV (set by `lambda_SV`);
the field is a spin-independent orbital knob.

**Single kink with an in-plane step across the kink.**
`kink_field_step.py` applies `V(y) = (W/2) tanh((y−y0)/w)` with
`W = 5, 10, 25, 50 meV` (100 chains, `Delta0=0.1 eV`,
`lambda_SV=0.5 meV`, `lambda_R=0.1 meV`, `V_edge=0.4 eV`).
Because the step is odd about the kink, the symmetric wall state has
almost no first-order Stark shift: the deep level stays near −152 meV,
the shallow level moves +49 → +40 meV at `W=50 meV`, and the higher
+166 meV level moves to +110 meV; the spin splitting (~0.5 meV) is
unchanged.  The main effect is on the higher wall branches and the
avoided crossings, not on the low-lying kink doublet.

**1 nm kink with a uniform Stark field.**  `kink_w1nm_stark.py` uses
the kink width `w = 1 nm` and a uniform in-plane field
`V(y) = F(y-y0)` with drops across the 1 nm kink of 5, 10, 25, 50 meV
(`F = 0.005, 0.010, 0.025, 0.050 eV/nm`), 100 chains, `Delta0=0.1 eV`,
`lambda_SV=0.5 meV`, `lambda_R=0.1 meV`, `V_edge=0.4 eV`.  The kink
levels shift strongly and undergo avoided crossings: at K the shallow
level moves from +48 meV (F=0) to −29, −85, −128 and −315 meV as F
increases; the spin splitting stays ~0.5 meV and K/K' remain
degenerate.  The dispersion shows the wall branches tilting and
anticrossing with bulk states.

**GPU solver.**  `gpu_solver.py` provides `GPUBatchSolver(model,
batch_size=32, devices=None)`: the pybinding Hamiltonians for a batch of
k-points are assembled on the CPU, stacked as dense complex128 matrices,
moved to the GPU and diagonalized with batched `torch.linalg.eigh`.
`iter_batches(ks)` yields `(ks_batch, evals, evecs)` on the GPU;
`mask_weights` and `spin_expectation` compute weights and `<s_z>` on the
GPU as well.  Multiple GPUs can be used by passing
`devices=["cuda:0", "cuda:1"]` (batches are spread round-robin);
by default the GPU with the most free memory is chosen.
Compared with the CPU double solver on 100 chains (800 sites):
max `|dE| = 1.6e-14 eV`, max `|d<s_z>| = 9.4e-11`; 64 k-points with
batch 32 take 6.98 s on a GTX 1080 versus ~59 s extrapolated on the CPU
(~8.5x faster).  150 chains (1200 sites), 16 k-points, batch 16:
4.37 s.

**Split-gate kink.**  `kink_gate_field.py` implements the two split
gates with reversed polarity (`U(y)=2V tanh`, `V=50 meV`, `w=1 nm`) and
the common-mode step `DeltaV = 5, 10, 25, 50 meV`; the K-valley
dispersion is in `blg_ribbon_kink_gate_field.png`.

**Smoother split-gate kink (150 chains, w=2 nm, GPU).**
`kink_gate_field_150_w2nm_gpu.py` repeats the split-gate kink with the
batched GPU solver: 150 chains, wall width 2 nm, `V=50 meV`,
`DeltaV = 5, 10, 25, 50 meV`, `lambda_SV=0.5 meV`, `lambda_R=0.1 meV`,
`V_edge=0.4 eV`, 101 q-points per DeltaV.  The whole 4 x 101 scan takes
~111 s on one GTX 1080 (vs ~10 min on the CPU).  The smoother wall
gives clean wall branches crossing E=0.  At K the low wall levels move
from -25/+40 meV (dV=5) to -32/+48 meV (dV=50) with a spin splitting of
~0.5 meV (lower members spin-down); additional wall branches appear at
-87, -131 and -133 meV as dV grows.

**Layer-selective common-mode step (150 chains, w=2 nm, GPU).**
`kink_gate_field_150_w2nm_layerselect_gpu.py` applies the common-mode
step `dV` to the top layer only, while the bottom layer only sees the
reversed-polarity layer potential `+/-V`.  K-point wall levels for
`dV=5,10,25,50 meV`: near-gap levels move from -23/+41 to -17.5/+51
meV; the deep branches move from -221/-172 to -210/-161 meV and a new
branch appears at -118 meV at `dV=50 meV`.  The top-layer-only
perturbation shifts the deep and excited wall branches more than the
symmetric centered step (which left the deep levels fixed), because it
couples directly to the layer polarization of the kink state.  The
4 x 101 scan takes ~107 s on one GTX 1080.

**Delta0 sweep (study 1).**  Grid now `Delta0 = 0.40 ... 0.90 eV`.  The
interface gap grows monotonically from 251.8 to 328.6 meV.  The lower
level's `|S|` falls from 0.133 to 0.111, the upper from 0.154 to 0.110.
The lower-level velocity goes from −0.74 to −0.90, the upper from −0.64
to −0.94, in units of `10^6 m/s` (signs reverse at K').  Below 0.40 eV
the positive interface branch is not wall-localized.

**Kink–anti-kink (study 2).**  For `Delta0 >= 0.45 eV` the inner gap
decreases monotonically with W; at `Delta0 = 0.5 eV` it drops from 333
to 153 meV for `W = 1.2 -> 3.0 nm`, and at 0.9 eV from 424 to 243 meV.
At `Delta0 = 0.35 eV` it is nearly W-independent (516 -> 487 meV).  At
`Delta0 = 0.4 eV` the curve is non-monotonic because the near-zero pair
becomes edge-hybridized and the selected wall pair switches; the same
crossover gives the steps near `W ~ 1.8` and `2.6 nm` at intermediate
`Delta0`.  Inner `|S|` spans 0.15–0.65 (the negative inner level has
`S_low = +0.15 ... +0.91`, the positive one `-0.49 ... +0.24`), and
inner `|v_F|` grows with W for `Delta0 >= 0.45 eV`, with
`0.5-0.6 x 10^6 m/s` at `W = 3 nm`.

**Magnetic exchange and valley degeneracy (kink-antikink filter).**
`kink_magnetic_exchange.py` adds an out-of-plane exchange
`H = Delta(y) s_z` to the best 200-chain kink-antikink configuration,
with profiles: uniform Zeeman, top-layer only, layer-antisymmetric,
sublattice-selective (A vs B), low-energy-orbital (A1 vs B2),
wall-localized, and sign-changing across the domain.  It also tests an
in-plane spin-flip exchange `t_ex s_x/s_y` on all sites or the top layer
only.  Full results are in `MAGNETIC_EXCHANGE_REPORT.md` (figures
`blg_ribbon_kink_magnetic_exchange_{zeeman,inplane,dispersion}.png`).
Key results: a spin-only exchange (uniform Zeeman, top-layer, wall)
transfers spin splitting from K' to K (`ds(K') - ds(K) = -2 ds0`),
whereas a sublattice-selective exchange transfers it the other way
(`+2 ds0`): at 4 meV, `ds(K)=0.34` and `ds(K')=6.21 meV` versus
`10.94/5.06` for the uniform case.  The Kramers-pair centroid stays
degenerate to <0.4 meV up to 32 meV exchange because `m tau_z s_z` is
traceless in spin and valley - the valley-odd effect is a
redistribution of the spin splitting, not a rigid K/K' shift.  Wall
weight stays 0.56 and edge weight <1e-3 up to ~16 meV.  In-plane
exchange rotates the spin axis and quenches `<s_z>` for
`t_ex >= 2 meV` (purity 1 -> 0), while the top-layer-only in-plane term
does not couple to the near-gap pair.


**Layer-selective exchange/SOC valley filter.**  `layered_model.py`
extends the lattice with per-layer `lambda_int`, `lambda_SV` and
`lambda_R`, and provides `select_wall_doublet`; with the defaults it
reproduces the original Hamiltonian exactly.  `layer_soc_exchange_*.py`
study the configuration with magnetic exchange only in the top layer
and SOC only in the bottom layer, at 200 chains.  Full results in
`LAYER_SOC_EXCHANGE_REPORT.md`.  Key results: bottom-layer `lambda_SV`
sets the zero-field wall splitting `ds0 = 0.525 lambda_SV_bottom` meV
(wall state 74% top layer, 26% bottom), and the top-layer exchange
transfers it between valleys, `ds(K)=ds0+2 w_top Delta_Z`,
`ds(K')=|ds0-2 w_top Delta_Z|`.  Tuning `Delta_Z* = ds0/(2 w_top)`
cancels the splitting in one valley while the other reaches `2 ds0`;
e.g. at `lambda_SV_bottom=10 meV`, `Delta_Z=3.5 meV`, `Delta0=0.2`,
`W=4 nm`: ds(K)=10.41, ds(K')=0.09 meV, purity 1, P_wall 0.80.  The
sign of `lambda_SV` or `Delta_Z` selects which valley is split.
Geometry optimization (Delta0=0.4 eV, W=6 nm, w=0.5 nm, lambda_SV=10
meV, Delta_Z=11.32 meV) gives the best filter: ds(K)=21.24 meV,
ds(K')=0.01 meV (ratio 4e-4), purity 1.00, P_wall 0.92, P_edge<1e-3,
centroid split 0.18 meV (`layer_soc_exchange_final_dispersion.png`).
lambda_R_bottom and lambda_int_bottom are negligible; nonzero Rashba
mixes spins at the cancellation crossing, so lambda_R_bottom=0 keeps
purity exact.  The layer separation does not create a new valley-odd
term: the K/K' asymmetry follows the same spin-transfer law as a
uniform exchange with the layer weight setting the efficiency; the
rigid valley splitting stays small (<~1 meV for Delta_Z<=16 meV).


**Background lines in the dispersion figures.**  The small dots are
non-wall eigenstates in |E|<=0.2 eV: armchair-edge states (steep linear
branches crossing the gap, P_edge up to 0.8, all non-wall states with
|E|<0.1 eV) and bulk-continuum states only near the window edges
|E|>=0.15-0.2 eV (2D bulk gap ~0.18-0.24 eV for uniform Delta=0.4 eV;
no bulk states in the gap).  They are physical finite-ribbon states;
the edge potential shifts the edge band but does not empty the window.
`layer_soc_exchange_final_dispersion_clean.png` shows only the wall
states (colored, sized by wall weight) with edge/bulk states in faint
gray.


**Interlayer-potential kink-antikink (true gap 0.2 eV) + edge mass.**
Replaces the staggered mass Delta(y) by an interlayer potential profile
U(y) = U0[tanh((y-y0+W/2)/w)-tanh((y-y0-W/2)/w)-1], top layer +U/2,
bottom -U/2, domains of opposite layer polarization (+U0/-U0), no
bulk staggered mass.  The direct gap at K is U0 - lambda_SV_bottom, but
gamma3 trigonal warping makes the global gap smaller: at U0=0.21,
lambda_SV=10 meV the global gap is 160 meV (band edges -70.6/+89.5
meV).  The true 0.2 eV gap is obtained at U0=0.29 eV (global band
edges -89.1/+111.2 meV, gap 200.3 meV, 2D 8-band scan).  With top-layer
exchange and bottom-layer SOC (lambda_SV=10 meV, W=8 nm, w=1 nm,
200 chains) the retuned exchange is Delta_Z=14.40 meV and gives
ds(K)=23.59 meV, ds(K')=0.001 meV, purity 1.00, P_wall 0.69,
centroid split 0.42 meV.  An armchair-edge staggered mass
`edge_mass` (A -m/2, B +m/2 in the outer `edge_width`; negative m
means A +|m|/2, B -|m|/2) removes the armchair edge states from the
gap: at the true-gap configuration m=-3 eV over 1 nm gives zero edge
states in the true gap over the whole q range (m=0: 78; positive m
enhances them; the wall doublet is unchanged).  Final clean dispersion:
`interlayer_kink_clean_dispersion.png`; edge-mass scan:
`interlayer_kink_edge_mass_clean_scan.png`; details in
`INTERLAYER_KINK_REPORT.md`.
