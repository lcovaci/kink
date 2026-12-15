# Layer-selective spin-orbit / magnetic exchange filter

Top layer: out-of-plane magnetic exchange `Delta_Z s_z` (only).
Bottom layer: spin-orbit coupling (Rashba `lambda_R`, sublattice-resolved
intrinsic `lambda_SV`, intrinsic `lambda_int`).  Top layer has no SOC and
bottom layer has no exchange.

This realizes a layer/sublattice-asymmetric spin-dependent potential on
the kink-antikink ribbon.  All results use the batched GPU solver
(torch complex128), **200 chains = 1600 sites**, and the kink-antikink
geometry with `V_edge = 0.4 eV`.

## Model

`layered_model.py` provides `build_lattice_layered(layer_params)`, an
8-sublattice lattice where `lam_int`, `lam_sv` and `lam_R` are set
separately for the top and bottom layers.  With the defaults (all SOC in
the top layer) the Hamiltonian is identical to
`blg_ribbon_model.build_lattice` (max `|dH| = 0.0 eV`, checked in
`validate_reproduction`).  `select_wall_doublet` is a robust wall-pair
finder: opposite-spin states with `P_wall >= 0.5`, splitting
<= 35 meV, centroid closest to E = 0; the wall mask uses 3 nm windows
around both domain walls.

Scripts: `layer_soc_exchange_scan.py` (coarse 149-config scan),
`layer_soc_exchange_optimize.py` (fine Delta_Z tuning, geometry and U
scans), `layer_soc_exchange_final.py` (geometry comparison and final
dispersion), `layer_soc_exchange_diag.py` (layer-weight diagnostic).

## Zero-field splitting from bottom-layer SOC

At Delta_Z = 0 the wall doublet has `w_top` ~ 0.74 top-layer weight
(0.26 bottom) in the reference geometry (`Delta0=0.2 eV`, `W=4 nm`,
`w=1 nm`).  The bottom-layer `lambda_SV` therefore generates a smaller
splitting per meV than top-layer SOC:

| `lambda_SV` bottom (meV) | ds0 (meV) | w_top |
|---|---|---|
| 2 | 1.05 | 0.74 |
| 5 | 2.62 | 0.74 |
| 10 | 5.24 | 0.74 |
| 20 | 10.53 | 0.74 |

`ds0 = 0.525 * lambda_SV_bottom` meV (bottom weight 0.26), compared
with `~1.47 * lambda_SV_top` when SOC is in the top layer.
`lambda_R_bottom` (0-10 meV) and `lambda_int_bottom` (0.02 meV) have
negligible effect on the splitting and on the valley asymmetry
(`layer_soc_exchange_scan.png`).

## Top-layer exchange as a valley-selective spin-splitting knob

With top-layer exchange the two valleys acquire different spin
splittings:

```
ds(K)  = ds0 + 2 w_top Delta_Z
ds(K') = |ds0 - 2 w_top Delta_Z|
```

so the valley asymmetry `|ds(K) - ds(K')|` rises as `2 * 2 w_top Delta_Z`
and saturates at `2 ds0` for `Delta_Z >= ds0 / (2 w_top)`.
This is the same spin-transfer law as a uniform exchange; the
layer separation only sets the weight `w_top` and the achievable `ds0`.

At the tuning point

```
Delta_Z* = ds0 / (2 w_top)
```

the spin splitting of one valley is **cancelled** while the other valley
reaches **2 ds0**.  Fine scan (`layer_soc_exchange_fine.json`,
`layer_soc_exchange_optimize.png`, `layer_soc_exchange_final.json`):

| `lambda_SV` bottom | `Delta_Z*` | ds(K) | ds(K') | ratio | asym | purity | P_wall | centroid split |
|---|---|---|---|---|---|---|---|---|
| 2 meV | 0.8 meV | 2.16 | 0.05 | 0.024 | 2.11 | 1.00 | 0.80 | 0.00 |
| 5 meV | 1.8 meV | 5.21 | 0.04 | 0.008 | 5.17 | 1.00 | 0.80 | 0.03 |
| 10 meV | 3.5 meV | 10.41 | 0.09 | 0.008 | 10.32 | 1.00 | 0.80 | 0.11 |
| 20 meV | 7.2 meV | 21.19 | 0.08 | 0.004 | 21.11 | 1.00 | 0.80 | 0.46 |

(ds and centroid split in meV; `ratio = ds_small / ds_large`; geometry
`Delta0=0.2 eV`, `W=4 nm`, `w=1 nm`, U=20 meV, 200 chains.)

* **Spin purity is exactly 1 at the cancellation** when
  `lambda_R_bottom = 0`: spin is then a good quantum number and the two
  opposite-spin wall levels cross.  With nonzero bottom Rashba the
  near-degenerate pair mixes spins (`|S| ~ 0.7`) at the crossing.
* **The sign choice selects the valley.**  For `lambda_SV_bottom = +10`
  meV and `Delta_Z = +3.5` meV: `ds(K)=10.41`, `ds(K')=0.09` meV.
  Flipping either sign swaps the two: `lambda_SV = -10` or
  `Delta_Z = -3.5` gives `ds(K)=0.09`, `ds(K')=10.41` meV.
* **Rigid (centroid) valley splitting is small.**  The centroid split
  is 0.0-0.46 meV for Delta_Z up to 7 meV (0.11 meV at the reference
  tuned point; grows to ~1 meV only at Delta_Z = 16 meV / lambda_SV =
  20 meV).  The valley symmetry breaking is a redistribution of the spin
  splitting, not a rigid shift of the K and K' doublets.

## Geometry optimization

Increasing `Delta0` and the domain width `W` makes the wall states more
layer-balanced and more localized, boosting the bottom-SOC splitting:

| geometry | ds0 at lambda_SV=5 | w_top | tuned asym | P_wall |
|---|---|---|---|---|
| Delta0=0.1, W=4 | 1.69 | 0.83 | 3.38 | 0.60 |
| Delta0=0.2, W=4 | 2.62 | 0.74 | 5.25 | 0.80 |
| Delta0=0.4, W=4 | 3.64 | 0.64 | 7.29 | 0.92 |
| Delta0=0.4, W=2 | 1.25 | 0.88 | 2.49 | 0.89 |
| Delta0=0.4, W=8 | 5.48 | 0.45 | 10.96 | 0.84 |

(`layer_soc_exchange_geometry.png`, `layer_soc_exchange_geometry.json`;
`w=1 nm` rows shown; `w=0.5 nm` is marginally stronger.  The
Delta0=0.1, W=8 point is excluded from the plot: at the tuned exchange
a different doublet becomes the lowest one, violating the 2 ds0 bound.)

The layer potential U also tunes the layer balance: at lambda_SV=5,
Delta0=0.2, W=4, U=0.02/0.05/0.10 eV gives ds0 =
2.62/3.21/4.38 meV and tuned asym 5.25/6.42/8.76 meV (P_wall
0.80/0.75/0.61).  U=0 closes the gap and the wall doublet disappears
(`layer_soc_exchange_U.json`).

## Final optimized configuration (`lambda_SV_bottom = 10 meV`)

Candidates (`layer_soc_exchange_final.json`, `..._compare.png`):

| geometry | ds0 | `Delta_Z*` | ds(K) | ds(K') | asym | P_wall | P_edge |
|---|---|---|---|---|---|---|---|
| ref Delta0=0.2, W=4, w=1 | 5.24 | 3.56 | 10.49 | 0.00 | 10.49 | 0.80 | <1e-3 |
| Delta0=0.4, W=4, w=0.5 | 7.76 | 6.35 | 15.53 | 0.00 | 15.53 | 0.92 | <1e-3 |
| Delta0=0.4, W=4, w=0.5, U=0.1 | 10.28 | 10.57 | 20.55 | 0.02 | 20.53 | 0.88 | <1e-3 |
| **Delta0=0.4, W=6, w=0.5** | **10.62** | **11.32** | **21.24** | **0.01** | **21.23** | **0.92** | **<1e-3** |
| Delta0=0.4, W=8, w=0.5 | 10.83 | 11.81 | 21.66 | 0.01 | 21.65 | 0.85 | <1e-3 |
| Delta0=0.4, W=8, w=0.5, U=0.1 | 10.17 | 10.34 | 20.33 | 0.02 | 20.31 | 0.80 | <1e-3 |

**Recommended valley-selective spin filter (200 chains):**

```
kink-antikink Delta0=0.4 eV, W=6 nm, w=0.5 nm, U=20 meV, V_edge=0.4 eV
bottom-layer lambda_SV=10 meV, lambda_R=0, lambda_int=0.02 meV
top-layer exchange Delta_Z=11.32 meV
-> ds(K)=21.24 meV, ds(K')=0.01 meV (ratio 4e-4)
   purity=1.00, P_wall=0.92, P_edge<1e-3, centroid split 0.18 meV
```

Full dispersion: `layer_soc_exchange_final_dispersion.png` / `_data.npz`
(q in [-0.4, 0.4] nm^-1, both valleys): at K the large-marker wall
branches are split by ~21 meV, while at K' they are degenerate at the
same centroid.  A cleaned version with non-wall states suppressed is
`layer_soc_exchange_final_dispersion_clean.png`
(`layer_soc_exchange_clean_dispersion.py`).

### Background states in the dispersion plot

The small dots in the original dispersion figure are all non-wall
eigenstates inside |E| <= 0.2 eV.  Classifying them by their weight:

* **Armchair-edge states** (`P_edge > 0.3`, `P_wall ~ 0`): they form the
  steep linearly dispersing lines crossing the gap.  They make up
  essentially all non-wall states with |E| < 0.1 eV (144 per valley
  over the q range) and 244 per valley inside the window.  They are not
  bulk states and are not removed by the edge potential: increasing
  `V_edge` from 0.4 to 2.0 eV shifts the edge band but its bandwidth
  (~0.4 eV) still leaves branches inside |E| <= 0.2 eV.  The wall
  doublet metrics are unchanged by V_edge (ds(K)=21.24, ds(K')=0.01
  meV; P_wall=0.92) and edge states only weakly hybridize with the wall
  states (minimum wall-edge separation ~0.01 meV at some q).
* **Bulk continuum** (`P_wall`, `P_edge` both small, weight in the
  domains): only enters near the top/bottom of the window,
  |E| >= 0.15-0.2 eV (150 states at K, 120 at K').  A 2D bulk
  calculation with uniform Delta = +-0.4 eV gives a bulk gap of
  |E| ~ 0.18-0.24 eV, so there are **no bulk states in the gap** and in
  particular none with |E| < 0.1 eV.

The background is therefore physical (a finite ribbon has edge states
and a bulk continuum) and not an artifact, but it is not part of the
wall filter.  For a filter figure the right presentation is either to
hide non-wall states (`P_wall < 0.3`) or draw them faintly, as in the
cleaned figure; one can also restrict the plot to the gap region.  At
the tuned energy E ~ -75 meV the wall doublet is well separated from
the edge states at q ~ 0 (the edge branches at q=0 sit at +17/+39 and
-178/-156 meV for V_edge=0.4).  The tuned reference dispersion (`Delta0=0.2`, `W=4`,
`lambda_SV=10`, `Delta_Z=3.5`) is also saved
(`layer_soc_exchange_tuned_dispersion.png`).  The asymmetry scales
linearly with `lambda_SV_bottom`: at delta0=0.4, W=6 the tuned asym is
~10.6 meV for lambda_SV=5 meV and ~21.2 meV for 10 meV.

## Interpretation

* **What the layer separation does.**  The top-layer exchange couples to
  the top-layer part of the wall state (`w_top`) and the bottom-layer
  SOC to the complementary part (`1 - w_top`).  Together they form a
  spin-dependent, layer-antisymmetric perturbation which joins the
  valley-Zeeman (`lambda_SV`) splitting.  It does not add a new
  valley-odd term: the K/K' spectra follow the same spin-transfer law
  `ds(K)=ds0 + 2 w_top Delta_Z`, `ds(K')=|ds0 - 2 w_top Delta_Z|` as a
  uniform exchange, with the layer weights setting the efficiency and
  the exchange amplitude setting the valley contrast.  The sign of
  `lambda_SV` or of `Delta_Z` chooses which valley is split.
* **Why the geometry matters.**  Bottom-layer SOC is most effective when
  the wall state has large bottom-layer weight; the geometry scan shows
  `w_top` can be reduced from 0.90 (W=2) to 0.45 (W=8) while increasing
  wall localization (P_wall 0.72 -> 0.85 at Delta0=0.4).  Large
  `Delta0=0.4 eV` and `W=6 nm` give both: layer balance (w_top=0.47) and
  strong localization (P_wall=0.92), which is why they double the tuned
  asymmetry relative to the old `Delta0=0.2, W=4` geometry.
* **Rigid valley splitting** remains a second-order effect
  (`~Delta_Z * lambda_SV`, up to ~1 meV at large fields), as expected for
  a traceless valley-Zeeman + exchange perturbation; the dominant
  valley symmetry breaking is the spin-splitting contrast.
* **Practical note.**  Bottom-layer `lambda_SV = 5-10 meV` is stronger
  than the 0.1-2 meV values used in the original paper parameters; if
  the physical proximity SOC is weaker, the same tuning rule
  `Delta_Z* = ds0/(2 w_top)` still maximizes the valley selectivity and
  the asymmetry scales linearly with the achievable `ds0`.  At
  `lambda_SV_bottom = 2 meV` the tuned configuration gives
  `ds(K)=2.16`, `ds(K')=0.05` meV.
