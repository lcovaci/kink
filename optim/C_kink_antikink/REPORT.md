# Kink–antikink geometry optimization for spin/valley filtering

Agent C output directory: `optim/C_kink_antikink/`.

## Setup

Spinful 8-band proximitized BLG ribbon (arXiv:2612.11955 Eq. S1), 150 chains
(1200 sites), zigzag-periodic along a1, finite armchair width.
Fixed: `edge_potential = 0.4 eV`, `edge_width = 1 nm`, `y0` at the ribbon
middle, default band parameters (`gamma0=3.13`, `gamma1=0.378`,
`gamma3=0.32`, `gamma4=0.11 eV`, `Delta_d=19 meV`, `U=20 meV`,
`lambda_int=0.042 meV`), and `lambda_R = 0.1 meV`.

Search grid (`run_search.py`, **full 108 configurations**):

| parameter | values |
|---|---|
| W (domain width, nm) | 2, 4, 6, 8, 12, 20 |
| w (wall width, nm) | 0.15, 0.5, 1.0 |
| Delta0 (eV) | 0.05, 0.1, 0.2 |
| lambda_SV (meV) | 0.5, 1.0 |

Masks (`extra_masks`): `Pwall_L = |y-(y0-W/2)| < 3 nm`,
`Pwall_R = |y-(y0+W/2)| < 3 nm`. The global kink mask is
`|y-y0| < W/2 + 3 nm`, i.e. it always covers both walls (with the default
3 nm half-width it would miss the walls for W > 0). Spectra at K and K'
only, `e_max = 0.15 eV`, batch 8, `GPUBatchSolver` torch complex128 on
`cuda:1` (double precision throughout). Global metrics from
`optim_common.metrics`; per-wall doublets from `near_gap_doublet` with
`pkey = Pwall_L / Pwall_R` at both valleys.

Total compute: ~1.6 min for 108 configs, ~0.5 min for the W-scan, ~3 min for
the two dispersions (well under the 35 min budget).

## Ranking (top 10 by `score`)

| W (nm) | w (nm) | Delta0 (eV) | lambda_SV (meV) | score | ds_K (meV) | purity | valley | Pkink | Pedge | S_low(K) | S_low(K') |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.0 | 0.2 | 1.0 | **1.732** | 1.744 | 1.000 | 1.000 | 0.695 | 0.004 | -1.000 | +1.000 |
| 2 | 0.5 | 0.2 | 1.0 | 1.721 | 1.733 | 1.000 | 1.000 | 0.700 | 0.004 | -1.000 | +1.000 |
| 2 | 0.15 | 0.2 | 1.0 | 1.716 | 1.728 | 1.000 | 1.000 | 0.701 | 0.004 | -1.000 | +1.000 |
| 2 | 1.0 | 0.1 | 1.0 | 1.688 | 1.751 | 1.000 | 1.000 | 0.493 | 0.016 | -1.000 | +1.000 |
| 2 | 0.5 | 0.1 | 1.0 | 1.687 | 1.747 | 1.000 | 1.000 | 0.495 | 0.016 | -1.000 | +1.000 |
| 2 | 0.15 | 0.1 | 1.0 | 1.685 | 1.745 | 1.000 | 1.000 | 0.495 | 0.016 | -1.000 | +1.000 |
| 4 | 1.0 | 0.1 | 1.0 | 1.508 | 1.540 | 1.000 | 1.000 | 0.622 | 0.012 | -1.000 | +1.000 |
| 4 | 0.5 | 0.1 | 1.0 | 1.494 | 1.525 | 1.000 | 1.000 | 0.621 | 0.012 | -1.000 | +1.000 |
| 4 | 0.15 | 0.1 | 1.0 | 1.489 | 1.521 | 1.000 | 1.000 | 0.620 | 0.012 | -1.000 | +1.000 |
| 4 | 1.0 | 0.2 | 1.0 | 1.450 | 1.458 | 1.000 | 1.000 | 0.791 | 0.003 | -1.000 | +1.000 |

Every top config has `purity = 1`, `valley = 1` and `Pedge < 2 %`: the near-gap
doublet members are fully spin-polarized Kramers partners and the spin is
perfectly valley-locked. Only the first 10 rows are shown; the complete table
is `search.json`/`search.csv`, the top-10 export `search_top10.md`.

### Pareto front (`score`, `Pkink`, `-Pedge`; `search_pareto.json`)

Three regimes are Pareto-optimal:

- **W = 2 nm, Delta0 = 0.2 eV**: best score (1.73) and spin splitting
  (1.74 meV), but the wall state is shared between the two walls
  (Pkink = 0.70, each wall window only ~0.56).
- **W = 4–8 nm, Delta0 = 0.2 eV**: score 1.45 → 0.91 with Pkink 0.79 → 0.80
  and Pedge ≤ 1 %. Best compromise if the two walls should stay resolved.
- **W = 20 nm, Delta0 = 0.05–0.1 eV**: best localization
  (Pkink = 0.91–0.95) but lower score (0.38–0.58) and the largest edge
  mixing (Pedge = 3–5 % on average, up to 28 % for Delta0 = 0.2 eV).

`search_summary.png` shows score, ds, Pkink and Pedge versus W separately for
each Delta0 (averaged over w, lambda_SV = 1 meV).

## Per-wall analysis

Mean over the 9 (w, Delta0) points at lambda_SV = 1 meV
(`search_trends.json`):

| W (nm) | ds_K (meV) | Pkink | Pedge | Pwall_L | Pwall_R | ds_L | ds_R | E_L (meV) | E_R (meV) | S_low(K) | S_low(K') | L/R doublet identical |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.66 | 0.55 | 0.01 | 0.43 | 0.43 | 1.66 | 1.66 | -33.1 | -33.1 | -1.00 | +1.00 | 9/9 |
| 4 | 1.40 | 0.66 | 0.01 | 0.42 | 0.38 | 1.40 | 1.40 | -23.6 | -23.6 | -1.00 | +1.00 | 9/9 |
| 6 | 1.06 | 0.70 | 0.01 | 0.41 | 0.30 | 1.06 | 1.06 | -22.6 | -22.6 | -1.00 | +1.00 | 9/9 |
| 8 | 0.84 | 0.74 | 0.01 | 0.40 | 0.24 | 0.84 | 0.84 | -25.5 | -25.5 | -1.00 | +1.00 | 9/9 |
| 12 | 0.74 | 0.70 | 0.07 | 0.45 | 0.33 | 0.69 | 0.99 | -32.1 | +19.3 | -1.00 | +1.00 | 3/9 |
| 20 | 0.84 | 0.83 | 0.12 | 0.52 | 0.39 | 0.62 | 1.67 | -42.1 | +44.1 | -1.00 | +1.00 | 0/9 |

### (i) Does inter-wall hybridization split or quench the near-gap doublet as W shrinks?

**It splits it strongly, but does not quench it.** For W ≤ 8 nm the left and
right wall masks select *exactly the same* doublet in every configuration
(9/9, E_L = E_R to machine precision): the near-gap states are symmetric /
antisymmetric combinations spread over both walls (Pwall_L ≈ Pwall_R, e.g.
0.56/0.55 at W = 2). At W ≥ 12 nm the two walls resolve distinct doublets
(identical in only 3/9 at W = 12 and 0/9 at W = 20), and each state sits on a
single wall (Pwall ≈ 0.5, other wall ≤ 0.05).

The hybridization also produces a large orbital (bonding–antibonding)
splitting: at q = 0, K, the lowest wall state is at −59 meV for W = 2 nm and
its partner at +60 meV, versus −41 meV / +43 meV at W = 8 nm, and two
well-separated single-wall levels (−40 and +57 meV, left; −53 and +46 meV,
right) at W = 20 nm. `wall_hybridization_scan.png` (data
`wall_hybridization_scan_data.npz`) shows E versus W for all wall states at K,
coloured by `P_L/(P_L+P_R)`: at small W every level is blue–red mixed
(delocalized), at large W the levels separate into left (blue) and right (red)
families. The spin doublet itself never disappears: purity = 1.00 and a finite
ds for all 108 configurations.

Note that ds *increases* as W shrinks (1.66 → 0.84 meV from W = 2 to 8), i.e.
the hybridization enhances rather than quenches the spin splitting of the
near-gap pair; the cost is that the state is no longer wall-localized in the
single-wall sense.

### (ii) Do the two walls host the same or opposite spin at a given valley?

**The same spin.** For every configuration `spin_product_K = S_low,L ·
S_low,R ≈ +1` (0.994–1.000, and likewise at K'). At K the lower doublet member is
spin-down (S_low = −1.00) on *both* walls; at K' it is spin-up (+1.00) on both.
There is no left/right spin contrast. The relevant spin contrast is between
valleys: `valley = |S_low(K) − S_low(K')|/2 = 1.00` in all top configurations
(perfect spin–valley locking). This is consistent with the physics context
(lower wall state spin-down at K, spin-up at K').

The walls are nevertheless *not* equivalent: the broken mirror symmetry of
the Rashba/layer stacking makes their near-gap doublets differ at W = 20 nm
(E_L = −42 meV vs E_R = +44 meV, ds_L = 0.62 vs ds_R = 1.67 meV). They differ
in energy and splitting, but not in spin.

### (iii) Which W maximizes spin splitting and wall localization while avoiding edge/bulk mixing?

No single W wins all three:

- **ds is maximal at W = 2 nm** (1.66 meV; 1.74 meV for the best config) but
  the near-gap state is a hybridized two-wall object with only ~0.56 weight in
  each wall window.
- **Wall localization is maximal at W = 20 nm** (Pkink = 0.83) but ds drops
  to 0.84 meV and **edge mixing is largest there** (Pedge = 0.12; 0.28 for
  Delta0 = 0.2 eV).
- **W = 4–8 nm is the balanced regime**: Pedge ≤ 1 %, Pkink = 0.66–0.74,
  ds = 1.40–0.84 meV, and the doublet is still fully polarized and
  valley-locked. Within the given score, W = 2 nm wins; if the two walls must
  remain distinguishable, W = 8 nm is the best resolved-wall choice.

Wall width w has almost no influence on the near-gap doublet (the three w
values give metrics that agree to < 1 %): the doublet is controlled by W and
Delta0. lambda_SV scales ds approximately linearly (e.g. W = 2, Delta0 = 0.2:
1.74 meV at lambda_SV = 1 meV vs 0.84 meV at 0.5 meV).

## Full dispersion of the best configs

`run_dispersion.py`: q in [−0.5, 0.5] nm⁻¹, 101 points, both valleys,
|E| ≤ 0.15 eV. Colour = `<s_z>`, marker size = Pwall_L + Pwall_R, marker edge
navy/red when the state sits mostly on the left/right wall (both walls
highlighted).

- `dispersion_best.png` / `dispersion_best_data.npz`:
  W = 2 nm, w = 1.0 nm, Delta0 = 0.2 eV, lambda_SV = 1 meV (top score).
  At q = 0 the near-gap doublet is at −59.3 / −57.6 meV with
  Pwall_L ≈ Pwall_R ≈ 0.56, S = ∓1 at K and ±1 at K' (spin-valley locked).
- `dispersion_W8.png` / `dispersion_W8_data.npz`:
  W = 8 nm, w = 1.0 nm, Delta0 = 0.2 eV, lambda_SV = 1 meV (best
  resolved-wall config, score 0.914). At q = 0 the negative doublet
  (−41.2 / −40.3 meV) is left-wall dominated (PL = 0.48, PR = 0.22) while the
  positive one (+43.4 / +44.4 meV) is right-wall dominated
  (PL = 0.14, PR = 0.42); spins again flip between K and K'.

## Interpretation

- The kink–antikink pair always supports fully spin-polarized, valley-locked
  near-gap Kramers doublets (purity = 1, valley = 1) with a spin splitting of
  0.23–1.75 meV, entirely set by the proximitized SOC parameters. Edge/bulk
  mixing is negligible for W ≤ 8 nm with V_edge = 0.4 eV.
- Inter-wall hybridization is the dominant W-dependent effect. It is strong
  up to W ≈ 8 nm (single shared doublet, states spread over both walls) and
  negligible beyond W ≈ 12 nm (independent wall states). It enhances the
  near-gap spin splitting at small W but destroys single-wall localization.
- Both walls have the same spin at a given valley; the spin/valley filtering
  contrast is between K and K', not between walls. Wall asymmetries at large
  W appear in energy and splitting (broken mirror symmetry), not in spin.
- Recommended geometry: **W ≈ 4–8 nm, w ≈ 0.5 nm, Delta0 ≈ 0.1–0.2 eV,
  lambda_SV = 1 meV** for a well-localized, edge-clean, valley-locked doublet;
  W = 2 nm if the highest spin splitting is the only criterion.

## Files

| file | content |
|---|---|
| `run_search.py` | 108-configuration search (GPU, K/K', per-wall masks) |
| `search.json/.csv`, `search_top10.*`, `search_pareto.*`, `search_trends.json` | results |
| `make_summary.py`, `search_summary.png` | ranking/trend figure |
| `wall_hybridization_scan.py`, `.png`, `_data.npz` | hybridization vs W |
| `run_dispersion.py`, `dispersion_best.*`, `dispersion_W8.*` | full dispersion PNG+NPZ |
