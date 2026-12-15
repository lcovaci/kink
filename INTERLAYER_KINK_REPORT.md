# Interlayer-potential kink-antikink (true gap 0.2 eV) + armchair-edge mass

Replaces the staggered sublattice mass profile `Delta(y)` by an
**interlayer potential** profile:

```
U(y) = U0 * [tanh((y-y0+W/2)/w) - tanh((y-y0-W/2)/w) - 1]
top layer onsite += U(y)/2,   bottom layer onsite -= U(y)/2
```

The two domains have opposite layer polarization (+U0 / -U0); there is
no staggered mass in the bulk.  Layer-selective setup: **top-layer
magnetic exchange, bottom-layer SOC**, 200 chains, GPU complex128.
An additional staggered mass (`edge_mass`) is added at the two armchair
(non-periodic) edges to remove the armchair edge states from the
Dirac-point energy window.

## Gap calibration: trigonal warping correction

For a uniform interlayer potential U the **direct gap at K** equals
`U0 - lambda_SV_bottom`; that is how the first optimization
(`interlayer_kink_optimize.py`) was calibrated (U0 = 0.21 eV at
lambda_SV = 10 meV -> direct K gap 200 meV).

However, gamma3 = 0.32 eV trigonal warping moves the global band edges
to finite momenta.  A 2D 8-band scan over the BZ (51x51 grid within
+-0.5 nm^-1 of K) gives:

| U0 (eV) | lambda_SV (meV) | valence max (meV) | conduction min (meV) | global gap (meV) |
|---|---|---|---|---|
| 0.21 | 10 | -70.6 | +89.5 | 160.0 |
| 0.25 | 10 | -80.7 | +101.2 | 181.8 |
| **0.29** | **10** | **-89.1** | **+111.2** | **200.3** |
| 0.30 | 10 | -91.0 | +113.5 | 204.5 |
| 0.21 | 0 | -83.1 (0.21) | +93.0 | 176.0 |

So the **true 0.2 eV gap requires U0 = 0.29 eV** at lambda_SV = 10 meV
(the direct K gap there is 0.28 eV).  All final numbers below use
U0 = 0.29 eV; the earlier K-point-calibrated results
(`interlayer_kink_optimize.py`, `interlayer_kink_dispersion.png`,
`interlayer_kink_*_data.npz`, `interlayer_kink_final.json`, ...) are
kept for history but correspond to a 160 meV global gap.

## Wall doublets

At lambda_SV_bottom = 10 meV, dz = 0:

| W (nm) | w (nm) | ds0 (meV) | w_top | P_wall (3 nm) | centre (meV) |
|---|---|---|---|---|---|
| 2 | 0.5 | 4.07 | 0.80 | 0.66 | -60.7 |
| 4 | 0.5 | 6.85 | 0.66 | 0.77 | -44.8 |
| 6 | 0.5 | 9.93 | 0.50 | 0.79 | -43.1 |
| 8 | 0.5 | 11.51 | 0.43 | 0.67 | -47.2 |

(these dz=0 values are from the U0=0.21 scan; at U0=0.29, W=8, w=1,
dz=0: ds0 = 11.85 meV, w_top = 0.41.)  The wall doublets are
layer-balanced (`w_top = 0.41-0.50` at W=6-8) and are **not** affected
by the edge mass below (ds changes by < 0.02 meV).

## Edge mass at the armchair (non-periodic) edges

`interlayer_kink_model.edge_mass_modifier` adds a staggered mass inside
the outer `edge_width` nanometres:

```
A sites  -= edge_mass/2,   B sites += edge_mass/2   inside the edge strip
```

The **sign matters**.  The outer domains have U = -U0; a positive edge
mass (the same sign as the Eq.-S1 mass convention) *enhances* the
armchair edge states here, while a **negative edge mass** (A +|m|/2,
B -|m|/2) pushes them out of the gap.  Tested at the corrected
configuration (U0 = 0.29 eV, W = 8 nm, w = 1 nm, lambda_SV = 10 meV,
Delta_Z = 14.40 meV, V_edge = 0.4 eV, 17 q-points in [-0.4, 0.4] nm^-1,
states inside the true gap [-89.07, +111.24] meV;
`interlayer_kink_edge_mass_clean_scan.json`, `..._scan.png`):

| edge mass (eV) | width (nm) | ds(K)/ds(K') (meV) | P_wall | edge states in gap | weak wall states | wall states |
|---|---|---|---|---|---|---|
| 0 | 1 | 23.60 / 0.01 | 0.69 | 78 | 6 | 143 |
| +2 | 1 | 25.23 / 8.86 | 0.67 | 144 | 26 | 126 |
| -1.2 | 1 | 23.58 / 0.04 | 0.69 | 30 | 4 | 147 |
| -2 | 1 | 23.59 / 0.01 | 0.69 | 6 | 3 | 148 |
| **-3** | **1** | **23.59 / 0.00** | **0.69** | **0** | 3 | 148 |
| -3 | 2 | 23.57 / 0.10 | 0.70 | 6 | 3 | 148 |

"edge states" = non-wall states (P_wall < 0.3) inside the true gap;
"weak wall" = 0.3 <= P_wall <= 0.5 (wall branches near the gap edges).
A positive edge mass leaves the wall doublet untouched but increases
the edge-state count; a negative mass >= 2 eV removes the edge states
from the gap almost completely while leaving the doublet unchanged.

## Final configuration (200 chains, GPU complex128)

```
interlayer-potential kink-antikink: U0 = 0.29 eV
   (true global gap 200.3 meV: valence max -89.1 meV, conduction min +111.2 meV)
W = 8 nm, w = 1.0 nm
bottom-layer lambda_SV = 10 meV, lambda_R = 0, lambda_int = 0.02 meV
top-layer exchange Delta_Z = 14.40 meV  (retuned for U0 = 0.29)
armchair-edge staggered mass m_edge = -3.0 eV over 1.0 nm
   (A sites +1.5 eV, B sites -1.5 eV in the outer 1 nm)
V_edge = 0.4 eV
```

Results (`interlayer_kink_clean_metrics.json`,
`interlayer_kink_clean_dispersion.png` / `_data.npz`,
`interlayer_kink_clean_dispersion.py`):

| quantity | value |
|---|---|
| ds(K) | 23.59 meV |
| ds(K') | 0.001 meV (ratio 5e-5) |
| spin purity K / K' | 1.00 / 1.00 |
| centroid split | 0.42 meV |
| P_wall (3 nm) | 0.695 |
| P_edge (2 nm) | 0.0006 |
| w_top | 0.41 |
| non-wall states in gap over 81 q (K) | 6, all within 3 meV of the band edges (bulk band-edge states) |
| non-wall states in gap over 81 q (K') | 0 |

Dispersion figure: wall states (`P_wall > 0.3`) coloured by `<s_z>` and
sized by wall weight; non-wall states in faint gray; dashed lines mark
the **global** band edges at -89.1 and +111.2 meV.  The armchair edge
states are gone from the gap: what remains inside the dashed lines are
wall branches only, plus bulk band-edge states that are within ~2 meV
of the gap edges (the horizontal dashed lines are the global extrema;
at other q the bulk band edges lie inside the global window).

## Comparison / notes

- Without the edge mass, the armchair edge states populate the gap
  (78 non-wall states over the 17-q scan) and, because trigonal warping
  makes the true gap smaller than the K-point gap, bulk band-edge states
  also enter a |E| < 0.1 eV window.
- A staggered edge mass at the armchair edges with the **negative**
  sign removes the edge states from the gap; the wall doublet is
  unaffected (still perfect spin-valley cancellation: ds(K) = 23.59
  meV, ds(K') = 0.001 meV).
- The sign dependence reflects the outer-domain layer potential
  U = -U0: a staggered mass of the opposite sign to that domain's
  interlayer potential gaps the armchair termination, while the same
  sign couples to the edge states more strongly.
- The top-exchange / bottom-SOC mechanism is unchanged: the valley
  splitting transfer and tuning rule Delta_Z* = ds0/(2 w_top) still
  hold (at U0 = 0.29, ds0 = 11.85 meV, w_top = 0.41 -> rule 14.49 meV,
  tuned 14.40 meV).

## Files

| file | content |
|---|---|
| `interlayer_kink_model.py` | profile, `u0_for_gap` (K-point calibration), `edge_mass_modifier`, `build_model(..., edge_mass, edge_width)`, `evaluate` |
| `interlayer_kink_optimize.py` | K-point-calibrated scan, tuning, geometry comparison, dispersion |
| `interlayer_kink_edge_mass_clean.py` | edge-mass scan at the true 0.2 eV gap (positive vs negative mass) |
| `interlayer_kink_clean_dispersion.py` | final configuration + clean dispersion |
| `interlayer_kink_clean_dispersion.png` / `_data.npz` | final dispersion (true gap edges marked) |
| `interlayer_kink_clean_metrics.json` | final metrics |
| `interlayer_kink_edge_mass_clean_scan.json/.csv` / `..._scan.png` | edge-mass scan data and figure |
| `interlayer_kink_*.json/.csv/.png` (older names) | K-point-calibrated study (U0 = 0.21 eV) |


## Schematic and wavefunctions

**Schematic** (`interlayer_kink_schematic.png`,
`interlayer_kink_schematic.py`): (a) device cross-section along the
armchair width showing the two layers, the interlayer potential
(+U0 central domain, -U0 outer domains), the two walls, the edge mass
strips, the top-layer exchange and bottom-layer SOC; (b) lattice zoom
across the left domain wall with top/bottom layers and A/B
sublattices; (c) profiles U(y) (U0=0.29 eV) and the edge mass region;
(d) near-gap wall doublet levels at K (spin-down -75.57 meV, spin-up
-51.98 meV, splitting 23.59 meV) and K' (degenerate at -63.35 meV,
splitting 0.001 meV).

**Wavefunctions** (`interlayer_kink_wavefunctions.py`,
`interlayer_kink_wavefunctions.png`,
`interlayer_kink_wavefunction_layers.png`, `_data.npz`,
`_metrics.json`):

| state | valley | E (meV) | spin | P_wall | w_top |
|---|---|---|---|---|---|
| near-gap doublet lower | K | -75.569 | down | 0.698 | 0.40 |
| near-gap doublet upper | K | -51.979 | up | 0.691 | 0.41 |
| near-gap doublet | K' | -63.351 | up | 0.673 | 0.45 |
| near-gap doublet | K' | -63.349 | down | 0.710 | 0.38 |
| armchair edge state (m_edge=0, removed) | K | +75.226 | down | 0.084 | 0.41 |

* The near-gap doublet is localized on the two domain walls (wall
  windows +-3 nm, plus a smooth tail into the domains) with a broad
  density peaking near y ~ -2 to -3 nm; the K spin-down and spin-up
  members have essentially the same orbital density (they differ only
  in spin), while at K' the two degenerate members show a slight
  left/right redistribution (spin-up peaks at y ~ -4.5 nm, spin-down at
  y ~ -2.5 nm).
* Layer-resolved profiles show the state is layer-balanced: the top
  layer peaks on the outer side of the wall (y ~ -6.5 nm) and the
  bottom layer on the inner side (y ~ -1.5 nm); P_top = 0.40-0.45
  (bottom 0.55-0.60), consistent with the exchange/SOC coupling.
* The armchair edge state at m_edge = 0 is localized within ~5-8 nm of
  the ribbon edges (P_edge5 = 0.705; energy +75.23 meV in the gap).
  With m_edge = -3 eV the edge-localized states move out of the gap to
  |E| >= 204 meV, while the wall doublet is unchanged.


## Doubled ribbon width (400 chains, 85.3 nm, 3200 sites)

`interlayer_kink_400chains.py` repeats the final clean configuration
with **all parameters unchanged** and only the number of chains doubled
(200 -> 400, width 42.7 -> 85.3 nm, 3200 sites):

```
U0 = 0.29 eV (true gap 0.2 eV), W = 8 nm, w = 1 nm,
bottom lambda_SV = 10 meV, lambda_R = 0, lambda_int = 0.02 meV,
top exchange Delta_Z = 14.40 meV, edge mass m_edge = -3 eV (1 nm),
V_edge = 0.4 eV
```

(61 q-points per valley, GPU complex128 solver; `interlayer_kink_400chains_dispersion.png` /
`_data.npz`, `_metrics.json`, `_wavefunctions.png` / `_data.npz`.)

| quantity | 200 chains | 400 chains (same params) |
|---|---|---|
| width / sites | 42.7 nm / 1600 | 85.3 nm / 3200 |
| ds(K) | 23.591 meV | 23.632 meV |
| ds(K') | 0.001 meV | 0.218 meV |
| E_lo / E_hi at K | -75.57 / -51.98 meV | -75.41 / -51.78 meV |
| E_lo / E_hi at K' | -63.35 / -63.35 meV | -63.27 / -63.06 meV |
| purity K / K' | 1.00 / 1.00 | 1.00 / 1.00 |
| P_wall K / K' | 0.698 / 0.673 | 0.690 / 0.686 |
| P_edge K / K' | 5e-4 / 8e-4 | 6e-7 / 1e-6 |
| centroid split | 0.42 meV | 0.43 meV |
| edge states in gap | 0 | 0 |
| non-wall states in gap over q | 6 (all at bulk band edges) | 94 at K, 2 at K' (all within ~5 meV of the bulk band edges; no edge weight) |

The wider ribbon gives the same wall doublet (ds(K) = 23.63 meV,
purity 1, P_wall ~0.69), lower edge leakage (P_edge ~1e-6), and no
armchair edge states in the gap.  Keeping the 200-chain tuning
Delta_Z = 14.40 meV leaves a small K' splitting of 0.22 meV (ratio
0.009); a tiny retune Delta_Z = 14.13 meV cancels it
(ds(K)=23.42 meV, ds(K')=0.03 meV; checked on a small scan).  The
wavefunction profiles are essentially identical to the 200-chain ones
(`interlayer_kink_400chains_wavefunctions.png`), as expected since the
wall states are localized within ~15 nm and the extra width only adds
empty domain.
