# Interlayer-potential kink-antikink (bulk gap 0.2 eV)

Replaces the staggered sublattice mass profile `Delta(y)` by an
**interlayer potential** profile:

```
U(y) = U0 * [tanh((y-y0+W/2)/w) - tanh((y-y0-W/2)/w) - 1]
top layer onsite += U(y)/2,   bottom layer onsite -= U(y)/2
```

The two domains have opposite layer polarization (+U0 / -U0); there is
no staggered mass (`Delta0 = 0`).  The remaining layer-selective setup
is unchanged: **top-layer magnetic exchange, bottom-layer SOC**, 200
chains, GPU complex128.

## Calibrating the gap

For a uniform interlayer potential U, the 2D bulk spectrum at K (8-band
model, gamma1 = 378 meV, Delta_d = 19 meV) has a gap equal to U:
U = 0.2 eV gives valence -100 meV, conduction +100 meV (gap 200 meV).
With bottom-layer `lambda_SV`, the spin splitting lowers one band edge,
so gap = U0 - lambda_SV_bottom.  To keep the physical gap at **0.2 eV**
for every lambda_SV we use

```
U0 = 0.2 eV + lambda_SV_bottom
```

(U0 = 0.20 eV for lambda_SV = 0; 0.205 eV for 5 meV; 0.21 eV for 10 meV;
at 10 meV: valence edge -95 meV, conduction +105 meV, gap 200 meV).
`interlayer_kink_model.py` provides `u0_for_gap(lsv_mev)` and
`build_model(...)`; `interlayer_kink_explore.py` is the initial
spectrum diagnostic.

## Wall doublets

The interlayer-potential walls host wall-localized doublets inside the
0.2 eV gap (|E| < 0.1 eV).  At lambda_SV_bottom = 10 meV, dz = 0:

| W (nm) | w (nm) | ds0 (meV) | w_top | P_wall (3 nm) | centre (meV) |
|---|---|---|---|---|---|
| 2 | 0.5 | 4.07 | 0.80 | 0.66 | -60.7 |
| 4 | 0.5 | 6.85 | 0.66 | 0.77 | -44.8 |
| 6 | 0.5 | 9.93 | 0.50 | 0.79 | -43.1 |
| 8 | 0.5 | 11.51 | 0.43 | 0.67 | -47.2 |

`ds0` scales linearly with lambda_SV_bottom (0.41, 1.02, 2.02, 4.07
meV at W=2 for lambda_SV = 2, 5, 10 meV).  `w_top` depends only on the
geometry: 0.80 (W=2), 0.66 (W=4), 0.50 (W=6), 0.43 (W=8).  This is the
main difference from the mass kink (`w_top = 0.64` at Delta0 = 0.4 eV):
the interlayer-potential wall states are almost layer-balanced at W = 6,
so bottom-layer SOC and top-layer exchange act with similar strength.
The wall states are more extended than in the mass kink (P_wall = 0.67
at W = 8 versus 0.92 for the Delta0 = 0.4 mass kink), and several
wall-localized branches appear inside the gap because the local layer
potential passes through zero at the wall.  In real space, the W=8
doublet has 45% weight within 2 nm and 67% within 3 nm of the walls.

## Tuning the top-layer exchange

As for the mass kink, the top-layer exchange transfers the splitting
between valleys, `ds(K) = ds0 + 2 w_top Delta_Z`,
`ds(K') = |ds0 - 2 w_top Delta_Z|`, and the optimal cancellation is at
`Delta_Z* = ds0/(2 w_top)`:

| lambda_SV | geometry | Delta_Z* | ds(K) | ds(K') | ratio | asym | purity | P_wall | centroid split |
|---|---|---|---|---|---|---|---|---|---|
| 2 meV | W=8, w=1.0 | 2.72 meV | 4.63 | 0.00 | 0.000 | 4.63 | 1.00 | 0.67 | 0.01 |
| 5 meV | W=6, w=0.5 | 4.85 meV | 9.86 | 0.00 | 0.000 | 9.85 | 1.00 | 0.78 | 0.03 |
| 10 meV | W=6, w=1.0 | 9.71 meV | 19.72 | 0.03 | 0.002 | 19.69 | 1.00 | 0.79 | 0.16 |

(ds, asym, centroid split in meV.  `interlayer_kink_tuning.json`,
`interlayer_kink_landscape.png`.)

## Geometry comparison at lambda_SV = 10 meV

Each geometry tuned to its own Delta_Z* (`interlayer_kink_final.json`,
`interlayer_kink_tuning.png`):

| W | w | Delta_Z* | ds(K) | ds(K') | ratio | asym | P_wall | P_edge | centroid split | F |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.5 | 2.56 | 8.14 | 0.00 | 1e-4 | 8.14 | 0.66 | 0.013 | 0.01 | 6.90 |
| 4 | 0.5 | 5.21 | 13.71 | 0.00 | 1e-4 | 13.71 | 0.77 | 0.003 | 0.09 | 12.62 |
| 6 | 0.5 | 9.84 | 19.85 | 0.04 | 0.002 | 19.81 | 0.78 | 0.002 | 0.10 | 18.48 |
| 6 | 1.0 | 9.71 | 19.72 | 0.03 | 0.002 | 19.69 | 0.79 | 0.002 | 0.16 | 18.43 |
| 8 | 0.5 | 13.21 | 22.74 | 0.07 | 0.003 | 22.67 | 0.66 | 0.002 | 0.30 | 19.64 |
| **8** | **1.0** | **13.41** | **22.88** | **0.06** | **0.003** | **22.82** | **0.67** | **0.002** | **0.24** | **19.81** |

Best F = `asym * purity * (0.5+0.5 P_wall/0.9) * (0.5+0.5(1-P_edge/0.3))`.

**Recommended configuration (200 chains):**

```
interlayer-potential kink-antikink: U0 = 0.21 eV (gap 0.2 eV),
W = 8 nm, w = 1.0 nm
bottom-layer lambda_SV = 10 meV, lambda_R = 0, lambda_int = 0.02 meV
top-layer exchange Delta_Z = 13.41 meV
V_edge = 0.4 eV
-> ds(K) = 22.88 meV, ds(K') = 0.06 meV (ratio 0.003)
   purity = 1.00, P_wall = 0.67, P_edge = 0.002,
   centroid split = 0.24 meV
```

High-localization alternative: W = 6 nm, w = 0.5 nm, Delta_Z = 9.84
meV -> ds(K) = 19.85, ds(K') = 0.04 meV, P_wall = 0.78.

Dispersion: `interlayer_kink_dispersion.png` / `_data.npz`
(q in [-0.4, 0.4] nm^-1, both valleys, 200 chains).  Wall states
(P_wall > 0.5) are coloured by <s_z> and sized by wall weight; non-wall
states are faint gray; dashed lines mark the 0.2 eV gap edges at
+-0.1 eV.  At K the near-gap wall doublet is split by ~22.9 meV while
at K' it is degenerate at the same centroid (-44.7 meV).  Bulk
continuum states start at |E| = 0.1 eV; only states with P_wall > 0.5
and |E| < 0.1 eV are wall states (the few large-weight states just
outside the dashed lines are wall resonances near the band edge).

## Comparison with the mass-kink result

- The mechanism is identical: top-layer exchange transfers the
  bottom-SOC spin splitting between valleys, with exact cancellation at
  `Delta_Z* = ds0/(2 w_top)`.  The sign of lambda_SV or Delta_Z selects
  the split valley.
- The interlayer-potential kink gives larger tuned asymmetry at the
  same lambda_SV = 10 meV (22.9 meV at W=8, 19.9 meV at W=6) than the
  optimized mass kink (21.2 meV at Delta0 = 0.4 eV, W=6), because the
  wall doublet is layer-balanced (w_top = 0.43-0.50 at W=6-8) while
  the mass-kink doublet is top-heavy (w_top = 0.47 at W=6, 0.64-0.74
  elsewhere).  At W = 6 the interlayer kink achieves nearly the same
  asymmetry as the mass kink with a much smaller top weight and no
  staggered mass.
- Trade-off: the interlayer-potential wall states are more extended
  (P_wall = 0.67 at W=8, 0.78 at W=6) than the mass-kink states
  (P_wall = 0.92), and there are several wall branches inside the gap.
- Gap: 0.2 eV here (by construction) versus ~0.18-0.24 eV for the
  uniform Delta0 = 0.4 eV domains of the mass kink.

## Files

| file | content |
|---|---|
| `interlayer_kink_model.py` | interlayer-potential profile, `u0_for_gap`, `build_model`, `evaluate` |
| `interlayer_kink_explore.py` | initial spectrum diagnostic |
| `interlayer_kink_optimize.py` | stage 1 landscape, stage 2 tuning, stage 3 geometry comparison, dispersion |
| `interlayer_kink_stage1.json/.csv` | dz=0 scan over W, w, lambda_SV |
| `interlayer_kink_tuning.json/.csv` | fine Delta_Z tuning |
| `interlayer_kink_final.json/.csv` | tuned geometry comparison at lambda_SV=10 meV |
| `interlayer_kink_landscape.png` | ds0 vs W, w_top vs W, tuning curves |
| `interlayer_kink_tuning.png` | tuned splitting and wall weight per geometry |
| `interlayer_kink_dispersion.png` / `_data.npz` | dispersion of the optimum |
