# Cross-agent synthesis: spin/valley filtering at 200 chains

All four optimization agents (SOC, gates/edges, kink-antikink geometry,
scaling/field/disorder) were re-evaluated under one strict Kramers-pair
criterion at the maximum lateral size, **200 chains = 1600 sites**,
using the batched GPU solver (torch complex128).  Script:
`synthesis.py`; data: `synthesis_results.json/.csv`; figure:
`synthesis_summary.png`; dispersion of the winner:
`synthesis_best_dispersion.png/.npz`.

Fixed: `V_edge = 0.4 eV` (1 nm), wall mask 3 nm, edge mask 2 nm,
`q = 0` (K and K').

## Strict pairing

During the campaign agents B and D found that `near_gap_doublet` could
pair two *distinct* wall subbands with opposite spin when a strong
in-plane field pushed many levels into the window, producing spurious
splittings (10-20 meV).  A genuine Kramers pair is split by at most a
few meV (`ds ~ lambda_SV`).  The default `max_split` is therefore now
**5 meV**; all numbers below use it.  The earlier field-induced "large
splitting" results are artefacts and are not used.

## Results at 200 chains

| configuration | score | ds (meV) | purity | P_wall | P_edge | valley |
|---|---|---|---|---|---|---|
| baseline kink, lambda_SV=0.5 | 0.514 | 0.573 | 0.999 | 0.430 | 0.001 | 0.999 |
| A_best kink | 2.135 | 2.140 | 0.998 | 0.623 | 0.000 | 0.998 |
| **A_best + symmetric gate** | **2.325** | **2.329** | 0.998 | 0.681 | 0.000 | 0.998 |
| A_best + top-only gate | 1.943 | 1.949 | 0.997 | 0.723 | 0.000 | 0.997 |
| kink-antikink W=2 | 1.725 | 1.726 | 1.000 | 0.590 | 0.000 | 1.000 |
| kink-antikink W=4 | 1.441 | 1.442 | 1.000 | 0.565 | 0.000 | 1.000 |
| kink-antikink W=8 | 0.730 | 0.940 | 1.000 | 0.344 | 0.001 | 1.000 |
| **kink-antikink W=4, SOC 2** | **2.935** | **2.936** | **1.000** | 0.565 | 0.000 | **1.000** |
| kink-antikink W=8, SOC 2 | 1.450 | 1.869 | 0.999 | 0.344 | 0.000 | 0.999 |
| kink-antikink W=4, SOC 2 + gate | 0.939 | 1.052 | 0.996 | 0.428 | 0.001 | 0.996 |

where SOC 2 = `lambda_SV=2 meV, lambda_R=0.3 meV, lambda_int=0.02 meV`,
`Delta0=0.2 eV`, `w=1 nm`, and the gate is `V_gate=50 meV`,
`DeltaV=100 meV` symmetric.

## Findings

1. **Best spin-filter configuration: kink-antikink, W=4 nm, w=1 nm,
   Delta0=0.2 eV, lambda_SV=2 meV, lambda_R=0.3 meV, lambda_int=0.02 meV**
   (score 2.94).  The near-gap doublet has `ds = 2.94 meV`, perfect spin
   purity and valley locking, wall weight 0.57 and essentially no edge
   contamination.
2. **Inter-wall hybridization enhances the spin splitting.**  With the
   same SOC, shrinking W increases `ds`: 1.87 meV (W=8) -> 2.94 meV
   (W=4).  The bonding/antibonding mixing of the two wall states adds to
   the lambda_SV splitting, so a *finite-width domain* is a better spin
   filter than an isolated kink (`ds ~ 1.0-1.2 lambda_SV`) or a wide
   domain.  This is the main non-trivial result of the campaign.
3. **The symmetric common-mode step helps a single kink but hurts the
   kink-antikink.**  On a single kink it raises `ds` from 2.14 to
   2.33 meV and the wall weight from 0.62 to 0.68 (the kink state sits on
   the step slope).  On the kink-antikink pair it breaks the
   bonding/antibonding balance and lowers `ds` from 2.94 to 1.05 meV and
   the wall weight to 0.43.
4. **Top-only versus symmetric gate:** top-only gives the largest wall
   weight (0.72) but a smaller `ds` (1.95) for the single kink, because it
   couples to the layer polarization rather than adding a spin-independent
   scalar step.
5. **Valley locking is ideal in all clean configurations**
   (`valley = 1.000` for the kink-antikink winners): at K the lower wall
   state is spin-down, at K' spin-up.  Non-magnetic disorder preserves
   this (agent D: valley 0.999 up to sigma=20 meV); magnetic disorder
   destroys it (valley 0.79 -> 0.20).
6. **Size:** the spin splitting is not fully converged at 200 chains for
   the baseline (`ds` 0.493 -> 0.537 -> 0.572 meV for 100/150/200), while
   edge contamination collapses (0.027 -> 0.0053 -> 0.0010) and purity is
   converged by 150.  200 chains is the appropriate size for the final
   numbers.

## Recommended configuration

```
kink_antikink(Delta0=0.2 eV, W=4 nm, w=1 nm)
lambda_SV=2 meV, lambda_R=0.3 meV, lambda_int=0.02 meV
V_edge=0.4 eV, no gate, no in-plane field, 200 chains
-> ds = 2.94 meV, purity = 1.000, valley = 1.000,
   P_wall = 0.565, P_edge < 1e-3
```

If lambda_SV=2 meV is too optimistic for the actual proximity strength,
the same geometry at lambda_SV=1 meV gives `ds=1.44 meV` (W=4) and
`1.73 meV` (W=2), still with perfect purity and valley locking.

## Caveats

- `score` is a heuristic product of `ds`, purity, valley contrast, wall
  localization and edge isolation; it is meant for ranking, not as a
  physical efficiency.
- `ds` grows roughly linearly with lambda_SV, so the optimum pushes it to
  the top of the search range.  The *geometry* conclusions (W, gate,
  size) are independent of that.
- Only two k-points (K, K') per configuration enter the ranking; the
  winner was checked over the full dispersion
  (`synthesis_best_dispersion.png`).
