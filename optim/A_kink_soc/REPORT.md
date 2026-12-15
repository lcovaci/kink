# SOC optimization for spin/valley filtering of a single mass kink

Subagent A run, output directory `optim/A_kink_soc/`.

## Summary

Best configuration found:

| λsv (meV) | λR (meV) | λint (meV) | Δ0 (eV) | w (nm) | ds_K (meV) | purity | Pkink | Pedge | valley | score |
|---|---|---|---|---|---|---|---|---|---|---|
| **2.0** | **0.3** | **0.02** | **0.2** | **0.5** | **2.133** | **0.998** | **0.623** | **0.001** | **0.998** | **2.126** |

Baseline (λsv=0.5, λR=0.1, λint=0.042, Δ0=0.1, w=0.15): ds_K=0.537 meV,
purity=0.999, Pkink=0.461, Pedge=0.005, valley=0.999, **score=0.502**.
The best configuration improves the score by ~4.2x, almost entirely through ds.

Key trends:

* **ds is set by λsv and saturates at ~1.0 × λsv** (linear fit `ds = 1.00 λsv + 0.03 meV`),
  i.e. only ~half of the naive `2 λsv` guess. λR adds a small positive amount,
  Δ0 and w barely matter.
* **Purity is set by λR.** λR=0 gives purity = 1.000; λR=1 meV gives mean 0.937
  (min 0.764), and at λsv=0.25 with λR=1 no opposite-spin doublet is found at all.
* **Localization is set by Δ0, not by SOC or wall width.** Pkink = 0.382 / 0.446 /
  0.623 and Pedge = 0.011 / 0.008 / 0.001 for Δ0 = 0.05 / 0.1 / 0.2 eV.
* **λint is irrelevant** for these metrics (<0.01 changes everywhere in the sample).
* Valley locking is near-perfect (valley ≈ purity ≈ 1) whenever the doublet exists.

## Files

| File | Content |
|---|---|
| `search_soc.py` | random search over the 5×5×3×3×3 grid (75 configs + baseline), writes `search_results.json/.csv` |
| `search_results.json/.csv` | every configuration with ds_K/Kp, purity, Pkink, Pedge, S_low, valley, score |
| `analyze_soc.py` | top-10, Pareto front and scaling plots -> `top10.json`, `best_config.json`, `scaling_soc.png`, `pareto_soc.png` |
| `best_dispersion.py` | full dispersion of the best config -> `best_dispersion.png`, `best_dispersion.npz` |
| `timing_test.py` | single-config timing/sanity check (~3.8 s per 2-k config) |

## Method

Fixed: n_chains=150 (1200 sites), edge_potential=0.4 eV, edge_width=1 nm,
U=20 meV, Δd=19 meV, kink at the ribbon centre (`single_kink(delta0, w, y0)`).
Evaluated at K and K' only with `optim_common.analyze` on
`GPUBatchSolver` (torch complex128, device `cuda:1`, batch=8, e_max=0.15 eV,
kink_half=3 nm, edge_half=2 nm) and reduced with `optim_common.metrics`.
The near-gap doublet is the opposite-spin wall pair closest to E=0.

Random sample: 75 distinct grid points (seed 12345) with the baseline forced in.
72/75 gave a valid near-gap doublet; 3 were `nan` (all λsv=0.25, λR=1.0 meV).
Total GPU compute: search 72 s, best-config dispersion 59 s.

## Top 10 configurations

| # | λsv | λR | λint | Δ0 | w | ds_K | purity | Pkink | Pedge | valley | score |
|---|-----|----|------|----|---|------|--------|-------|-------|--------|-------|
| 1 | 2.0 | 0.3 | 0.02 | 0.2 | 0.5 | 2.133 | 0.998 | 0.623 | 0.001 | 0.998 | 2.126 |
| 2 | 2.0 | 0.1 | 0.042 | 0.2 | 0.5 | 2.126 | 1.000 | 0.623 | 0.001 | 1.000 | 2.122 |
| 3 | 2.0 | 0.0 | 0.08 | 0.2 | 0.5 | 2.119 | 1.000 | 0.623 | 0.001 | 1.000 | 2.116 |
| 4 | 2.0 | 0.1 | 0.08 | 0.2 | 0.5 | 2.120 | 1.000 | 0.623 | 0.001 | 1.000 | 2.116 |
| 5 | 2.0 | 0.3 | 0.08 | 0.2 | 1.0 | 2.118 | 0.998 | 0.622 | 0.001 | 0.998 | 2.110 |
| 6 | 2.0 | 0.5 | 0.02 | 0.1 | 0.15 | 2.183 | 0.998 | 0.460 | 0.005 | 0.998 | 2.036 |
| 7 | 1.5 | 0.0 | 0.02 | 0.2 | 0.15 | 1.598 | 1.000 | 0.624 | 0.001 | 1.000 | 1.595 |
| 8 | 1.5 | 0.1 | 0.02 | 0.2 | 0.15 | 1.598 | 1.000 | 0.624 | 0.001 | 1.000 | 1.595 |
| 9 | 1.5 | 0.0 | 0.042 | 0.2 | 0.15 | 1.594 | 1.000 | 0.624 | 0.001 | 1.000 | 1.591 |
| 10 | 1.5 | 0.3 | 0.042 | 0.2 | 0.5 | 1.598 | 0.996 | 0.623 | 0.001 | 0.996 | 1.590 |

(λ in meV, Δ0 in eV, w in nm, ds in meV. Full list in `search_results.json`.)

## Pareto front in (score, Pkink, −Pedge)

27 of 72 sampled configurations are non-dominated (figure `pareto_soc.png`).
Because Pkink and Pedge are almost completely fixed by Δ0 (they vary by <0.003
inside a Δ0 shell), the front is effectively one-dimensional: it is ordered by
ds ≈ λsv and contains many near-duplicate points that differ only in λR, λint
and w. All but one front member have Δ0=0.2 eV.

| λsv | λR | λint | Δ0 | w | Pkink | Pedge | score |
|-----|----|------|----|---|-------|-------|-------|
| 2.0 | 0.3 | 0.02 | 0.2 | 0.5 | 0.623 | 0.001 | 2.126 |
| 2.0 | 0.1 | 0.042 | 0.2 | 0.5 | 0.623 | 0.001 | 2.122 |
| 2.0 | 0.0 | 0.08 | 0.2 | 0.5 | 0.623 | 0.001 | 2.116 |
| 2.0 | 0.1 | 0.08 | 0.2 | 0.5 | 0.623 | 0.001 | 2.116 |
| 2.0 | 0.3 | 0.08 | 0.2 | 1.0 | 0.622 | 0.001 | 2.110 |
| 1.5 | 0.0 | 0.02 | 0.2 | 0.15 | 0.624 | 0.001 | 1.595 |
| 1.5 | 0.1 | 0.02 | 0.2 | 0.15 | 0.624 | 0.001 | 1.595 |
| 1.5 | 0.0 | 0.042 | 0.2 | 0.15 | 0.624 | 0.001 | 1.591 |
| 1.5 | 0.3 | 0.042 | 0.2 | 0.5 | 0.623 | 0.001 | 1.590 |
| 1.5 | 0.5 | 0.02 | 0.2 | 1.0 | 0.622 | 0.001 | 1.589 |
| 1.5 | 0.3 | 0.08 | 0.2 | 0.15 | 0.624 | 0.001 | 1.585 |
| 1.5 | 0.1 | 0.08 | 0.2 | 0.5 | 0.623 | 0.001 | 1.583 |
| 1.5 | 0.3 | 0.08 | 0.2 | 0.5 | 0.623 | 0.001 | 1.583 |
| 1.5 | 0.1 | 0.08 | 0.2 | 1.0 | 0.622 | 0.001 | 1.580 |
| 1.5 | 0.5 | 0.08 | 0.2 | 1.0 | 0.622 | 0.001 | 1.580 |
| 1.0 | 0.0 | 0.02 | 0.2 | 1.0 | 0.622 | 0.001 | 1.058 |
| 1.0 | 0.5 | 0.042 | 0.2 | 0.5 | 0.623 | 0.001 | 1.058 |
| 1.0 | 1.0 | 0.042 | 0.2 | 1.0 | 0.622 | 0.001 | 1.056 |
| 1.0 | 0.5 | 0.042 | 0.2 | 1.0 | 0.622 | 0.001 | 1.055 |
| 0.5 | 1.0 | 0.02 | 0.2 | 1.0 | 0.622 | 0.001 | 0.537 |
| 0.5 | 0.0 | 0.02 | 0.2 | 0.15 | 0.624 | 0.001 | 0.529 |
| 0.5 | 0.1 | 0.02 | 0.2 | 0.5 | 0.623 | 0.001 | 0.529 |
| 0.25 | 0.3 | 0.02 | 0.2 | 0.15 | 0.624 | 0.001 | 0.264 |
| 0.25 | 0.0 | 0.042 | 0.2 | 0.15 | 0.624 | 0.001 | 0.259 |
| 0.25 | 0.3 | 0.08 | 0.2 | 1.0 | 0.622 | 0.001 | 0.254 |
| 0.25 | 0.1 | 0.08 | 0.2 | 0.5 | 0.623 | 0.001 | 0.253 |
| 0.25 | 0.1 | 0.08 | 0.2 | 1.0 | 0.622 | 0.001 | 0.253 |

## Scaling (`scaling_soc.png`)

**(a) ds vs 2λsv.** Linear fit over all valid configs: `ds = 1.002 λsv + 0.030 meV`
(slope 0.50 against the `2λsv` axis). The naive `ds = 2λsv` line is never reached:
the wall doublet only samples part of the layer-1 sublattice weight on which λsv
acts, so the observed splitting is about half of it. λR gives a small extra boost
(e.g. at λsv=2: ds=2.18 for λR=0.5 vs 2.12 for λR=0). Δ0 and w change ds by <5%.

**(b) purity vs λR.** monotonic loss of polarization: 1.000 (λR=0), 0.998 (0.1),
0.982 (0.3), 0.965 (0.5), 0.937 (1.0 meV). For λR=1 and λsv=0.25 the doublet
criteria fail entirely (`nan`) because the spin partners become too mixed.

**(c) Pkink vs w.** flat: mean 0.477 / 0.504 / 0.495 for w=0.15 / 0.5 / 1.0 nm,
with the spread coming from Δ0, not w. Larger Δ0 localizes the wall state more
strongly inside the 3 nm window.

**(d) score vs Δ0.** increases with Δ0 (mean 0.82 / 0.90 / 1.24 for
0.05 / 0.10 / 0.20 eV) because both Pkink rises and Pedge falls, and because
ds itself is slightly larger for the more localized doublet.

## Best-configuration dispersion (`best_dispersion.png`, `best_dispersion.npz`)

λsv=2.0, λR=0.3, λint=0.02 meV, Δ0=0.2 eV, w=0.5 nm; q ∈ [−0.5, 0.5] nm⁻¹,
101 points per valley, |E| ≤ 0.4 eV; colour = ⟨sz⟩, marker size = wall weight.

At q=0 the near-gap wall doublet lies at E ≈ −50.8 meV (⟨sz⟩=−0.998) and
−48.7 meV (⟨sz⟩=+0.998), i.e. ds=2.13 meV, Pkink≈0.62, Pedge≈0.001.
At K the lower member is spin-down and at K' it is spin-up: the two valleys are
exact time-reversal partners (valley=0.998). The doublet disperses linearly and
steeply through the gap, and stays essentially fully polarized over the whole
q range, with the wall weight concentrated at the kink (large markers) while
bulk and edge states remain small.

## Physics interpretation

* **What limits ds:** λsv is the only knob that scales ds, and ds ≈ λsv rather
  than 2λsv. The wall doublet is a layer-polarized combination whose layer-1
  content is shared between A and B sublattices, so the sublattice-antisymmetric
  λsv term produces a splitting reduced by roughly the A−B weight difference.
  Rashba SOC adds a small amount of splitting but also rotates the spin, so it
  cannot be used to raise ds without costing purity.
* **What limits purity:** λR. Rashba couples spin to momentum and mixes the
  spin partners of the doublet; the admixture grows with λR and is worst for
  small λsv where the doublet splitting is comparable to the Rashba mixing.
  λint is essentially inert, consistent with it being a smaller energy scale.
* **What limits localization:** the mass amplitude Δ0. A larger Δ0 shortens the
  decay length of the wall state, raising Pkink and simultaneously reducing
  Pedge (the armchair edge states are pushed away in energy by the 0.4 eV edge
  potential and are better separated from the wall). Wall width w has no
  measurable effect in 0.15–1 nm for these metrics.
* **Score:** because Pkink and Pedge are essentially binary functions of Δ0, the
  score is dominated by ds (and thus λsv). The optimum pushes λsv to the top of
  the search range, Δ0 to 0.2 eV, and keeps λR moderate (0.1–0.3 meV) to preserve
  purity.

## Caveats

* The sample is 75 of 675 grid points; only 2 k-points per config are used, so
  the metrics reflect the valley-centre doublet and not the full q dispersion
  (the best config was checked over the full dispersion afterwards).
* The near-gap doublet of the best config sits at E ≈ −50 meV rather than exactly
  0; it is the closest opposite-spin wall pair within the e_win=0.10 eV window.
* The three `nan` rows are genuine absence of an opposite-spin wall pair, not
  numerical failures; they are kept in the JSON/CSV with score 0.
