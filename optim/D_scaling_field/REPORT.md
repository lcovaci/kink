# Size scaling, field response and disorder robustness of the kink spin filter

## Configuration

Baseline single kink (`blg_ribbon_model.single_kink`), A sites at −Δ/2, B sites at
+Δ/2, wall at the ribbon middle `y0`:

| parameter | value |
| --- | --- |
| Δ0 (kink mass) | 0.1 eV |
| wall width w | 0.5 nm |
| λ_SV | 0.5 meV |
| λ_R | 0.1 meV |
| λ_int | 0.042 meV |
| edge potential / width | 0.4 eV / 1 nm |
| remaining parameters | `blg_ribbon_model.PARAMS` (γ0=3.13, γ1=0.378, γ3=0.32, γ4=0.11 eV, Δ_d=19 meV, U=20 meV) |

Metrics are evaluated at K and K′ (2 k-points) with `optim_common.metrics`
(e_max = 0.15 eV, batch = 8, GPU `cuda:0`, torch complex128 through
`GPUBatchSolver`).  Definitions of ds, purity, Pkink, Pedge, valley and score are
in `optim_common.py`.  In every run the K and K′ values of ds, purity, Pkink and
Pedge agree to ~1e-12 (time reversal), so only one set is tabulated; `valley`
measures the spin-valley contrast (≈1 means S_low(K′) = −S_low(K)).

**One caveat on the shared doublet finder.**  `near_gap_doublet` pairs *adjacent*
levels in energy, so a pair can straddle two different wall doublets when their
spacings are comparable.  This happens at F = 25 meV/nm and is why an extra
column `ds_strict` (same finder restricted to a genuine near-degenerate pair,
split ≤ 2 meV) is reported in section 2.

## 1. Size scaling

| config | ds (meV) | purity | P_kink | P_edge | valley | score |
| --- | --- | --- | --- | --- | --- | --- |
| 100 chains | 0.493 | 0.9982 | 0.551 | 0.0270 | 0.9982 | 0.470 |
| 150 chains | 0.537 | 0.9986 | 0.461 | 0.0053 | 0.9986 | 0.501 |
| 200 chains | 0.572 | 0.9987 | 0.430 | 0.0010 | 0.9987 | 0.514 |

* **Edge influence converges quickly.**  The armchair-edge weight of the
  doublet falls 0.027 → 0.0053 → 0.0010; at 150 chains the edge contamination is
  already 0.5 % and at 200 chains it is 0.1 %.  Purity and valley are
  size-independent (0.998, 0.999).
* **ds is not converged.**  It still rises by ~7 % per step (0.493 → 0.537 →
  0.572 meV); a 1/n extrapolation of the three points gives ds∞ ≈ 0.63–0.68 meV,
  so the 200-chain splitting is ~10–15 % below the converged value.  The
  score inherits this slow drift (0.470 → 0.501 → 0.514).
* P_kink decreases slowly with width (0.55 → 0.43) while P_edge collapses much
  faster, i.e. the wall state becomes relatively more extended but is no longer
  leaking to the edges.  200 chains is the best of the three and the largest
  size allowed.

## 2. In-plane field (uniform F·(y−y0), 150 chains)

| F (meV/nm) | ds (meV) | ds_strict (meV) | purity | P_kink | P_edge | valley | score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.537 | 0.537 | 0.9986 | 0.461 | 0.0053 | 0.9986 | 0.501 |
| 10 | 0.264 | 0.264 | 1.0000 | 0.359 | 0.0602 | 1.0000 | 0.189 |
| 25 | 10.934 | 0.539 | 0.9996 | 0.221 | 0.1737 | 0.9997 | 4.672 |
| 50 | 0.526 | 0.526 | 0.9999 | 0.202 | 0.1323 | 0.9999 | 0.235 |
| 0 (reference, no gate) | 0.537 | 0.537 | 0.9986 | 0.461 | 0.0053 | 0.9986 | 0.501 |

* **Localization degrades monotonically.**  P_kink drops from 0.46 to 0.20–0.36
  and P_edge rises from 0.005 to 0.06–0.17: the field tilts the wall states into
  the edges.
* **The doublet splitting does not improve.**  With `ds_strict` the splitting is
  0.53–0.54 meV at F = 0, 25, 50 (0.26 meV at F = 10 meV/nm).  The large score at
  F = 25 (4.67) comes from the shared finder pairing the level at −8.3 meV with
  the one at +2.7 meV (ds = 10.9 meV) instead of a real spin doublet.
* Verdict: the field is harmful.  F = 0 keeps the best wall localization.

## 3. Layer-selective gate (V_gate = 50 meV, top-layer common-mode step dV)

As in `kink_gate_field_150_w2nm_layerselect_gpu.py`: U(y) = 2V tanh((y−y0)/w)
with w = 2 nm and the common-mode dV added to the top layer only; U = 0 in the
underlying parameters because the split gate supplies the layer potential.

| config | ds (meV) | purity | P_kink | P_edge | valley | score |
| --- | --- | --- | --- | --- | --- | --- |
| no gate (U=0 control) | 0.501 | 0.9982 | 0.478 | 0.0043 | 0.9982 | 0.480 |
| dV = 0 meV | 0.501 | 0.9971 | 0.592 | 0.0014 | 0.9971 | 0.499 |
| dV = 50 meV | 0.484 | 0.9967 | 0.615 | 0.0013 | 0.9967 | 0.482 |
| dV = 100 meV | 0.473 | 0.9965 | 0.634 | 0.0014 | 0.9965 | 0.470 |

* The split gate (even at dV = 0) **improves wall confinement** relative to the
  same-U control: P_kink = 0.59 versus 0.48, P_edge = 0.0014 versus 0.0043, and
  the score rises from 0.480 to 0.499.
* Increasing dV further increases P_kink (0.59 → 0.63) but *decreases* ds
  (0.501 → 0.473) and purity (0.9971 → 0.9965); the score decreases slightly.
  The near-gap doublet splitting is therefore not improved by the common-mode
  step, only the localization.

## 4. Disorder robustness (150 chains, non-magnetic Anderson disorder)

Gaussian on-site disorder, one value per spatial orbital shared by both spin
components (standard Anderson disorder; this preserves time reversal), 5
realizations per σ with fixed seeds.  The mass profile and the edge potential
are kept fixed; disorder is an extra onsite modifier passed through
`optim_common.build(modifiers=[...])`.

| sigma (meV) | ds (meV) | purity | P_kink | P_edge | valley | score |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.537 +/- 0.000 | 0.9986 +/- 0.0000 | 0.461 +/- 0.000 | 0.0053 +/- 0.0000 | 0.9986 +/- 0.0000 | 0.501 +/- 0.000 |
| 5 | 0.537 +/- 0.003 | 0.9986 +/- 0.0000 | 0.460 +/- 0.003 | 0.0053 +/- 0.0001 | 0.9986 +/- 0.0000 | 0.501 +/- 0.004 |
| 10 | 0.535 +/- 0.003 | 0.9986 +/- 0.0000 | 0.458 +/- 0.009 | 0.0054 +/- 0.0004 | 0.9986 +/- 0.0000 | 0.497 +/- 0.007 |
| 20 | 0.546 +/- 0.005 | 0.9987 +/- 0.0001 | 0.455 +/- 0.009 | 0.0057 +/- 0.0003 | 0.9987 +/- 0.0001 | 0.506 +/- 0.010 |

* **Excellent tolerance.**  All metrics stay within their error bars up to
  σ = 20 meV: ds = 0.54 ± 0.01 meV, purity 0.9987, P_kink 0.46, P_edge 0.006,
  valley 0.999.  The wall doublet is separated from the neighbouring wall states
  by ≳ 10 meV, much more than the disorder broadening, and its spin splitting is
  set by the SOC of the wall state, so weak potential disorder barely perturbs it.

### 4b. Supplementary: spin-dependent (magnetic) disorder

Independent disorder on *every* spin-orbital.  This is a random magnetic
potential: it breaks time reversal, so K and K′ differ and the valley contrast
is lost.

| sigma (meV) | ds_K (meV) | ds_K' (meV) | valley | P_kink | score |
| --- | --- | --- | --- | --- | --- |
| 5 | 0.517 +/- 0.390 | 0.632 +/- 0.306 | 0.787 +/- 0.393 | 0.462 +/- 0.003 | 0.375 +/- 0.267 |
| 10 | 1.022 +/- 0.350 | 0.697 +/- 0.754 | 0.402 +/- 0.483 | 0.463 +/- 0.004 | 0.609 +/- 0.166 |
| 20 | 2.063 +/- 0.678 | 2.323 +/- 1.464 | 0.198 +/- 0.397 | 0.460 +/- 0.011 | 1.048 +/- 0.194 |

The *localization* (P_kink ≈ 0.46) survives, but ds fluctuates by a factor 3 and
the valley polarization collapses.  Magnetic (spin-flip) disorder is the
harmful channel, not scalar potential disorder.

## 5. Dispersion of the most robust configuration

**Chosen configuration: 200 chains, F = 0, no gate, clean** (`best_config.json`).
Rationale: 200 chains gives the smallest edge weight and the highest score;
the in-plane field is the only knob that clearly degrades localization; the
layer-selective gate improves P_kink but not ds or the score; and the
non-magnetic disorder results show the clean metrics are representative up to
σ = 20 meV.

Dispersion over q ∈ [−0.5, 0.5] nm⁻¹, 101 points, both valleys, |E| ≤ 0.15 eV,
spin-coloured (colour = ⟨s_z⟩, size = wall weight): `dispersion_best_config.png`,
data in `dispersion_best_config.npz` (per valley: q, E, S, Pkink, Pedge of every
state in the window).

Features:

* the wall doublet disperses strongly through the window: E ≈ +50 meV at
  q = −0.25 nm⁻¹, −24.5 meV at q = 0 and −59 meV at q = +0.25 nm⁻¹ (K valley),
  with the splitting staying sub-meV;
* the spin of the lower member is *down* at K and *up* at K′ at q = 0, and the
  two panels are exact mirrors (q → −q, s_z → −s_z): spin-valley locking;
* wall weight (marker size) is maximal near q = 0 and around q = +0.25 nm⁻¹
  (P_kink up to 0.62) and vanishes into the bulk/edge continuum at the zone
  boundary (no wall state with P_kink > 0.3 at |q| = 0.5 nm⁻¹).

## Caveats

* ds is the largest source of uncertainty: it is not converged with size
  (section 1) and the shared doublet finder can mis-pair levels (section 2);
  `ds_strict` is provided to expose this.
* The 2-k-point evaluation (exactly at K and K′) is the metric convention; the
  dispersion shows the doublet moves by tens of meV away from the valleys.
* The gate runs use U = 0 in the underlying parameters, following the
  layer-selective reference script.

## Files

| file | content |
| --- | --- |
| `run_scaling_field.py` | sections 1–4 (builders, field/gate/disorder modifiers, driver) |
| `results_scaling_field.json/.csv` | all per-configuration metrics |
| `disorder_summary.json/.csv` | mean ± std over realizations |
| `disorder_spin_dependent.py`, `disorder_magnetic_*.json/.csv` | magnetic-disorder supplement |
| `dispersion.py`, `best_config.json` | section 5 |
| `dispersion_best_config.png/.npz` | spin-coloured dispersion and its data |
| `make_tables.py`, `tables.md` | tables of this report |
| `diag_field.py`, `probe.py` | diagnostics (doublet pairing, timing) |

Total compute: ≈ 6 min on the GTX 1080 (`cuda:0`), including 164 s for the
101-point two-valley dispersion.
