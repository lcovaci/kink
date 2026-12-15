# Kink-gate optimization: spin/valley filtering of a single BLG domain wall

Output directory: `optim/B_kink_gates/`

## What was done

Spinful 8-band proximitized BLG ribbon (150 armchair chains = 1200 sites,
zigzag-periodic), single mass kink `Delta(y) = 0.1 eV * tanh((y-y0)/w)` at
the ribbon centre. All diagonalizations use `gpu_solver.GPUBatchSolver`
(torch complex128, `cuda:0`, batch 8, `mask_weights`, `spin_expectation`).
Metrics are `optim_common.metrics` evaluated at K and K' only
(`e_max = 0.15 eV`).

Fixed: `Delta0 = 0.1 eV`, `lambda_int = 0.042 meV`, `lambda_sv = 0.5 meV`,
`lambda_R = 0.1 meV`. The uniform lattice layer potential `U` is set to zero
(as in the existing gate scripts `kink_gate_field_150_w2nm*_gpu.py`); the
electrostatic environment is entirely provided by the gate modifiers:

    U(y)   = 2 V_gate tanh((y-y0)/w)        (top +U/2, bottom -U/2)
    Vcm(y) = dV (1 + tanh((y-y0)/w)) / 2    (both layers = "sym", top only = "top")
    V_F(y) = F (y - y0)                     (uniform in-plane field)

Scanned: `V_edge` in {0, 0.2, 0.4, 0.8} eV, `edge_width` in {1, 2} nm,
`V_gate` in {25, 50, 100} meV, `dV` in {0, 25, 50, 100} meV for both step
modes, `F` in {0, 10, 25, 50} meV/nm, `w` in {0.5, 1, 2} nm, plus two
200-chain checks. **55 configurations** were evaluated (one-at-a-time scans
plus pairwise/three-way combinations of the strongest knobs and the extreme
corners of the ranges).

### Files

| file | content |
|---|---|
| `common.py` | configuration builder, gate/field modifiers, metrics wrapper |
| `search.py` | the 55-configuration search |
| `search_results.json` / `.csv` | all configurations with metrics |
| `search_summary.txt` | rankings by score, ds, Pkink, Pedge |
| `best_configs.json` | the two configurations used for the dispersion |
| `dispersion.py` | full dispersion of the best two |
| `dispersion_best.png` / `dispersion_best_data.npz` | spin-coloured dispersions |
| `bench.py`, `diag.py` | timing benchmark and spectrum diagnostic |

Runtime: 55-config search ~54 s, dispersion (404 k-points) ~3 min, far below
the 35 min budget.

## A caveat on `ds` (important for the ranking)

`optim_common.near_gap_doublet` pairs *adjacent-in-energy* opposite-spin
states. When two distinct wall subbands are close to E = 0 it can pair them
and report their energy separation as a "splitting". This happens exactly
once in the scan:

`n150_w0.5_Ve0.4_Vg100_dV100_top_F50` -> official `ds_K = 19.628 meV`.

Inspecting the spectrum at K shows that its two members (E = -11.6 and
+8.5 meV, wall weights 0.355 and 0.154) each have their own Kramers partner
0.4-0.6 meV away. The 19.6 meV is a gap between two different wall
subbands, not a spin splitting. I therefore added a strict finder
(`common.genuine_doublet`: the two members must be mutual nearest
opposite-spin neighbours, split < 5 meV, with matching wall/edge weights);
its value for that configuration is `gds = 0.630 meV`. The report ranks the
genuine values and flags the artefact. It is also why the official
score aggregate at `F = 50` looks large.

## Top 10 configurations (genuine doublet, ranked by score)

| # | V_gate (meV) | dV (meV) | mode | F (meV/nm) | V_edge (eV) | edge_w (nm) | w (nm) | chains | score | ds_K (meV) | Pkink | Pedge | valley |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 50 | 100 | sym | 0 | 0.4 | 1 | 0.5 | 150 | 0.620 | 0.623 | 0.563 | 0.002 | 1.00 |
| 2 | 25 | 50 | sym | 0 | 0.4 | 1 | 0.5 | 150 | 0.588 | 0.592 | 0.534 | 0.003 | 1.00 |
| 3 | 100 | 100 | sym | 0 | 0.4 | 1 | 0.5 | 200 | 0.575 | 0.577 | 0.657 | 0.000 | 1.00 |
| 4 | 50 | 50 | sym | 0 | 0.8 | 1 | 0.5 | 150 | 0.575 | 0.579 | 0.590 | 0.003 | 1.00 |
| 5 | 50 | 50 | sym | 0 | 0.4 | 1 | 0.5 | 150 | 0.574 | 0.577 | 0.594 | 0.002 | 1.00 |
| 6 | 50 | 50 | sym | 0 | 0.4 | 1 | 0.5 | 200 | 0.571 | 0.573 | 0.595 | 0.000 | 1.00 |
| 7 | 100 | 100 | sym | 0 | 0.8 | 1 | 0.5 | 150 | 0.571 | 0.576 | 0.658 | 0.004 | 1.00 |
| 8 | 50 | 50 | sym | 0 | 0.4 | 1 | 2 | 150 | 0.560 | 0.562 | 0.594 | 0.001 | 1.00 |
| 9 | 100 | 50 | sym | 0 | 0.4 | 1 | 0.5 | 150 | 0.544 | 0.547 | 0.676 | 0.001 | 1.00 |
| 10 | 50 | 25 | sym | 0 | 0.4 | 1 | 0.5 | 150 | 0.541 | 0.544 | 0.601 | 0.001 | 1.00 |

`valley = 1` everywhere: at K and K' the lower doublet member has opposite
`<s_z>` (S_low ~ -1 at K, +1 at K'), i.e. ideal spin-valley locking is
preserved by every electrostatic configuration.

For comparison, the highest wall weight is reached by
`V_gate = 100 meV, dV = 100 meV, top layer` (Pkink = 0.683, ds = 0.490 meV).

## Is the doublet splitting enhanced above 2*lambda_sv?

**No.** `2*lambda_sv = 1.0 meV` and the largest *genuine* doublet splitting in
the whole scan is **0.630 meV** (best configuration). The baseline splitting is
~0.50 meV, i.e. about `lambda_sv` itself, and it stays in the range
0.30-0.63 meV for every knob combination. No avoided crossing that increases
the splitting was found. This is expected: electrostatic potentials are
spin-independent, and the wall doublet members are essentially pure
spin-up/spin-down (`|S| > 0.99`) with a large energy separation to other wall
subbands, so there is nothing to induce an avoided crossing between them; the
small variations come only from weak Rashba (`lambda_R = 0.1 meV`) mixing.

## Which knob does what

Averaged over all configurations, with the genuine splitting `gds`:

| knob | effect on gds | effect on Pkink / Pedge | verdict |
|---|---|---|---|
| `V_gate` 25 -> 100 meV | ~0.49 -> ~0.49 meV (flat) | Pkink up to 0.68 at 100 meV | **best localizer**, no splitting gain |
| `dV` 0 -> 100 meV (sym) | 0.477 -> ~0.50 meV (flat) | modest Pkink gain; ds best at dV=100 | mild improvement of ds + weight |
| step mode `top` vs `sym` | ~0.48 vs ~0.50 meV | slightly higher Pkink for `top`, lower ds | top-only does not help filtering |
| `F` 0 -> 50 meV/nm | flat (0.52 -> 0.54 meV) | **Pkink 0.61 -> 0.21, Pedge 0.004 -> 0.12** | **detrimental**: delocalizes the wall, pushes weight to the edges, creates spurious multi-subband near-degeneracies |
| `V_edge` 0 -> 0.8 eV | flat | Pedge stays ~0.001-0.005 at F = 0 | not needed for the near-gap doublet; useful only to keep the armchair edge continuum out of the window when it is otherwise pulled in |
| `edge_width` 1 vs 2 nm | none | none / slightly worse at V_edge=0.8 | irrelevant for this metric |
| `w` 0.5 vs 1 vs 2 nm | none (0.50 meV) | none | smooth wall shape does not matter here |
| `n_chains` 150 vs 200 | none | Pkink 0.657 vs 0.676 (200) | converged |

Summary of the trends:

- **Spin filtering is set by the SOC, not by the gates.** The only knob that
  raises `ds` at all is the symmetric common-mode step (`dV = 100 meV` gives
  0.623 meV, +25% over the base 0.501 meV). The gate does not add a
  spin-dependent term, so it cannot enhance the splitting substantially.
- **Wall localization is controlled by `V_gate`** (and weakly by `dV`):
  raising `V_gate` from 50 to 100 meV raises Pkink from ~0.59 to ~0.68 while
  leaving `ds` unchanged. This is the useful lever for a clean wall signal.
- **Edge isolation** requires `V_edge` > 0 (0.4 eV is a good choice with
  `edge_width = 1 nm`), but for the near-gap wall doublet the edge weight is
  already tiny without it. The in-plane field `F` is what brings edge states
  into the window, so `F` should be avoided.
- **`F` is the only knob that produces a large apparent splitting**, and that
  is an artefact of near-degenerate distinct wall subbands; it simultaneously
  destroys wall weight and increases edge weight.

## Best two configurations: dispersions

`best_configs.json` (top two genuine configurations):

1. `V_gate = 50 meV, dV = 100 meV (sym), F = 0, V_edge = 0.4 eV, w = 0.5 nm`
   (score 0.620, ds = 0.623 meV, Pkink = 0.563)
2. `V_gate = 25 meV, dV = 50 meV (sym), F = 0, V_edge = 0.4 eV, w = 0.5 nm`
   (score 0.588, ds = 0.592 meV, Pkink = 0.534)

`dispersion_best.png` (and `dispersion_best_data.npz`, all states within
|E| <= 0.15 eV) shows q in [-0.5, 0.5] nm^-1 around K and K' for both
configurations: colour is `<s_z>`, marker size is the wall weight. The
wall-localized bands around E = 0 come in red/blue Kramers pairs; K and K'
carry the opposite spin, confirming the spin-valley locking. Configurations
with larger `V_gate` (panel row 1) show visibly larger markers (more wall
weight) than row 2, while the pair splittings are essentially identical.

## Caveats

- The near-gap doublet is defined at exactly K and K'; the dispersion shows
  the same ~0.5 meV pair splitting over the whole q window.
- `ds` is the splitting of a single Kramers pair; it is not the full
  spin-orbit gap to other wall subbands.
- The uniform lattice `U = 20 meV` was set to zero following the existing
  gate scripts; keeping it would add a constant layer potential but does not
  change the qualitative conclusions.
