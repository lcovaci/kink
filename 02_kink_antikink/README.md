# Study 2: kink-antikink $\Delta_0$ and W sweep

Two sign changes of the layer-symmetric staggered mass, with a central
`+Delta0` domain of width `W`:

```
Delta(y) = Delta0 * [ tanh((y-y0+W/2)/w)
                    - tanh((y-y0-W/2)/w) - 1 ]
```

with `w = 0.15 nm` and `y0` at the ribbon centre (`~ -0.178 nm`).
Far from the central domain `Delta = -Delta0`; inside it `Delta = +Delta0`.
The on-site mass follows Eq. S1 of arXiv:2612.11955: `-Delta/2` on A
sites, `+Delta/2` on B sites.

Grid: `Delta0 = 0.35 ... 0.90 eV` (0.05 eV steps), `W = 1.2 ... 3.0 nm`
(0.2 nm steps).  The narrower `W = 0.8 nm` was excluded because at
`Delta0 = 0.35 eV` only three interface levels survive.

## Run

```bash
source /home/lcovaci/miniconda3/etc/profile.d/conda.sh
conda activate base
cd "/home/lcovaci/Documents/Default Project/02_kink_antikink"
python run_kink_antikink_sweep.py
```

## Selection

* two strips of half-width 0.8 nm around the two walls
* energy window `|E| <= 0.75 eV`
* interface weight `P >= 0.45`
* wall weight must exceed the weight in the outer 0.9 nm edge regions by
  at least 0.15 (rejects the ribbon edge states, which move close to
  `E = 0` in the corrected model)
* up to 32 candidates, so every level in the window is kept
* levels are the spin pairs (2 meV grouping)

## Outputs

| file | contents |
|---|---|
| `kink_antikink_sweep.csv` | one row per (`Delta0`, `W`, valley) |
| `kink_antikink_data.npz` | 2D `Delta0 x W` grids plus axes |
| `kink_antikink_summary.png` | gap, signed lower-member spin, velocity vs W, and level energies |
| `kink_antikink_heatmaps.png` | 2D gap, signed spin, `|v_F|` maps |

## Definitions

* **inner gap** `E_pos_inner - E_neg_inner`, where inner = the negative
  wall-localized level closest to `E=0` and the positive one closest to
  `E=0`.
* **outer splitting** `split_neg = E_neg_inner - E_neg_outer` (similarly
  positive): separation of the two same-sign levels, i.e. the
  wall-bonding/antibonding splitting.
* **`S_*`** — `<s_z>`; `S_inner_mean` is the mean `|<s_z>|` of the two
  inner levels, `S_*_low` the lower-energy spin member.  With the
  double-precision solver, K' magnitudes equal K and signs are opposite
  to machine precision.
* **`v_*`** — signed `dE/dk` at the valley (m/s), overlap-tracked.
  `v_inner_mag_m_s` is the mean `|v|` of the two inner levels.

## Key trends

* For `Delta0 >= 0.45 eV` the inner gap decreases monotonically with W.
  At `Delta0 = 0.5 eV` it drops `333 -> 153 meV` for `W = 1.2 -> 3.0 nm`;
  at `Delta0 = 0.9 eV` it drops `424 -> 243 meV`.
* At `Delta0 = 0.35 eV` the gap is nearly W-independent (`516 -> 487 meV`).
* At `Delta0 = 0.4 eV` the curve is non-monotonic: the near-zero pair is
  edge-hybridized at small W and again at `W >= 2.8 nm`, so the
  wall-localized pair selected by the weight criterion switches.  This
  is a change of state character, not of the wall spectrum.  The same
  crossover produces the steps at `W ~ 1.8` and `W ~ 2.6 nm` in the
  summary figure for intermediate `Delta0`.
* Inner-level `|S|` spans `0.15 ... 0.65`.  The negative inner level's
  `S_low` is `+0.15 ... +0.91`; the positive inner level's `S_low` is
  `-0.49 ... +0.24`.  The corrected Rashba coupling (1 meV) mixes the
  spins much more strongly than the previous (unnormalized) model, so
  the wall states are only weakly polarized along z.
* Inner `|v_F|` grows with W for `Delta0 >= 0.45 eV`, reaching
  `0.5-0.6 x 10^6 m/s` at `W = 3 nm`; the full range is
  `0.06-0.63 x 10^6 m/s`.

## Note on wall width

The original demonstration used `w = 0.05 nm`.  At that width a
commensurability oscillation appears when the walls move across discrete
zigzag chains as W changes.  `w = 0.15 nm` removes it; single-kink
energies change by only a few meV (checked over the full `Delta0` range).

## Numerical note

The spin quantities use `DoubleSolver` in the shared module, which
diagonalizes the pybinding Hamiltonian with `scipy.linalg.eigh` in double
precision.  Pybinding's LAPACK solver stores the Hamiltonian in
complex64 and returns eigenvectors with a ~1 ueV residual; that mixes
the spin partners and produces spurious K/K' asymmetries.  With the
double solver the K/K' spin mismatch is below `1e-9`.
