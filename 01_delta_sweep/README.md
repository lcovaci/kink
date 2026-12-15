# Study 1: single-kink $\Delta_0$ sweep

Sweeps the kink mass amplitude

```
Delta(y) = Delta0 * tanh(y / w),   w = 0.15 nm,  y0 = 0
```

for `Delta0 = 0.40, 0.45, ..., 0.90 eV` and extracts the interface levels
at K and K'.  Uses the shared 8-band model in `../blg_ribbon_model.py`.

The mass term follows Eq. S1 of arXiv:2612.11955 exactly: on-site
`-Delta/2` on A sites and `+Delta/2` on B sites.  The empirical grid
starts at 0.40 eV because below that the positive interface branch is
not wall-localized (it merges with the edge continuum).

## Run

```bash
source /home/lcovaci/miniconda3/etc/profile.d/conda.sh
conda activate base
cd "/home/lcovaci/Documents/Default Project/01_delta_sweep"
python run_delta_sweep.py
```

## Selection

* mask `|y| <= 1.0 nm` around the interface
* energy window `|E| <= 0.55 eV`
* interface weight `P >= 0.35`
* wall weight must exceed the weight in the outer 0.9 nm edge regions
  by at least 0.10
* up to 32 candidate states (all levels in the window are kept)
* level = two spin partners grouped within 2 meV

## Outputs

| file | contents |
|---|---|
| `delta_sweep.csv` | one row per (`Delta0`, valley) |
| `delta_sweep_data.npz` | same columns as arrays |
| `delta_sweep_summary.png` | 4-panel summary |

## CSV columns

* `E_neg_meV`, `E_pos_meV` — lower/upper interface-level energies
  (spin-pair mean)
* `gap_meV = E_pos_meV - E_neg_meV`
* `S_neg_abs`, `S_pos_abs` — mean `|<s_z>|` over the spin pair
* `S_neg_low`, `S_pos_low` — `<s_z>` of the lower-energy spin member
* `split_neg_ueV`, `split_pos_ueV` — spin-pair splitting
* `P_neg`, `P_pos` — interface weight
* `v_neg_m_s`, `v_pos_m_s` — Fermi velocity `dE/dk` at the valley, with
  overlap-tracked eigenstates

K and K' spectra are degenerate by time-reversal symmetry; `S_low` and `v`
reverse sign between valleys.

## Key trends

* Gap grows monotonically, `251.8 -> 328.6 meV` for
  `Delta0 = 0.40 -> 0.90 eV`.
* Lower-level `|S|` falls `0.133 -> 0.111`; upper-level `|S|` falls
  `0.154 -> 0.110`.  The wall states are only weakly spin-polarized
  because they are roughly 50/50 layer-mixed and the corrected Rashba
  coupling (1 meV) mixes the spins strongly.
* Lower-level velocity goes `-0.74 -> -0.90 x 10^6 m/s`; upper-level
  `-0.64 -> -0.94 x 10^6 m/s` at K (both signs reverse at K').
* Energies at K and K' agree to < 1 ueV; spins and velocities are
  opposite.  With the double-precision solver the K/K' spin mismatch is
  below `1e-9`.

## Numerical note

The spin quantities use `DoubleSolver` in the shared module, which
diagonalizes the pybinding Hamiltonian with `scipy.linalg.eigh` in double
precision.  This is needed because pybinding's LAPACK solver uses
complex64 eigenvectors; see the top-level README for details.
