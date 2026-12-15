# Spin/valley-filtering optimization campaign

Goal: maximize the spin/valley selectivity of domain-wall states in the
proximitized BLG ribbon for single-kink and kink-antikink geometries, up
to 200 chains (1600 sites), using the batched GPU eigensolver
(`gpu_solver.GPUBatchSolver`, torch complex128).

## Figure of merit

`optim_common.py` defines the shared metrics. At each valley (k = K, K')
the wall states form spin-split Kramers pairs; the *near-gap doublet* is
the opposite-spin wall pair whose mean energy is closest to E = 0.

| symbol | meaning |
|---|---|
| `ds` | spin splitting of the near-gap doublet (meV) |
| `purity` | min(&#124;&lt;s_z&gt;&#124;) of the two members |
| `Pkink` | mean wall weight of the doublet |
| `Pedge` | max edge weight of the doublet |
| `S_low` | &lt;s_z&gt; of the lower member |
| `valley` | &#124;S_low(K) - S_low(K')&#124;/2 (1 = ideal spin-valley locking) |

```
score = ds * (0.5+0.5*purity) * (0.5+0.5*valley)
           * (0.5+0.5*loc) * (0.5+0.5*iso)

loc = clip((Pkink-0.15)/0.35, 0, 1)
iso = clip(1-Pedge/0.3, 0, 1)
```

Valley is defined by the k-point: the wall is smooth on the lattice
scale, so intervalley scattering is negligible and states at k = K (K')
carry valley K (K'). Time reversal then gives S_low(K') = -S_low(K) for
ideal spin-valley locking. `ds` is the energy window around the doublet
in which no other wall state of the same spin exists, i.e. the width of
the spin-filtered energy window.

## Agents and search axes

| dir | axis |
|---|---|
| `A_kink_soc/` | SOC parameters: lambda_sv, lambda_R, lambda_int, Delta0, wall width |
| `B_kink_gates/` | edge potential, gate amplitude, common-mode step (symmetric vs top-only), in-plane field |
| `C_kink_antikink/` | domain width W, wall width, Delta0, lambda_sv; per-wall spin structure |
| `D_scaling_field/` | 100/150/200 chains scaling, in-plane field, layer-selective gate, disorder robustness |

Each agent writes its own scripts, data, figures and `REPORT.md` in its
directory. Shared physics files (`blg_ribbon_model.py`, `gpu_solver.py`,
`optim_common.py`) are read-only during the campaign.

## Conventions

- Mass: A sites -Delta/2, B sites +Delta/2 (Eq. S1 of arXiv:2612.11955).
- Wall mask: |y-y0| < 3 nm; edge mask: 2 nm at each armchair edge.
- Default ribbon: 150 chains (1200 sites); up to 200 chains (1600).
- Spin-sensitive data always use complex128 (pybinding's native
  complex64 eigenvectors mix the micro-eV spin doublets).
