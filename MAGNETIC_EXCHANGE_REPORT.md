# Magnetic exchange and valley degeneracy on the kink-antikink filter

Follow-up to the spin/valley-filtering optimization (`optim/`): the
best configuration from the synthesis,

```
kink-antikink W=4 nm, w=1 nm, Delta0=0.2 eV,
lambda_SV=2 meV, lambda_R=0.3 meV, lambda_int=0.02 meV,
V_edge=0.4 eV, 200 chains (1600 sites)
```

is perturbed by an out-of-plane exchange `H = Delta(y) s_z` or an
in-plane spin-flip exchange `H = t_ex s_x,s_y`.  Run with the batched GPU
solver (torch complex128): `kink_magnetic_exchange.py`.

Outputs: `blg_ribbon_kink_magnetic_exchange_zeeman.png`,
`..._inplane.png`, `..._dispersion.png`, `..._data.npz`,
`magnetic_exchange_results.json/.csv`.

## Out-of-plane exchange profiles

| profile | form |
|---|---|
| `uniform` | Delta on every site (Zeeman) |
| `top` | top (proximitized) layer only |
| `layer_antisym` | +Delta top, -Delta bottom |
| `sublattice` | +Delta on A, -Delta on B |
| `low_energy` | +Delta on A1, -Delta on B2 |
| `wall` | within 3 nm of either domain wall |
| `domain_sign` | +Delta on one wall, -Delta on the other |

## Main result: spin-only versus valley-odd exchange

Zero-field near-gap pair: splitting `ds0 = 2.936 meV`, one member per
spin, perfectly polarized (`purity = 1`), wall weight 0.56, edge weight
< 10^-3.

The table gives `ds` at K and K' for Delta = 4 and 16 meV.

| profile | ds K (4) | ds K' (4) | transfer (4) | ds K (16) | ds K' (16) | transfer (16) |
|---|---|---|---|---|---|---|
| uniform | 10.94 | 5.06 | -5.87 | 34.94 | 29.06 | -5.87 |
| top | 8.84 | 2.97 | -5.87 | 26.52 | 20.67 | -5.85 |
| wall | 9.33 | 3.46 | -5.87 | 28.47 | 22.58 | -5.89 |
| layer_antisym | 6.74 | 0.88 | -5.87 | 17.88 | 12.10 | -5.78 |
| **sublattice** | **0.34** | **6.21** | **+5.87** | 10.17 | 16.01 | +5.84 |
| low_energy | 3.20 | 2.67 | -0.53 | 4.00 | 1.87 | -2.14 |
| domain_sign | 2.05 | 3.83 | +1.78 | 0.30 | 6.25 | +5.95 |

`transfer = ds(K') - ds(K)` (meV).

1. **A uniform Zeeman term does not produce a valley splitting of the
   pair centroid.**  It shifts up and down symmetrically in each valley,
   so the mean energy of the Kramers pair is unchanged.  What it does is
   transfer spin splitting between valleys: `ds(K) = ds0 + 2 Delta` and
   `ds(K') = |ds0 - 2 Delta|`, so the sum stays bounded by `2 ds0`.
   The same holds for every purely spin-dependent profile (`top`,
   `wall`): `transfer = -2 ds0`.
2. **A sublattice-selective exchange does the opposite.**  It acts like
   `m tau_z s_z`, so the spin splitting is transferred the other way:
   at Delta = 4 meV, `ds(K) = 0.34` meV but `ds(K') = 6.21` meV.  One
   valley becomes nearly spin-degenerate while the other doubles its
   splitting.  The sign of `transfer` is the clean discriminator
   between spin-only and valley-odd exchange.
3. **Layer-antisymmetric exchange is not valley-odd in practice.**
   Despite being `+Delta` on one layer and `-Delta` on the other, it
   behaves like a spin-only term (`transfer = -5.87`) because the wall
   state is not a pure low-energy dimer orbital.
4. **The "clean" low-energy exchange is weak** (`transfer = -0.53` at
   4 meV): the wall state has substantial weight outside A1/B2, so an
   exchange acting only on those orbitals couples weakly.
5. **A sign-changing (magnetic domain-wall) exchange mimicks a
   valley-odd term** (`transfer = +5.95` at 16 meV): the near-gap pair
   has different weight on the two walls, so the two members see
   opposite exchange.
6. **The spin-averaged valley splitting stays small.**  The centroid
   shift is at most ~0.4 meV for Delta = 32 meV, because `m tau_z s_z`
   is traceless in both spin and valley.  The valley degeneracy breaking
   is therefore a redistribution of the spin splitting, not a rigid
   shift of the K and K' levels.
7. **Localization survives moderate exchange.**  `P_wall` stays at 0.56
   up to Delta ~ 16 meV and `P_edge` stays < 10^-3.  At 32 meV the
   domain-wall profile starts to delocalize (`P_wall = 0.17`,
   `P_edge = 0.06`).  A practical magnetic tuning window is
   `Delta <~ 16 meV`.

## In-plane exchange (spin-flip)

`H = t_ex s_x` (or `s_y`) added on all sites or the top layer only.

| t_ex (meV) | all sites: ds | purity | top only: ds | purity |
|---|---|---|---|---|
| 0 | 2.94 | 1.00 | 2.94 | 1.00 |
| 1 | 3.55 | 0.83 | 2.94 | 1.00 |
| 2 | 4.96 | 0.00 | 2.94 | 1.00 |
| 4 | 8.52 | 0.00 | 2.94 | 1.00 |
| 8 | 16.26 | 0.00 | 2.94 | 1.00 |

- An in-plane exchange rotates the spin quantization axis.  The levels
  split further (`ds` grows), but `<s_z>` collapses to zero: the
  eigenstates become equal-weight up/down superpositions, i.e. the
  polarization is no longer along z.  This is a rotation of the filter
  axis, not a loss of polarization, but it destroys the spin-valley
  contrast in `s_z` and produces no K/K' spectral splitting.
- The top-layer-only in-plane exchange has no effect on the near-gap
  pair at all (the wall doublet has negligible top-layer spin-flip
  weight for these states), in contrast to the top-layer out-of-plane
  exchange, which splits the pair strongly.

## Recommended use

- For a **spin filter with valley-selective splitting**, use a
  sublattice-selective exchange (or a magnetic domain-wall exchange).
  At Delta = 4 meV the near-gap splitting is 6.2 meV in one valley and
  0.34 meV in the other, with perfect spin purity.  This is the closest
  realization of a valley-selective spin filter found in this study.
- For a **valley-preserving spin filter**, a uniform Zeeman term is
  better: it doubles the splitting in one valley while keeping the
  centroid degenerate; the price is that the other valley's splitting is
  reduced.
- Avoid strong in-plane exchange if `s_z` polarization matters.

## Caveats

- The exchange is a mean-field onsite term; magnetic order from a
  substrate is treated as an external field, not self-consistently.
- The `near-gap` pair is selected among wall states with
  `P_wall >= 0.15` and `|E| <= 0.2 eV`; four levels per valley are used
  for the rank-matched comparison.
- Centroid shifts are second order in the exchange and therefore small;
  the primary valley-odd observable is the spin-splitting transfer.
