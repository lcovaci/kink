"""
Shared metrics for optimizing spin/valley filtering at BLG domain walls.

Definitions used by all optimization agents
--------------------------------------------
A domain-wall ("kink") state is a state with substantial weight in a
window of half-width ``kink_half`` around the wall centre(s) and more
wall weight than edge weight.  At a given valley (k = K or K') the wall
states form spin-split Kramers pairs; the *near-gap doublet* is the
opposite-spin wall pair whose mean energy is closest to E = 0.

Filtering figures of merit
--------------------------
- ``ds``      spin splitting of the near-gap doublet (meV).
- ``purity``  min(|<s_z>|) of the two doublet members (0..1).
- ``Pkink``   mean wall weight of the doublet (0..1).
- ``Pedge``   max edge weight of the doublet (0..1).
- ``S_low``   <s_z> of the lower doublet member.
- ``valley``  |S_low(K) - S_low(K')| / 2 (1 for ideal spin-valley
              locking, 0 if both valleys have the same spin).
- ``score``   ds * (0.5+0.5*purity) * (0.5+0.5*valley)
                  * (0.5+0.5*loc) * (0.5+0.5*iso)
              with loc = clip((Pkink-0.15)/0.35, 0, 1) and
              iso = clip(1-Pedge/0.3, 0, 1).

Valley is defined by the k-point: the wall is smooth on the scale of
the lattice, so intervalley scattering is negligible and states at
k = K (K') carry valley K (K').  The two valleys are related by time
reversal, so ideal spin-valley locking gives S_low(K') = -S_low(K).

All spin-sensitive work uses double precision through the batched GPU
solver (``gpu_solver.GPUBatchSolver``, torch complex128).
"""

import json
import pathlib

import numpy as np
import pybinding as pb

import blg_ribbon_model as blg
from gpu_solver import GPUBatchSolver, mask_weights, spin_expectation

K_POINT = 2.0 * np.pi / (3.0 * blg.A)
K_PRIME = -K_POINT


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------
def build(
    n_chains,
    params=None,
    mass_profile=None,
    edge_potential=0.0,
    edge_width=1.0,
    modifiers=(),
    lattice=None,
):
    """Ribbon model with optional mass profile, edge potential and extra
    pybinding onsite modifiers (e.g. gates).  Mirrors
    ``blg_ribbon_model.build_model`` but accepts arbitrary modifiers.
    ``lattice`` can be a pre-built (and possibly modified) lattice, e.g.
    one with extra onsite spin-flip hoppings."""
    params = dict(blg.PARAMS if params is None else params)
    lat = blg.build_lattice(params) if lattice is None else lattice
    shape = pb.primitive(1, n_chains)
    sym = pb.translational_symmetry(a1=True, a2=False)
    base = pb.Model(lat, shape, sym)
    ymin, ymax = base.system.y.min(), base.system.y.max()

    mods = []
    if mass_profile is not None:
        @pb.onsite_energy_modifier
        def mass_modifier(energy, y, sub_id):
            name = str(sub_id)
            d = mass_profile(y)
            if name.startswith("A"):
                energy -= d / 2.0
            elif name.startswith("B"):
                energy += d / 2.0
            return energy

        mods.append(mass_modifier)

    if edge_potential:
        @pb.onsite_energy_modifier
        def edge_modifier(energy, y):
            edge = (y < ymin + edge_width) | (y > ymax - edge_width)
            return energy + edge_potential * edge

        mods.append(edge_modifier)

    mods.extend(modifiers)
    model = pb.Model(lat, shape, sym, *mods)
    return model, lat


# ---------------------------------------------------------------------------
# Spectra on the GPU solver
# ---------------------------------------------------------------------------
def analyze(
    model,
    lat,
    ks,
    device=None,
    batch=8,
    e_max=0.15,
    kink_half=3.0,
    edge_half=2.0,
    y0=None,
    extra_masks=None,
    kink_centers=None,
):
    """Diagonalize at each k and return per-k state data within |E|<=e_max.

    Returns a list of dicts with k, E, S (=<s_z>), Pkink, Pedge and the
    weights of any ``extra_masks`` (dict name -> boolean site mask).

    ``kink_centers`` optionally gives a list of wall positions; the wall
    mask is then the union of ``|y - yc| < kink_half`` over the centres
    (use this for kink-antikink geometries with walls separated by more
    than ``kink_half``).  By default the mask is ``|y - y0| < kink_half``.
    """
    names, y, layer, up = blg.site_data(model, lat)
    if y0 is None:
        y0 = 0.5 * (y.min() + y.max())
    if kink_centers is None:
        kink = np.abs(y - y0) < kink_half
    else:
        kink = np.zeros(len(y), dtype=bool)
        for yc in kink_centers:
            kink |= np.abs(y - yc) < kink_half
    edge = (y < y.min() + edge_half) | (y > y.max() - edge_half)
    extra_masks = dict(extra_masks or {})

    gpu = GPUBatchSolver(
        model, batch_size=batch, devices=None if device is None else [device]
    )
    dev = gpu.devices[0]
    kink_t = __import__("torch").tensor(kink, device=dev)
    edge_t = __import__("torch").tensor(edge, device=dev)
    up_t = __import__("torch").tensor(up, device=dev)
    extra_t = {
        k: __import__("torch").tensor(v, device=dev)
        for k, v in extra_masks.items()
    }

    out = []
    for chunk, evals, evecs in gpu.iter_batches(np.asarray(ks, dtype=float)):
        S = spin_expectation(evecs, up_t)
        P = mask_weights(evecs, kink_t)
        Pe = mask_weights(evecs, edge_t)
        Ex = {k: mask_weights(evecs, v) for k, v in extra_t.items()}
        E_np = evals.cpu().numpy()
        S_np = S.cpu().numpy()
        P_np = P.cpu().numpy()
        Pe_np = Pe.cpu().numpy()
        Ex_np = {k: v.cpu().numpy() for k, v in Ex.items()}
        for bi in range(len(chunk)):
            sel = np.abs(E_np[bi]) <= e_max
            rec = dict(
                k=float(chunk[bi, 0]),
                E=E_np[bi][sel].copy(),
                S=S_np[bi][sel].copy(),
                Pkink=P_np[bi][sel].copy(),
                Pedge=Pe_np[bi][sel].copy(),
            )
            for k in Ex_np:
                rec[k] = Ex_np[k][bi][sel].copy()
            out.append(rec)
    return out


def record_at(records, k_target, tol=1e-9):
    """Record whose k is closest to k_target."""
    return min(records, key=lambda r: abs(r["k"] - k_target))


# ---------------------------------------------------------------------------
# Wall states and the near-gap doublet
# ---------------------------------------------------------------------------
def wall_states(rec, p_min=0.15, edge_guard=0.0, pkey="Pkink", ekey="Pedge"):
    m = rec[pkey] >= p_min
    if edge_guard is not None:
        m &= (rec[pkey] - rec[ekey]) >= edge_guard
    return np.where(m)[0]


def near_gap_doublet(rec, p_min=0.15, edge_guard=0.0, e_win=0.10,
                     max_split=0.005, pkey="Pkink", ekey="Pedge"):
    """Opposite-spin wall pair with mean energy closest to zero.

    ``pkey``/``ekey`` select the wall and edge weight arrays, so the
    same function can be used per wall of a kink-antikink geometry by
    passing e.g. ``pkey="Pwall_L", ekey="Pedge"``.

    ``max_split`` (eV) caps the energy separation of the pair.  It must
    stay small compared with the spacing between distinct wall
    subbands (tens of meV): otherwise two unrelated wall levels with
    opposite spin can be paired and produce a spurious ``ds``.  The
    default is 5 meV, well above any genuine lambda_SV splitting.

    Returns dict(E_mean, ds, purity, Pkink, Pedge, S_low, S_high) or None.
    """
    idx = wall_states(rec, p_min=p_min, edge_guard=edge_guard,
                      pkey=pkey, ekey=ekey)
    idx = idx[np.abs(rec["E"][idx]) <= e_win]
    order = idx[np.argsort(rec["E"][idx])]
    best = None
    for i in range(len(order) - 1):
        a, b = order[i], order[i + 1]
        if rec["S"][a] * rec["S"][b] > -0.5:
            continue
        if abs(rec["E"][b] - rec["E"][a]) > max_split:
            continue
        e_mean = 0.5 * (rec["E"][a] + rec["E"][b])
        if best is None or abs(e_mean) < abs(best["E_mean"]):
            best = dict(
                E_mean=float(e_mean),
                ds=float(rec["E"][b] - rec["E"][a]) * 1e3,
                purity=float(min(abs(rec["S"][a]), abs(rec["S"][b]))),
                Pkink=float(0.5 * (rec[pkey][a] + rec[pkey][b])),
                Pedge=float(max(rec[ekey][a], rec[ekey][b])),
                S_low=float(rec["S"][a]),
                S_high=float(rec["S"][b]),
            )
    return best


def metrics(records_k, records_kp, p_min=0.15, edge_guard=0.0):
    """Filtering metrics from K and K' spectra (records at the valleys)."""
    out = {}
    for tag, recs, kt in (("K", records_k, K_POINT),
                          ("Kp", records_kp, K_PRIME)):
        rec = record_at(recs, kt)
        d = near_gap_doublet(rec, p_min=p_min, edge_guard=edge_guard)
        if d is None:
            for key in ("ds", "purity", "Pkink", "Pedge", "S_low"):
                out[f"{key}_{tag}"] = np.nan
        else:
            for key in ("ds", "purity", "Pkink", "Pedge", "S_low"):
                out[f"{key}_{tag}"] = d[key]
    out["valley"] = abs(out["S_low_K"] - out["S_low_Kp"]) / 2.0
    out["score"] = score(out)
    return out


def score(m):
    if not np.isfinite(m.get("ds_K", np.nan)):
        return 0.0
    ds = m["ds_K"]
    pur = 0.5 * (m["purity_K"] + m["purity_Kp"])
    val = m["valley"]
    loc = np.clip((0.5 * (m["Pkink_K"] + m["Pkink_Kp"]) - 0.15) / 0.35, 0, 1)
    iso = np.clip(1.0 - 0.5 * (m["Pedge_K"] + m["Pedge_Kp"]) / 0.3, 0, 1)
    return float(
        ds * (0.5 + 0.5 * pur) * (0.5 + 0.5 * val)
        * (0.5 + 0.5 * loc) * (0.5 + 0.5 * iso)
    )


# ---------------------------------------------------------------------------
# Results I/O
# ---------------------------------------------------------------------------
def save_rows(rows, path):
    """Save a list of dicts as JSON (and a flat CSV of numeric fields)."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=1, default=float))
    keys = sorted({k for r in rows for k in r
                   if isinstance(r[k], (int, float, np.floating))})
    lines = [",".join(keys)]
    for r in rows:
        lines.append(",".join(str(r.get(k, "")) for k in keys))
    path.with_suffix(".csv").write_text("\n".join(lines) + "\n")


def pareto(rows, key="score"):
    """Rows not dominated in (score, Pkink, -Pedge)."""
    out = []
    for r in sorted(rows, key=lambda x: -x[key]):
        ok = True
        for q in out:
            if (q[key] >= r[key]
                    and q.get("Pkink_K", 0) >= r.get("Pkink_K", 0)
                    and q.get("Pedge_K", 1) <= r.get("Pedge_K", 1)):
                ok = False
                break
        if ok:
            out.append(r)
    return out
