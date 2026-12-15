"""Shared configuration builders for the kink-gate optimization.

A configuration is a plain dict:
  n_chains, w (wall width nm), V_edge (eV), edge_width (nm),
  V_gate (meV), dV (meV), mode ('sym'|'top'), F (meV/nm)

Model conventions
-----------------
* fixed: Delta0 = 0.1 eV single kink at the ribbon centre,
  lambda_sv = 0.5 meV, lambda_R = 0.1 meV, lambda_int = 0.042 meV.
* The uniform layer potential U of the lattice is set to zero (as in the
  existing gate scripts); the gates provide the layer potential
      U(y) = 2 V_gate tanh((y-y0)/w)      (top +U/2, bottom -U/2)
  plus a common-mode step
      Vcm(y) = dV (1 + tanh((y-y0)/w)) / 2
  applied to both layers ('sym') or to the top layer only ('top').
* Uniform in-plane field: V_F(y) = F (y - y0).
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pybinding as pb

import blg_ribbon_model as blg
import optim_common as oc

DELTA0 = 0.1          # eV
LAM_SV = 0.5e-3       # eV
LAM_R = 0.1e-3        # eV
LAM_INT = 0.042e-3    # eV


def params():
    p = dict(blg.PARAMS)
    p["U"] = 0.0
    p["lam_sv"] = LAM_SV
    p["lam_R"] = LAM_R
    p["lam_int"] = LAM_INT
    return p


def config_id(cfg):
    return (
        f"n{cfg['n_chains']}_w{cfg['w']:g}_Ve{cfg['V_edge']:g}"
        f"_ew{cfg['edge_width']:g}_Vg{cfg['V_gate']:g}"
        f"_dV{cfg['dV']:g}_{cfg['mode']}_F{cfg['F']:g}"
    )


def base_config(**over):
    cfg = dict(
        n_chains=150, w=0.5, V_edge=0.4, edge_width=1.0,
        V_gate=50.0, dV=0.0, mode="sym", F=0.0,
    )
    cfg.update(over)
    return cfg


def _gate_modifier(y0, cfg):
    w = cfg["w"]
    Vg = cfg["V_gate"] * 1e-3
    dv = cfg["dV"] * 1e-3
    mode = cfg["mode"]

    @pb.onsite_energy_modifier
    def gates(energy, y, sub_id):
        name = str(sub_id)
        s = np.tanh((y - y0) / w)
        U = 2.0 * Vg * s
        Vcm = dv * (1.0 + s) / 2.0
        if "1" in name:
            energy += U / 2.0 + Vcm
        elif "2" in name:
            energy -= U / 2.0 + (Vcm if mode == "sym" else 0.0)
        return energy

    return gates


def _field_modifier(y0, cfg):
    F = cfg["F"] * 1e-3  # eV/nm

    @pb.onsite_energy_modifier
    def field(energy, y):
        return energy + F * (y - y0)

    return field


def build_model(cfg):
    model0, _ = blg.build_model(n_chains=cfg["n_chains"])
    ymin, ymax = model0.system.y.min(), model0.system.y.max()
    y0 = 0.5 * (ymin + ymax)
    mods = [_gate_modifier(y0, cfg)]
    if cfg["F"]:
        mods.append(_field_modifier(y0, cfg))
    model, lat = oc.build(
        cfg["n_chains"], params=params(),
        mass_profile=blg.single_kink(DELTA0, width=cfg["w"], y0=y0),
        edge_potential=cfg["V_edge"], edge_width=cfg["edge_width"],
        modifiers=mods,
    )
    return model, lat, y0


def run_config(cfg, ks, e_max=0.15, batch=8):
    model, lat, y0 = build_model(cfg)
    recs = oc.analyze(model, lat, ks, device="cuda:0", batch=batch,
                      e_max=e_max, y0=y0)
    return recs


def genuine_doublet(rec, p_min=0.15, e_win=0.10, max_split=5e-3,
                    weight_tol=0.05):
    """Stricter Kramers-pair finder than ``optim_common.near_gap_doublet``.

    ``near_gap_doublet`` pairs *adjacent-in-energy* opposite-spin states,
    which can pair two distinct wall subbands (each with its own much
    smaller Kramers splitting) and report a spurious multi-meV ``ds``.
    Here the two members must be each other's nearest opposite-spin
    neighbour in energy, have a splitting below ``max_split`` and carry
    matching wall/edge weights.
    """
    idx = np.where(rec["Pkink"] >= p_min)[0]
    idx = idx[np.abs(rec["E"][idx]) <= e_win]
    E, S = rec["E"][idx], rec["S"][idx]
    Pk, Pe = rec["Pkink"][idx], rec["Pedge"][idx]
    best = None
    for i in range(len(idx)):
        opp = [j for j in range(len(idx)) if j != i and S[i] * S[j] < -0.5]
        if not opp:
            continue
        j = min(opp, key=lambda j: abs(E[j] - E[i]))
        opp2 = [k for k in range(len(idx)) if k != j and S[j] * S[k] < -0.5]
        if min(opp2, key=lambda k: abs(E[k] - E[j])) != i:
            continue
        if abs(E[j] - E[i]) > max_split:
            continue
        if abs(Pk[i] - Pk[j]) > weight_tol or abs(Pe[i] - Pe[j]) > weight_tol:
            continue
        em = 0.5 * (E[i] + E[j])
        if best is None or abs(em) < abs(best["E_mean"]):
            best = dict(
                E_mean=float(em), ds=float(abs(E[j] - E[i])) * 1e3,
                Pkink=float(0.5 * (Pk[i] + Pk[j])),
                Pedge=float(max(Pe[i], Pe[j])),
                purity=float(min(abs(S[i]), abs(S[j]))),
            )
    return best


def metrics_for(cfg, e_max=0.15, batch=8):
    recs = run_config(cfg, [oc.K_POINT, oc.K_PRIME], e_max=e_max, batch=batch)
    m = oc.metrics(recs, recs)
    row = dict(config_id=config_id(cfg), **cfg, **m)
    row["enhanced"] = bool(np.isfinite(m["ds_K"]) and m["ds_K"] > 2.0 * LAM_SV * 1e3)
    for tag, rec in (("K", recs[0]), ("Kp", recs[1])):
        g = genuine_doublet(rec)
        for key in ("ds", "Pkink", "Pedge", "purity"):
            row[f"g{key}_{tag}"] = g[key] if g is not None else np.nan
    row["enhanced_genuine"] = bool(
        np.isfinite(row["gds_K"]) and row["gds_K"] > 2.0 * LAM_SV * 1e3
    )
    return row
