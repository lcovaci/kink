"""
Kink-antikink from an INTERLAYER POTENTIAL profile (no staggered mass).

  U(y) = U0 * [tanh((y-y0+W/2)/w) - tanh((y-y0-W/2)/w) - 1]
  top layer onsite += U(y)/2,  bottom layer onsite -= U(y)/2

The two domains have opposite layer polarization (+U0 / -U0).  In the
8-band model with gamma1 = 378 meV and Delta_d = 19 meV, the bulk gap at
K is (to excellent accuracy)

  gap = U0 - lambda_SV_bottom

so U0 = gap + lambda_SV_bottom gives a 0.2 eV gap for any chosen
bottom-layer lambda_SV.  There is no staggered mass (Delta0 = 0).

Layer-selective study: magnetic exchange on the top layer, SOC on the
bottom layer (same conventions as layer_soc_exchange_*).
"""

import numpy as np
import pybinding as pb

import blg_ribbon_model as blg
import optim_common as oc
import layered_model as lm

GAP_TARGET = 0.2          # eV
N_CHAINS = 200
KINK_HALF = 3.0
E_MAX = 0.20


def u0_for_gap(lsv_mev, gap=GAP_TARGET):
    """Interlayer potential amplitude giving the requested bulk gap."""
    return gap + lsv_mev * 1e-3


def interlayer_kink_modifier(U0, y0, W, w):
    @pb.onsite_energy_modifier
    def interlayer(energy, y, sub_id):
        name = str(sub_id)
        profile = U0 * (
            np.tanh((y - y0 + W / 2.0) / w)
            - np.tanh((y - y0 - W / 2.0) / w) - 1.0
        )
        if "1" in name:
            energy += profile / 2.0
        elif "2" in name:
            energy -= profile / 2.0
        return energy

    return interlayer


def geometry_y0(n=N_CHAINS):
    m0, _ = oc.build(n)
    return 0.5 * (m0.system.y.min() + m0.system.y.max())


def geometry_extent(n=N_CHAINS):
    m0, _ = oc.build(n)
    ymin, ymax = m0.system.y.min(), m0.system.y.max()
    return ymin, ymax, 0.5 * (ymin + ymax)


def edge_mass_modifier(edge_mass, ymin, ymax, edge_width):
    """Large staggered mass at the two armchair (non-periodic) edges.

    A sites get -edge_mass/2, B sites +edge_mass/2 inside the outer
    `edge_width` nanometres, pushing the armchair edge states out of the
    Dirac-point energy window without affecting the wall states.
    """
    @pb.onsite_energy_modifier
    def edge_mass_mod(energy, y, sub_id):
        name = str(sub_id)
        edge = (y < ymin + edge_width) | (y > ymax - edge_width)
        if name.startswith("A"):
            energy -= edge_mass / 2.0 * edge
        elif name.startswith("B"):
            energy += edge_mass / 2.0 * edge
        return energy

    return edge_mass_mod


def build_model(lsv_mev, W=6.0, w=0.5, dz_mev=0.0, lr_mev=0.0,
                lint_mev=0.02, edge_pot=0.4, n=N_CHAINS, y0=None,
                U0=None, edge_mass=0.0, edge_width=1.0):
    """Interlayer-potential kink-antikink, top exchange, bottom SOC."""
    if y0 is None:
        y0 = geometry_y0(n)
    if U0 is None:
        U0 = u0_for_gap(lsv_mev)
    lp = dict(lam_int_top=0.0, lam_sv_top=0.0, lam_R_top=0.0,
              lam_int_bottom=lint_mev * 1e-3,
              lam_sv_bottom=lsv_mev * 1e-3,
              lam_R_bottom=lr_mev * 1e-3, U=0.0)
    lat = lm.build_lattice_layered(lp)
    mods = [interlayer_kink_modifier(U0, y0, W, w)]
    if dz_mev:
        mods.append(lm.exchange_modifier(dz_mev * 1e-3, "top"))
    if edge_mass:
        ymin, ymax, _ = geometry_extent(n)
        mods.append(edge_mass_modifier(edge_mass, ymin, ymax, edge_width))
    model, lat = oc.build(
        n, mass_profile=None, edge_potential=edge_pot, edge_width=1.0,
        modifiers=mods, lattice=lat,
    )
    return model, lat, y0


def evaluate(lsv_mev, W=6.0, w=0.5, dz_mev=0.0, device="cuda:1",
             n=N_CHAINS, edge_pot=0.4, lr_mev=0.0, edge_mass=0.0,
             edge_width=1.0):
    """Strict wall-doublet metrics at K and K' for the interlayer kink."""
    model, lat, y0 = build_model(lsv_mev, W, w, dz_mev, lr_mev=lr_mev,
                                 edge_pot=edge_pot, n=n, edge_mass=edge_mass,
                                 edge_width=edge_width)
    names, y, layer, up = blg.site_data(model, lat)
    top = np.array(layer, dtype=bool)
    extra = {"Ptop": top}
    out = {}
    for tag, k in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        rec = oc.analyze(
            model, lat, [k], device=device, batch=2, e_max=E_MAX,
            kink_half=KINK_HALF, edge_half=2.0, y0=y0, extra_masks=extra,
            kink_centers=[y0 - W / 2.0, y0 + W / 2.0],
        )[0]
        pair = lm.select_wall_doublet(rec, p_min=0.5, max_split=0.035,
                                      e_max=E_MAX)
        if pair is None:
            return None
        out[f"ds_{tag}"] = pair["ds"]
        out[f"centroid_{tag}"] = pair["centroid"]
        out[f"purity_{tag}"] = pair["purity"]
        out[f"Pkink_{tag}"] = pair["Pkink"]
        out[f"Pedge_{tag}"] = pair["Pedge"]
        out[f"wtop_{tag}"] = pair.get("Ptop", np.nan)
        out[f"E_lo_{tag}"] = pair["E_lo"]
        out[f"E_hi_{tag}"] = pair["E_hi"]
    out["valley_asym"] = abs(out["ds_K"] - out["ds_Kp"])
    out["ds_small"] = min(out["ds_K"], out["ds_Kp"])
    out["ds_large"] = max(out["ds_K"], out["ds_Kp"])
    out["ds_ratio"] = out["ds_small"] / out["ds_large"]
    out["centroid_split"] = abs(out["centroid_K"] - out["centroid_Kp"])
    out["wtop"] = 0.5 * (out["wtop_K"] + out["wtop_Kp"])
    out["Pkink"] = 0.5 * (out["Pkink_K"] + out["Pkink_Kp"])
    out["Pedge"] = 0.5 * (out["Pedge_K"] + out["Pedge_Kp"])
    return out
