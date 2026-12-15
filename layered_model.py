"""
Layer-resolved lattice for the BLG ribbon.

Same 8-sublattice model as ``blg_ribbon_model.build_lattice`` (Eq. S1 of
arXiv:2612.11955), but every spin-orbit parameter can be set per layer:

  lam_int_top, lam_int_bottom   intrinsic (Kane-Mele) SOC
  lam_sv_top,  lam_sv_bottom    sublattice-resolved intrinsic SOC
                                (+ on A, - on B within the layer)
  lam_R_top,   lam_R_bottom     Rashba SOC on intralayer A-B bonds

With the defaults
  top:    lam_int, lam_sv, lam_R   (all as in blg.PARAMS)
  bottom: lam_int, 0, 0
the Hamiltonian is identical to the original model (checked to machine
precision by ``validate_reproduction``).

Mass, edge potential and magnetic exchange are added through modifiers
(see ``optim_common.build`` and ``exchange_modifier``).
"""

import numpy as np
import pybinding as pb

import blg_ribbon_model as blg

A = blg.A
A_CC = blg.A_CC
H = blg.H
D_LAYER = blg.D_LAYER
SQ3 = blg.SQ3

DEFAULT_LAYER_PARAMS = dict(
    gamma0=blg.PARAMS["gamma0"],
    gamma1=blg.PARAMS["gamma1"],
    gamma3=blg.PARAMS["gamma3"],
    gamma4=blg.PARAMS["gamma4"],
    delta_d=blg.PARAMS["delta_d"],
    U=blg.PARAMS["U"],
    lam_int_top=blg.PARAMS["lam_int"],
    lam_int_bottom=blg.PARAMS["lam_int"],
    lam_sv_top=blg.PARAMS["lam_sv"],
    lam_sv_bottom=0.0,
    lam_R_top=blg.PARAMS["lam_R"],
    lam_R_bottom=0.0,
)


def build_lattice_layered(layer_params=None):
    """8-sublattice lattice with per-layer SOC parameters."""
    p = dict(DEFAULT_LAYER_PARAMS)
    if layer_params is not None:
        p.update(layer_params)

    a1 = np.array([A, 0.0])
    a2 = np.array([A / 2.0, H])
    A1 = np.array([0.0, -A_CC / 2.0, 0.0])
    B1 = np.array([0.0, A_CC / 2.0, 0.0])
    shift = np.array([0.0, -A_CC, -D_LAYER])
    bases = {
        "A1": dict(pos=A1, layer=1, sub="A"),
        "B1": dict(pos=B1, layer=1, sub="B"),
        "A2": dict(pos=A1 + shift, layer=2, sub="A"),
        "B2": dict(pos=B1 + shift, layer=2, sub="B"),
    }

    lat = pb.Lattice(a1=a1, a2=a2)
    for name, b in bases.items():
        onsite = p["U"] / 2.0 if b["layer"] == 1 else -p["U"] / 2.0
        if name.startswith("A1") or name.startswith("B2"):
            onsite += p["delta_d"]
        for spin in "ud":
            lat.add_sublattices((name + spin, b["pos"], onsite))

    def disp(i, j, n1, n2):
        shift_xy = np.array(
            [n1 * a1[0] + n2 * a2[0], n1 * a1[1] + n2 * a2[1], 0.0]
        )
        return bases[j]["pos"] + shift_xy - bases[i]["pos"]

    def bond_key(i, j, n1, n2):
        return min((i, j, n1, n2), (j, i, -n1, -n2))

    def pairs(pred, rng=3):
        out = []
        seen = set()
        for i in bases:
            for j in bases:
                for n1 in range(-rng, rng + 1):
                    for n2 in range(-rng, rng + 1):
                        d = disp(i, j, n1, n2)
                        if pred(i, j, d):
                            key = bond_key(i, j, n1, n2)
                            if key in seen:
                                continue
                            seen.add(key)
                            out.append((i, j, n1, n2, d))
        return out

    def close(d, target):
        return abs(np.linalg.norm(d) - target) < 1e-4

    def close_xy(d, target):
        return abs(np.linalg.norm(d[:2]) - target) < 1e-4

    def lam_R(layer):
        return p["lam_R_top"] if layer == 1 else p["lam_R_bottom"]

    # Nearest-neighbour intralayer hopping and Rashba SOC.
    for i, j, n1, n2, d in pairs(
        lambda i, j, d: bases[i]["layer"] == bases[j]["layer"]
        and bases[i]["sub"] == "A"
        and bases[j]["sub"] == "B"
        and close(d, A_CC)
    ):
        for spin in "ud":
            lat.add_one_hopping([n1, n2], i + spin, j + spin, -p["gamma0"])
        lam = lam_R(bases[i]["layer"])
        if lam:
            norm = np.linalg.norm(d)
            dx, dy = d[0] / norm, d[1] / norm
            t_ud = 1j * (2.0 / 3.0) * lam * (dy + 1j * dx)
            t_du = 1j * (2.0 / 3.0) * lam * (dy - 1j * dx)
            lat.add_one_hopping([n1, n2], i + "u", j + "d", t_ud)
            lat.add_one_hopping([n1, n2], i + "d", j + "u", t_du)

    # gamma1: vertical A1-B2 dimer.
    for i, j, n1, n2, d in pairs(
        lambda i, j, d: bases[i]["layer"] == 1
        and bases[j]["layer"] == 2
        and bases[i]["sub"] == "A"
        and bases[j]["sub"] == "B"
        and abs(d[0]) < 1e-6
        and abs(d[1]) < 1e-6
    ):
        for spin in "ud":
            lat.add_one_hopping([n1, n2], i + spin, j + spin, p["gamma1"])

    # gamma3: A2-B1 interlayer next-nearest-neighbour.
    for i, j, n1, n2, d in pairs(
        lambda i, j, d: bases[i]["layer"] == 2
        and bases[j]["layer"] == 1
        and bases[i]["sub"] == "A"
        and bases[j]["sub"] == "B"
        and close_xy(d, A_CC)
    ):
        for spin in "ud":
            lat.add_one_hopping([n1, n2], i + spin, j + spin, -p["gamma3"])

    # gamma4: A1-A2 and B1-B2 interlayer next-nearest-neighbour.
    for i, j, n1, n2, d in pairs(
        lambda i, j, d: bases[i]["layer"] == 1
        and bases[j]["layer"] == 2
        and bases[i]["sub"] == bases[j]["sub"]
        and close_xy(d, A_CC)
    ):
        for spin in "ud":
            lat.add_one_hopping([n1, n2], i + spin, j + spin, p["gamma4"])

    # Intrinsic SOC: next-nearest-neighbour same sublattice, same layer.
    def common_nn_sign(i, j, off):
        pi = bases[i]["pos"][:2]
        pj = bases[j]["pos"][:2] + off[0] * a1 + off[1] * a2
        layer = bases[i]["layer"]
        sub_i = bases[i]["sub"]
        for k in bases:
            if bases[k]["layer"] != layer or bases[k]["sub"] == sub_i:
                continue
            for m1 in range(-3, 4):
                for m2 in range(-3, 4):
                    pk = bases[k]["pos"][:2] + m1 * a1 + m2 * a2
                    if (
                        abs(np.linalg.norm(pk - pi) - A_CC) < 1e-4
                        and abs(np.linalg.norm(pj - pk) - A_CC) < 1e-4
                    ):
                        return np.sign(np.cross(pk - pi, pj - pk))
        raise RuntimeError(f"no common nearest neighbour for {i}->{j} {off}")

    nnn_seen = set()
    for i in bases:
        for j in bases:
            if (
                bases[i]["layer"] != bases[j]["layer"]
                or bases[i]["sub"] != bases[j]["sub"]
            ):
                continue
            for n1 in range(-2, 3):
                for n2 in range(-2, 3):
                    d = disp(i, j, n1, n2)
                    if not close(d, A):
                        continue
                    key = bond_key(i, j, n1, n2)
                    if key in nnn_seen:
                        continue
                    nnn_seen.add(key)
                    nu = common_nn_sign(i, j, (n1, n2))
                    layer = bases[i]["layer"]
                    sub = bases[i]["sub"]
                    if layer == 1:
                        lam = p["lam_int_top"] + (
                            p["lam_sv_top"] if sub == "A" else -p["lam_sv_top"]
                        )
                    else:
                        lam = p["lam_int_bottom"] + (
                            p["lam_sv_bottom"] if sub == "A"
                            else -p["lam_sv_bottom"]
                        )
                    for spin, sz in (("u", +1), ("d", -1)):
                        t = 1j * lam * sz * nu / (3.0 * SQ3)
                        lat.add_one_hopping([n1, n2], i + spin, j + spin, t)

    lat.min_neighbors = 1
    return lat


def select_wall_doublet(rec, p_min=0.5, max_split=0.035, e_max=0.2):
    """Robust near-gap wall doublet from a spectrum record.

    A doublet is an opposite-spin pair of wall-localized states
    (Pkink >= p_min) with level separation <= max_split.  Among all such
    pairs within |E| <= e_max, the pair whose centroid is closest to
    E = 0 is returned (the field-free Kramers pair or its exchange-split
    continuation).  The strict wall weight excludes edge-hybridized
    leakage states; max_split excludes cross-doublet pairings.

    Returns dict(i_lo, i_hi, E_lo, E_hi, S_lo, S_hi, centroid, ds,
    purity, Pkink, Pedge, Ptop) or None.  Ptop is included only if the
    record has a ``Ptop`` field.
    """
    idx = np.where((rec["Pkink"] >= p_min)
                   & (np.abs(rec["E"]) <= e_max))[0]
    best = None
    for ia in range(len(idx)):
        for ib in range(ia + 1, len(idx)):
            i, j = int(idx[ia]), int(idx[ib])
            if rec["S"][i] * rec["S"][j] > -0.5:
                continue
            if abs(rec["E"][i] - rec["E"][j]) > max_split:
                continue
            cent = 0.5 * (rec["E"][i] + rec["E"][j])
            if best is not None and abs(cent) >= abs(best["centroid"]):
                continue
            lo, hi = (i, j) if rec["E"][i] <= rec["E"][j] else (j, i)
            out = dict(
                i_lo=lo, i_hi=hi,
                E_lo=float(rec["E"][lo]), E_hi=float(rec["E"][hi]),
                S_lo=float(rec["S"][lo]), S_hi=float(rec["S"][hi]),
                centroid=float(cent),
                ds=float(abs(rec["E"][i] - rec["E"][j])),
                purity=float(min(abs(rec["S"][lo]), abs(rec["S"][hi]))),
                Pkink=float(0.5 * (rec["Pkink"][lo] + rec["Pkink"][hi])),
                Pedge=float(max(rec["Pedge"][lo], rec["Pedge"][hi])),
            )
            if "Ptop" in rec:
                out["Ptop"] = float(0.5 * (rec["Ptop"][lo]
                                           + rec["Ptop"][hi]))
            best = out
    return best


def exchange_modifier(dz, layer_filter="top", sign_flip=False):
    """Out-of-plane exchange H = +/- dz s_z on selected sites.

    layer_filter: "top" (layer 1), "bottom" (layer 2) or "both".
    sign_flip: if True, use +dz on one layer and -dz on the other
    (only meaningful for layer_filter="both").
    """
    @pb.onsite_energy_modifier
    def exchange(energy, y, sub_id):
        name = str(sub_id)
        spin = 1.0 if name.endswith("u") else -1.0
        top = "1" in name
        if layer_filter == "top":
            val = dz if top else 0.0
        elif layer_filter == "bottom":
            val = dz if not top else 0.0
        elif layer_filter == "both":
            val = dz if (top or not sign_flip) else -dz
        else:
            raise ValueError(layer_filter)
        return energy + val * spin

    return exchange


def validate_reproduction(verbose=True):
    """Check that the layered lattice with default parameters reproduces
    ``blg_ribbon_model.build_lattice`` at a generic k-point."""
    import numpy as np
    import pybinding as pb

    lat0 = blg.build_lattice(blg.PARAMS)
    lat1 = build_lattice_layered()
    shape = pb.primitive(1, 8)
    sym = pb.translational_symmetry(a1=True, a2=False)
    m0 = pb.Model(lat0, shape, sym)
    m1 = pb.Model(lat1, shape, sym)
    k = [2.0 * np.pi / (3.0 * blg.A) + 0.03, 0.0]
    m0.set_wave_vector(k)
    m1.set_wave_vector(k)
    h0 = np.asarray(m0.hamiltonian.todense(), dtype=np.complex128)
    h1 = np.asarray(m1.hamiltonian.todense(), dtype=np.complex128)
    err = float(np.max(np.abs(h0 - h1)))
    if verbose:
        print(f"layered model vs original: max |dH| = {err:.2e} eV")
    return err


if __name__ == "__main__":
    validate_reproduction()
