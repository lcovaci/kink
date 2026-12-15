"""
Cross-agent synthesis: re-evaluate the best configurations from agents
A-D under one strict Kramers-pair criterion, at the maximum lateral size
(200 chains = 1600 sites).

The strict criterion (near_gap_doublet max_split = 5 meV) removes the
spurious pairings that appeared for strong in-plane fields, where two
distinct wall subbands with opposite spin were adjacent in energy.

Candidates combine
  A: best SOC set           (lambda_SV=2.0, lambda_R=0.3, lambda_int=0.02)
  B: best gate set          (V_gate=50 meV, DeltaV=100 meV symmetric)
  C: best kink-antikink W    (W=2 max ds, W=4-8 balanced)
  D: maximum size           (200 chains)

Outputs:
  optim/synthesis_results.json / .csv
  optim/synthesis_summary.png
  optim/SYNTHESIS_REPORT.md
"""

import pathlib
import sys

import numpy as np
import pybinding as pb

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import blg_ribbon_model as blg
import optim_common as oc

HERE = pathlib.Path(__file__).resolve().parent
DEVICE = "cuda:1"
N_CHAINS = 200
EDGE_POT = 0.40
EDGE_WIDTH = 1.0
WALL_HALF = 3.0


def base_y0():
    m, _ = oc.build(N_CHAINS)
    return 0.5 * (m.system.y.min() + m.system.y.max())


Y0 = base_y0()


def gate_modifier(V_gate, dV, top_only=False, width=2.0):
    """Reverse-polarity layer potential U=2V tanh plus a common-mode step."""
    @pb.onsite_energy_modifier
    def gates(energy, y, sub_id):
        name = str(sub_id)
        s = np.tanh((y - Y0) / width)
        U = 2.0 * V_gate * s
        Vcm = dV * (1.0 + s) / 2.0
        if "1" in name:
            energy += U / 2.0 + Vcm
        elif "2" in name:
            energy -= U / 2.0 + (0.0 if top_only else Vcm)
        return energy

    return gates


def params(**kw):
    p = dict(blg.PARAMS)
    p.update(kw)
    return p


def run(label, kind, delta0, wall, lamsv, lamR, lam_int=0.042e-3,
        W=None, V_gate=0.0, dV=0.0, top_only=False, n_chains=N_CHAINS,
        edge=EDGE_POT):
    p = params(lam_sv=lamsv, lam_R=lamR, lam_int=lam_int)
    if kind == "kink":
        mass = blg.single_kink(delta0, wall, y0=Y0)
    else:
        mass = blg.kink_antikink(delta0, W, wall_width=wall, y0=Y0)

    mods = []
    if V_gate or dV:
        mods.append(gate_modifier(V_gate, dV, top_only=top_only))

    model, lat = oc.build(
        n_chains, params=p, mass_profile=mass, edge_potential=edge,
        edge_width=EDGE_WIDTH, modifiers=mods,
    )
    names, y, layer, up = blg.site_data(model, lat)
    extra = {}
    if kind == "kink_antikink":
        extra = {
            "Pwall_L": np.abs(y - (Y0 - W / 2.0)) < WALL_HALF,
            "Pwall_R": np.abs(y - (Y0 + W / 2.0)) < WALL_HALF,
        }

    recs = {}
    for tag, k in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        recs[tag] = oc.analyze(
            model, lat, [k], device=DEVICE, batch=2, e_max=0.15,
            kink_half=WALL_HALF, edge_half=2.0, y0=Y0, extra_masks=extra,
        )[0]

    m = oc.metrics([recs["K"]], [recs["Kp"]])
    row = dict(
        label=label, kind=kind, n_chains=n_chains, delta0=delta0,
        wall=wall, W=W, lam_sv=lamsv, lam_R=lamR, lam_int=lam_int,
        V_gate=V_gate, dV=dV, top_only=top_only, edge=edge,
    )
    row.update(m)
    if kind == "kink_antikink":
        for side in ("L", "R"):
            d = oc.near_gap_doublet(recs["K"], pkey=f"Pwall_{side}")
            if d is not None:
                row[f"{side}_ds"] = d["ds"]
                row[f"{side}_purity"] = d["purity"]
                row[f"{side}_Pwall"] = d["Pkink"]
                row[f"{side}_S_low"] = d["S_low"]
                row[f"{side}_E"] = d["E_mean"] * 1e3
    print(
        f"{label:26s} score={row['score']:.3f} ds={row['ds_K']:.3f} "
        f"pur={row['purity_K']:.3f} Pk={row['Pkink_K']:.3f} "
        f"Pe={row['Pedge_K']:.3f} valley={row['valley']:.3f}"
    )
    return row


def main():
    L0 = 0.5e-3
    rows = []
    rows.append(run("baseline", "kink", 0.1, 0.15, L0, 0.1e-3))
    rows.append(run("A_best", "kink", 0.2, 0.5, 2.0e-3, 0.3e-3, 0.02e-3))
    rows.append(run("A_best+gate", "kink", 0.2, 0.5, 2.0e-3, 0.3e-3, 0.02e-3,
                    V_gate=0.05, dV=0.1))
    rows.append(run("A_best+gate_top", "kink", 0.2, 0.5, 2.0e-3, 0.3e-3,
                    0.02e-3, V_gate=0.05, dV=0.1, top_only=True))
    for W in (2, 4, 8):
        rows.append(run(f"C_W{W}_soc1", "kink_antikink", 0.2, 1.0, 1.0e-3,
                        0.1e-3, W=W))
    for W in (4, 8):
        rows.append(run(f"C_W{W}_soc2", "kink_antikink", 0.2, 1.0, 2.0e-3,
                        0.3e-3, 0.02e-3, W=W))
    rows.append(run("C_W4_soc2+gate", "kink_antikink", 0.2, 1.0, 2.0e-3,
                    0.3e-3, 0.02e-3, W=4, V_gate=0.05, dV=0.1))

    oc.save_rows(rows, HERE / "synthesis_results.json")

    # -------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort([-r["score"] for r in rows])
    labels = [rows[i]["label"] for i in order]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 5.2), constrained_layout=True)
    ypos = np.arange(len(order))[::-1]
    for ax, key, xlabel in (
        (axes[0], "score", "score"),
        (axes[1], "ds_K", r"$\Delta_s$ (meV)"),
        (axes[2], "Pkink_K", r"wall weight $P_{\rm kink}$"),
    ):
        vals = [rows[i][key] for i in order]
        colors = ["tab:red" if rows[i]["kind"] == "kink_antikink" else "tab:blue"
                  for i in order]
        ax.barh(ypos, vals, color=colors, height=0.7)
        ax.set_yticks(ypos)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", lw=0.4, alpha=0.4)
    axes[0].set_title("200 chains, strict Kramers pairing", fontsize=10)
    fig.text(0.5, -0.02, "blue = single kink, red = kink-antikink",
             ha="center", fontsize=8)
    fig.savefig(HERE / "synthesis_summary.png", dpi=300, bbox_inches="tight")
    print("saved", HERE / "synthesis_summary.png")


if __name__ == "__main__":
    main()
