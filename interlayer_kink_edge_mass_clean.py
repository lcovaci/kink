"""
Edge mass at the armchair (non-periodic) edges of the optimized
interlayer-potential kink-antikink, with the true 0.2 eV bulk gap.

Gap calibration with trigonal warping
-------------------------------------
The direct gap at K is U0 - lambda_SV, but gamma3 warping lowers the
*global* (indirect) gap.  At U0 = 0.21 eV, lambda_SV = 10 meV:
  direct K gap 200 meV, global gap 160 meV (band edges -70.6/+89.5 meV).
At U0 = 0.29 eV, lambda_SV = 10 meV:
  global gap 200.3 meV (valence max -89.1 meV, conduction min +111.2 meV).
So the true 0.2 eV gap uses U0 = 0.29 eV; the top exchange is retuned to
Delta_Z = 14.40 meV (ds(K) = 23.59 meV, ds(K') = 0.001 meV).

Edge mass term
--------------
A staggered mass A +|m|/2, B -|m|/2 (i.e. edge_mass = -|m| in the
Eq.-S1 convention A -m/2, B +m/2) inside the outer `edge_width`
nanometres.  The sign matters: a positive edge mass enhances the
armchair edge states in this configuration, while a negative one
pushes them out of the gap.

Outputs:
  interlayer_kink_edge_mass_clean_scan.json/.csv
  interlayer_kink_edge_mass_clean_scan.png
"""

import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import blg_ribbon_model as blg
import optim_common as oc
import layered_model as lm
import interlayer_kink_model as ikm

HERE = pathlib.Path(__file__).resolve().parent
DEVICE = "cuda:1"
N_CHAINS = 200

U0 = 0.29
LSV = 10.0
W = 8.0
W_WALL = 1.0
DZ = 14.40
EDGE_POT = 0.4
VMIN = -0.08907      # valence band maximum (global), eV
CMAX = 0.11124       # conduction band minimum (global), eV

GRID = ((0.0, 1.0), (2.0, 1.0), (-1.2, 1.0), (-2.0, 1.0), (-3.0, 1.0),
        (-2.0, 2.0), (-3.0, 2.0))
QS = np.linspace(-0.4, 0.4, 17)


def measure(edge_mass, edge_width):
    model, lat, y0 = ikm.build_model(
        LSV, W=W, w=W_WALL, dz_mev=DZ, edge_pot=EDGE_POT, n=N_CHAINS,
        U0=U0, edge_mass=edge_mass, edge_width=edge_width,
    )
    names, y, layer, up = blg.site_data(model, lat)
    top = np.array(layer, dtype=bool)
    out = {}
    # q=0 doublet metrics
    for tag, k in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        rec = oc.analyze(
            model, lat, [k], device=DEVICE, batch=2, e_max=0.2,
            kink_half=3.0, edge_half=2.0, y0=y0,
            kink_centers=[y0 - W / 2, y0 + W / 2],
            extra_masks={"Ptop": top},
        )[0]
        pair = lm.select_wall_doublet(rec, p_min=0.5, max_split=0.035,
                                      e_max=0.2)
        out[f"ds_{tag}"] = pair["ds"]
        out[f"centroid_{tag}"] = pair["centroid"]
        out[f"Pkink_{tag}"] = pair["Pkink"]
        out[f"wtop_{tag}"] = pair["Ptop"]
        out[f"Pedge_{tag}"] = pair["Pedge"]
    out["centroid_split"] = abs(out["centroid_K"] - out["centroid_Kp"])
    out["Pkink"] = 0.5 * (out["Pkink_K"] + out["Pkink_Kp"])
    # full q-range counts inside the true gap
    nwall = 0
    nedge = 0   # clear non-wall (Pkink < 0.3)
    nweak = 0   # weak wall / borderline (0.3 <= Pkink < 0.5)
    for tag, kc in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        recs = oc.analyze(
            model, lat, kc + QS, device=DEVICE, batch=8, e_max=0.2,
            kink_half=3.0, edge_half=2.0, y0=y0,
            kink_centers=[y0 - W / 2, y0 + W / 2],
        )
        for r in recs:
            ing = (r["E"] > VMIN) & (r["E"] < CMAX)
            nwall += int((ing & (r["Pkink"] > 0.5)).sum())
            nedge += int((ing & (r["Pkink"] < 0.3)).sum())
            nweak += int((ing & (r["Pkink"] >= 0.3)
                          & (r["Pkink"] <= 0.5)).sum())
    out["n_wall_gap"] = nwall
    out["n_edge_gap"] = nedge
    out["n_weak_gap"] = nweak
    return out


def main():
    t0 = time.time()
    rows = []
    for em, ew in GRID:
        r = measure(em, ew)
        row = dict(edge_mass=em, edge_width=ew, **r)
        rows.append(row)
        print(f"m={em:+5.1f} eV width={ew:.0f} nm: ds={r['ds_K']*1e3:6.2f}/"
              f"{r['ds_Kp']*1e3:5.2f} Pk={r['Pkink']:.2f} "
              f"cent={r['centroid_split']*1e3:.2f} | true gap over q: "
              f"edge {r['n_edge_gap']:3d} weak-wall {r['n_weak_gap']:2d} "
              f"wall {r['n_wall_gap']:3d}  [{time.time()-t0:.0f} s]")
    oc.save_rows(rows, HERE / "interlayer_kink_edge_mass_clean_scan.json")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2),
                             constrained_layout=True)
    for ew, mk in ((1.0, "o-"), (2.0, "s--")):
        sel = sorted([r for r in rows if r["edge_width"] == ew],
                     key=lambda r: r["edge_mass"])
        x = [r["edge_mass"] for r in sel]
        axes[0].plot(x, [r["n_edge_gap"] + r["n_weak_gap"] for r in sel],
                     mk, label=f"width {ew:.0f} nm")
        axes[1].plot(x, [r["ds_K"] * 1e3 for r in sel], mk,
                     label=f"ds(K), width {ew:.0f}")
        axes[1].plot(x, [r["ds_Kp"] * 1e3 for r in sel], mk, mfc="none",
                     label=f"ds(K'), width {ew:.0f}")
    axes[0].set_xlabel("edge mass $m$ (eV), negative = A +|m|/2, B -|m|/2")
    axes[0].set_ylabel("non-wall states in true gap (17 q, K+K')")
    axes[0].set_title("(a) edge states in the 0.2 eV gap")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("edge mass $m$ (eV)")
    axes[1].set_ylabel(r"$\Delta_s$ (meV)")
    axes[1].set_title("(b) wall doublet splitting")
    axes[1].legend(fontsize=7)
    fig.savefig(HERE / "interlayer_kink_edge_mass_clean_scan.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("saved interlayer_kink_edge_mass_clean_scan.png")


if __name__ == "__main__":
    main()
