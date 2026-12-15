"""
Analysis of the SOC random search: top-10 table, Pareto front and scaling.

Reads search_results.json and writes
  - scaling_soc.png     (ds vs 2*lam_sv, purity vs lam_R, Pkink vs w,
                         score vs Delta0)
  - pareto_soc.png      (score vs Pkink, coloured by Pedge, Pareto marked)
  - top10.json          (best 10 finite-score configurations)
"""

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import optim_common as oc

HERE = pathlib.Path(__file__).resolve().parent

COLS = ["lam_sv_meV", "lam_R_meV", "lam_int_meV", "delta0_eV", "width_nm",
        "ds_K", "purity_K", "Pkink_K", "Pedge_K", "valley", "score"]


def finite(rows):
    return [r for r in rows if np.isfinite(r.get("Pkink_K", np.nan))]


def main():
    rows = json.loads((HERE / "search_results.json").read_text())
    good = finite(rows)
    print(f"{len(rows)} configs, {len(good)} with a valid near-gap doublet")

    top = sorted(good, key=lambda r: -r["score"])[:10]
    print("\nTOP 10")
    print("  lsv  lR   lint  D0    w    ds_K   pur   Pkink  Pedge  valley score")
    for r in top:
        print(f"  {r['lam_sv_meV']:<4} {r['lam_R_meV']:<4} "
              f"{r['lam_int_meV']:<5} {r['delta0_eV']:<4} {r['width_nm']:<4} "
              f"{r['ds_K']:.3f} {r['purity_K']:.3f} {r['Pkink_K']:.3f} "
              f"{r['Pedge_K']:.3f} {r['valley']:.3f} {r['score']:.3f}")
    (HERE / "top10.json").write_text(json.dumps(top, indent=1, default=float))

    base = [r for r in rows if r.get("is_baseline")]
    if base:
        b = base[0]
        print(f"\nBASELINE: ds={b['ds_K']:.3f} pur={b['purity_K']:.3f} "
              f"Pk={b['Pkink_K']:.3f} Pe={b['Pedge_K']:.3f} "
              f"val={b['valley']:.3f} score={b['score']:.3f}")

    front = oc.pareto(good, key="score")
    print(f"\nPARETO FRONT ({len(front)} configs): score / Pkink_K / Pedge_K")
    for r in front:
        print(f"  score={r['score']:.3f} Pkink={r['Pkink_K']:.3f} "
              f"Pedge={r['Pedge_K']:.3f}  [lsv={r['lam_sv_meV']}, "
              f"lR={r['lam_R_meV']}, D0={r['delta0_eV']}, w={r['width_nm']}]")

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.5,
                         "savefig.dpi": 300, "axes.linewidth": 0.8,
                         "xtick.direction": "in", "ytick.direction": "in"})

    # ------------------------------------------------------------- scaling
    fig, ax = plt.subplots(2, 2, figsize=(9.0, 7.0), constrained_layout=True)
    lsv = np.array([r["lam_sv_meV"] for r in good])
    ds = np.array([r["ds_K"] for r in good])
    d0 = np.array([r["delta0_eV"] for r in good])
    lr = np.array([r["lam_R_meV"] for r in good])
    pur = np.array([r["purity_K"] for r in good])
    w = np.array([r["width_nm"] for r in good])
    pk = np.array([r["Pkink_K"] for r in good])
    sc = np.array([r["score"] for r in good])

    a = ax[0, 0]
    sp = a.scatter(2 * lsv, ds, c=d0, cmap="viridis", s=22,
                   edgecolors="0.3", linewidths=0.2)
    xx = np.linspace(0, 4.2, 50)
    a.plot(xx, xx, "k--", lw=0.8, label=r"$d_s=2\lambda_{sv}$")
    a.plot(xx, 0.5 * xx, "r:", lw=1.0, label=r"$d_s=\lambda_{sv}$")
    a.set_xlabel(r"$2\lambda_{sv}$ (meV)")
    a.set_ylabel(r"$d_s$ at K (meV)")
    a.set_title("(a) spin splitting vs $2\\lambda_{sv}$")
    a.legend(frameon=False, fontsize=7)
    fig.colorbar(sp, ax=a, label=r"$\Delta_0$ (eV)")

    a = ax[0, 1]
    sp = a.scatter(lr, pur, c=w, cmap="plasma", s=22,
                   edgecolors="0.3", linewidths=0.2)
    a.set_xlabel(r"$\lambda_R$ (meV)")
    a.set_ylabel(r"purity $=\min|\langle s_z\rangle|$ at K")
    a.set_title("(b) purity vs $\\lambda_R$")
    fig.colorbar(sp, ax=a, label="w (nm)")

    a = ax[1, 0]
    sp = a.scatter(w, pk, c=d0, cmap="viridis", s=22,
                   edgecolors="0.3", linewidths=0.2)
    a.set_xlabel("wall width w (nm)")
    a.set_ylabel(r"$P_{kink}$ at K")
    a.set_title("(c) wall weight vs w")
    fig.colorbar(sp, ax=a, label=r"$\Delta_0$ (eV)")

    a = ax[1, 1]
    sp = a.scatter(d0, sc, c=lsv, cmap="cividis", s=22,
                   edgecolors="0.3", linewidths=0.2)
    a.set_xlabel(r"$\Delta_0$ (eV)")
    a.set_ylabel("score")
    a.set_title("(d) score vs $\\Delta_0$")
    fig.colorbar(sp, ax=a, label=r"$\lambda_{sv}$ (meV)")

    fig.savefig(HERE / "scaling_soc.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------- pareto
    fig, a = plt.subplots(figsize=(6.2, 4.8), constrained_layout=True)
    sp = a.scatter(pk, sc, c=np.array([r["Pedge_K"] for r in good]),
                   cmap="magma_r", s=26, edgecolors="0.35", linewidths=0.3,
                   label="sampled")
    fp = np.array([r["Pkink_K"] for r in front])
    fs = np.array([r["score"] for r in front])
    order = np.argsort(fp)
    a.plot(fp[order], fs[order], "-", color="tab:blue", lw=1.0, zorder=2)
    a.scatter(fp, fs, s=70, facecolors="none", edgecolors="tab:blue",
              linewidths=1.2, zorder=3, label="Pareto front")
    a.set_xlabel(r"$P_{kink}$")
    a.set_ylabel("score")
    a.set_title("Pareto front in (score, $P_{kink}$, $-P_{edge}$)")
    a.legend(frameon=False, fontsize=8)
    fig.colorbar(sp, ax=a, label=r"$P_{edge}$")
    fig.savefig(HERE / "pareto_soc.png", bbox_inches="tight")
    plt.close(fig)

    best = top[0]
    (HERE / "best_config.json").write_text(json.dumps(best, indent=1,
                                                     default=float))
    print(f"\nBEST: lsv={best['lam_sv_meV']} lR={best['lam_R_meV']} "
          f"lint={best['lam_int_meV']} D0={best['delta0_eV']} "
          f"w={best['width_nm']} score={best['score']:.3f}")
    print("wrote scaling_soc.png, pareto_soc.png, top10.json, best_config.json")


if __name__ == "__main__":
    main()
