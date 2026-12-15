"""
Summary of the kink-antikink geometry search (reads search.json).

Produces:
  search_summary.png
  search_top10.md / .csv
  search_trends.json
"""

import json
import pathlib
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import optim_common as oc  # noqa: E402

rows = json.loads((HERE / "search.json").read_text())
rows_a = sorted(rows, key=lambda r: -r["score"])


def finite(v):
    return v if v is not None and np.isfinite(v) else np.nan


def mean(sub, key):
    v = [finite(r.get(key)) for r in sub]
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else np.nan


# ---------------------------------------------------------------- top 10
keys = ["W", "wall_width", "delta0", "lam_sv", "score", "ds_K", "ds_Kp",
        "purity_K", "valley", "Pkink_K", "Pedge_K", "S_low_K", "S_low_Kp",
        "L_K_ds", "R_K_ds", "L_K_Pkink", "R_K_Pkink", "spin_product_K"]
lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
for r in rows_a[:10]:
    cells = []
    for k in keys:
        v = r[k]
        if k == "lam_sv":
            cells.append(f"{v*1e3:.1f}")
        elif isinstance(v, float):
            cells.append(f"{v:.3f}")
        else:
            cells.append(str(v))
    lines.append("| " + " | ".join(cells) + " |")
(HERE / "search_top10.md").write_text("\n".join(lines) + "\n")
oc.save_rows(rows_a[:10], HERE / "search_top10.json")

# ---------------------------------------------------------------- trends
trends = {}
for W in [2.0, 4.0, 6.0, 8.0, 12.0, 20.0]:
    sub = [r for r in rows if r["W"] == W and abs(r["lam_sv"] - 1e-3) < 1e-12]
    nsame = sum(1 for r in sub
                if abs(r["L_K_E_mean"] - r["R_K_E_mean"]) < 1e-9)
    trends[W] = dict(
        score=mean(sub, "score"), ds_K=mean(sub, "ds_K"),
        Pkink_K=mean(sub, "Pkink_K"), Pedge_K=mean(sub, "Pedge_K"),
        L_Pkink=mean(sub, "L_K_Pkink"), R_Pkink=mean(sub, "R_K_Pkink"),
        L_ds=mean(sub, "L_K_ds"), R_ds=mean(sub, "R_K_ds"),
        L_E_mean=mean(sub, "L_K_E_mean"), R_E_mean=mean(sub, "R_K_E_mean"),
        L_S_low=mean(sub, "L_K_S_low"), R_S_low=mean(sub, "R_K_S_low"),
        S_low_K=mean(sub, "S_low_K"), S_low_Kp=mean(sub, "S_low_Kp"),
        valley=mean(sub, "valley"), purity=mean(sub, "purity_K"),
        frac_LR_identical=nsame / len(sub),
    )
(HERE / "search_trends.json").write_text(json.dumps(trends, indent=1))

par = oc.pareto(rows)
oc.save_rows(par, HERE / "search_pareto.json")

# ---------------------------------------------------------------- figure
plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "savefig.dpi": 300})
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), constrained_layout=True)
Wv = np.array([2, 4, 6, 8, 12, 20])
colors = {0.05: "#1b7837", 0.1: "#e08214", 0.2: "#762a83"}

for d0, c in colors.items():
    sub = [r for r in rows if r["delta0"] == d0 and abs(r["lam_sv"] - 1e-3) < 1e-12]
    for ax, key in zip(axes.flat,
                       ("score", "ds_K", "Pkink_K", "Pedge_K")):
        vals = [mean([r for r in sub if r["W"] == W], key) for W in Wv]
        ax.plot(Wv, vals, "o-", color=c, ms=4, label=rf"$\Delta_0$={d0:g} eV")

for ax, key, lab in zip(axes.flat, ("score", "ds_K", "Pkink_K", "Pedge_K"),
                       ("score", r"$\Delta s$ at $K$ (meV)",
                        r"$P_{\rm wall}$ at $K$", r"$P_{\rm edge}$ at $K$")):
    ax.set_xlabel("W (nm)")
    ax.set_ylabel(lab)
    ax.set_xticks(Wv)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)

for r in rows_a[:3]:
    axes[1, 0].annotate(
        f"W={r['W']:.0f}, w={r['wall_width']:g}, d0={r['delta0']:g}, "
        f"lsv={r['lam_sv']*1e3:.1f}",
        xy=(r["W"], r["Pkink_K"]), xytext=(0.35, 0.75),
        textcoords="axes fraction", fontsize=7,
        arrowprops=dict(arrowstyle="-", color="0.5", lw=0.6))

axes[0, 0].set_title("Ranking metric (mean over w, $\\lambda_{SV}$=1 meV)")
axes[0, 1].set_title("Near-gap doublet spin splitting")
axes[1, 0].set_title("Wall localization")
axes[1, 1].set_title("Edge mixing")
fig.suptitle("Kink-antikink geometry search: 150 chains, $V_{\\rm edge}$=0.4 eV, "
             "$\\lambda_R$=0.1 meV", fontsize=10)
fig.savefig(HERE / "search_summary.png", bbox_inches="tight")
print("wrote search_summary.png, search_top10.md, search_trends.json, search_pareto.json")

# ---------------------------------------------------------------- print
print("\nTop 10 by score")
for r in rows_a[:10]:
    print(f"W={r['W']:4.1f} w={r['wall_width']:<4} d0={r['delta0']:<4} "
          f"lsv={r['lam_sv']*1e3:.1f} score={r['score']:.3f} "
          f"ds_K={r['ds_K']:.2f} Pk={r['Pkink_K']:.2f} Pe={r['Pedge_K']:.2f} "
          f"S_K={r['S_low_K']:+.2f} S_Kp={r['S_low_Kp']:+.2f}")

print("\nPer-W trends (lsv=1 meV, mean over w and d0)")
print(f"{'W':>4} {'score':>6} {'ds_K':>6} {'Pk':>5} {'Pe':>5} "
      f"{'L_Pk':>5} {'R_Pk':>5} {'L_ds':>6} {'R_ds':>6} "
      f"{'L_E':>7} {'R_E':>7} {'S_K':>5} {'S_Kp':>5} {'ident':>5}")
for W, t in trends.items():
    print(f"{W:4.0f} {t['score']:6.3f} {t['ds_K']:6.2f} {t['Pkink_K']:5.2f} "
          f"{t['Pedge_K']:5.2f} {t['L_Pkink']:5.2f} {t['R_Pkink']:5.2f} "
          f"{t['L_ds']:6.2f} {t['R_ds']:6.2f} {t['L_E_mean']*1e3:7.1f} "
          f"{t['R_E_mean']*1e3:7.1f} {t['S_low_K']:+5.2f} "
          f"{t['S_low_Kp']:+5.2f} {t['frac_LR_identical']:5.2f}")
