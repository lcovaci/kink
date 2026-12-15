"""
Interlayer-potential kink-antikink: geometry and SOC landscape, fine
Delta_Z tuning, and optimized valley-selective filter (200 chains, GPU).

Stage 1: dz=0 scan over W, w, lambda_SV_bottom.
Stage 2: fine tuning of top-layer Delta_Z around ds0/(2 w_top).
Stage 3: final geometry comparison and dispersion of the optimum.

Outputs:
  interlayer_kink_stage1.json/.csv
  interlayer_kink_tuning.json/.csv
  interlayer_kink_final.json/.csv
  interlayer_kink_landscape.png
  interlayer_kink_tuning.png
  interlayer_kink_dispersion.png / _data.npz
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

W_LIST = (2.0, 4.0, 6.0, 8.0)
WALL_LIST = (0.5, 1.0)
LSV_LIST = (2.0, 5.0, 10.0)


def main():
    t0 = time.time()
    # ---------------------------------------------------------- stage 1
    rows1 = []
    for W in W_LIST:
        for w in WALL_LIST:
            for lsv in LSV_LIST:
                r = ikm.evaluate(lsv, W=W, w=w, dz_mev=0.0, device=DEVICE,
                                 n=N_CHAINS)
                if r is None:
                    continue
                row = dict(W=W, w=w, lsv_mev=lsv, **r)
                rows1.append(row)
                print(f"W={W:.0f} w={w} lsv={lsv:4.1f}: ds0={r['ds_K']*1e3:5.2f} "
                      f"wtop={r['wtop']:.2f} Pk={r['Pkink']:.2f} "
                      f"Pe={r['Pedge']:.3f} cent={r['centroid_K']*1e3:+6.1f}")
        print(f"--- W={W} done {time.time()-t0:.0f} s ---")
    oc.save_rows(rows1, HERE / "interlayer_kink_stage1.json")
    print(f"stage 1: {len(rows1)} configs, {time.time()-t0:.0f} s")

    # pick best geometry per lsv: maximize ds0 * Pkink
    best_geom = {}
    for lsv in LSV_LIST:
        cand = [r for r in rows1 if r["lsv_mev"] == lsv
                and r["purity_K"] > 0.9]
        b = max(cand, key=lambda r: r["ds_K"] * r["Pkink"])
        best_geom[lsv] = (b["W"], b["w"])
        print(f"best geom for lsv={lsv}: W={b['W']:.0f}, w={b['w']}, "
              f"ds0={b['ds_K']*1e3:.2f} meV")

    # ---------------------------------------------------------- stage 2
    rows2 = []
    for lsv in LSV_LIST:
        W, w = best_geom[lsv]
        r0 = [r for r in rows1 if r["lsv_mev"] == lsv and r["W"] == W
              and r["w"] == w][0]
        ds0 = r0["ds_K"]
        wt = r0["wtop"]
        dz_rule = ds0 / (2.0 * wt) * 1e3
        dzs = np.arange(max(0.0, dz_rule - 2.0),
                        dz_rule + 2.01, 0.25)
        for dz in dzs:
            r = ikm.evaluate(lsv, W=W, w=w, dz_mev=float(dz),
                             device=DEVICE, n=N_CHAINS)
            if r is None:
                continue
            row = dict(W=W, w=w, lsv_mev=lsv, dz_mev=float(dz),
                       **r)
            rows2.append(row)
            print(f"lsv={lsv:4.1f} W={W:.0f} dz={dz:5.2f}: ds="
                  f"{r['ds_K']*1e3:6.2f}/{r['ds_Kp']*1e3:5.2f} "
                  f"ratio={r['ds_ratio']:.3f} asym={r['valley_asym']*1e3:6.2f} "
                  f"Pk={r['Pkink']:.2f} pur={r['purity_K']:.2f}")
        print(f"--- lsv={lsv} tuning done {time.time()-t0:.0f} s ---")
    oc.save_rows(rows2, HERE / "interlayer_kink_tuning.json")

    # best tuning per lsv
    opt = {}
    for lsv in LSV_LIST:
        cand = [r for r in rows2 if r["lsv_mev"] == lsv
                and r["purity_K"] > 0.95 and r["Pkink"] > 0.4]
        b = min(cand, key=lambda r: r["ds_small"])
        opt[lsv] = b
        print(f"TUNED lsv={lsv:4.1f}: W={b['W']:.0f} w={b['w']} "
              f"dz*={b['dz_mev']:.2f} ds={b['ds_K']*1e3:.2f}/"
              f"{b['ds_Kp']*1e3:.2f} ratio={b['ds_ratio']:.3f} "
              f"asym={b['valley_asym']*1e3:.2f} "
              f"cent={b['centroid_split']*1e3:.2f}")

    # ---------------------------------------------------------- stage 3
    # compare all geometries at fixed lsv=10 with their own tuned dz
    rows3 = []
    lsv = 10.0
    for W in W_LIST:
        for w in WALL_LIST:
            r0 = [r for r in rows1 if r["lsv_mev"] == lsv and r["W"] == W
                  and r["w"] == w][0]
            dz_rule = r0["ds_K"] / (2.0 * r0["wtop"]) * 1e3
            dzs = np.arange(max(0.0, dz_rule - 1.0), dz_rule + 1.01, 0.25)
            best = None
            for dz in dzs:
                r = ikm.evaluate(lsv, W=W, w=w, dz_mev=float(dz),
                                 device=DEVICE, n=N_CHAINS)
                if r is None:
                    continue
                cand = dict(W=W, w=w, lsv_mev=lsv, dz_mev=float(dz), **r)
                if best is None or cand["ds_small"] < best["ds_small"]:
                    best = cand
            if best is None:
                continue
            best["F"] = (best["valley_asym"] * best["purity_K"]
                         * (0.5 + 0.5 * min(best["Pkink"] / 0.9, 1.0))
                         * (0.5 + 0.5 * np.clip(1 - best["Pedge"] / 0.3, 0, 1)))
            rows3.append(best)
            print(f"FINAL W={W:.0f} w={w}: dz*={best['dz_mev']:.2f} "
                  f"ds={best['ds_K']*1e3:.2f}/{best['ds_Kp']*1e3:.2f} "
                  f"ratio={best['ds_ratio']:.4f} asym={best['valley_asym']*1e3:.2f} "
                  f"Pk={best['Pkink']:.2f} Pe={best['Pedge']:.3f} "
                  f"cent={best['centroid_split']*1e3:.2f} F={best['F']*1e3:.2f}")
    oc.save_rows(rows3, HERE / "interlayer_kink_final.json")

    best = max(rows3, key=lambda r: r["F"])
    print("BEST final:", {k: best[k] for k in
                          ("W", "w", "lsv_mev", "dz_mev", "ds_K", "ds_Kp",
                           "ds_ratio", "valley_asym", "Pkink", "Pedge",
                           "purity_K", "centroid_split", "F")})

    plots(rows1, rows2, rows3)
    dispersion(best, best["dz_mev"])
    print(f"all done {time.time()-t0:.0f} s")


def plots(rows1, rows2, rows3):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.4),
                             constrained_layout=True)
    ax = axes[0]
    for lsv, col in zip(LSV_LIST, ("tab:blue", "tab:orange", "tab:green")):
        for w, mk in ((0.5, "o-"), (1.0, "s--")):
            sel = sorted([r for r in rows1 if r["lsv_mev"] == lsv
                          and r["w"] == w], key=lambda r: r["W"])
            ax.plot([r["W"] for r in sel], [r["ds_K"] * 1e3 for r in sel],
                    mk, color=col, ms=4, label=f"lsv={lsv}, w={w}")
    ax.set_xlabel("W (nm)")
    ax.set_ylabel(r"zero-field $\Delta_s$ (meV)")
    ax.set_title("(a) interlayer-potential kink: ds0")
    ax.legend(fontsize=6.5)

    ax = axes[1]
    for lsv, col in zip(LSV_LIST, ("tab:blue", "tab:orange", "tab:green")):
        sel = sorted([r for r in rows1 if r["lsv_mev"] == lsv
                      and r["w"] == 0.5], key=lambda r: r["W"])
        ax.plot([r["W"] for r in sel], [r["wtop"] for r in sel],
                "o-", color=col, ms=4, label=f"lsv={lsv}")
    ax.set_xlabel("W (nm)")
    ax.set_ylabel(r"$w_{\rm top}$")
    ax.set_title("(b) top-layer weight of wall doublet")
    ax.legend(fontsize=7)

    ax = axes[2]
    for lsv, col in zip(LSV_LIST, ("tab:blue", "tab:orange", "tab:green")):
        sel = sorted([r for r in rows2 if r["lsv_mev"] == lsv],
                     key=lambda r: r["dz_mev"])
        ax.plot([r["dz_mev"] for r in sel], [r["ds_K"] * 1e3 for r in sel],
                "-", color=col)
        ax.plot([r["dz_mev"] for r in sel], [r["ds_Kp"] * 1e3 for r in sel],
                "--", color=col, alpha=0.7)
    ax.set_xlabel(r"top-layer $\Delta_Z$ (meV)")
    ax.set_ylabel(r"$\Delta_s$ (meV)")
    ax.set_title(r"(c) tuning (solid K, dashed K')")
    fig.savefig(HERE / "interlayer_kink_landscape.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2),
                             constrained_layout=True)
    x = np.arange(len(rows3))
    axes[0].bar(x, [r["ds_K"] * 1e3 for r in rows3], color="tab:blue",
                label="ds(K)")
    axes[0].bar(x, [r["ds_Kp"] * 1e3 for r in rows3], bottom=None,
                color="tab:red", label="ds(K')")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"W={r['W']:.0f}\nw={r['w']}"
                             for r in rows3], fontsize=7)
    axes[0].set_ylabel(r"$\Delta_s$ (meV)")
    axes[0].set_title(r"(a) tuned splitting, $\lambda_{SV}$=10 meV")
    axes[0].legend(fontsize=7)
    axes[1].bar(x, [r["Pkink"] for r in rows3], color="tab:green",
                label=r"$P_{\rm wall}$")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"W={r['W']:.0f}\nw={r['w']}"
                             for r in rows3], fontsize=7)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("wall weight")
    axes[1].set_title("(b) wall localization")
    axes[1].legend(fontsize=7)
    fig.savefig(HERE / "interlayer_kink_tuning.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)


def dispersion(best, dz_mev):
    W, w, lsv = best["W"], best["w"], best["lsv_mev"]
    model, lat, y0 = ikm.build_model(lsv, W=W, w=w, dz_mev=dz_mev,
                                     n=N_CHAINS)
    qs = np.linspace(-0.4, 0.4, 81)
    data = {}
    for tag, kc in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        recs = oc.analyze(
            model, lat, kc + qs, device=DEVICE, batch=8, e_max=0.20,
            kink_half=3.0, edge_half=2.0, y0=y0,
            kink_centers=[y0 - W / 2.0, y0 + W / 2.0],
        )
        for key in ("E", "S", "Pkink", "Pedge"):
            data[f"{tag}_{key}"] = np.concatenate([r[key] for r in recs])
        data[f"{tag}_q"] = np.concatenate(
            [np.full(len(r["E"]), r["k"] - kc) for r in recs])
    np.savez(HERE / "interlayer_kink_dispersion_data.npz", q=qs, **data)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), sharey=True,
                             constrained_layout=True)
    for ax, tag, title in ((axes[0], "K", "K valley"),
                           (axes[1], "Kp", r"K$'$ valley")):
        q = data[f"{tag}_q"]
        E = data[f"{tag}_E"]
        S = data[f"{tag}_S"]
        Pk = data[f"{tag}_Pkink"]
        wall = Pk > 0.5
        ax.scatter(q[~wall], E[~wall], s=1.2, color="0.75", alpha=0.5,
                   linewidths=0, rasterized=True, zorder=1,
                   label="edge / bulk")
        loc = np.clip((Pk[wall] - 0.4) / 0.3, 0, 1)
        sc = ax.scatter(q[wall], E[wall], c=S[wall], s=4 + 26 * loc,
                        cmap="RdBu_r", vmin=-1, vmax=1, linewidths=0.15,
                        edgecolors="0.35", rasterized=True, zorder=3)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.axhline(0.1, color="0.5", lw=0.6, ls="--")
        ax.axhline(-0.1, color="0.5", lw=0.6, ls="--")
        ax.axvline(0, color="0.75", lw=0.6, ls=":")
        ax.set_xlim(-0.4, 0.4)
        ax.set_ylim(-0.20, 0.20)
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_title(title)
    axes[0].set_ylabel("E (eV)")
    axes[0].legend(loc="upper left", fontsize=7.5, frameon=False)
    fig.colorbar(sc, ax=axes, fraction=0.03, pad=0.02,
                 label=r"$\langle s_z \rangle$")
    fig.suptitle(
        rf"Interlayer-potential kink-antikink W={W:.0f} nm w={w} nm "
        rf"(gap 0.2 eV): top $\Delta_Z$={dz_mev:.2f} meV, "
        rf"bottom $\lambda_{{SV}}$={lsv:.0f} meV, 200 chains",
        fontsize=9.5,
    )
    fig.savefig(HERE / "interlayer_kink_dispersion.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print("saved interlayer_kink_dispersion.png")


if __name__ == "__main__":
    main()
