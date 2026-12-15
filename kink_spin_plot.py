"""
Spin expectation of the kink interface states at K and K'.

Panels
------
(a),(b) Interface bands near K and K' colored by <s_z>.
(c)     Fine spin splitting of the two interface levels.  The lower
        member of each pair has opposite <s_z> at K and K'.
(d)     Spin-density profile s_z(y) = |psi_up|^2 - |psi_down|^2 of the
        upper interface level at K and K'.  The two profiles are
        approximate time-reversal partners and have opposite spin.

Output: blg_ribbon_kink_spin.png (and a small .npz data file).
"""

import pathlib
import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import blg_ribbon_model as blg  # noqa: E402

DELTA0 = 0.50
KINK_WIDTH = 0.15
K_CENTER = 2.0 * np.pi / (3.0 * blg.A)


def style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )


def spin_resolved_levels(e, p, s, p_min=0.5, e_max=0.36, tol=0.002):
    """
    Reduce each k column to one point per interface level.

    Nearly degenerate spin partners are grouped, and the level is colored
    by the spin expectation of its lower-energy member.
    """
    k_idx, e_level, s_low = [], [], []
    for i in range(e.shape[0]):
        cand = np.where((np.abs(e[i]) < e_max) & (p[i] > p_min))[0]
        if len(cand) == 0:
            continue
        cand = cand[np.argsort(e[i, cand])]
        groups = []
        current = [cand[0]]
        for j in cand[1:]:
            if abs(e[i, j] - e[i, current[-1]]) <= tol:
                current.append(j)
            else:
                groups.append(np.array(current))
                current = [j]
        groups.append(np.array(current))
        for g in groups:
            k_idx.append(i)
            e_level.append(e[i, g].mean())
            s_low.append(s[i, g[np.argmin(e[i, g])]])
    return np.array(k_idx), np.array(e_level), np.array(s_low)


def main():
    style()
    model, lat = blg.build_model(
        mass_profile=blg.single_kink(DELTA0, KINK_WIDTH)
    )
    print(f"Kink ribbon: {model.system.num_sites} sites")

    # Interface bands for the color-coded dispersion panels.
    ks = K_CENTER + np.linspace(-0.15, 0.15, 61)
    e_k, p_k, s_k = blg.band_data(model, lat, ks, [0.0], half_width=1.0)
    ks_kp = -ks
    e_kp, p_kp, s_kp = blg.band_data(model, lat, ks_kp, [0.0], half_width=1.0)

    # Interface levels at the two valleys.
    res_k = blg.analyze_valley(
        model, lat, K_CENTER, [0.0], e_max=0.55, p_min=0.35
    )
    res_kp = blg.analyze_valley(
        model, lat, -K_CENTER, [0.0], e_max=0.55, p_min=0.35
    )
    levels_k = res_k["levels"]
    levels_kp = res_kp["levels"]

    print("K levels:")
    for lev in levels_k:
        print(
            f"  E={lev['E']*1e3:8.3f} meV  |S|={lev['S_abs']:.3f}  "
            f"S_low={lev['S_low']:+.3f}  v={lev['v']:+.3e} m/s"
        )
    print("K' levels:")
    for lev in levels_kp:
        print(
            f"  E={lev['E']*1e3:8.3f} meV  |S|={lev['S_abs']:.3f}  "
            f"S_low={lev['S_low']:+.3f}  v={lev['v']:+.3e} m/s"
        )

    fig, axes = plt.subplots(
        2, 2, figsize=(12.6, 9.2),
        gridspec_kw={"wspace": 0.28, "hspace": 0.30},
    )
    ax_k, ax_kp, ax_split, ax_psi = axes.ravel()

    # (a),(b) Interface bands colored by spin expectation.
    sc = None
    kik, eik, sik = spin_resolved_levels(e_k, p_k, s_k)
    kip, eip, sip = spin_resolved_levels(e_kp, p_kp, s_kp)
    for ax, dk_all, e_lev, s_lev, kk, title, lab in (
        (
            ax_k,
            ks - K_CENTER,
            eik,
            sik,
            K_CENTER,
            "(a) kink interface bands at K",
            "K",
        ),
        (
            ax_kp,
            ks_kp + K_CENTER,
            eip,
            sip,
            -K_CENTER,
            "(b) kink interface bands at K′",
            "K′",
        ),
    ):
        _ = kk
        sc = ax.scatter(
            dk_all[kik] if lab == "K" else dk_all[kip],
            e_lev,
            c=s_lev,
            cmap="coolwarm",
            vmin=-1.0,
            vmax=1.0,
            s=10,
            alpha=0.95,
            rasterized=True,
        )
        ax.axvline(0.0, color="k", ls=":", lw=0.8)
        ax.axhline(0.0, color="0.6", lw=0.5)
        ax.set_xlim(-0.15, 0.15)
        ax.set_ylim(-0.34, 0.34)
        ax.set_xlabel(r"$k-k_0$ (1/nm)")
        ax.set_ylabel("E (eV)")
        ax.set_title(title)
        ax.text(
            0.04, 0.94, lab, transform=ax.transAxes, va="top", fontsize=11
        )

    cbar = fig.colorbar(sc, ax=[ax_k, ax_kp], fraction=0.046, pad=0.03)
    cbar.set_label(r"$\langle s_z\rangle$ of the lower spin member")

    # (c) Fine spin splitting: lower member of each level flips spin.
    level_colors = ["tab:blue", "tab:red"]
    level_markers = ["o", "^"]
    for res, filled, alpha in (
        (res_k, True, 1.0),
        (res_kp, False, 0.8),
    ):
        for j, lev in enumerate(res["levels"]):
            sel = lev["indices"]
            st = res["states"]
            y_rel = (st["E"][sel] - lev["E"]) * 1e3
            x_spin = st["S"][sel]
            order = np.argsort(y_rel)
            ax_split.plot(
                x_spin[order],
                y_rel[order],
                color=level_colors[j],
                lw=0.8,
                alpha=0.45,
                zorder=2,
            )
            ax_split.scatter(
                x_spin,
                y_rel,
                marker=level_markers[j],
                s=85,
                facecolor=level_colors[j] if filled else "white",
                edgecolor=level_colors[j],
                linewidth=1.6,
                alpha=alpha,
                zorder=3,
            )
    ax_split.axhline(0.0, color="0.4", lw=0.6)
    ax_split.set_xlim(-0.25, 0.25)
    ax_split.set_ylim(-0.35, 0.35)
    ax_split.set_xlabel(r"$\langle s_z\rangle$")
    ax_split.set_ylabel(r"$E-E_{\rm level}$ (meV)")
    ax_split.set_title("(c) spin-valley locking of the fine splitting")
    handles = [
        plt.Line2D([], [], marker="o", ls="", color="tab:blue",
                   markerfacecolor="tab:blue", markersize=7,
                   label="lower level"),
        plt.Line2D([], [], marker="^", ls="", color="tab:red",
                   markerfacecolor="tab:red", markersize=7,
                   label="upper level"),
        plt.Line2D([], [], marker="o", ls="", color="0.3",
                   markerfacecolor="0.3", markersize=7, label="K (filled)"),
        plt.Line2D([], [], marker="o", ls="", color="0.3",
                   markerfacecolor="white", markersize=7, label="K′ (open)"),
    ]
    ax_split.legend(handles=handles, loc="lower right", frameon=False, ncol=1)
    ax_split.text(
        0.03, 0.95,
        "the lower member of each pair has\n"
        r"$s_z>0$ at K and $s_z<0$ at K′",
        transform=ax_split.transAxes, va="top", fontsize=9,
    )

    # (d) Spin density across the interface.
    upper_k = levels_k[-1]
    upper_kp = levels_kp[-1]
    prof_k = blg.spin_density_profile(
        model, lat, K_CENTER, upper_k["E"], [0.0], spin_sign=+1
    )
    prof_kp = blg.spin_density_profile(
        model, lat, -K_CENTER, upper_kp["E"], [0.0], spin_sign=-1
    )
    member_e = res_k["states"]["E"][upper_k["indices"]]
    split_uev = (member_e.max() - member_e.min()) * 1e6

    ax_psi.fill_between(
        prof_k["centers"], prof_k["total"], color="0.72", alpha=0.40, lw=0
    )
    ax_psi.plot(
        prof_k["centers"], prof_k["sz"], color="crimson", lw=1.6,
        label=f"K: $s_z$ (S={prof_k['S']:+.2f})",
    )
    ax_psi.plot(
        prof_kp["centers"], prof_kp["sz"], color="tab:blue", lw=1.4,
        ls="--", label=f"K′: $s_z$ (S={prof_kp['S']:+.2f})",
    )
    ax_psi.axhline(0.0, color="0.4", lw=0.6)
    ax_psi.axvline(0.0, color="k", ls=":", lw=0.9)
    ax_psi.set_xlim(-3.5, 3.1)
    ax_psi.set_xlabel("y (nm)")
    ax_psi.set_ylabel(r"$|\psi(y)|^2$,  $s_z(y)$ (1/nm)")
    ax_psi.set_title("(d) spin-resolved interface-state density")
    ax_psi.legend(loc="upper right", frameon=False)
    ax_psi.text(
        0.03, 0.95,
        f"upper interface level, E={upper_k['E']*1e3:.1f} meV\n"
        f"spin splitting={split_uev:.0f} μeV",
        transform=ax_psi.transAxes, va="top", fontsize=9,
    )

    fig.suptitle(
        "Spin expectation of kink interface states at K and K′",
        y=0.98, fontsize=14,
    )
    fig.text(
        0.5, 0.015,
        "Full 8-band proximitized BLG ribbon, 30 zigzag chains; "
        f"$\\Delta(y)=\\Delta_0\\tanh(y/w)$, $\\Delta_0$={DELTA0:.2f} eV, "
        f"$w$={KINK_WIDTH:.2f} nm",
        ha="center", fontsize=8.5,
    )

    out = ROOT / "blg_ribbon_kink_spin.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")

    np.savez(
        ROOT / "blg_ribbon_kink_spin_data.npz",
        k=ks,
        E_k=e_k,
        P_k=p_k,
        S_k=s_k,
        E_kp=e_kp,
        P_kp=p_kp,
        S_kp=s_kp,
        E_levels_k=np.array([lev["E"] for lev in levels_k]),
        S_levels_k=np.array([lev["S_low"] for lev in levels_k]),
        E_levels_kp=np.array([lev["E"] for lev in levels_kp]),
        S_levels_kp=np.array([lev["S_low"] for lev in levels_kp]),
        y=prof_k["centers"],
        sz_k=prof_k["sz"],
        sz_kp=prof_kp["sz"],
        total_k=prof_k["total"],
    )
    print("saved blg_ribbon_kink_spin_data.npz")


if __name__ == "__main__":
    main()
