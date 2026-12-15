"""
Study 1: sweep the kink mass amplitude Delta0.

For every Delta0 we build the single-kink ribbon

    Delta(y) = Delta0 * tanh(y / w),   w = 0.15 nm

and extract, at K and K', the two interface levels.  Reported quantities:

  E_neg, E_pos      level energies (spin-pair mean)
  gap               E_pos - E_neg (interface-state energy difference)
  S_abs             mean |<s_z>| over the two spin partners of a level
  S_low             <s_z> of the lower-energy spin partner
  v                 dE/dk of the level at the valley, in m/s

The spin partners are the two nearly degenerate states of each level
(splitting 0.08-0.3 meV); S_low is the physically selected ground state
of the pair and is opposite at K and K'.  Mass term: Eq. S1, i.e.
-Delta/2 on A and +Delta/2 on B.  The grid starts at 0.40 eV because
below that the positive interface branch is not wall-localized.

Outputs in this folder:
  delta_sweep.csv
  delta_sweep_data.npz
  delta_sweep_summary.png
"""

import csv
import pathlib
import sys
import time

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import blg_ribbon_model as blg  # noqa: E402

K_CENTER = 2.0 * np.pi / (3.0 * blg.A)
KINK_WIDTH = 0.15
DELTA0_VALUES = np.round(np.arange(0.40, 0.9001, 0.05), 2)

E_MAX = 0.55        # eV, energy window around the interface
P_MIN = 0.35        # interface-weight threshold
HALF_WIDTH = 1.0    # nm, mask around y=0


def style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "legend.fontsize": 8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )


def split_levels(levels, valley):
    """Return (negative level closest to E=0, positive level closest to E=0)."""
    negs = [lev for lev in levels if lev["E"] < 0.0]
    poss = [lev for lev in levels if lev["E"] > 0.0]
    if not negs or not poss:
        raise RuntimeError(f"missing interface level at {valley}: {levels}")
    neg = max(negs, key=lambda lev: lev["E"])
    pos = min(poss, key=lambda lev: lev["E"])
    return neg, pos


def level_members(res, lev):
    """Member energies (eV) and spins of a level."""
    sel = lev["indices"]
    return res["states"]["E"][sel], res["states"]["S"][sel]


def main():
    t0 = time.time()
    rows = []

    for delta0 in DELTA0_VALUES:
        model, lat = blg.build_model(
            mass_profile=blg.single_kink(delta0, KINK_WIDTH)
        )
        _, y, _, _ = blg.site_data(model, lat)
        edge = (y < y.min() + 0.9) | (y > y.max() - 0.9)
        for k0, valley in ((K_CENTER, "K"), (-K_CENTER, "K'")):
            res = blg.analyze_valley(
                model,
                lat,
                k0,
                [0.0],
                half_width=HALF_WIDTH,
                e_max=E_MAX,
                p_min=P_MIN,
                n_states=32,
                edge_mask=edge,
                edge_guard=0.10,
            )
            neg, pos = split_levels(res["levels"], valley)
            e_neg, s_neg = level_members(res, neg)
            e_pos, s_pos = level_members(res, pos)

            rows.append(
                dict(
                    delta0=float(delta0),
                    valley=valley,
                    n_levels=len(res["levels"]),
                    E_neg_meV=neg["E"] * 1e3,
                    E_pos_meV=pos["E"] * 1e3,
                    gap_meV=(pos["E"] - neg["E"]) * 1e3,
                    S_neg_abs=neg["S_abs"],
                    S_pos_abs=pos["S_abs"],
                    S_neg_low=neg["S_low"],
                    S_pos_low=pos["S_low"],
                    split_neg_ueV=(e_neg.max() - e_neg.min()) * 1e6,
                    split_pos_ueV=(e_pos.max() - e_pos.min()) * 1e6,
                    P_neg=neg["P"],
                    P_pos=pos["P"],
                    v_neg_m_s=neg["v"],
                    v_pos_m_s=pos["v"],
                )
            )

        rk = rows[-2]
        rkp = rows[-1]
        print(
            f"Delta0={delta0:.2f} eV  gap={rk['gap_meV']:6.1f} meV  "
            f"S_low(K)=({rk['S_neg_low']:+.2f},{rk['S_pos_low']:+.2f})  "
            f"v(K)=({rk['v_neg_m_s']:+.2e},{rk['v_pos_m_s']:+.2e})  "
            f"K/K' dgap={rkp['gap_meV'] - rk['gap_meV']:+.1e} meV"
        )

    # CSV output.
    csv_path = HERE / "delta_sweep.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {csv_path}")

    # Arrays for reuse / inspection.
    def arr(key):
        return np.array([row[key] for row in rows])

    np.savez(
        HERE / "delta_sweep_data.npz",
        delta0=arr("delta0"),
        valley=arr("valley"),
        E_neg_meV=arr("E_neg_meV"),
        E_pos_meV=arr("E_pos_meV"),
        gap_meV=arr("gap_meV"),
        S_neg_abs=arr("S_neg_abs"),
        S_pos_abs=arr("S_pos_abs"),
        S_neg_low=arr("S_neg_low"),
        S_pos_low=arr("S_pos_low"),
        split_neg_ueV=arr("split_neg_ueV"),
        split_pos_ueV=arr("split_pos_ueV"),
        P_neg=arr("P_neg"),
        P_pos=arr("P_pos"),
        v_neg_m_s=arr("v_neg_m_s"),
        v_pos_m_s=arr("v_pos_m_s"),
    )

    # Figure.
    style()
    fig, axes = plt.subplots(
        2, 2, figsize=(11.6, 8.8),
        gridspec_kw={"wspace": 0.28, "hspace": 0.30},
    )
    ax_e, ax_gap, ax_s, ax_v = axes.ravel()

    def series(key, valley):
        return arr(key)[arr("valley") == valley]

    d = arr("delta0")[arr("valley") == "K"]
    styles = {
        "K": dict(ls="-", marker="o", mfc=None),
        "K'": dict(ls="none", marker="s", mfc="none"),
    }

    # (a) Level energies.
    for key, color, label in (
        ("E_neg_meV", "tab:blue", "lower level"),
        ("E_pos_meV", "tab:red", "upper level"),
    ):
        for valley in ("K", "K'"):
            st = dict(styles[valley])
            if valley == "K":
                st["mfc"] = color
            ax_e.plot(
                d, series(key, valley), color=color, ms=4.5, lw=1.2,
                label=f"{label}, {valley}", **st,
            )
    ax_e.axhline(0.0, color="0.5", lw=0.6)
    ax_e.set_xlabel(r"$\Delta_0$ (eV)")
    ax_e.set_ylabel("E (meV)")
    ax_e.set_title("(a) interface-level energies")
    ax_e.legend(loc="center left", frameon=False, ncol=1)

    # (b) Energy difference.
    for valley in ("K", "K'"):
        st = dict(styles[valley])
        st["mfc"] = "tab:purple" if valley == "K" else "none"
        ax_gap.plot(
            d, series("gap_meV", valley), color="tab:purple", lw=1.4,
            ms=5, label=valley, **st,
        )
    ax_gap.set_xlabel(r"$\Delta_0$ (eV)")
    ax_gap.set_ylabel(r"$E_{\rm pos}-E_{\rm neg}$ (meV)")
    ax_gap.set_title("(b) interface-state energy difference")
    ax_gap.legend(loc="lower right", frameon=False)

    # (c) Spin of the lower member of each pair.
    for key, color, marker, label in (
        ("S_neg_low", "tab:blue", "o", "lower level"),
        ("S_pos_low", "tab:red", "s", "upper level"),
    ):
        for valley in ("K", "K'"):
            st = dict(styles[valley])
            st["marker"] = marker
            if valley == "K":
                st["mfc"] = color
            ax_s.plot(
                d, series(key, valley), color=color, lw=1.2, ms=4.5,
                label=f"{label}, {valley}", **st,
            )
    ax_s.axhline(0.0, color="0.5", lw=0.6)
    ax_s.set_xlabel(r"$\Delta_0$ (eV)")
    ax_s.set_ylabel(r"$\langle s_z\rangle$ of lower member")
    ax_s.set_ylim(-1.0, 1.0)
    ax_s.set_title("(c) spin expectation at K and K′")
    ax_s.legend(loc="center right", frameon=False, ncol=1)

    # (d) Fermi velocities.
    for key, color, marker, label in (
        ("v_neg_m_s", "tab:blue", "o", "lower level"),
        ("v_pos_m_s", "tab:red", "s", "upper level"),
    ):
        for valley in ("K", "K'"):
            st = dict(styles[valley])
            st["marker"] = marker
            if valley == "K":
                st["mfc"] = color
            ax_v.plot(
                d, series(key, valley) / 1e6, color=color, lw=1.2,
                ms=4.5, label=f"{label}, {valley}", **st,
            )
    ax_v.axhline(0.0, color="0.5", lw=0.6)
    ax_v.set_xlabel(r"$\Delta_0$ (eV)")
    ax_v.set_ylabel(r"$v_F$ ($10^6$ m/s)")
    ax_v.set_title("(d) interface-band Fermi velocity")
    ax_v.legend(loc="center right", frameon=False, ncol=1)

    fig.suptitle(
        "Single-kink interface states: $\\Delta_0$ sweep at K and K′",
        y=0.985, fontsize=14,
    )
    fig.text(
        0.5, 0.012,
        f"30 zigzag chains, $\\Delta(y)=\\Delta_0\\tanh(y/w)$, "
        f"$w$={KINK_WIDTH:.2f} nm; full 8-band proximitized BLG model. "
        "K′ symbols coincide with K (time-reversal symmetry).",
        ha="center", fontsize=8.2,
    )
    fig.savefig(HERE / "delta_sweep_summary.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {HERE / 'delta_sweep_summary.png'}")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
