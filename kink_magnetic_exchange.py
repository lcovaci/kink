"""
Magnetic exchange / Zeeman term on the kink-antikink spin-valley filter.

Base configuration (the synthesis winner):
  kink-antikink W=4 nm, w=1 nm, Delta0=0.2 eV,
  lambda_SV=2 meV, lambda_R=0.3 meV, lambda_int=0.02 meV,
  V_edge=0.4 eV, 200 chains (1600 sites).

Out-of-plane exchange (onsite H = Delta(y) s_z, up +Delta, down -Delta):

  uniform       all sites                  (pure spin splitting)
  top           top (proximitized) layer only
  layer_antisym +Delta top, -Delta bottom   (layer-polarization exchange)
  sublattice    +Delta on A, -Delta on B
  low_energy    +Delta on A1, -Delta on B2  (low-energy BLG orbitals)
  wall          within 3 nm of either domain wall
  domain_sign   sign reversal across the domain, Delta*tanh((y-y0)/(W/2))

In-plane exchange (spin-flip onsite terms, s_x or s_y):
  H_ex = t_ex (s_x or s_y) on all sites or the top layer only.

Key point: any spin-only exchange (uniform, top, wall, domain_sign)
shifts up and down symmetrically.  It breaks time reversal but not the
*spectrum* degeneracy between K and K': the two valleys still have the
same set of energies, only the spin labels are exchanged.  Valley-odd
exchange (layer_antisym, sublattice, low_energy) acts like
m tau_z s_z and does split the K and K' spectra.

Metric (robust against level crossings): take the wall-state energies
(P_wall >= 0.15) in |E| <= 0.2 eV at each valley, sort them, and compare
rank by rank:
  V_metric = mean_i |E_i(K) - E_i(K')|   over the lowest 4 levels
Also reported: near-gap spin splitting ds at each valley, purity,
P_wall, P_edge, and
  spin_transfer = ds(K') - ds(K).
A spin-only exchange gives spin_transfer < 0 (the splitting grows at K
and shrinks at K'); a valley-odd exchange gives spin_transfer > 0 (the
splitting is transferred the other way).  The sign is the clean
discriminator between the two classes.

Outputs:
  blg_ribbon_kink_magnetic_exchange_zeeman.png
  blg_ribbon_kink_magnetic_exchange_inplane.png
  blg_ribbon_kink_magnetic_exchange_dispersion.png
  blg_ribbon_kink_magnetic_exchange_data.npz
  magnetic_exchange_results.json / .csv
"""

import pathlib
import time

import numpy as np
import pybinding as pb

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import blg_ribbon_model as blg
import optim_common as oc

HERE = pathlib.Path(__file__).resolve().parent
DEVICE = "cuda:1"
N_CHAINS = 200
W_DOMAIN = 4.0
W_WALL = 1.0
DELTA0 = 0.2
LAM_SV = 2.0e-3
LAM_R = 0.3e-3
LAM_INT = 0.02e-3
EDGE_POT = 0.40
KINK_HALF = 3.0
E_MAX = 0.20
N_LEVELS = 4

DZ_VALUES = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)   # meV
DZ_PROFILES = ("uniform", "top", "layer_antisym", "sublattice",
               "low_energy", "wall", "domain_sign")
TEX_VALUES = (0.0, 1.0, 2.0, 4.0, 8.0)              # meV
TEX_DIRS = ("x", "y")
TEX_TOP = (False, True)

PARAMS = dict(blg.PARAMS)
PARAMS.update(lam_sv=LAM_SV, lam_R=LAM_R, lam_int=LAM_INT)

SPIN_PAIRS = (("A1u", "A1d"), ("B1u", "B1d"),
              ("A2u", "A2d"), ("B2u", "B2d"))


def geometry():
    m0, _ = oc.build(N_CHAINS)
    ymin, ymax = m0.system.y.min(), m0.system.y.max()
    return ymin, ymax, 0.5 * (ymin + ymax)


YMIN, YMAX, Y0 = geometry()
Y_LEFT = Y0 - W_DOMAIN / 2.0
Y_RIGHT = Y0 + W_DOMAIN / 2.0


def exchange_modifier(dz, profile):
    """Onsite H = dz(y) * s_z (up +dz, down -dz)."""
    @pb.onsite_energy_modifier
    def exchange(energy, y, sub_id):
        name = str(sub_id)
        spin = 1.0 if name.endswith("u") else -1.0
        layer = name[1]
        sub = name[0]
        if profile == "uniform":
            val = dz
        elif profile == "top":
            val = dz if layer == "1" else 0.0
        elif profile == "layer_antisym":
            val = dz if layer == "1" else -dz
        elif profile == "sublattice":
            val = dz if sub == "A" else -dz
        elif profile == "low_energy":
            if name[:2] == "A1":
                val = dz
            elif name[:2] == "B2":
                val = -dz
            else:
                val = 0.0
        elif profile == "wall":
            dist = np.minimum(np.abs(y - Y_LEFT), np.abs(y - Y_RIGHT))
            val = np.where(dist < KINK_HALF, dz, 0.0)
        elif profile == "domain_sign":
            val = dz * np.tanh((y - Y0) / (W_DOMAIN / 2.0))
        else:
            raise ValueError(profile)
        return energy + val * spin

    return exchange


def make_model(dz=0.0, profile="uniform", t_ex=0.0, ex_dir="x", ex_top=False):
    lat = blg.build_lattice(PARAMS)
    if t_ex:
        t = t_ex if ex_dir == "x" else 1j * t_ex
        for u, d in SPIN_PAIRS:
            if ex_top and not u.startswith("1"):
                continue
            # pybinding stores the Hermitian pair; add one direction only.
            lat.add_one_hopping([0, 0], u, d, t)
    mods = [exchange_modifier(dz, profile)] if dz else []
    mass = blg.kink_antikink(DELTA0, W_DOMAIN, wall_width=W_WALL, y0=Y0)
    model, lat = oc.build(
        N_CHAINS, params=PARAMS, mass_profile=mass, edge_potential=EDGE_POT,
        edge_width=1.0, modifiers=mods, lattice=lat,
    )
    return model, lat


def valley_levels(model, lat, k, n_levels=N_LEVELS):
    """Lowest wall-state levels at one valley, sorted, with spin weights."""
    rec = oc.analyze(
        model, lat, [k], device=DEVICE, batch=2, e_max=E_MAX,
        kink_half=KINK_HALF, edge_half=2.0, y0=Y0,
    )[0]
    idx = np.where(rec["Pkink"] >= 0.15)[0]
    idx = idx[np.argsort(rec["E"][idx])][:n_levels]
    return dict(
        E=rec["E"][idx], S=rec["S"][idx],
        Pkink=rec["Pkink"][idx], Pedge=rec["Pedge"][idx],
    )


def pair_metrics(lv):
    """ds and purity of the two lowest wall levels (opposite spin)."""
    if len(lv["E"]) < 2:
        return np.nan, np.nan
    ds = abs(lv["E"][1] - lv["E"][0])
    if lv["S"][0] * lv["S"][1] > -0.5:
        purity = 0.0
    else:
        purity = min(abs(lv["S"][0]), abs(lv["S"][1]))
    return ds, purity


def run_config(label, **kw):
    meta = {k: kw.pop(k) for k in ("dz_mev", "t_ex_mev") if k in kw}
    model, lat = make_model(**kw)
    out = {}
    for tag, k in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        lv = valley_levels(model, lat, k)
        ds, purity = pair_metrics(lv)
        out[f"ds_{tag}"] = ds
        out[f"purity_{tag}"] = purity
        out[f"Pkink_{tag}"] = float(np.mean(lv["Pkink"][:2]))
        out[f"Pedge_{tag}"] = float(np.max(lv["Pedge"][:2]))
        for i in range(N_LEVELS):
            out[f"E{i}_{tag}"] = (lv["E"][i] if i < len(lv["E"])
                                  else np.nan)
            out[f"S{i}_{tag}"] = (lv["S"][i] if i < len(lv["S"])
                                  else np.nan)
    n = N_LEVELS
    diffs = [abs(out[f"E{i}_K"] - out[f"E{i}_Kp"]) for i in range(n)
             if np.isfinite(out[f"E{i}_K"]) and np.isfinite(out[f"E{i}_Kp"])]
    out["V_metric"] = float(np.mean(diffs)) if diffs else np.nan
    out["ds_diff"] = abs(out["ds_K"] - out["ds_Kp"])
    # Negative for a spin-only exchange (ds grows at K, shrinks at K'),
    # positive for a valley-odd exchange (spin splitting is transferred
    # the other way).  This sign distinguishes the two classes.
    out["spin_transfer"] = out["ds_Kp"] - out["ds_K"]
    row = dict(label=label, **meta, **kw)
    row.update(out)
    print(
        f"{label:30s} V_metric={row['V_metric']*1e3:7.3f} meV  "
        f"ds={row['ds_K']*1e3:6.2f}/{row['ds_Kp']*1e3:6.2f}  "
        f"purity={row['purity_K']:.2f}/{row['purity_Kp']:.2f}  "
        f"Pk={row['Pkink_K']:.2f} Pe={row['Pedge_K']:.2f}"
    )
    return row


def dispersion(label, dz, profile, filename):
    """Spin-coloured q dispersion for one magnetic configuration."""
    model, lat = make_model(dz=dz, profile=profile)
    qs = np.linspace(-0.4, 0.4, 81)
    data = {}
    for tag, kc in (("K", oc.K_POINT), ("Kp", oc.K_PRIME)):
        recs = oc.analyze(
            model, lat, kc + qs, device=DEVICE, batch=8, e_max=E_MAX,
            kink_half=KINK_HALF, edge_half=2.0, y0=Y0,
        )
        for key in ("E", "S", "Pkink", "Pedge"):
            data[f"{tag}_{key}"] = np.concatenate([r[key] for r in recs])
        data[f"{tag}_q"] = np.concatenate(
            [np.full(len(r["E"]), r["k"] - kc) for r in recs])
    np.savez(HERE / filename.replace(".png", "_data.npz"), q=qs, **data)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), sharey=True,
                             constrained_layout=True)
    for ax, tag, title in ((axes[0], "K", "K valley"),
                           (axes[1], "Kp", r"K$'$ valley")):
        loc = np.clip((data[f"{tag}_Pkink"] - 0.10) / 0.35, 0, 1)
        sc = ax.scatter(data[f"{tag}_q"], data[f"{tag}_E"],
                        c=data[f"{tag}_S"], s=3 + 27 * loc,
                        cmap="RdBu_r", vmin=-1, vmax=1, linewidths=0.15,
                        edgecolors="0.35", rasterized=True)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.axvline(0, color="0.75", lw=0.6, ls=":")
        ax.set_xlim(-0.4, 0.4)
        ax.set_ylim(-E_MAX, E_MAX)
        ax.set_xlabel(r"$q$ (nm$^{-1}$)")
        ax.set_title(title)
    axes[0].set_ylabel("E (eV)")
    fig.colorbar(sc, ax=axes, fraction=0.03, pad=0.02,
                 label=r"$\langle s_z \rangle$")
    fig.suptitle(f"{label}: spin-coloured wall dispersion, 200 chains",
                 fontsize=9.5)
    fig.savefig(HERE / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", filename)


def plot_zeeman(rows):
    by = {(r["dz_mev"], r["profile"]): r for r in rows}
    dzs = np.array(DZ_VALUES) * 1e3

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.0),
                             constrained_layout=True)

    for ax, prof, title in ((axes[0, 0], "uniform",
                             "(a) spin-only exchange (uniform)"),
                            (axes[0, 1], "sublattice",
                             "(b) valley-odd exchange (sublattice)")):
        for i in range(2):
            ax.plot(dzs, [by[(d, prof)][f"E{i}_K"] * 1e3 for d in DZ_VALUES],
                    "o-", label=rf"K level {i}")
            ax.plot(dzs, [by[(d, prof)][f"E{i}_Kp"] * 1e3 for d in DZ_VALUES],
                    "s--", mfc="none", label=rf"K' level {i}")
        ax.axhline(0, color="0.6", lw=0.7)
        ax.set_xlabel(r"$\Delta$ (meV)")
        ax.set_ylabel("E (meV)")
        ax.set_title(title)
        ax.legend(fontsize=7, ncol=2)

    ax = axes[1, 0]
    markers = {"uniform": "o-", "top": "s--", "layer_antisym": "^:",
               "sublattice": "d-.", "low_energy": "v-",
               "wall": "P--", "domain_sign": "X:"}
    for prof in DZ_PROFILES:
        ax.plot(dzs, [by[(d, prof)]["spin_transfer"] * 1e3
                      for d in DZ_VALUES], markers[prof], ms=4, label=prof)
    ax.axhline(0, color="0.6", lw=0.7)
    ax.set_xlabel(r"$\Delta$ (meV)")
    ax.set_ylabel(r"$\Delta_s(K')-\Delta_s(K)$ (meV)")
    ax.set_title("(c) spin-splitting transfer between valleys")
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    for prof in ("uniform", "sublattice", "layer_antisym"):
        ax.plot(dzs, [by[(d, prof)]["ds_K"] * 1e3 for d in DZ_VALUES],
                "o-", label=rf"$\Delta_s$ K, {prof}")
        ax.plot(dzs, [by[(d, prof)]["ds_Kp"] * 1e3 for d in DZ_VALUES],
                "s--", mfc="none")
    ax.set_xlabel(r"$\Delta$ (meV)")
    ax.set_ylabel(r"$\Delta_s$ (meV)")
    ax.set_title("(d) spin splitting (solid K, open K')")
    ax.legend(fontsize=7)

    fig.suptitle("Out-of-plane Zeeman/exchange on the kink-antikink "
                 "spin-valley filter (200 chains)", fontsize=10)
    fig.savefig(HERE / "blg_ribbon_kink_magnetic_exchange_zeeman.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved zeeman figure")


def plot_inplane(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4),
                             constrained_layout=True)
    for ax, key in ((axes[0], "V_metric"), (axes[1], "purity_K")):
        for d in TEX_DIRS:
            for top in TEX_TOP:
                sel = sorted([r for r in rows if r["ex_dir"] == d
                              and r["ex_top"] == top],
                             key=lambda r: r["t_ex"])
                xs = [r["t_ex"] * 1e3 for r in sel]
                ys = [r[key] * 1e3 if key == "V_metric" else r[key]
                      for r in sel]
                ax.plot(xs, ys, "o-" if d == "x" else "s--",
                        label=f"$s_{d}$, {'top' if top else 'all'}")
        ax.set_xlabel(r"$t_{\rm ex}$ (meV)")
        ax.set_ylabel(r"$V_{\rm metric}$ (meV)" if key == "V_metric"
                      else r"purity  $\min |\langle s_z\rangle|$")
        ax.legend(fontsize=7.5)
    axes[0].set_title("(a) K-K' spectral splitting")
    axes[1].set_title("(b) spin purity")
    fig.suptitle("In-plane magnetic exchange (spin-flip) on the "
                 "kink-antikink filter", fontsize=10)
    fig.savefig(HERE / "blg_ribbon_kink_magnetic_exchange_inplane.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved in-plane figure")


def main():
    t0 = time.time()
    rows = []
    for prof in DZ_PROFILES:
        for dz_mev in DZ_VALUES:
            rows.append(run_config(f"dz={dz_mev:.0f}meV/{prof}",
                                   dz=dz_mev * 1e-3, dz_mev=dz_mev,
                                   profile=prof))
    zeeman_rows = list(rows)
    print()

    inplane_rows = []
    for d in TEX_DIRS:
        for top in TEX_TOP:
            for t_mev in TEX_VALUES:
                inplane_rows.append(run_config(
                    f"tex={t_mev:.0f}meV/{d}/{'top' if top else 'all'}",
                    t_ex=t_mev * 1e-3, t_ex_mev=t_mev, ex_dir=d,
                    ex_top=top))
    rows.extend(inplane_rows)

    oc.save_rows(rows, HERE / "magnetic_exchange_results.json")
    keys = sorted({k for r in rows for k in r
                   if isinstance(r[k], (int, float, np.floating))})
    np.savez(
        HERE / "blg_ribbon_kink_magnetic_exchange_data.npz",
        fields=np.array(keys),
        values=np.array([[r.get(k, np.nan) for k in keys] for r in rows]),
        labels=np.array([r["label"] for r in rows]),
        dz_values=np.array(DZ_VALUES), tex_values=np.array(TEX_VALUES),
    )

    plot_zeeman(zeeman_rows)
    plot_inplane(inplane_rows)

    best = max(
        [r for r in zeeman_rows if r["Pkink_K"] > 0.4
         and r["purity_K"] > 0.9],
        key=lambda r: abs(r["spin_transfer"]) * r["Pkink_K"],
    )
    dispersion(best["label"], best["dz"], best["profile"],
               "blg_ribbon_kink_magnetic_exchange_dispersion.png")

    print(f"\ndone in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
