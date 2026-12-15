"""
Proximitized bilayer-graphene ribbon with spin-orbit coupling and a
sign-changing interlayer mass kink.

The tight-binding model follows the 8-band Hamiltonian of
arXiv:2612.11955 (Eq. S1): gamma0, gamma1, gamma3, gamma4, the dimer
offset Delta_d, sublattice-resolved intrinsic SOC, Rashba SOC, and a
layer potential U.

Ribbon geometry
---------------
Periodic along the zigzag direction (a1), 30 zigzag chains across the
armchair width (a2).  The width is about 6.5 nm and the unit cell has
240 sites (8 sublattices x 30 cells).

Kink
----
The paper confines the quantum dot with a layer-symmetric staggered
mass term Delta(r) (Eq. S3), which emulates an interlayer electric
field at low energies.  Here we make that mass change sign across a
domain wall:

    Delta(y) = Delta0 * tanh(y / w)

with Delta0 = 0.5 eV and w = 0.05 nm.  The two halves of the ribbon
are gapped with opposite mass, while the interface at y = 0 supports
localized interface states inside the bulk gap.

Outputs
-------
blg_ribbon_bands.png
    Pristine ribbon: full Brillouin zone and spin-resolved K/K' zooms.
blg_ribbon_kink_interface.png
    Sign-changing mass kink: full band structure, K-valley zoom with
    interface states highlighted, mass profile, and interface-state
    wavefunction.
"""

import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d

import pybinding as pb

# ---------------------------------------------------------------------------
# Constants and paper parameters (arXiv:2612.11955)
# ---------------------------------------------------------------------------
A = 0.246                 # graphene lattice constant (nm)
A_CC = A / np.sqrt(3.0)   # carbon-carbon distance (nm)
H = np.sqrt(3.0) * A / 2.0
D_LAYER = 0.335           # interlayer distance (nm)
SQ3 = np.sqrt(3.0)

PARAMS = dict(
    gamma0=3.13,          # eV
    gamma1=0.378,         # eV
    gamma3=0.32,          # eV
    gamma4=0.11,          # eV
    delta_d=0.019,        # eV, dimer-site offset
    U=0.020,              # eV, interlayer potential
    lam_int=0.042e-3,     # eV, intrinsic SOC
    lam_sv=-0.1e-3,       # eV, spin-valley / sublattice SOC
    lam_R=1.0e-3,         # eV, Rashba SOC (proximitized layer only)
)

N_CHAINS = 30             # number of zigzag chains across the width
DELTA0 = 0.50             # eV, mass-kink amplitude
KINK_WIDTH = 0.05         # nm, mass-kink width
INTERFACE_Y = 0.0         # nm
INTERFACE_MASK = 1.0      # nm, half-width used to identify interface states


# ---------------------------------------------------------------------------
# Lattice
# ---------------------------------------------------------------------------
def zigzag_geometry():
    """Zigzag-periodic ribbon with an armchair width."""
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
    return a1, a2, bases


def build_lattice(params=PARAMS):
    """Build the 8-sublattice (A/B x layer x spin) lattice."""
    a1, a2, bases = zigzag_geometry()
    lat = pb.Lattice(a1=a1, a2=a2)

    # Onsite energies: layer potential +/-U/2, plus Delta_d on A1 and B2.
    for name, b in bases.items():
        onsite = params["U"] / 2.0 if b["layer"] == 1 else -params["U"] / 2.0
        if name.startswith("A1") or name.startswith("B2"):
            onsite += params["delta_d"]
        for spin in "ud":
            lat.add_sublattices((name + spin, b["pos"], onsite))

    def disp(i, j, n1, n2):
        shift = np.array(
            [n1 * a1[0] + n2 * a2[0], n1 * a1[1] + n2 * a2[1], 0.0]
        )
        return bases[j]["pos"] + shift - bases[i]["pos"]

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

    # Nearest-neighbour intralayer hopping and Rashba SOC.
    for i, j, n1, n2, d in pairs(
        lambda i, j, d: bases[i]["layer"] == bases[j]["layer"]
        and bases[i]["sub"] == "A"
        and bases[j]["sub"] == "B"
        and close(d, A_CC)
    ):
        for spin in "ud":
            lat.add_one_hopping([n1, n2], i + spin, j + spin, -params["gamma0"])
        lam_R = params["lam_R"] if bases[i]["layer"] == 1 else 0.0
        if lam_R:
            norm = np.linalg.norm(d)
            dx, dy = d[0] / norm, d[1] / norm
            t_ud = 1j * (2.0 / 3.0) * lam_R * (dy + 1j * dx)
            t_du = 1j * (2.0 / 3.0) * lam_R * (dy - 1j * dx)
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
            lat.add_one_hopping([n1, n2], i + spin, j + spin, params["gamma1"])

    # gamma3: A2-B1 interlayer next-nearest-neighbour.
    for i, j, n1, n2, d in pairs(
        lambda i, j, d: bases[i]["layer"] == 2
        and bases[j]["layer"] == 1
        and bases[i]["sub"] == "A"
        and bases[j]["sub"] == "B"
        and close_xy(d, A_CC)
    ):
        for spin in "ud":
            lat.add_one_hopping([n1, n2], i + spin, j + spin, -params["gamma3"])

    # gamma4: A1-A2 and B1-B2 interlayer next-nearest-neighbour.
    for i, j, n1, n2, d in pairs(
        lambda i, j, d: bases[i]["layer"] == 1
        and bases[j]["layer"] == 2
        and bases[i]["sub"] == bases[j]["sub"]
        and close_xy(d, A_CC)
    ):
        for spin in "ud":
            lat.add_one_hopping([n1, n2], i + spin, j + spin, params["gamma4"])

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
                        lam = params["lam_int"] + (
                            params["lam_sv"] if sub == "A" else -params["lam_sv"]
                        )
                    else:
                        lam = params["lam_int"]
                    for spin, sz in (("u", +1), ("d", -1)):
                        t = 1j * lam * sz * nu / (3.0 * SQ3)
                        lat.add_one_hopping([n1, n2], i + spin, j + spin, t)

    lat.min_neighbors = 1
    return lat


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def build_model(n_chains=N_CHAINS, kink=False, delta0=DELTA0, kink_width=KINK_WIDTH):
    """Return (model, lattice) for a ribbon."""
    lat = build_lattice(PARAMS)
    shape = pb.primitive(1, n_chains)
    symmetry = pb.translational_symmetry(a1=True, a2=False)

    if not kink:
        model = pb.Model(lat, shape, symmetry)
        return model, lat

    @pb.onsite_energy_modifier
    def mass_kink(energy, y, sub_id):
        name = str(sub_id)
        delta = delta0 * np.tanh((y - INTERFACE_Y) / kink_width)
        # Eq. S1: A sites -Delta/2, B sites +Delta/2.
        if name.startswith("A"):
            energy -= delta / 2.0
        elif name.startswith("B"):
            energy += delta / 2.0
        return energy

    model = pb.Model(lat, shape, symmetry, mass_kink)
    return model, lat


def site_arrays(model, lat):
    """Site names, y positions, layer and spin masks."""
    ids = {v.unique_id: k for k, v in lat.sublattices.items()}
    names = np.array([ids[i] for i in model.system.sublattices])
    y = model.system.y
    top = np.array([("1" in n) for n in names])
    up = np.array([n.endswith("u") for n in names])
    return names, y, top, up


# ---------------------------------------------------------------------------
# Band data
# ---------------------------------------------------------------------------
def calc_bands(model, k_min, k_max, num_k):
    """Energies on a 1D k path."""
    solver = pb.solver.lapack(model)
    ks = np.linspace(k_min, k_max, num_k)
    energies = np.empty((num_k, model.system.num_sites))
    for i, k in enumerate(ks):
        solver.set_wave_vector([k, 0.0])
        energies[i] = solver.eigenvalues
    return ks, energies


def calc_spin_bands(model, lat, ks):
    """Energies and <s_z> on a 1D k path."""
    solver = pb.solver.lapack(model)
    _, _, _, up = site_arrays(model, lat)
    down = ~up
    energies = np.empty((len(ks), model.system.num_sites))
    spin = np.empty_like(energies)
    for i, k in enumerate(ks):
        solver.set_wave_vector([k, 0.0])
        energies[i] = solver.eigenvalues
        vec = solver.eigenvectors
        spin[i] = np.sum(np.abs(vec[up, :]) ** 2, axis=0) - np.sum(
            np.abs(vec[down, :]) ** 2, axis=0
        )
    return energies, spin


def calc_interface_bands(model, ks, mask_half_width=INTERFACE_MASK):
    """Energies and interface weight on a 1D k path."""
    solver = pb.solver.lapack(model)
    y = model.system.y
    mask = np.abs(y - INTERFACE_Y) <= mask_half_width
    energies = np.empty((len(ks), model.system.num_sites))
    weight = np.empty_like(energies)
    for i, k in enumerate(ks):
        solver.set_wave_vector([k, 0.0])
        energies[i] = solver.eigenvalues
        vec = solver.eigenvectors
        weight[i] = np.sum(np.abs(vec[mask, :]) ** 2, axis=0)
    return energies, weight


def interface_state_profile(model, lat, k0, target_energy):
    """Return (y, normalized |psi(y)|^2, energy, interface weight)."""
    solver = pb.solver.lapack(model)
    solver.set_wave_vector([k0, 0.0])
    ev = solver.eigenvalues
    vec = solver.eigenvectors
    y = model.system.y
    mask = np.abs(y - INTERFACE_Y) <= INTERFACE_MASK
    weight = np.sum(np.abs(vec[mask, :]) ** 2, axis=0)

    candidates = np.where((weight > 0.5) & (np.abs(ev - target_energy) < 0.05))[0]
    if len(candidates) == 0:
        candidates = np.where(weight > 0.5)[0]
    idx = candidates[np.argmin(np.abs(ev[candidates] - target_energy))]

    psi = np.abs(vec[:, idx]) ** 2
    edges = np.linspace(y.min(), y.max(), 81)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_idx = np.clip(np.digitize(y, edges) - 1, 0, len(centers) - 1)
    profile = np.zeros(len(centers))
    for j, value in zip(bin_idx, psi):
        profile[j] += value
    profile = gaussian_filter1d(profile, 1.0)
    profile /= profile.max()
    return centers, profile, ev[idx], weight[idx]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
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


def plot_pristine():
    style()
    t0 = time.time()
    model, lat = build_model(kink=False)
    print(f"Pristine ribbon: {model.system.num_sites} sites")

    # Full BZ.
    solver = pb.solver.lapack(model)
    bands = solver.calc_bands([-np.pi / A, 0.0], [np.pi / A, 0.0], step=0.16)
    ks_full = bands.k_path[:, 0]
    e_full = bands.energy

    # K and K' zooms with spin.
    k_zoom = np.linspace(-1.2, 1.2, 121)
    e_k, s_k = calc_spin_bands(model, lat, k_zoom + 2 * np.pi / (3 * A))
    e_kp, s_kp = calc_spin_bands(model, lat, k_zoom - 2 * np.pi / (3 * A))
    k_center = 2 * np.pi / (3 * A)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15.0, 4.6),
        gridspec_kw={"width_ratios": [1.35, 1.0, 1.0], "wspace": 0.28},
    )
    ax0, ax1, ax2 = axes

    for j in range(e_full.shape[1]):
        ax0.plot(ks_full, e_full[:, j], color="0.15", lw=0.35, alpha=0.9)
    ax0.set_xlim(ks_full[0], ks_full[-1])
    ax0.set_ylim(-0.4, 0.4)
    ax0.set_xlabel("k (1/nm)")
    ax0.set_ylabel("E (eV)")
    ax0.set_title("(a) full Brillouin zone")
    for sign in (-1, 1):
        ax0.axvline(sign * k_center, color="crimson", ls="--", lw=0.9)
    ax0.text(k_center + 0.15, 0.36, "K", color="crimson", fontsize=10)
    ax0.text(-k_center + 0.15, 0.36, "K′", color="crimson", fontsize=10)

    vmin, vmax = -1.0, 1.0
    sc = None
    for ax, e, s, title, kc, label in (
        (ax1, e_k, s_k, "(b) K valley", k_center, "K"),
        (ax2, e_kp, s_kp, "(c) K′ valley", -k_center, "K′"),
    ):
        mask = np.abs(e) < 0.15
        sc = ax.scatter(
            np.broadcast_to(k_zoom[:, None] + kc, e.shape)[mask],
            e[mask],
            c=s[mask],
            cmap="coolwarm",
            vmin=vmin,
            vmax=vmax,
            s=4,
            alpha=0.9,
            rasterized=True,
        )
        ax.axvline(kc, color="k", ls=":", lw=0.8)
        ax.set_xlim(kc - 1.2, kc + 1.2)
        ax.set_ylim(-0.15, 0.15)
        ax.set_xlabel("k (1/nm)")
        ax.set_ylabel("E (eV)")
        ax.set_title(title)
        ax.text(kc + 0.08, 0.13, label, fontsize=10)

    cbar = fig.colorbar(sc, ax=[ax1, ax2], fraction=0.046, pad=0.04)
    cbar.set_label(r"$\langle s_z \rangle$")
    fig.suptitle(
        "Proximitized BLG ribbon: 30 zigzag chains, spin-orbit coupled bands",
        y=1.02,
        fontsize=13,
    )
    fig.text(
        0.5,
        -0.06,
        "Parameters: $\\gamma_0$=3.13 eV, $\\gamma_1$=0.378 eV, $\\gamma_3$=0.32 eV, "
        "$\\gamma_4$=0.11 eV, $\\Delta_d$=19 meV, $U$=20 meV, "
        "$\\lambda_{int}$=0.042 meV, $\\lambda_{sv}$=$-$0.1 meV, $\\lambda_R$=1 meV",
        ha="center",
        fontsize=8.5,
    )
    fig.savefig("blg_ribbon_bands.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved blg_ribbon_bands.png in {time.time() - t0:.1f} s")


def plot_kink():
    t0 = time.time()
    model, lat = build_model(kink=True)
    print(f"Kink ribbon: {model.system.num_sites} sites")
    k_center = 2 * np.pi / (3 * A)

    # Full BZ and K valley with interface weight.
    ks_full = np.linspace(-np.pi / A, np.pi / A, 241)
    e_full, w_full = calc_interface_bands(model, ks_full)
    ks_zoom = np.linspace(k_center - 1.0, k_center + 1.0, 201)
    e_zoom, w_zoom = calc_interface_bands(model, ks_zoom)

    # Interface-state wavefunction at K.
    y_psi, psi, e_state, w_state = interface_state_profile(
        model, lat, k_center, target_energy=0.163
    )

    style()
    fig = plt.figure(figsize=(14.5, 9.2))
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.0, 1.3], height_ratios=[1.0, 1.0],
        hspace=0.34, wspace=0.24,
    )
    ax_mass = fig.add_subplot(gs[0, 0])
    ax_full = fig.add_subplot(gs[0, 1])
    ax_zoom = fig.add_subplot(gs[1, 0])
    ax_psi = fig.add_subplot(gs[1, 1])

    # (a) Mass kink.
    yy = np.linspace(-3.6, 3.3, 700)
    dd = DELTA0 * np.tanh((yy - INTERFACE_Y) / KINK_WIDTH)
    ax_mass.plot(yy, dd, color="k", lw=1.3)
    ax_mass.fill_between(yy, 0, dd, where=dd > 0, color="tab:red", alpha=0.35)
    ax_mass.fill_between(yy, 0, dd, where=dd < 0, color="tab:blue", alpha=0.35)
    ax_mass.axhline(0, color="0.5", lw=0.6)
    ax_mass.axvline(INTERFACE_Y, color="k", ls=":", lw=0.9)
    ax_mass.set_xlim(-3.6, 3.3)
    ax_mass.set_ylim(-0.6, 0.6)
    ax_mass.set_xlabel("y (nm)")
    ax_mass.set_ylabel(r"$\Delta(y)$ (eV)")
    ax_mass.set_title("(a) sign-changing interlayer mass term")
    ax_mass.text(
        0.03,
        0.95,
        f"$\\Delta_0$={DELTA0:.1f} eV, $w$={KINK_WIDTH:.2f} nm",
        transform=ax_mass.transAxes,
        va="top",
        fontsize=9,
    )
    ax_mass.text(0.72, 0.84, r"bulk $+\Delta_0$", transform=ax_mass.transAxes, fontsize=8)
    ax_mass.text(0.72, 0.10, r"bulk $-\Delta_0$", transform=ax_mass.transAxes, fontsize=8)

    # (b) Full BZ.
    x_full = np.broadcast_to(ks_full[:, None], e_full.shape)
    bulk = w_full <= 0.5
    ax_full.scatter(
        x_full[bulk], e_full[bulk], s=0.7, c="0.72", alpha=0.45, rasterized=True
    )
    ax_full.scatter(
        x_full[~bulk], e_full[~bulk], s=2.8, c="crimson", alpha=0.9, rasterized=True
    )
    ax_full.set_xlim(-np.pi / A, np.pi / A)
    ax_full.set_ylim(-1.2, 1.2)
    ax_full.set_xlabel("k (1/nm)")
    ax_full.set_ylabel("E (eV)")
    ax_full.set_title("(b) full Brillouin zone: bulk and interface states")
    for sign in (-1, 1):
        ax_full.axvline(sign * k_center, color="tab:blue", ls="--", lw=0.8)
    ax_full.text(k_center + 0.15, 1.05, "K", color="tab:blue", fontsize=9)
    ax_full.text(-k_center + 0.15, 1.05, "K′", color="tab:blue", fontsize=9)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="0.72",
               markeredgecolor="none", markersize=5, label="bulk"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="crimson",
               markeredgecolor="none", markersize=5, label="interface (weight > 0.5)"),
    ]
    ax_full.legend(handles=handles, loc="upper right", frameon=False)

    # (c) K-valley zoom, wide energy window.
    x_zoom = np.broadcast_to(ks_zoom[:, None], e_zoom.shape)
    bulk_z = w_zoom <= 0.5
    ax_zoom.scatter(
        x_zoom[bulk_z], e_zoom[bulk_z], s=2.0, c="0.72", alpha=0.5, rasterized=True
    )
    ax_zoom.scatter(
        x_zoom[~bulk_z], e_zoom[~bulk_z], s=7.0, c="crimson", alpha=0.9, rasterized=True
    )
    ax_zoom.axhspan(-0.512, 0.770, color="gold", alpha=0.10, lw=0)
    ax_zoom.axvline(k_center, color="tab:blue", ls="--", lw=0.8)
    ax_zoom.set_xlim(k_center - 1.0, k_center + 1.0)
    ax_zoom.set_ylim(-0.8, 0.9)
    ax_zoom.set_xlabel("k (1/nm)")
    ax_zoom.set_ylabel("E (eV)")
    ax_zoom.set_title("(c) K-valley zoom (wide energy window)")
    ax_zoom.text(
        0.03, 0.94, "bulk gap at K (shaded)\nred: interface states",
        transform=ax_zoom.transAxes, va="top", fontsize=9,
    )
    ax_zoom.annotate(
        "interface\nbands",
        xy=(k_center + 0.35, 0.28),
        xytext=(k_center + 0.52, 0.62),
        fontsize=9,
        arrowprops=dict(arrowstyle="->", lw=0.8, color="0.3"),
    )

    # (d) Interface-state wavefunction.
    ax_psi.fill_between(
        y_psi, 0, psi, color="crimson", alpha=0.25, step="mid"
    )
    ax_psi.plot(y_psi, psi, color="crimson", lw=1.5)
    ax_psi.axvline(INTERFACE_Y, color="k", ls=":", lw=0.9)
    ax_psi.axvspan(-1.0, 1.0, color="gold", alpha=0.08, lw=0)
    ax_psi.set_xlim(-3.6, 3.3)
    ax_psi.set_ylim(0, 1.12)
    ax_psi.set_xlabel("y (nm)")
    ax_psi.set_ylabel(r"$|\psi(y)|^2$ (normalized)")
    ax_psi.set_title("(d) interface-state wavefunction at K")
    ax_psi.text(
        0.03, 0.94,
        f"E = {e_state * 1e3:.0f} meV, interface weight = {w_state:.2f}",
        transform=ax_psi.transAxes, va="top", fontsize=9,
    )

    fig.suptitle(
        "Proximitized BLG ribbon with a sign-changing interlayer mass kink",
        y=0.98,
        fontsize=14,
    )
    fig.text(
        0.5,
        0.015,
        "30 zigzag chains, periodic along zigzag; full 8-band model with "
        "$\\gamma_0,\\gamma_1,\\gamma_3,\\gamma_4,\\Delta_d,U,$ intrinsic and Rashba SOC",
        ha="center",
        fontsize=8.5,
    )
    fig.savefig("blg_ribbon_kink_interface.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved blg_ribbon_kink_interface.png in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    style()
    print("Parameters:", PARAMS)
    plot_pristine()
    plot_kink()
    print("Done.")
