"""
Shared model and analysis routines for proximitized BLG ribbons.

The tight-binding Hamiltonian follows arXiv:2612.11955 Eq. (S1):

  gamma0, gamma1, gamma3, gamma4, Delta_d,
  sublattice-resolved intrinsic SOC, Rashba SOC, and layer potential U.

A spatially varying layer-symmetric staggered mass Delta(y) is added via
an onsite-energy modifier.  Positive Delta(y) is added to A sites and
negative Delta(y) to B sites, in both layers.
"""

import numpy as np
import pybinding as pb
import scipy.linalg as la
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------------------
# Constants and paper parameters
# ---------------------------------------------------------------------------
A = 0.246                 # nm
A_CC = A / np.sqrt(3.0)
H = np.sqrt(3.0) * A / 2.0
D_LAYER = 0.335
SQ3 = np.sqrt(3.0)
N_CHAINS = 30

PARAMS = dict(
    gamma0=3.13,
    gamma1=0.378,
    gamma3=0.32,
    gamma4=0.11,
    delta_d=0.019,
    U=0.020,
    lam_int=0.042e-3,
    lam_sv=-0.1e-3,
    lam_R=1.0e-3,
)

# 1 eV*nm in units of hbar -> m/s
EV_NM_TO_M_S = 1.0e-9 / 6.582119569e-16


# ---------------------------------------------------------------------------
# Lattice
# ---------------------------------------------------------------------------
def build_lattice(params=PARAMS):
    """Build the 8-sublattice (A/B x layer x spin) lattice."""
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
        onsite = params["U"] / 2.0 if b["layer"] == 1 else -params["U"] / 2.0
        if name.startswith("A1") or name.startswith("B2"):
            onsite += params["delta_d"]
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
            # Eq. S1 uses the unit bond vector d_hat; the 2/3 factor then
            # reproduces the continuum H_R = lambda_R (tau_z sigma_x s_y
            # - sigma_y s_x) at K.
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
# Mass profiles
# ---------------------------------------------------------------------------
def single_kink(delta0, width=0.05, y0=0.0):
    """Delta(y) = delta0 * tanh((y - y0)/width)."""

    def profile(y):
        return delta0 * np.tanh((y - y0) / width)

    return profile


def kink_antikink(delta0, width_domain, wall_width=0.05, y0=0.0):
    """
    Kink at y0 - W/2 and anti-kink at y0 + W/2.

    Delta = -delta0 outside the central domain and +delta0 inside:

        Delta(y) = delta0 * [tanh((y-y0+W/2)/w)
                             - tanh((y-y0-W/2)/w) - 1]

    The two domain walls are separated by W.
    """

    def profile(y):
        return delta0 * (
            np.tanh((y - y0 + width_domain / 2.0) / wall_width)
            - np.tanh((y - y0 - width_domain / 2.0) / wall_width)
            - 1.0
        )

    return profile


# ---------------------------------------------------------------------------
# Model and spectrum
# ---------------------------------------------------------------------------
def build_model(
    n_chains=N_CHAINS,
    mass_profile=None,
    params=PARAMS,
    edge_potential=0.0,
    edge_width=1.0,
):
    """Build the ribbon model, optionally with a mass kink and edge potential.

    edge_potential: onsite energy added to the outermost `edge_width`
    nanometres at both armchair edges.  Positive values push the
    armchair edge states up in energy; they leave the kink states (at
    the ribbon centre) essentially unchanged.
    """
    lat = build_lattice(params)
    shape = pb.primitive(1, n_chains)
    symmetry = pb.translational_symmetry(a1=True, a2=False)

    base = pb.Model(lat, shape, symmetry)
    if mass_profile is None and edge_potential == 0.0:
        return base, lat

    ymin, ymax = base.system.y.min(), base.system.y.max()
    modifiers = []

    if mass_profile is not None:
        @pb.onsite_energy_modifier
        def mass_modifier(energy, y, sub_id):
            name = str(sub_id)
            delta = mass_profile(y)
            # Eq. S1: +1/2 Delta (b^+ b - a^+ a), i.e. A sites -Delta/2,
            # B sites +Delta/2.  delta(y) is the barrier height Delta0.
            if name.startswith("A"):
                energy -= delta / 2.0
            elif name.startswith("B"):
                energy += delta / 2.0
            return energy

        modifiers.append(mass_modifier)

    if edge_potential != 0.0:
        @pb.onsite_energy_modifier
        def edge_modifier(energy, y):
            edge = (y < ymin + edge_width) | (y > ymax - edge_width)
            return energy + edge_potential * edge

        modifiers.append(edge_modifier)

    model = pb.Model(lat, shape, symmetry, *modifiers)
    return model, lat


def site_data(model, lat):
    """Return site names, y, layer mask and spin-up mask."""
    ids = {v.unique_id: k for k, v in lat.sublattices.items()}
    names = np.array([ids[i] for i in model.system.sublattices])
    y = model.system.y
    top = np.array([("1" in name) for name in names])
    up = np.array([name.endswith("u") for name in names])
    return names, y, top, up


class DoubleSolver:
    """
    Dense double-precision eigensolver for the pybinding Hamiltonian.

    Pybinding's LAPACK solver returns eigenvectors in single precision
    (the Hamiltonian matrix is complex64).  Its eigenvector residual,
    ~1 ueV, is comparable to the spin splitting of the interface pairs
    in the kink-antikink geometry (~5-30 ueV), which mixes the spin
    partners and makes their <s_z> unreliable.  Building the same
    Hamiltonian and diagonalizing it with scipy in double precision
    removes that mixing; K and K' then satisfy time-reversal symmetry
    to machine precision.
    """

    def __init__(self, model):
        self.model = model

    def set_wave_vector(self, k):
        self.model.set_wave_vector(k)
        h = np.array(self.model.hamiltonian.todense(), dtype=np.complex128)
        self.eigenvalues, self.eigenvectors = la.eigh(
            h, overwrite_a=True, check_finite=False
        )


def make_solver(model):
    return DoubleSolver(model)


class ShiftInvertSolver:
    """
    Sparse scipy eigensolver for a small energy window around a target.

    Uses ARPACK with shift-and-invert (``sigma``), i.e. inverse
    iteration on (H - sigma I).  Only the ``n_states`` eigenvalues
    closest to ``sigma`` are computed, which is far cheaper than a full
    dense diagonalization of a wide ribbon (100 chains -> 800 sites).

    The Hamiltonian is promoted to complex128 before the sparse LU, so
    the eigenvectors keep double-precision accuracy.
    """

    def __init__(self, model, sigma=0.0, n_states=96, tol=1e-10):
        self.model = model
        self.sigma = sigma
        self.n_states = min(n_states, model.system.num_sites - 2)
        self.tol = tol

    def set_wave_vector(self, k):
        from scipy.sparse.linalg import eigsh

        self.model.set_wave_vector(k)
        h = self.model.hamiltonian.tocsr().astype(np.complex128)
        vals, vecs = eigsh(
            h, k=self.n_states, sigma=self.sigma, which="LM",
            tol=self.tol, maxiter=10000,
        )
        order = np.argsort(vals)
        self.eigenvalues = vals[order]
        self.eigenvectors = vecs[:, order]


def make_window_solver(model, sigma=0.0, n_states=96):
    return ShiftInvertSolver(model, sigma=sigma, n_states=n_states)


def interface_mask(y, centers, half_width):
    mask = np.zeros_like(y, dtype=bool)
    for yc in np.atleast_1d(centers):
        mask |= np.abs(y - yc) <= half_width
    return mask


def spectrum_at(solver, y, up, down, mask, k):
    """Return E, interface weight P, and <s_z> at one k point."""
    solver.set_wave_vector([k, 0.0])
    energies = solver.eigenvalues.copy()
    vec = solver.eigenvectors
    p_int = np.sum(np.abs(vec[mask, :]) ** 2, axis=0)
    sz = np.sum(np.abs(vec[up, :]) ** 2, axis=0) - np.sum(
        np.abs(vec[down, :]) ** 2, axis=0
    )
    return energies, p_int, sz


def select_interface_states(
    energies, weight, n_states=4, e_max=0.8, p_min=0.15
):
    """
    Select the n_states most interface-localized states inside |E| < e_max.

    The selected states are returned sorted by energy.  If fewer than
    n_states pass p_min, the highest-weight states are used as a fallback.
    """
    window = np.abs(energies) < e_max
    candidates = np.where(window & (weight >= p_min))[0]
    if len(candidates) < n_states:
        candidates = np.where(window)[0]
        if len(candidates) == 0:
            return np.array([], dtype=int)
    order = candidates[np.argsort(weight[candidates])[::-1]]
    chosen = order[:n_states]
    return chosen[np.argsort(energies[chosen])]


def _nearest_state(energies, weight, target_energy, e_tol=0.05):
    candidates = np.where(np.abs(energies - target_energy) <= e_tol)[0]
    if len(candidates) == 0:
        candidates = np.arange(len(energies))
    # Prefer nearby energy, then high interface weight.
    score = np.abs(energies[candidates] - target_energy) - 0.002 * weight[candidates]
    return candidates[np.argmin(score)]


def interface_observables(
    model,
    lat,
    k0,
    interface_centers,
    half_width=1.0,
    delta_k=0.005,
    n_states=4,
    e_max=0.8,
    p_min=0.15,
):
    """
    Extract interface-state energies, spin expectations and Fermi velocities
    at a valley k0.

    Returns a dict with arrays E, S, P, v (m/s), sorted by energy.
    """
    solver = make_solver(model)
    _, y, _, up = site_data(model, lat)
    down = ~up
    mask = interface_mask(y, interface_centers, half_width)

    e0, p0, s0 = spectrum_at(solver, y, up, down, mask, k0)
    idx = select_interface_states(e0, p0, n_states, e_max, p_min)
    if len(idx) == 0:
        return dict(
            k=k0,
            E=np.full(n_states, np.nan),
            S=np.full(n_states, np.nan),
            P=np.full(n_states, np.nan),
            v=np.full(n_states, np.nan),
        )

    e0, p0, s0 = e0[idx], p0[idx], s0[idx]

    e_minus, p_minus, _ = spectrum_at(
        solver, y, up, down, mask, k0 - delta_k
    )
    e_plus, p_plus, _ = spectrum_at(
        solver, y, up, down, mask, k0 + delta_k
    )

    velocities = np.full(len(idx), np.nan)
    for j, target in enumerate(e0):
        i_minus = _nearest_state(e_minus, p_minus, target)
        i_plus = _nearest_state(e_plus, p_plus, target)
        slope = (e_plus[i_plus] - e_minus[i_minus]) / (2.0 * delta_k)
        velocities[j] = slope * EV_NM_TO_M_S

    return dict(k=k0, E=e0, S=s0, P=p0, v=velocities)


def band_data(
    model,
    lat,
    ks,
    interface_centers,
    half_width=1.0,
):
    """Return E, P, S arrays for a 1D k path."""
    solver = make_solver(model)
    _, y, _, up = site_data(model, lat)
    down = ~up
    mask = interface_mask(y, interface_centers, half_width)
    energies = np.empty((len(ks), model.system.num_sites))
    weight = np.empty_like(energies)
    spin = np.empty_like(energies)
    for i, k in enumerate(ks):
        e, p, s = spectrum_at(solver, y, up, down, mask, k)
        energies[i] = e
        weight[i] = p
        spin[i] = s
    return energies, weight, spin


def interface_profile(
    model,
    lat,
    k0,
    target_energy,
    interface_centers,
    half_width=1.0,
    n_states=4,
    e_max=0.8,
    p_min=0.15,
):
    """Return (y centers, normalized |psi(y)|^2, E, P, S)."""
    solver = make_solver(model)
    _, y, _, up = site_data(model, lat)
    down = ~up
    mask = interface_mask(y, interface_centers, half_width)
    e, p, s = spectrum_at(solver, y, up, down, mask, k0)
    idx = select_interface_states(e, p, n_states, e_max, p_min)
    if len(idx) == 0:
        raise RuntimeError("no interface states found")
    chosen = idx[np.argmin(np.abs(e[idx] - target_energy))]
    solver.set_wave_vector([k0, 0.0])
    vec = solver.eigenvectors[:, chosen]
    psi = np.abs(vec) ** 2

    edges = np.linspace(y.min(), y.max(), 101)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_idx = np.clip(np.digitize(y, edges) - 1, 0, len(centers) - 1)
    profile = np.zeros(len(centers))
    for j, value in zip(bin_idx, psi):
        profile[j] += value

    # Light smoothing to remove lattice-bin noise.
    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    kernel /= kernel.sum()
    profile = np.convolve(profile, kernel, mode="same")
    profile /= profile.max()
    return centers, profile, e[chosen], p[chosen], s[chosen]


# ---------------------------------------------------------------------------
# Level extraction, tracked velocities, and spin-resolved profiles
# ---------------------------------------------------------------------------
def _state_spin(vec, up):
    """<s_z> = (up - down)/(up + down) for every eigenvector column."""
    return np.sum(np.abs(vec[up, :]) ** 2, axis=0) - np.sum(
        np.abs(vec[~up, :]) ** 2, axis=0
    )


def tracked_velocities(model, lat, k0, indices, delta_k=0.004):
    """
    Central-difference band velocities for selected states at k0.

    Eigenvectors at k0 -/+ delta_k are matched to the k0 states by
    maximizing the total wavefunction overlap (a bijection via the
    assignment problem).  This keeps near-degenerate spin partners from
    being swapped when the slope is evaluated.

    Returns a dict with v (m/s), s_minus, s_plus, e_minus, e_plus.
    """
    solver = make_solver(model)
    _, y, _, up = site_data(model, lat)
    indices = np.asarray(indices, dtype=int)

    solver.set_wave_vector([k0, 0.0])
    vec0 = solver.eigenvectors[:, indices].copy()

    out = {}
    for sign in (-1, 1):
        solver.set_wave_vector([k0 + sign * delta_k, 0.0])
        e = solver.eigenvalues.copy()
        vec = solver.eigenvectors.copy()
        overlap = np.abs(vec0.conj().T @ vec) ** 2
        rows, cols = linear_sum_assignment(-overlap)
        order = np.argsort(rows)
        cols = cols[order]
        out[sign] = dict(E=e[cols], S=_state_spin(vec[:, cols], up))

    slope = (out[1]["E"] - out[-1]["E"]) / (2.0 * delta_k)
    return dict(
        v=slope * EV_NM_TO_M_S,
        E=0.5 * (out[1]["E"] + out[-1]["E"]),
        S=0.5 * (out[1]["S"] + out[-1]["S"]),
        S_minus=out[-1]["S"],
        S_plus=out[1]["S"],
        E_minus=out[-1]["E"],
        E_plus=out[1]["E"],
    )


def group_levels(energies, spins, weights, velocities, tol=0.002):
    """
    Group nearly degenerate states (spin pairs) into interface levels.

    Each level stores the mean energy, mean |<s_z>|, the signed spin of
    its lower- and upper-energy member, mean interface weight and mean
    velocity.
    """
    energies = np.asarray(energies)
    spins = np.asarray(spins)
    weights = np.asarray(weights)
    velocities = np.asarray(velocities)

    order = np.argsort(energies)
    groups = []
    current = [order[0]] if len(order) else []
    for j in order[1:]:
        if abs(energies[j] - energies[current[-1]]) <= tol:
            current.append(j)
        else:
            groups.append(np.array(current))
            current = [j]
    if current:
        groups.append(np.array(current))

    levels = []
    for g in groups:
        e = energies[g]
        levels.append(
            dict(
                E=float(e.mean()),
                S_abs=float(np.mean(np.abs(spins[g]))),
                S_low=float(spins[g[np.argmin(e)]]),
                S_high=float(spins[g[np.argmax(e)]]),
                P=float(np.mean(weights[g])),
                v=float(np.mean(velocities[g])),
                v_spread=float(velocities[g].max() - velocities[g].min()),
                n=int(len(g)),
                indices=g,
            )
        )
    return levels


def analyze_valley(
    model,
    lat,
    k0,
    interface_centers,
    half_width=1.0,
    e_max=0.55,
    p_min=0.35,
    n_states=8,
    delta_k=0.004,
    level_tol=0.002,
    edge_mask=None,
    edge_guard=0.0,
):
    """
    Extract interface states and levels at one valley.

    Candidate interface states satisfy |E| < e_max and an interface
    weight p >= p_min within the mask around interface_centers.  If an
    edge_mask is given, the wall weight must also exceed the edge weight
    by edge_guard.  At most n_states (the highest-weight candidates) are
    kept.  States are grouped into nearly degenerate levels, and each
    level gets its energy, spin expectation, interface weight and Fermi
    velocity.
    """
    solver = make_solver(model)
    _, y, _, up = site_data(model, lat)
    mask = interface_mask(y, interface_centers, half_width)

    e, p, s = spectrum_at(solver, y, up, ~up, mask, k0)
    cand = np.where((np.abs(e) < e_max) & (p >= p_min))[0]
    if edge_mask is not None and len(cand):
        solver.set_wave_vector([k0, 0.0])
        vec = solver.eigenvectors
        p_edge = np.sum(np.abs(vec[edge_mask, :]) ** 2, axis=0)
        cand = cand[(p[cand] - p_edge[cand]) >= edge_guard]
    if len(cand) > n_states:
        cand = cand[np.argsort(p[cand])[::-1][:n_states]]
    if len(cand) == 0:
        return dict(k=k0, states=None, levels=[])

    cand = cand[np.argsort(e[cand])]
    vel = tracked_velocities(model, lat, k0, cand, delta_k=delta_k)
    levels = group_levels(
        e[cand], s[cand], p[cand], vel["v"], tol=level_tol
    )
    return dict(
        k=k0,
        states=dict(
            E=e[cand].copy(),
            S=s[cand].copy(),
            P=p[cand].copy(),
            v=vel["v"],
            S_minus=vel["S_minus"],
            S_plus=vel["S_plus"],
        ),
        levels=levels,
    )


def _bin_site_values(y, values, nbins=101):
    """Bin site-resolved values on a uniform grid over the ribbon width."""
    edges = np.linspace(y.min(), y.max(), nbins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    idx = np.clip(np.digitize(y, edges) - 1, 0, nbins - 2)
    out = np.zeros(nbins - 1)
    np.add.at(out, idx, values)
    return centers, out


def spin_density_profile(
    model,
    lat,
    k0,
    target_energy,
    interface_centers,
    half_width=1.0,
    e_max=0.55,
    p_min=0.35,
    spin_sign=None,
    nbins=101,
):
    """
    Spin-resolved density profile of the interface state closest to
    target_energy at k0.

    Returns dict(centers, total, up, down, sz, E, S, P).  total
    integrates to one; sz(y) = up(y) - down(y) integrates to <s_z>.
    """
    solver = make_solver(model)
    _, y, _, up_mask = site_data(model, lat)
    mask = interface_mask(y, interface_centers, half_width)

    solver.set_wave_vector([k0, 0.0])
    energies = solver.eigenvalues.copy()
    vec = solver.eigenvectors.copy()
    weight = np.sum(np.abs(vec[mask, :]) ** 2, axis=0)
    spin = _state_spin(vec, up_mask)

    cand = np.where((np.abs(energies) < e_max) & (weight >= p_min))[0]
    if spin_sign is not None and len(cand):
        cand = cand[np.sign(spin[cand]) == np.sign(spin_sign)]
    if len(cand) == 0:
        raise RuntimeError("no interface state found for spin profile")

    idx = cand[np.argmin(np.abs(energies[cand] - target_energy))]
    psi = np.abs(vec[:, idx]) ** 2

    centers, total = _bin_site_values(y, psi, nbins)
    _, up_b = _bin_site_values(y, psi * up_mask, nbins)
    _, down_b = _bin_site_values(y, psi * ~up_mask, nbins)

    total = gaussian_filter1d(total, 1.0, mode="nearest")
    up_b = gaussian_filter1d(up_b, 1.0, mode="nearest")
    down_b = gaussian_filter1d(down_b, 1.0, mode="nearest")

    norm = total.sum()
    dy = centers[1] - centers[0]
    total = total / norm / dy
    up_b = up_b / norm / dy
    down_b = down_b / norm / dy

    return dict(
        centers=centers,
        total=total,
        up=up_b,
        down=down_b,
        sz=up_b - down_b,
        E=float(energies[idx]),
        S=float(spin[idx]),
        P=float(weight[idx]),
    )
