"""
Test and benchmark the batched Torch GPU solver against the CPU
double-precision solver.

Outputs a short report to stdout (no files are written).
"""

import time

import numpy as np
import torch

import blg_ribbon_model as blg
from gpu_solver import GPUBatchSolver, mask_weights, spin_expectation

DEVICE = "cuda:1"   # GPU 0 is partly used; GPU 1 is free
BATCH = 32


def main():
    params = dict(blg.PARAMS)
    params["lam_sv"] = 0.5e-3
    params["lam_R"] = 0.1e-3
    model0, _ = blg.build_model(n_chains=100)
    ymin, ymax = model0.system.y.min(), model0.system.y.max()
    y0 = 0.5 * (ymin + ymax)
    kc = 2.0 * np.pi / (3.0 * blg.A)

    model, lat = blg.build_model(
        n_chains=100,
        mass_profile=blg.single_kink(0.1, 0.15, y0=y0),
        params=params,
        edge_potential=0.4,
    )
    names, y, layer, up = blg.site_data(model, lat)
    kink = np.abs(y - y0) < 2.0
    up_t = torch.tensor(up, device=DEVICE)
    kink_t = torch.tensor(kink, device=DEVICE)

    # ---- accuracy check at a few k-points around K
    ks = kc + np.linspace(-0.02, 0.02, 8)
    gpu = GPUBatchSolver(model, batch_size=8, devices=[DEVICE])
    _, e_gpu, v_gpu = gpu.solve(ks)
    cpu = blg.make_solver(model)
    de = 0.0
    ds = 0.0
    for i, k in enumerate(ks):
        cpu.set_wave_vector([k, 0.0])
        e_cpu = cpu.eigenvalues
        v_cpu = cpu.eigenvectors
        de = max(de, float(np.max(np.abs(e_gpu[i] - e_cpu))))
        s_cpu = (np.sum(np.abs(v_cpu[up, :]) ** 2, axis=0)
                 - np.sum(np.abs(v_cpu[~up, :]) ** 2, axis=0))
        s_gpu = (spin_expectation(
            torch.from_numpy(v_gpu[i]).to(DEVICE), up_t
        ).cpu().numpy())
        ds = max(ds, float(np.max(np.abs(s_gpu - s_cpu))))
    print(f"accuracy ({len(ks)} k-points): max |dE| = {de:.2e} eV, "
          f"max |d<s_z>| = {ds:.2e}")

    # ---- GPU benchmark: 64 k-points, 100 chains
    ks64 = np.linspace(kc - 0.3, kc + 0.3, 64)
    gpu = GPUBatchSolver(model, batch_size=BATCH, devices=[DEVICE])
    # warmup
    for _ in gpu.iter_batches(ks64[:4]):
        pass
    torch.cuda.synchronize()
    t0 = time.time()
    n_tot = 0
    for chunk, ev, evec in gpu.iter_batches(ks64):
        n_tot += len(chunk)
        # reductions kept on GPU
        _ = mask_weights(evec, kink_t)
        _ = spin_expectation(evec, up_t)
    torch.cuda.synchronize()
    t_gpu = time.time() - t0
    print(f"GPU: 100 chains, {n_tot} k-points, batch={BATCH}: "
          f"{t_gpu:.2f} s  ({t_gpu/n_tot:.3f} s/k)")

    # ---- CPU benchmark: dense scipy on 8 k-points (extrapolate)
    cpu = blg.make_solver(model)
    t0 = time.time()
    for k in ks64[:8]:
        cpu.set_wave_vector([k, 0.0])
    t_cpu = (time.time() - t0) * (n_tot / 8.0)
    print(f"CPU double solver extrapolated to {n_tot} k-points: "
          f"{t_cpu:.1f} s  ({t_cpu/n_tot:.3f} s/k)")

    # ---- 150 chains quick benchmark
    model0b, _ = blg.build_model(n_chains=150)
    y0b = 0.5 * (model0b.system.y.min() + model0b.system.y.max())
    modelb, latb = blg.build_model(
        n_chains=150,
        mass_profile=blg.single_kink(0.1, 0.15, y0=y0b),
        params=params,
        edge_potential=0.4,
    )
    gpub = GPUBatchSolver(modelb, batch_size=16, devices=[DEVICE])
    ksb = np.linspace(kc - 0.1, kc + 0.1, 16)
    for _ in gpub.iter_batches(ksb[:2]):
        pass
    torch.cuda.synchronize()
    t0 = time.time()
    for chunk, ev, evec in gpub.iter_batches(ksb):
        pass
    torch.cuda.synchronize()
    t = time.time() - t0
    print(f"GPU: 150 chains, 16 k-points, batch=16: {t:.2f} s "
          f"({t/16:.3f} s/k)")


if __name__ == "__main__":
    main()
