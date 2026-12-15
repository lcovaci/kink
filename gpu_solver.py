"""
Batched GPU eigensolver for pybinding models (PyTorch, complex128).

The model Hamiltonian for a chunk of k-points is assembled on the CPU with
pybinding, converted to dense complex128, stacked into a batch, moved to
the GPU and diagonalized with batched ``torch.linalg.eigh``.  Several
batches are processed sequentially and, optionally, spread over more
than one GPU.

Example
-------
    solver = GPUBatchSolver(model, batch_size=32)
    for ks_batch, evals, evecs in solver.iter_batches(ks):
        # evals: (batch, n_sites), evecs: (batch, n_sites, n_sites), on GPU
        P_kink = mask_weights(evecs, kink_mask_torch)
        S = spin_expectation(evecs, up_mask_torch)

``evecs[..., :, i]`` is the eigenvector of the i-th eigenvalue.
"""

import numpy as np


def _torch():
    import torch
    return torch


class GPUBatchSolver:
    """Batched dense GPU diagonalization of pybinding k-point Hamiltonians."""

    def __init__(self, model, batch_size=32, devices=None):
        torch = _torch()
        self.torch = torch
        self.model = model
        self.batch_size = int(batch_size)
        if devices is None:
            if torch.cuda.is_available():
                # pick the GPU with the most free memory
                best = max(
                    range(torch.cuda.device_count()),
                    key=lambda i: torch.cuda.mem_get_info(i)[0],
                )
                devices = [f"cuda:{best}"]
            else:
                devices = ["cpu"]
        self.devices = list(devices)

    def _assemble_batch(self, ks):
        """Dense complex128 Hamiltonians for a chunk of k-points (CPU)."""
        mats = []
        for k in ks:
            self.model.set_wave_vector([float(k[0]), float(k[1])])
            h = self.model.hamiltonian
            if hasattr(h, "todense"):
                h = h.todense()
            mats.append(np.asarray(h, dtype=np.complex128))
        return np.stack(mats)

    def iter_batches(self, ks):
        """Yield (ks_batch, evals, evecs) for each batch.

        ``ks`` is (n_k,) for k along a1 with ky=0, or (n_k, 2) for general
        two-dimensional k-points.  ``evals`` and ``evecs`` are torch tensors
        on the device used for that batch.
        """
        torch = self.torch
        ks = np.asarray(ks, dtype=float)
        if ks.ndim == 1:
            ks = np.column_stack([ks, np.zeros_like(ks)])
        n_batches = (len(ks) + self.batch_size - 1) // self.batch_size
        for b in range(n_batches):
            chunk = ks[b * self.batch_size:(b + 1) * self.batch_size]
            h = self._assemble_batch(chunk)
            device = self.devices[b % len(self.devices)]
            hb = torch.from_numpy(h).to(device, non_blocking=True)
            evals, evecs = torch.linalg.eigh(hb)
            yield chunk, evals, evecs

    def solve(self, ks):
        """Return (k, evals, evecs) as numpy arrays on the CPU.

        Intended for small sets of k-points; for large scans use
        ``iter_batches`` and reduce observables on the GPU to avoid
        transferring the full eigenvectors.
        """
        k_list, e_list, v_list = [], [], []
        for chunk, evals, evecs in self.iter_batches(ks):
            k_list.append(chunk)
            e_list.append(evals.cpu().numpy())
            v_list.append(evecs.cpu().numpy())
        return (
            np.concatenate(k_list, axis=0),
            np.concatenate(e_list, axis=0),
            np.concatenate(v_list, axis=0),
        )


def mask_weights(evecs, mask):
    """Sum |psi|^2 over sites in ``mask``.

    evecs: torch tensor (..., n_sites, n_states); mask: bool tensor
    (n_sites,) on the same device.  Returns (..., n_states).
    """
    w = evecs.abs() ** 2
    m = mask.to(w.dtype)
    shape = (1,) * (evecs.dim() - 2) + (mask.numel(), 1)
    return (w * m.reshape(shape)).sum(dim=-2)


def spin_expectation(evecs, up_mask):
    """<s_z> = sum_up |psi|^2 - sum_down |psi|^2 for each state."""
    return mask_weights(evecs, up_mask) - mask_weights(evecs, ~up_mask)
