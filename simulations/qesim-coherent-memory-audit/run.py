#!/usr/bin/env python3
r"""Executable Witness for OQ-008 & OQ-010: Coherent-Memory Separations in QESIM.

Probes two open questions registered in ``research/OPEN_QUESTIONS.md``:
  - OQ-008 ([CONJECTURE]): Even when variational dynamics fall inside QESIM
    (polynomial DLA g ~= so(2n)), learning unknown initial quantum-data
    perturbations via 2-copy coherent Bell measurements achieves O(n) copy
    complexity vs. Omega(2^n) collapse for 1-copy Clifford/Pauli shadows and
    shadow-fed g-sim under identical StateOracle copy budgets.
  - OQ-010 ([CONJECTURE]): For pure (or isospectral) embeddings evolved under
    unknown exponential-DLA unitaries U(theta), the single-input 2-copy SWAP test
    yields Tr[SWAP (U rho(x) U^dag)^{otimes 2}] = 1.0 identically across all x
    and 0.0 nats of SWAP-outcome mutual information (while k_mem > 2 remains
    [CONJECTURE]).

All mutual-information and divergence quantities use natural logarithms (nats).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Basic gates and Pauli algebra utilities
# ---------------------------------------------------------------------------
PAULI_I = np.eye(2, dtype=np.complex128)
PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

# Single-qubit Pauli product phase i^{phi[a, b]} for code = (x << 1) | z:
# 0 = I(0,0), 1 = Z(0,1), 2 = X(1,0), 3 = Y(1,1)
_PHI_TABLE = (
    (0, 0, 0, 0),
    (0, 0, 1, 3),
    (0, 3, 0, 1),
    (0, 1, 3, 0),
)

# 2-qubit chunked phase table for fast stabilizer sign expansion (handles odd n too)
_PHI_2Q_LIST = [0] * 256
for _u4 in range(16):
    _ux2, _uz2 = _u4 >> 2, _u4 & 3
    for _v4 in range(16):
        _vx2, _vz2 = _v4 >> 2, _v4 & 3
        _p0 = _PHI_TABLE[((_ux2 & 1) << 1) | (_uz2 & 1)][((_vx2 & 1) << 1) | (_vz2 & 1)]
        _p1 = _PHI_TABLE[(((_ux2 >> 1) & 1) << 1) | ((_uz2 >> 1) & 1)][(((_vx2 >> 1) & 1) << 1) | ((_vz2 >> 1) & 1)]
        _PHI_2Q_LIST[(_u4 << 4) | _v4] = _p0 + _p1

_POPCOUNT_CACHE: dict[int, np.ndarray] = {}


def _popcount_table(d: int) -> np.ndarray:
    """Cached popcount array for integers 0 .. d-1."""
    if d not in _POPCOUNT_CACHE:
        _POPCOUNT_CACHE[d] = np.array([k.bit_count() for k in range(d)], dtype=np.int64)
    return _POPCOUNT_CACHE[d]


def fwht_last(arr: np.ndarray) -> np.ndarray:
    """Unnormalized Fast Walsh-Hadamard Transform along the last axis."""
    out = np.array(arr, copy=True)
    m = out.shape[-1]
    h = 1
    while h < m:
        out = out.reshape(*out.shape[:-1], m // (2 * h), 2, h)
        a = out[..., 0, :].copy()
        b = out[..., 1, :].copy()
        out[..., 0, :] = a + b
        out[..., 1, :] = a - b
        out = out.reshape(*out.shape[:-3], m)
        h *= 2
    return out


def pauli_matrix_from_xz(px: int, pz: int, n: int) -> np.ndarray:
    """Build dense 2^n x 2^n Hermitian Pauli matrix P(px, pz) (qubit 0 = MSB)."""
    mats = {(0, 0): PAULI_I, (1, 0): PAULI_X, (0, 1): PAULI_Z, (1, 1): PAULI_Y}
    op = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for j in range(n):
        shift = n - 1 - j
        op = np.kron(op, mats[((px >> shift) & 1, (pz >> shift) & 1)])
    return op


def pauli_expectations_all(rho: np.ndarray) -> np.ndarray:
    """Return exact Tr[P(x, z) rho] array of shape (2^n, 2^n) indexed by [x, z]."""
    d = rho.shape[0]
    c = np.arange(d, dtype=np.int64)
    x = np.arange(d, dtype=np.int64)[:, None]
    v = rho[c[None, :], c[None, :] ^ x]
    w = fwht_last(v)
    pc_table = _popcount_table(d)
    pc = pc_table[x & c[None, :]]
    phases = (1j) ** (pc & 3)
    return np.real(phases * w)


def bell_probabilities_wht(exp_xz: np.ndarray) -> np.ndarray:
    """Exact 2-copy Bell measurement distribution Pr[a, b] of shape (2^n, 2^n).

    Uses the exact identity:
      Pr[a, b] = (1 / 4^n) sum_{x, z} (-1)^{n_Y(x,z) + x.a + z.b} Tr[P(x,z) rho]^2.
    """
    d = exp_xz.shape[0]
    pc_table = _popcount_table(d)
    x = np.arange(d, dtype=np.int64)[:, None]
    z = np.arange(d, dtype=np.int64)[None, :]
    sign_y = np.where((pc_table[x & z] & 1) == 1, -1.0, 1.0)
    signed_sq = sign_y * (exp_xz ** 2)
    probs = np.real(fwht_last(fwht_last(signed_sq).T).T) / float(d * d)
    # Guard tiny floating-point negatives around 0
    probs = np.clip(probs, 0.0, None)
    probs /= float(np.sum(probs))
    return probs


def bell_estimators_from_hist(hist_ab: np.ndarray) -> np.ndarray:
    """Exact unbiased estimator of Tr[P(x, z) rho]^2 for all (x, z) from Bell histogram."""
    d = hist_ab.shape[0]
    pc_table = _popcount_table(d)
    x = np.arange(d, dtype=np.int64)[:, None]
    z = np.arange(d, dtype=np.int64)[None, :]
    sign_y = np.where((pc_table[x & z] & 1) == 1, -1.0, 1.0)
    wht = np.real(fwht_last(fwht_last(hist_ab).T).T)
    return sign_y * wht


def so2n_pauli_basis(n: int) -> list[tuple[int, int]]:
    """Return the n(2n - 1) Majorana-bilinear Pauli strings spanning i*so(2n)."""
    basis: list[tuple[int, int]] = []
    for j in range(n):
        basis.append((0, 1 << (n - 1 - j)))
    for j in range(n):
        for k in range(j + 1, n):
            mid_z = 0
            for m in range(j + 1, k):
                mid_z |= 1 << (n - 1 - m)
            bit_j = 1 << (n - 1 - j)
            bit_k = 1 << (n - 1 - k)
            for ax_j, az_j in ((1, 0), (1, 1)):
                for bx_k, bz_k in ((1, 0), (1, 1)):
                    px = (ax_j * bit_j) | (bx_k * bit_k)
                    pz = mid_z | (az_j * bit_j) | (bz_k * bit_k)
                    basis.append((px, pz))
    return basis


# ---------------------------------------------------------------------------
# Circuit kernels: Model A (QESIM so(2n)) and Model B (Exp-DLA HEA)
# ---------------------------------------------------------------------------
def _model_b_pairs(n: int) -> list[tuple[int, int]]:
    pairs = [(j, j + 1) for j in range(0, n - 1, 2)]
    pairs += [(j, j + 1) for j in range(1, n - 1, 2)]
    if n > 2:
        pairs.append((n - 1, 0))
    return pairs


def num_params_model_a(n: int, depth: int) -> int:
    return (2 * n - 1) * depth


def num_params_model_b(n: int, depth: int) -> int:
    return 2 * n * depth


def _apply_ry_batch(psi: np.ndarray, theta: float, q: int, n: int) -> None:
    m = psi.shape[0]
    view = psi.reshape(m, 1 << q, 2, 1 << (n - q - 1))
    p0 = view[:, :, 0, :].copy()
    p1 = view[:, :, 1, :]
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    view[:, :, 0, :] = c * p0 - s * p1
    view[:, :, 1, :] = s * p0 + c * p1


def _apply_rz_batch(psi: np.ndarray, theta: float, q: int, n: int) -> None:
    m = psi.shape[0]
    view = psi.reshape(m, 1 << q, 2, 1 << (n - q - 1))
    view[:, :, 0, :] *= np.exp(-0.5j * theta)
    view[:, :, 1, :] *= np.exp(0.5j * theta)


def _apply_rxx_batch(psi: np.ndarray, phi: float, q1: int, n: int) -> None:
    m = psi.shape[0]
    view = psi.reshape(m, 1 << q1, 4, 1 << (n - q1 - 2))
    c = math.cos(0.5 * phi)
    s = -1.0j * math.sin(0.5 * phi)
    v0 = view[:, :, 0, :].copy()
    v1 = view[:, :, 1, :].copy()
    v2 = view[:, :, 2, :].copy()
    v3 = view[:, :, 3, :].copy()
    view[:, :, 0, :] = c * v0 + s * v3
    view[:, :, 1, :] = c * v1 + s * v2
    view[:, :, 2, :] = s * v1 + c * v2
    view[:, :, 3, :] = s * v0 + c * v3


def _apply_cz_batch(psi: np.ndarray, q1: int, q2: int, n: int) -> None:
    if q1 > q2:
        q1, q2 = q2, q1
    m = psi.shape[0]
    view = psi.reshape(m, 1 << q1, 2, 1 << (q2 - q1 - 1), 2, 1 << (n - q2 - 1))
    view[:, :, 1, :, 1, :] *= -1.0


def encode_statevector(x: np.ndarray) -> np.ndarray:
    """Product R_Y(x_j)|0>^n statevector (qubit 0 = MSB)."""
    n = len(x)
    psi = np.array([1.0 + 0.0j], dtype=np.complex128)
    for j in range(n):
        c = math.cos(0.5 * float(x[j]))
        s = math.sin(0.5 * float(x[j]))
        psi = np.kron(psi, np.array([c, s], dtype=np.complex128))
    return psi


def model_a_unitary(theta: np.ndarray, n: int, depth: int = 2) -> np.ndarray:
    """Exact 2^n x 2^n unitary matrix for ModelA_polyDLA (g ~= so(2n))."""
    d = 1 << n
    # Columns of U are basis states evolved along axis 1 -> transpose at end
    psi = np.eye(d, dtype=np.complex128)
    idx = 0
    for _ in range(depth):
        for j in range(n):
            _apply_rz_batch(psi, float(theta[idx]), j, n)
            idx += 1
        for j in range(n - 1):
            _apply_rxx_batch(psi, float(theta[idx]), j, n)
            idx += 1
    return psi.T


def model_b_unitary(theta: np.ndarray, n: int, depth: int) -> np.ndarray:
    """Exact 2^n x 2^n unitary matrix for ModelB_HEA (g = su(2^n))."""
    d = 1 << n
    psi = np.eye(d, dtype=np.complex128)
    pairs = _model_b_pairs(n)
    idx = 0
    for _ in range(depth):
        for j in range(n):
            _apply_ry_batch(psi, float(theta[idx]), j, n)
            idx += 1
        for j in range(n):
            _apply_rz_batch(psi, float(theta[idx]), j, n)
            idx += 1
        for q1, q2 in pairs:
            _apply_cz_batch(psi, q1, q2, n)
    return psi.T


def run_model_b_sv(x: np.ndarray, theta: np.ndarray, depth: int) -> np.ndarray:
    """Apply ModelB_HEA directly to encoded |psi(x)>."""
    n = len(x)
    psi = encode_statevector(x)[None, :]
    pairs = _model_b_pairs(n)
    idx = 0
    for _ in range(depth):
        for j in range(n):
            _apply_ry_batch(psi, float(theta[idx]), j, n)
            idx += 1
        for j in range(n):
            _apply_rz_batch(psi, float(theta[idx]), j, n)
            idx += 1
        for q1, q2 in pairs:
            _apply_cz_batch(psi, q1, q2, n)
    return psi[0]


def adjoint_matrix_so2n(U: np.ndarray, basis_xz: list[tuple[int, int]], n: int) -> np.ndarray:
    """Compute D x D orthogonal adjoint matrix U_Ad[alpha, beta] = Tr[B_alpha U B_beta U^dag] / 2^n."""
    dim = len(basis_xz)
    inv_d = 1.0 / float(1 << n)
    u_ad = np.zeros((dim, dim), dtype=np.float64)
    u_dag = U.conj().T
    xs = np.array([b[0] for b in basis_xz], dtype=np.int64)
    zs = np.array([b[1] for b in basis_xz], dtype=np.int64)
    for beta, (px, pz) in enumerate(basis_xz):
        b_mat = pauli_matrix_from_xz(px, pz, n)
        evolved = U @ b_mat @ u_dag
        exp_xz = pauli_expectations_all(evolved)
        u_ad[:, beta] = exp_xz[xs, zs] * inv_d
    return u_ad


def model_a_adjoint_fast(theta: np.ndarray, n: int, depth: int = 2) -> np.ndarray:
    """Exact O(n^3) Majorana SO(2n) adjoint matrix for ModelA_polyDLA matching so2n_pauli_basis(n)."""
    pair_list: list[tuple[int, int]] = []
    signs_list: list[float] = []
    for j in range(n):
        pair_list.append((2 * j, 2 * j + 1))
        signs_list.append(-1.0)
    for j in range(n):
        for k in range(j + 1, n):
            pair_list.append((2 * j + 1, 2 * k))
            signs_list.append(-1.0)
            pair_list.append((2 * j + 1, 2 * k + 1))
            signs_list.append(-1.0)
            pair_list.append((2 * j, 2 * k))
            signs_list.append(1.0)
            pair_list.append((2 * j, 2 * k + 1))
            signs_list.append(1.0)

    signs = np.array(signs_list, dtype=np.float64)
    a_idx = np.array([p[0] for p in pair_list], dtype=np.int64)
    b_idx = np.array([p[1] for p in pair_list], dtype=np.int64)

    r_mat = np.eye(2 * n, dtype=np.float64)
    idx = 0
    for _ in range(depth):
        for j in range(n):
            th = float(theta[idx])
            idx += 1
            c, s = math.cos(th), math.sin(th)
            r0 = r_mat[2 * j].copy()
            r1 = r_mat[2 * j + 1].copy()
            r_mat[2 * j] = c * r0 - s * r1
            r_mat[2 * j + 1] = s * r0 + c * r1
        for j in range(n - 1):
            ph = float(theta[idx])
            idx += 1
            c, s = math.cos(ph), math.sin(ph)
            r0 = r_mat[2 * j + 1].copy()
            r1 = r_mat[2 * j + 2].copy()
            r_mat[2 * j + 1] = c * r0 - s * r1
            r_mat[2 * j + 2] = s * r0 + c * r1

    u_ad = (
        r_mat[a_idx[:, None], a_idx[None, :]] * r_mat[b_idx[:, None], b_idx[None, :]]
        - r_mat[b_idx[:, None], a_idx[None, :]] * r_mat[a_idx[:, None], b_idx[None, :]]
    ) * (signs[:, None] * signs[None, :])
    return u_ad


# ---------------------------------------------------------------------------
# Fast Global Clifford Cl(2^n) Stabilizer-Basis Sampler
# ---------------------------------------------------------------------------
def _pauli_product_sign(u_idx: int, v_idx: int, n: int) -> int:
    ux, uz = u_idx >> n, u_idx & ((1 << n) - 1)
    vx, vz = v_idx >> n, v_idx & ((1 << n) - 1)
    phase = 0
    for j in range(n):
        a = (((ux >> j) & 1) << 1) | ((uz >> j) & 1)
        b = (((vx >> j) & 1) << 1) | ((vz >> j) & 1)
        phase += _PHI_TABLE[a][b]
    return -1 if ((phase >> 1) & 1) else 1


def _sample_stabilizer_batch(n: int, n_shots: int, py_rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``n_shots`` uniform n-qubit stabilizer bases (idxs: (n_shots, 2^n), eps: (n_shots, 2^n))."""
    d = 1 << n
    bits = 2 * n
    mask_n = d - 1
    all_idxs = np.empty((n_shots, d), dtype=np.int64)
    all_eps = np.empty((n_shots, d), dtype=np.int64)
    shifts = list(range(0, n, 2))

    for shot in range(n_shots):
        vs: list[int] = []
        ws: list[int] = []
        for j in range(n):
            while True:
                u = py_rng.getrandbits(bits)
                ux, uz = u >> n, u & mask_n
                for a in range(j):
                    wa = ws[a]
                    if ((ux & (wa & mask_n)) ^ (uz & (wa >> n))).bit_count() & 1:
                        u ^= vs[a]
                        ux, uz = u >> n, u & mask_n
                    va = vs[a]
                    if ((ux & (va & mask_n)) ^ (uz & (va >> n))).bit_count() & 1:
                        u ^= wa
                        ux, uz = u >> n, u & mask_n
                if u:
                    vs.append(u)
                    break
            if j < n - 1:
                vj = vs[j]
                vx, vz = vj >> n, vj & mask_n
                while True:
                    z = py_rng.getrandbits(bits)
                    zx, zz = z >> n, z & mask_n
                    for a in range(j):
                        wa = ws[a]
                        if ((zx & (wa & mask_n)) ^ (zz & (wa >> n))).bit_count() & 1:
                            z ^= vs[a]
                            zx, zz = z >> n, z & mask_n
                        va = vs[a]
                        if ((zx & (va & mask_n)) ^ (zz & (va >> n))).bit_count() & 1:
                            z ^= wa
                            zx, zz = z >> n, z & mask_n
                    if ((vx & zz) ^ (vz & zx)).bit_count() & 1:
                        ws.append(z)
                        break

        idxs = [0]
        eps = [1]
        for v in vs:
            vx, vz = v >> n, v & mask_n
            v_chunks = [((((vx >> s) & 3) << 2) | ((vz >> s) & 3)) for s in shifts]
            cur_len = len(idxs)
            for k in range(cur_len):
                idx_k = idxs[k]
                ux, uz = idx_k >> n, idx_k & mask_n
                phase = 0
                for ci, s in enumerate(shifts):
                    u4 = (((ux >> s) & 3) << 2) | ((uz >> s) & 3)
                    phase += _PHI_2Q_LIST[(u4 << 4) | v_chunks[ci]]
                idxs.append(idx_k ^ v)
                eps.append(-eps[k] if ((phase >> 1) & 1) else eps[k])
        all_idxs[shot] = idxs
        all_eps[shot] = eps

    return all_idxs, all_eps


def sample_stabilizer_group_with_signs(n: int, py_rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Sample one uniformly random n-qubit stabilizer basis (maximal isotropic subgroup + signs)."""
    idxs, eps = _sample_stabilizer_batch(n, 1, py_rng)
    return idxs[0], eps[0]


# ---------------------------------------------------------------------------
# Strict Copy-Budget-Enforcing StateOracle
# ---------------------------------------------------------------------------
class StateOracle:
    """Hidden-state oracle enforcing strict quantum copy-budget conservation.

    Both coherent multi-copy learners and single-copy shadow learners must
    acquire state copies solely through ``consume(k)`` or the oracle's
    measurement primitives, raising ``RuntimeError`` if total copies exceed
    ``budget``.
    """

    def __init__(self, rho: np.ndarray, budget: int) -> None:
        if budget <= 0:
            raise ValueError(f"StateOracle budget must be positive, got {budget}.")
        self._rho = np.array(rho, dtype=np.complex128, copy=True)
        self._d = int(self._rho.shape[0])
        self._n = self._d.bit_length() - 1
        if (1 << self._n) != self._d:
            raise ValueError(f"State dimension must be a power of 2, got {self._d}.")
        self._budget = int(budget)
        self._used = 0
        self._exp_xz_cache: np.ndarray | None = None

    @property
    def n_qubits(self) -> int:
        return self._n

    @property
    def budget(self) -> int:
        return self._budget

    @property
    def used_copies(self) -> int:
        return self._used

    @property
    def remaining(self) -> int:
        return self._budget - self._used

    def consume(self, k: int) -> None:
        """Reserve ``k`` copies; raises RuntimeError if budget would be exceeded."""
        k_int = int(k)
        if k_int <= 0:
            raise ValueError(f"Copy count k must be positive, got {k_int}.")
        if self._used + k_int > self._budget:
            raise RuntimeError(
                f"StateOracle copy budget exceeded: used={self._used}, "
                f"requested={k_int}, budget={self._budget}."
            )
        self._used += k_int

    def _effective_exp_xz(self, uncompute_unitary: np.ndarray | None) -> np.ndarray:
        if uncompute_unitary is None:
            if self._exp_xz_cache is None:
                self._exp_xz_cache = pauli_expectations_all(self._rho)
            return self._exp_xz_cache
        u_dag = uncompute_unitary.conj().T
        rho_eff = u_dag @ self._rho @ uncompute_unitary
        return pauli_expectations_all(rho_eff)

    def sample_bell_pairs(
        self,
        m_pairs: int,
        rng: np.random.Generator,
        *,
        uncompute_unitary: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Consume ``2 * m_pairs`` copies and return Bell-basis outcomes (a, b)."""
        self.consume(2 * int(m_pairs))
        exp_xz = self._effective_exp_xz(uncompute_unitary)
        probs = bell_probabilities_wht(exp_xz).ravel()
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0
        u = rng.random(int(m_pairs))
        outcomes = np.searchsorted(cdf, u, side="right")
        a_out = outcomes >> self._n
        b_out = outcomes & (self._d - 1)
        return a_out.astype(np.int64), b_out.astype(np.int64)

    def sample_local_pauli_shadows(
        self,
        n_shots: int,
        rng: np.random.Generator,
        *,
        uncompute_unitary: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Consume ``n_shots`` single copies via random Cl(2)^{otimes n} Pauli measurements."""
        self.consume(int(n_shots))
        n = self._n
        d = self._d
        exp_xz = self._effective_exp_xz(uncompute_unitary)

        # Sample bases in {1: X, 2: Z, 3: Y} -> bx, bz bitmasks
        basis_q = rng.integers(1, 4, size=(n_shots, n), dtype=np.int64)
        bx = np.zeros(n_shots, dtype=np.int64)
        bz = np.zeros(n_shots, dtype=np.int64)
        for j in range(n):
            bit = 1 << (n - 1 - j)
            bx |= np.where((basis_q[:, j] & 1) != 0, bit, 0)
            bz |= np.where((basis_q[:, j] & 2) != 0, bit, 0)

        # Exact vectorized Born probabilities via Pauli-basis WHT:
        # Pr[z | b] = (1/2^n) sum_u (-1)^{u.z} Tr[P(u & bx, u & bz) rho]
        u_mask = np.arange(d, dtype=np.int64)[None, :]
        f_vals = exp_xz[u_mask & bx[:, None], u_mask & bz[:, None]]  # (n_shots, d)
        probs = np.real(fwht_last(f_vals)) / float(d)
        probs = np.clip(probs, 0.0, None)
        probs /= np.sum(probs, axis=1, keepdims=True)
        cdfs = np.cumsum(probs, axis=1)
        cdfs[:, -1] = 1.0
        u_draws = rng.random((n_shots, 1))
        z_out = np.sum(cdfs < u_draws, axis=1, dtype=np.int64)

        return bx, bz, z_out

    def sample_global_clifford_shadows(
        self,
        n_shots: int,
        rng: np.random.Generator,
        py_rng: random.Random,
        *,
        uncompute_unitary: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Consume ``n_shots`` single copies via uniform global Cl(2^n) measurements."""
        self.consume(int(n_shots))
        exp_flat = self._effective_exp_xz(uncompute_unitary).ravel()
        n = self._n
        d = self._d
        idxs, eps = _sample_stabilizer_batch(n, int(n_shots), py_rng)
        f_vals = eps * exp_flat[idxs]  # (n_shots, d)
        probs = np.real(fwht_last(f_vals)) / float(d)
        probs = np.clip(probs, 0.0, None)
        probs /= np.sum(probs, axis=1, keepdims=True)
        cdfs = np.cumsum(probs, axis=1)
        cdfs[:, -1] = 1.0
        u_draws = rng.random((int(n_shots), 1))
        z_out = np.sum(cdfs < u_draws, axis=1, dtype=np.int64)
        return idxs, eps, z_out

    def sample_swap_test(self, m_pairs: int, rng: np.random.Generator) -> np.ndarray:
        """Consume ``2 * m_pairs`` copies and return ancilla outcomes in {0, 1}."""
        self.consume(2 * int(m_pairs))
        purity = float(np.real(np.trace(self._rho @ self._rho)))
        p0 = float(np.clip(0.5 * (1.0 + purity), 0.0, 1.0))
        return (rng.random(int(m_pairs)) >= p0).astype(np.int64)


# ---------------------------------------------------------------------------
# Learners for OQ-008 Pauli / QESIM / Majorana-Subspace Discrimination
# ---------------------------------------------------------------------------
def _compute_auc_roc(scores_h0: np.ndarray, scores_h1: np.ndarray) -> float:
    """Exact rank-based ROC AUC comparing H1 scores against H0 scores."""
    n0 = len(scores_h0)
    n1 = len(scores_h1)
    if n0 == 0 or n1 == 0:
        return 0.5
    diff = scores_h1[:, None] - scores_h0[None, :]
    wins = np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)
    return float(wins / float(n0 * n1))


def run_learner_bell_2copy(
    oracle: StateOracle,
    cand_x: np.ndarray,
    cand_z: np.ndarray,
    rng: np.random.Generator,
    *,
    uncompute_unitary: np.ndarray | None = None,
    tau_bell: float = 0.999,
) -> tuple[bool, float]:
    """2-copy coherent Bell learner consuming 2 * (budget // 2) copies."""
    n = oracle.n_qubits
    d = 1 << n
    m_pairs = oracle.budget // 2
    a_out, b_out = oracle.sample_bell_pairs(m_pairs, rng, uncompute_unitary=uncompute_unitary)
    hist = np.zeros((d, d), dtype=np.float64)
    np.add.at(hist, (a_out, b_out), 1.0 / float(m_pairs))
    mu2_est = bell_estimators_from_hist(hist)
    max_score = float(np.max(mu2_est[cand_x, cand_z]))
    return bool(max_score >= tau_bell), max_score


def local_pauli_basis_matches(
    cx: int | np.ndarray, cz: int | np.ndarray, bx: np.ndarray, bz: np.ndarray
) -> np.ndarray:
    """Match the measurement axes on the candidate's non-identity qubits."""
    support = cx | cz
    differing_axes = (cx ^ bx) | (cz ^ bz)
    return (support & differing_axes) == 0


def run_learner_local_pauli_1copy(
    oracle: StateOracle,
    cand_x: np.ndarray,
    cand_z: np.ndarray,
    rng: np.random.Generator,
    *,
    uncompute_unitary: np.ndarray | None = None,
    basis_x: np.ndarray | None = None,
    basis_z: np.ndarray | None = None,
    adjoint_mat: np.ndarray | None = None,
) -> dict[str, Any]:
    """1-copy Cl(2)^{otimes n} Pauli shadow learner (Bayes factor + g-sim / U-stat)."""
    n = oracle.n_qubits
    d = 1 << n
    n_shots = oracle.budget
    bx, bz, z_out = oracle.sample_local_pauli_shadows(
        n_shots, rng, uncompute_unitary=uncompute_unitary
    )
    pc_table = _popcount_table(d)
    pc_odd_u8 = (pc_table & 1).astype(np.uint8)

    cx_u = cand_x.astype(np.uint16, copy=False)
    cz_u = cand_z.astype(np.uint16, copy=False)
    bx_u = bx.astype(np.uint16, copy=False)
    bz_u = bz.astype(np.uint16, copy=False)
    z_u = z_out.astype(np.uint16, copy=False)

    # 1. Exact Neyman-Pearson Bayes factor over candidate set
    compat_all = local_pauli_basis_matches(cx_u[:, None], cz_u[:, None], bx_u[None, :], bz_u[None, :])
    supp_all = cx_u | cz_u
    par_odd = pc_odd_u8[supp_all[:, None] & z_u[None, :]]  # 0 -> +1, 1 -> -1
    n_hit = np.sum(compat_all, axis=1)
    pos_hit = np.sum(compat_all & (par_odd == 0), axis=1)
    neg_hit = n_hit - pos_hit
    log_terms_pos = np.where(neg_hit == 0, n_hit * math.log(2.0), -1e9)
    log_terms_neg = np.where(pos_hit == 0, n_hit * math.log(2.0), -1e9)
    all_logs = np.concatenate([log_terms_pos, log_terms_neg])
    max_log = float(np.max(all_logs))
    mean_bf = math.exp(max_log) * float(np.mean(np.exp(all_logs - max_log)))
    bayes_pred = bool(mean_bf >= 1.0)

    # 2. Shadow expectation vector & shadow-fed g-sim z_max
    if basis_x is not None and basis_z is not None and adjoint_mat is not None:
        compat_b = local_pauli_basis_matches(
            basis_x[:, None], basis_z[:, None], bx[None, :], bz[None, :]
        )
        supp_b = basis_x | basis_z
        wt_b = pc_table[supp_b]
        sign_b = np.where((pc_table[supp_b[:, None] & z_out[None, :]] & 1) == 1, -1.0, 1.0)
        scale_b = (3.0 ** wt_b)[:, None]
        y_mat = np.where(compat_b, scale_b * sign_b, 0.0)  # (D, N_shots)
        e_t_hat = np.mean(y_mat, axis=1)
        e_0_hat = adjoint_mat.T @ e_t_hat
        var_y = 3.0 ** wt_b
        var_0 = (adjoint_mat.T ** 2) @ var_y
        z_scores = math.sqrt(float(n_shots)) * np.abs(e_0_hat) / np.sqrt(np.maximum(var_0, 1e-12))
        gsim_score = float(np.max(z_scores))
        tau_z = math.sqrt(2.0 * math.log(2.0 * len(basis_x)))
        gsim_pred = bool(gsim_score >= tau_z)
    else:
        wt_c = pc_table[supp_all.astype(np.int64)]
        diff_c = np.abs(pos_hit.astype(np.float64) - neg_hit.astype(np.float64))
        z_c = diff_c * np.sqrt((3.0 ** wt_c) / float(n_shots))
        gsim_score = float(np.max(z_c))
        tau_z = math.sqrt(2.0 * math.log(2.0 * len(cand_x)))
        gsim_pred = bool(gsim_score >= tau_z)

    return {
        "bayes_pred": bayes_pred,
        "bayes_factor": mean_bf,
        "gsim_pred": gsim_pred,
        "gsim_score": gsim_score,
    }


def run_learner_global_clifford_1copy(
    oracle: StateOracle,
    cand_indices: np.ndarray,
    rng: np.random.Generator,
    py_rng: random.Random,
    *,
    uncompute_unitary: np.ndarray | None = None,
    basis_indices: np.ndarray | None = None,
    adjoint_mat: np.ndarray | None = None,
) -> dict[str, Any]:
    """1-copy global Cl(2^n) Clifford shadow learner (Bayes factor + shadow-fed g-sim)."""
    n = oracle.n_qubits
    d = 1 << n
    n_shots = oracle.budget
    idxs_all, eps_all, z_all = oracle.sample_global_clifford_shadows(
        n_shots, rng, py_rng, uncompute_unitary=uncompute_unitary
    )
    pc_table = _popcount_table(d)
    u_vec = np.arange(d, dtype=np.int64)

    # Vectorized accumulation over all (n_shots, d-1) non-identity Pauli outcomes
    par_all = np.where((pc_table[u_vec[None, :] & z_all[:, None]] & 1) == 1, -1, 1)
    signs_all = eps_all[:, 1:] * par_all[:, 1:]  # (n_shots, d-1)
    nz_idxs = idxs_all[:, 1:].ravel()
    nz_signs = signs_all.ravel()

    total_paulis = d * d
    n_hit_all = np.bincount(nz_idxs, minlength=total_paulis)
    pos_hit_all = np.bincount(nz_idxs, weights=(nz_signs == 1).astype(np.int64), minlength=total_paulis).astype(np.int64)
    shadow_sum_all = float(d + 1) * np.bincount(nz_idxs, weights=nz_signs.astype(np.float64), minlength=total_paulis)

    # 1. Exact Bayes factor on candidate set
    n_hit = n_hit_all[cand_indices]
    pos_hit = pos_hit_all[cand_indices]
    neg_hit = n_hit - pos_hit
    log_terms_pos = np.where(neg_hit == 0, n_hit * math.log(2.0), -1e9)
    log_terms_neg = np.where(pos_hit == 0, n_hit * math.log(2.0), -1e9)
    all_logs = np.concatenate([log_terms_pos, log_terms_neg])
    max_log = float(np.max(all_logs))
    mean_bf = math.exp(max_log) * float(np.mean(np.exp(all_logs - max_log)))
    bayes_pred = bool(mean_bf >= 1.0)

    # 2. Shadow-fed g-sim (or normalized shadow mean)
    sigma_cl = math.sqrt(float(d + 1))
    if basis_indices is not None and adjoint_mat is not None:
        e_t_hat = shadow_sum_all[basis_indices] / float(n_shots)
        e_0_hat = adjoint_mat.T @ e_t_hat
        z_scores = math.sqrt(float(n_shots)) * np.abs(e_0_hat) / sigma_cl
        gsim_score = float(np.max(z_scores))
        tau_z = math.sqrt(2.0 * math.log(2.0 * len(basis_indices)))
        gsim_pred = bool(gsim_score >= tau_z)
    else:
        e_hat = shadow_sum_all[cand_indices] / float(n_shots)
        z_scores = math.sqrt(float(n_shots)) * np.abs(e_hat) / sigma_cl
        gsim_score = float(np.max(z_scores))
        tau_z = math.sqrt(2.0 * math.log(2.0 * len(cand_indices)))
        gsim_pred = bool(gsim_score >= tau_z)

    return {
        "bayes_pred": bayes_pred,
        "bayes_factor": mean_bf,
        "gsim_pred": gsim_pred,
        "gsim_score": gsim_score,
    }


# ---------------------------------------------------------------------------
# Experiment 1: OQ-008 Separation Witness + Shadow Variance Scaling
# ---------------------------------------------------------------------------
def run_oq008_experiment(
    rng: np.random.Generator,
    py_rng: random.Random,
    *,
    quick: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run balanced 200-trial (40 in --quick) OQ-008 separation witness across variants."""
    n_list = [2, 4, 6]
    n_copies_list = [4, 16, 64, 256]
    variants = ["Pauli_raw", "QESIM_evolved", "Majorana_so2n_subspace"]
    n_trials = 40 if quick else 200

    sep_rows: list[dict[str, Any]] = []
    var_rows: list[dict[str, Any]] = []

    for n in n_list:
        d = 1 << n
        eye_d = np.eye(d, dtype=np.complex128)
        rho0_base = eye_d / float(d)

        # Full non-identity Pauli index set
        qx_grid, qz_grid = np.meshgrid(
            np.arange(d, dtype=np.int64), np.arange(d, dtype=np.int64), indexing="ij"
        )
        nonid_mask = (qx_grid | qz_grid) != 0
        full_x = qx_grid[nonid_mask]
        full_z = qz_grid[nonid_mask]
        full_idx = (full_x << n) | full_z

        # Majorana so(2n) basis
        so2n_pairs = so2n_pauli_basis(n)
        so2n_x = np.array([p[0] for p in so2n_pairs], dtype=np.int64)
        so2n_z = np.array([p[1] for p in so2n_pairs], dtype=np.int64)
        so2n_idx = (so2n_x << n) | so2n_z

        for variant in variants:
            if variant in ("Pauli_raw", "QESIM_evolved"):
                cand_x, cand_z, cand_idx = full_x, full_z, full_idx
            else:
                cand_x, cand_z, cand_idx = so2n_x, so2n_z, so2n_idx

            for n_copies in n_copies_list:
                bell_err_cnt = 0
                lp_bayes_err_cnt = 0
                lp_gsim_err_cnt = 0
                gc_bayes_err_cnt = 0
                gc_gsim_err_cnt = 0

                bell_h0: list[float] = []
                bell_h1: list[float] = []
                lp_gsim_h0: list[float] = []
                lp_gsim_h1: list[float] = []
                gc_gsim_h0: list[float] = []
                gc_gsim_h1: list[float] = []

                for trial in range(n_trials):
                    h1 = (trial % 2 == 1)
                    if h1:
                        pick = int(rng.integers(0, len(cand_x)))
                        px, pz = int(cand_x[pick]), int(cand_z[pick])
                        sgn = 1.0 if rng.random() < 0.5 else -1.0
                        p_mat = pauli_matrix_from_xz(px, pz, n)
                        rho_init = (eye_d + sgn * p_mat) / float(d)
                    else:
                        rho_init = rho0_base

                    if variant == "Pauli_raw":
                        rho_oracle = rho_init
                        u_qesim = None
                        u_ad = None
                        b_x, b_z, b_idx = None, None, None
                    else:
                        theta = rng.uniform(-math.pi, math.pi, size=num_params_model_a(n, depth=2))
                        u_qesim = model_a_unitary(theta, n, depth=2)
                        rho_oracle = u_qesim @ rho_init @ u_qesim.conj().T
                        if variant == "Majorana_so2n_subspace":
                            u_ad = model_a_adjoint_fast(theta, n, depth=2)
                            b_x, b_z, b_idx = so2n_x, so2n_z, so2n_idx
                        else:
                            u_ad = None
                            b_x, b_z, b_idx = None, None, None

                    # Learner 1: 2-copy Bell measurement (uncomputing known QESIM U_QESIM^dag)
                    oracle_bell = StateOracle(rho_oracle, budget=n_copies)
                    pred_bell, score_bell = run_learner_bell_2copy(
                        oracle_bell, cand_x, cand_z, rng, uncompute_unitary=u_qesim
                    )
                    if pred_bell != h1:
                        bell_err_cnt += 1
                    (bell_h1 if h1 else bell_h0).append(score_bell)

                    # Learner 2A: 1-copy local Pauli Cl(2)^{otimes n} shadows
                    # For QESIM_evolved: grant single-copy uncomputation; for Majorana_so2n_subspace:
                    # run shadow-fed g-sim on evolved state (no quantum uncomputation needed!)
                    oracle_lp = StateOracle(rho_oracle, budget=n_copies)
                    lp_uncomp = u_qesim if variant == "QESIM_evolved" else None
                    lp_res = run_learner_local_pauli_1copy(
                        oracle_lp,
                        cand_x,
                        cand_z,
                        rng,
                        uncompute_unitary=lp_uncomp,
                        basis_x=b_x,
                        basis_z=b_z,
                        adjoint_mat=u_ad,
                    )
                    if lp_res["bayes_pred"] != h1:
                        lp_bayes_err_cnt += 1
                    if lp_res["gsim_pred"] != h1:
                        lp_gsim_err_cnt += 1
                    (lp_gsim_h1 if h1 else lp_gsim_h0).append(lp_res["gsim_score"])

                    # Learner 2B: 1-copy global Clifford Cl(2^n) shadows
                    oracle_gc = StateOracle(rho_oracle, budget=n_copies)
                    gc_uncomp = u_qesim if variant == "QESIM_evolved" else None
                    gc_res = run_learner_global_clifford_1copy(
                        oracle_gc,
                        cand_idx,
                        rng,
                        py_rng,
                        uncompute_unitary=gc_uncomp,
                        basis_indices=b_idx,
                        adjoint_mat=u_ad,
                    )
                    if gc_res["bayes_pred"] != h1:
                        gc_bayes_err_cnt += 1
                    if gc_res["gsim_pred"] != h1:
                        gc_gsim_err_cnt += 1
                    (gc_gsim_h1 if h1 else gc_gsim_h0).append(gc_res["gsim_score"])

                lp_auc = _compute_auc_roc(np.array(lp_gsim_h0), np.array(lp_gsim_h1))
                gc_auc = _compute_auc_roc(np.array(gc_gsim_h0), np.array(gc_gsim_h1))

                sep_rows.append(
                    {
                        "variant": variant,
                        "n": n,
                        "hilbert_dim": d,
                        "num_candidates": int(len(cand_x)),
                        "N_copies": n_copies,
                        "n_trials": n_trials,
                        "bell_2copy_err": bell_err_cnt / float(n_trials),
                        "local_pauli_bayes_err": lp_bayes_err_cnt / float(n_trials),
                        "local_pauli_gsim_err": lp_gsim_err_cnt / float(n_trials),
                        "local_pauli_gsim_auc": lp_auc,
                        "global_clifford_bayes_err": gc_bayes_err_cnt / float(n_trials),
                        "global_clifford_gsim_err": gc_gsim_err_cnt / float(n_trials),
                        "global_clifford_gsim_auc": gc_auc,
                        "bell_mean_max_mu2_h0": float(np.mean(bell_h0)),
                        "bell_mean_max_mu2_h1": float(np.mean(bell_h1)),
                    }
                )

        # Single-copy shadow variance diagnostic across weights w in {1, ..., n}
        n_var_shots = 250 if quick else 1000
        # Measure maximally mixed state rho0_base to verify exact variance 3^w vs 2^n + 1
        oracle_lp_v = StateOracle(rho0_base, budget=n_var_shots)
        bx_v, bz_v, z_v = oracle_lp_v.sample_local_pauli_shadows(n_var_shots, rng)
        oracle_gc_v = StateOracle(rho0_base, budget=n_var_shots)
        idxs_v, eps_v, z_gc_v = oracle_gc_v.sample_global_clifford_shadows(n_var_shots, rng, py_rng)
        pc_table = _popcount_table(d)
        u_vec = np.arange(d, dtype=np.int64)

        for w in range(1, n + 1):
            # Pick a canonical weight-w Pauli: X^{\otimes w} \otimes I^{\otimes (n-w)}
            px_w = ((1 << w) - 1) << (n - w)
            pz_w = 0
            p_idx_w = px_w << n
            # Local Pauli single-shot values
            compat_w = local_pauli_basis_matches(px_w, pz_w, bx_v, bz_v)
            sign_w = np.where((pc_table[px_w & z_v] & 1) == 1, -1.0, 1.0)
            est_lp_w = np.where(compat_w, (3.0 ** w) * sign_w, 0.0)
            # Global Clifford single-shot values
            match_mask = idxs_v == p_idx_w
            has_match = np.any(match_mask, axis=1)
            pos_cols = np.argmax(match_mask, axis=1)
            par_gc = np.where((pc_table[u_vec[pos_cols] & z_gc_v] & 1) == 1, -1.0, 1.0)
            eps_gc = eps_v[np.arange(n_var_shots), pos_cols].astype(np.float64)
            est_gc_w = np.where(has_match, float(d + 1) * eps_gc * par_gc, 0.0)

            var_rows.append(
                {
                    "n": n,
                    "pauli_weight": w,
                    "n_shots": n_var_shots,
                    "local_pauli_emp_var": float(np.var(est_lp_w)),
                    "local_pauli_theory_var": float(3 ** w),
                    "global_clifford_emp_var": float(np.var(est_gc_w)),
                    "global_clifford_theory_var": float(d + 1),
                    "bell_2copy_pauli_sq_theory_var_h0": 1.0,
                }
            )

    return sep_rows, var_rows


# ---------------------------------------------------------------------------
# Experiment 2: OQ-010 Pure-State k_mem = 2 SWAP Invariance Check
# ---------------------------------------------------------------------------
def _haar_unitary(d: int, rng: np.random.Generator) -> np.ndarray:
    """Exact Haar-random U(d) matrix via QR decomposition (Mezzadri 2007)."""
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    phases = np.where(np.abs(diag) > 0.0, diag / np.abs(diag), 1.0 + 0.0j)
    return q * phases[None, :]


def _collision_i2_nats(states: list[np.ndarray]) -> float:
    """Exact pre-measurement I_2^{coll}(X:Q) in nats."""
    mean_rho = np.mean(np.stack(states, axis=0), axis=0)
    mean_purity = float(np.mean([np.real(np.trace(r @ r)) for r in states]))
    bar_purity = float(np.real(np.trace(mean_rho @ mean_rho)))
    return float(math.log(max(mean_purity / max(bar_purity, 1e-15), 1.0)))


def run_oq010_experiment(
    rng: np.random.Generator,
    *,
    quick: bool = False,
) -> list[dict[str, Any]]:
    """Verify OQ-010 k_mem = 2 SWAP invariance on pure states under unknown U(theta)."""
    n_list = [2, 4, 6]
    k_inputs = 10 if quick else 24
    m_unitaries = 4 if quick else 12
    n_swap_shots = 32

    rows: list[dict[str, Any]] = []

    for n in n_list:
        d = 1 << n
        depth_hea = 2 * n
        xs = rng.uniform(-math.pi, math.pi, size=(k_inputs, n))
        psi_enc = [encode_statevector(x) for x in xs]
        rho_enc = [np.outer(p, p.conj()) for p in psi_enc]
        i2_enc = _collision_i2_nats(rho_enc)

        ensembles: list[tuple[str, int]] = [("ModelB_HEA", m_unitaries)]
        if n in (2, 4):
            ensembles.append(("Haar_SU", max(2, m_unitaries // 2)))

        for ens_name, count in ensembles:
            max_dev_from_1 = 0.0
            mean_swap_exp = 0.0
            max_swap_mi = 0.0
            mean_pre_i2 = 0.0
            mean_sampled_swap = 0.0
            total_evals = 0

            for _ in range(count):
                if ens_name == "ModelB_HEA":
                    theta = rng.uniform(-math.pi, math.pi, size=num_params_model_b(n, depth_hea))
                    u_mat = model_b_unitary(theta, n, depth_hea)
                else:
                    u_mat = _haar_unitary(d, rng)
                u_dag = u_mat.conj().T

                evolved_rhos: list[np.ndarray] = []
                p0_list: list[float] = []
                for idx_x, p0 in enumerate(psi_enc):
                    psi_out = u_mat @ p0
                    rho_out = np.outer(psi_out, psi_out.conj())
                    evolved_rhos.append(rho_out)
                    swap_exp = float(np.real(np.trace(rho_out @ rho_out)))
                    p0_swap = float(np.clip(0.5 * (1.0 + swap_exp), 0.0, 1.0))
                    p0_list.append(p0_swap)
                    max_dev_from_1 = max(max_dev_from_1, abs(swap_exp - 1.0))
                    mean_swap_exp += swap_exp
                    total_evals += 1

                    if idx_x < 4:
                        oracle = StateOracle(rho_out, budget=2 * n_swap_shots)
                        anc = oracle.sample_swap_test(n_swap_shots, rng)
                        # E[(-1)^anc] = Tr[SWAP (rho \otimes rho)]
                        mean_sampled_swap += float(np.mean(1.0 - 2.0 * anc))

                mean_pre_i2 += _collision_i2_nats(evolved_rhos)
                # Exact binary MI of SWAP outcome across inputs X
                p0_arr = np.array(p0_list, dtype=np.float64)
                p1_arr = 1.0 - p0_arr
                bar_p0 = float(np.mean(p0_arr))
                bar_p1 = 1.0 - bar_p0
                kl = np.zeros_like(p0_arr)
                m0 = p0_arr > 1e-15
                m1 = p1_arr > 1e-15
                if bar_p0 > 1e-15:
                    kl[m0] += p0_arr[m0] * np.log(p0_arr[m0] / bar_p0)
                if bar_p1 > 1e-15:
                    kl[m1] += p1_arr[m1] * np.log(p1_arr[m1] / bar_p1)
                max_swap_mi = max(max_swap_mi, float(np.mean(kl)))

            # Mixed-purity non-isospectrality control (demonstrating why OQ-010 needs pure/isospectral states)
            theta_ctrl = rng.uniform(-math.pi, math.pi, size=num_params_model_b(n, depth_hea))
            u_ctrl = model_b_unitary(theta_ctrl, n, depth_hea)
            u_ctrl_dag = u_ctrl.conj().T
            eye_d = np.eye(d, dtype=np.complex128)
            p0_ctrl_list: list[float] = []
            for j, rho_pure in enumerate(rho_enc):
                alpha = 0.0 if (j % 2 == 0) else 0.75
                rho_mix = (1.0 - alpha) * rho_pure + alpha * (eye_d / float(d))
                rho_mix_out = u_ctrl @ rho_mix @ u_ctrl_dag
                pur = float(np.real(np.trace(rho_mix_out @ rho_mix_out)))
                p0_ctrl_list.append(float(np.clip(0.5 * (1.0 + pur), 0.0, 1.0)))
            p0_c = np.array(p0_ctrl_list, dtype=np.float64)
            p1_c = 1.0 - p0_c
            bp0_c, bp1_c = float(np.mean(p0_c)), 1.0 - float(np.mean(p0_c))
            kl_c = np.zeros_like(p0_c)
            m0c, m1c = p0_c > 1e-15, p1_c > 1e-15
            if bp0_c > 1e-15:
                kl_c[m0c] += p0_c[m0c] * np.log(p0_c[m0c] / bp0_c)
            if bp1_c > 1e-15:
                kl_c[m1c] += p1_c[m1c] * np.log(p1_c[m1c] / bp1_c)
            mixed_ctrl_mi = float(np.mean(kl_c))

            rows.append(
                {
                    "n": n,
                    "hilbert_dim": d,
                    "ensemble": ens_name,
                    "k_inputs": k_inputs,
                    "m_unitaries": count,
                    "mean_swap_expectation": mean_swap_exp / float(total_evals),
                    "max_abs_dev_from_1": max_dev_from_1,
                    "mean_sampled_swap_expectation": mean_sampled_swap / float(4 * count),
                    "swap_mi_nats": max_swap_mi,
                    "pre_meas_i2_coll_enc_nats": i2_enc,
                    "pre_meas_i2_coll_evolved_mean_nats": mean_pre_i2 / float(count),
                    "mixed_purity_control_swap_mi_nats": mixed_ctrl_mi,
                    "higher_copy_status": "CONJECTURE_k_gt_2",
                }
            )

    return rows


# ---------------------------------------------------------------------------
# Qiskit Circuit Builders, Verification & OpenQASM 3.0 Exports
# ---------------------------------------------------------------------------
def _apply_qiskit_model_a(qc: Any, theta: np.ndarray, qubits: list[int], depth: int, *, inverse: bool = False) -> None:
    n = len(qubits)
    if not inverse:
        idx = 0
        for _ in range(depth):
            for j in range(n):
                qc.rz(float(theta[idx]), qubits[j])
                idx += 1
            for j in range(n - 1):
                qc.rxx(float(theta[idx]), qubits[j], qubits[j + 1])
                idx += 1
    else:
        # Exact gate-by-gate inverse
        layers: list[tuple[np.ndarray, np.ndarray]] = []
        idx = 0
        for _ in range(depth):
            rz_vals = theta[idx : idx + n]
            idx += n
            rxx_vals = theta[idx : idx + (n - 1)]
            idx += n - 1
            layers.append((rz_vals, rxx_vals))
        for rz_vals, rxx_vals in reversed(layers):
            for j in range(n - 2, -1, -1):
                qc.rxx(-float(rxx_vals[j]), qubits[j], qubits[j + 1])
            for j in range(n - 1, -1, -1):
                qc.rz(-float(rz_vals[j]), qubits[j])


def _apply_qiskit_model_b(qc: Any, theta: np.ndarray, qubits: list[int], depth: int) -> None:
    n = len(qubits)
    pairs = _model_b_pairs(n)
    idx = 0
    for _ in range(depth):
        for j in range(n):
            qc.ry(float(theta[idx]), qubits[j])
            idx += 1
        for j in range(n):
            qc.rz(float(theta[idx]), qubits[j])
            idx += 1
        for q1, q2 in pairs:
            qc.cz(qubits[q1], qubits[q2])


def _prep_pauli_eigenstate_on_register(
    qc: Any, px: int, pz: int, bits_z: list[int], qubits: list[int]
) -> None:
    """Prepare pure stabilizer eigenstate of P(px, pz) with local eigenbits bits_z[j] in {0,1}."""
    n = len(qubits)
    for j in range(n):
        shift = n - 1 - j
        xj = (px >> shift) & 1
        zj = (pz >> shift) & 1
        q = qubits[j]
        if bits_z[j] == 1:
            qc.x(q)
        if xj == 1 and zj == 0:
            qc.h(q)
        elif xj == 1 and zj == 1:
            qc.h(q)
            qc.s(q)


def build_qiskit_bell_circuit(
    n: int,
    px: int,
    pz: int,
    bits_a: list[int],
    bits_b: list[int],
    theta_qesim: np.ndarray | None = None,
    *,
    depth_qesim: int = 2,
    uncompute_qesim: bool = True,
    measure: bool = True,
) -> Any:
    """Build 2n-qubit 2-copy Bell measurement circuit (CX(i, n+i); H(i); measure_all)."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(2 * n, name=f"bell_2copy_n{n}")
    copy_a = list(range(n))
    copy_b = list(range(n, 2 * n))
    _prep_pauli_eigenstate_on_register(qc, px, pz, bits_a, copy_a)
    _prep_pauli_eigenstate_on_register(qc, px, pz, bits_b, copy_b)
    if theta_qesim is not None:
        _apply_qiskit_model_a(qc, theta_qesim, copy_a, depth_qesim, inverse=False)
        _apply_qiskit_model_a(qc, theta_qesim, copy_b, depth_qesim, inverse=False)
        if uncompute_qesim:
            _apply_qiskit_model_a(qc, theta_qesim, copy_a, depth_qesim, inverse=True)
            _apply_qiskit_model_a(qc, theta_qesim, copy_b, depth_qesim, inverse=True)
    for j in range(n):
        qc.cx(j, n + j)
        qc.h(j)
    if measure:
        qc.measure_all()
    return qc


def build_qiskit_purified_mixed_bell_circuit(
    n: int,
    px: int,
    pz: int,
    sign_s: int,
    *,
    measure_sys_only: bool = True,
) -> Any:
    r"""Build exact coherent purification of ((I + s P)/2^n)^{\otimes 2} + 2n-qubit Bell readout.

    Uses n-1 ancilla qubits per copy (total 4n - 2 qubits; 6 qubits for n = 2).
    """
    from qiskit import QuantumCircuit

    supp = [j for j in range(n) if ((px >> (n - 1 - j)) & 1) or ((pz >> (n - 1 - j)) & 1)]
    if not supp:
        raise ValueError("Purified Pauli state requires non-identity P.")
    j_star = supp[0]
    other_qubits = [j for j in range(n) if j != j_star]

    n_anc_per_copy = max(n - 1, 0)
    total_q = 2 * n + 2 * n_anc_per_copy
    qc = QuantumCircuit(total_q, 2 * n if measure_sys_only else 0, name=f"purified_bell_n{n}")

    for copy_idx in range(2):
        sys_offset = copy_idx * n
        anc_offset = 2 * n + copy_idx * n_anc_per_copy
        # Maximally mix every j != j_star by entangling with an ancilla
        for a_i, j in enumerate(other_qubits):
            anc_q = anc_offset + a_i
            sys_q = sys_offset + j
            qc.h(anc_q)
            qc.cx(anc_q, sys_q)
        # Set j_star parity to enforce prod_{j in supp} (-1)^{z_j} = sign_s
        star_q = sys_offset + j_star
        if sign_s == -1:
            qc.x(star_q)
        for j in supp[1:]:
            qc.cx(sys_offset + j, star_q)
        # Rotate Z eigenbasis into P_j eigenbasis on each qubit
        for j in range(n):
            shift = n - 1 - j
            xj = (px >> shift) & 1
            zj = (pz >> shift) & 1
            q = sys_offset + j
            if xj == 1 and zj == 0:
                qc.h(q)
            elif xj == 1 and zj == 1:
                qc.h(q)
                qc.s(q)

    for j in range(n):
        qc.cx(j, n + j)
        qc.h(j)

    if measure_sys_only:
        for q in range(2 * n):
            qc.measure(q, q)
    return qc


def build_qiskit_swap_test_circuit(
    x_a: np.ndarray,
    x_b: np.ndarray,
    theta_hea: np.ndarray,
    depth_hea: int,
    *,
    measure: bool = True,
) -> Any:
    """Build (2n + 1)-qubit coherent SWAP test: H(anc); CSWAP(anc, i, n+i); H(anc); measure(anc)."""
    from qiskit import QuantumCircuit

    n = int(len(x_a))
    qc = QuantumCircuit(2 * n + 1, 1 if measure else 0, name=f"swap_test_n{n}")
    anc = 0
    copy_a = list(range(1, n + 1))
    copy_b = list(range(n + 1, 2 * n + 1))

    for j in range(n):
        qc.ry(float(x_a[j]), copy_a[j])
        qc.ry(float(x_b[j]), copy_b[j])
    _apply_qiskit_model_b(qc, theta_hea, copy_a, depth_hea)
    _apply_qiskit_model_b(qc, theta_hea, copy_b, depth_hea)

    qc.h(anc)
    for j in range(n):
        qc.cswap(anc, copy_a[j], copy_b[j])
    qc.h(anc)
    if measure:
        qc.measure(anc, 0)
    return qc


def bell_hist_from_qiskit_counts(counts: dict[str, int], n: int) -> np.ndarray:
    """Convert Qiskit little-endian 2n-bit Bell counts to big-endian (a, b) histogram (2^n, 2^n)."""
    d = 1 << n
    hist = np.zeros((d, d), dtype=np.float64)
    total = sum(int(v) for v in counts.values())
    if total <= 0:
        raise ValueError("Empty Bell measurement counts.")
    for bitstring, cnt in counts.items():
        bits = bitstring.replace(" ", "")
        if len(bits) != 2 * n:
            raise ValueError(f"Expected bitstring length {2 * n}, got {bitstring!r}.")
        rev = bits[::-1]  # rev[0..n-1] = qubits 0..n-1 (a), rev[n..2n-1] = qubits n..2n-1 (b)
        a_val = int(rev[:n], 2)
        b_val = int(rev[n:], 2)
        hist[a_val, b_val] += float(cnt) / float(total)
    return hist


def swap_expectation_from_counts(counts: dict[str, int]) -> float:
    r"""Estimate Tr[SWAP (rho_A \otimes rho_B)] = 2*Pr[anc=0] - 1 from 1-bit counts."""
    total = sum(int(v) for v in counts.values())
    if total <= 0:
        raise ValueError("Empty SWAP measurement counts.")
    c0 = 0
    for bitstring, cnt in counts.items():
        bits = bitstring.replace(" ", "")
        if bits[-1] == "0":
            c0 += int(cnt)
    p0 = float(c0) / float(total)
    return 2.0 * p0 - 1.0


def export_openqasm3(qc: Any, *, validate: bool = True) -> str:
    """Serialize Qiskit QuantumCircuit to OpenQASM 3.0 and optionally validate syntax."""
    import openqasm3
    from qiskit import qasm3

    qasm_str = qasm3.dumps(qc)
    if validate:
        openqasm3.parse(qasm_str)
    return qasm_str


def verify_qiskit_and_qasm3(
    seed: int = 42,
    *,
    shots: int = 4096,
    export_dir: Path | None = None,
) -> dict[str, Any]:
    """Cross-verify Bell 2-copy and SWAP (2n+1)-qubit circuits against NumPy references."""
    import openqasm3
    import qiskit
    from qiskit import qasm3
    from qiskit.primitives import StatevectorSampler
    from qiskit.quantum_info import Statevector

    rng = np.random.default_rng(seed)
    sampler = StatevectorSampler(seed=seed)
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)

    report_models: dict[str, Any] = {}
    exported_files: list[str] = []

    for n in (2, 4):
        d = 1 << n
        depth_qesim = 2
        depth_hea = 2
        theta_q = rng.uniform(-math.pi, math.pi, size=num_params_model_a(n, depth_qesim))
        theta_b = rng.uniform(-math.pi, math.pi, size=num_params_model_b(n, depth_hea))
        x_a = rng.uniform(-math.pi, math.pi, size=n)
        x_b = rng.uniform(-math.pi, math.pi, size=n)

        # Canonical non-trivial Pauli P (e.g. X Y Z ... with Y parity test)
        px = (1 << n) - 1
        pz = 1 << (n - 1)  # qubit 0 = Y, qubits 1..n-1 = X
        bits_a = [0] * n
        bits_b = [1 if j < 2 else 0 for j in range(n)]  # two flips keep product +1

        # 1. Exact Statevector Bell probability verification (with QESIM evolve + uncompute)
        qc_bell_unmeas = build_qiskit_bell_circuit(
            n, px, pz, bits_a, bits_b, theta_q, depth_qesim=depth_qesim, uncompute_qesim=True, measure=False
        )
        qc_bell_meas = build_qiskit_bell_circuit(
            n, px, pz, bits_a, bits_b, theta_q, depth_qesim=depth_qesim, uncompute_qesim=True, measure=True
        )
        sv_bell = Statevector(qc_bell_unmeas)
        probs_bell_qk = (np.abs(sv_bell.reverse_qargs().data) ** 2).reshape(d, d)

        # NumPy pure eigenstate reference (after U_QESIM + U_QESIM^dag -> original eigenstate)
        qc_single = build_qiskit_bell_circuit(
            n, px, pz, bits_a, bits_b, None, measure=False
        )
        # Extract copy A pure state via local circuit
        from qiskit import QuantumCircuit

        qc_copy_a = QuantumCircuit(n)
        _prep_pauli_eigenstate_on_register(qc_copy_a, px, pz, bits_a, list(range(n)))
        psi_a_np = Statevector(qc_copy_a).reverse_qargs().data
        qc_copy_b = QuantumCircuit(n)
        _prep_pauli_eigenstate_on_register(qc_copy_b, px, pz, bits_b, list(range(n)))
        psi_b_np = Statevector(qc_copy_b).reverse_qargs().data
        # Note: for two distinct eigenstates of P, Tr[(Q \otimes Q) (rho_A \otimes rho_B)] = Tr[Q rho_A] Tr[Q rho_B]
        exp_a = pauli_expectations_all(np.outer(psi_a_np, psi_a_np.conj()))
        exp_b = pauli_expectations_all(np.outer(psi_b_np, psi_b_np.conj()))
        pc_table = _popcount_table(d)
        x_g = np.arange(d, dtype=np.int64)[:, None]
        z_g = np.arange(d, dtype=np.int64)[None, :]
        sign_y = np.where((pc_table[x_g & z_g] & 1) == 1, -1.0, 1.0)
        probs_bell_np = np.real(fwht_last(fwht_last(sign_y * exp_a * exp_b).T).T) / float(d * d)
        bell_prob_diff = float(np.max(np.abs(probs_bell_qk - probs_bell_np)))
        if bell_prob_diff >= 1e-12:
            raise AssertionError(f"n={n} Bell probability mismatch: {bell_prob_diff}")

        # OpenQASM 3.0 export & round-trip on Bell circuit
        qasm_bell_log = export_openqasm3(qc_bell_unmeas, validate=True)
        qasm_bell_meas = export_openqasm3(qc_bell_meas, validate=True)
        bell_rt_diff = float(np.max(np.abs(sv_bell.data - Statevector(qasm3.loads(qasm_bell_log)).data)))
        if bell_rt_diff >= 1e-12:
            raise AssertionError(f"n={n} Bell OpenQASM 3 round-trip mismatch: {bell_rt_diff}")

        # StatevectorSampler check on Bell circuit
        counts_bell = sampler.run([qc_bell_meas], shots=shots).result()[0].data.meas.get_counts()
        hist_bell = bell_hist_from_qiskit_counts(counts_bell, n)
        mu2_sampled = bell_estimators_from_hist(hist_bell)
        p_sq_sampled = float(mu2_sampled[px, pz])
        if abs(p_sq_sampled - 1.0) >= 1e-12:
            raise AssertionError(f"n={n} Bell target Pauli estimator expected 1.0, got {p_sq_sampled}")

        # 2. Purified mixed-state (I + s P)/2^n Bell verification at n=2 (6 qubits)
        purified_bell_diff = None
        if n == 2:
            qc_pur_meas = build_qiskit_purified_mixed_bell_circuit(n, px, pz, sign_s=1, measure_sys_only=True)
            counts_pur = sampler.run([qc_pur_meas], shots=shots).result()[0].data.c.get_counts()
            hist_pur = bell_hist_from_qiskit_counts(counts_pur, n)
            mu2_pur = bell_estimators_from_hist(hist_pur)
            purified_bell_diff = float(abs(mu2_pur[px, pz] - 1.0))
            if purified_bell_diff >= 1e-12:
                raise AssertionError(f"Purified mixed-state Bell target mismatch: {purified_bell_diff}")
            qasm_pur = export_openqasm3(qc_pur_meas, validate=True)
        else:
            qasm_pur = None

        # 3. Coherent (2n+1)-qubit SWAP test verification (identical + distinct inputs)
        qc_swap_same_unmeas = build_qiskit_swap_test_circuit(x_a, x_a, theta_b, depth_hea, measure=False)
        qc_swap_same_meas = build_qiskit_swap_test_circuit(x_a, x_a, theta_b, depth_hea, measure=True)
        qc_swap_diff_unmeas = build_qiskit_swap_test_circuit(x_a, x_b, theta_b, depth_hea, measure=False)
        qc_swap_diff_meas = build_qiskit_swap_test_circuit(x_a, x_b, theta_b, depth_hea, measure=True)

        sv_swap_same = Statevector(qc_swap_same_unmeas)
        probs_anc_same = sv_swap_same.probabilities([0])
        swap_same_qk = float(2.0 * probs_anc_same[0] - 1.0)
        if abs(swap_same_qk - 1.0) >= 1e-12:
            raise AssertionError(f"n={n} SWAP same-input expected 1.0, got {swap_same_qk}")

        sv_swap_diff = Statevector(qc_swap_diff_unmeas)
        probs_anc_diff = sv_swap_diff.probabilities([0])
        swap_diff_qk = float(2.0 * probs_anc_diff[0] - 1.0)
        psi_out_a = run_model_b_sv(x_a, theta_b, depth_hea)
        psi_out_b = run_model_b_sv(x_b, theta_b, depth_hea)
        swap_diff_np = float(abs(np.vdot(psi_out_a, psi_out_b)) ** 2)
        swap_diff_err = abs(swap_diff_qk - swap_diff_np)
        if swap_diff_err >= 1e-12:
            raise AssertionError(f"n={n} SWAP distinct-input mismatch: {swap_diff_err}")

        qasm_swap_log = export_openqasm3(qc_swap_same_unmeas, validate=True)
        qasm_swap_meas = export_openqasm3(qc_swap_same_meas, validate=True)
        swap_rt_diff = float(
            np.max(np.abs(sv_swap_same.data - Statevector(qasm3.loads(qasm_swap_log)).data))
        )
        if swap_rt_diff >= 1e-12:
            raise AssertionError(f"n={n} SWAP OpenQASM 3 round-trip mismatch: {swap_rt_diff}")

        counts_swap_same = sampler.run([qc_swap_same_meas], shots=shots).result()[0].data.c.get_counts()
        counts_swap_diff = sampler.run([qc_swap_diff_meas], shots=shots).result()[0].data.c.get_counts()
        swap_same_sampled = swap_expectation_from_counts(counts_swap_same)
        swap_diff_sampled = swap_expectation_from_counts(counts_swap_diff)
        if abs(swap_same_sampled - 1.0) >= 1e-12:
            raise AssertionError(f"n={n} sampled same-input SWAP expected 1.0, got {swap_same_sampled}")

        if export_dir is not None:
            rel_base = export_dir.resolve().parent
            files_to_write = [
                (f"bell_2copy_qesim_n{n}.qasm", qasm_bell_log),
                (f"bell_2copy_qesim_n{n}_measured.qasm", qasm_bell_meas),
                (f"swap_test_hea_n{n}.qasm", qasm_swap_log),
                (f"swap_test_hea_n{n}_measured.qasm", qasm_swap_meas),
            ]
            if qasm_pur is not None:
                files_to_write.append((f"bell_purified_mixed_n{n}_measured.qasm", qasm_pur))
            for fname, content in files_to_write:
                fpath = export_dir / fname
                fpath.write_text(content, encoding="utf-8")
                exported_files.append(fpath.resolve().relative_to(rel_base).as_posix())

        report_models[f"n{n}"] = {
            "n": n,
            "bell_qubits": 2 * n,
            "swap_qubits": 2 * n + 1,
            "bell_probs_max_abs_diff": bell_prob_diff,
            "bell_qasm3_roundtrip_max_abs_diff": bell_rt_diff,
            "bell_sampled_target_pauli_sq": p_sq_sampled,
            "purified_mixed_bell_target_abs_diff": purified_bell_diff,
            "swap_same_statevector": swap_same_qk,
            "swap_same_sampled": swap_same_sampled,
            "swap_distinct_numpy_exact": swap_diff_np,
            "swap_distinct_qiskit_exact": swap_diff_qk,
            "swap_distinct_abs_diff": swap_diff_err,
            "swap_distinct_sampled": swap_diff_sampled,
            "swap_qasm3_roundtrip_max_abs_diff": swap_rt_diff,
        }

    return {
        "passed": True,
        "seed": seed,
        "shots": shots,
        "qiskit_version": qiskit.__version__,
        "openqasm3_version": getattr(openqasm3, "__version__", "unknown"),
        "configs": report_models,
        "exported_files": exported_files,
    }


# ---------------------------------------------------------------------------
# Output writers and plotting (optional graceful fallback if matplotlib absent)
# ---------------------------------------------------------------------------
def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_figure(
    out_path: Path,
    sep_rows: list[dict[str, Any]],
    var_rows: list[dict[str, Any]],
    swap_rows: list[dict[str, Any]],
) -> bool:
    """Generate diagnostic summary plot if matplotlib is installed; else skip cleanly."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(
            f"Warning: matplotlib unavailable ({exc}); skipping figure generation at {out_path}.",
            file=sys.stderr,
        )
        return False

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    # Panel A: OQ-008 n=6 classification error vs N_copies
    ax = axes[0]
    for variant, ls in (("Pauli_raw", "-"), ("QESIM_evolved", "--"), ("Majorana_so2n_subspace", ":")):
        sub = sorted([r for r in sep_rows if r["n"] == 6 and r["variant"] == variant], key=lambda r: r["N_copies"])
        xs = [r["N_copies"] for r in sub]
        ax.plot(xs, [r["bell_2copy_err"] for r in sub], marker="o", linestyle=ls, label=f"Bell 2-copy ({variant})")
    sub_raw = sorted([r for r in sep_rows if r["n"] == 6 and r["variant"] == "Pauli_raw"], key=lambda r: r["N_copies"])
    xs_raw = [r["N_copies"] for r in sub_raw]
    ax.plot(xs_raw, [r["local_pauli_bayes_err"] for r in sub_raw], marker="s", color="tab:red", label="1-copy Local Pauli Bayes")
    ax.plot(xs_raw, [r["global_clifford_bayes_err"] for r in sub_raw], marker="^", color="tab:purple", label="1-copy Global Clifford Bayes")
    ax.axhline(0.05, color="gray", linestyle="--", linewidth=0.8, label="0.05 target")
    ax.axhline(0.50, color="black", linestyle=":", linewidth=0.8, label="0.50 chance")
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"State-Copy Budget $N_{\mathrm{copies}}$")
    ax.set_ylabel("Classification Error ($n=6$)")
    ax.set_title("OQ-008: Coherent 2-Copy vs. 1-Copy ($n=6$)")
    ax.set_ylim(-0.02, 0.56)
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(True, alpha=0.25)

    # Panel B: Single-copy shadow variance scaling (n=6)
    ax = axes[1]
    sub_v = sorted([r for r in var_rows if r["n"] == 6], key=lambda r: r["pauli_weight"])
    ws = [r["pauli_weight"] for r in sub_v]
    ax.semilogy(ws, [r["local_pauli_emp_var"] for r in sub_v], "o-", label=r"Local Pauli $\mathrm{Cl}(2)^{\otimes n}$ emp.")
    ax.semilogy(ws, [r["local_pauli_theory_var"] for r in sub_v], "--", label=r"Theory $3^w$")
    ax.semilogy(ws, [r["global_clifford_emp_var"] for r in sub_v], "s-", label=r"Global Clifford $\mathrm{Cl}(2^n)$ emp.")
    ax.semilogy(ws, [r["global_clifford_theory_var"] for r in sub_v], ":", label=r"Theory $2^n + 1$")
    ax.set_xlabel("Pauli Weight $w$")
    ax.set_ylabel("Single-Shot Shadow Variance")
    ax.set_title("Shadow Variance Scaling ($n=6$)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)

    # Panel C: OQ-010 Pure vs Mixed SWAP MI
    ax = axes[2]
    sub_s = sorted([r for r in swap_rows if r["ensemble"] == "ModelB_HEA"], key=lambda r: r["n"])
    ns = [r["n"] for r in sub_s]
    ax.plot(ns, [r["pre_meas_i2_coll_evolved_mean_nats"] for r in sub_s], "o-", label=r"Pre-meas $I_2^{\mathrm{coll}}$ (nats)")
    ax.plot(ns, [r["mixed_purity_control_swap_mi_nats"] for r in sub_s], "s--", label=r"Mixed control $I_{\mathrm{SWAP}}$")
    ax.plot(ns, [r["swap_mi_nats"] for r in sub_s], "^-", label=r"Pure $k_{\mathrm{mem}}=2$ $I_{\mathrm{SWAP}}$ (=0)")
    ax.set_xlabel("Qubits $n$")
    ax.set_ylabel("Mutual Information (nats)")
    ax.set_title(r"OQ-010: Pure $k_{\mathrm{mem}}=2$ SWAP Invariance")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return True


def run_all(
    *,
    seed: int = 42,
    output_dir: Path | None = None,
    no_plot: bool = False,
    quick: bool = False,
    verify_qiskit: bool = False,
    export_qasm3: bool = False,
    qiskit_only: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = output_dir if output_dir is not None else Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    summary: dict[str, Any] = {
        "seed": seed,
        "quick": quick,
        "numpy_version": np.__version__,
        "python_version": sys.version.split()[0],
    }

    if not qiskit_only:
        sep_rows, var_rows = run_oq008_experiment(rng, py_rng, quick=quick)
        swap_rows = run_oq010_experiment(rng, quick=quick)

        write_csv(out_dir / "oq008_separation_witness.csv", sep_rows)
        write_csv(out_dir / "oq008_shadow_variance_scaling.csv", var_rows)
        write_csv(out_dir / "oq010_swap_invariance.csv", swap_rows)

        if not no_plot:
            generate_figure(
                out_dir / "qesim_coherent_memory_audit.png",
                sep_rows,
                var_rows,
                swap_rows,
            )

        n6_64 = [r for r in sep_rows if r["n"] == 6 and r["N_copies"] == 64]
        summary["oq008_n6_N64"] = {r["variant"]: r for r in n6_64}
        summary["oq008_max_bell_err_at_N64"] = max(
            r["bell_2copy_err"] for r in sep_rows if r["N_copies"] == 64
        )
        summary["oq010_results"] = swap_rows
        summary["oq010_max_pure_swap_dev"] = max(r["max_abs_dev_from_1"] for r in swap_rows)
        summary["oq010_max_pure_swap_mi_nats"] = max(r["swap_mi_nats"] for r in swap_rows)

    if verify_qiskit or export_qasm3 or qiskit_only:
        qasm_dir = (out_dir / "qasm3") if export_qasm3 else None
        q_report = verify_qiskit_and_qasm3(seed=seed, export_dir=qasm_dir)
        (out_dir / "qiskit_verification.json").write_text(
            json.dumps(q_report, indent=2), encoding="utf-8"
        )
        summary["qiskit_verification"] = q_report

    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    if not qiskit_only:
        (out_dir / "summary_metrics.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executable OQ-008 & OQ-010 coherent-memory witness in QESIM"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--verify-qiskit", action="store_true")
    parser.add_argument("--export-qasm3", action="store_true")
    parser.add_argument("--qiskit-only", action="store_true")
    args = parser.parse_args()

    summary = run_all(
        seed=args.seed,
        output_dir=args.output_dir,
        no_plot=args.no_plot,
        quick=args.quick,
        verify_qiskit=args.verify_qiskit,
        export_qasm3=args.export_qasm3,
        qiskit_only=args.qiskit_only,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
