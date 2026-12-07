#!/usr/bin/env python3
r"""Proof-of-concept simulation for the Concentration-Generalization-Trainability Trade-off.

Tests the first-principles theoretical claims in:
    research/frameworks/concentration-generalization-trainability-tradeoff.md

Models compared on n in {4, 6, 8} qubits:
  - Model A (Poly-DLA): Free-fermion / matchgate-like nearest-neighbor {R_Z, R_XX}
    circuit generating g_A ~= so(2n), dim(g_A) = n(2n - 1) = O(n^2), O_A = Z_0.
  - Model B (Exp-DLA HEA): Hardware-efficient {R_Y, R_Z, CZ_ring_brickwall}
    circuit generating g_B = su(2^n), dim(g_B) = 4^n - 1, evaluated with
    local O = Z_0, global O = Z^{\otimes n}, and global projector Pi_0 = |0><0|^{\otimes n}.

All mutual-information and KL quantities are computed in canonical natural-log (nats).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Basic single- and two-qubit gates
# ---------------------------------------------------------------------------
PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
IDENTITY_2 = np.eye(2, dtype=np.complex128)


def gate_ry(theta: float) -> np.ndarray:
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def gate_rz(theta: float) -> np.ndarray:
    e_m = np.exp(-0.5j * theta)
    e_p = np.exp(0.5j * theta)
    return np.array([[e_m, 0.0], [0.0, e_p]], dtype=np.complex128)


def gate_rxx(phi: float) -> np.ndarray:
    c = math.cos(0.5 * phi)
    s = -1.0j * math.sin(0.5 * phi)
    return np.array(
        [
            [c, 0.0, 0.0, s],
            [0.0, c, s, 0.0],
            [0.0, s, c, 0.0],
            [s, 0.0, 0.0, c],
        ],
        dtype=np.complex128,
    )


GATE_CZ = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)


# ---------------------------------------------------------------------------
# Exact statevector and density-matrix tensor kernels (batched & single)
# ---------------------------------------------------------------------------
def apply_1q_sv_batch(psi: np.ndarray, u1: np.ndarray, q: int, n: int) -> np.ndarray:
    """Apply single-qubit gate(s) to batch of statevectors of shape (M, 2^n).
    u1 can have shape (2, 2) or (M, 2, 2).
    """
    m = psi.shape[0]
    left = 1 << q
    right = 1 << (n - q - 1)
    view = psi.reshape(m, left, 2, right)
    p0 = view[:, :, 0, :]
    p1 = view[:, :, 1, :]
    out = np.empty_like(view)
    if u1.ndim == 2:
        out[:, :, 0, :] = u1[0, 0] * p0 + u1[0, 1] * p1
        out[:, :, 1, :] = u1[1, 0] * p0 + u1[1, 1] * p1
    else:
        out[:, :, 0, :] = u1[:, 0, 0][:, None, None] * p0 + u1[:, 0, 1][:, None, None] * p1
        out[:, :, 1, :] = u1[:, 1, 0][:, None, None] * p0 + u1[:, 1, 1][:, None, None] * p1
    return out.reshape(m, 1 << n)


def apply_rxx_sv_batch(
    psi: np.ndarray, phi: np.ndarray | float, q1: int, n: int, *, inplace: bool = False
) -> np.ndarray:
    """Apply adjacent R_XX(phi) on qubits (q1, q1+1) to batch (M, 2^n)."""
    m = psi.shape[0]
    left = 1 << q1
    right = 1 << (n - q1 - 2)
    out = psi if inplace else psi.copy()
    view = out.reshape(m, left, 4, right)
    if np.ndim(phi) == 0:
        c = math.cos(0.5 * float(phi))
        s = -1.0j * math.sin(0.5 * float(phi))
    else:
        c = np.cos(0.5 * phi)[:, None, None]
        s = -1.0j * np.sin(0.5 * phi)[:, None, None]
    v0 = view[:, :, 0, :].copy()
    v1 = view[:, :, 1, :].copy()
    v2 = view[:, :, 2, :].copy()
    v3 = view[:, :, 3, :].copy()
    view[:, :, 0, :] = c * v0 + s * v3
    view[:, :, 1, :] = c * v1 + s * v2
    view[:, :, 2, :] = s * v1 + c * v2
    view[:, :, 3, :] = s * v0 + c * v3
    return out


def apply_ry_sv_batch(
    psi: np.ndarray, theta: np.ndarray, q: int, n: int, *, inplace: bool = False
) -> np.ndarray:
    m = psi.shape[0]
    left = 1 << q
    right = 1 << (n - q - 1)
    out = psi if inplace else psi.copy()
    view = out.reshape(m, left, 2, right)
    p0 = view[:, :, 0, :].copy()
    p1 = view[:, :, 1, :]
    c = np.cos(0.5 * theta)[:, None, None]
    s = np.sin(0.5 * theta)[:, None, None]
    view[:, :, 0, :] = c * p0 - s * p1
    view[:, :, 1, :] = s * p0 + c * p1
    return out


def apply_rz_sv_batch(
    psi: np.ndarray, theta: np.ndarray, q: int, n: int, *, inplace: bool = False
) -> np.ndarray:
    m = psi.shape[0]
    left = 1 << q
    right = 1 << (n - q - 1)
    out = psi if inplace else psi.copy()
    view = out.reshape(m, left, 2, right)
    view[:, :, 0, :] *= np.exp(-0.5j * theta)[:, None, None]
    view[:, :, 1, :] *= np.exp(0.5j * theta)[:, None, None]
    return out


_CZ_SV_MASK_CACHE: dict[int, np.ndarray] = {}


def _cz_sv_mask(n: int) -> np.ndarray:
    if n not in _CZ_SV_MASK_CACHE:
        d = 1 << n
        idx = np.arange(d, dtype=np.int64)
        signs = np.ones(d, dtype=np.float64)
        for q1, q2 in _model_b_pairs(n):
            b1 = (idx >> (n - 1 - q1)) & 1
            b2 = (idx >> (n - 1 - q2)) & 1
            signs *= np.where((b1 & b2) == 1, -1.0, 1.0)
        _CZ_SV_MASK_CACHE[n] = signs[None, :]
    return _CZ_SV_MASK_CACHE[n]


def _rz_layer_phases(thetas_layer: np.ndarray) -> np.ndarray:
    """Exact diagonal phase vector for prod_{j=0}^{n-1} R_Z(theta_j)."""
    v = np.array([1.0 + 0.0j], dtype=np.complex128)
    for t_val in thetas_layer:
        t = float(t_val)
        e = np.array([np.exp(-0.5j * t), np.exp(0.5j * t)], dtype=np.complex128)
        v = np.kron(v, e)
    return v


def apply_cz_sv_batch(
    psi: np.ndarray, q1: int, q2: int, n: int, *, inplace: bool = False
) -> np.ndarray:
    if q1 > q2:
        q1, q2 = q2, q1
    m = psi.shape[0]
    l1 = 1 << q1
    mid = 1 << (q2 - q1 - 1)
    r2 = 1 << (n - q2 - 1)
    out = psi if inplace else psi.copy()
    view = out.reshape(m, l1, 2, mid, 2, r2)
    view[:, :, 1, :, 1, :] *= -1.0
    return out


def apply_1q_sv(psi: np.ndarray, u1: np.ndarray, q: int, n: int) -> np.ndarray:
    return apply_1q_sv_batch(psi[None, :], u1, q, n)[0]


def apply_2q_sv(psi: np.ndarray, u2: np.ndarray, q1: int, q2: int, n: int) -> np.ndarray:
    u2_t = u2.reshape(2, 2, 2, 2)
    psi_t = psi.reshape([2] * n)
    res = np.tensordot(u2_t, psi_t, axes=([2, 3], [q1, q2]))
    return np.moveaxis(res, [0, 1], [q1, q2]).reshape(-1)


def apply_cz_sv(psi: np.ndarray, q1: int, q2: int, n: int) -> np.ndarray:
    return apply_cz_sv_batch(psi[None, :], q1, q2, n)[0]


def apply_1q_dm_batch(rho: np.ndarray, u1: np.ndarray, q: int, n: int) -> np.ndarray:
    """Apply fixed single-qubit unitary u1 (2,2) to batch of density matrices (K, d, d)."""
    k, d, _ = rho.shape
    left = 1 << q
    right = 1 << (n - q - 1)
    v = rho.reshape(k, left, 2, right * d)
    r0 = v[:, :, 0, :]
    r1 = v[:, :, 1, :]
    tmp = np.empty_like(v)
    tmp[:, :, 0, :] = u1[0, 0] * r0 + u1[0, 1] * r1
    tmp[:, :, 1, :] = u1[1, 0] * r0 + u1[1, 1] * r1

    v2 = tmp.reshape(k * d, left, 2, right)
    c0 = v2[:, :, 0, :]
    c1 = v2[:, :, 1, :]
    uc = u1.conj()
    out = np.empty_like(v2)
    out[:, :, 0, :] = uc[0, 0] * c0 + uc[0, 1] * c1
    out[:, :, 1, :] = uc[1, 0] * c0 + uc[1, 1] * c1
    return out.reshape(k, d, d)


def apply_rxx_dm_batch(rho: np.ndarray, phi: float, q1: int, n: int) -> np.ndarray:
    """Apply adjacent R_XX(phi) on (q1, q1+1) to batch of density matrices (K, d, d)."""
    c = math.cos(0.5 * phi)
    s = -1.0j * math.sin(0.5 * phi)
    sc = s.conjugate()
    k, d, _ = rho.shape
    left = 1 << q1
    right = 1 << (n - q1 - 2)
    v = rho.reshape(k, left, 4, right * d)
    tmp = np.empty_like(v)
    tmp[:, :, 0, :] = c * v[:, :, 0, :] + s * v[:, :, 3, :]
    tmp[:, :, 1, :] = c * v[:, :, 1, :] + s * v[:, :, 2, :]
    tmp[:, :, 2, :] = s * v[:, :, 1, :] + c * v[:, :, 2, :]
    tmp[:, :, 3, :] = s * v[:, :, 0, :] + c * v[:, :, 3, :]

    v2 = tmp.reshape(k * d, left, 4, right)
    out = np.empty_like(v2)
    out[:, :, 0, :] = c * v2[:, :, 0, :] + sc * v2[:, :, 3, :]
    out[:, :, 1, :] = c * v2[:, :, 1, :] + sc * v2[:, :, 2, :]
    out[:, :, 2, :] = sc * v2[:, :, 1, :] + c * v2[:, :, 2, :]
    out[:, :, 3, :] = sc * v2[:, :, 0, :] + c * v2[:, :, 3, :]
    return out.reshape(k, d, d)


_CZ_LAYER_MASK_CACHE: dict[int, np.ndarray] = {}


def _cz_layer_mask(n: int) -> np.ndarray:
    if n not in _CZ_LAYER_MASK_CACHE:
        d = 1 << n
        idx = np.arange(d, dtype=np.int64)
        signs = np.ones(d, dtype=np.float64)
        for q1, q2 in _model_b_pairs(n):
            b1 = (idx >> (n - 1 - q1)) & 1
            b2 = (idx >> (n - 1 - q2)) & 1
            signs *= np.where((b1 & b2) == 1, -1.0, 1.0)
        _CZ_LAYER_MASK_CACHE[n] = signs[:, None] * signs[None, :]
    return _CZ_LAYER_MASK_CACHE[n]


def apply_depol_1q_dm_batch(
    rho: np.ndarray, p_dep: float, q: int, n: int, *, inplace: bool = False
) -> np.ndarray:
    """Apply single-qubit depolarizing channel to batch of density matrices (K, d, d)."""
    if p_dep <= 0.0:
        return rho
    k, d, _ = rho.shape
    left = 1 << q
    right = 1 << (n - q - 1)
    out = rho if inplace else rho.copy()
    v = out.reshape(k, left, 2, right, left, 2, right)
    half_tr = (0.5 * p_dep) * (v[:, :, 0, :, :, 0, :] + v[:, :, 1, :, :, 1, :])
    v *= 1.0 - p_dep
    v[:, :, 0, :, :, 0, :] += half_tr
    v[:, :, 1, :, :, 1, :] += half_tr
    return out


def apply_1q_dm(rho: np.ndarray, u1: np.ndarray, q: int, n: int) -> np.ndarray:
    return apply_1q_dm_batch(rho[None, :, :], u1, q, n)[0]


def apply_2q_dm(rho: np.ndarray, u2: np.ndarray, q1: int, q2: int, n: int) -> np.ndarray:
    u2_t = u2.reshape(2, 2, 2, 2)
    rho_t = rho.reshape([2] * (2 * n))
    tmp = np.moveaxis(np.tensordot(u2_t, rho_t, axes=([2, 3], [q1, q2])), [0, 1], [q1, q2])
    out = np.moveaxis(
        np.tensordot(u2_t.conj(), tmp, axes=([2, 3], [n + q1, n + q2])),
        [0, 1],
        [n + q1, n + q2],
    )
    return out.reshape(1 << n, 1 << n)


def apply_depol_1q_dm(rho: np.ndarray, p_dep: float, q: int, n: int) -> np.ndarray:
    r"""Exact single-qubit depolarizing channel:
    E_p(rho) = (1 - 3p/4) rho + (p/4)(X rho X + Y rho Y + Z rho Z)
             = (1 - p) rho + p * (I_q / 2) \otimes Tr_q[rho].
    """
    return apply_depol_1q_dm_batch(rho[None, :, :], p_dep, q, n)[0]


def apply_depol_1q_kraus_dm(rho: np.ndarray, p_dep: float, q: int, n: int) -> np.ndarray:
    """Explicit Kraus-sum implementation for cross-checking."""
    if p_dep <= 0.0:
        return rho
    out = (1.0 - 0.75 * p_dep) * rho
    for pauli in (PAULI_X, PAULI_Y, PAULI_Z):
        out = out + 0.25 * p_dep * apply_1q_dm(rho, pauli, q, n)
    return out


# ---------------------------------------------------------------------------
# Data encoding, parameterized circuits, and observables
# ---------------------------------------------------------------------------
def encode_statevector_batch(xs: np.ndarray) -> np.ndarray:
    r"""Batched product-state encoding V(x)|0>^n = \otimes_j R_Y(x_j)|0> for shape (M, n)."""
    m, n = xs.shape
    psi = np.ones((m, 1), dtype=np.complex128)
    for j in range(n):
        c = np.cos(0.5 * xs[:, j])
        s = np.sin(0.5 * xs[:, j])
        ket = np.stack([c, s], axis=1).astype(np.complex128)
        psi = np.einsum("mi,mj->mij", psi, ket).reshape(m, -1)
    assert psi.shape == (m, 1 << n)
    return psi


def encode_statevector(x: np.ndarray) -> np.ndarray:
    r"""Product-state encoding V(x)|0>^n = \otimes_j R_Y(x_j)|0>."""
    return encode_statevector_batch(x[None, :])[0]


def _model_b_pairs(n: int) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = [(j, j + 1) for j in range(0, n - 1, 2)]
    pairs.extend((j, j + 1) for j in range(1, n - 1, 2))
    if n >= 3:
        pairs.append((0, n - 1))
    return pairs


def num_params_model_a(n: int, depth: int) -> int:
    return (2 * n - 1) * depth


def num_params_model_b(n: int, depth: int) -> int:
    return (2 * n) * depth


def _run_model_a_sv_tail(
    psi_init: np.ndarray, thetas_tail: np.ndarray, start_layer: int, depth: int, n: int
) -> np.ndarray:
    m = psi_init.shape[0]
    psi = psi_init.copy()
    c_all = np.cos(0.5 * thetas_tail)
    s_all = np.sin(0.5 * thetas_tail)
    e_all = np.exp(-0.5j * thetas_tail)
    idx = 0
    for _ in range(start_layer, depth):
        for j in range(n):
            left = 1 << j
            right = 1 << (n - j - 1)
            view = psi.reshape(m, left, 2, right)
            e = e_all[:, idx][:, None, None]
            view[:, :, 0, :] *= e
            view[:, :, 1, :] *= e.conj()
            idx += 1
        for j in range(n - 1):
            left = 1 << j
            right = 1 << (n - j - 2)
            view = psi.reshape(m, left, 4, right)
            c = c_all[:, idx][:, None, None]
            s = -1.0j * s_all[:, idx][:, None, None]
            v0 = view[:, :, 0, :].copy()
            v1 = view[:, :, 1, :].copy()
            v2 = view[:, :, 2, :].copy()
            v3 = view[:, :, 3, :].copy()
            view[:, :, 0, :] = c * v0 + s * v3
            view[:, :, 1, :] = c * v1 + s * v2
            view[:, :, 2, :] = s * v1 + c * v2
            view[:, :, 3, :] = s * v0 + c * v3
            idx += 1
    return psi


def _run_model_b_sv_tail(
    psi_init: np.ndarray, thetas_tail: np.ndarray, start_layer: int, depth: int, n: int
) -> np.ndarray:
    m = psi_init.shape[0]
    psi = psi_init.copy()
    cz_mask = _cz_sv_mask(n)
    c_all = np.cos(0.5 * thetas_tail)
    s_all = np.sin(0.5 * thetas_tail)
    e_all = np.exp(-0.5j * thetas_tail)
    idx = 0
    for _ in range(start_layer, depth):
        for j in range(n):
            left = 1 << j
            right = 1 << (n - j - 1)
            view = psi.reshape(m, left, 2, right)
            p0 = view[:, :, 0, :].copy()
            p1 = view[:, :, 1, :]
            c = c_all[:, idx][:, None, None]
            s = s_all[:, idx][:, None, None]
            view[:, :, 0, :] = c * p0 - s * p1
            view[:, :, 1, :] = s * p0 + c * p1
            idx += 1
        for j in range(n):
            left = 1 << j
            right = 1 << (n - j - 1)
            view = psi.reshape(m, left, 2, right)
            e = e_all[:, idx][:, None, None]
            view[:, :, 0, :] *= e
            view[:, :, 1, :] *= e.conj()
            idx += 1
        psi *= cz_mask
    return psi


def run_model_a_sv_batch(xs: np.ndarray, thetas: np.ndarray, depth: int) -> np.ndarray:
    """Batched Model A (Poly-DLA so(2n)): xs shape (M, n), thetas shape (M, p)."""
    n = xs.shape[1]
    psi = encode_statevector_batch(xs)
    return _run_model_a_sv_tail(psi, thetas, 0, depth, n)


def run_model_b_sv_batch(xs: np.ndarray, thetas: np.ndarray, depth: int) -> np.ndarray:
    """Batched Model B (Exp-DLA su(2^n) HEA): xs shape (M, n), thetas shape (M, p)."""
    n = xs.shape[1]
    psi = encode_statevector_batch(xs)
    return _run_model_b_sv_tail(psi, thetas, 0, depth, n)


def run_model_a_sv(x: np.ndarray, theta: np.ndarray, depth: int) -> np.ndarray:
    """Model A (Poly-DLA so(2n)): layers of prod_j R_Z(theta_{l,j}) then prod_j R_XX(phi_{l,j})."""
    return run_model_a_sv_batch(x[None, :], theta[None, :], depth)[0]


def run_model_b_sv(x: np.ndarray, theta: np.ndarray, depth: int) -> np.ndarray:
    """Model B (Exp-DLA su(2^n) HEA): layers of R_Y, R_Z, and brickwall+ring CZ."""
    return run_model_b_sv_batch(x[None, :], theta[None, :], depth)[0]


def run_model_a_dm_batch(
    xs: np.ndarray, theta: np.ndarray, depth: int, p_dep: float = 0.0
) -> np.ndarray:
    n = xs.shape[1]
    if p_dep <= 0.0:
        th_rep = np.broadcast_to(theta[None, :], (xs.shape[0], theta.shape[0]))
        psis = run_model_a_sv_batch(xs, th_rep, depth)
        return np.einsum("ki,kj->kij", psis, psis.conj())
    psis0 = encode_statevector_batch(xs)
    rho = np.einsum("ki,kj->kij", psis0, psis0.conj())
    idx = 0
    for _ in range(depth):
        ph = _rz_layer_phases(theta[idx : idx + n])
        idx += n
        rho *= (ph[:, None] * ph.conj()[None, :])[None, :, :]
        for j in range(n - 1):
            rho = apply_rxx_dm_batch(rho, float(theta[idx]), j, n)
            idx += 1
        for j in range(n):
            rho = apply_depol_1q_dm_batch(rho, p_dep, j, n, inplace=True)
    return rho


def run_model_b_dm_batch(
    xs: np.ndarray, theta: np.ndarray, depth: int, p_dep: float = 0.0
) -> np.ndarray:
    n = xs.shape[1]
    if p_dep <= 0.0:
        th_rep = np.broadcast_to(theta[None, :], (xs.shape[0], theta.shape[0]))
        psis = run_model_b_sv_batch(xs, th_rep, depth)
        return np.einsum("ki,kj->kij", psis, psis.conj())
    psis0 = encode_statevector_batch(xs)
    rho = np.einsum("ki,kj->kij", psis0, psis0.conj())
    cz_signs = _cz_sv_mask(n)[0]
    idx = 0
    for _ in range(depth):
        for j in range(n):
            rho = apply_1q_dm_batch(rho, gate_ry(float(theta[idx])), j, n)
            idx += 1
        ph = _rz_layer_phases(theta[idx : idx + n]) * cz_signs
        idx += n
        rho *= (ph[:, None] * ph.conj()[None, :])[None, :, :]
        for j in range(n):
            rho = apply_depol_1q_dm_batch(rho, p_dep, j, n, inplace=True)
    return rho


def run_model_a_dm(x: np.ndarray, theta: np.ndarray, depth: int, p_dep: float = 0.0) -> np.ndarray:
    return run_model_a_dm_batch(x[None, :], theta, depth, p_dep=p_dep)[0]


def run_model_b_dm(x: np.ndarray, theta: np.ndarray, depth: int, p_dep: float = 0.0) -> np.ndarray:
    return run_model_b_dm_batch(x[None, :], theta, depth, p_dep=p_dep)[0]


_PARITY_CACHE: dict[int, np.ndarray] = {}


def parity_signs(n: int) -> np.ndarray:
    if n not in _PARITY_CACHE:
        idx = np.arange(1 << n, dtype=np.int64)
        pop = np.zeros_like(idx)
        tmp = idx.copy()
        while np.any(tmp):
            pop += tmp & 1
            tmp >>= 1
        _PARITY_CACHE[n] = np.where((pop & 1) == 0, 1.0, -1.0)
    return _PARITY_CACHE[n]


def expectation_sv_batch(psi: np.ndarray, obs: str, n: int) -> np.ndarray:
    probs = np.real(psi.conj() * psi)
    if obs == "Z0":
        half = 1 << (n - 1)
        return np.sum(probs[:, :half], axis=1) - np.sum(probs[:, half:], axis=1)
    if obs == "Zall":
        return probs @ parity_signs(n)
    if obs == "Pi0":
        return probs[:, 0]
    raise ValueError(f"Unknown observable: {obs}")


def expectation_sv(psi: np.ndarray, obs: str, n: int) -> float:
    return float(expectation_sv_batch(psi[None, :], obs, n)[0])


def expectation_dm_batch(rhos: np.ndarray, obs: str, n: int) -> np.ndarray:
    diags = np.real(np.diagonal(rhos, axis1=1, axis2=2))
    if obs == "Z0":
        half = 1 << (n - 1)
        return np.sum(diags[:, :half], axis=1) - np.sum(diags[:, half:], axis=1)
    if obs == "Zall":
        return diags @ parity_signs(n)
    if obs == "Pi0":
        return diags[:, 0]
    raise ValueError(f"Unknown observable: {obs}")


def expectation_dm(rho: np.ndarray, obs: str, n: int) -> float:
    return float(expectation_dm_batch(rho[None, :, :], obs, n)[0])


def haar_2design_variance(obs: str, n: int) -> float:
    """Exact Haar 2-design variance: (d Tr[O^2] - (Tr[O])^2) / (d^2 (d + 1))."""
    d = 1 << n
    if obs in ("Z0", "Zall"):
        tr_o2 = float(d)
        tr_o = 0.0
    elif obs == "Pi0":
        tr_o2 = 1.0
        tr_o = 1.0
    else:
        raise ValueError(f"Unknown observable: {obs}")
    return (d * tr_o2 - tr_o * tr_o) / (d * d * (d + 1))


def parameter_shift_grad_component(
    model_fn: Any,
    x: np.ndarray,
    theta: np.ndarray,
    depth: int,
    obs: str,
    param_idx: int,
) -> float:
    n = len(x)
    t_plus = theta.copy()
    t_plus[param_idx] += 0.5 * math.pi
    t_minus = theta.copy()
    t_minus[param_idx] -= 0.5 * math.pi
    f_plus = expectation_sv(model_fn(x, t_plus, depth), obs, n)
    f_minus = expectation_sv(model_fn(x, t_minus, depth), obs, n)
    return 0.5 * (f_plus - f_minus)


def sample_povm_expectation_batch(
    exact_vals: np.ndarray,
    obs: str,
    m_shots: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact vectorized binomial shot sampling from binary POVM M_+ = (I + O)/2 (or {Pi_0, I-Pi_0})."""
    if obs == "Pi0":
        p1 = np.clip(exact_vals, 0.0, 1.0)
        k1 = rng.binomial(m_shots, p1)
        return k1 / float(m_shots)
    p_plus = np.clip(0.5 * (1.0 + exact_vals), 0.0, 1.0)
    k_plus = rng.binomial(m_shots, p_plus)
    return 2.0 * (k_plus / float(m_shots)) - 1.0


def sample_povm_expectation(
    exact_val: float,
    obs: str,
    m_shots: int,
    rng: np.random.Generator,
) -> float:
    """Exact binomial shot sampling from binary POVM M_+ = (I + O)/2 (or {Pi_0, I-Pi_0})."""
    return float(sample_povm_expectation_batch(np.array([exact_val]), obs, m_shots, rng)[0])


# ---------------------------------------------------------------------------
# Information measures (all in canonical nats, ln)
# ---------------------------------------------------------------------------
def _safe_nanmean(vals: list[float]) -> float:
    finite = [v for v in vals if not math.isnan(v)]
    return float(np.mean(finite)) if finite else float("nan")


def quantum_i2_collision_nats(states: list[np.ndarray] | np.ndarray) -> dict[str, float]:
    """Compute exact collision-entropy Renyi-2 mutual information in nats:
        I_2^coll(X:Q) = ln( (1/K) sum_a Tr[sigma_a^2] / Tr[bar_sigma^2] ).
    Also computes Petz-D2 relative to maximally mixed I_n / 2^n and (when full-rank)
    relative to bar_sigma.
    """
    arr = np.asarray(states) if isinstance(states, list) else states
    d = arr.shape[1]
    purities = np.real(np.sum(arr * arr.conj(), axis=(1, 2)))
    mean_purity = float(np.mean(purities))
    bar_sigma = np.mean(arr, axis=0)
    bar_purity = float(np.real(np.sum(bar_sigma * bar_sigma.conj())))

    ratio = max(mean_purity / max(bar_purity, 1e-30), 1.0)
    i2_coll = math.log(ratio)
    d2_maxmix = math.log(max(d * mean_purity, 1.0))

    herm_bar = 0.5 * (bar_sigma + bar_sigma.conj().T)
    eigvals = np.linalg.eigvalsh(herm_bar)
    min_eig = float(np.min(eigvals))
    if min_eig > 1e-10:
        inv_bar = np.linalg.inv(herm_bar)
        # Tr[s @ s @ inv_bar] = sum( (s @ s) * inv_bar.T )
        sq = np.matmul(arr, arr)
        petz_vals = np.real(np.einsum("kij,ji->k", sq, inv_bar))
        d2_petz_mean = math.log(max(float(np.mean(petz_vals)), 1.0))
    else:
        d2_petz_mean = float("nan")

    return {
        "i2_coll_nats": i2_coll,
        "d2_petz_maxmix_nats": d2_maxmix,
        "d2_petz_mean_nats": d2_petz_mean,
        "mean_purity": mean_purity,
        "bar_purity": bar_purity,
    }


def _binary_povm_plus_probs(exps: np.ndarray, obs: str) -> np.ndarray:
    """Return outcome probability p_theta(+ | x) = (1 + f_theta(x)/B_O)/2 (or <Pi_0> for Pi0)."""
    if obs == "Pi0":
        return np.clip(exps, 0.0, 1.0)
    return np.clip(0.5 * (1.0 + exps), 0.0, 1.0)


def classical_post_mi_nats(exps: np.ndarray, obs: str) -> dict[str, float]:
    """Compute post-measurement Shannon I(X;Y_hat), chi^2 Renyi-2 I_2^chi2(X;Y_hat),
    and collision I_2^coll(X;Y_hat) in nats for the binary POVM.
    """
    p1 = _binary_povm_plus_probs(exps, obs)
    p0 = 1.0 - p1
    p1_bar = float(np.mean(p1))
    p0_bar = 1.0 - p1_bar

    if p1_bar <= 1e-15 or p0_bar <= 1e-15:
        return {
            "i_shannon_post_nats": 0.0,
            "i2_chi2_post_nats": 0.0,
            "i2_coll_post_nats": 0.0,
        }

    # Exact Shannon MI in nats
    kl = np.zeros_like(p1)
    m1 = p1 > 0.0
    m0 = p0 > 0.0
    kl[m1] += p1[m1] * np.log(p1[m1] / p1_bar)
    kl[m0] += p0[m0] * np.log(p0[m0] / p0_bar)
    i_shannon = float(np.mean(kl))

    # Exact chi^2 upper bound I_2^chi2 = ln(1 + Var(p1) / (p1_bar * p0_bar))
    chi2_mean = float(np.var(p1) / (p1_bar * p0_bar))
    i2_chi2 = math.log(1.0 + max(chi2_mean, 0.0))

    # Exact collision MI
    mean_coll_cond = float(np.mean(p1 * p1 + p0 * p0))
    bar_coll = p1_bar * p1_bar + p0_bar * p0_bar
    i2_coll_post = math.log(max(mean_coll_cond / max(bar_coll, 1e-30), 1.0))

    return {
        "i_shannon_post_nats": max(i_shannon, 0.0),
        "i2_chi2_post_nats": max(i2_chi2, 0.0),
        "i2_coll_post_nats": max(i2_coll_post, 0.0),
    }


# ---------------------------------------------------------------------------
# Experiments 1-4
# ---------------------------------------------------------------------------
def run_exp1(rng: np.random.Generator, quick: bool) -> list[dict[str, Any]]:
    """Exp 1: Variance of <O> and middle-layer gradient vs depth & n."""
    ns = [4, 6] if quick else [4, 6, 8]
    depths = [1, 2, 4, 8] if quick else [1, 2, 4, 8, 12]
    n_init = 24 if quick else 48
    n_inputs = 4 if quick else 6

    model_groups = [
        ("ModelA_polyDLA", ("Z0",), run_model_a_sv_batch, num_params_model_a),
        ("ModelB_HEA", ("Z0", "Zall", "Pi0"), run_model_b_sv_batch, num_params_model_b),
    ]

    rows: list[dict[str, Any]] = []
    for n in ns:
        xs = rng.uniform(-math.pi, math.pi, size=(n_inputs, n))
        xs_rep = np.repeat(xs, n_init, axis=0)
        for depth in depths:
            l_mid = depth // 2
            for model_name, obs_list, model_batch_fn, n_param_fn in model_groups:
                p = n_param_fn(n, depth)
                p_idx = l_mid * (2 * n - 1 if model_name == "ModelA_polyDLA" else 2 * n)

                thetas = rng.uniform(-math.pi, math.pi, size=(n_init, p))
                th_rep = np.tile(thetas, (n_inputs, 1))
                th_p = th_rep.copy()
                th_p[:, p_idx] += 0.5 * math.pi
                th_m = th_rep.copy()
                th_m[:, p_idx] -= 0.5 * math.pi

                psi = model_batch_fn(xs_rep, th_rep, depth)
                psi_p = model_batch_fn(xs_rep, th_p, depth)
                psi_m = model_batch_fn(xs_rep, th_m, depth)

                for obs in obs_list:
                    vals = expectation_sv_batch(psi, obs, n).reshape(n_inputs, n_init)
                    fp = expectation_sv_batch(psi_p, obs, n).reshape(n_inputs, n_init)
                    fm = expectation_sv_batch(psi_m, obs, n).reshape(n_inputs, n_init)
                    grads = 0.5 * (fp - fm)
                    rows.append(
                        {
                            "n": n,
                            "depth": depth,
                            "model": model_name,
                            "observable": obs,
                            "num_params": p,
                            "var_expectation": float(np.mean(np.var(vals, axis=1))),
                            "var_grad_mid": float(np.mean(np.var(grads, axis=1))),
                            "haar_2design_var_theory": haar_2design_variance(obs, n),
                        }
                    )
    return rows


def run_exp2(rng: np.random.Generator, quick: bool) -> list[dict[str, Any]]:
    """Exp 2: Pre-measurement I_2(X:Q) vs post-measurement I(X;Y_hat) under unitary evolution & noise."""
    ns = [4, 6] if quick else [4, 6, 8]
    p_deps = [0.0, 0.15, 0.30] if quick else [0.0, 0.05, 0.15, 0.30]
    depth = 6

    rows: list[dict[str, Any]] = []
    for n in ns:
        k_inputs = 6 if (quick or n == 8) else 16
        n_draws = 1 if (quick or n == 8) else 2
        xs = rng.uniform(-math.pi, math.pi, size=(k_inputs, n))
        enc_psis = encode_statevector_batch(xs)
        enc_dms = np.einsum("ki,kj->kij", enc_psis, enc_psis.conj())
        enc_qmi = quantum_i2_collision_nats(enc_dms)
        enc_exps = expectation_dm_batch(enc_dms, "Z0", n)
        enc_cmi = classical_post_mi_nats(enc_exps, "Z0")
        rows.append(
            {
                "n": n,
                "depth": 0,
                "model": "Encoding_Baseline",
                "observable": "Z0",
                "p_dep": 0.0,
                **enc_qmi,
                **enc_cmi,
                "var_x_expectation": float(np.var(enc_exps)),
            }
        )

        thetas_a = [rng.uniform(-math.pi, math.pi, size=num_params_model_a(n, depth)) for _ in range(n_draws)]
        thetas_b = [rng.uniform(-math.pi, math.pi, size=num_params_model_b(n, depth)) for _ in range(n_draws)]

        for p_dep in p_deps:
            q_list_a, c_list_a, v_list_a = [], [], []
            for th in thetas_a:
                dms = run_model_a_dm_batch(xs, th, depth, p_dep=p_dep)
                q_list_a.append(quantum_i2_collision_nats(dms))
                exps = expectation_dm_batch(dms, "Z0", n)
                c_list_a.append(classical_post_mi_nats(exps, "Z0"))
                v_list_a.append(float(np.var(exps)))
            rows.append(
                {
                    "n": n,
                    "depth": depth,
                    "model": "ModelA_polyDLA",
                    "observable": "Z0",
                    "p_dep": p_dep,
                    **{k: _safe_nanmean([d[k] for d in q_list_a]) for k in q_list_a[0]},
                    **{k: float(np.mean([d[k] for d in c_list_a])) for k in c_list_a[0]},
                    "var_x_expectation": float(np.mean(v_list_a)),
                }
            )

            dms_b_draws = [run_model_b_dm_batch(xs, th, depth, p_dep=p_dep) for th in thetas_b]
            q_list_b = [quantum_i2_collision_nats(dms) for dms in dms_b_draws]
            q_avg_b = {k: _safe_nanmean([d[k] for d in q_list_b]) for k in q_list_b[0]}
            for obs in ("Z0", "Zall"):
                c_list_b, v_list_b = [], []
                for dms in dms_b_draws:
                    exps = expectation_dm_batch(dms, obs, n)
                    c_list_b.append(classical_post_mi_nats(exps, obs))
                    v_list_b.append(float(np.var(exps)))
                rows.append(
                    {
                        "n": n,
                        "depth": depth,
                        "model": "ModelB_HEA",
                        "observable": obs,
                        "p_dep": p_dep,
                        **q_avg_b,
                        **{k: float(np.mean([d[k] for d in c_list_b])) for k in c_list_b[0]},
                        "var_x_expectation": float(np.mean(v_list_b)),
                    }
                )
    return rows


def run_exp3(rng: np.random.Generator, quick: bool) -> list[dict[str, Any]]:
    """Exp 3: Exact QFIM, binary-POVM CFIM, inverse-FIM, and finite-shot gradient SNR."""
    ns = [4, 6] if quick else [4, 6, 8]
    n_init = 16 if quick else 48
    n_shots_list = [10, 100, 1000, 10000] if quick else [10, 100, 1000, 10000, 100000]
    n_shot_trials = 16 if quick else 32

    rows: list[dict[str, Any]] = []
    for n in ns:
        depth = 2 * n
        x = rng.uniform(-math.pi, math.pi, size=n)
        xs_rep = np.repeat(x[None, :], n_init, axis=0)
        l_mid = depth // 2
        for model_name, obs_list, model_batch_fn, n_param_fn in (
            ("ModelA_polyDLA", ("Z0",), run_model_a_sv_batch, num_params_model_a),
            ("ModelB_HEA", ("Z0", "Zall"), run_model_b_sv_batch, num_params_model_b),
        ):
            p = n_param_fn(n, depth)
            p_idx = l_mid * (2 * n - 1 if model_name == "ModelA_polyDLA" else 2 * n)

            thetas = rng.uniform(-math.pi, math.pi, size=(n_init, p))
            th_pi = thetas.copy()
            th_pi[:, p_idx] += math.pi
            th_p = thetas.copy()
            th_p[:, p_idx] += 0.5 * math.pi
            th_m = thetas.copy()
            th_m[:, p_idx] -= 0.5 * math.pi

            psi = model_batch_fn(xs_rep, thetas, depth)
            psi_pi = model_batch_fn(xs_rep, th_pi, depth)
            psi_p = model_batch_fn(xs_rep, th_p, depth)
            psi_m = model_batch_fn(xs_rep, th_m, depth)
            overlaps = np.abs(np.sum(psi.conj() * psi_pi, axis=1))
            qfi_vals = np.maximum(0.0, 1.0 - overlaps * overlaps)
            mean_qfi = float(np.mean(qfi_vals))

            for obs in obs_list:
                f_vals = expectation_sv_batch(psi, obs, n)
                f_p = expectation_sv_batch(psi_p, obs, n)
                f_m = expectation_sv_batch(psi_m, obs, n)
                g_mid = 0.5 * (f_p - f_m)

                denom = np.maximum(1.0 - f_vals * f_vals, 1e-12)
                cfi_vals = (g_mid * g_mid) / denom
                var_p = np.maximum(1.0 - f_p * f_p, 0.0)
                var_m = np.maximum(1.0 - f_m * f_m, 0.0)
                shot_var_unit_vals = 0.25 * (var_p + var_m)

                mean_cfi = float(np.mean(cfi_vals))
                mean_grad_sq = float(np.mean(g_mid * g_mid))
                mean_shot_unit = float(np.mean(shot_var_unit_vals))
                inv_cfi = 1.0 / max(mean_cfi, 1e-18)

                p_plus_arr = np.clip(0.5 * (1.0 + f_p), 0.0, 1.0)
                p_minus_arr = np.clip(0.5 * (1.0 + f_m), 0.0, 1.0)

                for m_shots in n_shots_list:
                    snr_analytical = mean_grad_sq / max(mean_shot_unit / m_shots, 1e-18)
                    kp = rng.binomial(m_shots, p_plus_arr[:, None], size=(n_init, n_shot_trials))
                    km = rng.binomial(m_shots, p_minus_arr[:, None], size=(n_init, n_shot_trials))
                    fp_hat = 2.0 * (kp / float(m_shots)) - 1.0
                    fm_hat = 2.0 * (km / float(m_shots)) - 1.0
                    g_hat = 0.5 * (fp_hat - fm_hat)
                    emp_shot_var = float(np.mean(np.var(g_hat, axis=1)))
                    snr_empirical = mean_grad_sq / max(emp_shot_var, 1e-18)

                    rows.append(
                        {
                            "n": n,
                            "depth": depth,
                            "model": model_name,
                            "observable": obs,
                            "m_shots": m_shots,
                            "qfi_mid": mean_qfi,
                            "cfi_mid": mean_cfi,
                            "inv_mean_cfi_mid": inv_cfi,
                            "mean_grad_sq": mean_grad_sq,
                            "snr_analytical": snr_analytical,
                            "snr_empirical": snr_empirical,
                        }
                    )
    return rows


def _target_labels(xs: np.ndarray) -> np.ndarray:
    """Realizable structured binary label y(x) = sign(cos(x_0) - sin(x_0)*sin(x_1)) in {-1, +1}."""
    score = np.cos(xs[:, 0]) - np.sin(xs[:, 0]) * np.sin(xs[:, 1])
    return np.where(score >= 0.0, 1.0, -1.0)


def _eval_dataset(
    model_batch_fn: Any,
    xs: np.ndarray,
    ys: np.ndarray,
    theta: np.ndarray,
    depth: int,
    obs: str,
) -> tuple[float, float, float, np.ndarray]:
    n = xs.shape[1]
    th_rep = np.broadcast_to(theta[None, :], (xs.shape[0], theta.shape[0]))
    preds = expectation_sv_batch(model_batch_fn(xs, th_rep, depth), obs, n)
    loss = float(np.mean(0.25 * (preds - ys) ** 2))
    det_threshold_acc = float(np.mean(np.where(preds >= 0.0, 1.0, -1.0) == ys))
    p_plus = _binary_povm_plus_probs(preds, obs)
    # Exact single-shot randomized binary-POVM 0-1 risk:
    # Pr[Y_hat != Y | x, y] = p_theta(-sign(y) | x) = (1 - y * f_theta(x)/B_O) / 2
    povm_risk_01 = float(np.mean(np.where(ys > 0.0, 1.0 - p_plus, p_plus)))
    return loss, det_threshold_acc, povm_risk_01, preds


def _prefix_cached_param_shift(
    model_name: str,
    xb: np.ndarray,
    theta: np.ndarray,
    depth: int,
    obs: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact layer-prefix-cached parameter-shift expectations (zero approximation)."""
    bs, n = xb.shape
    per_layer = 2 * n - 1 if model_name == "ModelA_polyDLA" else 2 * n
    n_params = per_layer * depth
    tail_fn = _run_model_a_sv_tail if model_name == "ModelA_polyDLA" else _run_model_b_sv_tail

    psi = encode_statevector_batch(xb)
    prefixes: list[np.ndarray] = []
    for layer_idx in range(depth):
        prefixes.append(psi.copy())
        th_layer = np.broadcast_to(
            theta[None, layer_idx * per_layer : (layer_idx + 1) * per_layer],
            (bs, per_layer),
        )
        psi = tail_fn(psi, th_layer, 0, 1, n)

    f_0 = expectation_sv_batch(psi, obs, n)
    fp = np.empty((n_params, bs), dtype=np.float64)
    fm = np.empty((n_params, bs), dtype=np.float64)
    eye_l = np.eye(per_layer, dtype=np.float64) * (0.5 * math.pi)
    for layer_idx in range(depth):
        th_tail_base = theta[layer_idx * per_layer :]
        th_l_p = th_tail_base[None, :].repeat(per_layer, axis=0)
        th_l_p[:, :per_layer] += eye_l
        th_l_m = th_tail_base[None, :].repeat(per_layer, axis=0)
        th_l_m[:, :per_layer] -= eye_l
        both_th = np.vstack([th_l_p, th_l_m])
        psi_rep = np.tile(prefixes[layer_idx], (2 * per_layer, 1))
        th_rep = np.repeat(both_th, bs, axis=0)
        psi_out = tail_fn(psi_rep, th_rep, layer_idx, depth, n)
        exps = expectation_sv_batch(psi_out, obs, n).reshape(2 * per_layer, bs)
        fp[layer_idx * per_layer : (layer_idx + 1) * per_layer] = exps[:per_layer]
        fm[layer_idx * per_layer : (layer_idx + 1) * per_layer] = exps[per_layer:]
    return f_0, fp, fm


def _train_finite_shot_adam(
    model_name: str,
    n_params: int,
    depth: int,
    obs: str,
    xs_train: np.ndarray,
    ys_train: np.ndarray,
    m_shots: int,
    n_steps: int,
    lr: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Train via batched parameter-shift gradients using exact binomial shot sampling."""
    m = xs_train.shape[0]
    theta = rng.uniform(-math.pi, math.pi, size=n_params)
    m_adam = np.zeros(n_params, dtype=np.float64)
    v_adam = np.zeros(n_params, dtype=np.float64)
    b1, b2, eps = 0.9, 0.999, 1e-8

    batch_size = min(m, 4)
    for step in range(1, n_steps + 1):
        if batch_size < m:
            idx_b = rng.choice(m, size=batch_size, replace=False)
            xb, yb = xs_train[idx_b], ys_train[idx_b]
        else:
            xb, yb = xs_train, ys_train
        bs = xb.shape[0]

        f0_ex, fp_ex, fm_ex = _prefix_cached_param_shift(model_name, xb, theta, depth, obs)
        all_exact = np.concatenate([f0_ex[None, :], fp_ex, fm_ex], axis=0).ravel()
        exps_shots = sample_povm_expectation_batch(all_exact, obs, m_shots, rng).reshape(1 + 2 * n_params, bs)

        f_hats = exps_shots[0]
        fp = exps_shots[1 : 1 + n_params]
        fm = exps_shots[1 + n_params :]
        dloss_df = 0.5 * (f_hats - yb) / float(bs)
        grad = 0.5 * ((fp - fm) @ dloss_df)

        m_adam = b1 * m_adam + (1.0 - b1) * grad
        v_adam = b2 * v_adam + (1.0 - b2) * (grad * grad)
        m_hat = m_adam / (1.0 - b1 ** step)
        v_hat = v_adam / (1.0 - b2 ** step)
        theta -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return theta


def run_exp4(rng: np.random.Generator, quick: bool) -> list[dict[str, Any]]:
    """Exp 4: Finite-shot training, true vs empirical risk, accuracy, and post-MI I_2(X:Y_hat)."""
    m_test = 200 if quick else 400
    n_steps = 10 if quick else 12

    tasks: list[tuple[int, int, int]] = (
        [(6, 32, 20), (6, 64, 200), (4, 32, 100)]
        if quick
        else [
            (6, 16, 10),
            (6, 32, 50),
            (6, 64, 200),
            (6, 128, 1000),
            (4, 64, 100),
            (8, 64, 100),
        ]
    )

    seen: set[tuple[int, int, int]] = set()
    unique_tasks: list[tuple[int, int, int]] = []
    for t in tasks:
        if t not in seen:
            seen.add(t)
            unique_tasks.append(t)

    test_sets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for n, _, _ in unique_tasks:
        if n not in test_sets:
            x_te = rng.uniform(-math.pi, math.pi, size=(m_test, n))
            y_te = _target_labels(x_te)
            test_sets[n] = (x_te, y_te)

    rows: list[dict[str, Any]] = []
    for n, m, m_shots in unique_tasks:
        x_tr = rng.uniform(-math.pi, math.pi, size=(m, n))
        y_tr = _target_labels(x_tr)
        x_te, y_te = test_sets[n]
        r_const = float(min(np.mean(y_te == 1.0), np.mean(y_te == -1.0)))

        depth_b = min(2 * n, 8)
        configs = [
            ("ModelA_polyDLA", "Z0", run_model_a_sv_batch, num_params_model_a(n, 3), 3, 0.25),
            ("ModelB_HEA", "Zall", run_model_b_sv_batch, num_params_model_b(n, depth_b), depth_b, 0.08),
        ]

        for model_name, obs, model_batch_fn, n_params, depth, lr in configs:
            th_hat = _train_finite_shot_adam(
                model_name, n_params, depth, obs, x_tr, y_tr, m_shots, n_steps, lr, rng
            )
            emp_risk, train_det_acc, _, _ = _eval_dataset(model_batch_fn, x_tr, y_tr, th_hat, depth, obs)
            true_risk, det_threshold_acc, povm_risk_01, te_preds = _eval_dataset(
                model_batch_fn, x_te, y_te, th_hat, depth, obs
            )
            cmi = classical_post_mi_nats(te_preds, obs)
            gen_gap = abs(true_risk - emp_risk)
            povm_acc = 1.0 - povm_risk_01
            delta_util_povm = max(0.0, r_const - povm_risk_01)
            pinsker_mi_bound = math.sqrt(0.5 * cmi["i_shannon_post_nats"])
            util_adv_det = max(0.0, det_threshold_acc - (1.0 - r_const))

            rows.append(
                {
                    "n": n,
                    "depth": depth,
                    "model": model_name,
                    "observable": obs,
                    "m_train": m,
                    "m_shots": m_shots,
                    "total_shot_budget": m * m_shots,
                    "emp_risk": emp_risk,
                    "true_risk": true_risk,
                    "gen_gap": gen_gap,
                    "train_det_acc": train_det_acc,
                    "det_threshold_acc": det_threshold_acc,
                    "povm_risk_01": povm_risk_01,
                    "povm_acc": povm_acc,
                    "r_const_01": r_const,
                    "delta_util_povm": delta_util_povm,
                    "pinsker_mi_bound": pinsker_mi_bound,
                    "util_adv_det": util_adv_det,
                    "var_x_pred": float(np.var(te_preds)),
                    **cmi,
                }
            )
    return rows


# ---------------------------------------------------------------------------
# CSV / JSON persistence & plotting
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
    exp1: list[dict[str, Any]],
    exp2: list[dict[str, Any]],
    exp3: list[dict[str, Any]],
    exp4: list[dict[str, Any]],
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(
            f"Warning: matplotlib unavailable ({exc}); skipping figure generation ({out_path.name}).",
            file=sys.stderr,
        )
        return False

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 7.5,
            "figure.dpi": 150,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))

    # Panel (a): Concentration scaling vs n at max depth
    ax = axes[0, 0]
    max_d = max(r["depth"] for r in exp1)
    for model, obs, label, marker, ls in [
        ("ModelA_polyDLA", "Z0", "Model A ($\\mathfrak{so}(2n)$, $Z_0$)", "o", "-"),
        ("ModelB_HEA", "Z0", "Model B (HEA, $Z_0$)", "s", "--"),
        ("ModelB_HEA", "Zall", "Model B (HEA, $Z^{\\otimes n}$)", "^", "-."),
        ("ModelB_HEA", "Pi0", "Model B (HEA, $\\Pi_0$)", "D", ":"),
    ]:
        sub = sorted([r for r in exp1 if r["depth"] == max_d and r["model"] == model and r["observable"] == obs], key=lambda x: x["n"])
        if sub:
            ax.semilogy([r["n"] for r in sub], [max(r["var_grad_mid"], 1e-12) for r in sub], marker=marker, linestyle=ls, label=label)
    ns_all = sorted({r["n"] for r in exp1})
    ax.semilogy(ns_all, [1.0 / ((1 << n) + 1) for n in ns_all], "k:", alpha=0.7, label="Haar 2-design $1/(2^n+1)$")
    ax.set_title(f"(a) Gradient Variance vs. Qubits ($L_{{\\mathrm{{depth}}}}={max_d}$)")
    ax.set_xlabel("Qubits $n$")
    ax.set_ylabel(r"$\mathbb{E}_{x}[\mathrm{Var}_{\theta}[\partial_{\theta_{\mathrm{mid}}} f_{\theta}(x)]]$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    # Panel (b): Pre-measurement I_2(X:Q) vs Post-measurement I(X;Y_hat) vs p_dep (n=6)
    ax = axes[0, 1]
    n_ref = 6 if any(r["n"] == 6 for r in exp2) else ns_all[-1]
    exp2_depth = next((r["depth"] for r in exp2 if r["n"] == n_ref and r["depth"] > 0), 6)
    for model, obs, key, label, marker, ls in [
        ("ModelA_polyDLA", "Z0", "i2_coll_nats", "Model A pre-$I_2^{\\mathrm{coll}}(X:Q)$", "o", "-"),
        ("ModelB_HEA", "Z0", "i2_coll_nats", "Model B pre-$I_2^{\\mathrm{coll}}(X:Q)$", "s", "-"),
        ("ModelA_polyDLA", "Z0", "i_shannon_post_nats", "Model A post-$I(X;\\hat{Y})$ ($Z_0$)", "o", "--"),
        ("ModelB_HEA", "Z0", "i_shannon_post_nats", "Model B post-$I(X;\\hat{Y})$ ($Z_0$)", "s", "--"),
        ("ModelB_HEA", "Zall", "i_shannon_post_nats", "Model B post-$I(X;\\hat{Y})$ ($Z^{\\otimes n}$)", "^", ":"),
    ]:
        sub = sorted([r for r in exp2 if r["n"] == n_ref and r["model"] == model and r["observable"] == obs], key=lambda x: x["p_dep"])
        if sub:
            ax.plot([r["p_dep"] for r in sub], [r[key] for r in sub], marker=marker, linestyle=ls, label=label)
    ax.set_title(f"(b) Pre- vs. Post-Measurement MI ($n={n_ref}, L_{{\\mathrm{{depth}}}}={exp2_depth}$)")
    ax.set_xlabel("Single-qubit depolarizing rate $p_{\\mathrm{dep}}$")
    ax.set_ylabel("Mutual Information (nats)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    # Panel (c): Finite-shot gradient SNR vs M_shots
    ax = axes[1, 0]
    for model, obs, n_val, marker, ls in [
        ("ModelA_polyDLA", "Z0", 4, "o", "-"),
        ("ModelA_polyDLA", "Z0", 6, "o", "--"),
        ("ModelB_HEA", "Z0", 4, "s", "-"),
        ("ModelB_HEA", "Z0", 6, "s", "--"),
        ("ModelB_HEA", "Zall", 6, "^", ":"),
    ]:
        sub = sorted([r for r in exp3 if r["model"] == model and r["observable"] == obs and r["n"] == n_val], key=lambda x: x["m_shots"])
        if sub:
            short = "A" if "ModelA" in model else "B"
            ax.loglog([r["m_shots"] for r in sub], [max(r["snr_empirical"], 1e-8) for r in sub], marker=marker, linestyle=ls, label=f"Model {short} ($n={n_val}$, {obs})")
    ax.axhline(1.0, color="k", linestyle=":", alpha=0.6, label="SNR = 1 threshold")
    ax.set_title("(c) Empirical Parameter-Shift Gradient SNR vs. $M_{\\mathrm{shots}}$")
    ax.set_xlabel("Shots per circuit evaluation $M_{\\mathrm{shots}}$")
    ax.set_ylabel("Empirical Gradient SNR")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best")

    # Panel (d): Generalization gap & test accuracy vs budget (n=6)
    ax = axes[1, 1]
    sub_a = sorted([r for r in exp4 if r["n"] == n_ref and r["model"] == "ModelA_polyDLA"], key=lambda x: x["total_shot_budget"])
    sub_b = sorted([r for r in exp4 if r["n"] == n_ref and r["model"] == "ModelB_HEA"], key=lambda x: x["total_shot_budget"])
    if sub_a:
        ax.semilogx([r["total_shot_budget"] for r in sub_a], [r["det_threshold_acc"] for r in sub_a], "o-", label="Model A ($Z_0$) det. acc.")
        ax.semilogx([r["total_shot_budget"] for r in sub_a], [r["povm_acc"] for r in sub_a], "o:", alpha=0.85, label="Model A ($Z_0$) POVM acc.")
        ax.semilogx([r["total_shot_budget"] for r in sub_a], [r["gen_gap"] for r in sub_a], "o--", label="Model A $|R - \\hat{R}_S|$")
    if sub_b:
        ax.semilogx([r["total_shot_budget"] for r in sub_b], [r["det_threshold_acc"] for r in sub_b], "s-", label="Model B ($Z^{\\otimes n}$) det. acc.")
        ax.semilogx([r["total_shot_budget"] for r in sub_b], [r["povm_acc"] for r in sub_b], "s:", alpha=0.85, label="Model B ($Z^{\\otimes n}$) POVM acc.")
        ax.semilogx([r["total_shot_budget"] for r in sub_b], [r["gen_gap"] for r in sub_b], "s--", label="Model B $|R - \\hat{R}_S|$")
    ax.axhline(0.5, color="k", linestyle=":", alpha=0.6, label="Random-guess baseline")
    ax.set_title(f"(d) Generalization Gap vs. Utility ($n={n_ref}$)")
    ax.set_xlabel("Shot-sample budget $m \\cdot M_{\\mathrm{shots}}$")
    ax.set_ylabel("Test Accuracy / Risk Gap")
    ax.set_ylim(-0.04, 0.98)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.27), ncol=2, fontsize=7.0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Qiskit circuit construction, OpenQASM 3 export & cross-verification
# ---------------------------------------------------------------------------
def build_qiskit_circuit_model_a(
    x: np.ndarray,
    theta: np.ndarray,
    depth: int,
    *,
    measure: bool = False,
    barrier: bool = False,
) -> Any:
    """Build Model A (Poly-DLA so(2n)) as a Qiskit QuantumCircuit (qubit 0 = LSB in Qiskit)."""
    from qiskit import QuantumCircuit

    n = int(len(x))
    expected_params = num_params_model_a(n, depth)
    if len(theta) != expected_params:
        raise ValueError(f"Expected {expected_params} parameters for Model A, got {len(theta)}.")

    qc = QuantumCircuit(n, name=f"model_a_n{n}_d{depth}")
    for j in range(n):
        qc.ry(float(x[j]), j)
    if barrier:
        qc.barrier()

    idx = 0
    for _ in range(depth):
        for j in range(n):
            qc.rz(float(theta[idx]), j)
            idx += 1
        for j in range(n - 1):
            qc.rxx(float(theta[idx]), j, j + 1)
            idx += 1
        if barrier:
            qc.barrier()

    if measure:
        qc.measure_all()
    return qc


def build_qiskit_circuit_model_b(
    x: np.ndarray,
    theta: np.ndarray,
    depth: int,
    *,
    measure: bool = False,
    barrier: bool = False,
) -> Any:
    """Build Model B (Exp-DLA su(2^n) HEA) as a Qiskit QuantumCircuit."""
    from qiskit import QuantumCircuit

    n = int(len(x))
    expected_params = num_params_model_b(n, depth)
    if len(theta) != expected_params:
        raise ValueError(f"Expected {expected_params} parameters for Model B, got {len(theta)}.")

    qc = QuantumCircuit(n, name=f"model_b_n{n}_d{depth}")
    for j in range(n):
        qc.ry(float(x[j]), j)
    if barrier:
        qc.barrier()

    pairs = _model_b_pairs(n)
    idx = 0
    for _ in range(depth):
        for j in range(n):
            qc.ry(float(theta[idx]), j)
            idx += 1
        for j in range(n):
            qc.rz(float(theta[idx]), j)
            idx += 1
        for q1, q2 in pairs:
            qc.cz(q1, q2)
        if barrier:
            qc.barrier()

    if measure:
        qc.measure_all()
    return qc


def build_qiskit_circuit(
    model_name: str,
    x: np.ndarray,
    theta: np.ndarray,
    depth: int,
    *,
    measure: bool = False,
    barrier: bool = False,
) -> Any:
    """Dispatch Qiskit QuantumCircuit construction for ModelA_polyDLA or ModelB_HEA."""
    if model_name == "ModelA_polyDLA":
        return build_qiskit_circuit_model_a(x, theta, depth, measure=measure, barrier=barrier)
    if model_name == "ModelB_HEA":
        return build_qiskit_circuit_model_b(x, theta, depth, measure=measure, barrier=barrier)
    raise ValueError(f"Unknown model_name: {model_name}")


def build_qiskit_loschmidt_echo_circuit(
    model_name: str,
    x: np.ndarray,
    theta: np.ndarray,
    depth: int,
    param_idx: int,
    *,
    shift: float = math.pi,
    measure: bool = True,
) -> Any:
    """Build compute-uncompute Loschmidt-echo circuit U(theta, x)^dag U(theta + shift*e_a, x)|0>^n
    so measuring Pr[0^n] yields |<psi(theta)|psi(theta + shift*e_a)>|^2 for hardware QFI estimation.
    """
    theta_shifted = np.array(theta, dtype=np.float64, copy=True)
    theta_shifted[param_idx] += shift
    qc_base = build_qiskit_circuit(model_name, x, theta, depth, measure=False, barrier=False)
    qc_shifted = build_qiskit_circuit(model_name, x, theta_shifted, depth, measure=False, barrier=False)
    qc_echo = qc_shifted.compose(qc_base.inverse(), inplace=False)
    qc_echo.name = f"echo_{model_name}_p{param_idx}"
    if measure:
        qc_echo.measure_all()
    return qc_echo


def qiskit_observable(obs: str, n: int) -> Any:
    """Return exact little-endian Qiskit SparsePauliOp for Z0, Zall, or Pi0."""
    from qiskit.quantum_info import SparsePauliOp

    if obs == "Z0":
        return SparsePauliOp("I" * (n - 1) + "Z")
    if obs == "Zall":
        return SparsePauliOp("Z" * n)
    if obs == "Pi0":
        proj0 = SparsePauliOp(["I", "Z"], coeffs=[0.5, 0.5])
        op = proj0
        for _ in range(n - 1):
            op = op.tensor(proj0)
        return op
    raise ValueError(f"Unknown observable: {obs}")


def expectation_from_counts(counts: dict[str, int], obs: str, n: int) -> float:
    """Convert Qiskit little-endian bitstring counts into exact empirical expectation values."""
    if not counts:
        raise ValueError("Measurement counts dictionary is empty.")
    if obs not in ("Z0", "Zall", "Pi0"):
        raise ValueError(f"Unknown observable: {obs}")

    total = sum(int(v) for v in counts.values())
    if total <= 0:
        raise ValueError(f"Total shot count must be positive, got {total}.")

    zero_str = "0" * n
    acc = 0.0
    for bitstring, count in counts.items():
        bits = bitstring.replace(" ", "")
        if len(bits) != n:
            raise ValueError(f"Expected bitstring of length {n}, got {bitstring!r}.")
        c = float(count)
        if obs == "Z0":
            acc += c if bits[-1] == "0" else -c
        elif obs == "Zall":
            acc += c if (bits.count("1") % 2 == 0) else -c
        else:  # Pi0
            if bits == zero_str:
                acc += c
    return acc / float(total)


def export_openqasm3(qc: Any, *, validate: bool = True) -> str:
    """Export a Qiskit QuantumCircuit to OpenQASM 3.0 and optionally validate via openqasm3.parse."""
    import openqasm3
    from qiskit import qasm3

    qasm_str = qasm3.dumps(qc)
    if validate:
        openqasm3.parse(qasm_str)
    return qasm_str


def verify_qiskit_and_qasm3(
    seed: int = 42,
    n: int = 4,
    depth: int = 3,
    *,
    shots: int = 4096,
    export_dir: Path | None = None,
) -> dict[str, Any]:
    """Cross-verify Qiskit Statevector, SparsePauliOp, StatevectorSampler, Loschmidt-echo QFI,
    and OpenQASM 3.0 round-trips against run.py's vectorized NumPy reference kernels.
    """
    import openqasm3
    import qiskit
    from qiskit import qasm3
    from qiskit.primitives import StatevectorSampler
    from qiskit.quantum_info import Statevector

    rng = np.random.default_rng(seed)
    x = rng.uniform(-math.pi, math.pi, size=n)
    sampler = StatevectorSampler(seed=seed)

    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)

    models_report: dict[str, Any] = {}
    exported_files: list[str] = []

    model_specs = [
        ("ModelA_polyDLA", "model_a_poly_dla", run_model_a_sv, num_params_model_a),
        ("ModelB_HEA", "model_b_hea", run_model_b_sv, num_params_model_b),
    ]

    for model_name, file_stem, np_sv_fn, n_param_fn in model_specs:
        p = n_param_fn(n, depth)
        theta = rng.uniform(-math.pi, math.pi, size=p)

        psi_np = np_sv_fn(x, theta, depth)
        qc = build_qiskit_circuit(model_name, x, theta, depth, measure=False, barrier=False)
        qc_meas = build_qiskit_circuit(model_name, x, theta, depth, measure=True, barrier=True)

        sv_qk = Statevector(qc)
        sv_diff = float(np.max(np.abs(sv_qk.reverse_qargs().data - psi_np)))
        if sv_diff >= 1e-12:
            raise AssertionError(f"{model_name} Statevector mismatch: {sv_diff}")

        qasm_logical = export_openqasm3(qc, validate=True)
        qasm_measured = export_openqasm3(qc_meas, validate=True)
        qc_rt = qasm3.loads(qasm_logical)
        qasm_rt_diff = float(np.max(np.abs(sv_qk.data - Statevector(qc_rt).data)))
        if qasm_rt_diff >= 1e-12:
            raise AssertionError(f"{model_name} OpenQASM 3 round-trip mismatch: {qasm_rt_diff}")

        # Verify Loschmidt-echo circuit against exact NumPy overlap
        th_pi = theta.copy()
        th_pi[0] += math.pi
        psi_pi_np = np_sv_fn(x, th_pi, depth)
        overlap_np = float(abs(np.vdot(psi_np, psi_pi_np)) ** 2)
        qc_echo_unmeas = build_qiskit_loschmidt_echo_circuit(
            model_name, x, theta, depth, 0, shift=math.pi, measure=False
        )
        qc_echo_meas = build_qiskit_loschmidt_echo_circuit(
            model_name, x, theta, depth, 0, shift=math.pi, measure=True
        )
        overlap_qk = float(abs(Statevector(qc_echo_unmeas).data[0]) ** 2)
        echo_diff = abs(overlap_qk - overlap_np)
        if echo_diff >= 1e-12:
            raise AssertionError(f"{model_name} Loschmidt echo mismatch: {echo_diff}")
        qasm_echo = export_openqasm3(qc_echo_meas, validate=True)

        # Sample measured circuit with StatevectorSampler
        counts = sampler.run([qc_meas], shots=shots).result()[0].data.meas.get_counts()

        obs_report: dict[str, Any] = {}
        for obs in ("Z0", "Zall", "Pi0"):
            exp_np = expectation_sv(psi_np, obs, n)
            exp_qk = float(np.real(sv_qk.expectation_value(qiskit_observable(obs, n))))
            exp_diff = abs(exp_qk - exp_np)
            if exp_diff >= 1e-12:
                raise AssertionError(f"{model_name} {obs} expectation mismatch: {exp_diff}")

            exp_sampled = expectation_from_counts(counts, obs, n)
            sigma = math.sqrt(max(1.0 - exp_np * exp_np, 0.0) / float(shots))
            tol = max(4.5 * sigma, 5.0 / float(shots))
            if abs(exp_sampled - exp_np) > tol:
                raise AssertionError(
                    f"{model_name} {obs} sampler deviation {abs(exp_sampled - exp_np)} > {tol}"
                )
            obs_report[obs] = {
                "numpy_exact": exp_np,
                "qiskit_exact": exp_qk,
                "abs_diff": exp_diff,
                "sampler_estimate": exp_sampled,
                "sampler_abs_err": abs(exp_sampled - exp_np),
            }

        if export_dir is not None:
            rel_base = export_dir.resolve().parent
            p_log = export_dir / f"{file_stem}_n{n}_d{depth}.qasm"
            p_meas = export_dir / f"{file_stem}_n{n}_d{depth}_measured.qasm"
            p_echo = export_dir / f"{file_stem}_n{n}_d{depth}_echo_measured.qasm"
            p_log.write_text(qasm_logical, encoding="utf-8")
            p_meas.write_text(qasm_measured, encoding="utf-8")
            p_echo.write_text(qasm_echo, encoding="utf-8")
            exported_files.extend(
                [
                    p_log.resolve().relative_to(rel_base).as_posix(),
                    p_meas.resolve().relative_to(rel_base).as_posix(),
                    p_echo.resolve().relative_to(rel_base).as_posix(),
                ]
            )

        models_report[model_name] = {
            "n": n,
            "depth": depth,
            "num_params": p,
            "statevector_max_abs_diff": sv_diff,
            "openqasm3_roundtrip_max_abs_diff": qasm_rt_diff,
            "loschmidt_echo_overlap_abs_diff": echo_diff,
            "qfi_diag0_exact": 1.0 - overlap_np,
            "observables": obs_report,
        }

    return {
        "passed": True,
        "seed": seed,
        "shots": shots,
        "qiskit_version": qiskit.__version__,
        "openqasm3_version": getattr(openqasm3, "__version__", "unknown"),
        "models": models_report,
        "exported_files": exported_files,
    }


def run_all(seed: int = 42, output_dir: Path | None = None, no_plot: bool = False, quick: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    exp1 = run_exp1(rng, quick=quick)
    exp2 = run_exp2(rng, quick=quick)
    exp3 = run_exp3(rng, quick=quick)
    exp4 = run_exp4(rng, quick=quick)

    write_csv(output_dir / "concentration_vs_depth_n.csv", exp1)
    write_csv(output_dir / "mutual_info_and_noise.csv", exp2)
    write_csv(output_dir / "fisher_and_shot_snr.csv", exp3)
    write_csv(output_dir / "generalization_tradeoff.csv", exp4)

    plot_path = output_dir / "concentration_generalization_tradeoff.png"
    if not no_plot:
        generate_figure(plot_path, exp1, exp2, exp3, exp4)

    elapsed = time.perf_counter() - t0
    summary = {
        "seed": seed,
        "quick": quick,
        "units": "nats (ln)",
        "elapsed_seconds": round(elapsed, 3),
        "counts": {
            "exp1_rows": len(exp1),
            "exp2_rows": len(exp2),
            "exp3_rows": len(exp3),
            "exp4_rows": len(exp4),
        },
        "exp1_max_depth": {
            f"{r['model']}_{r['observable']}_n{r['n']}": {
                "var_expectation": r["var_expectation"],
                "var_grad_mid": r["var_grad_mid"],
                "haar_2design_var_theory": r["haar_2design_var_theory"],
            }
            for r in exp1
            if r["depth"] == max(x["depth"] for x in exp1)
        },
        "exp2_noiseless_and_noisy_n6": [
            r for r in exp2 if r["n"] == (6 if any(x["n"] == 6 for x in exp2) else 4) and r["p_dep"] in (0.0, 0.15, 0.30)
        ],
        "exp3_m1000": [r for r in exp3 if r["m_shots"] == 1000],
        "exp4_summary": exp4,
    }
    (output_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Concentration-Generalization-Trainability PoC simulation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--verify-qiskit",
        action="store_true",
        help="Cross-verify Qiskit Statevector, SparsePauliOp, Sampler, and OpenQASM 3 against NumPy.",
    )
    parser.add_argument(
        "--export-qasm3",
        action="store_true",
        help="Run Qiskit cross-verification and export validated OpenQASM 3.0 (.qasm) files.",
    )
    parser.add_argument(
        "--qiskit-only",
        action="store_true",
        help="Run only Qiskit/OpenQASM 3 verification/export without re-running the full NumPy sweep.",
    )
    args = parser.parse_args()

    out_dir = args.output_dir if args.output_dir is not None else Path(__file__).resolve().parent / "results"
    if not args.qiskit_only:
        summary = run_all(seed=args.seed, output_dir=out_dir, no_plot=args.no_plot, quick=args.quick)
        print(f"Completed simulation in {summary['elapsed_seconds']:.2f}s (seed={summary['seed']}, units={summary['units']}).")

    if args.verify_qiskit or args.export_qasm3 or args.qiskit_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        export_dir = (out_dir / "qasm3") if args.export_qasm3 else None
        q_report = verify_qiskit_and_qasm3(seed=args.seed, export_dir=export_dir)
        (out_dir / "qiskit_verification.json").write_text(json.dumps(q_report, indent=2), encoding="utf-8")
        max_sv_diff = max(m["statevector_max_abs_diff"] for m in q_report["models"].values())
        max_rt_diff = max(m["openqasm3_roundtrip_max_abs_diff"] for m in q_report["models"].values())
        print(
            f"Verified Qiskit {q_report['qiskit_version']} + OpenQASM3 {q_report['openqasm3_version']} "
            f"(max_sv_diff={max_sv_diff:.2e}, max_qasm3_rt_diff={max_rt_diff:.2e}, "
            f"exported={len(q_report['exported_files'])})."
        )


if __name__ == "__main__":
    main()
