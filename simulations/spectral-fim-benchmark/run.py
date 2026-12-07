#!/usr/bin/env python3
r"""Spectral Fisher Information Benchmark Separating Generalization, Memorization & Trajectory Surrogates.

Tests theoretical claims and pre-registered falsification criteria in:
    research/foundations/spectral-fim-memorization-benchmark.md  (OQ-004, OQ-005)

Circuits evaluated at n in {4, 6, 8} (with n = 10 CFIM-only spot check, p <= 96):
  - ModelA_polyDLA    : V(x) + L=4 layers of {R_Z, R_XX}, O = Z_0, p = (2n - 1) * 4.
  - ModelB_HEA        : V(x) + L=4 layers of {R_Y, R_Z, CZ_ring_brickwall}, O in {Z_0, Z^{otimes n}}, p = 2n * 4.
  - DataReuploading_3L: L_enc=3 alternating layers of V(x) and 1 HEA layer, O = Z_0, p = 2n * 3.

All mutual-information and loss metrics use canonical natural logarithms (nats, ln).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Circuit structure & cached basis operators
# ---------------------------------------------------------------------------
PAULI_MATS = (
    np.eye(2, dtype=np.complex128),
    np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
)


def _build_cz_pauli_tables() -> tuple[np.ndarray, np.ndarray]:
    cz_2q = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
    cz_map = np.zeros((4, 4, 2), dtype=np.int64)
    cz_sign = np.zeros((4, 4), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            op = cz_2q @ np.kron(PAULI_MATS[a], PAULI_MATS[b]) @ cz_2q
            matched = False
            for a2 in range(4):
                for b2 in range(4):
                    cand = np.kron(PAULI_MATS[a2], PAULI_MATS[b2])
                    if np.allclose(op, cand):
                        cz_map[a, b] = [a2, b2]
                        cz_sign[a, b] = 1.0
                        matched = True
                    elif np.allclose(op, -cand):
                        cz_map[a, b] = [a2, b2]
                        cz_sign[a, b] = -1.0
                        matched = True
            if not matched:
                raise RuntimeError(f"Failed CZ Pauli table at ({a}, {b})")
    return cz_map, cz_sign


CZ_PAULI_MAP, CZ_PAULI_SIGN = _build_cz_pauli_tables()

_Z_SIGNS_CACHE: dict[int, np.ndarray] = {}
_CZ_MASK_CACHE: dict[int, np.ndarray] = {}


def _model_b_pairs(n: int) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = [(j, j + 1) for j in range(0, n - 1, 2)]
    pairs.extend((j, j + 1) for j in range(1, n - 1, 2))
    if n >= 3:
        pairs.append((0, n - 1))
    return pairs


def model_depth(model_name: str) -> int:
    if model_name in ("ModelA_polyDLA", "ModelB_HEA"):
        return 4
    if model_name == "DataReuploading_3L":
        return 3
    raise ValueError(f"Unknown model_name: {model_name}")


def num_params(model_name: str, n: int, depth: int | None = None) -> int:
    d_l = model_depth(model_name) if depth is None else depth
    if model_name == "ModelA_polyDLA":
        return (2 * n - 1) * d_l
    if model_name in ("ModelB_HEA", "DataReuploading_3L"):
        return 2 * n * d_l
    raise ValueError(f"Unknown model_name: {model_name}")


def get_z_signs(n: int) -> np.ndarray:
    if n not in _Z_SIGNS_CACHE:
        idx = np.arange(1 << n, dtype=np.int64)
        signs = np.empty((n, 1 << n), dtype=np.float64)
        for q in range(n):
            signs[q] = np.where(((idx >> (n - 1 - q)) & 1) == 0, 1.0, -1.0)
        _Z_SIGNS_CACHE[n] = signs
    return _Z_SIGNS_CACHE[n]


def get_cz_mask(n: int) -> np.ndarray:
    if n not in _CZ_MASK_CACHE:
        idx = np.arange(1 << n, dtype=np.int64)
        signs = np.ones(1 << n, dtype=np.float64)
        for q1, q2 in _model_b_pairs(n):
            b1 = (idx >> (n - 1 - q1)) & 1
            b2 = (idx >> (n - 1 - q2)) & 1
            signs *= np.where((b1 & b2) == 1, -1.0, 1.0)
        _CZ_MASK_CACHE[n] = signs
    return _CZ_MASK_CACHE[n]


def get_obs_diag(obs: str, n: int) -> np.ndarray:
    z_signs = get_z_signs(n)
    if obs == "Z0":
        return z_signs[0]
    if obs == "Zall":
        return np.prod(z_signs, axis=0)
    raise ValueError(f"Unknown observable: {obs}")


# ---------------------------------------------------------------------------
# Fast exact statevector & seed-batched unitary kernels
# ---------------------------------------------------------------------------
def _apply_ry_batch_inplace(
    psi: np.ndarray, c_all: np.ndarray, s_all: np.ndarray, n: int, sign: float = 1.0
) -> None:
    """Apply tensor product of R_Y gates in-place to psi of shape (B, 2^n)."""
    bs = psi.shape[0]
    for q in range(n):
        c = c_all[:, q][:, None, None] if c_all.ndim == 2 else float(c_all[q])
        s = (sign * s_all[:, q])[:, None, None] if s_all.ndim == 2 else (sign * float(s_all[q]))
        v = psi.reshape(bs, 1 << q, 2, 1 << (n - q - 1))
        p0 = v[:, :, 0, :].copy()
        p1 = v[:, :, 1, :]
        v[:, :, 0, :] = c * p0 - s * p1
        v[:, :, 1, :] = s * p0 + c * p1


def _apply_ry_sb_inplace(
    psi: np.ndarray, c_all: np.ndarray, s_all: np.ndarray, n: int, sign: float = 1.0
) -> None:
    """Apply R_Y layer in-place to seed-batched psi of shape (S, m, 2^n)."""
    s_cnt, m, _ = psi.shape
    for q in range(n):
        c = c_all[..., q]
        s = sign * s_all[..., q]
        if c.ndim == 1:
            c = c[:, None, None, None]
            s = s[:, None, None, None]
        else:
            c = c[:, :, None, None]
            s = s[:, :, None, None]
        v = psi.reshape(s_cnt, m, 1 << q, 2, 1 << (n - q - 1))
        p0 = v[:, :, :, 0, :].copy()
        p1 = v[:, :, :, 1, :]
        v[:, :, :, 0, :] = c * p0 - s * p1
        v[:, :, :, 1, :] = s * p0 + c * p1


def _apply_rxx_batch_inplace(
    psi: np.ndarray, c_all: np.ndarray, s_all: np.ndarray, n: int, sign: float = 1.0
) -> None:
    """Apply nearest-neighbor R_XX layer in-place to psi of shape (B, 2^n)."""
    bs = psi.shape[0]
    for q in range(n - 1):
        c = float(c_all[q])
        s = -1.0j * sign * float(s_all[q])
        v = psi.reshape(bs, 1 << q, 4, 1 << (n - q - 2))
        v0 = v[:, :, 0, :].copy()
        v1 = v[:, :, 1, :].copy()
        v2 = v[:, :, 2, :].copy()
        v3 = v[:, :, 3, :]
        v[:, :, 0, :] = c * v0 + s * v3
        v[:, :, 1, :] = c * v1 + s * v2
        v[:, :, 2, :] = s * v1 + c * v2
        v[:, :, 3, :] = s * v0 + c * v3


def _apply_rxx_sb_inplace(
    psi: np.ndarray, angles: np.ndarray, n: int, sign: float = 1.0
) -> None:
    """Apply nearest-neighbor R_XX layer in-place to seed-batched psi of shape (S, m, 2^n)."""
    s_cnt, m, _ = psi.shape
    for q in range(n - 1):
        a = angles[:, q]
        c = np.cos(0.5 * a)[:, None, None, None]
        s = (-1.0j * sign * np.sin(0.5 * a))[:, None, None, None]
        v = psi.reshape(s_cnt, m, 1 << q, 4, 1 << (n - q - 2))
        v0 = v[:, :, :, 0, :].copy()
        v1 = v[:, :, :, 1, :].copy()
        v2 = v[:, :, :, 2, :].copy()
        v3 = v[:, :, :, 3, :]
        v[:, :, :, 0, :] = c * v0 + s * v3
        v[:, :, :, 1, :] = c * v1 + s * v2
        v[:, :, :, 2, :] = s * v1 + c * v2
        v[:, :, :, 3, :] = s * v0 + c * v3


def _kron_ry_matrix(angles: np.ndarray) -> np.ndarray:
    """Build exact real orthogonal (2^n, 2^n) matrix for prod_q R_Y(angles[q])."""
    mat = np.array([[1.0]], dtype=np.float64)
    for t in angles:
        c = math.cos(0.5 * float(t))
        s = math.sin(0.5 * float(t))
        mat = np.kron(mat, np.array([[c, -s], [s, c]], dtype=np.float64))
    return mat


def _kron_ry_batch_matrices(xs: np.ndarray) -> np.ndarray:
    """Build (m, 2^n, 2^n) real matrices for V(x) = bigotimes_q R_Y(x_q)."""
    m, n = xs.shape
    mats = np.ones((m, 1, 1), dtype=np.float64)
    for q in range(n):
        c = np.cos(0.5 * xs[:, q])
        s = np.sin(0.5 * xs[:, q])
        mq = np.empty((m, 2, 2), dtype=np.float64)
        mq[:, 0, 0] = c
        mq[:, 0, 1] = -s
        mq[:, 1, 0] = s
        mq[:, 1, 1] = c
        mats = np.einsum("mij,mkl->mikjl", mats, mq).reshape(
            m, mats.shape[1] * 2, mats.shape[2] * 2
        )
    return mats


def _apply_ry_kron_matmul(psi: np.ndarray, u_ry: np.ndarray) -> np.ndarray:
    """Apply real orthogonal (d, d) matrix u_ry to (B, d) statevectors via real BLAS dgemm."""
    ut = u_ry.T
    out = np.empty_like(psi)
    out.real = psi.real @ ut
    out.imag = psi.imag @ ut
    return out


def encode_statevector_batch(xs: np.ndarray) -> np.ndarray:
    m, n = xs.shape
    psi = np.ones((m, 1), dtype=np.complex128)
    for j in range(n):
        c = np.cos(0.5 * xs[:, j])
        s = np.sin(0.5 * xs[:, j])
        ket = np.stack([c, s], axis=1).astype(np.complex128)
        psi = np.einsum("mi,mj->mij", psi, ket).reshape(m, -1)
    return psi


def run_circuit_sv_batch(
    model_name: str,
    xs: np.ndarray,
    theta: np.ndarray,
    depth: int | None = None,
) -> np.ndarray:
    """Run ModelA_polyDLA, ModelB_HEA, or DataReuploading_3L on xs (m, n) for fixed theta (p,)."""
    d_l = model_depth(model_name) if depth is None else depth
    m, n = xs.shape
    d = 1 << n
    z_signs = get_z_signs(n)
    mask = get_cz_mask(n)[None, :] if model_name != "ModelA_polyDLA" else None

    if model_name == "DataReuploading_3L":
        psi = np.zeros((m, d), dtype=np.complex128)
        psi[:, 0] = 1.0
        cx, sx = np.cos(0.5 * xs), np.sin(0.5 * xs)
    else:
        psi = encode_statevector_batch(xs)
        cx = sx = None

    idx = 0
    for _ in range(d_l):
        if model_name == "DataReuploading_3L":
            _apply_ry_batch_inplace(psi, cx, sx, n)
        if model_name == "ModelA_polyDLA":
            ph = np.exp(-0.5j * (theta[idx : idx + n] @ z_signs))[None, :]
            psi *= ph
            idx += n
            th_rxx = theta[idx : idx + n - 1]
            idx += n - 1
            _apply_rxx_batch_inplace(psi, np.cos(0.5 * th_rxx), np.sin(0.5 * th_rxx), n)
        else:
            th_ry = theta[idx : idx + n]
            idx += n
            _apply_ry_batch_inplace(psi, np.cos(0.5 * th_ry), np.sin(0.5 * th_ry), n)
            ph = (np.exp(-0.5j * (theta[idx : idx + n] @ z_signs)) * mask[0])[None, :]
            psi *= ph
            idx += n
    return psi


def expectation_from_sv(psi: np.ndarray, obs: str, n: int) -> np.ndarray:
    od = get_obs_diag(obs, n)
    probs = np.real(psi.conj() * psi)
    return probs @ od


def _mult_pauli_ket(psi: np.ndarray, kind: str, q: int, n: int) -> np.ndarray:
    """Return (-i/2) * P_q |psi> for psi shape (m, 2^n)."""
    m = psi.shape[0]
    out = psi.copy()
    if kind == "Z":
        v = out.reshape(m, 1 << q, 2, 1 << (n - q - 1))
        v[:, :, 0, :] *= -0.5j
        v[:, :, 1, :] *= 0.5j
    elif kind == "Y":
        v = out.reshape(m, 1 << q, 2, 1 << (n - q - 1))
        p0 = v[:, :, 0, :].copy()
        v[:, :, 0, :] = -0.5 * v[:, :, 1, :]
        v[:, :, 1, :] = 0.5 * p0
    elif kind == "XX":
        v = out.reshape(m, 1 << q, 4, 1 << (n - q - 2))
        v0 = v[:, :, 0, :].copy()
        v1 = v[:, :, 1, :].copy()
        v2 = v[:, :, 2, :].copy()
        v3 = v[:, :, 3, :].copy()
        v[:, :, 0, :] = -0.5j * v3
        v[:, :, 1, :] = -0.5j * v2
        v[:, :, 2, :] = -0.5j * v1
        v[:, :, 3, :] = -0.5j * v0
    else:
        raise ValueError(f"Unknown Pauli kind: {kind}")
    return out


def exact_state_and_derivs(
    model_name: str,
    xs: np.ndarray,
    theta: np.ndarray,
    depth: int | None = None,
    *,
    ux_mats: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact final states psi (m, d) and all p exact parameter-shift ket derivatives
    dpsi (p, m, d) in one cached prefix/suffix forward sweep.
    Uses real BLAS dgemm for n >= 8 on large batched derivative tensors.
    """
    d_l = model_depth(model_name) if depth is None else depth
    m, n = xs.shape
    d = 1 << n
    z_signs = get_z_signs(n)
    mask = get_cz_mask(n) if model_name != "ModelA_polyDLA" else None
    cx, sx = np.cos(0.5 * xs), np.sin(0.5 * xs)

    if model_name == "DataReuploading_3L":
        psi = np.zeros((m, d), dtype=np.complex128)
        psi[:, 0] = 1.0
    else:
        psi = encode_statevector_batch(xs)

    dpsis: np.ndarray | None = None
    idx = 0
    for _ in range(d_l):
        if model_name == "DataReuploading_3L":
            _apply_ry_batch_inplace(psi, cx, sx, n)
            if dpsis is not None:
                k = dpsis.shape[0]
                if n >= 8 and k * m >= 128:
                    mats = ux_mats if ux_mats is not None else _kron_ry_batch_matrices(xs)
                    dp_mkd = dpsis.swapaxes(0, 1)  # (m, k, d)
                    mats_t = mats.swapaxes(1, 2)
                    out_mkd = np.empty_like(dp_mkd)
                    out_mkd.real = dp_mkd.real @ mats_t
                    out_mkd.imag = dp_mkd.imag @ mats_t
                    dpsis = out_mkd.swapaxes(0, 1).copy()
                else:
                    cx_rep = np.tile(cx, (k, 1))
                    sx_rep = np.tile(sx, (k, 1))
                    _apply_ry_batch_inplace(dpsis.reshape(k * m, d), cx_rep, sx_rep, n)

        if model_name == "ModelA_polyDLA":
            th_rz = theta[idx : idx + n]
            idx += n
            ph = np.exp(-0.5j * (th_rz @ z_signs))[None, :]
            psi *= ph
            new_rz = np.stack([_mult_pauli_ket(psi, "Z", q, n) for q in range(n)], axis=0)
            if dpsis is not None:
                dpsis *= ph[None, :, :]
                dpsis = np.concatenate([dpsis, new_rz], axis=0)
            else:
                dpsis = new_rz

            th_rxx = theta[idx : idx + n - 1]
            idx += n - 1
            cxx, sxx = np.cos(0.5 * th_rxx), np.sin(0.5 * th_rxx)
            _apply_rxx_batch_inplace(psi, cxx, sxx, n)
            k = dpsis.shape[0]
            _apply_rxx_batch_inplace(dpsis.reshape(k * m, d), cxx, sxx, n)
            new_rxx = np.stack([_mult_pauli_ket(psi, "XX", q, n) for q in range(n - 1)], axis=0)
            dpsis = np.concatenate([dpsis, new_rxx], axis=0)
        else:
            th_ry = theta[idx : idx + n]
            idx += n
            cry, sry = np.cos(0.5 * th_ry), np.sin(0.5 * th_ry)
            _apply_ry_batch_inplace(psi, cry, sry, n)
            new_ry = np.stack([_mult_pauli_ket(psi, "Y", q, n) for q in range(n)], axis=0)
            if dpsis is not None:
                k = dpsis.shape[0]
                if n >= 8 and k * m >= 128:
                    u_ry = _kron_ry_matrix(th_ry)
                    dpsis = _apply_ry_kron_matmul(dpsis.reshape(k * m, d), u_ry).reshape(k, m, d)
                else:
                    _apply_ry_batch_inplace(dpsis.reshape(k * m, d), cry, sry, n)
                dpsis = np.concatenate([dpsis, new_ry], axis=0)
            else:
                dpsis = new_ry

            th_rz = theta[idx : idx + n]
            idx += n
            ph = (np.exp(-0.5j * (th_rz @ z_signs)) * mask)[None, :]
            psi *= ph
            new_rz = np.stack([_mult_pauli_ket(psi, "Z", q, n) for q in range(n)], axis=0)
            dpsis *= ph[None, :, :]
            dpsis = np.concatenate([dpsis, new_rz], axis=0)

    assert dpsis is not None
    return psi, dpsis


def compute_fim_diagnostics(
    model_name: str,
    obs: str,
    xs: np.ndarray,
    theta: np.ndarray,
    depth: int | None = None,
    *,
    ux_mats: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact full p x p QFIM, binary-POVM CFIM, and Proposition 1 spectral diagnostics."""
    m, n = xs.shape
    p = len(theta)
    od = get_obs_diag(obs, n)
    psi, dpsi = exact_state_and_derivs(model_name, xs, theta, depth, ux_mats=ux_mats)

    f_vals = np.real(np.sum(psi.conj() * (psi * od[None, :]), axis=1))
    jac = 2.0 * np.real(np.einsum("md,d,pmd->mp", psi.conj(), od, dpsi))
    denom = np.maximum(1.0 - f_vals * f_vals, 1e-12)
    u = jac / np.sqrt(float(m) * denom)[:, None]
    cfim = u.T @ u

    ov = np.einsum("md,pmd->mp", psi.conj(), dpsi)
    gram_d = np.einsum("amd,bmd->ab", dpsi.conj(), dpsi) / float(m)
    proj_d = (ov.conj().T @ ov) / float(m)
    qfim = 4.0 * np.real(gram_d - proj_d)
    qfim = 0.5 * (qfim + qfim.T)
    cfim = 0.5 * (cfim + cfim.T)

    spec = _spectral_metrics_from_matrices(cfim, qfim, p)
    spec["max_abs_f_train"] = float(np.max(np.abs(f_vals)))
    spec["num_saturated_train"] = int(np.sum(np.abs(f_vals) >= 1.0 - 1e-6))
    spec["psi_final"] = psi
    return spec


def _spectral_metrics_from_matrices(
    cfim: np.ndarray, qfim: np.ndarray | None, p: int
) -> dict[str, Any]:
    eig_c = np.sort(np.maximum(np.linalg.eigvalsh(cfim), 0.0))[::-1]
    lam1 = float(eig_c[0])
    cfi_trace = float(np.sum(eig_c))
    sum_sq = float(np.sum(eig_c * eig_c))
    if sum_sq > 1e-30:
        eff_rank_raw = (cfi_trace * cfi_trace) / sum_sq
        eff_rank_norm = eff_rank_raw / float(p)
    else:
        eff_rank_raw = 0.0
        eff_rank_norm = 0.0

    if lam1 > 1e-15:
        rank_num = int(np.sum(eig_c >= 1e-10 * lam1))
        active = eig_c[eig_c >= 1e-6 * lam1]
        active_dim = int(len(active))
        lam_r = float(active[-1]) if active_dim > 0 else lam1
        cond_trunc = lam1 / max(lam_r, 1e-30)
        pinv_trace = float(np.sum(1.0 / np.maximum(active, 1e-30))) if active_dim > 0 else float("inf")
    else:
        rank_num = 0
        active_dim = 0
        lam_r = 0.0
        cond_trunc = float("nan")
        pinv_trace = float("inf")

    out: dict[str, Any] = {
        "cfi_trace": cfi_trace,
        "cfi_rank_num": rank_num,
        "cfi_eff_rank_raw": float(eff_rank_raw),
        "cfi_eff_rank_norm": float(eff_rank_norm),
        "cfi_lambda1": lam1,
        "cfi_lambda_r": lam_r,
        "cfi_cond_trunc": float(cond_trunc),
        "cfi_active_dim": active_dim,
        "cfi_pinv_trace": float(pinv_trace),
    }

    if qfim is not None:
        eig_q = np.sort(np.maximum(np.linalg.eigvalsh(qfim), 0.0))[::-1]
        q_trace = float(np.sum(eig_q))
        q_sum_sq = float(np.sum(eig_q * eig_q))
        q_eff_norm = ((q_trace * q_trace) / q_sum_sq) / float(p) if q_sum_sq > 1e-30 else 0.0
        diff_eigs = np.linalg.eigvalsh(0.5 * ((qfim - cfim) + (qfim - cfim).T))
        out["qfi_trace"] = q_trace
        out["qfi_eff_rank_norm"] = float(q_eff_norm)
        out["qfi_lambda1"] = float(eig_q[0])
        out["fisher_extraction_ratio"] = cfi_trace / q_trace if q_trace > 1e-15 else 0.0
        out["loewner_min_eig_qfi_minus_cfi"] = float(np.min(diff_eigs))
    return out


def compute_cfim_only_reverse(
    model_name: str,
    obs: str,
    xs: np.ndarray,
    theta: np.ndarray,
    depth: int | None = None,
) -> dict[str, Any]:
    """Compute full p x p CFIM without storing (p, m, 2^n) tensors (fast O(1)-state memory at n=10)."""
    d_l = model_depth(model_name) if depth is None else depth
    m, n = xs.shape
    p = len(theta)
    d = 1 << n
    z_signs = get_z_signs(n)
    od = get_obs_diag(obs, n)
    mask = get_cz_mask(n)[None, :] if model_name != "ModelA_polyDLA" else None
    cx, sx = np.cos(0.5 * xs), np.sin(0.5 * xs)

    if model_name == "DataReuploading_3L":
        psi = np.zeros((m, d), dtype=np.complex128)
        psi[:, 0] = 1.0
    else:
        psi = encode_statevector_batch(xs)

    idx = 0
    for _ in range(d_l):
        if model_name == "DataReuploading_3L":
            _apply_ry_batch_inplace(psi, cx, sx, n)
        if model_name == "ModelA_polyDLA":
            psi *= np.exp(-0.5j * (theta[idx : idx + n] @ z_signs))[None, :]
            idx += n
            th_rxx = theta[idx : idx + n - 1]
            idx += n - 1
            _apply_rxx_batch_inplace(psi, np.cos(0.5 * th_rxx), np.sin(0.5 * th_rxx), n)
        else:
            th_ry = theta[idx : idx + n]
            idx += n
            _apply_ry_batch_inplace(psi, np.cos(0.5 * th_ry), np.sin(0.5 * th_ry), n)
            psi *= (np.exp(-0.5j * (theta[idx : idx + n] @ z_signs)) * mask[0])[None, :]
            idx += n

    f_vals = np.real(np.sum(psi.conj() * (psi * od[None, :]), axis=1))
    lam = psi * od[None, :]  # O|psi_i> for per-sample Jacobian df_i / dtheta_a
    jac = np.empty((m, p), dtype=np.float64)

    idx = p
    for l in range(d_l - 1, -1, -1):
        if model_name == "ModelA_polyDLA":
            th_rxx = theta[idx - (n - 1) : idx]
            idx -= n - 1
            for q in range(n - 1):
                vp = psi.reshape(m, 1 << q, 4, 1 << (n - q - 2))
                vl = lam.reshape(m, 1 << q, 4, 1 << (n - q - 2))
                ov = (
                    np.sum(vl[:, :, 0, :].conj() * vp[:, :, 3, :], axis=(1, 2))
                    + np.sum(vl[:, :, 1, :].conj() * vp[:, :, 2, :], axis=(1, 2))
                    + np.sum(vl[:, :, 2, :].conj() * vp[:, :, 1, :], axis=(1, 2))
                    + np.sum(vl[:, :, 3, :].conj() * vp[:, :, 0, :], axis=(1, 2))
                )
                jac[:, idx + q] = np.imag(ov)
            cxx, sxx = np.cos(0.5 * th_rxx), np.sin(0.5 * th_rxx)
            _apply_rxx_batch_inplace(psi, cxx, sxx, n, sign=-1.0)
            _apply_rxx_batch_inplace(lam, cxx, sxx, n, sign=-1.0)

            th_rz = theta[idx - n : idx]
            idx -= n
            cross = np.imag(lam.conj() * psi)  # (m, d)
            jac[:, idx : idx + n] = cross @ z_signs.T
            ph_inv = np.exp(0.5j * (th_rz @ z_signs))[None, :]
            psi *= ph_inv
            lam *= ph_inv
        else:
            th_rz = theta[idx - n : idx]
            idx -= n
            psi *= mask
            lam *= mask
            cross = np.imag(lam.conj() * psi)
            jac[:, idx : idx + n] = cross @ z_signs.T
            ph_inv = np.exp(0.5j * (th_rz @ z_signs))[None, :]
            psi *= ph_inv
            lam *= ph_inv

            th_ry = theta[idx - n : idx]
            idx -= n
            pr, pi = psi.real, psi.imag
            lr, li = lam.real, lam.imag
            for q in range(n):
                pr_v = pr.reshape(m, 1 << q, 2, 1 << (n - q - 1))
                pi_v = pi.reshape(m, 1 << q, 2, 1 << (n - q - 1))
                lr_v = lr.reshape(m, 1 << q, 2, 1 << (n - q - 1))
                li_v = li.reshape(m, 1 << q, 2, 1 << (n - q - 1))
                t1 = np.einsum("maj,maj->m", lr_v[:, :, 1, :], pr_v[:, :, 0, :]) + np.einsum(
                    "maj,maj->m", li_v[:, :, 1, :], pi_v[:, :, 0, :]
                )
                t2 = np.einsum("maj,maj->m", lr_v[:, :, 0, :], pr_v[:, :, 1, :]) + np.einsum(
                    "maj,maj->m", li_v[:, :, 0, :], pi_v[:, :, 1, :]
                )
                jac[:, idx + q] = t1 - t2
            cry, sry = np.cos(0.5 * th_ry), np.sin(0.5 * th_ry)
            _apply_ry_batch_inplace(psi, cry, sry, n, sign=-1.0)
            _apply_ry_batch_inplace(lam, cry, sry, n, sign=-1.0)

        if model_name == "DataReuploading_3L" and l > 0:
            _apply_ry_batch_inplace(psi, cx, sx, n, sign=-1.0)
            _apply_ry_batch_inplace(lam, cx, sx, n, sign=-1.0)

    denom = np.maximum(1.0 - f_vals * f_vals, 1e-12)
    u = jac / np.sqrt(float(m) * denom)[:, None]
    cfim = 0.5 * (u.T @ u + (u.T @ u).T)
    out = _spectral_metrics_from_matrices(cfim, None, p)
    out["max_abs_f_train"] = float(np.max(np.abs(f_vals)))
    out["num_saturated_train"] = int(np.sum(np.abs(f_vals) >= 1.0 - 1e-6))
    return out


# ---------------------------------------------------------------------------
# Seed-batched Adam optimization (exact adjoint & finite-shot parameter-shift)
# ---------------------------------------------------------------------------
def _adjoint_sb_step(
    model_name: str,
    cx: np.ndarray,
    sx: np.ndarray,
    ys: np.ndarray,
    thetas: np.ndarray,
    depth: int,
    obs: str,
    temp: float,
    psi_enc: np.ndarray | None,
    *,
    compute_grad: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Seed-batched exact forward + reverse-mode adjoint gradient for temperature-scaled BCE loss."""
    s_cnt, m, n = cx.shape
    d = 1 << n
    z_signs = get_z_signs(n)
    od = get_obs_diag(obs, n)[None, None, :]
    mask = get_cz_mask(n)[None, None, :] if model_name != "ModelA_polyDLA" else None

    if psi_enc is not None:
        psi = psi_enc.copy()
    else:
        psi = np.zeros((s_cnt, m, d), dtype=np.complex128)
        psi[:, :, 0] = 1.0

    idx = 0
    for _ in range(depth):
        if model_name == "DataReuploading_3L":
            _apply_ry_sb_inplace(psi, cx, sx, n)
        if model_name == "ModelA_polyDLA":
            ph = np.exp(-0.5j * (thetas[:, idx : idx + n] @ z_signs))[:, None, :]
            psi *= ph
            idx += n
            _apply_rxx_sb_inplace(psi, thetas[:, idx : idx + n - 1], n)
            idx += n - 1
        else:
            th_ry = thetas[:, idx : idx + n]
            idx += n
            _apply_ry_sb_inplace(psi, np.cos(0.5 * th_ry), np.sin(0.5 * th_ry), n)
            ph = (np.exp(-0.5j * (thetas[:, idx : idx + n] @ z_signs)) * mask[0])[:, None, :]
            psi *= ph
            idx += n

    preds = np.real(np.sum(psi.conj() * (psi * od), axis=2))
    z = temp * ys * preds
    bce_losses = np.mean(np.logaddexp(0.0, -z), axis=1)
    accs = np.mean(np.where(preds >= 0.0, 1.0, -1.0) == ys, axis=1)
    if not compute_grad:
        return bce_losses, accs, preds, None

    sig = 1.0 / (1.0 + np.exp(np.clip(z, -40.0, 40.0)))
    w = (-temp * ys * sig) / float(m)
    lam = (psi * od) * w[:, :, None]
    grads = np.empty_like(thetas)

    idx = thetas.shape[1]
    for l in range(depth - 1, -1, -1):
        if model_name == "ModelA_polyDLA":
            th_rxx = thetas[:, idx - (n - 1) : idx]
            idx -= n - 1
            for q in range(n - 1):
                vp = psi.reshape(s_cnt, m, 1 << q, 4, 1 << (n - q - 2))
                vl = lam.reshape(s_cnt, m, 1 << q, 4, 1 << (n - q - 2))
                ov = (
                    np.sum(vl[:, :, :, 0, :].conj() * vp[:, :, :, 3, :], axis=(1, 2, 3))
                    + np.sum(vl[:, :, :, 1, :].conj() * vp[:, :, :, 2, :], axis=(1, 2, 3))
                    + np.sum(vl[:, :, :, 2, :].conj() * vp[:, :, :, 1, :], axis=(1, 2, 3))
                    + np.sum(vl[:, :, :, 3, :].conj() * vp[:, :, :, 0, :], axis=(1, 2, 3))
                )
                grads[:, idx + q] = np.imag(ov)
            _apply_rxx_sb_inplace(psi, th_rxx, n, sign=-1.0)
            _apply_rxx_sb_inplace(lam, th_rxx, n, sign=-1.0)

            th_rz = thetas[:, idx - n : idx]
            idx -= n
            cross = np.imag(np.sum(lam.conj() * psi, axis=1))
            grads[:, idx : idx + n] = cross @ z_signs.T
            ph_inv = np.exp(0.5j * (th_rz @ z_signs))[:, None, :]
            psi *= ph_inv
            lam *= ph_inv
        else:
            th_rz = thetas[:, idx - n : idx]
            idx -= n
            psi *= mask
            lam *= mask
            cross = np.imag(np.sum(lam.conj() * psi, axis=1))
            grads[:, idx : idx + n] = cross @ z_signs.T
            ph_inv = np.exp(0.5j * (th_rz @ z_signs))[:, None, :]
            psi *= ph_inv
            lam *= ph_inv

            th_ry = thetas[:, idx - n : idx]
            idx -= n
            pr, pi = psi.real, psi.imag
            lr, li = lam.real, lam.imag
            for q in range(n):
                pr_v = pr.reshape(s_cnt, m, 1 << q, 2, 1 << (n - q - 1))
                pi_v = pi.reshape(s_cnt, m, 1 << q, 2, 1 << (n - q - 1))
                lr_v = lr.reshape(s_cnt, m, 1 << q, 2, 1 << (n - q - 1))
                li_v = li.reshape(s_cnt, m, 1 << q, 2, 1 << (n - q - 1))
                t1 = np.einsum("smaj,smaj->s", lr_v[:, :, :, 1, :], pr_v[:, :, :, 0, :]) + np.einsum(
                    "smaj,smaj->s", li_v[:, :, :, 1, :], pi_v[:, :, :, 0, :]
                )
                t2 = np.einsum("smaj,smaj->s", lr_v[:, :, :, 0, :], pr_v[:, :, :, 1, :]) + np.einsum(
                    "smaj,smaj->s", li_v[:, :, :, 0, :], pi_v[:, :, :, 1, :]
                )
                grads[:, idx + q] = t1 - t2
            cry, sry = np.cos(0.5 * th_ry), np.sin(0.5 * th_ry)
            _apply_ry_sb_inplace(psi, cry, sry, n, sign=-1.0)
            _apply_ry_sb_inplace(lam, cry, sry, n, sign=-1.0)

        if model_name == "DataReuploading_3L" and l > 0:
            _apply_ry_sb_inplace(psi, cx, sx, n, sign=-1.0)
            _apply_ry_sb_inplace(lam, cx, sx, n, sign=-1.0)

    return bce_losses, accs, preds, grads


def train_seed_batch_exact(
    model_name: str,
    obs: str,
    xs_s: np.ndarray,
    ys_s: np.ndarray,
    thetas_init: np.ndarray,
    *,
    n_steps: int = 50,
    lr: float = 0.25,
    temp: float = 5.5,
    checkpoint_steps: tuple[int, ...] = (0, 10, 25, 50),
) -> dict[int, np.ndarray]:
    """Run exact seed-batched Adam optimization and return parameter snapshots at checkpoint_steps."""
    depth = model_depth(model_name)
    s_cnt, m, n = xs_s.shape
    cx, sx = np.cos(0.5 * xs_s), np.sin(0.5 * xs_s)
    psi_enc: np.ndarray | None = None
    if model_name != "DataReuploading_3L":
        psi_enc = np.zeros((s_cnt, m, 1 << n), dtype=np.complex128)
        psi_enc[:, :, 0] = 1.0
        _apply_ry_sb_inplace(psi_enc, cx, sx, n)

    thetas = thetas_init.copy()
    m_adam = np.zeros_like(thetas)
    v_adam = np.zeros_like(thetas)
    b1, b2, eps = 0.9, 0.999, 1e-8

    snapshots: dict[int, np.ndarray] = {}
    if 0 in checkpoint_steps:
        snapshots[0] = thetas.copy()

    for step in range(1, n_steps + 1):
        _, _, _, grads = _adjoint_sb_step(
            model_name, cx, sx, ys_s, thetas, depth, obs, temp, psi_enc, compute_grad=True
        )
        assert grads is not None
        m_adam = b1 * m_adam + (1.0 - b1) * grads
        v_adam = b2 * v_adam + (1.0 - b2) * (grads * grads)
        m_hat = m_adam / (1.0 - b1**step)
        v_hat = v_adam / (1.0 - b2**step)
        thetas -= lr * m_hat / (np.sqrt(v_hat) + eps)
        if step in checkpoint_steps:
            snapshots[step] = thetas.copy()

    return snapshots


def exact_param_shift_expectations(
    model_name: str,
    obs: str,
    xb: np.ndarray,
    theta: np.ndarray,
    depth: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact f(theta), f(theta + pi/2 e_a), f(theta - pi/2 e_a) using the algebraic
    identity f(theta +- pi/2 e_a) = (f(theta) + 4<d_a psi | O | d_a psi>)/2 +- 2 Re<psi | O | d_a psi>.
    """
    n = xb.shape[1]
    od = get_obs_diag(obs, n)
    psi, dpsi = exact_state_and_derivs(model_name, xb, theta, depth)
    f0 = np.real(np.sum(psi.conj() * (psi * od[None, :]), axis=1))
    df = 2.0 * np.real(np.einsum("md,d,pmd->pm", psi.conj(), od, dpsi))
    f_pi = 4.0 * np.real(np.einsum("pmd,d,pmd->pm", dpsi.conj(), od, dpsi))
    half_sum = 0.5 * (f0[None, :] + f_pi)
    return f0, half_sum + df, half_sum - df


def train_finite_shot_adam(
    model_name: str,
    obs: str,
    xs_train: np.ndarray,
    ys_train: np.ndarray,
    theta_init: np.ndarray,
    m_shots: int,
    rng: np.random.Generator,
    *,
    n_steps: int = 50,
    lr: float = 0.25,
    temp: float = 5.5,
) -> np.ndarray:
    """Train via finite-shot parameter-shift gradients using exact binomial shot sampling."""
    depth = model_depth(model_name)
    m = xs_train.shape[0]
    p = len(theta_init)
    theta = theta_init.copy()
    m_adam = np.zeros(p, dtype=np.float64)
    v_adam = np.zeros(p, dtype=np.float64)
    b1, b2, eps = 0.9, 0.999, 1e-8
    batch_size = min(m, 8)

    for step in range(1, n_steps + 1):
        if batch_size < m:
            idx_b = rng.choice(m, size=batch_size, replace=False)
            xb, yb = xs_train[idx_b], ys_train[idx_b]
        else:
            xb, yb = xs_train, ys_train
        bs = xb.shape[0]
        f0_ex, fp_ex, fm_ex = exact_param_shift_expectations(model_name, obs, xb, theta, depth)
        all_ex = np.concatenate([f0_ex[None, :], fp_ex, fm_ex], axis=0).ravel()
        p_plus = np.clip(0.5 * (1.0 + all_ex), 0.0, 1.0)
        k_plus = rng.binomial(m_shots, p_plus)
        exps_hat = (2.0 * (k_plus / float(m_shots)) - 1.0).reshape(1 + 2 * p, bs)

        f_hat = exps_hat[0]
        fp_hat = exps_hat[1 : 1 + p]
        fm_hat = exps_hat[1 + p :]

        z = temp * yb * f_hat
        sig = 1.0 / (1.0 + np.exp(np.clip(z, -40.0, 40.0)))
        dloss_df = (-temp * yb * sig) / float(bs)
        grad = 0.5 * ((fp_hat - fm_hat) @ dloss_df)

        m_adam = b1 * m_adam + (1.0 - b1) * grad
        v_adam = b2 * v_adam + (1.0 - b2) * (grad * grad)
        m_hat = m_adam / (1.0 - b1**step)
        v_hat = v_adam / (1.0 - b2**step)
        theta -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return theta


# ---------------------------------------------------------------------------
# Information measures, Gram conditioning & perturbation sensitivity
# ---------------------------------------------------------------------------
def classical_post_mi_nats(exps: np.ndarray) -> float:
    """Compute post-measurement Shannon MI I(X; Y_hat) in nats for binary POVM M_+ = (I + O)/2."""
    p1 = np.clip(0.5 * (1.0 + exps), 0.0, 1.0)
    p0 = 1.0 - p1
    p1_bar = float(np.mean(p1))
    p0_bar = 1.0 - p1_bar
    if p1_bar <= 1e-15 or p0_bar <= 1e-15:
        return 0.0
    kl = np.zeros_like(p1)
    m1 = p1 > 0.0
    m0 = p0 > 0.0
    kl[m1] += p1[m1] * np.log(p1[m1] / p1_bar)
    kl[m0] += p0[m0] * np.log(p0[m0] / p0_bar)
    return max(float(np.mean(kl)), 0.0)


def gram_conditioning_from_states(psis: np.ndarray) -> tuple[float, float]:
    """Compute minimum eigenvalue and condition number of overlap Gram matrix W_ij = |<psi_i|psi_j>|^2."""
    ov = psis @ psis.conj().T
    w_mat = np.real(ov * ov.conj())
    w_mat = 0.5 * (w_mat + w_mat.T)
    eigs = np.maximum(np.linalg.eigvalsh(w_mat), 0.0)
    lam_min = float(eigs[0])
    lam_max = float(eigs[-1])
    cond = lam_max / max(lam_min, 1e-15)
    return lam_min, cond


def gram_conditioning_encoding(xs: np.ndarray) -> tuple[float, float]:
    """Exact overlap Gram conditioning of product state V(x)|0>^n in O(m^2 n) time."""
    # <R_Y(x_i)|R_Y(x_j)> = prod_q cos((x_{i,q} - x_{j,q})/2)
    diff = 0.5 * (xs[:, None, :] - xs[None, :, :])
    ov = np.prod(np.cos(diff), axis=2)
    w_mat = 0.5 * ((ov * ov) + (ov * ov).T)
    eigs = np.maximum(np.linalg.eigvalsh(w_mat), 0.0)
    lam_min = float(eigs[0])
    lam_max = float(eigs[-1])
    return lam_min, lam_max / max(lam_min, 1e-15)


def compute_perturbation_sensitivity(
    model_name: str,
    obs: str,
    xs_train: np.ndarray,
    ys_train: np.ndarray,
    theta: np.ndarray,
    base_preds: np.ndarray,
    base_bce: float,
    base_acc: float,
    rng: np.random.Generator,
    *,
    k_mc: int = 16,
    sigma_pert: float = 0.10,
    temp: float = 5.5,
) -> dict[str, float]:
    """Monte Carlo empirical Gaussian parameter/channel-perturbation sensitivity proxy (rodriguezgrasa2026pac)."""
    depth = model_depth(model_name)
    m, n = xs_train.shape
    p = len(theta)
    deltas = rng.normal(0.0, sigma_pert, size=(k_mc, p))
    thetas_pert = theta[None, :] + deltas
    xs_s = np.broadcast_to(xs_train[None, :, :], (k_mc, m, n))
    cx, sx = np.cos(0.5 * xs_s), np.sin(0.5 * xs_s)
    psi_enc = None
    if model_name != "DataReuploading_3L":
        psi_enc = np.zeros((k_mc, m, 1 << n), dtype=np.complex128)
        psi_enc[:, :, 0] = 1.0
        _apply_ry_sb_inplace(psi_enc, cx, sx, n)
    ys_s = np.broadcast_to(ys_train[None, :], (k_mc, m))
    bce_pert, acc_pert, preds_pert, _ = _adjoint_sb_step(
        model_name, cx, sx, ys_s, thetas_pert, depth, obs, temp, psi_enc, compute_grad=False
    )
    pert_rmse = float(np.sqrt(np.mean((preds_pert - base_preds[None, :]) ** 2)))
    pert_risk_delta = float(np.mean(bce_pert) - base_bce)
    pert_acc_drop = float(base_acc - np.mean(acc_pert))
    return {
        "pert_rmse": pert_rmse,
        "pert_risk_delta": pert_risk_delta,
        "pert_acc_drop": pert_acc_drop,
    }


def eval_predictions_metrics(
    preds_tr: np.ndarray,
    ys_tr: np.ndarray,
    preds_te: np.ndarray,
    ys_te: np.ndarray,
    ys_te_clean: np.ndarray,
    *,
    temp: float = 5.5,
) -> dict[str, float]:
    train_bce = float(np.mean(np.logaddexp(0.0, -temp * ys_tr * preds_tr)))
    train_mse = float(np.mean(0.25 * (preds_tr - ys_tr) ** 2))
    test_mse = float(np.mean(0.25 * (preds_te - ys_te) ** 2))
    train_acc = float(np.mean(np.where(preds_tr >= 0.0, 1.0, -1.0) == ys_tr))
    test_acc = float(np.mean(np.where(preds_te >= 0.0, 1.0, -1.0) == ys_te))
    clean_test_acc = float(np.mean(np.where(preds_te >= 0.0, 1.0, -1.0) == ys_te_clean))

    p_plus = np.clip(0.5 * (1.0 + preds_te), 0.0, 1.0)
    povm_risk = float(np.mean(np.where(ys_te > 0.0, 1.0 - p_plus, p_plus)))
    povm_acc = 1.0 - povm_risk
    r_const = float(min(np.mean(ys_te == 1.0), np.mean(ys_te == -1.0)))
    delta_util_povm = max(0.0, r_const - povm_risk)
    mi_nats = classical_post_mi_nats(preds_te)

    return {
        "train_bce_loss": train_bce,
        "train_mse_loss": train_mse,
        "test_mse_loss": test_mse,
        "train_det_acc": train_acc,
        "test_det_acc": test_acc,
        "clean_test_acc": clean_test_acc,
        "gen_gap_acc": train_acc - test_acc,
        "gen_gap_risk": abs(test_mse - train_mse),
        "povm_risk_01": povm_risk,
        "povm_acc": povm_acc,
        "delta_util_povm": delta_util_povm,
        "i_shannon_post_nats": mi_nats,
    }


# ---------------------------------------------------------------------------
# Trajectory Pauli propagation engine (OQ-005: ModelB_HEA & DataReuploading_3L)
# ---------------------------------------------------------------------------
def _pauli_weights(codes: np.ndarray, n: int) -> np.ndarray:
    w = np.zeros(len(codes), dtype=np.int32)
    for q in range(n):
        w += ((codes >> (2 * q)) & 3) != 0
    return w


def _coalesce_paulis(codes: np.ndarray, coeffs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(codes) == 0:
        return codes, coeffs
    order = np.argsort(codes)
    sc = codes[order]
    sv = coeffs[order]
    diff = np.empty(len(sc), dtype=bool)
    diff[0] = True
    diff[1:] = sc[1:] != sc[:-1]
    idx = np.flatnonzero(diff)
    uniq_codes = sc[idx]
    sum_vals = np.add.reduceat(sv, idx, axis=0)
    if sum_vals.ndim == 1:
        keep = np.abs(sum_vals) > 1e-15
    else:
        keep = np.max(np.abs(sum_vals), axis=1) > 1e-15
    return uniq_codes[keep], sum_vals[keep]


def _pp_apply_cz_layer(
    codes: np.ndarray,
    coeffs: np.ndarray,
    pairs: list[tuple[int, int]],
    k_trunc: int,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    for q1, q2 in reversed(pairs):
        if len(codes) == 0:
            break
        p1 = (codes >> (2 * q1)) & 3
        p2 = (codes >> (2 * q2)) & 3
        new_p = CZ_PAULI_MAP[p1, p2]
        signs = CZ_PAULI_SIGN[p1, p2]
        coeffs = coeffs * signs[:, None] if coeffs.ndim == 2 else coeffs * signs
        clear_mask = ~((3 << (2 * q1)) | (3 << (2 * q2)))
        codes = (codes & clear_mask) | (new_p[:, 0] << (2 * q1)) | (new_p[:, 1] << (2 * q2))
        if k_trunc < n:
            keep = _pauli_weights(codes, n) <= k_trunc
            codes = codes[keep]
            coeffs = coeffs[keep]
    return codes, coeffs


def _pp_apply_rot_single(
    codes: np.ndarray,
    coeffs: np.ndarray,
    q: int,
    angle: float | np.ndarray,
    axis: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Heisenberg R_Z or R_Y rotation on qubit q to sparse Pauli sum."""
    if len(codes) == 0:
        return codes, coeffs
    pq = (codes >> (2 * q)) & 3
    if axis == "Z":
        # R_Z^dag X R_Z = cos X - sin Y; R_Z^dag Y R_Z = cos Y + sin X
        a_code, b_code = 1, 2
        s_a_to_b, s_b_to_a = -1.0, 1.0
    elif axis == "Y":
        # R_Y^dag X R_Y = cos X + sin Z; R_Y^dag Z R_Y = cos Z - sin X
        a_code, b_code = 1, 3
        s_a_to_b, s_b_to_a = 1.0, -1.0
    else:
        raise ValueError(axis)

    m_a = pq == a_code
    m_b = pq == b_code
    m_other = ~(m_a | m_b)
    c = np.cos(angle)
    s = np.sin(angle)
    if np.ndim(angle) > 0:
        c = c[None, :]
        s = s[None, :]

    parts_codes = [codes[m_other]]
    parts_coeffs = [coeffs[m_other]]
    clear_q = ~(3 << (2 * q))
    if np.any(m_a):
        ca, va = codes[m_a], coeffs[m_a]
        parts_codes.append(ca)
        parts_coeffs.append(va * c)
        parts_codes.append((ca & clear_q) | (b_code << (2 * q)))
        parts_coeffs.append(va * (s_a_to_b * s))
    if np.any(m_b):
        cb, vb = codes[m_b], coeffs[m_b]
        parts_codes.append(cb)
        parts_coeffs.append(vb * c)
        parts_codes.append((cb & clear_q) | (a_code << (2 * q)))
        parts_coeffs.append(vb * (s_b_to_a * s))

    return _coalesce_paulis(np.concatenate(parts_codes), np.concatenate(parts_coeffs, axis=0))


def pauli_propagate_predict(
    model_name: str,
    xs: np.ndarray,
    theta: np.ndarray,
    obs: str,
    k_trunc: int,
    depth: int | None = None,
) -> tuple[np.ndarray, float, int]:
    """Weight-k truncated Heisenberg Pauli propagation for ModelB_HEA or DataReuploading_3L.
    Returns (predictions, discarded_pauli2_norm, num_surviving_pauli_strings).
    """
    if model_name not in ("ModelB_HEA", "DataReuploading_3L"):
        raise ValueError(f"Pauli propagation supports ModelB_HEA and DataReuploading_3L, got {model_name}")
    d_l = model_depth(model_name) if depth is None else depth
    m, n = xs.shape
    pairs = _model_b_pairs(n)
    init_code = 3 if obs == "Z0" else sum(3 << (2 * q) for q in range(n))
    codes = np.array([init_code], dtype=np.int64)

    if k_trunc < n and obs == "Zall":
        return np.zeros(m, dtype=np.float64), 1.0, 0

    if model_name == "ModelB_HEA":
        coeffs = np.array([1.0], dtype=np.float64)
        for l in range(d_l - 1, -1, -1):
            codes, coeffs = _pp_apply_cz_layer(codes, coeffs, pairs, k_trunc, n)
            th_ry = theta[l * 2 * n : l * 2 * n + n]
            th_rz = theta[l * 2 * n + n : l * 2 * n + 2 * n]
            for q in range(n - 1, -1, -1):
                codes, coeffs = _pp_apply_rot_single(codes, coeffs, q, float(th_rz[q]), "Z")
            for q in range(n - 1, -1, -1):
                codes, coeffs = _pp_apply_rot_single(codes, coeffs, q, float(th_ry[q]), "Y")

        discarded_norm = math.sqrt(max(0.0, 1.0 - float(np.sum(coeffs * coeffs))))
        if len(codes) == 0:
            return np.zeros(m, dtype=np.float64), discarded_norm, 0
        has_y = np.zeros(len(codes), dtype=bool)
        for q in range(n):
            has_y |= ((codes >> (2 * q)) & 3) == 2
        codes_nz = codes[~has_y]
        coeffs_nz = coeffs[~has_y]
        if len(codes_nz) == 0:
            return np.zeros(m, dtype=np.float64), discarded_norm, int(len(codes))
        cos_x, sin_x = np.cos(xs), np.sin(xs)
        overlaps = np.ones((len(codes_nz), m), dtype=np.float64)
        for q in range(n):
            pq = (codes_nz >> (2 * q)) & 3
            mx = pq == 1
            mz = pq == 3
            if np.any(mx):
                overlaps[mx] *= sin_x[:, q][None, :]
            if np.any(mz):
                overlaps[mz] *= cos_x[:, q][None, :]
        return coeffs_nz @ overlaps, discarded_norm, int(len(codes))

    # DataReuploading_3L: batched over all m inputs simultaneously
    coeffs_2d = np.ones((1, m), dtype=np.float64)
    for l in range(d_l - 1, -1, -1):
        codes, coeffs_2d = _pp_apply_cz_layer(codes, coeffs_2d, pairs, k_trunc, n)
        th_ry = theta[l * 2 * n : l * 2 * n + n]
        th_rz = theta[l * 2 * n + n : l * 2 * n + 2 * n]
        for q in range(n - 1, -1, -1):
            codes, coeffs_2d = _pp_apply_rot_single(codes, coeffs_2d, q, float(th_rz[q]), "Z")
        for q in range(n - 1, -1, -1):
            codes, coeffs_2d = _pp_apply_rot_single(codes, coeffs_2d, q, float(th_ry[q]), "Y")
        for q in range(n - 1, -1, -1):
            codes, coeffs_2d = _pp_apply_rot_single(codes, coeffs_2d, q, xs[:, q], "Y")

    norm_sq = np.sum(coeffs_2d * coeffs_2d, axis=0) if len(codes) > 0 else np.zeros(m)
    discarded_norm = float(np.mean(np.sqrt(np.maximum(0.0, 1.0 - norm_sq))))
    if len(codes) == 0:
        return np.zeros(m, dtype=np.float64), discarded_norm, 0
    keep_0 = np.ones(len(codes), dtype=bool)
    for q in range(n):
        pq = (codes >> (2 * q)) & 3
        keep_0 &= (pq == 0) | (pq == 3)
    if not np.any(keep_0):
        return np.zeros(m, dtype=np.float64), discarded_norm, int(len(codes))
    return np.sum(coeffs_2d[keep_0], axis=0), discarded_norm, int(len(codes))


# ---------------------------------------------------------------------------
# End-to-end g-sim (goh2025lie) for ModelA_polyDLA (so(2n) Majorana covariance)
# ---------------------------------------------------------------------------
def _rot_pair_maj(mat: np.ndarray, c: int, d: int, angle: float) -> None:
    ca = math.cos(angle)
    sa = math.sin(angle)
    rc = mat[..., c, :].copy()
    rd = mat[..., d, :].copy()
    mat[..., c, :] = ca * rc - sa * rd
    mat[..., d, :] = sa * rc + ca * rd
    cc = mat[..., :, c].copy()
    cd = mat[..., :, d].copy()
    mat[..., :, c] = ca * cc - sa * cd
    mat[..., :, d] = sa * cc + ca * cd


def gsim_predict_model_a(xs: np.ndarray, theta: np.ndarray, depth: int = 4) -> np.ndarray:
    """Exact Lie-algebraic g-sim expectation evaluation for ModelA_polyDLA (Z0) in so(2n)."""
    m, n = xs.shape
    dim = 2 * n
    mat = np.zeros((dim, dim), dtype=np.float64)
    mat[0, 1] = 1.0
    mat[1, 0] = -1.0
    for l in range(depth - 1, -1, -1):
        base = l * (2 * n - 1)
        th_rz = theta[base : base + n]
        th_rxx = theta[base + n : base + 2 * n - 1]
        for q in range(n - 2, -1, -1):
            _rot_pair_maj(mat, 2 * q + 1, 2 * q + 2, -float(th_rxx[q]))
        for q in range(n - 1, -1, -1):
            _rot_pair_maj(mat, 2 * q, 2 * q + 1, -float(th_rz[q]))

    cos_x, sin_x = np.cos(xs), np.sin(xs)
    preds = np.zeros(m, dtype=np.float64)
    for j in range(n):
        preds += mat[2 * j, 2 * j + 1] * cos_x[:, j]
        prod_cos = np.ones(m, dtype=np.float64)
        for k in range(j + 1, n):
            if k > j + 1:
                prod_cos = prod_cos * cos_x[:, k - 1]
            preds += mat[2 * j + 1, 2 * k] * sin_x[:, j] * prod_cos * sin_x[:, k]
    return preds


def _gsim_initial_cov(xs: np.ndarray) -> np.ndarray:
    m, n = xs.shape
    dim = 2 * n
    cos_x, sin_x = np.cos(xs), np.sin(xs)
    e_all = np.zeros((m, dim, dim), dtype=np.float64)
    for j in range(n):
        e_all[:, 2 * j, 2 * j + 1] = cos_x[:, j]
        e_all[:, 2 * j + 1, 2 * j] = -cos_x[:, j]
        prod_cos = np.ones(m, dtype=np.float64)
        for k in range(j + 1, n):
            if k > j + 1:
                prod_cos = prod_cos * cos_x[:, k - 1]
            val = sin_x[:, j] * prod_cos * sin_x[:, k]
            e_all[:, 2 * j + 1, 2 * k] = val
            e_all[:, 2 * k, 2 * j + 1] = -val
    return e_all


def gsim_eval_and_grad(
    e_init: np.ndarray, ys: np.ndarray, theta: np.ndarray, depth: int = 4, temp: float = 5.5
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact g-sim forward expectation and adjoint gradient in so(2n)."""
    m = e_init.shape[0]
    dim = e_init.shape[1]
    n = dim // 2
    e_cur = e_init.copy()
    for l in range(depth):
        base = l * (2 * n - 1)
        th_rz = theta[base : base + n]
        th_rxx = theta[base + n : base + 2 * n - 1]
        for q in range(n):
            _rot_pair_maj(e_cur, 2 * q, 2 * q + 1, float(th_rz[q]))
        for q in range(n - 1):
            _rot_pair_maj(e_cur, 2 * q + 1, 2 * q + 2, float(th_rxx[q]))

    preds = e_cur[:, 0, 1]
    z = temp * ys * preds
    loss = float(np.mean(np.logaddexp(0.0, -z)))
    sig = 1.0 / (1.0 + np.exp(np.clip(z, -40.0, 40.0)))
    w = (-temp * ys * sig) / float(m)

    e_bar = np.tensordot(w, e_cur, axes=(0, 0))
    m_op = np.zeros((dim, dim), dtype=np.float64)
    m_op[0, 1] = 1.0
    m_op[1, 0] = -1.0
    grad = np.empty_like(theta)

    def gate_grad(m_mat: np.ndarray, eb: np.ndarray, c: int, d: int) -> float:
        row_c = float(np.dot(m_mat[c, :], -eb[d, :]) + np.dot(m_mat[d, :], eb[c, :]))
        col_c = float(np.dot(m_mat[:, c], -eb[:, d]) + np.dot(m_mat[:, d], eb[:, c]))
        return 0.5 * (row_c + col_c)

    for l in range(depth - 1, -1, -1):
        base = l * (2 * n - 1)
        th_rz = theta[base : base + n]
        th_rxx = theta[base + n : base + 2 * n - 1]
        for q in range(n - 2, -1, -1):
            grad[base + n + q] = gate_grad(m_op, e_bar, 2 * q + 1, 2 * q + 2)
            _rot_pair_maj(e_bar, 2 * q + 1, 2 * q + 2, -float(th_rxx[q]))
            _rot_pair_maj(m_op, 2 * q + 1, 2 * q + 2, -float(th_rxx[q]))
        for q in range(n - 1, -1, -1):
            grad[base + q] = gate_grad(m_op, e_bar, 2 * q, 2 * q + 1)
            _rot_pair_maj(e_bar, 2 * q, 2 * q + 1, -float(th_rz[q]))
            _rot_pair_maj(m_op, 2 * q, 2 * q + 1, -float(th_rz[q]))

    return loss, preds, grad


def train_gsim_model_a(
    xs_tr: np.ndarray,
    ys_tr: np.ndarray,
    theta_init: np.ndarray,
    *,
    depth: int = 4,
    n_steps: int = 50,
    lr: float = 0.25,
    temp: float = 5.5,
) -> np.ndarray:
    theta = theta_init.copy()
    e_init = _gsim_initial_cov(xs_tr)
    m_adam = np.zeros_like(theta)
    v_adam = np.zeros_like(theta)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for step in range(1, n_steps + 1):
        _, _, grad = gsim_eval_and_grad(e_init, ys_tr, theta, depth, temp)
        m_adam = b1 * m_adam + (1.0 - b1) * grad
        v_adam = b2 * v_adam + (1.0 - b2) * (grad * grad)
        m_hat = m_adam / (1.0 - b1**step)
        v_hat = v_adam / (1.0 - b2**step)
        theta -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return theta


# ---------------------------------------------------------------------------
# Tasks & Datasets
# ---------------------------------------------------------------------------
TASKS_ALL = ("Task1_Fourier", "Task2_RandomLabel", "Task2_Flip50", "Task3_QuadraticManifold")
TASKS_CORE = ("Task1_Fourier", "Task2_RandomLabel", "Task3_QuadraticManifold")


def _fourier_labels(xs: np.ndarray) -> np.ndarray:
    score = np.cos(xs[:, 0]) - np.sin(xs[:, 0]) * np.sin(xs[:, 1])
    return np.where(score >= 0.0, 1.0, -1.0)


def _quadratic_labels(xs: np.ndarray) -> np.ndarray:
    thresh = xs.shape[1] * (math.pi**2) / 3.0
    score = np.sum(xs * xs, axis=1) - thresh
    return np.where(score >= 0.0, 1.0, -1.0)


def generate_seed_datasets(
    n: int, m_train: int, m_test: int, seed: int
) -> dict[str, Any]:
    """Generate shared x_train / x_test and labels for all 4 locked tasks deterministically."""
    rng = np.random.default_rng(seed * 1009 + n * 97 + m_train)
    xs_tr = rng.uniform(-math.pi, math.pi, size=(m_train, n))
    xs_te = rng.uniform(-math.pi, math.pi, size=(m_test, n))

    y1_tr = _fourier_labels(xs_tr)
    y1_te = _fourier_labels(xs_te)

    y2_tr = rng.choice([-1.0, 1.0], size=m_train)
    y2_te = rng.choice([-1.0, 1.0], size=m_test)

    flip_idx_tr = rng.permutation(m_train)[: m_train // 2]
    y_flip_tr = y1_tr.copy()
    y_flip_tr[flip_idx_tr] *= -1.0
    flip_idx_te = rng.permutation(m_test)[: m_test // 2]
    y_flip_te = y1_te.copy()
    y_flip_te[flip_idx_te] *= -1.0

    y3_tr = _quadratic_labels(xs_tr)
    y3_te = _quadratic_labels(xs_te)

    return {
        "xs_tr": xs_tr,
        "xs_te": xs_te,
        "Task1_Fourier": (y1_tr, y1_te, y1_te),
        "Task2_RandomLabel": (y2_tr, y2_te, y2_te),
        "Task2_Flip50": (y_flip_tr, y_flip_te, y1_te),
        "Task3_QuadraticManifold": (y3_tr, y3_te, y3_te),
    }


def init_thetas_for_seeds(model_name: str, n: int, seeds: list[int]) -> np.ndarray:
    p = num_params(model_name, n)
    out = np.empty((len(seeds), p), dtype=np.float64)
    for i, s in enumerate(seeds):
        rng = np.random.default_rng(s * 10007 + n * 131 + (sum(ord(c) for c in model_name) % 997))
        out[i] = rng.uniform(-math.pi, math.pi, size=p)
    return out


# ---------------------------------------------------------------------------
# Experiment Runners
# ---------------------------------------------------------------------------
CIRCUIT_SPECS = [
    ("ModelA_polyDLA", "Z0"),
    ("ModelB_HEA", "Z0"),
    ("ModelB_HEA", "Zall"),
    ("DataReuploading_3L", "Z0"),
]


def run_benchmark_stages(
    seeds: list[int], quick: bool
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    ns = [4, 6] if quick else [4, 6, 8]
    m_map = {4: [16, 32] if quick else [16, 32, 64, 128], 6: [32] if quick else [16, 32, 64, 128], 8: [32] if quick else [16, 32, 64]}
    m_test = 128 if quick else 256
    n_steps = 50
    lr = 0.25
    temp = 5.5

    pp_combos = {(4, 32), (6, 32)} if quick else {(4, 32), (4, 64), (6, 32), (6, 64), (8, 32)}
    fshot_combos = {(4, 32), (6, 32)} if quick else {(4, 32), (6, 32), (6, 64), (8, 32)}

    fim_rows: list[dict[str, Any]] = []
    pp_rows: list[dict[str, Any]] = []
    fshot_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []

    s_cnt = len(seeds)

    for n in ns:
        for m_train in m_map[n]:
            datasets = [generate_seed_datasets(n, m_train, m_test, s) for s in seeds]
            xs_tr_s = np.stack([d["xs_tr"] for d in datasets], axis=0)
            xs_te_s = np.stack([d["xs_te"] for d in datasets], axis=0)

            enc_gram_stats = [gram_conditioning_encoding(datasets[i]["xs_tr"]) for i in range(s_cnt)]
            ux_cache = (
                [_kron_ry_batch_matrices(datasets[i]["xs_tr"]) for i in range(s_cnt)]
                if n >= 8
                else [None] * s_cnt
            )

            # 1. Main M_shots = inf Quantum Sweeps + CFIM/QFIM Checkpoints + Trajectory PP
            for model_name, obs in CIRCUIT_SPECS:
                depth = model_depth(model_name)
                p = num_params(model_name, n, depth)
                thetas_init = init_thetas_for_seeds(model_name, n, seeds)

                # t = 0 diagnostics are label-independent; compute once per (n, m_train, seed, model, obs)
                t0_diags = []
                t0_grams = []
                for i in range(s_cnt):
                    ux_i = ux_cache[i] if model_name == "DataReuploading_3L" else None
                    fim0 = compute_fim_diagnostics(model_name, obs, xs_tr_s[i], thetas_init[i], depth, ux_mats=ux_i)
                    psi0 = fim0.pop("psi_final")
                    gf0 = gram_conditioning_from_states(psi0) if model_name == "DataReuploading_3L" else enc_gram_stats[i]
                    t0_diags.append(fim0)
                    t0_grams.append(gf0)

                for task_name in TASKS_ALL:
                    ys_tr_s = np.stack([d[task_name][0] for d in datasets], axis=0)
                    ys_te_s = np.stack([d[task_name][1] for d in datasets], axis=0)
                    ys_clean_s = np.stack([d[task_name][2] for d in datasets], axis=0)

                    snaps = train_seed_batch_exact(
                        model_name,
                        obs,
                        xs_tr_s,
                        ys_tr_s,
                        thetas_init,
                        n_steps=n_steps,
                        lr=lr,
                        temp=temp,
                        checkpoint_steps=(0, 10, 25, 50),
                    )

                    # Evaluate FIM checkpoints t in {0, 25, 50}
                    for t_step in (0, 25, 50):
                        th_t = snaps[t_step]
                        for i, seed in enumerate(seeds):
                            psi_tr = run_circuit_sv_batch(model_name, xs_tr_s[i], th_t[i], depth)
                            psi_te = run_circuit_sv_batch(model_name, xs_te_s[i], th_t[i], depth)
                            preds_tr = expectation_from_sv(psi_tr, obs, n)
                            preds_te = expectation_from_sv(psi_te, obs, n)
                            eval_m = eval_predictions_metrics(
                                preds_tr, ys_tr_s[i], preds_te, ys_te_s[i], ys_clean_s[i], temp=temp
                            )

                            if t_step == 0:
                                fim_d = t0_diags[i]
                                g_fin_min, g_fin_cond = t0_grams[i]
                            else:
                                ux_i = ux_cache[i] if model_name == "DataReuploading_3L" else None
                                fim_d = compute_fim_diagnostics(
                                    model_name, obs, xs_tr_s[i], th_t[i], depth, ux_mats=ux_i
                                )
                                psi_f = fim_d.pop("psi_final")
                                if model_name == "DataReuploading_3L":
                                    g_fin_min, g_fin_cond = gram_conditioning_from_states(psi_f)
                                else:
                                    g_fin_min, g_fin_cond = enc_gram_stats[i]

                            if t_step == 50:
                                pert_rng = np.random.default_rng(seed * 7919 + p * 17 + len(task_name))
                                pert_d = compute_perturbation_sensitivity(
                                    model_name,
                                    obs,
                                    xs_tr_s[i],
                                    ys_tr_s[i],
                                    th_t[i],
                                    preds_tr,
                                    eval_m["train_bce_loss"],
                                    eval_m["train_det_acc"],
                                    pert_rng,
                                    k_mc=12 if quick else 16,
                                    sigma_pert=0.10,
                                    temp=temp,
                                )
                            else:
                                pert_d = {
                                    "pert_rmse": float("nan"),
                                    "pert_risk_delta": float("nan"),
                                    "pert_acc_drop": float("nan"),
                                }

                            g_enc_min, g_enc_cond = enc_gram_stats[i]
                            fim_rows.append(
                                {
                                    "n": n,
                                    "m_train": m_train,
                                    "m_test": m_test,
                                    "seed": seed,
                                    "model": model_name,
                                    "observable": obs,
                                    "depth": depth,
                                    "num_params": p,
                                    "task": task_name,
                                    "m_shots": "inf",
                                    "t_step": t_step,
                                    "theta_disp_l2": float(np.linalg.norm(th_t[i] - thetas_init[i])),
                                    **eval_m,
                                    **fim_d,
                                    "gram_enc_lambda_min": g_enc_min,
                                    "gram_enc_cond": g_enc_cond,
                                    "gram_final_lambda_min": g_fin_min,
                                    "gram_final_cond": g_fin_cond,
                                    **pert_d,
                                }
                            )

                    # Trajectory Pauli Propagation (OQ-005)
                    if (
                        (n, m_train) in pp_combos
                        and task_name in TASKS_CORE
                        and ((model_name == "ModelB_HEA" and obs == "Z0") or model_name == "DataReuploading_3L")
                    ):
                        for t_step in (0, 10, 25, 50):
                            th_t = snaps[t_step]
                            for i, seed in enumerate(seeds):
                                psi_tr = run_circuit_sv_batch(model_name, xs_tr_s[i], th_t[i], depth)
                                psi_te = run_circuit_sv_batch(model_name, xs_te_s[i], th_t[i], depth)
                                preds_tr = expectation_from_sv(psi_tr, obs, n)
                                exact_te = expectation_from_sv(psi_te, obs, n)
                                tr_acc = float(np.mean(np.where(preds_tr >= 0.0, 1.0, -1.0) == ys_tr_s[i]))
                                te_acc = float(np.mean(np.where(exact_te >= 0.0, 1.0, -1.0) == ys_te_s[i]))
                                for k_trunc in (2, 3, 4):
                                    pp_preds, disc_norm, n_paulis = pauli_propagate_predict(
                                        model_name, xs_te_s[i], th_t[i], obs, k_trunc, depth
                                    )
                                    diff = pp_preds - exact_te
                                    pp_rmse = float(np.sqrt(np.mean(diff * diff)))
                                    pp_max_err = float(np.max(np.abs(diff)))
                                    sign_agree = float(
                                        np.mean(
                                            np.where(pp_preds >= 0.0, 1.0, -1.0)
                                            == np.where(exact_te >= 0.0, 1.0, -1.0)
                                        )
                                    )
                                    pp_rows.append(
                                        {
                                            "n": n,
                                            "m_train": m_train,
                                            "m_test": m_test,
                                            "seed": seed,
                                            "model": model_name,
                                            "observable": obs,
                                            "task": task_name,
                                            "t_step": t_step,
                                            "k_trunc": k_trunc,
                                            "train_det_acc": tr_acc,
                                            "test_det_acc": te_acc,
                                            "pp_rmse": pp_rmse,
                                            "pp_max_abs_err": pp_max_err,
                                            "pp_sign_agreement": sign_agree,
                                            "pp_discarded_norm": disc_norm,
                                            "pp_num_paulis": n_paulis,
                                        }
                                    )

                    # Finite-shot comparison (M_shots = 100)
                    if (n, m_train) in fshot_combos and task_name in TASKS_CORE:
                        for i, seed in enumerate(seeds):
                            shot_rng = np.random.default_rng(seed * 4099 + n * 17 + m_train)
                            th_100 = train_finite_shot_adam(
                                model_name,
                                obs,
                                xs_tr_s[i],
                                ys_tr_s[i],
                                thetas_init[i],
                                100,
                                shot_rng,
                                n_steps=n_steps,
                                lr=lr,
                                temp=temp,
                            )
                            psi_tr = run_circuit_sv_batch(model_name, xs_tr_s[i], th_100, depth)
                            psi_te = run_circuit_sv_batch(model_name, xs_te_s[i], th_100, depth)
                            preds_tr = expectation_from_sv(psi_tr, obs, n)
                            preds_te = expectation_from_sv(psi_te, obs, n)
                            eval_m = eval_predictions_metrics(
                                preds_tr, ys_tr_s[i], preds_te, ys_te_s[i], ys_clean_s[i], temp=temp
                            )
                            ux_i = ux_cache[i] if model_name == "DataReuploading_3L" else None
                            fim_d = compute_fim_diagnostics(
                                model_name, obs, xs_tr_s[i], th_100, depth, ux_mats=ux_i
                            )
                            fim_d.pop("psi_final")
                            fshot_rows.append(
                                {
                                    "n": n,
                                    "m_train": m_train,
                                    "seed": seed,
                                    "model": model_name,
                                    "observable": obs,
                                    "task": task_name,
                                    "m_shots": 100,
                                    "t_step": 50,
                                    "theta_disp_l2": float(np.linalg.norm(th_100 - thetas_init[i])),
                                    **eval_m,
                                    **fim_d,
                                }
                            )

            # 2. End-to-End Classical Baselines (g-sim, RFF, RBF-SVM, MLP)
            baseline_rows.extend(_run_classical_baselines(n, m_train, seeds, datasets, quick=quick))

    # 3. n = 10 CFIM-only spot check
    n10_rows = _run_n10_cfim_spot_check(seeds[:2] if quick else seeds[:5], quick=quick)

    return fim_rows, n10_rows, fshot_rows, pp_rows, baseline_rows


def _run_classical_baselines(
    n: int,
    m_train: int,
    seeds: list[int],
    datasets: list[dict[str, Any]],
    *,
    quick: bool,
) -> list[dict[str, Any]]:
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import StratifiedKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC

    rows: list[dict[str, Any]] = []
    th_a_init = init_thetas_for_seeds("ModelA_polyDLA", n, seeds)
    m_rff = 256 if quick else 512
    p_hea = num_params("ModelB_HEA", n)
    h_mlp = max(4, round(p_hea / float(n + 2)))
    mlp_params = (n + 1) * h_mlp + (h_mlp + 1)

    for i, seed in enumerate(seeds):
        xs_tr = datasets[i]["xs_tr"]
        xs_te = datasets[i]["xs_te"]

        # Precompute squared Euclidean distances for RBF-SVM CV
        sq_tr = np.sum((xs_tr[:, None, :] - xs_tr[None, :, :]) ** 2, axis=2)
        sq_te = np.sum((xs_te[:, None, :] - xs_tr[None, :, :]) ** 2, axis=2)
        g_scale = 1.0 / max(float(n) * float(np.var(xs_tr)), 1e-12)
        gammas = (g_scale, 0.2 / float(n), 1.0 / float(n))
        k_tr_cache = {g: np.exp(-g * sq_tr) for g in gammas}
        k_te_cache = {g: np.exp(-g * sq_te) for g in gammas}

        # Precompute RFF bases (sweke2025potential)
        rff_rng = np.random.default_rng(seed * 313 + n * 19 + m_train)
        # Uniform over {-1, 0, +1}^n
        om_unif = rff_rng.integers(-1, 2, size=(m_rff, n))
        phi_tr_u = np.concatenate([np.cos(xs_tr @ om_unif.T), np.sin(xs_tr @ om_unif.T)], axis=1) / math.sqrt(m_rff)
        phi_te_u = np.concatenate([np.cos(xs_te @ om_unif.T), np.sin(xs_te @ om_unif.T)], axis=1) / math.sqrt(m_rff)

        # Low-weight biased PQC-RFF (<=2 active coordinates per frequency vector)
        om_low = np.zeros((m_rff, n), dtype=np.int64)
        for r in range(m_rff):
            deg = 1 if (r % 2 == 0) else 2
            cols = rff_rng.choice(n, size=min(deg, n), replace=False)
            om_low[r, cols] = rff_rng.choice([-1, 1], size=len(cols))
        phi_tr_l = np.concatenate([np.cos(xs_tr @ om_low.T), np.sin(xs_tr @ om_low.T)], axis=1) / math.sqrt(m_rff)
        phi_te_l = np.concatenate([np.cos(xs_te @ om_low.T), np.sin(xs_te @ om_low.T)], axis=1) / math.sqrt(m_rff)

        ridge_alpha = 1.0 / math.sqrt(float(m_train))

        for task_name in TASKS_CORE:
            ys_tr, ys_te, _ = datasets[i][task_name]

            # 1. Exact g-sim (ModelA_polyDLA)
            th_gs = train_gsim_model_a(xs_tr, ys_tr, th_a_init[i], depth=4, n_steps=50, lr=0.25, temp=5.5)
            p_gs_tr = gsim_predict_model_a(xs_tr, th_gs, depth=4)
            p_gs_te = gsim_predict_model_a(xs_te, th_gs, depth=4)
            gs_tr_acc = float(np.mean(np.where(p_gs_tr >= 0.0, 1.0, -1.0) == ys_tr))
            gs_te_acc = float(np.mean(np.where(p_gs_te >= 0.0, 1.0, -1.0) == ys_te))
            rows.append(
                {
                    "n": n,
                    "m_train": m_train,
                    "seed": seed,
                    "task": task_name,
                    "baseline": "g_sim_ModelA",
                    "train_acc": gs_tr_acc,
                    "test_acc": gs_te_acc,
                    "gen_gap_acc": gs_tr_acc - gs_te_acc,
                    "num_params_or_features": len(th_gs),
                }
            )

            # 2 & 3. PQC-RFF (Uniform and LowWeight)
            for rff_name, f_tr, f_te in (
                ("PQC_RFF_Uniform", phi_tr_u, phi_te_u),
                ("PQC_RFF_LowWeight", phi_tr_l, phi_te_l),
            ):
                reg = Ridge(alpha=ridge_alpha, fit_intercept=True).fit(f_tr, ys_tr)
                r_tr = reg.predict(f_tr)
                r_te = reg.predict(f_te)
                tr_acc = float(np.mean(np.where(r_tr >= 0.0, 1.0, -1.0) == ys_tr))
                te_acc = float(np.mean(np.where(r_te >= 0.0, 1.0, -1.0) == ys_te))
                rows.append(
                    {
                        "n": n,
                        "m_train": m_train,
                        "seed": seed,
                        "task": task_name,
                        "baseline": rff_name,
                        "train_acc": tr_acc,
                        "test_acc": te_acc,
                        "gen_gap_acc": tr_acc - te_acc,
                        "num_params_or_features": 2 * m_rff,
                    }
                )

            # 4. RBF-SVM with 3-fold CV over (gamma, C)
            min_cls = int(min(np.sum(ys_tr == 1.0), np.sum(ys_tr == -1.0)))
            if min_cls >= 2:
                splits = list(StratifiedKFold(n_splits=min(3, min_cls)).split(xs_tr, ys_tr))
                best_sc = -1.0
                best_cg = (5.0, g_scale)
                for g in gammas:
                    k_mat = k_tr_cache[g]
                    for c_val in (0.5, 5.0, 50.0):
                        sc = 0.0
                        for tr_idx, va_idx in splits:
                            if len(np.unique(ys_tr[tr_idx])) < 2:
                                continue
                            clf = SVC(C=c_val, kernel="precomputed").fit(k_mat[np.ix_(tr_idx, tr_idx)], ys_tr[tr_idx])
                            sc += float(clf.score(k_mat[np.ix_(va_idx, tr_idx)], ys_tr[va_idx]))
                        if sc > best_sc:
                            best_sc = sc
                            best_cg = (c_val, g)
                clf_svm = SVC(C=best_cg[0], kernel="precomputed").fit(k_tr_cache[best_cg[1]], ys_tr)
                svm_tr_acc = float(clf_svm.score(k_tr_cache[best_cg[1]], ys_tr))
                svm_te_acc = float(clf_svm.score(k_te_cache[best_cg[1]], ys_te))
            else:
                maj = 1.0 if np.mean(ys_tr) >= 0.0 else -1.0
                svm_tr_acc = float(np.mean(ys_tr == maj))
                svm_te_acc = float(np.mean(ys_te == maj))
            rows.append(
                {
                    "n": n,
                    "m_train": m_train,
                    "seed": seed,
                    "task": task_name,
                    "baseline": "RBF_SVM_CV",
                    "train_acc": svm_tr_acc,
                    "test_acc": svm_te_acc,
                    "gen_gap_acc": svm_tr_acc - svm_te_acc,
                    "num_params_or_features": m_train,
                }
            )

            # 5. Parameter-matched MLP (L-BFGS)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                if len(np.unique(ys_tr)) >= 2:
                    mlp = MLPClassifier(
                        hidden_layer_sizes=(h_mlp,),
                        activation="tanh",
                        solver="lbfgs",
                        max_iter=200,
                        tol=1e-3,
                        random_state=seed,
                    ).fit(xs_tr, ys_tr)
                    mlp_tr_acc = float(mlp.score(xs_tr, ys_tr))
                    mlp_te_acc = float(mlp.score(xs_te, ys_te))
                else:
                    maj = 1.0 if np.mean(ys_tr) >= 0.0 else -1.0
                    mlp_tr_acc = float(np.mean(ys_tr == maj))
                    mlp_te_acc = float(np.mean(ys_te == maj))
            rows.append(
                {
                    "n": n,
                    "m_train": m_train,
                    "seed": seed,
                    "task": task_name,
                    "baseline": "MLP_Matched",
                    "train_acc": mlp_tr_acc,
                    "test_acc": mlp_te_acc,
                    "gen_gap_acc": mlp_tr_acc - mlp_te_acc,
                    "num_params_or_features": mlp_params,
                }
            )
    return rows


def _run_n10_cfim_spot_check(seeds: list[int], *, quick: bool) -> list[dict[str, Any]]:
    """Run n=10 CFIM-only spot check on Task1_Fourier vs Task2_RandomLabel at m_train=32."""
    n, m_train, m_test = 10, 32, 128 if quick else 256
    datasets = [generate_seed_datasets(n, m_train, m_test, s) for s in seeds]
    xs_tr_s = np.stack([d["xs_tr"] for d in datasets], axis=0)
    xs_te_s = np.stack([d["xs_te"] for d in datasets], axis=0)
    enc_grams = [gram_conditioning_encoding(datasets[i]["xs_tr"]) for i in range(len(seeds))]

    rows: list[dict[str, Any]] = []
    for model_name, obs in CIRCUIT_SPECS:
        depth = model_depth(model_name)
        p = num_params(model_name, n, depth)
        thetas_init = init_thetas_for_seeds(model_name, n, seeds)
        for task_name in ("Task1_Fourier", "Task2_RandomLabel"):
            ys_tr_s = np.stack([d[task_name][0] for d in datasets], axis=0)
            ys_te_s = np.stack([d[task_name][1] for d in datasets], axis=0)
            ys_clean_s = np.stack([d[task_name][2] for d in datasets], axis=0)
            snaps = train_seed_batch_exact(
                model_name,
                obs,
                xs_tr_s,
                ys_tr_s,
                thetas_init,
                n_steps=50,
                lr=0.25,
                temp=5.5,
                checkpoint_steps=(50,),
            )
            th50 = snaps[50]
            for i, seed in enumerate(seeds):
                psi_tr = run_circuit_sv_batch(model_name, xs_tr_s[i], th50[i], depth)
                psi_te = run_circuit_sv_batch(model_name, xs_te_s[i], th50[i], depth)
                preds_tr = expectation_from_sv(psi_tr, obs, n)
                preds_te = expectation_from_sv(psi_te, obs, n)
                eval_m = eval_predictions_metrics(
                    preds_tr, ys_tr_s[i], preds_te, ys_te_s[i], ys_clean_s[i], temp=5.5
                )
                cfim_d = compute_cfim_only_reverse(model_name, obs, xs_tr_s[i], th50[i], depth)
                pert_rng = np.random.default_rng(seed * 7919 + p * 17 + len(task_name))
                pert_d = compute_perturbation_sensitivity(
                    model_name,
                    obs,
                    xs_tr_s[i],
                    ys_tr_s[i],
                    th50[i],
                    preds_tr,
                    eval_m["train_bce_loss"],
                    eval_m["train_det_acc"],
                    pert_rng,
                    k_mc=8 if quick else 12,
                    sigma_pert=0.10,
                    temp=5.5,
                )
                rows.append(
                    {
                        "n": n,
                        "m_train": m_train,
                        "seed": seed,
                        "model": model_name,
                        "observable": obs,
                        "num_params": p,
                        "task": task_name,
                        "t_step": 50,
                        **eval_m,
                        **cfim_d,
                        "gram_enc_lambda_min": enc_grams[i][0],
                        "gram_enc_cond": enc_grams[i][1],
                        **pert_d,
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# ROC-AUC & Pre-Registered Falsification Evaluators
# ---------------------------------------------------------------------------
CFIM_STANDALONE_FEATURES = (
    "cfi_eff_rank_norm",
    "cfi_trace",
    "cfi_lambda1",
    "cfi_cond_trunc",
    "cfi_active_dim",
    "cfi_pinv_trace",
    "fisher_extraction_ratio",
)

AUX_FEATURES = (
    "qfi_eff_rank_norm",
    "qfi_trace",
    "gram_final_lambda_min",
    "pert_rmse",
    "pert_risk_delta",
    "pert_acc_drop",
    "theta_disp_l2",
    "i_shannon_post_nats",
    "povm_acc",
)


def _compute_auc_pair(pos_vals: list[float], neg_vals: list[float]) -> tuple[float, float, str]:
    from sklearn.metrics import roc_auc_score

    y = np.array([1] * len(pos_vals) + [0] * len(neg_vals), dtype=np.int64)
    s = np.array(pos_vals + neg_vals, dtype=np.float64)
    finite = np.isfinite(s)
    y, s = y[finite], s[finite]
    if len(np.unique(y)) < 2 or np.std(s) <= 1e-15:
        return 0.5, 0.5, "degenerate"
    raw = float(roc_auc_score(y, s))
    sep = max(raw, 1.0 - raw)
    direction = "higher_for_benign" if raw >= 0.5 else "lower_for_benign"
    return raw, sep, direction


def evaluate_roc_auc_and_falsification(
    fim_rows: list[dict[str, Any]],
    pp_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    converged = [
        r
        for r in fim_rows
        if r["t_step"] == 50
        and r["m_shots"] == "inf"
        and r["train_det_acc"] >= 0.90
        and r["task"] in ("Task1_Fourier", "Task3_QuadraticManifold", "Task2_RandomLabel")
    ]

    strata: list[tuple[str, list[dict[str, Any]]]] = [("ALL_POOLED", converged)]
    for model_name, obs in CIRCUIT_SPECS:
        sub = [r for r in converged if r["model"] == model_name and r["observable"] == obs]
        strata.append((f"{model_name}/{obs}", sub))

    # Also test per-(model, obs, n, m_train) strata with >=5 samples per class
    seen_nm = sorted({(r["model"], r["observable"], r["n"], r["m_train"]) for r in converged})
    for mname, obs, n_val, m_val in seen_nm:
        sub = [
            r
            for r in converged
            if r["model"] == mname and r["observable"] == obs and r["n"] == n_val and r["m_train"] == m_val
        ]
        strata.append((f"{mname}/{obs}_n{n_val}_m{m_val}", sub))

    roc_rows: list[dict[str, Any]] = []
    for stratum_name, sub in strata:
        benign = [r for r in sub if r["task"] in ("Task1_Fourier", "Task3_QuadraticManifold")]
        memo = [r for r in sub if r["task"] == "Task2_RandomLabel"]
        if len(benign) < 4 or len(memo) < 4:
            continue
        for feat in CFIM_STANDALONE_FEATURES + AUX_FEATURES:
            raw_auc, sep_auc, direction = _compute_auc_pair(
                [float(r[feat]) for r in benign],
                [float(r[feat]) for r in memo],
            )
            roc_rows.append(
                {
                    "stratum": stratum_name,
                    "feature": feat,
                    "feature_group": "CFIM_standalone" if feat in CFIM_STANDALONE_FEATURES else "Auxiliary",
                    "n_benign": len(benign),
                    "n_memo": len(memo),
                    "raw_roc_auc": raw_auc,
                    "sep_roc_auc": sep_auc,
                    "direction": direction,
                    "passes_085": sep_auc >= 0.85,
                }
            )

        # Multivariate 5-fold CV logistic discriminators on larger strata (>=10 per class)
        if len(benign) >= 10 and len(memo) >= 10:
            for grp_name, cols in (
                ("CV_LogReg_CFIM_only", ("cfi_eff_rank_norm", "cfi_trace", "cfi_lambda1", "cfi_cond_trunc", "fisher_extraction_ratio")),
                (
                    "CV_LogReg_CFIM_plus_Pert_MI",
                    (
                        "cfi_eff_rank_norm",
                        "cfi_trace",
                        "cfi_lambda1",
                        "fisher_extraction_ratio",
                        "pert_rmse",
                        "pert_risk_delta",
                        "pert_acc_drop",
                        "i_shannon_post_nats",
                    ),
                ),
            ):
                x_all = np.array([[float(r[c]) for c in cols] for r in (benign + memo)], dtype=np.float64)
                y_all = np.array([1] * len(benign) + [0] * len(memo), dtype=np.int64)
                valid = np.all(np.isfinite(x_all), axis=1)
                x_all, y_all = x_all[valid], y_all[valid]
                if len(np.unique(y_all)) == 2 and np.sum(y_all == 1) >= 5 and np.sum(y_all == 0) >= 5:
                    probs = np.zeros(len(y_all), dtype=np.float64)
                    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                    for tr_i, te_i in kf.split(x_all, y_all):
                        sc = StandardScaler().fit(x_all[tr_i])
                        clf = LogisticRegression(max_iter=500, random_state=42).fit(sc.transform(x_all[tr_i]), y_all[tr_i])
                        probs[te_i] = clf.predict_proba(sc.transform(x_all[te_i]))[:, 1]
                    raw_cv, sep_cv, dir_cv = _compute_auc_pair(
                        probs[y_all == 1].tolist(), probs[y_all == 0].tolist()
                    )
                    roc_rows.append(
                        {
                            "stratum": stratum_name,
                            "feature": grp_name,
                            "feature_group": "Multivariate_CV",
                            "n_benign": int(np.sum(y_all == 1)),
                            "n_memo": int(np.sum(y_all == 0)),
                            "raw_roc_auc": raw_cv,
                            "sep_roc_auc": sep_cv,
                            "direction": dir_cv,
                            "passes_085": sep_cv >= 0.85,
                        }
                    )

    # Summarize OQ-004 falsification verdict
    pooled_cfim = [r for r in roc_rows if r["stratum"] == "ALL_POOLED" and r["feature_group"] == "CFIM_standalone"]
    stratum_cfim = [
        r
        for r in roc_rows
        if r["stratum"] in {f"{m}/{o}" for m, o in CIRCUIT_SPECS} and r["feature_group"] == "CFIM_standalone"
    ]
    best_pooled_cfim = max(pooled_cfim, key=lambda r: r["sep_roc_auc"]) if pooled_cfim else None
    best_model_cfim = max(stratum_cfim, key=lambda r: r["sep_roc_auc"]) if stratum_cfim else None
    best_any_cfim = max(
        [r for r in roc_rows if r["feature_group"] == "CFIM_standalone"],
        key=lambda r: r["sep_roc_auc"],
        default=None,
    )
    pooled_aux = [r for r in roc_rows if r["stratum"] == "ALL_POOLED" and r["feature_group"] != "CFIM_standalone"]
    best_pooled_aux = max(pooled_aux, key=lambda r: r["sep_roc_auc"]) if pooled_aux else None

    oq004_summary = {
        "criterion": "ROC-AUC >= 0.85 on loss-matched (train_det_acc >= 0.90, t=50, M_shots=inf) checkpoints",
        "num_converged_benign": sum(1 for r in converged if r["task"] in ("Task1_Fourier", "Task3_QuadraticManifold")),
        "num_converged_memo": sum(1 for r in converged if r["task"] == "Task2_RandomLabel"),
        "best_pooled_cfim": best_pooled_cfim,
        "best_model_stratum_cfim": best_model_cfim,
        "best_fine_stratum_cfim": best_any_cfim,
        "best_pooled_aux_or_cv": best_pooled_aux,
        "pooled_cfim_passes_085": bool(best_pooled_cfim and best_pooled_cfim["sep_roc_auc"] >= 0.85),
        "model_stratum_cfim_passes_085": bool(best_model_cfim and best_model_cfim["sep_roc_auc"] >= 0.85),
    }

    # Summarize OQ-005 Pauli propagation trajectory verdicts
    pp_summary: dict[str, Any] = {}
    for mname in ("ModelB_HEA", "DataReuploading_3L"):
        for k_val in (2, 3, 4):
            by_t: dict[str, dict[str, float]] = {}
            for t_val in (0, 10, 25, 50):
                sub = [
                    r
                    for r in pp_rows
                    if r["model"] == mname and r["k_trunc"] == k_val and r["t_step"] == t_val
                ]
                if sub:
                    mean_rmse = float(np.mean([r["pp_rmse"] for r in sub]))
                    max_rmse = float(np.max([r["pp_rmse"] for r in sub]))
                    mean_disc = float(np.mean([r["pp_discarded_norm"] for r in sub]))
                    by_t[f"t{t_val}"] = {
                        "mean_rmse": mean_rmse,
                        "max_rmse": max_rmse,
                        "mean_discarded_norm": mean_disc,
                        "exceeds_010": mean_rmse > 0.10,
                        "within_005": mean_rmse <= 0.05,
                    }
            pp_summary[f"{mname}_k{k_val}"] = by_t

    return roc_rows, {"oq004_falsification": oq004_summary, "oq005_trajectory_pp": pp_summary}


# ---------------------------------------------------------------------------
# CSV / JSON persistence & publication summary figure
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
    fim_rows: list[dict[str, Any]],
    roc_rows: list[dict[str, Any]],
    pp_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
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
            "axes.titlesize": 9.8,
            "axes.labelsize": 8.8,
            "legend.fontsize": 7.2,
            "figure.dpi": 150,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.8))

    # Panel (a): Normalized CFIM effective rank r_eff vs Fisher extraction ratio eta_F (t=50, converged)
    ax = axes[0, 0]
    conv = [
        r
        for r in fim_rows
        if r["t_step"] == 50 and r["m_shots"] == "inf" and r["train_det_acc"] >= 0.90
    ]
    for task_lbl, color, marker in (
        ("Task1_Fourier", "#1f77b4", "o"),
        ("Task3_QuadraticManifold", "#2ca02c", "^"),
        ("Task2_RandomLabel", "#d62728", "x"),
    ):
        sub = [r for r in conv if r["task"] == task_lbl]
        if sub:
            ax.scatter(
                [r["cfi_eff_rank_norm"] for r in sub],
                [r["fisher_extraction_ratio"] for r in sub],
                c=color,
                marker=marker,
                alpha=0.55,
                s=22,
                label=task_lbl,
            )
    ax.set_title("(a) Converged ($\\geq 90\\%$ Acc.) CFIM Effective Rank vs. Extraction Ratio")
    ax.set_xlabel(r"Normalized Effective Rank $r_{\mathrm{eff}}(\hat{\mathcal{I}}_1)$")
    ax.set_ylabel(r"Fisher Extraction Ratio $\operatorname{Tr}[\hat{\mathcal{I}}_1]/\operatorname{Tr}[\hat{\mathcal{I}}_Q]$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    # Panel (b): Pooled ROC-AUC comparison across CFIM, Perturbation, and Post-MI diagnostics
    ax = axes[0, 1]
    pooled = sorted(
        [r for r in roc_rows if r["stratum"] == "ALL_POOLED"],
        key=lambda r: r["sep_roc_auc"],
    )[-10:]
    if pooled:
        labels = [r["feature"] for r in pooled]
        vals = [r["sep_roc_auc"] for r in pooled]
        colors = [
            "#4c72b0" if r["feature_group"] == "CFIM_standalone" else ("#dd8452" if r["feature_group"] == "Auxiliary" else "#55a868")
            for r in pooled
        ]
        ax.barh(labels, vals, color=colors)
        ax.axvline(0.85, color="k", linestyle="--", linewidth=1.2, label="Pre-reg. 0.85 threshold")
        ax.axvline(0.50, color="gray", linestyle=":", linewidth=1.0)
        ax.set_xlim(0.45, 1.03)
    ax.set_title("(b) Loss-Matched Generalization vs. Memorization ROC-AUC (Pooled)")
    ax.set_xlabel("Separability ROC-AUC ($\\max(\\mathrm{AUC}, 1 - \\mathrm{AUC})$)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="lower right")

    # Panel (c): Trajectory Pauli Propagation RMSE across Adam steps t in {0, 10, 25, 50}
    ax = axes[1, 0]
    ts = [0, 10, 25, 50]
    for mname, k_val, ls, marker in (
        ("ModelB_HEA", 2, ":", "o"),
        ("ModelB_HEA", 3, "--", "s"),
        ("ModelB_HEA", 4, "-", "^"),
        ("DataReuploading_3L", 2, ":", "D"),
        ("DataReuploading_3L", 3, "--", "v"),
        ("DataReuploading_3L", 4, "-", "P"),
    ):
        ys_rmse = []
        for t_step in ts:
            sub = [r["pp_rmse"] for r in pp_rows if r["model"] == mname and r["k_trunc"] == k_val and r["t_step"] == t_step]
            ys_rmse.append(float(np.mean(sub)) if sub else float("nan"))
        short = "HEA" if mname == "ModelB_HEA" else "Reup3L"
        ax.plot(ts, ys_rmse, linestyle=ls, marker=marker, label=f"{short} ($k={k_val}$)")
    ax.axhline(0.10, color="#d62728", linestyle="--", linewidth=1.1, label="Drift threshold 0.10")
    ax.axhline(0.05, color="#2ca02c", linestyle=":", linewidth=1.1, label="Stability threshold 0.05")
    ax.set_title("(c) Trajectory Pauli-Propagation RMSE vs. Optimization Step ($Z_0$)")
    ax.set_xlabel("Adam Optimization Step $t$")
    ax.set_ylabel("Mean Prediction RMSE vs. Exact $f_{\\boldsymbol{\\theta}_t}(\\mathbf{x})$")
    ax.set_xticks(ts)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", ncol=2, fontsize=6.6)

    # Panel (d): Quantum vs Classical Test Accuracy on Task1_Fourier & Task3_QuadraticManifold (n=6)
    ax = axes[1, 1]
    n_ref = 6 if any(r["n"] == 6 for r in baseline_rows) else max(r["n"] for r in baseline_rows)
    m_vals = sorted({r["m_train"] for r in baseline_rows if r["n"] == n_ref})
    for label_key, src_list, filter_fn, marker, ls in (
        ("ModelB_HEA (Z0, T1)", fim_rows, lambda r: r["n"] == n_ref and r["t_step"] == 50 and r["m_shots"] == "inf" and r["model"] == "ModelB_HEA" and r["observable"] == "Z0" and r["task"] == "Task1_Fourier", "o", "-"),
        ("Reup3L (Z0, T1)", fim_rows, lambda r: r["n"] == n_ref and r["t_step"] == 50 and r["m_shots"] == "inf" and r["model"] == "DataReuploading_3L" and r["task"] == "Task1_Fourier", "s", "-"),
        ("g-sim ModelA (T1)", baseline_rows, lambda r: r["n"] == n_ref and r["baseline"] == "g_sim_ModelA" and r["task"] == "Task1_Fourier", "^", "--"),
        ("RBF-SVM CV (T1)", baseline_rows, lambda r: r["n"] == n_ref and r["baseline"] == "RBF_SVM_CV" and r["task"] == "Task1_Fourier", "D", ":"),
        ("PQC-RFF Unif (T1)", baseline_rows, lambda r: r["n"] == n_ref and r["baseline"] == "PQC_RFF_Uniform" and r["task"] == "Task1_Fourier", "v", "-."),
        ("MLP Matched (T3)", baseline_rows, lambda r: r["n"] == n_ref and r["baseline"] == "MLP_Matched" and r["task"] == "Task3_QuadraticManifold", "P", ":"),
    ):
        acc_key = "test_det_acc" if src_list is fim_rows else "test_acc"
        pts_y = []
        pts_m = []
        for mv in m_vals:
            sub = [r[acc_key] for r in src_list if filter_fn(r) and r["m_train"] == mv]
            if sub:
                pts_m.append(mv)
                pts_y.append(float(np.mean(sub)))
        if pts_m:
            ax.plot(pts_m, pts_y, marker=marker, linestyle=ls, label=label_key)
    ax.axhline(0.5, color="k", linestyle=":", alpha=0.5)
    ax.set_title(f"(d) Quantum vs. Classical Test Accuracy ($n={n_ref}$)")
    ax.set_xlabel("Training Sample Size $m$")
    ax.set_ylabel("Mean Test Accuracy")
    ax.set_ylim(0.45, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=6.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Qiskit & OpenQASM 3.0 Cross-Verification
# ---------------------------------------------------------------------------
def build_qiskit_circuit(
    model_name: str,
    x: np.ndarray,
    theta: np.ndarray,
    depth: int | None = None,
    *,
    measure: bool = False,
) -> Any:
    from qiskit import QuantumCircuit

    d_l = model_depth(model_name) if depth is None else depth
    n = len(x)
    expected_p = num_params(model_name, n, d_l)
    if len(theta) != expected_p:
        raise ValueError(f"Expected {expected_p} params for {model_name}, got {len(theta)}")

    qc = QuantumCircuit(n, name=f"{model_name.lower()}_n{n}_d{d_l}")
    if model_name != "DataReuploading_3L":
        for j in range(n):
            qc.ry(float(x[j]), j)

    pairs = _model_b_pairs(n)
    idx = 0
    for _ in range(d_l):
        if model_name == "DataReuploading_3L":
            for j in range(n):
                qc.ry(float(x[j]), j)
        if model_name == "ModelA_polyDLA":
            for j in range(n):
                qc.rz(float(theta[idx]), j)
                idx += 1
            for j in range(n - 1):
                qc.rxx(float(theta[idx]), j, j + 1)
                idx += 1
        else:
            for j in range(n):
                qc.ry(float(theta[idx]), j)
                idx += 1
            for j in range(n):
                qc.rz(float(theta[idx]), j)
                idx += 1
            for q1, q2 in pairs:
                qc.cz(q1, q2)
    if measure:
        qc.measure_all()
    return qc


def qiskit_observable(obs: str, n: int) -> Any:
    from qiskit.quantum_info import SparsePauliOp

    if obs == "Z0":
        return SparsePauliOp("I" * (n - 1) + "Z")
    if obs == "Zall":
        return SparsePauliOp("Z" * n)
    raise ValueError(f"Unknown observable: {obs}")


def verify_qiskit_and_qasm3(seed: int = 42, n: int = 4, export_dir: Path | None = None) -> dict[str, Any]:
    import openqasm3
    import qiskit
    from qiskit import qasm3
    from qiskit.quantum_info import Statevector

    rng = np.random.default_rng(seed)
    x = rng.uniform(-math.pi, math.pi, size=n)
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)

    report_models: dict[str, Any] = {}
    exported: list[str] = []
    for model_name in ("ModelA_polyDLA", "ModelB_HEA", "DataReuploading_3L"):
        depth = model_depth(model_name)
        p = num_params(model_name, n, depth)
        theta = rng.uniform(-math.pi, math.pi, size=p)
        psi_np = run_circuit_sv_batch(model_name, x[None, :], theta, depth)[0]
        qc = build_qiskit_circuit(model_name, x, theta, depth, measure=False)
        sv_qk = Statevector(qc)
        sv_diff = float(np.max(np.abs(sv_qk.reverse_qargs().data - psi_np)))
        if sv_diff >= 1e-12:
            raise AssertionError(f"{model_name} Statevector mismatch: {sv_diff}")

        qasm_str = qasm3.dumps(qc)
        openqasm3.parse(qasm_str)
        rt_diff = float(np.max(np.abs(sv_qk.data - Statevector(qasm3.loads(qasm_str)).data)))
        if rt_diff >= 1e-12:
            raise AssertionError(f"{model_name} OpenQASM 3 round-trip mismatch: {rt_diff}")

        obs_diffs: dict[str, float] = {}
        for obs in (("Z0", "Zall") if model_name == "ModelB_HEA" else ("Z0",)):
            exp_np = float(expectation_from_sv(psi_np[None, :], obs, n)[0])
            exp_qk = float(np.real(sv_qk.expectation_value(qiskit_observable(obs, n))))
            obs_diffs[obs] = abs(exp_qk - exp_np)
            if obs_diffs[obs] >= 1e-12:
                raise AssertionError(f"{model_name} {obs} expectation mismatch: {obs_diffs[obs]}")

        if export_dir is not None:
            out_q = export_dir / f"{model_name.lower()}_n{n}_d{depth}.qasm"
            out_q.write_text(qasm_str, encoding="utf-8")
            exported.append(out_q.name)

        report_models[model_name] = {
            "n": n,
            "depth": depth,
            "num_params": p,
            "statevector_max_abs_diff": sv_diff,
            "openqasm3_roundtrip_max_abs_diff": rt_diff,
            "observable_abs_diffs": obs_diffs,
        }

    return {
        "passed": True,
        "seed": seed,
        "qiskit_version": qiskit.__version__,
        "openqasm3_version": getattr(openqasm3, "__version__", "unknown"),
        "models": report_models,
        "exported_files": exported,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run_all(
    seed: int = 42,
    output_dir: Path | None = None,
    no_plot: bool = False,
    quick: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Pin seed range relative to base seed (42..56 in full mode, 3 seeds in quick mode)
    seeds = [seed + offset for offset in (range(3) if quick else range(15))]
    fim_rows, n10_rows, fshot_rows, pp_rows, baseline_rows = run_benchmark_stages(seeds, quick=quick)
    roc_rows, verdicts = evaluate_roc_auc_and_falsification(fim_rows, pp_rows)

    write_csv(output_dir / "fim_trajectory_checkpoints.csv", fim_rows)
    write_csv(output_dir / "n10_cfim_spot_check.csv", n10_rows)
    write_csv(output_dir / "finite_shot_comparison.csv", fshot_rows)
    write_csv(output_dir / "pauli_prop_trajectory.csv", pp_rows)
    write_csv(output_dir / "classical_baselines.csv", baseline_rows)
    write_csv(output_dir / "roc_auc_summary.csv", roc_rows)

    plot_path = output_dir / "spectral_fim_benchmark.png"
    if not no_plot:
        generate_figure(plot_path, fim_rows, roc_rows, pp_rows, baseline_rows)

    elapsed = time.perf_counter() - t0
    max_loewner_violation = min(r["loewner_min_eig_qfi_minus_cfi"] for r in fim_rows)
    rank_ceiling_ok = all(r["cfi_rank_num"] <= min(r["num_params"], r["m_train"]) for r in fim_rows)

    summary = {
        "base_seed": seed,
        "seeds": seeds,
        "quick": quick,
        "units": "nats (ln)",
        "elapsed_seconds": round(elapsed, 3),
        "row_counts": {
            "fim_trajectory_checkpoints": len(fim_rows),
            "n10_cfim_spot_check": len(n10_rows),
            "finite_shot_comparison": len(fshot_rows),
            "pauli_prop_trajectory": len(pp_rows),
            "classical_baselines": len(baseline_rows),
            "roc_auc_summary": len(roc_rows),
        },
        "proposition1_invariants": {
            "min_eig_qfi_minus_cfi": max_loewner_violation,
            "all_loewner_psd": bool(max_loewner_violation >= -1e-10),
            "all_rank_le_min_p_m": bool(rank_ceiling_ok),
        },
        **verdicts,
    }
    (output_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Spectral FIM Memorization & Trajectory Surrogate Benchmark")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--verify-qiskit", action="store_true")
    parser.add_argument("--export-qasm3", action="store_true")
    parser.add_argument("--qiskit-only", action="store_true")
    args = parser.parse_args()

    out_dir = args.output_dir if args.output_dir is not None else Path(__file__).resolve().parent / "results"
    if not args.qiskit_only:
        summary = run_all(seed=args.seed, output_dir=out_dir, no_plot=args.no_plot, quick=args.quick)
        print(
            f"Completed spectral FIM benchmark in {summary['elapsed_seconds']:.2f}s "
            f"(seeds={summary['seeds'][0]}..{summary['seeds'][-1]}, quick={summary['quick']})."
        )

    if args.verify_qiskit or args.export_qasm3 or args.qiskit_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        q_dir = (out_dir / "qasm3") if args.export_qasm3 else None
        q_rep = verify_qiskit_and_qasm3(seed=args.seed, export_dir=q_dir)
        (out_dir / "qiskit_verification.json").write_text(json.dumps(q_rep, indent=2), encoding="utf-8")
        print(
            f"Verified Qiskit {q_rep['qiskit_version']} + OpenQASM3 {q_rep['openqasm3_version']} "
            f"(models={len(q_rep['models'])}, exported={len(q_rep['exported_files'])})."
        )


if __name__ == "__main__":
    main()
