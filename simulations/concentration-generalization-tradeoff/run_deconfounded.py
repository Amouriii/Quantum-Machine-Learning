#!/usr/bin/env python3
r"""Deconfounded 2x2x2 factorial ablation, multi-shot tightness, and classical baselines.

Extends `simulations/concentration-generalization-tradeoff/run.py` (imported read-only) to:
  - Sweep 1 (Untrained 2x2x2): {ModelA_polyDLA, ModelB_HEA} x {Z0, Zall} x {depth 3, 8}
    across n in {4, 6, 8, 10, 12} and 10 seeds (42..51), logging mean +/- 95% bootstrap CI
    (1000 resamples) for var_grad_mid, var_out, i_shannon_post_nats, cfi_mid, qfi_mid,
    and inv_mean_cfi_mid.
  - Sweep 2 (Multi-shot majority-vote tightness): M_shots in {1, 10, 100, 1000} across
    the 2x2x2 grid at n in {4, 6, 8} (both untrained and trained), verifying exact
    sufficient-statistic binomial MI I(X:K) = I(X:Y_hat^M), I(Y:K), and
    Delta_acc <= sqrt(I(Y:K)/2) <= sqrt(I(X:K)/2) <= sqrt(M * I_1 / 2) in nats (ln).
  - Sweep 3 (Deconfounded trained 2x2x2 + LR sensitivity + 5 classical/surrogate baselines):
    On y(x) = sign(cos(x_0) - sin(x_0)*sin(x_1)) with m=64, m_val=64, m_test=400,
    M_shots=100, 12 minibatch-4 Adam steps across 10 seeds (42..51):
      * Full LR grid lr in {0.05, 0.08, 0.15, 0.25} at n in {4, 6, 8}, selecting best LR
        per cell/seed via m_val without peeking at m_test, plus n=10 at m_val-selected LR.
      * 5 classical/surrogate baselines on identical splits:
        1. LogisticRegression on degree-1 & degree-2 trig features (5-fold CV + <=p_B budget).
        2. Random Fourier Features (RFF; sweke2025potential), D = p_B, 5-fold CV.
        3. Exact g-sim (goh2025lie) 2n x 2n SO(2n) Majorana covariance for ModelA_polyDLA (Z0).
        4. Weight-4 Heisenberg Pauli propagation (angrisani2025classically) for ModelB_HEA.
        5. Parameter-matched 2-layer MLPClassifier tuned on m_val.

All mutual-information and divergence quantities use natural logarithms (nats, ln).
Small-n simulations provide empirical corroboration only (`simulations/README.md`).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import gammaln
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SIM_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("qml_tradeoff_base_simulation", SIM_DIR / "run.py")
assert spec is not None and spec.loader is not None
base_sim = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base_sim
spec.loader.exec_module(base_sim)


# ---------------------------------------------------------------------------
# Fast exact statevector kernels (verified <= 1e-12 against base_sim)
# ---------------------------------------------------------------------------
def _build_kron_ry_pair(th_ry: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Build exact Kronecker matrices (A, B) for prod_{j=0}^{n-1} R_Y(th_ry[j])."""
    n1 = n // 2
    a_mat = np.array([[1.0]], dtype=np.float64)
    for t in th_ry[:n1]:
        c = math.cos(0.5 * float(t))
        s = math.sin(0.5 * float(t))
        a_mat = np.kron(a_mat, np.array([[c, -s], [s, c]], dtype=np.float64))
    b_mat = np.array([[1.0]], dtype=np.float64)
    for t in th_ry[n1:]:
        c = math.cos(0.5 * float(t))
        s = math.sin(0.5 * float(t))
        b_mat = np.kron(b_mat, np.array([[c, -s], [s, c]], dtype=np.float64))
    return a_mat, b_mat


def _build_kron_ry_batch(thetas_ry: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Build batched Kronecker R_Y matrices (A_batch, B_batch) for shape (B, n)."""
    bs = thetas_ry.shape[0]
    n1 = n // 2
    a_mat = np.ones((bs, 1, 1), dtype=np.float64)
    for j in range(n1):
        t = thetas_ry[:, j]
        c = np.cos(0.5 * t)
        s = np.sin(0.5 * t)
        g = np.stack([np.stack([c, -s], axis=-1), np.stack([s, c], axis=-1)], axis=-2)
        a_mat = (a_mat[:, :, None, :, None] * g[:, None, :, None, :]).reshape(
            bs, a_mat.shape[1] * 2, a_mat.shape[2] * 2
        )
    b_mat = np.ones((bs, 1, 1), dtype=np.float64)
    for j in range(n1, n):
        t = thetas_ry[:, j]
        c = np.cos(0.5 * t)
        s = np.sin(0.5 * t)
        g = np.stack([np.stack([c, -s], axis=-1), np.stack([s, c], axis=-1)], axis=-2)
        b_mat = (b_mat[:, :, None, :, None] * g[:, None, :, None, :]).reshape(
            bs, b_mat.shape[1] * 2, b_mat.shape[2] * 2
        )
    return a_mat, b_mat


def _rz_phases_batch(thetas_rz: np.ndarray) -> np.ndarray:
    """Batched exact diagonal phase vectors for prod_j R_Z(theta_j), shape (B, n) -> (B, 2^n)."""
    bs, n = thetas_rz.shape
    ph = np.ones((bs, 1), dtype=np.complex128)
    for j in range(n):
        t = thetas_rz[:, j]
        e = np.stack([np.exp(-0.5j * t), np.exp(0.5j * t)], axis=-1)
        ph = (ph[:, :, None] * e[:, None, :]).reshape(bs, -1)
    return ph


def _apply_kron_2d(psi: np.ndarray, a_mat: np.ndarray, b_t: np.ndarray, d1: int, d2: int) -> np.ndarray:
    """Apply real (A x B) to statevector batch psi (M, d1*d2) using 2D BLAS."""
    m = psi.shape[0]
    p4 = psi.reshape(m, d1, d2)
    # Apply B^T on trailing axis (contiguous), then A on middle axis
    re_b = (p4.real.reshape(-1, d2) @ b_t).reshape(m, d1, d2)
    im_b = (p4.imag.reshape(-1, d2) @ b_t).reshape(m, d1, d2)
    re = (a_mat @ re_b.transpose(1, 0, 2).reshape(d1, -1)).reshape(d1, m, d2).transpose(1, 0, 2)
    im = (a_mat @ im_b.transpose(1, 0, 2).reshape(d1, -1)).reshape(d1, m, d2).transpose(1, 0, 2)
    return (re + 1j * im).reshape(m, d1 * d2)


def _apply_kron_complex_2d(
    psi: np.ndarray, u_l: np.ndarray, u_r_t: np.ndarray, d1: int, d2: int
) -> np.ndarray:
    """Apply complex (U_L x U_R) to statevector batch psi (M, d1*d2) using 2D BLAS."""
    m = psi.shape[0]
    p4 = psi.reshape(m, d1, d2)
    tmp = (p4.reshape(-1, d2) @ u_r_t).reshape(m, d1, d2)
    out = (u_l @ tmp.transpose(1, 0, 2).reshape(d1, -1)).reshape(d1, m, d2).transpose(1, 0, 2)
    return out.reshape(m, d1 * d2)


def _build_rxx_block(phis_sub: np.ndarray, n_sub: int) -> np.ndarray:
    """Exact unitary matrix for sequential nearest-neighbor R_XX gates on n_sub qubits."""
    d = 1 << n_sub
    mat = np.eye(d, dtype=np.complex128)
    if n_sub < 2 or len(phis_sub) == 0:
        return mat
    for j, phi in enumerate(phis_sub):
        c = math.cos(0.5 * float(phi))
        s = -1.0j * math.sin(0.5 * float(phi))
        left = 1 << j
        right = 1 << (n_sub - j - 2)
        v = mat.reshape(left, 4, right, d)
        v0 = v[:, 0].copy()
        v1 = v[:, 1].copy()
        v2 = v[:, 2].copy()
        v3 = v[:, 3].copy()
        v[:, 0] = c * v0 + s * v3
        v[:, 1] = c * v1 + s * v2
        v[:, 2] = s * v1 + c * v2
        v[:, 3] = s * v0 + c * v3
    return mat


def _build_rxx_block_batch(phis_sub: np.ndarray, n_sub: int) -> np.ndarray:
    """Batched exact unitary matrices for sequential R_XX gates, phis_sub shape (B, n_sub-1)."""
    bs = phis_sub.shape[0]
    d = 1 << n_sub
    mat = np.broadcast_to(np.eye(d, dtype=np.complex128)[None, :, :], (bs, d, d)).copy()
    if n_sub < 2 or phis_sub.shape[1] == 0:
        return mat
    for j in range(phis_sub.shape[1]):
        phi = phis_sub[:, j]
        c = np.cos(0.5 * phi)[:, None, None, None]
        s = (-1.0j * np.sin(0.5 * phi))[:, None, None, None]
        left = 1 << j
        right = 1 << (n_sub - j - 2)
        v = mat.reshape(bs, left, 4, right, d)
        v0 = v[:, :, 0].copy()
        v1 = v[:, :, 1].copy()
        v2 = v[:, :, 2].copy()
        v3 = v[:, :, 3].copy()
        v[:, :, 0] = c * v0 + s * v3
        v[:, :, 1] = c * v1 + s * v2
        v[:, :, 2] = s * v1 + c * v2
        v[:, :, 3] = s * v0 + c * v3
    return mat


def fast_model_a_layer_shared(psi: np.ndarray, th_layer: np.ndarray, n: int) -> np.ndarray:
    """Apply one Model A layer with shared parameters across batch (M, 2^n)."""
    n1 = n // 2
    n2 = n - n1
    d1, d2 = 1 << n1, 1 << n2
    ph = base_sim._rz_layer_phases(th_layer[:n])
    psi = psi * ph[None, :]
    rxx_phis = th_layer[n:]
    u_l = _build_rxx_block(rxx_phis[: max(n1 - 1, 0)], n1)
    u_r = _build_rxx_block(rxx_phis[n1:], n2)
    psi = _apply_kron_complex_2d(psi, u_l, u_r.T, d1, d2)
    if n >= 2 and n1 >= 1:
        psi = base_sim.apply_rxx_sv_batch(psi, float(rxx_phis[n1 - 1]), n1 - 1, n, inplace=True)
    return psi


def fast_model_b_layer_shared(psi: np.ndarray, th_layer: np.ndarray, n: int) -> np.ndarray:
    """Apply one Model B layer with shared parameters across batch (M, 2^n)."""
    n1 = n // 2
    d1, d2 = 1 << n1, 1 << (n - n1)
    a_mat, b_mat = _build_kron_ry_pair(th_layer[:n], n)
    ph = base_sim._rz_layer_phases(th_layer[n:]) * base_sim._cz_sv_mask(n)[0]
    psi = _apply_kron_2d(psi, a_mat, b_mat.T, d1, d2)
    psi *= ph[None, :]
    return psi


def fast_sv_eval_shared(
    model_name: str, xs: np.ndarray, theta: np.ndarray, depth: int, obs: str
) -> np.ndarray:
    """Evaluate exact expectations on batch xs (M, n) for shared parameter vector theta."""
    n = xs.shape[1]
    per_layer = 2 * n - 1 if model_name == "ModelA_polyDLA" else 2 * n
    layer_fn = fast_model_a_layer_shared if model_name == "ModelA_polyDLA" else fast_model_b_layer_shared
    psi = base_sim.encode_statevector_batch(xs)
    for l_idx in range(depth):
        psi = layer_fn(psi, theta[l_idx * per_layer : (l_idx + 1) * per_layer], n)
    return base_sim.expectation_sv_batch(psi, obs, n)


def fast_model_a_multi_theta_tail(
    psi_grouped: np.ndarray,
    thetas: np.ndarray,
    start_layer: int,
    depth: int,
    n: int,
) -> np.ndarray:
    """Propagate shape (n_draws, n_inputs, 2^n) through Model A layers [start_layer, depth)."""
    n_draws, n_inputs, d = psi_grouped.shape
    n1 = n // 2
    n2 = n - n1
    d1, d2 = 1 << n1, 1 << n2
    per_layer = 2 * n - 1
    psi = psi_grouped.copy()

    for l_idx in range(start_layer, depth):
        th_l = thetas[:, l_idx * per_layer : (l_idx + 1) * per_layer]
        ph = _rz_phases_batch(th_l[:, :n])
        psi *= ph[:, None, :]

        rxx_phis = th_l[:, n:]
        u_l = _build_rxx_block_batch(rxx_phis[:, : max(n1 - 1, 0)], n1)  # (B, d1, d1)
        u_r = _build_rxx_block_batch(rxx_phis[:, n1:], n2)  # (B, d2, d2)
        p4 = psi.reshape(n_draws, n_inputs, d1, d2)
        p4 = np.matmul(u_l[:, None, :, :], p4)
        p4 = np.matmul(p4, np.swapaxes(u_r, -1, -2)[:, None, :, :])
        psi = p4.reshape(n_draws, n_inputs, d)
        if n >= 2 and n1 >= 1:
            flat = psi.reshape(n_draws * n_inputs, d)
            phi_mid = np.repeat(rxx_phis[:, n1 - 1], n_inputs)
            flat = base_sim.apply_rxx_sv_batch(flat, phi_mid, n1 - 1, n, inplace=True)
            psi = flat.reshape(n_draws, n_inputs, d)
    return psi


def fast_model_b_multi_theta_tail(
    psi_grouped: np.ndarray,
    thetas: np.ndarray,
    start_layer: int,
    depth: int,
    n: int,
) -> np.ndarray:
    """Propagate shape (n_draws, n_inputs, 2^n) through Model B layers [start_layer, depth)."""
    n_draws, n_inputs, d = psi_grouped.shape
    n1 = n // 2
    d1, d2 = 1 << n1, 1 << (n - n1)
    per_layer = 2 * n
    cz = base_sim._cz_sv_mask(n)[0]
    psi = psi_grouped.copy()

    for l_idx in range(start_layer, depth):
        th_l = thetas[:, l_idx * per_layer : (l_idx + 1) * per_layer]
        a_b, b_b = _build_kron_ry_batch(th_l[:, :n], n)
        ph = _rz_phases_batch(th_l[:, n:]) * cz[None, :]
        p4 = psi.reshape(n_draws, n_inputs, d1, d2)
        re = np.matmul(a_b[:, None, :, :], p4.real)
        im = np.matmul(a_b[:, None, :, :], p4.imag)
        b_t = np.swapaxes(b_b, -1, -2)[:, None, :, :]
        re = np.matmul(re, b_t)
        im = np.matmul(im, b_t)
        psi = (re + 1j * im).reshape(n_draws, n_inputs, d)
        psi *= ph[:, None, :]
    return psi


def fast_prefix_cached_param_shift(
    model_name: str,
    xb: np.ndarray,
    theta: np.ndarray,
    depth: int,
    obs: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact prefix-cached parameter-shift expectations accelerated with 2D Kronecker BLAS."""
    bs, n = xb.shape
    n1 = n // 2
    n2 = n - n1
    d1, d2 = 1 << n1, 1 << n2

    if model_name == "ModelA_polyDLA":
        per_layer = 2 * n - 1
        n_params = per_layer * depth
        ops_a: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
        for l_idx in range(depth):
            th_l = theta[l_idx * per_layer : (l_idx + 1) * per_layer]
            ph = base_sim._rz_layer_phases(th_l[:n])
            rxx_phis = th_l[n:]
            u_l = _build_rxx_block(rxx_phis[: max(n1 - 1, 0)], n1)
            u_r_t = _build_rxx_block(rxx_phis[n1:], n2).T.copy()
            phi_mid = float(rxx_phis[n1 - 1]) if (n >= 2 and n1 >= 1) else 0.0
            ops_a.append((ph, u_l, u_r_t, phi_mid))

        psi = base_sim.encode_statevector_batch(xb)
        prefixes: list[np.ndarray] = []
        for l_idx in range(depth):
            prefixes.append(psi)
            ph, u_l, u_r_t, phi_mid = ops_a[l_idx]
            psi = _apply_kron_complex_2d(psi * ph[None, :], u_l, u_r_t, d1, d2)
            if n >= 2 and n1 >= 1:
                psi = base_sim.apply_rxx_sv_batch(psi, phi_mid, n1 - 1, n, inplace=True)
        f_0 = base_sim.expectation_sv_batch(psi, obs, n)

        fp = np.empty((n_params, bs), dtype=np.float64)
        fm = np.empty((n_params, bs), dtype=np.float64)
        for l_idx in range(depth):
            pref = prefixes[l_idx]
            th_l = theta[l_idx * per_layer : (l_idx + 1) * per_layer]
            ph0, u_l0, u_r0_t, phi_mid0 = ops_a[l_idx]
            states = np.empty((2 * per_layer, bs, 1 << n), dtype=np.complex128)

            # R_Z shifts (0..n-1)
            after_rz = pref * ph0[None, :]
            for j in range(n):
                left = 1 << j
                right = 1 << (n - j - 1)
                for s_off, dlt in ((0, 0.5 * math.pi), (per_layer, -0.5 * math.pi)):
                    st = after_rz.copy()
                    v = st.reshape(bs, left, 2, right)
                    v[:, :, 0, :] *= np.exp(-0.5j * dlt)
                    v[:, :, 1, :] *= np.exp(0.5j * dlt)
                    st = _apply_kron_complex_2d(st, u_l0, u_r0_t, d1, d2)
                    if n >= 2 and n1 >= 1:
                        st = base_sim.apply_rxx_sv_batch(st, phi_mid0, n1 - 1, n, inplace=True)
                    states[s_off + j] = st

            # R_XX shifts (n..2n-2)
            rxx_base = th_l[n:]
            for j in range(n - 1):
                for s_off, dlt in ((n, 0.5 * math.pi), (per_layer + n, -0.5 * math.pi)):
                    rxx_mod = rxx_base.copy()
                    rxx_mod[j] += dlt
                    if j < n1 - 1:
                        ul_m = _build_rxx_block(rxx_mod[: n1 - 1], n1)
                        ur_m_t = u_r0_t
                    elif j >= n1:
                        ul_m = u_l0
                        ur_m_t = _build_rxx_block(rxx_mod[n1:], n2).T
                    else:
                        ul_m = u_l0
                        ur_m_t = u_r0_t
                    st = _apply_kron_complex_2d(after_rz, ul_m, ur_m_t, d1, d2)
                    if n >= 2 and n1 >= 1:
                        st = base_sim.apply_rxx_sv_batch(
                            st, float(rxx_mod[n1 - 1]), n1 - 1, n, inplace=True
                        )
                    states[s_off + j] = st

            flat = states.reshape(2 * per_layer * bs, 1 << n)
            for l2 in range(l_idx + 1, depth):
                ph2, ul2, ur2_t, phim2 = ops_a[l2]
                flat = _apply_kron_complex_2d(flat * ph2[None, :], ul2, ur2_t, d1, d2)
                if n >= 2 and n1 >= 1:
                    flat = base_sim.apply_rxx_sv_batch(flat, phim2, n1 - 1, n, inplace=True)
            exps = base_sim.expectation_sv_batch(flat, obs, n).reshape(2 * per_layer, bs)
            fp[l_idx * per_layer : (l_idx + 1) * per_layer] = exps[:per_layer]
            fm[l_idx * per_layer : (l_idx + 1) * per_layer] = exps[per_layer:]
        return f_0, fp, fm

    if model_name == "ModelB_HEA":
        per_layer = 2 * n
        n_params = per_layer * depth
        cz = base_sim._cz_sv_mask(n)[0]
        ops_b: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for l_idx in range(depth):
            th_l = theta[l_idx * per_layer : (l_idx + 1) * per_layer]
            a_mat, b_mat = _build_kron_ry_pair(th_l[:n], n)
            ph = base_sim._rz_layer_phases(th_l[n:]) * cz
            ops_b.append((a_mat, b_mat.T.copy(), ph))

        psi = base_sim.encode_statevector_batch(xb)
        prefixes_b: list[np.ndarray] = []
        for l_idx in range(depth):
            prefixes_b.append(psi)
            a_mat, b_t, ph = ops_b[l_idx]
            psi = _apply_kron_2d(psi, a_mat, b_t, d1, d2) * ph[None, :]
        f_0 = base_sim.expectation_sv_batch(psi, obs, n)

        fp = np.empty((n_params, bs), dtype=np.float64)
        fm = np.empty((n_params, bs), dtype=np.float64)
        for l_idx in range(depth):
            pref = prefixes_b[l_idx]
            th_l = theta[l_idx * per_layer : (l_idx + 1) * per_layer]
            a0, b0_t, ph0 = ops_b[l_idx]
            states = np.empty((2 * per_layer, bs, 1 << n), dtype=np.complex128)

            # R_Y shifts (0..n-1)
            for j in range(n):
                for s_off, dlt in ((0, 0.5 * math.pi), (per_layer, -0.5 * math.pi)):
                    th_mod = th_l[:n].copy()
                    th_mod[j] += dlt
                    a_m, b_m = _build_kron_ry_pair(th_mod, n)
                    states[s_off + j] = _apply_kron_2d(pref, a_m, b_m.T, d1, d2) * ph0[None, :]

            # R_Z shifts (n..2n-1)
            after_ry = _apply_kron_2d(pref, a0, b0_t, d1, d2) * ph0[None, :]
            for j in range(n):
                left = 1 << j
                right = 1 << (n - j - 1)
                for s_off, dlt in ((n, 0.5 * math.pi), (per_layer + n, -0.5 * math.pi)):
                    st = after_ry.copy()
                    v = st.reshape(bs, left, 2, right)
                    v[:, :, 0, :] *= np.exp(-0.5j * dlt)
                    v[:, :, 1, :] *= np.exp(0.5j * dlt)
                    states[s_off + j] = st

            flat = states.reshape(2 * per_layer * bs, 1 << n)
            for l2 in range(l_idx + 1, depth):
                a2, b2_t, ph2 = ops_b[l2]
                flat = _apply_kron_2d(flat, a2, b2_t, d1, d2) * ph2[None, :]
            exps = base_sim.expectation_sv_batch(flat, obs, n).reshape(2 * per_layer, bs)
            fp[l_idx * per_layer : (l_idx + 1) * per_layer] = exps[:per_layer]
            fm[l_idx * per_layer : (l_idx + 1) * per_layer] = exps[per_layer:]
        return f_0, fp, fm

    raise ValueError(f"Unknown model_name: {model_name}")


def _train_finite_shot_adam_fast(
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
    """Identical finite-shot minibatch-4 Adam loop to base_sim using fast BLAS param-shift."""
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

        f0_ex, fp_ex, fm_ex = fast_prefix_cached_param_shift(model_name, xb, theta, depth, obs)
        all_exact = np.concatenate([f0_ex[None, :], fp_ex, fm_ex], axis=0).ravel()
        exps_shots = base_sim.sample_povm_expectation_batch(all_exact, obs, m_shots, rng).reshape(
            1 + 2 * n_params, bs
        )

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


def _eval_dataset_fast(
    model_name: str,
    xs: np.ndarray,
    ys: np.ndarray,
    theta: np.ndarray,
    depth: int,
    obs: str,
) -> tuple[float, float, float, np.ndarray]:
    preds = fast_sv_eval_shared(model_name, xs, theta, depth, obs)
    loss = float(np.mean(0.25 * (preds - ys) ** 2))
    det_threshold_acc = float(np.mean(np.where(preds >= 0.0, 1.0, -1.0) == ys))
    p_plus = base_sim._binary_povm_plus_probs(preds, obs)
    povm_risk_01 = float(np.mean(np.where(ys > 0.0, 1.0 - p_plus, p_plus)))
    return loss, det_threshold_acc, povm_risk_01, preds


# ---------------------------------------------------------------------------
# Bootstrap CI helper (1000 resamples across seeds)
# ---------------------------------------------------------------------------
def bootstrap_stats(
    values: np.ndarray | list[float],
    n_resamples: int = 1000,
    boot_seed: int = 202612,
) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    if arr.size == 1:
        return {"mean": mean_val, "std": 0.0, "ci95_low": mean_val, "ci95_high": mean_val}
    rng_b = np.random.default_rng(boot_seed)
    idx = rng_b.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {"mean": mean_val, "std": std_val, "ci95_low": float(lo), "ci95_high": float(hi)}


# ---------------------------------------------------------------------------
# Exact g-sim (SO(2n) Majorana covariance) for Model A (goh2025lie)
# ---------------------------------------------------------------------------
def gsim_initial_gamma_batch(xs: np.ndarray) -> np.ndarray:
    """Exact 2n x 2n Majorana covariance Gamma^(0)(x) = -i <psi(x)|gamma_a gamma_b|psi(x)>."""
    m, n = xs.shape
    c_x = np.cos(xs)
    s_x = np.sin(xs)
    gamma = np.zeros((m, 2 * n, 2 * n), dtype=np.float64)
    for j in range(n):
        gamma[:, 2 * j, 2 * j + 1] = c_x[:, j]
        gamma[:, 2 * j + 1, 2 * j] = -c_x[:, j]
    for j in range(n - 1):
        prod_c = np.ones(m, dtype=np.float64)
        for k in range(j + 1, n):
            val = s_x[:, j] * prod_c * s_x[:, k]
            gamma[:, 2 * j + 1, 2 * k] = val
            gamma[:, 2 * k, 2 * j + 1] = -val
            prod_c = prod_c * c_x[:, k]
    return gamma


def gsim_heisenberg_so2n(theta: np.ndarray, n: int, depth: int) -> tuple[np.ndarray, list[tuple[int, int, int, float, float]]]:
    """Build exact Heisenberg SO(2n) orthogonal propagator O for ModelA_polyDLA."""
    o_mat = np.eye(2 * n, dtype=np.float64)
    gates: list[tuple[int, int, int, float, float]] = []
    idx = 0
    for _ in range(depth):
        for j in range(n):
            th = float(theta[idx])
            u, v = 2 * j, 2 * j + 1
            c, s = math.cos(th), math.sin(th)
            ru, rv = o_mat[u].copy(), o_mat[v].copy()
            o_mat[u] = c * ru - s * rv
            o_mat[v] = s * ru + c * rv
            gates.append((idx, u, v, c, s))
            idx += 1
        for j in range(n - 1):
            ph = float(theta[idx])
            u, v = 2 * j + 1, 2 * j + 2
            c, s = math.cos(ph), math.sin(ph)
            ru, rv = o_mat[u].copy(), o_mat[v].copy()
            o_mat[u] = c * ru - s * rv
            o_mat[v] = s * ru + c * rv
            gates.append((idx, u, v, c, s))
            idx += 1
    return o_mat, gates


def gsim_expectation_z0(xs_or_gamma: np.ndarray, theta: np.ndarray, n: int, depth: int, *, is_gamma: bool = False) -> np.ndarray:
    gamma = xs_or_gamma if is_gamma else gsim_initial_gamma_batch(xs_or_gamma)
    o_mat, _ = gsim_heisenberg_so2n(theta, n, depth)
    return np.einsum("c,mcd,d->m", o_mat[0], gamma, o_mat[1])


def gsim_loss_and_grad(
    gamma_batch: np.ndarray, ys_batch: np.ndarray, theta: np.ndarray, n: int, depth: int
) -> tuple[float, np.ndarray]:
    """Exact O(L * n^2) reverse-mode adjoint gradient in SO(2n) g-sim."""
    bs = gamma_batch.shape[0]
    o_mat, gates = gsim_heisenberg_so2n(theta, n, depth)
    preds = np.einsum("c,mcd,d->m", o_mat[0], gamma_batch, o_mat[1])
    loss = float(np.mean(0.25 * (preds - ys_batch) ** 2))
    w = 0.5 * (preds - ys_batch) / float(bs)

    g_cur = np.zeros_like(o_mat)
    g_cur[0] = np.einsum("m,mcd,d->c", w, gamma_batch, o_mat[1])
    g_cur[1] = np.einsum("m,mcd,c->d", w, gamma_batch, o_mat[0])
    u_cur = o_mat.copy()
    grad = np.zeros_like(theta)
    for idx, u, v, c, s in reversed(gates):
        grad[idx] = -float(np.dot(g_cur[u], u_cur[v])) + float(np.dot(g_cur[v], u_cur[u]))
        uu, uv = u_cur[u].copy(), u_cur[v].copy()
        u_cur[u] = c * uu + s * uv
        u_cur[v] = -s * uu + c * uv
        gu, gv = g_cur[u].copy(), g_cur[v].copy()
        g_cur[u] = c * gu + s * gv
        g_cur[v] = -s * gu + c * gv
    return loss, grad


def gsim_train_adam(
    gamma_tr: np.ndarray,
    ys_tr: np.ndarray,
    n: int,
    depth: int,
    n_steps: int,
    lr: float,
    init_theta: np.ndarray,
    rng_batch: np.random.Generator,
) -> np.ndarray:
    """Classical g-sim Adam optimizer using exact O(L*n^2) SO(2n) gradients (no shot noise)."""
    m = gamma_tr.shape[0]
    theta = init_theta.copy()
    n_params = len(theta)
    m_adam = np.zeros(n_params, dtype=np.float64)
    v_adam = np.zeros(n_params, dtype=np.float64)
    b1, b2, eps = 0.9, 0.999, 1e-8
    batch_size = min(m, 4)

    for step in range(1, n_steps + 1):
        if batch_size < m:
            idx_b = rng_batch.choice(m, size=batch_size, replace=False)
            gb, yb = gamma_tr[idx_b], ys_tr[idx_b]
        else:
            gb, yb = gamma_tr, ys_tr
        _, grad = gsim_loss_and_grad(gb, yb, theta, n, depth)
        m_adam = b1 * m_adam + (1.0 - b1) * grad
        v_adam = b2 * v_adam + (1.0 - b2) * (grad * grad)
        m_hat = m_adam / (1.0 - b1 ** step)
        v_hat = v_adam / (1.0 - b2 ** step)
        theta -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return theta


# ---------------------------------------------------------------------------
# Heisenberg Bitmask Pauli Propagation (angrisani2025classically) for Model B
# ---------------------------------------------------------------------------
def pauli_propagate_model_b(
    theta: np.ndarray, n: int, depth: int, obs: str, k_trunc: int
) -> dict[tuple[int, int], float]:
    """Heisenberg Pauli propagation for ModelB_HEA truncating Pauli weight > k_trunc.

    Bit q (0..n-1) encodes X/Z masks: (0,0)=I, (1,0)=X, (0,1)=Z, (1,1)=Y.
    """
    if obs == "Z0":
        paulis: dict[tuple[int, int], float] = {(0, 1 << 0): 1.0}
    elif obs == "Zall":
        paulis = {(0, (1 << n) - 1): 1.0}
    else:
        raise ValueError(f"Unsupported observable for Pauli propagation: {obs}")

    if k_trunc < n:
        paulis = {k: v for k, v in paulis.items() if (k[0] | k[1]).bit_count() <= k_trunc}
    if not paulis:
        return paulis

    pairs = base_sim._model_b_pairs(n)
    per_layer = 2 * n
    for l_idx in range(depth - 1, -1, -1):
        th_ry = theta[l_idx * per_layer : l_idx * per_layer + n]
        th_rz = theta[l_idx * per_layer + n : (l_idx + 1) * per_layer]

        # 1. Reverse CZ layer
        for q1, q2 in reversed(pairs):
            b1 = 1 << q1
            b2 = 1 << q2
            new_p: dict[tuple[int, int], float] = {}
            for (xm, zm), coeff in paulis.items():
                x1 = 1 if (xm & b1) else 0
                x2 = 1 if (xm & b2) else 0
                z1 = 1 if (zm & b1) else 0
                z2 = 1 if (zm & b2) else 0
                new_zm = zm
                if x2:
                    new_zm ^= b1
                if x1:
                    new_zm ^= b2
                if x1 and x2 and (z1 ^ z2):
                    coeff = -coeff
                if (xm | new_zm).bit_count() <= k_trunc:
                    key = (xm, new_zm)
                    new_p[key] = new_p.get(key, 0.0) + coeff
            paulis = {k: v for k, v in new_p.items() if abs(v) > 1e-15}
            if not paulis:
                return paulis

        # 2. Reverse R_Z gates (weight-preserving)
        for q in range(n - 1, -1, -1):
            t = float(th_rz[q])
            c, s = math.cos(t), math.sin(t)
            bq = 1 << q
            new_p = {}
            for (xm, zm), coeff in paulis.items():
                if not (xm & bq):
                    new_p[(xm, zm)] = new_p.get((xm, zm), 0.0) + coeff
                elif not (zm & bq):
                    k1 = (xm, zm)
                    k2 = (xm, zm | bq)
                    new_p[k1] = new_p.get(k1, 0.0) + c * coeff
                    new_p[k2] = new_p.get(k2, 0.0) - s * coeff
                else:
                    k1 = (xm, zm)
                    k2 = (xm, zm ^ bq)
                    new_p[k1] = new_p.get(k1, 0.0) + c * coeff
                    new_p[k2] = new_p.get(k2, 0.0) + s * coeff
            paulis = {k: v for k, v in new_p.items() if abs(v) > 1e-15}

        # 3. Reverse R_Y gates (weight-preserving)
        for q in range(n - 1, -1, -1):
            t = float(th_ry[q])
            c, s = math.cos(t), math.sin(t)
            bq = 1 << q
            new_p = {}
            for (xm, zm), coeff in paulis.items():
                xq = 1 if (xm & bq) else 0
                zq = 1 if (zm & bq) else 0
                if xq == zq:
                    new_p[(xm, zm)] = new_p.get((xm, zm), 0.0) + coeff
                elif zq:
                    k1 = (xm, zm)
                    k2 = (xm | bq, zm ^ bq)
                    new_p[k1] = new_p.get(k1, 0.0) + c * coeff
                    new_p[k2] = new_p.get(k2, 0.0) - s * coeff
                else:
                    k1 = (xm, zm)
                    k2 = (xm ^ bq, zm | bq)
                    new_p[k1] = new_p.get(k1, 0.0) + c * coeff
                    new_p[k2] = new_p.get(k2, 0.0) + s * coeff
            paulis = {k: v for k, v in new_p.items() if abs(v) > 1e-15}
    return paulis


def eval_pauli_dict_batch(paulis: dict[tuple[int, int], float], xs: np.ndarray) -> np.ndarray:
    """Evaluate Heisenberg Pauli dict against initial state V(x)|0> = otimes_j R_Y(x_j)|0>."""
    m, n = xs.shape
    if not paulis:
        return np.zeros(m, dtype=np.float64)
    surv = [(xm, zm, coeff) for (xm, zm), coeff in paulis.items() if (xm & zm) == 0]
    if not surv:
        return np.zeros(m, dtype=np.float64)
    sin_x = np.sin(xs)
    cos_x = np.cos(xs)
    xm_arr = np.array([t[0] for t in surv], dtype=np.int64)
    zm_arr = np.array([t[1] for t in surv], dtype=np.int64)
    c_arr = np.array([t[2] for t in surv], dtype=np.float64)
    vals = np.ones((m, len(surv)), dtype=np.float64)
    for q in range(n):
        bq = 1 << q
        has_x = (xm_arr & bq) != 0
        has_z = (zm_arr & bq) != 0
        if np.any(has_x):
            vals[:, has_x] *= sin_x[:, q : q + 1]
        if np.any(has_z):
            vals[:, has_z] *= cos_x[:, q : q + 1]
    return vals @ c_arr


# ---------------------------------------------------------------------------
# Sweep 1: Untrained 2x2x2 concentration & readout MI (with bootstrap CIs)
# ---------------------------------------------------------------------------
def _expectation_y0_sv_batch(psi: np.ndarray, n: int) -> np.ndarray:
    """Exact <psi | Y_0 | psi> for shape (M, 2^n)."""
    half = 1 << (n - 1)
    p0 = psi[:, :half]
    p1 = psi[:, half:]
    return 2.0 * np.sum(np.imag(p0.conj() * p1), axis=1)


def run_sweep1_untrained(seeds: list[int], quick: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sweep 1: Untrained 2x2x2 factorial across n in {4, 6, 8, 10, 12}, 10 seeds."""
    ns = [4, 6] if quick else [4, 6, 8, 10, 12]
    depths = [3, 8]
    n_draws = 8 if quick else 32
    n_inputs = 8 if quick else 16
    models = [
        ("ModelA_polyDLA", base_sim.num_params_model_a, fast_model_a_multi_theta_tail),
        ("ModelB_HEA", base_sim.num_params_model_b, fast_model_b_multi_theta_tail),
    ]
    observables = ("Z0", "Zall")

    seed_rows: list[dict[str, Any]] = []
    for n in ns:
        for seed in seeds:
            rng_s = np.random.default_rng(np.random.SeedSequence([seed, 101, n]))
            xs = rng_s.uniform(-math.pi, math.pi, size=(n_inputs, n))
            psi0 = base_sim.encode_statevector_batch(xs)  # (n_inputs, 2^n)

            for model_name, n_param_fn, tail_fn in models:
                for depth in depths:
                    p = n_param_fn(n, depth)
                    per_layer = 2 * n - 1 if model_name == "ModelA_polyDLA" else 2 * n
                    l_mid = depth // 2
                    p_idx = l_mid * per_layer

                    thetas = rng_s.uniform(-math.pi, math.pi, size=(n_draws, p))
                    psi_init_grp = np.broadcast_to(psi0[None, :, :], (n_draws, n_inputs, 1 << n))

                    # Prefix-cache layers 0..l_mid-1
                    psi_pre = tail_fn(psi_init_grp, thetas, 0, l_mid, n)
                    flat_pre = psi_pre.reshape(n_draws * n_inputs, 1 << n)
                    if model_name == "ModelA_polyDLA":
                        # First gate of layer l_mid is R_Z(theta_{p_idx}) on qubit 0
                        exp_gen = base_sim.expectation_sv_batch(flat_pre, "Z0", n)
                    else:
                        # First gate of layer l_mid is R_Y(theta_{p_idx}) on qubit 0
                        exp_gen = _expectation_y0_sv_batch(flat_pre, n)
                    qfi_vals = np.maximum(0.0, 1.0 - exp_gen * exp_gen)
                    mean_qfi = float(np.mean(qfi_vals))

                    th_p = thetas.copy()
                    th_p[:, p_idx] += 0.5 * math.pi
                    th_m = thetas.copy()
                    th_m[:, p_idx] -= 0.5 * math.pi

                    psi_end = tail_fn(psi_pre, thetas, l_mid, depth, n).reshape(n_draws * n_inputs, 1 << n)
                    psi_p = tail_fn(psi_pre, th_p, l_mid, depth, n).reshape(n_draws * n_inputs, 1 << n)
                    psi_m = tail_fn(psi_pre, th_m, l_mid, depth, n).reshape(n_draws * n_inputs, 1 << n)

                    for obs in observables:
                        f_vals = base_sim.expectation_sv_batch(psi_end, obs, n).reshape(n_draws, n_inputs)
                        f_p = base_sim.expectation_sv_batch(psi_p, obs, n).reshape(n_draws, n_inputs)
                        f_m = base_sim.expectation_sv_batch(psi_m, obs, n).reshape(n_draws, n_inputs)
                        grads = 0.5 * (f_p - f_m)

                        var_grad_mid = float(np.mean(np.var(grads, axis=0)))
                        var_out = float(np.mean(np.var(f_vals, axis=0)))
                        var_out_x = float(np.mean(np.var(f_vals, axis=1)))
                        i_post_list = [
                            base_sim.classical_post_mi_nats(f_vals[r], obs)["i_shannon_post_nats"]
                            for r in range(n_draws)
                        ]
                        i_shannon_post_nats = float(np.mean(i_post_list))

                        denom = np.maximum(1.0 - f_vals * f_vals, 1e-12)
                        cfi_vals = (grads * grads) / denom
                        cfi_mid = float(np.mean(cfi_vals))
                        inv_mean_cfi_mid = 1.0 / max(cfi_mid, 1e-18)

                        seed_rows.append(
                            {
                                "seed": seed,
                                "n": n,
                                "model": model_name,
                                "observable": obs,
                                "depth": depth,
                                "num_params": p,
                                "var_grad_mid": var_grad_mid,
                                "var_out": var_out,
                                "var_out_x": var_out_x,
                                "i_shannon_post_nats": i_shannon_post_nats,
                                "cfi_mid": cfi_mid,
                                "qfi_mid": mean_qfi,
                                "inv_mean_cfi_mid": inv_mean_cfi_mid,
                                "haar_2design_var_theory": base_sim.haar_2design_variance(obs, n),
                            }
                        )

    # Aggregate 10-seed mean +/- 95% bootstrap CI (1000 resamples)
    metrics = [
        "var_grad_mid",
        "var_out",
        "var_out_x",
        "i_shannon_post_nats",
        "cfi_mid",
        "qfi_mid",
        "inv_mean_cfi_mid",
    ]
    summary_rows: list[dict[str, Any]] = []
    for n in ns:
        for model_name, _, _ in models:
            for obs in observables:
                for depth in depths:
                    sub = [
                        r
                        for r in seed_rows
                        if r["n"] == n
                        and r["model"] == model_name
                        and r["observable"] == obs
                        and r["depth"] == depth
                    ]
                    row: dict[str, Any] = {
                        "n": n,
                        "model": model_name,
                        "observable": obs,
                        "depth": depth,
                        "num_params": sub[0]["num_params"],
                        "n_seeds": len(sub),
                        "haar_2design_var_theory": sub[0]["haar_2design_var_theory"],
                    }
                    for m_idx, metric in enumerate(metrics):
                        st = bootstrap_stats([r[metric] for r in sub], n_resamples=1000, boot_seed=5000 + n * 100 + depth * 10 + m_idx)
                        row[f"{metric}_mean"] = st["mean"]
                        row[f"{metric}_std"] = st["std"]
                        row[f"{metric}_ci95_low"] = st["ci95_low"]
                        row[f"{metric}_ci95_high"] = st["ci95_high"]
                    summary_rows.append(row)
    return summary_rows, seed_rows


# ---------------------------------------------------------------------------
# Sweep 2: Multi-shot binomial count sufficiency & majority-vote tightness
# ---------------------------------------------------------------------------
def exact_binomial_multishot_metrics(
    preds: np.ndarray,
    ys: np.ndarray,
    obs: str,
    m_shots: int,
    rng_mc: np.random.Generator,
) -> dict[str, float]:
    """Compute exact sufficient-statistic I(X:K) = I(X:Y_hat^M), I(Y:K), and majority-vote accuracy."""
    p_plus = base_sim._binary_povm_plus_probs(preds, obs)
    m_eval = len(p_plus)
    p_max = float(max(np.mean(ys == 1.0), np.mean(ys == -1.0)))

    # 1-shot MI
    cmi_1 = base_sim.classical_post_mi_nats(preds, obs)
    i_1shot = cmi_1["i_shannon_post_nats"]

    # Exact (m_eval, M+1) binomial PMF matrix via log-space gammaln
    k_vec = np.arange(m_shots + 1, dtype=np.float64)[None, :]
    log_binom = gammaln(m_shots + 1) - gammaln(k_vec + 1.0) - gammaln(m_shots - k_vec + 1.0)
    pmf = np.zeros((m_eval, m_shots + 1), dtype=np.float64)
    interior = (p_plus > 0.0) & (p_plus < 1.0)
    if np.any(interior):
        p_in = p_plus[interior, None]
        log_p = log_binom + k_vec * np.log(p_in) + (float(m_shots) - k_vec) * np.log(1.0 - p_in)
        pmf[interior] = np.exp(log_p)
    pmf[p_plus <= 0.0, 0] = 1.0
    pmf[p_plus >= 1.0, m_shots] = 1.0
    # Renormalize rows slightly for numerical hygiene
    pmf /= np.sum(pmf, axis=1, keepdims=True)

    p_bar = np.mean(pmf, axis=0)  # (M+1,)
    # Exact I(X : K) = mean_i sum_k P(k|x_i) * ln(P(k|x_i) / p_bar(k))
    mask = pmf > 0.0
    kl_x = np.zeros_like(pmf)
    p_bar_b = np.broadcast_to(p_bar[None, :], pmf.shape)
    kl_x[mask] = pmf[mask] * (np.log(pmf[mask]) - np.log(np.maximum(p_bar_b[mask], 1e-300)))
    i_exact_x_k = max(0.0, float(np.mean(np.sum(kl_x, axis=1))))

    # Exact I(Y : K)
    pos_mask = ys > 0.0
    neg_mask = ~pos_mask
    w_pos = float(np.mean(pos_mask))
    w_neg = 1.0 - w_pos
    i_exact_y_k = 0.0
    if w_pos > 0.0 and w_neg > 0.0:
        p_pos_bar = np.mean(pmf[pos_mask], axis=0)
        p_neg_bar = np.mean(pmf[neg_mask], axis=0)
        for w_y, p_y in ((w_pos, p_pos_bar), (w_neg, p_neg_bar)):
            m_y = p_y > 0.0
            i_exact_y_k += w_y * float(np.sum(p_y[m_y] * (np.log(p_y[m_y]) - np.log(np.maximum(p_bar[m_y], 1e-300)))))
    i_exact_y_k = max(0.0, i_exact_y_k)

    # Exact majority-vote accuracy (unbiased coin tie-break when m_shots is even and K == M/2)
    half_k = m_shots // 2
    if m_shots % 2 == 1:
        prob_pred_pos = np.sum(pmf[:, half_k + 1 :], axis=1)
        prob_pred_neg = np.sum(pmf[:, : half_k + 1], axis=1)
    else:
        prob_tie = pmf[:, half_k]
        prob_pred_pos = np.sum(pmf[:, half_k + 1 :], axis=1) + 0.5 * prob_tie
        prob_pred_neg = np.sum(pmf[:, :half_k], axis=1) + 0.5 * prob_tie
    mv_exact_acc = float(np.mean(np.where(pos_mask, prob_pred_pos, prob_pred_neg)))
    delta_util_mv = max(0.0, mv_exact_acc - p_max)

    # Empirical Monte Carlo majority-vote accuracy
    k_draws = rng_mc.binomial(m_shots, np.clip(p_plus, 0.0, 1.0))
    if m_shots % 2 == 1:
        y_hat = np.where(k_draws > half_k, 1.0, -1.0)
    else:
        tie_coins = rng_mc.choice([-1.0, 1.0], size=m_eval)
        y_hat = np.where(k_draws > half_k, 1.0, np.where(k_draws < half_k, -1.0, tie_coins))
    mv_mc_acc = float(np.mean(y_hat == ys))

    i_m_times_i1 = float(m_shots) * i_1shot
    i_joint_upper = min(math.log(2.0), i_m_times_i1)

    return {
        "i_1shot_nats": i_1shot,
        "i_exact_x_k_nats": i_exact_x_k,
        "i_exact_y_k_nats": i_exact_y_k,
        "i_m_times_i1_nats": i_m_times_i1,
        "i_joint_upper_nats": i_joint_upper,
        "p_max": p_max,
        "mv_exact_acc": mv_exact_acc,
        "mv_mc_acc": mv_mc_acc,
        "delta_util_mv": delta_util_mv,
        "pinsker_xk_bound": math.sqrt(0.5 * i_exact_x_k),
        "pinsker_yk_bound": math.sqrt(0.5 * i_exact_y_k),
        "pinsker_mi_upper_bound": math.sqrt(0.5 * i_m_times_i1),
        "pinsker_joint_upper_bound": math.sqrt(0.5 * i_joint_upper),
    }


def run_sweep2_multishot(
    eval_records: list[dict[str, Any]],
    quick: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Sweep 2 across M_shots in {1, 10, 100, 1000} for n in {4, 6, 8}."""
    m_shots_list = [1, 10, 100, 1000] if not quick else [1, 10, 100]
    rows: list[dict[str, Any]] = []
    violations = 0
    for rec in eval_records:
        seed = int(rec["seed"])
        n = int(rec["n"])
        model = str(rec["model"])
        obs = str(rec["observable"])
        depth = int(rec["depth"])
        regime = str(rec["regime"])
        preds = rec["preds"]
        ys = rec["ys"]
        model_id = {"ModelA_polyDLA": 0, "ModelB_HEA": 1}[model]
        observable_id = {"Z0": 0, "Zall": 1}[obs]
        rng_mc = np.random.default_rng(
            np.random.SeedSequence([seed, 202, n, depth, model_id, observable_id, int(regime == "trained")])
        )
        for m_shots in m_shots_list:
            met = exact_binomial_multishot_metrics(preds, ys, obs, m_shots, rng_mc)
            if met["delta_util_mv"] > met["pinsker_xk_bound"] + 1e-12:
                violations += 1
            if met["delta_util_mv"] > met["pinsker_yk_bound"] + 1e-12:
                violations += 1
            if met["i_exact_x_k_nats"] > met["i_m_times_i1_nats"] + 1e-12:
                violations += 1
            if met["i_exact_y_k_nats"] > met["i_joint_upper_nats"] + 1e-12:
                violations += 1
            rows.append(
                {
                    "seed": seed,
                    "n": n,
                    "model": model,
                    "observable": obs,
                    "depth": depth,
                    "regime": regime,
                    "m_shots": m_shots,
                    **met,
                }
            )

    summary_keys = [
        "mv_exact_acc",
        "mv_mc_acc",
        "delta_util_mv",
        "i_1shot_nats",
        "i_exact_x_k_nats",
        "i_exact_y_k_nats",
        "i_joint_upper_nats",
        "pinsker_xk_bound",
        "pinsker_yk_bound",
        "pinsker_joint_upper_bound",
    ]
    summary_rows: list[dict[str, Any]] = []
    combos = sorted({(r["regime"], r["n"], r["model"], r["observable"], r["depth"], r["m_shots"]) for r in rows})
    for idx_c, (regime, n, model, obs, depth, m_shots) in enumerate(combos):
        sub = [
            r
            for r in rows
            if r["regime"] == regime
            and r["n"] == n
            and r["model"] == model
            and r["observable"] == obs
            and r["depth"] == depth
            and r["m_shots"] == m_shots
        ]
        s_row: dict[str, Any] = {
            "regime": regime,
            "n": n,
            "model": model,
            "observable": obs,
            "depth": depth,
            "m_shots": m_shots,
            "n_seeds": len(sub),
            "p_max_mean": float(np.mean([r["p_max"] for r in sub])),
        }
        for k_i, k_name in enumerate(summary_keys):
            st = bootstrap_stats([r[k_name] for r in sub], n_resamples=1000, boot_seed=9000 + idx_c * 20 + k_i)
            s_row[f"{k_name}_mean"] = st["mean"]
            s_row[f"{k_name}_ci95_low"] = st["ci95_low"]
            s_row[f"{k_name}_ci95_high"] = st["ci95_high"]
        summary_rows.append(s_row)
    return rows, summary_rows, violations


# ---------------------------------------------------------------------------
# Classical & Surrogate Baselines
# ---------------------------------------------------------------------------
def build_trig_deg2_features(xs: np.ndarray) -> np.ndarray:
    """Degree-1 and degree-2 trigonometric features:
    {cos(x_j), sin(x_j), cos(x_i)*sin(x_j), sin(x_i)*sin(x_j) (i<=j)}.
    """
    m, n = xs.shape
    c = np.cos(xs)
    s = np.sin(xs)
    feats = [c, s]
    # cos(x_i) * sin(x_j) for all (i, j)
    cs = (c[:, :, None] * s[:, None, :]).reshape(m, n * n)
    feats.append(cs)
    # sin(x_i) * sin(x_j) for i <= j
    tri_i, tri_j = np.triu_indices(n)
    ss = s[:, tri_i] * s[:, tri_j]
    feats.append(ss)
    return np.hstack(feats)


def _eval_prob_or_score_metrics(
    scores: np.ndarray, ys: np.ndarray, *, is_prob: bool
) -> tuple[float, float, float]:
    """Compute (det_acc, povm_acc, squared_loss) from either predicted P(y=+1) or [-1,1] score."""
    if is_prob:
        p_plus = np.clip(scores, 0.0, 1.0)
        f_equiv = 2.0 * p_plus - 1.0
    else:
        f_equiv = np.clip(scores, -1.0, 1.0)
        p_plus = 0.5 * (1.0 + f_equiv)
    det_acc = float(np.mean(np.where(f_equiv >= 0.0, 1.0, -1.0) == ys))
    povm_risk = float(np.mean(np.where(ys > 0.0, 1.0 - p_plus, p_plus)))
    sq_loss = float(np.mean(0.25 * (f_equiv - ys) ** 2))
    return det_acc, 1.0 - povm_risk, sq_loss


def _cv_logreg(
    x_tr_feat: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
    *,
    budget_k: int | None = None,
) -> tuple[Any, float, int]:
    """5-fold CV for LogisticRegression (with optional SelectKBest feature budget)."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    c_grid = [0.01, 0.1, 1.0, 10.0, 100.0]
    best_c = c_grid[0]
    best_cv = -1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for c_val in c_grid:
            fold_accs = []
            for tr_idx, va_idx in skf.split(x_tr_feat, y_tr):
                steps: list[tuple[str, Any]] = []
                if budget_k is not None and budget_k < x_tr_feat.shape[1]:
                    steps.append(("sel", SelectKBest(f_classif, k=budget_k)))
                steps.extend(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(C=c_val, max_iter=2000, random_state=seed)),
                    ]
                )
                pipe = Pipeline(steps)
                pipe.fit(x_tr_feat[tr_idx], y_tr[tr_idx])
                fold_accs.append(float(np.mean(pipe.predict(x_tr_feat[va_idx]) == y_tr[va_idx])))
            mean_acc = float(np.mean(fold_accs))
            if mean_acc > best_cv + 1e-12:
                best_cv = mean_acc
                best_c = c_val

        final_steps: list[tuple[str, Any]] = []
        if budget_k is not None and budget_k < x_tr_feat.shape[1]:
            final_steps.append(("sel", SelectKBest(f_classif, k=budget_k)))
        final_steps.extend(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=best_c, max_iter=2000, random_state=seed)),
            ]
        )
        final_pipe = Pipeline(final_steps)
        final_pipe.fit(x_tr_feat, y_tr)
    clf = final_pipe.named_steps["clf"]
    n_params = int(clf.coef_.size + clf.intercept_.size)
    return final_pipe, best_c, n_params


def _cv_rff(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    d_rff: int,
    seed: int,
    *,
    head: str,
) -> tuple[np.ndarray, np.ndarray, Any, float, float]:
    """5-fold CV over RFF bandwidth gamma and L2 regularization (Logistic or Ridge)."""
    n = x_tr.shape[1]
    rng_rff = np.random.default_rng(np.random.SeedSequence([seed, 777, n, d_rff]))
    z_base = rng_rff.normal(0.0, 1.0, size=(n, d_rff))
    b_vec = rng_rff.uniform(0.0, 2.0 * math.pi, size=(1, d_rff))
    scale = math.sqrt(2.0 / float(d_rff))

    gammas = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
    regs = [0.01, 0.1, 1.0, 10.0, 100.0] if head == "logreg" else [1e-3, 1e-2, 1e-1, 1.0, 10.0]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    best_score = -1.0
    best_gamma, best_reg = gammas[0], regs[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for gamma in gammas:
            phi_all = scale * np.cos(x_tr @ (gamma * z_base) + b_vec)
            for reg in regs:
                fold_accs = []
                for tr_idx, va_idx in skf.split(phi_all, y_tr):
                    if head == "logreg":
                        model = LogisticRegression(C=reg, max_iter=2000, random_state=seed)
                        model.fit(phi_all[tr_idx], y_tr[tr_idx])
                        preds = model.predict(phi_all[va_idx])
                    else:
                        model = Ridge(alpha=reg)
                        model.fit(phi_all[tr_idx], y_tr[tr_idx])
                        preds = np.where(model.predict(phi_all[va_idx]) >= 0.0, 1.0, -1.0)
                    fold_accs.append(float(np.mean(preds == y_tr[va_idx])))
                mean_acc = float(np.mean(fold_accs))
                if mean_acc > best_score + 1e-12:
                    best_score = mean_acc
                    best_gamma, best_reg = gamma, reg

        w_final = best_gamma * z_base
        phi_tr = scale * np.cos(x_tr @ w_final + b_vec)
        if head == "logreg":
            final_model = LogisticRegression(C=best_reg, max_iter=2000, random_state=seed)
        else:
            final_model = Ridge(alpha=best_reg)
        final_model.fit(phi_tr, y_tr)
    return w_final, b_vec, final_model, best_gamma, best_reg


def _tune_mlp_matched(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    target_params: int,
    seed: int,
) -> tuple[Any, int, int, float, float]:
    """2-layer MLPClassifier sized to match target_params closely, tuned on m_val."""
    n = x_tr.shape[1]
    h = max(2, int(round((target_params - 1) / float(n + 2))))
    scaler = StandardScaler().fit(x_tr)
    x_tr_s = scaler.transform(x_tr)
    x_val_s = scaler.transform(x_val)

    best_clf = None
    best_val_loss = float("inf")
    best_val_acc = -1.0
    best_lr, best_alpha = 0.01, 1e-3

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for lr_init in (0.003, 0.01, 0.03, 0.1):
            for alpha in (1e-4, 1e-3, 1e-2, 1e-1):
                clf = MLPClassifier(
                    hidden_layer_sizes=(h,),
                    activation="tanh",
                    solver="adam",
                    learning_rate_init=lr_init,
                    alpha=alpha,
                    max_iter=800,
                    random_state=seed,
                )
                clf.fit(x_tr_s, y_tr)
                probs_val = clf.predict_proba(x_val_s)[:, 1]
                val_acc, _, val_loss = _eval_prob_or_score_metrics(probs_val, y_val, is_prob=True)
                if (val_loss < best_val_loss - 1e-12) or (
                    abs(val_loss - best_val_loss) <= 1e-12 and val_acc > best_val_acc
                ):
                    best_val_loss = val_loss
                    best_val_acc = val_acc
                    best_clf = clf
                    best_lr, best_alpha = lr_init, alpha

    assert best_clf is not None
    actual_params = sum(int(w.size) for w in best_clf.coefs_) + sum(int(b.size) for b in best_clf.intercepts_)
    return (scaler, best_clf), h, actual_params, best_lr, best_alpha


# ---------------------------------------------------------------------------
# Sweep 3: Deconfounded Trained 2x2x2 + LR Grid + 5 Classical Baselines
# ---------------------------------------------------------------------------
def run_sweep3_and_baselines(
    seeds: list[int],
    quick: bool,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, float],
]:
    ns_grid = [4, 6] if quick else [4, 6, 8]
    ns_all = ns_grid if quick else [4, 6, 8, 10]
    m_train = 64
    m_val = 64
    m_test = 200 if quick else 400
    m_shots = 100
    n_steps = 10 if quick else 12
    lrs = [0.08, 0.25] if quick else [0.05, 0.08, 0.15, 0.25]
    depths = [3, 8]
    models = [
        ("ModelA_polyDLA", base_sim.num_params_model_a),
        ("ModelB_HEA", base_sim.num_params_model_b),
    ]
    observables = ("Z0", "Zall")

    # 1. Generate deterministic splits per (seed, n)
    splits: dict[tuple[int, int], tuple[np.ndarray, ...]] = {}
    for n in ns_all:
        for seed in seeds:
            rng_d = np.random.default_rng(np.random.SeedSequence([seed, 303, n]))
            x_tr = rng_d.uniform(-math.pi, math.pi, size=(m_train, n))
            y_tr = base_sim._target_labels(x_tr)
            x_val = rng_d.uniform(-math.pi, math.pi, size=(m_val, n))
            y_val = base_sim._target_labels(x_val)
            x_te = rng_d.uniform(-math.pi, math.pi, size=(m_test, n))
            y_te = base_sim._target_labels(x_te)
            splits[(seed, n)] = (x_tr, y_tr, x_val, y_val, x_te, y_te)

    def _run_quantum_cell(
        seed: int, n: int, model_name: str, n_param_fn: Any, obs: str, depth: int, lr: float
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x_tr, y_tr, x_val, y_val, x_te, y_te = splits[(seed, n)]
        p = n_param_fn(n, depth)
        r_const = float(min(np.mean(y_te == 1.0), np.mean(y_te == -1.0)))

        model_id = 1 if model_name == "ModelA_polyDLA" else 2
        obs_id = 1 if obs == "Z0" else 2
        lr_id = int(round(lr * 1000))
        rng_cell = np.random.default_rng(np.random.SeedSequence([seed, 404, n, model_id, obs_id, depth, lr_id]))

        # Capture initial draw (before training) for Sweep 2 untrained check
        theta_init = rng_cell.uniform(-math.pi, math.pi, size=p)
        rng_train = np.random.default_rng(np.random.SeedSequence([seed, 405, n, model_id, obs_id, depth, lr_id]))
        # Run finite-shot Adam starting from theta_init
        t_start = time.perf_counter()
        theta_hat = theta_init.copy()
        m_adam = np.zeros(p, dtype=np.float64)
        v_adam = np.zeros(p, dtype=np.float64)
        b1, b2, eps = 0.9, 0.999, 1e-8
        batch_size = min(m_train, 4)
        for step in range(1, n_steps + 1):
            idx_b = rng_train.choice(m_train, size=batch_size, replace=False)
            xb, yb = x_tr[idx_b], y_tr[idx_b]
            f0_ex, fp_ex, fm_ex = fast_prefix_cached_param_shift(model_name, xb, theta_hat, depth, obs)
            all_ex = np.concatenate([f0_ex[None, :], fp_ex, fm_ex], axis=0).ravel()
            exps_shots = base_sim.sample_povm_expectation_batch(all_ex, obs, m_shots, rng_train).reshape(
                1 + 2 * p, batch_size
            )
            f_hats = exps_shots[0]
            fp = exps_shots[1 : 1 + p]
            fm = exps_shots[1 + p :]
            dloss_df = 0.5 * (f_hats - yb) / float(batch_size)
            grad = 0.5 * ((fp - fm) @ dloss_df)
            m_adam = b1 * m_adam + (1.0 - b1) * grad
            v_adam = b2 * v_adam + (1.0 - b2) * (grad * grad)
            m_hat = m_adam / (1.0 - b1 ** step)
            v_hat = v_adam / (1.0 - b2 ** step)
            theta_hat -= lr * m_hat / (np.sqrt(v_hat) + eps)
        train_time_s = time.perf_counter() - t_start

        emp_risk, train_det_acc, _, _ = _eval_dataset_fast(model_name, x_tr, y_tr, theta_hat, depth, obs)
        val_risk, val_det_acc, val_povm_risk, _ = _eval_dataset_fast(model_name, x_val, y_val, theta_hat, depth, obs)
        t_ev0 = time.perf_counter()
        true_risk, det_threshold_acc, povm_risk_01, te_preds = _eval_dataset_fast(
            model_name, x_te, y_te, theta_hat, depth, obs
        )
        sv_eval_time_s = time.perf_counter() - t_ev0
        _, _, _, init_te_preds = _eval_dataset_fast(model_name, x_te, y_te, theta_init, depth, obs)

        cmi = base_sim.classical_post_mi_nats(te_preds, obs)
        gen_gap = abs(true_risk - emp_risk)
        povm_acc = 1.0 - povm_risk_01
        delta_util_povm = max(0.0, r_const - povm_risk_01)
        pinsker_mi_bound = math.sqrt(0.5 * cmi["i_shannon_post_nats"])
        util_adv_det = max(0.0, det_threshold_acc - (1.0 - r_const))

        row = {
            "seed": seed,
            "n": n,
            "model": model_name,
            "observable": obs,
            "depth": depth,
            "lr": lr,
            "num_params": p,
            "m_train": m_train,
            "m_val": m_val,
            "m_test": m_test,
            "m_shots": m_shots,
            "emp_risk": emp_risk,
            "val_risk": val_risk,
            "true_risk": true_risk,
            "gen_gap": gen_gap,
            "train_det_acc": train_det_acc,
            "val_det_acc": val_det_acc,
            "val_povm_acc": 1.0 - val_povm_risk,
            "det_threshold_acc": det_threshold_acc,
            "povm_risk_01": povm_risk_01,
            "povm_acc": povm_acc,
            "r_const_01": r_const,
            "delta_util_povm": delta_util_povm,
            "pinsker_mi_bound": pinsker_mi_bound,
            "util_adv_det": util_adv_det,
            "var_x_pred": float(np.var(te_preds)),
            "train_time_s": train_time_s,
            "sv_eval_time_s": sv_eval_time_s,
            **cmi,
        }
        return row, theta_init, theta_hat, te_preds, init_te_preds

    lr_grid_rows: list[dict[str, Any]] = []
    trained_selected_rows: list[dict[str, Any]] = []
    sweep2_eval_records: list[dict[str, Any]] = []
    selected_thetas: dict[tuple[int, int, str, str, int], dict[str, Any]] = {}

    # 2. Run full 2x2x2x4 LR sensitivity grid at n in ns_grid ({4, 6, 8})
    for n in ns_grid:
        for seed in seeds:
            _, _, _, _, x_te, y_te = splits[(seed, n)]
            for model_name, n_param_fn in models:
                for obs in observables:
                    for depth in depths:
                        cell_candidates = []
                        for lr in lrs:
                            row, th_init, th_hat, te_preds, init_preds = _run_quantum_cell(
                                seed, n, model_name, n_param_fn, obs, depth, lr
                            )
                            lr_grid_rows.append(row)
                            cell_candidates.append((row, th_init, th_hat, te_preds, init_preds))
                        # Select best LR strictly via m_val (lowest val_risk, tie-break highest val_det_acc)
                        best_row, b_init, b_hat, b_te_preds, b_init_preds = min(
                            cell_candidates,
                            key=lambda item: (item[0]["val_risk"], -item[0]["val_det_acc"], item[0]["lr"]),
                        )
                        trained_selected_rows.append(best_row)
                        selected_thetas[(seed, n, model_name, obs, depth)] = {
                            "theta_init": b_init,
                            "theta_hat": b_hat,
                            "te_preds": b_te_preds,
                            "sv_eval_time_s": best_row["sv_eval_time_s"],
                            "train_time_s": best_row["train_time_s"],
                            "lr": best_row["lr"],
                        }
                        sweep2_eval_records.append(
                            {
                                "seed": seed,
                                "n": n,
                                "model": model_name,
                                "observable": obs,
                                "depth": depth,
                                "regime": "trained",
                                "preds": b_te_preds,
                                "ys": y_te,
                            }
                        )
                        sweep2_eval_records.append(
                            {
                                "seed": seed,
                                "n": n,
                                "model": model_name,
                                "observable": obs,
                                "depth": depth,
                                "regime": "untrained",
                                "preds": b_init_preds,
                                "ys": y_te,
                            }
                        )

    # 3. Determine cell-level m_val-selected LR from max(ns_grid) (i.e. n=8) for n=10
    if not quick:
        n_ref = max(ns_grid)
        cell_lr_map: dict[tuple[str, str, int], float] = {}
        for model_name, _ in models:
            for obs in observables:
                for depth in depths:
                    lr_scores = []
                    for lr in lrs:
                        sub = [
                            r
                            for r in lr_grid_rows
                            if r["n"] == n_ref
                            and r["model"] == model_name
                            and r["observable"] == obs
                            and r["depth"] == depth
                            and r["lr"] == lr
                        ]
                        lr_scores.append((float(np.mean([r["val_risk"] for r in sub])), -float(np.mean([r["val_det_acc"] for r in sub])), lr))
                    cell_lr_map[(model_name, obs, depth)] = min(lr_scores)[2]

        for seed in seeds:
            for model_name, n_param_fn in models:
                for obs in observables:
                    for depth in depths:
                        lr_sel = cell_lr_map[(model_name, obs, depth)]
                        row, th_init, th_hat, te_preds, _ = _run_quantum_cell(
                            seed, 10, model_name, n_param_fn, obs, depth, lr_sel
                        )
                        trained_selected_rows.append(row)
                        selected_thetas[(seed, 10, model_name, obs, depth)] = {
                            "theta_init": th_init,
                            "theta_hat": th_hat,
                            "te_preds": te_preds,
                            "sv_eval_time_s": row["sv_eval_time_s"],
                            "train_time_s": row["train_time_s"],
                            "lr": lr_sel,
                        }

    # Summarize trained_deconfounded across 10 seeds
    trained_summary_rows: list[dict[str, Any]] = []
    q_metrics = [
        "det_threshold_acc",
        "povm_acc",
        "delta_util_povm",
        "util_adv_det",
        "emp_risk",
        "val_risk",
        "true_risk",
        "gen_gap",
        "i_shannon_post_nats",
        "pinsker_mi_bound",
    ]
    for n in ns_all:
        for model_name, _ in models:
            for obs in observables:
                for depth in depths:
                    sub = [
                        r
                        for r in trained_selected_rows
                        if r["n"] == n
                        and r["model"] == model_name
                        and r["observable"] == obs
                        and r["depth"] == depth
                    ]
                    s_row: dict[str, Any] = {
                        "n": n,
                        "model": model_name,
                        "observable": obs,
                        "depth": depth,
                        "num_params": sub[0]["num_params"],
                        "n_seeds": len(sub),
                        "lr_mean": float(np.mean([r["lr"] for r in sub])),
                        "r_const_01_mean": float(np.mean([r["r_const_01"] for r in sub])),
                    }
                    for m_i, metric in enumerate(q_metrics):
                        st = bootstrap_stats([r[metric] for r in sub], n_resamples=1000, boot_seed=7000 + n * 100 + depth * 10 + m_i)
                        s_row[f"{metric}_mean"] = st["mean"]
                        s_row[f"{metric}_std"] = st["std"]
                        s_row[f"{metric}_ci95_low"] = st["ci95_low"]
                        s_row[f"{metric}_ci95_high"] = st["ci95_high"]
                    trained_summary_rows.append(s_row)

    # 4. Run all 5 Classical / Surrogate Baselines on identical splits
    baseline_rows: list[dict[str, Any]] = []
    gsim_max_diff = 0.0
    pp_exact_max_diff = 0.0

    for n in ns_all:
        p_b8 = base_sim.num_params_model_b(n, 8)
        p_b3 = base_sim.num_params_model_b(n, 3)
        p_a3 = base_sim.num_params_model_a(n, 3)

        for seed in seeds:
            x_tr, y_tr, x_val, y_val, x_te, y_te = splits[(seed, n)]
            r_const = float(min(np.mean(y_te == 1.0), np.mean(y_te == -1.0)))

            # --- Baseline 1: LogisticRegression on degree-1 & degree-2 trig features ---
            f_tr = build_trig_deg2_features(x_tr)
            f_val = build_trig_deg2_features(x_val)
            f_te = build_trig_deg2_features(x_te)

            t0 = time.perf_counter()
            lr_full_pipe, best_c_full, n_p_full = _cv_logreg(f_tr, y_tr, seed, budget_k=None)
            dt_full = time.perf_counter() - t0
            tr_acc_f, _, tr_loss_f = _eval_prob_or_score_metrics(lr_full_pipe.predict_proba(f_tr)[:, 1], y_tr, is_prob=True)
            va_acc_f, _, va_loss_f = _eval_prob_or_score_metrics(lr_full_pipe.predict_proba(f_val)[:, 1], y_val, is_prob=True)
            te_acc_f, povm_acc_f, te_loss_f = _eval_prob_or_score_metrics(lr_full_pipe.predict_proba(f_te)[:, 1], y_te, is_prob=True)
            baseline_rows.append(
                {
                    "seed": seed,
                    "n": n,
                    "baseline": "LogReg_TrigDeg2_Full",
                    "detail": f"C={best_c_full}",
                    "num_params": n_p_full,
                    "train_acc": tr_acc_f,
                    "val_acc": va_acc_f,
                    "test_acc": te_acc_f,
                    "povm_acc": povm_acc_f,
                    "r_const_01": r_const,
                    "emp_risk": tr_loss_f,
                    "val_risk": va_loss_f,
                    "true_risk": te_loss_f,
                    "gen_gap": abs(te_loss_f - tr_loss_f),
                    "extra_metric": 0.0,
                    "runtime_s": dt_full,
                }
            )

            t0 = time.perf_counter()
            lr_b8_pipe, best_c_b8, n_p_b8 = _cv_logreg(f_tr, y_tr, seed, budget_k=min(f_tr.shape[1], p_b8))
            dt_b8 = time.perf_counter() - t0
            tr_acc_b8, _, tr_loss_b8 = _eval_prob_or_score_metrics(lr_b8_pipe.predict_proba(f_tr)[:, 1], y_tr, is_prob=True)
            va_acc_b8, _, va_loss_b8 = _eval_prob_or_score_metrics(lr_b8_pipe.predict_proba(f_val)[:, 1], y_val, is_prob=True)
            te_acc_b8, povm_acc_b8, te_loss_b8 = _eval_prob_or_score_metrics(lr_b8_pipe.predict_proba(f_te)[:, 1], y_te, is_prob=True)
            baseline_rows.append(
                {
                    "seed": seed,
                    "n": n,
                    "baseline": "LogReg_TrigDeg2_BudgetMatched_pB8",
                    "detail": f"C={best_c_b8},k<={p_b8}",
                    "num_params": n_p_b8,
                    "train_acc": tr_acc_b8,
                    "val_acc": va_acc_b8,
                    "test_acc": te_acc_b8,
                    "povm_acc": povm_acc_b8,
                    "r_const_01": r_const,
                    "emp_risk": tr_loss_b8,
                    "val_risk": va_loss_b8,
                    "true_risk": te_loss_b8,
                    "gen_gap": abs(te_loss_b8 - tr_loss_b8),
                    "extra_metric": 0.0,
                    "runtime_s": dt_b8,
                }
            )

            t0 = time.perf_counter()
            lr_b3_pipe, best_c_b3, n_p_b3 = _cv_logreg(f_tr, y_tr, seed, budget_k=min(f_tr.shape[1], p_b3))
            dt_b3 = time.perf_counter() - t0
            tr_acc_b3, _, tr_loss_b3 = _eval_prob_or_score_metrics(lr_b3_pipe.predict_proba(f_tr)[:, 1], y_tr, is_prob=True)
            va_acc_b3, _, va_loss_b3 = _eval_prob_or_score_metrics(lr_b3_pipe.predict_proba(f_val)[:, 1], y_val, is_prob=True)
            te_acc_b3, povm_acc_b3, te_loss_b3 = _eval_prob_or_score_metrics(lr_b3_pipe.predict_proba(f_te)[:, 1], y_te, is_prob=True)
            baseline_rows.append(
                {
                    "seed": seed,
                    "n": n,
                    "baseline": "LogReg_TrigDeg2_BudgetMatched_pB3",
                    "detail": f"C={best_c_b3},k<={p_b3}",
                    "num_params": n_p_b3,
                    "train_acc": tr_acc_b3,
                    "val_acc": va_acc_b3,
                    "test_acc": te_acc_b3,
                    "povm_acc": povm_acc_b3,
                    "r_const_01": r_const,
                    "emp_risk": tr_loss_b3,
                    "val_risk": va_loss_b3,
                    "true_risk": te_loss_b3,
                    "gen_gap": abs(te_loss_b3 - tr_loss_b3),
                    "extra_metric": 0.0,
                    "runtime_s": dt_b3,
                }
            )

            # --- Baseline 2: RFF (sweke2025potential), D = p_B(n, 8) ---
            for head_name, label_name in (("logreg", "RFF_LogReg_pB8"), ("ridge", "RFF_Ridge_pB8")):
                t0 = time.perf_counter()
                w_rff, b_rff, clf_rff, g_rff, reg_rff = _cv_rff(x_tr, y_tr, p_b8, seed, head=head_name)
                dt_rff = time.perf_counter() - t0
                sc = math.sqrt(2.0 / float(p_b8))
                phi_tr = sc * np.cos(x_tr @ w_rff + b_rff)
                phi_val = sc * np.cos(x_val @ w_rff + b_rff)
                phi_te = sc * np.cos(x_te @ w_rff + b_rff)
                if head_name == "logreg":
                    tr_s, va_s, te_s = (
                        clf_rff.predict_proba(phi_tr)[:, 1],
                        clf_rff.predict_proba(phi_val)[:, 1],
                        clf_rff.predict_proba(phi_te)[:, 1],
                    )
                    is_p = True
                else:
                    tr_s, va_s, te_s = clf_rff.predict(phi_tr), clf_rff.predict(phi_val), clf_rff.predict(phi_te)
                    is_p = False
                tr_acc_r, _, tr_loss_r = _eval_prob_or_score_metrics(tr_s, y_tr, is_prob=is_p)
                va_acc_r, _, va_loss_r = _eval_prob_or_score_metrics(va_s, y_val, is_prob=is_p)
                te_acc_r, povm_acc_r, te_loss_r = _eval_prob_or_score_metrics(te_s, y_te, is_prob=is_p)
                baseline_rows.append(
                    {
                        "seed": seed,
                        "n": n,
                        "baseline": label_name,
                        "detail": f"D={p_b8},gamma={g_rff},reg={reg_rff}",
                        "num_params": p_b8 + 1,
                        "train_acc": tr_acc_r,
                        "val_acc": va_acc_r,
                        "test_acc": te_acc_r,
                        "povm_acc": povm_acc_r,
                        "r_const_01": r_const,
                        "emp_risk": tr_loss_r,
                        "val_risk": va_loss_r,
                        "true_risk": te_loss_r,
                        "gen_gap": abs(te_loss_r - tr_loss_r),
                        "extra_metric": float(g_rff),
                        "runtime_s": dt_rff,
                    }
                )

            # --- Baseline 3: Exact g-sim (goh2025lie) for ModelA_polyDLA (Z0) ---
            gamma_tr = gsim_initial_gamma_batch(x_tr)
            gamma_val = gsim_initial_gamma_batch(x_val)
            gamma_te = gsim_initial_gamma_batch(x_te)
            for depth in depths:
                sel_info = selected_thetas[(seed, n, "ModelA_polyDLA", "Z0", depth)]
                th_hat_a = sel_info["theta_hat"]
                th_init_a = sel_info["theta_init"]
                sv_te_preds = sel_info["te_preds"]
                sv_eval_s = float(sel_info["sv_eval_time_s"])

                t_g0 = time.perf_counter()
                gsim_te_preds = gsim_expectation_z0(gamma_te, th_hat_a, n, depth, is_gamma=True)
                gsim_eval_s = max(time.perf_counter() - t_g0, 1e-9)
                diff_g = float(np.max(np.abs(gsim_te_preds - sv_te_preds)))
                gsim_max_diff = max(gsim_max_diff, diff_g)

                # Classical exact-gradient g-sim training (12 steps & 60 steps, LR tuned on m_val)
                for n_g_steps, label_gsim in ((n_steps, f"GSim_ModelA_Z0_d{depth}_{n_steps}step"), (50, f"GSim_ModelA_Z0_d{depth}_50step")):
                    t0 = time.perf_counter()
                    best_th_g = None
                    best_vl = float("inf")
                    best_va = -1.0
                    best_lr_g = lrs[0]
                    for lr_g in lrs:
                        rng_gb = np.random.default_rng(np.random.SeedSequence([seed, 808, n, depth, n_g_steps]))
                        th_g = gsim_train_adam(gamma_tr, y_tr, n, depth, n_g_steps, lr_g, th_init_a, rng_gb)
                        vp = gsim_expectation_z0(gamma_val, th_g, n, depth, is_gamma=True)
                        va_acc_g, _, vl_g = _eval_prob_or_score_metrics(vp, y_val, is_prob=False)
                        if (vl_g < best_vl - 1e-12) or (abs(vl_g - best_vl) <= 1e-12 and va_acc_g > best_va):
                            best_vl = vl_g
                            best_va = va_acc_g
                            best_th_g = th_g
                            best_lr_g = lr_g
                    dt_g = time.perf_counter() - t0
                    assert best_th_g is not None
                    tr_p = gsim_expectation_z0(gamma_tr, best_th_g, n, depth, is_gamma=True)
                    te_p = gsim_expectation_z0(gamma_te, best_th_g, n, depth, is_gamma=True)
                    tr_acc_g, _, tr_loss_g = _eval_prob_or_score_metrics(tr_p, y_tr, is_prob=False)
                    te_acc_g, povm_acc_g, te_loss_g = _eval_prob_or_score_metrics(te_p, y_te, is_prob=False)
                    baseline_rows.append(
                        {
                            "seed": seed,
                            "n": n,
                            "baseline": label_gsim,
                            "detail": f"lr={best_lr_g},eval_speedup={sv_eval_s/gsim_eval_s:.1f}x",
                            "num_params": len(th_init_a),
                            "train_acc": tr_acc_g,
                            "val_acc": best_va,
                            "test_acc": te_acc_g,
                            "povm_acc": povm_acc_g,
                            "r_const_01": r_const,
                            "emp_risk": tr_loss_g,
                            "val_risk": best_vl,
                            "true_risk": te_loss_g,
                            "gen_gap": abs(te_loss_g - tr_loss_g),
                            "extra_metric": diff_g,
                            "runtime_s": dt_g,
                        }
                    )

            # --- Baseline 4: Weight-4 Pauli Propagation (angrisani2025classically) for ModelB_HEA ---
            for obs in observables:
                for depth in depths:
                    sel_b = selected_thetas[(seed, n, "ModelB_HEA", obs, depth)]
                    th_hat_b = sel_b["theta_hat"]
                    sv_te_preds_b = sel_b["te_preds"]
                    # Check exact untruncated (k=n) on n=4 or depth=3 small check
                    if n <= 6 and depth == 3:
                        p_exact = pauli_propagate_model_b(th_hat_b, n, depth, obs, n)
                        pp_ex_preds = eval_pauli_dict_batch(p_exact, x_te)
                        pp_exact_max_diff = max(pp_exact_max_diff, float(np.max(np.abs(pp_ex_preds - sv_te_preds_b))))

                    t0 = time.perf_counter()
                    p_k4 = pauli_propagate_model_b(th_hat_b, n, depth, obs, 4)
                    pp_preds_tr = eval_pauli_dict_batch(p_k4, x_tr)
                    pp_preds_val = eval_pauli_dict_batch(p_k4, x_val)
                    pp_preds_te = eval_pauli_dict_batch(p_k4, x_te)
                    dt_pp = time.perf_counter() - t0
                    trunc_mse = float(np.mean((pp_preds_te - sv_te_preds_b) ** 2))
                    tr_acc_p, _, tr_loss_p = _eval_prob_or_score_metrics(pp_preds_tr, y_tr, is_prob=False)
                    va_acc_p, _, va_loss_p = _eval_prob_or_score_metrics(pp_preds_val, y_val, is_prob=False)
                    te_acc_p, povm_acc_p, te_loss_p = _eval_prob_or_score_metrics(pp_preds_te, y_te, is_prob=False)
                    baseline_rows.append(
                        {
                            "seed": seed,
                            "n": n,
                            "baseline": f"PauliProp_k4_ModelB_{obs}_d{depth}",
                            "detail": f"terms={len(p_k4)},k=4",
                            "num_params": len(th_hat_b),
                            "train_acc": tr_acc_p,
                            "val_acc": va_acc_p,
                            "test_acc": te_acc_p,
                            "povm_acc": povm_acc_p,
                            "r_const_01": r_const,
                            "emp_risk": tr_loss_p,
                            "val_risk": va_loss_p,
                            "true_risk": te_loss_p,
                            "gen_gap": abs(te_loss_p - tr_loss_p),
                            "extra_metric": trunc_mse,
                            "runtime_s": dt_pp,
                        }
                    )

            # --- Baseline 5: Parameter-matched 2-layer MLPClassifier ---
            for target_p, mlp_label in ((p_a3, "MLP_Matched_pA3"), (p_b8, "MLP_Matched_pB8")):
                t0 = time.perf_counter()
                (scaler_m, clf_m), h_m, actual_p, lr_m, alpha_m = _tune_mlp_matched(
                    x_tr, y_tr, x_val, y_val, target_p, seed
                )
                dt_m = time.perf_counter() - t0
                tr_p_m = clf_m.predict_proba(scaler_m.transform(x_tr))[:, 1]
                va_p_m = clf_m.predict_proba(scaler_m.transform(x_val))[:, 1]
                te_p_m = clf_m.predict_proba(scaler_m.transform(x_te))[:, 1]
                tr_acc_m, _, tr_loss_m = _eval_prob_or_score_metrics(tr_p_m, y_tr, is_prob=True)
                va_acc_m, _, va_loss_m = _eval_prob_or_score_metrics(va_p_m, y_val, is_prob=True)
                te_acc_m, povm_acc_m, te_loss_m = _eval_prob_or_score_metrics(te_p_m, y_te, is_prob=True)
                baseline_rows.append(
                    {
                        "seed": seed,
                        "n": n,
                        "baseline": mlp_label,
                        "detail": f"h={h_m},target={target_p},lr={lr_m},alpha={alpha_m}",
                        "num_params": actual_p,
                        "train_acc": tr_acc_m,
                        "val_acc": va_acc_m,
                        "test_acc": te_acc_m,
                        "povm_acc": povm_acc_m,
                        "r_const_01": r_const,
                        "emp_risk": tr_loss_m,
                        "val_risk": va_loss_m,
                        "true_risk": te_loss_m,
                        "gen_gap": abs(te_loss_m - tr_loss_m),
                        "extra_metric": float(actual_p - target_p),
                        "runtime_s": dt_m,
                    }
                )

    # Summarize classical baselines across 10 seeds
    baseline_summary_rows: list[dict[str, Any]] = []
    b_combos = sorted({(r["n"], r["baseline"]) for r in baseline_rows})
    b_metrics = ["test_acc", "povm_acc", "train_acc", "val_acc", "true_risk", "gen_gap", "extra_metric", "runtime_s"]
    for idx_b, (n, b_name) in enumerate(b_combos):
        sub = [r for r in baseline_rows if r["n"] == n and r["baseline"] == b_name]
        s_row: dict[str, Any] = {
            "n": n,
            "baseline": b_name,
            "num_params": sub[0]["num_params"],
            "n_seeds": len(sub),
        }
        for m_i, metric in enumerate(b_metrics):
            st = bootstrap_stats([r[metric] for r in sub], n_resamples=1000, boot_seed=12000 + idx_b * 20 + m_i)
            s_row[f"{metric}_mean"] = st["mean"]
            s_row[f"{metric}_std"] = st["std"]
            s_row[f"{metric}_ci95_low"] = st["ci95_low"]
            s_row[f"{metric}_ci95_high"] = st["ci95_high"]
        baseline_summary_rows.append(s_row)

    # Summarize LR sensitivity grid
    lr_grid_summary_rows: list[dict[str, Any]] = []
    lr_combos = sorted({(r["n"], r["model"], r["observable"], r["depth"], r["lr"]) for r in lr_grid_rows})
    for idx_l, (n, model, obs, depth, lr) in enumerate(lr_combos):
        sub = [
            r
            for r in lr_grid_rows
            if r["n"] == n and r["model"] == model and r["observable"] == obs and r["depth"] == depth and r["lr"] == lr
        ]
        s_row = {
            "n": n,
            "model": model,
            "observable": obs,
            "depth": depth,
            "lr": lr,
            "n_seeds": len(sub),
        }
        for m_i, metric in enumerate(["val_risk", "val_det_acc", "det_threshold_acc", "povm_acc", "gen_gap"]):
            st = bootstrap_stats([r[metric] for r in sub], n_resamples=1000, boot_seed=15000 + idx_l * 20 + m_i)
            s_row[f"{metric}_mean"] = st["mean"]
            s_row[f"{metric}_ci95_low"] = st["ci95_low"]
            s_row[f"{metric}_ci95_high"] = st["ci95_high"]
        lr_grid_summary_rows.append(s_row)

    exact_checks = {
        "gsim_max_abs_diff": gsim_max_diff,
        "pauli_prop_exact_max_abs_diff": pp_exact_max_diff,
    }
    return (
        lr_grid_rows,
        lr_grid_summary_rows,
        trained_selected_rows,
        trained_summary_rows,
        baseline_rows,
        baseline_summary_rows,
        sweep2_eval_records,
        exact_checks,
    )


# ---------------------------------------------------------------------------
# Plotting (lazy matplotlib with Agg backend)
# ---------------------------------------------------------------------------
def generate_deconfounded_figure(
    out_path: Path,
    sweep1_summary: list[dict[str, Any]],
    sweep2_summary: list[dict[str, Any]],
    trained_summary: list[dict[str, Any]],
    baseline_summary: list[dict[str, Any]],
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(f"Warning: matplotlib unavailable ({exc}); skipping figure generation.", file=sys.stderr)
        return False

    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "legend.fontsize": 7.0, "figure.dpi": 150})
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8))

    # Panel (a): Untrained gradient variance vs n (2x2x2)
    ax = axes[0, 0]
    styles = [
        ("ModelA_polyDLA", "Z0", 3, "o-", "Model A ($Z_0, L=3$)"),
        ("ModelA_polyDLA", "Z0", 8, "o--", "Model A ($Z_0, L=8$)"),
        ("ModelB_HEA", "Z0", 3, "s-", "Model B ($Z_0, L=3$)"),
        ("ModelB_HEA", "Z0", 8, "s--", "Model B ($Z_0, L=8$)"),
        ("ModelB_HEA", "Zall", 3, "^-", "Model B ($Z^{\\otimes n}, L=3$)"),
        ("ModelB_HEA", "Zall", 8, "^--", "Model B ($Z^{\\otimes n}, L=8$)"),
    ]
    for model, obs, depth, fmt, label in styles:
        sub = sorted([r for r in sweep1_summary if r["model"] == model and r["observable"] == obs and r["depth"] == depth], key=lambda x: x["n"])
        if sub:
            ns_p = [r["n"] for r in sub]
            ys_p = [max(r["var_grad_mid_mean"], 1e-12) for r in sub]
            yerr_lo = [max(y - max(r["var_grad_mid_ci95_low"], 1e-12), 0.0) for y, r in zip(ys_p, sub)]
            yerr_hi = [max(r["var_grad_mid_ci95_high"] - y, 0.0) for y, r in zip(ys_p, sub)]
            ax.errorbar(ns_p, ys_p, yerr=[yerr_lo, yerr_hi], fmt=fmt, capsize=2.5, label=label)
    ax.set_yscale("log")
    ax.set_title("(a) Untrained Middle-Layer Gradient Variance (10-seed 95% CI)")
    ax.set_xlabel("Qubits $n$")
    ax.set_ylabel(r"$\mathrm{Var}_{\theta}[\partial_{\theta_{\mathrm{mid}}} f]$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left", ncol=2)

    # Panel (b): Multi-shot majority-vote tightness at max n in sweep 2
    ax = axes[0, 1]
    n_s2 = max(r["n"] for r in sweep2_summary) if sweep2_summary else 8
    for model, obs, depth, fmt, label in [
        ("ModelA_polyDLA", "Z0", 3, "o-", "Model A ($Z_0, L=3$) $\\Delta_{\\mathrm{acc}}$"),
        ("ModelA_polyDLA", "Z0", 8, "o--", "Model A ($Z_0, L=8$) $\\Delta_{\\mathrm{acc}}$"),
        ("ModelB_HEA", "Z0", 3, "s-", "Model B ($Z_0, L=3$) $\\Delta_{\\mathrm{acc}}$"),
        ("ModelB_HEA", "Zall", 8, "^--", "Model B ($Z^{\\otimes n}, L=8$) $\\Delta_{\\mathrm{acc}}$"),
    ]:
        sub = sorted(
            [
                r
                for r in sweep2_summary
                if r["regime"] == "trained" and r["n"] == n_s2 and r["model"] == model and r["observable"] == obs and r["depth"] == depth
            ],
            key=lambda x: x["m_shots"],
        )
        if sub:
            ms = [r["m_shots"] for r in sub]
            ax.semilogx(ms, [r["delta_util_mv_mean"] for r in sub], fmt, label=label)
            ax.semilogx(ms, [r["pinsker_xk_bound_mean"] for r in sub], fmt[0] + ":", alpha=0.55)
    ax.set_title(f"(b) Majority-Vote $\\Delta_{{\\mathrm{{acc}}}}$ vs. $\\sqrt{{I(X:K)/2}}$ ($n={n_s2}$, Trained)")
    ax.set_xlabel("Shots $M_{\\mathrm{shots}}$")
    ax.set_ylabel("Accuracy Gain / Pinsker Bound")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    # Panel (c): Deconfounded 2x2x2 trained deterministic test accuracy vs n
    ax = axes[1, 0]
    for model, obs, depth, fmt, label in [
        ("ModelA_polyDLA", "Z0", 3, "o-", "Model A ($Z_0, L=3$)"),
        ("ModelA_polyDLA", "Z0", 8, "o--", "Model A ($Z_0, L=8$)"),
        ("ModelB_HEA", "Z0", 3, "s-", "Model B ($Z_0, L=3$)"),
        ("ModelB_HEA", "Z0", 8, "s--", "Model B ($Z_0, L=8$)"),
        ("ModelB_HEA", "Zall", 3, "^-", "Model B ($Z^{\\otimes n}, L=3$)"),
        ("ModelB_HEA", "Zall", 8, "^--", "Model B ($Z^{\\otimes n}, L=8$)"),
    ]:
        sub = sorted([r for r in trained_summary if r["model"] == model and r["observable"] == obs and r["depth"] == depth], key=lambda x: x["n"])
        if sub:
            ns_p = [r["n"] for r in sub]
            ys_p = [r["det_threshold_acc_mean"] for r in sub]
            yerr_lo = [max(y - r["det_threshold_acc_ci95_low"], 0.0) for y, r in zip(ys_p, sub)]
            yerr_hi = [max(r["det_threshold_acc_ci95_high"] - y, 0.0) for y, r in zip(ys_p, sub)]
            ax.errorbar(ns_p, ys_p, yerr=[yerr_lo, yerr_hi], fmt=fmt, capsize=2.5, label=label)
    ax.axhline(0.5, color="k", linestyle=":", alpha=0.6)
    ax.set_title("(c) Deconfounded Trained Threshold Test Accuracy (m_val LR)")
    ax.set_xlabel("Qubits $n$")
    ax.set_ylabel("Deterministic Test Accuracy")
    ax.set_ylim(0.45, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", ncol=2)

    # Panel (d): Quantum vs Classical Baselines at max n
    ax = axes[1, 1]
    n_b = max(r["n"] for r in baseline_summary) if baseline_summary else 8
    entries = []
    for model, obs, depth, label in [
        ("ModelA_polyDLA", "Z0", 3, "QNN-A (Z0,L=3)"),
        ("ModelB_HEA", "Z0", 3, "QNN-B (Z0,L=3)"),
        ("ModelB_HEA", "Zall", 8, "QNN-B (Zall,L=8)"),
    ]:
        hit = [r for r in trained_summary if r["n"] == n_b and r["model"] == model and r["observable"] == obs and r["depth"] == depth]
        if hit:
            entries.append((label, hit[0]["det_threshold_acc_mean"], hit[0]["det_threshold_acc_ci95_low"], hit[0]["det_threshold_acc_ci95_high"]))
    for b_key, label in [
        ("LogReg_TrigDeg2_BudgetMatched_pB8", "LogReg Trig2 (<=pB)"),
        ("RFF_LogReg_pB8", "RFF (D=pB)"),
        ("GSim_ModelA_Z0_d3_50step", "g-sim (A,L=3,50s)"),
        ("PauliProp_k4_ModelB_Z0_d3", "PauliProp k=4 (B,Z0)"),
        ("MLP_Matched_pB8", "MLP (matched pB)"),
    ]:
        hit = [r for r in baseline_summary if r["n"] == n_b and r["baseline"] == b_key]
        if hit:
            entries.append((label, hit[0]["test_acc_mean"], hit[0]["test_acc_ci95_low"], hit[0]["test_acc_ci95_high"]))
    if entries:
        x_pos = np.arange(len(entries))
        means = [e[1] for e in entries]
        lo_err = [max(e[1] - e[2], 0.0) for e in entries]
        hi_err = [max(e[3] - e[1], 0.0) for e in entries]
        ax.bar(x_pos, means, yerr=[lo_err, hi_err], capsize=3, alpha=0.82)
        ax.axhline(0.5, color="k", linestyle=":", alpha=0.6)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([e[0] for e in entries], rotation=30, ha="right", fontsize=7.0)
        ax.set_ylim(0.4, 1.02)
    ax.set_title(f"(d) Quantum Models vs. Classical Surrogates ($n={n_b}$)")
    ax.set_ylabel("Test Accuracy")
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run_all_deconfounded(
    seeds: list[int] | None = None,
    output_dir: Path | None = None,
    no_plot: bool = False,
    quick: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if seeds is None:
        seeds = [42, 43] if quick else list(range(42, 52))
    if output_dir is None:
        output_dir = SIM_DIR / "results" / "deconfounded"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sweep 1
    t_s1 = time.perf_counter()
    sweep1_summary, sweep1_seeds = run_sweep1_untrained(seeds, quick=quick)
    dt_s1 = time.perf_counter() - t_s1

    # 2. Sweep 3 & 5 Classical Baselines
    t_s3 = time.perf_counter()
    (
        lr_grid_rows,
        lr_grid_summary,
        trained_rows,
        trained_summary,
        baseline_rows,
        baseline_summary,
        sweep2_eval_records,
        exact_checks,
    ) = run_sweep3_and_baselines(seeds, quick=quick)
    dt_s3 = time.perf_counter() - t_s3

    # 3. Sweep 2
    t_s2 = time.perf_counter()
    sweep2_rows, sweep2_summary, sweep2_violations = run_sweep2_multishot(sweep2_eval_records, quick=quick)
    dt_s2 = time.perf_counter() - t_s2

    # Persist CSVs
    base_sim.write_csv(output_dir / "untrained_factorial.csv", sweep1_summary)
    base_sim.write_csv(output_dir / "untrained_factorial_seeds.csv", sweep1_seeds)
    base_sim.write_csv(output_dir / "multishot_majority_vote.csv", sweep2_rows)
    base_sim.write_csv(output_dir / "multishot_majority_vote_summary.csv", sweep2_summary)
    base_sim.write_csv(output_dir / "trained_lr_grid.csv", lr_grid_rows)
    base_sim.write_csv(output_dir / "trained_lr_grid_summary.csv", lr_grid_summary)
    base_sim.write_csv(output_dir / "trained_deconfounded.csv", trained_rows)
    base_sim.write_csv(output_dir / "trained_deconfounded_summary.csv", trained_summary)
    base_sim.write_csv(output_dir / "classical_baselines.csv", baseline_rows)
    base_sim.write_csv(output_dir / "classical_baselines_summary.csv", baseline_summary)

    plot_ok = False
    if not no_plot:
        plot_ok = generate_deconfounded_figure(
            output_dir / "deconfounded_summary.png",
            sweep1_summary,
            sweep2_summary,
            trained_summary,
            baseline_summary,
        )

    elapsed = time.perf_counter() - t0
    summary = {
        "seeds": seeds,
        "quick": quick,
        "units": "nats (ln)",
        "elapsed_seconds": round(elapsed, 3),
        "stage_seconds": {
            "sweep1_untrained": round(dt_s1, 3),
            "sweep3_and_baselines": round(dt_s3, 3),
            "sweep2_multishot": round(dt_s2, 3),
        },
        "counts": {
            "untrained_factorial_rows": len(sweep1_summary),
            "untrained_factorial_seed_rows": len(sweep1_seeds),
            "multishot_majority_vote_rows": len(sweep2_rows),
            "trained_lr_grid_rows": len(lr_grid_rows),
            "trained_deconfounded_rows": len(trained_rows),
            "trained_deconfounded_summary_rows": len(trained_summary),
            "classical_baselines_rows": len(baseline_rows),
            "classical_baselines_summary_rows": len(baseline_summary),
        },
        "exact_checks": {
            **exact_checks,
            "sweep2_bound_violations": sweep2_violations,
        },
        "plot_generated": plot_ok,
        "untrained_factorial_summary": sweep1_summary,
        "multishot_majority_vote_summary": sweep2_summary,
        "trained_deconfounded_summary": trained_summary,
        "classical_baselines_summary": baseline_summary,
    }
    (output_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Deconfounded 2x2x2 ablation, multi-shot tightness & classical baselines")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Explicit seed list (default 42..51)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    summary = run_all_deconfounded(
        seeds=args.seeds,
        output_dir=args.output_dir,
        no_plot=args.no_plot,
        quick=args.quick,
    )
    print(
        f"Completed deconfounded run in {summary['elapsed_seconds']:.2f}s "
        f"(seeds={summary['seeds']}, quick={summary['quick']}, "
        f"gsim_diff={summary['exact_checks']['gsim_max_abs_diff']:.2e}, "
        f"pp_diff={summary['exact_checks']['pauli_prop_exact_max_abs_diff']:.2e}, "
        f"sweep2_violations={summary['exact_checks']['sweep2_bound_violations']})."
    )


if __name__ == "__main__":
    main()
