"""Analytical and numerical verification tests for the M4 PoC simulation."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SIM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM_DIR))

import run as sim  # noqa: E402


def test_haar_2design_variance() -> None:
    """Deep Model B HEA (n=4, L_depth=16) matches exact Haar 2-design variance."""
    rng = np.random.default_rng(123)
    n = 4
    depth = 16
    x = rng.uniform(-math.pi, math.pi, size=n)
    n_draws = 160
    p = sim.num_params_model_b(n, depth)

    for obs in ("Z0", "Pi0"):
        vals = np.array(
            [sim.expectation_sv(sim.run_model_b_sv(x, rng.uniform(-math.pi, math.pi, size=p), depth), obs, n) for _ in range(n_draws)]
        )
        emp_var = float(np.var(vals))
        theory_var = sim.haar_2design_variance(obs, n)
        # Standard error of sample variance for ~Gaussian/bounded variable is O(theory_var / sqrt(n_draws))
        assert emp_var == pytest.approx(theory_var, rel=0.35, abs=1e-3)


def test_depolarizing_contraction_exact() -> None:
    """Single-qubit depolarizing channel contracts weight-w Pauli expectations by (1 - p_dep)^(w * L)."""
    rng = np.random.default_rng(7)
    n = 4
    p_dep = 0.2
    x = rng.uniform(-math.pi, math.pi, size=n)
    psi0 = sim.encode_statevector(x)
    rho0 = np.outer(psi0, psi0.conj())

    exp_z0_0 = sim.expectation_dm(rho0, "Z0", n)
    exp_zall_0 = sim.expectation_dm(rho0, "Zall", n)

    # Check equivalence of trace-formula and Kraus-sum implementation, and exact (1 - p_dep)^w contraction
    rho1_fast = rho0.copy()
    rho1_kraus = rho0.copy()
    for q in range(n):
        rho1_fast = sim.apply_depol_1q_dm(rho1_fast, p_dep, q, n)
        rho1_kraus = sim.apply_depol_1q_kraus_dm(rho1_kraus, p_dep, q, n)

    assert np.linalg.norm(rho1_fast - rho1_kraus) < 1e-12
    assert sim.expectation_dm(rho1_fast, "Z0", n) == pytest.approx((1.0 - p_dep) * exp_z0_0, abs=1e-12)
    assert sim.expectation_dm(rho1_fast, "Zall", n) == pytest.approx(((1.0 - p_dep) ** n) * exp_zall_0, abs=1e-12)

    # Apply 3 layers of depolarizing noise
    rho3 = rho0.copy()
    for _ in range(3):
        for q in range(n):
            rho3 = sim.apply_depol_1q_dm(rho3, p_dep, q, n)
    assert sim.expectation_dm(rho3, "Z0", n) == pytest.approx(((1.0 - p_dep) ** 3) * exp_z0_0, abs=1e-12)
    assert sim.expectation_dm(rho3, "Zall", n) == pytest.approx(((1.0 - p_dep) ** (3 * n)) * exp_zall_0, abs=1e-12)


def test_density_matrix_trace_and_psd() -> None:
    """Density matrices remain Hermitian, unit-trace, and PSD across circuits and noise rates."""
    rng = np.random.default_rng(19)
    n = 4
    depth = 4
    x = rng.uniform(-math.pi, math.pi, size=n)
    th_a = rng.uniform(-math.pi, math.pi, size=sim.num_params_model_a(n, depth))
    th_b = rng.uniform(-math.pi, math.pi, size=sim.num_params_model_b(n, depth))

    for p_dep in (0.0, 0.25, 1.0):
        for rho in (
            sim.run_model_a_dm(x, th_a, depth, p_dep=p_dep),
            sim.run_model_b_dm(x, th_b, depth, p_dep=p_dep),
        ):
            assert abs(np.trace(rho) - 1.0) < 1e-12
            assert np.linalg.norm(rho - rho.conj().T) < 1e-12
            eigs = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
            assert float(np.min(eigs)) >= -1e-12


def test_unitary_invariance_pre_vs_post_i2() -> None:
    """Noiseless U_A, U_B preserve pre-measurement I_2(X:Q) identically; noise contracts I_2(X:Q);
    deep U_B collapses post-measurement I(X; Y_hat) <= I_2^chi2(X; Y_hat).
    """
    rng = np.random.default_rng(99)
    n = 4
    depth = 10
    k_inputs = 20
    xs = rng.uniform(-math.pi, math.pi, size=(k_inputs, n))
    th_a = rng.uniform(-math.pi, math.pi, size=sim.num_params_model_a(n, depth))
    th_b = rng.uniform(-math.pi, math.pi, size=sim.num_params_model_b(n, depth))

    enc = [np.outer(p, p.conj()) for p in (sim.encode_statevector(x) for x in xs)]
    ua_states = [sim.run_model_a_dm(x, th_a, depth, p_dep=0.0) for x in xs]
    ub_states = [sim.run_model_b_dm(x, th_b, depth, p_dep=0.0) for x in xs]
    noisy_b = [sim.run_model_b_dm(x, th_b, depth, p_dep=0.25) for x in xs]

    i2_enc = sim.quantum_i2_collision_nats(enc)["i2_coll_nats"]
    i2_ua = sim.quantum_i2_collision_nats(ua_states)["i2_coll_nats"]
    i2_ub = sim.quantum_i2_collision_nats(ub_states)["i2_coll_nats"]
    i2_noisy = sim.quantum_i2_collision_nats(noisy_b)["i2_coll_nats"]

    assert i2_ua == pytest.approx(i2_enc, abs=1e-11)
    assert i2_ub == pytest.approx(i2_enc, abs=1e-11)
    assert i2_noisy < 0.2 * i2_enc

    exps_b = np.array([sim.expectation_dm(s, "Zall", n) for s in ub_states])
    cmi_b = sim.classical_post_mi_nats(exps_b, "Zall")
    assert cmi_b["i_shannon_post_nats"] <= cmi_b["i2_chi2_post_nats"] + 1e-12
    assert cmi_b["i_shannon_post_nats"] < 0.2 * i2_enc


def test_qfi_bounds_cfi_and_povm_unbiased() -> None:
    """Classical binary-POVM FIM <= exact QFIM, and binomial POVM estimator is unbiased."""
    rng = np.random.default_rng(55)
    n = 4
    depth = 4
    x = rng.uniform(-math.pi, math.pi, size=n)
    th = rng.uniform(-math.pi, math.pi, size=sim.num_params_model_a(n, depth))

    psi = sim.run_model_a_sv(x, th, depth)
    th_pi = th.copy()
    th_pi[0] += math.pi
    psi_pi = sim.run_model_a_sv(x, th_pi, depth)
    qfi_00 = 1.0 - abs(np.vdot(psi, psi_pi)) ** 2

    f_val = sim.expectation_sv(psi, "Z0", n)
    g_0 = sim.parameter_shift_grad_component(sim.run_model_a_sv, x, th, depth, "Z0", 0)
    cfi_00 = (g_0 * g_0) / max(1.0 - f_val * f_val, 1e-12)
    assert cfi_00 <= qfi_00 + 1e-12

    m_shots = 20000
    est = sim.sample_povm_expectation(f_val, "Z0", m_shots, rng)
    se = math.sqrt((1.0 - f_val * f_val) / m_shots)
    assert abs(est - f_val) < 4.5 * se


def test_prefix_cached_param_shift_exact() -> None:
    """Layer-prefix-cached parameter-shift expectations match full-circuit evaluations to machine precision."""
    rng = np.random.default_rng(101)
    n, depth, bs = 4, 4, 3
    xb = rng.uniform(-math.pi, math.pi, size=(bs, n))
    for model_name, obs, batch_fn, n_param_fn in (
        ("ModelA_polyDLA", "Z0", sim.run_model_a_sv_batch, sim.num_params_model_a),
        ("ModelB_HEA", "Zall", sim.run_model_b_sv_batch, sim.num_params_model_b),
    ):
        p = n_param_fn(n, depth)
        th = rng.uniform(-math.pi, math.pi, size=p)
        f0, fp, fm = sim._prefix_cached_param_shift(model_name, xb, th, depth, obs)
        eye = np.eye(p, dtype=np.float64) * (0.5 * math.pi)
        all_th = np.vstack([th[None, :], th[None, :] + eye, th[None, :] - eye])
        xs_big = np.tile(xb, (len(all_th), 1))
        th_big = np.repeat(all_th, bs, axis=0)
        ref = sim.expectation_sv_batch(batch_fn(xs_big, th_big, depth), obs, n).reshape(len(all_th), bs)
        assert np.max(np.abs(f0 - ref[0])) < 1e-12
        assert np.max(np.abs(fp - ref[1 : 1 + p])) < 1e-12
        assert np.max(np.abs(fm - ref[1 + p :])) < 1e-12


def test_exp4_povm_pinsker_bound() -> None:
    """Single-shot randomized binary-POVM utility advantage obeys Theorem 3(2)'s Pinsker bound
    Delta_util(Y_hat_theta) <= sqrt(0.5 * I(X; Y_hat_theta)) on every Exp 4 row,
    distinct from infinite-shot deterministic thresholding (det_threshold_acc / util_adv_det).
    """
    rows = sim.run_exp4(np.random.default_rng(42), quick=True)
    assert len(rows) > 0
    for row in rows:
        assert 0.0 <= row["povm_risk_01"] <= 1.0
        assert row["povm_acc"] == pytest.approx(1.0 - row["povm_risk_01"], abs=1e-12)
        assert row["delta_util_povm"] == pytest.approx(
            max(0.0, row["r_const_01"] - row["povm_risk_01"]), abs=1e-12
        )
        expected_pinsker = math.sqrt(0.5 * row["i_shannon_post_nats"])
        assert row["pinsker_mi_bound"] == pytest.approx(expected_pinsker, abs=1e-12)
        assert row["delta_util_povm"] <= expected_pinsker + 1e-12
        assert row["util_adv_det"] == pytest.approx(
            max(0.0, row["det_threshold_acc"] - (1.0 - row["r_const_01"])), abs=1e-12
        )


def test_deterministic_seeding(tmp_path: Path) -> None:
    """Repeated calls with --seed 42 produce bit-identical metrics."""
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    s1 = sim.run_all(seed=42, output_dir=out1, no_plot=True, quick=True)
    s2 = sim.run_all(seed=42, output_dir=out2, no_plot=True, quick=True)

    assert s1["exp1_max_depth"] == s2["exp1_max_depth"]
    assert s1["exp4_summary"] == s2["exp4_summary"]


def test_cli_end_to_end(tmp_path: Path) -> None:
    """CLI execution exits 0 and writes all expected CSV, JSON, and PNG artifacts."""
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(tmp_path / "mpl_cache"))
    proc = subprocess.run(
        [sys.executable, str(SIM_DIR / "run.py"), "--seed", "42", "--quick", "--output-dir", str(tmp_path / "res")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    res_dir = tmp_path / "res"
    for fname in (
        "summary_metrics.json",
        "concentration_vs_depth_n.csv",
        "mutual_info_and_noise.csv",
        "fisher_and_shot_snr.csv",
        "generalization_tradeoff.csv",
        "concentration_generalization_tradeoff.png",
    ):
        fpath = res_dir / fname
        assert fpath.exists(), f"Missing {fname}"
        assert fpath.stat().st_size > 0
