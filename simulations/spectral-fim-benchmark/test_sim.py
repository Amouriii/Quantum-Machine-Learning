"""Analytical, cross-verification, and CLI tests for the Spectral FIM Benchmark."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SIM_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sim_spectral_fim_run", SIM_DIR / "run.py")
assert spec is not None and spec.loader is not None
sim = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sim
spec.loader.exec_module(sim)


def test_one_qubit_analytical_qfim() -> None:
    """1-qubit circuit R_Z(phi) R_Y(theta)|0> has exact analytical QFIM diag(1.0, sin^2(theta))."""
    rng = np.random.default_rng(7)
    x = np.array([[0.0]], dtype=np.float64)
    for _ in range(8):
        theta = rng.uniform(-math.pi, math.pi, size=2)
        psi, dpsi = sim.exact_state_and_derivs("ModelB_HEA", x, theta, depth=1)
        ov = np.einsum("md,pmd->mp", psi.conj(), dpsi)
        gram_d = np.einsum("amd,bmd->ab", dpsi.conj(), dpsi)
        proj_d = ov.conj().T @ ov
        qfim = 4.0 * np.real(gram_d - proj_d)
        assert qfim[0, 0] == pytest.approx(1.0, abs=1e-12)
        assert qfim[1, 1] == pytest.approx(math.sin(float(theta[0])) ** 2, abs=1e-12)
        assert qfim[0, 1] == pytest.approx(0.0, abs=1e-12)


def test_prefix_suffix_derivatives_match_finite_diff() -> None:
    """Exact prefix/suffix ket derivatives match central finite differences to <= 1e-7
    across all 3 models (both n=4 bitwise path and n=8 BLAS matmul path).
    """
    rng = np.random.default_rng(101)
    eps = 1e-6
    for n, m in ((4, 5), (8, 4)):
        xs = rng.uniform(-math.pi, math.pi, size=(m, n))
        for model_name in ("ModelA_polyDLA", "ModelB_HEA", "DataReuploading_3L"):
            depth = sim.model_depth(model_name)
            p = sim.num_params(model_name, n, depth)
            theta = rng.uniform(-math.pi, math.pi, size=p)
            psi, dpsi = sim.exact_state_and_derivs(model_name, xs, theta, depth)
            psi_ref = sim.run_circuit_sv_batch(model_name, xs, theta, depth)
            assert np.max(np.abs(psi - psi_ref)) < 1e-12

            # Check interior, boundary, and middle parameters
            for k in (0, 1, p // 3, p // 2, p - 2, p - 1):
                tp = theta.copy()
                tp[k] += eps
                tm = theta.copy()
                tm[k] -= eps
                fd = (
                    sim.run_circuit_sv_batch(model_name, xs, tp, depth)
                    - sim.run_circuit_sv_batch(model_name, xs, tm, depth)
                ) / (2.0 * eps)
                max_err = float(np.max(np.abs(dpsi[k] - fd)))
                assert max_err <= 1e-7, f"{model_name} n={n} k={k} err={max_err}"


def test_qfim_cfim_loewner_and_rank_ceiling() -> None:
    """Verify Proposition 1: 0 <= I_1 <= I_Q (lambda_min(I_Q - I_1) >= -1e-10),
    rank(I_1) <= min(p, m) when m < p, r_eff <= min(p, m)/p, and 0 <= eta_F <= 1.
    """
    rng = np.random.default_rng(55)
    for n, m in ((4, 8), (6, 12), (4, 40)):
        xs = rng.uniform(-math.pi, math.pi, size=(m, n))
        for model_name, obs in sim.CIRCUIT_SPECS:
            depth = sim.model_depth(model_name)
            p = sim.num_params(model_name, n, depth)
            theta = rng.uniform(-math.pi, math.pi, size=p)
            diag = sim.compute_fim_diagnostics(model_name, obs, xs, theta, depth)
            assert diag["loewner_min_eig_qfi_minus_cfi"] >= -1e-10
            assert diag["cfi_rank_num"] <= min(p, m)
            if m < p:
                assert diag["cfi_rank_num"] < p
            assert 0.0 <= diag["cfi_eff_rank_norm"] <= (min(p, m) / float(p)) + 1e-12
            assert 0.0 <= diag["fisher_extraction_ratio"] <= 1.0 + 1e-12


def test_reverse_cfim_matches_full_fim() -> None:
    """Reverse-mode CFIM-only engine (used for n=10 spot check) matches exact forward CFIM."""
    rng = np.random.default_rng(77)
    n, m = 6, 16
    xs = rng.uniform(-math.pi, math.pi, size=(m, n))
    for model_name, obs in sim.CIRCUIT_SPECS:
        depth = sim.model_depth(model_name)
        theta = rng.uniform(-math.pi, math.pi, size=sim.num_params(model_name, n, depth))
        full = sim.compute_fim_diagnostics(model_name, obs, xs, theta, depth)
        rev = sim.compute_cfim_only_reverse(model_name, obs, xs, theta, depth)
        assert rev["cfi_trace"] == pytest.approx(full["cfi_trace"], abs=1e-12)
        assert rev["cfi_lambda1"] == pytest.approx(full["cfi_lambda1"], abs=1e-12)
        assert rev["cfi_eff_rank_norm"] == pytest.approx(full["cfi_eff_rank_norm"], abs=1e-12)
        assert rev["cfi_rank_num"] == full["cfi_rank_num"]


def test_param_shift_expectations_identity() -> None:
    """Algebraic identity for f(theta +- pi/2 e_a) matches explicit shifted circuits to <= 1e-12."""
    rng = np.random.default_rng(19)
    n, m = 4, 6
    xs = rng.uniform(-math.pi, math.pi, size=(m, n))
    for model_name, obs in sim.CIRCUIT_SPECS:
        depth = sim.model_depth(model_name)
        p = sim.num_params(model_name, n, depth)
        theta = rng.uniform(-math.pi, math.pi, size=p)
        f0, fp, fm = sim.exact_param_shift_expectations(model_name, obs, xs, theta, depth)
        for k in (0, p // 2, p - 1):
            tp = theta.copy()
            tp[k] += 0.5 * math.pi
            tm = theta.copy()
            tm[k] -= 0.5 * math.pi
            fp_ref = sim.expectation_from_sv(sim.run_circuit_sv_batch(model_name, xs, tp, depth), obs, n)
            fm_ref = sim.expectation_from_sv(sim.run_circuit_sv_batch(model_name, xs, tm, depth), obs, n)
            assert np.max(np.abs(fp[k] - fp_ref)) <= 1e-12
            assert np.max(np.abs(fm[k] - fm_ref)) <= 1e-12


def test_untruncated_pauli_propagation_exact() -> None:
    """Untruncated Pauli propagation (k=n) matches exact circuit expectations to <= 1e-12,
    including multi-layer DataReuploading_3L.
    """
    rng = np.random.default_rng(31)
    for n in (4, 6):
        xs = rng.uniform(-math.pi, math.pi, size=(24, n))
        for model_name, obs in (("ModelB_HEA", "Z0"), ("ModelB_HEA", "Zall"), ("DataReuploading_3L", "Z0")):
            depth = sim.model_depth(model_name)
            theta = rng.uniform(-math.pi, math.pi, size=sim.num_params(model_name, n, depth))
            exact = sim.expectation_from_sv(sim.run_circuit_sv_batch(model_name, xs, theta, depth), obs, n)
            pp_pred, disc_norm, _ = sim.pauli_propagate_predict(model_name, xs, theta, obs, k_trunc=n, depth=depth)
            assert np.max(np.abs(pp_pred - exact)) <= 1e-12
            assert disc_norm <= 1e-7


def test_gsim_matches_model_a_exact() -> None:
    """Exact Majorana g-sim matches ModelA_polyDLA statevector expectations and gradients to <= 1e-12."""
    rng = np.random.default_rng(123)
    n, m = 6, 16
    xs = rng.uniform(-math.pi, math.pi, size=(m, n))
    ys = rng.choice([-1.0, 1.0], size=m)
    theta = rng.uniform(-math.pi, math.pi, size=sim.num_params("ModelA_polyDLA", n, 4))

    exact = sim.expectation_from_sv(sim.run_circuit_sv_batch("ModelA_polyDLA", xs, theta, 4), "Z0", n)
    gs_pred = sim.gsim_predict_model_a(xs, theta, depth=4)
    assert np.max(np.abs(gs_pred - exact)) <= 1e-12

    e_init = sim._gsim_initial_cov(xs)
    _, gs_p2, gs_grad = sim.gsim_eval_and_grad(e_init, ys, theta, depth=4, temp=5.5)
    assert np.max(np.abs(gs_p2 - exact)) <= 1e-12

    cx, sx = np.cos(0.5 * xs[None, :, :]), np.sin(0.5 * xs[None, :, :])
    psi_enc = sim.encode_statevector_batch(xs)[None, :, :]
    _, _, _, sv_grad = sim._adjoint_sb_step(
        "ModelA_polyDLA", cx, sx, ys[None, :], theta[None, :], 4, "Z0", 5.5, psi_enc, compute_grad=True
    )
    assert sv_grad is not None
    assert np.max(np.abs(gs_grad - sv_grad[0])) <= 1e-12


def test_quick_cli_end_to_end_and_deterministic(tmp_path: Path) -> None:
    """--quick CLI run succeeds cleanly, writes all artifacts, and is deterministic for --seed 42."""
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
    has_mpl = importlib.util.find_spec("matplotlib") is not None

    out1 = tmp_path / "run1"
    proc = subprocess.run(
        [sys.executable, str(SIM_DIR / "run.py"), "--seed", "42", "--quick", "--output-dir", str(out1)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"

    expected_files = (
        "fim_trajectory_checkpoints.csv",
        "n10_cfim_spot_check.csv",
        "finite_shot_comparison.csv",
        "pauli_prop_trajectory.csv",
        "classical_baselines.csv",
        "roc_auc_summary.csv",
        "summary_metrics.json",
    )
    for fname in expected_files:
        fpath = out1 / fname
        assert fpath.exists(), f"Missing {fname}"
        assert fpath.stat().st_size > 0

    summary1 = json.loads((out1 / "summary_metrics.json").read_text(encoding="utf-8"))
    assert summary1["proposition1_invariants"]["all_loewner_psd"] is True
    assert summary1["proposition1_invariants"]["all_rank_le_min_p_m"] is True

    if has_mpl:
        assert (out1 / "spectral_fim_benchmark.png").exists()

    out2 = tmp_path / "run2"
    s2 = sim.run_all(seed=42, output_dir=out2, no_plot=True, quick=True)
    assert summary1["row_counts"] == s2["row_counts"]
    assert summary1["oq004_falsification"] == s2["oq004_falsification"]


def test_qiskit_openqasm3_cross_verification(tmp_path: Path) -> None:
    """Cross-verify all 3 models (including DataReuploading_3L) against Qiskit Statevector & OpenQASM 3.0."""
    repo_root = SIM_DIR.parent.parent
    candidates = [sys.executable, str(repo_root / ".venv" / "bin" / "python")]
    qiskit_py = None
    for cand in candidates:
        if Path(cand).exists():
            probe = subprocess.run(
                [cand, "-c", "import qiskit, openqasm3, qiskit_qasm3_import"],
                capture_output=True,
                text=True,
                check=False,
            )
            if probe.returncode == 0:
                qiskit_py = cand
                break
    assert qiskit_py is not None, "Qiskit/OpenQASM3 interpreter not found."

    qout = tmp_path / "qk"
    proc = subprocess.run(
        [
            qiskit_py,
            str(SIM_DIR / "run.py"),
            "--verify-qiskit",
            "--export-qasm3",
            "--qiskit-only",
            "--seed",
            "42",
            "--output-dir",
            str(qout),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    rep = json.loads((qout / "qiskit_verification.json").read_text(encoding="utf-8"))
    assert rep["passed"] is True
    for mname in ("ModelA_polyDLA", "ModelB_HEA", "DataReuploading_3L"):
        assert rep["models"][mname]["statevector_max_abs_diff"] < 1e-12
        assert rep["models"][mname]["openqasm3_roundtrip_max_abs_diff"] < 1e-12
        for diff in rep["models"][mname]["observable_abs_diffs"].values():
            assert diff < 1e-12
