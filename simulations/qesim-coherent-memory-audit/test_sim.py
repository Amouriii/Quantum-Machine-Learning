"""Analytical, cross-verification, and CLI tests for OQ-008 & OQ-010 simulation."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SIM_DIR = Path(__file__).resolve().parent

def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SIM_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sim = _load_module("sim_qesim_run", "run.py")
hw = _load_module("sim_qesim_hw", "run_hardware.py")


def test_state_oracle_budget_conservation() -> None:
    """StateOracle enforces strict copy-budget conservation and raises RuntimeError on overrun."""
    rho = np.eye(4, dtype=np.complex128) / 4.0
    oracle = sim.StateOracle(rho, budget=10)
    assert oracle.budget == 10
    assert oracle.used_copies == 0
    assert oracle.remaining == 10

    with pytest.raises(ValueError):
        oracle.consume(0)
    with pytest.raises(ValueError):
        oracle.consume(-2)

    rng = np.random.default_rng(7)
    oracle.sample_bell_pairs(3, rng)  # consumes 6 copies
    assert oracle.used_copies == 6
    assert oracle.remaining == 4

    oracle.sample_local_pauli_shadows(4, rng)  # consumes 4 copies -> exact budget exhausted
    assert oracle.used_copies == 10
    assert oracle.remaining == 0

    with pytest.raises(RuntimeError, match="budget exceeded"):
        oracle.consume(1)
    with pytest.raises(RuntimeError, match="budget exceeded"):
        oracle.sample_bell_pairs(1, rng)
    with pytest.raises(RuntimeError, match="budget exceeded"):
        oracle.sample_swap_test(1, rng)


def test_fast_pauli_and_bell_identity_exact() -> None:
    """Verify Fast Pauli WHT and exact identity E[(-1)^{nY + symp(a,b)}] == Tr[Q rho]^2."""
    rng = np.random.default_rng(11)
    n = 3
    d = 1 << n
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    rho /= np.trace(rho)

    exp_xz = sim.pauli_expectations_all(rho)
    max_pauli_diff = 0.0
    for px in range(d):
        for pz in range(d):
            p_mat = sim.pauli_matrix_from_xz(px, pz, n)
            exact = float(np.real(np.trace(p_mat @ rho)))
            max_pauli_diff = max(max_pauli_diff, abs(exact - exp_xz[px, pz]))
    assert max_pauli_diff <= 1e-12

    probs_ab = sim.bell_probabilities_wht(exp_xz)
    assert float(np.sum(probs_ab)) == pytest.approx(1.0, abs=1e-12)
    recovered_sq = sim.bell_estimators_from_hist(probs_ab)
    bell_identity_diff = float(np.max(np.abs(recovered_sq - (exp_xz ** 2))))
    assert bell_identity_diff <= 1e-12


def test_local_pauli_basis_requires_exact_axis() -> None:
    # The first basis axis is Y and the second is X.
    bx, bz = np.array([0b11]), np.array([0b01])
    assert not sim.local_pauli_basis_matches(0b01, 0, bx, bz).item()
    assert not sim.local_pauli_basis_matches(0, 0b01, bx, bz).item()
    assert sim.local_pauli_basis_matches(0b01, 0b01, bx, bz).item()
    assert sim.local_pauli_basis_matches(0b10, 0, bx, bz).item()


def test_clifford_and_pauli_shadows_unbiased() -> None:
    """Both local Pauli Cl(2)^n and global Clifford Cl(2^n) 1-copy shadows are unbiased."""
    rng = np.random.default_rng(23)
    py_rng = random.Random(23)
    n = 2
    d = 1 << n
    # Biased mixed state rho = (I + 0.6 * (X \otimes Y) - 0.3 * (Z \otimes I)) / 4
    px_t, pz_t = 0b11, 0b01  # X on q0, Y on q1 -> x=11, z=01
    p_xy = sim.pauli_matrix_from_xz(px_t, pz_t, n)
    p_zi = sim.pauli_matrix_from_xz(0b00, 0b10, n)
    rho = (np.eye(d, dtype=np.complex128) + 0.6 * p_xy - 0.3 * p_zi) / float(d)
    exp_true = sim.pauli_expectations_all(rho)

    n_shots = 8000
    # 1. Local Pauli Cl(2)^{otimes n}
    oracle_lp = sim.StateOracle(rho, budget=n_shots)
    bx, bz, z_out = oracle_lp.sample_local_pauli_shadows(n_shots, rng)
    pc = sim._popcount_table(d)
    compat = sim.local_pauli_basis_matches(px_t, pz_t, bx, bz)
    sgn = np.where((pc[(px_t | pz_t) & z_out] & 1) == 1, -1.0, 1.0)
    est_lp = np.where(compat, (3.0 ** 2) * sgn, 0.0)
    assert float(np.mean(est_lp)) == pytest.approx(exp_true[px_t, pz_t], abs=4.0 * math.sqrt(9.0 / n_shots))
    assert float(np.var(est_lp)) == pytest.approx(9.0 - exp_true[px_t, pz_t] ** 2, rel=0.15)

    # 2. Global Clifford Cl(2^n)
    oracle_gc = sim.StateOracle(rho, budget=n_shots)
    idxs_all, eps_all, z_all = oracle_gc.sample_global_clifford_shadows(n_shots, rng, py_rng)
    u_vec = np.arange(d, dtype=np.int64)
    p_idx = (px_t << n) | pz_t
    match_mask = idxs_all == p_idx
    has_match = np.any(match_mask, axis=1)
    pos_cols = np.argmax(match_mask, axis=1)
    par_gc = np.where((pc[u_vec[pos_cols] & z_all] & 1) == 1, -1.0, 1.0)
    eps_gc = eps_all[np.arange(n_shots), pos_cols].astype(np.float64)
    est_gc = np.where(has_match, float(d + 1) * eps_gc * par_gc, 0.0)
    assert float(np.mean(est_gc)) == pytest.approx(exp_true[px_t, pz_t], abs=4.0 * math.sqrt((d + 1.0) / n_shots))
    assert float(np.var(est_gc)) == pytest.approx((d + 1.0) - exp_true[px_t, pz_t] ** 2, rel=0.15)


def test_so2n_adjoint_orthogonality_and_closure() -> None:
    """ModelA_polyDLA preserves i*so(2n) via orthogonal adjoint matrix U_Ad."""
    rng = np.random.default_rng(31)
    n = 4
    basis = sim.so2n_pauli_basis(n)
    assert len(basis) == n * (2 * n - 1)

    theta = rng.uniform(-math.pi, math.pi, size=sim.num_params_model_a(n, depth=2))
    u_qesim = sim.model_a_unitary(theta, n, depth=2)
    u_ad_ref = sim.adjoint_matrix_so2n(u_qesim, basis, n)
    u_ad_fast = sim.model_a_adjoint_fast(theta, n, depth=2)
    dim = len(basis)

    assert np.max(np.abs(u_ad_fast - u_ad_ref)) <= 1e-12
    assert np.max(np.abs(u_ad_fast.T @ u_ad_fast - np.eye(dim))) <= 1e-12
    assert float(np.linalg.det(u_ad_fast)) == pytest.approx(1.0, abs=1e-12)


def test_oq010_swap_purity_and_mixed_control() -> None:
    """OQ-010: Pure encoded states evolved under HEA/Haar give exact SWAP purity 1.0 and 0 MI."""
    rng = np.random.default_rng(42)
    rows = sim.run_oq010_experiment(rng, quick=True)
    assert len(rows) >= 4
    for row in rows:
        assert row["mean_swap_expectation"] == pytest.approx(1.0, abs=1e-12)
        assert row["max_abs_dev_from_1"] <= 1e-12
        assert row["mean_sampled_swap_expectation"] == pytest.approx(1.0, abs=1e-12)
        assert row["swap_mi_nats"] <= 1e-12
        assert row["pre_meas_i2_coll_evolved_mean_nats"] > 0.1
        assert row["mixed_purity_control_swap_mi_nats"] > 0.01


def test_qiskit_bell_and_swap_cross_verification(tmp_path: Path) -> None:
    """Qiskit Statevector, StatevectorSampler, and OpenQASM 3.0 match NumPy to machine precision."""
    report = sim.verify_qiskit_and_qasm3(seed=42, shots=2048, export_dir=tmp_path / "qasm3")
    assert report["passed"] is True
    for cfg in report["configs"].values():
        assert cfg["bell_probs_max_abs_diff"] <= 1e-12
        assert cfg["bell_qasm3_roundtrip_max_abs_diff"] <= 1e-12
        assert cfg["bell_sampled_target_pauli_sq"] == pytest.approx(1.0, abs=1e-12)
        assert cfg["swap_same_statevector"] == pytest.approx(1.0, abs=1e-12)
        assert cfg["swap_same_sampled"] == pytest.approx(1.0, abs=1e-12)
        assert cfg["swap_distinct_abs_diff"] <= 1e-12
        assert cfg["swap_qasm3_roundtrip_max_abs_diff"] <= 1e-12
    assert len(report["exported_files"]) == 9


def test_run_hardware_modes(tmp_path: Path) -> None:
    """run_hardware.py succeeds in statevector, fake (ISA), and ibm --dry-run modes."""
    sv_sum = hw.run_hardware(backend="statevector", seed=42, n=2, shots=1024, output_dir=tmp_path)
    assert sv_sum["executed"] is True
    assert sv_sum["simulation_noise_mode"] == "noiseless_statevector"
    assert sv_sum["metrics"]["bell_qesim"]["abs_err"] <= 1e-12
    assert sv_sum["metrics"]["swap_same"]["abs_err"] <= 1e-12

    fk_sum = hw.run_hardware(
        backend="fake", seed=42, n=2, shots=1024, export_isa_qasm3=True, output_dir=tmp_path
    )
    assert fk_sum["executed"] is True
    assert fk_sum["submitted"] is False
    if fk_sum["qiskit_aer_installed"]:
        assert fk_sum["simulation_noise_mode"] == "noisy_aer_isa"
        # Fixed-seed smoke-test tolerance for these two deterministic ideal witnesses.
        for witness in ("bell_qesim", "swap_same"):
            assert fk_sum["metrics"][witness]["abs_err"] <= 0.25
    else:
        assert fk_sum["simulation_noise_mode"] == "noiseless_basic_simulator_isa"
        for witness in ("bell_qesim", "swap_same"):
            assert fk_sum["metrics"][witness]["abs_err"] <= 1e-12
    assert len(fk_sum["exported_isa_qasm3_files"]) == 5

    ibm_sum = hw.run_hardware(
        backend="ibm", dry_run=True, seed=42, n=2, shots=1024, output_dir=tmp_path
    )
    assert ibm_sum["dry_run"] is True
    assert ibm_sum["executed"] is False
    assert ibm_sum["submitted"] is False
    assert len(ibm_sum["exported_isa_qasm3_files"]) == 5


def test_cli_quick_and_deterministic_seed(tmp_path: Path) -> None:
    """CLI --quick --seed 42 produces deterministic CSVs and OQ-008 separation."""
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    for out in (out1, out2):
        proc = subprocess.run(
            [
                sys.executable,
                str(SIM_DIR / "run.py"),
                "--quick",
                "--seed",
                "42",
                "--no-plot",
                "--output-dir",
                str(out),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "oq008_max_bell_err_at_N64" in proc.stdout

    for fname in (
        "oq008_separation_witness.csv",
        "oq008_shadow_variance_scaling.csv",
        "oq010_swap_invariance.csv",
    ):
        assert (out1 / fname).read_text() == (out2 / fname).read_text()

    with (out1 / "oq008_separation_witness.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n6_64 = [r for r in rows if int(r["n"]) == 6 and int(r["N_copies"]) == 64]
    assert len(n6_64) == 3
    for r in n6_64:
        assert float(r["bell_2copy_err"]) <= 0.05

    summary = json.loads((out1 / "summary_metrics.json").read_text(encoding="utf-8"))
    assert summary["oq010_max_pure_swap_dev"] <= 1e-12
    assert summary["oq010_max_pure_swap_mi_nats"] <= 1e-12
