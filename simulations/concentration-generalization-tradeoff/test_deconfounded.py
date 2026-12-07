"""Verification tests for deconfounded ablation, exact g-sim, Pauli propagation,
binomial multi-shot bounds, deterministic seeding, and --quick CLI execution.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

SIM_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("qml_tradeoff_deconfounded_simulation", SIM_DIR / "run_deconfounded.py")
assert spec is not None and spec.loader is not None
dec = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = dec
spec.loader.exec_module(dec)
# run_deconfounded.py loads run.py by file path as qml_tradeoff_base_simulation.
base_sim = dec.base_sim


def test_fast_kernels_match_base_sim() -> None:
    """Accelerated Kronecker/BLAS kernels and algebraic QFI match base_sim to <= 1e-12."""
    rng = np.random.default_rng(17)
    for n in (4, 5, 6):
        depth = 3
        bs = 3
        xb = rng.uniform(-math.pi, math.pi, size=(bs, n))
        psi0 = base_sim.encode_statevector_batch(xb)

        for model_name, np_fn, tail_fn, p_fn in (
            ("ModelA_polyDLA", base_sim.run_model_a_sv_batch, dec.fast_model_a_multi_theta_tail, base_sim.num_params_model_a),
            ("ModelB_HEA", base_sim.run_model_b_sv_batch, dec.fast_model_b_multi_theta_tail, base_sim.num_params_model_b),
        ):
            p = p_fn(n, depth)
            th = rng.uniform(-math.pi, math.pi, size=p)
            th_rep = np.broadcast_to(th[None, :], (bs, p))
            psi_ref = np_fn(xb, th_rep, depth)

            for obs in ("Z0", "Zall"):
                ref_exp = base_sim.expectation_sv_batch(psi_ref, obs, n)
                fast_exp = dec.fast_sv_eval_shared(model_name, xb, th, depth, obs)
                assert np.max(np.abs(fast_exp - ref_exp)) < 1e-12

                f0_r, fp_r, fm_r = base_sim._prefix_cached_param_shift(model_name, xb, th, depth, obs)
                f0_f, fp_f, fm_f = dec.fast_prefix_cached_param_shift(model_name, xb, th, depth, obs)
                assert np.max(np.abs(f0_f - f0_r)) < 1e-12
                assert np.max(np.abs(fp_f - fp_r)) < 1e-12
                assert np.max(np.abs(fm_f - fm_r)) < 1e-12

            # Multi-theta tail check & algebraic QFI identity at middle layer
            n_draws = 4
            thetas = rng.uniform(-math.pi, math.pi, size=(n_draws, p))
            psi_grp = np.broadcast_to(psi0[None, :, :], (n_draws, bs, 1 << n))
            l_mid = depth // 2
            per_layer = 2 * n - 1 if model_name == "ModelA_polyDLA" else 2 * n
            p_idx = l_mid * per_layer

            psi_pre = tail_fn(psi_grp, thetas, 0, l_mid, n)
            psi_end = tail_fn(psi_pre, thetas, l_mid, depth, n).reshape(n_draws * bs, 1 << n)
            psi_ref_m = np_fn(np.tile(xb, (n_draws, 1)), np.repeat(thetas, bs, axis=0), depth)
            assert np.max(np.abs(psi_end - psi_ref_m)) < 1e-12

            flat_pre = psi_pre.reshape(n_draws * bs, 1 << n)
            exp_gen = (
                base_sim.expectation_sv_batch(flat_pre, "Z0", n)
                if model_name == "ModelA_polyDLA"
                else dec._expectation_y0_sv_batch(flat_pre, n)
            )
            qfi_alg = np.maximum(0.0, 1.0 - exp_gen * exp_gen)
            th_pi = thetas.copy()
            th_pi[:, p_idx] += math.pi
            psi_pi = np_fn(np.tile(xb, (n_draws, 1)), np.repeat(th_pi, bs, axis=0), depth)
            ov = np.abs(np.sum(psi_end.conj() * psi_pi, axis=1))
            qfi_ref = np.maximum(0.0, 1.0 - ov * ov)
            assert np.max(np.abs(qfi_alg - qfi_ref)) < 1e-12


def test_gsim_exact_match_and_gradient() -> None:
    """Exact 2n x 2n SO(2n) g-sim matches base_sim.run_model_a_sv (Z0) and gradients to <= 1e-12."""
    rng = np.random.default_rng(77)
    for n in (4, 5, 6, 8):
        for depth in (3, 8):
            xs = rng.uniform(-math.pi, math.pi, size=(6, n))
            ys = base_sim._target_labels(xs)
            th = rng.uniform(-math.pi, math.pi, size=base_sim.num_params_model_a(n, depth))

            refs = np.array([base_sim.expectation_sv(base_sim.run_model_a_sv(x, th, depth), "Z0", n) for x in xs])
            preds = dec.gsim_expectation_z0(xs, th, n, depth)
            assert np.max(np.abs(preds - refs)) <= 1e-12

            gamma = dec.gsim_initial_gamma_batch(xs)
            _, grad_g = dec.gsim_loss_and_grad(gamma, ys, th, n, depth)
            f0, fp, fm = dec.fast_prefix_cached_param_shift("ModelA_polyDLA", xs, th, depth, "Z0")
            grad_sv = 0.5 * ((fp - fm) @ (0.5 * (f0 - ys) / float(len(xs))))
            assert np.max(np.abs(grad_g - grad_sv)) <= 1e-12

    # Also verify ModelA_polyDLA + Zall conservation (parity commutes with R_Z and R_XX)
    n, depth = 4, 3
    xs = rng.uniform(-math.pi, math.pi, size=(4, n))
    th = rng.uniform(-math.pi, math.pi, size=base_sim.num_params_model_a(n, depth))
    _, fp_zall, fm_zall = dec.fast_prefix_cached_param_shift("ModelA_polyDLA", xs, th, depth, "Zall")
    assert np.max(np.abs(fp_zall - fm_zall)) < 1e-12


def test_pauli_propagation_untruncated_exact_and_k4() -> None:
    """Untruncated Pauli propagation (k=n) matches base_sim.run_model_b_sv to <= 1e-12."""
    rng = np.random.default_rng(88)
    for n, depth in ((4, 3), (5, 2), (6, 3)):
        xs = rng.uniform(-math.pi, math.pi, size=(6, n))
        th = rng.uniform(-math.pi, math.pi, size=base_sim.num_params_model_b(n, depth))
        for obs in ("Z0", "Zall"):
            refs = np.array([base_sim.expectation_sv(base_sim.run_model_b_sv(x, th, depth), obs, n) for x in xs])
            p_dict = dec.pauli_propagate_model_b(th, n, depth, obs, k_trunc=n)
            preds = dec.eval_pauli_dict_batch(p_dict, xs)
            assert np.max(np.abs(preds - refs)) <= 1e-12

    # At n=6, k=4 truncates initial Zall (weight 6 > 4) to 0.0
    th6 = rng.uniform(-math.pi, math.pi, size=base_sim.num_params_model_b(6, 3))
    p_zall_k4 = dec.pauli_propagate_model_b(th6, 6, 3, "Zall", k_trunc=4)
    assert len(p_zall_k4) == 0


def test_binomial_multishot_theorem_bounds() -> None:
    """Theorem 8-9 binomial count sufficiency I(X:K)=I(X:Y_hat^M), I(Y:K), and Pinsker bounds hold."""
    rng = np.random.default_rng(123)
    m_eval = 200
    n = 4
    xs = rng.uniform(-math.pi, math.pi, size=(m_eval, n))
    ys = base_sim._target_labels(xs)
    th = rng.uniform(-math.pi, math.pi, size=base_sim.num_params_model_a(n, 3))
    preds = dec.fast_sv_eval_shared("ModelA_polyDLA", xs, th, 3, "Z0")

    for m_shots in (1, 10, 100, 1000):
        met = dec.exact_binomial_multishot_metrics(preds, ys, "Z0", m_shots, rng)
        assert met["i_exact_x_k_nats"] <= met["i_m_times_i1_nats"] + 1e-12
        assert met["i_exact_y_k_nats"] <= min(met["i_exact_x_k_nats"], math.log(2.0), met["i_m_times_i1_nats"]) + 1e-12
        assert met["delta_util_mv"] <= met["pinsker_yk_bound"] + 1e-12
        assert met["delta_util_mv"] <= met["pinsker_xk_bound"] + 1e-12
        assert met["delta_util_mv"] <= met["pinsker_mi_upper_bound"] + 1e-12
        assert met["delta_util_mv"] <= met["pinsker_joint_upper_bound"] + 1e-12
        sigma = math.sqrt(max(met["mv_exact_acc"] * (1.0 - met["mv_exact_acc"]), 0.0) / float(m_eval))
        assert abs(met["mv_mc_acc"] - met["mv_exact_acc"]) <= max(4.5 * sigma, 5.0 / float(m_eval))


def test_deterministic_seeding(tmp_path: Path) -> None:
    """Repeated quick calls with identical seeds reproduce non-timing metrics."""
    out1 = tmp_path / "r1"
    out2 = tmp_path / "r2"
    s1 = dec.run_all_deconfounded(seeds=[42], output_dir=out1, no_plot=True, quick=True)
    s2 = dec.run_all_deconfounded(seeds=[42], output_dir=out2, no_plot=True, quick=True)

    deterministic1 = _without_timings(s1)
    deterministic2 = _without_timings(s2)
    classical1 = deterministic1.pop("classical_baselines_summary")
    classical2 = deterministic2.pop("classical_baselines_summary")
    assert deterministic1 == deterministic2
    for row1, row2 in zip(classical1, classical2, strict=True):
        assert row1.keys() == row2.keys()
        # BLAS reductions can differ in the last few bits of the loss metrics.
        for key, expected in row2.items():
            if isinstance(expected, float):
                assert row1[key] == pytest.approx(expected, rel=0, abs=1e-15), key
            else:
                assert row1[key] == expected, key


def _without_timings(value: Any) -> Any:
    """Strip wall-clock fields from summaries, including nested rows."""
    if isinstance(value, dict):
        return {
            key: _without_timings(item)
            for key, item in value.items()
            if not key.startswith("runtime_s") and key not in {"elapsed_seconds", "stage_seconds"}
        }
    if isinstance(value, list):
        return [_without_timings(item) for item in value]
    return value


def test_quick_cli_end_to_end(tmp_path: Path) -> None:
    """--quick CLI run succeeds cleanly and satisfies all exact verification invariants."""
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
    env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    out_dir = tmp_path / "quick_cli"
    proc = subprocess.run(
        [sys.executable, str(SIM_DIR / "run_deconfounded.py"), "--quick", "--seeds", "42", "--output-dir", str(out_dir)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}"

    expected_files = [
        "untrained_factorial.csv",
        "untrained_factorial_seeds.csv",
        "multishot_majority_vote.csv",
        "multishot_majority_vote_summary.csv",
        "trained_lr_grid.csv",
        "trained_lr_grid_summary.csv",
        "trained_deconfounded.csv",
        "trained_deconfounded_summary.csv",
        "classical_baselines.csv",
        "classical_baselines_summary.csv",
        "summary_metrics.json",
    ]
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.exists(), f"Missing {fname}"
        assert fpath.stat().st_size > 0

    if importlib.util.find_spec("matplotlib") is not None:
        png = out_dir / "deconfounded_summary.png"
        assert png.exists() and png.stat().st_size > 0

    summary = json.loads((out_dir / "summary_metrics.json").read_text(encoding="utf-8"))
    assert summary["quick"] is True
    assert summary["seeds"] == [42]
    assert summary["exact_checks"]["gsim_max_abs_diff"] <= 1e-12
    assert summary["exact_checks"]["pauli_prop_exact_max_abs_diff"] <= 1e-12
    assert summary["exact_checks"]["sweep2_bound_violations"] == 0
