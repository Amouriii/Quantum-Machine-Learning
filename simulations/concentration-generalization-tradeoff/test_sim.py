"""Analytical and numerical verification tests for the M4 PoC simulation."""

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
    """CLI execution exits 0 and writes all expected CSV, JSON, and (when matplotlib exists) PNG artifacts."""
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(tmp_path / "mpl_cache"))
    has_mpl = importlib.util.find_spec("matplotlib") is not None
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
    ):
        fpath = res_dir / fname
        assert fpath.exists(), f"Missing {fname}"
        assert fpath.stat().st_size > 0
    png_path = res_dir / "concentration_generalization_tradeoff.png"
    if has_mpl:
        assert png_path.exists(), "Missing concentration_generalization_tradeoff.png"
        assert png_path.stat().st_size > 0
    else:
        assert not png_path.exists()
        assert "skipping figure generation" in proc.stderr


def _resolve_qiskit_python() -> str:
    """Resolve an interpreter with qiskit, openqasm3, and qiskit_qasm3_import installed.

    Never silently skips: fails explicitly if neither sys.executable nor <repo_root>/.venv/bin/python
    provides the required Qiskit/OpenQASM 3 stack.
    """
    repo_root = SIM_DIR.parent.parent
    candidates = [sys.executable, str(repo_root / ".venv" / "bin" / "python")]
    seen: set[str] = set()
    errors: list[str] = []
    for cand in candidates:
        if cand in seen or not Path(cand).exists():
            continue
        seen.add(cand)
        probe = subprocess.run(
            [cand, "-c", "import qiskit, openqasm3, qiskit_qasm3_import"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return cand
        errors.append(f"{cand}: {probe.stderr.strip()}")
    raise AssertionError(
        "No Python interpreter with qiskit, openqasm3, and qiskit_qasm3_import found. "
        f"Checked: {'; '.join(errors) or 'no candidate interpreters existed'}"
    )


def test_qiskit_statevector_and_openqasm3_roundtrip_cli(tmp_path: Path) -> None:
    """Qiskit Statevector, SparsePauliOp, StatevectorSampler, Loschmidt echo, and OpenQASM 3.0
    round-trips match NumPy kernels to machine precision via CLI.
    """
    qiskit_py = _resolve_qiskit_python()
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
    assert proc.returncode == 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}"

    report_path = qout / "qiskit_verification.json"
    assert report_path.exists(), "Missing qiskit_verification.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["seed"] == 42

    shots = float(report["shots"])
    for model_name in ("ModelA_polyDLA", "ModelB_HEA"):
        m = report["models"][model_name]
        assert m["statevector_max_abs_diff"] < 1e-12
        assert m["openqasm3_roundtrip_max_abs_diff"] < 1e-12
        assert m["loschmidt_echo_overlap_abs_diff"] < 1e-12
        for obs_name in ("Z0", "Zall", "Pi0"):
            obs = m["observables"][obs_name]
            assert obs["abs_diff"] < 1e-12
            sigma = math.sqrt(max(1.0 - obs["numpy_exact"] ** 2, 0.0) / shots)
            assert obs["sampler_abs_err"] <= max(4.5 * sigma, 5.0 / shots)

    qasm_dir = qout / "qasm3"
    expected_qasm = [
        "model_a_poly_dla_n4_d3.qasm",
        "model_a_poly_dla_n4_d3_measured.qasm",
        "model_a_poly_dla_n4_d3_echo_measured.qasm",
        "model_b_hea_n4_d3.qasm",
        "model_b_hea_n4_d3_measured.qasm",
        "model_b_hea_n4_d3_echo_measured.qasm",
    ]
    assert report["exported_files"] == [f"qasm3/{fname}" for fname in expected_qasm]
    for rel_path in report["exported_files"]:
        assert not Path(rel_path).is_absolute()
        assert "/Users/" not in rel_path
        assert (qout / rel_path).exists(), f"Missing {rel_path}"
    for fname in expected_qasm:
        fpath = qasm_dir / fname
        assert fpath.exists(), f"Missing {fname}"
        text = fpath.read_text(encoding="utf-8")
        assert text.startswith("OPENQASM 3.0;"), f"{fname} missing OPENQASM 3.0 header"
        assert len(text.strip()) > 0

    validate_code = """
import pathlib, openqasm3
from qiskit import qasm3
qdir = pathlib.Path(r'''%s''')
files = sorted(qdir.glob('*.qasm'))
assert len(files) == 6, f'Expected 6 qasm files, got {len(files)}'
for f in files:
    src = f.read_text(encoding='utf-8')
    openqasm3.parse(src)
    qc = qasm3.loads(src)
    assert qc.num_qubits == 4 and qc.size() > 0
""" % str(qasm_dir)
    val_proc = subprocess.run(
        [qiskit_py, "-c", validate_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert val_proc.returncode == 0, f"OpenQASM 3 validation failed: {val_proc.stderr}"


def test_qiskit_odd_qubit_endianness_and_counts(tmp_path: Path) -> None:
    """Qiskit Statevector.reverse_qargs() and expectation_from_counts match NumPy on odd n=5 and n=4."""
    qiskit_py = _resolve_qiskit_python()
    check_code = """
import math, sys
import numpy as np
from qiskit.quantum_info import Statevector

sys.path.insert(0, r'''%s''')
import run as sim

rng = np.random.default_rng(77)
for n, depth in ((4, 3), (5, 2)):
    x = rng.uniform(-math.pi, math.pi, size=n)
    for model_name, np_fn, p_fn in (
        ('ModelA_polyDLA', sim.run_model_a_sv, sim.num_params_model_a),
        ('ModelB_HEA', sim.run_model_b_sv, sim.num_params_model_b),
    ):
        th = rng.uniform(-math.pi, math.pi, size=p_fn(n, depth))
        psi_np = np_fn(x, th, depth)
        qc = sim.build_qiskit_circuit(model_name, x, th, depth, measure=False)
        sv_qk = Statevector(qc)
        diff = float(np.max(np.abs(sv_qk.reverse_qargs().data - psi_np)))
        assert diff < 1e-12, f'{model_name} n={n} diff={diff}'

    # Asymmetric basis-state endianness check: qubit 0 = |1>, qubits 1..n-1 = |0>
    # Big-endian NumPy index is 1 << (n - 1); Qiskit little-endian bitstring is '0'*(n-1) + '1'.
    psi_q0_one = np.zeros(1 << n, dtype=np.complex128)
    psi_q0_one[1 << (n - 1)] = 1.0
    counts_q0_one = {'0' * (n - 1) + '1': 256}
    for obs in ('Z0', 'Zall', 'Pi0'):
        e_np = sim.expectation_sv(psi_q0_one, obs, n)
        e_cnt = sim.expectation_from_counts(counts_q0_one, obs, n)
        assert abs(e_np - e_cnt) < 1e-12, f'n={n} {obs}: {e_np} vs {e_cnt}'

    # Zero state |0...0>
    psi_zero = np.zeros(1 << n, dtype=np.complex128)
    psi_zero[0] = 1.0
    counts_zero = {'0' * n: 256}
    for obs in ('Z0', 'Zall', 'Pi0'):
        e_np = sim.expectation_sv(psi_zero, obs, n)
        e_cnt = sim.expectation_from_counts(counts_zero, obs, n)
        assert abs(e_np - e_cnt) < 1e-12, f'zero n={n} {obs}: {e_np} vs {e_cnt}'
""" % str(SIM_DIR)
    proc = subprocess.run(
        [qiskit_py, "-c", check_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


def test_run_hardware_local_and_dry_run(tmp_path: Path) -> None:
    """run_hardware.py succeeds offline for statevector, fake (ISA QASM3), and ibm --dry-run."""
    qiskit_py = _resolve_qiskit_python()

    # 1. statevector
    sv_dir = tmp_path / "sv"
    proc_sv = subprocess.run(
        [
            qiskit_py,
            str(SIM_DIR / "run_hardware.py"),
            "--backend",
            "statevector",
            "--seed",
            "42",
            "--output-dir",
            str(sv_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_sv.returncode == 0, f"statevector stderr: {proc_sv.stderr}"
    sv_json = json.loads((sv_dir / "hardware" / "hardware_summary_statevector.json").read_text(encoding="utf-8"))
    assert sv_json["executed"] is True
    assert sv_json["submitted"] is False
    assert sv_json["simulation_noise_mode"] == "noiseless_statevector"
    assert sv_json["exported_isa_qasm3_files"] == []
    assert sv_json["circuit_count"] == 8
    assert sv_json["total_shot_budget"] == 8 * 4096
    shots = float(sv_json["shots"])
    for model_name in ("ModelA_polyDLA", "ModelB_HEA"):
        m = sv_json["models"][model_name]
        for obs in m["observables"].values():
            sigma = math.sqrt(max(1.0 - obs["numpy_exact"] ** 2, 0.0) / shots)
            assert obs["abs_err"] <= max(4.5 * sigma, 5.0 / shots)
        for g in m["param_shift_grad_0"].values():
            assert g["abs_err"] <= max(4.5 / math.sqrt(2.0 * shots), 5.0 / shots)
        echo = m["loschmidt_echo"]
        p0 = echo["overlap_numpy_exact"]
        sigma_echo = math.sqrt(max(p0 * (1.0 - p0), 0.0) / shots)
        assert echo["qfi_abs_err"] <= max(4.5 * sigma_echo, 5.0 / shots)

    # 2. fake + ISA OpenQASM 3.0 export
    fake_dir = tmp_path / "fake"
    proc_fake = subprocess.run(
        [
            qiskit_py,
            str(SIM_DIR / "run_hardware.py"),
            "--backend",
            "fake",
            "--export-isa-qasm3",
            "--seed",
            "42",
            "--output-dir",
            str(fake_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fake.returncode == 0, f"fake stderr: {proc_fake.stderr}"
    fake_json = json.loads((fake_dir / "hardware" / "hardware_summary_fake.json").read_text(encoding="utf-8"))
    assert fake_json["executed"] is True
    assert fake_json["submitted"] is False
    assert fake_json["simulation_noise_mode"] in ("noiseless_basic_simulator_isa", "noisy_aer_isa")
    assert len(fake_json["exported_isa_qasm3_files"]) == 8
    for rel_path in fake_json["exported_isa_qasm3_files"]:
        assert not Path(rel_path).is_absolute()
        assert "/Users/" not in rel_path
        assert rel_path.startswith("hardware/")
        assert (fake_dir / rel_path).exists(), f"Missing {rel_path}"
    for cname, cinfo in fake_json["circuits"].items():
        assert "rxx" not in cinfo["isa_ops"]
        assert "cz" not in cinfo["isa_ops"]
        assert cinfo["isa_depth"] > 0

    # 3. ibm --dry-run offline
    ibm_dir = tmp_path / "ibm"
    proc_ibm = subprocess.run(
        [
            qiskit_py,
            str(SIM_DIR / "run_hardware.py"),
            "--backend",
            "ibm",
            "--dry-run",
            "--seed",
            "42",
            "--output-dir",
            str(ibm_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ibm.returncode == 0, f"ibm dry-run stderr: {proc_ibm.stderr}"
    ibm_json = json.loads((ibm_dir / "hardware" / "hardware_summary_ibm_dry_run.json").read_text(encoding="utf-8"))
    assert ibm_json["dry_run"] is True
    assert ibm_json["executed"] is False
    assert ibm_json["submitted"] is False
    assert ibm_json["simulation_noise_mode"] == "dry_run_no_execution"
    assert ibm_json["circuit_count"] == 8
    assert ibm_json["total_shot_budget"] == 8 * 4096
    assert len(ibm_json["exported_isa_qasm3_files"]) == 8
    for rel_path in ibm_json["exported_isa_qasm3_files"]:
        assert not Path(rel_path).is_absolute()
        assert "/Users/" not in rel_path
        assert rel_path.startswith("hardware/")
        assert (ibm_dir / rel_path).exists(), f"Missing {rel_path}"
    assert ibm_json["models"]["ModelA_polyDLA"]["observables"]["Z0"]["sampled_estimate"] is None

    # Validate all exported ISA OpenQASM 3.0 files (fake + ibm dry-run) with openqasm3.parse
    isa_check = """
import pathlib, openqasm3
for d in (pathlib.Path(r'''%s'''), pathlib.Path(r'''%s''')):
    files = sorted(d.glob('*_isa.qasm'))
    assert len(files) == 8, f'Expected 8 ISA qasm files in {d}, got {len(files)}'
    for f in files:
        src = f.read_text(encoding='utf-8')
        assert src.startswith('OPENQASM 3.0;')
        assert 'rxx' not in src and 'cz ' not in src
        openqasm3.parse(src)
""" % (str(fake_dir / "hardware"), str(ibm_dir / "hardware"))
    isa_proc = subprocess.run(
        [qiskit_py, "-c", isa_check],
        capture_output=True,
        text=True,
        check=False,
    )
    assert isa_proc.returncode == 0, f"ISA OpenQASM 3 validation failed: {isa_proc.stderr}"


def test_qiskit_only_without_export_qasm3_cli(tmp_path: Path) -> None:
    """--qiskit-only without --export-qasm3 skips NumPy sweeps and exports no qasm3/ directory."""
    qiskit_py = _resolve_qiskit_python()
    qout = tmp_path / "qk_no_export"
    proc = subprocess.run(
        [
            qiskit_py,
            str(SIM_DIR / "run.py"),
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
    assert proc.returncode == 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
    report_path = qout / "qiskit_verification.json"
    assert report_path.exists(), "Missing qiskit_verification.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["seed"] == 42
    assert report["exported_files"] == []
    assert not (qout / "qasm3").exists(), "qasm3/ should not be created without --export-qasm3"
    assert not (qout / "summary_metrics.json").exists(), "--qiskit-only should skip NumPy sweep"
    assert not (qout / "concentration_vs_depth_n.csv").exists()


def test_quick_combined_numpy_and_qiskit_cli(tmp_path: Path) -> None:
    """Combined --quick NumPy + Qiskit CLI succeeds with --no-plot and with missing-matplotlib fallback."""
    qiskit_py = _resolve_qiskit_python()

    # 1. --quick --no-plot --verify-qiskit
    out_no_plot = tmp_path / "combined_no_plot"
    proc1 = subprocess.run(
        [
            qiskit_py,
            str(SIM_DIR / "run.py"),
            "--quick",
            "--no-plot",
            "--verify-qiskit",
            "--seed",
            "42",
            "--output-dir",
            str(out_no_plot),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc1.returncode == 0, f"stdout: {proc1.stdout}\nstderr: {proc1.stderr}"
    for fname in (
        "summary_metrics.json",
        "concentration_vs_depth_n.csv",
        "mutual_info_and_noise.csv",
        "fisher_and_shot_snr.csv",
        "generalization_tradeoff.csv",
        "qiskit_verification.json",
    ):
        assert (out_no_plot / fname).exists(), f"Missing {fname}"
    assert not (out_no_plot / "concentration_generalization_tradeoff.png").exists()
    assert not (out_no_plot / "qasm3").exists()
    summary1 = json.loads((out_no_plot / "summary_metrics.json").read_text(encoding="utf-8"))
    qrep1 = json.loads((out_no_plot / "qiskit_verification.json").read_text(encoding="utf-8"))
    assert summary1["quick"] is True
    assert qrep1["passed"] is True
    assert qrep1["exported_files"] == []

    # 2. --quick --verify-qiskit --export-qasm3 (without --no-plot) in qiskit_py
    out_full = tmp_path / "combined_full"
    env = os.environ.copy()
    env["MPLCONFIGDIR"] = str(tmp_path / "mpl_cache")
    has_mpl = (
        subprocess.run(
            [qiskit_py, "-c", "import matplotlib"],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )
    proc2 = subprocess.run(
        [
            qiskit_py,
            str(SIM_DIR / "run.py"),
            "--quick",
            "--verify-qiskit",
            "--export-qasm3",
            "--seed",
            "42",
            "--output-dir",
            str(out_full),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, f"stdout: {proc2.stdout}\nstderr: {proc2.stderr}"
    for fname in (
        "summary_metrics.json",
        "concentration_vs_depth_n.csv",
        "mutual_info_and_noise.csv",
        "fisher_and_shot_snr.csv",
        "generalization_tradeoff.csv",
        "qiskit_verification.json",
    ):
        assert (out_full / fname).exists(), f"Missing {fname}"
    qrep2 = json.loads((out_full / "qiskit_verification.json").read_text(encoding="utf-8"))
    assert qrep2["passed"] is True
    assert len(qrep2["exported_files"]) == 6
    for rel_path in qrep2["exported_files"]:
        assert not Path(rel_path).is_absolute()
        assert "/Users/" not in rel_path
        assert rel_path.startswith("qasm3/")
        assert (out_full / rel_path).exists(), f"Missing {rel_path}"
    assert len(list((out_full / "qasm3").glob("*.qasm"))) == 6
    png_exists = (out_full / "concentration_generalization_tradeoff.png").exists()
    if has_mpl:
        assert png_exists
    else:
        assert not png_exists
        assert "skipping figure generation" in proc2.stderr


def test_generate_figure_graceful_matplotlib_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run_all(..., no_plot=False) skips plotting cleanly when matplotlib raises ImportError."""
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    out = tmp_path / "no_mpl"
    summary = sim.run_all(seed=42, output_dir=out, no_plot=False, quick=True)
    captured = capsys.readouterr()

    assert "skipping figure generation" in captured.err
    assert not (out / "concentration_generalization_tradeoff.png").exists()
    for fname in (
        "summary_metrics.json",
        "concentration_vs_depth_n.csv",
        "mutual_info_and_noise.csv",
        "fisher_and_shot_snr.csv",
        "generalization_tradeoff.csv",
    ):
        assert (out / fname).exists(), f"Missing {fname}"
    assert summary["seed"] == 42
    assert summary["quick"] is True


