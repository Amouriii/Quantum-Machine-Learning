#!/usr/bin/env python3
"""Qiskit Primitives V2 & ISA OpenQASM 3.0 hardware runner for OQ-008 & OQ-010.

Constructs and executes actual gate-based Qiskit circuits for:
  1. 2n-qubit 2-copy coherent Bell measurement (CX(i, n+i); H(i); measure_all),
     both raw and after QESIM (ModelA_polyDLA) evolution + coherent uncomputation.
  2. Purified mixed-state (I_n + s P)/2^n Bell circuit on 2n + 2(n-1) qubits (for n=2).
  3. (2n+1)-qubit coherent SWAP test (H(anc); CSWAP(anc, i, n+i); H(anc); measure(anc))
     comparing identical inputs (exact Tr[SWAP(rho^2)] = 1.0) vs. distinct inputs.

Supports:
  - ``--backend statevector``: local exact sampling via ``StatevectorSampler``
  - ``--backend fake``: local ISA transpilation & sampling via ``GenericBackendV2`` + ``BackendSamplerV2``
  - ``--backend ibm``: optional live IBM Quantum execution via ``qiskit-ibm-runtime``
    (or offline ``--dry-run`` ISA transpilation and OpenQASM 3.0 export).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

SIM_DIR = Path(__file__).resolve().parent
_sim_spec = importlib.util.spec_from_file_location("sim_qesim_run", SIM_DIR / "run.py")
assert _sim_spec is not None and _sim_spec.loader is not None
sim = importlib.util.module_from_spec(_sim_spec)
_sim_spec.loader.exec_module(sim)

TWO_QUBIT_GATE_NAMES = frozenset({"cx", "cz", "ecr", "rxx", "rzx", "iswap", "swap"})


def _build_hardware_circuits(
    seed: int,
    n: int,
    depth_qesim: int,
    depth_hea: int,
) -> tuple[dict[str, Any], list[tuple[str, Any]]]:
    """Build logical Qiskit circuits and exact NumPy reference expectations."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    rng = np.random.default_rng(seed)
    theta_q = rng.uniform(-math.pi, math.pi, size=sim.num_params_model_a(n, depth_qesim))
    theta_b = rng.uniform(-math.pi, math.pi, size=sim.num_params_model_b(n, depth_hea))
    x_a = rng.uniform(-math.pi, math.pi, size=n)
    x_b = rng.uniform(-math.pi, math.pi, size=n)

    # Canonical multi-qubit Pauli P: Y on qubit 0, X on qubits 1..n-1
    px = (1 << n) - 1
    pz = 1 << (n - 1)
    bits_a = [0] * n
    bits_b = [1 if j < 2 else 0 for j in range(n)]

    qc_bell_raw = sim.build_qiskit_bell_circuit(
        n, px, pz, bits_a, bits_b, None, measure=True
    )
    qc_bell_raw.name = f"bell_2copy_raw_n{n}"

    qc_bell_qesim = sim.build_qiskit_bell_circuit(
        n, px, pz, bits_a, bits_b, theta_q, depth_qesim=depth_qesim, uncompute_qesim=True, measure=True
    )
    qc_bell_qesim.name = f"bell_2copy_qesim_n{n}"

    # Purified mixed-state (I_2 + s P)/4 Bell circuit on 6 qubits (n_pur=2)
    n_pur = 2
    px_pur = (1 << n_pur) - 1
    pz_pur = 1 << (n_pur - 1)
    qc_bell_purified = sim.build_qiskit_purified_mixed_bell_circuit(
        n_pur, px_pur, pz_pur, sign_s=1, measure_sys_only=True
    )
    qc_bell_purified.name = f"bell_purified_mixed_n{n_pur}"

    qc_swap_same = sim.build_qiskit_swap_test_circuit(x_a, x_a, theta_b, depth_hea, measure=True)
    qc_swap_same.name = f"swap_test_same_n{n}"

    qc_swap_distinct = sim.build_qiskit_swap_test_circuit(x_a, x_b, theta_b, depth_hea, measure=True)
    qc_swap_distinct.name = f"swap_test_distinct_n{n}"

    # Exact NumPy references
    qc_copy_a = QuantumCircuit(n)
    sim._prep_pauli_eigenstate_on_register(qc_copy_a, px, pz, bits_a, list(range(n)))
    psi_a_eig = Statevector(qc_copy_a).reverse_qargs().data
    qc_copy_b = QuantumCircuit(n)
    sim._prep_pauli_eigenstate_on_register(qc_copy_b, px, pz, bits_b, list(range(n)))
    psi_b_eig = Statevector(qc_copy_b).reverse_qargs().data
    exp_a = sim.pauli_expectations_all(np.outer(psi_a_eig, psi_a_eig.conj()))
    exp_b = sim.pauli_expectations_all(np.outer(psi_b_eig, psi_b_eig.conj()))
    target_bell_prod_exact = float(exp_a[px, pz] * exp_b[px, pz])

    psi_out_a = sim.run_model_b_sv(x_a, theta_b, depth_hea)
    psi_out_b = sim.run_model_b_sv(x_b, theta_b, depth_hea)
    swap_same_exact = 1.0
    swap_distinct_exact = float(abs(np.vdot(psi_out_a, psi_out_b)) ** 2)

    refs = {
        "n": n,
        "target_pauli_px": px,
        "target_pauli_pz": pz,
        "bell_raw_target_sq_exact": target_bell_prod_exact,
        "bell_qesim_target_sq_exact": target_bell_prod_exact,
        "bell_purified_n2_px": px_pur,
        "bell_purified_n2_pz": pz_pur,
        "bell_purified_n2_target_sq_exact": 1.0,
        "swap_same_exact": swap_same_exact,
        "swap_distinct_exact": swap_distinct_exact,
    }

    named_circuits = [
        (f"bell_2copy_raw_n{n}", qc_bell_raw),
        (f"bell_2copy_qesim_n{n}", qc_bell_qesim),
        (f"bell_purified_mixed_n{n_pur}", qc_bell_purified),
        (f"swap_test_same_n{n}", qc_swap_same),
        (f"swap_test_distinct_n{n}", qc_swap_distinct),
    ]
    return refs, named_circuits


def _resolve_ibm_backend(backend_name: str | None, min_qubits: int) -> tuple[Any, Any]:
    from qiskit_ibm_runtime import QiskitRuntimeService

    token = os.environ.get("QISKIT_IBM_TOKEN")
    instance = os.environ.get("QISKIT_IBM_INSTANCE")
    channel = os.environ.get("QISKIT_IBM_CHANNEL")
    kwargs: dict[str, Any] = {}
    if token:
        kwargs["token"] = token
    if instance:
        kwargs["instance"] = instance
    if channel:
        kwargs["channel"] = channel

    service = QiskitRuntimeService(**kwargs)
    if backend_name:
        backend = service.backend(backend_name)
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=min_qubits)
    return service, backend


def _extract_counts(pub_result: Any) -> dict[str, int]:
    data = pub_result.data
    if hasattr(data, "meas"):
        return dict(data.meas.get_counts())
    for field in vars(data).values():
        if hasattr(field, "get_counts"):
            return dict(field.get_counts())
    raise RuntimeError("SamplerPubResult data contains no BitArray with get_counts().")


def run_hardware(
    *,
    backend: str = "statevector",
    backend_name: str | None = None,
    seed: int = 42,
    n: int = 4,
    depth_qesim: int = 2,
    depth_hea: int = 2,
    shots: int = 4096,
    export_isa_qasm3: bool = False,
    dry_run: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Transpile, optionally export ISA OpenQASM 3.0, and execute Primitives V2 sampling."""
    import openqasm3
    import qiskit
    from qiskit import generate_preset_pass_manager
    from qiskit.primitives import BackendSamplerV2, StatevectorSampler
    from qiskit.providers.fake_provider import GenericBackendV2

    qiskit_aer_installed = importlib.util.find_spec("qiskit_aer") is not None
    qiskit_ibm_runtime_installed = importlib.util.find_spec("qiskit_ibm_runtime") is not None

    if backend == "ibm" and not dry_run and not qiskit_ibm_runtime_installed:
        raise RuntimeError(
            "qiskit-ibm-runtime is not installed. Install it for live IBM Quantum execution "
            "or pass --dry-run for offline ISA transpilation and OpenQASM 3.0 export."
        )

    out_root = output_dir if output_dir is not None else SIM_DIR / "results"
    hw_dir = out_root / "hardware"
    hw_dir.mkdir(parents=True, exist_ok=True)

    refs, named_circuits = _build_hardware_circuits(
        seed=seed, n=n, depth_qesim=depth_qesim, depth_hea=depth_hea
    )
    max_qubits = max(qc.num_qubits for _, qc in named_circuits)
    export_isa = bool(export_isa_qasm3 or dry_run)

    exec_backend: Any = None
    isa_target_label = f"GenericBackendV2(n={max_qubits})"
    resolved_backend_name = backend_name or backend

    if backend == "ibm":
        if dry_run:
            if qiskit_ibm_runtime_installed and (
                backend_name is not None or os.environ.get("QISKIT_IBM_TOKEN")
            ):
                _, exec_backend = _resolve_ibm_backend(backend_name, max_qubits)
                resolved_backend_name = getattr(exec_backend, "name", backend_name or "ibm_backend")
                isa_target_label = str(resolved_backend_name)
            else:
                exec_backend = GenericBackendV2(num_qubits=max_qubits, seed=seed)
                resolved_backend_name = backend_name or "ibm_offline_generic_target"
                isa_target_label = f"GenericBackendV2_offline_dry_run(n={max_qubits})"
        else:
            _, exec_backend = _resolve_ibm_backend(backend_name, max_qubits)
            resolved_backend_name = getattr(exec_backend, "name", backend_name or "ibm_backend")
            isa_target_label = str(resolved_backend_name)
    elif backend == "fake":
        exec_backend = GenericBackendV2(num_qubits=max_qubits, seed=seed)
        resolved_backend_name = f"GenericBackendV2(n={max_qubits})"
        isa_target_label = resolved_backend_name
    else:
        exec_backend = GenericBackendV2(num_qubits=max_qubits, seed=seed)
        resolved_backend_name = "StatevectorSampler"
        isa_target_label = f"GenericBackendV2(n={max_qubits})"

    pm = generate_preset_pass_manager(
        optimization_level=1,
        backend=exec_backend,
        seed_transpiler=seed,
    )

    logical_circuits = [qc for _, qc in named_circuits]
    isa_circuits = pm.run(logical_circuits)

    circuit_diagnostics: dict[str, Any] = {}
    exported_files: list[str] = []
    for (cname, qc_log), qc_isa in zip(named_circuits, isa_circuits):
        ops_raw = {str(k): int(v) for k, v in qc_isa.count_ops().items()}
        two_q = sum(v for k, v in ops_raw.items() if k in TWO_QUBIT_GATE_NAMES)
        circuit_diagnostics[cname] = {
            "num_qubits": int(qc_log.num_qubits),
            "logical_depth": int(qc_log.depth()),
            "isa_depth": int(qc_isa.depth()),
            "isa_two_qubit_gates": int(two_q),
            "isa_ops": ops_raw,
        }
        if export_isa:
            qasm_isa = sim.export_openqasm3(qc_isa, validate=True)
            qasm_path = hw_dir / f"{cname}_isa.qasm"
            qasm_path.write_text(qasm_isa, encoding="utf-8")
            exported_files.append(qasm_path.relative_to(out_root).as_posix())

    counts_by_name: dict[str, dict[str, int]] = {}
    executed = False
    submitted = False

    if dry_run:
        simulation_noise_mode = "dry_run_no_execution"
    elif backend == "statevector":
        simulation_noise_mode = "noiseless_statevector"
        sampler = StatevectorSampler(seed=seed)
        pub_results = sampler.run(logical_circuits, shots=shots).result()
        counts_by_name = {
            cname: _extract_counts(pub)
            for (cname, _), pub in zip(named_circuits, pub_results)
        }
        executed = True
    elif backend == "fake":
        simulation_noise_mode = (
            "noisy_aer_isa" if qiskit_aer_installed else "noiseless_basic_simulator_isa"
        )
        sampler = BackendSamplerV2(backend=exec_backend, options={"seed_simulator": seed})
        pub_results = sampler.run(isa_circuits, shots=shots).result()
        counts_by_name = {
            cname: _extract_counts(pub)
            for (cname, _), pub in zip(named_circuits, pub_results)
        }
        executed = True
    else:
        from qiskit_ibm_runtime import SamplerV2 as RuntimeSamplerV2

        simulation_noise_mode = "ibm_quantum_qpu"
        sampler = RuntimeSamplerV2(mode=exec_backend)
        pub_results = sampler.run(isa_circuits, shots=shots).result()
        counts_by_name = {
            cname: _extract_counts(pub)
            for (cname, _), pub in zip(named_circuits, pub_results)
        }
        executed = True
        submitted = True

    metrics: dict[str, Any] = {
        "bell_raw": {"numpy_exact": refs["bell_raw_target_sq_exact"]},
        "bell_qesim": {"numpy_exact": refs["bell_qesim_target_sq_exact"]},
        "bell_purified_n2": {"numpy_exact": refs["bell_purified_n2_target_sq_exact"]},
        "swap_same": {"numpy_exact": refs["swap_same_exact"]},
        "swap_distinct": {"numpy_exact": refs["swap_distinct_exact"]},
    }

    if executed:
        px, pz = refs["target_pauli_px"], refs["target_pauli_pz"]
        h_raw = sim.bell_hist_from_qiskit_counts(counts_by_name[f"bell_2copy_raw_n{n}"], n)
        est_raw = float(sim.bell_estimators_from_hist(h_raw)[px, pz])
        metrics["bell_raw"]["sampled_estimate"] = est_raw
        metrics["bell_raw"]["abs_err"] = abs(est_raw - refs["bell_raw_target_sq_exact"])

        h_qesim = sim.bell_hist_from_qiskit_counts(counts_by_name[f"bell_2copy_qesim_n{n}"], n)
        est_qesim = float(sim.bell_estimators_from_hist(h_qesim)[px, pz])
        metrics["bell_qesim"]["sampled_estimate"] = est_qesim
        metrics["bell_qesim"]["abs_err"] = abs(est_qesim - refs["bell_qesim_target_sq_exact"])

        h_pur = sim.bell_hist_from_qiskit_counts(counts_by_name["bell_purified_mixed_n2"], 2)
        est_pur = float(
            sim.bell_estimators_from_hist(h_pur)[refs["bell_purified_n2_px"], refs["bell_purified_n2_pz"]]
        )
        metrics["bell_purified_n2"]["sampled_estimate"] = est_pur
        metrics["bell_purified_n2"]["abs_err"] = abs(est_pur - refs["bell_purified_n2_target_sq_exact"])

        est_swap_same = sim.swap_expectation_from_counts(counts_by_name[f"swap_test_same_n{n}"])
        metrics["swap_same"]["sampled_estimate"] = est_swap_same
        metrics["swap_same"]["abs_err"] = abs(est_swap_same - refs["swap_same_exact"])

        est_swap_dist = sim.swap_expectation_from_counts(counts_by_name[f"swap_test_distinct_n{n}"])
        metrics["swap_distinct"]["sampled_estimate"] = est_swap_dist
        metrics["swap_distinct"]["abs_err"] = abs(est_swap_dist - refs["swap_distinct_exact"])

    summary_filename = (
        "hardware_summary_ibm_dry_run.json"
        if (backend == "ibm" and dry_run)
        else f"hardware_summary_{backend}.json"
    )
    summary = {
        "backend_mode": backend,
        "backend_name": resolved_backend_name,
        "isa_target": isa_target_label,
        "dry_run": bool(dry_run),
        "executed": executed,
        "submitted": submitted,
        "seed": seed,
        "n": n,
        "depth_qesim": depth_qesim,
        "depth_hea": depth_hea,
        "shots": shots,
        "circuit_count": len(named_circuits),
        "total_shot_budget": len(named_circuits) * shots,
        "qiskit_version": qiskit.__version__,
        "openqasm3_version": getattr(openqasm3, "__version__", "unknown"),
        "qiskit_aer_installed": qiskit_aer_installed,
        "qiskit_ibm_runtime_installed": qiskit_ibm_runtime_installed,
        "simulation_noise_mode": simulation_noise_mode,
        "exported_isa_qasm3_files": exported_files,
        "circuits": circuit_diagnostics,
        "metrics": metrics,
    }
    (hw_dir / summary_filename).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if executed:
        sim.write_csv(
            hw_dir / f"hardware_metrics_{backend}.csv",
            [{"witness": name, **values} for name, values in metrics.items()],
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qiskit Primitives V2 and ISA OpenQASM 3.0 hardware runner for OQ-008 & OQ-010"
    )
    parser.add_argument("--backend", choices=["statevector", "fake", "ibm"], default="statevector")
    parser.add_argument("--backend-name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--depth-qesim", type=int, default=2)
    parser.add_argument("--depth-hea", type=int, default=2)
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--export-isa-qasm3", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    summary = run_hardware(
        backend=args.backend,
        backend_name=args.backend_name,
        seed=args.seed,
        n=args.n,
        depth_qesim=args.depth_qesim,
        depth_hea=args.depth_hea,
        shots=args.shots,
        export_isa_qasm3=args.export_isa_qasm3,
        dry_run=args.dry_run,
        output_dir=args.output_dir,
    )
    print(
        f"Hardware runner [{summary['backend_mode']}] "
        f"(noise_mode={summary['simulation_noise_mode']}, executed={summary['executed']}, "
        f"submitted={summary['submitted']}, circuits={summary['circuit_count']}, "
        f"shots={summary['total_shot_budget']}, isa_qasm3={len(summary['exported_isa_qasm3_files'])})."
    )


if __name__ == "__main__":
    main()
