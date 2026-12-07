#!/usr/bin/env python3
"""Qiskit Primitives V2 and ISA OpenQASM 3.0 hardware runner for the M4 PoC simulation.

Supports:
  - ``--backend statevector``: local exact shot sampling via ``StatevectorSampler``
  - ``--backend fake``: local ISA transpilation and sampling via ``GenericBackendV2`` + ``BackendSamplerV2``
  - ``--backend ibm``: optional live IBM Quantum execution via ``qiskit-ibm-runtime`` ``SamplerV2``
    (reads credentials strictly from environment variables ``QISKIT_IBM_TOKEN`` /
    ``QISKIT_IBM_INSTANCE`` / ``QISKIT_IBM_CHANNEL`` or saved Qiskit Runtime config),
    plus offline ``--dry-run`` ISA transpilation, OpenQASM 3.0 export, and shot-budget reporting.

Only hardware-executable diagnostics (expectation values, parameter-shift gradients,
and compute-uncompute Loschmidt-echo QFI) are executed here; full density-matrix
information measures remain in ``run.py``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

SIM_DIR = Path(__file__).resolve().parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import run as sim  # noqa: E402


TWO_QUBIT_GATE_NAMES = frozenset({"cx", "cz", "ecr", "rxx", "rzx", "iswap", "swap"})


def _build_circuits(
    seed: int,
    n: int,
    depth: int,
) -> tuple[np.ndarray, dict[str, dict[str, Any]], list[tuple[str, Any]]]:
    """Construct measured logical circuits and NumPy exact references."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-math.pi, math.pi, size=n)

    p_a = sim.num_params_model_a(n, depth)
    p_b = sim.num_params_model_b(n, depth)
    theta_a = rng.uniform(-math.pi, math.pi, size=p_a)
    theta_b = rng.uniform(-math.pi, math.pi, size=p_b)

    specs: list[tuple[str, str, Any, np.ndarray]] = [
        ("ModelA_polyDLA", "model_a", sim.run_model_a_sv, theta_a),
        ("ModelB_HEA", "model_b", sim.run_model_b_sv, theta_b),
    ]

    refs: dict[str, dict[str, Any]] = {}
    circuits: list[tuple[str, Any]] = []

    for model_name, prefix, np_sv_fn, theta in specs:
        psi = np_sv_fn(x, theta, depth)
        th_plus = theta.copy()
        th_minus = theta.copy()
        th_pi = theta.copy()
        th_plus[0] += 0.5 * math.pi
        th_minus[0] -= 0.5 * math.pi
        th_pi[0] += math.pi

        psi_pi = np_sv_fn(x, th_pi, depth)
        overlap_np = float(abs(np.vdot(psi, psi_pi)) ** 2)

        obs_list = ("Z0",) if model_name == "ModelA_polyDLA" else ("Z0", "Zall", "Pi0")
        obs_exact = {obs: sim.expectation_sv(psi, obs, n) for obs in obs_list}
        grad_obs_list = ("Z0",) if model_name == "ModelA_polyDLA" else ("Z0", "Zall")
        grad_exact = {
            obs: sim.parameter_shift_grad_component(np_sv_fn, x, theta, depth, obs, 0)
            for obs in grad_obs_list
        }

        refs[model_name] = {
            "prefix": prefix,
            "num_params": int(len(theta)),
            "observables_exact": obs_exact,
            "grad0_exact": grad_exact,
            "loschmidt_overlap_exact": overlap_np,
            "qfi_diag0_exact": 1.0 - overlap_np,
        }

        qc_base = sim.build_qiskit_circuit(model_name, x, theta, depth, measure=True, barrier=True)
        qc_plus = sim.build_qiskit_circuit(model_name, x, th_plus, depth, measure=True, barrier=True)
        qc_minus = sim.build_qiskit_circuit(model_name, x, th_minus, depth, measure=True, barrier=True)
        qc_echo = sim.build_qiskit_loschmidt_echo_circuit(
            model_name, x, theta, depth, 0, shift=math.pi, measure=True
        )
        circuits.extend(
            [
                (f"{prefix}_base", qc_base),
                (f"{prefix}_shift_plus", qc_plus),
                (f"{prefix}_shift_minus", qc_minus),
                (f"{prefix}_echo", qc_echo),
            ]
        )

    return x, refs, circuits


def _resolve_ibm_backend(backend_name: str | None, n: int) -> tuple[Any, Any]:
    """Initialize QiskitRuntimeService from env/saved credentials and select backend."""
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
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=n)
    return service, backend


def _extract_counts(pub_result: Any) -> dict[str, int]:
    """Extract measurement counts from a Primitives V2 SamplerPubResult."""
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
    depth: int = 3,
    shots: int = 4096,
    export_isa_qasm3: bool = False,
    dry_run: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Transpile, optionally export ISA OpenQASM 3.0, and run Primitives V2 sampling."""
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

    _, refs, named_circuits = _build_circuits(seed=seed, n=n, depth=depth)
    export_isa = bool(export_isa_qasm3 or dry_run)

    # Resolve target backend for ISA transpilation and/or execution
    exec_backend: Any = None
    isa_target_label = f"GenericBackendV2(n={n})"
    resolved_backend_name = backend_name or backend

    if backend == "ibm":
        if dry_run:
            if qiskit_ibm_runtime_installed and (
                backend_name is not None or os.environ.get("QISKIT_IBM_TOKEN")
            ):
                _, exec_backend = _resolve_ibm_backend(backend_name, n)
                resolved_backend_name = getattr(exec_backend, "name", backend_name or "ibm_backend")
                isa_target_label = str(resolved_backend_name)
            else:
                exec_backend = GenericBackendV2(num_qubits=n, seed=seed)
                resolved_backend_name = backend_name or "ibm_offline_generic_target"
                isa_target_label = f"GenericBackendV2_offline_dry_run(n={n})"
        else:
            _, exec_backend = _resolve_ibm_backend(backend_name, n)
            resolved_backend_name = getattr(exec_backend, "name", backend_name or "ibm_backend")
            isa_target_label = str(resolved_backend_name)
    elif backend == "fake":
        exec_backend = GenericBackendV2(num_qubits=n, seed=seed)
        resolved_backend_name = f"GenericBackendV2(n={n})"
        isa_target_label = resolved_backend_name
    else:  # statevector
        exec_backend = GenericBackendV2(num_qubits=n, seed=seed)
        resolved_backend_name = "StatevectorSampler"
        isa_target_label = f"GenericBackendV2(n={n})"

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
            "logical_depth": int(qc_log.depth()),
            "isa_depth": int(qc_isa.depth()),
            "isa_two_qubit_gates": int(two_q),
            "isa_ops": ops_raw,
        }
        if export_isa:
            qasm_isa = sim.export_openqasm3(qc_isa, validate=True)
            qasm_path = hw_dir / f"{cname}_n{n}_d{depth}_isa.qasm"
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
    else:  # live ibm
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

    models_summary: dict[str, Any] = {}
    for model_name, ref in refs.items():
        prefix = ref["prefix"]
        obs_summary: dict[str, Any] = {}
        for obs, exact_val in ref["observables_exact"].items():
            entry: dict[str, Any] = {"numpy_exact": exact_val}
            if executed:
                sampled_val = sim.expectation_from_counts(counts_by_name[f"{prefix}_base"], obs, n)
                entry["sampled_estimate"] = sampled_val
                entry["abs_err"] = abs(sampled_val - exact_val)
            else:
                entry["sampled_estimate"] = None
            obs_summary[obs] = entry

        grad_summary: dict[str, Any] = {}
        for obs, exact_grad in ref["grad0_exact"].items():
            g_entry: dict[str, Any] = {"numpy_exact": exact_grad}
            if executed:
                e_plus = sim.expectation_from_counts(counts_by_name[f"{prefix}_shift_plus"], obs, n)
                e_minus = sim.expectation_from_counts(counts_by_name[f"{prefix}_shift_minus"], obs, n)
                g_est = 0.5 * (e_plus - e_minus)
                g_entry["sampled_estimate"] = g_est
                g_entry["abs_err"] = abs(g_est - exact_grad)
            else:
                g_entry["sampled_estimate"] = None
            grad_summary[obs] = g_entry

        echo_entry: dict[str, Any] = {
            "overlap_numpy_exact": ref["loschmidt_overlap_exact"],
            "qfi_diag0_numpy_exact": ref["qfi_diag0_exact"],
        }
        if executed:
            p0_est = sim.expectation_from_counts(counts_by_name[f"{prefix}_echo"], "Pi0", n)
            qfi_est = 1.0 - p0_est
            echo_entry["overlap_sampled_estimate"] = p0_est
            echo_entry["qfi_diag0_sampled_estimate"] = qfi_est
            echo_entry["qfi_abs_err"] = abs(qfi_est - ref["qfi_diag0_exact"])
        else:
            echo_entry["overlap_sampled_estimate"] = None
            echo_entry["qfi_diag0_sampled_estimate"] = None

        models_summary[model_name] = {
            "num_params": ref["num_params"],
            "observables": obs_summary,
            "param_shift_grad_0": grad_summary,
            "loschmidt_echo": echo_entry,
        }

    summary_filename = (
        "hardware_summary_ibm_dry_run.json"
        if (backend == "ibm" and dry_run)
        else f"hardware_summary_{backend}.json"
    )
    summary_path = hw_dir / summary_filename

    summary = {
        "backend_mode": backend,
        "backend_name": resolved_backend_name,
        "isa_target": isa_target_label,
        "dry_run": bool(dry_run),
        "executed": executed,
        "submitted": submitted,
        "seed": seed,
        "n": n,
        "depth": depth,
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
        "models": models_summary,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qiskit Primitives V2 and ISA OpenQASM 3.0 hardware runner"
    )
    parser.add_argument(
        "--backend",
        choices=["statevector", "fake", "ibm"],
        default="statevector",
        help="Execution backend mode.",
    )
    parser.add_argument(
        "--backend-name",
        type=str,
        default=None,
        help="Optional IBM Quantum backend name when using live qiskit-ibm-runtime.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument(
        "--export-isa-qasm3",
        action="store_true",
        help="Export and validate ISA-transpiled OpenQASM 3.0 (.qasm) circuits.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Transpile, export ISA OpenQASM 3.0, and report shot budgets without running/submitting jobs.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    summary = run_hardware(
        backend=args.backend,
        backend_name=args.backend_name,
        seed=args.seed,
        n=args.n,
        depth=args.depth,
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
