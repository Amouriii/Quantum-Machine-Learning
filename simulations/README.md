# Proof-of-Concept Simulations

Per [`AGENTS.md`](../AGENTS.md) §2, this repository is dedicated to **theoretical QML research**. Numerical simulations are permitted strictly as **proof-of-concept sanity checks, scaling experiments, or counterexample searches supporting theoretical findings**—not as production software engineering or benchmark suites.

---

## Directory Structure

Each numerical experiment must reside in its own subdirectory:

```text
simulations/
├── README.md
└── <experiment-slug>/
    ├── README.md          # Created from templates/simulation-readme.md
    ├── run.py             # Fast numerical simulation + Qiskit/OpenQASM 3 cross-verification
    ├── run_hardware.py    # Optional Qiskit Primitives V2 / ISA OpenQASM 3 hardware runner
    ├── test_sim.py        # Analytical, cross-verification, and CLI verification tests
    └── results/           # Small text/CSV/JSON/plot/QASM3 summaries only (no large binaries)
        ├── qasm3/         # Validated logical OpenQASM 3.0 (.qasm) exports
        └── hardware/      # ISA-transpiled OpenQASM 3.0 (.qasm) and hardware run summaries
```

---

## Mandatory Reproducibility & Scope Rules

1. **Theory-Linked:** Every experiment must reference the exact file and claim ID/tag (`[DERIVED — UNVERIFIED]`, `[CONJECTURE]`, etc.) in `research/` that it tests, using [`templates/simulation-readme.md`](../templates/simulation-readme.md).
2. **Preferred Stack — IBM Qiskit + OpenQASM 3:** Use **IBM Qiskit** (`qiskit[qasm3-import]`) and **OpenQASM 3** (`openqasm3`) as the standard circuit construction, transpilation, Primitives V2 execution, and hardware-portability stack for repository experiments. Lightweight vectorized NumPy/SciPy fast paths may be used for large exact statevector/density-matrix parameter sweeps, provided circuit constructions and expectation values are cross-verified to machine precision against Qiskit `Statevector` and validated OpenQASM 3.0 round-trips. Declare exact minimal dependencies inside `<experiment-slug>/README.md` without introducing repository-wide CI/CD or production SWE bloat.
3. **Deterministic Seeds:** Pin all pseudo-random number generator and backend simulator seeds explicitly and document the exact execution commands.
4. **Epistemic Discipline:** Numerical agreement at small system sizes ($n \le 12$ qubits, etc.) or finite-shot hardware runs provides **empirical evidence only**—it never converts a `[CONJECTURE]` into a proven theorem.
5. **Notation Consistency:** Use variable and observable names matching [`NOTATION.md`](../NOTATION.md) and the linked `research/` note.

---

## Hardware-Runnable Experiment Convention

Gate-based experiments should include a Qiskit Primitives V2 (`SamplerV2` / `EstimatorV2`) + ISA OpenQASM 3.0 execution path (`run_hardware.py`) alongside classical sweeps:

- **Local Verification & Dry-Runs:** Support local `statevector` (`StatevectorSampler`) and `fake` (`GenericBackendV2` + `BackendSamplerV2`) modes to verify ISA transpilation (native basis gates and coupling topology), shot budgets, and bitstring post-processing offline. Explicitly record whether noisy simulation (e.g., via optional `qiskit-aer`) is active vs. noiseless ISA simulation.
- **Portable OpenQASM 3.0 Export:** Export and validate logical and ISA-transpiled `OPENQASM 3.0;` circuits (via `qiskit.qasm3.dumps` and `openqasm3.parse`) so circuits can be executed portably on IBM Quantum as well as external QPU backends (AWS Braket, IonQ, Quantinuum, IQM, etc.).
- **Real IBM Quantum Execution:** Support optional `qiskit-ibm-runtime` (`QiskitRuntimeService`, `SamplerV2`) reading credentials strictly from saved Qiskit Runtime configuration or standard environment variables (`QISKIT_IBM_TOKEN`, optional `QISKIT_IBM_INSTANCE`, `QISKIT_IBM_CHANNEL`)—never commit or hardcode tokens. Always provide a `--dry-run` mode that transpiles, exports ISA OpenQASM 3.0, and logs circuit/shot budgets prior to submitting QPU jobs.
- **Hardware-Executable vs. Classical-Only Diagnostics:** Explicitly separate hardware-executable observables (expectation values, parameter-shift gradients, shot-noise SNR, single-shot POVM risk, compute-uncompute Loschmidt-echo QFI) from classical-only density-matrix diagnostics (such as exact collision mutual information $I_2^{\mathrm{coll}}(X:Q)$ or Petz-$D_2$ divergence).
