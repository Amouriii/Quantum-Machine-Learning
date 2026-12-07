---
experiment: "qesim-coherent-memory-audit"
linked_research: "research/OPEN_QUESTIONS.md"
status: draft
seed: 42
---

# Simulation of coherent-memory witnesses in QESIM

## 1. Theoretical Claim Under Test

- [OQ-008 and OQ-010 in the open questions registry](../../research/OPEN_QUESTIONS.md) are open conjectures. OQ-008 asks whether coherent quantum memory retains a sample-complexity advantage for quantum data even when circuit dynamics are efficiently simulable given state-dependent inputs. This experiment compares fixed two-copy and single-copy protocols with equal state-copy budgets.
- OQ-010 asks about single-input, multi-copy readout with unknown circuit dynamics. The experiment tests two-copy SWAP on identical copies of a pure encoded state, with a mixed-purity control. See [§4.5 of the trade-off note](../../research/frameworks/concentration-generalization-trainability-tradeoff.md) and the [manuscript's executable audit and method citations](../../manuscripts/qml-trilemma-sok/main.tex).

## 2. Experimental Setup and Parameters

- Seed **42** initializes the NumPy and Python random generators and the local circuit samplers.
- **OQ-008** uses $n \in \{2,4,6\}$ qubits, copy budgets $N_{\mathrm{copies}} \in \{4,16,64,256\}$ and 200 balanced trials per variant and grid point. The oracle presents either $\rho_0=I/d$ or $\rho_1=(I+sP)/d$, where $d=2^n$, $s\in\{-1,1\}$ and $P$ is a hidden nonidentity Pauli. The variants are raw Pauli, known depth-2 QESIM evolution with uncomputation, and evolved Majorana-subspace data with single-copy shadow estimates fed into inverse adjoint evolution. Each Bell shot consumes two copies. Each local Pauli or global Clifford shot consumes one.
- **Shadow variance** uses **1000 shots per measurement protocol at each system size**, evaluating Pauli weights $w=1,\ldots,n$ on the maximally mixed state.
- **OQ-010** uses 24 inputs per ensemble, 12 hardware-efficient ansatz draws of depth $2n$ at each size, and six Haar draws at each of $n=2,4$. The sampled check uses **32 SWAP shots for each of four inputs per draw**. Information is reported in nats.
- **Gate-level witnesses** use **4096 shots per sampled circuit**. The hardware runner's saved reports use $n=4$ and depth 2 for both ansätze, with an $n=2$ purified mixed-state control. Each backend mode records five circuits and 20,480 shots.

## 3. Dependencies and Reproducibility

The saved outputs report Python 3.11.18, NumPy 2.4.6, Qiskit 2.6.2, and openqasm3 1.0.2. The verification environment uses qiskit-qasm3-import 0.6.0 for round trips, Qiskit Aer 0.18.4 for noisy simulation, and pytest 9.2.0 for tests. Matplotlib is optional for the plot. The optional qiskit-ibm-runtime package was absent in the saved hardware runs.

Run these commands from the repository root.

~~~bash
.venv/bin/python simulations/qesim-coherent-memory-audit/run.py
.venv/bin/python simulations/qesim-coherent-memory-audit/run_hardware.py
.venv/bin/python -m pytest simulations/qesim-coherent-memory-audit/test_sim.py -v
~~~

These commands reproduce the combined sweep and Qiskit report, run noisy Aer with ISA exports, and verify with a temporary Matplotlib cache.

~~~bash
.venv/bin/python simulations/qesim-coherent-memory-audit/run.py --verify-qiskit --export-qasm3
.venv/bin/python simulations/qesim-coherent-memory-audit/run_hardware.py --backend fake --export-isa-qasm3
MPLCONFIGDIR=/tmp/mpl-cache .venv/bin/python -m pytest simulations/qesim-coherent-memory-audit/test_sim.py -v
~~~

[run.py](run.py) runs the classical density-matrix and statevector sweeps, with optional Qiskit and OpenQASM 3.0 verification. [run_hardware.py](run_hardware.py) runs gate-level witnesses through Qiskit Primitives V2 and supports ISA OpenQASM 3.0 export. The saved default run used the noiseless StatevectorSampler. The saved fake run sampled transpiled circuits with noisy Aer on a synthetic nine-qubit GenericBackendV2. Both reports record executed=true and submitted=false.

The saved outputs are linked below.

- [results/summary_metrics.json](results/summary_metrics.json)
- [results/oq008_separation_witness.csv](results/oq008_separation_witness.csv), [results/oq008_shadow_variance_scaling.csv](results/oq008_shadow_variance_scaling.csv), and [results/oq010_swap_invariance.csv](results/oq010_swap_invariance.csv)
- [results/qiskit_verification.json](results/qiskit_verification.json) and its nine logical exports under [results/qasm3/](results/qasm3/)
- [results/hardware/hardware_summary_statevector.json](results/hardware/hardware_summary_statevector.json), [results/hardware/hardware_metrics_statevector.csv](results/hardware/hardware_metrics_statevector.csv), [results/hardware/hardware_summary_fake.json](results/hardware/hardware_summary_fake.json), and [results/hardware/hardware_metrics_fake.csv](results/hardware/hardware_metrics_fake.csv). The fake summary lists five ISA exports under [results/hardware/](results/hardware/).
- [results/qesim_coherent_memory_audit.png](results/qesim_coherent_memory_audit.png), verified as a 2700 × 792 PNG. If Matplotlib is unavailable, the sweep warns that it is skipping figure generation at this path and still writes the numeric outputs.

## 4. Expected Theoretical Scaling and Observed Output

### OQ-008 separation witness

The Bell decision uses a maximum squared-Pauli score threshold of **0.999**. The finite-grid falsification check in [test_sim.py](test_sim.py) fails if any variant exceeds **0.05** Bell classification error at $n=6$, $N_{\mathrm{copies}}=64$. The saved full-run maximum over all sizes and variants at 64 copies is **0.0**. The following exact values come from the separation CSV and the summary.

| Variant at $n=6$ | Bell error at 4 / 16 / 64 / 256 copies | Local Pauli Bayes / score error at 64 | Global Clifford Bayes / score error at 64 | Local / global score AUC at 64 | Mean max Bell score under $H_0$ / $H_1$ at 64 |
| --- | --- | --- | --- | --- | --- |
| Raw Pauli | 0.5 / 0.5 / 0.0 / 0.0 | 0.405 / 0.525 | 0.465 / 0.51 | 0.434 / 0.4858 | 0.616875 / 1.0 |
| QESIM evolved | 0.5 / 0.5 / 0.0 / 0.0 | 0.47 / 0.495 | 0.48 / 0.475 | 0.50815 / 0.52275 | 0.62 / 1.0 |
| Majorana subspace | 0.5 / 0.115 / 0.0 / 0.0 | 0.47 / 0.455 | 0.52 / 0.495 | 0.5695 / 0.5 | 0.399375 / 1.0 |

The first tested budget at $n=6$ where all variants met the 0.05 target was 64 copies. The proposed 32-copy cap remains unresolved because 32 was outside the sweep grid. The separation CSV contains all 36 cells.

### Shadow variance scaling

For the maximally mixed state, the comparison values are $3^w$ for local Pauli shadows, $2^n+1$ for global Clifford shadows, and $1.0$ for the theoretical per-pair Bell squared-Pauli estimator variance. These are reference values for the variance diagnostic. The sweep supplies no pass/fail tolerance for the empirical variances.

| $n$ | $w$ | Local empirical / theory | Global empirical / theory |
| ---: | ---: | --- | --- |
| 2 | 1 | 3.077424000000001 / 3.0 | 5.393599999999999 / 5.0 |
| 2 | 2 | 9.959031 / 9.0 | 5.335599999999999 / 5.0 |
| 4 | 1 | 3.373911 / 3.0 | 17.246363999999993 / 17.0 |
| 4 | 2 | 9.632439000000002 / 9.0 | 17.916844 / 17.0 |
| 4 | 3 | 27.690336000000002 / 27.0 | 14.738710999999999 / 17.0 |
| 4 | 4 | 111.21551099999999 / 81.0 | 19.072844 / 17.0 |
| 6 | 1 | 3.068559 / 3.0 | 67.58309999999996 / 65.0 |
| 6 | 2 | 9.476918999999999 / 9.0 | 80.16937500000002 / 65.0 |
| 6 | 3 | 30.591756000000004 / 27.0 | 29.536974999999995 / 65.0 |
| 6 | 4 | 91.74902399999998 / 81.0 | 71.786975 / 65.0 |
| 6 | 5 | 235.251216 / 243.0 | 59.08240000000002 / 65.0 |
| 6 | 6 | 530.9095590000005 / 729.0 | 92.88240000000003 / 65.0 |

### OQ-010 SWAP invariance

For identical copies of a pure input, the SWAP expectation is its purity, so the predicted expectation is 1 and the outcome mutual information is zero. The pure SWAP deviation and mutual information must each be **at most 1e-12** in the tests. The test also requires evolved pre-measurement collision information above **0.1 nats** and mixed-control SWAP information above **0.01 nats**. Every sampled mean in the saved CSV is 1.0. The exact means are 1.0 except for the $n=6$ HEA mean of 1.0000000000000002.

| $n$ | Ensemble | Max pure deviation from 1 | Pure SWAP MI (nats) | Encoded / evolved collision information (nats) | Mixed-control SWAP MI (nats) |
| ---: | --- | --- | --- | --- | --- |
| 2 | HEA | 1.7763568394002505e-15 | 2.6367796834847463e-16 | 1.313431959363533 / 1.3134319593635329 | 0.14073146987783045 |
| 2 | Haar | 1.7763568394002505e-15 | 9.251858538542989e-18 | 1.313431959363533 / 1.313431959363533 | 0.14073146987783036 |
| 4 | HEA | 3.774758283725532e-15 | 2.296357303292772e-16 | 2.3553662651269107 / 2.3553662651269107 | 0.1836630089544625 |
| 4 | Haar | 1.887379141862766e-15 | 2.821816854255605e-16 | 2.3553662651269107 / 2.3553662651269107 | 0.18366300895446266 |
| 6 | HEA | 4.218847493575595e-15 | 1.1102230246251564e-16 | 2.8875028706260997 / 2.8875028706261 | 0.19505216108090928 |

### Qiskit and OpenQASM cross-check

The saved 4096-shot report records passed=true. The verifier raises on absolute discrepancies of **1e-12 or greater** for checked exact expectations, probability distributions, statevector round trips and deterministic shot witnesses. The sampled Bell target and same-input SWAP are both 1.0 at each size. The $n=2$ purified mixed-state Bell absolute difference is 0.0. That control was run only at $n=2$. The distinct-input SWAP samples are finite-shot estimates.

| $n$ | Bell probability max difference | Bell round-trip max difference | SWAP round-trip max difference | Distinct SWAP NumPy / Qiskit exact | Exact difference | Distinct SWAP sampled |
| ---: | --- | --- | --- | --- | --- | --- |
| 2 | 2.220446049250313e-16 | 1.509620118835668e-15 | 0.0 | 0.6699254756903235 / 0.6699254756903237 | 2.220446049250313e-16 | 0.666015625 |
| 4 | 8.326672684688674e-17 | 2.1939006033951294e-15 | 0.0 | 8.691874848662331e-07 / 8.691874855415449e-07 | 6.753118402750679e-16 | 0.0126953125 |

### Gate-level hardware-runner witnesses

Both summaries give the same circuit sizes and ISA counts. The test uses an $n=2$, 1024-shot smoke check and requires absolute error **at most 1e-12** for the QESIM Bell and same-input SWAP witnesses in noiseless modes and **at most 0.25** in noisy Aer. The saved $n=4$ reports are the 4096-shot configurations below.

| Witness | Qubits / logical depth / ISA depth / ISA two-qubit gates | NumPy exact | Statevector estimate / absolute error | Noisy Aer estimate / absolute error |
| --- | --- | --- | --- | --- |
| Raw Bell | 8 / 6 / 8 / 4 | 0.9999999999999987 | 1.0 / 1.3322676295501878e-15 | 0.95703125 / 0.04296874999999867 |
| QESIM Bell | 8 / 20 / 8 / 4 | 0.9999999999999987 | 1.0 / 1.3322676295501878e-15 | 0.943359375 / 0.05664062499999867 |
| Purified mixed Bell | 6 / 8 / 13 / 6 | 1.0 | 1.0 / 0.0 | 0.95654296875 / 0.04345703125 |
| Same-input SWAP | 9 / 15 / 65 / 48 | 1.0 | 1.0 / 0.0 | 0.81103515625 / 0.18896484375 |
| Distinct-input SWAP | 9 / 15 / 65 / 48 | 0.1476017261735056 | 0.162109375 / 0.014507648826494413 | 0.1357421875 / 0.011859538673505587 |

## 5. Caveats and Scope Boundaries

The OQ-008 comparison concerns the implemented learners on a finite synthetic grid. It leaves asymptotic sample complexity and optimal single-copy performance open. The Majorana direct matching Bayes rule is a heuristic on the evolved data. The OQ-010 witness establishes numerical agreement for the specific two-copy SWAP readout. Other POVMs and $k_{\mathrm{mem}}>2$ remain outside the tested scope. The mixed-purity control varies the input spectrum, and the distinct-input gate-level SWAP measures an overlap. The saved hardware-runner evidence comes from local simulators on a synthetic target.

## References

- [Open questions registry](../../research/OPEN_QUESTIONS.md), OQ-008 and OQ-010, for the conjectures and their primary references.
- [SoK manuscript](../../manuscripts/qml-trilemma-sok/main.tex), section “Executable Quantum-Data QESIM Audit,” for method derivations and citation anchors. Full bibliographic metadata are in the [repository bibliography](../../bibliography/references.bib).
- [Repository notation](../../NOTATION.md) and [simulation conventions](../README.md).

## Pre-Submission Checklist

- The witness addresses the repository's QML research scope.
- The tables trace to the saved machine-readable reports, with thresholds traced to the simulation and tests.
- The finite-grid evidence and open conjectures are identified separately.
