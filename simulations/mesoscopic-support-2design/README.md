---
experiment: "mesoscopic-support-2design"
linked_research: "research/variational-models/mesoscopic-support-approx-2design.md"
status: draft
seed: 42
---

# Simulation: Mesoscopic Support and Approximate 2-Designs

## 1. Theoretical Claim Under Test

- **Linked Note** · [Mesoscopic Observable Support and Approximate 2-Designs in Brickwork Circuits](../../research/variational-models/mesoscopic-support-approx-2design.md)
- **Target claims** · Results 1–5 [DERIVED — UNVERIFIED], pending maintainer verification, connect two-copy moment defects, exact local-design variances, binary readout, and Pauli propagation. The finite-size surrogate criterion tests the registered mesoscopic-window question [OPEN HYPOTHESIS] in `OQ-013`, and the block ablation probes `OQ-012` and `OQ-014`. [Open-question registry](../../research/OPEN_QUESTIONS.md)
- **Purpose** · Check finite-circuit formulas and compare precision-matched work proxies on saved cases. The numerical scope is proof of concept. [Simulation conventions](../README.md)

---

## 2. Experimental Setup & Parameters

- **Reference sweep** · Independent Haar $\mathrm{SU}(4)$ blocks on $n=8,12,16$, with depths $\{2,\lceil\log_2 n\rceil,2\lceil\log_2 n\rceil\}$. For each size, sweep unique $k$ in $\{1,2,\lceil\log_2 n\rceil,n/2,n\}$. The alternating open line uses a boundary interval or evenly spaced sites including both endpoints for $k>1$. The grid cycles the four orientation–parity matchings on $2\times4$, $3\times4$, or $4\times4$, using farthest-first Manhattan supports starting at site 0 with lower site index breaking ties.
- **Input and metrics** · Encode each input with product $R_Y(x_i)$ rotations, with independent angles uniform on $[-\pi,\pi]$. Each sweep row has eight circuits and eight shared inputs. The readout is the expectation of $O_S=\prod_{j\in S}Z_j$. The inserted $R_X$ at site 0 follows the first $\lfloor L_{\mathrm{depth}}/2\rfloor$ layers, and the gradient is evaluated at zero angle with a tangent state. Circuit variance is computed per input with `ddof=1` and averaged over inputs. Data variance is computed per circuit with `ddof=0` and averaged over circuits. Shannon MI uses nats and an empirical uniform input panel with Bernoulli output probability $(1+f)/2$. The fair-bit divergence is a separate diagnostic.
- **Block ablation** · On $n=6,8,10$ line circuits at the locked depth, independently replace each block of the layer immediately before the probe or of the last layer with probability $q\in\{0,0.1,0.5,1\}$. The replacement is one CX and $\ell=1,2,3,4$ local Euler $R_Z R_Y R_Z$ gates in the fixed order of pre-CX site 0, post-CX site 1, pre-CX site 1, post-CX site 0 as $\ell$ increases. Compare $k\in\{1,\lceil\log_2 n\rceil,n\}$. Inputs, Haar reference gates and mixture uniforms are paired across intervention arms. Count only perturbed-layer blocks in the backward cone when applying tolerance budgets.
- **Classical comparisons** · The exact reduced-statevector run uses the same circuit and inputs as the full statevector reference. Gatewise Pauli propagation uses the first reference circuit per seed at the locked depth, with cutoffs $k$ and $\min(k+1,n)$, deduplicated. Measure MSE against the exact readouts on the eight inputs, with a zero-function baseline and an extension budget of 2,000,000 per circuit. The separately fitted classification probe uses $m_{\rm train}=m_{\rm test}=128$ and label $Y=\mathbf{1}_{\{\cos x_0+0.5\cos x_1>0\}}$. Frozen PQC features, random Fourier features, and a width-two MLP have $2n+5$ fitted parameters and share the split within each cell. The frozen PQC uses expectation features from two circuits and a logistic head. All heads use L-BFGS-B on regularized logistic loss, with coefficient $0.01$ and an unpenalized output intercept.
- **Seeds** · The base seed is `42`. The full sweeps use `42..44` via coordinate-derived NumPy `SeedSequence` streams. Moment and Qiskit diagnostic streams use the base seed, and the Qiskit transpiler receives that seed modulo $2^{32}$. The quick determinism test uses only seed `42` and writes into pytest temporary directories. $M_{\mathrm{shots}}$ denotes shots per setting in the theoretical note. This experiment evaluates exact probabilities and expectations.

---

## 3. Dependencies & Reproducibility

- **Full classical sweep** · `/usr/local/bin/python3` is Python 3.15.2 with NumPy 2.5.4, SciPy 1.18.1 and Matplotlib 3.11.2 in the checked environment. Matplotlib uses the Agg backend. The program caps configured BLAS/OpenMP thread counts at one. The test runner uses pytest 9.2.0.
- **Qiskit cross-check** · `.venv/bin/python` is Python 3.11.18 with NumPy 2.4.6, Qiskit 2.6.2, `openqasm3` 1.0.2 and `qiskit-qasm3-import` 0.6.0. The saved JSON records the NumPy and Qiskit versions.
- **Execution scope** · The parity expectation and parameter-shift gradients can be measured on prepared circuits. The available verification path runs Qiskit `Statevector` and exports logical `u`/`cx` OpenQASM 3.0, parses it, imports it through Qiskit, and compares statevectors up to global phase. The frame potentials, Choi and square-Gram bounds, ideal moments, work proxies, classifier fits and probability-based diagnostics are classical calculations. This directory contains a local verifier and logical exports. QPU, ISA and Primitives V2 execution are outside the saved experiment.
- **Reproduction commands** · Run from the repository root. The first two commands target the existing `results/` directory by default. Append `--output-dir` with a fresh directory for an independent replay.

  ```bash
  /usr/local/bin/python3 simulations/mesoscopic-support-2design/run.py
  .venv/bin/python simulations/mesoscopic-support-2design/run.py --verify-qiskit
  /usr/local/bin/python3 -m pytest simulations/mesoscopic-support-2design/test_sim.py -v
  ```

The documentation check used `PYTHONDONTWRITEBYTECODE=1` and disabled pytest's cache provider to keep the worktree clear of test-generated caches. Python 3.15.2 reported **10 passed, 1 skipped**. Its Qiskit case skips because that interpreter has no Qiskit installation. The standalone verification in `.venv` passed on all three cases in a temporary directory. All three QASM files matched the saved exports byte for byte. The only saved JSON difference was the six-qubit gradient error, which was saved as `0.0` and measured `1.3877787807814457e-17` on replay, below the verifier's `1e-10` threshold.

| Saved artifact | Contents |
| --- | --- |
| [support_sweep.csv](results/support_sweep.csv) | 405 rows with circuit and input variances, binary MI, support masks and exact local/global design controls |
| [approximate_sweep.csv](results/approximate_sweep.csv) | 864 rows of paired approximate-block readout and gradient measurements |
| [approximation_checks.csv](results/approximation_checks.csv) | 864 rows of tolerance checks, exact references and sampled paired raw moment changes |
| [block_moments.csv](results/block_moments.csv) | 16 rows of exact and empirical frame diagnostics, diamond brackets, Choi-relative and square-Gram factors |
| [global_frame_potentials.csv](results/global_frame_potentials.csv) | 8 empirical full-register Haar and brickwork frame estimates |
| [weingarten_spectrum.csv](results/weingarten_spectrum.csv) | 3 Haar projector multiplicity and fixed-space action checks |
| [classical_surrogates.csv](results/classical_surrogates.csv) | 243 rows with cone width, exact and Pauli work, cap status and achieved MSE |
| [classification.csv](results/classification.csv) | 81 rows with fitted-parameter counts, train/test Brier, accuracy and information |
| [summary_metrics.json](results/summary_metrics.json) | Seeds, row counts, aggregate checks and all locked falsification trials |
| [phase_diagram.png](results/phase_diagram.png) | Exact gradient and readout variances at $n=16,L_{\mathrm{depth}}=8$ and exact block defects across mixture probabilities |
| [qiskit_verification.json](results/qiskit_verification.json) | Three saved independent circuit checks and environment metadata |
| [verify_line_contiguous.qasm](results/verify_line_contiguous.qasm) | Logical OpenQASM 3.0 circuit for $n=4$, Haar line case |
| [verify_grid_scattered.qasm](results/verify_grid_scattered.qasm) | Logical OpenQASM 3.0 circuit for $n=4$, one-Euler grid case |
| [verify_line_strided.qasm](results/verify_line_strided.qasm) | Logical OpenQASM 3.0 circuit for $n=6$, four-Euler line case |

---

## 4. Expected Theoretical Scaling vs. Observed Output

- **[DERIVED — UNVERIFIED] Theoretical prediction, pending maintainer verification.** Result 2 gives polynomial exact contraction for a contiguous line support at logarithmic depth and allows wider cones for scattered supports. Result 3 gives additive half-margin and square-Gram product bounds, and Result 4 bounds centered one-shot input information by $v_U/2$ and $(\ln 2)v_U$. Result 5 gives an average gatewise truncation error for the exact local-design ensemble. [Linked derivations](../../research/variational-models/mesoscopic-support-approx-2design.md#4-theoretical-results--derivations)
- **Observed output.** Exact contraction's maximum absolute error was `1.7208456881689926e-15`. Of 243 surrogate rows, 108 exceeded the extension budget. At the locked depth and mesoscopic $k$, the exact support moments, cone sizes and sampled input MI were as follows. The sample columns average the three saved seed rows.

| $n$ | Depth | Geometry | $k$ | $w$ | $B_{\mathrm{cone}}$ | Exact $F_H$ | Exact $G_H$ | Sample circuit $\operatorname{Var}(f)$ | Sample circuit $\operatorname{Var}(g)$ | Sample data variance | Sample input MI (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 6 | line_contiguous | 3 | 8 | 15 | 0.02688215 | 0.01425763 | 0.028581154 | 0.021225961 | 0.024976437 | 0.012708229 |
| 8 | 6 | line_strided | 3 | 8 | 19 | 0.0035196978 | 0.0017863574 | 0.0034370248 | 0.0019929254 | 0.0030769143 | 0.0015428242 |
| 8 | 6 | grid_scattered | 3 | 8 | 17 | 0.0041281245 | 0.0014713374 | 0.0027931255 | 0.0015692687 | 0.0026586163 | 0.0013315636 |
| 12 | 8 | line_contiguous | 4 | 12 | 32 | 0.0048856917 | 0.0023797455 | 0.0054905005 | 0.0025909454 | 0.0054596827 | 0.0027411271 |
| 12 | 8 | line_strided | 4 | 12 | 41 | 0.00023287926 | 0.00011068047 | 0.00025458796 | 8.5888177e-05 | 0.00022184813 | 0.00011094276 |
| 12 | 8 | grid_scattered | 4 | 12 | 32 | 0.00027246186 | 0.00012169819 | 0.00033763416 | 0.00013290347 | 0.00030441273 | 0.00015223848 |
| 16 | 8 | line_contiguous | 4 | 12 | 32 | 0.0048856917 | 0.0023797455 | 0.0048885927 | 0.0022366705 | 0.0040927955 | 0.0020522228 |
| 16 | 8 | line_strided | 4 | 16 | 53 | 1.5911353e-05 | 7.6055012e-06 | 1.9578451e-05 | 6.9217464e-06 | 1.8684761e-05 | 9.3425119e-06 |
| 16 | 8 | grid_scattered | 4 | 16 | 42 | 2.8303751e-05 | 1.1358768e-05 | 2.5967343e-05 | 1.0043007e-05 | 2.1393668e-05 | 1.0697009e-05 |

The three numerical action checks in `weingarten_spectrum.csv` report zero error on the invariant span. The empirical four-qubit brickwork frame potential at depths 2, 4 and 8 was `2.747067133741755`, `2.163674004572766` and `1.969767756060746`, compared with the saved four-qubit Haar estimate `2.006840096828835`. At $q=0.1$ and $\ell=4$, the saved exact defect was `0.0023902893066406073`, the diamond bracket was `[0.02277343749999989, 0.04999999999999986]`, and the relative errors were `0.0999999999999999` in Choi order and `0.274999999999998` in square-Gram order. Among 648 nonzero-mixture rows, 108 met the additive gradient half-margin, all with zero active imperfect blocks. Another metric, the square factor-of-two check, passed 141 rows, including 33 with active perturbations. The linked note reports all position and probability groupings. [Block and ablation tables](../../research/variational-models/mesoscopic-support-approx-2design.md#frame-potential-and-spectral-controls)

### Locked falsification threshold

At $k=\lceil\log_2 n\rceil$ and $L_{\mathrm{depth}}=2\lceil\log_2 n\rceil$, a candidate cutoff must complete for all three seeds and have mean MSE $\le0.05$. The script chooses the passing cutoff with the smallest maximum extension count. A cell beats exact if this count is strictly below the exact gate-work proxy $4B_{\rm cone}2^w$. Triggering the finite-size criterion additionally requires that both geometries pass all three cells and that their $\log_2$ work growth is slower than exact on both adjacent size intervals.

| $n$ | Geometry | $k$ | Cutoff | Max extensions | Exact work | Mean PP MSE | Mean zero MSE | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | line_strided | 3 | 3 | 168405 | 19456 | 0.002422814188300314 | 0.0024505257724821766 | Selected, work exceeds exact |
| 8 | line_strided | 3 | 4 | 1016205 | 19456 | 0.0025386106989647565 | 0.0024505257724821766 | MSE ≤ 0.05, higher work |
| 8 | grid_scattered | 3 | 3 | 161250 | 17408 | 0.0031280892088351602 | 0.002935586704339702 | Selected, work exceeds exact |
| 8 | grid_scattered | 3 | 4 | 920355 | 17408 | 0.003090037680517159 | 0.002935586704339702 | MSE ≤ 0.05, higher work |
| 12 | line_strided | 4 | 4 | 2151600 | 671744 | Unavailable | 0.0003518613064387045 | Budget exceeded |
| 12 | line_strided | 4 | 5 | 2628015 | 671744 | Unavailable | 0.0003518613064387045 | Budget exceeded |
| 12 | grid_scattered | 4 | 4 | 2125545 | 524288 | Unavailable | 0.0003810259902372961 | Budget exceeded |
| 12 | grid_scattered | 4 | 5 | 2670405 | 524288 | Unavailable | 0.0003810259902372961 | Budget exceeded |
| 16 | line_strided | 4 | 4 | 2026455 | 13893632 | Unavailable | 0.000015567959059081715 | Budget exceeded |
| 16 | line_strided | 4 | 5 | 2566860 | 13893632 | Unavailable | 0.000015567959059081715 | Budget exceeded |
| 16 | grid_scattered | 4 | 4 | 2020695 | 11010048 | Unavailable | 0.000013690487264142114 | Budget exceeded |
| 16 | grid_scattered | 4 | 5 | 2553540 | 11010048 | Unavailable | 0.000013690487264142114 | Budget exceeded |

The saved finite-size trigger is `false`. Both selected $n=8$ trials exceed the exact-work proxy. The line-strided trial at cutoff 3 is the only completed trial that beats its matched zero-predictor MSE. All $n=12,16$ locked trials exhausted the budget, so there are zero finite growth comparisons. The six zero-predictor MSEs are already within tolerance. Every MSE and extension count above is from the saved summary. “Unavailable” indicates an incomplete all-seed trial. Asymptotic subexponential scaling remains undetermined.

### Classification and circuit controls

All 81 fits converged. These are arithmetic means across geometries and seeds at each $n$ from `classification.csv`. Brier risk uses the fitted probability, and Bernoulli accuracy is the exact expected accuracy of a randomized bit drawn at that probability.

| $n$ | Model | Fitted parameters | Test Brier | Threshold accuracy | Bernoulli accuracy | Input MI (nats) | Label MI (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | frozen_pqc | 21 | 0.21932178 | 0.67100694 | 0.62522214 | 0.2148867 | 0.038691653 |
| 8 | rff | 21 | 0.076970498 | 0.89756944 | 0.81488665 | 0.34371938 | 0.22845742 |
| 8 | mlp | 21 | 0.02595179 | 0.97395833 | 0.92092757 | 0.49817251 | 0.41558281 |
| 12 | frozen_pqc | 29 | 0.22507164 | 0.66927083 | 0.62926601 | 0.24069799 | 0.039797825 |
| 12 | rff | 29 | 0.098299046 | 0.86631944 | 0.78768959 | 0.33016358 | 0.19792973 |
| 12 | mlp | 29 | 0.026399981 | 0.96788194 | 0.92015641 | 0.50082662 | 0.41473913 |
| 16 | frozen_pqc | 37 | 0.2349379 | 0.65538194 | 0.6369023 | 0.28773998 | 0.044752343 |
| 16 | rff | 37 | 0.086022034 | 0.88020833 | 0.82052993 | 0.38831551 | 0.23021049 |
| 16 | mlp | 37 | 0.040816058 | 0.93923611 | 0.89952922 | 0.48059721 | 0.36827174 |

The three saved Qiskit cases at seed 42 have these maximum absolute errors over each indicated comparison.

| $n$ | Geometry | Euler gates | State error | Expectation error | Gradient error | QASM3 state error |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | line_contiguous | 0 | 1.3668035872266426e-16 | 9.020562075079397e-17 | 5.551115123125783e-17 | 9.80915185026648e-16 |
| 4 | grid_scattered | 1 | 1.1102230246251565e-16 | 2.7755575615628914e-17 | 8.326672684688674e-17 | 7.099407485460599e-16 |
| 6 | line_strided | 4 | 1.1775693440128314e-16 | 1.6653345369377348e-16 | 0 | 1.69732076915748e-15 |

---

## 5. Caveats & Scope Boundaries

- The 1D-strided and grid-scattered tests cover one fixed support-selection rule per geometry and three finite sizes. The smallest full grid is $2\times4$ and the largest is $4\times4$.
- The PP counter counts attempted candidate extensions before truncating and merging. A final budget check can overshoot by one batch. Exact work counts dense multiply-accumulates in retained gates. Neither proxy includes the full cost of sorting, encoding, input preparation, or memory traffic.
- The absolute MSE target is loose relative to the saved readout variance. The probe and readout can concentrate near the global Haar values even when a particular surrogate reaches its budget. The saved comparison leaves signal-relative precision and asymptotic hardness unresolved.
- Circuit and data variance, threshold accuracy and randomized single-bit accuracy refer to different measurements or averages. The classification experiment uses synthetic labels and noiseless expectation features for the frozen PQC head. Its accuracy and Brier risk are calculated directly from probability outputs. The eight-input MI figures are empirical, and the off-diagonal frame estimate can lie below two.
- The analytic moments use exact independent two-qubit designs and a full first matching. The imperfect-block sweep changes an entire layer, with different numbers of active blocks at different positions. Approximate channel rank and support, input centering, and probe reachability enter the linked bounds separately.

---

## References

- [Linked Proposal 2 research note](../../research/variational-models/mesoscopic-support-approx-2design.md)
- `dankert2009exact` — Christoph Dankert, Richard Cleve, Joseph Emerson, and Etera Livine (2009). *Exact and approximate unitary 2-designs and their application to fidelity estimation*. Physical Review A 80, 012304. [DOI](https://doi.org/10.1103/PhysRevA.80.012304)
- `angrisani2025classically` — Armando Angrisani, Alexander Schmidhuber, Manuel S. Rudolph, M. Cerezo, Zoë Holmes, and Hsin-Yuan Huang (2025). *Classically estimating observables of noiseless quantum circuits*. Physical Review Letters 135, 170602. [DOI](https://doi.org/10.1103/PhysRevLett.135.170602)
- [Central bibliography](../../bibliography/references.bib)

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation follows [NOTATION.md](../../NOTATION.md).
- [x] Finite-size limits and pending maintainer verification are identified above.
