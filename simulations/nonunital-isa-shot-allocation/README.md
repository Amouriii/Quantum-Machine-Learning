---
experiment: "nonunital-isa-shot-allocation"
linked_research: "research/frameworks/nonunital-noise-isa-shot-allocation.md"
status: draft
seed: 42
---

# Simulation: Non-Unital Noise, ISA Compilation, and Sample-vs.-Shot Allocation

## 1. Theoretical Claim Under Test

- **Linked note** — [Non-Unital Noise, Transpilation Overhead, and Sample-vs.-Shot Allocation on Hardware-Compiled Quantum Classifiers](../../research/frameworks/nonunital-noise-isa-shot-allocation.md).
- **Target claims** — Proposition 1 and Theorem 1 [DERIVED — UNVERIFIED] give the local shift, second moment and input contraction. Theorem 2 [DERIVED — UNVERIFIED] quantifies depth and CX counts. Lemmas 1–2 [DERIVED — UNVERIFIED] specify the ensemble assumptions for suffix sufficiency and the scope of the twirled Lie baseline. Theorem 3 [DERIVED — UNVERIFIED] characterizes the integer minimum-variance allocation and the sample-size rank bound.
- **Purpose** — Check the channel and compilation calculations at small $n$, and test [Proposal 4](../../docs/research_proposals.md#proposal-4-non-unital-noise-transpilation-overhead-and-sample-vs-shot-allocation-on-hardware-compiled-quantum-classifiers)'s numerical predictions for the MI-loss crossover, four-layer truncation error, and equal-budget accuracy gap. See the [simulation conventions](../README.md).

---

## 2. Experimental Setup & Parameters

Use the quantum, depth, and sampling conventions in [NOTATION.md](../../NOTATION.md). Entropy and single-shot mutual information use $\ln$ and are reported in nats.

- **Sizes, circuits, and seeds** — $n\in\{4,6,8\}$ and seeds `42..51` inclusive. The main ring sweep compares three-block A3 and two-block A2 with open-chain $R_{XX}$ entanglers, plus three-block B3 with ring CZ entanglers. The seed-42 line control recompiles B3 at each width. Qiskit `GenericBackendV2` uses `CouplingMap.from_ring(n)` or `CouplingMap.from_line(n)`, basis `cx, rz, sx, x`, `noise_info=False`, identity initial layout, optimization level 0, and matched backend/transpiler seeds. The simulator measures the physical wire corresponding to logical wire 0 in the final layout.
- **Noise** — $T_1=150\,\mu\mathrm{s}$, $T_2=100\,\mu\mathrm{s}$, one-qubit gate time $60\,\mathrm{ns}$ and two-qubit gate time $300\,\mathrm{ns}$. Each nonvirtual gate is followed by amplitude damping and dephasing on participating wires. Each two-qubit gate is also followed by a pair depolarizing channel of mixture weight $0.01$. Virtual $R_Z$ has zero assigned duration. Readout flips independently with $p_{1\mid0}=0.01$, $p_{0\mid1}=0.03$. The local readout maps $\mu$ to $0.02+0.96\mu$. The all-zero effect after flips is the tensor product of $(1.02 I+0.96 Z)/2$ in the measurement basis.
- **Moment and truncation controls** — The local moment test uses $\gamma=0.16$, pair-independent one-qubit depolarizing weight $0.20$, phase-flip probability $0.13$, $\rho_0=\operatorname{diag}(0.83,0.17)$, and depths 0–24. The deterministic mean and the shared-sign two-copy moment are computed separately. The long circuit comparison at $n=6,8$ uses eight logical blocks from each of the A and B families, retaining and recompiling the final four. Both suffix variants start from the same angle-encoded input as the full circuit. The four-native-level results in `noise_compilation.csv` use a separate dependency-depth cut.
- **Training and test sets** — Seeded scalar inputs are drawn uniformly from $[-\pi,\pi)$, encoded by $R_Y(x)$ on wire 0 with the other wires in $|0\rangle$, and labeled $+1$ if $\cos x\ge0$ and $-1$ otherwise. Across configurations, the first $m$ examples of the seeded 32-example draw are used. The test set has 64 equally spaced bin midpoints in $[-\pi,\pi)$ and balanced labels. Adam updates only the two-parameter head, starting at $(0.37,-0.53)$ for 20 steps with step size 0.07. The head and input encoding are evaluated outside the noisy compiled backbone.
- **Readouts and budgets** — Local $Z_0$, the binary all-zero projector score $2\Pi_0-I_n$, and the local random-Pauli shadow estimator are compared using $m\in\{1,2,4,8,16,32\}$ and $M_{\mathrm{tot}}^{\mathrm{eval}}\in\{256,1024,4096\}$. The per-example, per-shift uniform shot count is $M_{\mathrm{shots}}=M_{\mathrm{tot}}^{\mathrm{eval}}/m$. The shot totals per run are 20,480, 81,920, and 327,680, from $2pT M_{\mathrm{tot}}^{\mathrm{eval}}$ with $p=2$, $T=20$. A shadow shot chooses $Z$ with probability $1/3$, returning three times its measured sign, or contributes zero. The oracle uses ideal variance information to reallocate the same coordinate budget for an SNR comparison. Training uses the uniform allocation.
- **Classical comparisons** — Full exact adjoint Pauli propagation, exact-noise and hybrid affine suffixes, and a logical A-only $\mathfrak{g}$-sim baseline with twirled gate noise. The two classical classifiers use matched $m$, an unpenalized intercept, and coefficient penalty 0.05. One uses $\{\cos x,\sin x\}$ and the other 24 random Fourier features with integer frequencies drawn from $-4,\ldots,4$ and uniform random phases. Held-out classification thresholds use zero.

---

## 3. Dependencies & Reproducibility

- **Runtime** — The checked repository environment is Python 3.11.18, NumPy 2.4.6, Qiskit 2.6.2, Qiskit Aer 0.18.4, `qiskit-qasm3-import` 0.6.0, and `openqasm3` 1.0.2, with pytest 9.2.0 for the test suite. Plots use Matplotlib. When Matplotlib is absent from `.venv`, `run.py` uses `/usr/local/bin/python3` in plot-only mode. The inspected fallback has Python 3.15.2 and Matplotlib 3.11.2. These versions describe the available reproduction environment.
- **Execution scope** — The target supplies the native ISA and coupling constraints. `AerSimulator(method="density_matrix")` independently evaluates explicitly appended noise channels and verifies the local NumPy Kraus implementation. The finite-shot training draws are binomial samples from precomputed expectations. The OpenQASM 3 logical and ISA exports contain the feature unitaries. A physical expectation or parameter-shift experiment would also need preparation, basis rotations, measurements, and transpilation to the selected backend. The exact moments, MI diagnostics and density references are classical calculations. The saved experiment uses neither a QPU nor a Primitives V2 invocation.
- **Exact commands** — Run from the repository root. The first command regenerates all full-run artifacts in the default `results/` directory unless an alternative `--output` is supplied. The test suite's CLI check uses temporary directories and quick mode.

  ```bash
  .venv/bin/python simulations/nonunital-isa-shot-allocation/run.py
  .venv/bin/python -m pytest simulations/nonunital-isa-shot-allocation/test_sim.py -v
  ```

**Saved artifacts**

| Artifact | Contents |
| :--- | :--- |
| [summary_metrics.json](results/summary_metrics.json) | Run settings, verification errors, summary metrics, and numerical criterion outcomes |
| [moments.csv](results/moments.csv) | 25 local-channel depth checks |
| [noise_compilation.csv](results/noise_compilation.csv) | 90 ring rows and three seed-42 line rows, with circuit sizes, MI ablations, and native suffix errors |
| [trailing.csv](results/trailing.csv) | 40 four-of-eight logical-layer comparisons, including four seed-42 density checks |
| [lie_sim.csv](results/lie_sim.csv) | 60 twirled logical Lie comparisons and differences from calibrated ISA predictions |
| [training.csv](results/training.csv) | 4,860 seed-level training, readout, budget, SNR and rank observations |
| [pareto.csv](results/pareto.csv) | 486 seed-averaged configurations with 166 nondominated flags |
| OpenQASM 3 exports, $n=4$, seed 42 | A3 ring [logical](results/4_A3_ring_logical.qasm) and [ISA](results/4_A3_ring_isa.qasm), A2 ring [logical](results/4_A2_ring_logical.qasm) and [ISA](results/4_A2_ring_isa.qasm), B3 ring [logical](results/4_B3_ring_logical.qasm) and [ISA](results/4_B3_ring_isa.qasm), B3 line [logical](results/4_B3_line_logical.qasm) and [ISA](results/4_B3_line_isa.qasm) |
| [nonunital_moments.png](results/nonunital_moments.png), [compilation_and_information.png](results/compilation_and_information.png), [shot_allocation_pareto.png](results/shot_allocation_pareto.png) | Moment check, depth/MI comparison and shot-allocation figures |

---

## 4. Expected Theoretical Scaling vs. Observed Output

**Local channel and ISA.** The deterministic scalar mean approaches $z_*=b/(1-a)$ and the shared-sign raw second moment approaches $b^2/(1-a^2)$. Observed limits are `0.39024390243902446` and `0.02987513128719804`, with maximum analytical-versus-Kraus error `8.326672684688674e-16`. At depth 24, the observed values are `0.3902633038727031` and `0.029875133385928676`. The maximum error across the saved verification cases is `3.5749765063406365e-14` (noisy Aer versus NumPy). The maxima for logical Statevector, noiseless Aer, Pauli versus Kraus, and the logical/ISA QASM round trips are `7.005190574351762e-16`, `3.7837450586160186e-15`, `8.43769498715119e-15`, `1.8149684782055937e-15`, and `1.0605390551611693e-15`, respectively. [Moment data](results/moments.csv) · [Summary metrics](results/summary_metrics.json)

| $n$ | Series | Logical depth / gates | ISA depth / gates / CX |
| ---: | :--- | :--- | :--- |
| 4 | A3 ring | 10 / 21 | 66 / 147 / 18 |
| 4 | A2 ring | 7 / 14 | 47 / 98 / 12 |
| 4 | B3 ring | 12 / 36 | 60 / 156 / 12 |
| 4 | B3 line | 12 / 36 | 90 / 174 / 30 |
| 6 | A3 ring | 12 / 33 | 84 / 243 / 30 |
| 6 | A2 ring | 9 / 22 | 65 / 162 / 20 |
| 6 | B3 ring | 12 / 54 | 60 / 234 / 18 |
| 6 | B3 line | 12 / 54 | 90 / 270 / 54 |
| 8 | A3 ring | 14 / 45 | 102 / 339 / 42 |
| 8 | A2 ring | 11 / 30 | 83 / 226 / 28 |
| 8 | B3 ring | 12 / 72 | 60 / 312 / 24 |
| 8 | B3 line | 12 / 72 | 98 / 366 / 78 |

**MI-loss criterion.** On the ring, compare mean per-seed relative losses $(I_{\mathrm{ideal}}-I_{\mathrm{combined}})/I_{\mathrm{ideal}}$ for A3 and B3. Proposal 4's test requires the A3 mean to exceed $1.4$ times B3. It fails at each $n$. A2 retains more mean combined MI than A3 at each width. A2 and B3 are 12-CX matched at $n=4$. [Noise and compilation data](results/noise_compilation.csv) · [Summary metrics](results/summary_metrics.json)

| $n$ | A3 relative loss | A2 relative loss | B3 relative loss | $>40\%$ excess |
| ---: | ---: | ---: | ---: | :--- |
| 4 | 0.25687202270799814 | 0.18380620511484919 | 0.24909342395892983 | Fail |
| 6 | 0.2711203396636173 | 0.20802165352798951 | 0.2322783070733664 | Fail |
| 8 | 0.2347477998596815 | 0.1996707645877536 | 0.2473286595191881 | Fail |

In the next table, each triple is ordered A3, A2, B3 and rounded to nine decimal places. Gate-only and readout-only losses each subtract the corresponding ablated MI from ideal MI, in nats. The two losses are measured independently.

| $n$ | Gate-only loss | Readout-only loss | Combined absolute loss |
| ---: | :--- | :--- | :--- |
| 4 | .016199555, .016204010, .041373761 | .007518549, .010963328, .022179278 | .022031511, .025612623, .058390011 |
| 6 | .031547260, .027031501, .028857735 | .013704076, .017152104, .015837519 | .041747615, .041010115, .041417840 |
| 8 | .027257757, .020075169, .038175929 | .012490424, .013510328, .021052611 | .036859796, .031508892, .054248702 |

**Suffix criterion and propagation baselines.** The model-specific test requires four retained logical layers to reach $\mathrm{RMSE}\le0.03$ for raw noisy $Z_0$ on the 64-point grid. Every case fails for both proxies. The maximum seed-42 full-reference density cross-check RMSE is `1.3505631439616008e-14`. The 60 twirled Lie evaluations have maximum error `0.0` against the exact logical Pauli propagation with the same twirl and mean RMSE `0.021027291624892815` against calibrated ISA expectations. The logarithmic-depth ensemble statement has separate hypotheses, given in the linked note. [Trailing data](results/trailing.csv) · [Lie simulation data](results/lie_sim.csv)

| $n$ | Suffix noise | Mean RMSE | Max RMSE | Cases $\le0.03$ |
| ---: | :--- | ---: | ---: | ---: |
| 6 | Exact configured noise | 0.29369419786283235 | 0.6747422688032585 | 0/20 |
| 6 | Hybrid affine proxy | 0.29336760320139843 | 0.6733821671398832 | 0/20 |
| 8 | Exact configured noise | 0.3059263045900415 | 0.594993052154429 | 0/20 |
| 8 | Hybrid affine proxy | 0.30548050323459214 | 0.5930759718182005 | 0/20 |

**Rank, accuracy, and allocation.** The largest rank at $m=1$ is 1, and 810/810 $m=2$ runs have full rank 2 at initialization. The baseline for the accuracy-gap test is $m=2$ minus $m=1$ held-out accuracy after averaging over seeds in each fixed $(n,\mathrm{model},M_{\mathrm{tot}}^{\mathrm{eval}},\mathrm{readout})$ group. The universal penalty of at least 10 percentage points fails for each readout. The selected splits maximize mean accuracy and then SNR on the finite grid with a smaller-$m$ tie-break. Gaps are in percentage points, rounded to six decimal places. [Training data](results/training.csv) · [Pareto data](results/pareto.csv) · [Summary metrics](results/summary_metrics.json)

| Readout | Mean gap | Minimum gap | Maximum gap | Best $(m,M_{\mathrm{shots}})$ at 256 / 1024 / 4096 |
| :--- | ---: | ---: | ---: | :--- |
| $Z_0$ | 11.313657 | 5.000000 | 17.187500 | (32, 8) / (32, 32) / (32, 128) |
| Projector | 0.098380 | −0.937500 | 0.937500 | (4, 64) / (4, 256) / (4, 1024) |
| Shadow | 11.168981 | 5.625000 | 18.906250 | (32, 8) / (32, 32) / (32, 128) |

Pareto flags optimize across architecture and budget separately within each qubit count and readout, minimizing ISA depth, CX and budget and maximizing accuracy and uniform SNR. Aggregate mean accuracies are `0.715817901234568` for the quantum head, `0.7940104166666669` for trigonometric logistic regression and `0.6666666666666669` for the RFF logistic model. The maximum oracle-minus-uniform SNR gain is `1.1374914492247505`. The finite-size sweep falsifies the specified MI, suffix and universal rank-to-accuracy thresholds under its assumptions. The observed rank ceiling and readout-specific budget selections remain as empirical results.

---

## 5. Caveats & Scope Boundaries

- The durations, relaxation constants and asymmetric readout probabilities are fixed inputs to a synthetic model. It omits idle decoherence, drift, crosstalk, and output-head gate noise. The line control uses one seed and one architecture.
- Logical blocks, native dependency layers, and elapsed gate time are distinct. An equal CX count at $n=4$ leaves other gate counts and dependency depth different. The four-logical-layer control at $n=6,8$ compares specific structured circuits under weak per-gate noise.
- The two-copy moment uses shared classical signs across replicas. The trajectory second moment, measured-outcome variance, and Fisher information concern distinct random variables. The SNR diagnostic averages conditional SNR over optimizer steps. Accuracy uses expected held-out scores at the final parameters and therefore isolates finite-shot training from finite-shot inference.
- The data are one-dimensional and the target is a cosine threshold. The matched-$m$ classifiers and exact overlaps let this experiment test the measurement and allocation mechanisms in isolation. No asymptotic claim or coherent-memory separation follows from the small grid.

---

## References

- [Linked research note and verified primary-source references](../../research/frameworks/nonunital-noise-isa-shot-allocation.md#references) for `angrisani2026simulating`, `rudolph2026pauli`, `goh2025lie`, `huang2020predicting`, and `sweke2025potential`. See [references.bib](../../bibliography/references.bib).
- [Simulation implementation](run.py), [test suite](test_sim.py), and [saved summary metrics](results/summary_metrics.json).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work supports theoretical research in Quantum Machine Learning.
- [x] All repository activities remain within research purposes.
- [x] External methods are tied to verified entries and primary-source anchors in the linked note.
- [x] Mathematical notation follows [NOTATION.md](../../NOTATION.md).
- [x] Empirical limitations and pending maintainer verification are identified in the linked note.
