---
experiment: "spectral-fim-benchmark"
linked_research: "research/foundations/spectral-fim-memorization-benchmark.md"
status: draft
seed: 42
---

<!-- Instantiated from templates/simulation-readme.md with relative paths updated from ../ to ../../ -->

# Simulation: Spectral FIM Benchmark Separating Generalization, Memorization & Trajectory Surrogates

## 1. Theoretical Claim Under Test

- **Linked Note:** [`research/foundations/spectral-fim-memorization-benchmark.md`](../../research/foundations/spectral-fim-memorization-benchmark.md) (`OQ-004` and `OQ-005`; cross-linked to `OQ-003`, preserving [`ESC-004`](../../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md) `status: blocked` on `tradeoff.md`).
- **Target Claim / Conjecture:** Empirically tests `[DERIVED — UNVERIFIED]` **Proposition 1**, **Proposition 2**, and pre-registered **Open Hypotheses 1–2** across $n \in \{4, 6, 8\}$ qubits (plus an $n = 10$ CFIM-only spot check):
  1. **Proposition 1 (`OQ-004`):** Exact binary-POVM CFIM–QFIM Loewner monotonicity $0 \preceq \hat{\mathcal{I}}_1(\boldsymbol{\theta}) \preceq \hat{\mathcal{I}}_Q(\boldsymbol{\theta})$, sample-rank ceiling $\operatorname{rank}(\hat{\mathcal{I}}_1(\boldsymbol{\theta})) \le \min(p, m)$, normalized effective rank $r_{\mathrm{eff}}(\hat{\mathcal{I}}_1) \le \min(p, m)/p$, truncated condition ratio $\lambda_1 / \lambda_r$ ($\lambda_r \ge 10^{-6}\lambda_1$), and Fisher extraction ratio $\operatorname{Tr}[\hat{\mathcal{I}}_1]/\operatorname{Tr}[\hat{\mathcal{I}}_Q]$.
  2. **Pre-Registered Memorization vs. Generalization Discriminator (`OQ-004`):** Evaluates whether CFIM/QFIM spectral diagnostics, embedding Gram conditioning $\lambda_{\min}(W_{\mathrm{enc}})$ (`gilfuster2024understanding`), and empirical Gaussian perturbation sensitivity (`rodriguezgrasa2026pac`) achieve $\mathrm{ROC\text{-}AUC} \ge 0.85$ on loss-matched ($\mathrm{train\_det\_acc} \ge 0.90$) checkpoints separating structured tasks (`Task1_Fourier`, `Task3_QuadraticManifold`) from 100% Rademacher memorization (`Task2_RandomLabel`).
  3. **Trajectory Classical Surrogates (`OQ-005`):** Evaluates weight-$k$ truncated Pauli propagation ($k \in \{2, 3, 4\}$) along Adam trajectories $t \in \{0, 10, 25, 50\}$ for `ModelB_HEA` ($Z_0$) and `DataReuploading_3L` ($Z_0$) against pre-registered drift thresholds ($\mathrm{RMSE}_{\mathrm{PP}}^{(k)}(t) > 0.10$ falsification vs. $\le 0.05$ stability), alongside end-to-end classical baselines (`g-sim`, `PQC-RFF`, `RBF-SVM`, and parameter-matched `MLP`).
- **Purpose:** Small-$n$ empirical benchmark, spectral diagnostic evaluation, and falsification search ([`simulations/README.md`](../README.md)). Numerical agreement or falsification at $n \le 10$ provides empirical evidence only and does not prove asymptotic theorems.

---

## 2. Experimental Setup & Parameters

All symbols follow [`NOTATION.md`](../../NOTATION.md) and §2 of [`research/foundations/spectral-fim-memorization-benchmark.md`](../../research/foundations/spectral-fim-memorization-benchmark.md). Mutual informations $I(X; \hat{Y}_{\boldsymbol{\theta}})$ and losses are reported in **nats ($\ln$)**.

- **Circuits ($n \in \{4, 6, 8\}$, parameter count $p \le 96$):**
  1. `ModelA_polyDLA`: $V(\mathbf{x}) = \bigotimes_{j=0}^{n-1} R_Y(x_j)$ followed by $L_{\mathrm{depth}} = 4$ layers of $R_Z$ and nearest-neighbor $R_{XX}$ ($p = (2n-1)\cdot 4 \in \{28, 44, 60\}$), $O = Z_0$.
  2. `ModelB_HEA`: $V(\mathbf{x}) = \bigotimes_{j=0}^{n-1} R_Y(x_j)$ followed by $L_{\mathrm{depth}} = 4$ layers of $R_Y$, $R_Z$, and brickwall + ring $\mathrm{CZ}$ ($p = 2n \cdot 4 \in \{32, 48, 64\}$), $O \in \{Z_0, Z^{\otimes n}\}$.
  3. `DataReuploading_3L`: $L_{\mathrm{enc}} = 3$ alternating layers of encoding $V(\mathbf{x}) = \bigotimes_{j=0}^{n-1} R_Y(x_j)$ and 1 HEA layer ($R_Y, R_Z$, brickwall + ring $\mathrm{CZ}$; $p = 2n \cdot 3 \in \{24, 36, 48\}$), $O = Z_0$.
- **Locked Tasks ($\mathbf{x} \sim \operatorname{Unif}[-\pi, \pi]^n$, $m_{\mathrm{train}} \in \{16, 32, 64\}$ plus $m_{\mathrm{train}} = 128$ at $n \in \{4, 6\}$, $m_{\mathrm{test}} = 256$):**
  - `Task1_Fourier`: $y(\mathbf{x}) = \operatorname{sign}(\cos x_0 - \sin x_0 \sin x_1)$.
  - `Task2_RandomLabel`: Identical $\mathbf{x}_i$ embeddings as `Task1_Fourier` with 100% i.i.d. Rademacher $y_i \in \{-1, +1\}$ (logging $\lambda_{\min}(W_{\mathrm{enc}})$), plus a 50% label-flip noise control (`Task2_Flip50`).
  - `Task3_QuadraticManifold`: $y(\mathbf{x}) = \operatorname{sign}(\|\mathbf{x}\|_2^2 - n \pi^2 / 3)$ on $[-\pi, \pi]^n$.
- **Optimization & Checkpoints:** $50$ Adam steps with temperature-scaled logistic BCE loss ($\tau = 5.0$, $\ell(f, y) = \ln(1 + e^{-\tau y f})$) tuned so structured and random-label runs reach high training accuracy while preserving interiority $|f_{\boldsymbol{\theta}}(\mathbf{x}_i)| < 1$. Full $p \times p$ CFIM & QFIM checkpoints at $t \in \{0, 25, 50\}$ (plus `n=10` CFIM-only spot check, $M_{\mathrm{shots}} = 100$ finite-shot parameter-shift comparison, and `K_MC = 16` Gaussian perturbation sensitivity at $t = 50$ with $\sigma_{\mathrm{pert}} = 0.10$).
- **Trajectory Pauli Propagation & Classical Baselines:** Weight-$k$ truncated Pauli propagation ($k \in \{2, 3, 4\}$) at $t \in \{0, 10, 25, 50\}$ for `ModelB_HEA` ($Z_0$) and `DataReuploading_3L` ($Z_0$), plus end-to-end `g-sim` (`ModelA_polyDLA`), `PQC-RFF` (`M_RFF = 512`, uniform and low-weight $\mathbf{w}$-reweighted), `RBF-SVM` (3-fold CV over $C$ and $\gamma$), and parameter-matched `MLP`.
- **Fixed random seeds:** `42..56` (`15` seeds; `--quick` runs `42..44`).

---

## 3. Dependencies & Reproducibility

- **Minimal Runtime Dependencies:**
  - `/usr/local/bin/python3` (`Python 3.15.2`, `numpy 2.5.4`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `pytest 9.2.0`). Set `MPLCONFIGDIR=/tmp/mpl-cache` when plotting.
  - Optional Qiskit cross-verification (`.venv/bin/python`, `Python 3.11.18`, `qiskit 2.6.2`, `openqasm3 1.0.2`, `numpy 2.4.6`) via `--verify-qiskit --qiskit-only`.
- **Hardware-Executable vs. Classical-Only Scope:**
  - **Classical-Only (`run.py`):** Full $p \times p$ QFIM/CFIM eigenspectra, prefix/suffix ket derivatives, trajectory Pauli propagation, `g-sim`, `PQC-RFF`, `RBF-SVM`, and `MLP` sweeps across 15 seeds.
  - **Qiskit Statevector / OpenQASM 3.0 Cross-Verification (`run.py --verify-qiskit --qiskit-only`):** Verifies `ModelA_polyDLA`, `ModelB_HEA`, and `DataReuploading_3L` circuit expectations against Qiskit `Statevector` and validated `OPENQASM 3.0;` round-trips.
- **Exact Reproduction Commands (from repository root):**
  ```bash
  # Quick sanity sweep (3 seeds)
  MPLCONFIGDIR=/tmp/mpl-cache /usr/local/bin/python3 simulations/spectral-fim-benchmark/run.py --quick

  # Full 15-seed benchmark (seeds 42..56)
  MPLCONFIGDIR=/tmp/mpl-cache /usr/local/bin/python3 simulations/spectral-fim-benchmark/run.py

  # Optional Qiskit + OpenQASM 3.0 circuit cross-verification
  .venv/bin/python simulations/spectral-fim-benchmark/run.py --verify-qiskit --qiskit-only --seed 42

  # Verification test suite
  /usr/local/bin/python3 -m pytest simulations/spectral-fim-benchmark/test_sim.py -v
  ```

---

## 4. Expected Theoretical Scaling vs. Observed Output

- **Theoretical Prediction:** Proposition 1 predicts $0 \preceq \hat{\mathcal{I}}_1(\boldsymbol{\theta}) \preceq \hat{\mathcal{I}}_Q(\boldsymbol{\theta})$, $\operatorname{rank}(\hat{\mathcal{I}}_1(\boldsymbol{\theta})) \le \min(p, m)$, $r_{\mathrm{eff}}(\hat{\mathcal{I}}_1) \le \min(p, m)/p$, and $\eta_F \in [0, 1]$ on every interior checkpoint. Pre-registered criteria test whether standalone CFIM spectra separate benign generalization from random-label memorization (`ROC-AUC >= 0.85` on $\ge 90\%$ train-accuracy runs, `OQ-004`) and whether weight-$k$ Pauli propagation preserves trajectory accuracy ($\mathrm{RMSE} \le 0.05$ vs. $> 0.10$ drift, `OQ-005`).
The saved full run used seeds `42..56` with `quick: false` and took **4245.18 s** (stored as `4245.175` seconds). The CSV row counts exclude headers. File sizes are in bytes. [Run summary](results/summary_metrics.json)

| Artifact | Data rows | Bytes |
| --- | ---: | ---: |
| [`fim_trajectory_checkpoints.csv`](results/fim_trajectory_checkpoints.csv) | 7,920 | 4,870,052 |
| [`n10_cfim_spot_check.csv`](results/n10_cfim_spot_check.csv) | 40 | 20,107 |
| [`finite_shot_comparison.csv`](results/finite_shot_comparison.csv) | 720 | 372,742 |
| [`pauli_prop_trajectory.csv`](results/pauli_prop_trajectory.csv) | 5,400 | 768,729 |
| [`classical_baselines.csv`](results/classical_baselines.csv) | 2,475 | 176,722 |
| [`roc_auc_summary.csv`](results/roc_auc_summary.csv) | 476 | 55,955 |

The [run summary](results/summary_metrics.json) is 7,596 bytes, the [benchmark figure](results/spectral_fim_benchmark.png) is 400,457 bytes, and the separate seed-42 [Qiskit report](results/qiskit_verification.json) is 1,100 bytes. The [OpenQASM 3 exports](results/qasm3/) contain three circuits.

- **Proposition 1 numerical checks.** All 7,920 exact checkpoints satisfied the numerical PSD and rank checks. The smallest eigenvalue of $\hat{\mathcal{I}}_Q-\hat{\mathcal{I}}_1$ was `-1.0773091269739595e-15`.
- **`OQ-004`.** With 923 structured-task and 262 random-label checkpoints, the best pooled standalone CFIM ROC-AUC was `0.7026332983219339`. The model/readout best was `0.7821371451419432` for `ModelB_HEA/Z0`. Both failed the 0.85 threshold. The fine-stratum best was `0.9448275862068966` for `ModelB_HEA/Z0_n6_m32`, so the all-resolutions falsification condition was unmet. Pooled auxiliary `povm_acc` reached `0.8892592194387701`.
- **`OQ-005`.** Mean RMSE exceeded 0.10 at both trained checkpoints for `ModelB_HEA` at $k=2,3$ and `DataReuploading_3L` at $k=2$. Re-uploading at $k=3$ stayed in the intermediate regime, ending at `0.09909965933182364`. Both $k=4$ series met the mean stability threshold of 0.05 at every checkpoint, ending at `0.04753296414106312` and `0.01897651237107698`, respectively. Individual $k=4$ `ModelB_HEA` runs still crossed 0.10.
- **Classical baselines.** `g_sim_ModelA` matched exact Model A train and test accuracy on all 495 paired rows and led mean Fourier test accuracy at `0.9584517045454546`. `PQC_RFF_LowWeight` led mean quadratic test accuracy at `0.7479403409090909`. All five baselines had mean random-label test accuracy near 0.5.
- **Ten-qubit and finite-shot checks.** All 40 CFIM-only spot-check rows respected the rank ceiling of 32. Across 720 matched pairs, mean training accuracy was `0.9106987847222222` at infinite shots and `0.7556640625` at 100 shots. Mean test accuracy was `0.6267578125` and `0.6153211805555555`, respectively.
- **Qiskit and OpenQASM 3.** All three seed-42 circuit checks passed. The largest statevector and round-trip absolute errors were `2.558937633260452e-16` and `2.474608423806412e-15`, respectively.

See [§6 of the research note](../../research/foundations/spectral-fim-memorization-benchmark.md#6-supporting-simulations) for the per-checkpoint, per-task and per-circuit tables.

---

## 5. Caveats & Scope Boundaries

- **Small-$n$ Empirical Scope:** Validated on $n \in \{4, 6, 8\}$ (and $n = 10$ CFIM spot check); empirical separations or falsifications do not establish asymptotic $n \to \infty$ theorems.
- **Parameter-Perturbation vs. PTM-Space PAC-Bayes (`ESC-004`):** Empirical perturbation metrics (`pert_rmse`, `pert_risk_delta`, `pert_acc_drop`) apply isotropic Gaussian perturbations $\boldsymbol{\delta} \sim \mathcal{N}(\mathbf{0}, \sigma_{\mathrm{pert}}^2 I_p)$ to circuit angles as a tractable proxy for PTM/channel sensitivity (`rodriguezgrasa2026pac`).
- **Binary-POVM Boundary Guard:** CFIM denominators apply a `1e-12` floor on $1 - f_{\boldsymbol{\theta}}(\mathbf{x}_i)^2$ to guard numerical saturation.

---

## References

- Linked note: [`research/foundations/spectral-fim-memorization-benchmark.md`](../../research/foundations/spectral-fim-memorization-benchmark.md)
- Verified bibliography: [`bibliography/references.bib`](../../bibliography/references.bib) (`gilfuster2024understanding`, `kwon2026universal`, `rodriguezgrasa2026pac`, `wang2025tight`, `jerbi2023quantum`, `schuld2021effect`, `sweke2025potential`, `goh2025lie`, `angrisani2025classically`, `rudolph2026pauli`).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Full-sweep results, CSV row counts and file sizes are recorded in §4. The linked draft flags both original propositions for maintainer verification.
