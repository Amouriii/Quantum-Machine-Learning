---
experiment: "concentration-generalization-tradeoff"
linked_research: "research/frameworks/concentration-generalization-trainability-tradeoff.md"
status: draft
seed: 42
---

<!-- Instantiated from templates/simulation-readme.md with relative paths updated from ../ to ../../ -->

# Simulation: Concentration–Generalization–Trainability Trade-off

## 1. Theoretical Claim Under Test

- **Linked Note:** [`research/frameworks/concentration-generalization-trainability-tradeoff.md`](../../research/frameworks/concentration-generalization-trainability-tradeoff.md) (`OQ-003`)
- **Target Claim / Conjecture:** Empirically probes the first-principles `[DERIVED — UNVERIFIED]` results **Lemma 1**, **Proposition 2**, **Theorem 3**, **Theorem 4**, and **Theorem 5** across $n \in \{4, 6, 8\}$ qubits:
  1. Unitary invariance of pre-measurement order-$2$ Rényi mutual information $I_2^{\mathrm{coll}}(X:Q)$ under noiseless unitary evolution $U(\boldsymbol{\theta})$ (Lemma 1), contrasted with exponential collapse under depolarizing CPTP noise $\mathcal{E}_{p_{\mathrm{dep}}}$ and post-measurement POVM outcome registers $\hat{Y}_{\boldsymbol{\theta}}$ (Proposition 2).
  2. Divergence between polynomial-DLA models ($\mathfrak{so}(2n)$, $\dim = n(2n-1)$, $O = Z_0$) and exponential-DLA hardware-efficient ansätze ($\mathfrak{su}(2^n)$, $\dim = 4^n - 1$, $O \in \{Z_0, Z^{\otimes n}, \Pi_0\}$) in loss/gradient variance, inverse classical Fisher information $(\mathbb{E}_{\boldsymbol{\theta}}[[\mathcal{I}_1(\boldsymbol{\theta} \mid \mathbf{x})]_{\mathrm{mid},\mathrm{mid}}])^{-1}$ (middle-layer parameter $\theta_{\mathrm{mid}}$), and finite-shot gradient SNR (Theorem 4).
  3. Empirical risk gaps, single-shot utility, and readout mutual information at small system sizes. The risk-gap statistic uses the simulation’s squared loss and reports the total gap. Theorems 3 and 5 state centered-gap bounds under their respective loss and concentration assumptions.
- **Purpose:** Proof-of-concept numerical sanity check and small-$n$ scaling verification ([`simulations/README.md`](../README.md)). Numerical agreement at $n \in \{4, 6, 8\}$ provides empirical corroboration only and never constitutes mathematical proof.

---

## 2. Experimental Setup & Parameters

All symbols and logarithm bases follow [`NOTATION.md`](../../NOTATION.md) and §2 of [`research/frameworks/concentration-generalization-trainability-tradeoff.md`](../../research/frameworks/concentration-generalization-trainability-tradeoff.md). All mutual-information and divergence values are reported in **nats ($\ln$)**.

- **Data embedding:** $\mathbf{x} \sim \operatorname{Unif}[-\pi, \pi]^n$, $V(\mathbf{x}) = \bigotimes_{j=0}^{n-1} R_Y(x_j)|0\rangle^{\otimes n}$.
- **Model A (Polynomial-DLA, $\mathfrak{g}_A \cong \mathfrak{so}(2n)$):** $L_{\mathrm{depth}}$ layers of $\prod_{j=0}^{n-1} R_Z(\theta_{l,j})$ followed by $\prod_{j=0}^{n-2} R_{XX}(\phi_{l,j})$ ($p_A = (2n - 1)L_{\mathrm{depth}}$ parameters), measured with local $O = Z_0$.
- **Model B (Exponential-DLA HEA, $\mathfrak{g}_B = \mathfrak{su}(2^n)$):** $L_{\mathrm{depth}}$ layers of $\prod_{j=0}^{n-1} R_Z(\phi_{l,j}) R_Y(\theta_{l,j})$ followed by brickwall + ring $\mathrm{CZ}$ entanglement ($p_B = 2n L_{\mathrm{depth}}$ parameters), measured with $O \in \{Z_0, Z^{\otimes n}, \Pi_0 = |0\rangle\langle 0|^{\otimes n}\}$.
- **Experiments swept (`n in {4, 6, 8}`):**
  1. **Exp 1 (`results/concentration_vs_depth_n.csv`):** $L_{\mathrm{depth}} \in \{1, 2, 4, 8, 12\}$, $48$ parameter draws $\times$ $6$ inputs, comparing $\mathbb{E}_{\mathbf{x}}[\operatorname{Var}_{\boldsymbol{\theta}}[\langle O \rangle]]$, $\mathbb{E}_{\mathbf{x}}[\operatorname{Var}_{\boldsymbol{\theta}}[\partial_{\theta_{\mathrm{mid}}} \langle O \rangle]]$ (`var_grad_mid`, qubit-$0$ parameter $\theta_{\mathrm{mid}}$ of middle layer $l_{\mathrm{mid}} = \lfloor L_{\mathrm{depth}}/2 \rfloor$), and exact Haar $2$-design variance $\frac{d\operatorname{Tr}[O^2] - (\operatorname{Tr}[O])^2}{d^2(d+1)}$.
  2. **Exp 2 (`results/mutual_info_and_noise.csv`):** $L_{\mathrm{depth}} = 6$, single-qubit depolarizing rates $p_{\mathrm{dep}} \in \{0.0, 0.05, 0.15, 0.30\}$ ($K = 16$ inputs for $n \in \{4, 6\}$, $K = 6$ for $n = 8$), recording pre-measurement $I_2^{\mathrm{coll}}(X:Q)$, $D_2^{\mathrm{Petz}}(\rho'_{XQ} \| \rho_X \otimes I_n/2^n)$, $D_2^{\mathrm{Petz}}(\rho'_{XQ} \| \rho_X \otimes \bar{\rho}')$, and post-measurement $I(X;\hat{Y}_{\boldsymbol{\theta}})$, $I_2^{\chi^2}(X;\hat{Y}_{\boldsymbol{\theta}})$.
  3. **Exp 3 (`results/fisher_and_shot_snr.csv`):** $L_{\mathrm{depth}} = 2n$, $48$ parameter draws, $M_{\mathrm{shots}} \in \{10, 10^2, 10^3, 10^4, 10^5\}$, computing exact pure-state QFIM $[\mathcal{I}_Q(\boldsymbol{\theta} \mid \mathbf{x})]_{\mathrm{mid},\mathrm{mid}}$ (`qfi_mid`), binary-POVM CFIM $[\mathcal{I}_1(\boldsymbol{\theta} \mid \mathbf{x})]_{\mathrm{mid},\mathrm{mid}}$ (`cfi_mid`), $(\mathbb{E}_{\boldsymbol{\theta}}[[\mathcal{I}_1(\boldsymbol{\theta} \mid \mathbf{x})]_{\mathrm{mid},\mathrm{mid}}])^{-1}$ (`inv_mean_cfi_mid`) on a single fixed input $\mathbf{x}$ and middle-layer parameter $\theta_{\mathrm{mid}}$ ($l_{\mathrm{mid}} = L_{\mathrm{depth}}/2 = n$), and analytical vs. binomial parameter-shift gradient SNR ($32$ trials).
  4. **Exp 4 (`results/generalization_tradeoff.csv`):** Finite-shot parameter-shift Adam training ($12$ steps, minibatch $4$) on $y(\mathbf{x}) = \operatorname{sign}(\cos x_0 - \sin x_0 \sin x_1)$ across $(n, m, M_{\mathrm{shots}}) \in \{(6,16,10), (6,32,50), (6,64,200), (6,128,1000), (4,64,100), (8,64,100)\}$ comparing Model A ($L_{\mathrm{depth}}=3, Z_0$) vs. Model B ($L_{\mathrm{depth}}=\min(2n, 8), Z^{\otimes n}$) on $m_{\mathrm{test}} = 400$ i.i.d. test samples, recording both exact single-shot randomized binary-POVM risk/utility (`povm_risk_01`, `povm_acc`, `delta_util_povm`, `pinsker_mi_bound`) and infinite-shot deterministic threshold accuracy (`det_threshold_acc`, `util_adv_det`).
- **Fixed random seed:** `42` (`np.random.default_rng(42)`).

---

## 3. Dependencies & Reproducibility

- **Minimal Runtime Dependencies:**
  - **Qiskit / OpenQASM 3 runtime (`.venv/bin/python` / `uv run python`, `Python >=3.11` via `pyproject.toml`):** `Python 3.11.18` with `qiskit 2.6.2` (`qiskit[qasm3-import]>=2.6.2`), `openqasm3 1.0.2`, `qiskit-qasm3-import 0.6.0`, `numpy 2.4.6`, `scipy 1.17.1`. Optional `qiskit-ibm-runtime` enables live IBM Quantum QPU execution (`--backend ibm` without `--dry-run`); `qiskit-aer` is not installed in `.venv`, so `GenericBackendV2` (`--backend fake`) executes noiseless ISA simulation via `BasicSimulator`. Because `matplotlib` is absent from `.venv`, `generate_figure()` catches `ImportError` gracefully with a warning to `stderr` and skips PNG plotting while preserving all CSVs, `summary_metrics.json`, `qiskit_verification.json`, and `qasm3/` exports cleanly (use `/usr/local/bin/python3` for PNG figure generation).
  - **Classical plotting & test runner (`/usr/local/bin/python3`):** `Python 3.15.2` with `numpy 2.5.4`, `scipy 1.18.1`, `matplotlib 3.11.2`, `pytest 9.2.0` (`run.py` imports `matplotlib` lazily with the `Agg` backend; set `MPLCONFIGDIR` to a writable temp directory if `~/.matplotlib` is non-writable).
- **Hardware-Executable vs. Classical-Only Scope:**
  - **Hardware-Executable (`run_hardware.py`, `run.py --verify-qiskit`):** Gate-based Qiskit Primitives V2 (`StatevectorSampler`, `BackendSamplerV2`, optional `qiskit_ibm_runtime.SamplerV2`) and portable OpenQASM 3.0 / ISA OpenQASM 3.0 execution of observable expectations ($Z_0, Z^{\otimes n}, \Pi_0$), finite-shot parameter-shift gradients ($\partial_{\theta_0} \langle O \rangle$), and compute-uncompute Loschmidt-echo diagonal QFI ($1 - |\langle\psi(\boldsymbol{\theta})|\psi(\boldsymbol{\theta} + \pi\mathbf{e}_0)\rangle|^2$).
  - **Classical-Only (`run.py`):** Vectorized NumPy/SciPy density-matrix and multi-initialization sweeps across $n \in \{4, 6, 8\}$ for $I_2^{\mathrm{coll}}(X:Q)$, Petz-$D_2$ divergences, depolarizing CPTP channels $\mathcal{E}_{p_{\mathrm{dep}}}$, full-ensemble Haar $2$-design variances, CFIM/QFIM sweeps, and parameter-shift training trajectories.
- **Exact Reproduction & Verification Commands (from repository root):**
  ```bash
  # 1. Canonical NumPy 2.5.4 sweep + PNG figure (produces committed results/*.csv, summary_metrics.json, and PNG)
  MPLTMP="$(mktemp -d)" && MPLCONFIGDIR="$MPLTMP" /usr/local/bin/python3 simulations/concentration-generalization-tradeoff/run.py --seed 42 && rm -rf "$MPLTMP"

  # 2. Canonical Qiskit Statevector + OpenQASM 3.0 cross-verification & export (updates qiskit_verification.json & qasm3/ without overwriting NumPy 2.5.4 CSVs)
  uv run python simulations/concentration-generalization-tradeoff/run.py --verify-qiskit --export-qasm3 --qiskit-only --seed 42

  # 3. Combined .venv NumPy 2.4.6 + Qiskit verification sweep scoped to a temporary --output-dir (does not overwrite committed results/)
  uv run python simulations/concentration-generalization-tradeoff/run.py --verify-qiskit --export-qasm3 --seed 42 --output-dir /tmp/qml_venv_verify

  # 4. Hardware-runnable Qiskit Primitives V2 + ISA OpenQASM 3.0 (statevector / fake / IBM dry-run)
  uv run python simulations/concentration-generalization-tradeoff/run_hardware.py --backend statevector --seed 42
  uv run python simulations/concentration-generalization-tradeoff/run_hardware.py --backend fake --export-isa-qasm3 --seed 42
  QISKIT_IBM_TOKEN=... uv run python simulations/concentration-generalization-tradeoff/run_hardware.py --backend ibm --dry-run --seed 42

  # 5. Full verification test suite (15 tests; resolves .venv/bin/python for Qiskit/OpenQASM 3 tests)
  uv run pytest -v simulations/concentration-generalization-tradeoff/test_sim.py
  ```
- **Observed Wall Time:** `41.67 s` (`elapsed_seconds: 41.668`, including Matplotlib font-cache build) for full `run.py --seed 42` and `106.77 s` for `uv run pytest -v` (`15` passing tests).
- **Test Suite:** `15` passing tests in `simulations/concentration-generalization-tradeoff/test_sim.py` covering Haar $2$-design variance, depolarizing contraction, density-matrix PSD/unit-trace invariants, Lemma 1 unitary invariance vs. Proposition 2 collapse, QFIM $\ge$ CFIM + unbiased POVM sampling, prefix-cached parameter-shift gradients, Exp 4 Pinsker bounds, deterministic seeding, end-to-end CLI output, Qiskit `Statevector` / `SparsePauliOp` / `StatevectorSampler` / OpenQASM 3.0 round-trips, odd-$n$ ($n=5$) endianness, `run_hardware.py` (`statevector`, `fake`, `ibm --dry-run`), `--qiskit-only` without `--export-qasm3`, combined `--quick` NumPy+Qiskit CLI, and graceful `matplotlib` `ImportError` fallback.
- **Generated Artifacts:**
  - `results/concentration_vs_depth_n.csv`, `results/mutual_info_and_noise.csv`, `results/fisher_and_shot_snr.csv`, `results/generalization_tradeoff.csv`, `results/summary_metrics.json`, `results/concentration_generalization_tradeoff.png`
  - `results/qiskit_verification.json` and `results/qasm3/` (`6` validated logical, measured, and Loschmidt-echo `OPENQASM 3.0;` files)
  - `results/hardware/` (`hardware_summary_{statevector,fake,ibm_dry_run}.json` and `8` ISA-transpiled `*_isa.qasm` files)

---

## 4. Expected Theoretical Scaling vs. Observed Output

- **Theoretical Prediction:**
  - Compare the two specific circuit families and observables for variance, diagonal Fisher information, and shot SNR. The Fisher diagnostic is the reciprocal of an averaged diagonal entry. An inverse-matrix estimation rate or an architecture-wide scaling law requires additional hypotheses.
  - Pre-measurement $I_2^{\mathrm{coll}}(X:Q)$ is strictly invariant under noiseless $U_A, U_B$, collapsing only under CPTP noise $\mathcal{E}_{p_{\mathrm{dep}}}$ or post-measurement POVM registration $\hat{Y}_{\boldsymbol{\theta}}$.
  - Concentrating Model B ($Z^{\otimes n}$) exhibits small empirical-vs.-true risk gaps $|R - \hat{R}_S|$ alongside random-guessing test accuracy ($\sim 50\%$) and vanishing $I(X;\hat{Y}_{\boldsymbol{\theta}})$.
- **Observed Numerical Output (`--seed 42`, `results/summary_metrics.json`, `results/concentration_generalization_tradeoff.png`):**
  - **Exp 1 ($L_{\mathrm{depth}}=12$):** Model A $\mathbb{E}_{\mathbf{x}}[\operatorname{Var}_{\boldsymbol{\theta}}[\partial_{\theta_{\mathrm{mid}}} f]]$ (`var_grad_mid`) stays $\approx 0.0584, 0.0675, 0.0617$ at $n=4,6,8$; Model B ($Z^{\otimes n}$) drops from $0.0301$ ($n=4$) to $0.00653$ ($n=6$) and $0.00180$ ($n=8$), and Model B ($\Pi_0$) drops from $2.02\times 10^{-3}$ to $5.09\times 10^{-6}$.
  - **Exp 2 ($n=6, L_{\mathrm{depth}}=6$):** Pre-measurement $I_2^{\mathrm{coll}}(X:Q)$ equals `2.52911` nats identically at $p_{\mathrm{dep}}=0$ across encoding baseline, Model A, and Model B, dropping to `0.00849` (Model A) and `0.00488` (Model B) at $p_{\mathrm{dep}}=0.30$; meanwhile post-measurement $I(X;\hat{Y}_{\boldsymbol{\theta}})$ under noiseless Model B ($Z^{\otimes n}$) already collapses to `0.00457` nats at $p_{\mathrm{dep}}=0$ and `3.12e-11` nats at $p_{\mathrm{dep}}=0.30$.
  - **Exp 3 ($M_{\mathrm{shots}}=1000$):** $(\mathbb{E}_{\boldsymbol{\theta}}[[\mathcal{I}_1(\boldsymbol{\theta} \mid \mathbf{x})]_{\mathrm{mid},\mathrm{mid}}])^{-1}$ (`inv_mean_cfi_mid`) grows from `6.60` ($n=4$) to `18.42` ($n=8$) for Model A ($Z_0$), vs. `47.64` ($n=4$) to `484.47` ($n=8$) for Model B ($Z^{\otimes n}$), with empirical SNR at $n=8$ dropping from `109.80` (Model A) to `4.42` (Model B, $Z^{\otimes n}$).
  - **Exp 4 ($n=8, m=64, M_{\mathrm{shots}}=100$):** Model A ($Z_0$) achieves deterministic threshold accuracy `det_threshold_acc = 97.75%` (`util_adv_det = 0.4750`) and single-shot randomized-POVM accuracy `povm_acc = 74.51%` ($\Delta_{\mathrm{util}}(\hat{Y}_{\boldsymbol{\theta}}) = 0.2426 \le 0.2883 = \sqrt{\frac{1}{2} I(X;\hat{Y}_{\boldsymbol{\theta}})}$, $I = 0.1662$ nats, `gen_gap = 0.00614`), whereas Model B ($Z^{\otimes n}$) collapses to `det_threshold_acc = 50.75%` (`util_adv_det = 0.0050`) and `povm_acc = 50.07%` ($\Delta_{\mathrm{util}}(\hat{Y}_{\boldsymbol{\theta}}) = 0.0000 \le 0.0331 = \sqrt{\frac{1}{2} I(X;\hat{Y}_{\boldsymbol{\theta}})}$, $I = 0.00220$ nats, `gen_gap = 0.01036`). *(Note: deterministic $\operatorname{sign}(f_{\boldsymbol{\theta}})$ thresholding exploits $M_{\mathrm{shots}} \to \infty$ test-time resolution and can exceed the single-shot randomized-POVM Pinsker bound, whereas `delta_util_povm` strictly obeys Theorem 3(2) on all 12 rows.)*
  - **Qiskit / OpenQASM 3.0 & `run_hardware.py` Verification (`--seed 42`, $n=4, L_{\mathrm{depth}}=3$, $M_{\mathrm{shots}}=4096$, `results/qiskit_verification.json`, `results/qasm3/`, `results/hardware/`):**
    - `Statevector(qc).reverse_qargs()` matches NumPy to machine precision (`statevector_max_abs_diff = 1.76e-16` for Model A, `1.57e-16` for Model B); `openqasm3.parse` + `qasm3.loads` round-trips all 6 exported `results/qasm3/*.qasm` files cleanly (`openqasm3_roundtrip_max_abs_diff = 1.51e-15` for Model A, `0.0` for Model B); `SparsePauliOp` observable expectations agree within `1.53e-16` and Loschmidt-echo overlaps within `6.59e-17`.
    - `run_hardware.py` transpiles 8 circuits (`32,768` total shots) to native `GenericBackendV2` basis gates (`rz`, `sx`, `cx`, `x`; ISA depths `50` with `18` `cx` gates for Model A, `44` with `12` `cx` gates for Model B), recovering Loschmidt-echo diagonal QFI `0.9812` (`statevector`) and `0.9780` (`fake`) vs. exact `0.9775` (Model A), and `1.0` vs. exact `1.0` (Model B), while `ibm --dry-run` validates and exports all 8 ISA OpenQASM 3.0 circuits offline (`submitted: false`).

---

## 5. Caveats & Scope Boundaries

- **Small-$n$ Empirical Scope:** Validated on $n \in \{4, 6, 8\}$ qubits ($d \le 256$); small-$n$ agreement illustrates but never proves asymptotic theorems (`simulations/README.md`).
- **Finite-Sample / Optimization Horizon:** Exp 4 uses $12$ minibatch parameter-shift Adam steps (`batch_size=4`) with a single fixed seed (`42`) to illustrate finite-budget trainability vs. vacuous generalization; asymptotic MLE bounds (`kwon2026universal`) require $\varepsilon \to 0$.
- **Boundary Guard & Estimator Scope in CFIM:** $[\mathcal{I}_1]_{\mathrm{mid},\mathrm{mid}}$ uses a `1e-12` denominator floor on $1 - f_{\boldsymbol{\theta}}(\mathbf{x})^2$ to guard against exact boundary saturation $|f| = 1$; furthermore, `inv_mean_cfi_mid` records the reciprocal $(\mathbb{E}_{\boldsymbol{\theta}}[[\mathcal{I}_1(\boldsymbol{\theta} \mid \mathbf{x})]_{\mathrm{mid},\mathrm{mid}}])^{-1}$ of the $\boldsymbol{\theta}$-averaged diagonal CFIM at a fixed probe input $\mathbf{x}$ rather than $\sup_{\boldsymbol{\theta}} \max_a [\mathcal{I}_1(\boldsymbol{\theta})^{-1}]_{aa}$.
- **Deterministic Threshold vs. Single-Shot POVM Classifier:** `det_threshold_acc` and `util_adv_det` correspond to infinite-shot ($M_{\mathrm{shots}} \to \infty$) test-time sign thresholding $\operatorname{sign}(f_{\boldsymbol{\theta}}(\mathbf{x}))$, whereas `povm_risk_01`, `povm_acc`, and `delta_util_povm` implement Theorem 3(2)'s single-shot randomized binary-POVM classifier $\hat{Y}_{\boldsymbol{\theta}}(\mathbf{x}) \sim p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x})$.
- **Noiseless `BasicSimulator` & Offline `--dry-run` Scope:** Because `qiskit-aer` and `qiskit-ibm-runtime` are not installed in `.venv`, `--backend fake` (`GenericBackendV2`) runs noiseless ISA `BasicSimulator` (`simulation_noise_mode: "noiseless_basic_simulator_isa"`), and `--backend ibm --dry-run` falls back offline to `GenericBackendV2` unless `qiskit-ibm-runtime` and credentials (`QISKIT_IBM_TOKEN` / saved account) are present; live QPU execution (`--backend ibm` without `--dry-run`) requires `qiskit-ibm-runtime` and active IBM Quantum credentials.
- **Cross-Environment `numpy` Binomial RNG Divergence (`.venv` `2.4.6` vs. `/usr/local/bin/python3` `2.5.4`):** Although both runtimes share `PCG64` and produce identical `Exp 1` (`concentration_vs_depth_n.csv`), `Exp 2` (`mutual_info_and_noise.csv`), pre-shot expectations, and Qiskit `Statevector` / OpenQASM 3.0 verification results (`< 1e-12`), `rng.binomial(1000, ...)` inside `Exp 3` (`m_shots=1000`) draws slightly different counts and advances the shared `PCG64` stream differently between `numpy 2.4.6` (`.venv`) and `numpy 2.5.4` (`/usr/local/bin/python3`). That RNG offset cascades into downstream `Exp 3` (`ModelB_HEA` rows) and `Exp 4` (`generalization_tradeoff.csv`) draws. Accordingly, all committed `results/*.csv`, `results/summary_metrics.json`, and `results/concentration_generalization_tradeoff.png` artifacts (and the numbers cited in §4 and [`research/frameworks/concentration-generalization-trainability-tradeoff.md`](../../research/frameworks/concentration-generalization-trainability-tradeoff.md) §6) are pinned to `/usr/local/bin/python3` (`numpy 2.5.4`). When running full `.venv` sweeps (`run.py --verify-qiskit --export-qasm3 --seed 42`), pass `--output-dir` (or use `--qiskit-only`) so committed `results/` CSVs are not overwritten by `numpy 2.4.6` trajectories.

---

## References

- Linked note: [`research/frameworks/concentration-generalization-trainability-tradeoff.md`](../../research/frameworks/concentration-generalization-trainability-tradeoff.md)
- Verified bibliography: [`bibliography/references.bib`](../../bibliography/references.bib) (`ragone2024lie`, `larocca2025barren`, `thanasilp2024exponential`, `banchi2021generalization`, `kwon2026universal`).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention.


## 7. Deconfounded Multi-Seed Extension (run_deconfounded.py)

The ablation supplies empirical checks for the fixed binary-readout setting in [the trade-off note, §4.2–§4.4](../../research/frameworks/concentration-generalization-trainability-tradeoff.md#42-input-dependence-and-single-shot-predictive-utility), where Theorems 3–5 carry the [DERIVED — UNVERIFIED] label.

The extension crosses Models A and B, $Z_0$ and $Z^{\otimes n}$, and depths 3 and 8 over seeds 42–51. The untrained factorial covers $n \in \{4,6,8,10,12\}$, the trained factorial covers $n \in \{4,6,8,10\}$, and the fixed-readout majority-vote grid covers $n \in \{4,6,8\}$ at 1, 10, 100, and 1,000 shots before and after training. Training uses 12 Adam steps, minibatches of four, 100 shots per expectation estimate in the update, and 64 training, 64 validation, and 400 test inputs per split. Learning rates are selected by validation loss. At $n=10$ each cell uses the rate selected by mean validation loss at $n=8$.

Use NumPy, SciPy, and scikit-learn, with Matplotlib for the PNG and pytest for verification. From the repository root, the following commands direct new simulation output to temporary directories.

~~~bash
track1_quick=$(mktemp -d /tmp/qml-track1-quick.XXXXXX) &&
  MPLCONFIGDIR=/tmp/mpl-cache /usr/local/bin/python3 \
    simulations/concentration-generalization-tradeoff/run_deconfounded.py \
    --quick --seeds 42 --output-dir "$track1_quick"

track1_full=$(mktemp -d /tmp/qml-track1-full.XXXXXX) &&
  MPLCONFIGDIR=/tmp/mpl-cache /usr/local/bin/python3 \
    simulations/concentration-generalization-tradeoff/run_deconfounded.py \
    --seeds 42 43 44 45 46 47 48 49 50 51 --output-dir "$track1_full"

MPLCONFIGDIR=/tmp/mpl-cache /usr/local/bin/python3 -m pytest \
  simulations/concentration-generalization-tradeoff/test_deconfounded.py \
  simulations/concentration-generalization-tradeoff/test_sim.py -v
~~~

Add `--no-plot` to skip figure generation. The tests cover kernel and gradient agreement, exact and truncated propagation, binomial fixed-readout bounds, seed-42 repeatability with wall-clock fields excluded, and quick CLI artifact output.

| Saved output under [results/deconfounded/](results/deconfounded/) | Content |
| --- | --- |
| [summary_metrics.json](results/deconfounded/summary_metrics.json) | Seeds, counts, timings, numerical checks, and full-precision aggregates |
| [untrained_factorial.csv](results/deconfounded/untrained_factorial.csv), [untrained_factorial_seeds.csv](results/deconfounded/untrained_factorial_seeds.csv) | 40 aggregate cells and 400 seed rows |
| [trained_lr_grid_summary.csv](results/deconfounded/trained_lr_grid_summary.csv), [trained_lr_grid.csv](results/deconfounded/trained_lr_grid.csv) | 96 learning-rate cells and 960 seed rows |
| [trained_deconfounded_summary.csv](results/deconfounded/trained_deconfounded_summary.csv), [trained_deconfounded.csv](results/deconfounded/trained_deconfounded.csv) | 32 validation-selected cells and 320 seed rows |
| [multishot_majority_vote_summary.csv](results/deconfounded/multishot_majority_vote_summary.csv), [multishot_majority_vote.csv](results/deconfounded/multishot_majority_vote.csv) | 192 aggregate cells and 1,920 seed rows |
| [classical_baselines_summary.csv](results/deconfounded/classical_baselines_summary.csv), [classical_baselines.csv](results/deconfounded/classical_baselines.csv) | 60 baseline cells and 600 seed rows |
| [deconfounded_summary.png](results/deconfounded/deconfounded_summary.png) | Summary figure |

The $n=8$ results below give the mean [95% percentile bootstrap CI] over ten seeds, displayed to six significant digits. The linked data contain the full grids and unrounded values.

| Cell | Untrained middle-layer gradient variance | Trained threshold accuracy | Trained single-shot accuracy | Trained squared-loss gap |
| --- | ---: | ---: | ---: | ---: |
| A, $Z_0$, depth 3 | 0.0766125 [0.0682106, 0.0850131] | 0.93025 [0.916244, 0.9445] | 0.760399 [0.744681, 0.775282] | 0.0101627 [0.00572112, 0.0150893] |
| B, $Z_0$, depth 8 | 0.0230615 [0.0204462, 0.0255747] | 0.8155 [0.80025, 0.83225] | 0.683917 [0.656304, 0.710629] | 0.0130311 [0.00749938, 0.0187745] |
| B, $Z^{\otimes n}$, depth 8 | 0.00170739 [0.00161738, 0.00178758] | 0.50075 [0.486, 0.512506] | 0.499945 [0.499044, 0.500852] | 0.00635377 [0.0035339, 0.00909469] |

| Classical comparison at $n=8$ | Deterministic test accuracy |
| --- | ---: |
| Exact $\mathfrak{g}$-sim, A with $Z_0$, depth 3, 12 steps | 0.93125 [0.91, 0.948756] |
| Gaussian random Fourier features, ridge head | 0.57925 [0.537994, 0.619262] |
| Weight-4 Pauli propagation, B with $Z_0$, depth 8 | 0.81625 [0.80025, 0.832262] |
| Trigonometric logistic regression, B depth-3 budget | 0.78075 [0.76625, 0.794756] |
| MLP, B depth-8 budget | 0.72775 [0.667494, 0.780506] |

The exact $\mathfrak{g}$-sim and untruncated Pauli checks give maximum absolute errors against state-vector expectations of `2.220446049250313e-15` and `1.7763568394002505e-15`, respectively. The implemented Gaussian random Fourier baseline draws on work on PQC random Fourier features, and the weight-4 Pauli surrogate drops the starting global $Z$ readout at $n>4$. The source keys are `goh2025lie`, `sweke2025potential`, and `angrisani2025classically`. [Bibliography](../../bibliography/references.bib)

At 1,000 shots the trained majority-vote accuracy is 0.928396 [0.91645, 0.940548] for A with $Z_0$ at depth 3 and 0.50018 [0.489023, 0.51222] for B with $Z^{\otimes n}$ at depth 8. Sweep 2 reports `sweep2_violations = 0` in the CLI and `exact_checks.sweep2_bound_violations = 0` in the JSON. The fixed-readout bounds survived all 1,920 empirical rows at tolerance $10^{-12}$. The original derivations retain [DERIVED — UNVERIFIED] status pending maintainer review. [Appendix B](../../manuscripts/barren-plateaus/discussion.tex)
