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
  3. Vacuous generalization under concentration: vanishing empirical-vs.-true risk gap $|R(f) - \hat{R}_S(f)|$ paired with random-guessing test accuracy and $I(X;\hat{Y}_{\boldsymbol{\theta}}) \to 0$ (Theorems 3 and 5).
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
  - `/usr/local/bin/python3` (`Python 3.15.2`)
  - `numpy 2.5.4`, `scipy 1.18.1` *(standard system scientific stack; `run.py` uses pure `numpy` + stdlib + lazy `matplotlib`)*, `matplotlib 3.11.2`, `pytest 9.2.0`
  - Note: `/Users/ONouh/.matplotlib` is non-writable in this environment, so `MPLCONFIGDIR` must point to a writable cache directory (e.g., `/tmp/mpl_qml_cache`); `run.py` imports `matplotlib` lazily with the `Agg` backend.
- **Exact Reproduction & Verification Commands (from repository root):**
  ```bash
  MPLCONFIGDIR=/tmp/mpl_qml_cache /usr/local/bin/python3 simulations/concentration-generalization-tradeoff/run.py --seed 42
  MPLCONFIGDIR=/tmp/mpl_qml_cache /usr/local/bin/python3 -m pytest -v simulations/concentration-generalization-tradeoff/test_sim.py
  ```
- **Observed Wall Time:** `14.70 s` (`elapsed_seconds: 14.701`) for full `run.py --seed 42` and `7.21 s` for `pytest` (`9` passing tests).

---

## 4. Expected Theoretical Scaling vs. Observed Output

- **Theoretical Prediction:**
  - Model A ($\mathfrak{so}(2n)$) maintains $\Omega(1/\operatorname{poly}(n))$ variance, non-vanishing CFIM, and polynomial shot SNR, whereas Model B ($\mathfrak{su}(2^n)$) converges to exponential $1/(2^n+1)$ (or $2^{-2n}$ for $\Pi_0$) concentration with $\Omega(2^n)$ inverse-FIM / shot blowup.
  - Pre-measurement $I_2^{\mathrm{coll}}(X:Q)$ is strictly invariant under noiseless $U_A, U_B$, collapsing only under CPTP noise $\mathcal{E}_{p_{\mathrm{dep}}}$ or post-measurement POVM registration $\hat{Y}_{\boldsymbol{\theta}}$.
  - Concentrating Model B ($Z^{\otimes n}$) exhibits small empirical-vs.-true risk gaps $|R - \hat{R}_S|$ alongside random-guessing test accuracy ($\sim 50\%$) and vanishing $I(X;\hat{Y}_{\boldsymbol{\theta}})$.
- **Observed Numerical Output (`--seed 42`, `results/summary_metrics.json`, `results/concentration_generalization_tradeoff.png`):**
  - **Exp 1 ($L_{\mathrm{depth}}=12$):** Model A $\mathbb{E}_{\mathbf{x}}[\operatorname{Var}_{\boldsymbol{\theta}}[\partial_{\theta_{\mathrm{mid}}} f]]$ (`var_grad_mid`) stays $\approx 0.0584, 0.0675, 0.0617$ at $n=4,6,8$; Model B ($Z^{\otimes n}$) drops from $0.0301$ ($n=4$) to $0.00653$ ($n=6$) and $0.00180$ ($n=8$), and Model B ($\Pi_0$) drops from $2.02\times 10^{-3}$ to $5.09\times 10^{-6}$.
  - **Exp 2 ($n=6, L_{\mathrm{depth}}=6$):** Pre-measurement $I_2^{\mathrm{coll}}(X:Q)$ equals `2.52911` nats identically at $p_{\mathrm{dep}}=0$ across encoding baseline, Model A, and Model B, dropping to `0.00849` (Model A) and `0.00488` (Model B) at $p_{\mathrm{dep}}=0.30$; meanwhile post-measurement $I(X;\hat{Y}_{\boldsymbol{\theta}})$ under noiseless Model B ($Z^{\otimes n}$) already collapses to `0.00457` nats at $p_{\mathrm{dep}}=0$ and `3.12e-11` nats at $p_{\mathrm{dep}}=0.30$.
  - **Exp 3 ($M_{\mathrm{shots}}=1000$):** $(\mathbb{E}_{\boldsymbol{\theta}}[[\mathcal{I}_1(\boldsymbol{\theta} \mid \mathbf{x})]_{\mathrm{mid},\mathrm{mid}}])^{-1}$ (`inv_mean_cfi_mid`) grows from `6.60` ($n=4$) to `18.42` ($n=8$) for Model A ($Z_0$), vs. `47.64` ($n=4$) to `484.47` ($n=8$) for Model B ($Z^{\otimes n}$), with empirical SNR at $n=8$ dropping from `109.80` (Model A) to `4.42` (Model B, $Z^{\otimes n}$).
  - **Exp 4 ($n=8, m=64, M_{\mathrm{shots}}=100$):** Model A ($Z_0$) achieves deterministic threshold accuracy `det_threshold_acc = 97.75%` (`util_adv_det = 0.4750`) and single-shot randomized-POVM accuracy `povm_acc = 74.51%` ($\Delta_{\mathrm{util}}(\hat{Y}_{\boldsymbol{\theta}}) = 0.2426 \le 0.2883 = \sqrt{\frac{1}{2} I(X;\hat{Y}_{\boldsymbol{\theta}})}$, $I = 0.1662$ nats, `gen_gap = 0.00614`), whereas Model B ($Z^{\otimes n}$) collapses to `det_threshold_acc = 50.75%` (`util_adv_det = 0.0050`) and `povm_acc = 50.07%` ($\Delta_{\mathrm{util}}(\hat{Y}_{\boldsymbol{\theta}}) = 0.0000 \le 0.0331 = \sqrt{\frac{1}{2} I(X;\hat{Y}_{\boldsymbol{\theta}})}$, $I = 0.00220$ nats, `gen_gap = 0.01036`). *(Note: deterministic $\operatorname{sign}(f_{\boldsymbol{\theta}})$ thresholding exploits $M_{\mathrm{shots}} \to \infty$ test-time resolution and can exceed the single-shot randomized-POVM Pinsker bound, whereas `delta_util_povm` strictly obeys Theorem 3(2) on all 12 rows.)*

---

## 5. Caveats & Scope Boundaries

- **Small-$n$ Empirical Scope:** Validated on $n \in \{4, 6, 8\}$ qubits ($d \le 256$); small-$n$ agreement illustrates but never proves asymptotic theorems (`simulations/README.md`).
- **Finite-Sample / Optimization Horizon:** Exp 4 uses $12$ minibatch parameter-shift Adam steps (`batch_size=4`) with a single fixed seed (`42`) to illustrate finite-budget trainability vs. vacuous generalization; asymptotic MLE bounds (`kwon2026universal`) require $\varepsilon \to 0$.
- **Boundary Guard & Estimator Scope in CFIM:** $[\mathcal{I}_1]_{\mathrm{mid},\mathrm{mid}}$ uses a `1e-12` denominator floor on $1 - f_{\boldsymbol{\theta}}(\mathbf{x})^2$ to guard against exact boundary saturation $|f| = 1$; furthermore, `inv_mean_cfi_mid` records the reciprocal $(\mathbb{E}_{\boldsymbol{\theta}}[[\mathcal{I}_1(\boldsymbol{\theta} \mid \mathbf{x})]_{\mathrm{mid},\mathrm{mid}}])^{-1}$ of the $\boldsymbol{\theta}$-averaged diagonal CFIM at a fixed probe input $\mathbf{x}$ rather than $\sup_{\boldsymbol{\theta}} \max_a [\mathcal{I}_1(\boldsymbol{\theta})^{-1}]_{aa}$.
- **Deterministic Threshold vs. Single-Shot POVM Classifier:** `det_threshold_acc` and `util_adv_det` correspond to infinite-shot ($M_{\mathrm{shots}} \to \infty$) test-time sign thresholding $\operatorname{sign}(f_{\boldsymbol{\theta}}(\mathbf{x}))$, whereas `povm_risk_01`, `povm_acc`, and `delta_util_povm` implement Theorem 3(2)'s single-shot randomized binary-POVM classifier $\hat{Y}_{\boldsymbol{\theta}}(\mathbf{x}) \sim p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x})$.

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
