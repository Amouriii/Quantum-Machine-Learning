---
citekey: thanasilp2024exponential
title: "Exponential concentration in quantum kernel methods"
authors: "Supanut Thanasilp, Samson Wang, M. Cerezo, Zoë Holmes"
year: 2024
venue: "Nature Communications 15, 5200"
identifier: "DOI: 10.1038/s41467-024-49287-w | arXiv:2208.11060"
focus_areas: [learning-primitives, variational-models, foundations]
verified: true # Bibliographic metadata and core definitions/theorems verified via PMC11189509 & arXiv; uninspected RHS formulas flagged below
---

# Exponential concentration in quantum kernel methods (`thanasilp2024exponential`)

## 1. Core Contribution & Relevance to QML/AI

This paper establishes a systematic theory of **exponential concentration** in both **fidelity quantum kernels (FQKs)** and **projected quantum kernels (PQKs)**, demonstrating that under broad, realistic conditions quantum kernel values concentrate exponentially in qubit count $n$ (or circuit depth $L$) toward a data-independent constant $\mu$ ([`AGENTS.md`](../../AGENTS.md) §1). Formalizing deterministic and probabilistic exponential concentration (`Definition 1`), the authors prove that concentration causes polynomial-shot kernel Gram matrices to collapse statistically to the identity matrix (`Proposition 1`, `Proposition 2`) and collapses Kernel Ridge Regression predictions to trivial data-independent outputs (`Corollary 1`). They identify **four distinct physical/architectural drivers** of exponential concentration—(1) embedding expressivity (`Theorem 1`), (2) global measurements (`Proposition 3`), (3) entanglement (`Theorem 2`, `Corollary 2`), and (4) hardware Pauli noise (`Theorem 3`)—and show that trainable quantum kernels suffer concentration of kernel target alignment (`Proposition 4`).

For QML and AI (and as a **core pillar for Milestone M4**), `thanasilp2024exponential` defines the precise four-condition boundary within which quantum kernels can avoid trivialization, exposing the fundamental **Concentration–Generalization–Trainability Trade-off**.

---

## 2. Formal Setup & Assumptions

All symbols below are aligned with [`NOTATION.md`](../../NOTATION.md). **Explicit Local Overrides:**
- The paper writes $S(\rho_k \| \mathbb{1}_k)$ (with $\mathbb{1}_k$ or $\mathbf{1}_k$ denoting the single-qubit maximally mixed state $I_k/2$) for quantum relative entropy (using $\log_2$ base) and $S_2(\rho \| \sigma)$ for sandwiched $2$-Rényi relative entropy. Because [`NOTATION.md`](../../NOTATION.md) reserves $S(\rho)$ for von Neumann entropy and $D(\rho \| \sigma)$ for quantum relative entropy, this note maps $S(\rho_k \| \mathbb{1}_k) \to D(\rho_k \| I/2)$ and $S_2(\rho \| \sigma) \to D_2(\rho \| \sigma)$ in repository notation while preserving $S(\cdot)$ and $\mathbb{1}_k$ inside verbatim statements from `PMC11189509` / `arXiv:2208.11060`.
- The paper uses $L$ for circuit depth/layers, $N$ for measurement shots per kernel entry, $N_s$ for training sample size, and $\kappa$ / $K$ (with $\kappa_{\mathrm{PQ}}$ / $\kappa^{\mathrm{PQ}}$) for kernels; these map to $L_{\mathrm{depth}}$, $N_{\mathrm{shots}}$, $m$, and $k$ / $k_{\mathrm{PQ}}$.

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning / Local Override |
| :--- | :--- | :--- |
| $n$, $d = 2^n$ | $n$, $d = 2^n$ | Number of qubits and Hilbert space dimension |
| $\boldsymbol{x}, \boldsymbol{x}'$ | $\mathbf{x}, \mathbf{x}' \in \mathcal{X}$ | Classical input data vectors |
| $U(\boldsymbol{x})$, $\|\psi(\boldsymbol{x})\rangle$ | $U_\phi(\mathbf{x})$ (or $V(\mathbf{x})$), $\|\psi(\mathbf{x})\rangle$ | Data-embedding unitary and encoded pure state $U(\mathbf{x})\|0\rangle^{\otimes n}$ |
| $\rho(\boldsymbol{x})$ | $\rho(\mathbf{x}) \in \mathcal{D}(\mathcal{H}_n)$ | Data-encoded quantum state (pure or noisy mixed) |
| $\kappa(\boldsymbol{x}, \boldsymbol{x}')$ / $K(\boldsymbol{x}, \boldsymbol{x}')$ | $k(\mathbf{x}, \mathbf{x}') = \operatorname{Tr}[\rho(\mathbf{x})\rho(\mathbf{x}')]$ | Fidelity quantum kernel (`Eq. (3)`) |
| $\kappa_{\mathrm{PQ}}(\boldsymbol{x}, \boldsymbol{x}')$ / $\kappa^{\mathrm{PQ}}(\boldsymbol{x}, \boldsymbol{x}')$ | $k_{\mathrm{PQ}}(\mathbf{x}, \mathbf{x}')$ | Projected quantum kernel (`Eq. (4)`) via $1$-RDMs $\rho_k = \operatorname{Tr}_{\setminus k}[\rho(\mathbf{x})]$ and bandwidth $\gamma > 0$ |
| $X(\alpha)$, $\mu$, $b > 1$ | $X(\boldsymbol{\alpha})$, $\mu$, $b > 1$ | Measured quantity, $\alpha$-independent limit, exponential base (`Definition 1`) |
| $\mathbb{U}_{\boldsymbol{x}}$, $\varepsilon_{\mathbb{U}_{\boldsymbol{x}}}$, $\mathcal{A}_{\mathbb{U}_{\boldsymbol{x}}}$ | $\mathbb{U}_{\mathbf{x}}$, $\varepsilon_{\mathbb{U}}$, $\mathcal{A}_{\mathbb{U}}$ | Data-induced unitary ensemble and $2$-design expressivity distance (`Eq. (17)–(19)`) |
| $\mathbb{1}_k$ (or $\mathbf{1}_k$), $S(\rho_k \| \mathbb{1}_k)$ | $I/2$ (on qubit $k$), $D(\rho_k \| I/2)$ (**local override**) | Maximally mixed state on qubit $k$ and quantum relative entropy ($\log_2$ base) |
| $\gamma$, $\Gamma_s(\boldsymbol{x}, \boldsymbol{x}')$ | $\gamma > 0$, $\Gamma_s(\mathbf{x}, \mathbf{x}')$ | PQK bandwidth parameter (`Eq. (4)`) and entanglement concentration functional (`Theorem 2`) |
| $S_2(\rho \| \sigma)$ | $D_2(\rho \| \sigma)$ (**local override**) | Sandwiched $2$-Rényi relative entropy |
| $L$, $\Lambda_l$, $q < 1$ | $L_{\mathrm{depth}}$, $\mathcal{E}_{\mathrm{noise}}$, $q \in [0, 1)$ | Embedding layers (`Eq. (27)`), layerwise unital Pauli noise (`Eq. (28)`), noise parameter |
| $N$, $N_s$ | $N_{\mathrm{shots}}$, $m$ (**local overrides**) | Measurement shots per kernel entry ($N_{\mathrm{shots}}$) and training sample size ($m$) |
| $\mathrm{TA}(\boldsymbol{\theta})$ | $\mathrm{TA}(\boldsymbol{\theta})$ | Kernel target alignment for parameterized embedding $\boldsymbol{\theta}$ |

### Modeling Assumptions
1. **Kernel Definitions (`Eq. (3)`, `Eq. (4)`):** FQK is $\kappa(\mathbf{x}, \mathbf{x}') = |\langle \psi(\mathbf{x}) | \psi(\mathbf{x}') \rangle|^2 = \operatorname{Tr}[\rho(\mathbf{x})\rho(\mathbf{x}')]$; PQK (`Eq. (4)`) compares single-qubit reduced density matrices $\rho_k(\mathbf{x}) = \operatorname{Tr}_{\setminus k}[\rho(\mathbf{x})]$ via $\kappa_{\mathrm{PQ}}(\mathbf{x}, \mathbf{x}') = \exp\!\left(-\gamma \sum_{k=1}^n \|\rho_k(\mathbf{x}) - \rho_k(\mathbf{x}')\|_F^2\right)$ (repository $k_{\mathrm{PQ}}(\mathbf{x}, \mathbf{x}')$) with bandwidth hyperparameter $\gamma > 0$.
2. **Polynomial-Shot Estimation (`Proposition 1`, `Proposition 2`):** Each kernel entry is estimated using $N \in \mathcal{O}(\operatorname{poly}(n))$ shots (e.g., via Loschmidt Echo or SWAP test) on a dataset of size $N_s = m$.
3. **Unital Local Pauli Noise (`Eq. (27)–(28)`):** Noisy circuits alternate data-encoding unitaries $\mathcal{U}_l(\mathbf{x})$ and layerwise Pauli noise channels $\Lambda_l(\sigma) = q_\sigma \sigma$ with $|q_\sigma| < 1$ and characteristic rate $q < 1$.

---

## 3. Key Theorems, Lemmas & Bounds

### A. Core Definitions & Operational Collapse

1. **[ESTABLISHED] `[Thanasilp et al., 2024, Definition 1 & Chebyshev Remark]`** (`PMC11189509`):
   - **Statement (Verbatim from `PMC11189509`):** Consider a quantity $X(\alpha)$ depending on variables $\alpha$ that can be measured from a quantum computer as the expectation of some observable:
     - $X(\alpha)$ is **deterministically exponentially concentrated** in the number of qubits $n$ towards an $\alpha$-independent value $\mu$ if $|X(\alpha) - \mu| \le \mathcal{O}(1/b^n)$ for some $b > 1$ and all $\alpha$.
     - $X(\alpha)$ is **probabilistically exponentially concentrated** if $\Pr[|X(\alpha) - \mu| \ge \delta] \le \mathcal{O}(1/b^n)$ for $b > 1$.
     - **Chebyshev Remark:** By Chebyshev's inequality, $X(\alpha)$ is probabilistically exponentially concentrated towards $\mu = \mathbb{E}_\alpha[X(\alpha)]$ whenever $\operatorname{Var}_\alpha[X(\alpha)] \in \mathcal{O}(1/b^n)$ for some $b > 1$.
   - **Dependencies / Caveats:** Standard Chebyshev inequality; establishes variance decay as a sufficient diagnostic for probabilistic concentration.

2. **[ESTABLISHED] `[Thanasilp et al., 2024, Proposition 1, Proposition 2 & Corollary 1]`** (`Eq. (3)`, `Eq. (14)`, `Supplementary Note III A`, `PMC11189509`):
   - **Statement:**
     - **Shot-noise Gram-matrix collapse (`Proposition 1`):** Under exponential concentration of the FQK (`Eq. (3)`) toward an exponentially small value, estimating the Gram matrix on $N_s$ training points via an $N$-shot Loschmidt Echo test ($N \in \mathcal{O}(\operatorname{poly}(n))$) yields $\tilde{K}_{ij} = \delta_{ij}$ (statistically equal to the identity matrix) with probability exponentially close to $1$.
     - **General estimation protocols (`Proposition 2`):** Extends statistical indistinguishability under polynomial shots to alternative estimation protocols (e.g., SWAP tests).
     - **Prediction trivialization (`Corollary 1`):** For kernel ridge regression with squared loss and regularization $\lambda$ under the assumptions of `Proposition 1`, the estimated kernel $\tilde{\mathbf{K}}$ is a data-independent random matrix (`Eq. (14)` context) and test predictions become independent of training inputs (collapsing to $0$ / a trivial predictor) with probability exponentially close to $1$ (`Supplementary Note III A`).
   - **Dependencies / Caveats:** `[unverified anchor — search summary only]` for `Proposition 2` and `[unverified anchor — exact failure probability formula in Corollary 1]` (exact probability tail exponents in `Corollary 1` and verbatim wording of `Proposition 2` require direct PDF check).

### B. The Four Drivers of Exponential Concentration

3. **[ESTABLISHED] `[Thanasilp et al., 2024, Theorem 1 & Eq. (17)–(19)]`** (**Driver 1 — Expressivity of Data Embedding**, `PMC11189509`):
   - **Statement:** Consider both FQK (`Eq. (3)`) and PQK (`Eq. (4)`) when $\mathbf{x}, \mathbf{x}'$ are drawn from the same distribution, inducing unitary ensemble $\mathbb{U}_{\mathbf{x}}$ (`Eq. (17)`). Let $\mathcal{A}_{\mathbb{U}_{\mathbf{x}}}$ be the second-moment twirling difference superoperator (`Eq. (18)`) and $\varepsilon_{\mathbb{U}_{\mathbf{x}}} = \|\mathcal{A}_{\mathbb{U}_{\mathbf{x}}}(\rho_0)\|_1$ (`Eq. (19)`) measure distance from a unitary $2$-design. `Theorem 1` bounds kernel concentration in terms of $G_n(\varepsilon_{\mathbb{U}_{\mathbf{x}}})$ and Hilbert dimension $2^n$; in the exact $2$-design limit ($\varepsilon_{\mathbb{U}_{\mathbf{x}}} \to 0$), FQK concentrates around $\mu = 2^{-n}$ with $\operatorname{Var} \le \frac{2}{2^n(2^n + 1)}$, and PQK likewise concentrates exponentially.
   - **Dependencies / Caveats:** `[unverified anchor — exact RHS of Theorem 1 (G_n(\varepsilon_{\mathbb{U}_{\boldsymbol{x}}})) unverified due to snippet truncation]` (do not cite a guessed closed form for $G_n(\varepsilon_{\mathbb{U}_{\mathbf{x}}})$ without inspecting the full PDF/LaTeX).

4. **[ESTABLISHED] `[Thanasilp et al., 2024, Proposition 3]`** (**Driver 2 — Global Measurements**, `PMC11189509`):
   - **Statement:** Consider the FQK (`Eq. (3)`) with a **zero-entanglement, low-expressivity** product embedding $U(\mathbf{x}) = \bigotimes_{k=1}^n U_k(x_k)$, where each $U_k(x_k) = R_y(x_k)$ is a single-qubit $y$-rotation and all components $x_k$ are independent and uniformly sampled on $[-\pi, \pi]$. Even without entanglement or high expressivity, global overlap fidelity measurement induces exponential concentration of $k(\mathbf{x}, \mathbf{x}')$ toward $2^{-n}$ / $\mathcal{O}(b^{-n})$ as $n$ increases.
   - **Dependencies / Caveats:** `[unverified anchor — exact Proposition 3 inequality RHS]` (the exact closed-form variance/probability bound in `Proposition 3` was truncated in search results). *M4 Regime Distinction:* PQKs (`Eq. (4)`) using local RDMs avoid Driver 2 on product states, but remain susceptible to Drivers 1, 3, and 4.

5. **[ESTABLISHED] `[Thanasilp et al., 2024, Theorem 2 & Corollary 2]`** (**Driver 3 — Entanglement**, `PMC11189509` / `arXiv:2208.11060`):
   - **Statement (`Theorem 2` & `Eq. (4)`):** Consider the projected quantum kernel (`Eq. (4)`), $\kappa_{\mathrm{PQ}}(\mathbf{x}, \mathbf{x}') = \exp\!\left(-\gamma \sum_{k=1}^n \|\rho_k(\mathbf{x}) - \rho_k(\mathbf{x}')\|_F^2\right)$ (repository $k_{\mathrm{PQ}}(\mathbf{x}, \mathbf{x}')$) with bandwidth hyperparameter $\gamma > 0$. For data-encoded states associated with $\mathbf{x}$ and $\mathbf{x}'$,
     $$|1 - \kappa_{\mathrm{PQ}}(\mathbf{x}, \mathbf{x}')| \le (2\ln 2)\gamma \Gamma_s(\mathbf{x}, \mathbf{x}'), \qquad \Gamma_s(\mathbf{x}, \mathbf{x}') = \left(\sum_{k=1}^n \left[\sqrt{S(\rho_k(\mathbf{x}) \| \mathbb{1}_k)} + \sqrt{S(\rho_k(\mathbf{x}') \| \mathbb{1}_k)}\right]^s\right)^{\frac{2}{s}},$$
     where $\rho_k(\mathbf{x}) = \operatorname{Tr}_{\setminus k}[\rho(\mathbf{x})]$ (and analogously for $\mathbf{x}'$) is the single-qubit reduced density matrix on qubit $k$, $\mathbb{1}_k$ denotes the single-qubit maximally mixed state $I_k/2$ (mapped to $I/2$ in [`NOTATION.md`](../../NOTATION.md)), and $S(\rho_k \| \mathbb{1}_k) = \operatorname{Tr}[\rho_k(\log_2 \rho_k - \log_2(I/2))]$ is the quantum relative entropy (mapped to $D(\rho_k \| I/2)$ in [`NOTATION.md`](../../NOTATION.md); at $s=2$, $\Gamma_2(\mathbf{x}, \mathbf{x}') = \sum_{k=1}^n [\sqrt{D(\rho_k(\mathbf{x}) \| I/2)} + \sqrt{D(\rho_k(\mathbf{x}') \| I/2)}]^2$).
   - **Statement (`Corollary 2` — Volume-law entanglement):** If all states in the ensemble generated by the training dataset obey **volume-law entanglement scaling**, $\kappa_{\mathrm{PQ}}(\mathbf{x}, \mathbf{x}')$ **deterministically** exponentially concentrates toward $1$ as $n$ grows (obstructing PQKs even on intrinsically entangled quantum data and regardless of classical post-kernel choice $\gamma$).
   - **Dependencies / Caveats:** `[unverified anchor — exact admissible range of s in Theorem 2 (e.g., s \in (0, 2] vs. s \ge 1), exact Theorem 2 proof constant, and exact Corollary 2 RHS]` (the published `Theorem 2` & `Eq. (4)` formulation above is grounded via `researchgate.net` full-text indexing, while the exact admissible condition on $s$, full step-by-step proof constants, and verbatim `Corollary 2` RHS require direct raw PDF/LaTeX inspection).

6. **[ESTABLISHED] `[Thanasilp et al., 2024, Theorem 3 & Eq. (27)–(28)]`** (**Driver 4 — Hardware Noise**, `PMC11189509`):
   - **Statement:** Consider an $L$-layered embedding circuit $\rho_L(\mathbf{x}) = \Lambda_L \circ \mathcal{U}_L(\mathbf{x}) \circ \dots \circ \Lambda_1 \circ \mathcal{U}_1(\mathbf{x})(\rho_0)$ (`Eq. (27)`) under layerwise unital local Pauli noise $\Lambda(\sigma) = q_\sigma \sigma$ (`Eq. (28)`, $-1 < q_\sigma < 1$, characteristic parameter $q < 1$). `Theorem 3` (`Eq. (31)–(34)`) bounds $|\kappa(\mathbf{x}, \mathbf{x}') - \mu|$ for both FQK ($\mu = 2^{-n}$) and PQK ($\mu = 1$) via the sandwiched $2$-Rényi relative entropy $S_2(\rho_L(\mathbf{x}) \| I/2^n)$ (repository $D_2$), proving exponential concentration in circuit depth $L$ governed by $q$.
   - **Dependencies / Caveats:** `[unverified anchor — exact exponent (q^L vs q^{2L}) and prefactors in Eq. (31)–(33)]` (exact $q$-exponent and prefactors in `Theorem 3` / `Eq. (31)–(34)` were truncated in search snippets and must not be guessed without direct PDF inspection). *Parameter Regime:* Whenever $L \in \Omega(n)$ or $L \in \Omega(\operatorname{poly}(n))$ for constant $q < 1$, noise drives $\rho_L(\mathbf{x}) \to I_n / 2^n$ exponentially in $L$.

### C. Trainable Quantum Kernels

7. **[ESTABLISHED] `[Thanasilp et al., 2024, Proposition 4]`** (**Concentration of Kernel Target Alignment**, `PMC11189509`):
   - **Statement:** For an arbitrary parameterized kernel $\kappa_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{x}')$ on a binary classification dataset ($y_i = \pm 1$), the deviation probability / variance of the kernel target alignment $\mathrm{TA}(\boldsymbol{\theta})$ is bounded by the kernel's variance over $\boldsymbol{\theta}$. Consequently, $\operatorname{Var}_{\boldsymbol{\theta}}[\kappa_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{x}')] \in \mathcal{O}(b^{-n})$ implies exponential concentration of $\mathrm{TA}(\boldsymbol{\theta})$, creating barren-plateau-like untrainability in hybrid kernel alignment.
   - **Dependencies / Caveats:** `[unverified anchor — exact Proposition 4 inequality]` (exact variance/probability inequality expression in `Proposition 4` requires direct PDF check).

---

## 4. Proof Techniques & Dependencies

- **Unitary $2$-Design Integration & Expressivity Distance (`Theorem 1`):** Evaluates second moments over $\mathbb{U}_{\mathbf{x}}$ relative to Haar $2$-designs using $\mathcal{A}_{\mathbb{U}_{\mathbf{x}}}$ and trace-norm perturbation bounds.
- **Quantum Relative Entropy & Contraction Bounds (`Theorem 2`, `Theorem 3`):** Uses quantum Pinsker's inequality (producing the $2\ln 2$ factor under $\log_2$-base relative entropy $D(\rho_k \| I/2)$ against the maximally mixed local RDM $\mathbb{1}_k = I_k/2$), triangle inequality, and $1 - e^{-u} \le u$ to bound $|1 - \kappa_{\mathrm{PQ}}(\mathbf{x}, \mathbf{x}')|$ (`Theorem 2`), together with sandwiched $2$-Rényi relative entropy $D_2(\rho_L(\mathbf{x}) \| I_n / 2^n)$ contraction under unital Pauli noise (`Theorem 3`, cf. strong data-processing / log-Sobolev contraction).
- **Concentration & Statistical Hypothesis Testing (`Definition 1`, `Proposition 1`, `Proposition 2`, `Corollary 1`):** Pairs Chebyshev's inequality with Le Cam / total-variation statistical indistinguishability of polynomial-shot empirical Gram matrices (`Supplementary Note II–III`).

---

## 5. Limitations & Open Gaps

1. **Restrictive Concentration-Avoidance Intersection:** Avoiding exponential concentration requires operating simultaneously inside **four restrictive parameter regimes**:
   - *(1) Bounded / structured expressivity:* $\varepsilon_{\mathbb{U}_{\mathbf{x}}}$ kept large (far from a $2$-design, e.g., problem-inspired or equivariant embeddings);
   - *(2) Local measurements:* PQKs (`Eq. (4)`) instead of global FQK overlap when $n$ is large;
   - *(3) Area-law / bounded entanglement:* Avoiding volume-law entanglement across measured subsystems (`Theorem 2`, `Corollary 2`);
   - *(4) Sub-linear / shallow noisy depth:* $L \ll 1 / \ln(1/q)$ or fault-tolerant error correction (`Theorem 3`).
2. **Tension with Classical Simulability & Generalization:** Restricting expressivity, entanglement, and noisy circuit depth to avoid concentration pushes the circuit toward regimes accessible to classical surrogates (`sweke2025potential`, `angrisani2025classically`), raising the question of whether any sweet spot simultaneously retains non-classicality (`g_{CQ} \gg 1`), sample efficiency, and trainability.
3. **Verification Flag:** Exact RHS formulas for `Theorem 1` ($G_n(\varepsilon_{\mathbb{U}_{\mathbf{x}}})$), `Theorem 2` (exact admissible range of $s$ in $\Gamma_s(\mathbf{x}, \mathbf{x}')$ and step-by-step proof constants), `Theorem 3` (`Eq. (31)–(34)` $q^L$ vs $q^{2L}$ exponent), `Proposition 2`, `Proposition 3`, `Proposition 4`, `Corollary 1`, and `Corollary 2` are explicitly flagged `[unverified anchor — ...]` for direct PDF/LaTeX inspection before reusing exact constants or $s$-range conditions in formal proofs.

---

## 6. Connections to Repository Research

- **Foundational Anchor for M4 (`research/frameworks/concentration-generalization-trainability-tradeoff.md`):** Together with `kubler2021inductive`, `huang2021power`, `jerbi2023quantum`, and `larocca2025barren`, `thanasilp2024exponential` supplies the quantitative mechanisms connecting expressivity, entanglement, global measurements, and noise to shot-noise Gram collapse (`Proposition 1`, `Corollary 1`) and untrainable kernel alignment (`Proposition 4`).
- **Simulation Verification (`simulations/concentration-generalization-tradeoff/`):** Directly motivates numerical verification of FQK vs. PQK concentration scaling across $n \in \{4, 6, 8\}$ qubits as circuit depth, entanglement, and Pauli noise vary.
- **Open Questions (`research/OPEN_QUESTIONS.md`):** Feeds open hypotheses on whether structured/equivariant embeddings can satisfy all four concentration-avoidance regimes while remaining classically hard (`chia2022sampling`, `sweke2025potential`).

---

## References

- Primary source (`thanasilp2024exponential`): verified entry staged for [`bibliography/references.bib`](../../bibliography/references.bib) (`DOI: 10.1038/s41467-024-49287-w`, `PMC11189509`, `arXiv:2208.11060`).
- Related internal notes: [`huang2021power.md`](huang2021power.md), [`kubler2021inductive.md`](kubler2021inductive.md), [`jerbi2023quantum.md`](jerbi2023quantum.md), [`sweke2025potential.md`](sweke2025potential.md).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md), with explicit local overrides $S(\cdot\|\mathbb{1}_k) \to D(\cdot\|I/2)$, $S_2 \to D_2$, $L \to L_{\mathrm{depth}}$, $N \to N_{\mathrm{shots}}$, $N_s \to m$).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention (unverified RHS closed-form expressions/exponents/parameter ranges in `Theorem 1`, `Theorem 2` admissible $s$-range & proof constants, `Theorem 3`, `Proposition 2–4`, and `Corollary 1–2` flagged verbatim for direct PDF inspection).
