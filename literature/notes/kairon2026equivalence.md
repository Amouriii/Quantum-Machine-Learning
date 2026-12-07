---
citekey: kairon2026equivalence
title: "Equivalence between exponential concentration in quantum machine learning kernels and barren plateaus in variational algorithms"
authors: "Pranav Kairon, Jonas Jäger, Roman V. Krems"
year: 2026
venue: "Physical Review A 114, 022417"
identifier: "DOI: 10.1103/6hbr-kj64 | arXiv:2501.07433"
focus_areas: [learning-primitives, variational-models]
verified: true
---

# Equivalence between exponential concentration in quantum machine learning kernels and barren plateaus in variational algorithms (`kairon2026equivalence`)

## 1. Core Contribution & Relevance to QML/AI

This paper establishes a **rigorous bidirectional equivalence** between **barren plateaus (BPs)** (and cost concentration) in variational quantum neural networks (QNNs) and **exponential concentration (EC)** in **fidelity quantum kernels** ([`AGENTS.md`](../../AGENTS.md) §1). By mapping a fidelity quantum kernel $k(\mathbf{x}, \mathbf{x}') = \operatorname{Tr}[W(\mathbf{x})\rho_0 W^\dagger(\mathbf{x}) W(\mathbf{x}')\rho_0 W^\dagger(\mathbf{x}')]$ (`Eq. (9)`, reducing to $|\langle 0|^{\otimes n} W^\dagger(\mathbf{x}') W(\mathbf{x}) |0\rangle^{\otimes n}|^2$ for $\rho_0 = |0\rangle\langle 0|^{\otimes n}$) to the QNN cost function (`Eq. (4)`) with observable $O = \rho_0 = |0\rangle\langle 0|^{\otimes n}$ and replacing variational parameters $\boldsymbol{\theta}$ with input vectors $\mathbf{x}$, `kairon2026equivalence` proves (`Theorem 1`) that exponential upper bounds (BP / cost concentration) and polynomial lower bounds (BP-free landscapes) transfer directly between the two paradigms.

For QML and AI theory, this unifies two previously parallel lines of no-go results: fidelity quantum kernels cannot evade the trainability bottlenecks of variational QNNs simply by outsourcing optimization to classical convex SVMs/kernel ridge regression. Any circuit architecture that cures exponential concentration in a fidelity kernel must correspond to a barren-plateau-free variational ansatz, linking kernel-method sample complexity directly to DLA/expressivity constraints (`goh2025lie`).

---

## 2. Formal Setup & Assumptions

All symbols below are aligned with [`NOTATION.md`](../../NOTATION.md). **Explicit Local Overrides:** The paper uses $\kappa(\mathbf{x}, \mathbf{x}')$ for the fidelity quantum kernel, $\mu$ for the expected kernel value, $U(\mathbf{x})$ for the data-encoding unitary (`Eqs. (1), (4)`), $W(\boldsymbol{\theta})$ for the variational QNN ansatz (`Eq. (4)`), $W(\mathbf{x})$ for the QNN-induced kernel unitary (`Eq. (9)` under $\boldsymbol{\theta} \mapsto \mathbf{x}$), and $C(\boldsymbol{\theta}, \mathbf{x}_i)$ / $C(\boldsymbol{\theta}, X)$ for the QNN cost function. Because [`NOTATION.md`](../../NOTATION.md) §2 and §4 reserve $k(\mathbf{x}, \mathbf{x}')$ for quantum kernels, $V(\mathbf{x})$ for data-encoding unitaries, and $\mu$ for probability/Haar measures, we map $\kappa \to k$, retain $U(\mathbf{x}), W(\boldsymbol{\theta}), W(\mathbf{x})$ as explicit local overrides (noting $U(\mathbf{x}) \leftrightarrow V(\mathbf{x})$), disambiguate the mean kernel value as $\mu_k$, and note local $C(\boldsymbol{\theta}, \mathbf{x}_i)$ vs. hypothesis notation $f_{\boldsymbol{\theta}}(\mathbf{x}_i)$.

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning & Local Override |
| :--- | :--- | :--- |
| $n$ | $n$ | Number of qubits ($\mathcal{H}_n = (\mathbb{C}^2)^{\otimes n}$, $d = 2^n$) |
| $\mathbf{x}, \mathbf{x}' \in \mathcal{X}$ | $\mathbf{x}, \mathbf{x}' \in \mathcal{X}$ | Classical input feature vectors |
| $\boldsymbol{\theta}, \theta_\mu$ | $\boldsymbol{\theta} \in \mathbb{R}^p, \theta_\mu$ | Variational circuit parameters and $\mu$-th parameter coordinate |
| $\rho_0$ | $\rho_0 = \|0\rangle\langle 0\|^{\otimes n}$ | Initial reference state (also used as global projector observable $O = \rho_0$) |
| $U(\mathbf{x}), W(\boldsymbol{\theta}), W(\mathbf{x})$ | $V(\mathbf{x})$ (local $U(\mathbf{x})$), $U(\boldsymbol{\theta})$, $W(\mathbf{x})$ | Data-encoding unitary (`Eqs. (1), (4)`), variational QNN ansatz (`Eq. (4)`), and QNN-induced kernel unitary (`Eq. (9)` under $\boldsymbol{\theta} \mapsto \mathbf{x}$) |
| $\kappa(\mathbf{x}, \mathbf{x}')$ | $k(\mathbf{x}, \mathbf{x}')$ | Fidelity quantum kernel (local override $\kappa \to k$ per `NOTATION.md` §4) |
| $\mu$ | $\mu_k$ | Mean kernel value $\mathbb{E}_{\mathbf{x}, \mathbf{x}'}[k(\mathbf{x}, \mathbf{x}')]$ (disambiguated from measure $\mu$) |
| $C(\boldsymbol{\theta}, \mathbf{x}_i), C(\boldsymbol{\theta}, X)$ | $C(\boldsymbol{\theta}, \mathbf{x}_i)$ ($f_{\boldsymbol{\theta}}(\mathbf{x}_i)$) | Single-sample QNN cost $\operatorname{Tr}[W(\boldsymbol{\theta}) U(\mathbf{x}_i) \rho_0 U^\dagger(\mathbf{x}_i) W^\dagger(\boldsymbol{\theta}) O]$ and dataset cost $C(\boldsymbol{\theta}, X) = \sum_{i=1}^{N_s} c_i C(\boldsymbol{\theta}, \mathbf{x}_i)$ (`Eq. (4)`) |
| $F(n), G(n), \beta$ | $F(n), G(n), \beta$ | Asymptotic variance / concentration bounding functions in qubit count $n$ |
| $f(\mathbf{x}_i, \mathbf{x}_j)$ | $f(\mathbf{x}_i, \mathbf{x}_j)$ | Bivariate scalar function in `Lemmas 1–2` (symmetric in `Lemma 1`) |
| $\partial_\mu$ | $\partial_\mu \equiv \frac{\partial}{\partial \theta_\mu}$ | Partial derivative with respect to variational parameter $\theta_\mu$ |

### Modeling Assumptions
1. **Fidelity Quantum Kernel Structure (Sections II.1, III; Eqs. (1), (9)):** Focuses on fidelity kernels $k(\mathbf{x}, \mathbf{x}') = \operatorname{Tr}[\rho(\mathbf{x}) \rho(\mathbf{x}')] = |\langle 0|^{\otimes n} U^\dagger(\mathbf{x}) U(\mathbf{x}') |0\rangle^{\otimes n}|^2$ (`Eq. (1)`) and the QNN-induced kernel $k(\mathbf{x}, \mathbf{x}') = \operatorname{Tr}[W(\mathbf{x}) \rho_0 W^\dagger(\mathbf{x}) W(\mathbf{x}') \rho_0 W^\dagger(\mathbf{x}')]$ (`Eq. (9)`), corresponding to global observable $O = \rho_0$ (for pure initial state $\rho_0 = |0\rangle\langle 0|^{\otimes n}$).
2. **Distributional Equivalence Under Parameter-to-Data Substitution (Section III, Appendix A.2):** Assumes data inputs $\mathbf{x}, \mathbf{x}' \sim \mathcal{D}$ match the uniform parameter sampling regime when replacing $\boldsymbol{\theta} \to \mathbf{x}$ in the variational circuit $W(\boldsymbol{\theta})$ (`Eq. (4)`) to yield the kernel unitary $W(\mathbf{x})$ (`Eq. (9)`).
3. **Symmetry & Measurability (Appendix A.1):** `Lemma 1` assumes symmetry $f(\mathbf{x}_i, \mathbf{x}_j) = f(\mathbf{x}_j, \mathbf{x}_i)$, satisfied automatically by real symmetric kernels $k(\mathbf{x}, \mathbf{x}') = k(\mathbf{x}', \mathbf{x})$, whereas `Lemma 2` requires no symmetry assumption.

---

## 3. Key Theorems, Lemmas & Bounds

1. **[ESTABLISHED] `[Kairon et al., 2026, Definitions 1 & 2]`** (Section II.1, Eqs. (1)–(3)):
   - **Statement (Deterministic and Probabilistic Exponential Concentration of Quantum Kernels):** For the fidelity kernel $k(\mathbf{x}, \mathbf{x}') = |\langle 0|^{\otimes n} U^\dagger(\mathbf{x}) U(\mathbf{x}') |0\rangle^{\otimes n}|^2 = \operatorname{Tr}[\rho(\mathbf{x})\rho(\mathbf{x}')]$ (`Eq. (1)`) with mean $\mu_k = \mathbb{E}_{\mathbf{x}, \mathbf{x}'}[k(\mathbf{x}, \mathbf{x}')]$, $k(\mathbf{x}, \mathbf{x}')$ exhibits **deterministic EC** in $n$ (`Definition 1`) if
     $$|k(\mathbf{x}, \mathbf{x}') - \mu_k| \le \beta, \qquad \beta \in \mathcal{O}(1/b^n), \quad b > 1,$$
     for all $\mathbf{x}, \mathbf{x}' \in \mathcal{X}$. It exhibits **probabilistic EC** (`Definition 2`) if
     $$\Pr_{\mathbf{x}, \mathbf{x}'}\!\left[|k(\mathbf{x}, \mathbf{x}') - \mu_k| \ge \delta\right] \le \frac{\beta^2}{\delta^2}, \qquad \beta \in \mathcal{O}(1/b^n), \quad b > 1,$$
     (`Eq. (2)`), obtained via Chebyshev's inequality (`Eq. (3)`):
     $$\Pr\!\left[|k(\mathbf{x}, \mathbf{x}') - \mu_k| \ge \delta\right] \le \frac{\operatorname{Var}_{\mathbf{x}, \mathbf{x}'}[k(\mathbf{x}, \mathbf{x}')]}{\delta^2},$$
     corresponding to $\operatorname{Var}_{\mathbf{x}, \mathbf{x}'}[k(\mathbf{x}, \mathbf{x}')] \le \beta^2$ with $\beta \in \mathcal{O}(1/b^n)$.
   - **Dependencies / Caveats:** Verified `Eqs. (1)–(3)` in Section II.1 of `arXiv:2501.07433`.

2. **[ESTABLISHED] `[Kairon et al., 2026, Definitions 3 & 4]`** (Section II.2, Eq. (4)):
   - **Statement (Barren Plateaus, Cost Concentration, and Narrow Gorges):** For the QNN cost function $C(\boldsymbol{\theta}, X) = \sum_{i=1}^{N_s} c_i \operatorname{Tr}[W(\boldsymbol{\theta}) U(\mathbf{x}_i) \rho_0 U^\dagger(\mathbf{x}_i) W^\dagger(\boldsymbol{\theta}) O] = \sum_{i=1}^{N_s} c_i C(\boldsymbol{\theta}, \mathbf{x}_i)$ (`Eq. (4)`), the QNN exhibits a **barren plateau** (`Definition 3`) if for every parameter $\theta_\mu \in \boldsymbol{\theta}$,
     $$\operatorname{Var}_{\boldsymbol{\theta}}\!\left[\partial_\mu C(\boldsymbol{\theta}, \mathbf{x}_i)\right] \le F(n), \qquad F(n) \in \mathcal{O}(1/b^n), \quad b > 1.$$
     It exhibits **cost concentration** (`Definition 4`) if for $\boldsymbol{\theta}_A$ drawn uniformly over the parameter domain,
     $$\operatorname{Var}_{\boldsymbol{\theta}_A}\!\left[\mathbb{E}_{\boldsymbol{\theta}}[C(\boldsymbol{\theta}, \mathbf{x}_i)] - C(\boldsymbol{\theta}_A, \mathbf{x}_i)\right] \le G(n), \qquad G(n) \in \mathcal{O}(1/b^n), \quad b > 1,$$
     implying $\Pr_{\boldsymbol{\theta}_A}[|\mathbb{E}_{\boldsymbol{\theta}}[C(\boldsymbol{\theta}, \mathbf{x}_i)] - C(\boldsymbol{\theta}_A, \mathbf{x}_i)| \ge \delta] \le G(n)/\delta^2$, and a **narrow gorge** if a local minimum lies $\delta(n) \in \Omega(1/\operatorname{poly}(n))$ below the mean.
   - **Dependencies / Caveats:** `Eq. (4)` is verified for the QNN cost function; internal equation numbers within `Definitions 3 & 4` carry `[unverified equation number]` due to minor numbering shifts across arXiv versions. Links gradient BPs (`Definition 3`) to cost concentration (`Definition 4`) following Arrasmith et al. (2022).

3. **[ESTABLISHED] `[Kairon et al., 2026, Lemmas 1 & 2]`** (Appendix A.1):
   - **Statement (Conditional-to-Total Variance Transfer):** `Lemma 1` proves that if $\forall \mathbf{x}_i:\, \operatorname{Var}_{\mathbf{x}_j}[f(\mathbf{x}_i, \mathbf{x}_j) \mid \mathbf{x}_i] \le F(n)$ and $f$ is symmetric in $(\mathbf{x}_i, \mathbf{x}_j)$, then $\operatorname{Var}_{\mathbf{x}_i, \mathbf{x}_j}[f(\mathbf{x}_i, \mathbf{x}_j)] \le 2 F(n)$. `Lemma 2` proves that if $\forall \mathbf{x}_i:\, \operatorname{Var}_{\mathbf{x}_j}[f(\mathbf{x}_i, \mathbf{x}_j) \mid \mathbf{x}_i] \ge G(n)$, then $\operatorname{Var}_{\mathbf{x}_i, \mathbf{x}_j}[f(\mathbf{x}_i, \mathbf{x}_j)] \ge G(n)$ directly (without requiring symmetry).
   - **Dependencies / Caveats:** `[unverified equation number]`.

4. **[ESTABLISHED] `[Kairon et al., 2026, Theorem 1]`** (Section III, Eqs. (4) & (9), proved in Appendix A.2):
   - **Statement (Bidirectional Bound-Transfer Theorem):** Given a QNN as defined in `Eq. (4)` (with global projector observable $O = \rho_0$) that follows either an asymptotic exponential upper bound (BP / cost concentration landscape) or a polynomial lower bound (BP-free landscape), substituting the variational parameters $\boldsymbol{\theta} \mapsto \mathbf{x}$ in $W(\boldsymbol{\theta})$ yields a quantum kernel $k(\mathbf{x}, \mathbf{x}') = \operatorname{Tr}[W(\mathbf{x}) \rho_0 W^\dagger(\mathbf{x}) W(\mathbf{x}') \rho_0 W^\dagger(\mathbf{x}')]$ as defined by `Eq. (9)` such that the variance bounds transfer directly to the quantum kernel variance — establishing bidirectional equivalence between BP / BP-free QNNs and EC / EC-free fidelity quantum kernels.
   - **Dependencies / Caveats:** Strictly requires the fidelity-kernel observable identification $O = \rho_0$ and distributional correspondence under $\boldsymbol{\theta} \mapsto \mathbf{x}$. `Eq. (4)` and `Eq. (9)` are verified; internal Appendix A.2 equations beyond `Eqs. (4), (9)` carry `[unverified equation number]`.

---

## 4. Proof Techniques & Dependencies

- **Cost-Concentration-to-BP Equivalence:** Uses Arrasmith et al. (2022) to relate gradient-variance barren plateaus (`Definition 3`) to landscape cost concentration (`Definition 4`), casting both phenomena in terms of scalar expectation variances over parameter draws.
- **Total-Variance Decomposition & Symmetry (`Lemmas 1 & 2`, Appendix A.1):** Applies the law of total variance $\operatorname{Var}(f(\mathbf{x}_i, \mathbf{x}_j)) = \mathbb{E}_{\mathbf{x}_i}[\operatorname{Var}_{\mathbf{x}_j}(f \mid \mathbf{x}_i)] + \operatorname{Var}_{\mathbf{x}_i}[\mathbb{E}_{\mathbf{x}_j}(f \mid \mathbf{x}_i)]$ combined with symmetry $f(\mathbf{x}_i, \mathbf{x}_j) = f(\mathbf{x}_j, \mathbf{x}_i)$ (`Lemma 1`) and direct conditional-variance averaging (`Lemma 2`) to show that bounding the conditional variance over a single input suffices to upper-bound ($\le 2F(n)$) or lower-bound ($\ge G(n)$) the joint variance over $(\mathbf{x}_i, \mathbf{x}_j)$.
- **Circuit-to-Kernel Embedding (`Theorem 1`, Eqs. (4) & (9), Appendix A.2):** Identifies the QNN expectation $\operatorname{Tr}[W(\boldsymbol{\theta}) U(\mathbf{x}) \rho_0 U^\dagger(\mathbf{x}) W^\dagger(\boldsymbol{\theta}) O]$ (`Eq. (4)`) with the fidelity kernel $\operatorname{Tr}[W(\mathbf{x}) \rho_0 W^\dagger(\mathbf{x}) W(\mathbf{x}') \rho_0 W^\dagger(\mathbf{x}')]$ (`Eq. (9)`) upon choosing $O = \rho_0$ and substituting $\boldsymbol{\theta} \mapsto \mathbf{x}$ (or $\mathbf{x}'$), allowing direct transfer of upper and lower variance bounds.

---

## 5. Limitations & Open Gaps

1. **Restricted to Fidelity Quantum Kernels (`Theorem 1`):** Because the equivalence relies on setting $O = \rho_0 = |0\rangle\langle 0|^{\otimes n}$ (a global rank-1 projector), it does **not** directly cover **projected quantum kernels** (which evaluate local reduced density matrices $\operatorname{Tr}_{B}[\rho(\mathbf{x})]$ or local observables) or general non-fidelity kernel constructions.
2. **Parameter-to-Data Distributional Matching:** Real-world data distributions $\mathcal{D}$ on $\mathcal{X}$ can be strongly non-uniform, low-dimensional, or correlated across coordinates, violating the uniform independent parameter-sampling distribution typically assumed in BP proofs unless reparameterized.
3. **Projected Kernels & Generalization Gap `[OPEN HYPOTHESIS]`:** Whether a quantitative equivalence (or strict separation) holds between local-observable QNNs and projected quantum kernels—especially regarding the trade-off between avoiding EC, maintaining low effective rank for generalization, and resisting classical simulation (`sweke2025potential`, `angrisani2025classically`)—remains an open theoretical question.

---

## 6. Connections to Repository Research

- **Core Input to the Trade-off Analysis (`research/frameworks/concentration-generalization-trainability-tradeoff.md`):** Directly supports [`research/frameworks/concentration-generalization-trainability-tradeoff.md`](../../research/frameworks/concentration-generalization-trainability-tradeoff.md) (active; Theorems 3–5 under `ESC-004` review) and [`research/OPEN_QUESTIONS.md`](../../research/OPEN_QUESTIONS.md) (`OQ-002`, `OQ-003`).
- **Unifying the M4 Trilemma:** `kairon2026equivalence` (`Theorem 1`) supplies the exact mathematical bridge equating **variational trainability** (BP-freedom) and **kernel usability** (EC-freedom) for fidelity kernels:
  1. Exponentially concentrating fidelity kernels map to barren-plateau QNNs (requiring exponential measurement shots to resolve differences from $\mu_k$);
  2. Avoiding EC in a fidelity kernel forces the underlying embedding unitary to have BP-free structure (e.g., shallow/local structure or polynomially bounded DLA), which by `goh2025lie` and `angrisani2025classically` pushes the model toward classically simulable regimes unless protected by data-state complexity or non-trivial spectral structure (`sweke2025potential`).

---

## References

- Primary source (`kairon2026equivalence`): verified entry consolidated in [`bibliography/references.bib`](../../bibliography/references.bib) (DOI `10.1103/6hbr-kj64`, `arXiv:2501.07433`).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention.
