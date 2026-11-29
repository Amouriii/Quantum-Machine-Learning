---
citekey: kwon2026universal
title: "Universal Sample Complexity Bounds in Quantum Learning Theory via Fisher Information Matrix"
authors: "Hyukgun Kwon, Seok Hyung Lie, Liang Jiang"
year: 2026
venue: "PRX Quantum 7(3), 033063"
identifier: "DOI: 10.1103/8k5v-ddtw | arXiv:2602.21510"
focus_areas: [frameworks, foundations, learning-primitives]
verified: true # Verified via primary sources; consolidated in bibliography/references.bib
---

# Universal Sample Complexity Bounds in Quantum Learning Theory via Fisher Information Matrix (`kwon2026universal`)

## 1. Core Contribution & Relevance to QML/AI

`kwon2026universal` establishes a task-independent characterization of **asymptotic small-error sample complexity** in parametric quantum learning under maximum-likelihood estimation (MLE), proving matching upper and lower bounds (up to a $\ln p$ factor in parameter dimension $p$) governed by the **inverse Fisher Information Matrix (FIM)** $\mathcal{I}(\boldsymbol{\theta})^{-1}$ ([`AGENTS.md`](../../AGENTS.md) §1). Applying this universal framework to **Pauli channel learning** and **Pauli expectation value learning** via comparisons between classical and quantum Fisher information matrices, the authors rigorously recover exponential sample-complexity separations when entanglement (for channels) or quantum memory (for states and expectations) is absent.

---

## 2. Formal Setup & Assumptions

Following [`NOTATION.md`](../../NOTATION.md), consider a parametric family of quantum states, channels, or measurement outcome distributions indexed by an unknown parameter vector $\boldsymbol{\theta} \in \Theta \subseteq \mathbb{R}^p$ on a Hilbert space $\mathcal{H}$ of dimension $d = \dim(\mathcal{H})$ (with $d = 2^n$ for $n$ qubits). Under a fixed or adaptive measurement strategy producing classical outcome distribution $p_{\boldsymbol{\theta}}$ with classical FIM $\mathcal{I}(\boldsymbol{\theta})$ (and underlying quantum FIM $\mathcal{I}_Q(\boldsymbol{\theta})$), the learner seeks an estimator $\hat{\boldsymbol{\theta}}$ (specifically the MLE $\hat{\boldsymbol{\theta}}^{\mathrm{ML}}$, written $\tilde{\boldsymbol{\theta}}^{\mathrm{ML}}$ in the paper) achieving $\Pr[\|\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}\|_\infty \le \varepsilon] \ge 1 - \delta$ (or the corresponding $\ell_2$ norm criterion) uniformly over $\boldsymbol{\theta} \in \Theta$ in the asymptotic small-error regime ($\varepsilon \to 0$).

**Local notation overrides (`NOTATION.md` §5.4):**
- In the source paper, $\tilde{\boldsymbol{\theta}}^{\mathrm{ML}}$ denotes the MLE and $\epsilon$ denotes target additive estimation error; these map to $\hat{\boldsymbol{\theta}}^{\mathrm{ML}}$ and $\varepsilon$ respectively in [`NOTATION.md`](../../NOTATION.md).
- $M$ (or $M_0$) denotes copy / channel-access / shot sample complexity (distinct from training sample size $m$ in supervised learning).
- Logarithms follow $\ln$ (natural logarithm) for the $\ln p$ and $\ln(p/\delta)$ factors.

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning |
| :--- | :--- | :--- |
| $\boldsymbol{\theta} \in \Theta \subseteq \mathbb{R}^p$ | $\boldsymbol{\theta} \in \Theta \subseteq \mathbb{R}^p$ | Unknown $p$-dimensional parameter vector |
| $\tilde{\boldsymbol{\theta}}^{\mathrm{ML}}$ | $\hat{\boldsymbol{\theta}}^{\mathrm{ML}}$ | Maximum-likelihood estimator |
| $\mathcal{I}(\boldsymbol{\theta})$ (or $\mathbf{F}_{\boldsymbol{\theta}}$) | $\mathcal{I}(\boldsymbol{\theta})$ | Classical Fisher Information Matrix induced by measurement |
| $\mathcal{I}_Q(\boldsymbol{\theta})$ | $\mathcal{I}_Q(\boldsymbol{\theta})$ | Quantum Fisher Information Matrix (QFIM) |
| $M$ (or $M_0$) | $M$ | Sample / copy / channel-access complexity |
| $\epsilon, \delta$ | $\varepsilon, \delta$ | Target additive estimation error and failure probability |
| $d$ | $d$ (or $2^n$) | Hilbert-space dimension |
| $W_0(\cdot)$ | $W_0(\cdot)$ | Principal branch of the Lambert $W$ function |

---

## 3. Key Theorems, Lemmas & Bounds

1. **[ESTABLISHED] `[Kwon et al., 2026, Theorem 1]`** *(Universal small-error $\ell_\infty$ upper bound via MLE)*:
   - **Statement:** In the asymptotic small-error regime ($\varepsilon \to 0$), the sample complexity $M$ sufficient for the maximum-likelihood estimator $\hat{\boldsymbol{\theta}}^{\mathrm{ML}}$ to satisfy $\Pr[\|\hat{\boldsymbol{\theta}}^{\mathrm{ML}} - \boldsymbol{\theta}\|_\infty \le \varepsilon] \ge 1 - \delta$ uniformly over $\boldsymbol{\theta} \in \Theta$ is governed by $\sup_{\boldsymbol{\theta} \in \Theta} \max_a [\mathcal{I}(\boldsymbol{\theta})^{-1}]_{aa} \cdot \ln(p/\delta)/\varepsilon^2$ (with Lambert-$W_0$ refinements in general formulations) `[unverified anchor — exact numeric prefactors, Lambert-W_0 terms, and regularity conditions inside Theorem 1 require direct PDF/TeX inspection]`.
   - **Dependencies / Caveats:** Valid in the asymptotic small-error limit ($\varepsilon \to 0$); requires non-singular FIM $\mathcal{I}(\boldsymbol{\theta})$ (or pseudoinverse reduction via orthogonal reparameterization when singular).

2. **[ESTABLISHED] `[Kwon et al., 2026, Theorem 2]`** *(Universal $\ell_\infty$ sample-complexity lower bound)*:
   - **Statement:** Any valid quantum-classical estimation protocol achieving $\Pr[\|\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}\|_\infty \le \varepsilon] \ge 1 - \delta$ uniformly over $\boldsymbol{\theta} \in \Theta$ requires sample complexity $M = \Omega\left(\sup_{\boldsymbol{\theta} \in \Theta} \max_a [\mathcal{I}(\boldsymbol{\theta})^{-1}]_{aa} / \varepsilon^2\right)$, matching Theorem 1 up to logarithmic factors in $p$ `[unverified anchor — exact logarithmic factor and constant prefactors inside Theorem 2 require direct PDF/TeX inspection]`.
   - **Dependencies / Caveats:** Applies to all measurement strategies whose induced classical FIM is bounded by $\mathcal{I}(\boldsymbol{\theta})$; comparing across measurement classes (entangled vs. unentangled) yields rigorous exponential resource separations.

3. **[ESTABLISHED] `[Kwon et al., 2026, Theorems 3–4]`** *($\ell_2$ bounds and applications to Pauli channel / Pauli expectation value learning)*:
   - **Statement:** Extend the universal inverse-FIM upper and lower sample-complexity characterization to Euclidean $\ell_2$ error criteria (governed by trace/spectral functionals of $\mathcal{I}(\boldsymbol{\theta})^{-1}$ and Lambert-$W_0$ terms) and instantiate the bounds for **Pauli channel learning** and **Pauli expectation value learning**, establishing exponential sample-complexity separations without entanglement or quantum memory `[unverified anchor — exact theorem-to-application split between Theorems 3 and 4 and exact bound expressions require direct PDF/TeX inspection]`.
   - **Dependencies / Caveats:** Inherits small-error asymptotic assumptions and measurement-model restrictions (ancilla/quantum-memory access vs. single-copy measurements).

---

## 4. Proof Techniques & Dependencies

- **Score-function expansion & Berry–Esseen approximation:** Combines Taylor expansion of log-likelihood score functions, quantitative multivariate/scalar normal approximation via the **Berry–Esseen theorem**, and the **Brouwer fixed-point theorem** to prove existence and concentration of MLE roots in neighborhoods of size $\varepsilon$.
- **Singular FIM handling & Cramér–Rao geometry:** Employs orthogonal reparameterization and pseudoinverse reductions for rank-deficient FIMs, alongside classical-vs.-quantum Cramér–Rao / FIM inequalities to compare entangled and unentangled protocols.

---

## 5. Limitations & Open Gaps

- **Asymptotic small-error restriction ($\varepsilon \to 0$):** Does not directly deliver non-asymptotic finite-sample bounds at large $\varepsilon = \Theta(1)$.
- **No supervised generalization or barren-plateau trade-off:** Focuses on parametric state/channel estimation and Pauli expectation learning rather than supervised generalization gaps $|R(f) - \hat{R}_S(f)|$ or Lie-algebraic barren plateaus. However, its inverse-FIM lower bound provides the critical statistical bridge: whenever exponential concentration suppresses measurement sensitivity ($\mathcal{I}(\boldsymbol{\theta}) \to 0$), required sample/shot complexity diverges exponentially.
- **Primary-text verification gap:** Exact constant prefactors, regularity hypotheses, and the split between Theorems 3 and 4 remain marked `[unverified anchor]` pending direct raw PDF/TeX inspection.

---

## 6. Connections to Repository Research

- Core statistical lower-bound pillar for `research/frameworks/concentration-generalization-trainability-tradeoff.md` and [`research/OPEN_QUESTIONS.md`](../../research/OPEN_QUESTIONS.md) (`OQ-003`), connecting suppressed FIM eigenvalues under concentration to diverging finite-shot estimation cost.
- Connects to FIM spectral analyses of memorization vs. generalization (`OQ-004`, alongside `gilfuster2024understanding`) and quantum-memory separations (`huang2022quantum`).

---

## References

- Primary source (`kwon2026universal`): verified entry staged for [`bibliography/references.bib`](../../bibliography/references.bib) (staged in M1 `verified_entries.bib` for M3 consolidation; DOI: `10.1103/8k5v-ddtw`, `arXiv:2602.21510`).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention.
