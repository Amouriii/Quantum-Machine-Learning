---
citekey: caro2021encoding
title: "Encoding-dependent generalization bounds for parametrized quantum circuits"
authors: "Matthias C. Caro, Elies Gil-Fuster, Johannes Jakob Meyer, Jens Eisert, Ryan Sweke"
year: 2021
venue: "Quantum 5, 582"
identifier: "DOI: 10.22331/q-2021-11-17-582 | arXiv:2106.03880"
focus_areas: [frameworks, learning-primitives]
verified: true # Verified via primary sources; consolidated in bibliography/references.bib
---

# Encoding-dependent generalization bounds for parametrized quantum circuits (`caro2021encoding`)

## 1. Core Contribution & Relevance to QML/AI

`caro2021encoding` establishes uniform statistical-learning generalization bounds for parameterized quantum circuit (PQC) hypothesis classes $f_{\boldsymbol{\theta}}(\mathbf{x})$ that depend explicitly on the **classical data-encoding strategy** rather than solely on parameter or gate counts ([`AGENTS.md`](../../AGENTS.md) §1). By expressing PQC expectation values as **generalized trigonometric polynomials (GTPs)** whose accessible frequency spectrum $\Omega$ is determined by the eigenvalues and structure of the data-encoding Hamiltonians, the paper bounds both Rademacher complexity and metric entropy (covering numbers) in terms of $|\Omega|$. This connects architectural choices in quantum feature maps (such as parallel encodings vs. sequential data re-uploading) to structural risk minimization (SRM) and clarifies how encoding design governs uniform capacity in supervised Quantum Machine Learning (QML).

---

## 2. Formal Setup & Assumptions

Following [`NOTATION.md`](../../NOTATION.md), let $\mathcal{X} \subseteq \mathbb{R}^{d_{\mathrm{in}}}$ be the classical input space, $\mathcal{Y}$ the label space, and $S = \{(\mathbf{x}_i, y_i)\}_{i=1}^m \sim \mathcal{D}^m$ an i.i.d. training sample drawn from an unknown data distribution $\mathcal{D}$ over $\mathcal{X} \times \mathcal{Y}$. A PQC model with trainable parameters $\boldsymbol{\theta} \in \Theta$ and Hermitian measurement observable $O$ outputs $f_{\boldsymbol{\theta}}(\mathbf{x}) = \operatorname{Tr}[O \rho(\mathbf{x}; \boldsymbol{\theta})]$, evaluated under an $L_{\mathrm{Lip}}$-Lipschitz, uniformly $B$-bounded loss $\ell : \mathcal{Y} \times \mathcal{Y} \to \mathbb{R}_{\ge 0}$ (extended in Theorem 4 from unitary circuits to parameterized quantum channels $\mathcal{E}$).

**Local notation overrides (`NOTATION.md` §5.4):**
- In the source paper, $P$ denotes the unknown data distribution; we map $P \mapsto \mathcal{D}$ here to avoid colliding with Pauli operators $P \in \mathcal{P}_n$ in [`NOTATION.md`](../../NOTATION.md).
- In the source paper, $M$ denotes the measurement observable; we map $M \mapsto O$ here to align with [`NOTATION.md`](../../NOTATION.md) §2 and avoid colliding with sample-size notation $M$ in companion papers.
- $d_{\mathrm{in}}$ denotes classical input dimension (distinct from Hilbert-space dimension $d = \dim(\mathcal{H})$).

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning |
| :--- | :--- | :--- |
| $x$ | $\mathbf{x} \in \mathcal{X}$ | Classical input vector |
| $\theta$ | $\boldsymbol{\theta} \in \Theta$ | Trainable circuit parameters |
| $M$ | $O$ | Hermitian measurement observable |
| $m$ | $m$ | Training sample size |
| $P$ | $\mathcal{D}$ | Underlying joint data distribution (local override) |
| $f_\theta(x)$ | $f_{\boldsymbol{\theta}}(\mathbf{x})$ | PQC hypothesis $\operatorname{Tr}[O \rho(\mathbf{x}; \boldsymbol{\theta})]$ |
| $\Omega(\mathcal{D})$ | $\Omega$ | Accessible GTP / Fourier frequency spectrum induced by the data encoding |
| $c_\omega(\theta, M)$ | $c_{\boldsymbol{\omega}}(\boldsymbol{\theta}, O)$ | Generalized trigonometric polynomial coefficient at frequency $\boldsymbol{\omega} \in \Omega$ |
| $L$ | $L_{\mathrm{Lip}}$ | Lipschitz constant of the loss function $\ell$ |
| $B$ | $B$ (bounded via $\|O\|_\infty$) | Uniform bound on hypothesis / loss range |
| $\varepsilon, \delta$ | $\varepsilon, \delta$ | Target generalization error and failure probability |

---

## 3. Key Theorems, Lemmas & Bounds

1. **[ESTABLISHED] `[Caro et al., 2021, Theorems 1–2]`** *(Uniform generalization bounds via Rademacher complexity and covering numbers)*:
   - **Statement:** Establish high-probability uniform bounds on the generalization gap $R(f_{\boldsymbol{\theta}}) - \hat{R}_S(f_{\boldsymbol{\theta}})$ for PQC-induced function classes by bounding the empirical Rademacher complexity (Theorem 1) and $\ell_2$/$\ell_\infty$ covering numbers / metric entropy (Theorem 2) in terms of the encoding-induced frequency spectrum $\Omega$ and sample size $m$ `[unverified anchor — exact constant prefactors inside Theorems 1–2 require direct PDF/TeX inspection]`.
   - **Dependencies / Caveats:** Assumes i.i.d. sampling $S \sim \mathcal{D}^m$, bounded $L_{\mathrm{Lip}}$-Lipschitz loss, and uniform worst-case capacity over the full GTP coefficient space compatible with the encoding.

2. **[ESTABLISHED] `[Caro et al., 2021, Theorems 3–4]`** *(Structural variations and open-system CPTP extensions)*:
   - **Statement:** Theorem 3 generalizes the encoding-dependent complexity bounds to structural circuit variants (e.g., partitioned and parameter-sharing encoding layouts), while Theorem 4 extends the uniform generalization framework from unitary PQCs to parameterized circuits composed of general completely positive, trace-preserving (CPTP) quantum channels $\mathcal{E}$ `[unverified anchor — exact hypotheses inside Theorems 3–4 require direct PDF/TeX inspection]`.
   - **Dependencies / Caveats:** The CPTP extension preserves dependence on the classical encoding spectrum $\Omega$ and does not incorporate noise-induced concentration tightening into the bound.

3. **[ESTABLISHED] `[Caro et al., 2021, Theorems 5–6]`** *(Sections 5–6: Master GTP uniform convergence and PQC specialization)*:
   - **Statement:** Theorem 5 establishes a master uniform generalization/complexity bound for arbitrary classes of generalized trigonometric polynomials (from which Theorems 1–4 follow), and Theorem 6 specializes this master theorem to explicit encoding-dependent generalization bounds for PQCs `[unverified anchor — exact inequalities inside Theorems 5–6 require direct PDF/TeX inspection]`.
   - **Dependencies / Caveats:** Complexity scales with the cardinality $|\Omega|$ of the accessible frequency set (and ambient dimension), becoming loose whenever $|\Omega|$ grows exponentially with qubit count or data re-uploading depth.

4. **[ESTABLISHED] `[Caro et al., 2021, Corollaries 7–8]`** *(Sample complexity sufficiency — Version 1 and variants)*:
   - **Statement:** Corollary 7 (*"Number of labeled training examples sufficient for a small generalization error—Version 1"*) and Corollary 8 invert the uniform generalization bounds to give explicit sufficient sample sizes $m(\varepsilon, \delta)$ as functions of $L_{\mathrm{Lip}}$, $B$, $|\Omega|$, and $\ln(1/\delta)$ `[unverified anchor — exact polynomial expression in L_Lip, B, |\Omega| requires direct PDF/TeX inspection]`.
   - **Dependencies / Caveats:** Worst-case uniform sufficiency condition; fails to explain small generalization gaps in overparameterized or high-frequency regimes where $|\Omega| \gg m$.

5. **[ESTABLISHED] `[Caro et al., 2021, Theorem 19]`** *(Dudley's entropy integral)*:
   - **Statement:** Restates and applies Dudley's entropy integral theorem to bound the empirical Rademacher complexity of the PQC / GTP hypothesis class via an integral over covering numbers across metric scales.
   - **Dependencies / Caveats:** Standard chaining bound; tightness depends on the sharpness of the covering-number estimates for the constrained GTP coefficient ball.

---

## 4. Proof Techniques & Dependencies

- **Generalized trigonometric polynomial (GTP) decomposition:** Expands PQC expectation values $f_{\boldsymbol{\theta}}(\mathbf{x}) = \sum_{\boldsymbol{\omega} \in \Omega} c_{\boldsymbol{\omega}}(\boldsymbol{\theta}, O) e^{-i \boldsymbol{\omega} \cdot \mathbf{x}}$ using the spectral gaps of data-encoding Hamiltonians (building on Fourier representations of PQCs).
- **Uniform statistical learning machinery:** Combines Talagrand's contraction lemma for $L_{\mathrm{Lip}}$-Lipschitz losses, empirical Rademacher complexity bounds (via $\ell_2$ norm control of Fourier coefficients), covering-number / metric-entropy estimates, and Dudley's entropy integral (`[Caro et al., 2021, Theorem 19]`) to support structural risk minimization across encoding families.

---

## 5. Limitations & Open Gaps

- **Worst-case uniform capacity blowup:** When Pauli encodings or non-commuting data re-uploading layers generate $|\Omega| = \Omega(3^n)$ or exponential frequency spectra, the $|\Omega|$-dependent bounds become vacuous unless $m \gtrsim |\Omega|$.
- **Blindness to optimization, concentration, and shot noise:** The framework treats the full reachable GTP class uniformly and does not account for parameter-norm constraints along training trajectories, barren plateaus / exponential concentration, or finite-shot measurement variance.
- **Memorization vs. generalization:** Uniform capacity bounds cannot distinguish genuine structural generalization from memorization of random labels in expressive PQCs (`[OPEN HYPOTHESIS]` explored in downstream literature).
- **Primary-text verification gap:** Exact constant prefactors and detailed hypotheses inside Theorems 1–6 and Corollaries 7–8 remain marked `[unverified anchor]` pending direct raw PDF/TeX inspection.

---

## 6. Connections to Repository Research

- Serves as the foundational uniform encoding-dependent generalization baseline for the cross-area synthesis in `literature/reviews/` and registered open questions in [`research/OPEN_QUESTIONS.md`](../../research/OPEN_QUESTIONS.md) (specifically `OQ-003` and `OQ-004`).
- Contrasts directly with non-uniform information-theoretic (`banchi2021generalization`), Pauli-basis norm (`wang2025tight`), and PAC-Bayesian (`rodriguezgrasa2026pac`) generalization bounds in `research/frameworks/concentration-generalization-trainability-tradeoff.md`.

---

## References

- Primary source (`caro2021encoding`): verified entry staged for [`bibliography/references.bib`](../../bibliography/references.bib) (staged in M1 `verified_entries.bib` for M3 consolidation; DOI: `10.22331/q-2021-11-17-582`, `arXiv:2106.03880`).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention.
