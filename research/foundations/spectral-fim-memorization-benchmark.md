---
title: "Spectral Fisher Information Diagnostics Separating Structured Generalization, Random-Label Memorization, and Trajectory Surrogates"
focus_area: foundations
status: draft
blocker: null
citations_verified: true
created: 2026-12-03
updated: 2026-12-07
---

<!-- Instantiated from templates/research-note.md with paths adjusted from ../ to ../../ (and ../OPEN_QUESTIONS.md inside research/) -->

# Spectral Fisher Information Diagnostics Separating Structured Generalization, Random-Label Memorization, and Trajectory Surrogates

## 1. Research Question & Scope

This note investigates Open Questions **`OQ-004`** and **`OQ-005`** in [`research/OPEN_QUESTIONS.md`](../OPEN_QUESTIONS.md), advancing theoretical Quantum Machine Learning (QML) for Artificial Intelligence ([`AGENTS.md`](../../AGENTS.md) §1):

> **Research Question 1 (`OQ-004` — Spectral Generalization vs. Memorization):** Can spectral functionals of the Classical or Quantum Fisher Information Matrix (`kwon2026universal`)—paired with embedding Gram conditioning (`gilfuster2024understanding`) and data-dependent PAC-Bayes perturbation proxies (`rodriguezgrasa2026pac`)—quantitatively distinguish benign structured generalization from polynomial-sample random-label memorization in expressive parameterized quantum circuits (PQCs) and data re-uploading quantum neural networks (`jerbi2023quantum`, `schuld2021effect`, `caro2021encoding`, `caro2022generalization`)?
>
> **Research Question 2 (`OQ-005` — Trajectory Surrogate Stability):** Along correlated variational gradient-descent trajectories beyond random initialization, do truncated low-weight Pauli propagation (`angrisani2025classically`, `rudolph2026pauli`), Lie-algebraic $\mathfrak{g}$-sim (`goh2025lie`), and Random Fourier Feature (`sweke2025potential`) classical surrogates remain accurate, or do optimization-induced Pauli-path correlations drive non-trivial prediction drift?

**Governance & Cross-Links (`ESC-002`, `ESC-004`):**
- Following the resolved primary-text guard [`ESC-002`](../../escalations/resolved/ESC-002-raw-pdf-subanchor-audit.md) (Option B), all `[ESTABLISHED]` claims cite only verified anchors in [`bibliography/references.bib`](../../bibliography/references.bib) (`literature/reviews/qml-theoretical-bottlenecks-survey.md` §7), quarantined leads `PV-001`–`PV-004` are strictly excluded, and all original derivations in Section 4 are labeled `[DERIVED — UNVERIFIED]` pending maintainer review.
- This investigation complements `OQ-003` in [`concentration-generalization-trainability-tradeoff.md`](../frameworks/concentration-generalization-trainability-tradeoff.md), which currently retains `status: blocked` under open ticket [`ESC-004`](../../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md) (*pending maintainer review of Theorems 3–5 fixed-readout hypotheses*). None of the results derived here depend on the blocked Theorems 3–5 in `tradeoff.md`; all required Fisher-matrix inequalities are proved directly from first principles below.

**Out of Scope:** Cryptographic separations (`liu2021rigorous`, `gyurik2024exponential`), multi-copy coherent quantum-memory bounds (`huang2022quantum`, `OQ-010`), and fault-tolerant error correction.

---

## 2. Notation & Assumptions

All symbols adhere to [`NOTATION.md`](../../NOTATION.md), with explicit local disambiguations declared below:

- **Hilbert space & data:** $n$-qubit Hilbert space $\mathcal{H}_n = (\mathbb{C}^2)^{\otimes n}$ of dimension $d = 2^n$; classical inputs $\mathbf{x} \in \mathcal{X} \subseteq [-\pi, \pi]^n$ and binary labels $y \in \mathcal{Y} = \{-1, +1\}$ drawn from $\mathcal{D}$ with marginal $\mathcal{D}_X$; i.i.d. training sample $S = \{(\mathbf{x}_i, y_i)\}_{i=1}^m \sim \mathcal{D}^m$ of size $m$ (with input support $S_X = \{\mathbf{x}_i\}_{i=1}^m$).
- **Circuits, re-uploading, and observables:**
  - Parameterized pure states $|\psi(\mathbf{x}; \boldsymbol{\theta})\rangle = U(\mathbf{x}; \boldsymbol{\theta})|0\rangle^{\otimes n} \in \mathcal{H}_n$ with $\boldsymbol{\theta} \in \Theta \subseteq \mathbb{R}^p$ (covering both single-encoding PQCs $U(\boldsymbol{\theta})V(\mathbf{x})|0\rangle^{\otimes n}$ and alternating data re-uploading circuits of depth $L_{\mathrm{enc}}$ or $L_{\mathrm{depth}}$).
  - Hermitian observable $O = O^\dagger$ with spectral norm $B_O := \|O\|_\infty > 0$, exact expectation predictor $f_{\boldsymbol{\theta}}(\mathbf{x}) := \langle \psi(\mathbf{x}; \boldsymbol{\theta}) | O | \psi(\mathbf{x}; \boldsymbol{\theta}) \rangle \in [-B_O, B_O]$, and canonical binary POVM $M_\pm := \frac{1}{2}(I_n \pm O / B_O)$ inducing $p_{\boldsymbol{\theta}}(\pm \mid \mathbf{x}) = \frac{1}{2}(1 \pm f_{\boldsymbol{\theta}}(\mathbf{x})/B_O)$.
- **Classical & Quantum Fisher Information Matrices:**
  - Pointwise per-shot binary-POVM Classical Fisher Information Matrix (CFIM) $\mathcal{I}_1(\boldsymbol{\theta} \mid \mathbf{x}) \in \mathbb{R}^{p \times p}$, empirical sample-averaged CFIM $\hat{\mathcal{I}}_1(\boldsymbol{\theta}) := \frac{1}{m}\sum_{i=1}^m \mathcal{I}_1(\boldsymbol{\theta} \mid \mathbf{x}_i)$, and population CFIM $\mathcal{I}_1(\boldsymbol{\theta}) := \mathbb{E}_{\mathbf{x} \sim \mathcal{D}_X}[\mathcal{I}_1(\boldsymbol{\theta} \mid \mathbf{x})]$.
  - Pointwise pure-state Quantum Fisher Information Matrix (QFIM) $\mathcal{I}_Q(\boldsymbol{\theta} \mid \mathbf{x}) \in \mathbb{R}^{p \times p}$, sample-averaged QFIM $\hat{\mathcal{I}}_Q(\boldsymbol{\theta}) := \frac{1}{m}\sum_{i=1}^m \mathcal{I}_Q(\boldsymbol{\theta} \mid \mathbf{x}_i)$ (written $\mathcal{I}_Q(\boldsymbol{\theta})$ when context on $S_X$ vs. $\mathcal{D}_X$ is clear), and population QFIM $\mathcal{I}_Q(\boldsymbol{\theta}) := \mathbb{E}_{\mathbf{x} \sim \mathcal{D}_X}[\mathcal{I}_Q(\boldsymbol{\theta} \mid \mathbf{x})]$.
- **Explicit Local Overrides (`NOTATION.md` §5.4):**
  - $m$ denotes training sample size vs. $M_{\mathrm{shots}}$ (shots per circuit evaluation) and $M_{\mathrm{RFF}}$ (Random Fourier Features sample count).
  - $L_{\mathrm{depth}}$ (variational layer count) vs. $L_{\mathrm{enc}}$ (re-uploading encoding layer count) vs. $L_{\mathrm{Lip}}$ (loss Lipschitz constant).
  - $W \in \mathbb{R}^{m \times m}$ denotes the state-overlap Gram matrix $W_{ij} = \operatorname{Tr}[\rho(\mathbf{x}_i)\rho(\mathbf{x}_j)] = |\langle\psi(\mathbf{x}_i)|\psi(\mathbf{x}_j)\rangle|^2$ (`gilfuster2024understanding`), distinct from trainable blocks $W^{(\ell)}(\boldsymbol{\theta})$.
  - $\mathbb{P}_{\mathrm{prior}}, \mathbb{Q}_{\mathrm{post}}$ denote PAC-Bayes prior and posterior distributions (`rodriguezgrasa2026pac`), avoiding collision with $n$-qubit Pauli strings $P_\alpha \in \mathcal{P}_n$ and register $Q$.
  - $k \in \mathbb{N}$ denotes the Pauli-weight truncation cutoff ($\operatorname{wt}(P_\alpha) \le k$) in Pauli propagation (`angrisani2025classically`, `rudolph2026pauli`), distinct from eigenvalue index $k \in \{1,\dots,p\}$ in Fisher spectra.
  - All entropies $H$, mutual informations $I$, and KL divergences $D_{\mathrm{KL}}$ use the **natural logarithm $\ln$** (measured in **nats**).
- **Standing assumptions for Proposition 1:** For fixed $\boldsymbol{\theta}$ in the open parameter interior $\Theta^\circ \subseteq \mathbb{R}^p$, the state map $\boldsymbol{\theta}' \mapsto |\psi(\mathbf{x}; \boldsymbol{\theta}')\rangle$ is $C^1$ on a neighborhood of $\boldsymbol{\theta}$ for every $\mathbf{x} \in S_X$ (or $\mathcal{D}_X$-a.s.), and conditional interiority $|f_{\boldsymbol{\theta}}(\mathbf{x})| < B_O$ holds on $S_X$ (resp. $\mathcal{D}_X$-a.s.) so that $p_{\boldsymbol{\theta}}(\pm \mid \mathbf{x}) \in (0, 1)$.

---

## 3. Established Background

- **[ESTABLISHED]** *(Random-label memorization critique)* — `[Gil-Fuster et al., 2024, Theorems 1–2 & Appendix A]` (`gilfuster2024understanding`): Polynomial-size quantum circuits and PQCs can memorize arbitrary random label assignments on $m = \mathcal{O}(\operatorname{poly}(n))$ unknown quantum states whenever the pairwise state-overlap Gram matrix $W_{ij} = \operatorname{Tr}[\rho(\mathbf{x}_i)\rho(\mathbf{x}_j)]$ is sufficiently well-conditioned (`Theorem 1`), proving that uniform capacity bounds fail to distinguish benign generalization from memorization.
- **[ESTABLISHED]** *(Uniform capacity bounds and trajectory blindness)* — `[Caro et al., 2021, Theorems 1–6 & Corollaries 7–8]` (`caro2021encoding`), `[Caro et al., 2022, Theorems 1–5 & Appendices A, B, C.1]` (`caro2022generalization`), and `[Wang and Wu, 2025, Theorem 1, Lemma A.1, Theorem A.1 & Appendix B]` (`wang2025tight`, preprint): Encoding-frequency bounds scale with $|\Omega|$, gate-count bounds scale as $\mathcal{O}(\sqrt{p/m})$ (or via modified-gate count $K_{\mathrm{eff}}$), and Pauli-transfer-matrix (PTM) linear bounds scale as $\mathcal{O}(L_{\mathrm{Lip}}B_O/\sqrt{m} + C_\ell\sqrt{\ln(2/\delta)/m})$ independently of $n$ and $L_{\mathrm{depth}}$, providing no mechanism to separate structured learning from random-label fitting.
- **[ESTABLISHED]** *(Non-uniform PAC-Bayesian and information-theoretic bounds)* — `[Banchi et al., 2021, Sections II, III.1–III.2, IV.1–IV.2 & Theorem 1]` (`banchi2021generalization`) and `[Rodriguez-Grasa et al., 2026, Theorems 1–5 & Appendices A, C, D]` (`rodriguezgrasa2026pac`, preprint): Data-dependent generalization scales with order-$2$ Rényi mutual information $I_2(X:Q)$ (for fixed embeddings) or with $D_{\mathrm{KL}}(\mathbb{Q}_{\mathrm{post}} \| \mathbb{P}_{\mathrm{prior}})$, Process Matrix / PTM parameter norms, and empirical margin degradation under Gaussian perturbations across layered and data re-uploading circuits.
- **[ESTABLISHED]** *(Universal inverse-FIM sample complexity)* — `[Kwon et al., 2026, Theorems 1–4 & Appendix B.4]` (`kwon2026universal`): In regular fixed finite-dimensional parametric protocols, small-error maximum-likelihood sample complexity is governed up to logarithmic factors in $p$ by diagonal entries of the inverse Fisher Information Matrix $\mathcal{I}(\boldsymbol{\theta})^{-1}$ (and via CFIM vs. QFIM gaps under single-copy vs. entangled protocols).
- **[ESTABLISHED]** *(Fourier expressivity and data re-uploading separation)* — `[Schuld et al., 2021, Section I Eq. (1), Sections II.1–II.3 & Section III]` (`schuld2021effect`) and `[Jerbi et al., 2023, Eqs. (1)–(2), (5), Section III.1, Proposition 1 & Theorems 1–2]` (`jerbi2023quantum`): Data-encoding eigenvalues fix the accessible Fourier frequency set $\Omega$ (which expands linearly across $L_{\mathrm{enc}}$ re-uploading layers), and sequential data re-uploading achieves an exponential sample-complexity separation ($\mathcal{O}(\log(d_{\mathrm{in}}/\delta))$ vs. $\Omega(2^{d_{\mathrm{in}}/4})$) over fixed implicit quantum kernels on structured parity regression.
- **[ESTABLISHED]** *(Classical surrogates: RFF, $\mathfrak{g}$-sim, and Pauli propagation)* — `[Sweke et al., 2025, Definition 1 Eq. (23), Definition 2, Lemmas 1–3 & Theorem 1]` (`sweke2025potential`), `[Goh et al., 2025, Definitions 1–6, Eq. (1), Results 1–4, Theorems 1–2 & Corollaries 1–2]` (`goh2025lie`), `[Angrisani et al., 2025, Definition 4, Theorems 1–2, 17, Proposition 31 & Corollary 41]` (`angrisani2025classically`), and `[Rudolph et al., 2026, Sections II.1–II.3 & III.1–III.3]` (`rudolph2026pauli`): Random Fourier Features dequantize PQC regression when the RKHS norm is polynomial and spectral weight is efficiently sampleable (`sweke2025potential`); $\mathfrak{g}$-sim exactly simulates polynomial-DLA circuits in $\mathcal{O}(L_{\mathrm{depth}}\dim(\mathcal{L}_\lambda)^2)$ time (`goh2025lie`); and weight-$k$ Pauli propagation achieves average-case MSE $\le (2/3)^{k+1}\|O\|_{\mathrm{Pauli},2}^2$ under independent locally scrambling layers (`angrisani2025classically`) and supports symbolic variational surrogates (`rudolph2026pauli`).

---

## 4. Theoretical Results & Derivations

The original derivations below are tagged `[DERIVED — UNVERIFIED]` and remain pending maintainer verification.

### 4.1 Binary-POVM CFIM–QFIM Monotonicity, Sample-Rank Ceiling & Spectral Diagnostics

#### Proposition 1 — [DERIVED — UNVERIFIED] Binary-POVM CFIM–QFIM Monotonicity, Sample-Rank Ceiling & Spectral Diagnostics

**Statement.** Under the standing assumptions of Section 2, let $|\partial_a \psi(\mathbf{x}; \boldsymbol{\theta})\rangle := \partial_{\theta_a}|\psi(\mathbf{x}; \boldsymbol{\theta})\rangle$ ($a \in \{1, \dots, p\}$) and define the pointwise pure-state QFIM and canonical binary-POVM CFIM on $M_\pm = \frac{1}{2}(I_n \pm O/B_O)$ by
$$[\mathcal{I}_Q(\boldsymbol{\theta} \mid \mathbf{x})]_{ab} := 4\operatorname{Re}\!\left(\langle \partial_a \psi(\mathbf{x};\boldsymbol{\theta}) | \partial_b \psi(\mathbf{x};\boldsymbol{\theta}) \rangle - \langle \partial_a \psi(\mathbf{x};\boldsymbol{\theta}) | \psi(\mathbf{x};\boldsymbol{\theta}) \rangle \langle \psi(\mathbf{x};\boldsymbol{\theta}) | \partial_b \psi(\mathbf{x};\boldsymbol{\theta}) \rangle\right),$$
$$\mathcal{I}_1(\boldsymbol{\theta} \mid \mathbf{x}) := \frac{\nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x})\,\nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x})^\top}{B_O^2 - f_{\boldsymbol{\theta}}(\mathbf{x})^2}\,.$$
On an empirical input sample $S_X = \{\mathbf{x}_1, \dots, \mathbf{x}_m\}$ of size $m$, set $\hat{\mathcal{I}}_1(\boldsymbol{\theta}) := \frac{1}{m}\sum_{i=1}^m \mathcal{I}_1(\boldsymbol{\theta} \mid \mathbf{x}_i)$ and $\hat{\mathcal{I}}_Q(\boldsymbol{\theta}) := \frac{1}{m}\sum_{i=1}^m \mathcal{I}_Q(\boldsymbol{\theta} \mid \mathbf{x}_i)$ (denoted $\mathcal{I}_Q(\boldsymbol{\theta})$ when $S_X$ is clear from context; analogously $\mathcal{I}_1(\boldsymbol{\theta}) := \mathbb{E}_{\mathbf{x}\sim\mathcal{D}_X}[\mathcal{I}_1(\boldsymbol{\theta}\mid \mathbf{x})]$ and $\mathcal{I}_Q(\boldsymbol{\theta}) := \mathbb{E}_{\mathbf{x}\sim\mathcal{D}_X}[\mathcal{I}_Q(\boldsymbol{\theta}\mid \mathbf{x})]$). Then:

1. **(Pointwise & Empirical CFIM–QFIM Loewner Monotonicity):** For every $\mathbf{x} \in S_X$,
   $$0 \preceq \mathcal{I}_1(\boldsymbol{\theta} \mid \mathbf{x}) \preceq \frac{\operatorname{Var}_{|\psi(\mathbf{x};\boldsymbol{\theta})\rangle}[O]}{B_O^2 - f_{\boldsymbol{\theta}}(\mathbf{x})^2}\,\mathcal{I}_Q(\boldsymbol{\theta} \mid \mathbf{x}) \preceq \mathcal{I}_Q(\boldsymbol{\theta} \mid \mathbf{x}),$$
   and hence $0 \preceq \hat{\mathcal{I}}_1(\boldsymbol{\theta}) \preceq \hat{\mathcal{I}}_Q(\boldsymbol{\theta})$ (and $0 \preceq \mathcal{I}_1(\boldsymbol{\theta}) \preceq \mathcal{I}_Q(\boldsymbol{\theta})$ under $\mathcal{D}_X$-averaging).
2. **(Sample-Rank Ceiling):** The empirical binary-POVM CFIM satisfies
   $$\operatorname{rank}(\hat{\mathcal{I}}_1(\boldsymbol{\theta})) \le \min(p, m).$$
   In particular, whenever $m < p$, $\hat{\mathcal{I}}_1(\boldsymbol{\theta})$ is strictly rank-deficient ($\det \hat{\mathcal{I}}_1(\boldsymbol{\theta}) = 0$) even when $\hat{\mathcal{I}}_Q(\boldsymbol{\theta})$ is full-rank.
3. **(Normalized Spectral & Extraction Diagnostics):** Let $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_p \ge 0$ denote the ordered eigenvalues of $\hat{\mathcal{I}}_1(\boldsymbol{\theta})$. Define:
   - the **normalized effective rank** (with $r_{\mathrm{eff}} := 0$ if $\hat{\mathcal{I}}_1(\boldsymbol{\theta}) = 0$):
     $$r_{\mathrm{eff}}(\hat{\mathcal{I}}_1) := \frac{\left(\sum_{k=1}^p \lambda_k\right)^2}{p \sum_{k=1}^p \lambda_k^2} = \frac{(\operatorname{Tr}[\hat{\mathcal{I}}_1])^2}{p \|\hat{\mathcal{I}}_1\|_F^2} \in \left[\frac{1}{p},\, \frac{\operatorname{rank}(\hat{\mathcal{I}}_1)}{p}\right] \subseteq \left[0,\, \frac{\min(p, m)}{p}\right];$$
   - the **truncated condition ratio** at relative cutoff $\tau_{\mathrm{cond}} = 10^{-6}$ (for $\lambda_1 > 0$):
     $$\kappa_{\mathrm{trunc}}(\hat{\mathcal{I}}_1) := \frac{\lambda_1}{\lambda_r} \in [1, 10^6], \qquad r := \max\{k \in \{1, \dots, p\} : \lambda_k \ge 10^{-6}\lambda_1\};$$
   - and the **Fisher extraction ratio** (for $\operatorname{Tr}[\hat{\mathcal{I}}_Q(\boldsymbol{\theta})] > 0$):
     $$\eta_F(\boldsymbol{\theta}) := \frac{\operatorname{Tr}[\hat{\mathcal{I}}_1(\boldsymbol{\theta})]}{\operatorname{Tr}[\hat{\mathcal{I}}_Q(\boldsymbol{\theta})]} \in [0, 1].$$

**Proof.**

*Part (1):* Fix $\mathbf{x} \in S_X$ and suppress $(\mathbf{x};\boldsymbol{\theta})$ momentarily, writing $|\psi\rangle = |\psi(\mathbf{x};\boldsymbol{\theta})\rangle$. Differentiating $\langle\psi|\psi\rangle = 1$ gives $\langle \partial_a\psi|\psi\rangle + \langle\psi|\partial_a\psi\rangle = 0$, so $\langle\psi|\partial_a\psi\rangle \in i\mathbb{R}$. Define the covariant derivative ket orthogonal to $|\psi\rangle$:
$$|D_a \psi\rangle := (I_n - |\psi\rangle\langle\psi|)|\partial_a \psi\rangle = |\partial_a\psi\rangle - \langle\psi|\partial_a\psi\rangle |\psi\rangle.$$
A direct expansion gives $\langle D_a\psi | D_b\psi\rangle = \langle\partial_a\psi|\partial_b\psi\rangle - \langle\partial_a\psi|\psi\rangle\langle\psi|\partial_b\psi\rangle$. Since $L_a := 2(|D_a\psi\rangle\langle\psi| + |\psi\rangle\langle D_a\psi|)$ satisfies $\partial_a(|\psi\rangle\langle\psi|) = \frac{1}{2}(L_a|\psi\rangle\langle\psi| + |\psi\rangle\langle\psi|L_a)$ (Braunstein–Caves pure-state Symmetric Logarithmic Derivative), we have $[\mathcal{I}_Q(\boldsymbol{\theta}\mid \mathbf{x})]_{ab} = \operatorname{Re}\operatorname{Tr}[|\psi\rangle\langle\psi| L_a L_b] = 4\operatorname{Re}\langle D_a\psi|D_b\psi\rangle$. For any $\mathbf{v} \in \mathbb{R}^p$, setting $|D_{\mathbf{v}}\psi\rangle := \sum_{a=1}^p v_a |D_a\psi\rangle$ and $|\partial_{\mathbf{v}}\psi\rangle := \sum_{a=1}^p v_a |\partial_a\psi\rangle$ yields
$$\mathbf{v}^\top \mathcal{I}_Q(\boldsymbol{\theta}\mid \mathbf{x}) \mathbf{v} = 4 \| |D_{\mathbf{v}}\psi\rangle \|_2^2 \ge 0.$$
Because $\langle\psi|\partial_{\mathbf{v}}\psi\rangle \in i\mathbb{R}$ and $f_{\boldsymbol{\theta}}(\mathbf{x}) = \langle\psi|O|\psi\rangle \in \mathbb{R}$, we have $2\operatorname{Re}(\langle\partial_{\mathbf{v}}\psi|\psi\rangle f_{\boldsymbol{\theta}}(\mathbf{x})) = 0$. Moreover $\langle D_{\mathbf{v}}\psi | f_{\boldsymbol{\theta}}(\mathbf{x}) I_n | \psi\rangle = f_{\boldsymbol{\theta}}(\mathbf{x})\langle D_{\mathbf{v}}\psi|\psi\rangle = 0$ by orthogonality. Hence
$$\mathbf{v}^\top \nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x}) = 2\operatorname{Re}\langle \partial_{\mathbf{v}}\psi | O | \psi\rangle = 2\operatorname{Re}\langle D_{\mathbf{v}}\psi | O | \psi\rangle = 2\operatorname{Re}\langle D_{\mathbf{v}}\psi | (O - f_{\boldsymbol{\theta}}(\mathbf{x}) I_n) | \psi\rangle.$$
Applying Cauchy–Schwarz gives
$$(\mathbf{v}^\top \nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x}))^2 \le 4 \| |D_{\mathbf{v}}\psi\rangle \|_2^2 \, \| (O - f_{\boldsymbol{\theta}}(\mathbf{x}) I_n)|\psi\rangle \|_2^2 = \left(\mathbf{v}^\top \mathcal{I}_Q(\boldsymbol{\theta}\mid \mathbf{x})\mathbf{v}\right) \operatorname{Var}_{|\psi\rangle}[O].$$
Because $B_O = \|O\|_\infty$, we have $O^2 \preceq B_O^2 I_n$, so $\operatorname{Var}_{|\psi\rangle}[O] = \langle\psi|O^2|\psi\rangle - f_{\boldsymbol{\theta}}(\mathbf{x})^2 \le B_O^2 - f_{\boldsymbol{\theta}}(\mathbf{x})^2$. On the interior $|f_{\boldsymbol{\theta}}(\mathbf{x})| < B_O$, the CFIM for $p_{\boldsymbol{\theta}}(\pm \mid \mathbf{x}) = \frac{1}{2}(1 \pm f_{\boldsymbol{\theta}}(\mathbf{x})/B_O)$ equals
$$\mathcal{I}_1(\boldsymbol{\theta}\mid \mathbf{x}) = \sum_{y\in\{+,-\}} p_{\boldsymbol{\theta}}(y\mid \mathbf{x}) \big(\nabla_{\boldsymbol{\theta}}\ln p_{\boldsymbol{\theta}}(y\mid \mathbf{x})\big)\big(\nabla_{\boldsymbol{\theta}}\ln p_{\boldsymbol{\theta}}(y\mid \mathbf{x})\big)^\top = \frac{\nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x})\,\nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x})^\top}{B_O^2 - f_{\boldsymbol{\theta}}(\mathbf{x})^2}.$$
Dividing the Cauchy–Schwarz inequality by $B_O^2 - f_{\boldsymbol{\theta}}(\mathbf{x})^2 > 0$ yields
$$0 \le \mathbf{v}^\top \mathcal{I}_1(\boldsymbol{\theta}\mid \mathbf{x})\mathbf{v} \le \frac{\operatorname{Var}_{|\psi\rangle}[O]}{B_O^2 - f_{\boldsymbol{\theta}}(\mathbf{x})^2}\,\mathbf{v}^\top \mathcal{I}_Q(\boldsymbol{\theta}\mid \mathbf{x})\mathbf{v} \le \mathbf{v}^\top \mathcal{I}_Q(\boldsymbol{\theta}\mid \mathbf{x})\mathbf{v} \qquad \forall \mathbf{v} \in \mathbb{R}^p.$$
Averaging this Loewner order over $i=1,\dots,m$ (or integrating against $\mathcal{D}_X$) preserves positive semidefiniteness, proving $0 \preceq \hat{\mathcal{I}}_1(\boldsymbol{\theta}) \preceq \hat{\mathcal{I}}_Q(\boldsymbol{\theta})$ and $0 \preceq \mathcal{I}_1(\boldsymbol{\theta}) \preceq \mathcal{I}_Q(\boldsymbol{\theta})$.

*Part (2):* Define the score vectors $\mathbf{u}_i := \nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x}_i) / \sqrt{m(B_O^2 - f_{\boldsymbol{\theta}}(\mathbf{x}_i)^2)} \in \mathbb{R}^p$ for $i=1,\dots,m$, and stack $\mathbf{u}_i^\top$ as the rows of $U \in \mathbb{R}^{m \times p}$. Then $\hat{\mathcal{I}}_1(\boldsymbol{\theta}) = \sum_{i=1}^m \mathbf{u}_i \mathbf{u}_i^\top = U^\top U$, so $\operatorname{rank}(\hat{\mathcal{I}}_1(\boldsymbol{\theta})) = \operatorname{rank}(U^\top U) = \operatorname{rank}(U) \le \min(p, m)$.

*Part (3):* Let $k_0 := \operatorname{rank}(\hat{\mathcal{I}}_1(\boldsymbol{\theta})) \le \min(p, m)$ and suppose $k_0 \ge 1$. Since $\lambda_k = 0$ for $k > k_0$, Cauchy–Schwarz on $(\lambda_1, \dots, \lambda_{k_0})$ gives $(\sum_{k=1}^{k_0} \lambda_k)^2 \le k_0 \sum_{k=1}^{k_0} \lambda_k^2$, while $(\sum_{k=1}^{k_0}\lambda_k)^2 \ge \sum_{k=1}^{k_0}\lambda_k^2$ since $\lambda_k \ge 0$. Dividing by $p \sum_{k=1}^{k_0}\lambda_k^2$ establishes $r_{\mathrm{eff}}(\hat{\mathcal{I}}_1) \in [1/p, k_0/p] \subseteq [0, \min(p,m)/p]$. Taking the trace of $0 \preceq \hat{\mathcal{I}}_1(\boldsymbol{\theta}) \preceq \hat{\mathcal{I}}_Q(\boldsymbol{\theta})$ gives $0 \le \operatorname{Tr}[\hat{\mathcal{I}}_1(\boldsymbol{\theta})] \le \operatorname{Tr}[\hat{\mathcal{I}}_Q(\boldsymbol{\theta})]$, proving $\eta_F(\boldsymbol{\theta}) \in [0, 1]$, and $\kappa_{\mathrm{trunc}}(\hat{\mathcal{I}}_1) \in [1, 10^6]$ follows immediately from $\lambda_1 \ge \lambda_r \ge 10^{-6}\lambda_1$. $\square$

---

### 4.2 Auxiliary Gram-Conditioning & Channel-Perturbation Diagnostics (`OQ-004`)

Alongside the CFIM/QFIM spectral functionals in Proposition 1, we formalize the two complementary diagnostics highlighted in `OQ-004`:

1. **Embedding Overlap Gram Conditioning (`gilfuster2024understanding`):** On training inputs $S_X = \{\mathbf{x}_i\}_{i=1}^m$, let $W_{\mathrm{enc}} \in \mathbb{R}^{m \times m}$ have entries $[W_{\mathrm{enc}}]_{ij} := |\langle\psi_{\mathrm{enc}}(\mathbf{x}_i)|\psi_{\mathrm{enc}}(\mathbf{x}_j)\rangle|^2$ (identical across `Task1_Fourier`, `Task2_RandomLabel`, and `Task3_QuadraticManifold` on matched inputs), and for data re-uploading models track $W_{\mathrm{final}}(\boldsymbol{\theta}_t)$ with $[W_{\mathrm{final}}(\boldsymbol{\theta}_t)]_{ij} := |\langle\psi(\mathbf{x}_i;\boldsymbol{\theta}_t)|\psi(\mathbf{x}_j;\boldsymbol{\theta}_t)\rangle|^2$. Recording $\lambda_{\min}(W_{\mathrm{enc}})$ and $\kappa(W_{\mathrm{enc}}) = \lambda_1(W_{\mathrm{enc}})/\lambda_{\min}(W_{\mathrm{enc}})$ quantifies whether the training states satisfy the finite-sample distinguishability regime of `[Gil-Fuster et al., 2024, Theorem 1]`.
2. **Empirical Gaussian Channel/Parameter-Perturbation Sensitivity Proxy (`rodriguezgrasa2026pac`):** Per `[Rodriguez-Grasa et al., 2026, Theorems 1–5 & Appendix C.1]` and [`ESC-004`](../../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md), PAC-Bayesian bounds place Gaussian perturbations in Process Matrix / PTM weight coordinates relative to the maximally depolarizing channel rather than raw angles centered at $\mathbf{0}$. As a tractable empirical proxy around a trained checkpoint $\boldsymbol{\theta}_T$ on single-occurrence Pauli-rotation circuits (whose PTM entries depend on $(\cos \theta_a, \sin \theta_a)$ with bounded Jacobian), we draw $K_{\mathrm{MC}}$ isotropic Gaussian parameter perturbations $\boldsymbol{\delta}_r \sim \mathcal{N}(\mathbf{0}, \sigma_{\mathrm{pert}}^2 I_p)$ ($\sigma_{\mathrm{pert}} = 0.10$) and record:
   $$\mathrm{RMSE}_{\mathrm{pert}}(\boldsymbol{\theta}_T; \sigma_{\mathrm{pert}}) := \sqrt{\frac{1}{K_{\mathrm{MC}} m}\sum_{r=1}^{K_{\mathrm{MC}}}\sum_{i=1}^m \left(f_{\boldsymbol{\theta}_T + \boldsymbol{\delta}_r}(\mathbf{x}_i) - f_{\boldsymbol{\theta}_T}(\mathbf{x}_i)\right)^2},$$
   $$\Delta \hat{R}_{\mathrm{pert}}(\boldsymbol{\theta}_T; \sigma_{\mathrm{pert}}) := \frac{1}{K_{\mathrm{MC}}}\sum_{r=1}^{K_{\mathrm{MC}}} \hat{R}_S(f_{\boldsymbol{\theta}_T + \boldsymbol{\delta}_r}) - \hat{R}_S(f_{\boldsymbol{\theta}_T}), \qquad \Delta\mathrm{acc}_{\mathrm{pert}}(\boldsymbol{\theta}_T; \sigma_{\mathrm{pert}}) := \mathrm{acc}_S(f_{\boldsymbol{\theta}_T}) - \frac{1}{K_{\mathrm{MC}}}\sum_{r=1}^{K_{\mathrm{MC}}} \mathrm{acc}_S(f_{\boldsymbol{\theta}_T + \boldsymbol{\delta}_r}),$$
   together with post-measurement Shannon mutual information $I(X; \hat{Y}_{\boldsymbol{\theta}_T})$ (in nats) and parameter displacement $\|\boldsymbol{\theta}_T - \boldsymbol{\theta}_0\|_2$.

---

### 4.3 Trajectory Pauli-Weight Norm Conservation & Drift Bound (`OQ-005`)

#### Proposition 2 — [DERIVED — UNVERIFIED] Discarded Pauli-Norm Identity & Worst-Case Trajectory Drift

**Statement.** Let $O = \sum_{P \in \mathcal{P}_n} c_P(0) P$ satisfy $\|O\|_{\mathrm{Pauli}, 2}^2 := 2^{-n}\operatorname{Tr}[O^2] = \sum_{P \in \mathcal{P}_n} c_P(0)^2 = 1$ (e.g., $O = Z_0$ or $Z^{\otimes n}$). Suppose $O$ is evolved backward in the Heisenberg picture through any sequence of unitary gates $U = U_M \cdots U_1$ interleaved with projections $\Pi_{\le k}$ retaining only Pauli strings with $\operatorname{wt}(P) \le k$, yielding surviving observable $O_{\mathrm{Heis}}^{(k)} = \sum_{\operatorname{wt}(P)\le k} c_P^{(k)} P$. Then:
1. **(Cumulative Discarded Norm Identity):** Letting $\delta_s^2$ denote the sum of squared coefficients discarded at projection step $s$, the cumulative discarded Pauli-2 norm satisfies
   $$\|O_{\mathrm{disc}}^{(>k)}\|_{\mathrm{Pauli}, 2}^2 := \sum_s \delta_s^2 = 1 - \sum_{\operatorname{wt}(P)\le k} \left(c_P^{(k)}\right)^2 = 1 - \|O_{\mathrm{Heis}}^{(k)}\|_{\mathrm{Pauli}, 2}^2 \in [0, 1].$$
2. **(Deterministic Cauchy–Schwarz vs. Random-Ensemble Scaling):** On any pure state $|\psi_0\rangle$ (such as $|0\rangle^{\otimes n}$ or product state $V(\mathbf{x})|0\rangle^{\otimes n}$), writing $\tilde{f}_{\boldsymbol{\theta}}^{(k)}(\mathbf{x}) = \langle\psi_0|O_{\mathrm{Heis}}^{(k)}|\psi_0\rangle$ and $f_{\boldsymbol{\theta}}(\mathbf{x}) = \langle\psi_0|O_{\mathrm{Heis}}|\psi_0\rangle$ gives the exact deterministic ceiling
   $$\left|\tilde{f}_{\boldsymbol{\theta}}^{(k)}(\mathbf{x}) - f_{\boldsymbol{\theta}}(\mathbf{x})\right| \le 2^{n/2}\,\|O_{\mathrm{Heis}} - O_{\mathrm{Heis}}^{(k)}\|_{\mathrm{Pauli}, 2},$$
   whereas under independent locally scrambling layers (`[Angrisani et al., 2025, Theorem 1]`), random-phase cancellations reduce the mean squared error to $\mathbb{E}_U[(\tilde{f}_U^{(k)} - f_U)^2] \le (2/3)^{k+1}\|O\|_{\mathrm{Pauli},2}^2$. Consequently, correlated variational parameters $\boldsymbol{\theta}_t$ along gradient descent can open a gap between $(2/3)^{(k+1)/2}$ and constructive high-weight path interference (`OQ-005`).

**Proof.** In the Hilbert–Schmidt inner product normalized by $2^{-n}$, the $4^n$ Pauli strings $\mathcal{P}_n$ form an orthonormal basis. Each unitary gate $G$ acts as an orthogonal transformation on $\mathbb{R}^{4^n}$ (since $2^{-n}\operatorname{Tr}[(G^\dagger A G)^2] = 2^{-n}\operatorname{Tr}[A^2]$), preserving squared $\ell_2$ norm at every gate step, while $\Pi_{\le k}$ is an orthogonal coordinate projection onto $\{P : \operatorname{wt}(P) \le k\}$ that reduces squared norm by $\delta_s^2$. Telescoping from initial norm squared $1$ yields Part (1). For Part (2), $\sum_{P\in\mathcal{P}_n} \langle\psi_0|P|\psi_0\rangle^2 = 2^n\operatorname{Tr}[(|\psi_0\rangle\langle\psi_0|)^2] = 2^n$ for any pure state, so Cauchy–Schwarz on $\tilde{f}_{\boldsymbol{\theta}}^{(k)}(\mathbf{x}) - f_{\boldsymbol{\theta}}(\mathbf{x}) = \sum_{P\in\mathcal{P}_n}(c_P^{(k)} - c_P)\langle\psi_0|P|\psi_0\rangle$ yields the bound. $\square$

---

### 4.4 Pre-Registered Falsification Criteria (`OQ-004` & `OQ-005`)

To avoid post-hoc rationalizations, we register two explicit quantitative falsification tests prior to inspecting benchmark outcomes:

#### Open Hypothesis 1 — [OPEN HYPOTHESIS] Spectral CFIM Separation of Benign Generalization vs. Memorization (`OQ-004`)

**Statement & Pre-Registered Falsification Rule.** Restrict attention to **loss-matched converged checkpoints** at $t = 50$ achieving training deterministic accuracy $\mathrm{train\_det\_acc} \ge 0.90$, comparing structured benign tasks (`Task1_Fourier`, `Task3_QuadraticManifold`) against 100% random-label memorization (`Task2_RandomLabel`). We test whether standalone spectral functionals of $\hat{\mathcal{I}}_1(\boldsymbol{\theta}_T)$ from Proposition 1 ($r_{\mathrm{eff}}(\hat{\mathcal{I}}_1)$, $\operatorname{Tr}[\hat{\mathcal{I}}_1]$, $\lambda_1(\hat{\mathcal{I}}_1)$, $\kappa_{\mathrm{trunc}}(\hat{\mathcal{I}}_1)$, $\eta_F(\boldsymbol{\theta}_T)$) achieve **$\mathrm{ROC\text{-}AUC} \ge 0.85$** in discriminating benign generalization from random-label memorization (alongside checking whether `rodriguezgrasa2026pac`-inspired $\Delta\hat{R}_{\mathrm{pert}}$, $\mathrm{RMSE}_{\mathrm{pert}}$, or $I(X;\hat{Y}_{\boldsymbol{\theta}_T})$ improve discrimination).
- **Falsification Criterion:** If no standalone CFIM spectral functional reaches $\mathrm{ROC\text{-}AUC} \ge 0.85$ on loss-matched ($\ge 90\%$ train accuracy) checkpoints across pooled or within-model/within-$(n,m)$ comparisons, we record this candidly as **empirical falsification** of standalone CFIM-spectrum memorization detection on these shallow/data-reuploading architectures.

#### Open Hypothesis 2 — [OPEN HYPOTHESIS] Trajectory Stability of Truncated Pauli Propagation (`OQ-005`)

**Statement & Pre-Registered Falsification Rule.** Evaluate weight-$k$ truncated Pauli propagation ($k \in \{2, 3, 4\}$) for `ModelB_HEA` ($L_{\mathrm{depth}} = 4$, $O = Z_0$) and `DataReuploading_3L` ($L_{\mathrm{enc}} = 3$, $O = Z_0$) at Adam trajectory checkpoints $t \in \{0, 10, 25, 50\}$ against exact statevector predictions $f_{\boldsymbol{\theta}_t}(\mathbf{x})$ on $m_{\mathrm{test}} = 256$ held-out inputs, recording $\mathrm{RMSE}_{\mathrm{PP}}^{(k)}(t)$ and discarded weight norm $\|O_{\mathrm{disc}}^{(>k)}\|_{\mathrm{Pauli},2}$.
- **Falsification Criterion:** Trajectory stability at cutoff $k$ is **falsified** (significant trajectory drift observed) if $\mathrm{RMSE}_{\mathrm{PP}}^{(k)}(t) > 0.10$ along trained checkpoints $t \in \{25, 50\}$; conversely, stability is **corroborated** at cutoff $k$ if $\mathrm{RMSE}_{\mathrm{PP}}^{(k)}(t) \le 0.05$ across all trajectory checkpoints $t \in \{0, 10, 25, 50\}$ ($0.05 < \mathrm{RMSE} \le 0.10$ denotes an intermediate transition regime).

---

## 5. Limitations, Edge Cases & Open Questions

1. **Sample-Rank Ceiling Below Parameter Count ($m < p$):** By Proposition 1(2), whenever $m < p$ (e.g., $m = 16$ or $32$ with $p \in [24, 64]$), $\hat{\mathcal{I}}_1(\boldsymbol{\theta})$ has at least $p - m$ exact zero eigenvalues, rendering full-space $\hat{\mathcal{I}}_1(\boldsymbol{\theta})^{-1}$ undefined without subspace restriction or regularization (`kwon2026universal`).
2. **Label-Blindness of Input-Only CFIM/QFIM:** Notice that $\mathcal{I}_1(\boldsymbol{\theta} \mid \mathbf{x}) = \nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x}) \nabla_{\boldsymbol{\theta}} f_{\boldsymbol{\theta}}(\mathbf{x})^\top / (B_O^2 - f_{\boldsymbol{\theta}}(\mathbf{x})^2)$ depends on the learned parameter $\boldsymbol{\theta}_T$ and input geometry $S_X$, **not explicitly on the labels $y_i$ except through the trajectory that produced $\boldsymbol{\theta}_T$**. Consequently, if a model has comparable gradient norms and prediction margins when interpolating random vs. structured labels, standalone CFIM spectra may fail to separate them (`OQ-004`).
3. **Boundary Saturation ($|f_{\boldsymbol{\theta}}(\mathbf{x})| \to B_O$):** High-confidence temperature-scaled training drives $|f_{\boldsymbol{\theta}}(\mathbf{x}_i)| \to B_O$, where the binary-POVM variance $B_O^2 - f_{\boldsymbol{\theta}}(\mathbf{x}_i)^2$ shrinks and requires numerical denominator regularization (`1e-12` floor) unless evaluated away from saturation.
4. **Small-$n$ Scope:** Numerical benchmarks (`n in {4, 6, 8}` with an `n = 10` CFIM spot check) probe finite-size feasibility and search for falsifying counterexamples; they do not establish asymptotic separations as $n \to \infty$ ([`simulations/README.md`](../../simulations/README.md)).

---

## 6. Supporting Simulations

The full sweep used 15 seeds (`42..56`) and recorded 4245.175 s of elapsed time (4245.18 s to two decimal places). Across the 7,920 exact FIM checkpoints, every numerical CFIM rank met the sample-rank ceiling. The minimum eigenvalue of $\hat{\mathcal{I}}_Q - \hat{\mathcal{I}}_1$ was `-1.0773091269739595e-15`, within the numerical PSD tolerance. [Simulation README](../../simulations/spectral-fim-benchmark/README.md) · [Summary metrics](../../simulations/spectral-fim-benchmark/results/summary_metrics.json) · [FIM checkpoints](../../simulations/spectral-fim-benchmark/results/fim_trajectory_checkpoints.csv) · [Benchmark figure](../../simulations/spectral-fim-benchmark/results/spectral_fim_benchmark.png)

### 6.1 Standalone CFIM separation (`OQ-004`)

The pre-registered analysis used $t=50$, $M_{\mathrm{shots}}=\infty$ and deterministic training accuracy of at least 0.90. The pooled cohort contained 923 structured-task and 262 random-label checkpoints. All four best features below have the reported direction `higher_for_benign`. [ROC-AUC results](../../simulations/spectral-fim-benchmark/results/roc_auc_summary.csv)

| Comparison | Best stratum | Best feature | Structured | Random labels | ROC-AUC | Threshold 0.85 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Pooled standalone CFIM | `ALL_POOLED` | `cfi_lambda1` | 923 | 262 | 0.7026332983219339 | Fail |
| Model/readout standalone CFIM | `ModelB_HEA/Z0` | `cfi_lambda1` | 244 | 82 | 0.7821371451419432 | Fail |
| Model/readout and sample-size standalone CFIM | `ModelB_HEA/Z0_n6_m32` | `cfi_trace` | 29 | 10 | 0.9448275862068966 | Pass |
| Pooled auxiliary or CV | `ALL_POOLED` | `povm_acc` | 923 | 262 | 0.8892592194387701 | Pass |

The pooled and model/readout standalone CFIM comparisons both failed the threshold. Nine feature/stratum pairs passed at the finer $(n,m)$ resolution, all for `ModelB_HEA/Z0` at $m=32$ and $n\in\{4,6,8\}$. At $n=6$, `fisher_extraction_ratio` tied the best `cfi_trace` score. The §4.4 rule requires failure at every tested resolution for blanket empirical falsification, so the fine-stratum passes prevent that verdict. The pooled auxiliary `povm_acc` pass is outside the standalone CFIM test.

### 6.2 Pauli propagation along training (`OQ-005`)

Each row summarizes 225 run-level RMSE values against exact predictions on 256 held-out inputs per run. The saved summary applies the thresholds to the mean RMSE. The last column counts individual runs crossing 0.10. [Pauli propagation trajectories](../../simulations/spectral-fim-benchmark/results/pauli_prop_trajectory.csv)

| Model ($Z_0$) | $k$ | $t$ | Mean RMSE | Maximum run RMSE | Mean discarded Pauli norm | Runs above 0.10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DataReuploading_3L` | 2 | 0 | 0.2312848672749022 | 0.33140647433665615 | 0.8404690991575607 | 225 |
| `DataReuploading_3L` | 2 | 10 | 0.2138678455043723 | 0.36011709619334037 | 0.8471152400965543 | 225 |
| `DataReuploading_3L` | 2 | 25 | 0.22821316736911362 | 0.3772308890458754 | 0.8378433571795985 | 223 |
| `DataReuploading_3L` | 2 | 50 | 0.2406458236408265 | 0.3899003319316775 | 0.8343182053420145 | 225 |
| `DataReuploading_3L` | 3 | 0 | 0.06553741582605022 | 0.16107495332903088 | 0.4033820623452094 | 30 |
| `DataReuploading_3L` | 3 | 10 | 0.07574861733280569 | 0.18405085046525252 | 0.4050240673564724 | 42 |
| `DataReuploading_3L` | 3 | 25 | 0.08873631450571363 | 0.1795884299989588 | 0.40660512424369866 | 85 |
| `DataReuploading_3L` | 3 | 50 | 0.09909965933182364 | 0.2159047247081538 | 0.40625874921781585 | 119 |
| `DataReuploading_3L` | 4 | 0 | 0.013606556182039924 | 0.09776207711151125 | 0.15367601039255074 | 0 |
| `DataReuploading_3L` | 4 | 10 | 0.0131617168204453 | 0.08850536465831677 | 0.1543181912774048 | 0 |
| `DataReuploading_3L` | 4 | 25 | 0.01721166184487761 | 0.08460020535663283 | 0.15536036768708572 | 0 |
| `DataReuploading_3L` | 4 | 50 | 0.01897651237107698 | 0.09616995893425324 | 0.15531796469951822 | 0 |
| `ModelB_HEA` | 2 | 0 | 0.2271568673327219 | 0.45038948780149707 | 0.9383423297618404 | 213 |
| `ModelB_HEA` | 2 | 10 | 0.2566321971624446 | 0.6275895742007283 | 0.9408392243727126 | 215 |
| `ModelB_HEA` | 2 | 25 | 0.2874841007758795 | 0.6187795982728937 | 0.9432319234237955 | 225 |
| `ModelB_HEA` | 2 | 50 | 0.2983495412982506 | 0.6143290787260287 | 0.9480618015112613 | 225 |
| `ModelB_HEA` | 3 | 0 | 0.1108947200827908 | 0.4287395546481302 | 0.6677731020492496 | 114 |
| `ModelB_HEA` | 3 | 10 | 0.14071759481333224 | 0.3891604852846739 | 0.7454104191929898 | 157 |
| `ModelB_HEA` | 3 | 25 | 0.16997840474659717 | 0.360305612329445 | 0.7283217411100071 | 188 |
| `ModelB_HEA` | 3 | 50 | 0.1861725557302603 | 0.4001903120176045 | 0.7462808502138787 | 204 |
| `ModelB_HEA` | 4 | 0 | 0.0277671711743936 | 0.1613057378906675 | 0.29357633031576075 | 9 |
| `ModelB_HEA` | 4 | 10 | 0.04005679845305725 | 0.26821621919689986 | 0.35906373228221034 | 25 |
| `ModelB_HEA` | 4 | 25 | 0.043758482431561656 | 0.23779805608484325 | 0.31176916033687535 | 33 |
| `ModelB_HEA` | 4 | 50 | 0.04753296414106312 | 0.2747514554432543 | 0.3217630349039436 | 41 |

- `ModelB_HEA` triggered the drift and falsification criterion for $k=2$ and $k=3$ at both trained checkpoints, $t=25$ and $50$. Both mean RMSE series already exceeded 0.10 at initialization and increased at each checkpoint. At $k=4$, every checkpoint mean met the stability criterion, with 33 and 41 individual runs above 0.10 at $t=25$ and $50$, respectively.
- `DataReuploading_3L` triggered the drift and falsification criterion for $k=2$ at both trained checkpoints and already exceeded 0.10 in mean RMSE at initialization. At $k=3$, all checkpoint means were in the intermediate regime, with 85 and 119 individual runs above 0.10 at $t=25$ and $50$. At $k=4$, all checkpoint means were at most 0.05 and all individual runs stayed at or below 0.10. The observed weight-4 means corroborate stability in both models and falsify Proposal 3's predicted weight-4 drift on the re-uploading trajectories. The mean discarded norms are nonmonotone in several model/cutoff series.

### 6.3 End-to-end classical baselines

Each cell reports mean training / held-out accuracy across 165 rows for the named task and baseline. [Classical baseline results](../../simulations/spectral-fim-benchmark/results/classical_baselines.csv)

| Baseline | Fourier | Random labels | Quadratic manifold |
| --- | ---: | ---: | ---: |
| `g_sim_ModelA` | 0.9933712121212122 / 0.9584517045454546 | 0.7386837121212121 / 0.5016808712121212 | 0.890719696969697 / 0.7230823863636363 |
| `PQC_RFF_Uniform` | 0.9999526515151516 / 0.6071969696969697 | 0.9894412878787879 / 0.49651988636363636 | 0.9989583333333333 / 0.5884232954545454 |
| `PQC_RFF_LowWeight` | 0.9988162878787878 / 0.8150804924242424 | 0.9451704545454546 / 0.4984375 | 0.9927083333333333 / 0.7479403409090909 |
| `RBF_SVM_CV` | 0.9355587121212121 / 0.687405303030303 | 0.7982954545454546 / 0.49924242424242427 | 0.951846590909091 / 0.7443892045454545 |
| `MLP_Matched` | 0.9786458333333333 / 0.6177320075757575 | 0.9373579545454546 / 0.50078125 | 0.9609848484848484 / 0.5485558712121212 |

`g_sim_ModelA` recovered the exact trained `ModelA_polyDLA/Z0` training and test accuracies on all 495 matched rows and led the Fourier test comparison. `PQC_RFF_LowWeight` improved on uniform RFF for both structured tasks and led the quadratic test comparison, followed by `RBF_SVM_CV`. Random-label test accuracy stayed near 0.5 for all five baselines despite higher mean training accuracies.

### 6.4 Ten-qubit CFIM spot check

The 40 spot-check rows used $n=10$, $m=32$, $t=50$ and seeds `42..46`. All numerical ranks respected the ceiling of 32. The spot check recorded CFIM diagnostics only. Each row below summarizes five seeds. [Ten-qubit spot checks](../../simulations/spectral-fim-benchmark/results/n10_cfim_spot_check.csv)

| Model/readout | Task | Parameters | Numerical rank range | Mean CFIM trace | Mean train accuracy | Mean test accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `DataReuploading_3L/Z0` | `Task1_Fourier` | 60 | 13 | 0.9598215528763826 | 0.96875 | 0.7296875 |
| `DataReuploading_3L/Z0` | `Task2_RandomLabel` | 60 | 13 | 1.0571287689037527 | 0.875 | 0.50546875 |
| `ModelA_polyDLA/Z0` | `Task1_Fourier` | 76 | 12–13 | 1.3621119974597946 | 1.0 | 0.95390625 |
| `ModelA_polyDLA/Z0` | `Task2_RandomLabel` | 76 | 13 | 1.3013378111867329 | 0.79375 | 0.5015625 |
| `ModelB_HEA/Z0` | `Task1_Fourier` | 80 | 25 | 1.0168362856909436 | 0.975 | 0.78828125 |
| `ModelB_HEA/Z0` | `Task2_RandomLabel` | 80 | 25 | 0.8891044777302085 | 0.9375 | 0.490625 |
| `ModelB_HEA/Zall` | `Task1_Fourier` | 80 | 32 | 0.7189345402206032 | 0.975 | 0.4921875 |
| `ModelB_HEA/Zall` | `Task2_RandomLabel` | 80 | 32 | 0.6437797236965448 | 0.99375 | 0.50546875 |

### 6.5 Finite-shot comparison

All 720 $M_{\mathrm{shots}}=100$ rows at $t=50$ were paired with their infinite-shot counterparts by seed, model, readout, task, qubit count and training-set size. Each arrow gives the mean for infinite shots followed by the mean for 100 shots. [Finite-shot results](../../simulations/spectral-fim-benchmark/results/finite_shot_comparison.csv) · [Exact FIM checkpoints](../../simulations/spectral-fim-benchmark/results/fim_trajectory_checkpoints.csv)

| Task | Pairs | Train accuracy | Test accuracy | CFIM trace | Normalized CFIM effective rank | Mutual information (nats) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 720 | 0.9106987847222222 → 0.7556640625 | 0.6267578125 → 0.6153211805555555 | 1.0714084120600125 → 0.9029780618063872 | 0.13901249064165142 → 0.12999384700172847 | 0.08427609345749569 → 0.07854435774304712 |
| `Task1_Fourier` | 240 | 0.9751953125 → 0.8661458333333333 | 0.7716471354166666 → 0.7613606770833333 | 1.150215936781305 → 0.9597823083822586 | 0.11521080080767325 → 0.11340019823090301 | 0.14593740633243904 → 0.13686698748408974 |
| `Task2_RandomLabel` | 240 | 0.8487630208333333 → 0.670703125 | 0.5003255208333334 → 0.5016764322916667 | 1.0085443293313774 → 0.8418705526825642 | 0.15284252420527247 → 0.13769593821465909 | 0.043029603608275534 → 0.03860011490189251 |
| `Task3_QuadraticManifold` | 240 | 0.9081380208333333 → 0.7301432291666666 | 0.60830078125 → 0.5829264322916666 | 1.0554649700673555 → 0.9072813243543386 | 0.14898414691200854 → 0.1388854045596233 | 0.06386127043177252 → 0.060165970843159125 |

Mean training accuracy, CFIM trace, normalized CFIM effective rank and post-measurement mutual information decreased in all three tasks. Random-label test accuracy remained near 0.5 in both shot settings.

### 6.6 Qiskit and OpenQASM 3 verification

The saved four-qubit circuit cross-check passed for seed 42 using Qiskit 2.6.2 and OpenQASM 3 package 1.0.2. All reported absolute errors were below $10^{-12}$. [Verification report](../../simulations/spectral-fim-benchmark/results/qiskit_verification.json) · [Exported circuits](../../simulations/spectral-fim-benchmark/results/qasm3/)

| Model | Max statevector absolute error | Max OpenQASM 3 round-trip absolute error | Observable absolute errors |
| --- | ---: | ---: | --- |
| `ModelA_polyDLA` | 1.942890293094024e-16 | 2.474608423806412e-15 | `Z0` 3.3306690738754696e-16 |
| `ModelB_HEA` | 1.6653345369377348e-16 | 0.0 | `Z0` 3.3306690738754696e-16, `Zall` 1.1102230246251565e-16 |
| `DataReuploading_3L` | 2.558937633260452e-16 | 0.0 | `Z0` 2.220446049250313e-16 |

---

## References

- `angrisani2025classically`: Angrisani, A., Schmidhuber, A., Rudolph, M. S., Cerezo, M., Holmes, Z., & Huang, H.-Y. (2025). *Classically estimating observables of noiseless quantum circuits*. Physical Review Letters, 135(17), 170602. DOI: `10.1103/PhysRevLett.135.170602` / `arXiv:2409.01706`. (See [`references.bib`](../../bibliography/references.bib).)
- `banchi2021generalization`: Banchi, L., Pereira, J., & Pirandola, S. (2021). *Generalization in Quantum Machine Learning: A Quantum Information Standpoint*. PRX Quantum, 2(4), 040321. DOI: `10.1103/PRXQuantum.2.040321` / `arXiv:2102.08991`. (See [`references.bib`](../../bibliography/references.bib).)
- `caro2021encoding`: Caro, M. C., Gil-Fuster, E., Meyer, J. J., Eisert, J., & Sweke, R. (2021). *Encoding-dependent generalization bounds for parametrized quantum circuits*. Quantum, 5, 582. DOI: `10.22331/q-2021-11-17-582` / `arXiv:2106.03880`. (See [`references.bib`](../../bibliography/references.bib).)
- `caro2022generalization`: Caro, M. C., Huang, H.-Y., Cerezo, M., Sharma, K., Sornborger, A. T., Cincio, Ł., & Coles, P. J. (2022). *Generalization in quantum machine learning from few training data*. Nature Communications, 13, 4919. DOI: `10.1038/s41467-022-32550-3` / `arXiv:2111.05292`. (See [`references.bib`](../../bibliography/references.bib).)
- `cerezo2025does`: Cerezo, M., Larocca, M., García-Martín, D., Diaz, N. L., Braccia, P., Fontana, E., Rudolph, M. S., Bermejo, P., Ijaz, A., Thanasilp, S., Anschuetz, E. R., & Holmes, Z. (2025). *Does provable absence of barren plateaus imply classical simulability?* Nature Communications, 16, 7907. DOI: `10.1038/s41467-025-63099-6` / `arXiv:2312.09121`. (See [`references.bib`](../../bibliography/references.bib).)
- `gilfuster2024understanding`: Gil-Fuster, E., Eisert, J., & Bravo-Prieto, C. (2024). *Understanding quantum machine learning also requires rethinking generalization*. Nature Communications, 15, 2277. DOI: `10.1038/s41467-024-45882-z` / `arXiv:2306.13461`. (See [`references.bib`](../../bibliography/references.bib).)
- `goh2025lie`: Goh, M. L., Larocca, M., Cincio, L., Cerezo, M., & Sauvage, F. (2025). *Lie-algebraic classical simulations for quantum computing*. Physical Review Research, 7(3), 033266. DOI: `10.1103/3y65-f5w6` / `arXiv:2308.01432`. (See [`references.bib`](../../bibliography/references.bib).)
- `jerbi2023quantum`: Jerbi, S., Fiderer, L. J., Poulsen Nautrup, H., Kübler, J. M., Briegel, H. J., & Dunjko, V. (2023). *Quantum machine learning beyond kernel methods*. Nature Communications, 14, 517. DOI: `10.1038/s41467-023-36159-y` / `arXiv:2110.13162`. (See [`references.bib`](../../bibliography/references.bib).)
- `kwon2026universal`: Kwon, H., Lie, S. H., & Jiang, L. (2026). *Universal Sample Complexity Bounds in Quantum Learning Theory via Fisher Information Matrix*. PRX Quantum, 7(3), 033063. DOI: `10.1103/8k5v-ddtw` / `arXiv:2602.21510`. (See [`references.bib`](../../bibliography/references.bib).)
- `larocca2025barren`: Larocca, M., Thanasilp, S., Wang, S., Sharma, K., Biamonte, J., Coles, P. J., Cincio, L., McClean, J. R., Holmes, Z., & Cerezo, M. (2025). *Barren plateaus in variational quantum computing*. Nature Reviews Physics, 7(4), 174–189. DOI: `10.1038/s42254-025-00813-9` / `arXiv:2405.00781`. (See [`references.bib`](../../bibliography/references.bib).)
- `ragone2024lie`: Ragone, M., Bakalov, B. N., Sauvage, F., Kemper, A. F., Ortiz Marrero, C., Larocca, M., & Cerezo, M. (2024). *A Lie algebraic theory of barren plateaus for deep parameterized quantum circuits*. Nature Communications, 15, 7172. DOI: `10.1038/s41467-024-49909-3` / `arXiv:2309.09342`. (See [`references.bib`](../../bibliography/references.bib).)
- `rodriguezgrasa2026pac`: Rodriguez-Grasa, P., Caro, M. C., Eisert, J., Gil-Fuster, E., Schreiber, F. J., & Bravo-Prieto, C. (2026). *A PAC-Bayesian approach to generalization for quantum models*. `arXiv:2603.22964` / DOI: `10.48550/arXiv.2603.22964` (preprint). (See [`references.bib`](../../bibliography/references.bib).)
- `rudolph2026pauli`: Rudolph, M. S., Jones, T., Teng, Y., Angrisani, A., & Holmes, Z. (2026). *Pauli Propagation: A Computational Framework for Simulating Quantum Systems*. PRX Quantum, 7(3), 032001. DOI: `10.1103/6vd7-l9bn` / `arXiv:2505.21606`. (See [`references.bib`](../../bibliography/references.bib).)
- `schuld2021effect`: Schuld, M., Sweke, R., & Meyer, J. J. (2021). *Effect of data encoding on the expressive power of variational quantum-machine-learning models*. Physical Review A, 103(3), 032430. DOI: `10.1103/PhysRevA.103.032430` / `arXiv:2008.08605`. (See [`references.bib`](../../bibliography/references.bib).)
- `sweke2025potential`: Sweke, R., Recio-Armengol, E., Jerbi, S., Gil-Fuster, E., Fuller, B., Eisert, J., & Meyer, J. J. (2025). *Potential and limitations of random Fourier features for dequantizing quantum machine learning*. Quantum, 9, 1640. DOI: `10.22331/q-2025-02-20-1640` / `arXiv:2309.11647`. (See [`references.bib`](../../bibliography/references.bib).)
- `wang2025tight`: Wang, X., & Wu, R. (2025). *Tight Generalization Bound for Supervised Quantum Machine Learning*. `arXiv:2510.24348` / DOI: `10.48550/arXiv.2510.24348` (preprint). (See [`references.bib`](../../bibliography/references.bib).)

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified (`ESC-002` Option B strictly enforced; `ESC-004` preserved).
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md); canonical $\ln$ nats, $M_{\mathrm{shots}}$, $L_{\mathrm{depth}}$, local overrides declared).
- [x] Original derivations are flagged for maintainer verification. Section 6 documents the pre-registered outcomes and their finite-sample scope.
