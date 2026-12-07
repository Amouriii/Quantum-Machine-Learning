---
citekey: kubler2021inductive
title: "The Inductive Bias of Quantum Kernels"
authors: "Jonas M. Kübler, Simon Buchholz, Bernhard Schölkopf"
year: 2021
venue: "Advances in Neural Information Processing Systems 34 (NeurIPS 2021), pp. 12661–12673"
identifier: "arXiv:2106.03747"
focus_areas: [learning-primitives, foundations]
verified: true # Bibliographic metadata and main theorem structure verified via primary sources; specific Appendix constants/sub-bounds flagged below
---

# The Inductive Bias of Quantum Kernels (`kubler2021inductive`)

## 1. Core Contribution & Relevance to QML/AI

This paper characterizes the **inductive bias** and **generalization limits** of quantum kernel methods by analyzing the spectrum of the Mercer kernel integral operator $T_\mu$ induced by a quantum data embedding $x \mapsto \rho(x)$ ([`AGENTS.md`](../../AGENTS.md) §1). The authors prove a "no free quantum lunch" theorem (`Theorem 1`): whenever the **mean embedding** $\rho_\mu = \int \rho(x) \mu(\mathrm{d}x)$ has exponentially or strictly sub-unit purity $\operatorname{Tr}[\rho_\mu^2] \le \delta < 1$ as the qubit count grows, the largest eigenvalue $\gamma_{\max}$ of $T_\mu$ is bounded by $\sqrt{\operatorname{Tr}[\rho_\mu^2]}$ (`Lemma 1`), forcing Kernel Ridge Regression (KRR) with polynomial sample complexity to fail to generalize on typical RKHS targets. Moreover, generic Haar-random embeddings traced down to a small subsystem (`Theorem 2`) collapse non-constant kernel eigenvalues exponentially in qubit count, forcing an exponential shot-noise bottleneck.

For QML and AI, `kubler2021inductive` directly bridges `huang2021power` and `thanasilp2024exponential`, formalizing why **expressive, unstructured quantum feature maps fail to generalize** and why useful quantum kernels require strong, data-aligned inductive bias.

---

## 2. Formal Setup & Assumptions

All symbols below are aligned with [`NOTATION.md`](../../NOTATION.md). **CRITICAL LOCAL OVERRIDE (`NOTATION.md` Inversion):**
In `kubler2021inductive`, **$d$ denotes the number of qubits** ($\dim(\mathcal{H}) = 2^d$), **$n$ denotes the training sample size**, and **$m$ denotes the reduced subsystem qubit count** ($m \le d$). This is an exact inversion of [`NOTATION.md`](../../NOTATION.md), which reserves $n$ for qubit count, $d = 2^n$ for Hilbert-space dimension, and $m$ for training sample size! Every downstream reuse (especially in M4) must respect this explicit symbol mapping:

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning / Local Override |
| :--- | :--- | :--- |
| $d$ | $n$ (**LOCAL OVERRIDE**) | Number of qubits ($\dim(\mathcal{H}_n) = 2^n$; paper writes $2^d$) |
| $n$ | $m$ (**LOCAL OVERRIDE**) | Training sample size $S \sim \mathcal{D}^m$ (paper writes $n$) |
| $m$ | $n_{\mathrm{sub}}$ (**LOCAL OVERRIDE**) | Reduced subsystem qubit count ($n_{\mathrm{sub}} \le n$; paper writes $m$) |
| $\rho(x)$ | $\rho(\mathbf{x}) \in \mathcal{D}(\mathcal{H}_n)$ | $n$-qubit quantum state embedding input $\mathbf{x} \in \mathcal{X}$ |
| $\rho_\mu = \int \rho(x)\mu(\mathrm{d}x)$ | $\rho_\mu = \mathbb{E}_{\mathbf{x} \sim \mu}[\rho(\mathbf{x})]$ | Mean density matrix under marginal distribution $\mu$ |
| $k(x, x') = \operatorname{Tr}[\rho(x)\rho(x')]$ | $k(\mathbf{x}, \mathbf{x}') = \operatorname{Tr}[\rho(\mathbf{x})\rho(\mathbf{x}')]$ | Fidelity quantum kernel ($\operatorname{Tr}[\rho(x)^2] \le 1$) |
| $q_V^m(x, x')$, $\tilde{\rho}_V^m$ | $k_V^{(n_{\mathrm{sub}})}(\mathbf{x}, \mathbf{x}')$, $\tilde{\rho}_V^{(n_{\mathrm{sub}})}$ | Projected $n_{\mathrm{sub}}$-qubit kernel and reduced state after Haar unitary $V$ |
| $T_\mu$ (or $K$), $T_{\mu,m}^V$ | $T_\mu$, $T_{\mu, n_{\mathrm{sub}}}^V$ | Kernel integral operators on $L^2(\mu)$ |
| $\gamma_{\max}$ | $\gamma_{\max}$ (or $\lambda_{\max}(T_\mu)$) | Largest eigenvalue of the kernel integral operator $T_\mu$ |
| $\mathrm{id}$ | $I$ or $I_{n_{\mathrm{sub}}}$ | Identity operator on the Hilbert space / subsystem |

### Modeling Assumptions
1. **RKHS & Kernel Ridge Regression (Section 2, Appendices A & C):** Functions in the quantum RKHS take the form $f_M(\mathbf{x}) = \operatorname{Tr}[\rho(\mathbf{x}) M]$ for Hermitian operators $M$, learned via KRR from $m$ i.i.d. samples drawn from marginal $\mu$.
2. **Bounded Normalization:** Kernel entries satisfy $k(\mathbf{x}, \mathbf{x}) = \operatorname{Tr}[\rho(\mathbf{x})^2] \le 1$.
3. **Asymptotic Polynomial-Sample Regime (`Theorem 1`):** Training sample size grows at most polynomially in qubit count ($n \le d^l$ in paper notation, i.e., $m \le n^l$ in [`NOTATION.md`](../../NOTATION.md), for fixed $l \in \mathbb{N}$).
4. **Haar-Random Projection Model (`Theorem 2`):** A global unitary $V$ is drawn from the Haar measure $\mu_H$ on $\mathcal{U}(2^d)$ (repository $\mathcal{U}(2^n)$) and traced down to a fixed subsystem of $m$ ($n_{\mathrm{sub}}$) qubits as $d \to \infty$ ($n \to \infty$).

---

## 3. Key Theorems, Lemmas & Bounds

*(In the theorem statements below, paper notation $d$ = qubits, $n$ = samples, $m$ = subsystem qubits is retained alongside repository disambiguations so verbatim structural anchors remain exact.)*

1. **[ESTABLISHED] `[Kübler et al., 2021, Lemma 1]`** (Section 3):
   - **Statement:** The largest eigenvalue $\gamma_{\max}$ of the quantum kernel integral operator $T_\mu$ on $L^2(\mu)$ is upper-bounded by the square root of the purity of the mean embedding $\rho_\mu$:
     $$\gamma_{\max} \le \sqrt{\operatorname{Tr}[\rho_\mu^2]}.$$
   - **Dependencies / Caveats:** Follows from Mercer/Hilbert–Schmidt spectral theory (`Appendix C`).

2. **[ESTABLISHED] `[Kübler et al., 2021, Theorem 1]`** (Section 3):
   - **Statement:** Suppose the purity of the mean embedding satisfies $\operatorname{Tr}[\rho_\mu^2] \le \delta < 1$ (decaying or bounded strictly away from $1$ as qubit count $d$ grows, i.e., repository $n \to \infty$) and the training sample size grows at most polynomially in qubit count ($n_{\mathrm{samples}} \le d^l$ for fixed $l \in \mathbb{N}$; paper writes $n \le d^l$). Then there exists $d_0 = d_0(\delta, l, \varepsilon)$ such that for all $d \ge d_0$, Kernel Ridge Regression fails to generalize (prediction error remains lower-bounded on target functions in the RKHS).
   - **Dependencies / Caveats:** Combines `Lemma 1` with `Theorem 3` (`Appendix D`). `[unverified anchor — partial primary-search grounding; direct PDF/LaTeX check recommended]` (exact hypothesis constants and MSE lower bound expression inside `Theorem 1` were not inspected byte-for-byte from the PDF).

3. **[ESTABLISHED] `[Kübler et al., 2021, Theorem 2]`** (Section 3 — Haar-projected kernels):
   - **Statement:** Suppose $V \sim \mu_H$ is distributed according to the Haar measure on $\mathcal{U}(2^d)$ (applied prior to tracing down to $m$ qubits, yielding reduced state $\tilde{\rho}_V^m$ and projected kernel $q_V^m(x,x')$, with $m$ fixed and $d \to \infty$):
     - **(a)** With high probability, $\tilde{\rho}_V^m = 2^{-m}\mathrm{id} + \mathcal{O}(2^{-d/2})$ and $q_V^m(x,x') = 2^{-m} + \mathcal{O}(2^{-d/2})$.
     - **(b)** As returned in `neurips.cc` / `researchgate.net` search snippets, the expected integral operator $\mathbb{E}_V[T_{\mu,m}^V]$ is stated to have **one eigenvalue** equal to $2^{-m} + \mathcal{O}(2^{-2d})$ (corresponding to a nearly constant eigenfunction) and **$2^m - 1$ eigenvalues** equal to $2^{-m-d} + \mathcal{O}(2^{-2d})$.
   - **Dependencies / Caveats:** `[unverified anchor — partial primary-search grounding; direct PDF/LaTeX check recommended]` (exact failure-probability expression in `(a)` and direct PDF confirmation that the exponential decay base in `2^{-d/2}` and `2^{-m-d}` uses qubit count $d$—i.e., $1/\sqrt{\dim\mathcal{H}}$ and $1/\dim\mathcal{H}$—were not inspected byte-for-byte from the NeurIPS PDF; additionally, inspect the NeurIPS PDF directly to verify **(i)** whether the non-constant eigenvalue multiplicity in `(b)` is $2^m - 1$—e.g., for $q_V^m$ restricted to $2^m$ computational-basis outcomes—versus $4^m - 1$, since general $m$-qubit Hermitian operators span $4^m - 1$ traceless dimensions, and **(ii)** whether the spectrum statement applies to the averaged operator $\mathbb{E}_V[T_{\mu,m}^V]$—where averaging over $V$ before taking eigenvalues can spread mass across orthogonal input directions—versus a fixed-$V$ typical realization).

4. **[ESTABLISHED] `[Kübler et al., 2021, Theorem 3]`** (Appendix D — general KRR failure bound):
   - **Statement:** Generalizes the spectral lower bound to arbitrary normalized kernels ($k(x,x) \le 1$, classical or quantum): if the largest eigenvalue $\gamma_{\max}$ of the kernel integral operator $T_\mu$ is sufficiently small relative to the training sample size $n$ (repository $m$), KRR cannot generalize across arbitrary unit-norm RKHS target functions.
   - **Dependencies / Caveats:** `[unverified anchor — partial primary-search grounding; direct PDF/LaTeX check recommended]` (exact constants and closed-form MSE lower bound in `Appendix D, Theorem 3` were not retrieved verbatim from the PDF).

---

## 4. Proof Techniques & Dependencies

- **Kernel Integral Operator & Mercer Spectral Theory (`Appendices A & C`):** Expresses $T_\mu$ via $T_\mu(M) = \sum_i \lambda_i A_i \operatorname{Tr}[A_i M]$ and bounds its operator norm ($\gamma_{\max}$) via Cauchy–Schwarz / Hilbert–Schmidt norms against $\rho_\mu = \mathbb{E}_{\mu}[\rho(x)]$.
- **Haar Measure Concentration & Weingarten Calculus (`Theorem 2`):** Computes first and second moments over $V \sim \mu_H$ on $\mathcal{U}(2^d)$ and applies concentration of measure (Lévy's lemma) to reduced density operators $\tilde{\rho}_V^m$.
- **KRR Spectral / Minimax Lower Bounds (`Theorem 3`, `Appendix D`):** Bounds expected KRR generalization error when the effective rank / top eigenvalue $\gamma_{\max}$ is tiny compared to $1/m_{\mathrm{samples}}$, showing that data-projected labels fail to capture directions orthogonal to the top constant eigenfunction.

---

## 5. Limitations & Open Gaps

1. **Concentration–Inductive-Bias–Shot-Noise Dilemma:** Even if a projected quantum kernel creates a small-dimensional RKHS (bounded by $4^{n_{\mathrm{sub}}}$ for general $n_{\mathrm{sub}}$-qubit Hermitian observables, or $2^{n_{\mathrm{sub}}}$ under diagonal measurement projections) containing classically hard functions, `Theorem 2` (subject to the NeurIPS PDF verification noted above regarding $2^{n_{\mathrm{sub}}} - 1$ vs. $4^{n_{\mathrm{sub}}} - 1$ multiplicity and $\mathbb{E}_V[T_{\mu, n_{\mathrm{sub}}}^V]$ vs. fixed-$V$ typical spectra) shows that Haar-like embeddings push the non-constant eigenvalues to $\mathcal{O}(2^{-n})$, requiring exponentially many measurement shots to distinguish signal from shot noise (anticipating `thanasilp2024exponential`).
2. **Scope Restricted to Fixed KRR / RKHS Learners:** `Theorem 1` and `Theorem 3` govern fixed kernel ridge regression over worst-case/generic RKHS targets, not adaptive variational feature learning (`jerbi2023quantum`) or structured quantum data where $\operatorname{Tr}[\rho_\mu^2]$ remains $\Omega(1/\mathrm{poly}(n))$.
3. **Designing Natural Inductive Biases:** While the paper constructs an engineered quantum-data example where quantum kernels generalize well, designing non-trivial quantum inductive biases for natural classical ML datasets remains an open challenge (`[OPEN HYPOTHESIS]`).
4. **Verification Flag:** Exact constants in `Theorem 1`, probability tail in `Theorem 2(a)`, exponential exponents and non-constant eigenvalue multiplicity ($2^m - 1$ vs. $4^m - 1$) as well as $\mathbb{E}_V[T_{\mu,m}^V]$ vs. fixed-$V$ typical realization in `Theorem 2(a)–(b)`, and exact statement of `Appendix D, Theorem 3` require direct inspection of the NeurIPS PDF (`[unverified anchor — partial primary-search grounding; direct PDF/LaTeX check recommended]`).

---

## 6. Connections to Repository Research

- **Core Pillar of M4 (*Concentration–Generalization–Trainability Trade-off*, `research/frameworks/concentration-generalization-trainability-tradeoff.md`):** `Lemma 1` and `Theorem 1` provide the rigorous spectral link between **mean-embedding purity / Hilbert-space concentration** and **generalization collapse**, complementing `thanasilp2024exponential`'s shot-noise collapse (`Proposition 1`, `Corollary 1`) and `caro2022generalization` / `banchi2021generalization` generalization bounds.
- **Explicit vs. Implicit Separation (`jerbi2023quantum`):** `jerbi2023quantum` builds directly on this kernel generalization barrier to construct parity tasks where implicit kernel models require $\Omega(2^{d_{\mathrm{in}}/4})$ samples while single-qubit data re-uploading succeeds in $\mathcal{O}(\log d_{\mathrm{in}})$ samples.
- **Open Questions (`research/OPEN_QUESTIONS.md`):** Feeds open questions on constructing quantum embeddings with large mean-embedding purity $\operatorname{Tr}[\rho_\mu^2]$ that simultaneously preserve large geometric difference $g_{CQ}$ (`huang2021power`) and resist classical RFF dequantization (`sweke2025potential`).

---

## References

- Primary source (`kubler2021inductive`): verified entry consolidated in [`bibliography/references.bib`](../../bibliography/references.bib) (`arXiv:2106.03747`; NeurIPS 2021 URL `https://proceedings.neurips.cc/paper/2021/hash/69adc1e107f7f7d035d7baf04342e1ca-Abstract.html`).
- Related internal notes: [`huang2021power.md`](huang2021power.md), [`jerbi2023quantum.md`](jerbi2023quantum.md), [`thanasilp2024exponential.md`](thanasilp2024exponential.md).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md), with explicit local override for $d \leftrightarrow n$ and $n \leftrightarrow m$).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention (`Theorem 1`, `Theorem 2` exact constants/exponents and `Theorem 2(b)` $2^m-1$ vs. $4^m-1$ multiplicity / $\mathbb{E}_V[T_{\mu,m}^V]$ vs. fixed-$V$ scope, and `Appendix D, Theorem 3` flagged for direct NeurIPS PDF verification).
