---
citekey: jerbi2023quantum
title: "Quantum machine learning beyond kernel methods"
authors: "Sofiene Jerbi, Lukas J. Fiderer, Hendrik Poulsen Nautrup, Jonas M. Kübler, Hans J. Briegel, Vedran Dunjko"
year: 2023
venue: "Nature Communications 14, 517"
identifier: "DOI: 10.1038/s41467-023-36159-y | arXiv:2110.13162"
focus_areas: [learning-primitives, variational-models, foundations]
verified: true # Bibliographic metadata and main definitions/theorems verified via PMC9889392 & arXiv; Theorem 1 exact gate/qubit overhead flagged below
---

# Quantum machine learning beyond kernel methods (`jerbi2023quantum`)

## 1. Core Contribution & Relevance to QML/AI

This paper establishes a unified framework relating **explicit quantum models** ($f_{\boldsymbol{\theta}}(\mathbf{x}) = \operatorname{Tr}[O(\boldsymbol{\theta}) \rho(\mathbf{x})]$), **implicit quantum kernel models** ($f(\mathbf{x}) = \sum_i \alpha_i k(\mathbf{x}, \mathbf{x}_i)$), and **data re-uploading quantum models** ($f_{\boldsymbol{\theta}}(\mathbf{x}) = \operatorname{Tr}[O(\boldsymbol{\theta}) \rho_{\boldsymbol{\theta}}(\mathbf{x})]$) ([`AGENTS.md`](../../AGENTS.md) §1). While the **representer theorem** implies that implicit kernel models always achieve regularized training loss less than or equal to any explicit model sharing the same feature state $\rho(\mathbf{x})$ (`Section III.1`), the authors prove that training loss alone mischaracterizes **generalization performance**. Specifically, they show that every data re-uploading model can be mapped to an equivalent explicit linear model (`Proposition 1`, `Theorem 1`), yet construct a parity-learning regression task (`Theorem 2`) where **any implicit quantum kernel model requires $\Omega(2^{d_{\mathrm{in}}/4})$ training samples**, whereas a **single-qubit data re-uploading model learns the task in $\mathcal{O}(\log(d_{\mathrm{in}}/\delta))$ samples**.

For QML and AI, `jerbi2023quantum` demonstrates that variational/data-reuploading architectures possess an **exponential sample-complexity advantage in generalization** over fixed kernel methods using the same encoding resources, directly shaping the trainability–generalization–concentration landscape.

---

## 2. Formal Setup & Assumptions

All symbols below are aligned with [`NOTATION.md`](../../NOTATION.md). **Explicit Local Overrides:**
- In `jerbi2023quantum`, $d$ denotes the **classical input dimension** ($\mathbf{x} \in \{-1, 1\}^d$), $D$ denotes the **number of data-encoding gates** in a re-uploading circuit, and $M$ denotes the **training sample size**. Because [`NOTATION.md`](../../NOTATION.md) reserves $d = 2^n$ for Hilbert-space dimension, $D(\rho,\sigma)$ for trace distance, and $m$ for training sample size, this note maps $d \to d_{\mathrm{in}}$, $D \to D_{\mathrm{enc}}$, and $M \to m$ in repository expressions while noting the paper's symbols alongside verbatim theorem quotes.

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning / Local Override |
| :--- | :--- | :--- |
| $x \in \mathcal{X}$, $\boldsymbol{x} \in \{-1, 1\}^d$ | $\mathbf{x} \in \mathcal{X}$, $\mathbf{x} \in \{-1, 1\}^{d_{\mathrm{in}}}$ | Classical input vector (**local override**: $d \to d_{\mathrm{in}}$) |
| $\rho(x)$ / $\rho'(x)$ | $\rho(\mathbf{x}) \in \mathcal{D}(\mathcal{H}_n)$ | Quantum feature state encoding input $\mathbf{x}$ |
| $O$, $O_\theta = V(\theta)^\dagger O V(\theta)$ | $O$, $O(\boldsymbol{\theta})$ | Hermitian measurement observable / variational observable |
| $f_\theta(x) = \operatorname{Tr}[\rho(x) O_\theta]$ | $f_{\boldsymbol{\theta}}(\mathbf{x}) = \langle O(\boldsymbol{\theta}) \rangle_{\rho(\mathbf{x})}$ | Explicit quantum model (`Eq. (1)`, `Eq. (2)`) |
| $f_\theta(x) = \operatorname{Tr}[\rho_\theta(x) O_\theta]$ | $f_{\boldsymbol{\theta}}(\mathbf{x})$ | Data re-uploading model (`Eq. (5)`) |
| $K(x, x')$ | $k(\mathbf{x}, \mathbf{x}') = \operatorname{Tr}[\rho(\mathbf{x})\rho(\mathbf{x}')]$ | Implicit quantum kernel model |
| $\lambda \ge 0$ | $\lambda \ge 0$ | Regularization parameter in RKHS empirical risk |
| $\|O_\theta\|_\infty$ | $\|O(\boldsymbol{\theta})\|_\infty$ | Spectral / operator norm of variational observable |
| $D$ | $D_{\mathrm{enc}}$ | Number of data-encoding gates (**local override**: disambiguate from trace distance $D$) |
| $M$ | $m$ | Training sample size (**local override**: paper uses $M$) |

### Modeling Assumptions
1. **Explicit vs. Data Re-uploading Circuits (`Eq. (1)`, `Eq. (2)`, `Eq. (5)`):** Explicit models separate fixed data encoding $\rho(\mathbf{x})$ from trainable post-processing $V(\boldsymbol{\theta})$ (`Eq. (2)`), whereas data re-uploading interleaves data-encoding gates and trainable unitaries (`Eq. (5)`), yielding a $\boldsymbol{\theta}$-dependent encoded state $\rho_{\boldsymbol{\theta}}(\mathbf{x})$.
2. **Regularized Empirical Risk & Representer Theorem (`Section III.1`):** Compares explicit and implicit models minimizing $\frac{1}{m}\sum_{i=1}^m \ell(f(\mathbf{x}_i), y_i) + \lambda \|f\|_{\mathcal{H}_k}^2$ for any $\lambda \ge 0$.
3. **Parity Regression Distribution (`Theorem 2`):** Target functions $\{g_A : \{-1, 1\}^{d_{\mathrm{in}}} \to \{-1, 1\}\}_A$ with associated input distributions $\mathcal{D}_A$ evaluated under expected mean-squared error $\mathbb{E}_A \inf_f \mathbb{E}_{\mathbf{x} \sim \mathcal{D}_A}[(g_A(\mathbf{x}) - f(\mathbf{x}))^2]$.

---

## 3. Key Theorems, Lemmas & Bounds

1. **[ESTABLISHED] `[Jerbi et al., 2023, Eq. (1)–(2) & Eq. (5)]`** (`PMC9889392` / `arXiv:2110.13162`):
   - **Statement:** Explicit quantum models are linear models in the Hilbert–Schmidt inner product space of Hermitian matrices:
     $$f(\mathbf{x}) = \operatorname{Tr}[O \rho(\mathbf{x})] \quad \text{(Eq. (1))}, \qquad \tilde{f}_{\boldsymbol{\theta}}(\mathbf{x}) = \operatorname{Tr}[\rho'(\mathbf{x}) O'_{\boldsymbol{\theta}}] \quad \text{(Eq. (2))},$$
     with variational observable $O_{\boldsymbol{\theta}} = V(\boldsymbol{\theta})^\dagger O V(\boldsymbol{\theta})$, whereas data re-uploading models take the form $f_{\boldsymbol{\theta}}(\mathbf{x}) = \operatorname{Tr}[\rho_{\boldsymbol{\theta}}(\mathbf{x}) O_{\boldsymbol{\theta}}]$ (`Eq. (5)`).
   - **Dependencies / Caveats:** Establishes a common operator-inner-product representation for all three model families.

2. **[ESTABLISHED] `[Jerbi et al., 2023, Section III.1]`** (`PMC9889392`):
   - **Statement:** By the classical **representer theorem**, for any regularization parameter $\lambda \ge 0$, the implicit quantum kernel model sharing the feature state $\rho(\mathbf{x})$ achieves regularized training loss less than or equal to any explicit quantum model using the same encoding. However, this training-loss optimality does not constrain out-of-sample generalization error, permitting explicit/re-uploading models to achieve exponential sample-complexity advantages over kernel methods.
   - **Dependencies / Caveats:** Holds for convex regularized empirical risk minimization in the induced RKHS.

3. **[ESTABLISHED] `[Jerbi et al., 2023, Proposition 1]`** (Section III, `PMC9889392`):
   - **Statement:** Given an arbitrary data re-uploading model $f_{\boldsymbol{\theta}}(\mathbf{x}) = \operatorname{Tr}[\rho_{\boldsymbol{\theta}}(\mathbf{x}) O_{\boldsymbol{\theta}}]$ (`Eq. (5)`) and approximation error $\delta > 0$, there exists a mapping to an explicit linear model that encodes $\mathbf{x} = (x_1, \dots, x_{d_{\mathrm{in}}})$ onto ancilla qubits to finite binary precision $\varepsilon = 2^{-p}$ and replaces data-dependent gates with data-independent controlled rotations on the working qubits.
   - **Dependencies / Caveats:** Trade-off is ancilla overhead scaling with precision $p = \log_2(1/\varepsilon)$ and number of encoding gates $D_{\mathrm{enc}}$.

4. **[ESTABLISHED] `[Jerbi et al., 2023, Theorem 1]`** (`PMC9889392` & `arXiv:2110.13162`):
   - **Statement:** Given an arbitrary data re-uploading model $f_{\boldsymbol{\theta}}(\mathbf{x}) = \operatorname{Tr}[\rho_{\boldsymbol{\theta}}(\mathbf{x}) O_{\boldsymbol{\theta}}]$ (`Eq. (5)`) using $D$ (repository $D_{\mathrm{enc}}$) encoding gates, there exists a mapping to an equivalent explicit model $\tilde{f}_{\boldsymbol{\theta}}(\mathbf{x}) = \operatorname{Tr}[\rho'(\mathbf{x}) O'_{\boldsymbol{\theta}}]$ (`Eq. (2)`) such that
     $$\operatorname{Tr}[\rho'(\mathbf{x}) O'_{\boldsymbol{\theta}}] = \operatorname{Tr}[\rho_{\boldsymbol{\theta}}(\mathbf{x}) O_{\boldsymbol{\theta}}] \quad \forall \mathbf{x}, \boldsymbol{\theta}, \qquad \|O'_{\boldsymbol{\theta}}\|_\infty^2 \le (1 - \delta')^{-1} \|O_{\boldsymbol{\theta}}\|_\infty^2$$
     for an arbitrary re-normalization parameter $\delta' > 0$, using additional ancilla qubits and gates.
   - **Dependencies / Caveats:** `[unverified anchor — exact extra qubit/gate count formula in Theorem 1 not verbatim printed]` (the exact asymptotic/explicit qubit and gate overhead expression in terms of $D_{\mathrm{enc}}$ and $\delta'$ was truncated in primary search results and requires direct PDF inspection).

5. **[ESTABLISHED] `[Jerbi et al., 2023, Theorem 2 & Supplementary Section 6]`** (`PMC9889392` & `arXiv:2110.13162`):
   - **Statement:** There exists a regression task specified by input dimension $d \in \mathbb{N}$ ($d_{\mathrm{in}}$), a function family $\{g_A : \{-1, 1\}^d \to \{-1, 1\}\}_A$, and associated input distributions $\mathcal{D}_A$ such that, to achieve average mean-squared error $\mathbb{E}_A \inf_f \mathbb{E}_{\mathbf{x} \sim \mathcal{D}_A}[(g_A(\mathbf{x}) - f(\mathbf{x}))^2] \le \varepsilon$ (for small constant $\varepsilon > 0$):
     - *(i)* any **linear quantum model** must act on $n \ge \frac{d}{4} + \frac{1}{2}\log_2(1 - \varepsilon)$ qubits;
     - *(ii)* any **implicit quantum kernel model** additionally requires $M = \Omega(2^{d/4})$ training samples (repository $m = \Omega(2^{d_{\mathrm{in}}/4})$), even with arbitrary regularization (`Supplementary Section 6`);
     - *(iii)* a **data re-uploading model** acting on a single qubit ($n = 1$) and using $d$ encoding gates can be trained to achieve zero expected error with probability $1 - \delta$ using $M = \mathcal{O}(\log(d/\delta))$ training samples (repository $m = \mathcal{O}(\log(d_{\mathrm{in}}/\delta))$).
   - **Dependencies / Caveats:** Relies on `kubler2021inductive`-style kernel spectral lower bounds against high-dimensional parity families under $\mathcal{D}_A$.

---

## 4. Proof Techniques & Dependencies

- **Quantum Gate Teleportation & Choi–Jamiołkowski Duality (`Proposition 1`, `Theorem 1`):** Moves data-dependent gates out of the sequential circuit into parallel resource states on ancilla qubits, simulating sequential computation via post-selected / teleportation-based linear measurements absorbed into $O'_{\boldsymbol{\theta}}$.
- **Kernel Sample-Complexity Lower Bounds (`Theorem 2`, `Supplementary Section 6`):** Bounds the effective rank / eigenvalue alignment of any fixed quantum kernel against the parity family $\{g_A\}$ over $\{-1, 1\}^{d_{\mathrm{in}}}$ (analogous to `kubler2021inductive` and Hsu-type orthogonal-function lower bounds), showing that regularization cannot bypass the $\Omega(2^{d_{\mathrm{in}}/4})$ sample barrier.
- **Sequential Feature Selection on Single Qubit:** Single-qubit data re-uploading selectively activates relevant input coordinates via trainable rotations, achieving $\mathcal{O}(\log d_{\mathrm{in}})$ sample complexity.

---

## 5. Limitations & Open Gaps

1. **Trainability Trade-off (Convexity vs. Non-Convexity):** Moving from implicit quantum kernels to explicit/data-reuploading models eliminates the kernel sample-complexity explosion (`Theorem 2`) only by replacing convex kernel optimization with **non-convex variational optimization** over $\boldsymbol{\theta}$, re-introducing barren plateaus and local minima (connecting to `anschuetz2022quantum`, `larocca2025barren`).
2. **Tailored Separation Distribution:** `Theorem 2` constructs a synthetic parity task and distribution family $\mathcal{D}_A$ where sequential coordinate selection matches the target structure; whether similar exponential explicit-vs-implicit separations occur on natural classical/AI datasets remains open (`[OPEN HYPOTHESIS]`).
3. **Explicit Conversion Overhead (`Theorem 1`):** Mapping sequential re-uploading circuits to explicit models incurs ancilla qubit and observable-norm overhead; exact qubit/gate overhead scaling in `Theorem 1` is marked `[unverified anchor — exact extra qubit/gate count formula in Theorem 1 not verbatim printed]` pending direct PDF check.

---

## 6. Connections to Repository Research

- **M4 Trade-off Investigation (`research/frameworks/concentration-generalization-trainability-tradeoff.md`):** Provides the critical architectural contrast for M4: fixed quantum kernels face a **concentration–generalization collapse** (`kubler2021inductive`, `thanasilp2024exponential`), whereas variational/re-uploading explicit models evade the kernel sample-complexity barrier (`Theorem 2`) at the expense of **non-convex variational trainability**.
- **Fourier & RFF Dequantization (`schuld2021effect`, `sweke2025potential`, `kairon2026equivalence`):** Extends `schuld2021effect`'s data re-uploading analysis to sample-complexity separation and relates directly to explicit-vs-implicit equivalence results.
- **Open Questions (`research/OPEN_QUESTIONS.md`):** Feeds open questions on characterizing when variational explicit models escape kernel concentration without falling into barren plateaus.

---

## References

- Primary source (`jerbi2023quantum`): verified entry consolidated in [`bibliography/references.bib`](../../bibliography/references.bib) (`DOI: 10.1038/s41467-023-36159-y`, `PMC9889392`, `arXiv:2110.13162`).
- Related internal notes: [`schuld2021effect.md`](schuld2021effect.md), [`kubler2021inductive.md`](kubler2021inductive.md), [`thanasilp2024exponential.md`](thanasilp2024exponential.md), [`sweke2025potential.md`](sweke2025potential.md), [`kairon2026equivalence.md`](kairon2026equivalence.md).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md), with explicit local overrides $d \to d_{\mathrm{in}}$, $D \to D_{\mathrm{enc}}$, $M \to m$).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention (exact qubit/gate overhead formula in `Theorem 1` flagged for direct PDF verification).
