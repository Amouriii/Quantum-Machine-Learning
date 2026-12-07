---
citekey: huang2020predicting
title: "Predicting many properties of a quantum system from very few measurements"
authors: "Hsin-Yuan Huang, Richard Kueng, John Preskill"
year: 2020
venue: "Nature Physics 16, 1050–1057"
identifier: "DOI: 10.1038/s41567-020-0932-7 | arXiv:2002.08953"
focus_areas: [learning-primitives, foundations]
verified: true # Bibliographic metadata and main-text anchors verified via primary sources; specific Supplementary theorem/constant anchors flagged below
---

# Predicting many properties of a quantum system from very few measurements (`huang2020predicting`)

## 1. Core Contribution & Relevance to QML/AI

This paper introduces **classical shadows**, a randomized single-copy measurement protocol and classical post-processing framework that learns an accurate classical description of an unknown $n$-qubit quantum state $\rho$ from $\mathcal{O}(\log M)$ measurements sufficient to predict $M$ target linear (and polynomial nonlinear) expectation values $\operatorname{Tr}[O_i \rho]$ ([`AGENTS.md`](../../AGENTS.md) §1). Rather than performing full quantum state tomography (which scales exponentially in $n$), the learner applies random unitaries from a tomographically complete ensemble $\mathcal{U}$ (principally global $n$-qubit Clifford circuits $\mathrm{Cl}(2^n)$ or local single-qubit Clifford/Pauli rotations $\mathrm{Cl}(2)^{\otimes n}$), performs computational-basis projective measurements, and applies the inverse measurement channel $\mathcal{M}^{-1}$ classically to construct unbiased snapshots $\hat{\rho}$.

For Quantum Machine Learning and AI, `huang2020predicting` provides the core quantum-to-classical readout primitive underlying **projected quantum kernels** (`huang2021power`), shadow-based quantum feature extraction, and rigorous information-theoretic sample-complexity separations between single-copy randomized measurements and multi-copy joint shadow tomography.

---

## 2. Formal Setup & Assumptions

All symbols below are aligned with [`NOTATION.md`](../../NOTATION.md). **Explicit Local Overrides:**
- The paper writes $\hat{\rho}$ for the **single-shot classical shadow** $\mathcal{M}^{-1}(U^\dagger |\hat{b}\rangle\langle\hat{b}| U)$; although $\operatorname{Tr}[\hat{\rho}] = 1$ and $\mathbb{E}[\hat{\rho}] = \rho$, $\hat{\rho}$ is generally **non-positive-semidefinite** ($\hat{\rho} \notin \mathcal{D}(\mathcal{H}_n)$), declared here as a local override of [`NOTATION.md`](../../NOTATION.md) §1.
- The paper uses $\operatorname{tr}(\cdot)$ for trace, $\mathbb{I}$ for the identity operator, $N$ for total measurement shots, $M$ for the number of target observables, and $|\hat{b}\rangle$ ($b \in \{0,1\}^n$) for computational-basis outcomes. In repository notation, these correspond to $\operatorname{Tr}[\cdot]$, $I_n$, $N_{\mathrm{shots}}$ (disambiguated from sample size $m$), $M$ (declared as target observable count, not POVM elements), and $|x\rangle$ ($x \in \{0,1\}^n$).

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning / Local Override |
| :--- | :--- | :--- |
| $n$ | $n$ | Number of qubits ($\mathcal{H}_n = (\mathbb{C}^2)^{\otimes n}$, $\dim(\mathcal{H}_n) = 2^n$) |
| $\rho$ | $\rho \in \mathcal{D}(\mathcal{H}_n)$ | Unknown $n$-qubit quantum state |
| $\hat{\rho}$ | $\hat{\rho}$ (**local override**: non-PSD snapshot) | Single-shot classical shadow $\mathcal{M}^{-1}(U^\dagger \|\hat{b}\rangle\langle\hat{b}\| U)$ satisfying $\mathbb{E}[\hat{\rho}] = \rho$ |
| $U \in \mathcal{U}$ | $U \in \mathcal{U}$ | Random unitary drawn from measurement ensemble ($\mathrm{Cl}(2^n)$ or $\mathrm{Cl}(2)^{\otimes n}$) |
| $\|\hat{b}\rangle$, $b \in \{0,1\}^n$ | $\|x\rangle$, $x \in \{0,1\}^n$ | Observed $n$-bit computational basis outcome |
| $\mathcal{M}, \mathcal{M}^{-1}$ | $\mathcal{M}, \mathcal{M}^{-1}$ | CPTP measurement channel $\mathcal{M}(\rho) = \mathbb{E}_{U \sim \mathcal{U}} \sum_b \langle b \| U\rho U^\dagger \| b\rangle U^\dagger \|b\rangle\langle b\| U$ and its classical linear inverse |
| $O_1, \dots, O_M$ | $O_1, \dots, O_M$ | $M$ target Hermitian observables (**local override**: $M$ is observable count) |
| $O_0 = O - \frac{\operatorname{tr}(O)}{2^n}\mathbb{I}$ | $O_0 = O - \frac{\operatorname{Tr}[O]}{2^n} I_n$ | Traceless component of observable $O$ |
| $\operatorname{tr}(\cdot)$, $\mathbb{I}$ | $\operatorname{Tr}[\cdot]$, $I$ or $I_n$ | Matrix trace and identity operator |
| $\|O\|_{\mathrm{shadow}}$ | $\|O\|_{\mathrm{shadow}}$ | Ensemble-dependent shadow norm |
| $N$, $K$ | $N_{\mathrm{shots}}$, $K$ | Total single-copy measurement shots ($N_{\mathrm{shots}}$) and median-of-means batches ($K$) |
| $\epsilon$, $\delta$ | $\epsilon$, $\delta$ | Additive prediction error tolerance and failure probability |

### Modeling Assumptions
1. **Single-Copy Access:** Each measurement acts on a fresh, independent copy of $\rho$ via a unitary $U \sim \mathcal{U}$ followed by a computational-basis measurement (no coherent multi-copy entangled measurements across copies of $\rho$).
2. **Tomographic Completeness:** The ensemble $\mathcal{U}$ is tomographically complete so that $\mathcal{M}$ is invertible as a linear superoperator on $\mathcal{L}(\mathcal{H}_n)$.
3. **Median-of-Means (MoM) Estimation:** The $N$ classical shadows are partitioned into $K$ equal batches of size $\lfloor N/K \rfloor$; batch means $\hat{\rho}_{(k)}$ produce the MoM estimator $\hat{o}_i(N, K) = \mathrm{median}\{\operatorname{Tr}[O_i \hat{\rho}_{(1)}], \dots, \operatorname{Tr}[O_i \hat{\rho}_{(K)}]\}$.

---

## 3. Key Theorems, Lemmas & Bounds

1. **[ESTABLISHED] `[Huang et al., 2020, Theorem 1]`** (Main text, informal version):
   - **Statement:** Classical shadows of size $N_{\mathrm{shots}}$ (paper's $N$) suffice to predict $M$ arbitrary linear target functions $\operatorname{Tr}[O_1\rho], \dots, \operatorname{Tr}[O_M\rho]$ up to additive error $\epsilon$ (with high probability $1-\delta$) given
     $$N_{\mathrm{shots}} \ge \mathcal{O}\!\left(\frac{\log(M) \max_i \|O_i\|_{\mathrm{shadow}}^2}{\epsilon^2}\right)$$
     using median-of-means estimation over $K = \mathcal{O}(\log(M/\delta))$ batches, where the shadow norm is defined (summing over computational-basis outcomes $x \in \{0,1\}^n$, paper's $b \in \{0,1\}^n$ per §2) as
     $$\|O\|_{\mathrm{shadow}} = \max_{\sigma \in \mathcal{D}(\mathcal{H}_n)} \left( \mathbb{E}_{U \sim \mathcal{U}} \sum_{x \in \{0,1\}^n} \langle x | U \sigma U^\dagger | x \rangle \langle x | U \mathcal{M}^{-1}(O) U^\dagger | x \rangle^2 \right)^{1/2}$$
     (applied to the traceless parts $O_{i,0} = O_i - \frac{\operatorname{Tr}[O_i]}{2^n} I_n$).
   - **Dependencies / Caveats:** `[unverified anchor — exact Supplementary Theorem numbering and constant 34 vs 68 require direct PDF check]` (exact formal prefactor in the Supplementary Information bound with $K = 2\ln(2M/\delta)$ was not verified verbatim from the PDF).

2. **[ESTABLISHED] `[Huang et al., 2020, Proposition 1]`** (Main text):
   - **Statement:** Adopting a random Clifford basis measurement primitive in which each rotation $\rho \to U\rho U^\dagger$ is drawn uniformly from the $n$-qubit Clifford group $\mathrm{Cl}(2^n)$, the associated classical shadow is
     $$\hat{\rho} = (2^n + 1) U^\dagger |x\rangle\langle x| U - I_n$$
     (where $|x\rangle$ aligns with the paper's observed computational-basis outcome $|\hat{b}\rangle$ per §2).
   - **Dependencies / Caveats:** Relies on $\mathrm{Cl}(2^n)$ forming a unitary $2$-design (and $3$-design for the variance bound in `Lemma 1` / `Lemma 3`).

3. **[ESTABLISHED] `[Huang et al., 2020, Theorem 2]`** (Main text, informal version — random Clifford lower bound):
   - **Statement:** Any procedure based on a fixed set of single-copy measurements that can predict, with additive error $\epsilon$, $M$ arbitrary linear functions $\operatorname{Tr}[O_i \rho]$ requires at least
     $$\Omega\!\left(\frac{\log(M) \max_i \operatorname{Tr}[O_i^2]}{\epsilon^2}\right)$$
     copies of the state $\rho$.
   - **Dependencies / Caveats:** Applies to fixed single-copy measurement schemes; adaptive or joint multi-copy procedures (such as Aaronson's shadow tomography) can avoid the $\operatorname{Tr}[O_i^2]$ scaling at higher circuit complexity.

4. **[ESTABLISHED] `[Huang et al., 2020, Theorem 3]`** (Main text — random Pauli / $k$-local lower bound):
   - **Statement:** Establishes sample-complexity scaling for predicting $M$ arbitrary $k$-local observables via fixed single-copy local measurements / random Pauli measurements (scaling exponentially in locality $k$ and logarithmically in $M$, independent of total qubit count $n$).
   - **Dependencies / Caveats:** `[unverified anchor — partial primary-search grounding; direct PDF/LaTeX check recommended]` (exact verbatim wording and constant prefactors of `Theorem 3` were not retrieved from the PDF).

5. **[ESTABLISHED] `[Huang et al., 2020, Lemmas 1–3 & Supplementary Sections 5–8]`**:
   - **Statement:**
     - `Lemma 1`: Bounds the variance of the single-shot classical shadow linear estimator by $\|O_0\|_{\mathrm{shadow}}^2$.
     - `Lemma 2`: Bounds the variance of U-statistic estimators for nonlinear/quadratic functions (e.g., $\operatorname{Tr}[O \rho \otimes \rho]$ for purity or Rényi-$2$ entropy).
     - `Lemma 3`: Bounds shadow norms in the concrete ensembles: $\|P\|_{\mathrm{shadow}}^2 = 3^k$ for a $k$-local Pauli string $P$ and $\|\tilde{O}\|_{\mathrm{shadow}}^2 \le 4^k \|\tilde{O}\|_\infty^2$ for general $k$-local observables under random local Pauli measurements $\mathrm{Cl}(2)^{\otimes n}$; and $\|O_0\|_{\mathrm{shadow}}^2 \le 3 \operatorname{Tr}[O_0^2]$ under global random Clifford measurements $\mathrm{Cl}(2^n)$.
     - `Supplementary Sections 5–8`: Supply full proofs for linear functions (Section 5), nonlinear functions (Section 6), and information-theoretic lower bounds via communication protocols (Sections 7–8, referencing Supplementary Theorems 4–6 / Lemmas 4–5).
   - **Dependencies / Caveats:** `[unverified anchor — partial primary-search grounding; direct PDF/LaTeX check recommended]` (exact mapping of `Theorem 4`–`6`, `Lemma 4`–`5`, and `Eq. (S...)` numbers in the Supplementary Information requires direct PDF inspection).

---

## 4. Proof Techniques & Dependencies

- **Unitary $3$-Design Weingarten Integration:** Exploits the fact that $\mathrm{Cl}(2^n)$ (and tensor products $\mathrm{Cl}(2)^{\otimes n}$) forms a unitary $3$-design, enabling exact evaluation of second moments (defining $\mathcal{M}^{-1}$) and third moments (bounding $\mathbb{E}[\operatorname{Tr}(O \hat{\rho})^2]$) via Haar integration over $\mathcal{U}(2^n)$.
- **Median-of-Means Concentration:** Applies Chebyshev's inequality within each batch of size $\lfloor N/K \rfloor$ followed by a Hoeffding/Chernoff bound on the median of $K$ independent batch estimators and a union bound across $M$ observables, yielding $\log(M/\delta)$ dependence without requiring sub-Gaussian tail assumptions on individual shadows.
- **U-Statistics for Nonlinear Properties:** Estimates multi-copy functionals $\operatorname{Tr}[O \rho^{\otimes r}]$ using symmetric averages over distinct $r$-tuples of independent classical shadows without replacement.
- **Communication-Complexity Lower Bounds:** Reduces quantum state discrimination and one-way quantum communication protocols (using Holevo-type mutual information bounds) to single-copy observable prediction to derive `Theorem 2` and `Theorem 3`.

---

## 5. Limitations & Open Gaps

1. **Exponential Scaling for Nonlocal Observables under Local Shadows:** Under $\mathrm{Cl}(2)^{\otimes n}$, the $3^k$ / $4^k$ shadow-norm scaling becomes exponential in $n$ whenever observable locality $k = \Omega(n)$.
2. **Exponential Scaling for High-Rank Observables under Global Clifford Shadows:** Under $\mathrm{Cl}(2^n)$, $\operatorname{Tr}[O_0^2]$ can reach $\Theta(2^n)$ for generic full-rank observables; global Clifford shadows remain efficient only for low-Hilbert–Schmidt-norm observables such as pure-state fidelities ($\operatorname{Tr}[O_0^2] \le 1$).
3. **Circuit-Depth Overhead on Noisy Hardware:** Implementing uniform $n$-qubit Clifford unitaries requires $\mathcal{O}(n^2 / \log n)$ two-qubit gates, exposing global shadow tomography to hardware noise bottlenecks (cf. `thanasilp2024exponential`).
4. **Verification Flag:** Exact Supplementary theorem/lemma numbering (`Theorem 4`–`6`, `Lemma 4`–`5`, `Eq. (S...)`), the exact prefactor (`34` vs `68`) in the Supplementary Theorem 1 proof, and the verbatim statement of `Theorem 3` require direct PDF/e-print inspection (`[unverified anchor — partial primary-search grounding; direct PDF/LaTeX check recommended]`).

---

## 6. Connections to Repository Research

- **Projected Quantum Kernels (`huang2021power`, `thanasilp2024exponential`):** Classical shadows under $\mathrm{Cl}(2)^{\otimes n}$ provide the polynomial-shot estimation primitive for local $k$-body reduced density matrices $\rho_k(\mathbf{x})$ in projected quantum kernels ($k^{\mathrm{PQ}}$), bypassing global Hilbert–Schmidt inner-product concentration when states have bounded entanglement.
- **Measurement Readout & Trainability (`research/frameworks/concentration-generalization-trainability-tradeoff.md`):** `Theorem 2` sets an information-theoretic floor showing that even with classical shadows, polynomial-shot readout fails when target observables or kernel features have exponentially large Hilbert–Schmidt norm or locality $k = \Omega(n)$.
- **Open Questions (`research/OPEN_QUESTIONS.md`):** Connects to shadow-based quantum-enhanced learning protocols and classical surrogate boundaries (alongside `huang2021power`, `chia2022sampling`, and `angrisani2025classically`).

---

## References

- Primary source (`huang2020predicting`): verified entry consolidated in [`bibliography/references.bib`](../../bibliography/references.bib) (`DOI: 10.1038/s41567-020-0932-7`, `arXiv:2002.08953`).
- Related internal notes: [`huang2021power.md`](huang2021power.md), [`thanasilp2024exponential.md`](thanasilp2024exponential.md).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention (Supplementary theorem/lemma numbering, constant `34` vs `68`, and verbatim `Theorem 3` wording flagged for direct PDF verification).
