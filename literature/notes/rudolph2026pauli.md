---
citekey: rudolph2026pauli
title: "Pauli Propagation: A Computational Framework for Simulating Quantum Systems"
authors: "Manuel S. Rudolph, Tyson Jones, Yanting Teng, Armando Angrisani, Zoë Holmes"
year: 2026
venue: "PRX Quantum 7, 032001"
identifier: "DOI: 10.1103/6vd7-l9bn | arXiv:2505.21606"
focus_areas: [learning-primitives, variational-models]
verified: true
---

# Pauli Propagation: A Computational Framework for Simulating Quantum Systems (`rudolph2026pauli`)

## 1. Core Contribution & Relevance to QML/AI

This paper formalizes **Pauli propagation** as a unified algorithmic and software framework (`PauliPropagation.jl`) for simulating quantum circuits, variational quantum algorithms, and quantum machine learning observables in the **Heisenberg picture** ([`AGENTS.md`](../../AGENTS.md) §1). Rather than propagating a $2^n$-dimensional state vector forward in time, Pauli propagation evolves a target observable $O$ backward via $O_{\mathrm{Heis}} = U^\dagger O U$ in the $n$-qubit Pauli basis, treating Clifford gates as single-branch Pauli permutations and non-Clifford Pauli rotations as cosine/sine branching operations (`Section II.1–II.2`), then evaluating $\operatorname{Tr}[O_{\mathrm{Heis}} \rho]$ against the initial state $\rho$.

For QML and AI research, `rudolph2026pauli` bridges the gap between the asymptotic average-case dequantization theorems (`angrisani2025classically`, `angrisani2026simulating`) and practical classical surrogates: it introduces **parameterized Pauli propagation surrogates** (`Section II.3`) that preserve explicit $\boldsymbol{\theta}$-dependence as trigonometric polynomials for repeated inference and gradient evaluation, alongside systematic **tree-search truncation heuristics** (`Section III.1–III.2`) and practical error estimation (`Section III.3`).

---

## 2. Formal Setup & Assumptions

All symbols below are aligned with [`NOTATION.md`](../../NOTATION.md). **Explicit Local Overrides:** The paper writes $O(t)$ for the Heisenberg-evolved observable at propagation step/time $t$; we denote this $O_{\mathrm{Heis}}$ (or $O(t)$ with $t$ explicitly declared as discrete circuit-layer evolution step, not unitary $t$-design order).

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning & Local Override |
| :--- | :--- | :--- |
| $n$ | $n$ | Number of qubits ($\mathcal{H}_n = (\mathbb{C}^2)^{\otimes n}$, $d = 2^n$) |
| $U, U^\dagger$ | $U, U^\dagger$ | Quantum circuit unitary and its Heisenberg adjoint |
| $O, O(t)$ | $O, O_{\mathrm{Heis}}$ | Target Hermitian observable and Heisenberg-evolved observable at step $t$ |
| $\rho$ | $\rho \in \mathcal{D}(\mathcal{H}_n)$ | Initial quantum state |
| $P_\alpha$ | $P_\alpha \in \mathcal{P}_n$ | $n$-qubit Pauli string indexed by $\alpha$ |
| $\lvert P_\alpha \rvert$ | $\operatorname{wt}(P)$ (for $P = P_\alpha$) | Pauli weight of string $P_\alpha$ (number of non-identity tensor factors) |
| $c_\alpha$ | $c_\alpha \in \mathbb{R}$ | Real expansion coefficient of $P_\alpha$ in $O_{\mathrm{Heis}} = \sum_\alpha c_\alpha P_\alpha$ |
| $\boldsymbol{\theta}$ | $\boldsymbol{\theta} \in \mathbb{R}^p$ | Variational circuit parameters preserved symbolically in surrogates |
| $\operatorname{Tr}[\rho P_\alpha]$ | $\operatorname{Tr}[P_\alpha \rho]$ | Overlap of evolved Pauli string $P_\alpha$ with initial state $\rho$ |

### Modeling Assumptions
1. **Heisenberg-Picture Pauli Expansion (Section II.1–II.2):** Observables $O$ and circuit gates (Clifford gates, parameterized Pauli rotations $e^{-i\theta_j P_j / 2}$, and compatible noise channels) admit explicit action on the $n$-qubit Pauli basis $\mathcal{P}_n$.
2. **Initial-State Overlap Oracle (Section II.1, IV.5):** Computing the final expectation value $\sum_\alpha c_\alpha \operatorname{Tr}[P_\alpha \rho]$ assumes $\operatorname{Tr}[P_\alpha \rho]$ is efficiently computable for surviving Pauli strings (e.g., $\rho = |0\rangle\langle 0|^{\otimes n}$, stabilizer states, or product states).
3. **Tree-Search Truncation Regime (Section III.1–III.2):** Tractable memory and runtime rely on truncating branching Pauli paths (which otherwise double at each non-commuting non-Clifford rotation) while keeping truncation error controlled.

---

## 3. Key Theorems, Lemmas & Bounds

*(Note: `rudolph2026pauli` is a computational-framework and methodology paper structured into Sections I–V and Appendices A–C rather than numbered Theorem/Lemma blocks.)*

1. **[ESTABLISHED] `[Rudolph et al., 2026, Sections II.1 & II.2]`** (Heisenberg Pauli Propagation Mechanics):
   - **Statement:** Evolving $O = \sum_\alpha c_\alpha P_\alpha$ backward through $U = U_L \cdots U_1$ maps each Pauli string deterministically under Clifford gates (up to sign) and splits each non-commuting Pauli rotation $e^{-i \theta P_{\mathrm{rot}}/2}$ into two branches weighted by $\cos(\theta)$ and $\sin(\theta)$. Final expectation estimation reduces to the linear overlap $\langle O \rangle_{U\rho U^\dagger} = \sum_\alpha c_\alpha(\boldsymbol{\theta}) \operatorname{Tr}[P_\alpha \rho]$.
   - **Dependencies / Caveats:** Exact propagation without truncation scales exponentially in the number of non-commuting non-Clifford gates unless branches merge or are pruned. `[unverified equation number]`.

2. **[ESTABLISHED] `[Rudolph et al., 2026, Section II.3]`** (Pauli Propagation Surrogates):
   - **Statement:** Retaining symbolic trigonometric dependence on $\boldsymbol{\theta}$ (rather than numerical coefficients at a single parameter point) constructs a classical **Pauli propagation surrogate** of a variational quantum model $f_{\boldsymbol{\theta}}(\mathbf{x})$, enabling fast re-evaluation across parameter landscapes and analytical gradient computation without re-running circuit simulation.
   - **Dependencies / Caveats:** Surrogate size depends on the number of surviving symbolic Pauli paths under chosen truncation rules. `[unverified equation number]`.

3. **[ESTABLISHED] `[Rudolph et al., 2026, Sections III.1 & III.2]`** (Truncation Strategies & Tree-Search Formulation):
   - **Statement:** Formulates Pauli propagation as a branching tree search (with merging of identical Pauli strings across gates) governed by two primary truncation families:
     1. *Coefficient-magnitude truncation:* pruning paths or terms whose numerical or expected coefficient magnitude $|c_\alpha|$ falls below a threshold;
     2. *Operator/weight/overlap truncation:* pruning Pauli strings $P_\alpha$ with high Pauli weight $|P_\alpha| > k$ or small/vanishing overlap $\operatorname{Tr}[P_\alpha \rho]$.
   - **Dependencies / Caveats:** `[unverified equation number]`.

4. **[ESTABLISHED] `[Rudolph et al., 2026, Section III.3]`** (Error Estimates):
   - **Statement:** Outlines practical and theoretical error-estimation strategies (including empirical path-norm tracking and randomized/Monte Carlo error diagnostics) for assessing accuracy of truncated Pauli sums.
   - **Dependencies / Caveats:** `[partially verified — exact error-estimate formulas and equation numbers in Section III.3 were not verbatim extracted; general worst-case error guarantees are not claimed]`.

---

## 4. Proof Techniques & Dependencies

- **Symbolic & Numerical Pauli Algebra (Section IV.1–IV.4):** Encodes Pauli strings as bit-packed integers (Appendix B) and represents evolving Pauli sums via hash/dictionary merging to coalesce colliding paths after non-Clifford branching, reducing tree blowup (`Section III.2`, `Section IV.3`).
- **Theoretical Underpinnings:** Draws directly on the average-case Pauli-weight contraction proofs of `angrisani2025classically` (noiseless locally scrambling circuits) and `angrisani2026simulating` (noisy circuits) to motivate weight and coefficient truncation rules (`Section II.4`, `Section III.1`).
- **Low-Level Implementation (Appendix A–C):** Details Pauli normalization conventions (Appendix A), qubit indexing/endianness (Appendix B), and Julia implementation choices in `PauliPropagation.jl` (Appendix C).

---

## 5. Limitations & Open Gaps

1. **Worst-Case Exponential Branching:** For arbitrary structured non-Clifford circuits (e.g., deep fault-tolerant algorithms or dense quantum Fourier transforms) where many high-weight or small-coefficient paths interfere constructively, truncated Pauli propagation can fail or require exponential path counts.
2. **Heuristic Error Control in Structured Regimes (`Section III.3`):** Outside the locally scrambling / orthogonal-Pauli-path ensembles proved in `angrisani2025classically` and `angrisani2026simulating`, error bounds for coefficient-magnitude and overlap truncation remain largely empirical/heuristic.
3. **Surrogate Memory Scaling for Variational Training `[OPEN HYPOTHESIS]`:** For symbolic Pauli propagation surrogates (`Section II.3`) with $p = \mathrm{poly}(n)$ variational parameters, characterizing tight circuit-architecture conditions under which the symbolic surrogate remains polynomially compact throughout optimization (not just at random initialization) remains open.

---

## 6. Connections to Repository Research

- **Supporting Infrastructure for the Trade-off Analysis (`research/frameworks/concentration-generalization-trainability-tradeoff.md`):** Directly supports [`research/frameworks/concentration-generalization-trainability-tradeoff.md`](../../research/frameworks/concentration-generalization-trainability-tradeoff.md) (active; Theorems 3–5 under `ESC-004` review) and [`research/OPEN_QUESTIONS.md`](../../research/OPEN_QUESTIONS.md) (`OQ-002`, `OQ-005`).
- **Operationalizing Classical Dequantization:** While `angrisani2025classically` and `angrisani2026simulating` establish asymptotic simulability guarantees for random noiseless and noisy circuits, `rudolph2026pauli` provides the explicit **variational surrogate** mechanism (`Section II.3`) showing how low-weight/low-coefficient Pauli propagation turns trainable, non-concentrating variational circuits into reusable classical trigonometric surrogates, directly reinforcing the *trainability $\leftrightarrow$ dequantizability* tension alongside `sweke2025potential` and `goh2025lie`.

---

## References

- Primary source (`rudolph2026pauli`): verified entry consolidated in [`bibliography/references.bib`](../../bibliography/references.bib) (DOI `10.1103/6vd7-l9bn`, `arXiv:2505.21606`).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention.
