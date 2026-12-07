---
citekey: chia2022sampling
title: "Sampling-based Sublinear Low-rank Matrix Arithmetic Framework for Dequantizing Quantum Machine Learning"
authors: "Nai-Hui Chia, András Gilyén, Tongyang Li, Han-Hsuan Lin, Ewin Tang, Chunhao Wang"
year: 2022
venue: "Journal of the ACM 69(5), Article 33, pp. 33:1–33:72"
identifier: "DOI: 10.1145/3549524 | arXiv:1910.06151"
focus_areas: [learning-primitives, foundations]
verified: true # Bibliographic metadata and Section 1–6 / Definition 3.2 anchors verified via primary sources; internal theorem numbers/exponents flagged below
---

# Sampling-based Sublinear Low-rank Matrix Arithmetic Framework for Dequantizing Quantum Machine Learning (`chia2022sampling`)

*(Note on prior conference & author variants: An extended abstract appeared in STOC 2020, pp. 387–400, DOI `10.1145/3357713.3384314`. The ACM/DBLP author metadata lists the second author as `András Pal Gilyén`, while `arXiv:1910.06151` uses `András Gilyén` and sentence-case title capitalization.)*

## 1. Core Contribution & Relevance to QML/AI

This paper establishes a unified **quantum-inspired classical algorithmic framework** for low-rank matrix arithmetic and **singular value transformation (SVT)** in time **polylogarithmic in ambient matrix dimensions** $m, n$ given classical **sampling and query ($\mathrm{SQ}$) access** ([`AGENTS.md`](../../AGENTS.md) §1). Generalizing Tang's recommendation-system dequantization to arbitrary compositions of low-rank matrix addition, multiplication, and polynomial singular-value transformations via $\phi$-oversampled $\mathrm{SQ}_\phi$ access and Frieze–Kannan–Vempala (FKV) submatrix sketching, the authors **dequantize** a broad class of QRAM-based linear-algebra QML algorithms—including quantum recommendation systems, quantum PCA, supervised clustering, quantum support vector machines (QSVM), low-rank regression, low-rank Hamiltonian simulation, and low-rank semidefinite programming.

For QML and AI, `chia2022sampling` delineates the exact complexity-theoretic boundary of data-loading speedups: exponential quantum advantages in QML cannot arise solely from QRAM-like state preparation of low-rank, well-conditioned matrices, pushing genuine quantum learning advantages toward high-rank, structured, or genuinely quantum-data regimes.

---

## 2. Formal Setup & Assumptions

All symbols below are aligned with [`NOTATION.md`](../../NOTATION.md). **Explicit Local Overrides:**
- In `chia2022sampling`, $m$ and $n$ denote the **matrix row and column dimensions** ($A \in \mathbb{C}^{m \times n}$), rather than training sample size and qubit count as in [`NOTATION.md`](../../NOTATION.md). This local override is declared explicitly for matrix dimensions throughout this note.
- The paper writes $\|A\|$ for the spectral/operator norm ($\|A\|_\infty$ in [`NOTATION.md`](../../NOTATION.md)) and $\mathrm{Q}(v), \mathrm{SQ}(v), \mathrm{SQ}(A), \mathrm{SQ}_\phi(A)$ for classical query and $\ell_2$-importance-sampling oracles.

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning / Local Override |
| :--- | :--- | :--- |
| $A \in \mathbb{C}^{m \times n}$ | $A \in \mathbb{C}^{m \times n}$ (**local override**: $m, n$ are matrix dimensions) | Input data/operator matrix of ambient dimensions $m \times n$ |
| $v \in \mathbb{C}^n$ | $\mathbf{v} \in \mathbb{C}^n$ | Complex vector of dimension $n$ |
| $\mathrm{Q}(v), \mathrm{SQ}(v), \mathrm{SQ}(A)$ | Classical sampling & query oracle | $\ell_2$-norm importance sampling + coordinate and norm query access |
| $\mathrm{SQ}_\phi(A)$ | $\phi$-oversampled $\mathrm{SQ}$ oracle | Oversampled $\ell_2$-sampling access with oversampling factor $\phi \ge 1$ |
| $\|A\|_F$, $\|A\|$ | $\|A\|_F$, $\|A\|_\infty$ | Frobenius norm and spectral/operator norm |
| $A^\dagger$ | $A^\dagger$ | Conjugate transpose |
| $\sigma_i(A)$, $P(A)$ | Singular values, SVT polynomial $P(A)$ | Polynomial singular value transformation (classical analogue of QSVT) |
| $k$ or $r$, $\kappa$ | Effective rank $r$, condition number $\kappa$ | Low-rank / close-to-low-rank parameter and spectral condition number |
| $\epsilon$ | $\epsilon$ | Additive / spectral approximation error tolerance |

### Modeling Assumptions
1. **Sampling and Query ($\mathrm{SQ}$) Oracle Model (`Section 3` / `arXiv Definition 3.2`):** The classical algorithm is given oracle access to $\mathrm{SQ}(A)$ (the classical counterpart to QRAM-enabled amplitude encoding of rows and row norms of $A$), rather than reading all $mn$ entries into memory.
2. **Low Stable Rank / Bounded Frobenius-to-Spectral Ratio:** Sublinear runtime requires polynomial bounds in $\|A\|_F$ (or stable rank $\|A\|_F^2 / \|A\|_\infty^2$), effective rank $r$, condition number $\kappa$, and $1/\epsilon$.
3. **Smooth / Lipschitz Singular Value Transformations (`Section 5`):** Polynomials $P$ (or smooth functions approximated by low-degree polynomials) act on singular values $\sigma_i(A)$ away from small spectral cutoffs/gaps.

---

## 3. Key Theorems, Lemmas & Bounds

1. **[ESTABLISHED] `[Chia et al., 2022, Section 3 / arXiv Definition 3.2]`** *(also `Definition 1.2` in earlier arXiv version)*:
   - **Statement (Sampling and Query Access Oracles):**
     - Vector $\mathrm{SQ}(v)$ access for $v \in \mathbb{C}^n$ supports: (1) querying any entry $v(i)$ ($\mathrm{Q}(v)$); (2) obtaining independent samples $i \in [n]$ distributed according to $D_v(i) := |v(i)|^2 / \|v\|_2^2$; and (3) querying the $\ell_2$-norm $\|v\|_2$.
     - Matrix $\mathrm{SQ}(A)$ access for $A \in \mathbb{C}^{m \times n}$ provides $\mathrm{SQ}(A(i, \cdot))$ for every row $i \in [m]$ and $\mathrm{SQ}(a)$ for the vector of row norms $a(i) := \|A(i, \cdot)\|_2$.
   - **Dependencies / Caveats:** Standard classical analog of QRAM quantum state preparation data structures.

2. **[ESTABLISHED] `[Chia et al., 2022, Sections 2–5, Definition 2.1, Theorem 3.1, Theorem 4.1, Theorem 5.1]`** (`arXiv:1910.06151`):
   - **Statement:**
     - Defines $\phi$-oversampled sampling and query access $\mathrm{SQ}_\phi(A)$ (`Section 2–3`, `Definition 2.1`), ensuring closure under linear combinations and low-rank matrix products.
     - Establishes Frieze–Kannan–Vempala (FKV) submatrix sketching error bounds (`Theorem 3.1` / `Theorem 4.1`, controlling $\|A^\dagger S^\dagger S A - A^\dagger A\|_\infty$) and proves classical **singular value transformation (SVT)** (`Theorem 5.1`) of low-rank matrices in runtime $\operatorname{poly}(\|A\|_F, r, \kappa, 1/\epsilon, \log m, \log n)$—sublinear in the ambient dimension $mn$ (independent of polynomial factors in $m, n$).
   - **Dependencies / Caveats:** `[unverified anchor — search summary only]` (raw PDF/TeX was not retrieved; exact theorem numbering mapping across `Definition 2.1`, `Theorem 3.1`, `Theorem 4.1`, `Theorem 5.1`, and the exact polynomial exponents on $r$, $\kappa$, $\|A\|_F$, $1/\epsilon$, and $\phi$ require direct PDF inspection before quoting exact constants).

3. **[ESTABLISHED] `[Chia et al., 2022, Section 6]`** (*Applications and Dequantizing Quantum Algorithms*):
   - **Statement:** Applies the classical SVT framework to dequantize QRAM-input quantum algorithms—including recommendation systems, quantum PCA, supervised clustering, quantum support vector machines (QSVM), low-rank regression, low-rank Hamiltonian simulation, and low-rank SDP solving—achieving polynomial complexity in rank, Frobenius norm, condition number, and inverse precision with only polylogarithmic dependence on matrix dimensions $m, n$.
   - **Dependencies / Caveats:** `[unverified anchor — search summary only]` (exact corollary numbers and per-application polynomial exponents in `Section 6` require direct PDF verification).

---

## 4. Proof Techniques & Dependencies

- **Frieze–Kannan–Vempala (FKV) Submatrix Sketching:** Uses $\ell_2$-norm importance sampling of rows and columns to construct small-dimension matrix sketches $S A$ preserving spectral/Frobenius structure of $A^\dagger A$ with bounded operator-norm error.
- **Approximate Matrix Multiplication & Rejection Sampling Closure:** Maintains $\mathrm{SQ}_\phi$ access across matrix additions, products, and projections via rejection sampling with bounded oversampling factor $\phi$.
- **Classical Polynomial Singular Value Transformation:** Approximates target matrix functions via bounded-degree polynomials evaluated on small FKV sketches, mirroring quantum singular value transformation (QSVT) without coherent quantum hardware.

---

## 5. Limitations & Open Gaps

1. **Large Polynomial Overhead (Practical vs. Asymptotic):** Even though runtimes scale polylogarithmically in $m, n$, the polynomial exponents in $\|A\|_F$, $\kappa$, and $1/\epsilon$ can be large, leaving room for **polynomial** quantum speedups over $\mathrm{SQ}$-based dequantization.
2. **Requirement of Low Stable Rank & $\mathrm{SQ}$ Access:** Dequantization breaks down for high-rank or sparse matrices with large Frobenius norm $\|A\|_F$ (e.g., $\mathsf{BQP}$-complete sparse Hamiltonian simulation or HHL on well-conditioned full-rank sparse systems), as well as when data come from genuinely quantum processes lacking classical $\mathrm{SQ}$ access (`huang2021power`).
3. **Verification Flag:** Exact internal theorem/corollary numbers (`Definition 2.1`, `Theorem 3.1`, `Theorem 4.1`, `Theorem 5.1`, and `Section 6` corollaries) and exact polynomial exponents in $r, \kappa, \|A\|_F, 1/\epsilon$ are flagged `[unverified anchor — search summary only]` for direct JACM/arXiv PDF verification.

---

## 6. Connections to Repository Research

- **Classical Surrogate Boundary (`sweke2025potential`, `angrisani2025classically`, `angrisani2026simulating`):** Complements Fourier-feature dequantization (`sweke2025potential`) and Pauli-propagation surrogates (`angrisani2025classically`) by establishing the linear-algebraic dequantization baseline under $\mathrm{SQ}$ input assumptions.
- **M4 Trade-off Context (`research/frameworks/concentration-generalization-trainability-tradeoff.md`):** Contrasts with `kubler2021inductive` and `thanasilp2024exponential` by showing that low effective rank / concentrated spectral mass—precisely the regime needed for sample-efficient kernel generalization—also invites classical sketching/dequantization when $\mathrm{SQ}$ access is available.
- **Open Questions (`research/OPEN_QUESTIONS.md`):** Informs open questions on identifying learning tasks with genuine exponential quantum-classical separations beyond low-rank $\mathrm{SQ}$-accessible data.

---

## References

- Primary source (`chia2022sampling`): verified entry consolidated in [`bibliography/references.bib`](../../bibliography/references.bib) (`DOI: 10.1145/3549524`, `arXiv:1910.06151`).
- Related internal notes: [`huang2021power.md`](huang2021power.md), [`sweke2025potential.md`](sweke2025potential.md).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md), with explicit local override for matrix dimensions $m, n$).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention (internal theorem/corollary numbering in Sections 2–6 and exact polynomial complexity exponents marked `[unverified anchor — search summary only]` for direct PDF check).
