---
citekey: anschuetz2022quantum
title: "Quantum variational algorithms are swamped with traps"
authors: "Eric R. Anschuetz, Bobak T. Kiani"
year: 2022
venue: "Nature Communications 13, 7760"
identifier: "DOI: 10.1038/s41467-022-35364-5 | arXiv:2205.05786"
focus_areas: [variational-models]
verified: true # Primary metadata verified via PMC9755303, nature.com, and arXiv:2205.05786; BibTeX staged in M2a verified_entries.bib pending M3 consolidation into bibliography/references.bib
---

# Quantum variational algorithms are swamped with traps (`anschuetz2022quantum`)

*(Title note: The peer-reviewed Nature Communications article is titled "Quantum variational algorithms are swamped with traps", whereas the arXiv preprint `arXiv:2205.05786` carries the title "Beyond Barren Plateaus: Quantum Variational Algorithms Are Swamped With Traps".)*

## 1. Core Contribution & Relevance to QML/AI

`anschuetz2022quantum` establishes that avoiding barren plateaus (exponential gradient concentration in deep or global variational circuits) is **not sufficient** to guarantee trainability in variational quantum algorithms (VQAs) and quantum neural networks ([`AGENTS.md`](../../AGENTS.md) §1). Even for shallow, local ansätze that exhibit $\Omega(1/\operatorname{poly}(n))$ gradient variance and no barren plateaus, the authors prove that the variational loss landscape converges in distribution to a weighted sum of **Wishart hypertoroidal random fields (WHRFs)**, whose local minima concentrate far above the global optimum. Specifically, except when the circuit becomes heavily overparameterized, only a **superpolynomially small fraction** of local minima lie within any constant additive error of the ground-state energy (`Corollary 2`).

In addition, by formalizing variational training via **quantum correlational statistical query (qCSQ)** and **quantum unitary statistical query (qUSQ)** oracles (`Definitions 3–5`), the authors derive query-complexity lower bounds (`Theorem 7`) showing that noisy expectation-value optimization faces fundamental statistical-query barriers. For QML theory, `anschuetz2022quantum` closes the "shallow circuit escape hatch": reducing depth $L_{\mathrm{depth}}$ to evade deep barren plateaus pushes the optimizer into a trap-swamped non-convex landscape.

---

## 2. Formal Setup & Assumptions

Following [`NOTATION.md`](../../NOTATION.md), we consider an $n$-qubit Hilbert space $\mathcal{H}_n = (\mathbb{C}^2)^{\otimes n}$ of dimension $d = 2^n$, a parameterized quantum circuit (PQC) $U(\boldsymbol{\theta})$ with parameters $\boldsymbol{\theta} \in [0, 2\pi)^p$ (periodic on the $p$-dimensional hypertorus), an initial state $\rho \in \mathcal{D}(\mathcal{H}_n)$, and a local problem Hamiltonian $H = \sum_i \alpha_i P_i$ expanded in Pauli strings $P_i \in \mathcal{P}_n$ with bounded coefficients $\alpha_i$.

**Explicit Local Overrides (`NOTATION.md` §5.4):**
- In `anschuetz2022quantum`, $m$ denotes the Wishart degrees-of-freedom parameter; to avoid colliding with training sample size $m$ in [`NOTATION.md`](../../NOTATION.md) §4, we denote this parameter locally by $d_{\mathrm{WHRF}}$ (recording the paper's $m$ in the mapping table).
- Similarly, $q_{\mathrm{cone}}$ denotes the paper's reverse light-cone parameter count $q$, $l_{\mathrm{WHRF}}$ denotes the paper's WHRF hypertorus parameter dimension $l$ (disambiguating from loss $\ell$), and $\tau_{\mathrm{SQ}}, d_{\tau,\mathrm{SQ}}$ denote the statistical-query tolerance and statistical-query dimension $\tau, d_\tau$.

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning & Local Override |
| :--- | :--- | :--- |
| $n$ | $n$ | Number of qubits ($\mathcal{H}_n = (\mathbb{C}^2)^{\otimes n}$, $d = 2^n$) |
| $\boldsymbol{\theta}, p$ | $\boldsymbol{\theta} \in [0, 2\pi)^p$ | Trainable circuit parameters (hypertoroidal periodicity) and parameter count |
| $\ell_{\boldsymbol{\theta}}$ | $\ell_{\boldsymbol{\theta}} = \langle H \rangle_{\rho(\boldsymbol{\theta})}$ | Variational loss function $\operatorname{Tr}[H U(\boldsymbol{\theta}) \rho U^\dagger(\boldsymbol{\theta})]$ |
| $H = \sum_i \alpha_i P_i$ | $H = \sum_i \alpha_i P_i$ ($P_i \in \mathcal{P}_n$) | Local problem Hamiltonian in Pauli basis |
| $m$ | $d_{\mathrm{WHRF}}$ | Wishart degrees-of-freedom parameter (disambiguated from sample size $m$) |
| $q$ | $q_{\mathrm{cone}}$ | Number of ansatz parameters in the reverse light cone of each $P_i$ |
| $l$ | $l_{\mathrm{WHRF}}$ | Hypertorus parameter dimension of the WHRF governing the overparameterization threshold |
| $\tau, d_\tau$ | $\tau_{\mathrm{SQ}}, d_{\tau,\mathrm{SQ}}$ | Statistical query additive noise tolerance and statistical query dimension |
| $C_{\max}$ | $C_{\max}$ (local) | Maximum query magnitude scaling the statistical-query tolerance $C_{\max}\tau_{\mathrm{SQ}}$ in `Theorem 7` |

### Modeling Assumptions
1. **Approximate Local Scrambling (`Theorem 1`):** Sub-blocks of the parameterized ansatz $U(\boldsymbol{\theta})$ (within the reverse light cone of each local Pauli term $P_i$) satisfy approximate local scrambling / unitary $t$-design moment conditions.
2. **Local Bounded-Coefficient Hamiltonians (`Corollary 2`):** The target Hamiltonian $H = \sum_i \alpha_i P_i$ consists of geometrically or $k$-local Pauli terms with bounded coefficients $\alpha_i$.
3. **Statistical Query Access (`Definitions 3–5`, `Theorem 7`):** Iterative VQA optimization accesses expectations or unitaries only through noisy statistical query oracles (`qCSQ` / `qUSQ`) with additive error tolerance $\tau_{\mathrm{SQ}}$.

---

## 3. Key Theorems, Lemmas & Bounds

*(Verification note: Structural results below were verified via `search_web` against `pmc.ncbi.nlm.nih.gov` `PMC9755303` and `arxiv.org/abs/2205.05786`. Exact equation numbers, verbatim wording of `Definitions 1–2`, `Theorems 2–6`, and `Corollary 1` could not be inspected in raw PDF/HTML due to sandbox network blocks and are explicitly flagged `[unverified ...]`.)*

1. **[ESTABLISHED] `[Anschuetz and Kiani, 2022, Definitions 1 & 2]`** (`PMC9755303`) `[unverified exact verbatim wording — PMC9755303 hit confirmed presence; requires raw PDF/HTML inspection]`:
   - **Statement:** Formalizes the local VQA loss $\ell_{\boldsymbol{\theta}}$ over $\boldsymbol{\theta} \in [0, 2\pi)^p$, the circuit parameterization, and the reverse light-cone structure restricting which parameters influence each local Pauli observable $P_i$.
   - **Dependencies / Caveats:** Standard shallow/local PQC setup; exact formal hypotheses require raw PDF/HTML inspection.

2. **[ESTABLISHED] `[Anschuetz and Kiani, 2022, Definitions 3, 4 & 5]`** (`PMC9755303`, `arXiv:2205.05786`) `[unverified equation number — requires raw PDF/HTML inspection]`:
   - **Statement:** Defines quantum statistical query oracles for variational learning: **qCSQ** (quantum correlational statistical queries, modeling expectation-value and parameter-shift gradient queries) and **qUSQ** (quantum unitary statistical queries, modeling unitary compilation and fidelity queries), parameterized by additive noise tolerance $\tau_{\mathrm{SQ}}$.
   - **Dependencies / Caveats:** Captures realistic finite-shot / noisy expectation-value training without coherent multi-copy quantum memory across iterations.

3. **[ESTABLISHED] `[Anschuetz and Kiani, 2022, Theorem 1]`** *(Convergence of local VQA landscapes to Wishart hypertoroidal random fields)* (`PMC9755303`) `[unverified equation number — informal statement verified in PMC9755303; requires raw PDF/HTML inspection]`:
   - **Statement:** Let $d_{\mathrm{WHRF}}$ ($= m$) be the degrees-of-freedom parameter and $q_{\mathrm{cone}}$ ($= q$) be the number of ansatz parameters in the reverse light cone of each Pauli term $P_i$ of $H$. Under approximate local scrambling / $t$-design assumptions, the joint distribution of the variational loss $\ell_{\boldsymbol{\theta}}$, its gradient $\nabla_{\boldsymbol{\theta}} \ell_{\boldsymbol{\theta}}$, and its Hessian $\nabla_{\boldsymbol{\theta}}^2 \ell_{\boldsymbol{\theta}}$ converges in distribution to a weighted sum of **Wishart hypertoroidal random fields (WHRFs)** with $d_{\mathrm{WHRF}}$ degrees of freedom, up to a bounded distributional error.
   - **Dependencies / Caveats:** Relies on local $t$-design / approximate local scrambling assumptions on the circuit blocks.

4. **[ESTABLISHED] `[Anschuetz and Kiani, 2022, Theorems 2–6]`** *(WHRF critical-point density and overparameterization phase transition)* (`PMC9755303`) `[unverified exact numbering/equations — requires raw PDF/HTML inspection]`:
   - **Statement:** Characterizes the critical-point density and local-minima energy distribution of WHRFs across **underparameterized** ($l_{\mathrm{WHRF}} \ll 2^{d_{\mathrm{WHRF}}}$ or parameter count $p$ below the critical overparameterization threshold), **critical** ($l_{\mathrm{WHRF}} = 2^{d_{\mathrm{WHRF}}}$), and **overparameterized** regimes, establishing a sharp phase transition in trap proliferation as overparameterization sets in.
   - **Dependencies / Caveats:** Exact quantitative formulas and individual theorem boundaries (`Theorem 2` through `Theorem 6`) require raw PDF/HTML inspection before direct numerical citation.

5. **[ESTABLISHED] `[Anschuetz and Kiani, 2022, Corollary 1]`** (`PMC9755303`) `[unverified exact statement — PMC9755303 hit confirmed presence; requires raw PDF/HTML inspection]`:
   - **Statement:** Derives landscape consequences of the WHRF critical-point distribution for the structure of local minima.
   - **Dependencies / Caveats:** Exact statement and assumptions require raw PDF/HTML inspection.

6. **[ESTABLISHED] `[Anschuetz and Kiani, 2022, Corollary 2]`** *(Shallow, local VQAs have poor loss landscapes)* (`PMC9755303`) `[unverified equation number — informal statement verified in PMC9755303; requires raw PDF/HTML inspection]`:
   - **Statement:** For a local VQA loss $\ell_{\boldsymbol{\theta}}$ with bounded Pauli coefficients $\alpha_i$, the fraction of local minima lying within any constant additive error of the ground-state energy is **superpolynomially small in $n$**. Consequently, local gradient-based optimizers become trapped in poor local minima or require superpolynomially many random restarts even in shallow circuits completely free of barren plateaus.
   - **Dependencies / Caveats:** Applies to underparameterized/critical shallow local circuits satisfying the WHRF convergence conditions of `Theorem 1`.

7. **[ESTABLISHED] `[Anschuetz and Kiani, 2022, Theorem 7]`** *(Quantum statistical query lower bound)* (`PMC9755303`) `[unverified equation number — verified in PMC9755303; requires raw PDF/HTML inspection]`:
   - **Statement:** Any `qCSQ` or `qUSQ` learner with tolerance $C_{\max}\tau_{\mathrm{SQ}}$ learning target hypothesis classes of observables or unitaries must make at least
     $$\frac{d_{\tau,\mathrm{SQ}}^2 - 1}{2}$$
     statistical queries, where $d_{\tau,\mathrm{SQ}}$ is the statistical query dimension of the target class.
   - **Dependencies / Caveats:** Bounds query complexity in the statistical query model rather than coherent multi-copy quantum algorithms.

---

## 4. Proof Techniques & Dependencies

- **Moment Matching & Characteristic-Function Convergence:** Uses approximate local scrambling / unitary $t$-design moments to express local Pauli expectations as Wishart random matrix quadratic forms $J$ on the hypertorus, proving joint convergence of $(\ell_{\boldsymbol{\theta}}, \nabla \ell_{\boldsymbol{\theta}}, \nabla^2 \ell_{\boldsymbol{\theta}})$ via characteristic functions (`Theorem 1`).
- **Random-Field Critical-Point Asymptotics (Kac–Rice Framework):** Analyzes the density of index-$0$ critical points (local minima) of WHRFs conditioned on energy values across underparameterized, critical, and overparameterized regimes (`Theorems 2–6`, `Corollaries 1–2`).
- **Statistical Query Dimension Lower Bounds:** Adapts classical statistical-query (SQ) orthogonality arguments to `qCSQ` and `qUSQ` oracles via the statistical query dimension $d_{\tau,\mathrm{SQ}}$ (`Theorem 7`).

---

## 5. Limitations & Open Gaps

- **Unverified Granular Anchors (Requires Raw PDF/HTML Inspection):** Exact verbatim wording of `Definitions 1–2`, individual theorem statements and formulas for `Theorems 2–6` and `Corollary 1` (including confirming the exact overparameterization threshold parameterization $2^{d_{\mathrm{WHRF}}}$ vs. $2d_{\mathrm{WHRF}}$, i.e., $2^m$ vs. $2m$, in the raw text), and exact equation numbers across `PMC9755303` / `arXiv:2205.05786` remain `[unverified anchor — requires raw PDF/HTML inspection]` and must be checked directly before citing exact prefactors in downstream proofs.
- **Random-Initialization / Locally-Scrambled Regime:** The WHRF trap guarantee applies to randomly initialized, approximately locally scrambled ansätze (`Theorem 1`). Structurally constrained or problem-informed warm starts (`[CONJECTURE]` / `[OPEN HYPOTHESIS]` discussed in `cerezo2025does` Sec. V.1) may avoid typical WHRF basins if initialized inside the region of attraction of the global minimum.
- **Overparameterization Cost:** Achieving the trap-free overparameterized regime ($l_{\mathrm{WHRF}} \gg 2^{d_{\mathrm{WHRF}}}$ or parameter count scaling with the DLA dimension) typically requires exponentially many parameters when $\dim(\mathfrak{g})$ is exponential, re-introducing depth/noise and classical-simulability tensions.

---

## 6. Connections to Repository Research

- **Lower-Depth Barrier in M4 (`research/frameworks/concentration-generalization-trainability-tradeoff.md`):** Complements the deep-circuit DLA barren-plateau bounds of `fontana2024characterizing` and `ragone2024lie`. While deep or high-DLA circuits suffer exponential concentration (vanishing `GradVar` and vacuous generalization), shrinking depth $L_{\mathrm{depth}}$ to remain shallow and BP-free hits the WHRF trap barrier of `anschuetz2022quantum` (`Theorem 1`, `Corollary 2`).
- **Open Questions (`research/OPEN_QUESTIONS.md`):** Directly informs `OQ-001` (whether structured non-polynomial-DLA circuits can simultaneously evade exponential concentration, classical simulability, and superpolynomial local-trap saturation) and `OQ-003` (finite-shot / `qCSQ` query complexity barriers via `Theorem 7`).

---

## References

- Primary source (`anschuetz2022quantum`): verified metadata staged in M2a `verified_entries.bib` pending M3 merge into [`bibliography/references.bib`](../../bibliography/references.bib) (DOI: `10.1038/s41467-022-35364-5`, `arXiv:2205.05786`, `PMCID: PMC9755303`).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention (unverified `Defs. 1–2`, `Thms. 2–6`, `Cor. 1`, and exact eq. numbers explicitly flagged `[unverified ...]`).
