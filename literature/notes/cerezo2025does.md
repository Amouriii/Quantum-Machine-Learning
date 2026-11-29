---
citekey: cerezo2025does
title: "Does provable absence of barren plateaus imply classical simulability?"
authors: "M. Cerezo, Martín Larocca, Diego García-Martín, N. L. Diaz, Paolo Braccia, Enrico Fontana, Manuel S. Rudolph, Pablo Bermejo, Aroosa Ijaz, Supanut Thanasilp, Eric R. Anschuetz, Zoë Holmes"
year: 2025
venue: "Nature Communications 16, 7907"
identifier: "DOI: 10.1038/s41467-025-63099-6 | arXiv:2312.09121"
focus_areas: [variational-models]
verified: true # Primary metadata (12 authors) verified via arxiv.org/abs/2312.09121, arxiv.org/html/2312.09121, semanticscholar.org, and nature.com; BibTeX staged in M2a verified_entries.bib pending M3 consolidation into bibliography/references.bib
---

# Does provable absence of barren plateaus imply classical simulability? (`cerezo2025does`)

*(Title & bibliographic note: The arXiv preprint `arXiv:2312.09121` carries the subtitle "Or, why we need to rethink variational quantum computing". Primary `arxiv.org/abs/2312.09121` and `semanticscholar.org` confirm **12 authors**—an erroneous 13-author `lanl.gov` snippet included Hsin-Yuan Huang, who is thanked in the Acknowledgments rather than listed as a coauthor.)*

## 1. Core Contribution & Relevance to QML/AI

`cerezo2025does` articulates the central structural bottleneck of modern variational quantum machine learning ([`AGENTS.md`](../../AGENTS.md) §1): across virtually every widely studied mechanism that provably avoids barren plateaus ($\overline{\mathrm{BP}}$), the very mathematical structure preventing exponential concentration—confinement of circuit or observable dynamics to a **polynomially sized effective subspace** $\lambda$—renders the variational loss function classically simulable in polynomial time once an initial quantum data-acquisition phase is performed ($\mathsf{QESIM}$ or $\mathsf{CSIM}$, `Secs. II–IV`, `Appendix A.1–A.8`, `Appendix C`).

At the same time, the paper maintains strict theoretical precision: it formalizes the simulation complexity hierarchy $\mathsf{CSIM} \subseteq \mathsf{QESIM} \subseteq \mathsf{QSIM}$ (`Sec. II`) and constructs an explicit counterexample in `Appendix B` demonstrating that $\overline{\mathrm{BP}} \neq \mathsf{QESIM}$ ($\mathrm{CSIM}_{\mathrm{QE}}$) in full generality. Thus, absence of barren plateaus does not *unconditionally* imply classical simulability as a worst-case complexity theorem, yet it forces a **rethinking of variational QML** around quantum data acquisition plus classical surrogate optimization (`Sec. V.2`). This makes `cerezo2025does` an M4-critical anchor for the Concentration–Generalization–Trainability Trade-off.

---

## 2. Formal Setup & Assumptions

Following [`NOTATION.md`](../../NOTATION.md), consider an $n$-qubit Hilbert space $\mathcal{H}_n = (\mathbb{C}^2)^{\otimes n}$ ($d = 2^n$), initial state $\rho \in \mathcal{D}(\mathcal{H}_n)$, parameterized circuit $U(\boldsymbol{\theta})$ with parameters $\boldsymbol{\theta}$ drawn from initialization distribution $\mu_{\boldsymbol{\theta}}$ (paper's $\mathcal{P}$), and Hermitian observable $O$ (paper also writes $Z_\mu$ for subspace-restricted observables).

**Explicit Local Overrides (`NOTATION.md` §5.4):**
- In `cerezo2025does`, $\mathcal{P}$ denotes the parameter initialization distribution; to avoid colliding with the $n$-qubit Pauli group $\mathcal{P}_n$ (`NOTATION.md` §2), we map $\mathcal{P} \mapsto \mu_{\boldsymbol{\theta}}$ (noting $\mathcal{P}$ in the table).
- Following [`NOTATION.md`](../../NOTATION.md) §4 & §5.1, we typeset simulation classes in sans-serif ($\mathsf{CSIM}, \mathsf{QESIM}, \mathsf{QSIM}$; noting that `Appendix B` uses the variant $\mathrm{CSIM}_{\mathrm{QE}}$ for $\mathsf{QESIM}$).
- The model classes $\mathrm{BP}, \overline{\mathrm{BP}}$, effective subspace projections $\rho_\lambda, U_\lambda(\boldsymbol{\theta}), O_\lambda$ (paper's $Z_\mu$), DLA $\mathfrak{g}$, and two-qubit gate connectivity graph $\mathcal{A}$ are declared locally.

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning & Local Override |
| :--- | :--- | :--- |
| $\ell_{\boldsymbol{\theta}}(\rho, O)$ | $\ell_{\boldsymbol{\theta}}(\rho, O)$ | Variational loss $\operatorname{Tr}[O U(\boldsymbol{\theta})\rho U^\dagger(\boldsymbol{\theta})]$ |
| $\mathcal{P}$ | $\mu_{\boldsymbol{\theta}}$ | Parameter initialization distribution ($\boldsymbol{\theta} \sim \mu_{\boldsymbol{\theta}}$; distinct from $\mathcal{P}_n$) |
| $\mathrm{BP}, \overline{\mathrm{BP}}$ | $\mathrm{BP}, \overline{\mathrm{BP}}$ (local) | Model classes with / provably without barren plateaus |
| $\mathrm{CSIM}, \mathrm{QESIM}$ ($\mathrm{CSIM}_{\mathrm{QE}}$), $\mathrm{QSIM}$ | $\mathsf{CSIM}, \mathsf{QESIM}, \mathsf{QSIM}$ | Classical, Quantum-Enhanced Classical, and Quantum simulation classes |
| $\rho_\lambda, U_\lambda(\boldsymbol{\theta}), Z_\mu$ | $\rho_\lambda, U_\lambda(\boldsymbol{\theta}), O_\lambda$ (local) | Effective subspace-projected state, unitary, and observable |
| $\mathfrak{g}$ | $\mathfrak{g}$ (local) | Dynamical Lie algebra (DLA) |
| $\mathcal{A} = \{(i_k, j_k)\}_{k=1}^K$ | $\mathcal{A}$ (local) | Arbitrary two-qubit gate connectivity topology (`Appendix C`) |

### Modeling Assumptions
1. **Average-Case / Distribution-Dependent BP Absence (`Sec. II`):** A model lies in $\overline{\mathrm{BP}}$ if $\operatorname{Var}_{\boldsymbol{\theta} \sim \mu_{\boldsymbol{\theta}}}[\ell_{\boldsymbol{\theta}}(\rho, O)] \in \Omega(1/\operatorname{poly}(n))$ over the initialization distribution $\mu_{\boldsymbol{\theta}}$.
2. **Iterative vs. One-Shot Quantum Access (`Sec. II`):** $\mathsf{CSIM}$ uses zero quantum hardware; $\mathsf{QESIM}$ permits a polynomial-time **initial quantum data-acquisition phase** (e.g., classical shadows or tomography of $\rho_\lambda$) followed by purely classical simulation of $\boldsymbol{\theta}$-iterations; $\mathsf{QSIM}$ permits on-demand quantum circuit evaluations at every optimization step.
3. **Organizational Structure Note:** `cerezo2025does` uses thematic narrative definitions in `Sec. II` (not numbered `"Definition 1"` / `"Theorem 1"` blocks in the main text—an OpenReview snippet suggesting numbered `"Definition 1–4"` was disproven by direct inspection of `arxiv.org/html/2312.09121`) together with detailed technical `Appendices A, B, and C`.

---

## 3. Key Theorems, Lemmas & Bounds

*(Verification note: All section headings, simulation class definitions, subspace factorization formula, Appendix A.1–A.8 taxonomy, Appendix B unitary form, and Appendix C statement were verified via `search_web` against `arxiv.org/html/2312.09121`. Sequential equation numbers and the exact choice of $U_n$/observable in `Appendix B` could not be extracted verbatim and are flagged `[unverified ...]`.)*

1. **[ESTABLISHED] `[Cerezo et al., 2025, Sec. II]`** *(Absence of barren plateaus and simulation complexity hierarchy)* (`arxiv.org/html/2312.09121`) `[unverified eq. number — section anchor verified]`:
   - **Statement:** Defines $\overline{\mathrm{BP}}$ via $\operatorname{Var}_{\boldsymbol{\theta} \sim \mu_{\boldsymbol{\theta}}}[\ell_{\boldsymbol{\theta}}(\rho, O)] \in \Omega(1/\operatorname{poly}(n))$ (contrasted with $\mathrm{BP}$ where variance decays exponentially as $\mathcal{O}(b^{-n})$, $b > 1$), and formalizes the inclusion hierarchy
     $$\mathsf{CSIM} \subseteq \mathsf{QESIM} \subseteq \mathsf{QSIM}\,,$$
     where:
     - $\mathsf{CSIM}$: polynomial-time classical algorithm estimates every instance with zero quantum hardware access;
     - $\mathsf{QESIM}$: polynomial-time classical algorithm estimates the loss after a polynomial-time **initial quantum data-acquisition phase** (no quantum circuit evaluations during iterative optimization);
     - $\mathsf{QSIM}$: polynomial-time quantum algorithm permitting on-demand / iterative quantum hardware evaluations.
   - **Dependencies / Caveats:** Sequential equation numbers carry `[unverified eq. number — section anchor verified]`.

2. **[ESTABLISHED] `[Cerezo et al., 2025, Sec. III & Sec. IV]`** *(Subspace confinement and classical/quantum-enhanced simulation)* (`arxiv.org/html/2312.09121`) `[unverified eq. number — section anchor verified]`:
   - **Statement:** Identifies the curse of dimensionality as the unifying source of BPs (`Sec. III`), showing that standard BP-free mechanisms confine dynamics or observables (either deterministically $\forall \boldsymbol{\theta}$ or with high probability over $\boldsymbol{\theta} \sim \mu_{\boldsymbol{\theta}}$) to a **polynomially small effective subspace** $\lambda$. Whenever this subspace is identifiable, the loss factorizes as (`Sec. IV`):
     $$\ell_{\boldsymbol{\theta}}(\rho, O_\lambda) = \langle \rho_\lambda, U_\lambda^\dagger(\boldsymbol{\theta}) O_\lambda U_\lambda(\boldsymbol{\theta}) \rangle$$
     (written $\langle \rho_\lambda, U_\lambda^\dagger(\boldsymbol{\theta}) Z_\mu U_\lambda(\boldsymbol{\theta}) \rangle$ in `Sec. IV`), enabling polynomial-time classical simulation ($\in \mathsf{CSIM}$ if $\rho_\lambda$ is classically computable, or $\in \mathsf{QESIM}$ if $\rho_\lambda$ is acquired via an initial quantum measurement phase).
   - **Dependencies / Caveats:** Requires identifiability and polynomial dimension of the effective subspace $\lambda$ over the explored parameter region.

3. **[ESTABLISHED] `[Cerezo et al., 2025, Appendix A.1–A.8]`** *(Taxonomy of barren-plateau-free models and their polynomial subspaces)* (`arxiv.org/html/2312.09121`):
   - **Statement:** Demonstrates case-by-case that eight prominent BP-free variational architectures map to polynomially sized subspaces admitting $\mathsf{CSIM}$ or $\mathsf{QESIM}$ simulation:
     - `A.1` Small dynamical Lie algebras (`A.1.1` $U(1)$-equivariant circuits; `A.1.2` $S_n$-equivariant circuits), classically simulated via $\mathfrak{g}$-sim (`goh2025lie`) in $\mathcal{O}(\operatorname{poly}(\dim \mathfrak{g}))$;
     - `A.2` Matchgate circuits and small modules, mapping to polynomial Majorana / free-fermion modules ($\in \mathsf{QESIM}$);
     - `A.3` Shallow hardware-efficient ansätze (`A.3.1` quantum generative modeling), where causal light cones restrict operator support to polynomial subspaces;
     - `A.4` Generic shallow local circuits (`"Generic shallow locally circuits"` in arXiv HTML) with light-cone bounds and area-law initial states;
     - `A.5` Small-angle initialization (`A.5.1` Hamiltonian variational ansatz; `A.5.2` Gaussian initialization in deep variational quantum circuits);
     - `A.6` Quantum convolutional neural networks (`A.6.1` tracing-out pooling layers; `A.6.2` post-selected pooling layers);
     - `A.7` Non-unital noisy circuits;
     - `A.8` Parameterized dynamic circuits.
   - **Dependencies / Caveats:** Each subcase holds under the specific structural/initialization hypotheses detailed in `Appendix A.1–A.8`.

4. **[ESTABLISHED] `[Cerezo et al., 2025, Appendix B]`** *(Non-equivalence counterexample: $\overline{\mathrm{BP}} \neq \mathsf{QESIM}$)* (`arxiv.org/html/2312.09121`) `[unverified detail — Appendix B structure & unitary ansatz verified; exact choice of U_n and observable not extracted verbatim]`:
   - **Statement:** Proves $\overline{\mathrm{BP}} \neq \mathsf{CSIM}_{\mathrm{QE}}$ ($= \mathsf{QESIM}$) by constructing a tailored circuit family of the form
     $$U(\boldsymbol{\theta}) = U_n \prod_{i=1}^n e^{-i \theta_i X_i}$$
     with a specifically chosen fixed unitary $U_n$ and measurement observable such that the loss variance remains $\Omega(1/\operatorname{poly}(n))$ (no barren plateau) yet the loss cannot be efficiently simulated via polynomial-subspace classical surrogates.
   - **Dependencies / Caveats:** The exact specification of $U_n$ and the observable in `Appendix B` requires raw HTML/PDF inspection before being reproduced in downstream proofs.

5. **[ESTABLISHED] `[Cerezo et al., 2025, Appendix C]`** *(BP absence in shallow local circuits with arbitrary topology)* (`arxiv.org/html/2312.09121`) `[unverified eq. number — section anchor verified]`:
   - **Statement:** Proves that shallow circuits built from independent $\mathcal{SU}(4)$ $2$-design two-qubit gates on an arbitrary interaction graph $\mathcal{A} = \{(i_k, j_k)\}_{k=1}^K$ with a local observable $O$ and an area-law pure initial state avoid barren plateaus ($\in \overline{\mathrm{BP}}$).
   - **Dependencies / Caveats:** Requires shallow depth, local observables, and area-law initial states.

6. **[ESTABLISHED] `[Cerezo et al., 2025, Sec. V.1 & Sec. V.2]`** *(Caveats and quantum-enhanced surrogate paradigm)* (`arxiv.org/html/2312.09121`):
   - **Statement:** `Sec. V.1` catalogs explicit exceptions and subtleties—including average-case vs. worst-case considerations, warm-start / smart initializations that must already begin inside the region of attraction as $n$ scales, models outside the polynomial-subspace framework (`Appendix B`), and potential superpolynomial quantum advantages. `Sec. V.2` highlights hybrid workflows combining quantum data acquisition ($\mathsf{QESIM}$) with classical surrogate optimization.
   - **Dependencies / Caveats:** Conceptual/programmatic synthesis separating provable barriers from open directions.

---

## 4. Proof Techniques & Dependencies

- **Effective Subspace Projection (`Sec. IV`):** Expresses expectation values as inner products $\langle \rho_\lambda, U_\lambda^\dagger(\boldsymbol{\theta}) O_\lambda U_\lambda(\boldsymbol{\theta}) \rangle$ on polynomial-dimensional invariant/truncated operator subspaces $\lambda$, combining $\mathfrak{g}$-sim (`goh2025lie`), Majorana fermion reductions, causal light cones, and low-weight Pauli truncation.
- **2-Design / Light-Cone Variance Bounds (`Appendix C`):** Uses local $\mathcal{SU}(4)$ $2$-design gate averaging and area-law entanglement bounds across arbitrary interaction graphs $\mathcal{A}$ to prove $\Omega(1/\operatorname{poly}(n))$ variance.
- **Complexity-Theoretic Separation Construction (`Appendix B`):** Embeds a classically hard unitary $U_n$ behind non-concentrating single-qubit rotations $\prod_i e^{-i\theta_i X_i}$ to separate $\overline{\mathrm{BP}}$ from $\mathsf{QESIM}$.

---

## 5. Limitations & Open Gaps

- **Unverified Granular Anchors (Requires Raw PDF/HTML Inspection):** Sequential equation numbers across `Secs. II–IV` and `Appendices A–C`, as well as the exact fixed unitary $U_n$ and observable construction in `Appendix B`, remain `[unverified ...]` and must be inspected directly in `arXiv:2312.09121` HTML/PDF before being cited in formal proofs.
- **Warm-Start / Local-Region Caveat (`Sec. V.1`) `[OPEN HYPOTHESIS]`:** Whether problem-specific warm starts can remain both non-concentrating ($\Omega(1/\operatorname{poly}(n))$ local signal) and classically non-simulable without prior knowledge of the solution neighborhood remains open.
- **QML Data-Acquisition Advantage (`Sec. V.2`) `[CONJECTURE]`:** Even when circuit dynamics lie in $\mathsf{QESIM}$, obtaining $\rho_\lambda$ from quantum data states $\rho(\mathbf{x})$ can still yield sample/query advantages over purely classical learners ($\mathsf{CSIM}$), shifting the advantage locus from variational circuit evaluation to quantum data processing.

---

## 6. Connections to Repository Research

- **M4-Critical Boundary (`research/frameworks/concentration-generalization-trainability-tradeoff.md`):** `cerezo2025does` `Sec. II` ($\mathsf{CSIM} \subseteq \mathsf{QESIM} \subseteq \mathsf{QSIM}$), `Sec. IV` (subspace projection), and `Sec. V.1 / Appendix B` ($\overline{\mathrm{BP}} \neq \mathsf{QESIM}$) define the exact conceptual boundary of our M4 trade-off theorem:
  - In the **concentrating regime** ($\mathrm{BP}$), `ragone2024lie` / `fontana2024characterizing` give exponentially decaying variance $\to$ vacuous generalization (`banchi2021generalization`) and exponential shot complexity (`larocca2025barren` Eq. (5), `kwon2026universal`).
  - In the **standard BP-free regime** ($\overline{\mathrm{BP}}$ via polynomial subspaces, `Appendix A`), trainability is rescued at the direct cost of collapsing circuit dynamics into $\mathsf{QESIM}$ / $\mathsf{CSIM}$ (`goh2025lie`, `bermejo2026quantum`).
  - `Appendix B` proves this trade-off does **not** foreclose specialized $\overline{\mathrm{BP}} \setminus \mathsf{QESIM}$ constructions, framing `OQ-001` cleanly.
- **Open Questions (`research/OPEN_QUESTIONS.md`):** Central anchor for `OQ-001` (classically intractable $\overline{\mathrm{BP}}$ manifolds) and `OQ-003` (concentration–generalization–trainability trilemma).

---

## References

- Primary source (`cerezo2025does`): verified metadata (12 authors) staged in M2a `verified_entries.bib` pending M3 merge into [`bibliography/references.bib`](../../bibliography/references.bib) (DOI: `10.1038/s41467-025-63099-6`, `arXiv:2312.09121`).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention (sequential eq. numbers and exact `Appendix B` $U_n$/observable details explicitly flagged `[unverified ...]`; 12-author verification vs. erroneous 13-author snippet documented).
