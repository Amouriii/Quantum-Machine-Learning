---
citekey: larocca2025barren
title: "Barren plateaus in variational quantum computing"
authors: "Martín Larocca, Supanut Thanasilp, Samson Wang, Kunal Sharma, Jacob Biamonte, Patrick J. Coles, Lukasz Cincio, Jarrod R. McClean, Zoë Holmes, M. Cerezo"
year: 2025
venue: "Nature Reviews Physics 7(4), 174–189"
identifier: "DOI: 10.1038/s42254-025-00813-9 | arXiv:2405.00781"
focus_areas: [variational-models]
verified: true # Primary metadata verified via arxiv.org/abs/2405.00781, arxiv.org/html/2405.00781, and nature.com; BibTeX staged in M2a verified_entries.bib pending M3 consolidation into bibliography/references.bib
---

# Barren plateaus in variational quantum computing (`larocca2025barren`)

*(Title & metadata note: arXiv v1 used the title "A Review of Barren Plateaus in Variational Quantum Computing", whereas the current arXiv abstract and published Nature Reviews Physics review use "Barren plateaus in variational quantum computing". Note also that `Jacob Biamonte` and `M. Cerezo` are the canonical arXiv / Nature Reviews Physics author spellings rather than secondary variants `Jacob D. Biamonte` / `Marco Cerezo`.)*

## 1. Core Contribution & Relevance to QML/AI

`larocca2025barren` is the authoritative unified synthesis of the **barren plateau (BP)** phenomenon across variational quantum algorithms and quantum machine learning ([`AGENTS.md`](../../AGENTS.md) §1). Organized as a 24-page review spanning **Sections I–VI** and **Boxes 1–10** (note: no "Table 1" exists in the primary arXiv review text), it consolidates the disparate causes of exponential loss/gradient concentration—circuit expressibility and $2$-design convergence, observable globality, initial-state entanglement, and hardware noise—into a common Lie-algebraic and module-theoretic framework (`Boxes 4, 5, 6, 10`).

Crucially for QML, `larocca2025barren` explicitly bridges exponential variance concentration to **finite-shot estimation complexity** (`Box 3, Eq. (5)`), demonstrates why naive local-vs.-global or entanglement heuristics fail (`Box 7` single-qubit rotation counterexample; `Box 10` module-relative framework), and evaluates which BP mitigation strategies (layer-wise training, shallow local initialization, correlated parameters, symmetry-preserving ansätze, local costs, classical shadows) resolve concentration versus merely shifting models into classically simulable small subspaces (`Box 9`).

---

## 2. Formal Setup & Assumptions

Following [`NOTATION.md`](../../NOTATION.md), consider an $n$-qubit Hilbert space $\mathcal{H}_n = (\mathbb{C}^2)^{\otimes n}$ ($d = 2^n$), a parameterized quantum circuit $U(\boldsymbol{\theta})$, an initial state $\rho \in \mathcal{D}(\mathcal{H}_n)$, and a Hermitian measurement observable $O$.

**Explicit Local Overrides (`NOTATION.md` §5.4):**
- In `larocca2025barren` `Eq. (5)`, $N$ denotes the number of measurement shots per expectation-value estimate; to avoid colliding with training sample size $m$ (or Hilbert-space dimension), we map $N \mapsto M_{\mathrm{shots}}$ per standard repository disambiguation.
- The paper writes $L$ for circuit layers/depth and $\overline{\ell}_{\boldsymbol{\theta}}(\rho, O)$ for the empirical shot estimator; per [`NOTATION.md`](../../NOTATION.md) §5.2, we write $L_{\mathrm{depth}}$ for circuit depth and $\hat{\ell}_{\boldsymbol{\theta}}(\rho, O)$ for the empirical estimator.
- The paper's $\mathfrak{g}_j$-purity symbol $P_{\mathfrak{g}_j}(A)$ is mapped to $\mathcal{P}_{\mathfrak{g}_j}(A)$ (strictly distinct from the Pauli group $\mathcal{P}_n$).

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning & Local Override |
| :--- | :--- | :--- |
| $n$ | $n$ | Number of qubits ($\mathcal{H}_n = (\mathbb{C}^2)^{\otimes n}$, $d = 2^n$) |
| $N$ (in `Eq. (5)`) | $M_{\mathrm{shots}}$ | Number of measurement shots per expectation-value estimate (distinct from sample size $m$) |
| $\ell_{\boldsymbol{\theta}}(\rho, O)$ | $\ell_{\boldsymbol{\theta}}(\rho, O)$ | Loss function $\operatorname{Tr}[O U(\boldsymbol{\theta}) \rho U^\dagger(\boldsymbol{\theta})]$ |
| $\overline{\ell}_{\boldsymbol{\theta}}(\rho, O)$ | $\hat{\ell}_{\boldsymbol{\theta}}(\rho, O)$ | Empirical $M_{\mathrm{shots}}$-shot estimator of $\ell_{\boldsymbol{\theta}}(\rho, O)$ |
| $U(\boldsymbol{\theta})$ | $U(\boldsymbol{\theta})$ | Parameterized quantum circuit unitary |
| $\mathfrak{g}, \mathfrak{g}_j$ | $\mathfrak{g}, \mathfrak{g}_j$ (local) | Dynamical Lie algebra (DLA) and its simple ideals |
| $P_{\mathfrak{g}_j}(A)$ | $\mathcal{P}_{\mathfrak{g}_j}(A)$ (local; distinct from $\mathcal{P}_n$) | $\mathfrak{g}_j$-purity of operator $A$ |
| $L$ (circuit layers) | $L_{\mathrm{depth}}$ | Number of layers / circuit depth (`NOTATION.md` §5.2) |

### Modeling Assumptions
1. **Parameterized Expectation Loss (`Sec. II`):** Training optimizes $\ell_{\boldsymbol{\theta}}(\rho, O) = \operatorname{Tr}[O U(\boldsymbol{\theta})\rho U^\dagger(\boldsymbol{\theta})]$ using finite-shot estimates $\hat{\ell}_{\boldsymbol{\theta}}(\rho, O)$ (`Box 3`) and parameter-shift or finite-difference gradients.
2. **Probabilistic Concentration (`Sec. II`):** Barren plateaus are defined with respect to a parameter distribution (typically uniform or $2$-design over $\boldsymbol{\theta}$) via exponential variance decay $\operatorname{Var}_{\boldsymbol{\theta}}[\partial_k \ell_{\boldsymbol{\theta}}] \in \mathcal{O}(b^{-n})$ ($b > 1$).
3. **Review Synthesis Scope (`Secs. I–VI`, `Boxes 1–10`):** Synthesizes primary theorems from underlying papers (e.g., `ragone2024lie`, `fontana2024characterizing`, `anschuetz2022quantum`) into unified operational criteria.

---

## 3. Key Theorems, Lemmas & Bounds

*(Verification note: `Sections I–VI`, exact titles of `Boxes 1–10`, and `Eq. (5)` were verified directly via `search_web` against `arxiv.org/html/2405.00781`. Sequential equations `Eqs. (1)–(4)` in `Sec. II` and the DLA variance equation number in `Sec. III` / `Boxes 4, 6, 10` could not be extracted verbatim and are flagged `[unverified eq. number ...]`.)*

1. **[ESTABLISHED] `[Larocca et al., 2025, Sec. II]`** *(PQC loss, parameter-shift gradient, and barren-plateau definition)* `[unverified eq. number (1)–(4) — Sec. II anchor verified]`:
   - **Statement:** Defines the variational loss $\ell_{\boldsymbol{\theta}}(\rho, O) = \operatorname{Tr}[O U(\boldsymbol{\theta})\rho U^\dagger(\boldsymbol{\theta})]$, parameter-shift derivative $\partial_{\theta_v} \ell_{\boldsymbol{\theta}} = (\ell_{\boldsymbol{\theta}}|_{\theta_v+\pi/2} - \ell_{\boldsymbol{\theta}}|_{\theta_v-\pi/2})/2$, and the barren plateau condition as exponential variance suppression $\operatorname{Var}_{\boldsymbol{\theta}}[\partial_k \ell_{\boldsymbol{\theta}}] \in \mathcal{O}(b^{-n})$ (or $\operatorname{Var}_{\boldsymbol{\theta}}[\ell_{\boldsymbol{\theta}}] \in \mathcal{O}(c^{-n})$) with $b, c > 1$.
   - **Dependencies / Caveats:** Exact equation numbers `(1)`–`(4)` require raw HTML/PDF inspection.

2. **[ESTABLISHED] `[Larocca et al., 2025, Box 3, Eq. (5)]`** *(Finite-shot sample variance and Chebyshev shot barrier)* (`arxiv.org/html/2405.00781`, verified verbatim):
   - **Statement:** Estimating $\ell_{\boldsymbol{\theta}}(\rho, O)$ from $M_{\mathrm{shots}}$ ($= N$) independent circuit shots yields an unbiased empirical estimator $\hat{\ell}_{\boldsymbol{\theta}}(\rho, O)$ with finite-shot sampling variance
     $$\operatorname{Var}_s\!\left[\hat{\ell}_{\boldsymbol{\theta}}(\rho, O)\right] = \frac{\operatorname{Var}_{\rho(\boldsymbol{\theta})}[O]}{M_{\mathrm{shots}}} = \frac{\mathbb{E}_{\rho(\boldsymbol{\theta})}[O^2] - \mathbb{E}_{\rho(\boldsymbol{\theta})}[O]^2}{M_{\mathrm{shots}}}\,.$$
     By Chebyshev's inequality, resolving exponentially small landscape/gradient variations $\mathcal{O}(b^{-n})$ requires exponentially many measurement shots $M_{\mathrm{shots}} = \Omega(b^n)$ per evaluation step.
   - **Dependencies / Caveats:** Assumes standard projective measurement sampling without coherent multi-copy amplification.

3. **[ESTABLISHED] `[Larocca et al., 2025, Sec. III & Boxes 4, 5, 6, 9, 10]`** *(DLA and module-theoretic variance framework)* `[unverified eq. number — Boxes 4, 6, 10 anchor verified]`:
   - **Statement:** Formalizes circuit Lie closure $\mathfrak{g} = \langle\{i H_k\}\rangle_{\mathrm{Lie}} = \bigoplus_j \mathfrak{g}_j$ (`Boxes 4, 6`), Haar averaging and Weingarten calculus (`Box 5`), and deep-circuit variance scaling $\operatorname{Var}_{\boldsymbol{\theta}}[\ell_{\boldsymbol{\theta}}] \propto \sum_j \mathcal{P}_{\mathfrak{g}_j}(\rho)\mathcal{P}_{\mathfrak{g}_j}(O)/\dim(\mathfrak{g}_j)$ (synthesizing `ragone2024lie` Theorem 1). `Box 9` ("Avoiding BPs by working in small spaces") and `Box 10` ("It's all relative (to the modules)") show that BP avoidance depends on restricting $\rho$ and $O$ to polynomially sized invariant modules under the circuit's adjoint action, rather than naive "local vs. global" heuristics alone.
   - **Dependencies / Caveats:** Exact equation tag for the synthesized DLA variance formula requires raw HTML/PDF inspection.

4. **[ESTABLISHED] `[Larocca et al., 2025, Box 7]`** *(Single-qubit rotation counterexample)* (`arxiv.org/html/2405.00781`):
   - **Statement:** A product of single-qubit rotations $U(\boldsymbol{\theta}) = \prod_{j=1}^n U_j(\theta_j)$ has linear DLA dimension $\dim(\mathfrak{g}) \in \mathcal{O}(n)$ and generates zero entanglement, yet optimizing the global observable $O = Z^{\otimes n}$ still suffers an exponential barren plateau because $O$ lies inside an exponentially large invariant module.
   - **Dependencies / Caveats:** Demonstrates that neither small $\dim(\mathfrak{g})$ alone nor absence of entanglement suffices without module-compatible observables (`Box 10`).

5. **[ESTABLISHED] `[Larocca et al., 2025, Box 8]`** *(Noise-induced barren plateaus)* (`arxiv.org/html/2405.00781`):
   - **Statement:** Interleaved hardware noise (e.g., local or global depolarizing channels) drives cost differences and gradients to zero exponentially in circuit depth $L_{\mathrm{depth}}$, independently of ansatz expressivity or symmetry preservation.
   - **Dependencies / Caveats:** Holds for unital/depolarizing noise models; non-unital channels (e.g., amplitude damping / reset) can exhibit distinct fixed-point behavior (`cerezo2025does` Appendix A.7).

6. **[ESTABLISHED] `[Larocca et al., 2025, Secs. I, IV, V & Boxes 1–2]`** *(Data encoding, inductive biases, and mitigation taxonomy)* (`arxiv.org/html/2405.00781`):
   - **Statement:** Reviews quantum vs. classical data settings (`Box 1`), inductive biases (`Box 2`), initial-state and measurement effects (`Sec. IV`), and systematically evaluates mitigation strategies (`Sec. V`: layer-wise training, shallow local initialization, correlated parameters, symmetry-preserving ansätze, local cost functions, and classical shadows), highlighting that most provable fixes either restrict to polynomial spaces (`Box 9`) or depend on local-init heuristics without global convergence guarantees.
   - **Dependencies / Caveats:** Review synthesis referencing primary works (`ragone2024lie`, `fontana2024characterizing`, `anschuetz2022quantum`, `cerezo2025does`).

---

## 4. Proof Techniques & Dependencies

- **Chebyshev Concentration & Finite-Shot Variance (`Box 3, Eq. (5)`):** Links parameter-space variance $\operatorname{Var}_{\boldsymbol{\theta}}[\ell_{\boldsymbol{\theta}}]$ to measurement shot complexity $M_{\mathrm{shots}}$ via $\operatorname{Var}_s[\hat{\ell}_{\boldsymbol{\theta}}] = \operatorname{Var}_{\rho(\boldsymbol{\theta})}[O]/M_{\mathrm{shots}}$.
- **Haar Integration & Weingarten Calculus (`Box 5`):** Evaluates $2$-nd moments over $\mathcal{U}(d)$ and Lie subgroups via permutation / commutant projectors.
- **Module Representation Theory (`Boxes 4, 6, 10`):** Decomposes operator space $\mathfrak{gl}(2^n)$ into irreducible $\mathfrak{g}$-modules, unifying expressivity, entanglement, and observable-locality mechanisms.

---

## 5. Limitations & Open Gaps

- **Unverified Equation Numbers:** Exact numbering of `Eqs. (1)–(4)` in `Sec. II` and the DLA variance equation number in `Sec. III` / `Boxes 4, 6, 10` remain `[unverified eq. number — section/box anchor verified]` pending raw HTML/PDF inspection of `arXiv:2405.00781`.
- **Review-Level Synthesis:** As a review article, `larocca2025barren` summarizes rather than re-proves all underlying theorems; downstream formal proofs should cite primary theorems (`ragone2024lie`, `fontana2024characterizing`, `anschuetz2022quantum`) alongside `larocca2025barren` (`Box 3, Eq. (5)` is primary-verified here).
- **Heuristic Mitigations vs. Provable Guarantees (`Secs. V–VI`):** Many heuristic initializations (e.g., small-angle or warm-start regimes) lack rigorous global trainability guarantees (`[OPEN HYPOTHESIS]`), motivating the simulability critique of `cerezo2025does`.

---

## 6. Connections to Repository Research

- **M4 Shot-Complexity Link (`research/frameworks/concentration-generalization-trainability-tradeoff.md`):** `larocca2025barren` `Box 3, Eq. (5)` provides the exact finite-shot sampling variance formula $\operatorname{Var}_s[\hat{\ell}_{\boldsymbol{\theta}}] = \operatorname{Var}_{\rho(\boldsymbol{\theta})}[O]/M_{\mathrm{shots}}$ needed to convert exponential concentration (`ragone2024lie`, `fontana2024characterizing`) into explicit $M_{\mathrm{shots}} = \Omega(b^n)$ lower bounds, complementing Fisher-information sample complexity (`kwon2026universal`).
- **Module Nuance (`Boxes 7, 9, 10`) & Open Questions (`research/OPEN_QUESTIONS.md`):** Informs `OQ-001` (distinguishing polynomial-DLA circuits from module-aligned non-DLA circuits) and `OQ-003` (finite-shot collapse vs. vacuous generalization).

---

## References

- Primary source (`larocca2025barren`): verified metadata staged in M2a `verified_entries.bib` pending M3 merge into [`bibliography/references.bib`](../../bibliography/references.bib) (DOI: `10.1038/s42254-025-00813-9`, `arXiv:2405.00781`).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention (unverified `Eqs. (1)–(4)` and DLA eq. numbers explicitly flagged `[unverified ...]`; confirmed zero "Table 1" in primary review text).
