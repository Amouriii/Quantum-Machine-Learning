---
citekey: angrisani2026simulating
title: "Simulating Quantum Circuits with Arbitrary Local Noise Using Pauli Propagation"
authors: "Armando Angrisani, Antonio A. Mele, Manuel S. Rudolph, M. Cerezo, Zoë Holmes"
year: 2026
venue: "PRX Quantum 7, 020313"
identifier: "DOI: 10.1103/fb28-wlv2 | arXiv:2501.13101"
focus_areas: [learning-primitives, frameworks]
verified: true
---

# Simulating Quantum Circuits with Arbitrary Local Noise Using Pauli Propagation (`angrisani2026simulating`)

## 1. Core Contribution & Relevance to QML/AI

This paper proves that expectation values of observables on **average-case quantum circuits subject to arbitrary local incoherent noise** — including **non-unital noise** such as amplitude damping as well as unital dephasing noise — can be classically estimated in polynomial time using **Pauli propagation** ([`AGENTS.md`](../../AGENTS.md) §1). Earlier complexity separations showed that carefully engineered circuits with non-unital noise can resist naive noise-induced barren plateaus and remain hard to simulate in the worst case; `angrisani2026simulating` resolves the typical-case picture by proving that under single-qubit unitary $1$-design (or approximate-scrambler) invariance of circuit layers, arbitrary constant-rate local noise collapses the effective Heisenberg-picture circuit depth to $\mathcal{O}(\log n)$ (`Theorem 3`) and yields $\operatorname{poly}(n)$ classical estimation (`Theorems 1–2`).

For QML and AI theory, this result closes a major loophole in noise-assisted quantum advantage claims: even under non-unital noise where naive zero-mean concentration can fail (avoiding noise-induced barren plateaus in worst-case constructions such as Mele et al. `arXiv:2403.13927`, Ref. [37] of `arXiv:2501.13101v2`), typical locally random noisy circuits remain classically simulable in polynomial time via truncated Pauli propagation (`Theorem 1`, `Theorem 3`, `Theorem 7`). *(Primary-source correction: `arXiv:2501.13101v2` contains no `Proposition 1` and no $t_\infty^2 / [p_{\mathrm{dep}}(2 - p_{\mathrm{dep}})]$ formula; earlier attribution of that bound to `angrisani2026simulating` has been removed.)*

---

## 2. Formal Setup & Assumptions

All symbols below are aligned with [`NOTATION.md`](../../NOTATION.md). **Explicit Local Overrides:** The paper uses $L$ for circuit depth, $p$ for the effective depolarizing rate, $\mathcal{C}$ for the noisy circuit superoperator, $\mathcal{D}_{\mathrm{circ}}, \mathcal{D}_{\mathrm{single}}$ for gate/circuit ensembles, and $\mathcal{N}$ for local noise channels. Following [`NOTATION.md`](../../NOTATION.md) §§2, 4, 5.2, we disambiguate circuit depth as $L_{\mathrm{depth}}$, effective depolarizing rate as $p_{\mathrm{dep}}$ (reserving $p$ for variational parameter count), noisy circuit channel as $\mathcal{E}_{\mathrm{circ}}$ (with local $\mathcal{C}$ noted), local noise channel as $\mathcal{E}_{\mathrm{noise}}$, and circuit ensembles as $\mu_{\mathrm{circ}}, \mu_{\mathrm{single}}$ (reserving $\mathcal{D}$ for data distributions / density operator spaces).

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning & Local Override |
| :--- | :--- | :--- |
| $n$ | $n$ | Number of qubits ($\mathcal{H}_n = (\mathbb{C}^2)^{\otimes n}$, $d = 2^n$) |
| $L$ | $L_{\mathrm{depth}}$ | Circuit depth (disambiguated per `NOTATION.md` §5.2) |
| $\mathcal{C}, \mathcal{C}^\dagger$ | $\mathcal{E}_{\mathrm{circ}}, \mathcal{E}_{\mathrm{circ}}^\dagger$ | Noisy quantum circuit CPTP channel and its Heisenberg adjoint |
| $\mathcal{D}_{\mathrm{circ}}, \mathcal{D}_{\mathrm{single}}$ | $\mu_{\mathrm{circ}}, \mu_{\mathrm{single}}$ | Locally unbiased / $1$-design-invariant circuit and single-qubit ensembles (disambiguated from $\mathcal{D}$) |
| $\mathcal{N}$ | $\mathcal{E}_{\mathrm{noise}}$ | Local incoherent noise channel (unital or non-unital) |
| $p$ | $p_{\mathrm{dep}}$ | Effective depolarizing rate $1 - \chi_{\mu_{\mathrm{single}}}(\mathcal{E}_{\mathrm{noise}})$ (overrides $p$ reserved for parameter count) |
| $O$, $M$ | $O$, $M$ | Target observable expanded as a sum of $M$ Pauli operators |
| $P, Q \in \mathcal{P}_n$ | $P, Q \in \mathcal{P}_n$ | $n$-qubit Pauli operators |
| $k$ | $k$ | Pauli path-weight truncation cutoff |
| $\|A\|_F$ | $\|A\|_F$ | Frobenius / Hilbert–Schmidt norm |
| $\varepsilon, \delta$ | $\varepsilon, \delta$ | Additive estimation error tolerance and failure probability |

### Modeling Assumptions
1. **Layerwise Ensemble Invariance (Section II, IV, Appendix A):** Circuit layers are sampled independently from a **locally unbiased** distribution $\mu_{\mathrm{circ}}$ invariant under single-qubit unitary $1$-designs (for `Theorem 1`, non-unital noise) or invariant under single-qubit approximate scramblers / random gates (for `Theorem 2`, unital noise).
2. **Local Constant-Rate Noise (Section II, IV):** Noise acts locally at constant rate across circuit layers with strictly positive effective depolarizing rate $p_{\mathrm{dep}} = 1 - \chi_{\mu_{\mathrm{single}}}(\mathcal{E}_{\mathrm{noise}}) \in (0, 1]$ (`Definition 9`).
3. **Sparse Pauli Observable & Accessible Initial State (Section IV):** Observable $O$ is a linear combination of $M$ Pauli operators (with $M = \operatorname{poly}(n)$ for polynomial runtime), and initial state $\rho$ admits classically computable Pauli overlaps $\operatorname{Tr}[P \rho]$.

---

## 3. Key Theorems, Lemmas & Bounds

1. **[ESTABLISHED] `[Angrisani et al., 2026, Definition 9]`** (`arXiv:2501.13101v2`, `Eq. (21)`):
   - **Statement (Effective Depolarizing Rate):** For a local noise channel $\mathcal{E}_{\mathrm{noise}}$ and single-qubit random gate ensemble $\mu_{\mathrm{single}}$, `Eq. (21)` defines the effective depolarizing parameter from the noise contraction factor under $\mu_{\mathrm{single}}$-twirling.
   - **Dependencies / Caveats:** Verified against `arXiv:2501.13101v2` (`Definition 9`, `Eq. (21)`).

2. **[ESTABLISHED] `[Angrisani et al., 2026, Lemmas 1–2]`** (`arXiv:2501.13101v2`, `Eq. (44)`, `Eq. (54)`):
   - **Statement (Two-Fold Support Orthogonality & Contraction):** For a locally unbiased circuit distribution $\mu_{\mathrm{circ}}$ invariant under single-qubit $1$-designs, `Lemma 1` (`Eq. (44)`) establishes support orthogonality across distinct Pauli supports, and `Lemma 2` (`Eq. (54)`) gives the associated $2$-fold average-case contraction bound.
   - **Dependencies / Caveats:** Verified against `arXiv:2501.13101v2` (`Eqs. (44), (54)`).

3. **[ESTABLISHED] `[Angrisani et al., 2026, Corollaries 1–3 & Theorems 1–8]`** (`arXiv:2501.13101v2`, `Corollary 1 Eq. (234)`, `Theorem 7 Eqs. (274)–(275)`, `Corollary 3 Eqs. (286)–(287)`):
   - **Statement (Noisy Pauli Propagation, Effective Shallow Depth & Runtime Bounds):** Under local incoherent noise (both non-unital under single-qubit $1$-design invariance and unital under approximate scrambler invariance), `Theorems 1–3` establish $\operatorname{poly}(n)$ truncated Pauli-propagation estimation (`Theorem 1` non-unital, `Theorem 2` unital) and $\mathcal{O}(\log n)$ effective Heisenberg depth (`Theorem 3`), while `Corollary 1` (`Eq. (234)`), `Theorems 4–7` (`Theorem 7 Eqs. (274)–(275)`), `Corollaries 2–3` (`Corollary 3 Eqs. (286)–(287)`), and `Theorem 8` formalize the formal path-weight MSE, truncation, and complexity bounds.
   - **Dependencies / Caveats:** Verified directly from `arXiv:2501.13101v2` (`Definition 9 Eq. (21)`, `Lemma 1 Eq. (44)`, `Lemma 2 Eq. (54)`, `Corollary 1 Eq. (234)`, `Theorems 1–7`, `Theorem 7 Eqs. (274)–(275)`, `Corollaries 2–3`, `Corollary 3 Eqs. (286)–(287)`, `Theorem 8`). Note that `arXiv:2501.13101v2` contains **no `Proposition 1`** and **no $t_\infty^2/[p_{\mathrm{dep}}(2 - p_{\mathrm{dep}})]$ floor formula** (non-unital BP absence is cited via Mele et al. `arXiv:2403.13927`, Ref. [37]). Any quantitative variance floor for non-unital amplitude damping is therefore derived from first principles in [`research/frameworks/nonunital-noise-isa-shot-allocation.md`](../../research/frameworks/nonunital-noise-isa-shot-allocation.md) as `[DERIVED — UNVERIFIED]`.

---

## 4. Proof Techniques & Dependencies

- **Heisenberg-Picture Noisy Pauli Path Integral (Appendices A–B):** Evolves $O$ backward through adjoint channels $\mathcal{E}_{\mathrm{circ}}^\dagger$ in the $n$-qubit Pauli basis. Non-unital channels map non-identity Paulis partially onto $I$ (shifting expectations without vanishing), while still contracting higher-weight Pauli components.
- **1-Design Twirling & Support Orthogonality (`Lemma 1`, Appendix B):** Single-qubit $1$-design invariance kills cross-terms between Pauli paths of mismatched qubit support in second-moment calculations, eliminating destructive/constructive interference across distinct Pauli trajectories on average.
- **Effective Depolarizing Contraction & Depth Truncation (Appendices B.3, C, D):** Quantifies single-layer contraction via `Definition 9`, yielding geometric decay $(1 - p_{\mathrm{dep}})^{L_{\mathrm{depth}}}$ on deep paths so paths extending deeper than $\mathcal{O}(\log n)$ layers contribute at most $1/\operatorname{poly}(n)$ (`Theorem 3`), enabling polynomial-time truncated or Monte Carlo Pauli propagation (`Theorems 1, 2, 4, 5`).

---

## 5. Limitations & Open Gaps

1. **Dense Observables ($M = 2^{\Omega(n)}$):** Because runtime scales linearly in $M$, observables requiring exponentially many Pauli terms fall outside the $\operatorname{poly}(n)$ guarantee of `Theorems 1–2`.
2. **Average-Case vs. Specially Engineered Non-Unital Circuits:** Worst-case deterministic circuits engineered to exploit non-unital noise (e.g., active mid-circuit reset / fault-tolerant-like error suppression) can break single-qubit $1$-design invariance and resist Pauli propagation.
3. **Constant Noise Rate Requirement:** If noise scales down with system size (e.g., $p_{\mathrm{dep}} = \mathcal{O}(1/n)$ or fault-tolerant regimes below threshold), the effective depth $\mathcal{O}(p_{\mathrm{dep}}^{-1} \log n)$ grows and `Theorem 3` no longer collapses circuits to $\mathcal{O}(\log n)$ depth.
4. **Metadata Note:** APS *PRX Quantum* Vol. 7, Issue 2, Article `020313` (published 22 April 2026) is verified on `journals.aps.org` (`number = {2}` included in [`bibliography/references.bib`](../../bibliography/references.bib)); author names follow the APS published byline (`Antonio A. Mele`, `M. Cerezo` vs. expanded arXiv metadata `Antonio Anna Mele`, `Marco Cerezo`).

---

## 6. Connections to Repository Research

- **Core Input to the Trade-off Analysis (`research/frameworks/concentration-generalization-trainability-tradeoff.md`):** Directly supports [`research/frameworks/concentration-generalization-trainability-tradeoff.md`](../../research/frameworks/concentration-generalization-trainability-tradeoff.md) (active; Theorems 3–5 under `ESC-004` review) and [`research/OPEN_QUESTIONS.md`](../../research/OPEN_QUESTIONS.md) (`OQ-003`, `OQ-009`).
- **Resolving the Non-Unital Noise Escapehatch:** Even when non-unital noise alters concentration by sustaining a non-zero variance floor rather than pure zero-mean concentration (analyzed from first principles as `[DERIVED — UNVERIFIED]` in [`research/frameworks/nonunital-noise-isa-shot-allocation.md`](../../research/frameworks/nonunital-noise-isa-shot-allocation.md), and discussed in `angrisani2026simulating` via Mele et al. `arXiv:2403.13927`), `Theorems 1–3, 7` and `Corollary 3` prove that on typical single-qubit $1$-design-invariant circuits, surviving signal is driven by the last $\mathcal{O}(\log n)$ layers and is classically simulable in $\operatorname{poly}(n)$ time. Combined with `angrisani2025classically` (noiseless) and `kairon2026equivalence` (kernels vs. BPs), this sharply constrains where non-dequantizable noisy or noiseless QML advantage can live.

---

## References

- Primary source (`angrisani2026simulating`): verified entry consolidated in [`bibliography/references.bib`](../../bibliography/references.bib) (DOI `10.1103/fb28-wlv2`, `arXiv:2501.13101`).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention.
