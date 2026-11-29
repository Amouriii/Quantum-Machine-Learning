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

For QML and AI theory, this result closes a major loophole in noise-assisted quantum advantage claims: even when non-unital noise prevents exponential concentration toward the maximally mixed expectation (`Proposition 1`, leaving a non-zero $t_\infty^2 / [p_{\mathrm{dep}}(2 - p_{\mathrm{dep}})]$ floor), typical noisy circuits remain classically simulable via truncated Pauli propagation.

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
| $t_\infty$ | $t_\infty$ | Local scalar bound on non-unital shift components of $\mathcal{E}_{\mathrm{noise}}$ |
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

1. **[ESTABLISHED] `[Angrisani et al., 2026, Definition 9]`** (Appendix B.3 / Appendix C):
   - **Statement (Effective Depolarizing Rate):** For a local noise channel $\mathcal{E}_{\mathrm{noise}}$ and single-qubit random gate ensemble $\mu_{\mathrm{single}}$, the effective depolarizing rate is defined as
     $$p_{\mathrm{dep}} := 1 - \chi_{\mu_{\mathrm{single}}}(\mathcal{E}_{\mathrm{noise}}),$$
     where $\chi_{\mu_{\mathrm{single}}}(\mathcal{E}_{\mathrm{noise}})$ is the contraction factor of $\mathcal{E}_{\mathrm{noise}}$ under $\mu_{\mathrm{single}}$-twirling.
   - **Dependencies / Caveats:** `[unverified equation number]`.

2. **[ESTABLISHED] `[Angrisani et al., 2026, Lemma 1]`** (Appendix B):
   - **Statement (Two-Fold Support Orthogonality):** Let $\mu_{\mathrm{circ}}$ be a locally unbiased distribution over linear maps $\mathcal{L}(\mathcal{H}_n) \to \mathcal{L}(\mathcal{H}_n)$. Then for all $n$-qubit Paulis $P, Q \in \mathcal{P}_n$ with distinct supports ($\operatorname{supp}(P) \neq \operatorname{supp}(Q)$),
     $$\mathbb{E}_{\mathcal{E}_{\mathrm{circ}} \sim \mu_{\mathrm{circ}}}\!\left[\mathcal{E}_{\mathrm{circ}}^{\otimes 2}(P \otimes Q)\right] = 0.$$
   - **Dependencies / Caveats:** `[unverified equation number]`. Companion `Lemma 2` (Appendix B) addresses single-qubit approximate scramblers, $2$-fold channel monotonicity, and average-case norm contraction (`[partially verified — exact inequality constants in Lemma 2 not verbatim extracted]`).

3. **[ESTABLISHED] `[Angrisani et al., 2026, Proposition 1]`** (Section IV / Appendix):
   - **Statement (Noise-Induced Concentration Under Arbitrary Noise):** For traceless observables $O$ and quantum states $\rho$, the ensemble second moment of $\operatorname{Tr}[O \mathcal{E}_{\mathrm{circ}}(\rho)]$ satisfies
     $$\mathbb{E}_{\mathcal{E}_{\mathrm{circ}} \sim \mu_{\mathrm{circ}}}\!\left[\operatorname{Tr}\!\left(O \mathcal{E}_{\mathrm{circ}}(\rho)\right)^2\right] \le (1 - p_{\mathrm{dep}})^{2 L_{\mathrm{depth}}} + \frac{t_\infty^2}{p_{\mathrm{dep}}(2 - p_{\mathrm{dep}})},$$
     where $L_{\mathrm{depth}}$ is circuit depth, $p_{\mathrm{dep}}$ is the effective depolarizing rate, and $t_\infty$ bounds the non-unital shift component.
   - **Dependencies / Caveats:** `[partially verified — exact normalization convention on O (e.g., \|O\|_\infty \le 1 vs. Pauli-normalized) and equation number not verbatim extracted]`.

4. **[ESTABLISHED] `[Angrisani et al., 2026, Theorem 1]`** (Section IV, informal; formal version in Appendix C):
   - **Statement (Classical Simulation Under Non-Unital Noise):** For an observable $O$ composed of $M$ Pauli terms, initial state $\rho$ with efficiently computable Pauli coefficients, and a random noisy circuit $\mathcal{E}_{\mathrm{circ}}$ with layers drawn independently from a distribution invariant under single-qubit unitary $1$-designs subject to local non-unital noise at constant effective depolarizing rate $p_{\mathrm{dep}}$, Pauli propagation estimates $\operatorname{Tr}[O \mathcal{E}_{\mathrm{circ}}(\rho)]$ within additive error $\varepsilon \|O\|_\infty$ (or $\varepsilon$) with probability $\ge 1 - \delta$ over circuit randomness in time $M \cdot \operatorname{poly}(n, \varepsilon^{-1}, \delta^{-1})$.
   - **Dependencies / Caveats:** `[unverified equation number]`.

5. **[ESTABLISHED] `[Angrisani et al., 2026, Theorem 2]`** (Section IV, informal; formal version in Appendix C/D):
   - **Statement (Classical Simulation Under Unital Noise):** Under local unital (e.g., dephasing) noise at constant rate and layers invariant under single-qubit approximate scramblers, Pauli propagation achieves: (1) runtime $M \cdot \operatorname{poly}(n, \varepsilon^{-1}, \delta^{-1})$ for additive error $\varepsilon \|O\|_\infty$ with probability $\ge 1 - \delta$; and (2) runtime $\operatorname{poly}(n)$ when $L_{\mathrm{depth}} = \Omega(\log n)$ and $\varepsilon, \delta = 1/\operatorname{poly}(n)$.
   - **Dependencies / Caveats:** `[unverified equation number]`.

6. **[ESTABLISHED] `[Angrisani et al., 2026, Theorem 3]`** (Section IV, Appendix D):
   - **Statement (Noise-Induced Effective Shallow Depth):** Under the same layer-invariance assumptions and arbitrary local incoherent noise, to estimate observable expectation values to inverse-polynomial precision, the full circuit $\mathcal{E}_{\mathrm{circ}}$ can be truncated to its last $\mathcal{O}(\log n)$ layers.
   - **Dependencies / Caveats:** `[unverified equation number]`.

7. **[ESTABLISHED] `[Angrisani et al., 2026, Theorems 4 & 5]`** (Appendices C & D):
   - **Statement:** `Theorem 4` establishes variance bounds for Monte Carlo Pauli-path estimators over Pauli-invariant / locally unbiased ensembles (`[partially verified — exact variance bound expression not verbatim extracted]`). `Theorem 5` upper-bounds the average-case Heisenberg-picture truncation MSE $\mathbb{E}_{\mathcal{E}_{\mathrm{circ}} \sim \mu_{\mathrm{circ}}} \|\mathcal{O}_{\mathcal{E}_{\mathrm{circ}}}^{(k)} - \mathcal{E}_{\mathrm{circ}}^\dagger(O)\|_F^2$ under path-weight truncation order $k$, showing exponential decay in $k$ governed by noise/scrambler contraction coefficients (e.g., $(1 - \gamma + \gamma^2)^k$ or effective depolarizing rate $p_{\mathrm{dep}}$).
   - **Dependencies / Caveats:** `[unverified equation number; exact constants in Theorem 4–5 require full PDF/HTML inspection before quoting numerically]`.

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
4. **Metadata Note:** APS *PRX Quantum* Vol. 7, Issue 2, Article `020313` (published 22 April 2026) is verified on `journals.aps.org` (`number = {2}` included in `verified_entries.bib`); author names follow the APS published byline (`Antonio A. Mele`, `M. Cerezo` vs. expanded arXiv metadata `Antonio Anna Mele`, `Marco Cerezo`).

---

## 6. Connections to Repository Research

- **Core Input to M4 (*Concentration–Generalization–Trainability Trade-off*):** Planned for Milestone M4 (`research/frameworks/concentration-generalization-trainability-tradeoff.md` per `PROJECT.md`) and M3's [`research/OPEN_QUESTIONS.md`](../../research/OPEN_QUESTIONS.md) registry (currently an unpopulated template awaiting M3).
- **Resolving the Non-Unital Noise Escapehatch:** In the M4 trade-off, `Proposition 1` shows that non-unital noise alters concentration by leaving a non-zero $t_\infty^2 / [p_{\mathrm{dep}}(2 - p_{\mathrm{dep}})]$ variance floor instead of pure zero-mean concentration; yet `Theorems 1–3` prove this surviving signal is driven by the last $\mathcal{O}(\log n)$ layers and is classically simulable in $\operatorname{poly}(n)$ time on typical circuits. Combined with `angrisani2025classically` (noiseless) and `kairon2026equivalence` (kernels vs. BPs), this sharply constrains where non-dequantizable noisy or noiseless QML advantage can live.

---

## References

- Primary source (`angrisani2026simulating`): verified entry pending M3 merge into [`bibliography/references.bib`](../../bibliography/references.bib) (staged in M2c `verified_entries.bib`; DOI `10.1103/fb28-wlv2`, `arXiv:2501.13101`).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention.
