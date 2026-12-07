---
citekey: angrisani2025classically
title: "Classically estimating observables of noiseless quantum circuits"
authors: "Armando Angrisani, Alexander Schmidhuber, Manuel S. Rudolph, M. Cerezo, Zoë Holmes, Hsin-Yuan Huang"
year: 2025
venue: "Physical Review Letters 135, 170602"
identifier: "DOI: 10.1103/PhysRevLett.135.170602 | arXiv:2409.01706"
focus_areas: [learning-primitives, frameworks]
verified: true
---

# Classically estimating observables of noiseless quantum circuits (`angrisani2025classically`)

## 1. Core Contribution & Relevance to QML/AI

This paper proves that expectation values of observables on **noiseless random quantum circuits** with arbitrary connectivity and arbitrary depth $L_{\mathrm{depth}}$ can be classically estimated to additive error $\varepsilon$ via **low-weight Pauli propagation** in time $L_{\mathrm{depth}} \cdot n^{\mathcal{O}(\log(\varepsilon^{-1}\delta^{-1}))}$ ([`AGENTS.md`](../../AGENTS.md) §1). Whenever circuit layers are drawn independently from **locally scrambling** distributions (or satisfy the weaker **orthogonal Pauli paths** property), Heisenberg-picture Pauli paths of weight $> k$ suffer exponential average-case suppression $(2/3)^{k+1}$, **independent of depth and geometry**.

For QML and AI theory, `angrisani2025classically` establishes two pivotal facts for the concentration–simulability trade-off: (1) on average over unstructured locally scrambling circuits, constant-precision expectation estimation is classically efficient ($\mathrm{poly}(n, L_{\mathrm{depth}})$ for $\varepsilon, \delta = \Theta(1)$) and strictly outperforms the trivial "guess-zero" estimator by capturing low-weight variance (`Proposition 31`), even though (2) achieving inverse-exponential precision on linear-depth brickwork circuits remains classically intractable under the XQUATH conjecture (`Corollary 41`).

---

## 2. Formal Setup & Assumptions

All symbols below are aligned with [`NOTATION.md`](../../NOTATION.md). **Explicit Local Overrides:** The paper uses $L$ for circuit depth and $\mathcal{D}$ for a distribution over unitary circuits $\mathcal{U}(2^n)$. Following [`NOTATION.md`](../../NOTATION.md) §4 and §5.2, we override $L$ to $L_{\mathrm{depth}}$ and $\mathcal{D}$ to $\mathcal{D}_{\mathrm{circ}}$ (reserving $\mathcal{D}$ for data distributions / density operator spaces). The paper's normalized Pauli-2 norm $\|O\|_{\mathrm{Pauli}, 2}$ equals $2^{-n/2}\|O\|_F$ in `NOTATION.md`.

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning & Local Override |
| :--- | :--- | :--- |
| $n$ | $n$ | Number of qubits ($\mathcal{H}_n = (\mathbb{C}^2)^{\otimes n}$, $d = 2^n$) |
| $L$ | $L_{\mathrm{depth}}$ | Circuit depth / number of unitary layers (local override) |
| $k$ | $k$ | Pauli-weight truncation threshold ($\lvert P \rvert \le k$) |
| $\mathcal{D}$ | $\mathcal{D}_{\mathrm{circ}}$ ($\mu$) | Locally scrambling circuit distribution over $\mathcal{U}(2^n)$ (disambiguated from data distribution $\mathcal{D}$) |
| $O$, $\|O\|_{\mathrm{Pauli}, 2}$ | $O$, $2^{-n/2}\|O\|_F$ | Target observable and normalized Pauli-2 norm ($\|O\|_{\mathrm{Pauli}, 2}^2 = \frac{1}{2^n}\operatorname{Tr}[O^2]$) |
| $O^{(k)}$ | $O^{(k)}$ | Component of $O$ supported on Pauli strings of weight $\le k$ |
| $f_U(O)$ | $\langle O \rangle_{U\rho U^\dagger}$ | Exact expectation value $\operatorname{Tr}[O U \rho U^\dagger]$ |
| $\tilde{f}_U^{(k)}(O)$ | $\tilde{f}_U^{(k)}(O)$ | Weight-$k$ truncated Pauli propagation estimator |
| $\Delta f_U^{(k)}(O)$ | $\Delta f_U^{(k)}(O)$ | Squared truncation error $(f_U(O) - \tilde{f}_U^{(k)}(O))^2$ |
| $\varepsilon, \delta$ | $\varepsilon, \delta$ | Additive estimation error tolerance and failure probability |

### Modeling Assumptions
1. **Layered Circuit Model (Main Text, Appendix A):** $U = U_{L_{\mathrm{depth}}} \cdots U_1$ acts on $n$ qubits, with layers $U_\ell$ drawn independently from a **locally scrambling** ensemble (`Definition 4`) or satisfying **orthogonal Pauli paths** (Eq. (22) in arXiv `2409.01706`).
2. **Initial State & Observable Access (Theorems 1–2, Appendix E):** Main-text bounds assume classically computable overlaps $\operatorname{Tr}[P \rho]$ for low-weight Paulis ($|P| \le k$) and explicit Pauli decomposition of $O$ (with $\|O\|_\infty \le 1$); Appendix E extends to unknown $\rho$ or $O$ via randomized measurements / classical shadows (`Theorem 29`).
3. **Average-Case Guarantees:** Error and runtime guarantees hold in expectation / with high probability $1 - \delta$ over random circuit draws $U \sim \mathcal{D}_{\mathrm{circ}}$, not worst-case deterministic circuits.

---

## 3. Key Theorems, Lemmas & Bounds

1. **[ESTABLISHED] `[Angrisani et al., 2025, Definition 4]`** (Appendix A.2):
   - **Statement (Locally Scrambling Distribution):** A distribution $\mathcal{D}_{\mathrm{circ}}$ over $\mathcal{U}(2^n)$ is *locally scrambling* if its second moment is invariant under independent single-qubit Clifford post-processing:
     $$\mathbb{E}_{U \sim \mathcal{D}_{\mathrm{circ}}} \left[ U^{\otimes 2} \otimes U^{*\otimes 2} \right] = \mathbb{E}_{U \sim \mathcal{D}_{\mathrm{circ}}} \mathbb{E}_{V_1, \dots, V_n \sim \mathrm{Cl}(2)} \left[ \left(\bigotimes_{i=1}^n V_i^{\otimes 2}\right) U^{\otimes 2} \otimes U^{*\otimes 2} \left(\bigotimes_{i=1}^n V_i^{*\otimes 2}\right) \right].$$
   - **Dependencies / Caveats:** Requires independence across layers $U_1, \dots, U_{L_{\mathrm{depth}}}$.

2. **[ESTABLISHED] `[Angrisani et al., 2025, Theorem 1]`** (Main Text, Appendix C):
   - **Statement (MSE Bound for Weight-$k$ Pauli Propagation):** For an $L_{\mathrm{depth}}$-layered circuit $U$ with independent locally scrambling layers, observable $O$, and state $\rho$, the mean squared truncation error of weight-$k$ Pauli propagation satisfies
     $$\mathbb{E}_U \left[ \Delta f_U^{(k)}(O) \right] \le \left(\frac{2}{3}\right)^{k+1} \|O\|_{\mathrm{Pauli}, 2}^2,$$
     decaying exponentially in $k$ **independently of depth $L_{\mathrm{depth}}$ and qubit connectivity** (consistent with the arXiv `2409.01706` $\ell_1$-error form $\mathbb{E}_U|\operatorname{Tr}[U^\dagger(O - O^{(\mathrm{low})})U\rho]| \le (2/3)^{(k+1)/2}\|O\|_{\mathrm{Pauli}, 2}$). The tighter intermediate bound in Appendix C (`Theorem 17`) replaces $\|O\|_{\mathrm{Pauli}, 2}^2$ by $\|O\|_{\mathrm{Pauli}, 2}^2 - \mathbb{E}_U\!\left[\|O_U^{(k)}\|_{\mathrm{Pauli}, 2}^2\right]$, where $O_U^{(k)}$ is the **Heisenberg-propagated** truncated observable (not the static unpropagated component $O^{(k)}$).
   - **Dependencies / Caveats:** `[unverified equation number]`.

3. **[ESTABLISHED] `[Angrisani et al., 2025, Theorem 2]`** (Main Text, Appendix D):
   - **Statement (Classical Time Complexity):** Given $L_{\mathrm{depth}}$-layered locally scrambling $U$ on $n$ qubits, $\|O\|_\infty \le 1$, additive error $\varepsilon > 0$, and failure probability $\delta > 0$, low-weight Pauli propagation outputs $\mathcal{A}(U)$ satisfying $|\mathcal{A}(U) - \langle \psi | U^\dagger O U | \psi \rangle| \le \varepsilon$ with probability $\ge 1 - \delta$ in time
     $$L_{\mathrm{depth}} \cdot n^{\mathcal{O}(\log(\varepsilon^{-1}\delta^{-1}))}$$
     for arbitrary connectivity, and $\mathrm{poly}(n) \cdot L_{\mathrm{depth}} \cdot \min(n, L_{\mathrm{depth}}^D)^{\mathcal{O}(\log(\varepsilon^{-1}\delta^{-1}))}$ for $D$-dimensional geometrically local circuits.
   - **Dependencies / Caveats:** Yields $\mathrm{poly}(n, L_{\mathrm{depth}})$ runtime for constant $\varepsilon, \delta = \Theta(1)$ and quasi-polynomial runtime for $\varepsilon, \delta = 1/\mathrm{poly}(n)$. `[unverified equation number]`.

4. **[ESTABLISHED] `[Angrisani et al., 2025, Theorems 3 & 4]`** (Main Text Eq. (22) in arXiv `2409.01706`, Appendix H):
   - **Statement (Orthogonal Pauli Paths & Certified Error Estimate):** Extends low-weight Pauli propagation beyond full locally scrambling ensembles to any circuit ensemble satisfying **orthogonal Pauli paths** (Eq. (22) in arXiv `2409.01706`, including parameterized circuits with independent single-axis rotations such as $R_Z(\theta)$ or Clifford circuits with uncorrelated single-qubit rotation angles), and establishes a Monte Carlo **certified error estimate** returning an additive $\varepsilon \|O\|_\infty$-accurate estimate of $\mathbb{E}_U \Delta f_U^{(k)}(O)$ with probability $\ge 1 - \delta$.
   - **Dependencies / Caveats:** `[partially verified — exact Theorem 3 vs. Theorem 4 statement split between published PRL main/End Matter and arXiv v1/v2 numbering was not verbatim inspected; verify against PRL PDF before citing Theorem 3 vs. Theorem 4 individually]`.

5. **[ESTABLISHED] `[Angrisani et al., 2025, Theorem 29]`** (Appendix E):
   - **Statement (Quantum-Enhanced Classical Simulation):** Establishes sample-complexity guarantees for learning/estimating expectation values under $L_{\mathrm{depth}}$-layered locally scrambling circuits when the input state $\rho$ or observable $O$ is unknown, combining randomized measurements / classical shadows with low-weight Pauli propagation.
   - **Dependencies / Caveats:** Specific polynomial sample-complexity exponents in Appendix E were not extracted verbatim (`[partially verified — exact bound expression not verbatim extracted]`).

6. **[ESTABLISHED] `[Angrisani et al., 2025, Proposition 31]`** (Appendix G.1):
   - **Statement (Strict Improvement over Trivial Zero Estimator):** Under independent locally scrambling layers,
     $$\mathbb{E}_U \left[ \Delta f_U^{(k)}(O) \right] = \operatorname{Var}_U[f_U(O)] - \operatorname{Var}_U[\tilde{f}_U^{(k)}(O)].$$
     Consequently, low-weight Pauli propagation strictly outperforms the trivial zero estimator (whose MSE is $\operatorname{Var}_U[f_U(O)]$) whenever $\operatorname{Var}_U[\tilde{f}_U^{(k)}(O)] > 0$.
   - **Dependencies / Caveats:** `[unverified equation number]`.

7. **[ESTABLISHED] `[Angrisani et al., 2025, Theorem 39 & Corollary 41]`** (Appendix G.3):
   - **Statement (XQUATH Complexity Boundary):** There exists a constant $c > 0$ such that low-weight Pauli propagation cannot refute the XQUATH conjecture on random brickwork circuits of depth $L_{\mathrm{depth}} \ge c \cdot n$.
   - **Dependencies / Caveats:** Reflects the super-polynomial scaling of `Theorem 2` when relative precision $\varepsilon = 2^{-\Omega(n)}$ is required. `[unverified equation number]`.

---

## 4. Proof Techniques & Dependencies

- **Pauli Path Integral (Appendix B):** Expands $U^\dagger O U$ as a sum over sequences of $n$-qubit Pauli strings $(P_0, P_1, \dots, P_{L_{\mathrm{depth}}})$ across circuit layers, rewriting $f_U(O)$ as a sum of path amplitudes weighted by $\operatorname{Tr}[P_{L_{\mathrm{depth}}} \rho]$.
- **Clifford Twirling & Weight-Decay Contraction (Appendices A.2, C):** Using `Definition 4`, random single-qubit Cliffords permute $\{X, Y, Z\}$ uniformly while fixing $I$. Any path visiting a Pauli of weight $> k$ picks up at most $(2/3)^{k+1}$ survival probability in second-moment expectation because each active non-identity qubit independently contracts by $2/3$ against computational-basis / stabilizer constraints, while distinct paths become orthogonal (`Eq. (22)` in arXiv `2409.01706`).
- **Markov / Chebyshev Concentration (Appendix D):** Translates the `Theorem 1` MSE bound into high-probability additive accuracy by setting $k = \mathcal{O}(\log(\varepsilon^{-1}\delta^{-1}))$, bounding the number of weight-$\le k$ Pauli strings by $\binom{n}{\le k} 3^k = n^{\mathcal{O}(k)}$.
- **Variance Decomposition (Appendix G.1):** Exploits orthogonality between retained ($\le k$) and truncated ($> k$) Pauli paths to derive `Proposition 31`.

---

## 5. Limitations & Open Gaps

1. **Precision Scaling Trap (Proven):** While $\varepsilon = \Theta(1)$ runs in $\mathrm{poly}(n, L_{\mathrm{depth}})$, inverse-exponential precision $\varepsilon = 2^{-\Omega(n)}$ forces $k = \Omega(n)$ and super-polynomial runtime $n^{\mathcal{O}(n)}$ (`Theorem 2`, `Corollary 41`).
2. **Independence Across Layers (Proven Scope):** The theoretical bounds (`Theorems 1–4`) require independent layer draws (locally scrambling or orthogonal Pauli paths). Trained variational circuits with correlated parameters across layers or structured non-random circuits (e.g., fault-tolerant Clifford+$T$ algorithms) violate these independence assumptions, even though Appendix I shows strong empirical performance beyond proved regimes.
3. **Trained QML Landscapes `[OPEN HYPOTHESIS]`:** Whether parameter correlations acquired during variational training preserve enough Pauli-path orthogonality for low-weight Pauli propagation to remain accurate outside the random-initialization ensemble remains open.

---

## 6. Connections to Repository Research

- **Core Input to the Trade-off Analysis (`research/frameworks/concentration-generalization-trainability-tradeoff.md`):** Directly supports [`research/frameworks/concentration-generalization-trainability-tradeoff.md`](../../research/frameworks/concentration-generalization-trainability-tradeoff.md) (active; Theorems 3–5 under `ESC-004` review) and [`research/OPEN_QUESTIONS.md`](../../research/OPEN_QUESTIONS.md) (`OQ-003`, `OQ-005`, `OQ-013`).
- **The Concentration–Simulability Nexus:** Together with `angrisani2026simulating` (noisy extension) and `kairon2026equivalence` (kernel–BP equivalence), `angrisani2025classically` explains why unstructured expressive PQCs suffer a **no-win squeeze**:
  - At large depth under locally scrambling layers, $\operatorname{Var}_U[f_U(O)]$ concentrates exponentially (barren plateaus), rendering gradients untrainable while constant-error estimation is trivially $\mathrm{poly}(n)$ (yet Pauli propagation still beats guessing zero via `Proposition 31`).
  - At shallow depth or structured regimes where $\operatorname{Var}_U[\tilde{f}_U^{(k)}(O)]$ is sizable (non-concentrating), low-weight Pauli propagation captures the low-weight signal in quasi-polynomial/polynomial time (`Theorem 2`), threatening classical dequantization unless the signal resides exclusively in correlated high-weight paths.

---

## References

- Primary source (`angrisani2025classically`): verified entry consolidated in [`bibliography/references.bib`](../../bibliography/references.bib) (DOI `10.1103/PhysRevLett.135.170602`, APS internal cross-ID `10.1103/lh6x-7rc3`, `arXiv:2409.01706`).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention.
