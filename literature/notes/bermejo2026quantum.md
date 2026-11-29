---
citekey: bermejo2026quantum
title: "Quantum Convolutional Neural Networks are Effectively Classically Simulable"
authors: "Pablo Bermejo, Paolo Braccia, Manuel S. Rudolph, Zoë Holmes, Lukasz Cincio, M. Cerezo"
year: 2026
venue: "PRX Quantum 7(2), 020304"
identifier: "DOI: 10.1103/8qt9-72ts | arXiv:2408.12739"
focus_areas: [variational-models]
verified: true # Primary metadata verified via arxiv.org/abs/2408.12739, arxiv.org/html/2408.12739, and journals.aps.org (canonical DOI 10.1103/8qt9-72ts); BibTeX staged in M2a verified_entries.bib pending M3 consolidation into bibliography/references.bib
---

# Quantum Convolutional Neural Networks are Effectively Classically Simulable (`bermejo2026quantum`)

*(Title & DOI note: The arXiv preprint `arXiv:2408.12739` uses parentheses: "Quantum Convolutional Neural Networks are (Effectively) Classically Simulable", whereas the published PRX Quantum article is titled "Quantum Convolutional Neural Networks are Effectively Classically Simulable". The canonical APS DOI on `journals.aps.org` is `10.1103/8qt9-72ts`, preferred over legacy-style aggregator strings `10.1103/PRXQuantum.7.020304`.)*

## 1. Core Contribution & Relevance to QML/AI

`bermejo2026quantum` provides a sharp constructive validation of the `cerezo2025does` thesis (`Appendix A.6`) for **Quantum Convolutional Neural Networks (QCNNs)**—historically a flagship barren-plateau-free variational QML architecture ([`AGENTS.md`](../../AGENTS.md) §1). Using **$k$-purities** (`Appendix A.1`) and $\mathcal{SU}(4)$ **Weingarten calculus** (`Appendix A.2`), the authors prove that for both tracing-out QCNNs (`Result 1`) and measurement-based QCNNs with mid-circuit measurements and feedforward (`Result 2`, formalized in `Theorem 1`), the expected contribution of Pauli strings of Hamming weight (bodyness) $k$ in the Heisenberg-evolved observable $\mathcal{E}_{\boldsymbol{\theta}}^\dagger(O)$ decays **exponentially in $k$**.

Because standard QCNN quantum and classical classification benchmarks are shown to be "locally-easy" (`Sec. III.2`)—meaning they are dominated by low-bodyness ($\mathcal{O}(1)$-weight) Pauli observables—QCNNs can be classically simulated and trained in polynomial time via **LOWESA** (Low-Weight Efficient Simulation Algorithm / Pauli propagation DAG surrogates, `Appendix B.1`) and constrained-bodyness tensor networks paired with local classical shadows (`Appendix B.2`). The authors demonstrate this explicitly up to $n = 1024$ qubits (`Sec. IV`), establishing that barren-plateau-free QCNNs fall within $\mathsf{QESIM}$ / $\mathsf{CSIM}$ on standard benchmarks.

---

## 2. Formal Setup & Assumptions

Following [`NOTATION.md`](../../NOTATION.md), consider $n = 2^\eta$ qubits ($\eta \in \mathbb{N}$ QCNN pooling stages) on $\mathcal{H}_n = (\mathbb{C}^2)^{\otimes n}$, a QCNN CPTP channel $\mathcal{E}_{\boldsymbol{\theta}}$ (or $\mathcal{E}_{\boldsymbol{\theta}, \boldsymbol{\lambda}}$ when explicitly tracking pooling-layer parameters $\boldsymbol{\lambda}$; paper's $\Phi_{\boldsymbol{\theta}}$ / $\Phi_{\boldsymbol{\theta}, \boldsymbol{\lambda}}$) with Heisenberg adjoint $\mathcal{E}_{\boldsymbol{\theta}}^\dagger$ (paper's $\Phi_{\boldsymbol{\theta}}^\dagger$), and a Hermitian measurement observable $O$.

**Explicit Local Overrides (`NOTATION.md` §5.4):**
- In `bermejo2026quantum`, the QCNN channel is written $\Phi_{\boldsymbol{\theta}}$ (or $\Phi_{\boldsymbol{\theta}, \boldsymbol{\lambda}}$, where $\boldsymbol{\theta}$ parameterizes the convolutional layers and $\boldsymbol{\lambda}$ parameterizes the pooling maps) and its adjoint $\Phi_{\boldsymbol{\theta}}^\dagger$; we map these to $\mathcal{E}_{\boldsymbol{\theta}}$ ($\mathcal{E}_{\boldsymbol{\theta}, \boldsymbol{\lambda}}$) and $\mathcal{E}_{\boldsymbol{\theta}}^\dagger$ ($\mathcal{E}_{\boldsymbol{\theta}, \boldsymbol{\lambda}}^\dagger$) per [`NOTATION.md`](../../NOTATION.md) §2.
- The paper writes $|P_j| = k$ for the Pauli weight (bodyness) of $P_j$; we use $\operatorname{wt}(P) = k$ for $P \in \mathcal{P}_n$ and reserve $O$ strictly for the observable (never $\mathcal{O}$, which is reserved for asymptotic notation per [`NOTATION.md`](../../NOTATION.md) §4 & §5.2).
- The $k$-purity $p_O^{(k)}$ is declared locally (distinct from Pauli group $\mathcal{P}_n$ and $\mathfrak{g}$-purity $\mathcal{P}_{\mathfrak{g}}$).

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning & Local Override |
| :--- | :--- | :--- |
| $n = 2^\eta$ | $n$ | Number of qubits ($\eta \in \mathbb{N}$ QCNN stages) |
| $\boldsymbol{\theta}, \boldsymbol{\lambda}$ | $\boldsymbol{\theta}, \boldsymbol{\lambda}$ (local) | Convolutional-layer parameters ($\boldsymbol{\theta}$) and pooling-map parameters ($\boldsymbol{\lambda}$) |
| $\Phi_{\boldsymbol{\theta}}, \Phi_{\boldsymbol{\theta}, \boldsymbol{\lambda}}, \Phi_{\boldsymbol{\theta}}^\dagger$ | $\mathcal{E}_{\boldsymbol{\theta}}, \mathcal{E}_{\boldsymbol{\theta}, \boldsymbol{\lambda}}, \mathcal{E}_{\boldsymbol{\theta}}^\dagger$ | QCNN CPTP channel and Heisenberg-picture adjoint |
| $P_j, \lvert P_j \rvert = k$ | $P \in \mathcal{P}_n$, $\operatorname{wt}(P) = k$ | $n$-qubit Pauli string and its bodyness (Hamming weight) $k$ |
| $p_O^{(k)}$ | $p_O^{(k)}$ (local) | $k$-purity $\frac{1}{4^n} \sum_{P \in \mathcal{P}_n : \operatorname{wt}(P) = k} \operatorname{Tr}[P O]^2$ |
| $O$ (or $\mathcal{O}$) | $O$ | Measurement observable (reserve $\mathcal{O}(\cdot)$ for asymptotics) |

### Modeling Assumptions
1. **QCNN Architecture (`Sec. II`, `Appendix A`):** $n = 2^\eta$ qubits processed through alternating convolutional layers of general parameterized two-qubit nearest-neighbor gates (averaged over $\mathcal{SU}(4)$ $2$-designs in `Theorem 1`) and either tracing-out (`Result 1`) or measurement-based feedforward (`Result 2`) pooling layers.
2. **Random Initialization / Average-Case Parameters (`Sec. III.1`, `Theorem 1`):** Exponential decay of weight-$k$ Pauli contributions holds on average over randomly initialized convolutional parameters.
3. **Locally-Easy Datasets (`Sec. III.2`, `Sec. IV`):** Classification datasets can be discriminated by expectations of low-weight ($\mathcal{O}(1)$-bodyness) Pauli observables on the input states $\rho(\mathbf{x})$ (via $\mathsf{CSIM}$ when $\rho(\mathbf{x})$ is classically preparable/tractable, or $\mathsf{QESIM}$ when paired with local Pauli classical shadows).

---

## 3. Key Theorems, Lemmas & Bounds

*(Verification note: Sections I–VI, Appendices A–B, the $k$-purity definition, `Results 1–2` statements, and `Theorem 1`'s structural statement were verified via `search_web` against `arxiv.org/html/2408.12739`. The exact numerical base/coefficient in the exponential decay RHS of `Theorem 1` / `Appendix A.3` could not be extracted verbatim and is explicitly marked `[unverified quantitative constant ...]`.)*

1. **[ESTABLISHED] `[Bermejo et al., 2026, Appendix A.1]`** *($k$-purity definition)* (`arxiv.org/html/2408.12739`, verified):
   - **Statement:** For an $n$-qubit observable $O$, its $k$-purity (normalized projection onto weight-$k$ Pauli operators $P \in \mathcal{P}_n$ with $\operatorname{wt}(P) = k$) is defined as
     $$p_O^{(k)} = \frac{1}{4^n} \sum_{P \in \mathcal{P}_n : \operatorname{wt}(P) = k} \operatorname{Tr}[P O]^2\,.$$
   - **Dependencies / Caveats:** Quantifies how strongly an observable or Heisenberg-evolved operator concentrates onto $k$-body Pauli terms.

2. **[ESTABLISHED] `[Bermejo et al., 2026, Sec. III.1, Result 1 (Informal)]`** *(Exponential bodyness decay in tracing-out QCNNs)* (`arxiv.org/html/2408.12739`, verified verbatim):
   - **Statement:** *"Consider tracing-out QCNNs where the convolutional layers are composed of general parametrized two-qubit gates acting on nearest-neighboring qubits in a pattern such as those of Fig. 2(b, top left). On average, the contribution in $\Phi_{\boldsymbol{\theta}}^\dagger(O)$ of a given Pauli with bodyness $k$ decays exponentially with $k$."* (Here $\Phi_{\boldsymbol{\theta}}^\dagger(O)$ is mapped to $\mathcal{E}_{\boldsymbol{\theta}}^\dagger(O)$ per Section 2.)
   - **Dependencies / Caveats:** Holds on average over parameterized two-qubit convolutional gates; restricts effective observables to low bodyness $k = \mathcal{O}(1)$.

3. **[ESTABLISHED] `[Bermejo et al., 2026, Sec. III.1, Result 2 (Informal)]`** *(Extension to measurement-based QCNNs)* (`arxiv.org/html/2408.12739`):
   - **Statement:** Extends the same exponential bodyness decay of `Result 1` to **measurement-based QCNNs** (incorporating mid-circuit measurements and classical feedforward pooling) composed of general parameterized two-qubit nearest-neighbor convolutional gates.
   - **Dependencies / Caveats:** Demonstrates that mid-circuit measurement/feedforward pooling does not prevent low-weight Pauli truncation.

4. **[ESTABLISHED] `[Bermejo et al., 2026, Appendix A, Theorem 1 & Appendix A.3]`** *(Exact $k$-purity decay bound for QCNNs)* (`arxiv.org/html/2408.12739`) `[unverified quantitative constant — statement & Appendix A anchor verified]`:
   - **Statement:** Formalizes the exponential decay bound on $k$-purities $p_{\mathcal{E}_{\boldsymbol{\theta}, \boldsymbol{\lambda}}^\dagger(O)}^{(k)}$ (and variance contributions across weight-$k$ Pauli sectors) for a QCNN channel $\mathcal{E}_{\boldsymbol{\theta}, \boldsymbol{\lambda}}$ on $n = 2^\eta$ ($\eta \in \mathbb{N}$) qubits (`Fig. 2(b, left)` / `Fig. 7(b, left)`), derived via $\mathcal{SU}(4)$ Weingarten calculus (`Appendix A.2`) and explicit $k$-purity recursion (`Appendix A.3`).
   - **Dependencies / Caveats:** The exact numerical base and constant prefactor in the RHS exponential decay bound of `Theorem 1` / `Appendix A.3` could not be extracted verbatim and remain `[unverified quantitative constant — statement & Appendix A anchor verified]`.

5. **[ESTABLISHED] `[Bermejo et al., 2026, Sec. III.2, Sec. IV & Appendix B]`** *(LOWESA, constrained-bodyness tensor networks, and $1024$-qubit demonstrations)* (`arxiv.org/html/2408.12739`):
   - **Statement:** Shows that standard QCNN benchmark tasks—both quantum phase-recognition datasets (`Sec. IV.1`: Heisenberg bond-alternating XXX model, Haldane chain, ANNNI model, Cluster Hamiltonian) and classical datasets (`Sec. IV.2`)—are **locally-easy** (`Sec. III.2`). Consequently, classical **LOWESA** / Pauli-propagation surrogates (`Appendix B.1.1–B.1.2`, storing Pauli-path DAGs truncated above constant bodyness cutoff $k$, e.g., $k=4$) and constrained-bodyness tensor networks paired with local Pauli classical shadows (`Appendix B.2`) classically simulate and train QCNNs up to $n = 1024$ qubits, matching or outperforming quantum QCNN models.
   - **Dependencies / Caveats:** Classical tractability relies on constant-bodyness truncation accuracy on locally-easy datasets (`Sec. III.2`).

---

## 4. Proof Techniques & Dependencies

- **$\mathcal{SU}(4)$ Weingarten Calculus (`Appendix A.2`):** Averages over random two-qubit convolutional gates via Weingarten functions $\operatorname{Wg}(n, \sigma)$ and doubled Pauli-basis Bell-pair states $|s\rangle = (|I^{\otimes 2}\rangle + |X^{\otimes 2}\rangle + |Y^{\otimes 2}\rangle + |Z^{\otimes 2}\rangle)/2$ to track $k$-purity propagation across convolutional and pooling stages (`Appendix A.3`).
- **Pauli Propagation & Surrogate DAGs (`Appendix B.1`):** Evolves observables in the Heisenberg picture in the Pauli basis, pruning paths whose Pauli weight exceeds a constant threshold $k$ (LOWESA) to construct an explicit classical surrogate parameterized by $\boldsymbol{\theta}$.
- **Constrained-Bodyness Tensor Networks & Classical Shadows (`Appendix B.2`):** Combines low-weight Heisenberg operators with local Pauli classical shadows of input quantum states $\rho(\mathbf{x})$ to realize $\mathsf{QESIM}$ simulation.

---

## 5. Limitations & Open Gaps

- **Unverified Quantitative Constant (`Theorem 1` / `Appendix A.3`):** The exact numerical decay base and prefactor in `Theorem 1` (`Appendix A.3`) remain `[unverified quantitative constant — statement & Appendix A anchor verified]` pending raw HTML/PDF inspection of `arXiv:2408.12739`.
- **Random Initialization & Locally-Easy Data Restriction (`Sec. III.1–III.2`):** Exponential $k$-purity decay is proved on average over random $\mathcal{SU}(4)$ convolutional layers (`Result 1`, `Theorem 1`), and end-to-end simulation efficiency relies on datasets being locally-easy (`Sec. III.2`). Engineered non-local datasets or specially correlated warm-start parameterizations (`[OPEN HYPOTHESIS]`) could retain significant high-bodyness signal if the optimization trajectory escapes the random-init regime without losing trainability.
- **Quantum Data Acquisition Still Needed for Unknown States (`Appendix B.2`):** When input states $\rho(\mathbf{x})$ are unknown experimental quantum states rather than classically tractable states, initial local classical shadows are required ($\mathsf{QESIM}$ rather than $\mathsf{CSIM}$).

---

## 6. Connections to Repository Research

- **Constructive Witness for M4 (`research/frameworks/concentration-generalization-trainability-tradeoff.md`):** Directly validates `cerezo2025does` `Appendix A.6` and pairs with `goh2025lie` / `rudolph2026pauli` (`PauliPropagation.jl`) to demonstrate that a flagship BP-free variational architecture collapses to $\mathcal{O}(1)$-bodyness classical simulability ($\mathsf{QESIM}$ / $\mathsf{CSIM}$) on standard benchmarks.
- **Open Questions (`research/OPEN_QUESTIONS.md`):** Sharpens `OQ-001` (whether non-locally-easy datasets or non-random warm-starts on QCNNs can avoid both high-weight truncation simulability and exponential concentration) and `OQ-003` (relating bodyness truncation to effective observable range and generalization bounds).

---

## References

- Primary source (`bermejo2026quantum`): verified metadata staged in M2a `verified_entries.bib` pending M3 merge into [`bibliography/references.bib`](../../bibliography/references.bib) (DOI: `10.1103/8qt9-72ts`, `arXiv:2408.12739`).

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention (exact RHS decay base constant in `Theorem 1` / `Appendix A.3` explicitly flagged `[unverified quantitative constant ...]`).
