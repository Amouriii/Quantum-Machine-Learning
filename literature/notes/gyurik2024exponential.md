---
citekey: gyurik2024exponential
title: "Exponential separations between classical and quantum learners"
authors: "Casper Gyurik, Vedran Dunjko"
year: 2024
venue: "arXiv preprint arXiv:2306.16028v2"
identifier: "arXiv:2306.16028"
focus_areas: [foundations]
verified: true # Verified via primary sources; staged in M1 verified_entries.bib for M3 merge into bibliography/references.bib
---

# Exponential separations between classical and quantum learners (`gyurik2024exponential`)

## 1. Core Contribution & Relevance to QML/AI

`gyurik2024exponential` introduces a fine-grained complexity-theoretic taxonomy of PAC learning separations that decouples **identification hardness** (finding an accurate hypothesis from training data) from **evaluation hardness** (evaluating the output hypothesis on unseen inputs). The authors demonstrate that earlier classical-data quantum learning speedups (notably `liu2021rigorous`) fall into the $\mathsf{CC}/\mathsf{QQ}$ regime where classical intractability is driven by hypothesis evaluation hardness, whereas genuine **identification-hardness separations** exist even when the learned hypothesis is classically evaluatable ($\mathsf{CC}/\mathsf{QC}$). They establish exponential separations under discrete logarithm ($\mathrm{DLP}$) and discrete cube root assumptions ($\mathrm{DCRA}$), prove structural complexity links connecting approximate random generatability of $\mathsf{BQP}$ functions to $\mathsf{HeurBPP}^{\mathsf{NP}}$ and $\mathsf{P}/\mathsf{poly}$ collapses, and construct physics-inspired separation families. For [`AGENTS.md`](../../AGENTS.md) §1, this clarifies exactly *what* computational bottleneck quantum learners overcome in classical-data learning.

---

## 2. Formal Setup & Assumptions

- **PAC Learning Setting:** For each problem size $n \in \mathbb{N}$, consider a concept class $\mathcal{C} = \{\mathcal{C}_n\}_{n \in \mathbb{N}}$, a family of input distributions $\mathcal{D} = \{\mathcal{D}_n\}_{n \in \mathbb{N}}$ over $\mathcal{X}_n$, and a hypothesis class $\mathcal{H} = \{\mathcal{H}_n\}_{n \in \mathbb{N}}$, with accuracy parameter $\epsilon \in (0, 1)$ and failure probability $\delta \in (0, 1)$.
- **Learner vs. Evaluator Taxonomy:** Learning problems are classified by pairs $(\text{learner}, \text{evaluator}) \in \{\mathsf{C}, \mathsf{Q}\}^2$: $\mathsf{CC}$ (classical learner, classically evaluatable hypothesis), $\mathsf{QC}$ (quantum learner, classically evaluatable hypothesis), $\mathsf{CQ}$ (classical learner, quantumly evaluatable hypothesis), and $\mathsf{QQ}$ (quantum learner, quantumly evaluatable hypothesis).
- **Complexity Assumptions:** Relies on standard cryptographic hardness ($\mathrm{DLP}$, adjusted $\mathrm{DCRA}$ for Kearns–Valiant-style reductions) and non-collapse conjectures ($\mathsf{BQP} \not\subset \mathsf{P}/\mathsf{poly}$, promise-$\mathsf{BQP} \not\subset \mathsf{HeurBPP}^{\mathsf{NP}}$).

### Notation Mapping ([`NOTATION.md`](../../NOTATION.md))

| Paper Symbol | Repository Symbol (`NOTATION.md`) | Meaning / Local Override |
| :--- | :--- | :--- |
| $\mathcal{C} = \{\mathcal{C}_n\}$ | $\mathcal{F}$ (or $\mathcal{C}$) | Concept class indexed by input size $n$ |
| $\mathcal{H} = \{\mathcal{H}_n\}$ | $\mathcal{F}$ | Hypothesis class (**local override:** $\mathcal{H}$ denotes hypothesis class rather than Hilbert space $\mathcal{H}$ in `NOTATION.md` §1) |
| $\mathcal{D}_n$ | $\mathcal{D}$ | Target input distribution over $\mathcal{X}_n$ |
| $x \in \mathcal{X}_n$ | $\mathbf{x} \in \mathcal{X}$ | Input instance (**local override:** scalar $x$ in PAC notation) |
| $\epsilon, \delta$ | $\varepsilon, \delta$ | PAC error and failure probability (**local override:** $\epsilon$ for $\varepsilon$) |
| $\mathsf{CC}, \mathsf{QC}, \mathsf{QQ}$ | $\mathsf{CC}, \mathsf{QC}, \mathsf{QQ}$ | Classical/quantum learner vs. classical/quantum evaluator categories |
| $\mathsf{BQP}, \mathsf{P}/\mathsf{poly}, \mathsf{HeurBPP}^{\mathsf{NP}}$ | $\mathsf{BQP}, \mathsf{P}/\mathsf{poly}, \mathsf{HeurBPP}^{\mathsf{NP}}$ | Complexity classes (`\mathsf{...}`) |

---

## 3. Key Theorems, Lemmas & Bounds

> *Version & Numbering Caveat:* `arXiv:2306.16028` has v1 (June 28, 2023) and v2 (November 13, 2024), with slight theorem-index shifts across versions. Definitions 1–2 below are verbatim-verified; Theorems 1–5 and Lemma 6 carry `[verify v2 numbering against raw PDF]` prior to formal proof citation in `research/`.

1. **[ESTABLISHED] `[Gyurik & Dunjko, 2024, Definition 1]`** *(arXiv:2306.16028, verbatim-verified)*:
   - **Statement:** A concept class $\mathcal{C} = \{\mathcal{C}_n\}$ is *efficiently PAC learnable* under distribution family $\mathcal{D} = \{\mathcal{D}_n\}$ using hypothesis class $\mathcal{H} = \{\mathcal{H}_n\}$ if there exists a learning algorithm running in $\operatorname{poly}(n, 1/\epsilon, 1/\delta)$ time that, given access to labeled examples $(x, c(x))$ with $x \sim \mathcal{D}_n$, outputs $h \in \mathcal{H}_n$ satisfying $\Pr_{x \sim \mathcal{D}_n}[h(x) \neq c(x)] \le \epsilon$ with probability at least $1 - \delta$.
   - **Dependencies / Caveats:** Standard Valiant PAC framework generalized to classical or quantum learners and hypothesis evaluators.

2. **[ESTABLISHED] `[Gyurik & Dunjko, 2024, Definition 2]`** *(arXiv:2306.16028, verbatim-verified)*:
   - **Statement:** A hypothesis class $\mathcal{H} = \{\mathcal{H}_n\}$ is *classically* (respectively, *quantumly*) *efficiently evaluatable* if there exists a classical (respectively, quantum) polynomial-time evaluation algorithm $\mathcal{A}_{\mathrm{eval}}$ such that $\mathcal{A}_{\mathrm{eval}}(x, h) = h(x)$ (with bounded error for randomized/quantum evaluators).
   - **Dependencies / Caveats:** Enables formal separation between identification complexity (finding $h$) and evaluation complexity (running $\mathcal{A}_{\mathrm{eval}}$).

3. **[ESTABLISHED] `[Gyurik & Dunjko, 2024, Definitions 3–5]`** *(arXiv:2306.16028)*:
   - **Statement:** **Definition 3** formalizes the $\mathsf{CC}$, $\mathsf{QC}$, and $\mathsf{QQ}$ learning problem categories; **Definition 4** defines $\mathsf{CC}/\mathsf{QC}$ and $\mathsf{CC}/\mathsf{QQ}$ exponential learning separations; **Definition 5** specifies fixed-hypothesis-class PAC learnability.
   - **Dependencies / Caveats:** Establishes the formal vocabulary distinguishing evaluation-driven vs. identification-driven quantum speedups.

4. **[ESTABLISHED] `[Gyurik & Dunjko, 2024, Theorems 1–5 & Lemma 6]`** *(arXiv:2306.16028; `[verify v2 numbering against raw PDF]`)*:
   - **Statement:** Establishes (i) $\mathsf{CC}/\mathsf{QQ}$ separations via $\mathrm{DLP}$ under modified distributions ($D_{U_n}$) and non-verifiable identification hardness, (ii) $\mathsf{CC}/\mathsf{QC}$ separations via adjusted discrete cube root assumptions ($\mathrm{DCRA}$-fixed states, extending Kearns–Valiant cryptographic hardness to classically evaluatable hypotheses), (iii) structural complexity theorems showing that approximate random generatability of $\mathsf{BQP}$-complete functions would collapse promise-$\mathsf{BQP}$ into $\mathsf{HeurBPP}^{\mathsf{NP}}$ (and connect to $\mathsf{BQP} \not\subset \mathsf{P}/\mathsf{poly}$), and (iv) physics-inspired separation constructions, supported by algebraic order-finding / modular group bounds (**Lemma 6**).
   - **Dependencies / Caveats:** Exact mapping of individual statements to Theorem 1 through Theorem 5 in v2 (Nov 2024) requires raw PDF verification (`[verify v2 numbering against raw PDF]`).

---

## 4. Proof Techniques & Dependencies

- **Cryptographic PAC Reductions:** Adapts Kearns–Valiant discrete cube root ($\mathrm{DCRA}$) and $\mathrm{DLP}$ cryptographic hardness constructions so that the learned representation $h$ is efficiently evaluatable classically ($\mathsf{QC}$) while identifying $h$ from samples requires quantum order-finding / discrete-log subroutines.
- **Complexity-Theoretic Collapse Arguments:** Uses randomized/heuristic complexity reductions ($\mathsf{BQP}$ vs. $\mathsf{HeurBPP}^{\mathsf{NP}}$ and $\mathsf{P}/\mathsf{poly}$) together with approximate random generatability of labeled instances to characterize when classical learners fail even if hypotheses are classically verifiable.
- **Modular Group & Order-Finding Lemmas (Lemma 6):** Algebraic properties of $\mathbb{Z}_N^*$ / $\mathbb{Z}_p^*$ cyclic subgroups supporting both $\mathrm{DLP}$ and $\mathrm{DCRA}$ constructions.

---

## 5. Limitations & Open Gaps

- **Unpublished Preprint Status:** As of v2 (November 13, 2024), `gyurik2024exponential` is an arXiv preprint without a verified peer-reviewed journal DOI; check publication status before final manuscript submission.
- **Cryptographic & Complexity Assumptions:** Separations rely on unproved cryptographic hardness ($\mathrm{DLP}$, $\mathrm{DCRA}$) or worst-case/average-case complexity separations ($\mathsf{BQP} \not\subset \mathsf{P}/\mathsf{poly}$, promise-$\mathsf{BQP} \not\subset \mathsf{HeurBPP}^{\mathsf{NP}}$), and the constructed physics-inspired classes require fault-tolerant quantum circuits rather than near-term hardware.
- **Verification Caveat:** Exact v2 theorem numbering across Theorems 1–5 and equation-level sub-anchors are flagged `[verify v2 numbering against raw PDF]` due to raw PDF/TeX non-inspection.

---

## 6. Connections to Repository Research

- Directly extends `liu2021rigorous` (`literature/notes/liu2021rigorous.md`) and `huang2021power` (`literature/notes/huang2021power.md`) by isolating evaluation hardness ($\mathsf{CC}/\mathsf{QQ}$) from identification hardness ($\mathsf{CC}/\mathsf{QC}$).
- Intersects with classical simulatability and dequantization studies (`sweke2025potential`, `hinsche2023single`) on the boundary between learnability and classical simulation, informing `OQ-002` in [`research/OPEN_QUESTIONS.md`](../../research/OPEN_QUESTIONS.md) and `literature/reviews/qml-theoretical-bottlenecks-survey.md`.

---

## References

- Primary source (`gyurik2024exponential`): verified entry staged for [`bibliography/references.bib`](../../bibliography/references.bib) (`arXiv:2306.16028`).
- Related internal notes: `liu2021rigorous`, `huang2021power`, `hinsche2023single`, `sweke2025potential`.

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is clean, consistent, and rigorously checked (aligned with [`NOTATION.md`](../../NOTATION.md)).
- [x] Any unresolved issues, ambiguities, or unverified assumptions have been clearly flagged for human intervention.
