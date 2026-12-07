# Theoretical Frameworks

This directory covers **Core Focus Area 4** of [`AGENTS.md`](../../AGENTS.md) §1:

> Formal proofs, asymptotic scaling analyses, information-theoretic limits, and rigorous mathematical modeling using standard LaTeX notation.

---

## Conventions

- **Templates & Notation:** Start every note from [`templates/research-note.md`](../../templates/research-note.md) and follow [`NOTATION.md`](../../NOTATION.md).
- **Single-File vs. Multi-Part:** Begin each topic as `<topic-slug>.md`; promote to `<topic-slug>/index.md` with supporting derivation files only if the line of work grows multi-part.
- **Epistemic Discipline:** Prefix every claim with `[ESTABLISHED]`, `[DERIVED — UNVERIFIED]`, `[DERIVED — VERIFIED]`, `[CONJECTURE]`, or `[OPEN HYPOTHESIS]`. Register open conjectures in [`research/OPEN_QUESTIONS.md`](../OPEN_QUESTIONS.md).

---

## Index of Notes

| Note | Status | Primary Question | Blocker |
| :--- | :--- | :--- | :--- |
| [`concentration-generalization-trainability-tradeoff.md`](concentration-generalization-trainability-tradeoff.md) | `blocked` | Quantitative Concentration–Generalization–Trainability trade-off (`OQ-003`): unitary invariance of pre-measurement $I_2(X:Q)$, post-measurement/noisy collapse, vacuous generalization, and inverse-FIM/finite-shot bounds. | [`ESC-004`](../../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md) *(sub-anchor guard resolved via [`ESC-002`](../../escalations/resolved/ESC-002-raw-pdf-subanchor-audit.md) Option B)* |
| [`nonunital-noise-isa-shot-allocation.md`](nonunital-noise-isa-shot-allocation.md) | `draft` | Non-unital noise fixed-point floors vs. trailing $\mathcal{O}(\log n)$ Pauli propagation, ISA routing/depth amplification, and optimal finite-shot $(m, M_{\mathrm{shots}})$ Pareto frontiers (`OQ-008`, `OQ-009`). | `None` *(all original derivations `[DERIVED — UNVERIFIED]`)* |
