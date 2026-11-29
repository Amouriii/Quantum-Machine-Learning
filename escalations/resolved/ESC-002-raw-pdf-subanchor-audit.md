---
id: ESC-002
category: citation-verification
status: resolved
affected_files:
  - "literature/reviews/qml-theoretical-bottlenecks-survey.md"
  - "research/frameworks/concentration-generalization-trainability-tradeoff.md"
opened: 2026-11-28
resolved: 2026-11-29
---

<!-- See escalations/README.md and AGENTS.md §4 for full escalation rules. -->

# ESC-002: Raw-PDF Sub-Anchor Audit for M4-Critical Verified Papers (`HTTP 403` Sandbox Guard)

## 1. Context

During Milestones M1 and M2, bibliographic metadata, DOIs, arXiv identifiers, and core theorem/section anchors for all 30 papers in [`bibliography/references.bib`](../../bibliography/references.bib) were verified via live `search_web` and web extracts (`nature.com`, `journals.aps.org`, `quantum-journal.org`, `pmc.ncbi.nlm.nih.gov`, `arxiv.org/abs/...`), and documented in `literature/notes/<citekey>.md`. However, outbound sandbox `curl` requests to download raw arXiv PDFs/TeX tarballs returned `HTTP 403`, leaving a bounded set of exact numeric prefactors, sequential internal equation numbers, and minor regime conditions tagged `[unverified ...]` / `[partially verified ...]` in the per-paper notes.

This ticket tracks those sub-anchor caveats ahead of Milestone M4's planned original theoretical investigation of `OQ-003` (`research/frameworks/concentration-generalization-trainability-tradeoff.md`) so that no uninspected equation number or constant prefactor is silently cited as `[ESTABLISHED]`.

---

## 2. The Issue

All 30 papers are bibliographically verified and properly reside in `bibliography/references.bib` (not `PENDING_VERIFICATION.md`). However, among the M4-critical papers supporting `OQ-003` (*Concentration–Generalization–Trainability Trade-off*), the following exact sub-anchors remain uninspected at the raw-PDF level:

- **`ragone2024lie`:** Sequential equation numbers for `Proposition 1`, `Theorems 1–3`, and `Corollaries 1–2`; exact threshold constant $b$ in `Corollary 1`; exact $\epsilon$-norm and spectral-gap constants in `Theorem 2` *(note: `Eqs. (1), (2), (6), (7)`, `Theorem 1` exact variance formula, and `Theorem 2` contraction symbol $\mathcal{A}^{(t)}$ ARE verified)*.
- **`fontana2024characterizing`:** `Lemma 2.5`; exact Killing-to-Frobenius / $I_\phi, I_{\mathrm{Ad}}$ prefactor and exact exponent distinction in `Theorems 2.8–2.9`; sequential equation numbers *(asymptotic $1/\dim(\mathfrak{g}_j)$ scaling and zero center contribution ARE verified)*.
- **`cerezo2025does`:** Sequential equation numbers across `Sections II–IV` and `Appendices A–C`, plus exact fixed unitary $U_n$ and observable construction in `Appendix B` *(`Section II` hierarchy $\mathsf{CSIM} \subseteq \mathsf{QESIM} \subseteq \mathsf{QSIM}$, `Section IV` subspace factorization, and `Appendix A.1–A.8` taxonomy ARE verified)*.
- **`thanasilp2024exponential`:** `Theorem 1` general $G_n(\varepsilon_{\mathbb{U}_{\mathbf{x}}})$ RHS; `Theorem 2` admissible $s$-range ($s \in (0,2]$ vs. $s \ge 1$) and proof constant; `Theorem 3` (`Eqs. (31)–(34)`) $q^L$ vs. $q^{2L}$ exponent and prefactors; `Propositions 2–4` and `Corollaries 1–2` *(`Definition 1`, `Eqs. (3)–(4)`, `(17)–(19)`, `(27)–(28)`, `Proposition 1`, `Theorem 1` $2$-design variance, and `Theorem 2` bound form ARE verified)*.
- **`sweke2025potential`:** Closed-form $M_{\mathrm{RFF}}$ and $m_0$ expressions in `Theorem 1` / `Appendix B Theorem 2`; `Lemma 1` $w_0$ scaling convention ($1$ vs. $1/\sqrt{2}$); `Lemma 4` wording; equation numbers beyond `Eq. (23)` *(`Definition 1`, `Eq. (23)`, `Definition 2`, `Lemma 2`, `Theorem 1` asymptotic form, and `Lemma 3` lower bound ARE verified)*.
- **`goh2025lie`:** `Definition 4` trace inner-product sign convention; equation numbers beyond `Eq. (1)` *(`Definitions 1–3, 5–6`, `Eq. (1)`, `Results 1–4`, `Theorems 1–2`, `Corollaries 1–2` ARE verified)*.
- **`angrisani2025classically` & `angrisani2026simulating`:** `Theorem 3` vs. `Theorem 4` numbering split and `Theorem 29` exponents (`angrisani2025classically`); `Proposition 1` normalization convention on $O$, `Lemma 2` constants, and `Theorems 4–5` constants (`angrisani2026simulating`).
- **`kairon2026equivalence`:** Internal equation numbers inside `Definitions 3–4`, `Lemmas 1–2`, and `Appendix A.2` *(`Definitions 1–2`, `Eqs. (1)–(4), (9)`, `Lemmas 1–2` structural bounds, and `Theorem 1` ARE verified)*.
- **`wang2025tight` (preprint):** Exact additive numeric constants in `Theorem 1` and `Appendix B` Rademacher denominator (`1/\sqrt{M}` vs. `1/M` snippet rendering) *(asymptotic scaling and PTM orthogonality ARE verified)*.
- **`kwon2026universal`:** Exact numeric prefactors, Lambert-$W_0$ expressions, regularity hypotheses, and `Theorem 3` vs. `Theorem 4` split *(`Theorems 1–2` inverse-FIM scaling ARE verified)*.
- **`rodriguezgrasa2026pac` (preprint):** Exact closed-form expressions across `Theorems 1–5` and confirmation that `PM` in `Appendix A.2` denotes exclusively "Process Matrix" *(structural KL + PM/PTM framework across `Theorems 1–5` ARE verified)*.

*(Note: Milestone M3 deliverables [`literature/reviews/qml-theoretical-bottlenecks-survey.md`](../../literature/reviews/qml-theoretical-bottlenecks-survey.md) and [`research/OPEN_QUESTIONS.md`](../../research/OPEN_QUESTIONS.md) are **not** blocked by this ticket because they strictly cite verified structural/asymptotic anchors only and enforce the §7 M4 Proof Guard.)*

---

## 3. What Was Tried

1. Attempted raw PDF/LaTeX retrieval on `arxiv.org` in M1/M2 (blocked by sandbox `HTTP 403`).
2. Cross-verified core theorem statements, equations, and metadata via `search_web` against publisher HTML (`nature.com`, `journals.aps.org`, `quantum-journal.org`) and PubMed Central (`pmc.ncbi.nlm.nih.gov`) where available, explicitly tagging all uninspected sub-anchors inside each `literature/notes/<citekey>.md`.
3. Added a **Primary-Text Sub-Anchor Audit Guard for M4** table in [`literature/reviews/qml-theoretical-bottlenecks-survey.md`](../../literature/reviews/qml-theoretical-bottlenecks-survey.md) §7 separating verified `[ESTABLISHED]` anchors from uninspected constants.

---

## 4. Proposed Options / Questions

1. **Option A (Human Raw-PDF Audit Before Exact-Constant Proofs):** A human maintainer supplies or inspects the local PDFs/TeX sources for the 11 M4-critical papers above to confirm exact prefactors, equation numbers, and boundary conditions prior to M4 derivation.
2. **Option B (Proceed in M4 Using Verified Structural/Asymptotic Anchors Only — Non-Blocking):** M4 authors `research/frameworks/concentration-generalization-trainability-tradeoff.md` citing **only** the verified structural/asymptotic theorems and explicitly verified equations (e.g., `ragone2024lie` `Theorem 1`, `larocca2025barren` `Box 3, Eq. (5)`, `kairon2026equivalence` `Theorem 1` & `Eqs. (4), (9)`, `thanasilp2024exponential` `Definition 1` & `Theorem 2`, `banchi2021generalization` `Sections II–IV`, `wang2025tight` `Theorem 1` asymptotic scaling, `kwon2026universal` `Theorems 1–2` inverse-FIM scaling), deriving all exact constants cleanly from first principles inside the M4 note as `[DERIVED — UNVERIFIED]`.
3. **Specific Questions:**
   - Does the human maintainer approve **Option B** for Milestone M4, or would you prefer to provide raw PDFs for **Option A** first?

---

## 5. Human Resolution

- **Decision:** Approved **Option B** (2026-11-29). Proceed into M4 (`research/frameworks/concentration-generalization-trainability-tradeoff.md`) citing **only** verified structural/asymptotic anchors as `[ESTABLISHED]`, and derive all exact constants cleanly from first principles inside the M4 note tagged `[DERIVED — UNVERIFIED]`.
- **Action Taken:** Recorded resolution, updated `status: resolved`, archived ticket in `escalations/resolved/`, and updated cross-links.
- **Resolved Date:** `2026-11-29`
