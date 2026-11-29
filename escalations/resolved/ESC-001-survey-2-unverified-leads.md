---
id: ESC-001
category: citation-verification
status: resolved
affected_files:
  - "bibliography/PENDING_VERIFICATION.md"
  - "literature/reviews/qml-theoretical-bottlenecks-survey.md"
opened: 2026-11-28
resolved: 2026-11-29
---

<!-- See escalations/README.md and AGENTS.md §4 for full escalation rules. -->

# ESC-001: Unverified and Withdrawn Survey 2 (§1.3) Candidate Leads (`PV-001`–`PV-004`)

## 1. Context

During Milestone M3 bibliography consolidation and live web verification of four candidate 2026 leads surfaced in Survey 2 (§1.3), each candidate was checked against primary academic repositories (`arxiv.org`, `doi.org`, IEEE, Springer, Nature) to determine eligibility for inclusion in [`bibliography/references.bib`](../../bibliography/references.bib) and synthesis in [`literature/reviews/qml-theoretical-bottlenecks-survey.md`](../../literature/reviews/qml-theoretical-bottlenecks-survey.md) (see [`AGENTS.md`](../../AGENTS.md) §§3–4 and [`bibliography/README.md`](../../bibliography/README.md)).

---

## 2. The Issue

None of the four candidate leads passed the repository's primary-source verification bar for canonical citation, and two exhibit disqualifying status or title integrity defects:

1. **`PV-001` (Verbatim Title Not Found / Title Ambiguity):** Survey 2 §1.3 Lead 1 reported *"Double Descent in Parameterized Quantum Circuits"* (Aug 2026). Live search found **no** paper with that verbatim title on `arxiv.org`, `doi.org`, IEEE, Springer, or Nature. The closest primary match for the topic and August 2026 timeframe is `arXiv:2607.21409` (*"Cautious optimism for deep parameterized quantum circuits"*, Marie Kempkes, Elies Gil-Fuster, Carlos Bravo-Prieto, Aroosa Ijaz, Alissa Wilms, Jens Eisert, Evert van Nieuwenburg, and Vedran Dunjko; `v1` Jul 23, 2026, `v2` Aug 5, 2026), alongside distinct related preprints (`arXiv:2610.06581` on QELMs; `arXiv:2501.10077` on quantum kernel ridge regression).
2. **`PV-002` (Uninspected Preprint Without Peer-Reviewed DOI or Literature Note):** *"Experimental evidence of generalization in quantum machine learning in small-data regime"* (Leena Anthony, Artemiy Burov, Nicolas Piro, Matteo Dal Peraro, Clément Javerzac; `arXiv:2609.24666` `[quant-ph]`, submitted Sep 21, 2026, Zenodo mirror) exists as an arXiv preprint but lacks a peer-reviewed journal DOI, raw-PDF inspection, and a verified `literature/notes/` analysis.
3. **`PV-003` (CRITICAL — Withdrawn Preprint):** *"Overcoming Barren Plateaus in Variational Quantum Circuits using a Two-Step Least Squares Approach"* (Francis Boabang and Samuel Asante Gyamerah; `arXiv:2601.18060` `[quant-ph]`, `v1` submitted Jan 26, 2026) was **withdrawn for revision in June 2026** on `arxiv.org`. It cannot be treated as valid or citable without re-submission and independent re-verification.
4. **`PV-004` (Uninspected Preprint Without Peer-Reviewed DOI or Literature Note):** *"Illustration of Barren Plateaus in Quantum Computing"* (Gerhard Stenzel, Tobias Rohe, Michael Kölle, Leo Sünkel, Jonas Stein, Claudia Linnhoff-Popien; `arXiv:2602.16558` `[quant-ph]`, submitted Feb 18, 2026) exists as an arXiv preprint on parameter sharing and deceptive gradients, but lacks a peer-reviewed journal DOI, raw-PDF inspection, and a verified `literature/notes/` analysis.

Per [`AGENTS.md`](../../AGENTS.md) §3.3 and [`bibliography/README.md`](../../bibliography/README.md), none of `PV-001`–`PV-004` may be added to `bibliography/references.bib` or cited as `[ESTABLISHED]`.

---

## 3. What Was Tried

Live `search_web` queries were executed on 2026-11-28 across `arxiv.org`, `doi.org`, IEEE, Springer, and Nature:
- **Lead 1:** `"Double Descent in Parameterized Quantum Circuits"`; `"Double Descent in Parameterized Quantum Circuits" OR ("Double Descent" "Parameterized Quantum Circuits" 2026)` (`arxiv.org`); `"Double Descent in Parameterized Quantum Circuits" site:arxiv.org OR site:doi.org OR site:ieee.org OR site:springer.com OR site:nature.com`; `"2607.21409" "Marie Kempkes"`; `"2607.21409" "Kempkes" "Dunjko" "Eisert" date OR July OR August 2026`.
- **Lead 2:** `"Experimental evidence of generalization in quantum machine learning" "small-data" OR "small data"`; `"2609.24666" OR "Experimental evidence of generalization in quantum machine learning in small-data regime"` (`arxiv.org`); `"2609.24666" "Leena Anthony" "Artemiy Burov" "Nicolas Piro"`; `"2609.24666" "Javerzac" "Dal Peraro" September 2026 quant-ph`.
- **Lead 3:** `"Overcoming Barren Plateaus in Variational Quantum Circuits using a Two-Step Least Squares Approach"`; `"Overcoming Barren Plateaus in Variational Quantum Circuits using a Two-Step Least Squares Approach" Boabang Gyamerah` (`arxiv.org`); `"2601.18060" "Boabang" "Gyamerah" "Two-Step Least Squares"`; `"2601.18060" January 2026 quant-ph "Boabang"`.
- **Lead 4:** `"Illustration of Barren Plateaus in Quantum Computing" OR ("Barren Plateaus" "parameter sharing" "2026" arxiv)`; `"2602.16558" "Illustration of Barren Plateaus in Quantum Computing"` (`arxiv.org`).
- Quarantined all four entries in [`bibliography/PENDING_VERIFICATION.md`](../../bibliography/PENDING_VERIFICATION.md) (`PV-001`–`PV-004`) and flagged them as excluded from `[ESTABLISHED]` claims in [`literature/reviews/qml-theoretical-bottlenecks-survey.md`](../../literature/reviews/qml-theoretical-bottlenecks-survey.md) §7.

---

## 4. Proposed Options / Questions

1. **Option A (Exclude from M4 Scope — Recommended):** Keep `PV-001`–`PV-004` quarantined in `bibliography/PENDING_VERIFICATION.md` (and permanently reject/archive `PV-003` unless a revised arXiv version is posted and vetted) while grounding Milestone M3 and Milestone M4 strictly on the 30 fully verified papers in `bibliography/references.bib`.
2. **Option B (Verify & Promote Selected Preprints):** Have a human maintainer inspect the raw PDFs of `arXiv:2607.21409` (`PV-001`), `arXiv:2609.24666` (`PV-002`), and `arXiv:2602.16558` (`PV-004`), authorize creation of corresponding `literature/notes/<citekey>.md` files, and promote verified `@misc` entries to `bibliography/references.bib`.
3. **Specific Questions:**
   - Should `PV-003` (`arXiv:2601.18060`) remain permanently excluded due to its June 2026 withdrawal?
   - For `PV-001`, was `arXiv:2607.21409` (Kempkes et al., 2026) the intended reference, and should `PV-001`, `PV-002`, or `PV-004` be investigated in a post-M4 literature pass (e.g., supporting `OQ-004` / `OQ-007`)?

---

## 5. Human Resolution

- **Decision:** Approved **Option A** (2026-11-29). Keep `PV-001`–`PV-004` quarantined in `bibliography/PENDING_VERIFICATION.md` (permanently excluding withdrawn `PV-003`, `arXiv:2601.18060`) and ground M3/M4 strictly on the 30 verified papers in `bibliography/references.bib`.
- **Action Taken:** Recorded resolution, updated `status: resolved`, archived ticket in `escalations/resolved/`, and updated cross-links.
- **Resolved Date:** `2026-11-29`
