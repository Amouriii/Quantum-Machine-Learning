# Formal LaTeX Manuscripts

This directory contains LaTeX drafts, technical reports, and papers based on verified literature and repository research.

## Application drafts

| Draft | Research question | Evidence and proposed work |
| :--- | :--- | :--- |
| [Quantum neural networks for image classification](quantum-image-classification/main.tex) | `OQ-016` | Develops a finite-shot analysis and specifies MNIST and BreastMNIST comparisons of trainable patch circuits and classical baselines. |
| [Quantum computing for pharmaceutical electronic structure](quantum-pharmaceutical-computing/main.tex) | `OQ-017` | Studies projected quantum-classical crossover for conformer energies at matched solver error and success probability. Separates solver accuracy from the reliability of the resulting rankings. |

See the [open-question registry](../research/OPEN_QUESTIONS.md#application-priorities) for both research questions. To build either draft, run `tectonic main.tex` from its manuscript directory so the shared bibliography resolves.

## Foundational drafts

| Draft | Research question(s) | Scope and status |
| :--- | :--- | :--- |
| [Barren plateaus and predictive collapse](barren-plateaus/main.tex) | `OQ-003`, `OQ-011`–`OQ-014` | Draft manuscript pairing barren-plateau variance bounds with centered binary-readout bounds and simulation appendices (`ESC-003` open). |
| [The QML Concentration–Generalization–Trainability Trilemma (SoK)](qml-trilemma-sok/main.tex) | `OQ-001`–`OQ-015` | Draft SoK synthesizing the 30-paper core survey, cross-paper notation alignment, QESIM/coherent-memory audits (`OQ-008`, `OQ-010`), and open-question ledger. |

---

## Directory Structure

Organize each manuscript in its own subfolder:

```text
manuscripts/
├── README.md
└── <manuscript-slug>/
    ├── main.tex           # Root LaTeX document
    ├── macros.tex         # Optional macros aligned with NOTATION.md
    └── figures/           # Vector graphics / diagrams referenced by main.tex
```

---

## Authoring & Integrity Rules

1. **Verified Results Only (`AGENTS.md` §2):** Never present `[CONJECTURE]`, `[OPEN HYPOTHESIS]`, or `[DERIVED — UNVERIFIED]` claims as established theorems in a manuscript. Only promote derivations marked `[DERIVED — VERIFIED]` (or explicitly state open status inside a Remarks/Conjectures environment).
2. **Shared Bibliography (`AGENTS.md` §3):** Point `\bibliography{../../bibliography/references}` directly to [`bibliography/references.bib`](../bibliography/references.bib) rather than duplicating `.bib` files inside manuscript subfolders.
3. **Canonical Notation:** Keep all custom LaTeX macros in `macros.tex` consistent with [`NOTATION.md`](../NOTATION.md).
4. **Clean Version Control:** LaTeX auxiliary build files (`*.aux`, `*.bbl`, `*.log`, `*.pdf` if generated) should not be committed; see `.gitignore` at the repository root.
5. **Pre-Submission Gate:** Every manuscript update must pass the §5 checklist in [`AGENTS.md`](../AGENTS.md).
