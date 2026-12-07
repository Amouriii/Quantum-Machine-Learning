# Publication-Ready Research Proposals in Quantum Machine Learning

**Prepared:** 2026-12-03  
**Scope:** Five stress-tested, repo-grounded research proposals advancing theoretical and empirical Quantum Machine Learning (QML) for AI ([`AGENTS.md`](../AGENTS.md) §1), synthesized from the repository's verified literature corpus, research derivations, open-question registry, escalations, simulation suite, and working manuscript.  
**Epistemic, Notation & Citation Policy:** All `[ESTABLISHED]`, `[DERIVED — UNVERIFIED]`, `[CONJECTURE]`, and `[OPEN HYPOTHESIS]` labels follow [`AGENTS.md`](../AGENTS.md) §2 and [`NOTATION.md`](../NOTATION.md). Unless explicitly stated otherwise (e.g., `bits` in `banchi2021generalization`), all entropies $H$, mutual informations $I$, and Rényi divergences $D_2$ use natural logarithms ($\ln$, measured in **nats**), while circuit depth logarithms $\log_2 n$ use base $2$. Cross-document references distinguish `Tradeoff` ([`concentration-generalization-trainability-tradeoff.md`](../research/frameworks/concentration-generalization-trainability-tradeoff.md), **`status: blocked`** under [`ESC-004`](../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md)) from `Manuscript` ([`manuscripts/barren-plateaus/`](../manuscripts/barren-plateaus/), **open blocker [`ESC-003`](../escalations/ESC-003-barren-plateau-manuscript-assumptions.md)** with original derivations marked `pending maintainer verification`). Citations are restricted strictly to the 41 verified entries in [`bibliography/references.bib`](../bibliography/references.bib); quarantined 2026 leads (`PV-001`–`PV-004`, including withdrawn `PV-003`) in [`bibliography/PENDING_VERIFICATION.md`](../bibliography/PENDING_VERIFICATION.md) are excluded; missing experiments, unverified sub-anchors, and unbuilt classical baselines are explicitly tagged **`[Required Work]`**; and any external reference outside `references.bib` is marked `[CITATION NEEDED]`.

---

## Executive Repository Audit (Phase 1 Summary)

A read-only audit of the codebase establishes five grounded pillars and current blockers:

1. **Literature Corpus & Survey Infrastructure:**
   - [`bibliography/references.bib`](../bibliography/references.bib) holds **41 unique verified entries** (`30` core papers with per-paper literature notes in [`literature/notes/`](../literature/notes/) plus `11` barren-plateau/information-theory manuscript references).
   - [`literature/reviews/qml-theoretical-bottlenecks-survey.md`](../literature/reviews/qml-theoretical-bottlenecks-survey.md) synthesizes all 30 surveyed works across Foundations (6), Variational Models (6), Learning Primitives (12), and Frameworks (6), while quarantining `PV-001`–`PV-004` ([`ESC-001`](../escalations/resolved/ESC-001-survey-2-unverified-leads.md)) and guarding uninspected raw-PDF equation numbers ([`ESC-002`](../escalations/resolved/ESC-002-raw-pdf-subanchor-audit.md)).
2. **Theoretical Research & Active Escalations:**
   - [`research/frameworks/concentration-generalization-trainability-tradeoff.md`](../research/frameworks/concentration-generalization-trainability-tradeoff.md) investigates `OQ-003` (`Tradeoff Lemma 1`, `Tradeoff Proposition 2`, and narrowed binary-readout `Tradeoff Theorems 3–5`, plus `OQ-009` and `OQ-010`). Its frontmatter status remains **`blocked`** under [`ESC-004`](../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md) pending maintainer verification of the narrowed binary-readout revisions.
   - [`research/OPEN_QUESTIONS.md`](../research/OPEN_QUESTIONS.md) registers **`OQ-001`–`OQ-012`** (`OQ-003` is `blocked`; the remaining 11 are `open`).
3. **Working Manuscript:**
   - [`manuscripts/barren-plateaus/`](../manuscripts/barren-plateaus/) (`main.tex`, `discussion.tex`, `macros.tex`, `main.pdf`) separates parameter-shift gradient resolution from finite-shot binary-POVM predictive information (`Manuscript Lemma 1`, `Definition 2`, `Propositions 3, 5, 6, 7`, `Corollary 4`, `Theorems 8–9`, `Corollary 10`, with original derivations marked `pending maintainer verification`), `41` `\cite` calls (`17` unique verified keys, zero missing keys), and open blocker [`ESC-003`](../escalations/ESC-003-barren-plateau-manuscript-assumptions.md).
4. **Executable Simulation & Qiskit/Hardware Verification Stack:**
   - [`simulations/concentration-generalization-tradeoff/`](../simulations/concentration-generalization-tradeoff/) provides `run.py` (`69` top-level functions across statevector/density-matrix batched NumPy/SciPy solvers, prefix-cached parameter-shift Adam, Qiskit 2.6.2 `Statevector`/`SparsePauliOp`/`StatevectorSampler`, and `openqasm3` export), `run_hardware.py` (Primitives V2 `StatevectorSampler`, `GenericBackendV2` `BasicSimulator`, offline `ibm --dry-run` ISA transpilation), `test_sim.py` (`15` passing pytest verification checks), and [`README.md`](../simulations/concentration-generalization-tradeoff/README.md).
   - **Experimental Setup & Metric Definitions (`run.py`):** Data inputs $\mathbf{x} \sim \operatorname{Unif}[-\pi,\pi]^n$ use product encoding $V(\mathbf{x}) = \bigotimes_{j=0}^{n-1} R_Y(x_j)|0\rangle^{\otimes n}$. `ModelA_polyDLA` ($\mathfrak{so}(2n)$, $p_A = (2n-1)L_{\mathrm{depth}}$ parameters) alternates $R_Z$ and nearest-neighbor $R_{XX}$ gates; `ModelB_HEA` ($\mathfrak{su}(2^n)$, $p_B = 2n L_{\mathrm{depth}}$ parameters) alternates $R_Y, R_Z$ rotations with brickwall+ring $\mathrm{CZ}$ entanglers. In Exp 4, models train for $12$ minibatch-$4$ Adam steps (`lr=0.25` for Model A at $L_{\mathrm{depth}}=3$; `lr=0.08` for Model B at $L_{\mathrm{depth}}=\min(2n,8)$) on $y(\mathbf{x}) = \operatorname{sign}(\cos x_0 - \sin x_0 \sin x_1)$ ($m_{\mathrm{test}}=400$, `M_shots` shots per circuit evaluation); `gen_gap` denotes $|R - \hat{R}_S|$ under scaled squared loss $(f_{\boldsymbol{\theta}}(\mathbf{x}) - y)^2/4$, `det_threshold_acc` is infinite-shot $\operatorname{sign}(f_{\boldsymbol{\theta}})$ test accuracy, `povm_acc` is expected single-shot randomized binary-POVM accuracy, and `delta_util_povm` is $\Delta_{\mathrm{util}} = \max\{0, R_{\mathrm{const}} - \Pr[\hat{Y}_{\boldsymbol{\theta}} \ne Y]\}$.
   - **Logged Empirical Observations (`seed = 42`, `numpy 2.5.4`, nats):**
     - *Exp 1 (`concentration_vs_depth_n.csv`, $L_{\mathrm{depth}}=12$):* `ModelA_polyDLA` ($Z_0$) maintains `var_grad_mid` $\in \{0.05835, 0.06755, 0.06168\}$ for $n \in \{4,6,8\}$, while `ModelB_HEA` decays from $0.03009 \to 0.006531 \to 0.001802$ ($Z^{\otimes n}$) and $2.024\times 10^{-3} \to 1.205\times 10^{-4} \to 5.094\times 10^{-6}$ ($\Pi_0$).
     - *Exp 2 (`mutual_info_and_noise.csv`, $n=6, L_{\mathrm{depth}}=6, |\mathcal{X}|=16$ inputs, $\ln 16 = 2.7726$ nats max):* Pre-measurement $I_2^{\mathrm{coll}}(X:Q) = 2.52911$ nats is invariant under noiseless `ModelA_polyDLA` and `ModelB_HEA` ($p_{\mathrm{dep}} = 0$), collapsing under depolarizing noise ($p_{\mathrm{dep}} = 0.30$) to $0.008489$ (`ModelA`) and $0.004876$ (`ModelB`). Meanwhile post-measurement $I(X;\hat{Y}_{\boldsymbol{\theta}})$ is $0.06160$ (`ModelA`, $Z_0$), $0.04436$ (`ModelB`, $Z_0$), and $0.004573$ nats (`ModelB`, $Z^{\otimes 6}$) at $p_{\mathrm{dep}}=0$, falling at $p_{\mathrm{dep}}=0.30$ to $4.806\times 10^{-5}$ (`ModelA`, $Z_0$), $3.603\times 10^{-4}$ (`ModelB`, $Z_0$), and $3.117\times 10^{-11}$ nats (`ModelB`, $Z^{\otimes 6}$)—notably, `ModelA` ($Z_0$) degrades further than `ModelB` ($Z_0$) under noisy layers because each $R_{XX}$ gate touches two qubits per layer.
     - *Exp 3 (`fisher_and_shot_snr.csv`, $M_{\mathrm{shots}}=1000$):* On `ModelB_HEA` ($Z^{\otimes n}$, $n=4,6,8$), middle-layer pure-state QFIM (`qfi_mid`) grows $0.9053 \to 0.9650 \to 0.9895$, yet binary-POVM inverse mean CFIM (`inv_mean_cfi_mid`) surges $47.64 \to 123.77 \to 484.47$ (vs. $6.60 \to 12.31 \to 18.42$ on `ModelA_polyDLA` $Z_0$), while `ModelB` ($Z^{\otimes n}$) empirical SNR drops $42.37 \to 16.86 \to 4.42$ ($0.425$ at $M_{\mathrm{shots}}=100, n=8$).
     - *Exp 4 (`generalization_tradeoff.csv`, $m_{\mathrm{test}}=400$, seed `42`):* At $(n=8, m=64, M_{\mathrm{shots}}=100)$, `ModelA_polyDLA` ($Z_0$, $L_{\mathrm{depth}}=3$) reaches `det_threshold_acc = 97.75%`, `povm_acc = 74.51%`, `gen_gap = 0.00614`, $I = 0.1662$ nats vs. `ModelB_HEA` ($Z^{\otimes 8}$, $L_{\mathrm{depth}}=8$) at `det_threshold_acc = 50.75%`, `povm_acc = 50.07%`, `gen_gap = 0.01036`, $I = 0.00220$ nats (best constant `50.25%`). At $(n=6, m=16, M_{\mathrm{shots}}=10)$, `ModelB_HEA` ($Z^{\otimes 6}$, $L_{\mathrm{depth}}=8$) reaches `train_det_acc = 87.50%` alongside chance test generalization (`det_threshold_acc = 54.50%`, `gen_gap = 0.05317`, `povm_acc = 50.33%`, `delta_util_povm = 0.0`), vs. $(n=6, m=128, M_{\mathrm{shots}}=1000)$ where both collapse (`train_det_acc = 56.25%`, `det_threshold_acc = 49.00%`, `gen_gap = 0.01753`, `povm_acc = 49.93%`).
     - *Qiskit / ISA Verification (`n=4, depth=3, seed=42`):* Statevector agreement $\le 1.76\times 10^{-16}$, OpenQASM 3.0 round-trip error $\le 1.51\times 10^{-15}$, Loschmidt-echo overlap diff $\le 6.59\times 10^{-17}$. `run_hardware.py` exports `8` ISA circuits (`4096` shots/circuit = `32,768` total shot budget) onto `GenericBackendV2(n=4)`, revealing an ISA gate-count inversion: `ModelA_polyDLA` compiles to `isa_depth = 50`, `18` `cx` gates ($R_{XX}$ decomposition; Loschmidt QFI `0.9812` statevector / `0.9780` fake vs. exact `0.9775`) vs. `ModelB_HEA` at `isa_depth = 44`, `12` `cx` gates ($\mathrm{CZ}$ native; QFI `1.0`).
5. **Cross-Cutting Readiness Gaps (`[Required Work]` across repo):**
   - No classical ML or classical-surrogate baselines (`logistic regression`, `MLP`, `RFF`, `g-sim`, `Pauli propagation`) are implemented yet in `simulations/`.
   - `Model A` vs. `Model B` in `run.py` confound ansatz DLA ($\mathfrak{so}(2n)$ vs. $\mathfrak{su}(2^n)$), observable ($Z_0$ vs. $Z^{\otimes n}$), depth ($3$ vs. $8$ in Exp 4), and Adam learning rate (`0.25` vs. `0.08`).
   - `run_hardware.py` executes only `noiseless_statevector`, `noiseless_basic_simulator_isa` (`qiskit-aer` absent from `.venv`), and `dry_run_no_execution` (`qiskit-ibm-runtime` absent); all empirical sweeps use single seed `42` (`README.md` §5 notes NumPy `2.4.6` vs. `2.5.4` RNG offset) and $n \le 8$.

---

## Two-Stage Ideation & Filtering Lineage (Phase 2A → Phase 2B)

### Phase 2A — Unfiltered Candidate Pool (`creative-thinking-for-research`)

Applying four creative engines to the Phase 1 audit surfaced 12 non-incremental candidate angles:

1. **Problem Reformulation:** *(C1)* Recast barren plateaus from an optimization-only obstacle into a dual training-vs.-readout information bottleneck coupling `Manuscript` and `OQ-003`; *(C2)* Reframe generalization bounds around vacuous constant-predictor collapse vs. sample-size scaling in `banchi2021generalization`; *(C3)* Reframe Exp 3's diverging `qfi_mid` vs. collapsing `cfi_mid` as measurement-basis blindness rather than state degeneracy.
2. **Constraint Manipulation:** *(C4)* Turn the `GenericBackendV2` ISA compilation inversion (`18 cx` for poly-DLA `Model A` vs. `12 cx` for HEA `Model B`) into a hardware-noise crossover study (`OQ-009`); *(C5)* Exploit fixed shot-budget constraints around `Tradeoff Theorem 4(1)`'s Fisher rank cap $\min(p, m)$ and `Tradeoff Theorem 5(2)`'s near-boundary margin $r_{\boldsymbol{\theta}}$; *(C6)* Parameterize observable support $k_{\mathrm{supp}}(n)$ in shallow `cerezo2021cost` circuits to map the mesoscopic frontier (`OQ-011`).
3. **Combinatorial Creativity (Bisociation):** *(C7)* Cross Exp 4's $m=16$ `Model B` memorization trace (`87.50%` train vs. `54.50%` test) with `kwon2026universal` inverse-FIM spectra and `gilfuster2024understanding` (`OQ-004`); *(C8)* Pair `angrisani2025classically`/`rudolph2026pauli` weight-truncated Pauli propagation with correlated Adam training trajectories in `run.py` (`OQ-005`); *(C9)* Pair `dankert2009exact` additive vs. multiplicative approximate $2$-design metrics with light-cone bounds (`OQ-012`).
4. **Negation & Inversion / Adjacent Possible:** *(C10)* Negate passive fixed-budget assumptions via sample-vs.-shot and adaptive readout comparisons; *(C11)* Synthesize `survey.md` + `OQ-001`–`OQ-012` into a formal impossibility/escape taxonomy (`SoK`); *(C12)* Build an executable 2-copy Bell/SWAP experiment testing `huang2022quantum` coherent-memory advantage inside $\mathsf{QESIM}$ (`OQ-008`).

### Phase 2B — Convergence & De-Duplication (`brainstorming-research-ideas`)

Applying the **Problem-First** filter, **Tension & Contradiction Hunting**, **Failure Analysis**, and **The Simplicity Test**:
- **Consolidated into 5 distinct publications:** `(C1, C2)` merged into **Proposal 1**; `(C6, C9)` merged into **Proposal 2**; `(C3, C7, C8)` merged into **Proposal 3**; `(C4, C5, C10)` consolidated into **Proposal 4**; and `(C11, C12)` paired into **Proposal 5**.
- **Rejected as QML hype:** Ad-hoc ansatz-swapping on standard vision/tabular datasets without structural inductive bias (violating `huang2021power`, `kubler2021inductive`, and `OQ-006`).

---

## Proposal 1: When Concentration Kills Prediction, Not Just Training — Finite-Shot Information Bottlenecks and Deconfounded Readout Diagnostics in Variational Quantum Models

- **Narrative Summary (`ml-paper-writing`):**
  - *The What:* Once open `ESC-003` and `ESC-004` proof blockers are ratified, we establish finite-shot utility, passive detection, and parameter-shift gradient-resolution bounds under normalized output concentration (`[DERIVED — UNVERIFIED]` pending review), paired with a deconfounded multi-seed empirical audit showing how exponential-DLA circuits lose readout mutual information ($I \to 0$) while displaying small train–test risk gaps.
  - *The Why:* Across $n=4..8$ qubits, `ModelB_HEA` loses gradient variance, collapses binary-POVM CFIM while pure-state QFIM stays $\approx 1$, and produces tiny `gen_gap` ($0.01036$ at $n=8$) at near-chance accuracy (`50.07%` single-shot vs. `50.25%` constant baseline).
  - *The So What:* Demonstrates rigorously that escaping gradient barren plateaus or reporting small generalization gaps cannot validate a quantum classifier unless normalized readout mutual information and matched classical baselines are reported alongside gradient scaling.

### 1. Working Title & Ideation Mode
- **Title:** *When Concentration Kills Prediction, Not Just Training: Finite-Shot Information Bottlenecks, Vacuous Generalization, and Deconfounded Readout Diagnostics in Variational Quantum Models*
- **Ideation Mode:** **Problem-First** — *Problem Reformulation* (`creative-thinking-for-research` F2) + *Failure Analysis* (`brainstorming-research-ideas` F6).

### 2. Target Format & Venue Tier
- **Format:** Peer-Reviewed Journal Article (Theoretical Analysis + Rigorous Empirical Negative Result).
- **Target Venues:** *PRX Quantum* (APS) or *npj Quantum Information* (Nature Portfolio).

### 3. Research Problem & Falsifiable Hypothesis
- **Research Problem:** Barren-plateau analyses emphasize training-step gradient concentration (`mcclean2018barren`, `cerezo2021cost`, `ragone2024lie`), whereas uniform generalization bounds (`caro2021encoding`, `caro2022generalization`, `wang2025tight`) depend on gate counts or $\|O\|_\infty$ independently of concentration. Practitioners can therefore mistake tiny empirical–population risk gaps for learning success even after outputs have collapsed to input-independent constants (`banchi2021generalization`, `thanasilp2024exponential`, `OQ-003`).
- **Falsifiable Hypothesis:**
  1. *(Analytical — `[DERIVED — UNVERIFIED]`, gated on [`ESC-003`](../escalations/ESC-003-barren-plateau-manuscript-assumptions.md) and [`ESC-004`](../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md)):* Under normalized binary-POVM measurement $M_\pm = \frac{1}{2}(I_n \pm O/B_O)$ with $B_O = \|O\|_\infty$ (measured in **nats**), exponential normalized variance decay $v_n/B_n^2 \le A b^{-n}$ forces single-shot excess utility $\Delta_{\mathrm{util}} \le \sqrt{v_{\boldsymbol{\theta}}}/(2 B_O)$ (`Tradeoff Theorem 3–5`) and $M_n$-shot mutual information $I(\mathbf{X}:\widehat{Y}^{M_n}) \le 2 A M_n b^{-n/2}$ toward zero at fixed large $n$ (`Manuscript Corollary 10`), via hypotheses strictly separate from parameter-shift gradient resolution.
  2. *(Empirical — falsifiable via deconfounded $2\times 2\times 2$ sweep):* Holding observable ($Z_0$ vs. $Z^{\otimes n}$), depth ($3$ vs. $8$), and ansatz ($\mathfrak{so}(2n)$ vs. $\mathfrak{su}(2^n)$) independent across $\ge 10$ seeds at $n \in \{4,6,8,10,12\}$, global $Z^{\otimes n}$ readouts and deep $\mathfrak{su}(2^n)$ circuits fail to outperform the constant baseline (`delta_util_povm` $\le 0.02$) and underperform tuned classical baselines on `povm_acc`/`det_threshold_acc`; conversely, **falsification occurs** if any random-init global-$Z^{\otimes n}$ configuration achieves $> 0.05$ nats readout MI at $n=12, L_{\mathrm{depth}}=8$ or if `Model A` ($Z_0$) loses its apparent advantage once depth and Adam learning rate are matched against `Model B` ($Z_0$, $L_{\mathrm{depth}}=3$).

### 4. Novelty & Differentiation Delta
- Unifies `mcclean2018barren` / `ragone2024lie` / `wang2021noise` / `larocca2025barren` gradient concentration with finite-shot binary-POVM information limits (`vanerven2014renyi`, `nielsen2010quantum`) and non-uniform generalization diagnostics (`banchi2021generalization`, `rodriguezgrasa2026pac`, `wang2025tight`).
- Closes the **diluted-POVM loophole** ($B \ge \|O\|_\infty \implies B_O = \|O\|_\infty$, surfaced in [`ESC-003`](../escalations/ESC-003-barren-plateau-manuscript-assumptions.md)), separates pre-measurement unitary invariance (`Tradeoff Lemma 1`) from post-measurement collapse (`Tradeoff Proposition 2`), and exposes pure-state QFIM preservation vs. binary-POVM CFIM collapse (`fisher_and_shot_snr.csv`).

### 5. Repo Leverage
- [`manuscripts/barren-plateaus/`](../manuscripts/barren-plateaus/) (`main.tex`, `discussion.tex`, `macros.tex`, `main.pdf`).
- [`research/frameworks/concentration-generalization-trainability-tradeoff.md`](../research/frameworks/concentration-generalization-trainability-tradeoff.md) (`status: blocked`, [`ESC-004`](../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md)) and [`escalations/ESC-003-barren-plateau-manuscript-assumptions.md`](../escalations/ESC-003-barren-plateau-manuscript-assumptions.md).
- [`simulations/concentration-generalization-tradeoff/`](../simulations/concentration-generalization-tradeoff/) (`run.py`, `test_sim.py`, `README.md`, `results/*.csv`, `summary_metrics.json`, `qiskit_verification.json`).

### 6. Proposed Methodology & Experimental Plan
- **Theoretical Closure (`[Required Work]`):**
  1. Resolve [`ESC-003`](../escalations/ESC-003-barren-plateau-manuscript-assumptions.md): pin $B_n = \|O_n\|_\infty$, rewrite `Manuscript Corollary 10` with fixed large-$n$ failure probability (or explicit summable Borel–Cantelli union bound) and $M_n$ sequence indexing, declare the $D_{\mathrm{TV}} = V/2$ factor-of-2 convention relative to `vanerven2014renyi` Theorem 31 (in nats), define $\Delta_{\mathrm{acc}}$ and $|\mathcal{Y}|$, and complete maintainer verification of `Prop 3, Cor 4, Prop 7, Thms 8–9, Cor 10`.
  2. Ratify the narrowed binary-readout `Tradeoff Theorems 3–5` under [`ESC-004`](../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md) and complete direct raw-PDF verification of pre-2022 equation anchors (`wang2021noise` `Eqs. (7)–(8), (11)–(12)` $\sqrt{n}$ vs. $n^{-1/2}$ check, `banchi2021generalization` `Eq. (12)`, `ragone2024lie` `Eqs. (5), (8)–(9)`).
- **Deconfounded Empirical Protocol (`[Required Work]`):**
  - Run a full **$2 \times 2 \times 2$ factorial ablation** contrasting `{ModelA_polyDLA, ModelB_HEA}` $\times$ $\{Z_0, Z^{\otimes n}\}$ across depths $L_{\mathrm{depth}} \in \{3, 8\}$ and qubit counts $n \in \{4, 6, 8, 10, 12\}$ ($\ge 10$ seeds under one pinned NumPy version; cross-validated LR grid over `lr in {0.05, 0.08, 0.15, 0.25}` to remove the Exp 4 `0.25` vs. `0.08` learning-rate confound).
  - Add multi-shot parity/majority-vote evaluation ($M_{\mathrm{shots}} \in \{1, 10, 100, 1000\}$) checking Theorem 8–9 tightness cleanly in nats.
- **Fair Classical & Surrogate Baselines (`[Required Work]`):**
  - Match Fourier access directly against $V(\mathbf{x}) = \bigotimes_j R_Y(x_j)|0\rangle^{\otimes n}$: (i) regularized **logistic regression** on the exact degree-1 and degree-2 trigonometric basis $\{\cos x_j, \sin x_j, \cos x_i \sin x_j, \sin x_i \sin x_j\}$ (matched against `Model A` parameter count $p_A$ and `Model B` $p_B$ via feature sub-selection or L2 penalty), (ii) **RFF** (`sweke2025potential`, feature count $D = p_B$, bandwidth $\gamma$ and regularization $\lambda$ tuned by 5-fold CV), (iii) exact **$\mathfrak{g}$-sim** (`goh2025lie` for `Model A`), (iv) **weight-$k$ Pauli propagation** (`angrisani2025classically`, $k=4$ for `Model B`), and (v) **2-layer MLP** matched strictly to parameter budgets $p_A$ and $p_B$ with tuned Adam LR and L2 weight decay (`[CITATION NEEDED]` if citing standard scikit-learn/PyTorch implementations).
- **Metrics & Statistics:** Mean $\pm$ 95% bootstrap CI across seeds for `var_grad_mid`, `cfi_mid`, `qfi_mid`, `inv_mean_cfi_mid`, `i_shannon_post_nats`, `delta_util_povm`, `povm_acc`, `det_threshold_acc`, `gen_gap`, and constant baseline $R_{\mathrm{const}}$.

### 7. Assumption Audit & Risk Mitigation (`idea-refine`)
- **Must Be True (Dealbreakers):**
  1. *`ESC-003` and narrowed `ESC-004` proofs pass independent maintainer verification.* **Mitigation / Kill-Test:** Complete proof audit and raw-PDF anchor verification in Milestone 1 before running $n \le 12$ sweeps; fall back to theorem-level anchors (`ESC-002`) if an internal equation number differs.
  2. *Multi-seed trends survive beyond seed 42 and $n=8$ (`numpy` RNG sensitivity noted in `README.md` §5).* **Mitigation / Kill-Test:** Pin one NumPy version across $\ge 10$ seeds; if `Model B` + $Z_0$ at $L_{\mathrm{depth}}=3$ generalizes competitively, refine conclusions to pinpoint global observables and deep scrambling as the drivers rather than ansatz family alone.
- **Should Be True (Important):**
  - At $n=10, 12$, `Model B` ($Z^{\otimes n}$) concentration tightens faster than inverse sample noise while classical baselines match or exceed `Model A` ($Z_0$).
- **Explicitly Not Doing (Out of Scope):**
  - Proposing novel ansatz optimization heuristics, claiming asymptotic proof from $n \le 12$ numerics, or fault-tolerant cryptographic separations (`liu2021rigorous`, `gyurik2024exponential`).

### 8. MVP Readiness Assessment
- **Current Readiness:** **60%** (working manuscript, `tradeoff.md` narrowed draft, and verified `n=4..8` single-seed Qiskit/NumPy code exist; `ESC-003`/`ESC-004` closure, raw-PDF check, multi-seed deconfounded sweep, and classical baselines remain `[Required Work]`).
- **`[Required Work]` Checklist to Submission:**
  1. Close [`ESC-003`](../escalations/ESC-003-barren-plateau-manuscript-assumptions.md) and ratify [`ESC-004`](../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md).
  2. Audit raw PDFs for `wang2021noise`, `banchi2021generalization` `Eq. (12)`, `ragone2024lie` `Eqs. (5), (8)–(9)`, `mcclean2018barren`, `cerezo2021cost`, and `schuld2019evaluating`.
  3. Implement the $2\times 2\times 2$ deconfounded $n \in \{4..12\}$ multi-seed ablation + 5 classical/surrogate baselines (`logistic`, `RFF`, `g-sim`, `PP`, `MLP`).
  4. Compile verified LaTeX manuscript cleanly (`main.tex`).

---

## Proposal 2: The Mesoscopic Support Frontier and Approximate $2$-Design Phase Diagram — Jointly Bounding Trainability, Readout Information, and Classical Simulability

- **Narrative Summary (`ml-paper-writing`):**
  - *The What:* Resolves [`OQ-011`](../research/OPEN_QUESTIONS.md) and [`OQ-012`](../research/OPEN_QUESTIONS.md) jointly with [`OQ-003`](../research/OPEN_QUESTIONS.md) by deriving support-indexed bounds $k_{\mathrm{supp}}(n)$ on gradient variance and binary-POVM mutual information under additive vs. multiplicative approximate $2$-design block errors, verified numerically on 1D vs. 2D brickwork circuits.
  - *The Why:* `cerezo2021cost` proves $\mathcal{O}(1)$-local trainability (light-cone simulable) vs. $n$-global exponential concentration, leaving open whether intermediate support $k_{\mathrm{supp}}(n) = \Theta(\log_2 n)$ on 2D lattices or scattered qubits resists classical simulation while retaining gradient and prediction signal, and what approximate block tolerance preserves both regimes.
  - *The So What:* Provides a sharp falsifiable phase diagram separating classically tractable shallow circuits, useless concentrated readouts, and any surviving mesoscopic quantum window.

### 1. Working Title & Ideation Mode
- **Title:** *The Mesoscopic Support Frontier and Approximate $2$-Design Phase Diagram: Jointly Bounding Trainability, Readout Information, and Classical Simulability in Shallow Layered Quantum Circuits*
- **Ideation Mode:** **Problem-First** — *Tension Hunting* (`brainstorming-research-ideas` F3) + *Abstraction Ladder (Move UP)* (`creative-thinking-for-research` F6).

### 2. Target Format & Venue Tier
- **Format:** Peer-Reviewed Theoretical Paper (Theory + Targeted Numerical Verification).
- **Target Venues:** *Quantum* or *NeurIPS / ICML* (Theory Track) / *PRX Quantum*.

### 3. Research Problem & Falsifiable Hypothesis
- **Research Problem:** Shallow layered barren-plateau bounds (`cerezo2021cost`) analyze exact local $2$-design blocks at fixed locality or global support, leaving [`OQ-011`](../research/OPEN_QUESTIONS.md) and [`OQ-012`](../research/OPEN_QUESTIONS.md) unresolved—particularly when coupled to finite-shot readout mutual information (`OQ-003`, `Manuscript Theorems 8–9`, pending `ESC-003` verification) and classical Pauli-propagation / tensor-contraction boundaries (`cerezo2025does`, `angrisani2025classically`, `bermejo2026quantum`).
- **Falsifiable Hypothesis:**
  1. *(`OQ-011` + `OQ-003` — `[OPEN HYPOTHESIS]`):* For depth-$L_{\mathrm{depth}} = 2\lceil\log_2 n\rceil$ alternating $2$-qubit brickwork circuits with data encoding $V(\mathbf{x}) = \bigotimes_{j=0}^{n-1} R_Y(x_j)|0\rangle^{\otimes n}$ ($\mathbf{x} \sim \operatorname{Unif}[-\pi,\pi]^n$) and unit-norm Pauli product observables $O = \bigotimes_{i \in S} Z_i$ of support $|S| = k_{\mathrm{supp}}(n)$: if $k_{\mathrm{supp}}(n) = \Theta(\log_2 n)$, then gradient variance and normalized binary-POVM $I(X;\hat{Y}_{\boldsymbol{\theta}})$ stay $\Omega(1/\operatorname{poly}(n))$, while exact backward light-cone width splits sharply between $\mathcal{O}(\log_2 n)$ (1D contiguous, $\operatorname{poly}(n)$ exact contraction) vs. $n^{\Omega(1)}$ / $2^{\Theta((\log_2 n)^2)}$ (1D strided or 2D lattice). **Pre-registered Falsification Criterion:** On locally scrambling brickwork layers, if weight-truncated Pauli propagation (`angrisani2025classically`) with target MSE $\le 0.05$ requires strictly sub-exponential path counts scaling slower than exact light-cone state contraction at $n \in \{8, 12, 16\}$ across *all* 2D and scattered $\Theta(\log_2 n)$ observables, the hypothesis of a classical-simulation-resistant mesoscopic window is refuted in favor of complete surrogate coverage.
  2. *(`OQ-012` + `dankert2009exact` — `[CONJECTURE]`):* Across $B_{\mathrm{cone}}$ light-cone blocks, preserving inverse-polynomial local gradient lower bounds tolerates additive $2$-design diamond-norm error $\varepsilon_{\mathrm{add}} = \mathcal{O}(1/(B_{\mathrm{cone}}\operatorname{poly}(n)))$, whereas preserving both global exponential gradient concentration and readout MI collapse (`ESC-003`) requires $\varepsilon_{\mathrm{add}} = 2^{-\Omega(n)}$ on observable-adjacent blocks; by contrast, multiplicative error $\varepsilon_{\mathrm{rel}} = \mathcal{O}(1/B_{\mathrm{cone}})$ preserves both upper and lower scalings simultaneously.

### 4. Novelty & Differentiation Delta
- Unifies `cerezo2021cost` light-cone bounds, `dankert2009exact` additive vs. multiplicative $2$-design metrics, `ragone2024lie` moment contraction $\mathcal{A}^{(2)}$, `angrisani2025classically` Pauli-weight truncation, `bermejo2026quantum` bodyness decay ($p_O^{(k)}$), and `Tradeoff Theorem 3–5` readout bounds (gated on `ESC-004`).
- Separates 1D contiguous supports (trivially inside light-cone $\mathsf{CSIM}$, `cerezo2025does` App. A) from 2D / scattered mesoscopic supports where Pauli propagation and tensor contraction diverge.

### 5. Repo Leverage
- [`research/OPEN_QUESTIONS.md`](../research/OPEN_QUESTIONS.md) (`OQ-003`, `OQ-011`, `OQ-012`) and [`manuscripts/barren-plateaus/discussion.tex`](../manuscripts/barren-plateaus/discussion.tex) §7 (lines 101–118).
- [`literature/notes/cerezo2025does.md`](../literature/notes/cerezo2025does.md), [`angrisani2025classically.md`](../literature/notes/angrisani2025classically.md), [`bermejo2026quantum.md`](../literature/notes/bermejo2026quantum.md), [`ragone2024lie.md`](../literature/notes/ragone2024lie.md), [`larocca2025barren.md`](../literature/notes/larocca2025barren.md).
- [`bibliography/references.bib`](../bibliography/references.bib) (`cerezo2021cost`, `dankert2009exact`).
- [`simulations/concentration-generalization-tradeoff/run.py`](../simulations/concentration-generalization-tradeoff/run.py) (`expectation_sv_batch`, `parameter_shift_grad_component`, `classical_post_mi_nats`).

### 6. Proposed Methodology & Experimental Plan
- **Theoretical Derivations (`[Required Work]`):**
  1. Derive support-indexed bounds for $\operatorname{Var}_{\boldsymbol{\theta}}[\partial_j f_{\boldsymbol{\theta}}(\mathbf{x})]$ and $v_{\boldsymbol{\theta}}$ over 1D/2D light cones as functions of $k_{\mathrm{supp}}(n)$ (`OQ-011`).
  2. Propagate $\varepsilon_{\mathrm{add}}$ ($\|\Phi_{\mathrm{block}} - \Phi_{\mathrm{Haar}}^{(2)}\|_\diamond$) and $\varepsilon_{\mathrm{rel}}$ (`dankert2009exact`) through light-cone trees (`OQ-012`), separating interior blocks damped by $\mathcal{A}^{(2)}$ from final observable-adjacent blocks.
- **Locked Numerical Experiments (`[Required Work]`):**
  - *`OQ-011` Sweep:* Alternating Haar-random $SU(4)$ brickwork at $L_{\mathrm{depth}} = 2\lceil\log_2 n\rceil$ for $n \in \{8, 12, 16\}$ across 1D contiguous, 1D evenly strided, and $3\times 4$ / $4\times 4$ 2D grid topologies, sweeping $k_{\mathrm{supp}} \in \{1, 2, \lceil\log_2 n\rceil, n/2, n\}$ with $\mathbf{x} \sim \operatorname{Unif}[-\pi,\pi]^n$ and encoding $V(\mathbf{x})$ to measure both `var_grad_mid` and $I(X;\hat{Y}_{\boldsymbol{\theta}})$.
  - *`OQ-012` Verification Sweep:* Interpolate $2$-qubit block distributions between $\varepsilon$-imperfect shallow sub-circuits ($1$–$4$ single-qubit Euler rotations + $1$ $\mathrm{CX}$) and exact $SU(4)$ $2$-designs at $n \in \{6, 8, 10\}$, computing explicit $2$-design frame-potential / moment-operator error $\varepsilon_{\mathrm{add}}$ and $\varepsilon_{\mathrm{rel}}$ on final vs. interior layers and verifying the asymmetry threshold between global upper-bound collapse and local lower-bound survival.
- **Fair Classical & Surrogate Baselines (`[Required Work]`):**
  - Custom exact backward light-cone NumPy `einsum` contraction (no unverified external solver dependency) vs. weight-truncated Pauli propagation (`angrisani2025classically`, `rudolph2026pauli`) matched at additive MSE $\le 0.05$, plus `RFF` (`sweke2025potential`) and matched-parameter `MLP` (`[CITATION NEEDED]`) baselines for downstream $I(X;\hat{Y}_{\boldsymbol{\theta}})$ classification tasks.

### 7. Assumption Audit & Risk Mitigation (`idea-refine`)
- **Must Be True (Dealbreakers):**
  1. *Light-cone recursion yields a nontrivial gap between $k_{\mathrm{supp}}=1$ and $k_{\mathrm{supp}}=n$ rather than collapsing to trivial $\pm 1$ bounds.* **Mitigation / Kill-Test:** Test Weingarten moment eigenvalues numerically on $n=6, 8$ blocks before scaling analytical proofs.
  2. *`ESC-003` / `ESC-004` readout hypotheses hold consistently when importing variance bounds into $I(X;\hat{Y}_{\boldsymbol{\theta}})$.* **Mitigation / Kill-Test:** Gate `OQ-003` coupling theorems explicitly on normalized $B_O = \|O\|_\infty = 1$ Pauli observables.
- **Should Be True (Important):**
  - Final-layer imperfect blocks adjacent to $O$ dominate additive error sensitivity relative to early interior blocks damped by $\mathcal{A}^{(2)}$.
- **Explicitly Not Doing (Out of Scope):**
  - Warm-start training dynamics (`OQ-007`), non-unital noise channels (`OQ-009`), or real-QPU runs.

### 8. MVP Readiness Assessment
- **Current Readiness:** **25%** (`OQ-011`, `OQ-012` formulated; core literature notes verified; analytical derivations and 2D/strided/approximate-block sweeps unbuilt).
- **`[Required Work]` Checklist to Submission:**
  1. Derive support-indexed theorem (`OQ-011`) and additive-vs.-multiplicative block tolerance theorem (`OQ-012`) in `research/variational-models/`.
  2. Audit raw PDFs of `cerezo2021cost` and `dankert2009exact` for exact theorem/normalization definitions.
  3. Implement 1D/2D `L_depth = 2*ceil(log2 n)` simulation + frame-potential $\varepsilon_{\mathrm{add}}/\varepsilon_{\mathrm{rel}}$ block interpolator (`n=6..16`).
  4. Benchmark exact light-cone `einsum` contraction, weight-$k$ Pauli propagation (`MSE <= 0.05`), and `RFF`/`MLP` baselines across all topologies.

---

## Proposal 3: Beyond Barren-Plateau Counting — A Spectral Fisher–Information Benchmark Separating Benign Generalization, Memorization, and Vacuous Collapse Against Classical Surrogates

- **Narrative Summary (`ml-paper-writing`):**
  - *The What:* Builds an operational three-axis benchmark combining **full-matrix CFIM/QFIM eigenspectra**, **post-measurement $I(X;\hat{Y}_{\boldsymbol{\theta}})$**, and **trajectory-tracked classical surrogates (`g-sim`, `RFF`, `Pauli propagation`)** to distinguish true quantum generalization from random-label memorization (`OQ-004`) and barren-plateau collapse while auditing surrogate validity along training (`OQ-005`).
  - *The Why:* Exp 4 (`generalization_tradeoff.csv`) already exposes both traps: at $(n=6, m=16, M_{\mathrm{shots}}=10)$, `ModelB_HEA` memorizes training labels (`train_det_acc = 87.50%`) with near-chance test accuracy (`det_threshold_acc = 54.50%`, `gen_gap = 0.05317`, `povm_acc = 50.33%`), whereas at $(n=8, m=64)$ it shows `gen_gap = 0.01036` at chance accuracy (`50.07%`), and in Exp 3 `qfi_mid` reaches $0.9895$ even as `cfi_mid` vanishes.
  - *The So What:* Delivers a concrete empirical testbed for `OQ-004` and `OQ-005` catching trivial memorization, vacuous generalization, and classically simulable training trajectories.

### 1. Working Title & Ideation Mode
- **Title:** *Beyond Barren-Plateau Counting: A Spectral Fisher–Information Benchmark Separating Benign Generalization, Random-Label Memorization, and Vacuous Collapse Against Classical Surrogates*
- **Ideation Mode:** **Problem-First** — *Combinatorial Creativity / Bisociation* (`creative-thinking-for-research` F1) + *Failure Analysis* (`brainstorming-research-ideas` F6).

### 2. Target Format & Venue Tier
- **Format:** Rigorous Empirical Benchmark & Diagnostic Methodology Paper.
- **Target Venues:** *ICML / NeurIPS* (Datasets & Benchmarks / ML & Quantum) or *Quantum Machine Intelligence* (Springer).

### 3. Research Problem & Falsifiable Hypothesis
- **Research Problem:** Uniform QML bounds (`caro2022generalization`, `wang2025tight`) cannot separate structured learning from random-label memorization (`gilfuster2024understanding`, [`OQ-004`](../research/OPEN_QUESTIONS.md)), scalar diagonal Fisher checks (`inv_mean_cfi_mid` in `run.py`) overlook full-matrix spectral rank, and random-init Pauli-propagation theorems (`angrisani2025classically`) remain untested along correlated gradient-descent trajectories (`OQ-005`).
- **Falsifiable Hypothesis:**
  1. *(`OQ-004` — Spectral Separation at Matched Training Fit):* Across `ModelA_polyDLA` ($L_{\mathrm{depth}}=4$), `ModelB_HEA` ($L_{\mathrm{depth}}=4$), and a 3-layer data-reuploading PQC (`jerbi2023quantum`, $L_{\mathrm{depth}}=3$) at $n \in \{4,6,8\}$, checkpoints trained to $\ge 90\%$ training accuracy satisfy a **pre-registered discriminator criterion** ($\text{ROC-AUC} \ge 0.85$ separating benign generalization from $100\%$ random-label memorization) using normalized CFIM effective rank $r_{\mathrm{eff}}(\hat{\mathcal{I}}_1) := \frac{(\sum_k \lambda_k)^2}{p \sum_k \lambda_k^2}$, truncated condition ratio $\lambda_1/\lambda_{r}$ (at spectral threshold $\lambda_r \ge 10^{-6}\lambda_1$), and extraction ratio $\operatorname{Tr}[\hat{\mathcal{I}}_1]/\operatorname{Tr}[\mathcal{I}_Q]$ paired with test $I(X;\hat{Y}_{\boldsymbol{\theta}})$. If CFIM spectra fail to exceed `0.85` ROC-AUC on loss-matched runs, `OQ-004`'s standalone Fisher-spectrum separation hypothesis is falsified (and logged as a negative result alongside `rodriguezgrasa2026pac` PTM norms for comparison).
  2. *(`OQ-005` — Trajectory Surrogate Drift):* Tracking weight-truncated Pauli propagation (`angrisani2025classically`, `rudolph2026pauli`, $k \in \{2,3,4\}$) across Adam training steps reveals monotonic growth in unpropagated high-weight norm and prediction error $|\hat{f}_{\mathrm{PP}}^{(k)}(\mathbf{x}) - f_{\boldsymbol{\theta}_t}(\mathbf{x})| > 0.10$ as inter-layer parameter correlations form in `Model B` and data-reuploading circuits—falsified if weight-$4$ PP remains within $\le 0.05$ RMSE throughout training on non-trivial re-uploading models.

### 4. Novelty & Differentiation Delta
- Operationalizes `gilfuster2024understanding`, `kwon2026universal`, `wang2025tight`, `rodriguezgrasa2026pac`, `goh2025lie`, `sweke2025potential`, and `angrisani2025classically` / `rudolph2026pauli` into one reproducible diagnostic suite.
- Explicitly upgrades `run.py`'s scalar diagonal `cfi_mid`/`qfi_mid` and fixed single-task Exp 4 into full $p \times p$ spectral FIM audits across three contrasting regimes plus checkpoint-level surrogate tracking.

### 5. Repo Leverage
- [`simulations/concentration-generalization-tradeoff/results/generalization_tradeoff.csv`](../simulations/concentration-generalization-tradeoff/results/generalization_tradeoff.csv) (`n=6, m=16, M_shots=10` overfitting `train_det_acc=87.50%` vs. `det_threshold_acc=54.50%`, `gen_gap=0.05317` vs. `n=6, m=128, M_shots=1000` collapse).
- [`simulations/concentration-generalization-tradeoff/results/fisher_and_shot_snr.csv`](../simulations/concentration-generalization-tradeoff/results/fisher_and_shot_snr.csv) and [`run.py`](../simulations/concentration-generalization-tradeoff/run.py) (`_train_finite_shot_adam`, `_prefix_cached_param_shift`, `classical_post_mi_nats`).
- [`literature/notes/gilfuster2024understanding.md`](../literature/notes/gilfuster2024understanding.md), [`kwon2026universal.md`](../literature/notes/kwon2026universal.md), [`rodriguezgrasa2026pac.md`](../literature/notes/rodriguezgrasa2026pac.md), [`wang2025tight.md`](../literature/notes/wang2025tight.md), [`jerbi2023quantum.md`](../literature/notes/jerbi2023quantum.md), [`sweke2025potential.md`](../literature/notes/sweke2025potential.md), [`goh2025lie.md`](../literature/notes/goh2025lie.md), [`angrisani2025classically.md`](../literature/notes/angrisani2025classically.md), [`rudolph2026pauli.md`](../literature/notes/rudolph2026pauli.md).
- [`research/OPEN_QUESTIONS.md`](../research/OPEN_QUESTIONS.md) (`OQ-004`, `OQ-005`, `OQ-003`).

### 6. Proposed Methodology & Experimental Plan
- **Locked Benchmark Tasks & Circuits (`[Required Work]`):**
  - *Circuits:* `ModelA_polyDLA` ($L_{\mathrm{depth}}=4$), `ModelB_HEA` ($L_{\mathrm{depth}}=4$), and a $3$-layer hardware-efficient data-reuploading circuit (`schuld2021effect`, `jerbi2023quantum`, interleaving $V(\mathbf{x}) = \bigotimes_j R_Y(x_j)$ before each variational layer) at $n \in \{4,6,8\}$, $M_{\mathrm{shots}} \in \{100, \infty\}$ during $50$-step Adam training.
  - *Task 1 (Fourier Structured):* Existing `run.py` trigonometric sign rule $y(\mathbf{x}) = \operatorname{sign}(\cos x_0 - \sin x_0 \sin x_1)$.
  - *Task 2 (Random-Label Memorization, `gilfuster2024understanding`):* Identical embeddings $\mathbf{x} \sim \operatorname{Unif}[-\pi,\pi]^n$ (logging embedding Gram matrix $W_{ij} = |\langle\psi(\mathbf{x}_i)|\psi(\mathbf{x}_j)\rangle|^2$ minimum eigenvalue) with i.i.d. Rademacher labels $y_i \in \{\pm 1\}$ ($100\%$ noise) vs. $50\%$ flip noise across $m \in \{16, 32, 64, 128\}$.
  - *Task 3 (Non-Trigonometric Quadratic Manifold):* Spherical radial threshold $y(\mathbf{x}) = \operatorname{sign}(\|\mathbf{x}\|_2^2 - n\pi^2/3)$ on $[-\pi,\pi]^n$, testing multi-layer re-uploading expressivity beyond single-frequency $\cos/\sin$ rules.
- **Diagnostics & Surrogates (`[Required Work]`):**
  - Full $p\times p$ empirical CFIM $\hat{\mathcal{I}}_1(\boldsymbol{\theta})$ and pure-state QFIM $\mathcal{I}_Q(\boldsymbol{\theta})$ at initial, mid-training, and final checkpoints ($p \le 96$ at $n \le 8$, $\ge 15$ seeds $\implies$ tractable CPU runtime $< 30$ min via prefix caching `_prefix_cached_param_shift`), plus `rodriguezgrasa2026pac` PTM perturbation sensitivity evaluated for comparison.
  - Fair baselines: (1) **$\mathfrak{g}$-sim** (`goh2025lie`), (2) **RFF** (`sweke2025potential`, matching single-layer vs. re-uploading frequency bands with CV regularization), (3) **weight-$k$ Pauli propagation** (`angrisani2025classically`, $k \in \{2,3,4\}$) tested both as *forward inference surrogates at $\boldsymbol{\theta}_t$* and as *end-to-end classically trained surrogates*, (4) **RBF-SVM** (CV grid over $(\gamma, C)$ `[CITATION NEEDED]`), and (5) **matched-parameter MLP** (exact $p$ match `[CITATION NEEDED]`).

### 7. Assumption Audit & Risk Mitigation (`idea-refine`)
- **Must Be True (Dealbreakers):**
  1. *Random-label runs actually reach high training accuracy ($\ge 90\%$) at $n \le 8, m \le 64$ so memorization is not trivial underfitting.* **Mitigation / Kill-Test:** Log Gram minimum eigenvalue $\lambda_{\min}(W)$ (`gilfuster2024understanding` well-conditioning prerequisite) and filter/analyze loss-matched ($> 90\%$ train acc) subsets separately.
  2. *Compute cost of full $p\times p$ QFIM across $15$ seeds stays within single-node CPU limits.* **Mitigation / Kill-Test:** Cap full QFIM sweeps at $n \in \{4,6,8\}$ ($p \le 96$), computing CFIM-only spot checks at $n=10$.
- **Should Be True (Important):**
  - Training correlations noticeably increase weight-4 Pauli propagation residual MSE along non-poly-DLA trajectories (`OQ-005`).
- **Explicitly Not Doing (Out of Scope):**
  - Proving new asymptotic sample-complexity theorems beyond empirical diagnostic evaluation (`research/foundations/` formalization reserved for follow-up), or executing full QFIM matrices on QPU hardware.

### 8. MVP Readiness Assessment
- **Current Readiness:** **35%** (`run.py` already provides batched parameter-shift gradients, finite-shot Adam, POVM metrics, and Exp 4 memorization evidence; full-matrix FIM, Task 3, and trajectory classical surrogates unbuilt).
- **`[Required Work]` Checklist to Submission:**
  1. Add full $p\times p$ CFIM/QFIM spectrum + Gram-matrix conditioning metrics to `run.py` / a sibling module.
  2. Implement weight-$k$ Pauli propagation (`OQ-005`), `RFF` (`sweke2025potential`), `g-sim` (`goh2025lie`), `RBF-SVM`, and matched-parameter `MLP`.
  3. Run the 3-task (`Fourier`, `Random-Label`, `Quadratic Manifold`) $\times$ 3-circuit $\ge 15$-seed benchmark across $n \in \{4,6,8\}$.
  4. Register validated empirical diagnostics in `research/foundations/` (`OQ-004`) and `research/learning-primitives/` (`OQ-005`).

---

## Proposal 4: Non-Unital Noise, Transpilation Overhead, and Sample-vs.-Shot Allocation on Hardware-Compiled Quantum Classifiers

- **Narrative Summary (`ml-paper-writing`):**
  - *The What:* Investigates how ISA two-qubit gate compilation overhead, calibrated non-unital amplitude-damping/readout noise (`OQ-009`, `angrisani2026simulating`), fixed per-iteration shot budgets ($M_{\mathrm{tot}}^{\mathrm{eval}} = m \cdot M_{\mathrm{shots}}$), and observable/shadow readouts (`Tradeoff Theorem 4(1)`–`5(2)`, `huang2020predicting`) govern real NISQ trainability and accuracy.
  - *The Why:* `run_hardware.py` uncovers a concrete **ISA compilation inversion**: theoretically trainable `ModelA_polyDLA` ($R_{XX}$) compiles to `isa_depth = 50, 18 cx`, whereas barren-plateau `ModelB_HEA` ($\mathrm{CZ}$) compiles to `isa_depth = 44, 12 cx`—and in Exp 2 ($n=6, p_{\mathrm{dep}}=0.30$), `ModelA` ($Z_0$) already drops below `ModelB` ($Z_0$) in post-measurement MI ($4.806\times 10^{-5}$ vs. $3.603\times 10^{-4}$ nats) while `run_hardware.py` still runs noiseless `BasicSimulator` (`qiskit-aer` uninstalled).
  - *The So What:* Closes the gap between logical-depth theory (`wang2021noise`) and hardware-compiled classifiers (`OQ-009`), quantifying exactly when compilation bloat and non-unital noise erase poly-DLA advantages faster than hardware-native circuits and confirming `angrisani2026simulating`'s trailing-layer behavior.

### 1. Working Title & Ideation Mode
- **Title:** *Non-Unital Noise, Transpilation Overhead, and Sample-vs.-Shot Allocation on Hardware-Compiled Quantum Classifiers*
- **Ideation Mode:** **Problem-First** — *Constraint Manipulation* (`creative-thinking-for-research` F4) + *Negation & Inversion* (`creative-thinking-for-research` F5).

### 2. Target Format & Venue Tier
- **Format:** Peer-Reviewed Applied Quantum Engineering / Empirical Systems Paper.
- **Target Venues:** *IEEE Transactions on Quantum Engineering (TQE)* or *PRX Quantum*.

### 3. Research Problem & Falsifiable Hypothesis
- **Research Problem:** Logical barren-plateau studies count $L_{\mathrm{depth}}$ under uniform unital depolarizing noise (`wang2021noise`, `thanasilp2024exponential`), omitting three NISQ constraints observed in the repo: (1) non-native $R_{XX}$ compilation increases two-qubit `cx` count (`18 cx` vs. `12 cx` in `hardware_summary_*.json`), (2) physical $T_1$/readout errors are **non-unital**, escaping zero-mean plateaus via a nonzero bias floor $t_\infty^2/[p_{\mathrm{dep}}(2-p_{\mathrm{dep}})]$ while truncating effective circuit depth to $\mathcal{O}(\log_2 n)$ (`angrisani2026simulating`, [`OQ-009`](../research/OPEN_QUESTIONS.md)), and (3) empirical Fisher rank $\le \min(p, m)$ (`Tradeoff Theorem 4(1)`, gated on `ESC-004`) makes sample count $m$ and shot count $M_{\mathrm{shots}}$ non-interchangeable under finite per-step hardware budgets.
- **Falsifiable Hypothesis:**
  1. *(ISA Transpilation & Non-Unital Crossover — `OQ-009`):* Comparing logical-layer `ModelA_polyDLA` (`L=3, 18 cx`) against `ModelB_HEA` (`L=3, 12 cx`) and an **ISA-gate-matched 2-layer `ModelA_polyDLA` (`L=2, 12 cx`)** under calibrated IBM Eagle/Heron Kraus noise ($T_1 = 150\,\mu\mathrm{s}$, $T_2 = 100\,\mu\mathrm{s}$, gate times $60\,\mathrm{ns}$ 1Q / $300\,\mathrm{ns}$ 2Q, $1\%$ 2Q depolarizing error, asymmetric readout $p_{1\mid 0}=0.01, p_{0\mid 1}=0.03$), non-native `ModelA` ($L=3, 18\,\mathrm{cx}$) loses $> 40\%$ more post-measurement MI than native `12-cx` `ModelB` at $n \in \{4,6,8\}$, while effective depolarizing + shift parameters $(p_{\mathrm{dep}}, t_\infty)$ extracted via 1Q twirling of the Kraus channel let $\mathcal{O}(\log_2 n)$-trailing noisy Pauli propagation (`angrisani2026simulating`, truncation threshold $L_{\mathrm{eff}} = 4$) match full noisy density-matrix expectations within $\le 0.03$ RMSE at $n \in \{6,8\}$.
  2. *(Sample-vs.-Shot Budget & Readout Geometry):* Fixing per-gradient-step evaluation budget $M_{\mathrm{tot}}^{\mathrm{eval}} := m \cdot M_{\mathrm{shots}} \in \{256, 1024, 4096\}$ over $T=20$ Adam steps ($M_{\mathrm{tot}}^{\mathrm{run}} = 2 p T M_{\mathrm{tot}}^{\mathrm{eval}}$), configurations with $m < p$ suffer rank-deficient FIM collapse (`det_threshold_acc` $\ge 10$ pp worse than equal-budget $m \ge p$ splits), while near-boundary projectors ($O = 2\Pi_0 - I_n$, small $r_{\boldsymbol{\theta}} = 1 - (\mu_{\boldsymbol{\theta}}/B_O)^2$, `Tradeoff Theorem 5(2)`) vs. 1-qubit classical shadows (`huang2020predicting`) shift the optimal $(m, M_{\mathrm{shots}})$ knee predictably.

### 4. Novelty & Differentiation Delta
- Built directly on top of [`run_hardware.py`](../simulations/concentration-generalization-tradeoff/run_hardware.py) and its OpenQASM 3.0 / `GenericBackendV2` exports, turning an existing ISA gate-count asymmetry into a controlled noisy compilation, `OQ-009` trailing-depth test, and per-step $(m, M_{\mathrm{shots}})$ optimization study.
- Distinguishes explicitly between **gate-induced depth contraction** and **readout-bitflip bias** via separable ablations.

### 5. Repo Leverage
- [`simulations/concentration-generalization-tradeoff/run_hardware.py`](../simulations/concentration-generalization-tradeoff/run_hardware.py) and [`results/hardware/`](../simulations/concentration-generalization-tradeoff/results/hardware/) (`32,768` total shot budget across `8` ISA circuits, `50`/`18 cx` vs. `44`/`12 cx`, `qiskit_aer_installed: false` noiseless baseline).
- [`simulations/concentration-generalization-tradeoff/results/qasm3/`](../simulations/concentration-generalization-tradeoff/results/qasm3/) and [`qiskit_verification.json`](../simulations/concentration-generalization-tradeoff/results/qiskit_verification.json).
- [`simulations/concentration-generalization-tradeoff/run.py`](../simulations/concentration-generalization-tradeoff/run.py) (`apply_depol_1q_dm_batch`, `build_qiskit_loschmidt_echo_circuit`).
- [`research/OPEN_QUESTIONS.md`](../research/OPEN_QUESTIONS.md) (`OQ-009`), [`research/frameworks/concentration-generalization-trainability-tradeoff.md`](../research/frameworks/concentration-generalization-trainability-tradeoff.md) (`Tradeoff Theorem 4(1), 5(2)` — **`status: blocked`** under [`ESC-004`](../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md)), [`literature/notes/angrisani2026simulating.md`](../literature/notes/angrisani2026simulating.md), [`huang2020predicting.md`](../literature/notes/huang2020predicting.md), [`bibliography/references.bib`](../bibliography/references.bib) (`wang2021noise`).

### 6. Proposed Methodology & Experimental Plan
- **Noise, Compilation & Verification (`[Required Work]`):**
  1. Implement deterministic **non-unital amplitude damping + dephasing Kraus operators** ($T_1, T_2$) plus asymmetric readout confusion matrices directly in `run.py`'s density-matrix backend ($n \in \{4,6,8\}$), with optional `qiskit-aer` `NoiseModel` cross-validation on `GenericBackendV2`.
  2. Compare logical-matched `Model A` (`L=3, 18 cx`), `Model B` (`L=3, 12 cx`), and ISA-matched `Model A` (`L=2, 12 cx`, preserving $\mathfrak{so}(2n)$ DLA inside exact $12$ two-qubit gates).
  3. Quantify `ESC-004` gating explicitly whenever citing `Tradeoff Theorems 4–5` / `OQ-009`.
- **Pareto & Classical Baselines (`[Required Work]`):**
  - Sweep $(m, M_{\mathrm{shots}})$ across fixed $M_{\mathrm{tot}}^{\mathrm{eval}} \in \{256, 1024, 4096\}$ comparing $Z_0$, $2\Pi_0 - I_n$, and randomized Pauli classical shadows (`huang2020predicting`) at matched shot budgets ($\ge 10$ seeds).
  - Baselines: (1) calibrated **noisy Pauli propagation** (`angrisani2026simulating`, extracting $(p_{\mathrm{dep}}, t_\infty)$ analytically from Kraus Pauli-transfer matrix entries), (2) **noisy `g-sim`** (`goh2025lie` closed under Pauli channels for `Model A`), (3) **RFF** (`sweke2025potential`), and (4) **regularized logistic regression** on trigonometric features (`m` matched).
  - Optional IBM Quantum hardware validation at $n \in \{4,6\}$ via existing `run_hardware.py --backend ibm` if QPU access/budget is authorized.

### 7. Assumption Audit & Risk Mitigation (`idea-refine`)
- **Must Be True (Dealbreakers):**
  1. *Non-unital Kraus simulation runs reliably without requiring `qiskit-aer` if `.venv` stays minimal.* **Mitigation / Kill-Test:** Build the Kraus DM engine cleanly in NumPy alongside `apply_depol_1q_dm_batch`; cross-verify against optional `AerSimulator` on a temporary branch/env.
  2. *Readout asymmetry does not trivially dominate depth-accumulated $T_1/T_2$ gate noise at $n \in \{4..8\}$.* **Mitigation / Kill-Test:** Run ablated configs (`readout_only` vs. `gate_only` vs. `combined`) before claiming ISA gate-depth crossover.
- **Should Be True (Important):**
  - `L=2` (`12 cx`) `Model A` retains superior readout MI over `L=3` (`18 cx`) `Model A` under $T_1/T_2$ noise while maintaining nonzero expressivity on the target task.
- **Explicitly Not Doing (Out of Scope):**
  - Quantum error correction thresholds (`liu2021rigorous`), dynamical decoupling pulse optimization, or full density-matrix simulation at $n > 8$ (use PP/QPU comparisons beyond $n=8$).

### 8. MVP Readiness Assessment
- **Current Readiness:** **40%** (`run_hardware.py`, OpenQASM 3.0 Logical & ISA exports, Primitives V2 scaffolding, and `32,768`-shot baseline budgets already built; non-unital Kraus channels, matched `12-cx` poly-DLA ablation, $(m, M_{\mathrm{shots}})$ sweeps, and noisy PP/RFF baselines remain `[Required Work]`).
- **`[Required Work]` Checklist to Submission:**
  1. Implement calibrated $(T_1, T_2)$ + asymmetric readout Kraus noise in NumPy DM engine (and optional `qiskit-aer` path).
  2. Evaluate logical-matched (`18 cx` vs. `12 cx`) vs. ISA-matched (`12 cx` vs. `12 cx`) `Model A`/`Model B` tradeoffs + `angrisani2026simulating` calibration.
  3. Run fixed-$M_{\mathrm{tot}}^{\mathrm{eval}}$ $(m, M_{\mathrm{shots}})$ Pareto sweeps comparing $Z_0$, $2\Pi_0-I_n$, shadows (`huang2020predicting`), noisy `g-sim` (`goh2025lie`), `RFF` (`sweke2025potential`), and `logistic regression`.
  4. Optionally validate small-$n$ endpoints via `run_hardware.py --backend ibm`.

---

## Proposal 5: The Trainability–Generalization–Simulability Trilemma in QML — A Systematization of Knowledge and Executable Quantum-Data $\mathsf{QESIM}$ Audit

- **Narrative Summary (`ml-paper-writing`):**
  - *The What:* Upgrades the 30-paper synthesis ([`qml-theoretical-bottlenecks-survey.md`](../literature/reviews/qml-theoretical-bottlenecks-survey.md)) and `OQ-001`–`OQ-012` into a peer-reviewed **Systematization of Knowledge (SoK)** formalizing the QML **Trainability–Generalization–Simulability Trilemma**, closing [`ESC-002`](../escalations/resolved/ESC-002-raw-pdf-subanchor-audit.md) raw-PDF verification flags, and contributing an executable `OQ-008` vs. `OQ-010` quantum-data witness.
  - *The Why:* Existing surveys analyze barren plateaus (`larocca2025barren`), classical simulation (`cerezo2025does`), kernels (`thanasilp2024exponential`), or generalization (`caro2022generalization`, `wang2025tight`, `banchi2021generalization`) separately, hiding how bypassing one bottleneck pushes models into classical surrogates or memorization while leaving coherent quantum-data acquisition (`huang2022quantum`) as a sharply bounded exception.
  - *The So What:* Provides researchers and reviewers a notation-unified decision tree, primary-source-verified theorem ledger, and copy-budget-matched code contrasting coherent $\mathsf{QESIM}$ separations (`OQ-008`) against single-copy classical baselines.

### 1. Working Title & Ideation Mode
- **Title:** *The Trainability–Generalization–Simulability Trilemma in Quantum Machine Learning: A Systematization of Knowledge and Executable Quantum-Data $\mathsf{QESIM}$ Audit*
- **Ideation Mode:** **Problem-First** — *The Adjacent Possible + Negation & Inversion* (`creative-thinking-for-research` F5, F7).

### 2. Target Format & Venue Tier
- **Format:** Systematization of Knowledge (SoK) / Perspective with Executable Companion Artifact.
- **Target Venues:** *PRX Quantum* (Perspective), *ACM Computing Surveys*, or *Quantum Machine Intelligence* (Review).

### 3. Research Problem & Falsifiable Hypothesis
- **Research Problem:** Claimed QML speedups routinely break on barren plateaus, classical dequantization ($\mathsf{CSIM}$/RFF/PP), finite-shot Fisher walls (`kwon2026universal`), or memorization (`gilfuster2024understanding`), yet the repo's synthesis currently holds open raw-PDF anchor gaps ([`ESC-002`](../escalations/resolved/ESC-002-raw-pdf-subanchor-audit.md)), stale M1–M4 status notes in 6 files, blocked `OQ-003` (`ESC-004`), and zero empirical probe of its quantum-data conjectures (`OQ-008`, `OQ-010`).
- **Falsifiable Hypothesis:**
  1. *(Unified Decision Structure):* Across all 30 core surveyed models, every positive quantum separation claim collapses into classical tractability or constant-predictor triviality unless it satisfies simultaneously: (a) non-concentrating observable/kernel variance, (b) resistance to low-weight Pauli / RFF / $\mathfrak{g}$-sim surrogates, and (c) either structured classical hardness (`liu2021rigorous`, `gyurik2024exponential`) or coherent multi-copy quantum-data access (`huang2022quantum`, `OQ-008`).
  2. *(Executable `OQ-008` Separation Witness):* Under the Pauli observable-sign / shadow-discrimination task of `huang2022quantum` (unknown pure states $\rho_\pm(\mathbf{x}) = (I_n \pm s_P P_{\mathbf{x}})/2^n$ or stabilizer sub-ensembles evolved through a known $\mathfrak{so}(2n)$ $\mathsf{QESIM}$ circuit), **$2$-copy coherent Bell measurements** classify hidden observables with error $\le 0.05$ using $\mathcal{O}(1)$ copies ($N_{\mathrm{copies}} \le 32$) across $n \in \{2, 4, 6\}$, whereas **every fixed-copy-budget single-copy baseline** (`huang2020predicting` Clifford shadows + classical `g-sim` fed shadow-estimated $\hat{\mathbf{e}}_0(\mathbf{x})$ within the *exact same copy budget* $N_{\mathrm{copies}}$) exhibits exponential sample growth $\Omega(2^n)$ toward $50\%$ chance. Concurrently, under **unknown Haar/$2$-design scrambling $U(\boldsymbol{\theta})$** (`OQ-010`), single-input $2$-copy SWAP tests yield $0$ bits of input information on pure states (empirical test of the $k_{\mathrm{mem}}=2$ case of `OQ-010`, noting explicitly that higher-copy $k_{\mathrm{mem}} > 2$ bounds remain `[CONJECTURE]`).

### 4. Novelty & Differentiation Delta
- Unifies `larocca2025barren`, `cerezo2025does`, `thanasilp2024exponential`, `banchi2021generalization`, `caro2022generalization`, `wang2025tight`, `rodriguezgrasa2026pac`, `liu2021rigorous`, `gyurik2024exponential`, `huang2022quantum`, and `kwon2026universal` under [`NOTATION.md`](../NOTATION.md).
- Adds a reproducible **copy-budget-matched quantum-data benchmark** enforcing identical quantum measurement access across quantum and classical learners, closing the quantum-vs.-classical data-access mismatch.

### 5. Repo Leverage
- [`literature/reviews/qml-theoretical-bottlenecks-survey.md`](../literature/reviews/qml-theoretical-bottlenecks-survey.md) (`52 KB`), all `30` notes in [`literature/notes/`](../literature/notes/), and `41` entries in [`bibliography/references.bib`](../bibliography/references.bib).
- [`bibliography/PENDING_VERIFICATION.md`](../bibliography/PENDING_VERIFICATION.md) and [`escalations/resolved/`](../escalations/resolved/) (`ESC-001`, `ESC-002`).
- [`research/OPEN_QUESTIONS.md`](../research/OPEN_QUESTIONS.md) (`OQ-001`–`OQ-012`) and [`research/frameworks/concentration-generalization-trainability-tradeoff.md`](../research/frameworks/concentration-generalization-trainability-tradeoff.md) (`blocked` under [`ESC-004`](../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md), gating `OQ-003` and `OQ-010`).

### 6. Proposed Methodology & Experimental Plan
- **Primary-Text & Corpus Closure (`[Required Work]`):**
  1. Complete raw-PDF inspection across all flagged [`ESC-002`](../escalations/resolved/ESC-002-raw-pdf-subanchor-audit.md) sub-anchors (`thanasilp2024exponential` `Thm 2` $s$-range & `Thm 3` $q$-exponent, `angrisani2026simulating` `Prop 1` $O$-norm, `rodriguezgrasa2026pac` `PM` acronym, `gyurik2024exponential` v1/v2 numbering, `huang2022quantum` main vs. SM numbering, plus preprint publication-status re-check for `wang2025tight`, `rodriguezgrasa2026pac`, `gyurik2024exponential` and quarantine review of `PV-001` in `PENDING_VERIFICATION.md`).
  2. Refresh stale M1–M4 status notes across `literature/notes/*.md` (including the 6 notes calling `OPEN_QUESTIONS.md` an empty template) and integrate resolved [`ESC-003`](../escalations/ESC-003-barren-plateau-manuscript-assumptions.md) / [`ESC-004`](../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md) outcomes.
- **Executable Quantum-Data Witness (`[Required Work]`):**
  - Implement a Qiskit + NumPy experiment for $n \in \{2, 4, 6\}$ comparing `2-copy coherent Bell/SWAP` measurements vs. `1-copy Clifford shadows` (`huang2020predicting`) + `g-sim` initialized from shadow estimates $\hat{\mathbf{e}}_0(\mathbf{x})$ (`goh2025lie`) at matched total state copies $N_{\mathrm{copies}} \in \{4, 16, 64, 256\}$, alongside pure-state $k_{\mathrm{mem}}=2$ SWAP invariance checks for `OQ-010`. Adaptive single-copy POVM bounds beyond fixed Clifford shadows are cited from `huang2022quantum` (with general adaptive-POVM solver algorithms marked `[CITATION NEEDED]` if simulated empirically).

### 7. Assumption Audit & Risk Mitigation (`idea-refine`)
- **Must Be True (Dealbreakers):**
  1. *Preprints (`wang2025tight`, `rodriguezgrasa2026pac`, `gyurik2024exponential`) remain stable and pass direct raw-PDF audit.* **Mitigation / Kill-Test:** Tag preprints explicitly in SoK summary tables and inspect full arXiv LaTeX/PDFs before submission.
  2. *The `OQ-008` companion benchmark enforces strict copy-budget parity ($N_{\mathrm{copies}}$) instead of passing classical descriptors $\mathbf{x}$ directly to classical learners.* **Mitigation / Kill-Test:** Isolate quantum-state oracle inputs inside an explicit `StateOracle(N_copies)` wrapper that counts every prepared copy uniformly across quantum and shadow+`g-sim` learners.
- **Should Be True (Important):**
  - Analytical extension of `OQ-010` beyond $k_{\mathrm{mem}}=2$ strengthens the SoK's original theoretical contribution cleanly alongside the taxonomy.
- **Explicitly Not Doing (Out of Scope):**
  - Benchmarking `n > 8` tensor-network solvers, fault-tolerant compilation, or citing quarantined `PV-001`–`PV-004` prior to independent verification.

### 8. MVP Readiness Assessment
- **Current Readiness:** **55%** (`30/30` notes, `41` BibTeX entries, 52 KB `survey.md`, `OQ-001`–`012`, and `ESC-001`/`002` governance exist; raw-PDF sub-anchor closure, stale note cleanup, `ESC-003`/`004` resolution, and the `OQ-008` executable witness remain `[Required Work]`).
- **`[Required Work]` Checklist to Submission:**
  1. Close [`ESC-002`](../escalations/resolved/ESC-002-raw-pdf-subanchor-audit.md) raw-PDF flags and refresh stale M1–M4 lifecycle phrasing in `literature/notes/*.md`.
  2. Integrate resolved [`ESC-003`](../escalations/ESC-003-barren-plateau-manuscript-assumptions.md) and [`ESC-004`](../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md) theorem scopes into `survey.md` §7.
  3. Build the copy-budget-matched `OQ-008` / `OQ-010` Qiskit witness (`simulations/qesim-coherent-memory-audit/`) with `huang2020predicting` + shadow-fed `g-sim` baselines.
  4. Author formal SoK decision tree and LaTeX manuscript (`manuscripts/qml-trilemma-sok/`).

---

## Prioritization & Execution Matrix

**Explicit 1–5 Scoring Rubric:**
- *Novelty:* `5` = resolves major open conjecture/theorem frontier; `4` = sharp empirical/theoretical unification or overlooked pitfall; `3` = systematic synthesis + localized witness.
- *Repo Readiness:* `5` $\ge 75\%$; `4` = `55–74%`; `3` = `35–54%`; `2` = `< 35%` ready on disk.
- *Compute / Exp. Cost:* `5` = tiny CPU ($n \le 6$, seconds/minutes); `4` = moderate CPU ($n \le 12$ sweeps, hours); `3` = heavy CPU ($n \le 16$ contractions or full $p\times p$ QFIM/Kraus grids, multi-hour/GPU); `2` = QPU-dependent.
- *Classical-Baseline Risk Control:* `5` = negative-result thesis reinforced by classical baselines; `4` = explicit matched baselines / formal parity rule; `3` = competitive classical surrogates directly threaten positive claims unless carefully calibrated.
- *Publication Viability:* Combined expectation of surviving peer review given current blockers (`ESC-003`, `ESC-004`, raw-PDF gaps, baseline parity).

| Proposal | Angle & Target Tier | Novelty | Repo Readiness | Compute / Exp. Cost | Classical-Baseline Risk Control | Publication Viability | Unweighted Total | Priority Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Concentration Kills Prediction** | Theory + Negative Result (*PRX Quantum* / *npj QI*) | 4 | **4** (`60%`) | 4 (CPU $n \le 12$ factorial) | **5** (negative result reinforced by baselines) | **4** (gated on `ESC-003`/`004`) | **21 / 25** | **Fast-Track** |
| **2. Mesoscopic Support & Approx. 2-Design** | Theory Phase Diagram (*Quantum* / *NeurIPS*) | **5** | 2 (`25%`) | 3 ($n \le 16$ 2D contraction + PP) | 3 (PP may close 2D window $\implies$ negative framing) | 4 | 17 / 25 | **High-Impact** |
| **3. Spectral FIM Memorization Benchmark** | Empirical Benchmark (*ICML* / *QMI*) | 4 | 3 (`35%`) | 3 (full QFIM/CFIM $n \le 8$ + PP) | 4 (matched `g-sim`/`RFF`/`PP`/`RBF-SVM`/`MLP`) | 4 | 18 / 25 | **Follow-On** |
| **4. Non-Unital Noise & ISA Hardware Study** | NISQ Engineering (*IEEE TQE* / *PRX Quantum*) | 4 | 3 (`40%`) | 3 (Kraus DM + optional Aer/QPU) | 4 (tests `angrisani2026simulating` positively) | 4 | 18 / 25 | **Follow-On** |
| **5. QML Trilemma SoK + `QESIM` Audit** | SoK / Perspective (*ACM CSUR* / *PRX Quantum*) | 3 | **4** (`55%`) | **5** (low: $n \le 6$ copy witness) | 4 (copy-matched `StateOracle`) | **4** | **20 / 25** | **Parallel Track** |

### Recommended Selections

1. **Fast-Track Recommendation — Proposal 1 (*When Concentration Kills Prediction, Not Just Training*):**
   - **Why:** Highest combined unweighted score (**21/25**) and highest repo readiness (**60%** already drafted in [`manuscripts/barren-plateaus/`](../manuscripts/barren-plateaus/), [`concentration-generalization-trainability-tradeoff.md`](../research/frameworks/concentration-generalization-trainability-tradeoff.md), and [`simulations/concentration-generalization-tradeoff/`](../simulations/concentration-generalization-tradeoff/)). Because its central thesis is a negative diagnostic result, strong classical baselines validate rather than undercut the paper; **publication viability improves from `4` to `5`** directly once [`ESC-003`](../escalations/ESC-003-barren-plateau-manuscript-assumptions.md) and [`ESC-004`](../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md) are formally signed off.
   - **Fast-Track Execution Roadmap (4 Milestones):**
     - *Milestone 1:* Close [`ESC-003`](../escalations/ESC-003-barren-plateau-manuscript-assumptions.md) (`Corollary 10` quantifier ordering, $B_n = \|O_n\|_\infty$, TV convention) and ratify narrowed `Tradeoff Theorems 3–5` under [`ESC-004`](../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md).
     - *Milestone 2:* Complete raw-PDF verification (`wang2021noise` `Eqs. (7)–(8), (11)–(12)`, `banchi2021generalization` `Eq. (12)`, `ragone2024lie` `Eqs. (5), (8)–(9)`, `mcclean2018barren`, `cerezo2021cost`, `schuld2019evaluating`).
     - *Milestone 3:* Extend `run.py` with the **$2\times 2\times 2$ deconfounded factorial ablation** ($\ge 10$ seeds under pinned NumPy, $n \in \{4..12\}$, LR sensitivity grid) and matched classical baselines (`logistic regression`, `RFF`, `g-sim`, `PP`, `MLP`).
     - *Milestone 4:* Fold multi-seed tables into `manuscripts/barren-plateaus/`, compile PDF cleanly, and finalize [`AGENTS.md`](../AGENTS.md) §5 checklist.

2. **High-Impact Recommendation — Proposal 2 (*The Mesoscopic Support Frontier and Approximate $2$-Design Phase Diagram*):**
   - **Why:** Ranks highest in **Novelty (`5/5`)** despite lower initial readiness (`25%`, total **17/25** unweighted — explicitly elevated on scientific novelty over Proposal 5's **20/25** SoK track). Directly resolves [`OQ-011`](../research/OPEN_QUESTIONS.md) and [`OQ-012`](../research/OPEN_QUESTIONS.md) jointly with `OQ-003` readout concentration and `angrisani2025classically` Pauli propagation, yielding a clean theorem-level phase boundary on shallow variational circuits regardless of whether 2D $\Theta(\log_2 n)$ supports reveal a narrow hard regime or fall completely to classical surrogates.
