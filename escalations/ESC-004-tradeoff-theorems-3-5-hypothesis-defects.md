---
id: ESC-004
category: mathematical-blocker
status: open
affected_files:
  - "research/frameworks/concentration-generalization-trainability-tradeoff.md"
  - "research/OPEN_QUESTIONS.md"
  - "literature/notes/banchi2021generalization.md"
  - "literature/reviews/qml-theoretical-bottlenecks-survey.md"
  - "simulations/concentration-generalization-tradeoff/README.md"
opened: 2026-12-02
resolved: null
---

<!-- See escalations/README.md and AGENTS.md §4 for full escalation rules. -->

# ESC-004: Reconciled Mathematical & Hypothesis Blockers in Theorems 3–5 (`concentration-generalization-trainability-tradeoff.md`)

## 1. Context

During the main-session adversarial `doubt-driven-development` review (Step 1 of the post-M5b steering workflow; single-model findings only after user-approved skip of cross-model CLI) of Theorems 3–5 in [`research/frameworks/concentration-generalization-trainability-tradeoff.md`](../research/frameworks/concentration-generalization-trainability-tradeoff.md), fresh-context adversarial reviewers surfaced multiple blocking mathematical defects, counterexamples, and hypothesis conflicts. Per [`AGENTS.md`](../AGENTS.md) §4 and §6 Rule 4, we have set `status: blocked` on the research note rather than silently altering theorem hypotheses or scope.

---

## 2. The Issue

These findings and line numbers refer to the pre-revision note. The current proof changes are recorded under Human Resolution.

### A. Theorem 3 (`L122–149`)
1. **Squared-loss hypothesis contradiction & missing moments (`L124, L134, L148`):** Theorem 3 globally assumes $\ell(\hat{y}, y) \in [0, C_\ell]$ is $L_{\mathrm{Lip}}$-Lipschitz in $\hat{y}$, then invokes unbounded/non-Lipschitz squared loss $\ell(\hat{y}, y) = (\hat{y} - y)^2$ with $\inf_{c \in \mathbb{R}} R(c)$ without assuming $\mathcal{Y} \subseteq \mathbb{R}$ or $\mathbb{E}[Y^2] < \infty$ (needed for finite $\operatorname{Var}(Y)$ and $\operatorname{Cov}(f_{\boldsymbol{\theta}}(X), Y)$).
2. **Vacuous probabilistic tail over a trivial deterministic bound (`L127, L142–144`):** Since $|\Delta\ell_{\boldsymbol{\theta}}(\mathbf{x}, y)| \le L_{\mathrm{Lip}} \varepsilon_{\mathrm{conc}}$ pointwise, $\Delta_{\mathrm{gen}}^{\mathrm{dep}}(\mathcal{F}_{\mathrm{conc}}; S) \le 2 L_{\mathrm{Lip}} \varepsilon_{\mathrm{conc}}$ holds deterministically with probability $1$. Multiplying by $(1 + \sqrt{\ln(2/\delta_{\mathrm{gen}})/(2m)})$ via a crude Rademacher triangle bound + McDiarmid tail is strictly looser than the deterministic bound (and divides by zero at $\varepsilon_{\mathrm{conc}} = 0$). Also, centering at $\boldsymbol{\theta}$-dependent $c_{\boldsymbol{\theta}}$ cannot combine with fixed-$c_0$ Hoeffding bounds to bound total $|R(f_{\hat{\boldsymbol{\theta}}_S}) - \hat{R}_S(f_{\hat{\boldsymbol{\theta}}_S})|$ unless all $f_{\boldsymbol{\theta}} \in \mathcal{F}_{\mathrm{conc}}$ concentrate around the *same* $c_0$.
3. **False claims in Diagnostic Contrast (`L137–138`):**
   - `banchi2021generalization` scales as $\mathcal{O}(\sqrt{e^{I_2(X:Q)}/m} + \sqrt{\ln(1/\delta)/m})$ in nats; as $I_2 \to 0$, $e^{I_2} \to 1$, so the bound approaches $\Theta(1/\sqrt{m}) > 0$ rather than contracting to zero (and under Channel (iii), pre-measurement $I_2(X:Q)$ stays invariant by Lemma 1, while $\Delta_{\mathrm{util}} = 0$ does not imply $I_2 \to 0$ when $Y \perp X$).
   - `rodriguezgrasa2026pac` places Gaussian priors/posteriors over Process Matrix / PTM weight matrices relative to the maximally depolarizing channel, not raw rotation angles $\boldsymbol{\theta} \in \mathbb{R}^p$ centered at $\mathbf{0}$ (and broad $\sigma_{\mathrm{prior}} = \sigma_q \to \infty$ causes their channel-perturbation bounds to diverge).

### B. Theorem 4 (`L154–194`)
1. **Hidden $\mathcal{I}_1(\boldsymbol{\theta}) \succ 0$ & invalid "$m M_{\mathrm{shots}}$ i.i.d. draws" invocation of `[Kwon et al., 2026, Theorems 1–2]` (`L43, L160, L176`):** $\operatorname{rank}(\mathcal{I}_1(\boldsymbol{\theta})) \le \min(p, |\operatorname{supp}(\mathcal{D}_X)|)$, so $\mathcal{I}_1(\boldsymbol{\theta})^{-1}$ may not exist. Worse, when $M_{\mathrm{shots}} > 1$, the $m M_{\mathrm{shots}}$ shots are $m$ i.i.d. blocks of size $M_{\mathrm{shots}}$, not $m M_{\mathrm{shots}}$ i.i.d. draws from $(\mathbf{x}, \hat{Y})$: for $p = 2, m = 1, M_{\mathrm{shots}} \to \infty$, $\mathcal{I}_{\mathrm{tot}} \to \infty$ even though a single input $\mathbf{x}_1$ gives rank-$1$ conditional FIM and cannot identify $\boldsymbol{\theta} \in \mathbb{R}^2$. Moreover, `Kwon et al. Theorem 1` is an upper bound (not a lower bound), `Theorem 2` requires $m \to \infty$ blocks plus regularity, and writing `$= \Omega(b^n)$` drops $\varepsilon^{-2}$.
2. **Invalid eigenvalue $\mathcal{O}(b^{-n})$ implication & boundary/measurability gaps (`L158–160`):** `Fontana et al.` / `Ragone et al.` bound $\mathbb{E}_{\boldsymbol{\theta}}$, not pointwise $\sup_{\boldsymbol{\theta}}$; the $\frac{4}{3 B_O^2}$ trace bound omits $|f_{\boldsymbol{\theta}}(\mathbf{x})| \le B_O/2$ $\mathcal{D}_X$-a.s. (broken by $O = I_n - \Pi_0$, giving $\Theta(2^{-n}) \ne \mathcal{O}(4^{-n})$) and drops a factor of $p$ in $\operatorname{Tr}[\mathcal{I}_1] = \mathcal{O}(p b^{-n})$.
3. **Parameter-shift & $\sigma_{O,\min}^2$ defects in Part (2) (`L46, L162–167, L178–188`):** Standing Assumption (A3) does not forbid parameter sharing across multiple gates (where 2-shift $\hat{g}_a$ is biased); $\sigma_{O,\min}^2(\boldsymbol{\theta}, a)$ depends on $(\boldsymbol{\theta}, a)$ and cannot sit outside the $1 - \delta_{\boldsymbol{\theta}}$ quantifier; the involutory $\frac{3}{4}B_O^2$ corollary needs uniform $\mathbf{x} \in \mathcal{X}$ concentration on that event; $S \perp \boldsymbol{\theta}$ is unstated in the $\mathcal{D}_X$-averaged case; and Part (2) switches from binary POVM $M_\pm$ to direct projective $O$ measurement (with uncounted/nonlinear bias if $w_i = \partial_{\hat{y}}\ell$ uses finite-shot estimates).
4. **Missing binary-POVM restriction in Part (3) (`L168–171`):** The second inequality via `Proposition 2(3)` requires the canonical binary POVM $M_\pm$ with $|\mu_{\boldsymbol{\theta}}| < B_O$ and $\operatorname{Var}_{\mathbf{x}}[f_{\boldsymbol{\theta}}(\mathbf{x})] > 0$, and holds only for passive single-$\boldsymbol{\theta}$ fixed-POVM transcripts (not adaptive "learners").

### C. Theorem 5 (`L199–213`)
1. **Explicit counterexample for $\delta_{\boldsymbol{\theta}} \in (1/2, 1)$ (`L203–204, L164–165`):** When $\delta_{\boldsymbol{\theta}} = 0.8$, $\Pr_{\boldsymbol{\theta}}[\mathrm{SNR}_a \ge \tau_{\mathrm{SNR}}] \ge 1 - \delta_{\boldsymbol{\theta}} = 0.2$ need not intersect the $(1 - \delta_{\boldsymbol{\theta}})$ Markov event; an explicit $n=1$ counterexample achieves $\mathrm{SNR}_1 = 32/3 > 10$ with $m M_{\mathrm{shots}} = 16 < 60$. The necessary lower bound holds only for $\delta_{\boldsymbol{\theta}} < 1/2$ (or $\le 1/2$ with strict Markov).
2. **Missing $B_O^2 - \mu_{\boldsymbol{\theta}}^2 = \Omega(1)$ blows up Part (1) & falsifies Regime A on $O = I_n - \Pi_0$ (`L206, L209`):** Both Part (1) (`L206`) and Regime A (`L209`) drop Proposition 2(3)'s $B_O^2 - \mu_{\boldsymbol{\theta}}^2 = \Omega(1)$ hypothesis. At $O = I_n - \Pi_0$ under a $2$-design, variance scales as $4^{-n}$ ($b = 4$) while $B_O^2 - \mu_{\boldsymbol{\theta}}^2 = \Theta(2^{-n})$, so $I(X;\hat{Y}) = \Theta(2^{-n})$ and Le Cam gives $\Omega(2^n) \ne \Omega(4^n)$. *(Note: for single-shot $\Delta_{\mathrm{util}}(\hat{Y}_{\boldsymbol{\theta}})$, direct TV evaluation yields $\mathbb{E}_{\mathbf{x}}[|f_{\boldsymbol{\theta}}-\mu_{\boldsymbol{\theta}}|]/(2B_O) \le \sqrt{\operatorname{Var}_{\mathbf{x}}[f_{\boldsymbol{\theta}}]}/(2B_O)$, avoiding $B_O^2 - \mu_{\boldsymbol{\theta}}^2$ completely.)*
3. **Invalid upper-bound ratio for $O = \Pi_0$ & vanishing $\sigma_{O,\min}^2$ (`L203, L209`):** Claiming $\sigma_{O,\min}^2 = \mathcal{O}(2^{-n})$ and $\sigma_{\mathrm{grad}}^2 = \mathcal{O}(4^{-n})$ implies $\sigma_{O,\min}^2/\sigma_{\mathrm{grad}}^2 = \Omega(2^n)$ divides an upper bound by an upper bound; furthermore $\inf_{\mathbf{x}\in\mathcal{X}} \operatorname{Var}_{\rho_\pm(\mathbf{x})}[\Pi_0] = 0$ on rich $\mathcal{X}$.
4. **Loss-type conflation in `max{Delta_util, Delta_gen^dep}` (`L205–206`):** Combines randomized $0$–$1$ POVM risk $\Delta_{\mathrm{util}}(\hat{Y}_{\boldsymbol{\theta}})$ with deterministic $L_{\mathrm{Lip}}$-Lipschitz expectation risk $\Delta_{\mathrm{gen}}^{\mathrm{dep}}$ inside one inequality without matching predictor/loss definitions.
5. **Quantifier / union-bound gaps & FQK/PQK model mismatch (`L201–204, L209`):** Mixes fixed $\boldsymbol{\theta}$ and $\boldsymbol{\theta}$-probability events; drops $I(X;\hat{Y}) > 0$ and $(1 - \delta_{\boldsymbol{\theta}} - \delta_{\mathrm{gen}})$ union bounds; omits $S \perp \boldsymbol{\theta}$ (not covering trained $\hat{\boldsymbol{\theta}}_S$); and applies single-circuit variational/MLE bounds to non-parameterized FQK/PQK models in Regime A(b).
6. **Regime B counterexamples (`L210`):** $\dim(\mathfrak{g}_j) = \mathcal{O}(\operatorname{poly}(n))$ allows $k-1 = 2^{\Omega(n)}$ ideals (e.g., $\mathfrak{su}(2)^{\oplus 2^{n-1}}$); $\operatorname{Var}_{\boldsymbol{\theta}} = \Omega(1/\operatorname{poly}(n))$ allows $\mathbf{x}$-constant $\rho(\mathbf{x})_{\mathfrak{g}}$ with $I(X;\hat{Y}) = 0$; and `Cerezo et al. Appendix C` arbitrary-graph shallow circuits at depth $\mathcal{O}(\log n)$ can have superpolynomial light cones.

---

## 3. What Was Tried

- Executed fresh-context adversarial `doubt-driven-development` reviews (`Target 1A` Theorem 3, `Target 1B` Theorem 4, `Target 1C` Theorem 5) from the main session, offered cross-model CLI review (user approved skipping external CLI after `codex` was unavailable in PATH and `gemini --version` hit sandbox `EPERM`), and reconciled every finding directly against the exact text of [`concentration-generalization-trainability-tradeoff.md`](../research/frameworks/concentration-generalization-trainability-tradeoff.md) and [`banchi2021generalization.md`](../literature/notes/banchi2021generalization.md) / [`rodriguezgrasa2026pac.md`](../literature/notes/rodriguezgrasa2026pac.md).

---

## 4. Proposed Options / Questions

1. **Option A (Targeted Hypothesis & Proof Reformulation — Recommended):** Authorize updating Theorems 3–5 in [`concentration-generalization-trainability-tradeoff.md`](../research/frameworks/concentration-generalization-trainability-tradeoff.md) to:
   - **Thm 3:** Separate bounded $L_{\mathrm{Lip}}$-Lipschitz loss from squared loss (adding $\mathcal{Y} \subseteq \mathbb{R}, \mathbb{E}[Y^2] < \infty$); replace the redundant $(1 + \sqrt{\cdot})$ Rademacher/McDiarmid tail with the clean deterministic bound $2 L_{\mathrm{Lip}} \varepsilon_{\mathrm{conc}}$ (and shared-$c_0$ decomposition); tighten single-shot $\Delta_{\mathrm{util}}(\hat{Y}_{\boldsymbol{\theta}}) \le \sqrt{\operatorname{Var}_{\mathbf{x}}[f_{\boldsymbol{\theta}}]}/(2B_O)$ via direct TV; and correct Section 3(3) to match `banchi2021generalization` ($e^{I_2} \to 1$, $\Theta(1/\sqrt{m})$ floor) and `rodriguezgrasa2026pac` (PM/PTM baselines).
   - **Thm 4:** Restrict Part (1) to single-shot/input asymptotics ($m \to \infty$ with $M_{\mathrm{shots}} = 1$, or fixed $M_{\mathrm{shots}}$ with $m$-block `Kwon et al. Thm 2` lower bound + explicit $\mathcal{I}_1 \succ 0$ and $\varepsilon^{-2}$); state $\boldsymbol{\theta}$-expectation + $|f_{\boldsymbol{\theta}}| \le B_O/2$ $\mathcal{D}_X$-a.s. + $p$ factor explicitly; require unshared single-gate Pauli rotations in (A3); make $\sigma_{O,\min}^2(\boldsymbol{\theta}, a)$ $\boldsymbol{\theta}$-indexed (or restrict involutory corollary to explicit sample/event bounds) and state $S \perp \boldsymbol{\theta}$; and restrict Part (3)'s second bound to binary POVM $M_\pm$ with $|\mu_{\boldsymbol{\theta}}| < B_O$ and passive single-$\boldsymbol{\theta}$ transcripts.
   - **Thm 5:** Require $\delta_{\boldsymbol{\theta}} \in (0, 1/2)$ in the SNR necessary condition; use direct TV $\varepsilon_{\mathrm{conc}}/(2B_O)$ in Part (1) and assume $B_O^2 - \mu_{\boldsymbol{\theta}}^2 = \Omega(B_O^2)$ in Regime A (fixing $O = I_n - \Pi_0$); replace the invalid $O = \Pi_0$ ratio with an explicit sample-variance lower bound or involutory $O^2 = B_O^2 I_n$; separate $0$–$1$ vs. Lipschitz regression inside Part (1); isolate FQK/PQK in Regime A(b) using `Thanasilp et al.` / `Kairon et al.` without variational MLE/SNR claims; and add $\dim(\mathfrak{g}) = \mathcal{O}(\operatorname{poly}(n))$, $\mathbf{x}$-variation inside $i\mathfrak{g}$, and bounded light-cone hypotheses in Regime B.
2. **Option B (Narrow Scope to Binary-POVM Fixed-$M_{\mathrm{shots}}$ & Involutory Observables Only):** Strip out the general $K$-outcome, squared-loss, `Kwon et al.` FIM-inversion, and FQK/PQK claims from Theorems 3–5, keeping only the minimal unconditional binary-POVM Le Cam + Pinsker + direct-TV + involutory-SNR bounds.
3. **Specific Questions:**
   - These were the original alternatives. The narrower repair is now in the note for review under §5.

---

## 5. Human Resolution

<!-- To be completed by the human maintainer before moving this file to escalations/resolved/ -->

- **Decision:** Pending human review.
- **Action Taken:** Implemented the narrower fixed binary-readout revision with protocol-specific hypotheses. Theorem 3 uses a deterministic centered-gap bound and direct total variation for single-shot utility. Theorem 4 uses observed input blocks, specifies a single-gate shift estimator and a positive variance event, and states a passive KL test bound. Theorem 5 uses normalized concentration and an explicit outcome margin for the detection rate. The general inverse-Fisher estimation and regime claims remain open under [OQ-003](../research/OPEN_QUESTIONS.md). The survey, Banchi note, and simulation scope now reflect the revised claims. [Appendix B](../manuscripts/barren-plateaus/discussion.tex) records the completed seeds 42–51 factorial, majority-vote and classical comparisons. It cites the verified primary sources for Lie-algebraic simulation (`goh2025lie`), PQC random Fourier features (`sweke2025potential`), and Pauli propagation (`angrisani2025classically`).
- **Checks:** Enumerated a repeated-input binary experiment to check both the Fisher information and KL identities. Checked the revised SNR inequality on the one-qubit counterexample above and the detection rate on a near-saturation example. The four aggregate CSVs agree with [the saved summary](../simulations/concentration-generalization-tradeoff/results/deconfounded/summary_metrics.json). Sweep 2 recorded zero fixed-readout bound violations across 1,920 rows at tolerance $10^{-12}$.
- **Maintainer review requested:** Verify the revised [Theorems 3–5](../research/frameworks/concentration-generalization-trainability-tradeoff.md#42-input-dependence-and-single-shot-predictive-utility) and confirm the narrowed scope. The research note remains blocked pending that decision.
- **Resolved Date:** —
