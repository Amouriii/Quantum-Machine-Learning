---
id: ESC-003
category: mathematical-blocker
status: open
affected_files:
  - "External draft: Barren_Plateaus_Combined_Paper.pdf"
  - "manuscripts/barren-plateaus/main.tex"
  - "manuscripts/barren-plateaus/discussion.tex"
opened: 2026-12-01
resolved: null
---

# ESC-003 — Assumptions in the barren-plateau manuscript

## 1. Context

The December 2026 working paper studies gradient concentration and the predictive information available from repeated measurements of a fixed binary POVM. This review checks the supplied PDF against the repository’s manuscript rules.

## 2. The Issue

In the original PDF, Corollary 10 assumes concentration of the unnormalized output variance $v_n$, while Theorem 9 depends on $v_n/B_n^2$. The original summary and conclusion also make general claims about predictive utility and gradient-based training that exceed the scope of the finite-shot proof.

## 3. What Was Tried

- Re-derived the information and accuracy bounds in Theorems 8–9 for the specified POVM, conditional on a fixed parameter draw. With a fixed positive $B$ and $\delta=b^{-n/2}$, Corollary 10 follows for all sufficiently large $n$ with accuracy gain at most $\sqrt{AM}\,b^{-n/4}/B$.
- Checked a counterexample when $B_n$ can shrink. Encode a balanced binary label in the first qubit, take $O_n=B_n Z_1$ with $B_n=b^{-n/2}$, and initialize with an equiprobable choice of $I_n$ or $X_1$. The output has mean zero over initialization and $v_n=B_n^2=b^{-n}$. For either fixed circuit, its binary POVM separates the labels perfectly with one shot when the decoder knows the circuit.
- Recomputed the analytical Tables 1–3 and reproduced the Appendix A values with the existing seed-42 simulation in a temporary directory.
- Re-ran the revised draft’s Appendix A command with NumPy 2.5.4 and seed 42. `concentration_vs_depth_n.csv` and `generalization_tradeoff.csv` both matched the repository copies byte for byte.

## 4. Proposed Options / Questions

1. Ratify the revised Corollary 10 hypothesis $v_n/B_n^2 \le A b^{-n}$, which allows $B_n$ to vary with $n$.
2. Confirm the prediction scope of random initialization, a fixed binary POVM, and decisions from its shot record. Confirm that the gradient claim concerns resolving one coordinate with a two-term parameter-shift estimator with fixed nonzero prefactor, independent sample means, and order-one shot variance in at least one shifted circuit.
3. Verify the revised derivations and wording, and record the decision before promotion under [the manuscript rules](../manuscripts/README.md).

## 5. Human Resolution

- **Decision:** Pending human review.
- **Action Taken:** The [revised corollary](../manuscripts/barren-plateaus/main.tex) uses exponential decay of $v_n/B_n^2$. The [conclusion and appendix](../manuscripts/barren-plateaus/discussion.tex) state the estimator assumptions and pin NumPy 2.5.4 for reproduction. The original derivations are marked pending maintainer verification. [Appendix B](../manuscripts/barren-plateaus/discussion.tex) records the completed seeds 42–51 factorial, majority-vote and classical comparisons. It cites the verified primary sources for Lie-algebraic simulation (`goh2025lie`), PQC random Fourier features (`sweke2025potential`), and Pauli propagation (`angrisani2025classically`).
- **Checks:** The four aggregate CSVs agree with [the saved summary](../simulations/concentration-generalization-tradeoff/results/deconfounded/summary_metrics.json). Sweep 2 recorded zero fixed-readout bound violations across 1,920 rows at tolerance $10^{-12}$.
- **Resolved Date:** Pending.
