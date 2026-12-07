---
title: "Mesoscopic Observable Support and Approximate 2-Designs in Brickwork Circuits"
focus_area: variational-models
status: draft
blocker: null
citations_verified: true
created: 2026-12-07
updated: 2026-12-07
---

# Mesoscopic Observable Support and Approximate 2-Designs in Brickwork Circuits

## 1. Research Question & Scope

For Proposal 2, when does a Pauli readout on $k$ sites retain gradient variance and binary measurement information at depth $2\lceil\log_2 n\rceil$? Which local two-copy moment errors preserve those signals, and what work does a classical estimator need at fixed additive accuracy? The question informs readout and architecture choices for QML classifiers, including image models with spatially localized features. The numerical task here uses synthetic product inputs. The scope is random initialization, a fixed binary measurement, and noiseless local circuits. [Research proposals](../../docs/research_proposals.md)

[OPEN HYPOTHESIS] This note addresses the registered `OQ-011` and `OQ-013` on support and geometry, `OQ-012` and `OQ-014` on moment perturbations, and the fixed binary-readout part of `OQ-003`. The joint mesoscopic scaling and the classical cost at signal-resolving accuracy remain open in the scattered geometries. [Open-question registry](../OPEN_QUESTIONS.md)

---

## 2. Notation & Assumptions

Use [repository notation](../../NOTATION.md). All information uses $\ln$ and is in nats. $X$ denotes the random classical input, $X_j$ the Pauli on site $j$ when used as an operator, $B\in\{0,1\}$ the readout bit, and $Y\in\{0,1\}$ the label. $M_{\mathrm{shots}}$ counts preparations per indicated measurement setting, and $m$ counts labeled examples. $k=|S|$ is readout support, $\kappa$ is the propagation cutoff, $L_{\mathrm{depth}}$ is depth, $d=2^n$ is register dimension, and $d_b=4$ is the dimension of a two-qubit block. A dagger on a channel denotes its Hilbert–Schmidt adjoint. $\|\cdot\|_{2\to2}$ is a superoperator norm induced by $\|\cdot\|_F$.

- **Assumption 1 (circuit).** $\mathcal H_n=(\mathbb C^2)^{\otimes n}$ with open-boundary nearest-neighbor matchings. Gates within and across layers are independent. The reference law $\mu_{\rm ref}$ uses exact two-qubit unitary $2$-design blocks. The line alternates even and odd edges, and the grid cycles horizontal-even, vertical-even, horizontal-odd, vertical-odd. The first forward matching covers all sites in the reference moment and variance results. The probe is $e^{-i\theta G}$ with $G=X_j/2$ and $\theta\in[0,2\pi)$ up to global phase, placed after $t=\lfloor L_{\mathrm{depth}}/2\rfloor$ layers and differentiated at $\theta=0$. Here $L_{\mathrm{depth}}\ge2$, and $j=0$ for the simulation.
- **Assumption 2 (data and readout).** $\rho(\mathbf x)=V(\mathbf x)|0\rangle\langle0|^{\otimes n}V(\mathbf x)^\dagger$ with $V(\mathbf x)=\bigotimes_i e^{-ix_iY_i/2}$. When averaging over data, use independent $x_i\sim\operatorname{Unif}[-\pi,\pi]$. The observable $O_S=\prod_{i\in S}Z_i$, $S\ne\varnothing$, has $\|O_S\|_\infty=1$. Write $U=U_>U_<$ at zero probe angle, $f_U(\mathbf x)=\operatorname{Tr}[O_SU\rho(\mathbf x)U^\dagger]$, $g_U(\mathbf x)=\partial_\theta f_{U_>e^{-i\theta G}U_<}(\mathbf x)|_{\theta=0}$, and $p_U(\mathbf x)=\Pr[B=1\mid U,\mathbf x]=(1+f_U(\mathbf x))/2$. Label comparisons use a fixed joint law for $(X,Y)$ with $Y-X-B$ conditionally on $U$.
- **Assumption 3 (cone).** Starting with $S$ at the output, enlarge the active set in each backward layer by adding both endpoints of any matching edge touching the set. $w$ is the final width, $B_{\mathrm{cone}}$ the total retained blocks, $b$ the number of perturbed retained blocks, and $r_{\mathrm{out}}$ the number of final-layer pairs touching $S$. Graph distances are measured in edges.
- **Assumption 4 (perturbations).** Compare on the same schedule, with independent mixed-unitary blocks and a common reference measure $\mu_H$ per block. For a unitary measure $\nu$ on $\mathcal U(d_b)$ let $\Phi_\nu(A)=\mathbb E_{V\sim\nu}[V^{\otimes2}A(V^\dagger)^{\otimes2}]$ and $\varepsilon_{\mathrm{add}}=\|\Phi_\nu-\Phi_H\|_\diamond$. For a diagnostic mixture $\nu_q=(1-q)\mu_H+q\nu_{\mathrm{shallow}}$, the shallow component consists of one CX and $\ell=1,2,3,4$ single-qubit $R_Z R_Y R_Z$ gates with independent uniform angles. Perturbations are placed in either the layer immediately before the probe or the last layer. Results about the variance with an unchanged mean require the first forward matching to remain exact. The single-block moment identities also apply to a whole register with $d_b$ replaced by $d$.
- **Assumption 5 (measurements and prediction).** Information refers to a fixed $U$ and the specified $B$. Repeated measurements prepare fresh copies at the same input and are conditionally independent. Brier risk is $\mathbb E_{X,Y}[(p_U(X)-Y)^2]$. Single-shot risk is $\Pr[B\ne Y\mid U]$. The fitted logistic and MLP probabilities in §6 use different functions of the same inputs and define their own Bernoulli outputs.

---

## 3. Established Background

- **[ESTABLISHED]** A unitary $t$-design reproduces the Haar averages of polynomials of bidegree at most $(t,t)$. Dankert et al.'s approximate-design definition controls $\|\mathcal E_\nu(\Lambda)-\mathcal E_H(\Lambda)\|_\diamond$ by $\varepsilon\|\Lambda\|_\diamond$ for a channel twirl acting on a linear map $\Lambda$. The local error in Assumption 4 instead takes the diamond norm of a difference of two-copy state channels. [Dankert et al., 2009, Sec. II, Eqs. (1), (7)–(8)](https://arxiv.org/pdf/quant-ph/0606161) (`dankert2009exact`).
- **[ESTABLISHED]** For independently sampled circuit portions, the gradient has a commutator representation. The design assumptions enter its mean and variance differently, and the two-sided $2$-design case gives exponential gradient concentration in system size. [McClean et al., 2018, Results Eqs. (3), (7) and Methods Eq. (18)](https://arxiv.org/pdf/1803.11173) (`mcclean2018barren`).
- **[ESTABLISHED]** Cerezo et al.'s alternating-layer bounds cover a specified global product family and a specified local sum family. They require local design hypotheses on the blocks and on the two parts of the differentiated block. The global upper and local lower results depend respectively on the global cost conditions and on nonvanishing terms in the light-cone sum. The published observable formulas are Eqs. (10) and (16). The requested Eqs. (9) and (15) give the mean-square variance identity and a global scaling bound, respectively. [Cerezo et al., 2021, Eqs. (9)–(10), (15)–(16), Theorems 1–2 and Corollaries 1–2](https://www.nature.com/articles/s41467-021-21728-w.pdf) (`cerezo2021cost`).
- **[ESTABLISHED]** For a $G$ $2$-design, under the algebra-containment hypothesis on $\rho$ or $O$, the loss mean comes from the abelian center and its variance is a sum of products of projected purities divided by simple-ideal dimensions. For a simple algebra, Corollary 1 gives the sufficient exponential criterion with base $b>2$ and $\|O\|_F^2\le 2^n$. For repeated layers, Theorem 2 uses the one-layer contraction $\|\mathcal A^{(2)}_{\mathcal E_1}\|_{\infty}$, where the superoperator norm is induced by the spectral norm. That convergence controls a group moment and uses a separate norm from Assumption 4. [Ragone et al., 2024, Eqs. (5)–(7), Theorem 1 Eqs. (8)–(9), Corollary 1, and Theorem 2 Eq. (20)](https://arxiv.org/html/2309.09342) (`ragone2024lie`).
- **[ESTABLISHED]** For independent locally scrambling layers and the paper's truncation schedule, the ensemble MSE is at most $(2/3)^{\kappa+1}$ for $\|O\|_\infty\le1$. The corresponding additive-error guarantee is polynomial for fixed precision and failure probability, with an improved bound for geometric locality. For centered readouts the ensemble improvement over the zero estimator is the variance retained by truncation. [Angrisani et al., 2025, Theorems 1–2, Definition 4, Theorem 17 Eq. (113), and Proposition 31 Eq. (204), arXiv v2](https://arxiv.org/html/2409.01706v2) (`angrisani2025classically`).

---

## 4. Theoretical Results & Derivations

### Result 1 — [DERIVED — UNVERIFIED] Haar projector, frame defect, and block errors

**Statement.** Pending maintainer verification. In block dimension $d_b\ge2$ equal to a power of two, set $D_b=d_b^2$, let $F$ swap the two copies, and let $\Pi_\pm=(I\pm F)/2$. For unnormalized Choi matrix $J_\nu$ in input–output order,
$$
\Phi_H(A)=\sum_{\sigma=\pm}\frac{\operatorname{Tr}[\Pi_\sigma A]}{\operatorname{Tr}[\Pi_\sigma]}\Pi_\sigma,\qquad
\Delta_2(\nu)=\mathbb E_{V,W\ {\rm iid}\sim\nu}|\operatorname{Tr}[V^\dagger W]|^4-2
=\|J_\nu-J_H\|_F^2.
$$
Putting $J=J_\nu-J_H$, the finite-dimensional bracket is
$$
\frac{\|J\|_1}{D_b}\le \varepsilon_{\mathrm{add}}\le
\min\{2,\|\operatorname{Tr}_{\rm out}|J|\|_\infty\},\qquad
\frac{\sqrt{\Delta_2}}{D_b}\le \varepsilon_{\mathrm{add}}\le\min\{2,\sqrt{D_b\Delta_2}\}.
$$
Under $\nu_q$ the exact defect scales as $q^2$ and the diamond error as $q$.

**Proof.** Haar invariance makes $\Phi_H$ a self-adjoint orthogonal projector onto the operators invariant under $V^{\otimes2}$. Distinct Pauli labels have distinct conjugation signs as characters of the Pauli group modulo phases. Invariance under Pauli conjugation therefore restricts this space to the span of $P\otimes P$. Then invariance under all unitaries makes the coefficient of each nonidentity $P\otimes P$ identical, since nonidentity Pauli strings have the same spectrum and can be mapped to each other. The identity and the swap are linearly independent invariants and span this two-dimensional space. Projection onto the two orthogonal sector projectors gives the displayed formula. Its eigenvalue multiplicities are $2$ for one and $d_b^4-2$ for zero.

The superoperator matrix of $\Phi_\nu$ is an average of unitary matrices representing two-copy conjugation. The trace of the product of one such matrix's adjoint and another is $|\operatorname{Tr}[V^\dagger W]|^4$. The Haar projector absorbs each representation matrix on both sides. Subtracting this rank-two projector therefore reduces the squared Frobenius norm by exactly $2$. Choi reshuffling preserves that norm. Applying the difference of channels to half of a normalized maximally entangled vector gives the lower diamond bound. For the upper bound split the Hermitian Choi matrix into positive and negative parts and use Kraus operators $K_+$ and $K_-$ for the respective CP maps. Stack their Kraus operators into one map $W$ and put a sign $+1$ or $-1$ on its corresponding environment sectors. The difference channel is the partial trace of $(I\otimes S_{\rm env})W A W^\dagger$, with $\|S_{\rm env}\|_\infty=1$ and $W^\dagger W=(\operatorname{Tr}_{\rm out}|J|)^\top$. Trace-norm contraction of the partial trace, also with an ancilla, gives the upper bound. Both channels have diamond norm one. Finally, $\|J\|_1\ge\|J\|_F$ and Cauchy–Schwarz over output indices gives $\|\operatorname{Tr}_{\rm out}|J|\|_\infty\le\sqrt{D_b}\|J\|_F$. The mixture difference is $qJ$.

For the exact shallow-block calculation, each embedded single-axis angle acts diagonally on Choi vector indices in the corresponding Pauli eigenbasis with charges given by sums of the two copy eigenvalues divided by two, possibly with a reversed sign from transposition. Differences of these charges are integers. The uniform-angle integral removes every entry with a nonzero charge difference and keeps the charge-diagonal sectors. Applying these averages in circuit order to the CX Choi matrix gives the exact shallow-block moment used in the CSV. The empirical potential instead averages distinct sample pairs, so its estimate of the defect can fluctuate below zero. $\square$

### Result 2 — [DERIVED — UNVERIFIED] Geometry, Pauli moments, and exact contraction

**Statement.** Pending maintainer verification. In Assumptions 1–3, the exact second moments $F_H=\mathbb E_{U\sim\mu_{\rm ref}}[f_U(\mathbf x)^2]$ and $G_H=\mathbb E_{U\sim\mu_{\rm ref}}[g_U(\mathbf x)^2]$ are the circuit variances at every fixed product input. Both are given by a backward Markov recursion. In particular,
$$
3^{-w}\le F_H\le\min\{1,2^w15^{-r_{\mathrm{out}}}\},\qquad
a_jp_{\rm hit}3^{-w}\le G_H\le\min\{a_jp_{\rm hit},2^w15^{-r_{\mathrm{out}}}\}.
$$
Here $p_{\rm hit}$ is the probability that the active Pauli includes $j$ at the probe in the unfiltered recursion, $a_j=2/3$ if a suffix block touches $j$, and $a_j=1$ otherwise. If $j$ lies in the backward cone at the probe, $p_{\rm hit}\ge(4/5)^{L_{\mathrm{depth}}-t}$. Outside that cone the derivative is identically zero. Dense contraction of the restricted statevector uses $4B_{\mathrm{cone}}2^w$ as a gate-work proxy per input, plus $\mathcal O(2^w+w)$ for product initialization and the final parity expectation.

**Proof.** A gate disjoint from the current observable support cancels in Heisenberg conjugation. Induction over the matchings proves the cone recursion and allows the product-state input to be restricted to its $w$ sites. A retained gate performs $2^{w-2}$ dense $4$ by $4$ vector products, giving the stated multiply-accumulate count. The product vector and parity weights can each be built by successive doubling.

For a nonidentity local Pauli $P$, Haar averaging $V^\dagger P V$ gives zero. Its expansion in nonidentity Paulis has diagonal coefficient covariance by Pauli sign symmetry. The variance is the same for each output label by unitary invariance and equals $1/(d_b^2-1)$ because the coefficients have squared sum one. The full transfer identity also has zero mixed covariance between distinct input labels, by the same sign argument on the other side of $V$. More precisely, for normalized transfer entries $R_{Q,P}=d_b^{-1}\operatorname{Tr}[Q V^\dagger P V]$ with both labels nonidentity, $\mathbb E_{V\sim\mu_H}[R_{Q,P}R_{Q',P'}]=\mathbf 1_{\{Q=Q',\,P=P'\}}/(d_b^2-1)$. The local identity is unchanged, with mixed expectations zero. The full first matching makes the reference averaged forward state $I_n/d$ before the probe, and unitary conjugation preserves that state. Thus both circuit means are zero.

Start the backward recursion with mass one on $S$. For each pair, a nonempty local mask redistributes its mass to left, right and both with probabilities $(1/5,1/5,3/5)$, by counting the $3,3,9$ nonidentity two-site Pauli labels with those masks. Empty masks stay empty. In the gradient calculation, at the cut insert $\mathcal K(A)=i[G,A]$. It kills $I_j,X_j$ and sends $Y_j,Z_j$ to signed, distinct Pauli labels. If a suffix block has ever touched an occupied $j$, its label there is uniform conditional on the support path, giving the $2/3$ filter on occupied masks. If all suffix blocks miss $j$, its label remains the original $Z_j$ when occupied. In either case, inserting the filter leaves a diagonal second moment in the Pauli expansion. At the input, the full first matching has randomized all active labels. On a pure product input, the three squared single-site Bloch coordinates sum to one, so the terminal contraction of a mask $A$ is $3^{-|A|}$. This proves the recursion and the mass-based bounds. For a probe in the backward cone, select one time-ordered path from $S$ to $j$. Whenever its occupied site enters a matched edge, the intended next site remains occupied with probability $4/5$. Idle steps preserve it. Multiplication of these conditional bounds gives the claimed hit probability.

The first backward layer makes the full Pauli distribution have maximal atom $15^{-r_{\mathrm{out}}}$. Later gates act by doubly stochastic transitions and the probe maps surviving labels injectively, so no update increases that maximum. The sum of squared terminal overlaps over all Pauli labels on the cone is $2^w$ for a pure product input. This proves the other upper bounds. In the separate control with independent global $2$-designs on both sides of the probe, the same label argument uses $d^2-1$ nonidentity labels. A fraction $(d^2/2)/(d^2-1)$ anticommutes with $X_j$. Averaging the terminal square over nonidentity labels gives $(d-1)/(d^2-1)=1/(d+1)$. Hence the global controls are $F_{\rm Haar}=1/(d+1)$ and $G_{\rm Haar}=d^2/[2(d^2-1)(d+1)]$. $\square$

**[DERIVED — UNVERIFIED] Geometry consequences (pending maintainer verification).** A radius-$L_{\mathrm{depth}}$ neighborhood contains the cone, and $B_{\mathrm{cone}}\le L_{\mathrm{depth}}\lfloor w/2\rfloor$. For an interval on a line, $w\le \min(n,k+2L_{\mathrm{depth}})$, improved to $k+L_{\mathrm{depth}}$ for a boundary interval. For separated line sites, $w\le\min(n,k(2L_{\mathrm{depth}}+1))$. For a square-grid geometry the $\ell_1$ ball has $1+2L_{\mathrm{depth}}(L_{\mathrm{depth}}+1)$ sites before boundary clipping, giving that number times $k$ as an upper bound, capped by $n$. For lower widths, every line edge occurs in each two-layer period and every grid edge in each four-layer period. One can traverse at least one prescribed shortest-path edge per full period, so the cone includes the union of balls of radii $\lfloor L_{\mathrm{depth}}/2\rfloor$ and $\lfloor L_{\mathrm{depth}}/4\rfloor$, respectively. Pairwise separations greater than twice those radii, with unclipped balls or only constant-fraction clipping, give $w=\Theta(k L_{\mathrm{depth}})$ and $\Theta(k L_{\mathrm{depth}}^2)$. At logarithmic depth and $k=\Theta(\log_2 n)$ these yield dense contraction costs with exponents $\Theta((\log_2 n)^2)$ and $\Theta((\log_2 n)^3)$, respectively, for that algorithm in the unsaturated regime. The contiguous line gives polynomial work and inverse-polynomial bounds for $F_H$ and a causally reachable gradient. Result 2 also yields an exponential bound when $w=n$ and $r_{\mathrm{out}}=n/2-o(n)$, since $2/\sqrt{15}<1$. Constants in these geometry statements depend only on the stated depth and support coefficients and on the clipping fraction.

### Result 3 — [DERIVED — UNVERIFIED] Additive and relative perturbation budgets

**Statement.** Pending maintainer verification. With $E=\sum_{i=1}^{b}\varepsilon_{\mathrm{add},i}$, the differences in the raw $f^2$ and $g^2$ moments are each at most $E$. They are variance differences when the exact first matching is unchanged. If that matching changes, the reference means are still zero and the perturbed variance lies between the reference variance minus $E+E^2$ and the reference variance plus $E$.

Define the Choi-relative error $\varepsilon_{\mathrm{rel},i}$ by $(1-\varepsilon_{\mathrm{rel},i})J_H\preceq J_i\preceq(1+\varepsilon_{\mathrm{rel},i})J_H$. For squared amplitudes use instead the positive Gram matrix
$$
\Gamma_\nu=\mathbb E_{V\sim\nu}
\big|\operatorname{vec}_{\rm row}(V^\top\otimes V^\dagger)\big\rangle
\big\langle\operatorname{vec}_{\rm row}(V^\top\otimes V^\dagger)\big|,
$$
where $\operatorname{vec}_{\rm row}$ stacks rows in order. If $a_i\Gamma_H\preceq\Gamma_i\preceq c_i\Gamma_H$ with $0\le a_i\le c_i$, each squared moment is between $\prod_i a_i$ and $\prod_i c_i$ times its reference value. This holds for centered variances with unchanged zero means and for the input variance of the fixed circuit averaged over the draws. With $b>0$, symmetric square-Gram tolerances at most $1/(2b)$ give factors in $[1/2,e^{1/2}]$. For $b=0$ both factors are one.

**Proof.** Use a hybrid circuit that changes one block at a time. For the expectation square propagate $\rho(\mathbf x)^{\otimes2}$ forward and pair it with $O_S^{\otimes2}$, using $\|\rho(\mathbf x)^{\otimes2}\|_1=\|O_S^{\otimes2}\|_\infty=1$. Independence gives a composition of embedded two-copy channels. Mixed-unitary gates are trace-norm contractions even with spectators, and the forward derivative insertion $-i[G,\cdot]$ has induced trace norm, also with any spectators, at most $2\|G\|_\infty=1$. On both copies the insertion therefore also has norm at most one. The triangle inequality yields $E$ for each square. The one-copy channel difference is obtained by attaching a normalized second input and tracing out its output, so its diamond error is at most that of the two-copy channel. The same hybrid argument gives an error at most $E$ in each mean. Subtracting the squared means proves the variance interval. When the first exact matching remains, both circuit means are still zero.

The Choi order controls positive contractions with that Choi matrix. For a squared readout or gradient, condition on all gates except block $i$. Backward conjugation by $V$ maps $A$ to $V^\dagger A V$, with superoperator matrix $V^\top\otimes V^\dagger$ in column stacking. The scalar readout or derivative is thus a linear functional of the entries of this matrix. Its square is the squared absolute value of the functional, whose conditional expectation is a positive quadratic form in $\Gamma_i$. Applying the two inequalities to that form one block at a time proves the factor bounds. The same argument applies to $(f_U(\mathbf x)-f_U(\mathbf x'))^2/2$, whose iid input average is the input variance. The two Gram representations rearrange entries of the same balanced moment. For either positive Gram matrix, the least symmetric tolerance is the largest absolute eigenvalue of the difference whitened on the Haar support, provided the candidate has that support or a subspace of it. The same support containment holds for both realignments because a linear functional that vanishes in Haar mean square vanishes on every unitary by continuity and full Haar support. Conjugating the order inequalities by the inverse square root on that support then gives eigenvalue bounds for the whitened difference and their converse. Apply this test to the square Gram to obtain the factors used here. For $0\le\eta\le1/(2b)$, $(1-\eta)^b\ge1-b\eta\ge1/2$ and $(1+\eta)^b\le e^{b\eta}$.

Damping can sharpen the additive budget. For an expectation-square hybrid term write the difference as $\langle O_S^{\otimes2},\,\mathcal L_i\mathcal D_i\mathcal R_i(\rho^{\otimes2})\rangle_F$ on the cone, with $\mathcal D_i$ the embedded two-copy block difference. Let $\mathcal P_\perp$ project orthogonally away from the full-cone $I,F$ space. Each unitary conjugation on two copies fixes both $I,F$ in both directions, so $\mathcal D_i=\mathcal P_\perp\mathcal D_i\mathcal P_\perp$. The absolute value of the term is bounded by
$$
\sqrt{\Delta_{2,i}}\,
\|\mathcal P_\perp\mathcal L_i^\dagger(O_S^{\otimes2})\|_F\,
\|\mathcal P_\perp\mathcal R_i(\rho^{\otimes2})\|_F .
$$
Indeed the local induced Frobenius norm is bounded by the Frobenius norm of its superoperator matrix, $\sqrt{\Delta_{2,i}}$, and embedding tensors it with the identity superoperator, preserving the induced norm. The bound also applies with the derivative insertion included in the appropriate leg. For an expectation, a stretch of exact layers preserving $I,F$ that contracts the complement by factors $s_1,\ldots,s_h$ contributes their product. An output-adjacent block has no such downstream stretch. This is a conditional damping statement that allows different cone sizes and different upstream contraction.

If a positive exact local gradient variance is $\gamma_n$, the sufficient additive half-margin is $E\le\gamma_n/2$ at unchanged mean. Thus $\gamma_n\ge C n^{-a}$ allows uniform additive tolerance $C n^{-a}/(2b)$. If $F_H,G_H\le C 2^{-cn}$, the uniform additive budget $E\le C 2^{-cn}$ preserves both upper scales and, by Result 4, the centered information upper scale. A worst-case example for a dimension-growing design block shows why a generic absolute-error guarantee can require exponential accuracy. Take the entire suffix to be Haar on $d$ dimensions with probability $1-q$, and identity with probability $q$, with product input, no prefix, and $O=(Y_j+Z_j)/\sqrt{2}$. On the deterministic arm $f=\cos(x_j)/\sqrt{2}$ and $g=-\cos(x_j)/\sqrt{2}$, while on the Haar arm both circuit means vanish. The mixture has average circuit gradient variance at least $q(1-q)/4$ by the between-arm variance, and average information at least $q/8$ by the deterministic arm and Result 4. In the Haar arm $F_H=1/(d+1)$, and averaging the normalized nonidentity coefficient covariance against the traceless derivative input gives $G_H\le d/(d^2-1)$, since the input derivative has squared Frobenius norm at most one. The diamond error is at most $2q$ by convexity. This example establishes worst-case sensitivity under a single global design-block perturbation. An exponential *necessary* tolerance for a particular two-qubit block of a local circuit still requires a lower bound on its contribution after the surrounding circuit. $\square$

### Result 4 — [DERIVED — UNVERIFIED] Binary information, prediction risk, and shots

**Statement.** Pending maintainer verification. For fixed $U$ put $\mu_U=\mathbb E_X[f_U(X)]$, $v_U=\operatorname{Var}_X[f_U(X)]$, and $\pi_Y=\Pr[Y=1]$. For the centered population in Assumption 2,
$$
\tfrac12 v_U\le I(X;B\mid U)\le(\ln 2)v_U,\qquad
I(X;B^{M_{\mathrm{shots}}}\mid U)\le M_{\mathrm{shots}}(\ln2)v_U .
$$
For any marginal $|\mu_U|<1$, the single-shot upper bound $I(X;B\mid U)\le v_U/(1-\mu_U^2)$ holds and the lower bound remains $v_U/2$. At $|\mu_U|=1$ the bit is constant. The following risk comparisons use the best constant classifier for zero-one loss and best constant probability for Brier loss:
$$
\begin{aligned}
\big[\min(\pi_Y,1-\pi_Y)-\Pr[B\ne Y\mid U]\big]_+
&\le \sqrt{v_U\,\pi_Y(1-\pi_Y)},\\
\big[\pi_Y(1-\pi_Y)-\mathbb E_{X,Y}[(p_U(X)-Y)^2]\big]_+
&\le \big[\sqrt{v_U\,\pi_Y(1-\pi_Y)}-v_U/4\big]_+ .
\end{aligned}
$$
Under Assumptions 1–2, $\mathbb E_{U\sim\mu_{\rm ref}}[v_U]=F_H$. The readout mean is zero for each fixed $U$, including the perturbed ensemble.

**Proof.** The product input average is $I_n/d$ because each uniform angle has zero mean sine and cosine. Therefore $\mu_U=\operatorname{Tr}[O_S]/d=0$ at every circuit, and the input variance is the raw input second moment. For a fair reference bit,
$$
\ln2-h((1+z)/2)=\sum_{r\ge1}\frac{z^{2r}}{(2r)(2r-1)},\qquad |z|\le1.
$$
This follows by integrating the series for $\tfrac12\ln((1+z)/(1-z))$ and taking the endpoint limit. The first coefficient is $1/2$, and the coefficients sum to $\ln2$ by evaluating at $z=1$. Averaging the resulting bounds over $X$ proves the centered inequality. For a general marginal $a=(1+\mu_U)/2$, the information is the average Bernoulli divergence to $\operatorname{Bern}(a)$. Its second derivative as a function of $p$ is $1/[p(1-p)]\ge4$ and its value and slope at $a$ vanish, proving the lower bound. Using $\ln u\le u-1$ in the divergence gives the upper bound $(p-a)^2/[a(1-a)]$. At an endpoint $a\in\{0,1\}$, boundedness forces $p_U(X)=a$ almost surely. For repeated bits compare the conditional iid distribution to the product of their marginal one-shot laws. The expected divergence to that reference is $M_{\mathrm{shots}}I(X;B\mid U)$ and equals the transcript mutual information plus the nonnegative divergence of the transcript marginal to the reference. This follows by inserting the transcript marginal into the log ratio and gives the shot bound.

A randomized constant prediction with probability $\mathbb E_X[p_U(X)]$ has misclassification risk at least $\min(\pi_Y,1-\pi_Y)$. Its improvement when replaced by the input-dependent Bernoulli bit is $2\operatorname{Cov}_{X,Y}(p_U(X),Y)=\operatorname{Cov}_{X,Y}(f_U(X),Y)$, bounded by Cauchy–Schwarz. Expanding the Brier square around the best constant $\pi_Y$ shows that its improvement is $2\operatorname{Cov}_{X,Y}(p_U(X),Y)-v_U/4-(\mathbb E_X[p_U(X)]-\pi_Y)^2$, giving the second inequality. Applying the same entropy argument with $X$ replaced by $Y$, and using that its conditional success probability is $\mathbb E[p_U(X)\mid Y]$, gives label information bounded by input information because the binary entropy is concave.

For the probe, expanding the Pauli rotation in sine and cosine makes $f_\theta=A_0+A_c\cos\theta+A_s\sin\theta$ for fixed gates and input. Thus $g_U=(f_+-f_-)/2$ for shifts $\pm\pi/2$. With $M_{\mathrm{shots}}$ independent $\pm1$ outcomes at each shift, the unbiased estimator has conditional variance $(2-f_+^2-f_-^2)/(4M_{\mathrm{shots}})\le1/(2M_{\mathrm{shots}})$. If both shifted means have absolute value at most $r_0<1$, this variance is at least $(1-r_0^2)/(2M_{\mathrm{shots}})$. If the ensemble rms gradient scale is $\sqrt{G_H}$ with $G_H>0$, demanding mean estimator variance at most $G_H$ is guaranteed by $M_{\mathrm{shots}}\ge1/(2G_H)$ and under that uniform readout margin requires $M_{\mathrm{shots}}\ge(1-r_0^2)/(2G_H)$. The criterion controls the estimator variance averaged over the circuit ensemble. $\square$

**[DERIVED — UNVERIFIED] Joint budgets (pending maintainer verification).** Let $\mu_{\rm app}$ be the perturbed circuit law. Combining Results 3–4 gives an information interval $\tfrac12[F_H-E]_+\le\mathbb E_{U\sim\mu_{\rm app}}[I(X;B\mid U)]\le(\ln2)(F_H+E)$. Under the symmetric square-Gram budget, the same quantity lies between $F_H/4$ and $e^{1/2}(\ln2)F_H$. The gradient variance lies between $G_H/2$ and $e^{1/2}G_H$ at unchanged zero mean. These constants follow by averaging the pointwise information bounds over circuits and substituting the corresponding second-moment bounds. In particular, the contiguous logarithmic cone with a causally reachable probe has inverse-polynomial ensemble information and gradient variance under the square-Gram budget. The same budget preserves exponential upper bounds in the global-support regime of Result 2.

### Result 5 — [DERIVED — UNVERIFIED] Gatewise Pauli truncation, exact error, and work

**Statement.** Pending maintainer verification. Let $\kappa\ge k$ and $N_\kappa(w)=\sum_{u=0}^{\min(\kappa,w)}3^u\binom wu$. For a fixed circuit, backward Pauli propagation without truncation gives $f_U(\mathbf x)$ exactly in exact arithmetic. Under Assumptions 1–2, let $F_{H,\kappa}$ be the terminal weighted mass of the Result 2 recursion that drops masks of weight above $\kappa$ after **each gate**. The ensemble MSE of this gatewise estimator at a fixed product input is $F_H-F_{H,\kappa}$. Its extension count is bounded by $15B_{\mathrm{cone}}N_\kappa(w)$, and the number of merged live terms by $N_\kappa(w)$.

**Proof.** Expand the Heisenberg observable in Pauli labels. Each active local label has at most $15$ successors, and idle labels pass through. Merging equal keys sums precisely the coefficients of all surviving paths. Contract each terminal Pauli with the product of its input Bloch components, which gives exact readout when every path is retained. The weight cap after each gate is exactly a filter on the retained paths. For the error square, use the gate transfer second-moment identity of Result 2 on each independently drawn block. Distinct paths have a first differing gate transition. At that gate the input or output labels differ, making the mixed moment zero. The error square therefore sums the omitted path masses against terminal squared overlaps. The weight filters depend only on masks, so uniformity of terminal labels conditional on the retained or rejected mask path gives the same $3^{-|A|}$ weight as in Result 2. The formula applies to the specified gatewise truncation. Counting the supported Pauli labels and extensions per retained gate proves the work and space counts. The full arithmetic cost also includes key sorting and terminal contraction. A comparison sort on at most $16N_\kappa(w)$ candidates per gate and terminal product evaluation for each of at most $N_\kappa(w)$ labels give arithmetic work of order $B_{\mathrm{cone}}N_\kappa(w)\log_2(2N_\kappa(w))+w N_\kappa(w)$ with fixed two-qubit matrix size, apart from label encoding costs. For $\kappa=\Theta(\log_2 n)$ and $w$ bounded by a power of $\log_2 n$, the extension bound is $2^{\mathcal O(\log_2 n\log_2\log_2 n)}$ by $N_\kappa(w)\le(\kappa+1)(3w)^\kappa$. This is an upper bound on work at the specified cutoff. Accuracy at that cutoff is a separate question. $\square$

### Conjecture / Hypothesis — [OPEN HYPOTHESIS] Simultaneous signal and classical cost

**Statement.** The registry's `OQ-013` asks whether a scattered mesoscopic support family can maintain inverse-polynomial $G_H$ and readout information while escaping efficient classical estimation at the precision needed to resolve that signal. Result 2 allows larger cone widths in the scattered geometries and Result 5 bounds one estimator's work and error. Neither implies a lower bound on classical complexity. The registered `OQ-014` asks whether the local-versus-global tolerance asymmetry persists with geometry-dependent observable-adjacent defects. Result 3 proves sufficient budgets for the two norms with their respective hypotheses. A general necessity claim for two-qubit defects, or a universal ordering of final versus interior sensitivity, remains open. [Open-question registry](../OPEN_QUESTIONS.md)

---

## 5. Limitations, Edge Cases & Open Questions

- [DERIVED — UNVERIFIED] Pending maintainer verification. $G_H$ refers to a single probe at initialization. Reachability is essential for any positive lower bound. A common lower bound for $G_H$ and $F_H$ through $w$ can become quasipolynomial or weaker on a scattered cone even if the realized moments are larger.
- [DERIVED — UNVERIFIED] Pending maintainer verification. The readout proof requires a balanced population for its strongest upper bound. The simulation records both empirical input MI and divergence to a fair bit because a finite input panel can have a nonzero readout mean. The latter equals input MI plus the divergence of the marginal bit to a fair bit, by splitting the log ratio at the marginal. These bounds concern the chosen single-copy measurement and its repetitions. The deterministic threshold, arbitrary POVMs, adaptive protocols and learning generalization bounds require separate analysis. The fixed binary result here leaves the repository's broader `OQ-003` review pending. [Fixed binary-readout review](../../escalations/ESC-004-tradeoff-theorems-3-5-hypothesis-defects.md)
- The saved grid uses $2\times4$, $3\times4$, and $4\times4$ layouts. Across $n=8,12,16$ most scattered cones already cover the register, and the earliest and latest substitutions change different numbers of active pairs. The number of active blocks and the substitution depth therefore vary together in the paired comparisons.
- The truncation comparison uses $0.05$ absolute MSE and a fixed work cap. The zero predictor already achieves that MSE in all six locked cells. This tolerance can exceed the entire readout signal. Signal-resolving precision and asymptotic runtime ordering remain open.
- Pending maintainer verification covers all original derivations and the registered hypotheses. Dankert and McClean have no standalone notes at the requested paths, so their primary texts and repository manuscript citations supply the anchors. Cerezo's published equation numbering is recorded in §3.

---

## 6. Supporting Simulations

[Simulation README](../../simulations/mesoscopic-support-2design/README.md) · [Saved artifacts](../../simulations/mesoscopic-support-2design/results/) · [Run summary](../../simulations/mesoscopic-support-2design/results/summary_metrics.json)


### Support, depth, and readout

The full sweep contains 2,484 rows across eight CSVs. The source files are listed with their saved row counts.

| Saved CSV | Data rows |
| --- | --- |
| [approximate_sweep.csv](../../simulations/mesoscopic-support-2design/results/approximate_sweep.csv) | 864 |
| [approximation_checks.csv](../../simulations/mesoscopic-support-2design/results/approximation_checks.csv) | 864 |
| [block_moments.csv](../../simulations/mesoscopic-support-2design/results/block_moments.csv) | 16 |
| [classical_surrogates.csv](../../simulations/mesoscopic-support-2design/results/classical_surrogates.csv) | 243 |
| [classification.csv](../../simulations/mesoscopic-support-2design/results/classification.csv) | 81 |
| [global_frame_potentials.csv](../../simulations/mesoscopic-support-2design/results/global_frame_potentials.csv) | 8 |
| [support_sweep.csv](../../simulations/mesoscopic-support-2design/results/support_sweep.csv) | 405 |
| [weingarten_spectrum.csv](../../simulations/mesoscopic-support-2design/results/weingarten_spectrum.csv) | 3 |

The following slices use the locked depth, with all three geometries at mesoscopic $k$ and additional local and global endpoints at $n=16$. Each sampled column is the arithmetic mean of the three seed rows in `support_sweep.csv`. Within a seed, the circuit variances average eight per-input variance estimates across eight circuits with `ddof=1`. The data variances and MI average across circuits using their own eight-input empirical distributions. The exact columns are seed-independent. Displayed sampled and support-moment summaries use eight significant digits.

| $n$ | Depth | Geometry | $k$ | $w$ | $B_{\mathrm{cone}}$ | Exact $F_H$ | Exact $G_H$ | Sample circuit $\operatorname{Var}(f)$ | Sample circuit $\operatorname{Var}(g)$ | Sample data variance | Sample input MI (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 6 | line_contiguous | 3 | 8 | 15 | 0.02688215 | 0.01425763 | 0.028581154 | 0.021225961 | 0.024976437 | 0.012708229 |
| 8 | 6 | line_strided | 3 | 8 | 19 | 0.0035196978 | 0.0017863574 | 0.0034370248 | 0.0019929254 | 0.0030769143 | 0.0015428242 |
| 8 | 6 | grid_scattered | 3 | 8 | 17 | 0.0041281245 | 0.0014713374 | 0.0027931255 | 0.0015692687 | 0.0026586163 | 0.0013315636 |
| 12 | 8 | line_contiguous | 4 | 12 | 32 | 0.0048856917 | 0.0023797455 | 0.0054905005 | 0.0025909454 | 0.0054596827 | 0.0027411271 |
| 12 | 8 | line_strided | 4 | 12 | 41 | 0.00023287926 | 0.00011068047 | 0.00025458796 | 8.5888177e-05 | 0.00022184813 | 0.00011094276 |
| 12 | 8 | grid_scattered | 4 | 12 | 32 | 0.00027246186 | 0.00012169819 | 0.00033763416 | 0.00013290347 | 0.00030441273 | 0.00015223848 |
| 16 | 8 | line_contiguous | 4 | 12 | 32 | 0.0048856917 | 0.0023797455 | 0.0048885927 | 0.0022366705 | 0.0040927955 | 0.0020522228 |
| 16 | 8 | line_strided | 4 | 16 | 53 | 1.5911353e-05 | 7.6055012e-06 | 1.9578451e-05 | 6.9217464e-06 | 1.8684761e-05 | 9.3425119e-06 |
| 16 | 8 | grid_scattered | 4 | 16 | 42 | 2.8303751e-05 | 1.1358768e-05 | 2.5967343e-05 | 1.0043007e-05 | 2.1393668e-05 | 1.0697009e-05 |
| 16 | 8 | line_contiguous | 1 | 8 | 16 | 0.033344 | 0.017386701 | 0.036469933 | 0.014778309 | 0.032919713 | 0.016709081 |
| 16 | 8 | line_strided | 1 | 8 | 16 | 0.033344 | 0.017386701 | 0.028192775 | 0.015056019 | 0.023002109 | 0.011714749 |
| 16 | 8 | grid_scattered | 1 | 16 | 22 | 0.012849999 | 0.0050725752 | 0.010238405 | 0.0027028762 | 0.0090396872 | 0.0045480793 |
| 16 | 8 | line_contiguous | 8 | 16 | 48 | 0.00031731726 | 0.00015055525 | 0.00031885324 | 0.00013851938 | 0.00030105272 | 0.00015057797 |
| 16 | 8 | line_strided | 8 | 16 | 59 | 1.4146541e-05 | 6.7106799e-06 | 1.5626598e-05 | 7.5791485e-06 | 1.3085871e-05 | 6.5430548e-06 |
| 16 | 8 | grid_scattered | 8 | 16 | 45 | 1.5059776e-05 | 6.9495451e-06 | 1.4275016e-05 | 6.5555576e-06 | 1.304916e-05 | 6.5246344e-06 |
| 16 | 8 | line_contiguous | 16 | 16 | 60 | 1.4113709e-05 | 6.695116e-06 | 1.2552662e-05 | 7.332914e-06 | 1.2024622e-05 | 6.0123521e-06 |
| 16 | 8 | line_strided | 16 | 16 | 60 | 1.4113709e-05 | 6.695116e-06 | 1.4557695e-05 | 7.4121999e-06 | 1.1601936e-05 | 5.801036e-06 |
| 16 | 8 | grid_scattered | 16 | 16 | 48 | 1.4423421e-05 | 6.6675055e-06 | 1.1841451e-05 | 5.7345803e-06 | 9.5948296e-06 | 4.797454e-06 |

| $n$ | Global Haar expectation variance | Global Haar gradient variance |
| --- | --- | --- |
| 8 | 0.0038910505836575876 | 0.0019455549786418225 |
| 12 | 0.000244081034903588 | 0.00012204052472597612 |
| 16 | 1.5258556235409006e-05 | 7.6292781194808325e-06 |

At $n=16,k=4$, the boundary interval has $w=12$ and mean input information $0.0020522228$ nats. The line-strided and grid-scattered cones have $w=16$ and mean input information $9.3425119\times10^{-6}$ and $1.0697009\times10^{-5}$ nats, respectively. The corresponding exact gradient variances are $0.0023797455$, $7.6055012\times10^{-6}$ and $1.1358768\times10^{-5}$.

### Frame potential and spectral controls

The block estimates use 384 draws per row. The global frame controls use 192 draws per row. The spectrum table computes analytic multiplicities and tests the action numerically on the span of $I,F$.

| Euler gates | Mixture $q$ | Empirical frame potential | Exact $\Delta_2$ | Diamond lower | Diamond upper | $\varepsilon_{\rm rel}$ | Square-Gram tolerance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.0 | 2.033364271 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0.1 | 2.341870566 | 0.31 | 0.1850752033 | 0.197383584 | 2.7 | 4.5 |
| 1 | 0.5 | 8.977019667 | 7.75 | 0.9253760164 | 0.98691792 | 13.5 | 22.5 |
| 1 | 1.0 | 32.79438054 | 31 | 1.850752033 | 1.97383584 | 27 | 45 |
| 2 | 0.0 | 2.033364271 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0.1 | 2.039110877 | 0.0225390625 | 0.0721875 | 0.1666666667 | 0.5 | 0.65 |
| 2 | 0.5 | 2.486805352 | 0.5634765625 | 0.3609375 | 0.8333333333 | 2.5 | 3.25 |
| 2 | 1.0 | 4.319992908 | 2.25390625 | 0.721875 | 1.666666667 | 5 | 6.5 |
| 3 | 0.0 | 2.033364271 | 0 | 0 | 0 | 0 | 0 |
| 3 | 0.1 | 2.030558399 | 0.009460449219 | 0.04958333333 | 0.14 | 0.275 | 0.65 |
| 3 | 0.5 | 2.18263046 | 0.2365112305 | 0.2479166667 | 0.7 | 1.375 | 3.25 |
| 3 | 1.0 | 2.898372808 | 0.9460449219 | 0.4958333333 | 1.4 | 2.75 | 6.5 |
| 4 | 0.0 | 2.033364271 | 0 | 0 | 0 | 0 | 0 |
| 4 | 0.1 | 2.014159133 | 0.002390289307 | 0.0227734375 | 0.05 | 0.1 | 0.275 |
| 4 | 0.5 | 2.094454997 | 0.05975723267 | 0.1138671875 | 0.25 | 0.5 | 1.375 |
| 4 | 1.0 | 2.226775274 | 0.2390289307 | 0.227734375 | 0.5 | 1 | 2.75 |

| $n$ | Depth | Ensemble | Draws | Empirical frame potential | Empirical defect |
| --- | --- | --- | --- | --- | --- |
| 2 | 0 | haar | 192 | 1.9990576060976655 | -0.0009423939023345262 |
| 2 | 2 | brickwork | 192 | 2.023016055644873 | 0.023016055644872857 |
| 2 | 4 | brickwork | 192 | 1.9592738343969076 | -0.04072616560309239 |
| 2 | 8 | brickwork | 192 | 1.9881078889872974 | -0.0118921110127026 |
| 4 | 0 | haar | 192 | 2.006840096828835 | 0.006840096828835129 |
| 4 | 2 | brickwork | 192 | 2.747067133741755 | 0.7470671337417549 |
| 4 | 4 | brickwork | 192 | 2.163674004572766 | 0.16367400457276604 |
| 4 | 8 | brickwork | 192 | 1.969767756060746 | -0.030232243939253944 |

| $n$ | Moment dimension | One multiplicity | Zero multiplicity | Max fixed-space action error |
| --- | --- | --- | --- | --- |
| 4 | 65536 | 2 | 65534 | 0.0 |
| 6 | 16777216 | 2 | 16777214 | 0.0 |
| 8 | 4294967296 | 2 | 4294967294 | 0.0 |

### Approximate blocks

The six nonzero-mixture groups below use the matched $q=0$ arm for the signed raw second-moment changes in the CSV. The table averages the absolute values of those changes over each group. The additive budget uses the per-block diamond **upper bound** times the active imperfect-block count. A half-margin passes when that budget is at most half the exact reference variance. The square-Gram check uses the separately whitened lower and upper generalized eigenvalue factors, exponentiated by the active block count, and tests the interval $[1/2,2]$ at the implementation's $10^{-12}$ tolerance.

| Layer | $q$ | Rows | Expectation half-margin | Gradient half-margin | Square factor of two | Mean absolute expectation-moment change | Mean absolute gradient-moment change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| interior | 0.1 | 108 | 0 | 0 | 9 | 0.0012817199 | 0.00068951573 |
| interior | 0.5 | 108 | 0 | 0 | 0 | 0.0045609559 | 0.0023789037 |
| interior | 1 | 108 | 0 | 0 | 0 | 0.0062691732 | 0.0047295639 |
| final | 0.1 | 108 | 36 | 36 | 60 | 0.00036519534 | 0.00027339885 |
| final | 0.5 | 108 | 36 | 36 | 36 | 0.0014935723 | 0.0013136477 |
| final | 1 | 108 | 36 | 36 | 36 | 0.0031496189 | 0.0023689362 |

The saved total is 108 gradient half-margins and 141 square factor-of-two checks among 648 nonzero-mixture rows. All 108 additive successes had zero active imperfect blocks. Of the 540 rows with active perturbations, 33 met the square factor-of-two check and none met either additive half-margin. The 216 $q=0$ controls all met both half-margins and the square factor-of-two check. The mean absolute paired changes were larger for the interior grouping at each $q$ in this sweep, where the active block counts also differed.

The next slice shows the seed means at $n=8,k=3,\ell=4$ from `approximate_sweep.csv`, including the shared $q=0$ reference.

| Layer | $q$ | Active blocks | Circuit $\operatorname{Var}(f)$ | Circuit $\operatorname{Var}(g)$ | Data variance | Input MI (nats) |
| --- | --- | --- | --- | --- | --- | --- |
| interior | 0 | 3 | 0.028581154 | 0.021225961 | 0.024976437 | 0.012708229 |
| interior | 0.1 | 3 | 0.028043916 | 0.020708304 | 0.024170236 | 0.012289541 |
| interior | 0.5 | 3 | 0.03272694 | 0.01919115 | 0.028627193 | 0.014593163 |
| interior | 1 | 3 | 0.035109684 | 0.017546484 | 0.031144844 | 0.015885602 |
| final | 0 | 1 | 0.028581154 | 0.021225961 | 0.024976437 | 0.012708229 |
| final | 0.1 | 1 | 0.028900356 | 0.020458566 | 0.025038468 | 0.012728309 |
| final | 0.5 | 1 | 0.025199317 | 0.014376378 | 0.022005291 | 0.011159585 |
| final | 1 | 1 | 0.021147909 | 0.011704603 | 0.017289454 | 0.0087472354 |

### Classical surrogates and the locked falsification check

Across all 243 surrogate rows, the exact light-cone contraction agreed with its full-register reference to a maximum absolute error of `1.7208456881689926e-15`. The budget was 2,000,000 extensions per circuit, exceeded in 108 rows. The counter records the whole candidate batch that crossed the cap, so an aborted row can record more than 2,000,000 attempted extensions. Mean MSE below is available only when all three seed runs completed. Work is the maximum extension count across seeds versus $4B_{\rm cone}2^w$ for exact state evolution, with neither quantity measuring wall time.

| $n$ | Geometry | $k$ | Cutoff | Max extensions | Exact work | Mean PP MSE | Mean zero MSE | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | line_strided | 3 | 3 | 168405 | 19456 | 0.002422814188300314 | 0.0024505257724821766 | Selected, work exceeds exact |
| 8 | line_strided | 3 | 4 | 1016205 | 19456 | 0.0025386106989647565 | 0.0024505257724821766 | MSE ≤ 0.05, higher work |
| 8 | grid_scattered | 3 | 3 | 161250 | 17408 | 0.0031280892088351602 | 0.002935586704339702 | Selected, work exceeds exact |
| 8 | grid_scattered | 3 | 4 | 920355 | 17408 | 0.003090037680517159 | 0.002935586704339702 | MSE ≤ 0.05, higher work |
| 12 | line_strided | 4 | 4 | 2151600 | 671744 | Unavailable | 0.0003518613064387045 | Budget exceeded |
| 12 | line_strided | 4 | 5 | 2628015 | 671744 | Unavailable | 0.0003518613064387045 | Budget exceeded |
| 12 | grid_scattered | 4 | 4 | 2125545 | 524288 | Unavailable | 0.0003810259902372961 | Budget exceeded |
| 12 | grid_scattered | 4 | 5 | 2670405 | 524288 | Unavailable | 0.0003810259902372961 | Budget exceeded |
| 16 | line_strided | 4 | 4 | 2026455 | 13893632 | Unavailable | 0.000015567959059081715 | Budget exceeded |
| 16 | line_strided | 4 | 5 | 2566860 | 13893632 | Unavailable | 0.000015567959059081715 | Budget exceeded |
| 16 | grid_scattered | 4 | 4 | 2020695 | 11010048 | Unavailable | 0.000013690487264142114 | Budget exceeded |
| 16 | grid_scattered | 4 | 5 | 2553540 | 11010048 | Unavailable | 0.000013690487264142114 | Budget exceeded |

A cell qualifies only if every seed completes at a cutoff, the mean MSE is at most $0.05$, and the cheapest such cutoff uses fewer extensions than the exact work proxy. The finite-size criterion additionally requires slower $\log_2$ work growth than exact contraction on both adjacent size intervals for both geometries. At $n=8$, both cutoffs meet the MSE target and both exceed the exact proxy in each geometry. The selected line-strided run is the only trial to improve on the matched zero predictor. All locked $n=12,16$ trials exceeded the budget. No cell beats exact work, `finite_growth` is empty, and `finite_size_threshold_triggered` is false. Subexponential asymptotic scaling remains undetermined.

### Synthetic classification and independent circuit verification

The downstream classifier uses $Y=\mathbf{1}_{\{\cos x_0+0.5\cos x_1>0\}}$ with $m_{\rm train}=m_{\rm test}=128$ per cell. The frozen quantum features combine two circuits, each with the mesoscopic parity, all single-site parities, and the pair $(0,1)$. The random Fourier features use sampled single-coordinate frequencies and phases, and the width-two MLP uses $\cos(\mathbf x)$. All three match at $2n+5$ fitted parameters. All 81 fits converged. The table averages nine geometry–seed rows per $(n,\text{model})$. Threshold accuracy, expected Bernoulli accuracy, and information are computed from the fitted probabilities. For the quantum feature model these probabilities use a classical logistic head over exact expectations.

| $n$ | Model | Fitted parameters | Converged | Train Brier | Test Brier | Absolute Brier gap | Threshold accuracy | Bernoulli accuracy | Input MI (nats) | Label MI (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | frozen_pqc | 21 | 9 | 0.14329285 | 0.21932178 | 0.076028927 | 0.67100694 | 0.62522214 | 0.2148867 | 0.038691653 |
| 8 | rff | 21 | 9 | 0.043622196 | 0.076970498 | 0.033348302 | 0.89756944 | 0.81488665 | 0.34371938 | 0.22845742 |
| 8 | mlp | 21 | 9 | 0.012025344 | 0.02595179 | 0.013926446 | 0.97395833 | 0.92092757 | 0.49817251 | 0.41558281 |
| 12 | frozen_pqc | 29 | 9 | 0.13116351 | 0.22507164 | 0.093908134 | 0.66927083 | 0.62926601 | 0.24069799 | 0.039797825 |
| 12 | rff | 29 | 9 | 0.053986067 | 0.098299046 | 0.044312978 | 0.86631944 | 0.78768959 | 0.33016358 | 0.19792973 |
| 12 | mlp | 29 | 9 | 0.010721113 | 0.026399981 | 0.015678868 | 0.96788194 | 0.92015641 | 0.50082662 | 0.41473913 |
| 16 | frozen_pqc | 37 | 9 | 0.1083194 | 0.2349379 | 0.1266185 | 0.65538194 | 0.6369023 | 0.28773998 | 0.044752343 |
| 16 | rff | 37 | 9 | 0.029344229 | 0.086022034 | 0.056677805 | 0.88020833 | 0.82052993 | 0.38831551 | 0.23021049 |
| 16 | mlp | 37 | 9 | 0.0087327713 | 0.040816058 | 0.032083287 | 0.93923611 | 0.89952922 | 0.48059721 | 0.36827174 |

The three saved seed-42 Qiskit cases compare dense statevector, exact parity, tangent gradient versus parameter shift, and phase-aligned OpenQASM 3.0 round-trip state error. Saved versions are NumPy 2.4.6 and Qiskit 2.6.2. [Verification JSON](../../simulations/mesoscopic-support-2design/results/qiskit_verification.json)

| $n$ | Geometry | Euler gates | State error | Expectation error | Gradient error | QASM3 state error |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | line_contiguous | 0 | 1.3668035872266426e-16 | 9.020562075079397e-17 | 5.551115123125783e-17 | 9.80915185026648e-16 |
| 4 | grid_scattered | 1 | 1.1102230246251565e-16 | 2.7755575615628914e-17 | 8.326672684688674e-17 | 7.099407485460599e-16 |
| 6 | line_strided | 4 | 1.1775693440128314e-16 | 1.6653345369377348e-16 | 0 | 1.69732076915748e-15 |

---

## References

- `dankert2009exact` — Christoph Dankert, Richard Cleve, Joseph Emerson, and Etera Livine (2009). *Exact and approximate unitary 2-designs and their application to fidelity estimation*. Physical Review A 80, 012304. [DOI](https://doi.org/10.1103/PhysRevA.80.012304) · [arXiv:quant-ph/0606161](https://arxiv.org/abs/quant-ph/0606161).
- `mcclean2018barren` — Jarrod R. McClean, Sergio Boixo, Vadim N. Smelyanskiy, Ryan Babbush, and Hartmut Neven (2018). *Barren plateaus in quantum neural network training landscapes*. Nature Communications 9, 4812. [DOI](https://doi.org/10.1038/s41467-018-07090-4) · [arXiv:1803.11173](https://arxiv.org/abs/1803.11173).
- `cerezo2021cost` — M. Cerezo, Akira Sone, Tyler Volkoff, Lukasz Cincio, and Patrick J. Coles (2021). *Cost function dependent barren plateaus in shallow parametrized quantum circuits*. Nature Communications 12, 1791. [DOI](https://doi.org/10.1038/s41467-021-21728-w) · [arXiv:2001.00550](https://arxiv.org/abs/2001.00550).
- `ragone2024lie` — Michael Ragone, Bojko N. Bakalov, Frédéric Sauvage, Alexander F. Kemper, Carlos Ortiz Marrero, Martín Larocca, and M. Cerezo (2024). *A Lie algebraic theory of barren plateaus for deep parameterized quantum circuits*. Nature Communications 15, 7172. [DOI](https://doi.org/10.1038/s41467-024-49909-3) · [arXiv:2309.09342](https://arxiv.org/abs/2309.09342).
- `angrisani2025classically` — Armando Angrisani, Alexander Schmidhuber, Manuel S. Rudolph, M. Cerezo, Zoë Holmes, and Hsin-Yuan Huang (2025). *Classically estimating observables of noiseless quantum circuits*. Physical Review Letters 135, 170602. [DOI](https://doi.org/10.1103/PhysRevLett.135.170602) · [arXiv:2409.01706](https://arxiv.org/abs/2409.01706).

[Central bibliography](../../bibliography/references.bib)

---

## Pre-Submission Checklist (`AGENTS.md` §5)

- [x] The work directly supports theoretical research in Quantum Machine Learning to advance AI.
- [x] All repository activities remain strictly within research purposes.
- [x] Every external claim, theorem, and resource is accurately cited and verified.
- [x] Mathematical notation is consistent with [NOTATION.md](../../NOTATION.md).
- [x] Unresolved questions and original derivations pending maintainer verification are identified above.
