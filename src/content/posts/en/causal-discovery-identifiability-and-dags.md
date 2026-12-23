---
title: "Causal Discovery: Identifiability, Equivalence Classes, and DAGs"
description: "Understand unresolved directions, follow PC from skeletons to separating sets, derive the NOTEARS acyclicity constraint and gradient, and distinguish optimization from causal identification."
date: 2026-12-23T00:52:00Z
lang: en
translationKey: causal-discovery-identifiability-and-dags
tags: [Causal Discovery, PC, NOTEARS, Identifiability]
---

Temperature, pressure, and sensor readings move together in a laboratory. A predictor can estimate one reading accurately from the others, but an engineer wants to know which component to inspect first and whether changing temperature would change pressure. An arrow diagram seems useful, provided its arrows have evidence behind them.

Uncertainty is a legitimate output of causal discovery. Observations may support adjacency without direction, or identify a collider while leaving other edges reversible. This article examines those distinctions rather than repeating the effect-estimation methods in [Causal Inference and Uplift](/en/posts/causal-inference-and-uplift/). The laboratory and every numerical example below are original illustrative constructions. No sampling or algorithm execution is claimed.

## Separate Structure, Estimation, and Interpretation

A directed acyclic graph describes a recursive mechanism: each variable is generated from its parents and an external disturbance. Its joint distribution factorizes as:

$$
p(x_1,\ldots,x_d)=\prod_{j=1}^d p(x_j\mid x_{\mathrm{pa}(j)}).
$$

A compatible factorization need not be a unique causal explanation. Different graphs can generate the same observational distribution. An optimizer may prefer one only because of its scoring rule. Keep three questions separate: can the distribution distinguish candidate models, can finite data estimate the relevant quantities, and can the algorithm solve its optimization problem?

Identifiability concerns the first question. Under stated assumptions, a direction is identified if all models producing the same observational distribution agree about it. More samples reduce sampling error but cannot remove observational equivalence. Conversely, population identification does not make one small-sample estimate reliable.

Specify whether the deliverable is a skeleton, a completed partially directed acyclic graph, or one selected DAG. A CPDAG directs edges shared by every DAG in its Markov equivalence class and leaves reversible edges undirected. An undirected edge is neither reciprocal causation nor unfinished computation. [Kalisch and Bühlmann's PC paper](https://jmlr.org/papers/v8/kalisch07a.html) targets skeletons and equivalence classes rather than promising a unique observational DAG.

## Chains and Forks Agree; Colliders Differ

In an isolated three-node graph, the chain $X\to Z\to Y$, fork $X\leftarrow Z\to Y$, and reverse chain $X\leftarrow Z\leftarrow Y$ all imply $X\perp Y\mid Z$. Under faithfulness, the endpoints are marginally dependent. These independence relations cannot distinguish the three orientations.

The collider $X\to Z\leftarrow Y$ instead implies marginal independence, with dependence generally appearing after conditioning on $Z$. Given an unusually high shared output, learning that one input was low changes what we expect of the other. Conditioning on a collider's descendant can also open the path. Adding every measured variable to an adjustment set is therefore not a safe default.

| Isolated structure | Without conditioning on middle node | Conditioning on middle node | Distinguishable by independence |
| --- | --- | --- | --- |
| Chains and fork | Generally dependent | Independent | Not from one another |
| Unshielded collider | Independent | Generally dependent | From the noncolliders |

Independence follows from the graph's Markov property; the dependence claims additionally need faithfulness. Larger graphs require checking other paths. “Unshielded” means the endpoints are not adjacent. Two incoming arrows inside a triangle do not provide the same equivalence-class information.

Two DAGs are Markov equivalent exactly when they have the same skeleton and unshielded colliders, as reviewed in [Section 2 of the PC paper](https://jmlr.org/papers/volume8/kalisch07a/kalisch07a.pdf). Distinguishing them requires additional information such as mechanism knowledge, ordering, interventions, or narrower structural equations. The sign of a correlation cannot perform that task.

## PC: Skeleton, Separating Sets, and Orientation

PC starts with a complete undirected graph. At conditioning-set size $\ell=0$, it tests marginal independence. It increases $\ell$, searching sets of that size among current neighbors. When its test accepts $X_i\perp X_j\mid S$, it deletes the edge and records $\mathrm{Sep}(i,j)=S$.

“Accepts” describes an algorithmic decision. Statistically, failure to reject independence does not prove it. Sparsity shrinks neighbor sets and reduces the search compared with examining all variable subsets. Stop when the remaining neighborhoods cannot supply the next conditioning level, or at a declared computational cap. A level with no deletions does not rule out larger separating sets.

For an unshielded triple $X_i-X_k-X_j$, orient $X_i\to X_k\leftarrow X_j$ when $X_k\notin\mathrm{Sep}(i,j)$. A noncollider middle node must block that local path; a collider already blocks it. With correct independence information and the standard assumptions, separating-set membership supports the distinction.

Meek-style rules then propagate directions until none can be added. If $A\to B-C$ and $A,C$ are nonadjacent, orient $B\to C$ to avoid introducing an unsupported collider. If $A-C$ accompanies $A\to B\to C$, orient $A\to C$ to avoid a directed cycle. Other rules use multiple oriented parents. Arbitrarily choosing any acyclic completion is not equivalent to applying these rules.

Propagation introduces no new experimental evidence. An erroneous separating set can change a collider decision and spread errors beyond its original location. Even a correct skeleton can coexist with incorrect directions. Retain test decisions, separating sets, conflicts, and orientation provenance. If using PC-stable, which freezes neighborhood information within a conditioning level, name the implementation: skeleton order stability does not resolve every orientation conflict.

## Sufficiency and Faithfulness Have Practical Content

The usual PC interpretation assumes the causal Markov condition, faithfulness, and causal sufficiency. Sufficiency excludes unmeasured common causes among observed nodes. If omitted humidity affects both temperature and pressure probes, an observed edge may explain their dependence without one reading causing the other.

The Markov condition turns graphical d-separation into independence. Faithfulness rules out additional independences. For illustrative equations $B=aA+\epsilon_B$ and $C=bB+cA+\epsilon_C$, with independent disturbances, setting $c=-ab$ gives $C=b\epsilon_B+\epsilon_C$, independent of $A$ despite direct and indirect graphical paths.

Exact cancellation occupying a measure-zero parameter set does not settle engineering concerns. Near cancellation can make nonzero partial correlations undetectably small. Measurement error, aggregation, and mixed operating regimes can also invalidate tests. [Kalisch and Bühlmann's consistency result](https://jmlr.org/papers/volume8/kalisch07a/kalisch07a.pdf) requires Gaussianity, sparsity, and bounds on nonzero partial correlations, among other conditions. It is not an arbitrary high-dimensional guarantee.

In a Gaussian distribution, zero partial correlation is equivalent to conditional independence, motivating Fisher-transformed tests. Outside that model, it only excludes a particular linear association. Match tests to the data and recognize the cost of larger conditioning sets. A local significance level is not a graph-wide error probability.

When hidden common causes or selection cannot be excluded, FCI-style methods and PAG outputs may be appropriate. Their endpoint marks describe ancestral uncertainty, not discovery of a specific hidden variable. Changing algorithms cannot recover missing information. Feedback may invalidate the static DAG model itself.

## Derive NOTEARS from Closed Walks

[Zheng and colleagues' NOTEARS paper](https://arxiv.org/abs/1803.01422) addresses a computational problem: expressing acyclicity through a differentiable equality. Let $W_{ij}\ne0$ represent $i\to j$, allow signed weights, and fix the diagonal to zero. Define the nonnegative matrix $A=W\circ W$, with elementwise multiplication.

The entry $(A^k)_{ii}$ sums weights of directed length-$k$ walks returning to $i$. Each walk contributes the product of its edge weights. “Walk” matters: nodes and edges may repeat. This is not a count of simple paths. Taking the trace sums over starting points:

$$
\operatorname{tr}(A^k)=
\sum_{i_0=i_k}\prod_{r=0}^{k-1}A_{i_r i_{r+1}}.
$$

An acyclic support graph has no positive-length closed walks, so every trace vanishes. A directed cycle of length $m$ has positive squared edge weights and makes $\operatorname{tr}(A^m)>0$. Squaring prevents cancellation between signed contributions.

The matrix exponential converges for every finite square matrix:

$$
h(W)=\operatorname{tr}\!\left(\exp(W\circ W)\right)-d
=\sum_{k=1}^{\infty}\frac{\operatorname{tr}(A^k)}{k!}.
$$

Every term is nonnegative. Thus $h(W)=0$ exactly when the support graph is acyclic. Factorial reweighting preserves that zero set without the convergence restriction of an unweighted infinite power series. This is a matrix exponential, not an elementwise exponential.

The equality characterizes feasibility, not causal correctness. It counts neither wrong orientations nor confidence in arrows. Long cycles or cycles with weak edges may contribute very little, and numerical values depend on scale. Check the final nonzero support by topological sorting rather than interpreting a small residual as an exact DAG certificate.

## Gradient and Optimization Do Not Establish Identification

Trace cyclicity gives $\mathrm d\,\operatorname{tr}(A^k)=k\operatorname{tr}(A^{k-1}\mathrm d A)$. Differentiating the exponential series yields $\mathrm d\,\operatorname{tr}(\exp A)=\operatorname{tr}(\exp(A)\mathrm d A)$. Under the Frobenius inner product:

$$
\nabla_A\operatorname{tr}(\exp A)=\exp(A)^\top,\qquad
\nabla_W h(W)=2W\circ\exp(W\circ W)^\top.
$$

The transpose follows from the matrix-gradient convention. The [official `linear.py`](https://github.com/xunzheng/notears/blob/master/notears/linear.py) computes this expression. The original linear objective is:

$$
\min_W F(W)=\frac{1}{2n}\|X-XW\|_F^2+\lambda\|W\|_1,
\qquad h(W)=0.
$$

It fits linear conditional means and penalizes edges. An augmented Lagrangian adds $\alpha h+\rho h^2/2$. Solve a primal subproblem, update $\alpha\leftarrow\alpha+\rho h$, and adjust the penalty if constraint progress is insufficient.

The smooth gradient is $X^\top(XW-X)/n+(\alpha+\rho h)\nabla h$. The sparsity term remains nonsmooth. The current official implementation splits $W$ into the difference of nonnegative matrices and uses bounded L-BFGS-B; describing it as ordinary gradient descent misses that detail. Distinguish current code from the paper's solver discussion.

The feasible set is nonconvex. A continuous reformulation does not eliminate local solutions or supply global optimality. Scaling changes the balance of squared loss and penalties; standardization can also alter assumptions based on disturbance variances. Record preprocessing, initialization, penalties, termination, and thresholds. Deleting edges from an exact DAG preserves acyclicity, but thresholding an approximately feasible solution need not remove every cycle.

## Gaussian Ambiguity and Stronger Model Assumptions

Consider an illustrative centered jointly Gaussian pair $(U,V)$, each with variance one and covariance $r=0.6$. One representation is:

$$
V=rU+\epsilon_V,\quad U\perp\epsilon_V,\quad
\operatorname{Var}(\epsilon_V)=1-r^2=0.64.
$$

An equally valid reverse representation is $U=rV+\epsilon_U$, with $V\perp\epsilon_U$ and the same disturbance variance. Gaussian regression residuals are independent when uncorrelated with the regressor. Both models generate exactly the same observational distribution.

Both one-edge graphs have $h=0$ and equal unregularized population squared loss: root residual variance one, child residual variance $0.64$. A NOTEARS output choosing one direction cannot show that observations excluded the other. This example permits unequal node disturbance variances. Imposing equal variances changes the model class and must be stated explicitly.

[Shimizu and colleagues' LiNGAM](https://jmlr.org/papers/v7/shimizu06a.html) assumes linearity, acyclicity, no hidden confounding, and mutually independent non-Gaussian disturbances. Writing $x=Bx+e$ gives $x=(I-B)^{-1}e$, an independent-component mixture. ICA uses information beyond covariance; acyclicity and normalization resolve permutation and scaling ambiguities. Here $B_{ij}$ denotes $j\to i$, the transpose of our $W$ convention. Identification comes from the stronger model, not the optimizer.

[Hoyer and colleagues' additive-noise paper](https://papers.nips.cc/paper_files/paper/2008/file/f7664060cc52bc6f3d620bcedc94a4b6-Paper.pdf) studies $Y=f(X)+N$, with $N\perp X$. Many nonlinear mechanisms cannot retain both additivity and independent noise in reverse, providing directional information. Exceptions exist. If both directions fit, retain ambiguity; if neither fits, question the model. Comparing regression errors alone is insufficient.

## An Original Laboratory Sensor Example

Suppose independent laboratory runs record heater input $H$, chamber temperature $T$, independent reference pressure $P$, and mixed probe reading $S$. Use the illustrative equations:

$$
H=\epsilon_H,\quad P=\epsilon_P,\quad
T=0.8H+\epsilon_T,\quad
S=0.7T+0.5P+\epsilon_S.
$$

All disturbances are mutually independent with unit variance. These values are explanatory, not measured. Assume no hidden common causes or feedback. The generating graph is $H\to T\to S\leftarrow P$. Knowing it as authors does not authorize passing its ordering to a discovery algorithm.

Ideal PC deletes $H-P$ and $T-P$ marginally, recording empty separating sets. It later separates $H,S$ using $\{T\}$ and deletes $H-S$. The skeleton is $H-T-S-P$. Since $S\notin\mathrm{Sep}(T,P)=\varnothing$, orient $T\to S\leftarrow P$.

For $H-T-S$, the middle node belongs to $\mathrm{Sep}(H,S)$, so it is not oriented as a collider. The CPDAG is $H-T\to S\leftarrow P$. Reversing $H-T$ leaves the skeleton and unshielded collider unchanged. Independence information cannot exclude that alternative.

Device knowledge that heater input precedes temperature without feedback can supply $H\to T$. Label the direction as mechanism knowledge rather than a PC discovery. A controlled heater perturbation would provide another kind of evidence, with its intervention and measurement conditions documented separately.

Selecting only runs with high $S$ conditions on a collider outcome and can associate $T,P$. Omitting an environmental state affecting both temperature and reference pressure violates sufficiency. Either can change the inferred graph. Extra optimization iterations repair neither.

## Choose Methods and Evaluate Uncertainty

PC provides an auditable starting point for independence-supported skeletons and equivalence classes. NOTEARS is useful for fitting sparse DAGs under a declared score. LiNGAM or additive-noise identification is relevant only when their stronger disturbance and mechanism assumptions are defensible.

With synthetic ground truth, report skeleton errors, collider errors, incorrect compelled orientations, and unresolved-edge rates separately. Convert outputs to comparable equivalence-class representations before penalizing PC for retaining legitimate ambiguity. Define edge-reversal costs in structural Hamming distance.

Real data lacks a complete true graph. Low prediction error validates only part of the fit. Examine held-out independence constraints, residual dependence, mechanism conflicts, and sensitivity across reasonable settings and independent operating batches. Bootstrap edge frequencies describe sampling stability of the workflow, not probabilities that edges are causal.

In the sensor example, independent batches can check marginal independence between temperature and reference pressure, and independence between heater input and the mixed reading conditional on temperature. Rejection should prompt investigation of operating conditions and model mismatch. It does not by itself identify a particular missing causal edge. Repeatedly inspecting the same held-out batch and modifying the graph also removes its role as independent validation.

Attach an evidence category to each edge. Record which tests retained adjacency, whether a direction came from a collider rule, propagation, or device knowledge, and whether it depends on a stronger noise assumption. Failed checks belong in the record too. When a sensor changes, an environmental measurement is added, or a disturbance model is revised, this provenance identifies which conclusions need reconsideration. A final adjacency matrix alone cannot explain that history. In particular, knowing that a propagation rule was applied correctly is weaker than knowing that the statistical premises supplied to it were correct.

Keep sampling uncertainty, optimization and threshold sensitivity, and identification assumptions in separate records. Stability in the first two does not resolve the third. A useful final graph may retain undirected edges and specify which measurement or intervention could distinguish them.

Reading path: [Graph message passing and bottlenecks](/en/posts/graph-message-passing-and-bottlenecks/) examines computation on a given graph. [Offline RL support and conservative values](/en/posts/offline-rl-support-and-conservative-values/) examines decisions beyond data support. Discovery likewise needs an explicit account of what the data cannot answer.

## References

- Zheng et al., [DAGs with NO TEARS: Continuous Optimization for Structure Learning](https://arxiv.org/abs/1803.01422), 2018. Derivation and optimization checked against v2, Sections 3–4.
- Zheng et al., [Official NOTEARS repository](https://github.com/xunzheng/notears). Checked `notears/linear.py` for the exponential, gradient, variable splitting, and stopping logic.
- Kalisch and Bühlmann, [Estimating High-Dimensional Directed Acyclic Graphs with the PC-Algorithm](https://jmlr.org/papers/v8/kalisch07a.html), JMLR, 2007.
- Shimizu et al., [A Linear Non-Gaussian Acyclic Model for Causal Discovery](https://jmlr.org/papers/v7/shimizu06a.html), JMLR, 2006.
- Hoyer et al., [Nonlinear Causal Discovery with Additive Noise Models](https://papers.nips.cc/paper_files/paper/2008/file/f7664060cc52bc6f3d620bcedc94a4b6-Paper.pdf), NeurIPS, 2008.
