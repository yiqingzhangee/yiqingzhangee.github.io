---
title: "Optimal Transport for Image Distributions: Color Movement and Interpretable Matching Costs"
description: "Derive mass-conserving couplings, Sinkhorn iterations, and debiased divergences; then use a hand-computable color example to examine ground costs, computational budgets, and semantic limits."
date: 2026-12-30T01:05:00Z
lang: en
translationKey: optimal-transport-for-image-distributions
tags: [Multimodal, Optimal transport, Sinkhorn, Image distributions, Evaluation]
---

Two photographs show the same colored blocks in different positions. A pixelwise comparison calls them very different, while a count of color frequencies cannot distinguish moving to a nearby color from moving to a very different one. We need a distribution comparison that allows mass to move and charges for the distance traveled.

Optimal transport supplies that language. This article studies image distributions in color or shared feature spaces; it does not treat transport as a generative editing method that automatically understands semantics. The public foundations are Cuturi's Sinkhorn work [1], Peyré and Cuturi's computational optimal transport monograph [2], and Feydy et al. on Sinkhorn divergences [3]. All block scenes and small numerical cases are illustrative constructions.

## 1. Why move from pixels to distributions?

Pixelwise error assumes strict correspondence: a coordinate in one image must be compared with the same coordinate in the other. This is useful for aligned reconstruction but inappropriate for small camera movements, object rearrangement, or different compositions. Swapping two regions can produce a large error even when their color composition is unchanged.

Histogram comparison removes spatial correspondence and treats the image as a collection of color mass. However, a difference between histogram bins ignores their geometry. Moving some mass from light blue to a nearby blue can produce the same binwise discrepancy as moving it to orange. Optimal transport adds a ground cost for moving one unit of mass between colors or features.

The distribution representation loses information deliberately. A color-only distribution forgets whether a red block is on the left or right, and semantically different scenes may have identical color composition. That invariance is useful for overall color comparison and harmful for detecting misplaced objects.

Specify the comparison objective before selecting the representation. Color histograms, local feature distributions, and features augmented with coordinates answer different questions. Transport does not decide which differences matter; it optimizes the differences encoded in its cost matrix. Every evaluation conclusion is conditional on that representation and cost.

## 2. Couplings are mass-conserving matching tables

Write two discrete distributions as $\alpha=\sum_i a_i\delta_{x_i}$ and $\beta=\sum_j b_j\delta_{y_j}$, with nonnegative weights summing to one in each distribution. The support points are colors or features in a shared space. Let $C_{ij}=c(x_i,y_j)$ be the cost of moving one unit of mass between support points.

A transport plan $\pi$ is a nonnegative matrix whose entries specify transported mass. Its row sums equal source weights and column sums equal target weights:

$$
\Pi(a,b)=\{\pi\ge0:\pi\mathbf1=a,\ \pi^\top\mathbf1=b\}.
$$

The optimal transport objective is:

$$
\mathrm{OT}(\alpha,\beta)=\min_{\pi\in\Pi(a,b)}\sum_{ij}\pi_{ij}C_{ij}.
$$

The plan need not be square, and its rows and columns do not generally sum to one. Ten source color clusters and fifteen target clusters produce a ten-by-fifteen plan with marginals determined by their weights. Treating it as a permutation matrix or an ordinary doubly stochastic matrix loses the actual mass allocation and differing support sizes.

Nor is a plan necessarily a one-to-one correspondence. One source cluster can split mass across several targets, and one target can receive mass from several sources. This is natural for distribution comparison, but color mass is not an object instance. A path in the plan should not automatically be interpreted as an identity match.

## 3. A color example that can be solved by hand

Use an abstract one-dimensional color coordinate. Source points are $0,2$, target points are $1,3$, and each has mass $1/2$. These coordinates illustrate the mechanism rather than a physical color space. Absolute-distance costs give:

$$
C=\begin{pmatrix}1&3\\1&1\end{pmatrix},\qquad
\pi(t)=\begin{pmatrix}t&1/2-t\\1/2-t&t\end{pmatrix},\quad 0\le t\le1/2.
$$

Every feasible plan has this form. Its cost is $2-2t$, so the optimum occurs at $t=1/2$ and has cost one. Half a unit moves from zero to one and half from two to three, each over distance one.

| Plan | Zero to one | Zero to three | Total cost |
| --- | --- | --- | --- |
| Diagonal transport | 0.5 | 0 | 1 |
| Uniform mixture | 0.25 | 0.25 | 1.5 |
| Cross transport | 0 | 0.5 | 2 |

Now exchange the left and right positions of the two colored regions. If the representation records only color distribution, the transport cost is unchanged. The algorithm has not failed; its representation explicitly ignores position. Adding spatial coordinates to support points and a spatial term to the cost can restrict matching to nearby regions, but it will also penalize camera movement and weaken positional invariance.

This example separates the optimal value from the optimal plan. A low value only establishes that cheap movement exists under the selected geometry. Inspecting the plan reveals how mass moves. Diagnosis should examine both the score and major transport paths so that a scalar does not hide unreasonable matches.

## 4. Entropic regularization and Sinkhorn iterations

Exact linear programming can become expensive with many support points. Cuturi [1] adds entropy regularization to obtain a problem suited to matrix scaling. Under one explicit, common convention:

$$
\mathrm{OT}_\varepsilon(\alpha,\beta)=\min_{\pi\in\Pi(a,b)}
\langle\pi,C\rangle+\varepsilon\sum_{ij}\pi_{ij}(\log\pi_{ij}-1).
$$

Here $\varepsilon>0$ controls smoothing, and the zero-mass term uses its limiting value. Define $K_{ij}=\exp(-C_{ij}/\varepsilon)$. The solution has the form $\pi=\mathrm{diag}(u)K\mathrm{diag}(v)$, and alternating updates enforce the marginals:

$$
u\leftarrow a/(Kv),\qquad v\leftarrow b/(K^\top u).
$$

Division is elementwise. Each update enforces the side just updated; a few iterations do not establish that both marginals have converged. Compute row and column residuals and compare them with a predefined tolerance. Zero-weight support points can be removed during preprocessing.

A large regularization parameter encourages diffuse transport. A small parameter approaches sharper, unregularized plans but can worsen numerical stability and slow convergence. Cost scale and regularization are coupled: rescaling color coordinates while retaining the same parameter changes effective smoothing. Comparisons must record the cost definition, normalization, and regularization together.

Direct exponentiation can underflow when $C/\varepsilon$ is large. Log-domain updates or a mature stabilized implementation are preferable in that regime. The API should also state whether it returns the objective including entropy or only the transport cost of the resulting plan. Those quantities have different meanings and cannot be mixed in rankings.

## 5. Self-comparison bias and Sinkhorn divergence

Regularization changes the objective. Even identical distributions generally have a nonzero regularized optimal value, and the regularized plan may move some mass between distinct support points. Interpreting this value as an ordinary distance introduces a self-comparison bias.

Feydy et al. [3] study a debiased construction. Using consistent regularization conventions, a common Sinkhorn divergence is:

$$
S_\varepsilon(\alpha,\beta)=\mathrm{OT}_\varepsilon(\alpha,\beta)
-\frac12\mathrm{OT}_\varepsilon(\alpha,\alpha)
-\frac12\mathrm{OT}_\varepsilon(\beta,\beta).
$$

Self-comparison is zero by construction. Under the appropriate conditions discussed in the paper, the divergence has useful positivity and distribution-separation properties. These should not be extended unconditionally to arbitrary custom costs, inconsistent entropy definitions, or unconverged approximations. All three terms must use the same cost rules and regularization convention.

A divergence is not automatically a metric and should not be assumed to satisfy a general triangle inequality. For an unregularized problem with ground cost $d(x,y)^p$ on a metric space, the $p$th root of the optimal value gives the usual $p$-Wasserstein distance. An arbitrary cost derived from neural similarity does not become a Wasserstein metric merely because a transport solver is used.

Record the regularized objective, self terms, and debiased result. If numerical error produces a slightly negative divergence, investigate convergence and floating-point precision. Clipping every negative value to zero can conceal implementation problems or inappropriate cost assumptions.

## 6. The ground cost determines permitted matches

For color comparison, choose a representation suitable for perceptual analysis and state its distance explicitly. Local visual features can retain texture or semantic information, but the meaning of Euclidean distance depends on feature training, normalization, and scale. Outputs from different encoders are not automatically comparable even if they have the same dimension.

Cross-modal comparison especially needs a common geometry. Euclidean costs between image and text vectors have a reasonable starting point only if the encoders produce a comparable shared space. The cost must still be checked against task-relevant differences. Without common coordinates, establish alignment or consider matching relational structures; a transport solver cannot repair incompatible representations by itself.

When appearance and location both matter, an illustrative combined cost is:

$$
c((f,s),(g,t))=\lambda_f\|f-g\|^2+\lambda_s\|s-t\|^2.
$$

Feature vectors $f,g$ and coordinates $s,t$ need defined scales. A larger spatial weight discourages long-range movement but also penalizes composition changes. Select weights using a validation objective rather than adjusting them until one example looks right. Compare appearance-only, position-only, and combined costs.

Mass weights are another modeling choice. Pixel-area weights allow a large background to dominate; equal regional weights emphasize small objects; confidence weights import errors from an upstream model. State where weights come from rather than presenting a chosen attention allocation as an unbiased image distance.

Separate preprocessing invariance from algorithmic properties. White-balance correction may remove a color shift we intended to study; background cropping changes mass proportions; independent image normalization may suppress genuine brightness changes. Fix these operations in the comparison protocol and state which variations they preserve or remove. Otherwise, score differences may reflect preprocessing rather than transport.

## 7. An implementable image-comparison workflow

For the overall color of block photographs, first state that positional changes are excluded from the objective. Use consistent color preprocessing, cluster pixels into a manageable set of colors, and normalize cluster weights by pixel proportions. Source and target may have different cluster counts, while costs are computed in the same color space. Clustering is itself an approximation whose randomness and resolution sensitivity should be recorded.

Choose an unregularized baseline or a stabilized Sinkhorn solver. Save cost scale, regularization, stopping criteria, and marginal residuals. Return more than a score: retain cluster summaries, information needed to inspect the plan, and self-comparison baselines. These distinguish changes in hue, mass proportions, and solver convergence.

Add semantic checks when necessary. Exchanging the colors of blocks and background can preserve a global histogram while changing object color. If object-level preservation is the objective, compare reliable regions separately or add structural and semantic measures. Regional comparison imports segmentation errors, so upstream region quality must also be evaluated.

Support size usually drives the computational budget. An explicit cost matrix requires storage and work proportional to the product of source and target counts. Clustering, sampling, and blockwise computation reduce cost but can change results. Compare approximations with an exact small-scale baseline before choosing an acceptable speed–bias tradeoff. Faster computation does not establish greater reliability.

For repeated comparisons, cache a fixed reference distribution and its self term, but bind the cache to representation, cost, and regularization versions. Updating the feature encoder invalidates the old baseline. Reusing computation saves budget; it does not remove the need to verify versions and marginal convergence.

## 8. Verify that the intended differences are measured

Paired perturbations are more interpretable than correlation on natural images alone. Spatial rearrangement tests positional invariance, small color shifts test local geometry, mass-proportion changes test marginal sensitivity, and semantic object swaps expose omitted information. These are evaluation designs; actual outcomes need measurement on public or otherwise disclosable data.

| Perturbation | Expected color-distribution behavior | Additional check |
| --- | --- | --- |
| Exchange left and right regions | Unchanged without coordinates | Spatial structure |
| Lighten a blue region slightly | Cost follows color geometry | Color space and normalization |
| Increase background area | Weights change the result | Foreground–background proportions |
| Different objects share a palette | Cost may remain low | Object semantics and structure |

Validate the solver separately. Small problems can use linear programming as a reference for marginal residuals, cost discrepancy, and initialization sensitivity. Parameter sweeps should show speed and bias together. Very small smoothing is not always best because numerical conditioning and the available budget constrain final accuracy.

Validate representation approximations by changing cluster or sample counts and checking whether conclusions remain stable. A ranking that exists only at one cluster count may reflect discretization rather than robust image differences. Set thresholds on validation data and evaluate on untouched test data so that cost design does not memorize the evaluation set.

For model evaluation, a single transport score should not represent overall generation quality. Color, semantics, structure, and realism are distinct targets. Transport can provide one explicitly defined dimension alongside other metrics or review rules, rather than summarize every visual capability.

## 9. Limits and method selection

Balanced transport assumes equal total mass. Normalizing image histograms satisfies this condition mathematically but discards absolute area or count. Tasks involving creation or disappearance of mass may call for unbalanced transport, which requires a defined penalty for marginal deviation rather than simply disabling conservation.

Entropy makes plans more diffuse and can produce visually unintuitive mixtures. That can be appropriate for smooth distribution comparison and inappropriate for explicit object correspondence. Even exact transport may have multiple optimal plans, so a path in one solution is not a uniquely true explanation.

Image features may also lose meaningful geometry outside their training distribution. A cheap match may reflect an encoder ignoring an important difference. Public benchmarks, perturbations, and semantic counterexamples matter more than the solver's name. Mathematical correctness of optimization and task validity of the representation require separate checks.

Optimal transport makes a vague comparison between collections explicit in terms of mass, geometry, and permitted movement. With a suitable representation, its plan supplies inspectable paths explaining differences. With an unsuitable representation, precise optimization still answers the wrong question. A practical protocol should state invariances, computational limits, and failure examples together.

Continue with [vision–language confidence and decision risk](/en/posts/vision-language-calibration-and-decision-risk/) for probability reliability, [image editing and source preservation](/en/posts/instruction-based-image-editing-and-source-preservation/) for conditional generation, and [contrastive learning geometry](/en/posts/contrastive-learning-negatives-and-geometry/) for shared representations.

## 10. Public references

1. Marco Cuturi. **Sinkhorn Distances: Lightspeed Computation of Optimal Transport**. This article uses arXiv v1 for entropy regularization and matrix scaling: [paper](https://arxiv.org/abs/1306.0895v1).
2. Gabriel Peyré, Marco Cuturi. **Computational Optimal Transport**. This article uses arXiv v4 for discrete transport, numerical algorithms, and methodological limits: [public monograph](https://arxiv.org/abs/1803.00567v4).
3. Jean Feydy et al. **Interpolating between Optimal Transport and MMD using Sinkhorn Divergences**. This article uses arXiv v1 for debiasing and its conditions: [paper](https://arxiv.org/abs/1810.08278v1).
