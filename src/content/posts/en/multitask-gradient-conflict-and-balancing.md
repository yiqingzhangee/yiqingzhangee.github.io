---
title: "Gradient Conflict in Multitask Training: Direction, Scale, and Shared Parameters"
description: "Use a two-dimensional example to separate conflict from imbalance, derive PCGrad, GradNorm, and uncertainty weighting, and examine optimizer geometry, sharing boundaries, and task-level evaluation."
date: 2026-12-30T01:04:00Z
lang: en
translationKey: multitask-gradient-conflict-and-balancing
tags: [Multitask learning, PCGrad, GradNorm, Optimization, Evaluation]
---

A vision system shares a backbone for object classification, depth estimation, and edge detection. All three losses decline and the average score looks good, yet depth estimation is worse than with a separately trained model. The issue may not be missing supervision. Several tasks compete for the same parameters through unequal gradient magnitudes, opposing directions, or unsuitable sharing boundaries.

This article starts with local update geometry and compares PCGrad by Yu et al. [1], GradNorm by Chen et al. [2], and homoscedastic uncertainty weighting by Kendall et al. [3]. The vision setting and two-dimensional numbers are illustrative, not reproduced experiments. Empirical findings belong to their respective public paper settings; no cross-model performance claims are added here.

## 1. Why the sum of losses is not enough

Let $\theta$ be shared parameters, $\phi_i$ task-specific parameters, and $L_i(\theta,\phi_i)$ the loss for task $i$. A common objective is $L=\sum_iw_iL_i$. With shared gradients $g_i=\nabla_\theta L_i$, the ordinary direction is $d=\sum_iw_ig_i$, and parameters move along $-d$.

A first-order approximation gives the change for each task:

$$
L_i(\theta-\eta d)\approx L_i(\theta)-\eta g_i^\top d.
$$

When $g_i^\top d>0$, a sufficiently small gradient step benefits task $i$ to first order. A negative value means the joint direction can harm it. A decreasing total loss only establishes improvement to a weighted aggregate, not to every task. Finite step size, curvature, and stochastic noise can also make actual changes depart from this approximation.

Classification, depth regression, and edge losses have different units. A numerically large loss need not be harder; its size may reflect coordinates or normalization. A small loss can still produce a large gradient in shared layers. Adding all losses with unit weights already imposes an implicit tradeoff and should not be presented as preference-free.

Define success before choosing an optimizer: which tradeoffs are acceptable, which tasks must retain their baseline quality, and how budgets are compared. Without those rules, an optimization method can disguise one task's regression as average improvement. Sharing resources does not promise a free gain for every task.

## 2. Direction conflict and magnitude imbalance

For nonzero gradients, cosine similarity is $\cos(g_i,g_j)=g_i^\top g_j/(\|g_i\|\|g_j\|)$. A negative inner product indicates directional conflict: descending one task can increase another to first order. Zero indicates local orthogonality and a positive value local agreement. None establishes the long-term relationship between tasks.

Magnitude imbalance occurs when one gradient greatly exceeds others. It can dominate even without directional conflict, leaving another task learning slowly. Conversely, equally large gradients may cancel. Loss curves alone rarely distinguish these cases; inspect gradient norms and directional statistics on the parameters actually shared.

| Phenomenon | Local evidence | Possible response |
| --- | --- | --- |
| Direction conflict | Negative inner product | Projection or altered sharing |
| Magnitude imbalance | Very different norms | Weighting and normalization |
| Different learning rates of progress | Different relative loss decline | Dynamic training-rate balancing |
| Incompatible objectives | Many tradeoffs harm a required task | Less sharing or revised tasks |

Interpret statistics by layer or parameter block. Early features may cooperate on edges while deeper representations conflict over semantics. A single cosine across all parameters can hide this structure. Cosines are unstable for zero or tiny gradients, where numerical noise should not be interpreted as hostility between tasks.

Minibatches also change directions. One negative cosine does not prove permanent conflict. Fixed diagnostic batches or repeated aggregate statistics reveal conflict frequency, norm distributions, and their relationship to task metrics more reliably than a transient curve. These observations concern the current state, not every point in parameter space.

## 3. PCGrad removes an opposing component

PCGrad by Yu et al. [1] projects shared gradients. If a task's current modified copy $\tilde g_i$ conflicts with another task's original gradient $g_j$, apply:

$$
\tilde g_i\leftarrow\tilde g_i-
\frac{\tilde g_i^\top g_j}{\|g_j\|^2}g_j.
$$

This removes the component opposite to that reference. Immediately afterward, its inner product with that reference is zero. For multiple tasks, repeat over other tasks in randomized order and combine the modified gradients. Task-specific parameters normally use their own task gradients; unrelated parameters should not be included indiscriminately in shared conflict handling.

Distinguish the object being modified from the reference. In the standard description, each task's copy changes while other tasks' original gradients serve as references. Using references that also keep changing defines a different algorithm. Specify whether modified gradients are summed or averaged, because that affects update scale too.

PCGrad does not equalize norms or directly learn task weights. It addresses local direction conflict rather than magnitude balancing. With several tasks, later projections can reintroduce conflict with earlier references, so the final modified gradients are not guaranteed to be pairwise nonconflicting. A local projection property is not a global multiobjective guarantee.

The method needs separate gradients for shared parameters and can cost more than one joint backward pass. Gradient processing may offset some computational savings from sharing. Compare backward-pass count, memory, and training time alongside final metrics.

## 4. A two-dimensional projection example

Take shared gradients $g_1=(2,0)$ and $g_2=(-1,1)$, whose inner product is $-2$. Ordinary summation gives $d=(1,1)$. Its inner products with the task gradients are two and zero, respectively, so task two receives no first-order decrease.

Separate projections give $\tilde g_1=(1,1)$ and $\tilde g_2=(0,1)$. Their sum is $\tilde d=(1,2)$, with $g_1^\top\tilde d=2$ and $g_2^\top\tilde d=1$. Under a sufficiently small ordinary gradient step, both tasks receive positive first-order decreases.

| Combination | Direction | First-order coefficient for task one | First-order coefficient for task two |
| --- | --- | --- | --- |
| Original sum | $(1,1)$ | 2 | 0 |
| Sum after PCGrad | $(1,2)$ | 2 | 1 |

This demonstrates a local change only. The projected direction also has a larger norm, so the difference cannot be attributed entirely to a better orientation. A comparison requiring equal step norms would need additional normalization, which changes the update rule. The example does not establish that both real losses decrease at a finite step size.

A third task introduces order dependence. High-dimensional nonconvex training adds noisy gradient estimates, curvature, and block-specific behavior. Use the example to check signs, references, and combination logic, not to replace empirical training evaluation.

## 5. GradNorm balances magnitude and relative progress

GradNorm by Chen et al. [2] adjusts positive task weights so shared-layer gradient magnitudes reflect relative training progress. For a selected shared parameter subset $W$, define $G_i=\|\nabla_W(w_iL_i)\|$ and relative initial losses:

$$
\ell_i(t)=\frac{L_i(t)}{L_i(0)},\qquad
r_i(t)=\frac{\ell_i(t)}{\frac1m\sum_j\ell_j(t)}.
$$

A larger $r_i$ means that a task has progressed more slowly relative to its initial loss. Its target norm is $\bar G r_i^\alpha$, where $\bar G$ is the current average norm and $\alpha$ controls the response to progress differences. An auxiliary objective brings observed norms toward these targets, followed by the method's weight normalization:

$$
L_{\mathrm{grad}}=\sum_i\left|G_i-\bar G r_i^\alpha\right|.
$$

During weight updates, the target is treated as fixed. Allowing arbitrary gradients through its construction changes the method. Model parameters optimize weighted task losses, while task weights optimize the balancing objective. Implement the intended computation graph instead of adding the auxiliary loss indiscriminately to every parameter's objective.

Relative progress is not the inverse of a task-specific optimizer learning rate and is not a comparison of raw loss magnitudes. Initial losses, normalization, and the selected shared layer affect interpretation. A tiny initial loss or a changing task objective can make ratios misleading and should be investigated before applying the method.

GradNorm does not directly remove direction conflict. Equal-sized gradients may oppose each other; projected gradients may remain imbalanced. Combining the methods is possible to study, but creates a new training rule requiring its own controls. Benefits should not be presumed additive.

## 6. Uncertainty weighting derives weights from a noise model

Kendall et al. [3] derive task weights from likelihoods using homoscedastic uncertainty. For regression with Gaussian observation noise, ignoring constants independent of optimization, the negative log-likelihood has the form:

$$
\frac{1}{2\sigma_i^2}L_i+\log\sigma_i.
$$

The learned noise scale $\sigma_i$ is task-level and does not vary by input. The first term downweights a high-noise task; the second prevents arbitrarily increasing noise to escape its loss. Classification requires its corresponding likelihood model and the paper's approximation, rather than applying the exact Gaussian regression formula to every objective.

These weights encode assumptions, not just gradient repair. Observation noise, loss scale, and model underfitting can influence the learned parameter. A large scale does not establish an accurate measurement of true data noise. It is also not per-example confidence or epistemic uncertainty.

Implementations commonly learn log variance to keep scales positive. Changes to pixel count, effective label count, or measurement units alter the tradeoff, so keep loss definitions stable and record learned scales. Check whether important tasks are persistently suppressed rather than assuming the learned weighting always matches the desired priorities.

The three methods emphasize direction, relative progress, and likelihood noise respectively. Diagnose the main problem instead of treating all as interchangeable “automatic balancing.” A required task should not lose its quality requirement merely because a noise model assigns it a smaller weight.

## 7. Optimizers and sharing boundaries change the geometry

The preceding inner-product analysis assumes an ordinary Euclidean gradient step. Adam introduces momentum and coordinatewise preconditioning. Ignoring momentum temporarily, its direction can be viewed as $d=A\sum_i\tilde g_i$, with positive diagonal scaling $A$. First-order task changes then depend on $g_i^\top A\sum_j\tilde g_j$, rather than the unscaled inner product.

Removing conflict in Euclidean geometry does not guarantee the same property after the optimizer transformation. Global clipping, weight decay, and momentum also alter the final step. Inspect the relationship between actual parameter updates and task gradients, rather than verifying only the projection equation and calling it a guarantee for the complete trainer.

Where sharing ends matters just as much. Sharing early layers with separate deeper modules may be more suitable than elaborate gradient handling. Extra task-specific modules increase parameters and compute and can reduce transfer. Compare similar budgets instead of attributing a larger model's benefit to the optimizer.

For partially labeled batches, compute gradients only for tasks with valid supervision and specify normalization by effective examples. Missing labels and a zero gradient are not equivalent. Gradient accumulation also needs a policy: projecting each microbatch and then accumulating generally differs from accumulating each task's gradient before projection.

## 8. Design complete controlled comparisons

Establish separate single-task baselines and a fixed-weight shared baseline. The former reveals negative transfer; the latter tests whether adaptive methods improve on simple sharing. Report each task's native metric rather than only an aggregate. Depth error and classification accuracy cannot be added without an explicit normalization and preference rule.

Control data, sampling, sharing structure, training steps, and optimizer. Adaptive methods can require more backward computation, so compare fixed-step and fixed-time budgets. Repeat runs and report variability, especially where randomized projection order matters. Use validation data for weights and hyperparameters and preserve test data for final evaluation.

Diagnostics include shared-layer gradient norms, conflict frequency, relative loss decline, actual update norms, and task trajectories. They explain outcomes but do not substitute for generalization metrics. Reduced conflict alongside a worse required task means a local statistic failed to translate into the intended quality.

Structural ablations should change sharing depth, task composition, and label coverage separately. If removing one noisy task restores all others, supervision quality or task definition may be the main issue. Controls should identify failure mechanisms, not merely show a chosen method winning on a carefully selected task collection.

Make preferences explicit. Show tradeoff curves across fixed weights or impose a baseline constraint on required tasks. PCGrad does not automatically define fairness, and GradNorm does not automatically express operational priority. Final selection must return to the original success criteria.

## 9. Limits: sharing is not an unconditional benefit

Multitask methods operate on local gradients at the current shared parameters. Long-term transfer, nonconvex curvature, and representational capacity are not summarized by one cosine. Negative transfer can occur without observed conflict, and local conflict need not justify complete separation: short-term tradeoffs can sometimes build a better shared representation.

Some objectives have conflicts that optimization cannot remove. Two tasks may demand different invariances from the same features while shared capacity is limited. Projection changes the path but cannot create a compatible solution that does not exist. Less sharing, more capacity, or revised objectives may be necessary.

Dynamic weights can also follow noise. If poor labels make a task progress slowly, allocating more relative attention through GradNorm may be unhelpful. Downweighting it through uncertainty modeling may instead harm a required task. Review supervision quality, task importance, and optimization diagnostics together.

Multitask training is justified when sharing improves parameters, data efficiency, or representation quality under explicit task metrics and budgets. Direction projection, magnitude balancing, and noise modeling provide different tools. Diagnose first, compare simple baselines, and add complexity only where evidence supports it; an attractive average is not evidence that every task improved.

Continue with [multimodal post-training and grounded RL](/en/posts/multimodal-post-training-and-grounded-rl/) for supervision objectives, [missing modalities and subset training](/en/posts/missing-modalities-subset-training-and-robustness/) for input availability, and [residual-stream mixing constraints](/en/posts/residual-stream-mixing-and-manifold-constraints/) for another shared computation structure.

## 10. Public references

1. Tianhe Yu et al. **Gradient Surgery for Multi-Task Learning**. This article uses arXiv v4 for PCGrad's projection and method setting: [paper](https://arxiv.org/abs/2001.06782v4).
2. Zhao Chen et al. **GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks**. This article uses arXiv v4 for gradient norms and relative training progress: [paper](https://arxiv.org/abs/1711.02257v4).
3. Alex Kendall, Yarin Gal, Roberto Cipolla. **Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics**. This article uses arXiv v3 for task-level homoscedastic uncertainty: [paper](https://arxiv.org/abs/1705.07115v3).
