---
title: "From Residual Connections to Multiple Streams: What Matrix Constraints Preserve"
description: "Derive the dynamics of multiple residual streams and explain Hyper-Connections, mHC, doubly stochastic mixing, difference contraction, and the limits of stability claims."
date: 2026-12-30T01:03:00Z
lang: en
translationKey: residual-stream-mixing-and-manifold-constraints
tags: [Architecture, Residual connections, Hyper-Connections, Matrix constraints, Training stability]
---

Why does a deep network need a route around a complicated transformation? The usual answer is that a shortcut helps information and gradients travel. That route also determines how intermediate states are organized. Expanding one residual stream into several lets each layer choose what to read and where to write. It also turns a familiar identity shortcut into a sequence of learned mixing matrices.

This article follows shortcuts, multiple streams, constraints, and evaluation through ResNet [1], Hyper-Connections [2], and Manifold-Constrained Hyper-Connections, or mHC [3]. The two-stream matrix, memory accounting examples, and proposed experiments are illustrative teaching material, not reproductions. The focus is the connection mechanism and its mathematical limits. Results reported for one architecture do not establish a stability guarantee for every network.

## 1. What an identity residual path provides

A standard residual block updates its state as $x_{l+1}=x_l+F_l(x_l)$. ResNet, introduced by He et al. [1], uses this structure to learn a transformation relative to the input. The shortcut provides a direct route for existing state without requiring every transformation to learn an identity map before useful information can survive.

Expanding several blocks shows an initial state plus accumulated residual contributions. During backpropagation, a block has Jacobian $I+J_{F_l}$, with an explicit identity term. This helps optimization, but does not establish that the whole network's gradients cannot vanish or explode. Products of block Jacobians still depend on residual branches, normalization, parameter scales, and the data distribution.

Distinguish the existence of a direct route from that route controlling all dynamics. A large residual branch can make the output very different from its input. Moving normalization changes the computation along the route. Before comparing connection mechanisms, specify the baseline block equation and normalization placement. Otherwise, a training difference can be attributed to stream count when another change caused it.

A single shortcut also restricts state organization: every branch writes into one shared state, where new and old features must coexist. Multiple-stream approaches change that topology. Reading, mixing, and writing between states become learned operations, rather than simply making every feature vector wider.

## 2. Separating states from their connections

Let $X_l\in\mathbb R^{n\times d}$ represent $n$ streams, each containing $d$ features. A simplified notation makes the connection structure explicit. A read vector $a_l$ aggregates streams for a transformation; a write vector $b_l$ distributes its result; and $P_l$ mixes existing states:

$$
u_l=a_l^\top X_l,\qquad
X_{l+1}=P_lX_l+b_lF_l(u_l).
$$

Both vectors have $n$ elements. Actual implementations may use several branches, different tensor orientations, or input-dependent coefficients. This is an abstraction for analyzing connections, not a line-by-line transcription of official code. Keeping dimensions explicit separates operations that carry old state from operations that introduce new computation.

Hyper-Connections [2] expands width and depth connections into learned combinations. Multiple streams provide different read and write channels, and can exchange information directly. This differs from routing in a mixture of experts: the subject here is connections between residual states around a layer, not automatically selecting different expert parameters for each token.

Increasing stream count also differs from multiplying the transformation's feature dimension by $n$. A branch can read an aggregated $d$-dimensional representation while the surrounding network maintains an $nd$-dimensional state. Compute, activation memory, and connection flexibility consequently need separate accounting. One number cannot describe the entire tradeoff.

## 3. Why inspect products of mixing matrices

Temporarily disable transformation branches and follow only the old-state route. After $L$ blocks, it contains $P_{L-1}\cdots P_0X_0$. Gentle-looking coefficients in individual layers do not ensure a gentle long product. Expansion along a direction can accumulate; a nearly low-rank map can repeatedly discard differences between streams.

Checking individual element magnitudes is insufficient. The spectral norm describes worst-direction amplification, while the singular-value distribution helps reveal contraction or rank degeneration. A matrix can have small elements and still have a large operator norm because many elements act together. A small norm, conversely, does not mean information survives.

When coefficients depend on inputs, record matrices on real examples rather than analyzing only an average. Multiplying averaged matrices and averaging products are different operations. Different examples, layers, and tokens can follow different routes, and a smooth average can conceal a small set of abnormal paths.

mHC [3] introduces constrained mixing to address the possibility that expanded connections disrupt residual-path stability. Ask which matrix receives a constraint, how accurately it is satisfied, and whether the other read and write routes are constrained too. A property of one matrix is not automatically a property of the complete block.

## 4. Doubly stochastic does not mean information preserving

A doubly stochastic matrix has nonnegative entries and row and column sums of one. With an all-ones vector $\mathbf1$, these conditions are:

$$
P_{ij}\ge0,\qquad P\mathbf1=\mathbf1,\qquad
\mathbf1^\top P=\mathbf1^\top.
$$

Row constraints make each output stream a convex combination of input streams. Column constraints preserve the total across streams. A feature shared by every stream remains unchanged, and the mean feature across streams is preserved. This conservation applies separately to each feature coordinate along the stream dimension. It is not conservation of every activation or of the network's total energy.

A doubly stochastic matrix is a convex combination of permutation matrices, so its spectral norm is at most one. Products remain doubly stochastic. For a fixed old-state mixing route, these facts establish nonexpansion. mHC [3] uses this structure to constrain expanded residual connections.

However, the constraints do not imply identity, invertibility, or preservation of differences. The matrix $P=\mathbf1\mathbf1^\top/n$ replaces every stream with the mean. It satisfies all conditions while removing every difference between streams. A permutation matrix instead rearranges streams without losing information. Both belong to the same set, showing that a constraint defines allowable behavior without selecting the best point for a task.

## 5. Two streams: stability can coexist with contraction

Consider the following fixed matrix. All numbers in this example are constructed to explain the mechanism:

$$
P=\begin{pmatrix}0.8&0.2\\0.2&0.8\end{pmatrix}.
$$

For stream features $x_1,x_2$, mixing preserves $(x_1+x_2)/2$ and changes the difference to $0.6(x_1-x_2)$. After $k$ applications, the difference is $0.6^k(x_1-x_2)$. The route does not amplify the state, but steadily makes the two streams more similar.

Starting from $(3,1)$ gives $(2.6,1.4)$ after one application and $(2.36,1.64)$ after another. The mean stays at two while the difference falls from two to 1.2 and then 0.72. If streams initially carry different geometric and texture information, excessive averaging could weaken that division of work. Real residual branches, of course, keep adding and changing information.

| Old-state mixing | Mean | Stream differences | Concern |
| --- | --- | --- | --- |
| Identity | Preserved | Preserved | Limited exchange |
| Permutation | Preserved | Rearranged | Rapid routing changes |
| Two-stream convex mixing | Preserved | Gradually contracted | Streams become similar |
| Mean matrix | Preserved | Immediately removed | State degenerates |

This example explains why activation norms alone are insufficient evaluation. Stream correlations, difference components, and task performance matter too. More streams provide room for specialization; their number does not establish that several independent representations have actually been learned.

## 6. Turning a constraint set into trainable parameters

Direct optimization in the doubly stochastic set can be inconvenient. A common approach maps unconstrained parameters into a positive matrix and alternates row and column normalization. mHC [3] uses Sinkhorn-style normalization for the relevant constraints. Ideal iterations reach target marginals; finite iterations, finite precision, and numerical scales leave an approximate constraint.

Monitor maximum row-sum error, maximum column-sum error, the smallest entry, and iteration count. An exponential parameterization can encounter numerical problems for large inputs; stable implementations need appropriate scaling or operations in the log domain. Additional iterations can improve constraint accuracy but cost computation and backpropagation. Choose based on measured residuals rather than assuming a fixed count is exact.

This use of Sinkhorn should not be confused with optimal transport between image distributions. Both involve matrix scaling, but residual mixing usually uses square matrices with row and column sums of one. A transport coupling matches specified probability masses and may be rectangular. Sharing an algorithm does not make the underlying problems equivalent.

Initialization matters independently. Starting near the mean matrix can make streams similar immediately. Starting near identity or a permutation may preserve more differences, but its optimization benefit requires experiments. Parameterization, initialization, normalization accuracy, and read/write coefficients should be recorded as separate factors rather than collapsed into one architectural switch.

## 7. The whole-network Jacobian has additional terms

Nonexpansion of a fixed matrix route is a precise but limited statement. If $P$ depends on the state, perturbing the state also changes the matrix. The differential includes:

$$
\mathrm d(P(X)X)=P(X)\,\mathrm dX+
(\mathrm dP(X))X.
$$

The fixed mixing norm controls the first term. The second involves derivatives of the connection function. Reading, nonlinear transformation, writing, and normalization add further terms to the block Jacobian. Showing $\|P\|_2\le1$ therefore does not prove that the complete network is nonexpansive or that training must be stable.

Optimization and precision add other dependencies. Gradient clipping, learning rates, loss scaling, and optimizer states affect actual updates. Stable training under one configuration does not exclude failure under another. Structural properties are useful explanatory and diagnostic evidence, but they do not replace observed training behavior.

Preserving a mean also does not preserve semantics. Relevant information may live in stream differences, feature directions, or combinations of coordinates. A matrix can preserve an algebraic invariant while damaging distinctions required by a task. Ask both what survives and what contracts, rather than discussing conservation alone.

## 8. Separate the state budget from the training budget

Multiple streams require additional state storage and may add rearrangement, normalization, and read/write operations. If the main branch still receives a $d$-dimensional aggregate, total FLOPs cannot simply be multiplied by stream count. Yet reporting only its main matrix multiplications omits memory traffic and small operators. Bandwidth and scheduling can limit real throughput.

In an illustrative accounting model, a baseline stores a $B\times T\times d$ state, while multiple streams store $B\times T\times n\times d$. Here $B$ is batch size and $T$ is sequence length. Training also depends on tensors retained by automatic differentiation, checkpointing, and optimizer state. Inference depends on cache lifetimes and opportunities to fuse neighboring operations.

| Decision | Evidence to record | Insufficient substitute |
| --- | --- | --- |
| Increase stream count | Quality at equal budget, memory, throughput | Parameter count alone |
| Add normalization iterations | Constraint residuals, time, training changes | Checking the final layer only |
| Change initialization | Stream differences and loss trajectories | First-step gradients alone |
| Deploy new connections | Latency at real lengths and batches | An isolated matrix multiplication |

If the immediate goal is to stabilize an existing model, inspect normalization, initialization, and training settings in the standard residual baseline first. A more complicated topology needs support from better performance at a comparable budget or useful state specialization. A richer connection diagram is not itself evidence of value.

The accounting should also distinguish persistent state from temporary workspaces. A normalization kernel may use buffers that disappear after a layer, while backward computation can retain intermediate values much longer. Measure peak memory in the complete training or inference loop. Summing visible tensor sizes alone can miss allocation behavior and cannot establish a deployment limit.

## 9. Evaluate both benefits and failure limits

A clear comparison includes standard residual connections, multiple streams without the relevant constraint, and a constrained version. Match the main branch, training data, optimizer, steps, and overall budget where possible. Where matching fails, list differences. A connection change can alter parameters, activations, and compute simultaneously, so final loss alone can obscure the source of gains.

Monitor three levels. First, verify actual matrix constraints. Second, observe activation and gradient norms, stream correlations, and long-route behavior. Third, measure task quality, throughput, memory, and variation across seeds. Matrix properties provide mechanism evidence; task measures provide outcome evidence. A convincing evaluation needs both.

Ablate stream count, constraint accuracy, dynamic versus static read/write coefficients, and initialization separately. If stability requires higher precision or extra normalization iterations, include that cost in the conclusion. If stream differences shrink while quality improves, averaging may help that task; this does not imply every task should maximize or minimize those differences.

For recent work such as mHC [3], interpret author experiments using the stated paper version and public implementation. Do not supply undisclosed training details. This article reproduces no author performance numbers. The transferable lesson is that changing residual topology makes matrix products, constraint residuals, and information contraction formal evaluation targets. Benefits still require verification for the intended task and budget.

A synthetic diagnostic can use inputs containing two complementary feature types, alter one type at a time, and inspect stream and output responses. Such interventions can test different roles without using private data. Low correlation alone does not justify naming streams as semantic modules. Compare fixed and dynamic mixing to separate state exchange from input-dependent routing.

For long routes, inspect several consecutive-layer windows, measuring maximum singular values of old-state products and contraction of difference directions. Compare abnormal windows with actual gradient trajectories. A lack of correspondence may indicate that branch computation dominates. These are diagnostic observations, not proof that matrix products caused a loss change without an intervention.

Save configurations and seeds so another run can reproduce constraints and budgets. A public report can describe stream count, precision, normalization iterations, and memory measurement without exposing private training content. A reviewable failure, such as stable training without a quality gain, can be more useful for engineering choices than showing only the best curve.

Further reading: [selective state spaces and SSD](/en/posts/selective-state-spaces-and-ssd/) covers another state propagation mechanism; [multitask gradient conflict](/en/posts/multitask-gradient-conflict-and-balancing/) separates state geometry from update directions; [optimal transport for image distributions](/en/posts/optimal-transport-for-image-distributions/) explains matrix scaling with different marginals.

## 10. Public references

1. He, Zhang, Ren, Sun. **Deep Residual Learning for Image Recognition**. Identity shortcuts and residual learning: [paper](https://arxiv.org/abs/1512.03385).
2. Zhu et al. **Hyper-Connections**. This article uses arXiv v3 for multiple-stream reading, writing, and expanded connections: [paper](https://arxiv.org/abs/2409.19606v3).
3. Xie et al. **mHC: Manifold-Constrained Hyper-Connections**. This article uses arXiv v2 for constrained residual mixing and implementation analysis: [paper](https://arxiv.org/abs/2512.24880v2).
