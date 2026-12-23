---
title: "Graph Message Passing and Bottlenecks: What Aggregation Keeps"
description: "Derive permutation-equivariant aggregation, multiset collisions and GIN's WL bound, then separate diffusion, communication bottlenecks, sampling misses and evaluation leakage."
date: 2026-12-23T00:53:00Z
lang: en
translationKey: graph-message-passing-and-bottlenecks
tags: [Graph Neural Networks, Message Passing, GraphSAGE, GIN, Evaluation]
---

Adding neighbor vectors is a reduction operation, but it also determines which differences a model can recover. More graph layers let distant nodes enter the computation. They do not guarantee that the information those nodes carry remains usable.

Start with the relations and information required by the target, then choose an architecture. This article concerns ordinary local message passing with shared parameters on given edges. Node, graph and edge prediction require different readouts; conclusions for one task do not automatically transfer to another. Every numerical case, graph and task below is independently constructed for illustration. No training or performance experiments are reported.

## 1. Unordered Neighbors, Node-Aligned Outputs

Let $X$ contain node features, $A$ be the adjacency matrix and $P$ permute node indices. A node prediction function should satisfy:

$$
F(PX,PAP^\top)=PF(X,A).
$$

This is permutation equivariance: reorder the input and the output follows. It does not make every node's prediction identical. A graph-level readout usually requires permutation invariance, so relabeling cannot change the whole-graph prediction.

A local update can be written as:

$$
m_v^{(k)}=\operatorname{AGG}_k
\left(\{\!\{\phi_k(h_v^{(k-1)},h_u^{(k-1)},e_{uv}):
u\in\mathcal N(v)\}\!\}\right),
\qquad
h_v^{(k)}=\psi_k(h_v^{(k-1)},m_v^{(k)}).
$$

The double braces denote a multiset. Neighbors have no natural order, but their features can repeat. Shared functions and symmetric aggregation preserve the required behavior under relabeling. Meaningful direction, relation type or time belongs in the neighborhood definition or message function.

Sum, mean and channelwise maximum ignore ordering. GraphSAGE also considers an LSTM aggregator, but an LSTM is order-sensitive. Randomly permuting its inputs during training does not prove exact invariance for each forward pass [2]. Selecting the first neighbors in storage order can likewise make numbering affect predictions.

Equivariance removes an irrelevant dependence on indices. It neither guarantees information preservation nor solves graph isomorphism. A useful implementation check relabels a fixed graph and maps predictions back, comparing them with a declared floating-point tolerance.

## 2. Mean Preserves Proportions, Sum Can Preserve Counts

Choose features $a=(1,0)$ and $b=(0,1)$ and two illustrative multisets:

$$
M_1=\{\!\{a,a,b\}\!\},\qquad
M_2=\{\!\{a,a,a,a,b,b\}\!\}.
$$

Both means are $(2/3,1/3)$ and both maxima are $(1,1)$. Their sums are $(2,1)$ and $(4,2)$. A target depending on counts needs a distinction that mean has removed. A target depending only on composition might benefit from that invariance.

The mean collision survives any shared elementwise encoding: replicate every element equally and the average stays unchanged. Xu et al. analyze this distinction through multiset functions [3]. An ordinary mean does not necessarily recover the full distribution either; an inadequate encoding can collapse different distributions.

Raw sum is not automatically injective. Scalar multisets $\{\!\{1,4\}\!\}$ and $\{\!\{2,3\}\!\}$ both sum to 5 and average to 2.5. Encoding each scalar with $\phi(x)=(x,x^2)$ produces sums $(5,17)$ and $(5,13)$. Squaring resolves this chosen collision, not every possible continuous multiset.

| Aggregator | Information in This Case | Definite Loss | Priority Check |
| --- | --- | --- | --- |
| Raw mean | Average features and composition clues | Uniform replication count | Does the target need counts? |
| Encoded sum | Learnable type and count information | Collisions with insufficient encoding | Encoding, scale and capacity |
| Channelwise maximum | Strongest response per channel | Multiplicity of identical elements | Is existence sufficient? |
| Normalized weighted sum | A weight-dependent summary | No general multiset preservation guarantee | Does selection miss evidence? |

Supplying the full neighborhood size alongside mean recovers the sum of those same features. Supplying only the sampled size cannot recover original counts. More discriminating aggregation may also retain irrelevant variation and complicate optimization. This is an information comparison, not a ranking of generalization accuracy.

## 3. A Two-Hop Calculation Reveals Two Separate Failures

Construct directed edges from leaves $p,q$ to $a$, from leaf $s$ to $b$, and from $a,b$ to root $r$. Use incoming neighbors without self-loops. Set $x_p=1,x_q=4,x_s=2$ and all other initial scalars to zero. Remove weights and activations:

$$
h_v^{(k)}=\sum_{u\in\mathcal N_{\rm in}(v)}h_u^{(k-1)}.
$$

After one step, $a$ holds 5, $b$ holds 2 and $r$ holds zero. After two steps, $r$ holds 7. One layer cannot read the leaves; two layers establish a path.

With mean at every update, the branch states become 2.5 and 2, and the root becomes 2.25. The direct mean of all leaves is $7/3$. Hierarchical averaging weights the branches equally, rather than every two-hop leaf equally.

Now change $p,q$ to 2 and 3. The sum at the root remains 7. That compression is correct for a total-sum task. It is insufficient for asking whether any leaf equals 4, whose answer changed. A larger prediction head cannot recover a difference from identical inputs.

Kipf and Welling's GCN uses symmetric degree normalization after adding self-loops [1]:

$$
H^{(k+1)}=\sigma(SH^{(k)}W^{(k)}),\qquad
S=\widetilde D^{-1/2}(A+I)\widetilde D^{-1/2}.
$$

This is not the simple mean above. Without weights and nonlinearities, $S^2X$ accumulates weighted two-step walks. Degrees influence path weights; self-loops and return paths also retain nearer information. “Two layers cover two hops” describes reachability, not preservation of the entire induced neighborhood.

Check whether the dependency enters the receptive field, then whether aggregation distinguishes the inputs the target needs. Reach and resolution are separate requirements.

## 4. GIN Matches a Conditional 1-WL Bound

The one-dimensional Weisfeiler–Lehman test, or 1-WL, repeatedly assigns a new color from a node's current color and the multiset of neighbor colors. Its ideal hash distinguishes different inputs. Message passing approximates this refinement with learned vector functions.

Xu et al.'s upper bound concerns their neighborhood-aggregation model class. With the same initial labeling, graph pairs indistinguishable to 1-WL cannot be distinguished by that ordinary aggregation mechanism [3]. Matching its power requires conditions on injective aggregation, node updates and graph readout, with enough iterations. Their sum-encoding construction assumes a countable feature universe and bounded multiset sizes.

GIN uses:

$$
h_v^{(k)}=\operatorname{MLP}_k\left(
(1+\epsilon_k)h_v^{(k-1)}
+\sum_{u\in\mathcal N(v)}h_u^{(k-1)}
\right).
$$

The central-node contribution must remain distinguishable together with neighbor information. Seeing a sum in the formula is insufficient to claim the theorem's guarantee. The scalar collision above remains a collision after any MLP receiving the identical aggregate. Suitable initial encoding or preceding representations matter. Finite width, precision and training do not guarantee learning an injective function.

For another constructed counterexample, compare a six-node cycle with two disconnected triangles, starting from identical node features. Every node has two neighbors. Each 1-WL iteration gives every node the same color, and both graphs have the same color counts. Standard aggregation and the corresponding graph readout cannot distinguish them, although the graphs are not isomorphic. Additional structural features change the information supplied and therefore the comparison.

GIN's result is about expressivity within a local aggregation class. It is not complete isomorphism testing, a promise of better generalization, or a guarantee of reliable long-range communication.

## 5. Oversmoothing Suppresses Distinguishing Signals Through Diffusion

Consider the simplified propagation $H^{(K)}=S^KX$. On a finite, connected, undirected graph with positive self-loops, the leading eigenvalue is one and the other eigenvalues have magnitude below one. Repeated multiplication attenuates signal components along those other eigenvectors.

This gives a basic mechanism for oversmoothing: mixing weakens components that distinguish nodes. With symmetric normalization, the limiting representation depends on degrees, so raw node vectors need not become literally identical. Disconnected graphs have separate limiting subspaces for their components.

Oono and Suzuki analyze nonlinear GCN dynamics under conditions involving graph spectra and weight singular-value scales [5]. Their result supports examining propagation and weights together. It does not prescribe a universal depth at which every graph network fails. Residual paths, input injection and different message functions alter the dynamics.

Diagnostics can track layerwise differences, representation rank and decay of task-relevant directions. Average cosine similarity alone is insufficient: a common offset or scale can increase similarity while useful differences survive. Compare representation changes with the performance of a fixed readout.

Residuals and shallow-to-deep combinations may retain earlier information. Reducing depth, however, can make a genuinely distant dependency unreachable. Not every deep-network failure is oversmoothing.

## 6. Oversquashing Limits Communication of Relevant Distinctions

Construct a complete binary tree with key–value pairs at leaves and a query key at its root. Messages travel only from children to parents. The root must return the queried leaf value. At depth $d$ there are $2^d$ leaves. Exponential growth is a property of this illustrative tree, not every graph.

Because the query has not reached the leaves, each branch must summarize multiple possible answers into finite-width states. The root selects afterward. Node representations need not become similar for this communication problem to arise. Alon and Yahav analyze such long-range bottlenecks and distinguish oversquashing from oversmoothing [4].

Capacity reasoning must specify the target. Suppose each leaf stores one independent binary value, the root may subsequently query any key, and summaries entering the root contain $C$ bits in total. Exact answers for all queries require distinguishing $2^{2^d}$ assignments. The summaries have at most $2^C$ states, requiring $C\geq 2^d$. This constructed argument assumes finite precision, all assignments and exact recovery. It is not an unconditional bound on arbitrary real-valued networks.

If the target asks only for the sum, a sufficient statistic can merge many assignments legitimately. If the query first travels downward, leaves may select relevant information and the communication argument changes. Many nodes or a bridge edge alone do not prove task-relevant oversquashing.

Potential interventions include wider states, different communication edges and query-dependent selection. Shortcuts change visibility, cost and possibly relation semantics. Random neighbor removal may delete essential evidence. Residuals preserve local state without automatically widening a graph cut. Evaluate the effect on distant information, not just aggregate accuracy.

## 7. Sampling Bounds Cost and Changes Visibility

GraphSAGE learns shared aggregation functions rather than only storing a separate trained vector for each node. It can therefore generate representations for unseen nodes with compatible features [2]. That functional capability does not guarantee transfer across a changed node or relation distribution.

If outward hop budgets are $f_1,\ldots,f_K$, a target's computation expansion is roughly bounded by:

$$
1+f_1+f_1f_2+\cdots+\prod_{j=1}^K f_j.
$$

This is a pre-deduplication expansion budget, not the unique-node count or an end-to-end runtime formula. APIs may order fanouts by model layer rather than outward distance; document the convention. Fetching shared features once must still preserve the intended message incidences.

For fixed neighbor vectors, a uniformly sampled mean can be unbiased for the full mean. Multiple random layers and nonlinearities generally remove that guarantee for the final prediction. An ordinary sampled sum also differs from the full sum; sampling probabilities and appropriate correction matter. Larger batches do not recover each target's missing neighborhood.

For an illustrative degree-$D$ node with one essential neighbor, sampling $s\leq D$ neighbors uniformly without replacement misses it with probability $1-s/D$. Even an expressive aggregator cannot obtain evidence it never reads.

Separate sampling misses, which occur before evidence enters the model, from compression along an already available message path. Record direction, sampling distribution, replacement rules and graph snapshots for training and inference. More complete inference neighborhoods constitute a distribution change requiring validation, not an automatically lossless upgrade.

## 8. Transductive Overlap Is Not Inherently Label Leakage

Transductive node classification may permit the complete graph and unlabeled-node features during training, while restricting supervised loss to training labels. The original GCN uses this semi-supervised setup [1]. Shared neighbors, or test nodes participating in propagation, do not inherently leak labels.

Audit information against the protocol: did held-out labels enter loss, features, propagation seeds or target statistics? Were test scores used for model selection? Was each edge or feature available at prediction time? Separate batches cannot fix answers already embedded in features. Conversely, correct supervision masks can make mixed computation subgraphs legitimate.

Inductive evaluation must specify whether it holds out nodes or entire graphs, and which edges are visible at each stage. A claim of unseen-node evaluation needs scrutiny if training learned their dedicated ID embeddings or accessed their structure. Disjoint target IDs are only part of a split specification.

Temporal prediction also restricts edge occurrence and feature availability. A target at time $t$ should use the permitted snapshot $A_{\leq t}$ and features $X_{\leq t}$. Retrospectively completed associations, future-window statistics and outcome-generated edges are not permitted merely because they lack a label column. Historical training labels must also have matured by the training cutoff.

Legitimate overlap still creates dependence. Random node splits test label completion on a fixed graph; they do not automatically represent new communities, new graphs or future periods. Time, component or entity-group holdouts are useful additional comparisons, but change the task and should be reported separately. Uncertainty estimates must respect dependent units rather than treat all nodes as independent repetitions.

## 9. Give Different Failures Different Checks

Keep a feature-only baseline, then compare a simple message-passing model with adequate reach. Relations may supply similarity, complementary information or cross-type interactions. An edge does not imply equal labels, and more complex aggregation may not help if neighbors provide no usable evidence.

Paired multisets test collisions; the two-hop calculation tests reach; tree queries test communication; repeated sampling with a fixed model tests misses and prediction variance. These are proposed diagnostics, not experiments performed here. Combining them into one score would obscure the mechanism.

For oversmoothing, track layerwise representations and readout performance. For oversquashing, alter distant leaves on the same graph and inspect root predictions or local sensitivity, then compare width or shortcut interventions. Small gradients can also arise from activation saturation, so they do not alone establish a bottleneck. Use structure, target dependencies and paired inputs together.

Report quality and resource costs. Classification may use average precision, explicitly defined PR-curve integration or other task-appropriate metrics, alongside class prevalence, thresholds and calibration. Degree, distance and time strata reveal failures hidden by averages. Resource accounting should include sampling, feature reads, model computation and peak memory; GPU utilization is not completion speed.

The scope is limited to standard local aggregation, explicit graph visibility and synthetic cases. It does not cover every higher-order network, positional encoding or graph Transformer, and supplies no universal depth, fanout or hidden width. Expressivity, communication and evaluation credibility require separate evidence.

Reading path: [Contrastive Learning, Negatives and Geometry](/en/posts/contrastive-learning-negatives-and-geometry/) examines representation objectives; [Causal Discovery, Identifiability and DAGs](/en/posts/causal-discovery-identifiability-and-dags/) examines which structures data can identify. [AI Foundations for Engineers](/en/posts/ai-foundations-for-engineers/) supplies training and verification basics, while [Attention Resource Tradeoffs](/en/posts/attention-resource-tradeoffs/) compares finite state with accessible history. The [Expansion and Compression article](/en/posts/when-to-expand-or-compress/) helps explain channel and position compression; it does not prove graph expressivity.

## References

1. Kipf & Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907), ICLR 2017. Checked arXiv v4: propagation and semi-supervised loss.
2. Hamilton, Ying & Leskovec, [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216), NIPS 2017. Checked arXiv v4, Section 3: sampling, shared aggregation and order sensitivity.
3. Xu et al., [How Powerful are Graph Neural Networks?](https://arxiv.org/abs/1810.00826), ICLR 2019. Checked arXiv v3, Sections 3–5: multisets, GIN and WL conditions.
4. Alon & Yahav, [On the Bottleneck of Graph Neural Networks and its Practical Implications](https://arxiv.org/abs/2006.05205), ICLR 2021. Checked arXiv v4: bottleneck analysis, Section 5 and Appendix E. The tree case here does not reuse their benchmark.
5. Oono & Suzuki, [Graph Neural Networks Exponentially Lose Expressive Power for Node Classification](https://arxiv.org/abs/1905.10947), ICLR 2020. Checked arXiv v5: conditional asymptotic conclusions.
