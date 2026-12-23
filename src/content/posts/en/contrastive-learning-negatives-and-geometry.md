---
title: "What Contrastive Learning Separates: Negatives, Temperature, and Geometry"
description: "Read InfoNCE as candidate classification, work through a household-object retrieval example, and connect false negatives and embedding probes to SimCLR batches and MoCo queues."
date: 2026-12-23T00:54:00Z
lang: en
translationKey: contrastive-learning-negatives-and-geometry
tags: [Contrastive Learning, InfoNCE, Representation Learning, SimCLR, MoCo]
---

Photograph a cup at home and search your album for another picture of that exact cup. Now change the request: find every cup. The photographs have not changed, but the relevant relationship has. A chipped white cup and an intact white cup should be separated for the first request and both accepted for the second.

“Pull positives together and push negatives apart” leaves this decision unspecified. Which candidates enter the comparison? Which one is declared the only answer? How much gradient goes to a candidate that looks almost correct? The encoder does not independently discover whether we intend instance or category retrieval.

This article connects CPC, SimCLR, MoCo, and Wang and Isola's geometric analysis through that hypothetical task. All example numbers are manually chosen illustrations, not training results. The focus is competition and diagnosis within one embedding space, distinct from the cross-modal alignment theorem in the [JEPA article](/en/posts/platonic-representation-jepa/).

## 1. Self-Supervision Supplies a Candidate Rule

An encoder produces $h=f(x)$. An optional projection head and normalization produce $z=g(h)/\|g(h)\|_2$. The training program creates views, appoints an anchor and a positive, and collects negatives. Its label comes from this construction rather than a human category annotation.

A negative is initially a procedural identity: it is not the designated match. That does not establish semantic irrelevance. Two source photographs might even depict the same physical cup. Deduplication and entity grouping consequently affect the learning objective, not just dataset cleanliness.

CPC asks a context representation to find a real future observation, scoring in latent space rather than reconstructing every waveform sample or pixel [1, §2.2–2.3]. SimCLR asks an augmented image to find another view of its source image [2, §2.1]. Similar losses can encode different questions.

For cups, removing a tablecloth might reduce a shortcut; cropping away the chipped rim might remove an instance identifier. Color distortion acceptable for generic category retrieval can violate a color-specific request. Strong augmentation needs a task check. Self-supervision removes some annotation work but retains responsibility for defining equivalence.

## 2. InfoNCE Classifies a Changing Set of Options

Let $q$ be a unit anchor and $k_+$ its positive. Add $K$ negatives, giving a candidate set $\mathcal C$ of size $K+1$. Define

$$
s_j=q^\top k_j,\qquad a_j=s_j/\tau,\qquad
p_j=\frac{e^{a_j}}{\sum_{r\in\mathcal C}e^{a_r}},\quad \tau>0.
$$

The single-anchor loss is

$$
\ell=-\log p_+
=-\frac{s_+}{\tau}+\log\sum_{j\in\mathcal C}e^{s_j/\tau}.
$$

The denominator includes the positive and excludes the anchor's self-match. This is cross-entropy over candidate positions. Its correct class is “this round's matching option,” not a permanent cup category. MoCo explicitly describes the operation as a multiway dictionary lookup [3, §3.1].

In CPC's ideal sampling model, one candidate comes from $p(x\mid c)$ and the others independently from the marginal $p(x)$. The posterior for the correct position is proportional to $p(x_j\mid c)/p(x_j)$: the common product of marginal probabilities cancels [1, §2.3]. The score measures matching relative to a background distribution.

Under that sampling model, the population loss gives $I(X;C)\geq\log(K+1)-\mathbb E\ell$. The right side cannot exceed $\log(K+1)$. It is neither an exact information measurement nor a retrieval score. Mined negatives and correlated queues alter the sampling assumptions. For engineering decisions, candidate classification is usually more inspectable than a broad claim about maximizing useful information.

## 3. Gradients Explain Temperature's Allocation

Treat similarities temporarily as independent scalars. Differentiation gives

$$
\frac{\partial\ell}{\partial s_j}
=\frac{p_j-\mathbf1[j=+]}{\tau}.
$$

Gradient descent raises positive similarity and lowers negative similarities with unequal weights. For negatives $u,v$,

$$
\frac{p_u}{p_v}=\exp\left(\frac{s_u-s_v}{\tau}\right).
$$

At fixed similarities, lowering temperature concentrates relative negative weight on more similar candidates. This explains the hard-negative weighting examined by SimCLR [2, §5.1]. It does not make every absolute gradient larger. If the positive already strictly leads, its probability approaches one at very low temperature and the gradients approach zero. An incorrect leading candidate creates a different limit.

Holding keys fixed, the anchor gradient is

$$
\nabla_q\ell=\frac1\tau
\left(\sum_{j\in\mathcal C}p_jk_j-k_+\right).
$$

The update compares the positive with a probability-weighted candidate center. It is not equal repulsion along every negative edge. If $q=v/\|v\|_2$, backpropagation also applies

$$
\nabla_v\ell=\frac{I-qq^\top}{\|v\|_2}\nabla_q\ell.
$$

Normalization removes the radial component. These are single-anchor partial derivatives, not complete training dynamics. In SimCLR, vectors also appear as other anchors' candidates, and the shared encoder accumulates all those paths. None of this derives a universally optimal temperature.

## 4. One Cup, Two Retrieval Tasks, One False Negative

Here is an original illustrative case. Anchor A shows the front of a chipped white cup. A′ shows its side; B is a different, intact white cup; C is a glass pitcher; D is a wooden spoon. Training labels only A′ positive. The similarities below are hand-selected, all within the cosine range.

| Candidate | Object | Instance | Category | $s_j$ | Logit |
| --- | --- | --- | --- | --- | --- |
| A′ | Same chipped cup | Relevant | Relevant | $0.8$ | $4$ |
| B | Different white cup | Irrelevant | Relevant | $0.7$ | $3.5$ |
| C | Glass pitcher | Irrelevant | Irrelevant | $0.2$ | $1$ |
| D | Wooden spoon | Irrelevant | Irrelevant | $0.0$ | $0$ |

This table also illustrates the conflicting edges: training attracts A toward A′ and repels A from B; category retrieval wants B to remain a useful neighbor. B is a legitimate hard negative for instance retrieval and a false negative for category retrieval. “False” must be relative to the intended task.

The table uses $\tau=0.2$; its Instance and Category columns state relevance for the two retrieval tasks. Logits $(4,3.5,1,0)$ give probabilities approximately $(0.597,0.362,0.030,0.011)$ and loss $0.516$. Similarity derivatives are approximately $(-2.014,1.811,0.149,0.055)$. Most negative pressure falls on the other cup.

Changing only temperature to $0.1$ gives logits $(8,7,2,0)$, probabilities approximately $(0.730,0.268,0.002,0.0002)$, and loss $0.315$. B's derivative rises to approximately $2.68$. Ranking has not changed. Lower loss and stronger pressure against a category-relevant neighbor can occur together.

There is a second failure: identity checking might reveal that B actually depicts A's cup in another source file. It is then false for instance retrieval too. Reliable identity metadata can support duplicate masking or a multiple-positive objective. Those operations change the denominator or target distribution; they are not unchanged single-positive InfoNCE.

Multiple positives also permit different objectives. Taking the negative logarithm of their summed probability asks the relevant set to receive sufficient mass; one easy photograph can dominate. Requiring probability for each positive puts more pressure on covering different views. The choice depends on whether retrieval needs one match or broad coverage. Without reliable identity information, turning every similar candidate into a positive can introduce erroneous merging instead of resolving false negatives.

## 5. Normalization Makes Alignment and Uniformity Inspectable

Without norm control, scaling features can sharpen a softmax without improving neighbor order. Unit vectors turn inner products into cosines and satisfy

$$
\|q-k\|_2^2=2-2q^\top k.
$$

Increasing positive inner product therefore decreases positive squared distance. Wang and Isola analyze alignment and uniformity in this geometry [4, §4]. Here we use the positive-distance loss convention, consistent with their Figure 6 implementation:

$$
\mathcal A=\mathbb E_{(x,x^+)}
\|z(x)-z(x^+)\|_2^2,\qquad
\mathcal U_t=\log\mathbb E_{x,y\ \mathrm{iid}}
e^{-t\|z(x)-z(y)\|_2^2},\quad t>0.
$$

Read both as lower-is-better diagnostics. Alignment measures designated positive closeness. Uniformity is sensitive to close random pairs and concentration in a few regions. Mapping everything to one point gives $\mathcal A=0$ but $\mathcal U_t=0$; separated pairs make the latter negative.

Uniformity means neither balanced category counts nor identical pairwise distances. Zero mean is insufficient: put half the points at each of two opposite directions and the mean vanishes while many points coincide. Coordinate variances do not establish a uniform distribution either. Fix dimension, $t$, sample count, and sampling protocol when comparing measurements.

Good instance-positive alignment can coexist with cups being pushed apart. Better global uniformity cannot correct a category relevance definition. These metrics describe geometry; they do not supply missing task labels.

## 6. The Denominator Encourages Spread, With Limits

For independent marginal negatives, a fixed encoder and fixed temperature, increasing $K$ yields

$$
\mathbb E\ell-\log K\ \longrightarrow\
-\frac1\tau\mathbb E_{(x,x^+)}z(x)^\top z(x^+)
+\mathbb E_x\log\mathbb E_y
e^{z(x)^\top z(y)/\tau}.
$$

The first term connects to alignment through the distance identity. The second penalizes high-similarity density around each anchor. For unit vectors,

$$
e^{z(x)^\top z(y)/\tau}
=e^{1/\tau}e^{-\|z(x)-z(y)\|_2^2/(2\tau)}.
$$

This exposes the Gaussian distance potential behind the denominator [4, Theorem 1]. But the limiting term averages a per-anchor logarithm. $\mathcal U_t$ takes the logarithm after averaging all pairs. They generally differ. Related minimizing distributions do not establish equality of finite-batch objectives.

The analysis assumes normalized features, symmetric positives with matching data marginals, and independent marginal negatives. SimCLR's two negative views of one source are correlated; MoCo also mixes historical encodings. The limit offers an interpretation, not proof that either training procedure reaches the ideal distribution.

Perfect alignment and continuous uniformity may be jointly unrealizable. If every view of each member of a finite source dataset coincides, only finitely many feature points remain [4, §4.2]. A practical acceptance criterion should not demand continuous uniformity there. This single-space result also does not prove that different modalities must learn identical geometry.

## 7. SimCLR Batches and MoCo Queues Pay Different Costs

SimCLR makes $2N$ views from $N$ source images. Each anchor has one positive and $2N-2$ negatives after excluding itself; both positive directions enter the average [2, §2.1]. Current shared parameters encode all views, with gradients through the current graph.

MoCo stores historical keys in a first-in, first-out queue, adding the current batch and removing the oldest [3, §3.2]. Dictionary capacity can exceed batch size. It neither re-encodes the entire dataset each step nor inherently requires drawing a small random subset from the queue.

The key encoder starts as a copy of the query encoder and subsequently follows

$$
\theta_k\leftarrow m\theta_k+(1-m)\theta_q,\qquad 0\leq m<1.
$$

Backpropagation updates the query branch, not the key branch through the contrastive loss. Momentum reduces changes between encoding times; it does not refresh cached keys.

| Decision | SimCLR batch | MoCo queue |
| --- | --- | --- |
| More candidates | Larger batch or distributed collection | Larger queue without matching batch growth |
| Main storage | Current views and backward activations | Query activations and cached key vectors |
| Temporal consistency | Current parameters; augmentation and batch statistics still matter | Historical parameters; momentum reduces drift |
| Distinct checks | Memory, communication, statistical leakage | Key age, drift, queue state after recovery |

With capacity $Q$ and $B$ new keys per step, a full turnover takes roughly $Q/B$ steps. This is a capacity estimate, not a measured performance law. More coverage also means older keys, while excessive smoothing can lag the query encoder. Re-encode fixed samples and measure cosine changes by key age to separate insufficient candidates from stale representations.

Gradient accumulation does not automatically create a larger contrastive batch: separately computed microbatch denominators never compare their candidates. Record source images, views, updates, and elapsed time in fair comparisons. SimCLR reports that batch-size advantages shrink with longer training [2, §5.2], rather than proving unlimited benefit from more negatives.

Candidate sources matter too. One household repeatedly photographing white cups might dominate the queue. Large capacity then need not mean many distinct objects. Count independent identities, source proportions, and duplicate keys before deciding to change sampling. Balancing by object changes the background distribution. That may suit retrieval, but it should be an explicit experimental choice rather than an invisible adjustment reported only as queue length.

## 8. Choose the Projection Interface With Probes

SimCLR finds a nonlinear head useful in its visual experiments and evaluates downstream features before that head. It also tests differences in retained augmentation information [2, §4.2]. This supports testing separate interfaces, not a theorem that every encoder needs two projections or that a head removes only irrelevant details.

For cups, color may be a nuisance or an explicit search condition. Compare $h$, normalized $h$, and $z$ using declared readout rules and the same instance and category tests. Do not measure geometry in one space and attribute another space's retrieval performance to it.

Useful frozen-feature probes include a linear category classifier, attribute classifiers for color or chips, and a background classifier for shortcuts. Probe failure means the specified reader and data budget cannot readily extract information; it does not prove information is absent. Success does not establish that a nearest-neighbor index uses it.

Inspect centered covariance spectra and neighbor occurrence frequencies too. Dominant eigenvalues can suggest dimensional collapse; a few photographs becoming neighbors of almost every query can suggest hubness. Unit norms prevent magnitude differences, not these failures. A two-dimensional visualization can flag suspicious groups but cannot replace tests in the original space.

For empirical uniformity, exclude self-pairs and fix random pairs across model comparisons. Two views of one source should not masquerade as independent objects. Estimate alignment on a separately declared positive set. With substantial category imbalance, report natural-distribution diagnostics and, when useful, a balanced-sampling version, labeling them separately. This distinguishes changed geometry from a measurement that simply sampled more easily matched cups.

## 9. Fix Relevance Before Designing the Evaluation

No object experiment has been performed here. To test the proposal, split training, validation, and testing by physical object. Test queries and the test gallery must still include different photographs of the same held-out objects; otherwise instance retrieval has no correct answers. Audit adjacent shots, duplicates, and shared backgrounds.

Report instance Recall@K and confusion with different objects of the same category. For category retrieval, evaluate category-relevant ranking and rare-category subsets. Change background or lighting while preserving identity, then separately change color or a chip. These paired checks distinguish intended invariance from erased attributes.

Record candidate entropy, positive-to-hardest-negative gaps, and a sampled, manually audited false-negative rate. Measure alignment, uniformity, and spectra on a fixed independent test sample. Hold candidate definitions constant during a small temperature comparison; record age when changing queue capacity. If category retrieval worsens while candidate classification improves, inspect erroneous repulsion before widening the model. If old keys drift, investigate queue duration.

Fix gallery size and photographs per object too. More photographs of each identity may make instance recall easier; many similar white cups may make it harder. State these conditions and aggregate uncertainty by object rather than treating correlated photographs as independent observations. Changing temperature, queue capacity, and sampling together can produce an improvement without identifying its cause. Compare individual changes first, then test their combination.

The four papers do not guarantee arbitrary augmentations preserve task information, universal projector benefits, or better retrieval from lower contrastive loss. This article adds a task-specific worked example and evaluation framework, not a new theorem or performance result.

Continue with [graph message passing and bottlenecks](/en/posts/graph-message-passing-and-bottlenecks/) to compare candidate relations with neighbor aggregation. The [expansion and compression article](/en/posts/when-to-expand-or-compress/) concerns interface capacity. Here the prior question is what training asks that interface to retain.

## 10. References

- **[1]** Aaron van den Oord, Yazhe Li, Oriol Vinyals. [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748), 2018. Checked [v2 text](https://arxiv.org/html/1807.03748v2), §2.2–2.3, for candidate posteriors and InfoNCE sampling assumptions.
- **[2]** Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey Hinton. [A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709), ICML 2020. Checked [v3 text](https://arxiv.org/html/2002.05709v3), §2, §4.2, and §5, for candidate counts, projection experiments, and temperature analysis.
- **[3]** Kaiming He, Haoqi Fan, Yuxin Wu, Saining Xie, Ross Girshick. [Momentum Contrast for Unsupervised Visual Representation Learning](https://arxiv.org/abs/1911.05722), CVPR 2020. Checked [v3 text](https://arxiv.org/html/1911.05722v3), §3, for dictionary lookup, queues, and momentum. This describes original MoCo, without importing later versions' projection-head changes.
- **[4]** Tongzhou Wang, Phillip Isola. [Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere](https://arxiv.org/abs/2005.10242), ICML 2020. Checked [v1 text](https://arxiv.org/html/2005.10242v1), §3–4 and Figure 6, for assumptions, limits, and the positive-distance implementation. No experiments were reproduced or context-free benchmark numbers quoted.
