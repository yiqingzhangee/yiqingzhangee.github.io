---
title: "Why Might JEPA Bring Image and Text Representations Closer?"
description: "An explanation through product retrieval: positive-pair graphs, whitening, spectral gaps, and how to separate theorems, experiments, and engineering proposals."
date: 2026-12-16
lang: en
translationKey: platonic-representation-jepa
tags: [JEPA, Representation Learning, Multimodal AI]
---

In a product search system, an image encoder might place two visually similar shoes together, while a text encoder gives more weight to sole material. Each works as a retrieval model on its own. Connecting them does not necessarily work well. We might respond by increasing model size, collecting more paired data, or training an adapter.

Before doing that, it helps to ask what each encoder was trained to consider “the same.”

Suppose the image encoder uses photographs of one shoe under different lighting as positive pairs, while the text encoder uses two independent descriptions of one product. Both are encouraged to ignore observation-specific differences and retain product information. A text encoder trained to complete missing words might learn sentence structure very well, without facing that same constraint.

This is an illustrative scenario added for this article, not a paper experiment. It motivates two studies: Huh and colleagues’ *The Platonic Representation Hypothesis* examines convergence between model representations [1]; Balestriero and LeCun’s JEPA work studies conditions that guarantee it [2]. This article starts from the [original introductory lecture](https://bytedance.larkoffice.com/docx/EqShdfGx9o9jd6xPTu8cC7AYnIk), reorganizes the argument, and checks conditions and results against the papers. The theorems and reported data belong to their authors; the product examples, simplified derivations, and evaluation proposals below are explanatory additions.

## 1. Which Relationships Are Being Aligned?

An image encoder produces $f_I(x)$ for a photograph; a text encoder produces $f_T(y)$ for a description. Their first coordinates need not mean the same thing. Subtracting vectors coordinate by coordinate usually tells us little.

A better starting point is the relationship among a batch of products. Which products are A’s nearest neighbors? Is A closer to B than to C? Agreement suggests that the representations share some structure.

This is the measurement perspective of the Platonic Representation Hypothesis. The 2024 paper observes that stronger vision and language models in its comparisons judge sample relationships more similarly. It hypothesizes convergence toward shared statistical structure of reality [1]. Observing a correlation does not establish that every model converges to one unique representation.

Two common metrics ask different questions:

| Metric | Comparison | Interpretation |
| --- | --- | --- |
| Mutual k-nearest neighbors, mNN | Find each sample’s k nearest neighbors in both spaces and measure set overlap | More shared neighbors indicate more similar local structure; distances need not match |
| Centered Kernel Alignment, CKA | Compare centered similarity matrices with a normalized measure | Captures broader sample relationships; the result depends on the kernel and estimator |

Retrieval accuracy adds another step: actually connect the spaces and see whether the right product ranks near the top. Improvements in mNN, CKA, and retrieval are related but distinct evidence. None directly establishes better reasoning or generation.

## 2. How Do Positive Pairs Change What a Model Retains?

Imagine two editors independently describing one product. One emphasizes color, the other its use. If wording differs sufficiently independently, bringing the descriptions’ embeddings together encourages retention of shared product information.

Two masked versions of one advertisement also share its slogan, word order, and phrasing. A model can exploit those details to complete training.

The 2026 paper calls these constructions **good views** and **bad views**, respectively [2, §2.3]. The names are relative to cross-modal alignment. For generating a brand’s copy, its wording can be useful information.

Write an observation as

$$
x=g(s,u),
$$

where $s$ is the state we care about and $u$ is how it is observed or expressed. Ideal independent views take the form

$$
x_1=g(s,u_1),\qquad x_2=g(s,u_2),\qquad u_1\perp u_2\mid s.
$$

Conditional independence matters. Two texts attached to the same SKU may both come from one template, or describe different product versions. Grouping data is only a start. We must check whether shared information comes from the product or from a template.

This explains why masking more words has no universally right answer. Light masking preserves shared wording; heavy masking may remove size or material along with it. Augmentation strength and positive-pair meaning need separate decisions.

## 3. Reading the Theorem Through Its Objective

A full JEPA can include a prediction network. To isolate alignment, begin with the paper’s identity-predictor setting: bring two embeddings together and constrain them to prevent collapse [2, §2.1].

For state pairs $(s,s')$ drawn from $\pi$, consider

$$
\min_h\ \mathbb E_{\pi}\|h(s)-h(s')\|^2,
\qquad
\mathbb E_p h=0,\quad
\mathbb E_p[hh^\top]=I_k.
$$

The last two conditions impose whitening: zero coordinate means and identity covariance. They exclude mapping all inputs to a constant vector. Whitening controls second moments; it does not make a distribution Gaussian or establish that two spaces are aligned.

Assume $\pi$ is symmetric with both marginals equal to $p$. Whitening gives $\mathbb E_p\|h(s)\|^2=k$. Expanding the square yields

$$
\mathbb E_\pi\|h(s)-h(s')\|^2
=2k-2\,\mathbb E_\pi\langle h(s),h(s')\rangle.
$$

Training therefore maximizes inner products along positive-pair edges without letting every point coincide. **How data are connected enters the objective directly.**

Let $\Pi$ contain edge weights $\pi(s,s')$, and let $D=\operatorname{diag}(p)$. The normalized relationship matrix is

$$
K_\pi=D^{-1/2}\Pi D^{-1/2}.
$$

Under this idealized objective, an optimal representation uses the leading k nonconstant spectral directions of this matrix. It selects a subspace, rather than prescribing identical coordinate values [2, Proposition 1].

### Why does a spectral gap matter?

If directions k and k+1 are equally good, models can choose different subspaces at the same loss.

A hand-calculated example is a ring of four states, each connected to its two neighbors with equal weight. Its normalized adjacency matrix has eigenvalues $1,0,0,-1$. Remove the constant direction and keep one dimension: two zero-eigenvalue directions compete for that slot. Two models can choose different directions. An orthogonal transformation in one dimension only changes a sign; it cannot turn one direction into the other. This example illustrates a missing gap, not a measured paper result.

When $\mu_k>\mu_{k+1}$, the selected subspace has a definite boundary. Changing its orthonormal basis preserves geometry, leaving an orthogonal transformation as the remaining freedom. The paper calls this a “rotation”; strictly, reflections are included.

### Which assumptions must hold together?

The Platonic Representation Theorem can be summarized by these conditions [2, Theorem 1]:

- Modalities observe one finite state world through injective renderings that do not confuse different states.
- Their positive pairs follow the same relationship distribution on states.
- We compare population optima of the same class of orthogonally invariant optimization problem.
- The optimum is unique except for orthogonal transformations; for whitened squared error, a spectral gap supplies this guarantee.

Under these assumptions, a shared $h^\star$ exists such that

$$
f_m^\star\circ g_m=Q_mh^\star,\qquad Q_m^\top Q_m=I_k.
$$

The proof pulls each modality’s optimization back to state space. If all solve the same problem and its optimal answers form one class, they obtain different coordinate versions of the same answer.

Lossy observations, finite training, unequal dimensions, and learnable predictors change the problem. LeJEPA’s SIGReg also uses stronger distributional regularization. The paper does not establish uniqueness under that full-distribution constraint from the whitened objective’s spectral gap; it retains uniqueness as an assumption [2, §2.1].

## 4. Why Can Strong Models Still Fail to Align?

Separate two situations.

First, the relationship graphs differ. Images might group products by appearance, while text groups them by use. The paper’s bound for spectral representations increases with relationship-matrix mismatch and decreases with the spectral gap [2, Theorem 2]. This describes structural stability, not a formula for predicting mNN directly.

Second, a representation contains information absent from the other modality. Images retain backgrounds; text retains editorial phrasing. Such information can be stable within each space without having a cross-modal counterpart.

Consider a simplified example. Both modalities retain state signal $s$, plus independent noise $u_I$ and $u_T$. Assume these variables are independent, zero-mean, and unit-variance. The representations are $(s,u_I)$ and $(s,u_T)$. They are already whitened. The first coordinate aligns, but the second has no shared information. Even optimal orthogonal alignment leaves expected squared error of 2. Reorientation cannot create information shared between modalities.

The paper measures the fraction of representation variance explained by state using $\rho(f)$ and derives a nuisance-related error lower bound under its assumptions [2, Theorem 3]. In practice, check both whether product information has been learned and whether many dimensions also encode templates, backgrounds, or source websites.

Why discuss next-token prediction? Cross-entropy with a linear softmax head can be written as

$$
-\langle h(c),w_y\rangle+
\log\sum_v\exp\langle h(c),w_v\rangle.
$$

The authors interpret a prefix and its next token as positives, and the second term as an anti-collapse term in their JEPA framework [2, Proposition 4]. But this uses two encoders and is generally identifiable only up to an invertible linear map, not necessarily an orthogonal one. Their explanation that next-token prediction retains more document nuisances is a prediction to test, not a direct corollary of the spectral JEPA theorem.

## 5. How Much Do the Experiments Establish?

Controlled comparisons are most informative. The Flickr experiment fixes the text backbone and compares objectives. Table 1 reports mean mNN of 0.062 for independent-caption JEPA, 0.047 for masked-view JEPA, and 0.042 for next-token prediction, versus 0.010 for random initialization [2, Table 1]. This supports an effect of views and objectives on alignment, while absolute scores remain modest.

At larger scale, Table 3 uses WIT-1024 and frozen DINOv2 ViT-B as its reference. The following is a selected summary of the authors’ results, not a new experiment:

| Comparison | mNN | Linear CKA |
| --- | --- | --- |
| 109M good-view JEPA | 0.184 | 0.507 |
| 109M next-token prediction, matched corpus | 0.111 | Not reported |
| 109M bad-view JEPA, matched corpus | 0.088 | Not reported |
| Publicly pretrained Qwen2.5-72B | 0.154 | 0.418 |
| Publicly pretrained Llama-3-70B | 0.151 | 0.380 |
| CLIP B/32 text encoder | 0.124 | 0.339 |

The first three rows are more useful for comparing objectives within an experiment. The other rows provide public-model benchmark comparisons with different data, budgets, and objectives. Qwen2.5 text models should not be conflated with Qwen2.5-VL. Leading this alignment task does not show that a 109M encoder can replace a general-purpose language model.

The paper also reports mNN 0.109 after 21.6 million good-view JEPA samples, versus 0.111 after 900 million next-token samples on the same corpus [2, Figure 1; §4.2]. That is about 42 times the samples, or about 14 times the text tokens read, because views per sample differ. Sample efficiency is not automatically equivalent training speed or compute efficiency.

Applications have conditions too. Connecting a frozen vision encoder to a text decoder still requires paired samples to fit the map. Unequal image and text feature dimensions use a rectangular map with orthonormal rows, outside the equal-dimensional rotation theorem’s direct scope [2, §2.2; §5.1]. COCO CIDEr 0.838 comes from specified encoders, decoder, and sampling choices; it should not be merged with another configuration’s score.

Pair-free alignment exploits higher-order geometry of two data clouds. Success does not follow simply from whitening them [2, §5.2]. Table 4 in that section uses top-1 for CIFAR-10 and top-5 for CIFAR-100 and ImageNet-100. Accuracy figures need those qualifiers.

## 6. A Product-Retrieval Trial

These are evaluation proposals suggested by the mechanism, not a product-retrieval recipe already validated by the paper.

First define the distinctions the task must retain. Searching for the same shoe model differs from searching for shoes with a similar use. If size, version, or material determines the right answer, positive-pair grouping must not casually merge them.

Create two training groups: independent descriptions of the same product, and masked views of one description. Keep backbone, budget, and optimization comparable; record samples, tokens, and elapsed time separately. Split training, validation, and test by product, so another description of a training product does not leak into testing.

Evaluate both whether the spaces agree and whether retrieval improves. Use mNN and CKA for the former, Recall@K for the latter. Report difficult subsets separately: similar appearance but different material, or similar copy but different versions. Keep pairs used to fit a mapping separate from the final test set.

Finally, check nuisance sensitivity. Change a product’s background or rewrite its template while preserving attributes. Then change attributes while retaining the template. Representations should be stable to the first changes and sensitive to the second. Passing only the first test may mean positive-pair constraints also erased necessary product distinctions.

This trial asks a specific question: does reorganizing positive pairs improve the product distinctions that matter to us? It is a better basis for selection than importing a paper’s efficiency multiplier.

## 7. Sources and Version Notes

This is a reorganized technical interpretation based on a lecture and papers. It does not reuse the lecture’s long passages, flowchart, or glossary. Hand-calculated examples illustrate mechanisms and are not the authors’ measurements. Reported results are attributed to their papers; this blog has not independently reproduced the experiments.

- **Starting material:** [*From the Platonic Representation Hypothesis to JEPA Theorems: An Engineer’s Introduction*](https://bytedance.larkoffice.com/docx/EqShdfGx9o9jd6xPTu8cC7AYnIk), the original Chinese lecture. Access depends on its Feishu permissions.
- **[1]** Minyoung Huh, Brian Cheung, Tongzhou Wang, Phillip Isola. [*The Platonic Representation Hypothesis*](https://arxiv.org/abs/2405.07987v5), ICML 2024. See also the [project page](https://phillipi.github.io/prh/).
- **[2]** Randall Balestriero, Yann LeCun. [*Proving and Improving the Platonic Representation Hypothesis with JEPAs*](https://arxiv.org/abs/2610.39302v1), October 2026 preprint, v1. Conditions and numerical results were checked against the [paper text](https://arxiv.org/html/2610.39302v1).
- **Architecture background:** Mahmoud Assran and colleagues. [*Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*](https://arxiv.org/abs/2301.08243), CVPR 2023. It introduces I-JEPA with a learnable predictor, useful for comparison with the simplified theoretical setting here.

Both main papers’ arXiv pages state [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This article credits the authors and sources and adapts wording, structure, and examples. The original lecture’s rights and permissions remain subject to its author’s or rights holder’s terms.
