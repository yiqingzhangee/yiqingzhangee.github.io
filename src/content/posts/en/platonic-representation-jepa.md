---
title: "From the Platonic Representation Hypothesis to JEPA Theorems: An Engineer’s Introduction"
description: "A guide to representations, positive pairs, whitening, the Platonic Representation Hypothesis, JEPA theorems, experiments, and engineering applications."
date: 2026-12-16
lang: en
translationKey: platonic-representation-jepa
tags: [JEPA, Representation Learning, Multimodal AI]
---

> **TL;DR**
>
> - **The core question:** Can a model that sees only images and a model that reads only text develop similar internal understandings of the world, without communicating during training?
> - **2024:** An MIT team proposed the Platonic Representation Hypothesis. It observed convergence between representations in different modalities, but offered evidence rather than a proof.
> - **2026:** LeCun and Balestriero used the JEPA framework to give a conditional mathematical proof: with the right positive pairs, representations learned in different modalities differ only by a rotation.
> - **Key numbers:** A text-only JEPA with 109 million parameters achieved an alignment score of 0.184, above Qwen2.5’s 0.154 with 72 billion parameters. On the same corpus, it reached the alignment level of next-token prediction using 21.6 million rather than 900 million samples: 1/42 as many samples, or 1/14 as many tokens.
> - **Scope:** The advantage is in representation alignment, not general reasoning or coding. The proof assumes an idealized setting, including a finite world and lossless observations.

> **“Good views” in one sentence.** Self-supervised training first specifies which two inputs count as “the same thing”—a positive pair—and then brings their representations closer. **Good views** are two independent observations of the same scene, such as two human descriptions of one image: “a dog running on the beach” and “a puppy playing by the sea.” The wording differs; the scene is what they share. This pushes the model to extract the scene itself. **Bad views**, by contrast, are two corruptions of a single observation, such as masking the same sentence twice; the model can get by using shared wording. Section 3.2 explains the distinction.

> **Reading guide**
>
> - Chapter 1 covers the minimum concepts needed to read the papers; readers familiar with representation learning can skim it.
> - Chapter 2 explains the original 2024 hypothesis. Chapter 3 explains why, and under which conditions, the 2026 paper establishes it.
> - Chapter 4 presents the experiments, Chapter 5 the applications, and Chapter 6 the theoretical limits and debates.

The two central papers are:

- Huh, Cheung, Wang, and Isola, *The Platonic Representation Hypothesis*, ICML 2024, arXiv:2405.07987, here called the “2024 hypothesis paper.”
- Balestriero and LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs*, an October 2026 preprint, arXiv:2610.39302, here called the “2026 JEPA paper.”

---

## 1. Foundations: How Does a Model “Understand” the World?

Let us start with six basic concepts. Think of this chapter as a vocabulary warm-up: the arguments that follow rely on them.

### 1.1 Representations and embeddings: turning the world into coordinates

A neural network cannot process the concept “cat” directly; it processes numbers. A **representation**, also called a feature, is a set of numbers a model computes for an input, typically a vector—for example, an array of 384 floating-point values. Mapping an image or a piece of text into such a vector is called **embedding**. The module that performs the mapping is an **encoder**.

For a frontend-engineering analogy, an embedding is a structured “feature fingerprint” for each record. Similar records have fingerprints that lie closer together geometrically. The notation $f(x) \in \mathbb{R}^{k}$ means “encoder f maps input x to a k-dimensional vector.” In this paper, k is often 384.

The important point is that representations are **internal** to a model. Pixels and text describing the same orange cat are entirely different inputs. But if two models really “understand” that they describe the same cat, there should be some correspondence between their vectors.

### 1.2 Modalities: different channels for observing the world

A **modality** is a type of data channel: images, text, audio, video, sensor measurements, actions, and so on. Images are composed of pixels; text is composed of tokens, roughly words or word fragments after segmentation. Their raw forms have nothing in common.

The 2024 hypothesis paper studies precisely this cross-modal relationship. A vision model and a language model train independently on their own data and never exchange internal vectors. Will their internal “maps of the world” nevertheless converge?

### 1.3 Latent space: the model’s coordinate system

The high-dimensional space occupied by embedding vectors is called **latent space**, or embedding space. Think of it as a map: each input is a point, and distances express semantic similarity. In a well-trained space, “dog” and “wolf” are close, while “dog” and “car” are far apart.

When comparing models, we should not compare vectors coordinate by coordinate. One model might use its first coordinate for color and its second for shape, while another does the reverse. What matters is the **structure of relationships between points**: the shape of the map, rather than the orientation of its axes. The papers use **kernel** to refer to a full similarity table defined through vector inner products. Look up a pair of data points and the table tells you how similar they are.

### 1.4 How to tell whether two models “think alike”

Measurement is the foundation of this research direction. The two papers mainly use two metrics.

The first is **mutual k-nearest neighbors**, abbreviated **mNN**. For the same batch of samples—for example, 1,024 images with captions—find the k nearest neighbors of each sample in the vision model’s space and separately in the language model’s space. The papers use k=10. Measure how much the two neighbor sets overlap. The overlap ratio ranges from 0 to 1: zero means no common neighbors, while one means identical sets. Chance is about 10/1024 ≈ 0.01. This metric concerns local neighborhoods, not exact distances. It is intuitive and relatively permissive, and is the main metric in the 2024 hypothesis paper.

The second is **Centered Kernel Alignment**, or **CKA**. Center each model’s full similarity table, then compute a normalized correlation between the two tables. It also ranges from 0 to 1; one means identical relational structure. CKA is much stricter than mNN because it requires agreement across all sample pairs. The 2024 paper found that CKA’s trend was too weak for small models and therefore used mNN for its main results. The 2026 paper reports both as complementary evidence.

There are also retrieval metrics. **R@1**, or Recall at 1, is the fraction of queries for which the correct caption ranks first among 1,000 candidates when retrieving text from an image. Chance is just 0.1%. This requires fitting an alignment transformation on a validation set and evaluating it on a test set.

### 1.5 Self-supervision and positive pairs: specifying what counts as the same thing

Most modern pretraining is **self-supervised learning**: training signals come from the data itself rather than manual labels. A central mechanism is defining **positive pairs**—declaring that “these two inputs should count as the same thing”—and bringing their representations together while preventing every input from collapsing to one point.

**Representation collapse** is a typical failure mode. If a model can make positive-pair distance zero by mapping every input to the same vector, it will happily output a constant. Such representations contain no useful information. Self-supervised methods therefore use an **anti-collapse term** to spread vectors out and make different dimensions carry information. VICReg, Barlow Twins, DINO, and the LeJEPA used here differ substantially in how they design that term.

The diagram connects these concepts. One world state produces observations in two modalities, and two independent encoders map them into different coordinate systems. The papers seek to establish that these systems differ only by a rotation.

<div class="representation-flow" role="group" aria-label="One world state passes through two modalities and independent encoders into two latent spaces">
<div class="flow-origin"><strong>The same world state z</strong><br />Example: an orange cat lying on a sofa</div>
<div class="flow-pair"><div class="flow-node">Image rendering g1</div><div class="flow-node">Text rendering g2</div></div>
<div class="flow-pair"><div class="flow-node">Image observation x1<br />A collection of pixels</div><div class="flow-node">Text observation x2<br />A description</div></div>
<div class="flow-pair"><div class="flow-node">Image encoder f1<br />Trained independently</div><div class="flow-node">Text encoder f2<br />Trained independently</div></div>
<div class="flow-pair"><div class="flow-node">Latent space 1<br />Coordinate system A</div><div class="flow-node">Latent space 2<br />Coordinate system B</div></div>
<div class="flow-result">Latent space 1 ← Aligned by one rotation Q → Latent space 2</div>
</div>

Here **rotation** means a high-dimensional orthogonal transformation. It changes orientation without stretching or shearing, and preserves every pairwise distance. If two spaces differ only by a rotation, their “map shapes” are identical; they were simply drawn facing different directions.

---

## 2. The Platonic Representation Hypothesis: An Observation from 2024

The 2026 paper did not appear out of nowhere. It responds to a bold conjecture proposed in 2024 by the MIT team of Huh, Cheung, Wang, and Isola, the last of whom is a prominent researcher in visual representation learning. Understanding the conjecture is the first step toward understanding what LeCun’s work proves.

### 2.1 Where the name comes from: shadows on a cave wall

In *The Republic*, Plato tells the allegory of the cave. Prisoners are chained inside, seeing only shadows of real objects projected onto a wall and taking those shadows to be reality. The philosopher’s task is to turn around, leave the cave, and see the real world illuminated by the sun.

The 2024 paper borrows this image. Training data—photographs and text—are “shadows on the wall,” projections of the same real world Z through different sensors. A photograph is the world projected through a camera; a description is the world projected through language. The conjecture is that stronger models increasingly recover the same statistical structure of the “reality outside the cave.” That hypothetical convergence point is a **platonic representation**, and the conjecture is the **Platonic Representation Hypothesis**, or **PRH**.

### 2.2 The formal statement

> Neural networks trained on different data, in different modalities, and with different objectives are converging in their representation spaces toward a shared statistical model of reality.

“The same” does not mean coordinate-wise equality of output vectors. It means that an overall rotation can bring the relationships between points into correspondence: the same map shape, possibly with different orientations, as in Section 1.3.

### 2.3 Four kinds of empirical evidence

The paper first organizes evidence scattered across earlier studies into four categories.

**First, models trained with different architectures and objectives can be “stitched.”** Model stitching joins the first part of model A to the latter part of model B, with a learnable adapter in between. If performance barely drops, their representations at that layer speak the same internal language, up to a transformation. Lenc and Vedaldi showed in 2015 that vision models trained separately on ImageNet and Places-365 could be stitched successfully. Later work found that sometimes even learning an adapter is unnecessary: zero-shot stitching works directly. In 2023, researchers also found “Rosetta neurons” with matching activation patterns across vision models, like a shared dictionary independently discovered by each model.

**Second, a simple mapping can connect modalities.** Merullo and colleagues found in 2022 that a single linear projection could connect a vision model’s output to a large language model and perform well on visual question answering and captioning. The reverse direction—text into vision—also works. Sorscher and colleagues found that word embeddings of visual concept names could be mapped isometrically to the corresponding image embeddings. Isometry preserves distances, a strong signal of “the same space in different coordinates.” Similar phenomena have been observed between audio and language models.

**Third, larger and stronger models align better.** Kornblith and colleagues showed in 2019 that representations of larger models were more aligned than those of smaller models. The 2024 paper’s central experiment uses WIT, a dataset of Wikipedia images and captions, with 1,024 paired samples. Language models range from BLOOM and LLaMA to a 65-billion-parameter model; vision models include ViT, MAE, DINOv2, and CLIP. Language-modeling ability and language–vision alignment are approximately linearly correlated, in both directions: stronger language models resemble stronger vision models more closely. Language models that align better with DINOv2 also perform better on Hellaswag commonsense reasoning and GSM8K mathematics.

**Fourth, artificial models align with biological brains.** Yamins and colleagues found in 2014 that higher-performing vision networks better predicted neural responses in the higher visual cortex of macaques. The structure of human-perceived color distances can also be recovered from word vectors trained on text alone.

### 2.4 Why convergence might occur: three selective pressures

Beyond observation, the paper proposes three mechanisms driving convergence, collectively called **selective pressures**.

| Pressure | Meaning | Engineering analogy |
| --- | --- | --- |
| Task generality | Each task constrains the space of possible representations. Satisfying more tasks leaves fewer acceptable representations. Contrastive learning, masked reconstruction, and autoregressive modeling solve huge numbers of subtasks. | More test cases leave fewer implementations that pass them all; implementations eventually become similar. |
| Model capacity | If a globally optimal representation exists, larger models can express a wider set of functions and are more likely to include that optimum. | A broader search space offers more chances of reaching the global optimum rather than a limited local solution. |
| Simplicity bias | Gradient descent has an implicit “Occam’s razor”: among equally good fits, it favors simpler solutions. This preference strengthens with model size and further reduces the set of acceptable solutions. | Like lint rules or a shortest-path principle, it steers you toward the simplest viable implementation. |

### 2.5 What the endpoint looks like: a PMI kernel

In an idealized world of discrete events and bijective observation functions—lossless, one-to-one observations—the paper derives a contrastive-learning result: the inner products learned by a Bayes-optimal encoder are proportional to **Pointwise Mutual Information**, or **PMI**, between events.

PMI measures how much more often two events occur together than pure coincidence would suggest:

$$
\log \frac{P(a,b)}{P(a)P(b)}
$$

For independent events, the joint probability is the product of the marginals, so PMI is zero. Events that frequently occur together have positive PMI. Because bijections preserve probabilities, different modalities in this idealized world learn the same PMI kernel. In other words, the model seeks an embedding where vector similarity corresponds to shared information in co-occurrence.

**Mutual information** is the expected value of PMI. It quantifies “how much knowing A reduces uncertainty about B.” The papers use it later when discussing limits on alignment.

### 2.6 The hypothesis’s weaknesses: observation is not a theorem

The 2024 paper explicitly acknowledges its limits. They explain the entry point of the 2026 work.

- **Trends rather than a proof.** The PMI derivation assumes bijective observations, which do not hold in reality. For practical self-supervised objectives, it remains unclear when convergence must occur and when it fails.
- **Absolute scores remain low.** Cross-modal mNN peaks at about 0.16, far from its theoretical maximum of one. Whether that constitutes strong or weak alignment is an open question.
- **Lossy observations impose a ceiling.** Language cannot convey the full experience of seeing a total solar eclipse, while an image cannot express abstract statements such as “I believe in freedom of speech.” Modalities carrying different amounts of information cannot converge completely; their mutual information limits alignment. Experiments varying caption density found that richer, less lossy captions improved alignment, lending initial support to this interpretation.
- **Counterexamples exist.** Narrow tasks such as protein-structure prediction or lane keeping can use shortcut representations without converging toward a general world model. Evidence mainly concerns vision and language; fields such as robotics lack a standardized world-state representation.
- **Perhaps this is only a humanlike bias.** The AI community imitates human intelligence and shares similar hardware and architectural choices. Convergence might favor a humanlike solution rather than a uniquely possible form of intelligence.

The 2026 JEPA paper targets the first weakness: can an observed trend become a conditionally guaranteed theorem, with a practical lever for improving it?

---

## 3. JEPA and the Platonic Representation Theorem

The 2026 paper’s approach is simple to state: instead of waiting for models to become large enough to converge, ask which training conditions make convergence mathematically inevitable. Its answer centers on JEPA and positive-pair selection. This chapter introduces JEPA and builds up the theorem.

### 3.1 What JEPA is: predicting in representation space instead of reconstructing inputs

**JEPA**, the **Joint-Embedding Predictive Architecture**, is a self-supervised architecture LeCun has advocated since 2022. Its image version, I-JEPA, first demonstrated the approach in vision in 2023. To understand how it differs from traditional approaches, compare two objectives.

Reconstruction methods such as BERT’s masked language modeling hide part of an input and try to recover the exact original tokens. Exact reconstruction requires spending capacity on wording and word order. JEPA instead encodes two views of a sample and brings their vectors together in representation space. It predicts abstract representations rather than raw inputs, encouraging retention of shared information and removal of view-specific details.

A general JEPA loss has two parts: a prediction term bringing positive-pair embeddings together, and an anti-collapse regularizer. This paper analyzes the simplest **identity-predictor** case: directly comparing embeddings by mean squared distance, without an intervening learnable prediction network. It explicitly excludes world-model versions with learnable or action-conditioned predictors. The experiments use **LeJEPA**, a JEPA variant with theoretical guarantees proposed by the same authors in 2025. Its anti-collapse term, **SIGReg**, pushes the batch embedding distribution toward a standard isotropic Gaussian $\mathcal{N}(0, I_k)$: each coordinate has zero mean and unit variance, and coordinates are uncorrelated.

### 3.2 Good and bad views: positive pairs decide what counts as “the same thing”

The crucial distinction concerns the source of positive pairs. Different sources steer the model in different directions.

> **Good views**
>
> Positive pairs are **two independent observations of the same scene**.
>
> - Images: two photographs of the same cat, or two frames of a video.
> - Text: two independent descriptions of the same image, such as “a dog running on the beach” and “a puppy playing by the sea.”
>
> Wording, viewpoint, and lighting can differ. The scene itself is what they share. To bring the observations together, the model must extract information that persists across them.

> **Bad views**
>
> Positive pairs are **two corruptions of one observation**.
>
> - Images: two crops of the same photograph.
> - Text: two randomly masked versions of the same sentence, such as “a dog [MASK] the beach” and “[MASK] running on the beach.”
>
> They share the original sentence’s word order, wording, and chosen descriptive details. The model can rely on those surface cues without recognizing the same scene expressed differently.

“Bad” is a label relative to cross-modal alignment, not a claim that such training is useless. Wording matters for writing tasks; camera viewpoint may matter for a robotic world model that must act. Whether to retain such information depends on the task. Under this definition, a vision model such as DINOv2 is itself a bad-view JEPA, because its positive pairs are crops of one image. The paper acknowledges this directly.

Simply making augmentation stronger does not solve the problem. Light masking lets the model rely on original-sentence details. Heavy masking can leave two descriptions of different scenes with the same few common words, confusing the scenes instead. Good views organize relationships by shared scenes, avoiding the gamble of creating the right links through random corruption.

### 3.3 Whitening: making a point cloud into a standard sphere

One more technical concept is needed: **whitening**. It centers embeddings at zero and transforms their covariance matrix to the identity, normalizing directional variance and removing correlations between dimensions. Geometrically, it resembles reshaping a stretched or flattened point cloud into a standard sphere.

Whitening serves two roles. First, it prevents collapse: vectors cannot all coincide or occupy only a few directions; they must span the space. Second, it establishes a common scale for comparing spaces. Once both are normalized to the same spherical shape, orientation remains the difference to resolve. The proof’s “second-order anti-collapse” objective imposes the whitening constraints

$$
\mathbb{E}[h]=0,\qquad \mathbb{E}[hh^\top]=I_k.
$$

### 3.4 The Platonic Representation Theorem: when modalities must differ only by rotation

First define the theorem’s world. Imagine a finite set Z of states, each with its occurrence probability. M modalities observe it through rendering functions $g_m$: images produce pixels, while text produces token sequences. Each modality trains its JEPA independently on its observations, with positive pairs specified by a distribution $\pi_m$.

Theorem 1, the **Platonic Representation Theorem**, requires four conditions:

1. **Injective rendering.** Different world states do not render into the same observation. Observation does not confuse states, though modality-specific details may remain.
2. **Shared positive pairs.** Every modality has the same positive-pair distribution: $\pi_1 = \cdots = \pi_M = \pi$. In each modality, “which states count as two observations of the same scene” is represented by the same relation graph.
3. **Population optimality.** The analysis concerns an optimal solution in the training limit, not an intermediate state of finite-step gradient descent.
4. **Uniqueness up to rotation.** Optimal solutions differ only by an orthogonal transformation. For whitened JEPA, a spectral gap ensures this condition, as Section 3.5 explains.

The conclusion is that there exists a world-level embedding $h^\star$, and each modality’s optimal encoder satisfies

$$
f_m^\star \circ g_m = Q_m h^\star,
$$

where $Q_m$ is orthogonal. Any two modalities differ only by the rotation $Q_m Q_{m'}^\top$.

> **The proof’s core intuition:** Injective rendering changes coordinates without changing the problem. Pull each modality’s objective back through its rendering function to world-state space, and you obtain the same optimization problem—the paper’s Lemma 1. If all M modalities solve the same problem, whose optimum is unique up to rotation, they obtain differently rotated versions of the same answer. No step depends on anything specific to images or text, so the theorem applies to any modalities and any number of them.

This advances the 2024 hypothesis into a conditional theorem. Convergence is no longer merely an observation about larger models: with matching positive-pair relationships, independent training must produce rotation-equivalent representations. The conditions also suggest an intervention: to align modalities, ensure that their positive pairs connect the same world states.

### 3.5 Spectral gaps: why the optimum is unique up to rotation

The fourth condition needs a concrete basis. The paper models positive-pair relationships as a graph. Each world state is a node; frequently paired states are connected by edges weighted by their joint probability $\pi(z, z')$. Write this graph as $K_\pi$, a normalized adjacency matrix, and decompose it into eigenvalues $\mu_0 \geq \mu_1 \geq \cdots$ and eigenvectors.

Proposition 1 gives a clean result: with mean squared prediction error and whitening for anti-collapse, the optimal JEPA embedding consists of the graph’s k leading eigenvectors. This is a **spectral embedding**, the population form of the classical manifold-learning method Laplacian eigenmaps. Intuitively, the model uses its k available dimensions to retain the graph’s principal relational structure. The loss equals

$$
2\sum_{i=1}^{k}(1-\mu_i).
$$

A **spectral gap** exists if the k-th eigenvalue exceeds the next: $\mu_k > \mu_{k+1}$. A clear separation between the leading k directions and the rest uniquely determines the optimal subspace. The subspace is unique, but its coordinate axes can still rotate freely within it—exactly uniqueness up to rotation. Without that separation, other solutions beyond rotations can also become optimal, and Theorem 1’s premise fails.

### 3.6 Mismatched positive pairs: bounding the error

In practice, modalities cannot have identical positive-pair distributions. Theorem 2 asks how much mismatch can cause how much misalignment. After the best rotation, the root-mean-square distance between spectral embeddings has an upper bound. You need not memorize the formula; it depends on two quantities:

- **The numerator: the difference between positive-pair graphs.** Greater differences between $K_{\pi_1}$ and $K_{\pi_2}$ increase the error bound.
- **The denominator: the spectral gap.** Larger gaps reduce the effect of the same kernel difference. Directions with large gaps are “protected.”

The theorem predicts that alignment concentrates in leading directions with clear spectral gaps. Directions near the spectral tail, lacking gap protection, may not align at all. Numerical tests on 300 randomly generated finite worlds, with 8 to 39 states, put every actual error below the theoretical bound; the largest reached only 18% of the bound. Experiments show the same structure: after optimal rotation, image–text correlation reaches 0.70 on the text space’s first principal direction and falls to about 0.1 by direction 60.

### 3.7 Nuisances: dimensions spent on wording cannot be recovered

Real observations carry world-state information and modality-specific **nuisances**: a sentence’s vocabulary and syntax, or a photograph’s viewpoint and lighting. Nuisances are independent of state and meaningful only within their modality. A text description cannot determine camera viewpoint, so nuisances across modalities have no rotational correspondence.

The paper defines a measurable **scene-explained fraction**, $\rho(f)$: the proportion of embedding variance explained by world state, with the remainder attributable to nuisance. $\rho=1$ means the representation depends only on state. Theorem 3 proves that spending dimensions on nuisances permanently reduces cross-modal alignment; no rotation can recover them. The alignment-error lower bound is

$$
2k(1-\min_m \rho(f_m)).
$$

Proposition 3 connects this to good and bad views. Under the spectral-gap condition, good-view JEPA learns a pure function of state, with $\rho=1$, because state is all two independent observations share. Bad-view JEPA avoids wasting dimensions only when corruption preserves more state information than nuisance information. Light masking and cropping often preserve wording and viewpoint well, allowing nuisances to occupy dimensions.

This can be measured. Flickr provides five independent captions per image, a natural “one state, five nuisances” testbed. Over the first 32 principal directions, good-view JEPA has $\rho=0.804$, bad-view JEPA 0.655, and next-token prediction 0.608. Their ordering exactly matches actual alignment errors against DINOv2; the theoretical lower bounds and observed errors rank them consistently.

### 3.8 Views and data jointly determine what is learned

Theorem 4 broadens the picture: any mixture of positive-pair rules induces a “world kernel” on world states, and JEPA learns its spectral embedding. An error term $\tau$ measures how deeply pairs mix state with nuisance. Good views directly reproduce the world kernel by design, so $\tau=0$. Bad views cannot actively choose their kernel; data coverage determines it. Weak corruption connects a sample mostly to itself. Dense data are needed for overlapping corruptions to form chains within a scene.

Synthetic-world experiments quantify this cost. The “link reach” needed by bad views decreases with samples per state N as $\Delta \propto \log N / N$, whereas good views can align exactly starting with one sample per state. This provides a mechanism for alignment through scale: bad views can align, but require much denser data to reconstruct the relationship graph good views start with. Real data introduce further problems. Web alt text often contains brand names, potentially connecting unrelated scenes through shared branding. Such kernel contamination does not disappear at any data scale.

### 3.9 Next-token prediction: brought into the bad-view JEPA framework

The dominant objective for large language models is **next-token prediction**, or autoregressive language modeling: predict the next token from a prefix, using softmax cross-entropy. Proposition 4 rewrites it as a JEPA-like mathematical structure, with different positive pairs and anti-collapse terms.

Expanding cross-entropy yields two terms. The prediction term $-\langle h(c), w_y \rangle$ brings context encoding h(c) toward the vector of the correct next token y. The log-partition term $\log \sum_v e^{\langle h(c), w_v \rangle}$ does not depend on the correct answer and prevents token vectors from crowding together, playing the role of anti-collapse, analogous to contrastive uniformity. The context encoder and token embedding table become two encoders, and the positive pair is a prefix and its following token, both from the same document.

This places next-token prediction in the bad-view category. Prefix and continuation share document-level nuisances: wording, style, and local expression habits. A model can learn enormous amounts of knowledge, but it also spends capacity fitting language-specific regularities that do not contribute to cross-modal alignment. The paper identifies a second implicit positive-pair type: at optimality, contexts followed by the same token cluster around that token’s output vector, a phenomenon called neural collapse. Those contexts then become weak positives for one another. But one token rarely identifies an entire scene. Connecting different descriptions of the same scene requires long chains of shared continuations and therefore very dense data. Frequent function words—articles and prepositions—and document style also create erroneous cross-scene links. The framework thus offers a mechanism for why language and vision align partially, largely through scale.

> **A rigor boundary:** Proposition 3’s strict form concerns spectral JEPA with one encoder in one space. Next-token prediction has two encoders; its optima are identifiable only up to a general invertible linear transformation, GL(k), a broader class than rotations. The claim that next-token prediction wastes dimensions on nuisances is therefore a **testable prediction**, not a strict corollary. Chapter 4 tests that prediction.

---

## 4. Experiments: How the Predictions Fare on Real Data

Beyond theory, controlled experiments test three predictions: whether good views align better, whether next-token prediction ranks last, and whether the advantage scales to hundreds of millions of samples.

### 4.1 Experimental design: the same BERT, different objectives

To isolate view selection, the small-scale experiments use the same text encoder: a BERT architecture with hidden size 384, 12 layers, six attention heads, and approximately 109 million parameters, initialized randomly and trained from scratch. Tokenizer and maximum sequence length are fixed. Three objectives share this architecture:

- **Good-view JEPA:** two independent human captions of one image form a positive pair, each providing one global and several local views.
- **Bad-view JEPA:** two randomly masked versions of one caption form the pair.
- **Next-token prediction:** standard autoregressive training with causal attention.

The alignment reference is a frozen **DINOv2 ViT-B image encoder**. DINOv2 is Meta’s 2023 open-source self-supervised vision model and the visual benchmark of the 2024 paper. Evaluation follows that paper’s public protocol: extract every layer’s features for WIT-1024’s 1,024 Wikipedia image–caption pairs, clip at the 0.95 quantile, L2-normalize, calculate mutual 10-nearest neighbors, and report the maximum across layer pairs. No manual labels are involved; evaluation examines spontaneously learned relationships.

### 4.2 The Flickr comparison: the objectives rank as predicted

The main small-scale setting is Flickr30k: 29,000 training images with five independent human captions each, naturally suited to good views. The image model is a ViT-S image JEPA trained from scratch. The text model is the same 33-million-parameter BERT-S under three objectives. Evaluation uses 1,000 test pairs for mNN against image JEPA, and image-to-text R@1 after fitting a rotation on validation data. Table 1 reports three-seed averages:

| Objective | Mutual 10-NN | R@1 | R@5 |
| --- | --- | --- | --- |
| Good-view JEPA | **0.062** | **0.044** | **0.133** |
| Bad-view JEPA | 0.047 | 0.027 | 0.095 |
| Next-token prediction | 0.042 | 0.021 | 0.077 |
| Random initialization | 0.010 | 0.001 | 0.011 |

The ordering holds for every seed, with differences several times larger than seed variation. Absolute scores may look low, but chance mNN is 0.01; good views reach six times that level. A key control concatenates two captions of the same image and feeds them to next-token prediction. Its mNN barely changes, from 0.042 to 0.043. The same positive-pair information is available, but a different objective cannot exploit it, suggesting an objective rather than data advantage.

The ranking survives stricter CKA evaluation and use of frozen DINOv2 as the visual reference in Table 2; good views lead at every DINOv2 scale. MSR-VTT video experiments show transfer of the rule: use different frames of one video for image positives and different captions for text positives. With good views on both sides, mNN is 0.067; with good views only on the text side, 0.059; with bad views on both sides, 0.039, versus chance of 0.01. Matching masking severity and view count across good and bad views barely changes the good-view advantage.

### 4.3 At 940 million images: the 109M-versus-72B comparison

The paper next approaches industrial pretraining scale. The text side uses a 384-dimensional, BERT-Base-scale model with 109M parameters, trained separately with good and bad views. The corpus is captions for roughly 940 million web images in Recap-DataComp-1B, corresponding to about 320 million unique images after deduplication—comparable to the 400 million image–text pairs used for CLIP. DINOv2 stays frozen throughout.

Comparisons use scores of publicly pretrained models under the same WIT-1024 protocol: the Qwen2.5 family from 0.5B to 72B, Llama-3-8B/70B, Mistral-7B, and CLIP’s text encoder trained jointly on 400 million image–text pairs. The source emphasizes a point often lost in popular summaries: **the 109M model trains only on text and never sees pixels, whereas Qwen2.5, CLIP, and other comparators are described there as largely using mixed image–text or multimodal training**. This is not a matched comparison between identically trained models; it compares a small, text-only, good-view model with large, conventional-objective models on the same alignment test.

Table 3’s results at 900 million samples, all against the same frozen DINOv2 ViT-B, are:

| Text encoder | Mutual 10-NN | Linear CKA | Parameters / notes |
| --- | --- | --- | --- |
| Good-view JEPA | **0.184** | **0.507** | 109M, text-only training |
| Next-token prediction, matched encoder | 0.111 | — | 109M, same sample count |
| Bad-view JEPA, matched encoder | 0.088 | — | 109M, same sample count |
| Qwen2.5-72B | 0.154 | 0.418 | 72B, about 660 times 109M |
| Llama-3-70B | 0.151 | 0.380 | 70B |
| CLIP ViT-B/32 text encoder | 0.124 | 0.339 | Joint training on 400M pairs |

The popular headline “109 million beats 72 billion” refers precisely to good-view JEPA’s mNN of 0.184 versus 0.154, and CKA of 0.507 versus 0.418. The lead persists with CLIP, MAE, I-JEPA, and other vision models as references. A fourth seed with doubled SIGReg weight scored only 0.121; the four-seed average is 0.168, still above all language models in the comparison. This does not imply superior overall capability.

> **Keep both qualifications in mind:** The win concerns cross-modal representation alignment, not general language understanding, reasoning, or coding. Large models’ advantages on those tasks are not challenged. Also, training data and modalities differ: these are benchmark comparisons cited by the paper, not a strictly controlled head-to-head experiment.

### 4.4 Forty-two times the sample efficiency: saving the cost of building relationships

Sample efficiency is an even clearer indication of the method’s value and a central result in the abstract. On the same web image–text corpus, the two objectives reach nearly identical WIT-1024 mNN:

- Good-view JEPA reaches 0.109 after 21.6 million samples.
- Next-token prediction needs 900 million samples to reach 0.111, or 42 times as many.

Two accounting conventions matter. **Sample count** gives 42×, the source of “1/42 as many training samples.” **Text tokens actually read** give 14× in Figure 1, because each good-view sample reads several captions. Both figures come from the paper, and should be cited with their denominators. Section 3.8 gives the intuition: good views begin with a scene-organized graph; bad views require huge amounts of data to link overlapping corruptions into that graph. The latter use volume to compensate for missing structure.

### 4.5 An alignment scaling law: predicting training curves in advance

The paper fits an empirical equation linking alignment to two variables, its Equation 7:

$$
R@1 = a + d\log M + b\log\left(1 + q\alpha M^{\beta}N^{\gamma}/c\right).
$$

Here q is the good-view fraction, M the number of training samples seen, N the number of unique images, and the remaining quantities are fitted parameters. Its structure is a bad-view floor $a+d\log M$ plus a good-view increment. Fitting 45 grid points with at most 80 million samples gives RMSE 0.007. Before training, the fit predicts 85 unseen configurations, with M from 3 million to 133 million; prediction RMSE is 0.0093, comparable to the 0.0096 variation from rerunning configurations with different seeds. Three practical findings follow:

- **Samples are a sublinear substitute.** On equal-alignment contours, $q \propto M^{-0.30}$. Compensating for bad views by adding data rapidly increases the cost.
- **Unique images have a weak effect.** Their exponent is only $\gamma=0.19$. Reusing multiple captions of the same image is more beneficial than adding new images: organization matters more than absolute volume. Without good views, increasing coverage from 410,000 to 50.9 million images leaves WIT scores around 0.054–0.057; with good views they rise from 0.090 to 0.115.
- **The law has a failure boundary.** At 320 million samples—four times the fitting range and 31 passes over each image—it overpredicts good-view benefits: observed R@1 is 0.418, predicted 0.455. The equation lacks a repeated-data term, so more data cannot improve alignment indefinitely.

### 4.6 Other findings worth examining

- **The text encoder itself improves.** In a text-only task retrieving other captions of the same image, Table 5 uses 5,000 test captions. Good-view JEPA achieves R@1 0.606, bad-view JEPA 0.381, and next-token prediction 0.331. Good views also beat TF-IDF at 0.442. The alignment gain does not come at the expense of single-modality ability; bad views fail to learn beyond lexical overlap in this comparison.
- **Good views on the vision side raise the ceiling.** On MSR-VTT, good views on both sides yield mNN 0.067 versus 0.039 for bad views on both. DINOv2 itself uses crop positives, or bad views, and aligns better with a crop-based image JEPA at 0.144 than a frame-based good-view JEPA at 0.132. This supports Theorem 2’s prediction that alignment follows positive-pair consistency.
- **Alignment concentrates in leading spectral directions.** After optimal rotation, image–text correlation is about 0.70 on the first text principal direction and about 0.1 by direction 60. At initialization, correlations are near zero throughout. This agrees with protection by spectral gaps.
- **Next-token prediction overfits short captions.** Validation loss bottoms out at epoch 29, at 3.04, then rises to 4.49 by epoch 189. Even the best checkpoint reaches only 0.146 R@1 against DINOv2, far below good-view JEPA’s 0.246. Longer training does not close the gap.
- **Engineering pitfalls are real.** Default SIGReg weight can cause sudden collapse during long training—the appendix reports entire embedding batches falling to zero. Gradient clipping and weight tuning are needed for stability; theory and engineering remain separated by practical difficulties.

---

## 5. What Can Engineers Do with This Theory?

The paper goes beyond theory and benchmarks to two applications based on alignment requiring only a rotation.

### 5.1 A small model as an image captioner: no paired image–text network training

The first application uses transfer through rotational alignment. A good-view text JEPA—mainly a 33M BERT-S, with a 109M BERT-B in the large-scale experiments—is aligned with frozen DINOv2. A rotation matrix Q is fitted on validation data. At inference, DINOv2 encodes an arbitrary image; multiplying by Q puts its vector in text-space coordinates. A caption decoder trained only on text then turns it into a sentence.

The image encoder stays frozen throughout. No network is trained directly on image–text pairs; the rotation matrix alone is fitted on 30,000 Flickr pairs. Flickr test CIDEr, measuring agreement with human captions and reported on a 0–1 scale, reaches 0.396—nine times a random-rotation baseline. Transferring the same rotation to COCO gives CIDEr 0.668, suggesting cross-dataset geometry rather than Flickr-specific patterns. With only 30 paired examples to fit the rotation, performance matches nearest-neighbor retrieval using 1,014 pairs. The matrix also transfers from photos to MSR-VTT video clips to generate captions. Comparable CLIP-based zero-shot methods rely on jointly training encoders with 400 million image–text pairs; here the encoders do not train on paired image–text data.

### 5.2 Alignment with no pairs: recovering a rotation from geometry alone

The second application further removes the need for paired data. Proposition 2 shows that means and covariances alone cannot uniquely identify a rotation. In a finite world, however, if the spaces share geometric structure, matching point-cloud clusters and refining with **optimal transport**—a method minimizing the overall cost of matching two point sets—can recover an orthogonal map without image–text pairs.

The paper follows Schnaus and colleagues’ 2026 method and protocol. Split COCO’s training set into disjoint halves, using images from one and text from the other, with no sample correspondence. Recover a rotation from these unpaired pools, then evaluate on more than 40,000 validation pairs. The 109M good-view JEPA achieves zero-shot classification accuracy of 86.0% on CIFAR-10, 67.2% on CIFAR-100, and 64.4% on ImageNet-100. All exceed the method’s original best results across 21 vision–language model combinations and five settings. Under matched reproduction conditions, Qwen3-8B—roughly 70 times larger—trails by 5.5 and 16.8 percentage points on CIFAR-100 and ImageNet-100. The next-token model trained on the same data fails outright in half of the experiments, scoring only 25.5% on CIFAR-10, supporting the claim that unpaired alignment cannot repair bad-view geometry.

The connection to the theorem is direct. Good views give independently trained encoders shared “world geometry,” so shape alone can recover the rotation. If modality-specific nuisances fill the spaces, clusters do not correspond, and stronger unpaired algorithms cannot fix that. In many domains, paired data are scarce but single-modality data are abundant. This route makes “train independently, stitch later without pairs” possible.

---

## 6. Limits and Debates: What Has Not Been Proven

Understanding what a paper does not establish is as important as remembering its conclusions. Some limits below are acknowledged by the JEPA paper; others are premises shared by both papers.

### 6.1 Four idealized assumptions

The theorem is conditional. Its assumptions can only be approximated in reality.

| Assumption | Real-world gap | Consequence |
| --- | --- | --- |
| Injective rendering | Text cannot specify a complete image. It is inherently lossy; distinct scenes can yield identical sentences. | Kernel mismatch is unavoidable, so Theorem 2’s error bound remains nonzero. |
| Finite world | Real-world states are effectively unlimited, and SIGReg’s standard Gaussian target cannot be satisfied exactly. | Full-distribution constraints are approximate; the paper relies on first- and second-order moments for anti-collapse guarantees. |
| Population optimality | Gradient descent only guarantees local convergence; batch size, learning rate, and collapse risks affect training. | Practical alignment is weaker than the theoretical optimum. |
| Spectral gap | Real-data eigenvalues may form a near-continuous spectrum without clear separation. | Optima may differ by more than rotation, weakening the theorem’s premises. |

### 6.2 Scope and methodological limits

- **Only the identity predictor is covered.** The theory directly compares two embeddings. It explicitly does not cover I-JEPA with learnable predictors or action-conditioned robotic world models.
- **Good views require data structure.** Multiple independent observations of one scene are needed. Flickr captions, video frames, and multiple web captions supply them, but pure text lacks natural scene boundaries. Recap captions are grouped by image metadata, a construction relying on image–text pairing. How to construct an equivalent in pure text remains open.
- **The next-token claim is a prediction, not a theorem.** As in Section 3.9, nuisance-related dimension waste is tested through matched BERT experiments with three objectives. It cannot be directly extrapolated to every large language model.
- **Metrics favor geometric similarity.** mNN and CKA measure spatial relationships, not reasoning, planning, or commonsense ability. Better-aligned models are not necessarily “smarter,” and the paper does not equate the two.
- **Scale comparisons are not controlled experiments.** The 109M and 72B models differ in data, modalities, and objectives. Scores come from public benchmarks, not one controlled training study. They signal good views’ potential rather than settle the comparison.
- **Counterexamples remain.** Narrow-task shortcuts and domains such as proteins are not addressed by the new paper. If convergence arises from human data and architecture biases, “humanlike convergence” may explain it better than a uniquely platonic reality.

### 6.3 The relationship to scaling laws: a complement, not a refutation

Popular headlines say the work “takes on Scaling Law,” but the paper is more restrained. **Scaling laws** describe predictable power-law improvements with parameters, data, and compute: what happens when we invest more resources. This paper identifies another lever—positive-pair selection—that improves alignment more efficiently than simply scaling resources. Both can coexist. Section 4.5’s alignment scaling law is itself a scaling law, with view quality q included. More accurately, the paper provides an orthogonal improvement dimension alongside “make it bigger,” rather than denying scale’s value.

---

## 7. Reviewing the Argument

Here is the logical chain across both papers.

1. In 2024, an MIT team observed converging representations across architectures and modalities, named the Platonic Representation Hypothesis, and provided empirical evidence and idealized derivations, but no theorem.
2. In 2026, Balestriero and LeCun placed JEPA in a unified framework and proved that, given injective rendering, shared positive pairs, population optimality, and a spectral gap, optimal representations independently learned by any number of modalities differ only by rotation. The hypothesis becomes a conditional theorem.
3. Positive-pair selection is the central lever. Two observations of one scene—good views—retain state information shared across observations. Two corruptions of one observation—bad views—can spend dimensions on non-alignable viewpoint and wording nuisances.
4. Next-token prediction is shown to have the structure of bad-view JEPA, offering an explanation for why language models rely largely on scale for partial alignment with vision.
5. Experiments from 145,000 Flickr captions to 940 million web image–text samples support the ordering good views > bad views > next-token prediction, with a 42× sample-efficiency advantage and an alignment scaling law that predicts unseen runs.
6. Applications use a single rotation to stitch independent encoders into a captioner and recover alignment from geometry without paired image–text data. Idealized assumptions, good-view data requirements, and metric limitations make this a theory with a specific domain, not an answer to general intelligence.

For engineers, perhaps the most transferable lesson is this: when two systems need to align their “understanding,” first check whether their positive pairs connect the same underlying facts. How data are paired often sets the ceiling before model size does.

---

## 8. Terminology Reference

Terms are grouped into foundations, training mechanisms, measurement and mathematics, and paper-specific concepts.

### 8.1 Foundations

| Term | Notation / alternative | One-sentence explanation |
| --- | --- | --- |
| Representation / embedding | Features | A vector a model computes for an input, such as 384 floating-point values: its internal digital fingerprint. |
| Encoder | Encoder network | The network mapping raw inputs to embedding vectors. |
| Modality | Data modality | A data channel such as images, text, audio, or video. |
| Latent space | Embedding space | The high-dimensional space of embeddings, where distances express semantic similarity. |
| Token | Word or subword unit | The smallest text unit after segmentation that the model processes. |
| Rotation | Orthogonal map | A transformation preserving distances; “only a rotation apart” means identical map shapes with different orientations. |
| Rendering function | g | The process turning world states into observations: a camera produces pixels, language produces text. |

### 8.2 Training mechanisms

| Term | Abbreviation / alternative | One-sentence explanation |
| --- | --- | --- |
| Self-supervised learning | SSL | Pretraining using signals constructed from the data itself without manual labels. |
| Positive pair | Positive views | Two inputs training declares should be close, specifying what counts as the same thing. |
| Representation collapse | Collapse | Failure in which every input maps to one vector and representations lose information. |
| Anti-collapse term | Regularizer | A constraint spreading embeddings out and making dimensions carry different information. |
| Whitening | Whitening transform | Transformation to zero mean, unit variance, and uncorrelated dimensions, like reshaping a point cloud into a sphere. |
| JEPA | Joint-Embedding Predictive Architecture | LeCun’s architecture predicting in representation space rather than raw input space. |
| LeJEPA / SIGReg | LeJEPA / SIGReg | A theoretically grounded JEPA variant whose SIGReg term pushes embeddings toward a standard Gaussian. |
| Next-token prediction | Autoregressive language modeling | Predicting the next token from its prefix, the mainstream LLM objective. |
| Masked language modeling | BERT-style MLM | Hiding tokens and reconstructing the original sentence, a typical bad-view approach. |

### 8.3 Measurement and mathematics

| Term | Abbreviation / notation | One-sentence explanation |
| --- | --- | --- |
| Kernel | Similarity table | A table defined by vector inner products recording similarity between every pair of points. |
| Mutual k-nearest neighbors | mNN | The overlap of k-neighbor sets in two models, between zero and one; the papers use k=10. |
| Centered Kernel Alignment | CKA | Normalized correlation of centered similarity tables, stricter than mNN, between zero and one. |
| Recall at 1 | R@1 | Fraction of retrieval queries with the correct result first; chance with 1,000 candidates is 0.1%. |
| Pointwise Mutual Information | PMI | Logarithmic excess co-occurrence over independence; platonic representation inner products are proportional to it. |
| Mutual information | MI | Expected PMI, measuring how much knowing A reduces uncertainty about B and constraining cross-modal alignment. |
| Spectral embedding / eigenvalue | Eigenvector decomposition | Leading directions of the positive-pair graph; whitened JEPA’s optimum is such an embedding. |
| Spectral gap | Eigenvalue separation | The gap between eigenvalues k and k+1; larger gaps make the optimal subspace more stable and noise-resistant. |

### 8.4 Concepts specific to the papers

| Term | Abbreviation / notation | One-sentence explanation |
| --- | --- | --- |
| Platonic Representation Hypothesis | PRH | Models in different modalities converge with scale toward shared statistical structure of reality. |
| Good views / bad views | View construction | Two observations of one scene versus two corruptions of one observation; the former retain state, the latter can retain nuisances. |
| Nuisance | Modality-specific variation | Details such as wording, viewpoint, and lighting, independent of state and not alignable across modalities. |
| Scene-explained fraction | $\rho(f)$ | The fraction of embedding variance explained by world state; higher values mean fewer dimensions wasted on nuisances. |
| Model stitching | Stitching | Joining portions of two models to test representation compatibility. |
| Selective pressure | Convergence mechanism | The 2024 paper’s drivers of convergence: task generality, model capacity, and simplicity bias. |
| Scaling law | Resource–performance relationship | Predictable power-law changes with parameters, data, and compute; the new paper adds view quality as an orthogonal variable. |

---

## References

The two central papers:

- [Proving and Improving the Platonic Representation Hypothesis with JEPAs (arXiv:2610.39302, 2026)](https://arxiv.org/abs/2610.39302v1)
- [The Platonic Representation Hypothesis (arXiv:2405.07987, ICML 2024)](https://arxiv.org/abs/2405.07987)

Two Chinese-language commentaries:

- [QbitAI: LeCun’s major result takes on Scaling Law—109M parameters beat 72B](https://mp.weixin.qq.com/s/N55NY4_HRCM_JswSHV9y3w)
- [Spatiotemporal Prediction Frontiers: Why LeCun’s new 109M JEPA is closer to visual representations than a 72B language model](https://mp.weixin.qq.com/s/0RYIdw_-kVPL70IBiQc7jw)

The 2024 hypothesis paper’s project page and open-source code: [phillipi.github.io/prh](https://phillipi.github.io/prh), [github.com/minyoungg/platonic-rep](https://github.com/minyoungg/platonic-rep).
