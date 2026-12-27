---
title: "Why Multimodal Models Mix Up \"Who Did What to Whom\": Compositionality, Binding, and Evaluation"
description: "From CLIP's global image-text embeddings to Winoground, ARO, SugarCrepe, What'sUp, MMVP, and SVO-Probes: why attribute, relation, order, and verb binding fail, with a constructed same-words/different-order case for hard negatives and evaluation."
date: 2026-12-27T07:09:00Z
lang: en
translationKey: compositional-vision-language-binding-and-evaluation
tags: [Multimodal LLMs, Compositionality, Vision-Language Binding, Contrastive Learning, Evaluation]
---

## 1. The Problem: Same Words, Wrong Image

Here are two images and two captions. Image A shows a red mug left of a blue book; image B shows a blue mug left of a red book. The captions are:

- C1: "The red mug is left of the blue book."
- C2: "The blue mug is left of the red book."

C1 and C2 use exactly the same multiset of words; only the colors swap positions. People rarely mispair them, yet a vision-language model may match C1 to both images, or decide from high-frequency words like "mug," "book," and "left" while ignoring which color belongs to which object. This is not merely poor eyesight. The model lacks a stable representation of which attribute belongs to which object, which object stands in which relation, and which event comes first.

The capability is usually called compositionality or visuo-linguistic binding. It has at least four layers: attribute binding (is red attached to the mug or the book?), relation binding (is the mug left or right of the book?), order binding ("dog chases cat" versus "cat chases dog"), and action/verb binding ("person cuts cake" versus "person eats cake"). Current models are uneven across these layers: nouns are often recognized well, while precise relations, order, and verbs degrade.

This article examines the mechanisms, public benchmarks, and evaluation of compositional failure. It differs from [What Contrastive Learning Separates](/en/posts/contrastive-learning-negatives-and-geometry/), which covers general negatives and geometry; here the focus is image-text binding. It differs from [Why Multimodal LLMs Hallucinate](/en/posts/vlm-hallucination-causes-and-mitigation/): hallucination asks about content absent from the image, while compositionality asks whether present content is bound correctly. They overlap, but the diagnostics differ.

## 2. Dual Towers and Global Pooling: Where the Bag-of-Words Bias Comes From

CLIP-style dual towers encode images and texts separately into vectors and use contrastive loss to pull matched pairs together and push mismatched pairs apart within a batch [1]. For the image-to-text direction, with batch size $B$ and temperature $\tau$, the loss is

$$
\mathcal{L}_{I\to T}
=
-\frac{1}{B}\sum_{i=1}^{B}
\log
\frac{\exp(\langle v_i,t_i\rangle/\tau)}
{\sum_{j=1}^{B}\exp(\langle v_i,t_j\rangle/\tau)},
$$

and the text-to-image direction is symmetric. The objective rewards diagonal pairs but constrains only whole caption against whole image, not word-level binding. The structure is excellent for retrieval: embeddings can be precomputed and online matching is a dot product. It also has two structural weaknesses. First, the image side usually pools patch features into one global vector, and the text side compresses a token sequence into one sentence vector; fine-grained "red—mug" correspondence must survive that compression or it is lost. Second, contrastive loss mainly constrains whether a whole caption matches a whole image, not whether each word aligns with a region. If most negatives are completely different images, the model can achieve low loss from nouns and scene priors without learning colors, relations, or order.

The ARO authors describe this as behaving like a bag of words: models excel at retrieval yet may not use compositional or order information; shortcuts surface on data with similar distractors [3]. They argue that contrastive pretraining optimizes retrieval on datasets that themselves reward bag-of-words shortcuts, so training does not force fine-grained binding. The fix is not simply more data but hard negatives close to positives in compositional structure, forcing the model to distinguish "same words, different binding."

Avoid an oversimplification: a Transformer text encoder is not mathematically invariant to word order, and an image encoder is not blind to space. The issue is that objective, data distribution, and global pooling jointly permit a shortcut whose cost on standard retrieval is low—or even negative. Compositional benchmarks exist to make that shortcut costly.

## 3. Four Kinds of Binding: Attributes, Relations, Order, and Actions

Attribute binding tests whether an object's property attaches to the right object. "The red mug is left of the blue book" versus "the blue mug is left of the red book" uses the same words but different color-object correspondences. The model must bind red to mug and blue to book, not treat both colors as global sentence labels.

Relation binding tests spatial or semantic relations between objects. What'sUp constructs photo sets that vary only spatial relations: the same dog can be under the table or on top of it, with object identity fixed. Evaluating 18 vision-language models, the authors find poor performance; BLIP finetuned on VQAv2, near human parity on VQAv2, scores 56% on their benchmarks versus 99% for humans [5]. Knowing "dog" and "table" is not the same as knowing which side of the table the dog occupies.

Order binding tests event or word order. ARO's COCO-Order and Flickr30k-Order subsets test order sensitivity: swap two entities or actions in a caption and check whether the image-text score changes [3]. If "dog chases cat" and "cat chases dog" receive nearly identical scores, order is not encoded.

Action/verb binding tests who does what to whom. SVO-Probes collects image-sentence pairs covering 421 verbs and finds that image-language models fail more on verb understanding than on other parts of speech [7]. The failure is hidden in retrieval: the image contains person, cake, table, and the sentence contains cut, cake, person—all nouns are right, the verb may be wrong. If negatives only swap nouns, the model never learns verbs.

## 4. The Benchmark Map: What Six Probes Measure

Compositionality has a set of complementary probes. The table groups them by construction, target, and limitation:

| Benchmark | Construction | What it measures | Reading the result |
| --- | --- | --- | --- |
| Winoground [2] | Two images and two captions with identical word sets in different order, curated by experts | Image-text compositional matching | Small and hard; report group, image, and text scores, not one aggregate |
| ARO [3] | Visual Genome attribution/relation plus COCO/Flickr30k order; >50,000 test cases | Attribute binding, relational understanding, order sensitivity | Derived from existing annotations with noise; diagnostic, not a single leaderboard |
| SugarCrepe [4] | LLM-generated fluent, sensible hard negatives with adversarial refinement | Distinguishing correct captions from minimal-edit distractors | Fixes biases in older benchmarks; low scores do not mean useless models, but old gains were overestimated |
| What'sUp [5] | Three corpora varying only spatial relations | Above/below, left/right | Focused on spatial prepositions; does not cover every relation |
| MMVP [6] | "CLIP-blind pairs" from disagreements between CLIP and vision-only SSL | Nine basic visual patterns | Targets systematic vision-encoder blind spots, not general language reasoning |
| SVO-Probes [7] | Image-sentence pairs for 421 verbs with distractors | Verb/action understanding | Uneven verb categories; generative models need an adapted matching or QA protocol |

The common lesson: no single score represents compositionality. Winoground's group score is strict—all four pairings across two images and two captions must be correct; the image score asks "given text, pick the image," and the text score asks "given image, pick the text." A model can be strong at image retrieval, weak at text retrieval, and near zero on group score. SugarCrepe adds another warning: distractors in older benchmarks can carry statistical biases, letting blind models outperform strong vision-language models; every new benchmark should report blind and text-only baselines.

## 5. Why Old Benchmarks Can Be Hacked by Blind Models

SugarCrepe's authors find significant biases in several compositionality benchmarks, severe enough that blind models without image access outperform state-of-the-art vision-language models [4]. The mechanism is simple. If distractors always replace "red" with "blue," and "red mug" is more frequent than "blue mug" in training text, a text-only language model can pick the more natural caption from word frequencies. If distractors always edit a fixed slot, the model learns the template rather than image-text binding.

A usable compositional benchmark controls three things. First, word sets and frequencies: correct and distractor captions should share vocabulary, length, and syntax as much as possible, changing only binding; otherwise frequency or length leaks the answer. Second, image pairing: each image should have a contrast image differing only in one relation or attribute, preventing scene priors from selecting the image. Third, negative generation: rule templates produce unnatural sentences that models can reject as "less human"; fluent LLM-generated negatives with adversarial filtering reduce this, but still need human spot checks.

This also explains ARO's emphasis on composition-aware hard-negative mining: if negatives differ from positives by one word or relation, the model must encode binding to separate them [3]. Harder is not always better. If a negative is semantically wrong or the images cannot distinguish the pair, annotation noise becomes a new bias. Ideal negatives differ visibly in the image, minimally in language, and are unambiguous to humans.

## 6. Constructed Case: Two Images and Two Same-Words, Different-Order Captions

The following is a **fully constructed teaching case; scores illustrate evaluation mechanics and are not measurements of any model**. Image I1 shows a red mug left of a blue book; I2 shows a blue mug left of a red book. C1 is "the red mug is left of the blue book"; C2 is "the blue mug is left of the red book." The two captions share the same word multiset.

Suppose a model produces this similarity matrix (constructed values):

|  | C1 | C2 |
| --- | ---: | ---: |
| I1 | 0.31 | 0.30 |
| I2 | 0.295 | 0.29 |

Image retrieval: given C1, I1 (0.31) beats I2 (0.295), correct; given C2, I1 (0.30) beats I2 (0.29), wrong. Image score is 0.5. Text retrieval: given I1, C1 (0.31) beats C2 (0.30), correct; given I2, C1 (0.295) beats C2 (0.29), wrong. Text score is 0.5. The group score requires all four pairings correct, so it is 0.

The example shows that a model can look half-right in each retrieval direction while the group score is zero; averaging similarities or reading one direction overestimates composition. More importantly, I1's score for C2 (0.30) is only 0.01 below C1 (0.31), so the model is barely sensitive to color-object binding; small image or text changes flip the ranking.

How do we build a hard negative? For C1, the minimal edit swaps "red" and "blue," yielding C2; on the image side, swap the two mugs' colors to get I2. Positive and negative share word set, length, and syntax; only binding changes. If training only pairs I1 with a random other image, the model can separate them using "mug, book, table." Adding (I1, C2) and (I2, C1) forces it to learn color-object correspondence.

## 7. Evaluation Protocol: Group Scores, Paired Interventions, and Candidate Sets

Report four layers. First, standard matching metrics: image retrieval R@1 and text retrieval R@1. Second, group score: as in Winoground, all four pairings in a group must be correct [2]. Third, paired interventions: hold the image fixed and swap two words in the caption, then check whether the probability of the correct option drops; or hold the caption fixed and swap two image attributes, then check whether the ranking flips. Fourth, candidate-set size: two-way, four-way, and full-gallery retrieval differ in difficulty and must be stated.

Paired interventions diagnose more than a single accuracy. For one model, image, and template, construct minimal-edit pairs: swap colors, left/right, verbs, or two entities. If the model is right on the original and still gives the same answer on the swap, it relies on bag-of-words or scene priors; if the answer flips correctly, it used binding. Report original accuracy, swap-flip consistency, blind text baseline, and random baseline.

Candidate design must avoid option priors. If distractors are absurd, the model can eliminate them with common sense; if distractors change one word but the image cannot distinguish the pair, the item is invalid. A practical protocol: have humans verify that each pair is visually distinguishable, record two-way, four-way, and gallery performance, and break results down by attribute, relation, order, and verb. That reveals whether the model is weak overall or only on one binding type.

## 8. Training and Architecture: Hard Negatives, Cross-Encoders, Generative Verification

Training improvements fall into three families. First, hard-negative mining: add in-batch negatives with same words/different order, same entities/different relations, or same relation/different attributes, or use a lightweight generator for minimal-edit negatives. ARO's authors report that composition-aware hard-negative mining significantly improves order and composition tasks [3]. Second, architecture: dual towers suit retrieval but lack fine-grained interaction; cross-encoders apply joint attention over image regions and text tokens, modeling binding more directly at the cost of not precomputing all pairs. Third, generative verification: a generative VLM checks candidate captions item by item (objects, attributes, relations, order) or produces an intermediate structured representation (scene graph, object list) for matching; this is interpretable but adds generation errors and latency.

On data, separate "pretraining scale" from "binding supervision." CLIP-style pretraining on hundreds of millions of web pairs shows that scale yields strong representations [1], but scale does not automatically yield compositionality: web captions are short, word order is loose, and negatives are rare. Build compositional data deliberately: multiple minimal-difference captions per image, multiple minimal-difference images per caption, and paired attribute/relation/action annotations. SugarCrepe's lesson is that data construction itself can introduce bias: if negatives always come from a fixed template, the model learns the template, not binding [4].

Generative models pose a special problem: they can fluently paraphrase "the red mug is left of the blue book" without distinguishing I1 from I2. Evaluate them with discriminative tasks (choose a caption for two images, choose an image for two captions) or controlled QA, rather than treating language fluency as visual binding.

## 9. Engineering Choices and Failure Boundaries

Start by specifying which binding layer the product needs. If the task is "find an image with a mug," dual-tower retrieval suffices. If it is "find an image with a red mug left of a blue book," relation binding matters, and cross-encoders, scene-graph intermediates, or multi-candidate reranking may be needed. A common architecture is "dual-tower recall + cross-encoder rerank + generative verification": dual towers handle large-scale recall, a cross-model scores the top few dozen candidates, and a generative model explains and checks only high-risk cases. This balances throughput and precision.

State the failure boundaries. First, benchmark is not product: Winoground is hard, but its expert-curated distribution differs from real retrieval; gains there may not transfer. Second, annotation noise: relations, verbs, and spatial prepositions are ambiguous, and annotators disagree; report inter-annotator agreement and run sensitivity analysis on disputed items. Third, language priors: a model may answer from world knowledge rather than the image; include blind text baselines and image-swap interventions. Fourth, candidate-set bias: two-way accuracy overestimates ability; report full-gallery retrieval too. Fifth, judge bias in generative evaluation: if an LLM judges, check whether it prefers long sentences, specific word order, or style.

## 10. Conclusion: Measure Binding as Its Own Capability

Return to the opening: the two captions share every word, yet the model mispairs them. It is not failing to recognize "red" or "mug"; it lacks stable binding of attributes, relations, order, and actions to the right objects. CLIP-style global contrastive learning gives strong retrieval and zero-shot ability [1] but leaves a bag-of-words shortcut. Winoground, ARO, SugarCrepe, What'sUp, MMVP, and SVO-Probes expose that shortcut through group matching, attribute/relation/order, benchmark bias, spatial relations, visual blind spots, and verb understanding [2][3][4][5][6][7].

For engineers, compositionality is not an automatic byproduct of more data. It requires three things together: minimal-difference hard negatives in training, architectures that permit fine-grained interaction, and evaluation protocols that remove frequency, template, and candidate-set biases. Keeping those three ledgers separate is more useful than chasing one compositionality score.

Reading path: [What Contrastive Learning Separates](/en/posts/contrastive-learning-negatives-and-geometry/), [Why Multimodal LLMs Hallucinate](/en/posts/vlm-hallucination-causes-and-mitigation/), [Multimodal RAG](/en/posts/multimodal-rag-page-image-retrieval/), and [Choosing Open-Weight Embeddings](/en/posts/open-embeddings-across-five-modalities/).

## References

1. Radford et al., [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020), arXiv:2103.00020, 2021.
2. Thrush et al., [Winoground: Probing Vision and Language Models for Visio-Linguistic Compositionality](https://arxiv.org/abs/2204.03162), arXiv:2204.03162, 2022.
3. Yuksekgonul et al., [When and why vision-language models behave like bags-of-words, and what to do about it?](https://arxiv.org/abs/2210.01936), arXiv:2210.01936, 2023.
4. Hsieh et al., [SugarCrepe: Fixing Hackable Benchmarks for Vision-Language Compositionality](https://arxiv.org/abs/2306.14610), arXiv:2306.14610, 2023.
5. Kamath et al., [What's "up" with vision-language models? Investigating their struggle with spatial reasoning](https://arxiv.org/abs/2310.19785), arXiv:2310.19785, 2023.
6. Tong et al., [Eyes Wide Shut? Exploring the Visual Shortcomings of Multimodal LLMs](https://arxiv.org/abs/2401.06209), arXiv:2401.06209, 2024.
7. Hendricks and Nematzadeh, [Probing Image-Language Transformers for Verb Understanding](https://arxiv.org/abs/2106.09141), arXiv:2106.09141, 2021.
