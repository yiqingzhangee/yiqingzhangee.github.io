---
title: "Visual Grounding: From Phrases to Regions and Verifiable Coordinates"
description: "Task boundaries of phrase grounding, referring expression comprehension, and dense grounding; detector-style fusion, coordinate tokens, and region dialogue across GLIP, Grounding DINO, Kosmos-2, Shikra, and Qwen-VL; with a constructed 1920×1080 shelf case for binning, IoU, and failure boundaries."
date: 2026-12-28T07:09:00Z
lang: en
translationKey: visual-grounding-region-text-alignment-and-coordinates
tags: [Multimodal LLMs, Visual Grounding, Referring Expression Comprehension, Region Alignment, Evaluation]
---

## 1. The Problem: Naming the Red Mug Is Not Boxing It

Show a 1920×1080 shelf photo and ask, "Where is the red mug on the second shelf from the left?" A model that answers "slightly left of center" sounds right, but boxing the mug for a robot grasp or a UI highlight requires pixel-level coordinates. Recognizing an object is not binding a phrase to the correct region; outputting a box is not grounding the correct instance.

Visual grounding studies how language points to image regions. It includes phrase grounding (mapping phrases in a sentence to regions), referring expression comprehension (REC: output a box for "the red mug on the second shelf"), dense grounding (boxes for multiple objects/phrases), and region captioning (describing a given region). The common requirement is a verifiable correspondence between language and image region.

This article covers task boundaries, three architecture routes, data and evaluation, and coordinate/binning engineering. It differs from [GUI Agents](/en/posts/gui-agents-visual-grounding-and-computer-use/), where grounding serves clicking; here grounding is general region reference. It differs from [Compositionality and Binding](/en/posts/compositional-vision-language-binding-and-evaluation/), which asks whether attributes and relations bind correctly; here the question is whether binding lands on coordinates. It differs from [Spatial Intelligence](/en/posts/spatial-reasoning-and-3d-grounding-in-vision-language-models/): grounding outputs 2D boxes or points, while spatial reasoning adds depth, metrics, and viewpoint consistency.

## 2. Task Boundaries: Phrase Grounding, REC, Dense Grounding, and Region Captioning

Phrase grounding takes an image and a sentence and outputs regions for noun phrases. In "a person in red puts a blue box on a table," the model must locate the person in red, the blue box, and the table. It supports evidence localization in VQA, region selection in image editing, and interpretability in multimodal retrieval.

Referring expression comprehension (REC) takes an image and one referring expression and outputs a box or point, e.g., "the innermost red mug on the second shelf from the left." REC usually has one target, but the expression can be complex: attributes (red), spatial relations (second shelf, left), comparison (innermost), and category (mug). The model must parse constraints and select the right instance among similar objects.

Dense grounding outputs boxes for multiple objects/phrases simultaneously, common in open-vocabulary detection and scene graph generation. Region captioning reverses the direction: given a box, generate a description. All three unify as region-language alignment: given a region and text, decide match; given text, retrieve/generate regions; given a region, generate text. The unified view helps design objectives and evaluation, but engineering still distinguishes tasks: REC emphasizes single-target precision, dense grounding emphasizes recall and multi-instance separation.

A common misconception equates detection with grounding. Closed-set detection outputs boxes for predefined classes such as "mug"; open-vocabulary grounding must understand compositional references like "the red mug on the second shelf" and separate instances of the same class. GLIP unifies object detection and phrase grounding in pretraining so the model learns both category and phrase-region correspondence from detection and multimodal data [1].

## 3. Three Architecture Routes: Detector-Style Fusion, Coordinate Tokens, and Region Dialogue

The first route is detector-style fusion. GLIP unifies detection and phrase grounding: image regions match text phrases, and the model outputs boxes and phrase correspondences. Pretrained on 27M grounding data (3M human-annotated and 24M web-crawled pairs), it reaches 49.8 AP zero-shot on COCO and 26.9 AP on LVIS, and 60.8 AP val / 61.5 AP test-dev after COCO fine-tuning [1]. Grounding DINO marries DINO with grounded pretraining, using a feature enhancer, language-guided query selection, and a cross-modality decoder for open-set detection; it reaches 52.5 AP zero-shot on COCO and 26.1 AP on ODinW, and evaluates referring comprehension on RefCOCO/+/g [2].

The second route is coordinate tokens. Kosmos-2 writes referring expressions as Markdown links `[text span](bounding boxes)`, where boxes become sequences of location tokens; trained on large grounded image-text data (GrIT), it handles phrase grounding, referring comprehension, and region captioning [3]. Qwen-VL aligns image-caption-box tuples in a three-stage training pipeline, supporting grounding and text reading [5]. Coordinates become tokens the language model can generate; the approach is end-to-end and dialogue-friendly, but discretization introduces quantization error and box precision depends on the number of bins.

The third route is region dialogue with natural-language coordinates. Shikra introduces no extra vocabulary, position encoder, or external detector; it takes coordinates as natural-language inputs and outputs, supporting referential dialogue, REC, and PointQA, and can discuss regions or compare their similarity in chains of thought [4]. This is closer to "talking about regions," suitable for interaction; however, coordinate format, precision, and parsing rules must be strict, or the model may output well-formed but numerically wrong coordinates.

The routes combine: detector-style models provide candidate boxes and open-vocabulary recall; coordinate-token models generate referring correspondences; region-dialogue models clarify multi-turn references. Choose by task: high-recall multi-instance detection favors detector-style fusion; single-target referring and dialogue favor coordinate tokens/region dialogue; interpretable evidence chains require regions and match scores from all three.

## 4. Data and Open Vocabulary: Detection, Grounding, Web Pairs, and Synthetic Data

Grounding data has three families. First, human-annotated detection/referring data such as COCO, Visual Genome, RefCOCO/+/g, and Flickr30k Entities: high quality, limited categories and referring distributions. Second, web image-text pairs: broad coverage, noisy; GLIP generates grounding boxes from 24M web pairs in a self-training fashion to turn web data into grounding supervision [1]. Third, synthetic/automatic data from scene graphs, detectors, or large models: scalable, but inherits teacher bias.

Open vocabulary is the core challenge. Closed-set detection outputs trained classes; open vocabulary requires understanding unseen category names, attribute combinations, and referring expressions. Grounding DINO uses language-guided query selection to map text concepts to candidate boxes, supporting arbitrary category names and referring expressions [2]. Qwen-VL aligns image-caption-box tuples and combines grounding with text reading [5]. Open vocabulary is not open relations: a model may know "red mug" but fail on "the red mug left of the blue box and partially occluded"; the latter needs composition, spatial relations, and occlusion reasoning.

Data balance matters. If "mug" always appears on "table," the model may ground from scene priors instead of reading the reference; if "left" samples outnumber "right," the model may bias left. Balance categories, attributes, relations, positions, and occlusion, and include negatives (nonexistent references, wrong boxes) so the model learns to abstain. Report open-vocabulary vs closed-set, single-target vs multi-target, and simple vs complex references separately.

## 5. Evaluation: IoU, P@0.5, Accuracy, and Ambiguity

The core metric is overlap between predicted and ground-truth boxes. Given prediction $\hat B$ and truth $B$,

$$
\mathrm{IoU}=\frac{|\hat B\cap B|}{|\hat B\cup B|}.
$$

REC uses accuracy: a prediction is correct when IoU ≥ 0.5; report P@0.5, P@0.75, and mean IoU. Phrase grounding uses P@0.5 (fraction of phrases whose predicted box has IoU ≥ 0.5 with a ground-truth box); multi-instance settings also need recall. Dense grounding reports precision, recall, and F1 so a model cannot score by outputting one confident box.

Evaluation must handle ambiguity. First, a reference may match multiple instances: three red mugs on the shelf; is any match acceptable, or a specific one? State "any match" vs "specified instance." Second, boundaries are ambiguous under occlusion, transparency, and reflection; report annotator agreement. Third, coordinate format—pixel, normalized, center+size, xyxy—must match; comparing different formats creates false errors. Fourth, resolution: small objects cannot be grounded at low input resolution; report input resolution and bin count.

A common trap is reporting only single-target accuracy. A model may excel at single-target REC yet miss objects in dense grounding; or output a large box covering the target with IoU 0.4, which "looks about right" but fails. Evaluate IoU distribution, boundary error, and small-object subsets, not just one score.

## 6. Constructed Case: A Small Object on a 1920×1080 Shelf and Coordinate Binning

The following is a **fully constructed teaching case; every number illustrates mechanisms and is not measured on any model or system**. Suppose a 1920×1080 shelf image has a 12×12-pixel target with ground-truth box $[1000,500,1012,512]$. The model normalizes coordinates into 0–1000 or 0–100 bins and emits tokens; compare quantization error.

First compute pixel steps:

| Bins | x step (1920/bins) | y step (1080/bins) | Bins spanned by a 12-pixel target |
| --- | ---: | ---: | --- |
| 0–1000 | 1.92 px | 1.08 px | about 6 in x, 11 in y |
| 0–100 | 19.2 px | 10.8 px | about 0.6 in x, 1.1 in y |

With 0–1000 bins, the box quantizes to $[521,463,527,474]$; mapping back gives about $[1000.3,500.0,1011.8,511.9]$, nearly identical, IoU about 0.95. With 0–100 bins, it quantizes to $[52,46,53,47]$; mapping back gives $[998.4,496.8,1017.6,507.6]$, a predicted box 19.2 px wide and 10.8 px tall. Intersection is about $12\times7.6=91.2$ square pixels; predicted area is $19.2\times10.8\approx207.4$, truth area 144, so IoU is $91.2/(207.4+144-91.2)\approx0.35$, below the common 0.5 threshold.

The example shows that binning is not a format detail but a precision issue. With 100 bins, a 12-pixel object becomes a 19-pixel-wide cell and IoU falls to 0.35; with 1000 bins, error stays within about 2 pixels and IoU is near 0.95. For 1080p small objects, 1000 normalized bins is common, yet target size still matters: a 6-pixel object spans only about 3 x bins, so boundary error can remain significant.

Box format also affects parsing. If the model outputs xyxy $(x_1,y_1,x_2,y_2)$ while the system parses center-size $(c_x,c_y,w,h)$, boxes shift; if the model outputs points instead of boxes, convert per task definition. Put coordinate format, bin count, image size, and normalization into the interface contract, and validate post-processing ($0\le x_1<x_2\le W$, etc.).

## 7. Engineering: Region Proposals, Coordinate Post-Processing, and Verification

A deployable grounding system has five layers. First, candidate regions: class-agnostic proposals from detectors/segmentation, or grids/superpixels for small objects; open-vocabulary settings can use Grounding DINO-style language-guided queries [2]. Second, reference parsing: split "the red mug on the second shelf from the left" into category, attributes, relations, and position constraints; rules/parsers handle verifiable constraints, the language model resolves ambiguity. Third, matching/ranking: score text-region similarity, deduplicate with IoU/NMS, output one or more candidate boxes. Fourth, coordinate generation: choose box, point, or polygon; normalize to fixed bins or regress continuous coordinates; keep mapping to original resolution. Fifth, verification: check boxes fall in plausible regions, agree with attributes/relations, and decide whether to return multiple candidates or abstain.

Open vocabulary and closed-set detection can divide labor: closed-set detectors handle frequent classes and stable recall; open-vocabulary models handle long-tail classes and complex references. When fusing, avoid duplicate boxes for the same object. In dense scenes, NMS threshold, candidate count, and minimum box area affect small-object recall; evaluate small, occluded, and multi-instance subsets separately.

Coordinate post-processing does three things: denormalize to original coordinates and check bounds; filter tiny/huge/extreme-aspect boxes; rank multiple candidates by score and return multiple boxes or "uncertain" when needed. High-stakes uses—robot grasping, medical image annotation—should require human confirmation or treat grounding as a candidate, not a final decision.

## 8. Failure Boundaries: Small Objects, Occlusion, Attribute Binding, Relations, and Drift

Five failures recur. First, small objects: low resolution or coarse bins yield inaccurate boxes; use high-resolution crops, more bins, or proposals. Second, occlusion: partially hidden targets are boxed as visible parts or neighbors; train on occlusion and output visible and full boxes separately. Third, attribute binding errors: boxing a blue mug for "red mug" because the model ignores color; use attribute/relation hard negatives and compositional evaluation. Fourth, relation errors: boxing the right mug for "left mug" or the floor for "mug on table"; supervise spatial relations and verify coordinates. Fifth, coordinate drift: well-formed but offset coordinates, especially after long dialogue or multi-turn generation; use coordinate parsers, range checks, and visual verification.

Safety matters because grounding errors cause wrong clicks, wrong crops, wrong grasps, or wrong evidence citations. Separate localization score from task confidence; do not treat a high classification score as certainty. For multiple similar instances, return a candidate set for downstream decisions; for ungroundable references, allow abstention instead of boxing something arbitrarily. Report IoU distribution, P@0.5, P@0.75, small-object subsets, and multi-instance recall to show whether the system is actually usable.

## 9. Conclusion: Land Language References on Verifiable Regions

Return to the opening: saying "the red mug is slightly left of center" is easy; boxing the 12×12-pixel mug on a 1920×1080 shelf is hard. Visual grounding is region-language alignment: GLIP unifies detection and phrase grounding in pretraining [1], Grounding DINO uses language-guided queries for open-vocabulary detection [2], Kosmos-2 and Qwen-VL turn boxes into location tokens/triples [3][5], and Shikra uses natural-language coordinates for region dialogue [4]. They represent detector-style fusion, coordinate tokens, and region dialogue.

For engineers, grounding is not "have the model output a box"; it is a pipeline of reference parsing, candidate regions, matching/ranking, coordinate post-processing, and verification. Put coordinate format, bin count, image size, and task ambiguity into the contract; evaluate IoU distribution and small/multi-instance subsets; allow abstention and human review in high-stakes settings. Only when a language reference lands on a verifiable region is visual grounding complete.

Reading path: [Spatial Intelligence](/en/posts/spatial-reasoning-and-3d-grounding-in-vision-language-models/), [GUI Agents](/en/posts/gui-agents-visual-grounding-and-computer-use/), [Compositionality and Binding](/en/posts/compositional-vision-language-binding-and-evaluation/), and [What VLM Attention Maps Can Explain](/en/posts/vlm-attention-attribution-and-causal-interpretability/).

## References

1. Li et al., [Grounded Language-Image Pre-training](https://arxiv.org/abs/2112.03857), arXiv:2112.03857, 2022.
2. Liu et al., [Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection](https://arxiv.org/abs/2303.05499), arXiv:2303.05499, 2023.
3. Peng et al., [Kosmos-2: Grounding Multimodal Large Language Models to the World](https://arxiv.org/abs/2306.14824), arXiv:2306.14824, 2023.
4. Chen et al., [Shikra: Unleashing Multimodal LLM's Referential Dialogue Magic](https://arxiv.org/abs/2306.15195), arXiv:2306.15195, 2023.
5. Bai et al., [Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond](https://arxiv.org/abs/2308.12966), arXiv:2308.12966, 2023.
