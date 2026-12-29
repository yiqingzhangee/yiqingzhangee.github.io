---
title: "Promptable Segmentation: From a Click to Pixel Masks and Object Memory"
description: "Explain ambiguous segmentation targets, SAM's prompt decoder and data engine, and SAM 2's object memory, then design an evaluation that includes occlusion, corrections, and boundary quality."
date: 2026-12-29T01:44:00Z
lang: en
translationKey: promptable-segmentation-masks-and-object-memory
tags: [Image segmentation, SAM, Video segmentation, Object memory, Model evaluation]
---

Click a cup in a photograph. Should the selection include its handle, the water inside, or its shadow? In a video, the system must also recognize the same cup after a hand hides it. The required output is an actionable set of pixels, rather than a description or a bounding rectangle.

This article explains how promptable segmentation defines a target, represents ambiguity, and maintains object state. Its foundations are SAM by Kirillov and colleagues [1], SAM 2 by Ravi and colleagues [2], and the official SAM implementation [3]. The workbench, interaction sequence, and numerical calculations below are constructed teaching examples, not reproduced experiments or measurements.

## 1. The problem: boxes, labels, and masks answer different questions

A detection box identifies an approximate location. A class label identifies an object category. A segmentation mask identifies the pixels that belong to the target. Even a tight rectangle contains background and cannot directly provide a precise cutout. An accurate cup outline cannot establish whether the cup is damaged. These outputs can support one another, but they perform different jobs.

Semantic segmentation assigns categories to pixels; instance segmentation also separates objects within a category. Promptable segmentation instead conditions its output on points, boxes, or an existing mask supplied by a user or another system. It need not begin with an exhaustive category vocabulary, making it useful for annotation tools, interactive editing, and region selection before measurement.

The prompt defines the intended target. A click on a handle could reasonably refer to the handle, the entire cup, or a larger grouping. SAM [1] treats this ambiguity as part of the task: an ambiguous prompt should yield at least one valid mask. Before evaluating a system, we must define validity. Otherwise, the model and annotator can choose different reasonable targets and still appear to disagree.

An application therefore needs an explicit annotation rule. “The visible cup for a cutout” differs from “the complete cup body for estimating capacity.” Transparent areas, holes, and hidden parts require decisions before inference. A quality score cannot resolve these conventions. Here, segmentation means the visible object; completing an occluded outline is a separate capability.

## 2. The mechanism: separate image encoding from prompt decoding

SAM [1] combines an image encoder, prompt encoder, and lightweight mask decoder. The image encoder produces spatial features. Points and boxes contribute position and prompt-type information, while an existing mask supplies a dense condition. The decoder exchanges information between image and prompt representations and produces masks with predicted quality scores.

A compact interface is:

$$
F=E(I),\qquad (M_1,\ldots,M_K,q_1,\ldots,q_K)=D(F,P).
$$

$I$ is the image, $F$ its cached features, $P$ the prompt set, $M_k$ candidate masks, and $q_k$ predicted quality. This equation describes responsibilities, rather than claiming that the decoder is a single linear layer. Multiple rounds on an unchanged image can reuse $F$.

Let image encoding cost $C_E$, prompt decoding cost $C_D$, and the number of interaction rounds be $n$. A simplified cached computation costs $C_E+nC_D$, compared with $n(C_E+C_D)$ for repeated full computation. The saving is $(n-1)C_E$. Uploading, rendering, memory access, and queueing are excluded, so this calculation cannot predict perceived latency by itself.

Caching has correctness conditions. Rotating, cropping, or replacing an image invalidates its previous features. Display coordinates must follow the same geometry as model inputs. Preserve original dimensions and both transformations, map clicks into model coordinates, and map masks back to the original image. A coordinate mismatch can look exactly like an ineffective prompt.

For example, a landscape image may be resized and padded into a square input. Mapping clicks by width alone omits the vertical padding offset: a displayed click on the cup can reach the model as a point on the table. Test coordinate round trips using known corners and the center before judging network behavior. This diagnosis requires neither retraining nor an assumption that the prompt encoder is broken.

## 3. Ambiguity: several candidates need not mean several objects

SAM uses multiple masks to represent alternative interpretations of one prompt [1]. These candidates may describe a part, an entire object, or a larger region. Counting all of them as separate detections duplicates objects. Automatically selecting the highest score can discard the granularity the user intended.

A positive point requests inclusion, while a negative point requests exclusion. Neither specifies a complete contour. A positive point on the cup and a negative point on the table do not guarantee a correct handle hole. Corrections should target actual errors rather than repeatedly clicking a region already selected correctly. Prompt protocols affect difficulty and must remain fixed in comparisons.

The standard region metric is:

$$
\operatorname{IoU}(M,G)=\frac{|M\cap G|}{|M\cup G|}.
$$

In a teaching calculation, an intersection of 80 pixels and union of 100 pixels gives an IoU of 0.8. The score does not reveal whether the missing pixels form an important thin handle or a minor surface patch. Large interiors can hide poor boundaries, so thin structures, holes, and boundary quality deserve separate checks.

Predicted IoU, measured IoU, and stability under threshold changes are distinct quantities. A stable mask can select the wrong object, and a quality prediction can be miscalibrated. A reliable interface shows alternatives and allows corrections. It should not present a high score as proof of semantic correctness or a calibrated probability of success.

## 4. The data engine changes the distribution it collects

SAM's data engine progresses through assisted manual annotation, a semi-automatic stage, and automatic mask generation [1]. People initially click and correct. Later, the model proposes easier regions and annotators add omissions. Finally, point grids generate candidates that undergo quality, stability, and duplicate filtering. This loop scales collection while making the dataset partly reflect the model's existing preferences.

Automatic masks are not an objective inventory of every object. A point grid more readily samples large regions and can miss thin or inconspicuous structures. Quality filtering favors shapes the model already handles well. Duplicate suppression may remove valid nested parts. Audits should examine omissions and granularity rather than only counting masks.

Prefilled annotations also introduce anchoring: people may accept a proposed contour instead of independently defining it. A useful audit hides predictions on a subset of images and obtains independent annotations. Compare missed objects, boundary deviations, and part-versus-whole choices, keeping the audit set outside the collection loop.

The SAM paper explores text prompts, but that does not make a standard released checkpoint a complete arbitrary-text segmentation system. The official prediction interface primarily uses points, boxes, and masks [3]. A text detector can supply boxes to SAM, but detector recall and mask quality then need separate scores. A missed upstream target never reaches the segmenter.

## 5. Video memory preserves identity and can preserve errors

Independent image segmentation cannot guarantee object identity across frames. Two similar cups may exchange positions while each receives a beautiful contour. Their identifiers can still swap. Video object segmentation therefore needs temporal state as well as accurate per-frame masks.

SAM 2 [2] uses memory attention to access previous object information during sequential processing. A memory encoder stores information from predictions and frame features, while compact object pointers help carry object information. Current-frame prompts can correct the result. The following is an explanatory state model, not the exact SAM 2 update rule:

$$
\widehat M_t=D(F_t,P_t,\mathcal B_{t-1}),\qquad
\mathcal B_t=U(\mathcal B_{t-1},F_t,\widehat M_t).
$$

$\mathcal B$ denotes bounded memory. Past appearance and position help association, but cannot prove that an object returning after occlusion is the original one. If an incorrect mask enters memory, subsequent predictions can reinforce it. Occlusion, leaving the frame, reappearance, and changing appearance require dedicated evaluation.

Correcting one frame also does not automatically repair an entire history. The interface must explain where propagation restarts, which predictions become invalid, and whether identifiers remain consistent. Offline processing can use future frames; a live system cannot. Combining both settings in one score overstates online capability.

## 6. A complete example: two similar cups on a workbench

Construct an annotation video with cup A on the left and cup B on the right. A hand temporarily hides A, the cups move close together, and A leaves the frame before returning. The task is to extract A's visible region. Liquid receives no separate identifier, and transparent boundaries follow a predefined rule. This sequence is entirely illustrative.

Start on a frame where a person can distinguish the cups. Click A's body and inspect part and whole-object candidates. Add a positive point on a missing handle or a negative point on included table pixels. Confirm initialization before propagating. This separates an initial target error from an error introduced by memory.

Place checkpoints at occlusion, close contact, and reappearance. During complete occlusion, the visible region is empty; the system should permit an invisible state rather than invent an outline. On return, check that identity reconnects correctly. When the available evidence cannot distinguish A from B, an uncertain state is preferable to an arbitrary association.

Record each correction: frame, error category, prompt type, propagation restart, and any damage to frames that were previously correct. This generic interaction log needs no real operator identity. Reuse the same prompt sequence in comparisons so that a memory strategy is not confused with a more patient annotator.

Export visible masks, identifiers, and visibility state per frame. Downstream measurements should consume confirmed masks. If masked crops are sent to a vision-language model for description, preserve access to the original context: cropping can remove relevant evidence. Correct segmentation does not establish a correct description.

## 7. Engineering choices depend on interaction and semantics

| Requirement | Useful starting point | Separate validation |
| --- | --- | --- |
| Precise selection in one image | Prompt segmentation with cached image features | Initial encoding, correction latency, thin boundaries |
| Selecting an object by text | Text localization followed by segmentation | Localization recall and mask quality |
| Maintaining identity in video | Video segmentation with memory | Reappearance, drift, correction propagation |
| Specialized medical or industrial images | Domain data and targeted adaptation | Domain annotation rules and an independent holdout |

Define the output contract before choosing a checkpoint: visible versus completed contours, empty-mask behavior, identifier lifetime, resolution, and latency budget. A larger network does not automatically fit the task better. Reflections, transparent objects, thin lines, and repeated textures need targeted evaluation beyond general rankings.

Memory accounting includes frame features, object memories, mask caches, and display buffers. Implementations share or separate object state differently. Measure the peak over a whole session, not one frame for one object. Cache eviction under concurrent correction requests can change both first-round and later-round latency distributions.

Recoverability matters too. Keyframe prompts and model versions support repropagation and review better than the final exported contour alone. Changing a model does not preserve pixel-level reproducibility. Preprocessing, deterministic settings, and prompt order belong in the experiment record.

## 8. Evaluate quality, human effort, and identity continuity

Static evaluation should report region IoU, boundary quality, target granularity, and the corrections needed to reach the required quality. A click simulator needs a fixed policy, such as selecting a point in the largest error region. Carefully chosen human prompts cannot fairly be compared with another model's single center point.

Video evaluation adds identifier switches, visibility mistakes, recovery after occlusion, and how many frames a correction changes. Temporal average quality hides short critical failures, so report reappearance episodes and the worst segments separately. Actual interaction time and click count measure human effort; neither is equivalent to model throughput.

Useful baselines include independent frame segmentation, propagation from a fixed initialization, and a memory model with the same correction budget. Separate automatic from interactive operation and online from offline processing. Removing memory or changing the initialization frame helps test whether success depends on correct history.

Failures must remain in the denominator. Empty predictions, missed objects, difficult images, and abandoned sessions belong in the evaluation. Scoring only selected high-quality candidates lets a system improve average mask quality by avoiding difficult cases and transferring effort to its users.

Split data by original image or complete video. Adjacent frames placed in training and testing leak nearly identical backgrounds and appearances across the boundary. To evaluate new objects, cameras, or scenes, create separate holdouts and report sample counts and error categories. A domain gap may reflect imaging conditions or changed annotation conventions; independent human review helps distinguish the two.

## 9. Limits and further reading

Promptable segmentation makes interactive selection reusable, but target semantics, dataset coverage, and state management remain application responsibilities. General models do not guarantee reliable transparent boundaries, specialized imaging, or every occlusion pattern. A high-quality mask does not establish correct recognition, valid measurement, or safe action.

SAM 2's memory reuses video object information; it is not general long-video narrative understanding. Tracking a cup does not explain why somebody picked it up. Keeping these tasks separate prevents tracking metrics from being used as evidence of complex reasoning and makes failures easier to locate.

Continue with [visual grounding and coordinates](/en/posts/visual-grounding-region-text-alignment-and-coordinates/) to distinguish selecting from recognizing; [long-video understanding](/en/posts/long-video-understanding-temporal-grounding-and-evaluation/) for event-level evaluation; and [image editing with source preservation](/en/posts/instruction-based-image-editing-and-source-preservation/) for checking the changes made after a mask becomes an editing condition.

## 10. Public references

1. Kirillov et al., [Segment Anything](https://arxiv.org/abs/2304.02643), 2023. Source for the task definition, architecture, ambiguity handling, and data engine.
2. Ravi et al., [SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714), 2024. Source for video prompting and object memory; its evaluations do not establish performance in untested settings.
3. Meta, [official Segment Anything repository](https://github.com/facebookresearch/segment-anything). Consult the implementation for checkpoint use and supported prediction inputs.

<style>
  .reading-sheet table { overflow-wrap: normal; }
</style>
