---
title: "Spatial Intelligence: How Multimodal Models Reason About 3D Relations and Camera Viewpoints"
description: "From 2D projection, camera pose, and scale ambiguity to SpatialVLM, SpatialRGPT, VSI-Bench, 3DSRBench, OmniSpatial, and Cambrian-1: data, representations, and evaluation for 3D spatial reasoning, with a constructed 640×480 camera and two-box case."
date: 2026-12-28T07:10:00Z
lang: en
translationKey: spatial-reasoning-and-3d-grounding-in-vision-language-models
tags: [Multimodal LLMs, Spatial Intelligence, 3D Reasoning, Camera Viewpoints, Evaluation]
---

## 1. The Problem: Seeing an Object Is Not Knowing Where It Is

In a room photo, a cup sits on a table, a chair is left of the table, and a cabinet is behind the chair. People immediately judge that the cup is about two meters from the camera, the chair is left-front of the table, and the cabinet is farther than the chair. A multimodal model may recognize "cup on table" yet miss "chair left or right of table," and cannot say how far the cup is. The gap is not object recognition but 3D spatial relations: distance, size, direction, occlusion, orientation, and camera viewpoint.

Spatial intelligence asks a model to map 2D pixels back to a 3D world and stay consistent across viewpoints. It has at least four layers: metric (how large, how far), relations (left/right, front/back, above/below, adjacent/contained), viewpoint (what another camera would see), and dynamics (how relations change when objects move). VLMs are strong on nouns and attributes but often rely on language priors on spatial questions: seeing "next to the table," they guess "chair" rather than inferring from perspective, occlusion, and scale.

This article covers 3D spatial reasoning in multimodal models: why 2D features are insufficient, how data, depth, and region representations help, what public benchmarks measure, and how engineering systems encode coordinates, cameras, and uncertainty. It differs from [Vision-Language-Action Models](/en/posts/vision-language-action-models-and-closed-loop-evaluation/): VLA turns spatial understanding into control, while this article studies understanding itself. It differs from [Long-Video Understanding](/en/posts/long-video-understanding-temporal-grounding-and-evaluation/), which locates temporal evidence; here the focus is 3D structure in single or multiple views. It differs from [Visual Grounding](/en/posts/visual-grounding-region-text-alignment-and-coordinates/), which outputs 2D boxes or points, whereas spatial reasoning requires metric, depth, and viewpoint consistency.

## 2. Why 2D Features Lack 3D: Projection, Scale, and Viewpoint

A pinhole camera projects a 3D point $(X,Y,Z)$ to pixel $(u,v)$:

$$
u=f_x\frac{X}{Z}+c_x,\qquad
v=f_y\frac{Y}{Z}+c_y.
$$

Depth $Z$ sits in the denominator: double the distance and an object of the same size halves in pixels. Conversely, two objects with the same pixel size may differ in distance and physical size. A single 2D image therefore has scale ambiguity. Seeing "a 0.5-meter box 100 pixels wide" does not tell whether it is a 0.5 m box at 2 m or a 1 m box at 4 m; depth, intrinsics, known object size, or scene priors are required.

Camera pose adds a second ambiguity. A world point in camera coordinates is $X_c=RX_w+t$; rotation $R$ and translation $t$ change where and how the object appears. 3DSRBench constructs paired images from common and uncommon 6D viewpoints and finds degraded model performance on uncommon views [4]. The model may have memorized "left/right in typical views" instead of reconstructing 3D structure. People can infer table-chair relations from an overhead view; a model may fail because such views are rare in training.

The third layer is occlusion and multi-object relations. 2D boxes can overlap while objects sit front and back in 3D; an object half-hidden behind another lowers detection confidence, yet its 3D relation remains clear. Models must separate "not visible" from "not present" and "occluded" from "behind." This is why scaling 2D detection data alone does not guarantee 3D reasoning: annotations lack depth, cameras, and physical size.

## 3. Three Routes to 3D: Data, Depth and Region Plugins, Spatial Connectors

The first route adds data. SpatialVLM uses an automatic 3D spatial VQA generation framework to produce up to 2 billion question-answer examples over 10 million real images, explicitly in metric space; training improves qualitative and quantitative spatial VQA and unlocks chain-of-thought spatial reasoning and robotics applications [1]. The hypothesis: the model lacks 3D supervision, not architecture; data covering distance, size, direction, and viewpoint lets it learn spatial relations.

The second route adds representation. SpatialRGPT builds regional representation data from 3D scene graphs and adds a pluggable depth module that injects depth into an existing VLM's visual encoder; given user-specified region proposals, it predicts relative directions and distances. The authors introduce SpatialRGPT-Bench covering indoor, outdoor, and simulated environments and show the model can act as a region-aware dense reward annotator for robotics [2]. This route does not ask the model to guess depth from one image; depth or a 3D scene graph is explicit input.

The third route changes connectors and visual aggregation. Cambrian-1 compares more than 20 vision encoders, proposes a Spatial Vision Aggregator (SVA) that dynamically integrates high-resolution visual features with an LLM while reducing tokens, and introduces CV-Bench for vision-centric evaluation [6]. The focus is how visual features enter the language model: if a connector flattens spatial layout into a global vector, later text reasoning cannot recover left/right/far/near; spatially aware aggregation preserves location.

The routes combine. Train spatial QA on 3D data, supply explicit geometry through depth/region plugins, and preserve location through spatial connectors. Engineering starts by specifying available geometric cues: single RGB, multi-view images, depth, camera pose, point cloud, or 3D scene graph. Without cues, a model can only give relative relations or probabilistic guesses; with cues, geometric computation should go to verifiable modules rather than all to the language model.

## 4. Data and Benchmarks: What Five Probes Measure

The table groups spatial benchmarks by input, scale, target, and caution:

| Benchmark | Input and scale | Focus | Caution |
| --- | --- | --- | --- |
| SpatialVLM [1] | 10M real images; up to 2B automatically generated spatial QA | Qualitative/quantitative spatial VQA in metric space | Auto-generated distribution differs from real questions; inspect answer types and errors |
| SpatialRGPT-Bench [2] | Indoor, outdoor, simulated; 3D annotations | Region-level relative direction, distance, relations | Depends on region proposals and depth; results without depth are not directly comparable |
| VSI-Bench [3] | Over 5,000 video QA pairs | Remembering space, distance, direction, layout from video | Video input tests spatial memory and reasoning; linguistic CoT may not help |
| 3DSRBench [4] | 2,772 human-annotated QA, 12 question types; paired common/uncommon 6D views | Height, orientation, location, multi-object 3D reasoning, viewpoint robustness | FlipEval and paired views matter; uncommon views drop scores |
| OmniSpatial [5] | Over 8,400 QA, 4 categories, 50 subcategories | Dynamic reasoning, complex spatial logic, interaction, perspective-taking | Broad diagnosis; not one business distribution |

VSI-Bench finds multimodal models "competitive but subhuman" on visual-spatial intelligence from video, with spatial reasoning the main bottleneck; common linguistic techniques—chain-of-thought, self-consistency, tree-of-thoughts—fail to improve performance, while explicitly generating cognitive maps improves distance ability [3]. Spatial questions are not solved by writing more text; models must externalize relations as maps, coordinates, or graphs and compute over them.

3DSRBench's FlipEval checks whether answers flip with viewpoint, exposing models that answer from left/right word priors rather than geometry [4]. OmniSpatial broadens spatial reasoning to dynamic reasoning, complex logic, interaction, and perspective-taking, and explores PointGraph (explicit scene-graph cues) and SpatialCoT (novel-view chain-of-thought) [5]. Together, these benchmarks show spatial intelligence is not one score; it is a combination of data, representation, viewpoint, and reasoning method.

## 5. Evaluation: Metrics, Viewpoints, and Flip Consistency

Spatial evaluation has four layers. First, answer accuracy: relative direction (left/right, front/back), distance comparison, size comparison, containment. Second, metric error: when a numeric answer is required, report absolute or relative error, not just "correct." Third, viewpoint robustness: photograph the same scene from different camera poses; answers should change with geometry, and paired images, FlipEval, or viewpoint perturbations test whether the model relies on priors. Fourth, evidence and coordinates: does the model provide regions, depth, camera parameters, or reasoning steps that an external geometric check can verify?

Evaluation must control language priors and data leakage. If "chair left of table" is more frequent in training, a model can answer from word frequency; mirror the scene and the correct answer must flip. 3DSRBench's paired viewpoints target this [4]. Automatically generated spatial QA may carry templates or scene bias; SpatialVLM's scale demonstrates the value of data, but evaluation should still balance question types, object categories, and camera distributions [1].

For engineering systems, report input conditions: single RGB, RGB+depth, multi-view, video, whether intrinsics are given, whether region proposals are given. SpatialRGPT depends on region proposals and a depth plugin [2]; performance without those inputs cannot be compared directly with geometry-equipped systems. Putting input conditions in the evaluation table is more useful than one aggregate score.

Report a blind text baseline as well: hide the image or replace it with an unrelated scene and give only the question; if accuracy stays high, the model is answering from language priors rather than geometry. Pair each scene with a mirrored or viewpoint-shifted version and check whether answers change accordingly. Finally, separate relative relations from absolute metrics: "left of" can be judged from 2D layout, while "2.3 meters away" requires depth, scale, or known object size. Mixing them in one score hides whether a system is geometrically grounded or only linguistically plausible.

## 6. Constructed Case: Two Boxes in a 640×480 Camera

The following is a **fully constructed teaching case; every number illustrates mechanisms and is not measured on any model or system**. Suppose a 640×480 camera has focal length $f=500$ pixels and principal point $(c_x,c_y)=(320,240)$, looking forward. Two identical 0.5-meter-wide boxes sit at $Z=2$ m and $Z=4$ m, centered on the optical axis.

By projection, the near box's pixel width is

$$
w_1=\frac{f\cdot W}{Z_1}=\frac{500\times0.5}{2}=125\text{ pixels},
$$

and the far box is

$$
w_2=\frac{500\times0.5}{4}=62.5\text{ pixels}.
$$

From pixels alone, the model sees the near box as larger; it does not know whether this is "same size, closer" or "larger object, farther." If both boxes appear 100 pixels wide, the near one could be $100\times2/500=0.4$ m wide and the far one $100\times4/500=0.8$ m. Without depth or known size, scale ambiguity remains.

Now a room example: the camera is at $(0,1.5,0)$, object A at $(1,0,3)$, object B at $(2.5,0,4)$, in meters. A's distance is

$$
d_A=\sqrt{1^2+1.5^2+3^2}=\sqrt{12.25}=3.5\text{ m},
$$

and B's is

$$
d_B=\sqrt{2.5^2+1.5^2+4^2}=\sqrt{24.5}\approx4.95\text{ m}.
$$

Projection puts A near $(487,490)$ and B near $(633,428)$ (camera y down, floor below camera). The model sees B right and above A and apparently farther; "B is 1.45 m farther than A" needs depth or 3D coordinates. Rotate the camera 90° and A/B left-right in the image changes while world distance stays fixed; a model that memorized 2D left/right fails under viewpoint change.

The case shows three things: pixel size depends on both object size and depth; 2D position relations change with camera pose while 3D relations do not; metric questions need explicit geometry or depth. Engineering can treat "2D boxes + depth + intrinsics" as a minimal geometry package and "3D coordinates/scene graph" as a fuller representation.

## 7. Engineering: Coordinate Contracts, Depth Sources, and Fallbacks

A deployable spatial system has five layers. First, 2D perception: detect/segment objects, output boxes, masks, classes. Second, geometry estimation: monocular depth, stereo/multi-view depth, intrinsics/pose, plane detection; for video, track camera motion. Third, 3D representation: back-project pixels to camera coordinates, transform to world coordinates, build 3D boxes, point clouds, or scene graphs. Fourth, spatial reasoning: distance, direction, size, occlusion, containment, viewpoint transform; use geometric computation where possible and let the language model select questions and explain. Fifth, verification: project back to the image and check consistency with 2D boxes, depth range, scale, occlusion, and flip consistency.

The coordinate contract must state: camera axes (x right, y down, z forward), world origin, units (meters/centimeters), intrinsics and extrinsics, undistortion, whether depth is relative or absolute, and whether 3D boxes are center+size or corners. Without it, "two meters left" cannot be audited or connected to robotics/AR.

Depth source sets the ceiling. Monocular depth estimates relative depth with uncertain scale; stereo/multi-view triangulates but needs calibration and matching; LiDAR/ToF gives absolute depth at cost and limited field of view; 3D scene graphs/CAD give precise geometry but need scanning or manual work. Label depth source and confidence; when depth is missing, degrade to relative relations rather than invent numbers. High-stakes uses—robot navigation, AR placement, industrial measurement—need geometric verification or human confirmation.

## 8. Failure Boundaries and Safety

Five failures recur. First, scale ambiguity: one image cannot determine absolute distance; supply known size, depth, or camera parameters. Second, viewpoint overfitting: models answer typical views but fail on uncommon 6D viewpoints; evaluate with paired views and FlipEval and train with viewpoint perturbations [4]. Third, depth hallucination: monocular depth errs on reflections, transparency, and repeated textures; check depth confidence and cross-check with multi-view or sensors. Fourth, language priors: models guess "chair near table" from habit; use mirror/flip interventions and blind text baselines. Fifth, relation confusion: overlapping 2D boxes are treated as 3D contact, occlusion as absence; explicitly model occlusion and 3D boxes.

Safety matters because spatial errors have physical consequences: missed grasps, misplaced AR objects, misjudged driving distances. Output relative relations and absolute metrics separately; give error bounds and confidence for metrics; when depth/pose is unreliable, output only relative relations or request more views. For multi-object, occluded, transparent/reflective, and uncommon-view scenes, set fallbacks and human review.

## 9. Conclusion: Make Spatial Relations a Verifiable Geometric Ledger

Return to the opening: recognizing cup, chair, and cabinet is not knowing their 3D positions. Spatial intelligence is hard because projection creates scale ambiguity, camera pose changes viewpoint, occlusion changes visibility, and language priors substitute for geometry. SpatialVLM scales 3D supervision with 2 billion spatial QA examples [1]; SpatialRGPT supplies region-level geometry through 3D scene graphs and a depth plugin [2]; Cambrian-1 preserves visual structure through a spatial connector [6]; VSI-Bench, 3DSRBench, and OmniSpatial expose weaknesses in video memory, viewpoint flips, and comprehensive spatial logic [3][4][5].

The practical approach is not to hope the language model learns 3D by itself, but to split the system into "2D perception + geometry estimation + 3D representation + verifiable reasoning." Compute distance, direction, and occlusion geometrically where possible; let the language model interpret questions, choose tools, and explain; evaluate input conditions, viewpoint distribution, metric error, and flip consistency together. Progress in spatial intelligence should land on a verifiable 3D ledger, not more left/right text answers.

Reading path: [Visual Grounding](/en/posts/visual-grounding-region-text-alignment-and-coordinates/), [Vision-Language-Action Models](/en/posts/vision-language-action-models-and-closed-loop-evaluation/), [Long-Video Understanding](/en/posts/long-video-understanding-temporal-grounding-and-evaluation/), and [The Visual Token Budget](/en/posts/visual-token-budget-and-dynamic-resolution/).

## References

1. Chen et al., [SpatialVLM: Endowing Vision-Language Models with Spatial Reasoning Capabilities](https://arxiv.org/abs/2401.12168), arXiv:2401.12168, 2024.
2. Cheng et al., [SpatialRGPT: Grounded Spatial Reasoning in Vision Language Models](https://arxiv.org/abs/2406.01584), arXiv:2406.01584, 2024.
3. Yang et al., [Thinking in Space: How Multimodal Large Language Models See, Remember, and Recall Spaces](https://arxiv.org/abs/2412.14171), arXiv:2412.14171, 2025.
4. Ma et al., [3DSRBench: A Comprehensive 3D Spatial Reasoning Benchmark](https://arxiv.org/abs/2412.07825), arXiv:2412.07825, 2025.
5. Jia et al., [OmniSpatial: Towards Comprehensive Spatial Reasoning Benchmark for Vision Language Models](https://arxiv.org/abs/2506.03135), arXiv:2506.03135, 2026.
6. Tong et al., [Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs](https://arxiv.org/abs/2406.16860), arXiv:2406.16860, 2024.
