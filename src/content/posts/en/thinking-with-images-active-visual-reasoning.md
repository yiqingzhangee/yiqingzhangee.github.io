---
title: "Thinking with Images: Active Visual Perception, Tool Use, and Reasoning Budgets"
description: "From fixed visual prefixes to active cropping, zooming, sketching, and tool calls: how multimodal models turn seeing into an auditable action sequence, with a constructed 4000×3000 engineering-drawing case for training, evaluation, and budgets."
date: 2026-12-27T07:10:00Z
lang: en
translationKey: thinking-with-images-active-visual-reasoning
tags: [Multimodal LLMs, Visual Chain of Thought, Active Perception, Tool Use, Evaluation]
---

## 1. The Problem: A Small Label Is Not a Reasoning Failure

A 4000×3000 engineering drawing contains hundreds of annotations. One 12-pixel label reads "A-17," next to "rated pressure 1.6 MPa." Resize the full image into a 448×448 vision tower and the long side shrinks by about 0.112, leaving the label roughly 1.3 pixels tall—smaller than a single 14-pixel patch. The model can write a long chain of text reasoning, but no amount of text recovers pixels that preprocessing discarded.

This failure is often called weak visual reasoning, but the sharper description is that the model compresses visual evidence into a fixed prefix before reasoning begins, then thinks over a lossy summary. Visual Chain-of-Thought (Visual CoT) turns "where to look and how closely" into intermediate steps: inspect the whole image, form a hypothesis, select a region, zoom or crop, and integrate the evidence [1]. V* makes visual search an LLM-guided query mechanism and introduces V*Bench for high-resolution, crowded scenes [2]. Both point to an engineering fact: on high-resolution images, the bottleneck is not only model size but whether perception can unfold on demand.

This article is about "thinking with images": acquiring visual evidence during inference rather than passively accepting all pixels in one forward pass. It differs from [The Visual Token Budget](/en/posts/visual-token-budget-and-dynamic-resolution/), which concerns static allocation of resolution and tokens; here the question is where to look next. It differs from [Post-Training Multimodal Language Models](/en/posts/multimodal-post-training-and-grounded-rl/), which centers on reward and training objectives; here the focus is action space, visual working memory, and test-time budgets. Unlike [GUI Agents](/en/posts/gui-agents-visual-grounding-and-computer-use/), actions operate on visual evidence, not on interface clicks.

## 2. Why One Forward Pass Is Not Enough: Fixed Pixels and Visual Working Memory

A typical vision-language model slices an image into patches, encodes them through a vision encoder and connector into a visual prefix, and feeds that prefix with text to the language model. Three constraints follow. First, the encoder's input resolution is fixed before inference; detail lost to downscaling is irreversible. Second, once visual tokens enter the context, text reasoning can only refer to that representation; if the key region was never encoded at high resolution, the language model cannot "recall" finer pixels. Third, context length, prefill latency, and memory grow with visual tokens, so we cannot tile every question at maximum resolution.

Visual working memory becomes the central object. A person reading a map uses peripheral vision to find a region, then fixates, scans, and looks back to verify. A model needs an external or explicit workspace holding the global thumbnail, candidate regions, local crops, tool outputs, and current hypothesis. Without a workspace, multi-turn cropping degenerates into unrelated image descriptions. With one, the model can ask whether a local crop supports the previous hypothesis and keep searching when evidence is thin.

A common misconception equates multi-turn with writing more text. If the second turn still looks at the same thumbnail, a longer chain adds no visual information. Genuine active perception requires actions that change what the model sees next or what a tool returns: cropping changes spatial extent, zooming changes effective resolution, rotation or enhancement changes legibility, and OCR or detection returns symbols or boxes. The value of a visual chain of thought is not verbosity; it is that each observation has a new source of evidence.

## 3. The Action Space: Cropping, Zooming, Sketching, and Calling Tools

Active visual reasoning has four families of actions. The first is region selection: emit a bounding box and crop, or choose tiles on a grid. The second is geometric transformation: zoom, rotate, correct perspective, enhance contrast. The third is marking and sketching: draw lines, boxes, points, or circles to support counting and geometry. The fourth is calling specialized tools: OCR, object detection, segmentation, table parsing, chart re-rendering, or code execution. Visual Sketchpad demonstrates the third family: the model uses lines, boxes, marks, and specialist vision models to build intermediate visual artifacts on a sketchpad, and the authors report average gains of 12.7% on math tasks and 8.6% on vision tasks [3].

A larger action space is harder to learn and easier to misuse. A slightly shifted crop cuts off the target; excessive zoom loses context; a wrong rotation makes text harder; OCR on a low-quality region may return a plausible but wrong string; drawing auxiliary lines may inject the model's prior into the image and manufacture self-confirming evidence. Actions should therefore be locatable (coordinates, scale, or tool parameters), reversible (keep the source image and crop provenance), and verifiable (the result can be checked by later observation or an external checker).

Granularity also matters. Free-form polygons are expressive but unstable to train; fixed grid tiles are simple but may cut through objects; a two-level "coarse then fine" box preserves search range while improving localization. V*'s SEAL structure—Show, sEArch, and TelL—uses the language model's world knowledge to propose search queries over visual regions [2]. The design goal is not maximal box complexity but matching the action space to what can be verified.

## 4. From Demonstrations to Policies: SFT, Outcome Rewards, and Process Signals

There are three routes to teaching active seeing. The first is supervised demonstration: collect "question—intermediate box—reasoning step—answer" trajectories and run multi-turn instruction tuning. Visual CoT builds about 438k question-answer pairs with intermediate bounding boxes, of which about 98k include detailed reasoning steps, and uses a multi-turn pipeline to focus visual input dynamically [1]. Demonstrations make actions interpretable and stabilize cold starts, but require region annotations and may teach the model to copy demonstrated boxes rather than decide when to look.

The second route is reinforcement learning with outcome rewards: reward final correctness and format compliance, and let the model discover cropping and zooming policies. DeepEyes reports that end-to-end RL, without cold-start supervised fine-tuning, makes "thinking with images" emerge natively; the model uses its own grounding ability for active perception without external specialist models or APIs [4]. This reduces trajectory annotation, but the signal is sparse: the model may crop the answer region by luck and reinforce a bad policy, or learn to trade more tool calls for higher accuracy.

The third route is hybrid: a small demonstration set for cold start, then RL with outcome and format rewards. Chain-of-Focus builds about 3,000 MM-CoF samples, fine-tunes Qwen2.5-VL to focus and zoom, then applies RL using outcome accuracy and format rewards; the authors report about a 5% advantage over existing VLMs on V* across eight resolutions from 224 to 4K [5]. This separates "can perform the action" from "chooses the right action": demonstrations teach syntax, outcome rewards teach selection.

Two shortcuts must be blocked during training. The first is "see the answer before the image": if questions or context leak region coordinates, the model learns to copy coordinates instead of search. The second is "tools replace perception": if OCR or a detector returns the answer directly, the model may learn to call tools without learning visual localization, and the system collapses when the tool fails. Evaluation should report no-tool, self-crop-only, and external-tool conditions separately, and check whether tool calls actually change the evidence.

## 5. Evaluation: An Action Ledger Beyond Accuracy

Evaluation needs four ledgers: answer accuracy, evidence hit rate, action efficiency, and robustness. Accuracy says whether the final output is right, not whether the model looked at the right region. Evidence hit rate checks overlap between predicted boxes and annotated evidence regions (IoU or target coverage) and exposes "right answer, wrong place." Action efficiency records crop count, zoom factor, tool calls, total visual tokens, and end-to-end latency. Robustness repeats the test under changes in resolution, crop offset, compression, rotation, and tool failure.

V*Bench targets detail localization in high-resolution, crowded images, filling a blind spot in conventional VQA [2]. The Visual CoT benchmark requires answers in scenarios needing specific local regions and evaluates the intermediate boxes [1]. Both suggest that a single score is insufficient: separate "looked right," "answered right," and "spent how much." One model may gain three accuracy points through extra crops while doubling latency; another matches accuracy with one crop. Engineering decisions need that curve.

Evaluation should also control difficulty and visual necessity. Construct three paired question types: answerable from the global thumbnail; requiring a high-resolution local region; and requiring comparison across two regions. For the same model and question, compare four conditions—global only, global plus fixed grid, global plus model-selected regions, and global plus oracle regions. If oracle regions beat model-selected regions substantially, search policy is the bottleneck; if even oracle regions do not help, the vision encoder or language reasoning is the bottleneck.

## 6. Constructed Case: A Small Label on a 4000×3000 Drawing

The following is a **fully constructed teaching case; every number illustrates mechanisms and is not measured on any model or system**. Suppose a 4000×3000 factory layout has 12-pixel valve labels and asks: "Find valve A-17, read its rated pressure, and decide whether it exceeds the pipeline's 1.2 MPa." The key label sits right of center, surrounded by more than 20 similar valves.

Assume a fixed 448×448 vision tower with 14×14 patches, giving $32\times32=1024$ visual tokens per input image; ignore special tokens, padding, and batching. The four policies have these budgets:

| Policy | Input and scale | Remaining height of 12-pixel label | Visual tokens | Main issue |
| --- | --- | --- | ---: | --- |
| Whole image once | 4000×3000 resized to 448×448; long-side scale 0.112 | about 1.3 pixels | 1,024 | label below one patch; information lost in preprocessing |
| Fixed 2×2 grid | each 2000×1500 tile resized to 448×448; scale 0.224 | about 2.7 pixels | 4,096 | covers everything, label still far below a patch |
| Fixed 4×4 grid | each 1000×750 tile resized to 448×448; scale 0.448 | about 5.4 pixels | 16,384 | expensive, label still under one patch |
| Targeted crop | coarse locate, then crop 384×384 and resize to 448×448; scale about 1.17 | about 14 pixels | 1,024 | depends on coarse localization; zoom cannot restore missing detail |

Checking: whole-image scale $448/4000=0.112$ turns 12 pixels into $12\times0.112\approx1.34$; a 2×2 tile scales by $448/2000=0.224$ to about 2.69 pixels; a 4×4 tile scales by $448/1000=0.448$ to about 5.38 pixels; a 384×384 target crop resized to 448×448 scales by $448/384\approx1.167$ to about 14 pixels, roughly one patch. The targeted crop uses only 1,024 tokens yet preserves more effective pixels than a 16,384-token 4×4 grid. The difference comes from spending resolution on evidence, not from having more total pixels.

A sensible action sequence: view the global thumbnail and propose "right of center, near the main steam line"; crop a 1000×750 coarse region and confirm a cluster of similar valves; crop a 384×384 target inside it; notice low contrast and call OCR or enhancement; map the result back to original coordinates and verify "1.6 MPa > 1.2 MPa," returning the conclusion and coordinates. If coarse localization fails, a sharper OCR only reads the wrong region more precisely; keep coordinates and confidence at every step so the system can backtrack.

## 7. Engineering: When to Look, Where to Look, and When to Stop

An implementation has four layers. The first is global perception: low-resolution thumbnails for scene classification, object recall, and region proposals. The second is a region manager: candidate boxes, coordinate transforms, original-to-crop mappings, and a visited-region set to prevent duplicate crops and omissions. The third is the action policy: decide whether to crop, zoom, rotate, sketch, or call a tool; it can be rule-based, fine-tuned, or learned with RL. The fourth is a verifier: check that the answer has supporting evidence, coordinates are valid, and tool outputs agree with the image.

The coordinate contract must be explicit: original pixel coordinates or normalized coordinates; how zoom, rotation, and padding map back; whether boxes are xyxy or center-width-height; how OCR boxes align with visual boxes. Without it, multi-turn cropping produces evidence chains that look right but are misaligned, and evaluation cannot tell localization errors from reasoning errors.

Stopping rules matter too. "Maximum steps" or "confidence above threshold" are easy to game: extra tool calls may raise confidence while repeating the same evidence. Better criteria include coverage of all question subgoals, no new information in the last two observations, agreement between tool output and visual observation, and returning "insufficient evidence" rather than fabricating when the budget runs out. High-stakes tasks should permit abstention or human referral and mark unresolved regions.

## 8. Failure Boundaries and Security Constraints

Five failures recur. First, coarse-localization error: the first box is wrong and later zoom only enlarges the mistake; keep global candidates, explore multiple regions, and allow backtracking. Second, zoom hallucination: interpolated blurry edges become text or symbols; distinguish original from interpolated pixels and require OCR or native-resolution checks for critical readings. Third, tool dependence: OCR or detectors return confident errors on poor images and the model accepts them; require confidence and cross-check against visual evidence. Fourth, runaway budgets: repeated crops of the same area add tokens and latency without information; track visited regions and marginal gain. Fifth, reward hacking: training rewards more tool calls or exploits coordinate hints; hide coordinates at test time, inject tool failures, and count action cost.

Security adds an attack surface through image content and tools. A crop may contain prompt-injection text; OCR may read malicious instructions as text. Treat text inside images as data, not instructions, and mark tool outputs by source. Restrict external tools' scope, timeouts, and output size; for high-stakes conclusions, retain original coordinates and tool logs. Active perception sees more detail, and it also gives attackers another channel for content.

## 9. Conclusion: Make Seeing an Auditable Action Sequence

Return to the drawing: the model is not simply "not smart enough"; the fixed visual prefix crushed a 12-pixel label to 1.3 pixels. Active visual reasoning turns perception into actions during inference: global first, local next, zoom or call tools when needed, then map evidence back. Visual CoT, V*, Visual Sketchpad, DeepEyes, and Chain-of-Focus illustrate demonstrations, search mechanisms, sketching tools, outcome rewards, and hybrid training [1][2][3][4][5]. They share three engineering principles: actions must change the evidence; actions must have coordinates and budgets; results must be verifiable and reversible.

Combined with [The Visual Token Budget](/en/posts/visual-token-budget-and-dynamic-resolution/), static front-end savings and dynamic evidence purchase can share one ledger. Combined with [Post-Training Multimodal Language Models](/en/posts/multimodal-post-training-and-grounded-rl/), action policies become a post-training capability target. Contrasted with [GUI Agents](/en/posts/gui-agents-visual-grounding-and-computer-use/), image-evidence actions and interface actions have different action spaces. The next evaluation should ask not only "was the answer right?" but "where did it look, why, at what cost, and can the evidence be checked?"

Reading path: [The Visual Token Budget](/en/posts/visual-token-budget-and-dynamic-resolution/), [Post-Training Multimodal Language Models](/en/posts/multimodal-post-training-and-grounded-rl/), [GUI Agents](/en/posts/gui-agents-visual-grounding-and-computer-use/), and [What VLM Attention Maps Can Explain](/en/posts/vlm-attention-attribution-and-causal-interpretability/).

## References

1. Shao et al., [Visual CoT: Advancing Multi-Modal Language Models with a Comprehensive Dataset and Benchmark for Chain-of-Thought Reasoning](https://arxiv.org/abs/2403.16999), arXiv:2403.16999, 2024.
2. Wu and Xie, [V*: Guided Visual Search as a Core Mechanism in Multimodal LLMs](https://arxiv.org/abs/2312.14135), arXiv:2312.14135, 2024.
3. Hu et al., [Visual Sketchpad: Sketching as a Visual Chain of Thought for Multimodal Language Models](https://arxiv.org/abs/2406.09403), arXiv:2406.09403, 2024.
4. Zheng et al., [DeepEyes: Incentivizing "Thinking with Images" via Reinforcement Learning](https://arxiv.org/abs/2505.14362), arXiv:2505.14362, 2025.
5. Zhang et al., [Adaptive Chain-of-Focus Reasoning via Dynamic Visual Search and Zooming for Efficient VLMs](https://arxiv.org/abs/2505.15436), arXiv:2505.15436, 2025.
