---
title: "Instruction-Based Image Editing: Change the Target Without Changing Everything Else"
description: "Inversion, cross-attention, spatial conditioning, and image prompts across InstructPix2Pix, Prompt-to-Prompt, Null-text Inversion, ControlNet, IP-Adapter, MagicBrush, and DragDiffusion: data, evaluation, and failure boundaries, with a constructed portrait glasses-removal case."
date: 2026-12-28T07:06:00Z
lang: en
translationKey: instruction-based-image-editing-and-source-preservation
tags: [Multimodal LLMs, Image Editing, Diffusion Models, Source Preservation, Evaluation]
---

## 1. The Problem: Editing Is Not "Generating Another Image"

Given a portrait and the instruction "remove the glasses, keep everything else unchanged," an editing model must do two opposite things: change the glasses region according to the instruction, while preserving facial identity, hair, clothes, background, lighting, and composition. If the model generates a new portrait of a person without glasses, it may look better but is no longer the same person; if it only patches locally, frame shadows, nose-bridge marks, or seams may remain. The hard part is not "generate a good image" but "precisely change the specified content while preserving the source."

Instruction-based image editing writes the task as a natural-language instruction: input source image and instruction, output edited image. It can be single-turn ("change the red mug to blue"), multi-turn ("now brighten the background"), mask-provided (user circles a region), or mask-free (instruction only). Compared with text-to-image, editing adds source constraints; compared with inpainting, it adds semantic instructions; compared with style transfer, it requires local semantic change rather than only global style shift.

This article covers control mechanisms, data, evaluation, and engineering boundaries. It differs from [Unified Multimodal Understanding and Generation](/en/posts/unified-multimodal-understanding-and-generation/), which covers shared vocabularies, dual encoders, and unified understanding/generation architecture; here the focus is source preservation plus instructed modification. It differs from [Flow Matching](/en/posts/flow-matching-from-paths-to-sampling/), which derives generative paths; here we discuss inversion, attention, spatial conditions, and image prompts. It differs from [Video Generation](/en/posts/video-generation-temporal-consistency-and-evaluation/), which focuses on cross-frame temporal consistency; here the focus is single-image preservation and modification.

## 2. Why Editing Is Harder: The Conflict Between Preserve and Modify

Text-to-image models only need to satisfy the prompt; editing models must satisfy both the instruction and closeness to the source. The objectives conflict: to "remove glasses," the model may redraw the whole face; to "keep identity," it may avoid changing the glasses region or turn glasses into sunglasses. The model must find the boundary between "should change" and "should stay" in pixel/latent space, and that boundary is often not a hard segmentation: frame shadows, skin texture, hair occlusion, and lighting all cross it.

Diffusion generation amplifies the conflict. A tiny prompt change can produce a completely different image; directly changing "wearing glasses" to "not wearing glasses" may regenerate face, background, and composition. Traditional methods use spatial masks to restrict editing, but identity can still change inside the mask, seams appear at mask edges, and shadows/reflections outside the mask become inconsistent. Editing systems therefore combine controls: inversion preserves source information, attention control preserves structure, spatial conditions constrain geometry, image prompts preserve identity/style, and training teaches the model where to change and where to keep.

Another difficulty is expressing edit intent. "Make the photo feel more like summer" could mean color grading, background replacement, adding sunlight, or changing clothes; "replace the background with a beach" requires keeping the person, handling hair edges, matching lighting, and preserving perspective. Instructions may be ambiguous, multi-step, negative ("do not change the hairstyle"), or reference another image ("use this style"). The model must parse intent and trade off edit strength, preservation, and consistency.

## 3. Four Control Routes: Inversion, Attention, Spatial Conditions, and Image Prompts

The first route is inversion. To edit a real image, map it back into the diffusion latent space, then denoise under the new prompt. Null-text Inversion proposes pivotal inversion and null-text optimization: use a single pivotal noise vector per timestamp and optimize only the unconditional text embedding, without changing model weights or the conditional text embedding; the authors report high-fidelity editing of real images [3]. Inversion preserves source detail; the challenge is balancing inversion error, reconstruction quality, and edit strength.

The second route is attention control. Prompt-to-Prompt observes that cross-attention layers control the relation between prompt words and spatial layout; replacing/weighting attention maps for prompt words enables localized replacement, global addition, and extent control without spatial masks, while preserving original structure and content [2]. Editing becomes "modify attention," suitable for text-driven local semantic change; however, attention maps are not precise segmentation, and complex scenes may show attribute leakage or edit spread.

The third route is spatial conditioning. ControlNet adds a trainable control branch to a pretrained diffusion model, injecting edges, depth, segmentation, human pose, etc. through zero-initialized convolutions; the authors report stable training on both <50k and >1M datasets [4]. In editing, ControlNet can preserve pose, background layout, or object edges, reducing "changed content also changed structure." The cost is extra condition images (edges/depth/pose), which themselves may be noisy.

The fourth route is image prompts. IP-Adapter uses decoupled cross-attention to inject image features as an image prompt, training only a lightweight adapter of about 22M parameters while freezing the pretrained diffusion model, compatible with text prompts and structural control [5]. In editing, image prompts preserve identity, reference style, or target appearance; but they may bring back source attributes such as glasses, causing "remove glasses but keep glasses features." Combine with text/spatial conditions and control image-prompt strength.

The routes combine: inversion supplies the source latent, attention controls edit extent, ControlNet preserves structure, IP-Adapter preserves identity/style. DragDiffusion adds point-level control: optimize diffusion latents with U-Net feature supervision to drag a point to a target, using LoRA finetuning and latent-MasaCtrl to preserve identity [7]. Editing control can be text, region, point, or reference image; choose by task.

## 4. Data: Triplets, Synthetic and Human Annotation, and Multi-Turn Editing

Instruction-editing data is usually a (source image, instruction, target image) triplet. InstructPix2Pix uses GPT-3 to generate editing instructions and Stable Diffusion to generate before/after pairs, building large synthetic data; the model edits in a forward pass without per-example fine-tuning or inversion, and the authors report edits in seconds [1]. Synthetic data scales cheaply; its bias is teacher bias, and instruction-target alignment may be imperfect.

MagicBrush emphasizes human annotation: over 10K manually annotated triplets covering single-turn, multi-turn, mask-provided, and mask-free editing; fine-tuning InstructPix2Pix on MagicBrush improves human evaluation substantially [6]. Human data offers real edit intent and high-quality targets at high cost and limited scale; it suits high-quality finetuning/evaluation, not training from scratch.

Data design covers four difficulties. First, local edits: change one object/attribute, keep the rest. Second, structural edits: change pose, viewpoint, layout. Third, style/lighting edits: global change while preserving content. Fourth, multi-turn edits: sequential instructions accumulate; each turn must not regenerate the whole image. Each needs source-instruction-target plus labels for "should not change" (masks or background), or the model cannot learn preservation boundaries.

Synthetic bias deserves attention. If teacher edits are always "change color/background," the model never learns "remove glasses/change pose"; if targets are always prettier than sources, editing becomes beautification. Balance edit types, difficulty, preservation scope, and multi-turn consistency, and include negatives (impossible edits, conflicting instructions, invisible targets) so the model learns to refuse or ask for clarification.

## 5. Evaluation: Edit Success, Background Preservation, Identity Similarity, and Structure Distance

Editing evaluation has four ledgers. First, edit success: did the target object/attribute change as instructed? Use human ratings, VQA/CLIP direction similarity, or detection/segmentation verification. Second, source preservation: do non-edited regions stay unchanged? Use background LPIPS/SSIM, structure distance, pixel differences. Third, identity/style preservation: face identity similarity, style consistency, text/logo preservation. Fourth, perceptual quality: sharpness, naturalness, seams, artifacts, aesthetics. Report separately, because a model may edit successfully while changing everything, or preserve background while doing nothing.

Evaluation must avoid single-metric traps. Looking only at edit success, a model can redraw the whole image; looking only at background preservation, it can change nothing. Use paired metrics: edit strength vs background preservation curves, identity similarity vs edit success; slice by edit type (local/global/structural/style/multi-turn) and difficulty. Human evaluation remains important because naturalness, identity similarity, and intent satisfaction are hard to capture with one automatic metric.

Multi-turn editing needs cumulative drift tests: after 3–5 sequential instructions, do identity, background structure, and text remain? Does each turn change only the requested part? Many models handle single turns but drift toward regeneration over multiple turns; record every turn and cumulative metrics, not only the last image.

## 6. Constructed Case: Remove Glasses, Keep Face and Background

The following is a **fully constructed teaching case; every number illustrates mechanisms and is not measured on any model or system**. Suppose a 1024×1024 portrait receives "remove glasses, keep face, hair, clothes, and background unchanged." The system detects the glasses region and creates a soft mask $M$ (1 for glasses and frame shadow, 0 elsewhere), then blends with the source:

$$
x_{\rm out}=M\odot x_{\rm edit}+(1-M)\odot x_{\rm src}.
$$

A hard mask keeps pixels outside exactly unchanged but creates seams at edges; a soft/feathered mask reduces seams but may carry frame shadow into the output or over-edit facial regions. Compare four edit strengths $\alpha$ (controlling denoising steps/prompt weight inside the edit region), with constructed metrics:

| Edit strength $\alpha$ | Edit success (glasses removed) | Background LPIPS (lower is better) | Identity similarity | Main risk |
| ---: | ---: | ---: | ---: | --- |
| 0.4 | 45% | 0.04 | 0.96 | Glasses not fully removed, frame shadow remains |
| 0.6 | 72% | 0.07 | 0.93 | Slight nose-bridge mark, background largely preserved |
| 0.8 | 88% | 0.14 | 0.87 | Facial lighting/texture begins to change |
| 1.0 | 93% | 0.23 | 0.79 | Identity drift; background/clothes may be redrawn |

The numbers are constructed, not experimental; they show the tradeoff among edit success, background preservation, and identity similarity. If the requirement is "identity similarity ≥0.90 and background LPIPS ≤0.10," $\alpha=0.6$ may fit; if "glasses must be removed," one may need $\alpha=0.8$ with local masks/post-processing, or human retouching. Looking only at 93% edit success ignores the identity and background cost.

The case also shows masks are not magic: glasses shadows may fall on cheeks, frames may be occluded by hair; a mask covering only the frame leaves shadow, while a mask covering cheeks may alter skin texture. Make masks editable, dilatable, and feathered, and inspect edges after editing; for identity-sensitive scenes, add IP-Adapter/identity embeddings or face-similarity constraints and keep the source image.

## 7. Engineering: Edit Strength, Masks, Iteration, and Fallback

A deployable editing system has five layers. First, intent parsing: split instructions into target object, operation (replace/remove/add/change attribute/change style), preservation constraints ("keep everything else," "preserve identity"), and step order; clarify ambiguous instructions or offer candidates. Second, source analysis: detect target region, segment person/object/background, estimate pose/depth/edges, extract text/logo/identity; decide whether masks, ControlNet conditions, or image prompts are needed. Third, editing generation: choose InstructPix2Pix-style forward editing, inversion+attention control, or reference-image/spatial-condition combinations; set edit strength, sampling steps, and seed. Fourth, post-processing and compositing: soft-mask blending, edge feathering, color/lighting matching, super-resolution/denoising; check seams and residue. Fifth, verification and fallback: edit-success detection, identity/background similarity, human spot checks; on failure, lower strength, switch methods, or let the user retouch.

Expose edit strength to the user or tune it by task. Local small edits (remove glasses, change mug color) suit low strength + precise masks; large structural edits (background/pose changes) need high strength + ControlNet/inversion; style edits need image/global prompts while preserving content. Log parameters, masks, source, and result per edit, supporting undo and multi-turn history.

Identity/copyright protection comes first. Editing real people may involve likeness rights/deepfakes; require authorization, add provenance/watermarks, restrict sensitive edits (face swap, forged documents, misinformation), and provide appeals/deletion. For commercial assets, check training/reference copyright; for outputs, define usage boundaries.

## 8. Failure Boundaries and Safety

Six failures recur. First, over-editing: target changes, but background/identity/composition also change; use masks, inversion, ControlNet, identity constraints, and edit-strength control. Second, under-editing: the model avoids change or turns "remove glasses" into "lighter glasses"; use stronger instructions/data, local repainting, and multi-turn iteration. Third, attribute leakage: IP-Adapter/image prompts bring back source attributes (glasses, color); lower image-prompt weight, decouple text/image conditions, use negative prompts. Fourth, seams/shadow mismatch: hard-mask edges, lighting/reflection mismatch; use soft masks, feathering, color/lighting post-processing. Fifth, multi-turn drift: identity/background change across turns; anchor each turn to the source, save intermediates, limit cumulative edits. Sixth, text/logo damage: small text or logos near the edit region are redrawn; use text/logo protection masks, OCR checks, and human review.

Safety: image editing can be used for deepfakes, fake ads, infringing adaptations, and privacy leaks; systems need content moderation, identity authorization, watermarks/provenance, and abuse detection. High-risk scenes—real people, IDs, news images, medical images—should restrict edit types, require human confirmation, and keep audit logs. Beyond technical evaluation, red-team face swaps, watermark removal, fake scenes, malicious instructions, and multi-turn bypasses.

## 9. Conclusion: Treat Preservation as a First-Class Editing Goal

Return to the opening: editing is not regenerating an image but precisely changing what the instruction asks while preserving source identity, structure, background, and detail. InstructPix2Pix trains forward editing on synthetic triplets [1]; Prompt-to-Prompt controls text and regions via cross-attention [2]; Null-text Inversion preserves real-image detail through inversion [3]; ControlNet preserves structure with spatial conditions [4]; IP-Adapter preserves identity/style with decoupled image prompts [5]; MagicBrush improves real editing with human-annotated triplets [6]; DragDiffusion does point-level latent optimization [7].

For engineers, put edit success and source preservation on one ledger: control modification with masks/inversion/attention/spatial conditions/image prompts; evaluate identity/background/structure/perception; anchor multi-turn edits to prevent drift; control risk with moderation/authorization/watermarks. Chasing "looks edited" is not enough; changing the target while keeping what should not change is what makes image editing usable.

Reading path: [Unified Multimodal Understanding and Generation](/en/posts/unified-multimodal-understanding-and-generation/), [Flow Matching](/en/posts/flow-matching-from-paths-to-sampling/), [Video Generation](/en/posts/video-generation-temporal-consistency-and-evaluation/), and [Visual Grounding](/en/posts/visual-grounding-region-text-alignment-and-coordinates/).

## References

1. Brooks et al., [InstructPix2Pix: Learning to Follow Image Editing Instructions](https://arxiv.org/abs/2211.09800), arXiv:2211.09800, 2023.
2. Hertz et al., [Prompt-to-Prompt Image Editing with Cross Attention Control](https://arxiv.org/abs/2208.01626), arXiv:2208.01626, 2023.
3. Mokady et al., [Null-text Inversion for Editing Real Images using Guided Diffusion Models](https://arxiv.org/abs/2211.09794), arXiv:2211.09794, 2023.
4. Zhang et al., [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543), arXiv:2302.05543, 2023.
5. Ye et al., [IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models](https://arxiv.org/abs/2308.06721), arXiv:2308.06721, 2023.
6. Zhang et al., [MagicBrush: A Manually Annotated Dataset for Instruction-Guided Image Editing](https://arxiv.org/abs/2306.10012), arXiv:2306.10012, 2023.
7. Shi et al., [DragDiffusion: Harnessing Diffusion Models for Interactive Point-Based Image Editing](https://arxiv.org/abs/2306.14435), arXiv:2306.14435, 2024.
