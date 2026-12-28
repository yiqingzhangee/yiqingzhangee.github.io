---
title: "Video Generation: Temporal Consistency, Latent Modeling, and Diagnostic Evaluation"
description: "Space-time architectures, training from scratch versus inflating image models, cascades and single-pass generation, latent compression, and training-free control across VDM, Imagen Video, Make-A-Video, Stable Video Diffusion, Lumiere, VBench, and EvalCrafter, with a 5-second 24fps token ledger and failure boundaries."
date: 2026-12-28T07:07:00Z
lang: en
translationKey: video-generation-temporal-consistency-and-evaluation
tags: [Multimodal LLMs, Video Generation, Diffusion Models, Temporal Consistency, Evaluation]
---

## 1. The Problem: Video Is Not "Many Frames"

Generating one sharp cat image is hard; generating a five-second video of a cat jumping onto a table is harder. Fur color, body shape, room layout, and lighting must persist across frames; motion must be continuous; camera movement must make sense; objects cannot morph or vanish mid-shot. Independent per-frame generation yields "each frame looks like a photo, played back like a flickering slideshow." Treating all frames as one huge image explodes compute. Generating keyframes and interpolating creates temporal seams and unnatural motion.

The core tension: temporal consistency needs cross-frame modeling, while cross-frame modeling grows with frame count, resolution, and duration. Image diffusion handles one 2D image; video diffusion handles space (height, width) and time (frame sequence) together, learning motion, occlusion, camera changes, and physical continuity. Data is harder too: high-quality video-text pairs with accurate captions are far rarer than image-text pairs; long-video annotation, cleaning, and copyright are more complex.

This article covers video-generation architectures, training routes, latent compression, evaluation, and engineering boundaries. It differs from [World Models](/en/posts/world-models-from-video-to-control/), which emphasizes action-conditioned prediction and control; here the focus is text- or image-conditioned synthesis quality and temporal consistency. It differs from [Unified Multimodal Understanding and Generation](/en/posts/unified-multimodal-understanding-and-generation/), which covers shared vocabularies and dual encoders; here the focus is temporal modeling specific to video. It differs from [Flow Matching](/en/posts/flow-matching-from-paths-to-sampling/), which derives probability paths; here we discuss how video models organize space-time computation and evaluation.

## 2. Why Video Is Harder: Temporal Consistency, Data, and Error Accumulation

Temporal consistency has at least four layers. First, identity consistency: the same cat cannot become another cat in five seconds. Second, motion consistency: actions must be continuous, not jumping in one frame and sleeping in the next. Third, spatial consistency: objects cannot appear or vanish, and occlusion must be plausible. Fourth, camera consistency: camera motion must be smooth and background perspective stable. VBench decomposes quality into 16 dimensions, including subject identity inconsistency, motion smoothness, temporal flickering, and spatial relationship, and validates metrics against human preference annotations [6].

Data is the second difficulty. Make-A-Video notes the scarcity of paired text-video data and separates text-image pretraining from unsupervised video: image data learns what the world looks like and how language describes it; video data learns how the world moves, combined through spatial-temporal modules [3]. Stable Video Diffusion emphasizes data curation across three stages—text-to-image pretraining, video pretraining, and high-quality video finetuning—with captioning and filtering more effective than simply piling up data [4]. Competition is not only architecture but data filtering, caption quality, and motion diversity.

Error accumulation is the third difficulty. In autoregressive or cascaded generation, early-frame blur, color bias, and structural errors propagate; super-resolution/interpolation amplifies seams; long videos expose inconsistency at shot changes and action transitions. Generative models are probabilistic: the same prompt yields different results, so evaluation cannot inspect one best-looking sample; it must examine distributions, multiple prompts, multiple seeds, and failure rates.

## 3. Architectures: 3D U-Nets, Space-Time Attention, DiT, and Spacetime Patches

Early video diffusion extended image U-Nets with 3D convolutions/attention. Video Diffusion Models (VDM) extends standard image diffusion to video, jointly trains on image and video data, and introduces conditional sampling for spatial and temporal extension; joint training reduces minibatch gradient variance and speeds optimization [1]. Space-time U-Nets typically separate spatial convolution, spatial attention, and temporal attention: spatial layers process each frame, temporal layers let the same location attend across frames. This reuses image priors while modeling inter-frame relations explicitly.

The second family is cascades/super-resolution. Imagen Video uses a cascade of video diffusion models: a base video generator plus interleaved spatial and temporal super-resolution models, with v-parameterization and progressive distillation for faster, higher-quality sampling [2]. Cascades keep memory manageable by handling specific resolutions/tasks at each stage, but accumulate multi-model errors and space-time seams and complicate deployment.

The third family is Transformer/DiT. Slice video latents into spacetime patches, flatten them into a token sequence, and run a Transformer diffusion model. OpenAI's Sora technical report describes this direction: a video compression network turns video into spacetime latent patches, supporting variable duration, resolution, and aspect ratio, with qualitative results on long videos, camera motion, and 3D consistency [8]. Note that the Sora report is a technical report, not a peer-reviewed paper, and architecture details are not fully disclosed; it represents the "spacetime patch + Transformer" engineering direction.

The fourth family generates the whole clip at once with a space-time U-Net. Lumiere proposes a Space-Time U-Net that downsamples and upsamples in both space and time, generating the full duration in one pass rather than keyframes plus temporal super-resolution; the authors report improved global temporal consistency and support for image-to-video, video inpainting, and stylization [5]. Larger space-time receptive fields buy consistency at the cost of memory and compute.

## 4. Three Training Routes: From Scratch, Inflating Image Models, and Cascades/Single Pass

The first route trains video diffusion from scratch. VDM and Imagen Video train space-time models directly on video. There is no structural constraint from an image model, but data and compute requirements are high.

The second route "inflates" a pretrained image model. Make-A-Video adds pseudo-3D convolution/attention layers to a text-to-image model, learns image priors first, then finetunes on unlabeled video; it does not need paired text-video data and inherits image-model aesthetics and diversity [3]. Stable Video Diffusion trains in latent space in three stages—text-to-image pretraining, video pretraining, high-quality video finetuning—freezing/finetuning different parts and using data curation and captioning to improve quality [4]. This lowers video data needs but can inherit image-model bias; temporal layers need enough training to learn motion.

The third route is training-free or lightweight adaptation. Text2Video-Zero uses motion warping and cross-frame attention so a pretrained image diffusion model generates video directly; ControlVideo uses fully cross-frame attention, interleaved-frame smoothing, and hierarchical sampling to improve consistency. These methods are cheap and need no training, but consistency ceilings are usually lower than dedicated video models; first-frame anchoring can be too strong and later frames drift. They suit rapid prototypes or low-cost content, not high-consistency long video.

The routes combine. Real systems may initialize from an image model, train on large-scale video, then finetune on high-quality data; or use cascaded super-resolution and training-free control for local edits. Choose by data, compute, duration, resolution, and consistency requirements.

## 5. Latent Space and Conditioning: Video LDM, SVD, Lumiere, and Training-Free Methods

Pixel-space video is too large, so latent diffusion dominates. Video LDM/Stable Video Diffusion encodes each frame into a latent with an image VAE, then runs space-time diffusion in latent space; to reduce flicker, the decoder adds temporal layers and is finetuned with a video-level discriminator [4]. This moves computation from pixels to a lower-dimensional latent, but VAE compression loses detail, and insufficient temporal repair in the decoder produces "each frame sharp, playback flickers."

Conditioning has three families. Text conditioning injects prompts through CLIP/T5 encoders into cross-attention. Image conditioning uses first frames, reference images, depth/pose/edges; ControlNet-style spatial conditions can extend to video but must handle temporal consistency. Motion/camera conditioning uses optical flow, camera trajectories, or action sequences; these must align with the model's temporal modeling or the model may ignore them or produce conflicts.

Training-free mechanisms are instructive. Text2Video-Zero warps the first-frame latent along a global motion direction and makes each frame's cross-frame attention attend to the first frame; ControlVideo attends across all frames, alternates smoothing odd/even frames during sampling, and uses hierarchical sampling for longer videos. Both anchor on the first frame: strong identity/background constraints, but limited motion and viewpoint change; large actions or shot changes cause drift or stiffness.

## 6. Data and Evaluation: VBench, EvalCrafter, and the Limits of FVD

Video generation cannot be judged by FVD alone. FVD (Fréchet Video Distance) compares generated and real video distributions using pretrained features; it measures distribution distance but is insensitive to subject consistency, motion smoothness, text alignment, and spatial relations. A model can have lower FVD yet worse text following or identity consistency. VBench decomposes quality into 16 dimensions—subject identity inconsistency, motion smoothness, temporal flickering, spatial relationship, etc.—and provides human preference annotations to validate each dimension [6]. EvalCrafter uses 700 prompts and 17 objective metrics covering visual quality, content quality, motion quality, and text-video alignment, then fits coefficients to human opinions [7].

Evaluation has four layers. First, per-frame quality: sharpness, texture, aesthetics, no obvious artifacts. Second, temporal quality: subject consistency, motion smoothness, flicker, occlusion/disappearance, camera stability. Third, condition alignment: whether prompt objects/actions/relations appear, whether image conditions preserve identity/structure, whether motion conditions execute. Fourth, distribution and robustness: multiple prompts, seeds, durations/resolutions/aspect ratios, long-tail scenes, failure rates. One average cannot distinguish "pretty frames but flickering" from "ordinary frames but temporally stable."

Human evaluation still matters. Automatic metrics do not fully align with perception; VBench/EvalCrafter calibrate with human preferences, but prompt distributions, annotator preferences, and cultural differences still affect conclusions. Build your own prompt set and failure taxonomy, slice by subject, action, camera, text, physics, and duration, and report human spot checks.

## 7. Constructed Case: Token Ledger for a 5-Second 24fps 512×512 Video

The following is a **fully constructed teaching case; every number illustrates mechanisms and is not measured on any model or system**. Suppose we generate 5 seconds at 24 fps and 512×512: total frames $T=5\times24=120$. Assume 8× spatial VAE compression and 4× temporal compression, giving a latent of $30\times64\times64$; slice into $2\times2$ spacetime patches, one token per patch. Token count is

$$
N_{\rm tok}
=
\frac{T}{s_t}
\cdot
\frac{H}{s_x}
\cdot
\frac{W}{s_x}
\cdot
\frac{1}{p^2}
=
30\times64\times64\times\frac{1}{4}
=
30{,}720.
$$

The ledger for different settings:

| Setting | Frames | Latent space-time size | Patch | Tokens | Note |
| --- | ---: | --- | --- | ---: | --- |
| 5 s, 512×512, 8× spatial, 4× temporal | 120 | 30×64×64 | 2×2 | 30,720 | Baseline |
| 5 s, 1024×1024, same compression | 120 | 30×128×128 | 2×2 | 122,880 | Resolution doubles, tokens ~4× |
| 10 s, 512×512, same compression | 240 | 60×64×64 | 2×2 | 61,440 | Duration doubles, tokens ~2× |
| 5 s, 512×512, 8× temporal compression | 120 | 15×64×64 | 2×2 | 15,360 | Temporal compression doubles, tokens halve, motion-detail risk rises |

Checking: $30\times64\times64/4=30{,}720$; doubling resolution to 1024 makes latent spatial size 128×128, giving $30\times128\times128/4=122{,}880$, four times baseline; doubling duration to 10 s gives 60 latent frames and $60\times64\times64/4=61{,}440$, twice baseline; increasing temporal compression from 4× to 8× gives 15 latent frames and $15\times64\times64/4=15{,}360$, half baseline.

The ledger shows token cost grows linearly with duration, quadratically with resolution, and inversely with temporal compression. Raising temporal compression from 4× to 8× halves tokens but may lose fast motion and short events; raising resolution from 512 to 1024 quadruples tokens and sharply increases memory and attention cost. Choose compression and patch size by duration, resolution, and motion complexity, not just "higher resolution."

For evaluation, suppose 8 samples for one prompt are human-scored on VBench-style dimensions: subject consistency 0.82, motion smoothness 0.78, temporal flickering 0.85, text alignment 0.74. The average looks fine, but motion smoothness 0.78 may mean fast actions still jump; text alignment 0.74 may mean objects/actions are missing. Report per-dimension scores and inspect failures, not just the average. A single FVD number cannot say whether failure is subject, motion, or text.

## 8. Engineering: Generation, Detection, Post-Processing, and Safety

A video-generation system has five layers. First, input understanding and prompt processing: parse text/image/video conditions, extract subject, action, camera, style, duration; structure long prompts to avoid missing constraints. Second, generation: choose text-to-video, image-to-video, or video editing; decide resolution, duration, frame rate, space-time compression, and sampling steps; use cascades/super-resolution for resolution and training-free/control modules for motion or structure. Third, temporal post-processing: frame interpolation, deflickering, super-resolution, color stabilization; post-processing cannot fix severe structural errors, only seams and flicker. Fourth, detection and review: subject consistency, motion anomalies, flicker, text/watermarks, deepfake risk, copyright, and harmful content; high-risk settings add human review. Fifth, evaluation and feedback: monitor VBench/EvalCrafter dimensions, collect failures, iterate prompts, models, or post-processing.

Deployment cost is estimated in tokens/frames/resolution/duration. The constructed case shows about 31k latent patch tokens for 5 s 512×512, about 123k for 1024×1024, and about 61k for 10 s 512×512. Real models vary with VAE compression, patch size, temporal compression, and attention implementation; sampling steps, cascades, and super-resolution add latency. Report P50/P95 latency, memory, frames per second, and retry cost, not just an average "time to generate a clip."

Safety and copyright matter. Video generation can produce deepfakes, misinformation, infringing styles, and harmful content; systems need watermarks/provenance, content moderation, abuse detection, and appeals. Record training-data copyright, likeness rights, and licenses; define responsibility for commercial outputs. Beyond technical evaluation, red-team extreme prompts, identities, violence/sexual content, political sensitivity, copyrighted characters, and long-video consistency.

## 9. Failure Boundaries and Conclusions

Five failures recur. First, temporal flicker: sharp frames but texture/color/identity jumps; use temporal layers, video VAE repair, deflickering post-processing, and temporal metrics. Second, unnatural motion: stiff actions, speed jumps, implausible physics; use motion conditions, more motion data, temporal attention, and human evaluation. Third, ignored conditions: prompt objects/actions/relations missing or image-condition identity/structure lost; use stronger conditioning, data balance, and structured prompts. Fourth, long-video drift: identity/background/camera degrade with duration; use segment generation, keyframe anchoring, and cross-segment consistency. Fifth, misleading evaluation: FVD or one average ignores subject/motion/text/spatial dimensions; use multi-dimensional evaluation, human calibration, and failure slices.

The conclusion: video generation is not "extending an image model to frames"; it is a system of space-time modeling, data curation, latent compression, conditioning, and multi-dimensional evaluation. VDM extends diffusion to video with spatial/temporal extension [1]; Imagen Video uses cascades and v-parameterization [2]; Make-A-Video combines image priors with unlabeled video [3]; Stable Video Diffusion uses three-stage training and strong data curation [4]; Lumiere generates with a Space-Time U-Net in one pass [5]; VBench and EvalCrafter decompose quality [6][7]; the Sora report illustrates spacetime patches + Transformer [8]. Managing token ledgers, temporal metrics, condition alignment, and failure slices separately gets closer to a usable system than chasing one beautiful sample.

Reading path: [World Models](/en/posts/world-models-from-video-to-control/), [Unified Multimodal Understanding and Generation](/en/posts/unified-multimodal-understanding-and-generation/), [Flow Matching](/en/posts/flow-matching-from-paths-to-sampling/), and [Long-Video Understanding](/en/posts/long-video-understanding-temporal-grounding-and-evaluation/).

## References

1. Ho et al., [Video Diffusion Models](https://arxiv.org/abs/2204.03458), arXiv:2204.03458, 2022.
2. Ho et al., [Imagen Video: High Definition Video Generation with Diffusion Models](https://arxiv.org/abs/2210.02303), arXiv:2210.02303, 2022.
3. Singer et al., [Make-A-Video: Text-to-Video Generation without Text-Video Data](https://arxiv.org/abs/2209.14792), arXiv:2209.14792, 2023.
4. Blattmann et al., [Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets](https://arxiv.org/abs/2311.15127), arXiv:2311.15127, 2023.
5. Bar-Tal et al., [Lumiere: A Space-Time Diffusion Model for Video Generation](https://arxiv.org/abs/2401.12945), arXiv:2401.12945, 2024.
6. Huang et al., [VBench: Comprehensive Benchmark Suite for Video Generative Models](https://arxiv.org/abs/2311.17982), arXiv:2311.17982, 2024.
7. Liu et al., [EvalCrafter: Benchmarking and Evaluating Large Video Generation Models](https://arxiv.org/abs/2310.11440), arXiv:2310.11440, 2024.
8. OpenAI, [Video generation models as world simulators](https://openai.com/index/video-generation-models-as-world-simulators/), technical report, 2024.
