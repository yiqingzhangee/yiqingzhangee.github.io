---
title: "Unified Multimodal Understanding and Generation: Shared Vocabularies, Visual Tokens, and Decoupled Encoders"
description: "Starting from the tension between semantic compression and pixel fidelity, compare shared vocabularies, decoupled visual encoders, dual codebooks, and dual experts, then examine token budgets, hybrid losses, data synergy, and three separate evaluations through an illustrative case."
date: 2026-12-25T02:00:00Z
lang: en
translationKey: unified-multimodal-understanding-and-generation
tags: ["Multimodal Learning", "Unified Models", "Visual Tokens", "Generative Models"]
---

## 1. The Problem: Why Answering and Rendering Pull in Different Directions

Show an assistant a photo of a desk lamp. Ask how many buttons sit on the base and what the switch labels say, then request a revision that keeps the silhouette, swaps the base for walnut, and adds a USB-C port on the right. The question compresses pixels into a few semantic judgments and must read small print. The edit must preserve geometry while synthesizing a material, texture, and tiny connector. The difficulty is not parameter count alone: representation, objective, and data pull the same weights apart.

Janus’s authors argue that understanding and generation need visual information at different granularity, so they split visual encoding into two paths [1]. TokenFlow observes that one reconstruction-oriented VQ encoder compromises understanding [3]. MetaMorph reports that understanding data improves generation [4]. These claims do not conflict: the first two concern representation paths, the third a data mixture. This article covers image–text understanding, generation, and interleaved tasks in public 2024–2025 work, without re-deriving flow matching or vector quantization or treating cross-paper scores as a ranking. All arithmetic is illustrative; no model was trained or reproduced.

## 2. Mechanism: Semantic Compression and Pixel Fidelity Are Not One Spectrum

Understanding is compression. A $512^2$ RGB image has 786,432 channel values, while an answer may have a few dozen tokens. The model must ignore lighting and noise while preserving objects, attributes, counts, and relations. Text-aligned encoders such as CLIP or SigLIP suit semantics but compress position and local detail; small text, button counts, and gauge ticks depend on resolution and local tokens. Chameleon notes that its tokenizer reconstructs text-heavy images poorly, bounding heavy OCR tasks [5]. Understanding is therefore not simply “low-resolution semantics.”

Generation is one-to-many synthesis. Free text-to-image generation can delegate detail to a decoder: MetaMorph predicts 64 continuous SigLIP tokens per image and renders them with a separately tuned diffusion model [4]. Editing a reference is stricter: the silhouette, proportions, and a new small port must survive, exposing any semantic bottleneck.

A rate–distortion view helps. Janus’s ablation at roughly 1B scale [1, Table 5] compares a shared VQ tokenizer (MMBench 35.0, MMMU 24.7, COCO FID 8.72), a shared SigLIP-distilled semantic tokenizer (52.7, 26.6, 7.11), and decoupled SigLIP understanding plus VQ generation (69.4, 30.5, 8.53). The semantic encoder is larger than the decoupled generation encoder, so FID cannot be attributed to sharing alone. Shared static tokenizers hurt understanding; generation quality depends on the generation path’s capacity and objective.

## 3. Representation Routes: Separate Where Fusion Happens from What Is Shared

Two axes are often conflated. **Fusion depth** asks whether image and text tokens enter one Transformer sequence from the start or meet later through separate encoders. **Representation sharing** asks whether both tasks use the same tokenizer, encoders, and feed-forward weights. Early fusion does not exclude decoupled encoders: BAGEL uses one context but separate SigLIP2 and FLUX VAE encoders plus two experts sharing self-attention [6]. Table 1 organizes representative routes.

| Route and examples | Representation and sharing | Objective | Main cost |
| --- | --- | --- | --- |
| Shared vocabulary: Chameleon, Emu3, Show-o | One VQ vocabulary in one Transformer; Show-o may use continuous inputs | NTP; Show-o adds masked-token prediction | OCR vs texture trade-off; long sequences; Chameleon stability |
| Decoupled encoders, shared autoregression: Janus, Janus-Pro | SigLIP understanding, VQ generation; shared Transformer, two adapters, image head | NTP over image tokens | Two encoders; low resolution; re-encoding |
| Dual codebooks, shared index: TokenFlow | Semantic and pixel encoders and codebooks, one index | Semantic + quantization + pixel losses; next-scale prediction | Multiple objectives; separate backbones |
| Continuous patches, hybrid loss: Transfusion | Continuous VAE patches; shared Transformer, modality-specific layers, bidirectional image attention | Text NTP + image diffusion | Loss balancing; diffusion steps |
| Dual experts, dual encoders: BAGEL | SigLIP2 ViT understanding, FLUX VAE generation; two experts sharing self-attention | Text NTP + visual Rectified Flow | 7B active / 14B total; long contexts |
| Semantic tokens, external decoder: MetaMorph | 64 continuous SigLIP tokens per image as input and output | Text cross-entropy + visual cosine loss; separate diffusion decoder | Short context; detail bottleneck |

The shared-vocabulary route has the simplest interface. Chameleon merges 8,192 image codes into a 65,536-token vocabulary, so a $512^2$ image costs 1,024 tokens. Its 7B and 34B models saw about 9.2T tokens; the paper reports instability beyond 8B parameters and 1T tokens, partly tied to softmax behavior under large token-entropy differences [5, §2.1–2.3]. Emu3 uses a 32,768-entry codebook and 8× spatial compression, so $512^2$ costs 4,096 tokens; its 8B model uses NTP alone and scales visual-token loss by 0.5 [7]. Longer sequences buy a finer grid and larger codebook.

Janus-Pro pairs SigLIP-Large-Patch16-384 for understanding with a 16,384-entry VQ tokenizer at 16× downsampling for generation. A $384^2$ image becomes 576 tokens; two MLP adapters feed one autoregressive Transformer with an extra image prediction head [2, §2.1, §3.1]. The interface stays simple, but a second encoder and re-encoding remain costs.

TokenFlow keeps both kinds of information in one indexed sequence. The index minimizes a weighted sum of semantic and pixel distances [3, §3.2]:

$$
i^*=\arg\min_i\left(d_{\text{sem},i}+w_{\text{dis}}\,d_{\text{pix},i}\right).
$$

One index maps to both a semantic and a pixel vector; training sums semantic, quantization, and pixel losses with separate decoders. It reports 0.63 rFID at $384^2$ and GenEval 0.55 at $256^2$ (0.63 rewritten) [3, Tables 2 and 4]. TokenFlow-XL averages 1.7% above LLaVA-1.5 13B with Vicuna-13B, rising to 7.2% with Qwen2.5-14B [3, §4.3].

Transfusion uses an 86M VAE to map $256^2$ images to $32\times32\times8$ latents and feeds 2×2 patches to the Transformer. Text uses NTP and image patches use diffusion loss over shared weights. Bidirectional attention inside an image beats causal attention for text-to-image generation, and U-Net blocks can compress each image to 16 patches with limited loss [8, §4.3]. BAGEL separates parameters further: an understanding expert handles text and SigLIP2 ViT tokens, a generation expert handles VAE tokens, and the two share self-attention; it trains on 2.5T pretraining and 2.6T continued-training tokens with Rectified Flow [6, Table 3]. MetaMorph places the bottleneck at 64 semantic tokens: context is short, but pixel detail rests on an external diffusion decoder [4, §2.3].

## 4. Objectives: Next-Token Prediction, Diffusion or Flow, and Hybrid Losses

Discrete autoregression applies cross-entropy to all tokens:

$$
\mathcal L_{\text{NTP}}=-\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t}).
$$

It reuses language-model training and KV caching and supports arbitrary order. The costs are many image tokens, a large categorical codebook, and a ceiling set by tokenizer reconstruction. Emu3’s 0.5 visual weight balances visual supervision against image-token dominance [7, §2.4].

Continuous schemes keep cross-entropy for text and use diffusion or flow matching for images. Transfusion computes diffusion loss per image, keeps text causally visible, and lets patches within an image attend bidirectionally [8]. One form is:

$$
\mathcal L=\lambda_{\text{text}}\,\mathbb E[-\log p_\theta(x_t\mid x_{<t})]
+\lambda_{\text{img}}\,\mathbb E_{t,\epsilon}\left[\left\|\epsilon-\epsilon_\theta(z_t,t,c)\right\|^2\right],
$$

where the second term can be velocity regression for flow matching; see [Flow Matching: From Probability Paths to an Executable Sampler](/en/posts/flow-matching-from-paths-to-sampling/) for paths, couplings, and solvers. BAGEL uses Rectified Flow and reports CE:MSE 0.25:1 [6, Table 3]. Show-o keeps image tokens discrete and uses masked-token prediction as simplified discrete diffusion [9]. “Hybrid” can therefore mean continuous diffusion or discrete masked prediction.

Loss coefficients cannot be read alone. Suppose a batch has 32 text tokens and 256 image patches, with mean text cross-entropy near 2.0 and image MSE near 0.5. Summing each modality gives about 64 and 128; averaging first gives 2.0 and 0.5—a several-fold ratio change before any $\lambda$. Transfusion’s $\lambda=5$ [8], BAGEL’s 0.25:1 [6], and Emu3’s 0.5 visual weight [7] use different reductions and data mixtures, so they are not recipes to copy; the numbers illustrate reduction, not training results. At inference, autoregression decodes 576 image tokens sequentially, while diffusion updates all patches over multiple steps. Transfusion switches to diffusion mode between image boundary tokens [8]; BAGEL caches clean VAE and ViT tokens for completed images [6, §2.2].

## 5. Token Budgets: What One Image Costs in Tokens and Bits

For a square image of side $R$ and downsampling factor $s$:

$$
N=\left(\frac{R}{s}\right)^2,\qquad B=N\log_2 K.
$$

Here $B$ is the nominal index budget for a codebook of size $K$, excluding headers, entropy coding, and weights; codebook details appear in [Vector Quantization: Learning Tokens and Accounting for Rate](/en/posts/vector-quantization-codebooks-and-rate/). Public configurations give Table 2:

| Model or tokenizer | Resolution | Downsampling | Tokens per image | Codebook $K$ | Nominal bits $B$ | Ratio to 24-bit RGB |
| --- | --- | --- | --- | --- | --- | --- |
| Show-o [9] | $256^2$ | 16 | 256 | 8,192 | 3,328 | about 473:1 |
| Janus-Pro [2] | $384^2$ | 16 | 576 | 16,384 | 8,064 | about 439:1 |
| Chameleon [5] | $512^2$ | 16 | 1,024 | 8,192 | 13,312 | about 473:1 |
| Emu3 [7] | $512^2$ | 8 | 4,096 | 32,768 | 61,440 | about 102:1 |

Raw bits equal $R^2\times24$. Emu3 spends about 4.6 times Chameleon’s nominal bits for a finer grid and larger codebook. Higher compression only means shorter indices; reconstruction, semantic retention, and text legibility need separate measurement. Continuous representations avoid the discrete bit formula but still occupy sequence positions: MetaMorph uses 64 tokens per image, Transfusion 256 patches per $256^2$ image.

Sequence budgets shape products. Janus-Pro’s 4096-token context [2, Table 1] holds about seven $384^2$ images (576 tokens each) before text and special tokens. At $1024^2$ with 16× downsampling, one image takes $64\times64=4{,}096$ tokens, nearly the whole context, and understanding and generation each need one. BAGEL expands to 40K during continued training with native resolution [6, Table 3]. Mitigations—higher downsampling, lower resolution, crops, or larger continuous patches—each change detail and cost.

## 6. Illustrative Case: A Product-Design Assistant That Reads and Revises a Reference Photo

The scenario and numbers below are constructed illustrations, not a measured system or a product. An assistant receives a $1024^2$ photo of a desk lamp. The user asks the shade material and button count, then requests that the shade and silhouette stay, the base become walnut, a USB-C port appear on the right, the background turn white, and the labels remain.

With a 16× discrete tokenizer, reference and output each take 4,096 tokens, filling an 8K context before dialogue. A compromise keeps the reference at high resolution and crops the base for reading, lowers output to $512^2$ or uses 32× downsampling for about 1,024 tokens, or uses continuous latents with larger patches. Each choice affects whether small labels and the new port survive.

Representation changes the failure modes. MetaMorph’s 64 semantic tokens plus an external decoder [4] offer no representation-level guarantee for the shade outline or new port. Janus/Janus-Pro-style discrete VQ autoregression [1,2] gives 576 tokens at 384 resolution, tight for a $1024^2$ output, so a small port may vanish. A BAGEL-style continuous VAE with shared attention [6] better preserves detail but needs more context, parameters, and latency, and the result must be re-encoded for verification.

A more controllable design decomposes the flow: the understanding branch reads materials, buttons, and labels with OCR or local crops; a generation branch or editor changes the base and adds the port; the result is re-encoded and checked for a walnut base, a right-side port, and preserved labels. Verification inherits the resolution limit: if the encoder cannot read the new port, fall back to a crop, detector, or human review rather than trusting the model’s claim. This is not a claim that any unified model reliably completes the task.

## 7. Data: What Understanding, Interleaved, and Synthetic Data Each Supply

MetaMorph’s conclusions need conditions. On LLaMA-3.1 8B, the authors train the model to predict text and continuous SigLIP visual tokens, then visualize with a separately fine-tuned diffusion model [4]. Generation-only training stays poor even with millions of image–text pairs. Joint training with understanding data unlocks generation with as few as 5k generation samples and reaches good quality at 200k. With generation data fixed at 200k and VQA raised from 1M to 7M, both improve; more generation data also helps, but understanding data contributes more. General and vision-centric VQA correlate more strongly with generation than knowledge-heavy MMMU [4, §3]. The boundaries are one 8B backbone, one recipe, and a generation metric that includes an external decoder. Understanding data can transfer to generation; that does not mean any architecture improves for free.

Other data types supply other capabilities. Chameleon mixes about 2.9T text tokens, roughly 1.5T tokens from 1.4B image–text pairs, and about 400B interleaved tokens [5, §2.2]. BAGEL uses 2.5T pretraining plus 2.6T continued-training tokens and raises interleaved sampling and input resolution during continued training [6, Table 3]. Janus-Pro adds about 72 million synthetic aesthetic images, sets the real-to-synthetic ratio to 1:1, and changes the stage-three ratio of understanding, pure text, and text-to-image data from 7:3:10 to 5:1:4, reporting more stable generation and better understanding [2, §2.2–2.3]. Data ratios are engineering variables alongside loss weights and resolution. Data can supply semantics, interleaved conditioning, and aesthetics, but cannot unconditionally repair a tokenizer’s OCR weakness or a decoder’s detail bottleneck.

## 8. Evaluation: Three Separate Ledgers for Understanding, Generation, and Interleaved Generation

**Understanding.** POPE checks object hallucination; MME, MMBench, and SEED measure perception and general vision–language ability; MMMU probes knowledge and reasoning. Add OCR, document, chart, and small-text slices. Chameleon’s tokenizer is weak on text-heavy images [5], and MetaMorph finds MMMU weakly correlated with generation while vision-centric VQA correlates more strongly [4]. Report perceptual detail and knowledge reasoning separately.

**Generation.** GenEval tests objects, counting, colors, and positions; DPG-Bench tests entities, attributes, and relations with dense prompts. FID or rFID measures distribution or reconstruction, not prompt execution. Prompt rewriting shifts scores: Emu3 0.54 to 0.66, TokenFlow 0.55 to 0.63, BAGEL 0.82 to 0.88 [3,6,7]. Resolution, steps, guidance, and external decoders also matter, so conditions must travel with numbers. Editing needs reference preservation and region change: BAGEL scores GEdit-Bench with GPT-4.1 and a 350-example IntelligentBench with GPT-4o on request fulfillment, visual consistency, and knowledge-grounded creativity [6, §5.1]; judge versions and prompts should be pinned.

**Interleaved generation.** Check whether identity survives multiple turns, whether the model answers questions about its own generated image, and how errors accumulate. Useful metrics include single-turn edit success, unchanged-region preservation, detectability of added attributes, post-generation QA consistency, and per-turn latency. BAGEL keeps clean VAE and ViT tokens for historical images without exposing noisy tokens [6, §2.2]. Such mechanisms require multi-turn tests, not single-turn FID.

Table 3 lists author-reported numbers under each paper’s own setup. It shows magnitudes and route differences, not a leaderboard; parameters, data, resolution, rewriting, and external decoders all differ.

| Model and setting | Understanding MMBench / MMMU | Generation scores | Conditions |
| --- | --- | --- | --- |
| Emu3 8B [7] | 58.5 / 31.6 | GenEval 0.54 (0.66 rewritten); DPG-Bench 81.60 | Shared discrete tokens, $512^2$; some benchmarks see training images |
| Show-o 1.3B [9] | — / 26.7 | GenEval 0.68; MSCOCO FID 9.24 | 256 tokens, 35M images, one Transformer |
| Janus (1B scale) [1] | 69.4 / 30.5 | GenEval 0.61; DPG-Bench 79.68 | Decoupled SigLIP + VQ, $384^2$; DPG from Janus-Pro’s table [2] |
| Janus-Pro-7B [2] | 79.2 / 41.0 | GenEval 0.80; DPG-Bench 84.19 | Decoupled encoders, 7B LLM, $384^2$ |
| TokenFlow-XL [3] | 68.9 / 38.7 (Vicuna-13B); 76.8 / 43.2 (Qwen2.5-14B) | GenEval 0.55 (0.63 rewritten) | Separate understanding backbones and next-scale generator, $256^2$ |
| MetaMorph 8B [4] | 75.2 / 41.8 | COCO FID 11.8 | 64 SigLIP tokens; external diffusion decoder |
| Transfusion 7.3B [8] | — / — | GenEval 0.63; COCO FID 6.78 | Continuous patches, NTP + diffusion, ~2T tokens, $256^2$ |
| BAGEL 7B MoT [6] | 85.0 / 55.3 | GenEval 0.82 (0.88 rewritten) | 7B active / 14B total, two experts, interleaved pretraining |

BAGEL’s understanding scores are higher, but its token count, parameters, and data are larger. TokenFlow-XL’s understanding depends on backbone and data, while generation uses a separate generator; MetaMorph’s FID includes an external decoder. The table supports conditional readings only.

## 9. Engineering Choices and Limits

For arbitrary interleaving with language-model infrastructure and modest resolution, a shared discrete vocabulary with autoregression is the smallest change, at the cost of long sequences, a dual-purpose tokenizer, and OCR patches. For stronger understanding near 384 resolution, Janus/Janus-Pro-style semantic encoding plus a VQ generator is the clearest modular design; budget for the second encoder and re-encoding. For high-fidelity generation, editing, or continuous interleaving, Transfusion/BAGEL-style continuous latents with diffusion or flow fit better, trading loss tuning, sampling steps, long context, and training budget. With tight context and an external decoder, MetaMorph-style tokens save sequence budget, but precise editing stays constrained. Many products will find a pipeline of an understanding model, an editor, and programmatic checks more controllable than one unified model.

Three limits belong in the risk register. First, evidence concentrates at particular scales, data, and benchmarks: Janus’s ablation gave the shared semantic tokenizer a better FID than the decoupled setup [1], so “decoupling always wins” is false; TokenFlow shows a discrete tokenizer’s ceiling depends on semantic initialization, codebook size, and backbone [3]. Second, data synergy and representation conflict can coexist, depending on encoder sharing, data interleaving, and loss reduction. Third, errors accumulate across interleaved turns: a small port lost in quantization or decoding corrupts later understanding and verification, often invisibly to single-turn averages. This article covers the image–text mainline only, cites no unverified 2026 results, and does not present Table 3 as a ranking.

## 10. Public Sources and Related Reading

Scores are author-reported; no model was trained or reproduced here, and table entries are not directly comparable across rows.

1. Wu et al., [Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation](https://arxiv.org/abs/2410.13848), arXiv:2410.13848v1 (2024).
2. Chen et al., [Janus-Pro: Unified Multimodal Understanding and Generation with Data and Model Scaling](https://arxiv.org/abs/2501.17811), arXiv:2501.17811v1 (2025).
3. Qu et al., [TokenFlow: Unified Image Tokenizer for Multimodal Understanding and Generation](https://arxiv.org/abs/2412.03069), arXiv:2412.03069v2 (CVPR 2025).
4. Tong et al., [MetaMorph: Multimodal Understanding and Generation via Instruction Tuning](https://arxiv.org/abs/2412.14164), arXiv:2412.14164v1 (2024).
5. Chameleon Team, [Chameleon: Mixed-Modal Early-Fusion Foundation Models](https://arxiv.org/abs/2405.09818), arXiv:2405.09818v2 (2024).
6. Deng et al., [Emerging Properties in Unified Multimodal Pretraining](https://arxiv.org/abs/2505.14683), arXiv:2505.14683v3 (2025).
7. Wang et al., [Emu3: Next-Token Prediction is All You Need](https://arxiv.org/abs/2409.18869), arXiv:2409.18869v1 (2024).
8. Zhou et al., [Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model](https://arxiv.org/abs/2408.11039), arXiv:2408.11039v1 (2024).
9. Xie et al., [Show-o: One Single Transformer to Unify Multimodal Understanding and Generation](https://arxiv.org/abs/2408.12528), arXiv:2408.12528v7 (ICLR 2025).
10. Sun et al., [Autoregressive Model Beats Diffusion: Llama for Scalable Image Generation](https://arxiv.org/abs/2406.06525), arXiv:2406.06525v1 (2024).

Related reading: [Vector Quantization: Learning Tokens and Accounting for Rate](/en/posts/vector-quantization-codebooks-and-rate/) explains codebooks and nominal rate; [Flow Matching: From Probability Paths to an Executable Sampler](/en/posts/flow-matching-from-paths-to-sampling/) derives paths, velocity fields, and samplers; [Choosing Open-Weight Embeddings for Text, Images, Video, Audio, and Time Series](/en/posts/open-embeddings-across-five-modalities/) compares semantic encoders and retrieval; [AI Foundations for Engineers: From Probability Models to Reliable Applications](/en/posts/ai-foundations-for-engineers/) connects training, representation, and verification.
