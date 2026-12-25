---
title: "The Visual Token Budget: Dynamic Resolution, Connectors, and the Cost of Fine-Grained VLM Understanding"
description: "From fixed vision towers, AnyRes tiling, and native dynamic resolution to Q-Former, Perceiver, and token pruning: a receipt-reading walkthrough of pixels, tokens, latency, and evaluation in the VLM visual front end."
date: 2026-12-25T01:58:00Z
lang: en
translationKey: visual-token-budget-and-dynamic-resolution
tags: [Vision-Language Models, Dynamic Resolution, Visual Tokens, Model Evaluation]
---

## 1. The Problem and the Ledgers: Small Print Loses at the Pixel Stage

A 1200×1800 scanned receipt has 14-pixel line items and an 8-pixel return clause in the footer. Ask a vision-language model for the tax total and return window, and it may read "7 days" as "1 day." This constructed teaching case matches a common failure: the visual front end crushes small print before the language model sees it.

The visual front end has four stages: preprocessing (resize, pad, tile, crop), the vision encoder (CLIP, SigLIP, InternViT, or a native dynamic-resolution ViT), the connector (linear or MLP projection, Q-Former, Perceiver Resampler, token merging or pruning), and the language-model prefix. Its five ledgers are effective pixels, encoder patches, visual tokens, encoder latency and memory, and prefill plus KV cache. Attention mechanics belong to [Attention Resource Tradeoffs](/en/posts/attention-resource-tradeoffs/).

For encoder input $H\times W$ and patch side $s_p$,

$$
N_{\rm patch}=\left\lceil\frac{H}{s_p}\right\rceil\left\lceil\frac{W}{s_p}\right\rceil .
$$

Merging each $m\times m$ patch block gives $N_{\rm vis}=N_{\rm patch}/m^2$; fixed queries give $N_{\rm vis}=Q$; tiling multiplies by crop count. All arithmetic below ignores special tokens, padding, thumbnails, and batching: a teaching model, not a measurement.

Effective pixels matter more than total pixels. Scaling width $W_0$ to $W_e$ gives $s=W_e/W_0$; a glyph $h$ pixels tall becomes $h\cdot s$ pixels and spans about $h\cdot s/s_p$ patches. Below one, the glyph is shorter than a patch, its strokes mix with background in one patch vector, and recognition turns unstable—an engineering heuristic, not a theorem, but it explains why "the whole image is visible" does not imply "the text is readable."

## 2. Fixed Vision Towers: What 336 Pixels Can Keep

A fixed vision tower resizes every image into a fixed square for CLIP or SigLIP. LLaVA-1.5 uses CLIP ViT-L/14-336: 336×336 becomes $24\times24$ patches of 14×14, or 576 tokens; FastV records LLaVA turning 336×336 into 576 tokens and 672×672 into 2304. LLaVA-OneVision uses SigLIP SO400M, where 384×384 yields 729 tokens ($27\times27$).

The advantage is a fixed budget—576 or 729 tokens, stable batch shapes, predictable latency—often enough for coarse questions. The cost is effective pixels. Squeezing the receipt into 336×336 gives scale 0.28 fitting the short side or 0.19 fitting the long side; 8-pixel text shrinks to 1.5–2.2 pixels and 14-pixel text to 2.6–3.9, only 0.11–0.16 and 0.19–0.28 of a 14-pixel patch. The encoder sees a blurred mixture, not the clause.

Forcing a 2:3 receipt square also distorts characters such as `1`/`7` and `6`/`8`, and resizing blends fine strokes with paper noise, scan blur, and compression. Fixed towers are a low-cost baseline for coarse tasks; for literal reading, the bottleneck appears in preprocessing, and a larger language model cannot recover discarded pixels.

## 3. Tiling and AnyRes: Buying Effective Pixels with Tiles

Tiling keeps the fixed tower but splits the image by aspect ratio into fixed-size tiles plus a downscaled base or thumbnail for layout; crops are encoded separately and concatenated. LLaVA-OneVision's Higher AnyRes makes the accounting explicit: each 384×384 crop yields $T=729$ tokens, so $a\times b$ crops plus one base produce

$$
L=(a\times b+1)T .
$$

Above a threshold $\tau$, bilinear interpolation reduces each crop to $T_{\rm new}=\tau/(a\times b+1)$ tokens. LLaVA-OneVision caps a single image at $729\times10=7290$ tokens, multi-image at $12\times729$, and video at 196 tokens per frame for up to 32 frames. Interpolation reduces language-model tokens; the encoder still processes every patch of every crop.

InternVL 1.5 uses 448×448 tiles, 1 to 40 by aspect ratio and resolution (1–12 in training, zero-shot up to 40 at test), plus a thumbnail; pixel shuffle cuts tokens to one quarter, so 1024 patches become 256 tokens per tile. On the receipt (Section 9), whole-image tiling scales tokens with crop count and the cap does not reduce encoder patches; 448 tiles with pixel shuffle use fewer tokens, but 8-pixel text still spans less than one patch. Base images and thumbnails provide layout, not character-level reading.

Crops increase encoder work and tokens linearly. More crops mean larger characters but need thumbnails and positional information for cross-crop layout, and boundaries can cut table rules or text lines. A token cap controls prefix length, not detail lost inside downscaled crops.

## 4. Native Dynamic Resolution and Sequence Packing: NaViT, Qwen2-VL, and Qwen2.5-VL

Tiling schedules around a fixed tower; native dynamic resolution accepts variable-size inputs directly. NaViT cuts images of any resolution or aspect ratio into patch sequences and packs several examples into one sequence (Patch n' Pack), with masked attention and pooling to keep examples separate, factorized learned $x$ and $y$ positional embeddings summed for extrapolation, and continuous token dropping and resolution sampling. Qwen2-VL brings this into a VLM: a roughly 675M-parameter ViT drops absolute position embeddings for 2D-RoPE, patches at native resolution, and merges adjacent 2×2 tokens with an MLP after the ViT, so 224×224 with patch 14 ends at 66 tokens (64 merged plus two boundary tokens); inference packs different sizes into one sequence with a length cap. Qwen2.5-VL trains a native dynamic-resolution ViT from scratch: height and width resize to multiples of 28, patch stride 14, most layers use 112×112 window attention (8×8 patches), only layers 7, 15, 23, and 31 use full attention, and 2×2 adjacent patch features are concatenated and projected by a two-layer MLP. One visual token therefore covers 28×28 input pixels:

$$
N_{\rm vis}=\left\lfloor\frac{H}{28}\right\rfloor\left\lfloor\frac{W}{28}\right\rfloor + 2,
$$

with $N_{\rm patch}=4(N_{\rm vis}-2)$ encoder patches.

For the receipt, $1200/28=42.86\to42$ and $42\times28=1176$; $1800/28=64.29\to64$ and $64\times28=1792$. That gives $42\times64=2688$ visual tokens (2690 with special tokens) and $84\times128=10752$ encoder patches. Capped tiling spends 7290 language-model tokens, so dynamic resolution uses about 2.7 times fewer, yet its encoder patch count is slightly above the 13-crop tiled 9477 and far above the 7-crop 5103. 2×2 merging happens after the ViT: it compresses the prefix, not encoder work.

Native resolution is not free: sequence lengths vary across batches (packing, bucketing, padding), pixel and length caps remain, and 2×2 merging does not protect sub-patch glyphs. Qwen2-VL's ablation (Qwen2-VL-7B, author-reported) shows what budget buys: at fixed 64, 576, 1600, and 3136 image tokens, InfoVQA scores 28.85, 65.72, 74.99, and 77.27; OCRBench 572, 828, 824, and 786; MMMU 53.33, 52.78, 52.89, and 53.44. Dynamic resolution averages 1924 tokens and scores 75.89, 866, and 53.44 on those three benchmarks. OCR and infographic tasks are far more budget-sensitive than MMMU, and dynamic reaches higher OCRBench with fewer tokens. Author-reported for Qwen2-VL-7B; not reproduced.

## 5. Connectors: Per-Token Projection, Q-Former, and Perceiver Resampler

The connector maps visual features into the language model's embedding space; whether it compresses tokens determines prefix length. The first family applies a linear layer or two-layer MLP per token: LLaVA-OneVision uses a two-layer MLP, and Qwen2 models apply an MLP after 2×2 merging. Without prior merge or pooling, output count equals encoder output count; detail survives well, but the prefix grows with patches or crops.

The second family uses learned queries for fixed-length output. BLIP-2's Q-Former uses 32 learned 768-dimensional queries and about 188M parameters; the queries cross-attend to frozen encoder features (257×1024 for ViT-L/14 in the paper) and output a fixed 32×768 tensor independent of resolution. It compresses arbitrary patches into 32 tokens, making budgets predictable and enabling two-stage pretraining with frozen models. The price is a bottleneck: 32 tokens must carry text, tables, and spatial relations, and dense small print is easily averaged away.

The third family is the Perceiver Resampler. Flamingo uses learned latent queries that cross-attend to spatio-temporal features and outputs a fixed 64 tokens regardless of resolution or frame count; in the paper's ablation it beat a plain Transformer and an MLP under their setting. It suits multi-image and long-video workloads needing a fixed budget, but shares the capacity limit: detail must come from more queries, higher resolution, or local crops.

| Connector | Example | Output tokens | Budget behavior | Main risk |
| --- | --- | --- | --- | --- |
| Linear / MLP per token | LLaVA-OneVision, Qwen2 | Equals encoder output (or post-merge count) | Grows with pixels and crops | Long language-model prefix |
| 2×2 merge plus MLP | Qwen2-VL, Qwen2.5-VL | One quarter of patches | Regular, hardware-friendly | Sub-patch glyphs still lost |
| Q-Former | BLIP-2 | 32 (32 queries) | Independent of resolution | Fixed capacity bottleneck |
| Perceiver Resampler | Flamingo | 64 (64 latents) | Independent of resolution and frames | Dense detail is pooled away |
| Tiling plus MLP | LLaVA-OneVision, InternVL 1.5 | $(ab+1)T$, or 256 per tile after pixel shuffle | Grows with crop count | Encoder and prefix grow together |

Compression ratio is not end-to-end speedup: the encoder still processes every patch; only prefill and cache shrink with token count. For cache accounting, see [Attention Resource Tradeoffs](/en/posts/attention-resource-tradeoffs/).

## 6. Positional Encoding: 2D Coordinates, M-RoPE, and Time Alignment

With fixed square inputs, flattening patches row by row mostly preserves layout. Tiling and dynamic resolution break that: patch grids vary in height and width, and crops have intra-crop coordinates and an order among crops. One increasing index cannot distinguish "two adjacent columns in a row" from "the next row," or tell whether two tokens share a crop.

NaViT uses factorized positional embeddings—separate learned $x$ and $y$ embeddings are summed—allowing extrapolation to unseen aspect ratios and resolutions. Qwen2-VL uses 2D-RoPE in the ViT and Multimodal Rotary Position Embedding (M-RoPE) in the language model, splitting rotary components into temporal, height, and width parts. Text uses identical indices in all three, reducing to 1D RoPE; for images the temporal part is constant while height and width follow row and column; for video the temporal part increments per frame while height and width behave as in images; concatenated modalities start at the previous maximum plus one.

Qwen2.5-VL aligns M-RoPE's temporal component with absolute time and pairs it with dynamic frame-rate sampling: intervals between temporal indices reflect real time rather than frame ordinals, so different sampling rates share temporal semantics (as described by the authors). Tiling also relies on positional conventions: thumbnail and crop order, 2D coordinates within a crop, and crop-to-image mapping are part of the contract; changing the grid or merge policy requires checking positions and training configuration together.

Positional encoding preserves "who is where," not "what was in the pixels." Blurred footer text cannot be restored by finer indices; confused spatial relations can make a model read every character and attach it to the wrong field. Test the two failures separately.

## 7. Merging and Pruning: ToMe, FastV, and LLaVA-PruMerge

ToMe (Token Merging) works inside the ViT without retraining: a lightweight matching algorithm gradually merges similar tokens so later layers run on shorter sequences. The paper reports about 2× throughput for ViT-L@512 and ViT-H@518 on images and 2.2× for ViT-L on video, with a 0.2–0.3 percentage-point accuracy drop, in their settings. Object parts can share a token, but similar characters in a text line may also merge—a risk for small-print OCR.

FastV works inside the language model: after layer 2 in models such as LLaVA-1.5, image tokens receive on average only about 0.21% of the system prompt's attention score, versus up to 50% in the first two layers (on image captioning). FastV discards image tokens below an attention threshold after a chosen layer. On LLaVA-1.5-13B, filtering 50% of image tokens after layer 2 did not sacrifice average performance across its task mix, and a figure reports about 45% FLOPs reduction with nearly no loss. But averages do not guarantee every subtask, and low attention does not prove a token is unimportant for fine reading: small print, digits, and table rules may occupy only a few tokens.

LLaVA-PruMerge works before the language model: attention sparsity between the class token and visual tokens in CLIP's penultimate layer selects important tokens, which are clustered by key similarity and merged with unpruned tokens. The paper reports about 14× average compression on LLaVA-1.5 with comparable VQA and reasoning performance (author-reported). Class-token attention may favor salient objects over footer text, and key-similarity merging may group similar characters; test both on small-print documents.

All three make token count input-dependent: easy images save more, text-dense images may save less or degrade more. Track average throughput and worst-case latency; validate OCR, document, and grounding separately.

## 8. Video Budget: Frame Rate Times Tokens per Frame

Video extends the budget to three dimensions: visual tokens roughly equal frames times tokens per frame, divided by any temporal grouping. LLaVA-OneVision applies 2×2 bilinear interpolation to each encoded frame, giving 196 tokens per frame and up to 32 frames, or $32\times196=6272$ tokens; the paper keeps single-image 7290, multi-image $12\times729=8748$, and video 6272 roughly comparable to share a training budget.

Qwen2-VL samples at 2 fps and uses a depth-2 3D convolution to group adjacent frames into a temporal tube, treating one image as two identical frames. Two frames share one token set, so sequence length does not grow proportionally with frame count; the paper reports videos over 20 minutes and encodes frame positions with M-RoPE's temporal component. Qwen2.5-VL uses dynamic frame-rate sampling, aligns temporal positions to absolute time, and groups adjacent frames into 3D patches; the authors report videos of several hours with second-level event localization.

A teaching calculation: 30 seconds at 2 fps has 60 frames. At 196 tokens per frame that is 11,760 tokens; pairing frames gives $30\times196=5880$. At 224×224 on the 28-pixel grid (64 tokens per frame), 60 frames cost 3840 and paired frames cost 1920. "Long video" is a fixed-budget allocation across frame count, per-frame pixels, and temporal grouping: low frame rates miss short events, high per-frame resolution makes every frame expensive, and temporal grouping can blur fast motion.

## 9. Complete Case: Line-by-Line Accounting for a 1200×1800 Receipt

Putting the ledgers on one receipt: the original is 1200×1800 pixels, line items about 14 pixels tall, the footer clause about 8 pixels; read the tax total and return deadline. Below is teaching arithmetic assuming a glyph needs about one 14-pixel patch to be safe, ignoring special tokens, padding, and batching, and using public configurations without claiming measurement.

| Strategy | Preprocessing and coverage | 8 px / 14 px text in encoder input | Visual tokens | Encoder patches |
| --- | --- | --- | --- | --- |
| Fixed 336 (CLIP ViT-L/14-336) | 336×336, scale 0.19–0.28 | 1.5–2.2 px / 2.6–3.9 px | 576 | 576 |
| AnyRes 384, 2×3 crops + base (7) | 600×600 per crop → 384 | 5.1 px / 9.0 px | 5103 | 5103 |
| AnyRes 384, 3×4 crops + base (13, capped) | 400×450 per crop → 384 | 6.8–7.7 px / 11.9–13.4 px | 7290 (raw 9477; ~561 per crop) | 9477 |
| InternVL 1.5 448, 3×4 crops + thumbnail | 400×450 per crop → 448, pixel shuffle | 8.0–9.0 px / 13.9–15.7 px | 3328 | 13312 |
| Dynamic 28 grid (Qwen config) | 1176×1792, 2×2 merge | 7.8–8.0 px / 13.7–14.0 px | 2688 (2690 with special tokens) | 10752 |
| Dynamic 28 grid plus 2× footer crop | 480×240 upscaled to 960×480 | Small print 16 px (1.14 patches) | 2688+578=3266 | 10752+2312=13064 |

Checking each row. Fixed 336: $336/14=24$ and $24\times24=576$; fitting the short side gives $336/1200=0.28$, so 8-pixel text becomes $8\times0.28=2.24$ pixels, or $2.24/14\approx0.16$ patches. For AnyRes 384 with 3×4 crops, each crop covers $1200/3=400$ by $1800/4=450$ pixels; horizontal scale $384/400=0.96$, vertical $384/450=0.853$, so 8-pixel text becomes $8\times0.853=6.83$ pixels, about 0.49 patches. Since $384/14=27.43$, rounding to 27 gives $27\times27=729$ tokens per crop, and 13 crops give $13\times729=9477$, above the 7290 cap, so each crop is interpolated to $7290/13\approx560.8$ tokens. For the dynamic grid, $1200/28=42.86\to42$ with $42\times28=1176$, and $1800/28=64.29\to64$ with $64\times28=1792$; $42\times64=2688$; encoder patches are $(1176/14)\times(1792/14)=84\times128=10752$. For the footer crop, 480×240 upscaled 2× becomes 960×480; $960/28=34.29\to34$ and $480/28=17.14\to17$, yielding $34\times17=578$ tokens and $68\times34=2312$ patches.

Three conclusions. First, fixed 336 compresses small print to 0.16 patches during preprocessing, so no language model can read lost strokes; tiling and dynamic resolution restore effective pixels, but whole-image strategies still leave 8-pixel text at 0.49–0.57 patches, borderline. Second, dynamic and capped tiled policies differ by about 2.7× in language-model tokens (2688 versus 7290), while dynamic encoder patches are slightly higher (10752 versus 9477); dynamic merging helps when prefill or KV cache dominates, less so for an encoder-bound service. Third, only local cropping plus upscaling pushes small print past one patch: 578 extra tokens and 2312 patches buy 16-pixel text. Upscaling creates no information, only spreads existing pixels across more patches; blurred scans will not recover, so verify with paired samples.

For exact fields such as tax totals and dates, OCR with coordinates and rule checks is cheaper and more auditable; a VLM suits cross-field semantics, clause interpretation, and anomaly explanations; the two can be chained. For page-image retrieval versus OCR, see [Multimodal RAG](/en/posts/multimodal-rag-page-image-retrieval/).

## 10. Evaluation and Limitations: Keep Fine-Grained Tasks Separate from General VQA

The easiest mistake is judging a token budget by one aggregate average. General VQA needs mostly object, scene, and commonsense recognition: in Qwen2-VL's ablation, raising visual tokens from 64 to 3136 moved MMMU only between 52.78 and 53.44, while InfoVQA rose from 28.85 to 77.27, OCRBench moved from 572 to 786, and dynamic resolution reached 866 at an average of 1924 tokens. Separate at least three groups: OCR and documents (OCRBench: 29 datasets, five OCR-related task types; DocVQA: 50,000 questions over 12,000+ document images, human accuracy 94.36%), localization and grounding (box or point accuracy), and general VQA and reasoning.

Second, bucket by input condition: text height, aspect ratio, sharpness and compression, language, handwriting, tables, and multi-column layout. Run paired tests—same receipt with the footer changed from 8 to 16 pixels, JPEG quality changed, or resizing policy changed—to separate front-end effects from language priors.

Third, report cost in four stages: preprocessing and tiling, vision encoder, prefill, decoding. Fix model version, prompt, maximum pixels, crop or frame caps, quantization, and batching; report visual tokens, encoder patches, time to first token, throughput, and peak memory with P50/P95/P99. Dynamic resolution and pruning vary token counts with input; averages hide the tail. Author-reported factors (ToMe, FastV, LLaVA-PruMerge) are bound to their models, hardware, and task mixes; cite conditions.

Limitations: all figures rest on public configurations and simplifying assumptions, excluding special tokens, thumbnails, padding, parallelism, and kernel overhead; the receipt and glyph heights are constructed; cited results are author-reported and not reproduced; merging and pruning degradation on OCR, document, and grounding subsets needs separate testing; fixed-query capacity, batch variance under dynamic resolution, and upscaling's limits remain open boundaries. Checklist: measure glyph height and patch ratio; choose a policy and compute both ledgers; validate OCR, document, grounding, and general VQA on stratified small-print sets; report latency and memory on target hardware.

Related reading: for prefill, KV cache, and attention algorithms, see [Attention Resource Tradeoffs](/en/posts/attention-resource-tradeoffs/); for page-image retrieval versus OCR, see [Multimodal RAG](/en/posts/multimodal-rag-page-image-retrieval/); for multimodal representation and retrieval selection, see [Choosing Open-Weight Embeddings](/en/posts/open-embeddings-across-five-modalities/).

## References

1. Wang et al., [Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191), 2024.
2. Bai et al., [Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923), 2025.
3. Dehghani et al., [Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution](https://arxiv.org/abs/2307.06304), 2023.
4. Li et al., [LLaVA-OneVision: Easy Visual Task Transfer](https://arxiv.org/abs/2408.03326), 2024.
5. Shang et al., [LLaVA-PruMerge: Adaptive Token Reduction for Efficient Large Multimodal Models](https://arxiv.org/abs/2403.15388), 2024.
6. Chen et al., [An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models](https://arxiv.org/abs/2403.06764), 2024.
7. Bolya et al., [Token Merging: Your ViT But Faster](https://arxiv.org/abs/2210.09461), 2023.
8. Li et al., [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/abs/2301.12597), 2023.
9. Alayrac et al., [Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198), 2022.
10. Chen et al., [How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites](https://arxiv.org/abs/2404.16821), 2024.
11. Liu et al., [OCRBench: On the Hidden Mystery of OCR in Large Multimodal Models](https://arxiv.org/abs/2305.07895), 2023.
12. Mathew et al., [DocVQA: A Dataset for VQA on Document Images](https://arxiv.org/abs/2007.00398), 2020.
