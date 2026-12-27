---
title: "Multimodal Pretraining Data: From Noisy Image-Text Pairs to Auditable Data Recipes"
description: "Noise sources, data shapes for contrastive/generative/interleaved training, rule and model filtering, recaptioning and fusion, and mixture recipes—compared across CLIP, ALIGN, BLIP, DataComp, DFN, CapsFusion, DALL-E 3, MM1, and OBELICS, with a constructed one-million-pair yield case."
date: 2026-12-27T07:07:00Z
lang: en
translationKey: multimodal-pretraining-data-filtering-and-recaptioning
tags: [Multimodal LLMs, Pretraining Data, Data Filtering, Synthetic Captions, Data Recipes]
---

## 1. The Problem: Data Is Not "Crawled Image-Text Pairs"

Architecture discussions center on vision encoders, connectors, and language models, yet the same architecture can differ substantially with a different dataset. Web image-text pairs come from alt-text, product titles, social captions, news captions, and screenshot OCR. They are abundant but carry three natural problems: descriptions only partly match images, text is short or templated, and duplicates and low-quality samples are common. Train on a billion pairs naively and the model learns "which words usually appear with images," not "what is actually in this image."

CLIP trained contrastively on about 400 million image-text pairs and showed that natural-language supervision yields strong zero-shot transfer [1]; ALIGN used over a billion noisy alt-text pairs and showed that scale can partly compensate for noise [2]. These results invite a misconception: more data is better and cleaning matters little. Later work keeps showing that noise type, training objective, data mixture, and evaluation change the slope of "scale for quality"; for generative captions, instruction tuning, OCR, and interleaved documents, low-quality data costs much more than in contrastive learning.

This article covers production and auditing of multimodal pretraining data: where noise comes from, how objectives determine data shape, how rules and models filter, when to rewrite captions, why interleaved documents and text data are indispensable, and how fixed-compute ablations test whether a recipe actually helps. It differs from [Post-Training Multimodal Language Models](/en/posts/multimodal-post-training-and-grounded-rl/), which covers instructions, preferences, and rewards; it differs from [Knowledge Distillation](/en/posts/distillation-supervision-and-distribution/), which covers losses and distributions, while here synthetic captions are one data-production method and the focus is mixture and audit.

## 2. A Noise Taxonomy: Alt-Text, Layout, Duplication, Bias, and Contamination

Multimodal noise has five families. First, description-image mismatch: alt-text may be a filename, SEO keywords, ad copy, copyright notice, or describe only part of the image. Second, overly short descriptions: "product image," "diagram," or "photo" carry too little information for fine-grained alignment. Third, templates and duplication: the same product image with the same copy, or the same image repeated across pages; the model memorizes templates instead of visual content. Fourth, distribution bias: some objects, colors, scenes, languages, and viewpoints dominate while long-tail concepts are scarce; benchmark averages look balanced while rare groups suffer. Fifth, benchmark contamination: the pretraining pool contains public benchmark images or questions, inflating scores.

Noise affects objectives differently. Contrastive learning only needs coarse semantic correspondence and tolerates short descriptions and some noise. Generative captioning needs specific, accurate, readable text, and noise teaches the model to say wrong things. OCR/document data needs character-level correctness, for which web alt-text is nearly useless. Interleaved data needs page structure and reading order, which single image-caption pairs cannot provide. Before debating "data quality," ask which objective consumes the batch.

A common engineering mistake is using image-text similarity as the universal filter. A high CLIP score does not imply suitability for generative training: an image may match "a red mug" while a caption model needs color, material, position, and count. Conversely, a detailed caption with modest CLIP score may carry world knowledge not visually salient. Align filters with objectives instead of trusting one score.

## 3. Objectives Determine Data Shape: Contrastive, Generative, Interleaved, Grounded

Contrastive learning uses image-text pairs and maximizes similarity for matched pairs while minimizing mismatched pairs within a batch [1][2]. It needs large, diverse pairs; captions can be short, but negatives must be diverse. Scale often matters more than per-item quality, yet duplication and templates reduce effective in-batch negatives. ALIGN shows that billion-scale noisy alt-text can train strong representations [2], but that does not make the same data suitable for every downstream objective.

Generative image-text training uses image-caption pairs and maximizes the likelihood of the correct caption given the image. It needs specific, natural, factually consistent descriptions. BLIP uses a captioner to generate synthetic captions and a filter to remove noisy ones; the authors report +2.7% average recall@1 on retrieval, +2.8% CIDEr on captioning, and +1.6% VQA score [3]. This objective is more sensitive to caption quality, so rewriting and filtering tend to pay off more directly than in contrastive learning.

Interleaved data uses text-image-text-image sequences from web pages or documents to learn multi-image relations, coreference, and world knowledge in context. OBELICS extracts 141 million web pages, 353 million images, and 115 billion text tokens from Common Crawl with a full filtering pipeline [9]. Its value is not one image with one caption but long-context interleaving; the costs are complex cleaning, copyright and safety risks, and long sequences.

Grounded data uses image-region-text triples to learn region-phrase correspondence; instruction data uses image-instruction-answer triples to learn task formats. Each shape needs its own sampling ratio and deduplication policy. When mixing them, record source, language, length, task type, and quality score per example; otherwise ablations cannot attribute capabilities and failures cannot be traced.

## 4. Filtering: Rules, CLIP Scores, DataComp, and DFN

Filtering usually has three layers. The first is rules: image format, resolution, aspect ratio, text language, length, sensitive content, URL blacklists, exact hashes. It is cheap and removes obvious garbage. The second is similarity filtering: CLIP or a lightweight model scores image-text alignment and drops clear mismatches; thresholds trade retention against precision, so plot the precision-recall curve. The third is learned filtering: train a data filtering network to predict training value rather than sample "attractiveness."

DataComp turns filtering into a comparable experiment: a 12.8B-pair Common Crawl candidate pool, fixed CLIP training code, 38 downstream test sets, and compute scales spanning four orders of magnitude. The authors report that their best baseline, DataComp-1B, trains CLIP ViT-L/14 from scratch to 79.2% ImageNet zero-shot accuracy, 3.7 points above OpenAI CLIP ViT-L/14 under the same training procedure and compute [4]. Data recipes become an object of study independent of architecture, but rankings depend on fixed compute, code, and downstream suites; changing the setup can change conclusions.

DFN separates a filter's downstream accuracy from the training-set quality it induces: a model strong on ImageNet may yield worse training sets than a model trained on a small amount of high-quality data. The authors report a ViT-H trained on DFN-5B reaching 84.4% ImageNet zero-shot accuracy and release the 2B-sample DFN-2B [5]. The filter learns "useful for training," not merely "classified correctly."

Filtering amplifies bias. CLIP-score filtering favors pairs aligned with CLIP representations, potentially compressing long-tail concepts, non-English text, low-resource settings, and complex compositions. Aesthetic filters favor particular photography styles; safety classifiers may wrongly remove educational, medical, or artistic content. Keep statistics on rejected samples (reason, language, category, source), audit regularly, and analyze coverage across groups instead of watching retention alone.

## 5. Rewriting and Fusion: CapFilt, CapsFusion, DALL-E 3, and ShareGPT4V

Recaptioning uses a stronger captioner to generate more detailed, accurate text that replaces or supplements original alt-text. BLIP's CapFilt is the classic form: a captioner generates synthetic captions, a filter removes noisy ones, and the cleaned data retrains the model [3]. The DALL-E 3 technical report applies recaptioning to text-to-image training: a bespoke captioner rewrites training captions, and the authors report reliable improvements in prompt following [7]. Rewriting thus matters not only for multimodal understanding but also for how generation models learn text-image correspondence.

Synthetic captions are not free. CapsFusion's authors identify "scalability deficiency" and "world knowledge loss" in models trained only on synthetic captions: synthetic descriptions tend to have overly simplified language structure and lack knowledge details. They fuse web captions and synthetic captions with an LLM; the authors report CIDEr gains of 18.8 on COCO and 18.3 on NoCaps, using 11–16× less compute than baselines [6]. The lesson is not that synthetic captions are bad, but that every single source has a bias: web captions carry world knowledge and diversity with noise, synthetic captions are clean but may be templated; fusion combines strengths.

ShareGPT4V takes the high-quality description route: collect 100K high-quality captions from GPT-4V, train a caption model, and expand to 1.2M captions. The authors report that replacing an equal number of captions in SFT improves LLaVA-7B, LLaVA-1.5-13B, and Qwen-VL-Chat-7B on MME/MMBench [10]. Such data is valuable for instruction tuning but costly and limited, and teacher bias enters student data; for pretraining, mix it with large-scale web data rather than replacing it.

Rewriting carries three risks. First, teacher hallucination: the captioner may invent details, especially in small print, complex scenes, and low-quality images; check consistency, sample human audits, and keep original captions for comparison. Second, style collapse: all captions become "A photo of..." with similar syntax, eroding language diversity; mix sources, lengths, and languages. Third, evaluation contamination: if the captioner overfits benchmark images, synthetic captions leak benchmark information into training; check overlap between teacher training data and evaluation sets.

## 6. Interleaved Documents and Mixture Recipes: OBELICS and MM1

Interleaved image-text data teaches "images inserted into text." OBELICS's pipeline includes language identification, document length, image count, text-image ratio, deduplication, adult content, and toxicity filters, yielding 141 million pages, 353 million images, and 115 billion text tokens; the authors train 9B and 80B IDEFICS models with competitive multimodal results [9]. The difficulty is page structure: navigation bars, ads, and recommendation links contaminate body text, and image-paragraph correspondence requires DOM or layout parsing. Poor cleaning teaches web noise instead of image-text relations.

MM1's ablations offer a mixture lesson: a careful mix of image-caption, interleaved image-text, and text-only data is crucial for strong few-shot results; on components, the image encoder, image resolution, and image token count matter substantially, while vision-language connector design matters comparatively little [8]. The data-engineering implication: fix the image encoder, resolution, and mixture before over-optimizing connectors. Text-only data cannot be dropped; it sustains language ability, world knowledge, and instruction following, and removing it may lift multimodal scores temporarily while degrading language.

There is no universal mixture ratio. Retrieval-heavy goals favor contrastive pairs; VQA and captioning favor generative captions and interleaved data; OCR/document goals favor documents and high resolution; multilingual goals need dedicated non-English data and text. A practical method fixes total compute and steps, runs small ablations changing one source's share at a time, tracks target and general capability slices, and then scales the winning recipe. Do not infer a recipe from one full training run; it is too costly and confounded.

## 7. Constructed Case: Turning One Million Candidate Pairs into an Auditable Training Set

The following is a **fully constructed teaching case; every number illustrates mechanisms and is not measured on any model or system**. Suppose a candidate pool has 1,000,000 image-text pairs with 30-word average captions. The filtering pipeline is:

| Stage | Operation | Remaining samples | Note |
| --- | --- | ---: | --- |
| Raw pool | Web crawl and basic parsing | 1,000,000 | templates, duplicates, low quality |
| Rule filter | Format, language, length, resolution, safety | 700,000 | remove obvious invalid samples |
| Dedup | Image hash + text hash + near-dedup | 600,000 | reduce templates and duplicates |
| Similarity filter | CLIP/DFN score threshold | 350,000 | keep relatively aligned pairs |
| Rewrite and fusion | Synthetic + web caption fusion | 350,000 | keep original and synthetic versions |
| High-quality subset | Human spot checks + teacher scoring | 100,000 | for generative/instruction goals |

If a threshold keeps $N$ samples at precision $p$, expected clean and noisy samples are

$$
\mathbb{E}[N_{\text{clean}}]=Np,\qquad
\mathbb{E}[N_{\text{noise}}]=N(1-p).
$$

If a strict threshold keeps 200k pairs at 0.90 precision, clean samples are about 180k and noise about 20k; a loose threshold keeps 500k at 0.60 precision, giving 300k clean and 200k noisy. The loose threshold yields more clean pairs and more noise. If the objective is noise-sensitive (generative captions, instruction tuning), strict may win; for contrastive learning with ample compute, loose may win through scale. Filtering is not "stricter is better"; it optimizes precision, retention, objective, and compute jointly.

Now the mixture. Suppose a teaching micro-batch has 1,000 samples: 600 image-caption, 250 interleaved, 100 text-only, and 50 OCR/document. At average lengths, image-caption is about 18,000 words, interleaved about 25,000 (long context), text-only about 15,000, and OCR about 5,000, totaling about 63,000 words. This ratio is not a recommendation; it shows that mixtures must be accounted in tokens, samples, and tasks separately. In real training, interleaved documents and long text often dominate token share far beyond their sample share; budget by tokens, not files.

## 8. Evaluation and Audit: Fixed-Compute Ablations, Capability Slices, and Contamination

Whether a recipe is better cannot be decided by one final score. Four evaluations are essential. First, fixed-compute ablations: same model, steps, and token budget across filtering/mixture variants; DataComp's contribution is fixing training code and evaluation so data is the only variable [4]. Second, capability slices: retrieval, captioning, VQA, OCR, charts, interleaved multi-image, multilingual, and long-tail concepts, checking which capability improves and whether general language degrades. Third, noise robustness: inject mismatched captions, short captions, and duplicates at varying rates and measure degradation; this reflects real data better than a clean test set. Fourth, contamination checks: image hashes, text hashes, and nearest-neighbor search between pretraining pool and evaluation sets; for synthetic data, also check teacher training data overlap.

Audit should record data lineage: source domain/dataset, crawl time, license, language, filter reason, rewriting model version, and human spot-check results. Without lineage, failures cannot be traced and gains cannot be attributed to new data versus new filters. For privacy and copyright, respect source licenses, remove personal identifiers, and provide opt-outs; for safety, filter illegal/harmful content and keep false-deletion statistics.

## 9. Engineering and Failure Boundaries

Data pipelines are often harder to maintain than training code. Split into replayable stages—parsing, rule filtering, dedup, similarity scoring, rewriting, fusion, mixing, packing—each emitting inspectable statistics and samples, supporting checkpointed restarts and versioning. Do not freeze thresholds blindly: plot precision-recall and cost curves on a small sample before running at scale; version captioning models so upgrades do not silently shift the distribution. Log per-batch source ratios and token counts during training for reproducibility.

Five failure boundaries matter. First, scale is not quality: ALIGN shows scale can compensate for noise [2], but generative and instruction objectives are more sensitive; do not transfer the contrastive conclusion wholesale. Second, filter bias: CLIP scores, aesthetic scores, and safety classifiers introduce distribution bias and may hurt long-tail and multilingual coverage; monitor coverage and fairness. Third, synthetic hallucination: teachers invent details; check consistency and audit by hand. Fourth, interleaved noise: navigation, ads, and recommendations contaminate context; parse DOM/layout and deduplicate at page level. Fifth, evaluation contamination: the pretraining pool may contain benchmark images or questions; run hash and nearest-neighbor checks.

## 10. Conclusion: Treat the Data Recipe as a First-Class Object

Multimodal pretraining data is not "crawled image-text pairs" but a recipe to design, filter, rewrite, mix, and audit. CLIP and ALIGN show the power of scale and natural-language supervision [1][2]; BLIP's CapFilt, CapsFusion's fusion, DALL-E 3's recaptioning, and ShareGPT4V's high-quality captions show different rewriting strategies [3][6][7][10]; DataComp and DFN make filtering comparable [4][5]; OBELICS and MM1 show the importance of interleaved documents, text-only data, and mixture ratios [9][8].

The practical rule: first define the data shape your objective needs, then design filtering and rewriting; run fixed-compute ablations with capability slices instead of watching retention or a single score; make lineage, contamination checks, and human spot checks part of the pipeline. Get the recipe right, and architecture gains are not swallowed by noise.

Reading path: [Post-Training Multimodal Language Models](/en/posts/multimodal-post-training-and-grounded-rl/), [Knowledge Distillation](/en/posts/distillation-supervision-and-distribution/), [Choosing Open-Weight Embeddings](/en/posts/open-embeddings-across-five-modalities/), and [The Visual Token Budget](/en/posts/visual-token-budget-and-dynamic-resolution/).

## References

1. Radford et al., [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020), arXiv:2103.00020, 2021.
2. Jia et al., [Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision](https://arxiv.org/abs/2102.05918), arXiv:2102.05918, 2021.
3. Li et al., [BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation](https://arxiv.org/abs/2201.12086), arXiv:2201.12086, 2022.
4. Gadre et al., [DataComp: In search of the next generation of multimodal datasets](https://arxiv.org/abs/2304.14108), arXiv:2304.14108, 2023.
5. Fang et al., [Data Filtering Networks](https://arxiv.org/abs/2309.17425), arXiv:2309.17425, 2023.
6. Yu et al., [CapsFusion: Rethinking Image-Text Data at Scale](https://arxiv.org/abs/2310.20550), arXiv:2310.20550, 2024.
7. Betker et al., [Improving Image Generation with Better Captions](https://cdn.openai.com/papers/dall-e-3.pdf), OpenAI, 2023.
8. McKinzie et al., [MM1: Methods, Analysis & Insights from Multimodal LLM Pre-training](https://arxiv.org/abs/2403.09611), arXiv:2403.09611, 2024.
9. Laurençon et al., [OBELICS: An Open Web-Scale Filtered Dataset of Interleaved Image-Text Documents](https://arxiv.org/abs/2306.16527), arXiv:2306.16527, 2023.
10. Chen et al., [ShareGPT4V: Improving Large Multi-Modal Models with Better Captions](https://arxiv.org/abs/2311.12793), arXiv:2311.12793, 2024.
