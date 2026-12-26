---
title: "What VLM Attention Maps Can Explain: From Heatmaps to Causal Attribution"
description: "Separate attention observation, attribution propagation, and causal ablation; account for visual-token competition, attention sinks, and head specialization; and run an auditable VLM explanation protocol."
date: 2026-12-26T07:09:00Z
lang: en
translationKey: vlm-attention-attribution-and-causal-interpretability
tags: [Vision-Language Models, Interpretability, Attention, Causal Attribution, Mechanistic Interpretability]
---

## 1. What a Heatmap Answers—and Does Not

A heatmap over a product photo glows on a bright background strip while the question asks about a tiny input-voltage label. Swap layer or head and the glow moves to the label. Both pictures can be real; neither explains the answer.

Separate four claims: **observation** (where softmax mass falls for a layer, head, and token), **attribution** (score spread back by a gradient, propagation, or aggregation rule), **causal dependence** (whether intervening on a region, edge, or activation changes the answer), and **mechanism explanation** (whether computation used that evidence describably). Heatmaps are observations—hypotheses, not proof. Below: from the NLP debate to a VLM audit; hallucination evaluation, sparse autoencoders, and attention efficiency stay out of scope.

## 2. Lessons from NLP: Attention Weights Are Not Explanations

Attention softmaxes query–key scores and sums value vectors. Weights say how much is read, but outputs pass through projections, residuals, feed-forward layers, and later blocks; high weight does not mean the final score is sensitive, let alone that computation depends on it.

Jain and Wallace's "Attention is not Explanation" [1] tests both. On a sentiment-analysis BiLSTM, a negative movie review can use attention over entirely different words with nearly the same prediction (0.01); its Kendall correlation with gradient importance is only $\tau_g=0.29$, and permuting attention entries changes the output by a median of 0.006. Attention often disagrees with gradients and admits prediction-equivalent counterfactuals; still, gradients are not causal truth and the experiments are RNN-era. Trust is conditional, not absent.

Serrano and Smith [2] manipulate attention in trained text classifiers: higher weights sometimes matter, but gradient rankings often predict effects better; attention is noisy, not a guarantee.

Wiegreffe and Pinter's "Attention is not not Explanation" [3] argue the debate hinges on defining explanation. Four tests—uniform baseline, seed variance calibration, a frozen-weight diagnostic network, adversarial training—show plausible adversarial distributions fare poorly on simple diagnostics. Declare the object, then design the counterfactual; soft image tokens do not change the logic.

## 3. Cross-Layer Aggregation and Relevance Propagation

Single-layer, single-head views ignore mixing and residuals. Abnar and Zuidema [4] propose two post hoc methods. Attention rollout adds identity for residuals, renormalizes, and multiplies across layers:

$$
\tilde A_\ell=0.5A_\ell+0.5I,\qquad
R=\tilde A_L\tilde A_{L-1}\cdots\tilde A_1.
$$

Attention flow treats attention as a capacity network and estimates input flow by maximum flow. On a 6-layer, 8-head, width-128 verb-number Transformer with 2,000 test examples, layer-6 Spearman correlation with blank-out importance is 0.29±0.39 for raw attention, 0.71±0.24 for rollout, and 0.70±0.22 for flow (Table 1). Residuals help, but both treat attention as transfer proportion, omit feed-forward nonlinearities, and average heads—washing out VLM specialization. Agreement with a reference score is not causality.

Chefer et al. [5] propagate relevance: Deep Taylor Decomposition supplies local relevance, which crosses attention layers and skip connections with total relevance conserved. On ViT-base, they report 61.95 mIoU and 79.70 pixel accuracy on ImageNet-Segmentation (4,276 images, 445 classes) versus 46.37 mIoU for raw attention (Table 2). The idea extends to bimodal and encoder-decoder models [6]; AttnLRP [8] adds attention-layer LRP rules, attributes inputs and latents at about one backward pass, and reports gains on LLaMA 2, Mixtral 8x7B, Flan-T5, and vision Transformers.

Integrated Gradients [7] integrates gradients from a baseline to the input, motivated by sensitivity and implementation invariance, but depends on baseline and path. Gradients, IG, and LRP report local sensitivity or rule-based relevance, not natural reliance; attribution needs intervention to become causal.

## 4. Four Structural Confounds in VLMs

**Text–image token competition.** Inputs mix system and role tokens, hundreds of visual tokens, user text, and generated history; every query softmaxes over all visible keys, so a low visual share may reflect text competition, not "the model did not look."

**Visual-token dilution and coordinate shifts.** High or dynamic resolution yields many visual tokens while a small label occupies a few; normalizing by area, top-k fraction, or softmax mass changes scores. Spatial merging or cropping breaks token-to-pixel mapping, and an average heatmap mistakes area and token count for importance.

**Attention sinks.** Kang et al. [11] find LMMs consistently give high attention to text-irrelevant visual tokens, driven by massive activations in a few hidden dimensions like language-model sinks. On LLaVA-1.5-7B, removing them barely affects quality despite high attention; the brightest spot may be a structural absorber.

**Head and layer specialization.** Kang et al. [9] find average text-to-image attention in frozen LVLMs is sparse and noisy, yet a few localization heads stably locate text-referred regions; in LLaVA-1.5-7B, layer-14 heads localize clearly, and three heads suffice for a training-free framework close to fine-tuned methods. Kim et al. [10] apply head attribution to image-to-text flow by ablating head groups and regressing the logit. Across ten LVLMs on 200 correct single-object COCO examples, $R^2>0.77$ and Pearson correlation exceeds 0.88. Attribution coefficients do not correlate significantly with image attention weights; early LLaVA heads have high attention but little importance, while mid-to-late heads matter more. At token level, question semantics reach role tokens and the final colon before image information enters, which also sits in background tokens; many high-attention tokens are unnecessary. Attention is neither head importance nor token necessity; completeness needs more heads than faithfulness, and redundancy grows with scale.

Safety behavior is similarly sparse: Zheng et al. [13] find first-token activations distinguish malicious prompts via sparse safety heads; ablating them raises attack success while utility stays intact. Localization heads may overlap safety mechanisms, so ablating or rewriting one needs safety checks.

Attention lenses also diagnose hallucination: real object tokens get higher attention than hallucinated ones in middle layers [12]; benchmarks stay out of scope.

## 5. Method Families and Hidden Assumptions

Causal strength is relative to a fixed model and prompt.

| Method | Computes | Extra cost | Causal strength | Assumption | Failure |
| --- | --- | --- | --- | --- | --- |
| Raw attention | Head/layer weights | ~0 | None | Weight share = contribution | Sinks, averaging, competition |
| Rollout / flow | Cross-layer paths | Low–medium | Weak | Linear token identity | Ignores MLP/nonlinearity |
| Gradients / IG | Input sensitivity | Backprop(s)/target | Medium | Local linearity, baseline | Saturation, noise, baseline |
| LRP / Chefer / AttnLRP | Conserved relevance | ~1 backprop | Medium–high | Rule fits graph | Rule/implementation differences |
| Deletion / insertion | Score curve | K forwards | Medium | Mask removes only evidence | OOD, baseline, granularity |
| Ablation/knockout/patching | Output change | K forwards/site | High (setting) | Only intended path cut | Redundancy, OOD, dose |

Interventions differ. Pixel masks create unnatural patches and can push models out of distribution; token-embedding replacement still shifts inputs but matches internals more closely; attention knockout zeros one edge and renormalizes, while residuals, other heads, or feed-forward paths can still carry information; activation patching asks whether a pathway carries information, not whether the model used the label.

With target answer $y^*$, region $R$, and baseline-replaced input $x_{R\leftarrow\varnothing}$:

$$
\Delta_R=\log p(y^*\mid x)-\log p(y^*\mid x_{R\leftarrow\varnothing}).
$$

Large $\Delta_R$ supports necessity under the current prompt; $\Delta_R\approx0$ does not prove irrelevance, since regions may compensate, masks may fail to remove information, or the site may be wrong. Knockout instead zeros and renormalizes:

$$
\tilde\alpha^{\ell,h}_{t,i}=\frac{\alpha'^{\ell,h}_{t,i}}{\sum_j\alpha'^{\ell,h}_{t,j}},\qquad
\alpha'^{\ell,h}_{t,i}=0\ (i\in R).
$$

Learned methods amortize ablation. AT2 [14] treats per-head attention weights as features, training a predictor from ablation signals that approaches many ablations at lower cost. vStream [15] targets thinking models: DINOv3 clusters image tokens into semantic regions, cross-layer cross-head attention features feed a linear estimator predicting each region's ablation effect on the current reasoning span, streamed during generation; across four thinking models and five task families, authors report ranking agreement close to the strongest baselines, $R^2=0.65$, and up to ~117× speedup over gradients. It remains a proxy inheriting target and partition. Explanation shifts from final answers to which evidence each reasoning span uses. "I see 24V on the label" is generated text, not evidence; span-level attribution can expose drops in visual dependence or continuation from priors, but span boundaries, lag, and long-sequence cost need checks.

## 6. Faithfulness and Localization Metrics

Deletion and insertion curves [16] mask or add regions from highest to lowest attribution and integrate the target-score curve; pointing checks whether the peak falls in an annotated region, or uses mIoU against masks. All depend on mask baseline, granularity, and target score. Masked images are unnatural, so drops can reflect OOD artifacts; pointing suffers from large targets and ambiguous boundaries. ROAR [17] retrains after feature removal to reduce shift; on several large image classification datasets, many popular methods were no better than random importance—but it evaluates a retrained model, not prompt-based VLMs.

Log-probability drop and Top-k Drop are closer to causal: how much does target probability fall after masking top-attributed regions, or does the answer flip? They still depend on tokenization, paraphrases, masks, and regions; a drop may just mean the model can no longer parse the image-text format. Matched controls—equal area, equal attention mass, semantically similar non-target regions—are necessary.

Rank correlations compare attention with gradients or human gaze, but ties compress coefficients, and neither is mechanistic ground truth. Localization accuracy, steep deletion curves, and high correlation only show agreement with an external standard, not natural use. Open-ended answers need pre-specified scoring rules so fluent rationales are not taken for correctness (see [Rubrics: Making Open-Ended Evaluation an Auditable Training Signal](/en/posts/rubrics-for-evaluation-and-training/)).

## 7. A Complete Constructed Case: Bright Background, Small Label

This case is constructed; all values are invented, not measured on any real model or product. A product-image QA model has 24 layers and 28 heads; a 1024×1024 image becomes a 16×16 grid of 256 visual tokens. A bright strip covers ~40%, the device is centered, and a 2×2-patch (4-token) label lower right reads "INPUT 24V." Asked "What input voltage is marked on the device? Answer with the number only," the baseline outputs "24 V" (p 0.64) and "220 V" (p 0.21); attention is read at the last query token, and region shares use softmax mass over the 256 visual tokens.

| Signal/intervention | Bright bg | Small label | Key reading (constructed) | Interpretation |
| --- | ---: | ---: | --- | --- |
| Raw attention (layer/head avg) | 46% | 9% | Peak in background; head H_A puts 38% on label | Background; per-head candidate |
| Attention rollout | 31% | 14% | Background first | Area and residuals |
| Gradient / IG (target "24") | 21% | 38% | Label is 38% of top 5% tokens | Label; baseline-sensitive |
| Mask label (4 token embeddings) | — | — | p("24 V") 0.64→0.10; Δlog p 1.86; flip 76% | Label necessary |
| Mask equal-area top-attention background | — | — | p("24 V") 0.62; Δlog p 0.03; flip 2% | High attention not causal |
| Mask equal-mass background (~9%) | — | — | p("24 V") 0.59; Δlog p 0.08; flip 4% | Gap at equal mass |
| Knock out H_A label attention | — | — | p("24 V") 0.41; Δlog p 0.45; flip 10% | Partial path |
| Knock out H_A + H_B | — | — | p("24 V") 0.19; Δlog p 1.21; flip 56% | Single-head low |
| Label → "48V" | — | — | "48 V", p 0.61 | Tracks content |
| Background → gray | — | — | "24 V", p 0.63 | Not necessary |

Raw attention is cheapest but favors background; only a per-head view reveals H_A, and the same background patch draws high weight from several heads across 40 questions—a sink candidate. Rollout is smoother but residuals and averaging still favor background. Gradients and IG rank the label first but report local sensitivity: change baseline or steps and the ranking moves. Replacing 4 label tokens drops "24 V" log-probability by 1.86 nats, while equal-area or equal-mass background changes little; masking the label flips the answer to "220 V" as the prior takes over. One head knockout drops only 0.45 nats; two drop 1.21 nats, approaching part of the input-mask effect, showing distributed flow and underestimation, consistent with completeness in [10]. Pixel masking, token replacement, and two-head knockout give about 1.96, 1.86, and 1.21 nats—same direction, different magnitude.

Behavioral tests add semantics: with no image or a masked label, the model answers "220 V"; asked to read the label verbatim, it outputs "INPUT 24V" (p 0.79). With the table's edits, label content is the main visual basis, not background, and the model can read the label. On a wrong small-label answer, the same combination distinguishes "did not see," "saw wrong," and "saw but did not use."

## 8. An Audit Protocol

The audit has seven steps:

1. **Freeze the claim.** Record model/weight version, precision, preprocessing, prompt, decoding parameters, seeds; state object (answer token/span, region/attribute) and claim type (necessity, sufficiency, mechanism); pre-specify success criteria and scoring.
2. **Align coordinates and granularity.** Confirm visual-token, patch, and pixel mapping under dynamic resolution and cropping; fix region units, top-k thresholds, and normalization.
3. **Observation layer.** Record attention per layer and head with cross-head spread and candidate heads; add two independent signals (rollout/flow, gradient/IG, LRP); flag invariant sink and text-dependent localization candidates.
4. **Causal layer.** Use at least two interventions: input-level ablation (pixel masks, token-embedding replacement) and pathway-level intervention (attention knockout, activation patching); include equal-area, equal-attention-mass, matched non-target and random regions plus dose-response; report log-probability drops, flip rates, and quality guardrails.
5. **Behavioral layer.** Edit task-relevant content (label values, chart numbers, units) and irrelevant appearance (background, brightness), with paraphrases, no-image or masked-image priors, direct reading, and forced choice; answers should follow relevant evidence and stay stable under irrelevant changes.
6. **Robustness and statistics.** Repeat across prompts, styles, and resolutions; test another model family; cluster confidence intervals by sample, report multiple comparisons, failures, and counterexamples; confirm on a held-out set.
7. **Record and review.** Save attention export settings, mask scripts, doses, raw logits, and seeds; write conclusions as "under this model, prompt, layer, and dose, masking R reduces target probability by Δ," not "the model understood R."

For thinking models, bind attribution to reasoning spans and check consistency; model narratives are just text to be tested.

## 9. Engineering Choices: Cost and Tiered Audits

Raw attention adds almost no forward cost, but storing matrices for every layer, head, and step consumes memory, and long thinking traces amplify this; usually only candidate heads or aggregated region scores are cached. KV caching and attention arithmetic are separate; see [Attention Resource Tradeoffs](/en/posts/attention-resource-tradeoffs/).

Backward methods charge per target token or span: one backprop for gradients, multiple steps for IG, roughly one for LRP/AttnLRP, so per-span backprops on long traces exceed budgets. Ablation costs one forward per region; exhaustive sweeps are most faithful and most expensive. Knockout and patching are lighter but answer only pathway questions. Learned amortization moves ablation into training and makes inference nearly free for streaming or screening; the price is proxy error, so spot-check predicted against true effects on held-out samples and retrain when model, encoder, or prompt changes.

A practical pipeline has three tiers: online screening with raw attention, rollout, and candidate heads; offline input ablation and knockout on suspicious samples; activation patching plus sparse autoencoders on recurring failure clusters (see [Sparse Autoencoders and Causal Features](/en/posts/sparse-autoencoders-and-causal-features/)). When showing heatmaps, state layer, head, token, normalization, and cross-head variance; call them observations, not "model basis."

## 10. Limits and Conclusion

Every method has limits. Intervention results hold only for the tested model, prompt, layer, region, dose, and mask baseline; change prompt or resolution and effects can shift. Redundancy undercuts single-head and single-region ablation, and completeness is harder than faithfulness; learned attribution is a proxy for a chosen target. Attention is one channel: feed-forward layers, residuals, encoder, and projector can retain or restore information, and label semantics may already live in visual tokens. Safety mechanisms may overlap localization heads, so audits need safety guardrails. Gaze, pointing annotations, and gradients are not ultimate ground truth; reported numbers apply only to each paper's setting, and none were reproduced here.

Explanation is a layered, falsifiable claim: a heatmap says where weight falls; rollout and propagation say how information might flow; ablation says whether masking changes the answer; behavioral tests say whether the answer tracks relevant content; held-out samples bound conclusions. Attention maps explain attention allocation and point to causal and behavioral tests; they cannot alone show understanding. For representation geometry, continue with [JEPA and Cross-Modal Representation](/en/posts/platonic-representation-jepa/); for auditable criteria on open-ended answers, read [Rubrics and Auditable Evaluation](/en/posts/rubrics-for-evaluation-and-training/).

## References

1. Jain & Wallace, [Attention is not Explanation](https://arxiv.org/abs/1902.10186), 2019.
2. Serrano & Smith, [Is Attention Interpretable?](https://arxiv.org/abs/1906.03731), 2019.
3. Wiegreffe & Pinter, [Attention is not not Explanation](https://arxiv.org/abs/1908.04626), 2019.
4. Abnar & Zuidema, [Quantifying Attention Flow in Transformers](https://arxiv.org/abs/2005.00928), 2020.
5. Chefer, Gur & Wolf, [Transformer Interpretability Beyond Attention Visualization](https://arxiv.org/abs/2012.09838), 2021.
6. Chefer, Gur & Wolf, [Generic Attention-model Explainability for Interpreting Bi-Modal and Encoder-Decoder Transformers](https://arxiv.org/abs/2103.15679), 2021.
7. Sundararajan, Taly & Yan, [Axiomatic Attribution for Deep Networks](https://arxiv.org/abs/1703.01365), 2017.
8. Achtibat et al., [AttnLRP: Attention-Aware Layer-Wise Relevance Propagation for Transformers](https://arxiv.org/abs/2402.05602), 2024.
9. Kang et al., [Your Large Vision-Language Model Only Needs A Few Attention Heads For Visual Grounding](https://arxiv.org/abs/2503.06287), 2025.
10. Kim et al., [Interpreting Attention Heads for Image-to-Text Information Flow in Large Vision-Language Models](https://arxiv.org/abs/2509.17588), 2025.
11. Kang et al., [See What You Are Told: Visual Attention Sink in Large Multimodal Models](https://arxiv.org/abs/2503.03321), 2025.
12. Jiang et al., [Devils in Middle Layers of Large Vision-Language Models: Interpreting, Detecting and Mitigating Object Hallucinations via Attention Lens](https://arxiv.org/abs/2411.16724), 2024 (v3 2025).
13. Zheng et al., [Spot Risks Before Speaking! Unraveling Safety Attention Heads in Large Vision-Language Models](https://arxiv.org/abs/2501.02029), 2025.
14. Cohen-Wang, Chuang & Madry, [Learning to Attribute with Attention](https://arxiv.org/abs/2504.13752), 2025.
15. Kang et al., [Real-Time Visual Attribution Streaming in Thinking Model](https://arxiv.org/abs/2604.16587), 2026.
16. Petsiuk, Das & Saenko, [RISE: Randomized Input Sampling for Explanation of Black-box Models](https://arxiv.org/abs/1806.07421), 2018.
17. Hooker et al., [A Benchmark for Interpretability Methods in Deep Neural Networks](https://arxiv.org/abs/1806.10758), 2019.

All paper numbers are author-reported; Section 7's case and values are an independently constructed teaching example, not from those papers and not experimentally run.
