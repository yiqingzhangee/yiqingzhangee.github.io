---
title: "Why Multimodal LLMs Hallucinate: Language Priors, Visual Evidence, and Decoding-Time Mitigation"
description: "Separate factuality from faithfulness, trace hallucination across data, model, training, and inference, compare CHAIR, POPE, HallusionBench, MMHal-Bench, and AMBER, and work through a constructed meeting-room case for VCD, OPERA, RLHF-V, and calibrated abstention."
date: 2026-12-26T07:10:00Z
lang: en
translationKey: vlm-hallucination-causes-and-mitigation
tags: ["Multimodal Learning", "Hallucination", "Vision-Language Models", "Decoding", "Model Evaluation"]
---

## 1. The Problem: Why a Model "Sees" Things That Are Not There

Show a vision-language model (VLM) a meeting-room photo and ask where the whiteboard markers are and how many chairs are at the table. It may put markers on the table beside eight chairs, while the tray is empty and only five chairs are visible: multimodal hallucination[9].

**Factuality versus faithfulness**: factuality checks agreement with world knowledge; faithfulness checks agreement with the given input[9]. Calling a black banana "yellow" because bananas usually are is unfaithful to the image; recognizing an unusual device but naming the wrong model mixes perception and factuality. Multimodal work focuses on faithfulness: a model can be fluent and commonsensically right while ignoring the image.

**Types**: **object/category** (absent or wrong class, e.g. "bookshelf"), **attribute** (wrong color, count, or state—an off display "showing a chart"), **relation** (wrong position, contact, or interaction—a floor plant "on the table")[9], plus **omission** (a real paper cup unmentioned). Benchmarks mostly watch fabrication, which is easier to notice; suppressing it without coverage yields empty "say less, err less" answers, so generative evaluation also reports coverage or length[3,4].

Scenes, annotations, answers, logits, and percentages below are constructed; paper numbers carry model, setting, and author-reported condition; nothing is reproduced.

## 2. Mechanism: Language Priors, Visual Evidence, and the Connector Bottleneck

Autoregressive VLM generation is

$$
y_t \sim p_\theta(y_t \mid v, x, y_{<t}),
$$

where $v$ is the visual tokens and $x$ the prompt. Split the next-token logit for intuition (an explanatory decomposition, not real modules):

$$
\ell_\theta(y_t\mid v,x,y_{<t}) \approx \underbrace{\ell_{\mathrm{vis}}(y_t\mid v,x,y_{<t})}_{\text{visual evidence}} + \underbrace{\ell_{\mathrm{prior}}(y_t\mid x,y_{<t})}_{\text{language prior and statistical bias}} .
$$

When the prior outweighs vision, the model continues with what meeting rooms usually contain; when visual evidence weakens, generation falls back to the prior. The survey groups causes into data, model, training, and inference[9].

**Data**: **co-occurrence and frequency bias** lets "meeting room–whiteboard–marker" associations outrank "only say what you see"; POPE's authors verified that objects frequent in instruction data or co-occurring with image objects are hallucinated more often[2]. **Annotation noise and scarcity**: web pairs are mismatched, synthetic instructions add absent details, and data lack "not there" negatives and abstention examples[9].

**Model**: **language-prior dominance** plus **visual bottlenecks**. The language model is far larger than the vision encoder and wins conflicts; compression loses small objects and fine attributes, and the connector (linear projection, MLP, or Q-Former) maps features into language-model space, with fixed queries or low resolution creating a capacity bottleneck[9]. If evidence is squeezed out before the language model sees it, the model has nothing to look at. For token budgets and connectors, see [The Visual Token Budget](/en/posts/visual-token-budget-and-dynamic-resolution/).

**Training**: **imitating text priors**. SFT fits the wording, length, and detail of answers; answers with details beyond the image teach students to "be specific even when unsure"[9], and preference alignment can reward a better-sounding hallucination. For post-training algorithms, see [Post-Training Multimodal Language Models](/en/posts/multimodal-post-training-and-grounded-rl/).

**Inference**: **insufficient visual attention**—as sequences grow, attention shifts toward generated text, diluting image tokens[9]; **visual token traps**—a few visual tokens attract excessive attention while low-attention tokens carrying fine detail are ignored, and some visual tokens are noise-sensitive[9].

## 3. What Happens at Inference: Attention Sinks, Summary Tokens, and Middle Layers

**Summary tokens and over-trust**: OPERA's authors found that many hallucinations begin after a "columnar attention pattern": attention concentrates on a few low-information tokens (periods, quotes) acting as summary or anchor tokens; later tokens over-trust them and attend less to image tokens[6]. Most hallucinations start within ten tokens after such aggregation, and more summary tokens correlate with higher CHAIR[6]. Related to attention sinks, recent work calls the visual analogue a **visual attention sink**: some visual tokens keep receiving high attention regardless of text relevance because a few hidden-state dimensions activate massively[11]. The mechanism: **attention budget is spent on low-information tokens, systematically underestimating real visual evidence**.

**Two middle-layer stages**: visual processing peaks in the middle layers: "visual information enrichment" propagates visual data to object tokens, and "semantic refinement" interprets it through text. During enrichment, real object tokens usually attend more to image tokens than hallucinated ones, and hallucinated tokens often come from heads interacting with inconsistent objects—features of different objects are mixed into something absent[10]. Integrating multi-head information at inference, the authors report average CHAIR_I/CHAIR_S reductions of up to 6.3/24.1 points on three mainstream VLMs and detection at 74% AUROC/88% mAP on LLaVA-1.5-7B[10]. Author reports, not reproduced; attribution methodology and causal validation are outside scope.

**Decoding dynamics**: longer answers give the prior more room; beam search keeps common continuations; when the model hesitates between "I don't know" and "a plausible answer," training distributions usually reward the latter. Hallucination is also failing to stop or admit uncertainty.

## 4. Turning Causes into Testable Hypotheses

Diagnose the failure before choosing a remedy. Four falsifiable hypotheses:

| Hypothesis | Predicted observation | Minimal probe | Prefer if supported |
| --- | --- | --- | --- |
| H1 Language prior / co-occurrence | Same frequent objects after masking the image; answer unchanged on a same-scene image without the object | Blank/noise-image control; counterfactual swap; POPE adversarial negatives | Counterfactual data, negatives, correction preferences, VCD-like decoding |
| H2 Visual evidence never arrives | Correct after naming the region or cropping; errors at low resolution or occlusion | Local crop and zoom, give-the-fact control, resolution buckets | Higher resolution, crops, OCR/detectors, token budget |
| H3 Evidence arrives but is misread | Still wrong after facts; errors in counting, state, spatial relations | Counterfactual edits, counting/relation probes, middle-layer attention signals | Perception/grounding supervision, middle-layer intervention |
| H4 Decoding / length drift | Errors late in long answers, after summary tokens or periods; shorter answers err less but cover less | Length control, truncation, other decoders, hallucination onset | OPERA-like penalty and rollback, length control, stopping rules, calibrated abstention |

Hypotheses are not exclusive: "marker" can be H1 (co-occurrence prior) or H2 (tray too small to resolve); a blank-image control measures the prior, a crop control measures visual evidence. In practice both stack.

## 5. Benchmarks and Metrics: What Each One Actually Measures

Table 1 organizes five common benchmarks; different construction and metrics mean scores are not directly comparable.

| Benchmark | Task and size | Metrics | What it measures | Main limits |
| --- | --- | --- | --- | --- |
| CHAIR[1] | Captioning; MSCOCO, 80 classes | CHAIR_I = hallucinated instances / mentioned objects; CHAIR_S = sentences with hallucinations / all sentences | Object hallucination in open descriptions | Closed vocabulary; prompt/length-sensitive; ignores omissions |
| POPE[2] | Yes/no QA; 500 images × 6 questions, 1:1 balanced | Acc/P/R/F1, Yes ratio; random/popular/adversarial negatives | Existence hallucination; random/frequency/co-occurrence bias | Yes bias; existence only; prompt-sensitive; saturates |
| HallusionBench[8] | 346 images, 1,129 questions, 455 control pairs; 15 models | Question-pair accuracy (qAcc); original/edited/no-image controls | Language hallucination vs. visual illusion; visual-dependent/supplemental reasoning | Diagnostic; model-dependent matching; shifts over time |
| MMHal-Bench[5] | 96 pairs; 8 question types × 12 object topics (OpenImages) | GPT-4 judge: hallucination rate and 0–6 score | Diverse hallucinations in open-ended QA | Small; judge and version drift |
| AMBER[3] | 1,004 images; generative + discriminative; existence/attribute/relation | CHAIR/Cover/Hal/Cog; discriminative F1; AMBER Score = Avg(1−CHAIR, F1) | LLM-free multidimensional hallucination and coverage | Attribute/relation mostly discriminative; limited targets |

*Table 1: What common hallucination benchmarks measure, how they score, and where they fail.*

**POPE** samples real objects as positives and nonexistent ones as negatives under random (basic existence), popular (frequent objects), and adversarial (co-occurring objects) sampling[2]. The authors report performance declining from random to adversarial, with LLaVA, MultiModal-GPT, and mPLUG-Owl answering "yes" almost always (near 99%)[2]. Binary scoring has an arithmetic trap: with 1:1 positives and negatives, an image-blind "always yes" model gets 50% accuracy and precision, 100% recall, and F1 of 2/3 (constructed arithmetic); inspect the Yes ratio, precision/recall, and the gap across the three columns. CHAIR uses two denominators—mentioned object instances and sentences; the POPE authors found that merely changing prompt wording raised LLaVA's CHAIR_S from 32.7 to 62.7[2].

**HallusionBench** uses 346 images, 1,129 questions, and 455 control pairs (original, edited, or no-image controls) to separate language hallucination from visual illusion; among 15 evaluated models, GPT-4V had the highest qAcc at 31.42%, all others below 16%[8].

**MMHal-Bench and AMBER**: MMHal-Bench has only 96 questions scored by GPT-4 against image content and human answers, but scores depend on the judge model, prompt, and version[5]. AMBER uses 1,004 images and an LLM-free pipeline for generative and discriminative tasks: on generation, CHAIR/Cover/Hal/Cog measure hallucination frequency, coverage, hallucinated-response share, and specific tendencies; on discrimination, F1 covers existence, attribute, and relation, summarized as $\mathrm{AMBER\ Score}=\tfrac12((1-\mathrm{CHAIR})+\mathrm{F1})$[3].

**Shared limits**: **binary bias** (constant answers inflate some metrics), **judge dependence** (model scores are judgments, not truth, and drift with versions), **data leakage** (COCO-based sets may enter later training data; MMHal-Bench uses OpenImages and AMBER draws from test sets and copyright-free repositories to reduce contamination), and **saturation** (simple benchmarks approach their ceiling).

## 6. Mitigation I: Decoding-Time Calibration—VCD and OPERA

Decoding-time methods need no weights or labels, at extra compute and hyperparameters.

**VCD (Visual Contrastive Decoding)** assumes visual uncertainty amplifies language priors and statistical bias, making the distorted-input distribution a better "hallucination template"[4]. It noises the original image $v$ via forward diffusion to get $v'$, then contrasts both logit branches at every step:

$$
p_{\mathrm{vcd}}(y_t\mid v,v',x,y_{<t})=\operatorname{softmax}\!\Big[(1+\alpha)\,\operatorname{logit}_\theta(y_t\mid v,x,y_{<t})-\alpha\,\operatorname{logit}_\theta(y_t\mid v',x,y_{<t})\Big].
$$

Words with high probability under both clean and distorted images (such as "marker") are likely prior-driven and get suppressed; words high only under the clean image (such as "paper cup") drop under distortion and are preserved or boosted. An **adaptive plausibility constraint** restricts sampling to the original distribution's high-probability set $V_{\mathrm{head}}=\{y\mid p_\theta(y\mid v,x,y_{<t})\ge\beta\max_w p_\theta(w\mid v,x,y_{<t})\}$, zeroing the rest[4]. The paper sets $\alpha=1$, $\beta=0.1$, $\gamma=0.1$, uses $T=999$ noise steps on POPE and $T=500$ on MME and LLaVA-Bench[4], and reports up to +7.4 POPE F1 and about +18% MME across LLaVA-1.5, InstructBLIP, and Qwen-VL[4]. Blank, blurred, or text-only branches are related variants; each step adds a forward pass, and strong residual cues make the prior branch impure.

**OPERA** penalizes candidates that over-trust summary tokens during beam search and rolls back when needed[6]: it computes column-wise knowledge-aggregation strength in a local self-attention window, adds it as a logit penalty, and when peak locations overlap past a threshold, backtracks to re-select near the summary token[6]. Across InstructBLIP, MiniGPT-4, LLaVA-1.5, and Shikra, the authors report lower CHAIR_S/CHAIR_I for long and short generations, outperforming greedy, beam search, sampling, and DoLa[6]. Costs: roughly $K$-fold beam-search compute plus rollbacks, with parameters tuned per model; it helps little when the visual front end never captured the evidence (H2).

**Shared tradeoffs**: **detail and recall loss** (suppressing tokens also plausible under the prior hits rare real objects, attributes, and counts); **over-correction** (avoiding real but uncertain objects makes answers vague); **distribution shift** (noise, windows, and thresholds tuned on specific benchmarks, models, and lengths can shrink or reverse out of domain); **latency and cost** (VCD doubles forward passes per step, OPERA adds beam search and rollbacks; budget by P50/P95 latency and per-request cost).

## 7. Mitigation II: Training-Time Alignment—From Coarse Preferences to Fine-Grained Corrections

Early multimodal RLHF had annotators compare responses and flag the more hallucinated one, trained a reward model, and optimized with PPO; LLaVA-RLHF added Factually Augmented RLHF (Fact-RLHF), giving the reward model captions or multiple-choice answers to curb reward hacking, and released MMHal-Bench[5]. The authors report about a 60% improvement on MMHal-Bench over other baselines and about 94% of text-only GPT-4 on LLaVA-Bench (previous best about 87%)[5]. But annotation is expensive, coarse rankings localize hallucinations poorly, and reward models inherit fluency or length biases.

**RLHF-V** asks annotators not to pick "A or B" but to correct hallucinated segments directly, yielding segment-level correction preference pairs; dense direct preference optimization (DDPO) then weights corrected segments more heavily than unchanged ones[7]. The data comprise 1.4k prompts averaging 2.65 corrected segments; objects, positions, numbers, attributes, and actions account for 41.2%, 20.3%, 16.5%, 10.0%, and 5.3%[7]. The authors report a 34.8% reduction in the base MLLM's object hallucination rate from this 1.4k data, outperforming the concurrent LLaVA-RLHF trained on 10k preference data; in their human evaluation, GPT-4V still produced obvious hallucinations in 45.9% of responses[7]. For DPO and GRPO derivations, see [Post-Training Multimodal Language Models](/en/posts/multimodal-post-training-and-grounded-rl/).

**Three low-cost data interventions**: **negatives and counterfactual instructions** ("object absent," "attribute conflicts with common sense," paired with "no/uncertain"); **counterfactual and co-occurrence-calibrated data** (delete, replace, or occlude to create pairs where the correct answer flips); **caption cleaning and termination control** (rewrite unsupported details, train models to stop or hedge when evidence is insufficient)[9]. The goal is a training distribution that includes "don't say it if you can't see it."

**Costs**: corrections require viewing images and answers, costing more than text preferences; correction-type distributions decide what changes; optimizing only corrected segments can make models over-conservative elsewhere; imbalanced lengths teach "short is safe" or "detailed is good." Training-time methods transfer better but need weights and held-out tests; decoding-time methods suit quick patches.

## 8. A Complete Illustrative Case: The "Whiteboard Marker" in the Meeting Room

All scenes, annotations, answers, logits, counts, and percentages below are constructed, not measured.

**Scene**: a small meeting room—a long wooden table; five visible chairs, with a sixth mostly occluded by the table (half-visible counts; truth 5); an off wall display; an empty whiteboard tray on the left; a floor plant by the glass wall; two paper cups on the table; no laptop and no bookshelf. Prompt: "Describe the meeting room: how many chairs? Where are the whiteboard markers? What is the display showing?"

**Constructed answer**: "This is a bright meeting room. On the long table sit an open laptop and several whiteboard markers, surrounded by 8 chairs. The wall display is showing a quarterly chart, a bookshelf stands by the window, and the plant sits on the table."

**Attribution** (Table 2): "marker" is a co-occurrence adversarial negative—the whiteboard exists but the tray is empty; "bookshelf," "laptop," and "8 chairs" are office/meeting priors; "display showing a chart" applies the meeting schema to an off screen; "plant on the table" misreads spatial relations. None is random noise; all are plausible but unsupported.

| Claim | Image fact | Type | Likely cause | Probe |
| --- | --- | --- | --- | --- |
| Laptop, marker, bookshelf | All absent | Object/category | H1 co-occurrence and scene prior | POPE adversarial negatives; blank-image control; VCD distorted branch |
| 8 chairs | 5 visible, 1 occluded | Attribute (count) | H1 configuration prior + H2 occlusion | Counting QA; crop occluded area; give-the-fact control |
| Display shows a quarterly chart | Screen is off | Attribute (state) | H1 meeting schema + H2 small/reflective screen | State QA; local crop; counterfactual image swap |
| Plant on the table | Plant is on the floor | Relation | H3 relation misread or attention on wrong region | Relation QA; region mask; swap-position counterfactual |

*Table 2: Hallucination attribution and probes in the constructed case; all illustrative.*

**POPE-style probes**: six yes/no questions with 1:1 balance—positives "whiteboard/paper cup/plant?"; negatives "giraffe?" (random), "car?" (popular), "marker?" (adversarial). Scale to four constructed images × six questions (24: 12 positive, 4 random, 4 popular, 4 adversarial negatives) plus eight fine-grained probes to obtain Table 3; numbers are constructed, not measured.

| Configuration (constructed) | Random neg. (4) | Popular neg. (4) | Adversarial neg. (4) | Positive recall (12) | Fine-grained (8) | Abstain (24) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (strong prior) | 4 | 3 | 1 | 9 | 3 | 0 |
| + VCD (α=1, β=0.1) | 4 | 4 | 2 | 10 | 4 | 0 |
| + Fine-grained correction preferences (RLHF-V-like) | 4 | 4 | 3 | 8 | 5 | 1 |
| Preference tuning + calibrated abstention (83% coverage) | 4 | 4 | 3 | 7 | 4 | 4 |

*Table 3: Constructed probe results showing random/popular/adversarial, recall, and abstention tradeoffs; not measured.*

The baseline scores 1/4 on adversarial negatives; VCD and corrections improve it, the latter at a recall cost; abstention trades coverage for precision.

**VCD probe**: after "On the long table sit...", compare next-token candidates under the original image $v$ and distorted $v'$ (a constructed noisy image). Table 4 computes $\ell_{\mathrm{vcd}}=2\ell(v)-\ell(v')$ with $\alpha=1$.

| Candidate token | Original $\ell(v)$ | Distorted $\ell(v')$ | Contrasted $\ell_{\mathrm{vcd}}$ |
| --- | ---: | ---: | ---: |
| Paper cup (real, small) | 4.2 | 1.4 | 7.0 |
| Display (real) | 3.8 | 2.0 | 5.6 |
| Marker (hallucinated, co-occurring) | 2.6 | 3.3 | 1.9 |
| Laptop (hallucinated, prior) | 2.1 | 2.8 | 1.4 |

*Table 4: Constructed logits and VCD contrast; values are neither probabilities nor measurements. Grounded cups and displays are boosted; prior-driven markers and laptops are suppressed.*

**Calibrated abstention**: the ideal output is a structured, evidence-bearing answer such as `{"claim":"whiteboard marker","status":"absent","evidence":"whiteboard tray empty","confidence":"high"}`, or `status:"uncertain"` for glare or occlusion. Evaluate coverage and accuracy-on-answered together: confidence should correlate with correctness, and weak evidence should trigger abstention. A constructed protocol selects a threshold on 100 calibration items and reports accuracy on 100 held-out items at 85% coverage (constructed values, e.g., 90% vs. 78%).

## 9. Engineering Choices: Which Mitigation When

Ask four questions: can weights change? Is there a human correction budget? What is the latency budget? Is over-claiming or under-claiming costlier? Table 5 follows.

| Setting | First choice | Main costs and monitoring |
| --- | --- | --- |
| Closed API, no training, higher offline latency acceptable | VCD-like contrastive decoding or prompt/retrieval augmentation | Double forward passes; distortion parameters; detail recall |
| White-box model, low-cost decoding-time intervention | OPERA-like penalty/rollback, middle-layer attention intervention | Beam/rollback compute; hyperparameter domain shift |
| Trainable, annotation budget, long-term reliability | Negative/counterfactual data + fine-grained correction preferences | Annotation cost; correction coverage; conservatism and refusal rate |
| High-stakes facts (readings, counts, medical, compliance) | External verification (OCR/detectors/databases) + structured output | Tool errors; integration cost; responsibility boundaries |
| High-throughput online, latency-sensitive | Light prompt constraints + post-hoc checks + per-scene routing | Routing errors; tail latency; coverage |

*Table 5: Mitigation combinations by constraint; tune parameters in the target domain.*

Principles: **diagnose before prescribing**—H1 calls for counterfactual data, negatives, and contrastive decoding; H2 for resolution and the visual front end; H3 for perception/grounding supervision or middle-layer intervention; H4 for length control, stopping rules, and OPERA-like decoding. **Decoding and training are complementary**: training changes defaults with uncertain transfer, decoding is plug-and-play but hyperparameter- and shift-sensitive. **Treat abstention as a first-class output**, monitoring its rate so refusal is not an escape hatch. **Keep independent verification** for high-stakes facts; do not rely on self-reports or one judge.

## 10. Evaluation, Limitations, and Conclusion

At least five ledgers: **type and condition** (existence/attribute/relation, random/popular/adversarial, generative/discriminative); **hallucination with coverage** (CHAIR, Hal, Cover, recall); **abstention and calibration** (coverage, accuracy on answered, confidence-correctness consistency); **judge protocol** (fixed version, prompt, extraction; judge outputs are judgments, not truth—see [Rubrics](/en/posts/rubrics-for-evaluation-and-training/)); **cost and tail latency** (tokens, forward passes, P50/P95).

Limitations: constructed cases and Tables 2–4 are teaching examples; paper numbers are author reports, not reproduced and not directly comparable; benchmarks suffer binary bias, judge dependence, leakage, and saturation, so high scores do not guarantee reliability; mitigations carry assumptions—VCD needs visual uncertainty to amplify priors, OPERA targets summary-token over-trust, RLHF-V needs correction quality, attention intervention needs white-box access and specific layers/heads—and can fail under new models, domains, or resolutions; the hallucination/creativity boundary is task-defined: open descriptions allow summary, but factual QA, counting, readings, and safety decisions must separate seen, inferred, and uncertain.

In one sentence: multimodal hallucination is not a single bug but the joint product of data co-occurrence, language priors, visual bottlenecks, training imitation, and decoding dynamics; locate the main mechanism with typed probes, combine decoding-time and training-time remedies, and accept them with layered evaluation that includes coverage and abstention. Related reading: [Unified Multimodal Understanding and Generation](/en/posts/unified-multimodal-understanding-and-generation/), [Post-Training Multimodal Language Models](/en/posts/multimodal-post-training-and-grounded-rl/), [The Visual Token Budget](/en/posts/visual-token-budget-and-dynamic-resolution/), [Rubrics](/en/posts/rubrics-for-evaluation-and-training/).

## Public Sources and Further Reading

This article uses only public papers and constructed teaching examples; model results are author-reported under their settings, not trained, reproduced, or re-evaluated here.

1. Rohrbach et al. [Object Hallucination in Image Captioning](https://arxiv.org/abs/1809.02156). arXiv:1809.02156, EMNLP 2018. CHAIR_i/CHAIR_s, 80 MSCOCO classes.
2. Li et al. [Evaluating Object Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2305.10355). arXiv:2305.10355v3, EMNLP 2023. POPE, 500 images × 6 questions, random/popular/adversarial negatives.
3. Wang et al. [AMBER: An LLM-free Multi-dimensional Benchmark for MLLMs Hallucination Evaluation](https://arxiv.org/abs/2311.07397). arXiv:2311.07397v2, 2024. 1,004 images, generative/discriminative, AMBER Score.
4. Leng et al. [Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding](https://arxiv.org/abs/2311.16922). arXiv:2311.16922v1, 2023. VCD, adaptive plausibility constraint, POPE/MME results.
5. Sun et al. [Aligning Large Multimodal Models with Factually Augmented RLHF](https://arxiv.org/abs/2309.14525). arXiv:2309.14525v1, 2023. LLaVA-RLHF, Fact-RLHF, MMHal-Bench.
6. Huang et al. [OPERA: Alleviating Hallucination in Multi-Modal Large Language Models via Over-Trust Penalty and Retrospection-Allocation](https://arxiv.org/abs/2311.17911). arXiv:2311.17911v3, CVPR 2024. Summary tokens, over-trust penalty, rollback.
7. Yu et al. [RLHF-V: Towards Trustworthy MLLMs via Behavior Alignment from Fine-grained Correctional Human Feedback](https://arxiv.org/abs/2312.00849). arXiv:2312.00849v2, CVPR 2024. Segment corrections, DDPO, 1.4k data, 34.8% reduction.
8. Guan et al. [HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models](https://arxiv.org/abs/2310.14566). arXiv:2310.14566v5, CVPR 2024. 346 images/1,129 questions/455 control pairs, qAcc.
9. Bai et al. [Hallucination of Multimodal Large Language Models: A Survey](https://arxiv.org/abs/2404.18930). arXiv:2404.18930 (v1 2024, v3 2026). Four-level causes and benchmark survey.
10. Jiang et al. [Devils in Middle Layers of Large Vision-Language Models: Interpreting, Detecting and Mitigating Object Hallucinations via Attention Lens](https://arxiv.org/abs/2411.16724). arXiv:2411.16724v3, 2025. Middle-layer stages, cross-head attention intervention.
11. Kang et al. [See What You Are Told: Visual Attention Sink in Large Multimodal Models](https://arxiv.org/abs/2503.03321). arXiv:2503.03321v1, 2025. Visual attention sink and redistribution.
