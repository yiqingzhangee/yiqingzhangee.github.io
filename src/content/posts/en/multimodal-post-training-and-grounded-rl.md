---
title: "Post-Training Multimodal Language Models: From SFT to Verifiable Rewards and Grounded RL"
description: "Why text post-training recipes do not transfer unchanged to vision-language models: perception bottlenecks, image-dependent preferences, verifiable grounding and counting rewards, reward hacking, and layered evaluation, illustrated with a shelf-audit case."
date: 2026-12-25T01:57:00Z
lang: en
translationKey: multimodal-post-training-and-grounded-rl
tags: [Multimodal, Post-Training, Reinforcement Learning, GRPO, Visual Grounding, Reward Design]
---

A text model optimizes $\pi_\theta(y\mid x)$ with the prompt given as discrete tokens. A vision-language model (VLM) optimizes $\pi_\theta(y\mid I,x)$: the image passes through a vision encoder and projector, becomes visual tokens, and enters the language model. Whether evidence survives, whether resolution and token budget suffice, and how coordinates are serialized all change what the model conditions on.

## 1. Why Text Post-Training Recipes Do Not Transfer Unchanged

The algorithms are derived in [From Supervised Learning to GRPO](/en/posts/reinforcement-learning-to-grpo/) and [DPO](/en/posts/dpo-from-kl-control-to-preference-loss/); here we ask which assumptions loosen with visual evidence. Evidence acquisition adds a layer: the model must see before it can reason, and a final-answer reward cannot distinguish the two. Verifiers need geometry and instances: boxes, counts, and explanations require IoU, matching, and visibility rules. Data is costlier and more shortcut-prone: box labels, synthetic images, rendered text, and near-duplicates shape the distribution. Rollouts cost more: each sampled answer carries visual tokens, and rewards may call a judge. Public results use different base models, data, and evaluations and are not directly comparable; teaching-case weights, IoUs, and scores are constructed, not experiments or reproductions.

## 2. Separate "Did Not See" from "Did Not Reason"

A wrong VLM answer can mean missing image evidence, failure to read visible evidence, or faulty reasoning after reading it; a final-answer reward mixes all three.

Perception-R1 offers a diagnostic.[7] The authors trained Qwen2-VL-7B-IT and Qwen2.5-VL-7B-IT on Geometry3K with an answer-only verifiable reward, then analyzed 50 and 25 error trajectories on MathVista and MathVerse: 72%/68% and 78%/76% of failures were attributed to multimodal perception errors. A McNemar test on 50 MathVista questions found no perception-related improvement at the 0.05 level. These numbers describe that setup and small manual sample, not all VLMs.

If reward depends only on the final answer, guessing from language priors, templates, or labels in the image earns the same reward; "looked and answered" and "did not look but guessed right" are indistinguishable in the gradient. Low resolution, compressed small objects, or occluded text deepen the confusion.

Diagnose first: mask the image and measure the accuracy drop; swap key evidence and see whether the answer follows; supply human-checked visual facts in the prompt and see whether accuracy jumps. If facts unlock the answer, fix data, resolution, or grounding supervision; if not, target reasoning.

## 3. SFT and LoRA Cold Start: Build an Explorable Visual Behavior

SFT on a VLM is still autoregressive negative log-likelihood:

$$
L_{\mathrm{SFT}}=-\mathbb E_{(I,x,y)\sim D}\sum_t\log\pi_\theta(y_t\mid I,x,y_{<t}).
$$

Supervise only assistant answers and the end token, not questions, image placeholders, or padding. Boxes, counts, and explanations are serialized as text tokens, so coordinate conventions are part of supervision. Qwen2.5-VL uses absolute coordinates based on input size; training, parsing, and evaluation must agree, or IoU is systematically wrong.[8]

SFT builds format, instruction following, and an explorable start. Vision-R1's authors report that GRPO from the base struggles to produce long, complex reasoning; they build about 200K multimodal chain-of-thought cold-start examples via "modality bridging," then run GRPO with Progressive Thinking Suppression Training (PTST) on about 10K math problems.[5] In their 7B ablation, direct GRPO averaged 50.7 (1,285 tokens); cold-start SFT alone averaged 44.5 (3,566 tokens); cold start plus GRPO reached 47.7; adding PTST reached 55.4 (2,057 tokens) on MathVista, MathVerse, and MM-Math. Cold start can induce overthinking; check length and correctness together.

MM-Eureka runs RL directly with rule rewards on about 15K human-verified multimodal math problems, plus online filtering and two-stage training.[3] R1-Onevision converts images into structured text, then applies SFT and GRPO; conversion omissions become a bottleneck.[4]

LoRA lowers cold-start cost, but placement matters more than rank. Updating only the language side or projector teaches format and phrasing without recovering information lost in a frozen vision tower or low resolution; Qwen2.5-VL freezes ViT.[8] If ablations point to small text, fine-grained categories, or localization, consider later vision-tower layers, resolution, or grounding data rather than more rank. See [LoRA](/en/posts/lora-low-rank-updates-and-capacity/).

## 4. Preference Optimization: Preferences Must Depend on the Image

DPO uses preference pairs $(x,y_w,y_l)$ under the same prompt; for a VLM the data becomes $(I,x,y_w,y_l)$. Annotators may prefer fluent, longer, or better-formatted answers over image-faithful ones; if $y_w$ invents an object while $y_l$ is terse and accurate, DPO learns that "hallucinating more elegantly" is good.

mDPO calls this the unconditional preference problem: the model ignores the image condition and learns only language-level preferences; the work adds image preference optimization and a positive reward anchor, reporting fewer hallucinations.[9]

Build data three ways: control length, tone, and format while changing one visual fact; create counterfactual image pairs where the same question gets two images differing only in key evidence (remove an object, change a number, occlude a region), so the correct answer should flip, and identical preferences indicate reliance on priors; keep rationales and provenance, avoid template shortcuts, and use human-corrected segments.

Do not judge only by DPO loss or win rate. Report image-swap consistency, length-controlled win rate, hallucination rate, and visual-fact accuracy; if win rate rises without image-swap consistency, the model may have learned a more agreeable style. Qwen2.5-VL applies DPO after SFT on image-text and pure-text data with ViT frozen;[8] this shows DPO fits a multimodal pipeline, not that preferences are image-conditioned. See [DPO](/en/posts/dpo-from-kl-control-to-preference-loss/).

## 5. Verifiable Rewards: Split "Correct" into Answer, Format, Grounding, and Count

Text RLVR uses answer correctness plus format correctness; a VLM needs both, but they are usually insufficient. A composite reward is

$$
R(I,x,y)=r_{\mathrm{gate}}(y)\cdot\left[\sum_{k}w_k r_k(I,x,y)\right],
$$

where $r_{\mathrm{gate}}=r_f$ is a format gate and $r_k$ checks answer, count, grounding, redundancy, and explanation.

Format $r_f$ checks parseability, fields, and count-box consistency; dense early but easily satisfied by a pretty shell around wrong content, so use it as a gate or small weight. Answer $r_a$ checks exact match, numeric value, or symbolic equivalence; extractor errors create false negatives. Guard against copying when the prompt or image text gives the answer.

Grounding $r_g$ matches predicted and ground-truth boxes one-to-one using

$$
\mathrm{IoU}(b,b^{\ast})=\frac{|b\cap b^{\ast}|}{|b\cup b^{\ast}|}.
$$

Match greedily by IoU or Hungarian; below $\tau$ (say 0.5) a box is unmatched, unmatched ground truth scores 0, and the reward averages over ground-truth boxes. Mean IoU alone rewards huge boxes or duplicates, so pair it with precision or redundancy.

Count $r_c$ uses exact match or relative error $\max(0,1-|\hat n-n^{\ast}|/n^{\ast})$; specify whether partial occlusion, reflections, and shadows count, and check count equals box count.

Redundancy $r_p$: VLM-R1 found native AP50/mAP rewards in open-vocabulary detection encourage many categories and duplicate boxes, because evaluation ignores absent categories; $s=\min(1,L_{gt}/L_{pred})$ penalizes redundancy and mitigated this hacking.[2]

Perception $r_v$: Perception-R1 extracts visual annotations from correct trajectories, uses a judge to check whether responses reflect them, scores hit rate, and adds a repetition penalty.[7] It encourages looking, but the judge can err and costs more.

Explanation $r_e$: rules check whether the response mentions image count, label count, discrepancy direction, and a visual cause; semantics go to a judge or human. Cap length and audit "right rationale, wrong conclusion" cases.

| Reward | Verification | Likely exploit | Guard |
| --- | --- | --- | --- |
| Format and answer $r_f,r_a$ | Parse, fields, count-box consistency; exact/numeric/symbolic check | Format hides errors; copy prompt or label | Gate; text control and counterfactual samples |
| Grounding $r_g$ | One-to-one matching + IoU | Huge boxes, duplicates, misses | Match threshold, precision or redundancy term |
| Count $r_c$ | Exact match or relative error | Count-box mismatch; copy the label | Count-box consistency |
| Redundancy $r_p$ | Precision, F1, or $L_{gt}/L_{pred}$ | Over-conservatism causes misses | Read with recall and grounding |
| Perception and explanation $r_v,r_e$ | Visual annotations + judge/rules/human | Judge error, boilerplate, length inflation | Human calibration, length cap, repetition penalty |

*Table 1: Reward components, verification, and common exploits.*

## 6. Complete Teaching Case: Counting, Grounding, and Explaining a Shelf Discrepancy

A fictional shelf audit: the prompt says "6 items," five are visible with one empty slot; the model outputs a box per item, the count, a discrepancy flag, and a reason. Visibility rule: "at least half visible and identifiable counts; reflections, shadows, and price tags do not; fully hidden items do not count." The label count is in the prompt, not OCR, testing whether the model counts from the image; train and evaluate with correct and wrong labels.

Let ground truth be 5, boxes $G$, predictions $P$. Six terms use teaching weights $(w_f,w_c,w_d,w_g,w_p,w_e)=(0.05,0.25,0.15,0.30,0.15,0.10)$: $r_c$ exact count, $r_d$ correct discrepancy flag, $r_g$ mean IoU over ground-truth boxes (unmatched = 0), $r_p$ matching precision $|M|/|P|$, $r_e$ explanation with right counts, direction, and visual cause, $r_f$ parseable JSON with count equal to box count. All numbers are constructed, not experiments or recommended hyperparameters.

| Response | Count / discrepancy | Grounding and redundancy | Explanation | Teaching reward | Diagnosis |
| --- | --- | --- | --- | ---: | --- |
| R1 | 5, yes | 5/5 matched, mean IoU 0.80, precision 1.00 | Notes one missing and the empty slot | 0.94 | All components good |
| R2 | 6, no | Only 5 boxes, mean IoU 0.80, precision 1.00 | Says all 6 are present | 0.00 (0.39 before gate) | Copies label; count contradicts boxes, $r_f=0$; format gate zeroes total |
| R3 | 8, yes | 5 matched + 3 duplicate/shadow boxes, mean IoU 0.80, precision 0.625 | Says there are extra items | 0.534 | Discrepancy direction right by luck; count and precision poor |
| R4 | 5, yes | 4 matched + 1 empty-slot box, mean IoU 0.66, precision 0.80 | Notes one missing | 0.868 | Count and discrepancy right; wrong grounding still scores high |

*Table 2: Component scores and diagnoses for the teaching rollouts; all numbers are constructed.*

R2 copies the label: it says 6 without looking, but count contradicts boxes, so $r_f=0$ makes the format gate zero the total; even before the gate, the count term is zero. R3 floods boxes: extras cover ground truth while count and precision worsen; an IoU- or recall-only reward might score it well. R4 is worse: count, discrepancy, and explanation are right, and composite reward reaches 0.868, yet one box lands on the empty slot and one item is missed. If grounding is a hard requirement, gate on "all ground-truth boxes matched and no extras," or raise $r_g$ and $r_p$; otherwise the model learns "count and explain correctly, draw boxes carelessly." Other failures—label leakage, duplicates, shadows or empty slots as items, boilerplate—each need a checkable component.

## 7. Group-Relative RL: Multimodal Variants and Engineering Constraints

The GRPO formula is derived in [From Supervised Learning to GRPO](/en/posts/reinforcement-learning-to-grpo/); here we cover what changes with images.

Rollout cost: sampling $G$ answers per image generates text and carries visual tokens; a judge or matcher adds cost. Report images, samples, tokens, judge calls, and GPU hours, not update steps alone.

Group variance: binary rewards create all-correct or all-wrong groups with zero standard deviation and advantage; continuous IoU is finer but easier to exploit with duplicates. MM-Eureka filters all-correct and all-wrong prompts online and reports that without filtering, accuracy falls sharply or nears zero late in training.[3] Monitor informative-group fraction; tasks too hard or too easy give no gradient.

KL and reference: removing KL is common—Perception-R1 drops it, VLM-R1 sets it to 0 for OVD, and MM-Eureka uses no KL in stage one for 32B, adding it in stage two for stability.[7][2][3] Removing KL loosens the SFT anchor but invites length inflation, format gaming, and reward drift; keeping KL costs reference compute and may limit new visual behavior.

Length and format: Kimi k1.5 added a length reward favoring shorter correct answers and penalizing longer wrong ones, with easy-to-hard curriculum sampling and prioritized sampling weighted by $1-s_i$ ($s_i$ is per-problem success rate).[6] Vision-R1's PTST suppresses overlong thinking early and relaxes later; Perception-R1 added an n-gram penalty after visual perception reward increased repetition.[5][7] Once reward tilts toward "longer" or "better formatted," budget goes to surface behavior.

| Work | Base and task | Reward / stabilization | Author-reported result and caveat |
| --- | --- | --- | --- |
| Visual-RFT [1] | Qwen2-VL-2B/7B; classification, detection, grounding | Detection: IoU + confidence + format; classification: accuracy + format; GRPO + KL | One-shot fine-grained classification averages 80.3 (baseline 56.0, SFT 51.7) |
| VLM-R1 [2] | Qwen2.5-VL-3B and up; REC, open-vocabulary detection | IoU/format; OVD uses mAP × redundancy penalty | Native AP/mAP reward induces many categories and duplicate boxes; penalty mitigates |
| MM-Eureka [3] | Qwen2.5-VL-7B/32B; multimodal math | Accuracy + format (0–0.5); online filtering; KL in stage two for 32B | 7B averages 53.5 → 64.5 on four MMK12 subjects (SFT 57.7) |
| Vision-R1 [5] | Qwen2.5-VL-7B; multimodal math | Format + result; 200K cold start; PTST | 7B reaches 73.5 on MathVista; cold start alone lengthens outputs and lowers the average |
| Perception-R1 [7] | Qwen2.5-VL-7B-IT; Geometry3K | Accuracy + format + visual-annotation judge + repetition penalty; no KL | MathVista testmini 74.2 (baseline 68.1, greedy) |

*Table 3: Reward and stabilization choices in public work; base models, data, and evaluations differ, so results are not comparable.*

## 8. Data Filtering, Curriculum, and Reward Auditing

The first gate is whether image and answer correspond. Qwen2.5-VL uses about two million post-training examples, half text and half multimodal; domain filters plus rejection sampling keep generations consistent with ground truth, remove code-switching, excessive length, and repetition, and check whether reasoning uses visual information, though modality alignment remains unresolved.[8]

Cold-start data must prevent right answers from wrong processes. Vision-R1's modality bridge generates image descriptions and pseudo chain-of-thought, then full reasoning chains, filtering to about 200K examples;[5] if descriptions miss key objects, fluent reasoning rests on wrong evidence. R1-Onevision turns images into structured text,[4] so check faithfulness. MM-Eureka emphasizes human-verified answers and solutions.[3]

Curriculum and sampling affect stability. Kimi k1.5 starts easier and raises difficulty, prioritizing problems by $1-s_i$;[6] multimodal curricula must also consider image difficulty—resolution, occlusion, small objects, text-heavy images. For the shelf case, cover correct and wrong labels, missing and extra items, occlusion, empty slots, shadows, and angles; first obtain informative groups on few items in clear images, then add items and distractors.

Audit reward before RL. Probes include empty boxes, full-image boxes, duplicates, copying the label, constant answers, right format with wrong content, right conclusion with wrong explanation, truncation, and illegal coordinates; record scores and rejection reasons. If "empty boxes" or "copy the label" scores high, reward has a hole; if "right explanation + wrong conclusion" and "wrong explanation + right conclusion" score similarly, explanation is not verified.

During training, log reward components separately from independent metrics: total reward, answer accuracy, count error, matched IoU, precision, format pass rate, length, repetition, truncation, informative-group fraction, and judge calls. Reward rising without accuracy points to holes; length rising with flat accuracy suggests a verbosity reward; format rising with flat content suggests format weight is too high. Under imbalance, accuracy reward can favor the majority class; report per-slice recall or cost-sensitive metrics. For judge rewards, compare with human judgments on held-out samples for agreement, order bias, length preference, and version drift; judge output is not ground truth. Split train, validation, and test by scene, product family, or near-duplicate cluster.

## 9. Evaluation: Separate Perception, Grounding, Reasoning, and Generalization

Evaluation should answer four questions: can the model produce parseable outputs; can it see and read visual evidence; can it map evidence to correct boxes and counts; and does it hold under new scenes, question forms, or resolutions? A single average hides where gains come from.

| Layer | Key metrics | Suggested probes / slices |
| --- | --- | --- |
| Format and stability | Parse rate, field completeness, count-box consistency, truncation | Different lengths, invalid inputs, empty outputs |
| Perception | Visual-fact accuracy, OCR/attributes/counting, hallucination | Masked or swapped images, crops, occlusion, lower resolution |
| Grounding and counting | IoU, mAP, matching precision/recall, count MAE/exact | Small objects, dense scenes, empty slots, shadows |
| Reasoning | Multi-step accuracy, evidence-use consistency | Ground-truth facts supplied vs image only; counterfactual edits |
| Generalization and cost | New-scene/template accuracy, RL vs SFT, token and GPU cost | Out-of-domain scenes, resolutions, base models |

*Table 4: Evaluation layers, metrics, and probes.*

Read public numbers with conditions. Visual-RFT reports 80.3 average over four fine-grained datasets for Qwen2-VL-2B one-shot classification (baseline 56.0, SFT 51.7).[1] MM-Eureka reports 53.5 → 64.5 on four MMK12 subjects with Qwen2.5-VL-7B (SFT 57.7, CoT SFT 57.1).[3] Perception-R1-7B reports MathVista testmini 74.2 (baseline 68.1) and MathVerse testmini 54.3 (baseline 47.4) under greedy decoding, trained on 1,442 Geometry3K samples with visual annotations.[7] These works differ in base models, data, splits, extraction, and decoding; they do not form a ranking.

Fix extraction and judge protocols too: R1-Onevision uses GPT-4o-mini, Perception-R1 decodes greedily, and MM-Eureka uses a math verifier.[4][7][3] Different extractors can mark the same response right or wrong. Report temperature, max length, sample count, judge version, and human-audit rate; give sample sizes and confidence intervals for small differences, and keep test sets out of prompt or weight selection.

Finally, qualify "RL generalizes better than SFT." VLM-R1 reports better RL generalization on out-of-domain REC localization and open-vocabulary detection; MM-Eureka reports RL above SFT and CoT SFT on MMK12;[2][3] yet MM-Eureka also shows pure RL works with high-quality data and filtering, and Vision-R1 shows cold-start data and length control change the conclusion.[5] Under specific data, rewards, and budgets, RL may exploit verifiable feedback better than imitation, not beat every SFT setup.

## 10. Boundaries, Selection, and Related Reading

In a project, write down visual evidence and label conventions first: what to count, what counts as visible, box coordinates, and which facts an explanation needs. Then use masking, image swapping, and fact-supplied probes to locate perception versus reasoning; if perception is the bottleneck, fix resolution, vision-tower adaptation, grounding data, and perception reward before adding more answer-only RL. If the base cannot produce partially correct rollouts or stable format, run a small SFT/LoRA cold start and check length and faithfulness; with high-quality verifiable data and filtering, starting from RL as MM-Eureka does is also an option.

Use preference optimization only when preferences depend on the image; otherwise fix data or skip DPO. Audit rewards before training: format as a gate, separate scores for answer, count, grounding, and explanation, matching and redundancy penalties, and human calibration for judge rewards. Monitor informative-group fraction, rollout cost, length, repetition, and KL choice during GRPO; add online filtering, curriculum sampling, and length penalties as needed. Finish with layered evaluation of where the gain came from, keeping independent test sets and failure slices.

No training experiments were run, and no paper is reproduced; public results illustrate mechanisms in their own settings, and all weights, IoUs, rewards, and rollouts in the teaching case are constructed. Gains depend on base model, resolution, annotation quality, reward faithfulness, and evaluation protocol; no single trick substitutes for these.

Related reading: [From Supervised Learning to GRPO](/en/posts/reinforcement-learning-to-grpo/); [DPO: From KL-Constrained Reward Optimum to Preference Loss](/en/posts/dpo-from-kl-control-to-preference-loss/); [LoRA: Low-Rank Updates and Capacity](/en/posts/lora-low-rank-updates-and-capacity/); [Rubrics: Turning Open-Ended Evaluation into Auditable Training Signals](/en/posts/rubrics-for-evaluation-and-training/).

## References

1. Liu et al. [Visual-RFT: Visual Reinforcement Fine-Tuning](https://arxiv.org/abs/2503.01785). arXiv:2503.01785v1, 2025. Visual perception rewards, IoU/confidence/format rewards, few-shot classification and detection, grounding, and open-vocabulary detection. Code: https://github.com/Liuziyu77/Visual-RFT
2. Shen et al. [VLM-R1: A Stable and Generalizable R1-style Large Vision-Language Model](https://arxiv.org/abs/2504.07615). arXiv:2504.07615v2, 2025. REC and open-vocabulary detection rewards, odLength redundancy penalty, reward hacking, and RL/SFT generalization. Code: https://github.com/om-ai-lab/VLM-R1
3. Meng et al. [MM-Eureka: Exploring the Frontiers of Multimodal Reasoning with Rule-based Reinforcement Learning](https://arxiv.org/abs/2503.07365). arXiv:2503.07365v2, 2025. MMK12, accuracy/format rewards, online filtering, two-stage training, and comparisons. Code: https://github.com/ModalMinds/MM-EUREKA
4. Yang et al. [R1-Onevision: Advancing Generalized Multimodal Reasoning through Cross-Modal Formalization](https://arxiv.org/abs/2503.10615). arXiv:2503.10615v2, 2025. Cross-modal formalization, SFT followed by GRPO, accuracy/format rewards, and answer extraction protocol.
5. Huang et al. [Vision-R1: Incentivizing Reasoning Capability in Multimodal Large Language Models](https://arxiv.org/abs/2503.06749). arXiv:2503.06749v4, 2026 (v1 2025). 200K cold start, PTST, GRPO ablation, and MathVista results. Code: https://github.com/Osilly/Vision-R1
6. Kimi Team. [Kimi k1.5: Scaling Reinforcement Learning with LLMs](https://arxiv.org/abs/2501.12599). arXiv:2501.12599v4, 2025. Multimodal RL, length penalty, curriculum/prioritized sampling, vision data categories, and long-CoT results.
7. Xiao et al. [Perception-R1: Advancing Multimodal Reasoning Capabilities of MLLMs via Visual Perception Reward](https://arxiv.org/abs/2506.07218). arXiv:2506.07218v3, 2026. Perception limits of answer-only RLVR, judge-based visual annotation reward, repetition penalty, Geometry3K setup, and results. Code: https://github.com/tongxiao2002/Perception-R1
8. Qwen Team. [Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923). arXiv:2502.13923v1, 2025. Post-training SFT+DPO (frozen ViT), two-stage data filtering, rejection sampling, absolute coordinates, and grounding data.
9. Wang et al. [mDPO: Conditional Preference Optimization for Multimodal Large Language Models](https://arxiv.org/abs/2406.11839). arXiv:2406.11839, 2024. Unconditional preference problem, image preference term, and positive reward anchor.
