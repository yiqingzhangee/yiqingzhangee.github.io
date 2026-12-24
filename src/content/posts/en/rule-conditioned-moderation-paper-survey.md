---
title: "Ten Papers for Content Moderation Engineers: Data, Training, and Evaluation"
description: "Follow ten public papers through the moderation pipeline, from KuaiMod's training traces to paired tests that distinguish policy changes, missing evidence, and decision errors."
date: 2026-12-23
lang: en
translationKey: rule-conditioned-moderation-paper-survey
tags: ["Paper survey", "Content moderation", "Multimodal models", "Policy generalization"]
---

When a moderation model blocks legitimate videos, should you rewrite the policy prompt, annotate intermediate steps, or retrain the visual model? First locate the failure. Imagine a sponsored video with a disclosure in its captions at second eight. Both rules apply to the first 30 seconds: the old rule accepts visual or spoken disclosures, and the new one requires speech. If nobody has checked the audio, the new rule yields insufficient evidence. A violation requires confirming that there was no qualifying spoken disclosure.

This guide places ten public papers along one pipeline: **inputs and policies → content understanding and adaptation → decisions and outputs → evaluation**. For each paper, ask where the examples and labels come from, what the model optimizes, and what alternative explanation the comparison rules out. The sponsorship example is invented for this guide.

## 1. Reading the diagram: four research questions

<figure>
<div style="overflow-x:auto;border:1px solid #b9c2bc;border-radius:4px;background:#f5f3ed;">
<img src="/diagrams/rule-conditioned-moderation-en.svg" alt="Module comparison of ten rule-conditioned moderation papers, including KuaiMod. SJR's dashed arrow runs from the verdict back to the content model and denotes training feedback." width="1380" height="1439" style="min-width:1100px;width:100%;max-width:none;" loading="eager" />
</div>
<figcaption>Figure 1. Read horizontally for one paper and vertically for a shared module. Orange marks training or adaptation; blue marks policy information or diagnostic evaluation. The dashed arrow represents SJR's training feedback. Scroll horizontally or <a href="/diagrams/rule-conditioned-moderation-en.svg">open the full-size diagram</a>.</figcaption>
</figure>

Short names make the diagram readable; the bibliography gives full titles. Venue affiliations, acceptance status, and preprints are distinguished using public sources checked on December 23, 2026. Rows follow a reading sequence rather than a strict chronology that mixes conference months with preprint identifiers.

The first question is **how policies enter a system**. Policy-as-Prompt supplies them during inference, ModQ turns community rules into a question-answering context, and PAM converts policies into training supervision. The second is **how models learn the moderation process**, addressed by domain-adaptive pretraining, IPS, and KuaiMod. The third is **how understanding and judgment can be separated**, addressed by SJR's text interface. The fourth is **how to establish that the active policy actually controls the decision**, investigated by RuleSafe-VL, PolicyShiftGuard, and DECO.

These categories overlap. PolicyShiftGuard contributes both a training recipe and a benchmark. DECO's content factorization constructs evaluation labels; it is not a new representation trained into the moderation models being tested. Similar boxes can play different roles.

## 2. Moderation as a conditional decision

Let $x$ denote content, $r$ the active policy, and $c$ the context a reviewer may use. A useful engineering formulation is:

$$
\hat y=h(x,r,c), \qquad
y\in\{\text{allow},\text{violate},\text{insufficient evidence}\}.
$$

This three-state formulation is the survey's common analytical model. The nine papers do not all use these labels: several evaluate binary decisions or continuous compliance scores.

We can further separate evidence recovery, $z=f(x,c)$, from policy application, $\hat y=g(z,r)$. This decomposition does not establish that $z$ preserves enough information. If a summary drops a detail needed to activate an exception, a stronger downstream judge cannot recover that detail from nothing.

An understanding module might answer whether the original text names a venue or whether a speaker quotes a claim instead of endorsing it. A decision module asks whether those facts constitute a violation under the current rule. A single model can learn both, but entanglement makes policy changes and error attribution harder to interpret.

Three questions guide the survey: does training supervise facts or final judgments? Were test policies exposed during adaptation? Does evaluation inspect isolated predictions, or hold content fixed and check both sides of a policy change? These distinctions are often more informative than model size.

## 3. Policies in prompts, candidates, or training data

The evaluation should match the policy interface. Policy-as-Prompt keeps model weights fixed and tests prompt variants on music playlist requests. For a regression suite, check that equivalent rewrites preserve decisions and actual rule changes affect the cases that cross the new boundary. ModQ's two variants learn span boundaries or score comment–clause pairs; its Lemmy experiments hold out communities and rule–community combinations separately. Measure clause identification alongside binary moderation. PAM-Probe learns continuous scores with policy-specific regression heads; PAMbench compares these against human ratings. Deployment still needs a threshold calibrated to the actual cost of blocking and allowing content.

[Policy-as-Prompt, by Palla et al. at FAccT 2025](https://doi.org/10.1145/3715275.3732054), formally characterizes moderation in which an LLM receives policy text as part of its prompt. Its contributions include technical, organizational, and governance analysis, together with an empirical discussion of prompt sensitivity. It is not a new pretraining algorithm.

The appeal is a simple update interface: revise the policy text and request another judgment. Yet editability does not establish faithful execution. Equivalent policies can produce different individual decisions when reformatted as bullet points, reordered, or expanded with examples. Similar aggregate accuracy can hide different false positives. Policy and prompt versions therefore belong in the same audit trail, alongside tests for consistency under equivalent rewrites.

[ModQ, by Samory et al. at ICWSM 2026](https://ojs.aaai.org/index.php/ICWSM/article/view/42734), formulates community moderation as question answering. The comment and full set of community rules are supplied together. ModQ-Extract predicts the span corresponding to an applicable rule; ModQ-Select chooses among candidate rules. Outputs can point to specific clauses instead of a fixed risk taxonomy.

Training uses historical moderation records and rule descriptions. Evaluation includes unseen communities and rules, supporting transfer under the paper's splits. Historical removal reasons are imperfect normative targets, however. Enforcement varies, and a retained comment may simply have escaped review. Selecting a readable rule does not independently establish that the evidence and judgment are correct.

[PAM, by Fatehkia et al. at COLM 2026](https://arxiv.org/html/2505.19766v4), takes a different route. It decomposes natural-language policies, generates prompts and responses with varying compliance, assigns rubric-based scores, and trains a compact moderation filter. Outputs can be multidimensional compliance scores rather than a single allow/block label.

PAM **moves policy interpretation from repeated inference into offline supervision construction and training**. That trade makes sense for relatively stable policies and frequent, latency-sensitive calls. When policies change continuously, regeneration, retraining, and validation become recurring costs. A filter that internalizes specific policies is not equivalent to a model that follows arbitrary new policy text at runtime.

Synthetic coverage is another limitation. If generators and scoring rubrics overlook the same exception, a large synthetic dataset can reproduce that omission consistently. Human evaluation on realistic boundary cases remains necessary.

## 4. Adapting understanding: domain pretraining and IPS

The domain pretraining study compares captions alone, direct mixing of three tasks, and captions followed by mixed training. IPS compares final labels alone, independent multitask training, and sequential prompting. The latter two both use auxiliary labels, so the comparison helps distinguish the value of extra labels from the value of where they enter the model. Recall at a fixed precision also answers a practical question that F1 alone cannot: how many more cases can we catch without lowering the precision floor?

[Reasoning-Enhanced Domain-Adaptive Pretraining, by Wang et al. at EMNLP Industry 2025](https://aclanthology.org/2025.emnlp-industry.77/), addresses the gap between short-video content and general multimodal pretraining distributions. It constructs Caption, VQA, and CoT tasks: captions teach detailed perception, visual questions decompose annotation guidelines, and reasoning targets organize answers into conclusions.

Its significance is to make video understanding and guideline interpretation explicit learning targets. The paper evaluates both zero-shot decisions after pretraining and downstream supervised adaptation. Its gains should not all be attributed to label-free factual learning: policies shape task construction, reasoning targets include decision logic, and some experiments use subsequent label supervision.

[IPS, by Liu et al. at ACL Industry 2026](https://aclanthology.org/2026.acl-industry.89/), introduces sequential reasoning over ancillary questions during fine-tuning. Auxiliary answers direct attention to policy-specific details, while final moderation labels are also supervised. The paper examines model-generated ancillary annotations as an alternative to human annotations.

Both approaches use questions, but at different optimization points. Domain pretraining improves the adapted model's foundation for understanding and reasoning; IPS organizes intermediate judgments within moderation training itself. Either could help a model that sees the main subject but misses a qualifying subtitle. Neither automatically fixes an error about exception priority.

Evaluation should separate factual recovery from final decisions and compare question-only supervision, label-only supervision, and their combination. If ancillary answers and final labels come from the same teacher, apparent agreement may repeat that teacher's bias. Longer processes create useful inspection points but also increase inference cost and opportunities for error propagation.

### KuaiMod: turn human verdicts into training traces

[KuaiMod (KDD 2025)](https://arxiv.org/html/2504.14904) starts with video frames, titles, OCR, ASR, and human moderation labels. In Tag2CoT, a YuanQi-20B teacher sees the reference label and generates an explanation. CoT2Tag then organizes the metadata, label, and rationale into an ordered trace: extract what the video contains, check the available inputs, consult comments in difficult cases, and output a category with reasons.

YuanQi-7B learns the traces through supervised fine-tuning (SFT), then mistake-oriented DPO raises the relative probability of correct over incorrect responses. Deployment feedback helps identify disagreements for further preference training. The paper uses an offline benchmark, ablations, and online A/B tests. Reports can reflect exposure and user behavior as well as moderation quality. Independently check whether a rationale points to the right caption, frame, or audio segment; agreement with a verdict alone cannot establish that.

## 5. SJR: separate models, connected supervision

A visual-only disclosure and a spoken-only disclosure might both be summarized as “sponsorship was disclosed.” Under a speech-only rule, identical summaries and rules cannot produce two different correct answers. A necessary condition for using the same summary across a family of rules is that any two items collapsed into one summary share a verdict under every rule in that family. This is a statement about information loss, and says nothing about whether the retained facts are correct.

The paper compares a two-stage zero-shot system, policy-model training, and iterative co-training with augmentation. It also reports results separately for misleading and non-misleading ads. These comparisons expose more than a single end-to-end score, but the full improvement cannot be attributed to the architectural split.

[SJR, by Ahmed et al., a preprint](https://arxiv.org/html/2609.22094), stands for Summarize–Judge–Refine. A multimodal Content Model produces structured text summaries. A text-only Policy Model combines those summaries with policy descriptions to decide compliance. Classification correctness supplies a reward for refining the content model with GRPO. Updated summaries then support another round of policy-model training.

The interface is explicit:

$$
s=f_\theta(x),\qquad
\hat y=g_\phi(s,r).
$$

Text summaries make module responsibilities inspectable and allow counterfactual or adversarial augmentation in text space. Policy learning can operate on summary examples without always constructing new multimedia material.

However, **architectural separation does not imply independent supervision**. A content model rewarded for downstream decision correctness learns which details the current policies find useful. It may omit facts that a future policy needs. The diagram's dashed arrow marks this training feedback, not an additional inference input.

The paper discusses a variant using zero real violating examples. That means positive training examples are synthesized, not that violation supervision disappears. Policy definitions, synthetic positives, and decision rewards remain. The result should not be generalized into a claim that arbitrary policies can launch without supervision.

To inspect the summary interface, hold the policy model fixed while swapping summaries from different content models, then hold summaries fixed while changing the judge. Independently audit omitted, altered, and hallucinated facts. Better final labels and more faithful summaries are separate findings.

## 6. RuleSafe-VL: evidence sufficiency is a target

Test the incomplete case first, then keep the content and rules fixed and supply the missing context, such as intended audience or purpose. Score deferral and recovery separately; a model that guessed correctly before seeing enough evidence has not passed the first test.

[RuleSafe-VL, by Lu et al., a preprint](https://arxiv.org/html/2605.07760), decomposes policy reasoning into four diagnostic tasks: atomic-rule activation, decision-relation identification, decision-state prediction, and resolution after missing context is supplied. Its relation types include threshold, override, gating, and independence.

This helps localize failures hidden by binary scoring. A model may correctly recognize an injury but miss an educational exception. The resulting error concerns policy composition rather than visual perception. Conversely, a correct final label with an irrelevant justification does not establish dependable policy application.

Insufficient evidence deserves its own analysis. A complete document that omits a required disclosure is different from a retrieval that captured only half the document. The former may support a violation; the latter does not establish that the original omitted anything. Combining these cases teaches models to confuse observation failure with factual absence.

RuleSafe-VL primarily contributes a diagnostic benchmark, not a complete training loop. Its policy graphs and annotations also need scrutiny. Real rules contain ambiguity, discretion, and cross-clause conflicts that may resist a fixed representation. Structured labels are useful targets, not automatically authoritative ones.

## 7. PolicyShiftGuard and DECO: change the rule, keep the content

PolicyShiftGuard's Policy Shift Score (PSS) tests same-image, same-target-category pairs with opposite ground-truth verdicts. DECO also reports separate scores for pairs with the same label (SPA) and with different labels (DPA). Its criteria distinguish overt offensive expression, harmful intent, and actionable facilitation. The tested model sees the original text and active criterion; the underlying factor scores are used to derive reference labels, not supplied at inference.

[PolicyShiftGuard, by Song et al., a preprint](https://arxiv.org/html/2607.05910), treats image acceptability as a relation between an image and the active policy. Randomized Policy SFT teaches the policy-conditioned interface. Boundary-Pair Policy Adaptation then trains on matched allow/block policies for the same image and risk category, combining standard labels with a pairwise comparison loss. PolicyShiftBench includes held-out policies and a Policy Shift Score for same-image policy changes.

[DECO, by Zhang, Peng, and Loftin, accepted at EMNLP Findings 2026](https://arxiv.org/html/2609.03814v1), primarily studies evaluation. Six criterion-independent content factors support heuristic labels for different moderation criteria. Model predictions are then compared across criteria for the same input. The paper treats these derived labels as scalable approximations requiring human validation, not absolute ground truth.

Their shared insight is that single-policy accuracy may fail to distinguish policy following from a fixed impression of harmfulness. A model that gives the same answer under two policies can still achieve plausible accuracy on each side.

A generic exact-pair accuracy illustrates the test:

$$
A_{\mathrm{pair}}=
\frac1N\sum_{i=1}^{N}
\mathbf1[\hat y_{i,a}=y_{i,a}\ \land\ \hat y_{i,b}=y_{i,b}].
$$

This equation explains paired evaluation; it is not presented as the complete definition of PolicyShiftGuard's PSS. Evaluation needs both **required flips** and **required stability**. Rewarding flips alone could favor changing an answer whenever policy text changes. Testing stability alone could reward a model that ignores policy entirely.

Allow-to-violate and violate-to-allow transitions should also be separated. Otherwise a model that always treats the new policy as stricter may appear adaptive. Different-label pairs expose sensitivity; same-label pairs check whether that sensitivity is controlled.

## 8. A worked example: one video, two rules

Return to the invented sponsorship example. Assume sponsorship is confirmed and both rules apply to the first 30 seconds. Rule A accepts a visual or spoken disclosure. Rule B accepts only speech. Keep the evidence fixed and change only the rule.

| Shared evidence | Rule A | Rule B | Diagnostic purpose |
| --- | --- | --- | --- |
| Visual disclosure; complete audio review confirms no qualifying speech | Allow | Violate | Expected flip |
| Qualifying spoken disclosure | Allow | Allow | Stable approval |
| Both channels fully checked; neither contains a qualifying disclosure | Violate | Violate | Stable violation |
| Visual disclosure; audio unchecked | Allow | Insufficient evidence | Distinguish unknown from verified absence |

“Disclosed” alone is insufficient for replay. Keep the modality, timestamp, source, and what was actually checked. Test equivalent rewrites, stricter boundaries, and new exceptions separately. Replay the strict-to-lenient direction as well.

## 9. Choosing a route and designing interpretable experiments

| Main bottleneck | Useful starting papers | Additional verification |
| --- | --- | --- |
| Frequent policy changes, little training data | Policy-as-Prompt, ModQ | Equivalent rewrites, clause selection, unseen boundaries |
| Stable policies and latency-sensitive traffic | PAM | Synthetic coverage, update cost, real-data calibration |
| Poor video detail or guideline understanding | Domain pretraining, IPS | Independent contributions of fact and label supervision |
| Verdict labels available, process records missing | KuaiMod | Added value of traces and factual support for rationales |
| Expensive multimedia processing, modular iteration | SJR | Summary fidelity, information loss, reward feedback |
| Exceptions or missing evidence mishandled | RuleSafe-VL | Graph validity and recovery after context completion |
| Good isolated scores but suspected policy neglect | PolicyShiftGuard, DECO | Flip/stability pairs and genuinely held-out logic |

A credible experiment first fixes content splits, visible evidence, and policy versions. Holding out policies must cover the whole development pipeline. Equivalent test clauses should not appear in teacher prompts, sample generation, or threshold selection. “Unseen during project adaptation” is also weaker than “never present in foundation-model pretraining,” which is usually impossible to establish completely.

Human adjudication should record the applicable clause, supporting evidence, and missing facts. Review each side independently to reduce anchoring from the other side's answer. Split near-duplicate content as groups. When one item appears under many policies, uncertainty estimates must account for that dependence rather than treating every prediction as an independent observation.

Report three layers: factual recovery, policy-logic correctness, and final decisions. Separately measure summary generation, judging, training, and policy-update costs. The papers differ in tasks, datasets, labels, and model budgets; this survey offers no pooled numerical ranking and claims no experimental reproduction.

For a first diagnostic experiment, compare direct judging, a fixed judge with extracted evidence, and the same judge with independently verified human evidence. If the third group still fails, inspect the rule or judge. If it improves substantially over the second, inspect sampling and the evidence interface. Report flips, stable decisions, and justified deferrals with separate denominators, alongside false blocks, missed violations, and latency at the operating threshold.

Open questions remain about retaining facts future policies may need, detecting boundary cases synthetic teachers jointly miss, calibrating justified deferral, and changing policies without damaging previously correct behavior. The module view gives each question a concrete location, so a failure can be traced to evidence, policy interpretation, supervision, or evaluation design.

For related reading, [rubrics for evaluation and training](/en/posts/rubrics-for-evaluation-and-training/) explains how decision criteria become supervision. [RAG as an evidence pipeline](/en/posts/rag-as-an-evidence-pipeline/) examines evidence preservation and provenance. SJR's reward feedback can also be read alongside [reinforcement learning to GRPO](/en/posts/reinforcement-learning-to-grpo/).

## 10. Papers and public sources

1. Palla et al. **Policy-as-Prompt: Rethinking Content Moderation in the Age of Large Language Models**. FAccT 2025. [ACM paper and DOI](https://doi.org/10.1145/3715275.3732054).
2. Wang et al. **Reasoning-Enhanced Domain-Adaptive Pretraining of Multimodal Large Language Models for Short Video Content Governance**. EMNLP Industry 2025. [ACL Anthology](https://aclanthology.org/2025.emnlp-industry.77/); [public full text](https://arxiv.org/html/2509.21486).
3. Samory et al. **Asking for It: Question-Answering for Predicting Rule Infractions in Online Content Moderation**. ICWSM 2026; ModQ. [Published paper](https://ojs.aaai.org/index.php/ICWSM/article/view/42734); [public full text](https://arxiv.org/html/2510.06350v1).
4. Lu et al. **RuleSafe-VL: Evaluating Rule-Conditioned Decision Reasoning in Vision-Language Content Moderation**. 2026 preprint. [Public full text](https://arxiv.org/html/2605.07760).
5. Liu et al. **IPS: In-Prompt Process Supervision for Short Video Content Moderation**. ACL Industry 2026. [ACL Anthology](https://aclanthology.org/2026.acl-industry.89/).
6. Song et al. **PolicyShiftGuard: Benchmarking and Improving Policy-Adaptive Image Guardrails**. 2026 preprint. [Public full text](https://arxiv.org/html/2607.05910).
7. Ahmed et al. **Summarize, Judge, Refine: Decoupled Content Understanding and Policy Learning for Multimodal Content Moderation**. 2026 preprint. [Public full text](https://arxiv.org/html/2609.22094). The displayed date and identifier month differ; this survey does not infer a strict first-publication sequence from them.
8. Zhang, Peng, and Loftin. **Evaluating Criterion-Conditioned Behaviour of Large Language Models in Content Moderation**. DECO. [arXiv metadata](https://arxiv.org/abs/2609.03814) reports acceptance at EMNLP Findings 2026; [full-text version consulted](https://arxiv.org/html/2609.03814v1).
9. Fatehkia et al. **PAM: Training Moderation Filters from Policy-Derived Supervision**. COLM 2026. [Author institution's publication record](https://qcai.qcri.org/publications/pam-training-moderation-filters-from-policy-derived-supervision); [v4 full text consulted](https://arxiv.org/html/2505.19766v4). Earlier preprint versions may differ; this survey follows the method description in v4.
10. **VLM as Policy: Common-Law Content Moderation Framework for Short Video Platform**. KDD 2025; KuaiMod. [ACM DOI](https://doi.org/10.1145/3711896.3737273); [public full text](https://arxiv.org/html/2504.14904), especially §4–6.
