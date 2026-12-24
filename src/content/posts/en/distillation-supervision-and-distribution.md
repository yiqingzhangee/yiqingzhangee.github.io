---
title: "Knowledge Distillation: From Soft-Target Gradients to Generation Distributions"
description: "Derive KL distillation and temperature-squared scaling, distinguish token supervision from sequence imitation, and examine student prefixes, tokenizers, teacher errors, and evaluation."
date: 2026-12-24T01:03:00Z
lang: en
translationKey: distillation-supervision-and-distribution
tags: [Knowledge Distillation, Post-Training, KL Divergence, Language Models, Model Compression]
---

A student can closely reproduce a teacher's answer under supplied prefixes yet drift during independent generation. Limited capacity is not the only explanation. What supervision did training provide, and which prefixes did it cover?

Knowledge distillation turns teacher behavior into student training signals. Two axes organize the mechanism: whether supervision contains probabilities or selected text, and whether training conditions come from data, the teacher, or the student. The first determines the gradient; the second determines where that gradient applies. Together they explain why falling training loss does not establish deployment reliability.

## 1. Decide What to Transfer

Distillation learns a teacher's output behavior on selected inputs rather than copying a proportional slice of its weights. A teacher may be one model or an ensemble; the student need not share its architecture. Preserving task capability at lower deployment cost requires evaluation, not merely a larger teacher.[1, Section 1]

The simplest interface supplies generated answers. Ordinary supervised fine-tuning then gives the student one target token per position. Another interface supplies the complete next-token distribution at a prefix, preserving relative probabilities among alternatives. Intermediate representations can also supervise students, but require alignment of layers, widths, and positions. Here we focus on outputs rather than assume feature matching is automatically available.

Soft targets distinguish alternatives. They do not establish that every small teacher probability encodes meaningful semantics: differences can reflect useful relationships, bias, or noise. Transfer depends on input coverage, student capacity, and optimization.

This differs from DPO's preference-pair objective: the basic supervision here is teacher probabilities or demonstrations, not preference labels. Distillation also imposes no particular update rank. Low-rank adaptation restricts how parameters change; distillation specifies the supervision driving that change. They can be combined without becoming interchangeable or automatically producing faster inference.

## 2. Turn KL into a Student Gradient

At a fixed input or prefix, assume $K$ common output events, teacher logits $v_i$, and student logits $z_i$. At a shared temperature $T>0$,

$$
p_i^{(T)}=\frac{e^{v_i/T}}{\sum_j e^{v_j/T}},\qquad
q_i^{(T)}=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}.
$$

Freeze the teacher and minimize forward KL:

$$
L_{\mathrm{soft}}=\operatorname{KL}(p^{(T)}\|q^{(T)})
=\sum_i p_i^{(T)}\log\frac{p_i^{(T)}}{q_i^{(T)}}.
$$

Teacher entropy is constant with respect to student parameters, so soft-target cross-entropy has the same student gradient. Using
$\partial\log q_i^{(T)}/\partial z_k=(\mathbf1_{i=k}-q_k^{(T)})/T$ gives

$$
\frac{\partial L_{\mathrm{soft}}}{\partial z_k}
=\frac{q_k^{(T)}-p_k^{(T)}}{T}.
$$

Underestimating an event produces a negative gradient, encouraging its logit upward under gradient descent. Gradient components sum to zero because softmax ignores common shifts. Network parameter gradients still pass through the logit Jacobian, so one coordinate's direction does not guarantee an independent probability change after an update.[1, Section 2]

With a reliable label $y$, combine hard and soft supervision:

$$
L=(1-\alpha)\big[-\log q_y^{(1)}\big]
+\alpha T^2\operatorname{KL}(p^{(T)}\|q^{(T)}),\quad 0\le\alpha\le1.
$$

Here $\alpha$ weights the soft term. Hard supervision uses temperature one; both soft distributions use the same distillation temperature. Without labels, use the soft term alone rather than invent ground truth. A teacher answer treated as a hard target remains teacher supervision, not independent evidence.

## 3. Derive Temperature-Squared Scaling

Why multiply by $T^2$ when the gradient explicitly contains only $1/T$? Temperature also shrinks the probability difference. Center each logit vector separately:

$$
\tilde z_i=z_i-\bar z,\qquad \tilde v_i=v_i-\bar v.
$$

This leaves softmax unchanged. When every centered logit's magnitude is much smaller than $T$, first-order expansion yields

$$
e^{\tilde z_i/T}\approx1+\tilde z_i/T,\qquad
q_i^{(T)}\approx\frac1K+\frac{\tilde z_i}{KT},
\quad
p_i^{(T)}\approx\frac1K+\frac{\tilde v_i}{KT}.
$$

Consequently,

$$
\frac{\partial L_{\mathrm{soft}}}{\partial z_i}
\approx\frac{\tilde z_i-\tilde v_i}{KT^2},
\qquad
\frac{\partial(T^2L_{\mathrm{soft}})}{\partial z_i}
\approx\frac{\tilde z_i-\tilde v_i}{K}.
$$

The corresponding loss limit is

$$
T^2\operatorname{KL}(p^{(T)}\|q^{(T)})
\longrightarrow\frac1{2K}\sum_i(\tilde z_i-\tilde v_i)^2.
$$

This matches centered logits. Raw-logit matching penalizes common offsets that do not change probabilities. Differentiating centering gives the displayed gradient because the difference vector already sums to zero.[1, Section 2.1]

Squared scaling approximately preserves gradient magnitude in the high-temperature regime; it does not make finite-temperature gradients identical. Very high temperature approaches uniformity and can emphasize unhelpful tail differences. Finite temperature changes optimization priorities. Validate temperature, mixture weight, and learning rate together.

Distillation temperature is also distinct from deployment sampling temperature. Softened training does not require equally softened inference. Everything derived so far applies at a fixed prefix, not yet to the distribution of complete answers.

## 4. Calculate a Three-Class Example

All following numbers are original illustrations, not measurements; logarithms are natural. Classes are A, B, and C. Teacher logits are $(2,1,0)$ and student logits $(1,0,0)$:

| Temperature | Teacher distribution $p$ | Student distribution $q$ | Unscaled gradient $(q-p)/T$ |
| --- | --- | --- | --- |
| 1 | $(0.665241,0.244728,0.090031)$ | $(0.576117,0.211942,0.211942)$ | $(-0.089124,-0.032787,0.121911)$ |
| 2 | $(0.506480,0.307196,0.186324)$ | $(0.451863,0.274069,0.274069)$ | $(-0.027309,-0.016564,0.043872)$ |

For an independent hard label A, temperature-one cross-entropy gives $q-(1,0,0)=(-0.423883,0.211942,0.211942)$. It discourages both B and C. The teacher instead encourages B and discourages C because the student underestimates B and overestimates C. Hard targets do not remove negative-class gradients; they direct both alternatives toward zero rather than distinct teacher probabilities.

At illustrative temperature two, multiplying by four gives $(-0.109235,-0.066255,0.175490)$. This differs from the temperature-one gradient, demonstrating that scaling is not exact temperature invariance. KL falls from approximately $0.053808$ to $0.020945$ simply because the distributions soften, not because the student improved.

Centered teacher logits are $(1,0,-1)$ and centered student logits $(2/3,-1/3,-1/3)$. The scaled high-temperature gradient approaches $(-1/9,-1/9,2/9)$. At illustrative temperature ten, its actual value is approximately $(-0.112523,-0.101815,0.214339)$: close, but not equal.

These calculations validate the mechanism only. Whether B deserves probability and whether the correction helps independent generation remain task questions. A teacher that overvalues an incorrect B can transmit that error.

## 5. Separate Token and Sequence Distillation

An autoregressive answer has probability

$$
P(y\mid x)=\prod_t p(y_t\mid x,y_{<t}),\qquad
Q(y\mid x)=\prod_t q(y_t\mid x,y_{<t}).
$$

With common output events, consistent stopping conventions, and suitable finite expectations, the forward sequence-KL chain rule is

$$
\operatorname{KL}(P\|Q)
=\sum_t\mathbb E_{y_{<t}\sim P}
\operatorname{KL}\big(p(\cdot\mid x,y_{<t})\|
q(\cdot\mid x,y_{<t})\big).
$$

The crucial detail is teacher-distributed prefixes. Local KL on human reference prefixes is generally not this exact sequence objective. Teacher forcing means feeding supplied preceding tokens; those tokens may come from humans, teachers, or cached student trajectories rather than fresh student sampling.

Kim and Rush approximate sequence distillation using complete teacher-search outputs, concentrating supervision on selected modes. Training still decomposes into token negative log-likelihood, but does not match full teacher probabilities at each position. Beam-search outputs are not unbiased teacher samples. Removing paths can simplify learning while reducing coverage.[2, Section 3]

Consider an illustrative, unmeasured two-step sequence without an end token:

| Condition | Teacher $p$ | Student $q$ |
| --- | --- | --- |
| First step A, B | $(0.8,0.2)$ | $(0.55,0.45)$ |
| C, D after A | $(0.9,0.1)$ | $(0.85,0.15)$ |
| C, D after B | $(0.1,0.9)$ | $(0.6,0.4)$ |

Teacher probabilities for AC, AD, BC, BD are $(0.72,0.08,0.02,0.18)$; student probabilities are $(0.4675,0.0825,0.27,0.18)$. Training only on AC never supplies the second-step prefix B. Even full-distribution matching along AC leaves B unobserved.

Furthermore, multiplying locally temperature-softened conditionals is generally not equivalent to globally raising original sequence probabilities to $1/T$ and renormalizing: local normalizers depend on prefixes. Averaging losses by answer length also changes sequence weights, so the unnormalized chain-rule identity does not automatically apply.

## 6. Learn on Student-Generated Prefixes

In the illustrative example, the teacher visits B with probability $0.2$, while the student visits it with probability $0.45$. The student more frequently enters a state it handles poorly. Early divergence changes later supervision needs; duplicating AC cannot supply missing B prefixes.

Generalized Knowledge Distillation, or GKD, generates student trajectories and queries teacher next-token distributions at their prefixes. A student-generated B does not become a correct label: supervision still comes from the teacher distribution. GKD can mix fixed data with student trajectories and permits alternative divergences, including forward KL, reverse KL, and generalized Jensen–Shannon divergence. Their suitability is task-dependent.[4, Section 3.1]

The paper's on-policy imitation update does not backpropagate through sampling. Trajectories act as fixed conditions for local differentiation during that update. This is not the exact gradient of an arbitrary sequence objective whose prefix expectation depends on parameters. Refreshing trajectories matters; indefinitely using old cached rollouts loses current-policy coverage.

MiniLLM instead studies reverse sequence KL, $\operatorname{KL}(Q_\theta\|P)$, when limited student capacity can allocate excessive mass to teacher-low-probability regions. Its optimization uses on-policy policy-gradient derivations, single-step decomposition, teacher-mixed sampling, and length normalization. It is not merely local KL with swapped arguments and ordinary teacher forcing.[3, Section 2]

Forward KL encourages coverage of teacher-supported paths. Reverse KL emphasizes paths the student generates but the teacher disfavors, potentially concentrating limited capacity on fewer modes. Neither direction judges correctness. Concentration can omit rare valid answers; coverage can reproduce unhelpful tails. Student prefixes improve state coverage without guaranteeing that the teacher knows how to recover from abnormal histories.

## 7. Check Events, Interfaces, and Support

Token KL requires identical events, not merely equal vocabulary sizes. The same ID can denote different text, and identical text can require different token counts. Aligning probability-vector columns by index is invalid without event alignment. With different tokenizers, teacher-text supervision retokenized for the student is often simpler. Probability alignment requires an explicit shared event space and accounting for information lost through mapping.

Inspect interface capabilities individually. A closed-weight service may expose chosen-token log-probabilities, candidate probabilities, or broader scoring access; closed weights do not universally imply unavailable logits. Conversely, a few candidate probabilities are not a full vocabulary distribution or permission to score arbitrary student prefixes. Record generation, supplied-text scoring, candidate coverage, hidden-state access, service terms, and versions separately.

Renormalizing teacher top-k probabilities teaches a truncated conditional distribution. Keeping their original values leaves a target that does not sum to one. An explicit “other” event is possible if the student sums over the same complement, but then the objective matches aggregated events, not full-token KL. Record truncation error separately.

Support determines finiteness: forward KL diverges when teacher-positive events have strictly zero student probability; reverse KL diverges in the opposite case. Finite-logit full softmax is normally positive, but truncation, grammar constraints, and numerical underflow introduce zeros. Smoothing changes the target, not just implementation stability.

Start with a teacher-text baseline after fixing checkpoints, templates, tokenizers, and sampling rules. Add probability supervision only where matching prefixes are accessible. Use teacher inference mode and detached targets, stable log-softmax, correctly shifted next-token labels, and masks excluding prompts and padding. Specify end tokens, length truncation, and whether reductions average tokens or responses.

Before training, check the implementation with small synthetic distributions. Identical teacher and student distributions should give approximately zero KL and soft gradient. Adding different common constants to their logits should leave results unchanged. Finite differences should agree with the analytic gradient. Compare valid positions for an answer alone and inside a padded batch to ensure padding does not alter targets. These checks establish local loss correctness, not improved student capability.

Cached distributions save recomputation but require storage, transfer, and invalidation. Online trajectories add generation and query costs. Compare teacher calls, training time, and deployment latency, not only student size. Distillation does not remove licensing or data-use obligations.

## 8. Evaluate Beyond Teacher Agreement

A teacher is supervision, not ground truth. Lower distillation loss means closer agreement with the specified teacher distribution. Systematic factual, permission, or reasoning errors can transfer faithfully. Long reasoning text does not certify each step, and agreement among teachers can reflect shared bias.

For verifiable tasks, independent labels, code tests, or human review can filter demonstrations while retaining rejection reasons. Filtering changes the training distribution: keeping only easy, tidy answers can discard difficult cases and uncertainty expressions. Audit rejected domains as well as retained examples.

A minimal comparison includes an ordinary supervised student, a teacher-text student, and soft-target or on-policy variants where interfaces permit. Keep initialization, prompt sources, and data budgets fixed; report teacher computation separately. Equal steps do not imply equal cost. Deduplicate evaluation by source so teacher-generated rewrites do not cross splits as supposedly new problems.

For a proposed application, consider a support assistant choosing between a refund, requesting documents, and human escalation, then explaining its decision. The teacher generates candidate answers; independent reviewers check actions and explanations against current rules rather than reward the teacher's tone. Retain missing-information requests, rule exceptions, and similar requests requiring different actions. This is an experimental design, not a measured business result.

A text-imitation student might explain refunds fluently while approving them without required evidence. Soft targets can convey relative action probabilities, but cannot repair a teacher that also ignores the evidence. On-policy prefix feedback can cover incorrect openings written by the student, yet remains unreliable if the teacher merely continues an inappropriate commitment. Evaluate action correctness, evidential support, and recovery from a mistaken commitment separately.

Define beforehand when escalation is allowed, when missing information requires a question, and which actions need approval from an external authorization system. Teacher imitation grants no execution permission. Keep both unconstrained generations and constrained action outputs in evaluation to distinguish language capability from interface safeguards. Untested rules and new domains remain unknown rather than becoming reliable by implication from an average score.

Measure independent correctness, format validity, unnecessary and necessary refusals, diversity, and error accumulation in long answers. Report reference-prefix local KL separately from free-generation outcomes. If only local KL improves, examine prefix coverage, termination, and teacher tails before pursuing still lower KL.

Match evaluation templates, decoding, output limits, and candidate counts. Token perplexities are not directly comparable across different tokenizers; use common text units and task outcomes where appropriate. Calibration requires clearly labeled events: local token probability is not the probability that a complete answer is correct. Teacher-only judging can reward imitation of style, so independent review remains necessary.

No training experiment or paper-performance numbers are reported here. The conclusions concern mechanisms: soft targets supply local directions, sequence approximations select paths, and on-policy imitation expands supervision over student-visited prefixes. Reliability within a deployment budget requires independent tests, not a prominent teacher or a distillation label.

## 9. Related Reading

[DeepSeek Architecture and Training](/en/posts/deepseek-architecture-and-training/) describes R1-generated data used to train students. This article supplies the loss and distribution mechanisms left implicit there.

Companion articles [LoRA Optimization, Scaling, and Multi-Adapter Capacity](/en/posts/lora-low-rank-updates-and-capacity/) and [Continual Learning: Retention and Replay](/en/posts/continual-learning-retention-and-replay/) address parameter-update constraints and preservation over time. Neither replaces checking teacher supervision.

## 10. References

1. Hinton, Vinyals, Dean. [Distilling the Knowledge in a Neural Network](https://arxiv.org/html/1503.02531v1). 2015, v1. Sections 2–2.1 cover soft targets, temperature, and the centered high-temperature approximation.
2. Kim, Rush. [Sequence-Level Knowledge Distillation](https://arxiv.org/html/1606.07947v4). EMNLP 2016, v4. Section 3 distinguishes word distributions, sequence objectives, and mode approximations.
3. Gu, Dong, Wei, Huang. [MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/html/2306.08543v6). ICLR 2024 work; this article uses the title and mechanisms of the 2026 v6 revision. Section 2 covers reverse KL and optimization.
4. Agarwal et al. [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/html/2306.13649v3). ICLR 2024, v3. GKD is the method introduced by this paper; Section 3.1 covers student prefixes and stopping gradients through sampling.
