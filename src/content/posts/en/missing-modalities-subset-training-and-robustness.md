---
title: "Missing Modalities: Subset Training and Conditional Risk"
description: "Use ModDrop, EmbraceNet, and multimodal VAEs to distinguish unavailable inputs from poor-quality observations, model missingness, and evaluate robustness across input subsets."
date: 2026-12-29T01:42:00Z
lang: en
translationKey: missing-modalities-subset-training-and-robustness
tags: [Missing modalities, Multimodal learning, ModDrop, Conditional risk, Robustness]
---

A multimodal model sees images, audio, and sensor measurements during training but may receive only two of them at deployment. Replacing the absent input with zeros keeps the program running. It does not preserve the meaning of the prediction: the system must reason from available evidence rather than pretend that a complete observation merely contains small values.

This article draws on ModDrop by Neverova and colleagues [1], EmbraceNet by Choi and Lee [2], and the multimodal VAE by Wu and Goodman [3]. The central issue is conditional risk across available input subsets, rather than another introduction to fusion interfaces. Every environmental-monitoring scene and failure arrangement below is an illustrative design, not an experimental result.

## 1. An absent input is different from a poor-quality input

Blurred images, noisy audio, and disconnected sensors can all reduce performance, but a disconnected sensor supplies no corresponding evidence. A measured zero can mean stillness or low concentration; a missing value means no observation. If both share an encoding, the model cannot determine whether to trust the value or exclude the modality.

Represent availability by $m\in\{0,1\}^K$, where $m_k=1$ means modality $k$ is observed. Write prediction as $f_\theta(x_{\mathrm{obs}},m)$, with only observed inputs in $x_{\mathrm{obs}}$. A mask separates states, but can itself become a shortcut. Adding it to an interface does not complete a robustness design.

Poor quality requires another convention. Is low-signal audio available but unreliable, or below a threshold for use? Training and evaluation must share that definition. Otherwise, two systems may report the same missing-input rate while sending very different evidence into their encoders.

An input-state contract should define observation windows, synchronization tolerances, missingness semantics, and behavior when every input is absent. This task-level agreement is often more valuable than immediately changing the fusion module. It can be specified without exposing any particular platform implementation.

## 2. The best complete-input model may fail on important subsets

Let $S$ be an available modality set. Its conditional risk is:

$$
R_S(\theta)=\mathbb E[\ell(f_\theta(X_S,S),Y)\mid M=S].
$$

Complete-input evaluation measures only $R_{\{1,\ldots,K\}}$. Deployment risk averages across subsets: $R_{\mathrm{deploy}}=\sum_S p_{\mathrm{deploy}}(S)R_S$. Overall performance can change when availability frequencies change even if every subset’s performance remains fixed. A strong complete-input score is therefore insufficient.

There are $2^K-1$ nonempty subsets for $K$ modalities. This grows quickly. It need not imply training one model for every subset, but evaluation still needs to cover important states. Options include shared encoders trained on multiple subsets and dedicated baselines for a few critical combinations. State budget limits rather than treating untested combinations as safe.

The conditional data distribution matters as much as the subset. If a sensor disconnects mainly in unusual environments, labels among missing-input examples may differ from labels among complete examples. Randomly removing a modality from complete observations tests information loss, not the entire real disconnection process. Report these experiments separately.

## 3. Missingness assumptions determine what masking can simulate

Missing completely at random assumes absence is independent of content and labels. Conditional random missingness permits dependence on observed information. Non-random missingness can depend on unobserved content. These are modeling assumptions, not facts identifiable from an availability vector alone. The data-generation process is usually needed to assess them.

In an illustrative indoor task, audio might be intentionally disabled or fail more often in particularly noisy conditions. In the latter case, “audio missing” carries a scene signal. A model that scores well by using the mask has not necessarily learned to reason from the remaining sensors. The association may disappear under another disabling policy.

Train a mask-only baseline to measure that association. Also compare outputs when remaining observations are fixed but the availability representation changes, and evaluate across sources or devices. Missingness can carry legitimate information, but its use requires an explicit stability assumption rather than a universal claim.

Complete-case masking also inherits selection bias: complete examples may come from easier-to-observe situations. Matching masking frequencies to deployment does not necessarily match the content distribution within missing cases. Where reliable labels are unavailable, acknowledge the identification limit. Imputed values cannot establish that unknown truth has been recovered.

## 4. ModDrop exposes training to whole-modality absence

ModDrop studies randomly dropping input modalities so that training encounters different available combinations [1]. Unlike elementwise dropout, an entire modality can be removed, preventing permanent reliance on the strongest input. The paper evaluates particular multimodal recognition settings; it does not guarantee robustness for every task.

A simplified subset-training objective samples $S\sim q(S)$ and minimizes $\mathcal L=\mathbb E_{S\sim q}\mathbb E_{X,Y}[\ell(f_\theta(X_S,S),Y)]$. This expresses the general training principle rather than reproducing every detail of ModDrop. The distribution $q$ controls which missing-input states receive learning opportunities.

Always retaining the strongest modality can leave weaker branches unable to solve the task independently. Excessive masking can degrade complete-input performance. Preserve some complete examples while ensuring meaningful coverage of important single modalities and combinations. Choose probabilities using expected availability and decision costs, not an unexplained universal default.

Physical absence and zero-vector simulation also differ. An encoder can produce nonzero features from zero input, and normalization may change its statistics. Check whether the absent branch is actually excluded or contributes a fixed pseudo-feature. The masking location during training must agree with the absence mechanism during serving.

## 5. EmbraceNet selects features probabilistically from available branches

EmbraceNet maps modality-specific representations to compatible dimensions and selects feature sources probabilistically [2]. Its docking and embracement layers are central to that mechanism. Rather than concatenating every input, it chooses which available representation supplies each fused coordinate.

Let $p_k$ be a base selection probability and $m_k$ availability. Renormalization over available branches can be written as:

$$
\tilde p_k=\frac{m_kp_k}{\sum_jm_jp_j}.
$$

For coordinate $i$, draw $J_i\sim\mathrm{Categorical}(\tilde p)$ and set $z_i=h_{J_i,i}$. This is a simplified statement of the mechanism. If the denominator is zero, no modality is available and the formula is undefined. The system needs a separate no-evidence path; an arbitrary constant should not disguise the case as ordinary fusion.

Random selection encourages compatible representations but does not guarantee semantic alignment. Uniform selection can reduce quality if one branch is weak or biased. Availability is not reliability: an observed input need not deserve equal trust. Quality assessment and task-level validation remain necessary.

Record and evaluate inference randomness. Repeated sampling can reveal output variation, but that variation is not comprehensive predictive uncertainty or a calibrated confidence interval. A deterministic approximation changes the behavior relative to stochastic training and needs its own validation across missing-input combinations.

## 6. A multimodal VAE forms a posterior from visible evidence

Wu and Goodman use a shared latent variable and a product-of-experts construction for combining available modality information [3]. Their generative assumption makes modalities conditionally independent given the latent variable. An absent input contributes no corresponding posterior evidence rather than being forced into a definite observation.

Under the paper’s expert construction, write $q(z\mid X_S)\propto p(z)\prod_{k\in S}\tilde q_k(z\mid x_k)$. Each $\tilde q_k$ denotes an expert defined by that construction. Do not multiply arbitrary single-modality posteriors that already incorporate a prior and then add the prior again. Gaussian expert precisions combine additively, allowing consistent observations to concentrate the posterior.

Concentration can also be misleading. An overconfident expert or conflicting input may pull the result toward an incorrect latent explanation. Conditional independence is a substantive assumption, and correlated sensor noise may violate it. Latent dimension, training subsets, and decoding objectives all require validation.

Generating an absent modality is conditional prediction, not recovery of unknown truth. Generating plausible audio from temperature and images describes a distribution compatible with those observations. Treating the generated audio as new independent evidence double-counts information and understates uncertainty. Keep imputation distinct from measurement throughout the decision process.

## 7. A complete example: deciding with three environmental inputs

Consider an illustrative classifier using images, audio, and temperature to recommend whether an indoor situation needs further inspection. No real person, device, or business dataset is implied. Labels follow explicit observable criteria, and the model recommends inspection rather than proving that an absent audio event cannot exist.

Train single-modality and complete-input baselines before a shared subset-trained model. Evaluate complete input, missing image, missing audio, temperature only, and all-inputs-missing states. The last state returns a fixed “insufficient input” response and is reported separately from ordinary prediction accuracy.

Use two missingness tests. Random masking removes inputs from the same complete examples to measure information loss. Contextual missingness selects absence using openly specified environmental conditions to test distribution changes. Both need controls for crop and label leakage, and artificial mechanisms must be clearly labeled.

| State | Main question | Essential comparison |
| --- | --- | --- |
| Complete inputs | Does fusion add value? | Strongest single modality |
| Audio absent | Is remaining evidence sufficient? | Same example with complete input |
| Temperature only | Is certainty excessive? | Temperature-specific model |
| Contextual absence | Is the mask a shortcut? | Mask-only prediction |
| Every input absent | Does normal inference stop? | Fixed no-evidence response |

Inspect errors by absence cause as well as subset. “Audio absent” may combine intentional disabling with signal failure, whose remaining evidence and label distributions differ. Evaluation on only one cause supports only a restricted conclusion. This procedure does not assume any of the three methods will win.

Check temporal misalignment too. A temperature reading exists, but a reading from an earlier window is not automatically valid evidence for the current scene. Confusing existence with synchronized validity can make a missingness test pass while the model relies on stale information. An illustrative test can vary time offsets separately and verify exclusion under the agreed synchronization rule.

For an unresolved case, the system may recommend acquiring the most informative modality. That is a separate action from predicting a label and needs an assessment of acquisition cost and expected information value. If another recording still cannot distinguish the states, acknowledge insufficient task evidence rather than repeatedly requesting input. Do not attribute the acquisition policy’s benefit to the original classifier.

## 8. Measure average risk, weak subsets, and confidence

Deployment-weighted averages describe common operation; the weakest critical subset describes an important boundary. Report both. Give an uncertainty range for sparsely sampled subsets and state the statistical method. A combination with no evaluation examples must not be recorded as having zero errors.

Assess confidence within major subsets. Scores calibrated on complete observations can be overconfident when only one modality remains. Evidence-dependent abstention thresholds may be useful, but require explicit costs and independent validation. High abstention can improve accuracy among accepted predictions, so report coverage alongside error.

With many subsets, stratify sampling and prioritize frequent, costly, and information-poor states. If training minimizes worst-case risk, define the exact family of subsets over which “worst” is taken. It cannot quietly include every unknown future distribution. Preserve separate results for complete cases, random masking, and actual missing cases.

For a proposed deployment policy, recompute the weighted result when availability frequencies change rather than relying on a historical aggregate. Keep the same subset-level results visible so reviewers can tell whether a change came from better prediction or simply a different mixture of examples. This makes operational comparisons more interpretable.

If increased absence happens to exclude difficult examples, aggregate accuracy can rise without improved robustness. Keep statistical definitions fixed rather than choosing favorable denominators for each new distribution. Also compare paired predictions before and after adding a real observation. Added evidence need not help every case because it can be noisy or conflicting, but persistent degradation points to alignment, encoder quality, or fusion-training problems.

Select thresholds on validation data under explicit decision costs, then freeze them for independent evaluation. Do not repeatedly tune against the test subsets. Where a rare subset has too little validation evidence, use a conservative fixed policy or decline support and state the limitation. Fitting a complicated threshold for every combination can simply introduce another form of small-sample overfitting.

## 9. Robustness does not create absent evidence

ModDrop changes training exposure, EmbraceNet changes fusion, and multimodal VAEs change latent evidence modeling. They can inspire combinations, but stacking modules does not solve the missingness mechanism by itself. Validate task semantics, subset coverage, and simple baselines before claiming gains from complexity.

Every method is limited by remaining information. If only the absent modality determines a label, training cannot recover a definite answer from unrelated observations. A model may use priors or recommend collecting another input, but those actions must remain distinct from conclusions supported by current evidence. “Insufficient information” is a legitimate decision state.

Availability changes also challenge training–serving consistency. Encoder versions, time windows, and mask semantics can invalidate earlier evaluations. Monitor subset frequencies and conditional errors rather than overall prediction volume alone. If reliable labels for true missing-input situations are unavailable, retain that limitation and gather subsequent evidence.

## 10. Public sources and further reading

1. Neverova et al., [ModDrop: Adaptive Multi-Modal Gesture Recognition](https://arxiv.org/abs/1501.00102), using v2.
2. Choi and Lee, [EmbraceNet: A robust deep learning architecture for multimodal classification](https://arxiv.org/abs/1904.09078).
3. Wu and Goodman, [Multimodal Generative Models for Scalable Weakly-Supervised Learning](https://papers.nips.cc/paper/2018/hash/1102a326d5f7c9e04fc3c89d0ede88c9-Abstract.html), NeurIPS 2018.

Continue with [audio language models and acoustic evidence](/en/posts/audio-language-models-and-acoustic-evidence/) for using an available recording, [conformal prediction](/en/posts/conformal-prediction-coverage-and-decisions/) for coverage assumptions, and [open embeddings across five modalities](/en/posts/open-embeddings-across-five-modalities/) for shared representation spaces.

<style>
  .reading-sheet table { overflow-wrap: normal; }
</style>
