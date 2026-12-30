---
title: "Confidence in Vision–Language Models: From Similarity Scores to Decision Risk"
description: "Separate similarity, generation probability, and correctness; derive temperature scaling and reliability measures; and connect a vessel-classification example to slices, review thresholds, and failure limits."
date: 2026-12-30T01:06:00Z
lang: en
translationKey: vision-language-calibration-and-decision-risk
tags: [Multimodal, Calibration, Temperature scaling, Decision risk, Evaluation]
---

A photograph contains a cup, a bowl, and a vase. A vision–language model gives “cup” the highest score, and an inventory system accepts that label. The question is no longer just whether the model can choose a word. If it reports ninety percent confidence, can the system use that number to accept the prediction automatically? Highest similarity, confident language, and trustworthy probability are different properties.

This article follows a frozen image–text classifier from scores to testable probabilities and then to action costs. Its public foundations are Guo et al. on neural network calibration [1], Pan et al. on field-aware calibration [2], and Vaicenavicius et al. on calibration evaluation [3]. The vessel task, numerical tables, and costs below are illustrative examples, not reproduced experiments or production measurements.

## 1. Define what the probability promises

Calibration must refer to an observable event. One possible event is “the top-ranked category is correct under a fixed vocabulary and labeling policy.” Correctness must be established by independent labels, rather than by whether an answer sounds plausible. With prediction $\hat y$, label $y$, and confidence $q$, the usual top-label calibration condition is:

$$
\Pr(y=\hat y\mid q=p)=p.
$$

This is a frequency statement across predictions: among examples receiving similar confidence, the correct fraction should be close to that confidence. A single prediction cannot establish calibration. One wrong prediction at ninety percent confidence does not by itself demonstrate miscalibration. Engineers need a collection of scores and independent outcomes to estimate deviations, either overall or within specified slices.

Vision–language systems make it particularly easy to confuse events. Image–text similarity measures agreement in a representation space. It has no automatic interpretation as a probability of correctness. A generative model's next-token probability describes a language distribution conditioned on context. An answer contains several tokens, and several phrasings can express the same fact. Multiplying or averaging token probabilities does not automatically produce a factual correctness probability.

Fix the category vocabulary, text templates, image preprocessing, and labeling policy before fitting a calibrator. For open-ended question answering, define a separate event such as “the complete answer satisfies a specified factual review rule,” and calibrate a scorer for that event. A temperature fitted for closed-set classification cannot simply be reinterpreted as the trustworthiness of an unrestricted answer.

## 2. What temperature scaling changes

Suppose a frozen model assigns scores $z_1,\ldots,z_K$ to $K$ candidate categories. The scores may come from scaled image–text similarities. Temperature scaling introduces a positive scalar $T$ into softmax:

$$
p_k(T)=\frac{\exp(z_k/T)}{\sum_{j=1}^{K}\exp(z_j/T)}.
$$

Guo et al. [1] study this simple post-processing method: minimize negative log-likelihood on a separate calibration set while updating only the temperature. A temperature above one generally flattens the distribution; a temperature below one sharpens it. Positive temperature preserves the ranking of classes within each example, so its predicted class and classification accuracy remain unchanged.

There are two qualifications. The invariant is the argmax within an example. In a multiclass problem, the ordering of maximum probabilities across different examples need not remain unchanged. Also, temperature rescales existing scores. It cannot recover an object the visual encoder failed to recognize, fix a defective vocabulary, or settle an ambiguous labeling policy. Making a wrong prediction less confident can improve risk management without improving recognition.

A single scalar may also be insufficient when categories or image conditions have different biases. More flexible mappings are possible, but extra parameters require independent data and appropriate regularization. Choose their complexity by probability quality on data excluded from fitting, rather than by the attractiveness of a training-set reliability diagram.

## 3. Calibration, discrimination, and prediction quality

A model that always emits category base rates may be calibrated yet unable to distinguish easy from difficult examples. A model with strong class rankings may be systematically overconfident. Calibration asks whether probability agrees with frequency, discrimination asks whether scores separate outcomes, and accuracy asks whether the final category is correct. These properties interact but do not substitute for one another.

Negative log-likelihood and the multiclass Brier score are strictly proper scoring rules: the true conditional probability minimizes expected loss. Their empirical forms are:

$$
\mathrm{NLL}=-\frac1N\sum_i\log p_{i,y_i},\qquad
\mathrm{Brier}=\frac1N\sum_i\sum_k(p_{ik}-\mathbf1[y_i=k])^2.
$$

They evaluate complete probabilistic predictions and include factors such as resolution. They should not be described as pure calibration errors. NLL is especially sensitive when the true class receives a very small probability; Brier scores the entire vector. Either should be accompanied by accuracy and slices to understand the source of an improvement.

| Observation | Question it answers | What it cannot establish alone |
| --- | --- | --- |
| Accuracy | How often is the selected category correct? | Whether 0.9 confidence means 0.9 correctness |
| NLL / Brier | How good is the complete probability prediction? | Calibration in every condition |
| Reliability plot / ECE | What frequency discrepancy appears after binning? | A guarantee independent of binning |
| Risk–coverage curve | What error remains when some predictions are accepted? | Validity of a future deployment threshold |

Vaicenavicius et al. [3] distinguish calibration concepts and their estimation. Checking only the probability of the winning label imposes a weaker requirement than calibrating the full multiclass vector. The probability assigned to “not cup” might still be distributed incorrectly between bowl and vase without appearing in a top-label plot.

## 4. How reliability plots can mislead

A reliability diagram groups confidences into bins and compares each bin's average confidence with its accuracy. A common expected calibration error is:

$$
\mathrm{ECE}=\sum_b\frac{|B_b|}{N}\left|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\right|.
$$

This is intuitive, but the result depends on binning, sample size, and the event being checked. Large bins can cancel overconfidence against underconfidence. Small bins can show substantial sampling noise. Improving ECE merely by changing the number of bins is not an improvement to the model. Reports should specify equal-width or equal-frequency bins, their count, and the number of examples in each.

Mixtures can hide problems too. Underconfidence on ordinary photographs and overconfidence on reflective photographs may cancel in an aggregate plot. Pan et al. [2] discuss subgroup discrepancies hidden by overall calibration in a field-aware setting. That motivates examining predefined visual slices such as reflection, occlusion, capture conditions, and category; it does not mean their paper studied vessel classification.

Slicing creates its own statistical burden. Repeatedly searching for the worst tiny subgroup can select noise. Define a small set of slices from plausible failure mechanisms before evaluation, retain an independent test set, show sample counts, and report suitable uncertainty intervals. A few images with one hundred percent observed accuracy do not justify a strong reliability promise.

## 5. A complete vessel-classification example

Consider three fixed categories: cup, bowl, and vase. The labeling policy assigns the category of the main vessel. Images with no identifiable main object are outside the task and use a separate handling path. Split data by capture batch before fitting so that adjacent photographs of the same object do not appear in both calibration and test data. Freeze category descriptions and the base model, then fit temperature on calibration data.

The following table only illustrates how to read reliability results. Each row contains one hundred independent test images, and all numbers are invented for teaching. They cannot estimate the performance of a real system:

| Image condition | Mean maximum probability | Correct images | Observed correct fraction |
| --- | --- | --- | --- |
| Ordinary lighting | 0.80 | 82 | 0.82 |
| Strong reflection | 0.90 | 65 | 0.65 |
| Partial occlusion | 0.70 | 68 | 0.68 |

The reflection slice reveals overconfidence. A global temperature might reduce this discrepancy while making ordinary images too conservative. Compare NLL, Brier, and slice curves before and after calibration on the same untouched test set, rather than merely checking whether the highest score decreases. If reflection causes serious recognition errors, better capture conditions or a different model may be required.

The labeling protocol is central to this example. If annotators repeatedly disagree about a decorative object with both cup-like and vase-like features, probability evaluation includes uncertainty in the task itself. Resolve category boundaries and separately record ambiguous cases before attributing every discrepancy to score scale.

## 6. From probability to an action threshold

Calibration alone does not justify “accept anything above ninety percent.” A threshold should reflect error costs. Let $C_e$ be the cost of accepting an incorrect classification and $C_r$ the cost of human review. In a simplified binary correctness model, assume review produces a correct result. Acceptance has expected cost $(1-q)C_e$, while review costs $C_r$. Accept when:

$$
q\ge 1-\frac{C_r}{C_e}.
$$

With illustrative cost units $C_e=20$ and $C_r=2$, the threshold is 0.9. This is not a universal safety standard. Different misclassifications can have different consequences, reviewers can make errors, and waiting costs can depend on load. A fuller system specifies a cost matrix over actions and true categories and computes probability-weighted expected cost for each action.

If the objective is the error fraction among accepted predictions, evaluate selective risk. Raising a threshold reduces coverage and may reduce error, but that relationship must be measured on independent test data and checked by condition. Top-label calibration does not automatically imply calibration after every additional filter. Evaluate the accepted population again when a new selection rule is introduced.

This differs from conformal prediction. Conformal methods typically construct sets with marginal coverage properties, whereas probability calibration seeks numerical agreement with event frequency. The two can be combined, but a high-coverage set does not imply correct probabilities for its members, and a calibrated probability does not automatically carry a finite-sample coverage guarantee.

## 7. Treat the calibrator as a versioned model

Even a one-parameter calibrator should be saved alongside the base model, candidate text, preprocessing, label policy, and data version. Changing image cropping or category descriptions changes the score distribution; an old temperature should not be presumed valid. Logs should retain model version, raw scores or sufficient information to reconstruct probabilities, calibrator version, and final action.

Parameterizing $T=\exp(\tau)$ keeps temperature positive during NLL minimization. Use a numerically stable log-softmax rather than directly exponentiating very large scores. The calibration set supports fitting and necessary model selection; the final report belongs to a separate test set. An image used to tune a method cannot also count as untouched evidence.

For generated answers, a scorer may consume the image, question, and complete answer and predict whether a factual rule is satisfied. Its output can then be calibrated for that event. Reliability still depends on whether the scorer detects visual mistakes. Fluent language does not replace factual labels, so evaluation should include natural-sounding answers that misidentify the object.

An API should state its scope. “Top-label probability for fixed three-class vessel recognition” is more actionable than an unspecified “confidence.” Softmax distributes probability over the supplied vocabulary even when an image contains an unknown object. Define a separate out-of-task detector, abstention mechanism, or review route; probabilities summing to one do not mean the vocabulary covers the world.

Review feedback also needs an independent sampling policy. If only low-confidence images receive labels, subsequent data overrepresent difficult cases and cannot directly estimate calibration across all traffic. Within a defined budget, randomly review some accepted images and retain the sampling rule. This supports evaluation of both the accepted population and overall input without silently changing the probability promise through selective feedback.

## 8. Design an evaluation that supports the decision

A useful comparison includes raw scores, a global temperature, and more flexible methods only where data support them. All methods use the same test set, vocabulary, and labeling policy. Report accuracy, NLL, Brier, reliability diagrams with counts, and coverage and error at deployment-relevant thresholds. Avoid selecting a favorable metric and turning it into a general victory claim.

Respect dependencies in the data. Consecutive photographs can be highly similar, so random image-level splitting may make evaluation too easy. Splitting by object or capture batch better represents new objects or capture conditions. Uncertainty estimation should also respect batch structure instead of treating repeated views as completely independent evidence.

For slice comparisons, define grouping rules and minimum sample sizes in advance. Rare categories may require wider uncertainty intervals or postponing an automatic acceptance threshold. Insufficient data is an evaluation finding; merging difficult categories away should not conceal it.

Finally, measure action-level value. A calibrator can improve NLL without improving a particular workflow under its costs and review budget. Conversely, threshold tuning can produce a short-term operational gain even when probabilities remain unreliable. Showing probability quality together with action cost explains what the post-processing actually accomplishes.

## 9. Limits: probabilities are conditional promises

Temperature scaling is most appropriate for scale errors in existing classification scores. It does not resolve every uncertainty. New devices, unusual viewpoints, vocabulary changes, and labeling changes can break the calibration relationship. Low ECE on an old test set does not rule out highly confident errors on out-of-distribution images. Drift monitoring needs subsequently obtained labels; average confidence alone detects only some changes.

Flexible calibration has limits too. Separate slice mappings may reduce subgroup bias but overfit scarce data, and deployment must identify each slice reliably. An image may be reflective, occluded, and from a rare class simultaneously; combining mappings requires a defined policy. Adding unlimited local calibrators cannot justify a claim to cover all conditions.

For a vision–language system, the value of calibrated probability is converting the vague statement “the model is confident” into a frequency promise that can be tested. Define the event, freeze the score interface, calibrate and evaluate independently, and connect the result to action costs. This does not eliminate visual errors, but it makes the risk assumed within the stated scope clearer.

Continue with [conformal prediction and decisions](/en/posts/conformal-prediction-coverage-and-decisions/) for set guarantees, [vision–language hallucination](/en/posts/vlm-hallucination-causes-and-mitigation/) for visual error mechanisms, and [optimal transport for image distributions](/en/posts/optimal-transport-for-image-distributions/) for another distribution-level evaluation tool.

## 10. Public references

1. Guo, Pleiss, Sun, Weinberger. **On Calibration of Modern Neural Networks**. This article uses arXiv v2 for temperature scaling and evaluation: [paper](https://arxiv.org/abs/1706.04599v2).
2. Pan et al. **Field-aware Calibration: A Simple and Empirically Strong Method for Reliable Probabilistic Predictions**. This article uses arXiv v3 for subgroup calibration ideas, without transferring its application experiment results: [paper](https://arxiv.org/abs/1905.10713v3).
3. Vaicenavicius et al. **Evaluating Model Calibration in Classification**. This article uses arXiv v2 for calibration concepts, estimation, and testing: [paper](https://arxiv.org/abs/1904.01685v2).
