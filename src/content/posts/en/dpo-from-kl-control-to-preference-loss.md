---
title: "DPO: From KL-Regularized Reward Optimization to Preference Loss"
description: "Derive DPO through a Lagrangian, reward-policy inversion, and Bradley–Terry cancellation, then examine sequence probabilities, fixed references, noisy preferences, and generation evaluation."
date: 2026-12-22T00:51:00Z
lang: en
translationKey: dpo-from-kl-control-to-preference-loss
tags: [DPO, Preference Optimization, Post-Training, KL Divergence]
---

Why can choosing between two answers directly update a language model? DPO starts with an invertible expression for the optimal policy under KL-regularized reward optimization. Substituting that expression into a preference model cancels an otherwise intractable normalization term. What remains is a loss computed from sequence log-probabilities.

This article covers the original sigmoid DPO objective. Its mathematical assumptions, training behavior, and generation quality need separate checks. The cooking answers and numerical values below are constructed illustrations, not training experiments or model measurements.

## 1. What a Preference Pair Tells Us

A training example is $(x,y_w,y_l)$: for the same prompt $x$, an annotator prefers $y_w$ to $y_l$. This supplies neither an absolute quality score nor a correct label for every token. Both answers can be good, or both can be wrong.

Consider a prompt stating, “For this question, one tablespoon is fifteen milliliters. Convert two tablespoons of oil.” The preferred answer says, “Two tablespoons are thirty milliliters, using the stated conversion.” The rejected answer says, “Two tablespoons are twenty milliliters.” Specifying the unit convention avoids regional ambiguity. Keeping the answers similar helps isolate arithmetic correctness from verbosity and presentation.

Real comparisons often mix these factors. A correct short answer might lose to a detailed wrong answer because an annotator values explanation. Without a recorded preference rationale, training cannot reliably separate those criteria. Define the desired comparison rule before collecting examples.

Unlike the online sampling and advantage estimation described in [From Reinforcement Learning to GRPO](/en/posts/reinforcement-learning-to-grpo/), standard offline DPO computes gradients on fixed answer pairs. It needs neither fresh generations at every update nor an explicitly trained reward model. Reward assumptions remain in the preference model and policy parameterization, as developed in [Rafailov et al., version 2](https://arxiv.org/html/2305.18290v2).

## 2. Derive the KL-Regularized Optimum

Fix a prompt and write $p_y=\pi(y\mid x)$, $q_y=\pi_{\mathrm{ref}}(y\mid x)$, and $r_y=r(x,y)$. On a finite response set, assume $q_y>0$ and $\beta>0$. Optimize

$$
\max_p\ \sum_y p_y r_y-\beta\sum_y p_y\log\frac{p_y}{q_y},
\qquad \sum_y p_y=1.
$$

The KL direction is from the current policy to the reference. Reward favors high-scoring responses; regularization penalizes distributional departure. This objective concerns the whole response distribution, not one observed pair.

Introduce a multiplier $\lambda$ for normalization:

$$
\mathcal{L}(p,\lambda)=
\sum_y p_y r_y-\beta\sum_y p_y\log\frac{p_y}{q_y}
+\lambda\left(\sum_y p_y-1\right).
$$

Differentiating with respect to $p_y$ gives

$$
r_y-\beta\left(\log\frac{p_y}{q_y}+1\right)+\lambda=0.
$$

Thus $p_y=q_y\exp(r_y/\beta)\exp(\lambda/\beta-1)$. The last factor is shared by all responses. Normalization determines it:

$$
\pi^*(y\mid x)=
\frac{\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)}{Z(x)},
\qquad
Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta).
$$

Negative KL is strictly concave on the simplex, so under these assumptions the stationary point is the unique optimum. An infinite variable-length sequence space requires further conditions, including finite $Z(x)$. If the reference assigns zero probability somewhere, a finite-KL policy cannot place positive mass there. The derivation operates within reference support.

## 3. Invert the Policy into a Reward

Taking logarithms and rearranging yields

$$
r(x,y)=
\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
+\beta\log Z(x).
$$

Reward becomes a log-probability ratio plus a prompt-dependent constant. Adding the same reward to every response for one prompt does not change its optimal policy: the common exponential factor cancels during normalization. Preference comparisons cannot identify this reward offset.

DPO replaces $\pi^*$ with a trainable policy $\pi_\theta$, defining an implicit reward

$$
\hat r_\theta(x,y)=
\beta\log\frac{\pi_\theta(y\mid x)}
{\pi_{\mathrm{ref}}(y\mid x)}.
$$

This provides a trainable reward parameterization. It does not prove that every neural network trained on finite comparisons reaches the exact optimum of an underlying reward problem. Capacity, data coverage, and optimization error still matter; preferences may not even fit one consistent scalar reward.

A high implicit reward means a large probability increase relative to the reference. It does not imply high absolute response probability or verified correctness. A response that was extremely unlikely under the reference can receive a high score after a large proportional increase. Logs should distinguish absolute sequence likelihood from relative change.

## 4. Bradley–Terry Cancels the Partition Function

The Bradley–Terry model assumes

$$
P(y_w\succ y_l\mid x)=
\sigma(r(x,y_w)-r(x,y_l)),
\qquad \sigma(z)=\frac{1}{1+e^{-z}}.
$$

This uses a unit-scale logistic preference model. An additional preference temperature would require an explicit reward-scale convention.

Substitute the inverted reward. Both responses share $\beta\log Z(x)$, so it cancels. Define $\Delta_\theta(x,y)=\log\pi_\theta(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x)$. Then

$$
z_\theta=\beta\left[
\Delta_\theta(x,y_w)-\Delta_\theta(x,y_l)
\right],
$$

$$
L_{\mathrm{DPO}}(\theta)=
-\mathbb E_{(x,y_w,y_l)\sim D}\log\sigma(z_\theta).
$$

This is the original binary negative log-likelihood. We avoid enumerating responses to compute $Z(x)$, but still evaluate both complete conditional response probabilities under both policies. Cancellation requires the same prompt and reference distribution; unrelated prompts cannot be substituted into this comparison.

For one pair,

$$
\nabla_\theta\ell=
-\beta\sigma(-z_\theta)
\left[\nabla_\theta\log\pi_\theta(y_w\mid x)
-\nabla_\theta\log\pi_\theta(y_l\mid x)\right].
$$

Poorly separated pairs receive more weight; a large positive margin reduces the weight. The local direction encourages the preferred response relative to the rejected one. Shared parameters couple other responses and prompts, however, so this does not guarantee that every preferred response becomes more probable after every update.

## 5. A Numerical Margin and a Counterexample

Suppose policy sequence log-probabilities for a cooking pair are $-6$ and $-8$, while reference log-probabilities are $-7$ and $-7$. These hypothetical values are unrelated to the actual tokenization of the example sentences. With $\beta=0.2$,

$$
\Delta_w=1,\quad\Delta_l=-1,\quad
z=0.2(1-(-1))=0.4.
$$

The preference model gives $\sigma(0.4)\approx0.599$, and

$$
-\log\sigma(0.4)=\log(1+e^{-0.4})\approx0.513.
$$

That comparison probability is not the probability that the conversion is correct, nor the probability that the next generation will be correct. It is not a measured satisfaction rate.

Now consider two hypothetical checkpoints. Initially both policy log-probabilities are $-7$, matching the fixed reference. The margin is zero and the loss is about $0.693$. Later the preferred response has log-probability $-8$, while the rejected response has $-10$. Their relative changes are $-1$ and $-3$, giving the same margin $0.4$ and loss about $0.513$.

Both absolute likelihoods fell while preference loss improved. Probability mass can move to responses outside the pair, so normalization is respected. This compares two states allowed by the objective; it does not claim a particular gradient step must follow that trajectory. Generation may now favor a third answer whose quality the pair never assessed.

## 6. Sequence Scores, Masks, and a Fixed Reference

For an autoregressive model,

$$
\log\pi_\theta(y\mid x)=
\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t}).
$$

Teacher forcing evaluates the supplied answer tokens. Prompt tokens provide context but do not contribute to this response sum; padding contributes nothing. A typical implementation takes vocabulary `log_softmax`, gathers target-token scores with the correct causal shift, applies the response mask, and sums. An off-by-one shift scores the wrong event.

For a complete terminated response, include EOS or the template's ending token according to the dataset convention. Stopping is a generation decision. A response cut at the length limit is not an observed normal termination; appending EOS indiscriminately changes its meaning. Cleaning, tokenization, and training must share one termination convention.

Original DPO uses a sequence sum. Dividing by response length changes the objective, rather than merely stabilizing arithmetic. Length affects likelihoods, human preferences, and generation cost. Report its distribution explicitly. For multi-turn data, specify whether the comparison concerns the final turn conditional on history or a complete trajectory.

The reference remains fixed and receives no gradients. Cached reference scores must be tied to the model, tokenizer, chat template, truncation rules, and masks. Reusing a cache after changing inputs subtracts probabilities for different conditional events. Verify that disabling or freezing an adapter actually produces the intended reference.

The [TRL DPO documentation](https://huggingface.co/docs/trl/dpo_trainer) describes reference precomputation and multiple loss options. Check the configured objective rather than infer it from the trainer's name. Small numerical checks should confirm zero relative margin when policy equals reference, padding invariance, and sign reversal when pair labels swap. These test implementation consistency, not annotation truth.

## 7. Beta and Noisy Preferences

In the reward objective, holding reward scale fixed, larger $\beta$ strengthens KL regularization and keeps the exact optimum closer to the reference. In the DPO loss, beta also scales the classification margin and gradient. Holding model probabilities fixed, increasing it sharpens the sigmoid for nonzero margins; at zero margin the gradient coefficient is $\beta/2$.

These statements hold different quantities constant. Neither justifies saying that smaller beta always makes training more conservative. Beta is not generation temperature. Actual movement depends on initialization, learning rate, update count, and label consistency. Select it using held-out preference loss alongside probability changes and generated outputs.

Repeated deterministic winner labels encourage the logistic margin to keep growing, potentially chasing extreme confidence on separable finite data. If a comparison's preferred-answer frequency is $\rho\in(0,1)$, an ideal soft-label cross-entropy is minimized at $z=\log(\rho/(1-\rho))$. Genuine uncertainty corresponds to a finite margin.

Disagreement need not be random label flipping. Annotators may use different criteria, or preferences may depend on context. Turning ties into forced winners creates false certainty; retaining only unanimous comparisons changes the data distribution. Record disagreement reasons and review suspect labels.

A scalar reward also imposes consistency on comparisons. For one prompt, a stable cycle in which A beats B, B beats C, and C beats A cannot give all three comparisons positive scalar reward differences. A probabilistic model can accommodate noisy outcomes, but it cannot make every edge a certain victory. Investigate whether annotation criteria and context stayed consistent before attributing these conflicts to an optimizer that failed to converge. Repeated comparisons can help distinguish occasional disagreement from a systematic change in what reviewers value.

[Azar et al.'s IPO paper](https://arxiv.org/abs/2310.12036v2) examines preference modeling and overfitting and develops a different objective. It motivates checking logistic assumptions and deterministic labels, not a claim that IPO always beats DPO. Label smoothing or changing losses requires a noise assumption and does not replace factual or safety review.

## 8. Offline Coverage Limits the Comparisons Learned

Mathematical reference support differs from dataset coverage. A correct answer can have tiny but nonzero reference probability, satisfying the derivation's support condition, while never appearing in training comparisons. Offline DPO then lacks direct evidence that this answer is preferable.

The fixed dataset constrains collected prompts and pairs. At deployment, changed prompts or newly generated responses may fall outside that coverage. Comparing two stylistic variants of the same arithmetic mistake may not teach unit conversion to a model lacking that capability. A useful starting model and capability-discriminating examples matter.

Pair provenance can create shortcuts. If winners almost always come from one model and losers from another, templates and stock phrases can predict labels. Record generation sources, control formatting within prompts, and compare stylistically similar answers with different factual content. The cooking example isolates one factor; it is not a complete collection plan.

Shared representations can still generalize beyond observed answers. The limitation is absence of direct preference constraints, not impossibility of learning anything unseen. Collecting current-policy generations and new annotations can improve coverage, but adds collection cost and selection bias. This is data iteration, not exploration automatically supplied by the fixed-data objective.

## 9. Evaluate Generation, Not Only Pair Accuracy

Start with held-out comparisons separated by prompt or task family. Report the fraction with $z>0$, tie handling, negative log-likelihood, and margin distributions. Track preferred and rejected absolute sequence log-probabilities separately. Randomly splitting individual pairs can leak near-duplicate responses to the same prompt across training and evaluation.

Then generate answers to unseen prompts with both candidate and reference policies. Fix and record sampling temperature, decoding method, maximum length, and stopping rules. Ranking supplied answers and sampling from the full response distribution are different tasks. Pair accuracy cannot substitute for end-to-end quality.

For cooking questions, verify conversions against explicitly stated unit definitions, preservation of assumptions, and irrelevant instructions. Broader evaluation needs task and difficulty slices, separating automatically verifiable facts from expression quality requiring human judgment. Blind reviewers to model identity, randomize display order, retain ties and disagreements, and report uncertainty.

Length slices should cover short answers, long answers, and length-limit truncations, with both quality and token cost. Verbosity can hide mistakes; excessive brevity can omit necessary qualifications. Safety slices should distinguish appropriate refusal, over-refusal on benign requests, and unsafe assistance on dangerous ones. An average win rate can cancel these opposing changes.

Repeated generations for one prompt are not fully independent task examples. Estimate uncertainty by aggregating or resampling at the prompt level so that this dependence is preserved. Use validation data to select checkpoints and a separate test set for the final comparison. If long-answer preference improves while short-answer factual accuracy declines, report the tradeoff rather than displaying only a favorable pooled number. Keep the evaluation rubric fixed across checkpoints; changing the judging standard while changing the policy makes the source of an apparent improvement ambiguous.

The derivation guarantees neither factual correctness nor safety or out-of-distribution reliability. The reference itself may be flawed, so proximity is no safety proof. Limit conclusions to evaluated prompts, generation settings, and criteria. No training or generation experiments were performed for this article.

Related reading: [Sparse Autoencoders and Causal Features](/en/posts/sparse-autoencoders-and-causal-features/) examines interventions for testing feature explanations; [Conformal Prediction: Coverage and Decisions](/en/posts/conformal-prediction-coverage-and-decisions/) examines the scope of statistical guarantees. Both encourage the same check: identify what a metric constrains before using it to justify a decision.

## 10. References

- Rafailov et al. [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/html/2305.18290v2), arXiv:2305.18290, version 2. Primary source for the KL optimum, reward inversion, and original sigmoid loss.
- Azar et al. [A General Theoretical Paradigm to Understand Learning from Human Preferences](https://arxiv.org/abs/2310.12036v2), arXiv:2310.12036, version 2. Preference assumptions, overfitting, and the IPO alternative.
- Hugging Face. [TRL DPO Trainer](https://huggingface.co/docs/trl/dpo_trainer). Reference policies, sequence handling, and loss options; consult the installed version for specific interfaces and defaults.
