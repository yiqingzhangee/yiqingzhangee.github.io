---
title: "From Supervised Learning to GRPO: Turning Rewards into Policy Updates"
description: "Follow returns, baselines, value functions, and PPO to understand GRPO, while separating old policies, reference policies, and reward verification."
date: 2026-12-21T07:10:00Z
lang: en
translationKey: reinforcement-learning-to-grpo
tags: [Reinforcement Learning, Post-Training, PPO, GRPO, Reward Design]
---

A reference answer tells a model which token to imitate at every position. Feedback saying “this solution was correct” does not tell it what every intermediate step should have been. Understanding how the second signal produces a gradient is the starting point for language-model reinforcement learning.

GRPO is easier to understand by answering three questions than by memorizing a diagram: how does reward affect generation probability, how do we decide whether an attempt deserves encouragement, and how do we control differences between the policy being updated and the policy that collected the data? This separates what GRPO removes from what it still needs.

## 1. Demonstrations and Rewards Solve Different Problems

A common supervised fine-tuning objective maximizes the probability of a demonstrated answer $y$:

$$
L_{\mathrm{SFT}}=-\mathbb E_{(x,y)\sim D}
\sum_t\log\pi_\theta(y_t\mid x,y_{<t}).
$$

Training follows supplied trajectories, with a teacher specifying the target token at every position. Reinforcement learning instead evaluates the policy's own generations:

$$
J(\theta)=\mathbb E_{x\sim D,\ y\sim\pi_\theta(\cdot\mid x)}[R(x,y)].
$$

This is more than replacing demonstration labels with one scalar. Updates change the distribution of answers encountered in the next round, coupling sampling, feedback, and optimization. A question may admit multiple correct solution paths. Rewards let the model increase the probability of effective paths it finds without copying a single reference.

None of this establishes that supervised learning only memorizes or that reinforcement learning necessarily generalizes. Demonstration quality, training problems, initial capability, reward coverage, and evaluation splits all matter. DeepSeekMath supports the effectiveness of its particular training pipeline on several mathematical tasks, not a universal ranking of learning paradigms.[3]

The methods need not be alternatives. Supervised fine-tuning can establish instruction understanding, output structure, and an initial behavior worth exploring. RL can then select effective paths using outcomes, and high-quality RL outputs can become later supervised data. Evaluate these stages separately. If the starting model almost never finds a feasible solution, terminal zero rewards do not reveal where to explore. Better data or appropriate task difficulty may matter more than another optimization formula.

## 2. Represent Text Generation as a Finite Trajectory

For a single-turn task, state $s_t$ can contain the question and generated prefix, while action $a_t$ is the next token. Appending that token produces the next state; an end token or length limit terminates the episode. Prefix transitions are deterministic, although action sampling is stochastic. Search or code execution introduces tool observations from a richer environment.

Here $r_t$ denotes reward obtained after action $a_t$. The return from a position is

$$
G_t=\sum_{k=t}^{T}\gamma^{k-t}r_k,\qquad 0<\gamma\le1.
$$

Discounting specifies an objective. It does not mean an action physically cannot affect a distant outcome. Final-answer rewards for short text episodes often use $\gamma=1$. Discounting attenuates the terminal signal received by earlier decisions, so its role as an intended objective or estimation approximation should be explicit.

With reward only at the final step, earlier rewards are zero, not missing observations. Returns can still be computed. Sparse rewards do not make training undefined; they make variance and credit assignment difficult. A correct response can contain unnecessary steps, and an incorrect one can contain useful local reasoning.

## 3. Policy Gradients Do Not Differentiate Through Discrete Sampling

Trajectory probability is a product of action probabilities. Applying the log-derivative identity to an environment reward that does not directly depend on parameters gives, for an undiscounted episode,

$$
\nabla_\theta J=
\mathbb E\left[
\sum_tG_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\right].
$$

Replacing the full-episode return by reward-to-go removes past rewards using causality. For general discounted objectives, outer weighting also depends on the objective and state-visitation convention. We keep the derivation finite-horizon and undiscounted rather than silently combine incompatible formulas.

An implementation can minimize negative weighted log-probability, treating sampled actions and estimated returns as fixed data. Positive weights encourage sampled actions; negative weights discourage them. This loss supplies the desired gradient estimate, but its numerical value is not the actual expected return. Calling both the same “reward objective” can hide the role of the sampling distribution.

Negative weights are not negative classification probabilities. Cross-entropy labels are probability distributions, whereas policy-gradient weights are signed learning signals. Softmax probabilities are coupled: encouraging one action affects others. The relevant questions concern the expected update direction and its variance, not whether every positively rewarded action can independently become more probable.

## 4. Baselines Reduce Noise; Value Functions Add Estimation

On an easy question, a correct answer may not outperform the average attempt. Replacing $G_t$ by $G_t-b(s_t)$ can reduce variance. If the baseline does not depend on the current sampled action and is treated as fixed in the policy gradient,

$$
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
[b(s)\nabla_\theta\log\pi_\theta(a\mid s)]=0.
$$

The conditional expected gradient is unchanged. A baseline is not merely a device for turning positive scores into signed scores; it removes shared fluctuation without changing this expectation. A finite-batch mean that includes the current sample creates sample coupling, so the action-independent baseline proof cannot be applied without qualification.

The state value is $V^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s]$, and the action value is $Q^\pi(s,a)=\mathbb E_\pi[G_t\mid s_t=s,a_t=a]$. The Bellman relation is

$$
Q^\pi(s,a)=
\mathbb E[r_t+\gamma V^\pi(s_{t+1})\mid s_t=s,a_t=a].
$$

In a stochastic environment the expectation is essential. One observed $r_t+\gamma V(s_{t+1})$ is an estimate, not an identity for the action value. Actor-critic methods learn $V$ as a baseline, reducing dependence on full-episode Monte Carlo feedback while introducing value-estimation error.

Generalized advantage estimation combines temporal-difference residuals:

$$
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),\qquad
\hat A_t=\sum_{\ell\ge0}(\gamma\lambda)^\ell\delta_{t+\ell}.
$$

At a genuine terminal state, the next-state value is zero. Whether a length truncation should bootstrap depends on task semantics. The parameter $\lambda$ trades bias against variance; it cannot repair an incorrect reward.[2]

## 5. PPO's Old Policy Collects Data; It Is Not the Long-Term Reference

After collecting trajectories, PPO holds the sampling policy $\pi_{\mathrm{old}}$ fixed, saves its log-probabilities, and performs a limited number of minibatch updates to $\pi_\theta$. Its probability ratio is

$$
\rho_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}.
$$

The clipped surrogate is

$$
J_{\mathrm{clip}}=
\mathbb E_{\mathrm{old}}\left[
\min\{\rho_t\hat A_t,\,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\}
\right].
$$

The old policy remains fixed while this batch is updated and normally refreshes for the next collection round. PPO is generally classified as on-policy, with limited reuse of recent rollouts. It is not an algorithm for unlimited optimization over arbitrary historical replay. An individual action ratio is also not an exact correction for the full trajectory and state distribution.[1]

Clipping restricts the surrogate's incentive in certain directions. It does not hard-clamp every action probability or guarantee a KL upper bound. For example, with $\hat A=2$, $\rho=1.4$, and $\epsilon=0.2$, the contribution is $\min(2.8,2.4)=2.4$. Further increasing that ratio gains nothing from this term. With $\hat A=-1$ and $\rho=0.6$, it is $\min(-0.6,-0.8)=-0.8$, limiting the surrogate benefit of further suppressing the bad action.

These are illustrative calculations. Other samples and shared parameters can still change the same probability. Implementations therefore monitor KL, clip fraction, and update count. Increasingly stale samples and extreme ratios make the approximation less reliable.

## 6. Separate the Roles in Language-Model Post-Training

RLHF often keeps an additional reference policy $\pi_{\mathrm{ref}}$, such as an SFT checkpoint, for a KL penalty against excessive drift. It answers “how far have we moved from the anchor?” The old policy answers “who generated this batch?” They can initially share weights without sharing lifecycles.[3, Section 4.1]

| Role | Main purpose | Update behavior | Typical record |
| --- | --- | --- | --- |
| Current policy $\pi_\theta$ | Model being optimized | Updated | Parameters and optimizer state |
| Old policy $\pi_{\mathrm{old}}$ | Rollout source and ratio denominator | Fixed within a batch; refreshed between batches | Sampling-time log-probabilities |
| Reference policy $\pi_{\mathrm{ref}}$ | KL anchor | Usually frozen within a stage | Reference checkpoint and version |
| Reward model or verifier | Task feedback | Frozen or revised under a protocol | Scoring rules and version |
| Value function $V_\psi$ | Return estimate and advantage baseline | Updated in actor-critic | Predictions and fitting error |

These are logical roles, not a requirement to keep five separate full models resident. Old-policy probabilities can be stored during sampling, a value head may share a backbone, and a rule-based verifier may not be a neural network at all. Sharing resources does not erase the conceptual distinctions.

A frozen reference model does not produce one fixed probability table for every state. Its weights are fixed, but its conditional distribution still changes with the generated prefix. Different responses visit different prefixes and incur different KL costs. A reference checkpoint can refresh under an explicit stage protocol, but that changes the regularization target and must be recorded. Refreshing it with every minibatch does not preserve its interpretation as the original capability anchor.

Sampling settings are part of the training definition too. Temperature or truncation can make the rollout distribution differ from the raw policy softmax. Specify which distribution stored old log-probabilities represent and how the objective handles the difference. Independently retaining inference-engine defaults and training probability conventions without checking compatibility can silently change the data measure.

The reward model is not the entire environment. Prefix transitions, termination, and tool interaction remain part of the task. A KL penalty can enter per-token rewards or appear separately in the loss, affecting advantage estimation and gradient paths. The two placements are not automatically equivalent. Original PPO's control against the old policy is also distinct from a longer-lived reference anchor in LLM training.

## 7. GRPO Replaces a Learned Baseline with Same-Question Comparisons

DeepSeekMath introduced GRPO by sampling $G$ responses $y_i$ from the old policy for each question $x$ and assigning rewards $R_i$. Its outcome-supervision version computes group-relative advantages:

$$
\bar R=\frac1G\sum_iR_i,\qquad
\hat A_i=\frac{R_i-\bar R}{\sigma_R+\varepsilon_{\mathrm{num}}}.
$$

A numerical stabilizer is a common implementation choice; the paper writes division by the group standard deviation. Implementations must specify their standard-deviation convention and zero-variance handling. Outcome supervision assigns the same $\hat A_i$ to generated tokens in that response, replacing the critic-derived advantage used in PPO.[3, Section 4.1.2]

A common objective matching the original outcome-supervision structure is

$$
J_{\mathrm{GRPO}}=
\mathbb E\left[\frac1G\sum_i\frac1{T_i}\sum_t
\left(
\min\{\rho_{i,t}\hat A_i,
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i\}
-\beta D_{i,t}
\right)\right].
$$

The denominator of $\rho_{i,t}$ is still the **old policy**. $D_{i,t}$ estimates a KL regularizer against the **reference policy**. The objective contains two different comparisons; replacing every denominator with the reference policy is wrong.

The paper uses the per-token estimator $z-\log z-1$, where $z=\pi_{\mathrm{ref}}(a\mid s)/\pi_\theta(a\mid s)$. It is nonnegative for each sample. Under conditions including actions sampled from the current policy, its expectation corresponds to forward KL. With old-policy samples and repeated updates, the sampling measure and correction matter. A single sampled value is not an exact KL divergence.

Removing the learned critic saves value-training computation and state. Sampling several responses per question adds generation and reward-evaluation costs. DeepSeekMath also discusses learned reward models and process supervision: **GRPO does not require rule-based rewards**. Rule-based correctness and format rewards used in parts of DeepSeek-R1's reasoning training are task choices, not the definition of GRPO.[3][4]

## 8. Group-Relative Signals Have Distinct Failure Modes

Consider an invented teaching example with four responses and rewards $(1,1,0,0)$. Using population standard deviation, $\bar R=0.5$ and $\sigma_R=0.5$. Ignoring a tiny stabilizer gives advantages $(1,1,-1,-1)$: correct answers are encouraged and incorrect ones suppressed.

For rewards $(1,0,0,0)$, the mean is $0.25$ and standard deviation about $0.433$, giving approximately $(1.732,-0.577,-0.577,-0.577)$. The same correctness reward receives a different update weight because its group performed differently. Group normalization produces relative learning signals rather than preserving the absolute reward scale.

An all-correct or all-wrong group has zero variance and zero centered rewards. It supplies no discriminative task-reward direction, although the KL term may still produce gradients. Larger groups do not guarantee useful variation, especially when the initial model cannot solve a task. Appropriate difficulty, sampling diversity, and staged data selection matter more than blindly increasing rollout count.

Normalization can also amplify small judging errors when the group standard deviation is tiny. Broadcasting one terminal advantage to all tokens does not establish that every reasoning step contributed correctly. Averaging by response versus by token changes the relative weight of long and short answers; length limits and truncation must be examined alongside loss normalization.

Visible-only code tests can invite optimization against test weaknesses. Excessive format reward can encourage polished wrong answers. Removing the critic eliminates one estimation problem, not reward misspecification, leakage, or language degradation.

## 9. Evaluate the Entire Training Loop

Validate the reward before comparing optimizers. Mathematical tasks need checks for answer extraction, equivalent expressions, and false positives. Code tasks need isolated execution and separate accounting for timeouts, execution errors, and genuine failures. Open-ended judging requires independent human calibration and frozen evaluation; a judge's high score is not automatically correctness.

Begin comparisons from the same SFT checkpoint and match problem distributions and generation budgets when studying PPO versus GRPO. Record generated tokens, reward calls, training time, memory, informative-group fraction, and truncation rate. Matching update steps alone conceals different rollout costs.

Freeze evaluation problems and sampling settings. Report single-attempt success separately from success after multiple samples. Inspect reward, independent correctness, KL, entropy, response length, and clip fraction together. Reward growth without independent improvement suggests a supervision weakness. Longer outputs may simply consume more inference budget. Tests across problem families, languages, and formats can establish transfer only within the ranges actually tested.

Small-batch numerical checks should establish that identical current and old weights give ratios near one, signed advantages produce the expected surrogate terms, prompts and padding are excluded from generation losses, and zero-variance groups do not create NaNs. Then inspect actual termination versus length truncation. Passing these checks establishes local implementation conventions, not effective training.

For example, suppose two responses generate three and five tokens and are padded to the same length. The short response's two padding positions must not enter the policy loss or its length denominator. Prompt tokens provide conditions rather than actions taken in this rollout. End-token inclusion and reward handling at truncation must agree with masks and counts. Otherwise identical group advantages can produce different updates because of invalid positions and introduce unintended length preferences.

If the reward model evolves, record its updates separately from policy updates. Regrading the same answers under both reward versions can distinguish a changed standard from a changed policy. Independent tests should not evolve with training feedback. Deduplicate by problem source so rewrites of the same solution do not cross training and test sets. Multiple random seeds can quantify instability, but cannot repair a systematically wrong reward definition.

No training experiments were run for this article. The public work supports a useful decomposition: policy gradients turn feedback into probability updates, baselines control estimation noise, PPO limits recent-policy updates, and GRPO replaces the critic with same-question comparisons. Adoption depends on reward reliability and total cost, not a shorter formula or fewer model roles.

Reading path: [Speculative Decoding](/en/posts/speculative-decoding-explained/) accelerates inference while preserving an existing distribution. [Rubrics for Evaluation and Training](/en/posts/rubrics-for-evaluation-and-training/) examines rewards for open-ended tasks. The former reduces generation cost, the latter defines feedback, and this article connects that feedback to policy optimization.

## References

1. Schulman et al. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). 2017. Clipped surrogates and multiple updates on recent rollouts.
2. Schulman et al. [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438). 2015. Value functions and the bias-variance tradeoff in advantage estimation.
3. Shao et al. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/html/2402.03300v1). 2024. GRPO, outcome and process supervision, and model roles.
4. DeepSeek-AI. [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948v1). 2025. Rule-based rewards and multistage reasoning post-training.
