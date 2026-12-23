---
title: "Offline Reinforcement Learning: Support, Conservative Values, and In-Sample Improvement"
description: "Derive CQL's additive regularizer and IQL's expectile updates from Bellman extrapolation, then examine robot routing, trajectory stitching, OPE, and termination semantics."
date: 2026-12-23T00:51:00Z
lang: en
translationKey: offline-rl-support-and-conservative-values
tags: [Reinforcement Learning, Offline RL, CQL, IQL, Policy Evaluation]
---

A robot's logs contain a reliable route around an obstacle and several trips that turn back at a junction. A learned critic gives the highest score to a shortcut never attempted. More training need not correct it: the next Bellman target can use that score and propagate the error into observed transitions.

Fixed logs provide supervision, but policy improvement selects what the model considers best, including its optimistic mistakes. This article follows that mechanism through CQL and IQL, rather than repeating online policy-gradient or preference-loss derivations. The robot, routes, rewards, and every numerical calculation below are original illustrative constructions. No training or deployment experiments were performed.

## 1. Fixed Data Changes the Evidence Available

Let the dataset contain transitions $(s,a,r,s',d)$, where $d$ denotes genuine task termination. A behavior policy $\beta(a\mid s)$ collected the logs; a target policy $\pi$ seeks better discounted return. Offline training collects no additional transitions. The behavior policy may be known, unknown, or a mixture of historical policies. The [offline RL survey, Section 2](https://arxiv.org/html/2005.01643v3#S2), distinguishes this collection boundary from ordinary off-policy learning.

Off-policy means the data source differs from the policy being learned, not that the source must be unknown. Online off-policy algorithms can execute new actions and add their outcomes to replay. Purely offline algorithms lack that correction channel. Reusing observations does not supply missing transitions.

Behavioral cloning fits recorded actions by maximum likelihood. It can use nonexpert or mixed-quality data without expert labels, although imitation quality depends on those records. Offline RL uses rewards and successor states to compare long-term consequences and can improve suboptimal behavior under suitable conditions. The distinction is not simply labeled versus unlabeled learning.

First establish whether state captures the information governing future outcomes, actions have consistent meanings, and rewards encode the intended objective. Omitting battery charge, payload, or remaining task time can make identical locations different decision situations. Conservative regularization cannot repair state aliasing.

Log cleaning changes this evidence boundary too. Keeping only successful episodes removes consequences of failed actions and selects rewards and transitions toward surviving records. Keeping only recent policies can remove actions explored earlier. Record which states, actions, and endings each filter removes, distinguishing damaged-record repairs from favorable-outcome selection. Split training and evaluation by complete task or dependent collection unit, so adjacent transitions from one route do not cross the boundary. A larger transition count after splitting is not necessarily a larger number of independent examples.

## 2. Bellman Targets Amplify Unsupported Optimism

A common fitted Q update for discrete actions uses a frozen target network $\bar Q$:

$$
y=r+\gamma(1-d)\max_{a'}\bar Q(s',a'),\qquad
L_{\mathrm{TD}}=\frac12\mathbb E_D[(Q(s,a)-y)^2].
$$

The fitted pair $(s,a)$ comes from the logs, but the target searches all actions at $s'$. Observing a state does not supervise every action there. A neural network can assign a smooth, inflated prediction to an unseen action, which maximization selects. This is the action distribution shift described in [CQL, Section 2](https://arxiv.org/html/2006.04779v3#S2).

Even if estimates $\hat Q(a)=Q(a)+\epsilon_a$ are unbiased,

$$
\mathbb E[\max_a\hat Q(a)]\geq\max_a\mathbb E[\hat Q(a)].
$$

Maximization favors positive errors. Offline extrapolation adds another problem: unsupported errors need not have zero mean or measurable variance. Double-Q methods can reduce selection-evaluation coupling without revealing missing outcomes.

An observed action can acquire an inflated value through its successor's erroneous target. Low training TD loss may mean the network successfully fitted that target. Actor-critic methods need no explicit maximum to encounter this problem: optimizing an actor against the critic can select its most optimistic region.

## 3. Support, Interpolation, and Stitching Differ

Ideal conditional support is $\mathcal A_\beta(s)=\{a:\beta(a\mid s)>0\}$. Finite logs reveal it incompletely. An absent action might have a tiny collection probability or be prohibited by the collection rule. Counts alone do not distinguish those explanations.

Exact states rarely repeat in continuous spaces. Learning shares structure across nearby states, so in-sample learning is not necessarily table lookup. Interpolation requires smoothness and a useful representation. Similar action coordinates can have sharply different outcomes across a doorway or collision boundary.

Trajectory stitching connects useful segments from different records through compatible states. Repeated dynamic programming propagates a good suffix's value into another trajectory's prefix, potentially producing a complete route absent from the dataset. [IQL, Sections 1–2](https://arxiv.org/html/2110.06169v1#S1), discusses this distinction between multistep value learning and some one-step improvement methods.

Stitching requires stable dynamics, equivalent joining states, and supported local choices. A shared location with insufficient battery is not an equivalent join. Action support also does not establish coverage of every state the target policy will visit at deployment.

## 4. Derive CQL's Additive Regularizer

At one state with a finite action set, introduce a distribution $\mu$ that seeks high Q-values while entropy softens maximization:

$$
\max_{\mu\in\Delta}\left\{\sum_a\mu_aQ_a+H(\mu)\right\},
\qquad H(\mu)=-\sum_a\mu_a\log\mu_a.
$$

A normalization multiplier gives $Q_a-\log\mu_a-1+\lambda=0$, hence $\mu_a^*=e^{Q_a}/\sum_b e^{Q_b}$. Substitution yields $\log\sum_a e^{Q_a}$. Entropy temperature is one here; another temperature changes the scale and exponential.

Subtract the dataset's average Q-value to obtain the entropy variant:

$$
L_{\mathrm{CQL}}=L_{\mathrm{TD}}+\alpha\mathbb E_{s\sim D}
\left[\log\sum_a e^{Q(s,a)}
-\mathbb E_{a\sim\hat\beta(\cdot\mid s)}Q(s,a)\right],
\qquad\alpha\geq0.
$$

Here $\hat\beta$ is the empirical conditional distribution in the discrete derivation. Recorded actions estimate the second term without a separate behavior-density model. The first term covers candidate actions; the subtraction offsets some downward pressure on data actions. This regularizer is **added to Bellman loss**, not multiplied into Q. See [CQL version 3, Equations 3–4](https://arxiv.org/html/2006.04779v3#S3.SS2).

A uniform-prior KL formulation differs by a Q-independent constant. Continuous actions require an integral and a sampling approximation with specified base measure, proposals, and density corrections. A finite sum is not the complete continuous-action algorithm. Candidate sampling can miss dangerous high-Q regions.

## 5. The Gradient Is Not a Universal Lower Bound

Write $p_Q(a\mid s)=e^{Q(s,a)}/\sum_b e^{Q(s,b)}$. For independent Q coordinates at a fixed state,

$$
\frac{\partial R_s}{\partial Q(s,a)}
=p_Q(a\mid s)-\hat\beta(a\mid s).
$$

Gradient descent pushes down actions with large softmax mass but little data mass, while raising actions whose data frequency exceeds their softmax mass. Derivatives sum to zero. Adding a common constant to all Q-values leaves the regularizer unchanged, so it adjusts relative gaps; rewards and backups help determine absolute values.

Shared network parameters couple coordinates and states. This local derivative does not guarantee every unseen action decreases after every parameter update. Larger $\alpha$ can suppress rare, genuinely good actions, and its effective strength depends on reward scale.

CQL distinguishes a basic downward-only objective from the tighter objective subtracting data Q. The latter's theoretical focus is a **policy-expected value lower bound under conditions**, not $\hat Q(s,a)\leq Q^\pi(s,a)$ for every action. Results depend on distribution choices, sufficient regularization, controlled sampling error, and exact representation or specific approximation conditions. Policy-learning results also impose update restrictions. [CQL, Theorems 3.1–3.3](https://arxiv.org/html/2006.04779v3#S3.SS1)

These results do not certify arbitrary neural networks and hyperparameters on finite logs. Data-action values can increase, and uncovered states are not automatically validated. Collision and battery constraints need separate acceptance checks.

## 6. IQL Fits an Upper In-Sample State Value

IQL changes the backup to avoid querying actions generated by a new policy during critic training. Define

$$
\ell_\tau(u)=|\tau-\mathbf1\{u<0\}|u^2,\qquad
L_V=\mathbb E_{(s,a)\sim D}
[\ell_\tau(\bar Q(s,a)-V(s))].
$$

At $\tau=0.5$, this is mean regression. Above one half, positive residuals receive more weight, moving V toward the upper side of values for dataset actions. An expectile balances weighted residual magnitudes; it is not a quantile, or an optimistic percentile of stochastic environmental returns. [IQL, Sections 4.1–4.2](https://arxiv.org/html/2110.06169v1#S4.SS1)

Its stationary condition is $\tau\mathbb E[(Q-V)_+]=(1-\tau)\mathbb E[(V-Q)_+]$. For two equally frequent illustrative action values 2 and 6, $\tau=0.75$ gives $0.75(6-V)=0.25(V-2)$, so $V=5$.

Q then uses ordinary squared-error regression:

$$
L_Q=\frac12\mathbb E_D
[(Q(s,a)-\{r+\gamma(1-d)V(s')\})^2].
$$

V learns from sample-action Q-values; Q learns from successor-state V. Neither update queries Q on new actor actions. In the population with adequate fitting, ordinary squared error averages transition randomness. Taking an upper expectile directly over stochastic TD targets would instead favor lucky transitions. Finite data still introduces noise.

For bounded values under the paper's idealized conditions, expectiles approach the support maximum as $\tau$ approaches one. Finite $\tau$, approximation error, and incomplete coverage do not give exact optimal control. Very high $\tau$ also increases reliance on scarce high-value observations.

## 7. Extract the Actor with Exponential Advantage Weights

Define $A(s,a)=\bar Q(s,a)-V(s)$ and fit recorded actions with frozen weights:

$$
L_\pi=-\mathbb E_{(s,a)\sim D}
[e^{\eta A(s,a)}\log\pi_\phi(a\mid s)],\qquad\eta\geq0.
$$

Here $\eta$ is inverse temperature, distinct from expectile parameter $\tau$. Larger values favor higher advantages; zero recovers behavioral cloning. Ideal unrestricted discrete maximum likelihood gives $\pi^*(a\mid s)\propto\beta(a\mid s)e^{\eta A(s,a)}$, preserving zero behavior support. [IQL, Section 4.3](https://arxiv.org/html/2110.06169v1#S4.SS3)

A parameterized actor can still output unsupported continuous actions or generalize poorly at unseen states. Weighted cloning is an implicit constraint, not a hard support projection. Exponential weights may concentrate on a few samples; clipping and normalization require explicit statistical and numerical conventions. The original practical method uses the minimum of two Q-functions for V and actor weights; single-Q notation here isolates the core updates.

| Method | Long-term learning | Unsupported actions | Main checks |
| --- | --- | --- | --- |
| Behavioral cloning | No reward backup | Imitates recorded actions | Data quality, actor generalization |
| Ordinary fitted Q | Maximizes successor Q | Can select inflated predictions | Extrapolation, state coverage |
| CQL | TD plus relative value penalty | Reduces high-Q candidates' appeal | Candidate coverage, penalty scale |
| IQL | Alternating expectile V and Q | Critic uses sample actions | High-value evidence, actor shift |

Choose from the log structure. Multimodal actions need a suitable actor; sparse successful segments need credible multistep propagation. A complex method need not beat a deployable cloning baseline, and none replaces task constraints.

Diagnose value learning separately from policy extraction. Inspect action coverage by state region, the relative scales of regularization and TD terms, and actor departure from recorded actions. For IQL, also examine weight concentration and whether a few high-advantage samples have credible downstream returns. If changing the actor substantially changes the ranking of returns, policy expressiveness may be the problem rather than the Bellman backup. Aggregate loss alone cannot distinguish these explanations. Use validation data to investigate this decomposition rather than selecting solely by the lowest training loss.

## 8. An Illustrative Robot Routing MDP

Construct states S for departure, J for a junction, C for a safe corridor, and terminal G. Supported transitions are S→J with reward 0; a safe action J→C with reward −1; and completion C→G with reward 5. Another recorded action returns J→S with reward −2. The shortcut at J has no records. Set $\gamma=0.9$.

The safe suffix has value $-1+0.9\times5=3.5$, giving start return $0.9\times3.5=3.15$. Suppose an uncalibrated critic assigns shortcut Q=12, safe Q=3.5, and return Q=0. Ordinary maximization makes the S→J target $0.9\times12=10.8$. Its current transition is observed; the shortcut value is arbitrary extrapolation.

Suppose J's data frequencies are 0.8 safe, 0.2 return, and zero shortcut. CQL's regularizer derivatives are approximately $0.99979$ for shortcut, $0.000203-0.8$ for safe, and $0.000006-0.2$ for return. Their local directions suppress shortcut optimism and favor recorded actions relatively. TD loss, parameter sharing, and step size determine the actual update; these calculations do not demonstrate recovered values.

IQL's V fit at J uses safe and return actions, excluding the shortcut's 12. If S→J and C→G came from different episodes, supported J→C transitions can connect them when joining states share the relevant task conditions. Improvement need not require a complete successful trajectory in one record.

The shortcut might collide or work well. Both worlds fit the available logs; no true shortcut reward is specified. CQL can discourage unsupported optimism and IQL can omit it from critic targets, but neither measures its actual quality. Collecting its outcome would require separate authorization and a safety design.

## 9. OPE Depends on Trajectory Weights and Endings

For a fixed policy, define $J(\pi)=\mathbb E_\pi[\sum_{t=0}^{H-1}\gamma^tr_t]$. If behavior and target share initial distributions and dynamics, behavior probabilities are credible, and target trajectories are absolutely continuous with respect to behavior trajectories,

$$
W_i=\prod_{t=0}^{H-1}
\frac{\pi(a_t^i\mid s_t^i)}{\beta(a_t^i\mid s_t^i)},
\qquad
\hat J_{\mathrm{IS}}=\frac1n\sum_iW_iG_i.
$$

Dynamics cancel from the trajectory density ratio; a single action ratio does not correct all state visitation. Mild differences multiply into weights dominated by very few trajectories. Variance can deteriorate rapidly with horizon. The [survey, Section 3.1](https://arxiv.org/html/2005.01643v3#S3.SS1), covers this difficulty and weighted variants.

Per-decision IS weights reward $r_t$ by the product through $t$, removing future-action weights without eliminating long-prefix variance. Self-normalization uses $\sum_iW_iG_i/\sum_iW_i$, often improving stability with finite-sample bias. Clipping also introduces bias. Report weight distributions, maximum weights, and $\mathrm{ESS}=(\sum_iW_i)^2/\sum_iW_i^2$, not only total trajectories.

Zero behavior probability for the shortcut invalidates IS; a small replacement denominator creates no outcome evidence. Estimated behavior probabilities add error. Unrecorded information used by historical rules can undermine identification from state-conditional probabilities. Mixed-policy logs require collection-time conditional probabilities or a correct history model. Audit support, observation sufficiency, and mechanism stability first.

Fitted Q evaluation, model-based evaluation, and doubly robust estimators offer alternatives with their own coverage or accuracy requirements. The training critic's high score is not independent OPE. Repeatedly choosing policies on the evaluation set creates selection bias. Freeze candidates and baselines, compare on independent trajectories, and estimate uncertainty at the task or dependent collection unit.

Separate sampling uncertainty from identification gaps. Resampling trajectories describes variation within available records, not the missing shortcut outcome. Agreement among evaluators may reflect shared coverage deficiencies; disagreement calls for checking their respective model and weighting assumptions. If the interval for improvement over baseline includes zero, preserve the conclusion that the candidates remain unresolved rather than declaring the highest point estimate a winner. For an unsupported candidate, the conclusion must explicitly stop at insufficient evidence.

Even an estimable average return may be inadequate for task constraints. Harm from a few collisions can be offset by other episodes' higher rewards. A critic that underestimates average value does not necessarily underestimate collision probability. Constraint events require separate definitions, recording, and evaluation; neither CQL's name nor IQL's action weights establish them. The safe corridor is a name in the constructed example, not a risk certification supplied by either algorithm.

Termination must match the estimand. At G, successor value is zero. A recorder time limit need not terminate a continuing task: bootstrap only with the correct final state and an explicit continuing objective. If the task itself has a deadline, the time limit is terminal and remaining time belongs in state. Never substitute a reset initial state for the previous episode's successor or silently set unobserved tail rewards to zero. Evaluation of a truncated window differs from evaluation of the full task.

Conclusions apply to supported actions, states, and task definitions, not deployment safety. Related reading: [Causal Discovery and Identifiability](/en/posts/causal-discovery-identifiability-and-dags/) examines observational evidence; [Test-Time Adaptation](/en/posts/test-time-adaptation-objectives-and-state/) examines deployment-time updates. Existing [GRPO](/en/posts/reinforcement-learning-to-grpo/), [DPO](/en/posts/dpo-from-kl-control-to-preference-loss/), and [Causal Inference and Uplift](/en/posts/causal-inference-and-uplift/) cover online optimization, fixed preference comparisons, and single-intervention evaluation.

## 10. References

1. Levine, Kumar, Tucker, Fu. [Offline Reinforcement Learning: Tutorial, Review, and Perspectives on Open Problems](https://arxiv.org/abs/2005.01643), version 3, 2020. Fixed-data learning, distribution shift, and importance-sampling evaluation.
2. Kumar, Zhou, Tucker, Levine. [Conservative Q-Learning for Offline Reinforcement Learning](https://arxiv.org/abs/2006.04779), version 3, 2020. Equations 2–4, conditional policy-value lower bounds, and practical algorithms.
3. Kostrikov, Nair, Levine. [Offline Reinforcement Learning with Implicit Q-Learning](https://arxiv.org/abs/2110.06169), version 1, 2021. Expectile values, Q backups, advantage-weighted cloning, and support-constrained analysis.
