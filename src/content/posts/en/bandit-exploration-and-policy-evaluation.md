---
title: "Bandit Exploration and Policy Evaluation: From UCB to Doubly Robust Estimates"
description: "Derive stationary bandit regret, UCB1 and Beta–Bernoulli Thompson sampling, then work through contextual IPS and doubly robust evaluation under explicit support assumptions."
date: 2026-12-24T01:00:00Z
lang: en
translationKey: bandit-exploration-and-policy-evaluation
tags: ["Bandits", "Exploration", "Thompson Sampling", "Policy Evaluation", "Reinforcement Learning"]
---

## 1. Choose a Route, Observe Only Its Outcome

Suppose a commuter chooses one complete walking route each morning: the covered walkway A, riverside B, or market lane C. Reward is one for arriving before a fixed deadline and zero otherwise. The commuter observes the chosen route's outcome, not what would have happened on the alternatives. Every route, observation, probability, and calculation below is an original illustrative construction, not an experiment or performance report.

Initially assume comparable trips, a fixed set of three routes, and a stationary reward distribution for each. Choosing a route does not change the distribution of tomorrow's trip. This is a finite stochastic bandit: learn which choice works while receiving rewards from the choices made during learning.

The action is a whole route selected once. There is no decision at each junction, edge-level feedback, or learned transition model. Those would introduce different information structures. Weather will enter later as observed context, but even then each trip remains one decision followed by one outcome.

Bandit feedback is not ordinary supervised data with labels for every choice. An unchosen route has a missing outcome, not a zero reward. Purely greedy selection can reinforce an early lucky estimate because the alternatives stop receiving observations. Exploration addresses that information problem; it does not, by itself, establish statistical significance or authorize risky choices.

The reward definition matters before any algorithm does. Maximizing on-time probability is not minimizing mean travel time: a route could be usually quick but occasionally very late. Changing the deadline changes the binary outcome and potentially the preferred route. Keep that criterion fixed when accumulating observations, and evaluate unacceptable outcomes separately rather than assuming one average captures every requirement.

## 2. Cumulative Regret Measures the Cost of Learning

Let route $i$ have unknown mean reward $\mu_i$, with $\mu_*=\max_i\mu_i$ and gap $\Delta_i=\mu_*-\mu_i$. Let $I_t$ be the route chosen on trip $t$, and $N_i(T)$ its count through $T$ trips. Expected cumulative regret is

$$
R_T=T\mu_*-\mathbb E\!\left[\sum_{t=1}^{T}r_t\right]
=\sum_i\Delta_i\,\mathbb E[N_i(T)].
$$

The expectation includes reward and allocation randomness. The comparator always chooses a route with the highest fixed mean, not whichever route would have had the best realized outcome each morning. Regret therefore measures foregone expected reward during learning.

For a separate illustrative population, suppose means are $(0.8,0.7,0.5)$. An allocation with counts $(10,5,5)$ has pathwise pseudo-regret $0\times10+0.1\times5+0.3\times5=2$. This is not the realized number of late arrivals; averaging such allocation-dependent quantities gives expected regret.

[Auer, Cesa-Bianchi, and Fischer's 2002 finite-time analysis](https://homes.di.unimi.it/~cesabian/Pubblicazioni/ml-02.pdf), Theorem 1, proves for UCB1 and rewards in $[0,1]$:

$$
R_T\leq8\sum_{i:\Delta_i>0}\frac{\ln T}{\Delta_i}
+\left(1+\frac{\pi^2}{3}\right)\sum_i\Delta_i.
$$

This is a fixed-instance, gap-dependent bound. Small gaps make identification difficult and the bound large. Logarithmic growth is not a claim that regret is small at every practical horizon, or that every trip chooses correctly. Minimizing cumulative regret also differs from best-arm identification: spending observations to recommend a final route with prescribed error probability is another objective.

Uniform exploration supplies information but keeps paying for clearly inferior routes. A fixed positive exploration fraction generally produces linear regret on an instance with suboptimal routes. Reducing exploration can help, but an arbitrary decay schedule may stop learning too early. UCB's count-dependent bonus connects observation allocation to uncertainty instead of using elapsed time alone.

## 3. UCB1 Turns Uncertainty into an Index

Use a simple sufficient model: each route yields independent, identically distributed bounded rewards across its successive selections, and routes' reward streams are independent. Means and action meanings remain fixed. The original paper discusses weaker conditions; these assumptions make the mechanism transparent without claiming they are necessary.

After trying every route once, let $n$ denote completed trips, $N_i(n)$ a route's count, and $\hat\mu_i(n)$ its empirical mean. Following the completed-play convention in the paper's Figure 1, choose

$$
I_{n+1}\in\arg\max_i U_i(n),\qquad
U_i(n)=\hat\mu_i(n)+\sqrt{\frac{2\ln n}{N_i(n)}}.
$$

Specify a tie rule and never divide by a zero count. The mean rewards apparent quality; the bonus rewards unresolved uncertainty. A rarely sampled route can win even without the highest empirical mean.

For $m$ independent bounded observations, Hoeffding gives

$$
\Pr(\hat\mu_{i,m}-\mu_i\geq c)\leq e^{-2mc^2}.
$$

Substituting $c=\sqrt{2\ln n/m}$ gives $n^{-4}$; the opposite tail has the same bound. This explains the index scale, but is not the complete adaptive proof. The count is random, so analysis controls possible counts and times rather than treating the observed random count as a fixed sample size.

Once a suboptimal route has roughly $8\ln T/\Delta_i^2$ observations, twice its bonus is smaller than its gap. Outside controlled tail events, its optimism no longer defeats the best route. Multiplying this count scale by $\Delta_i$ explains the regret bound's $\ln T/\Delta_i$ term.

An index above one is allowed: it is a selection score, not a probability. Nor is it automatically a simultaneous confidence interval for reporting a winner after arbitrary repeated looks. The algorithmic regret proof and a post-selection inference procedure answer different questions.

Concentration here concerns averages from a stable reward stream. Trying more candidate routes changes the comparison problem, and inventing new routes continually is not the fixed finite action set in this theorem. Likewise, a score supplied by a changing evaluator is not automatically a stationary reward. Fix the measurement rule and candidate identities before applying the interpretation.

## 4. Work Through the Counts and the Next Decision

At an illustrative snapshot with $n=20$ completed trips:

| Route | On-time arrivals | Count | Empirical mean | Bonus | UCB index |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 8 | 10 | 0.800 | 0.774 | 1.574 |
| B | 4 | 5 | 0.800 | 1.095 | 1.895 |
| C | 2 | 5 | 0.400 | 1.095 | 1.495 |

Here $\ln20\approx2.9957$. For A, the bonus is $\sqrt{5.9915/10}\approx0.7740$; for B and C it is $\sqrt{5.9915/5}\approx1.0947$. B wins because it ties A's empirical mean with fewer observations. C is equally uncertain but has a much lower empirical mean.

Suppose trip 21 uses B and arrives late. Update only B: successes remain four, count becomes six, and mean becomes $4/6$. For the next choice use $n=21$, not the old logarithm:

$$
U_B(21)=\frac46+\sqrt{\frac{2\ln21}{6}}
\approx0.6667+1.0074=1.6741.
$$

A's index is about $1.5803$ and C's about $1.5035$, so B still wins. One failure does not erase all uncertainty. Its empirical mean and bonus both changed; the untouched routes' bonuses changed slightly because total time increased.

This snapshot illustrates arithmetic, not a claim that those counts were generated by UCB1. The earlier assumed population means are unavailable to the learner. Implementation records should distinguish successes, completed observations, and pending trips. Counting an unresolved arrival as failure, or duplicating a completion, changes the estimator rather than merely its bookkeeping.

## 5. Thompson Sampling Samples Plausible Means

For binary rewards, give each route's success probability an independent prior $\theta_i\sim\operatorname{Beta}(\alpha_i,\beta_i)$. With $s_i$ observed successes and $f_i$ failures,

$$
\theta_i\mid D\sim
\operatorname{Beta}(\alpha_i+s_i,\beta_i+f_i).
$$

The Bernoulli likelihood contributes $\theta_i^{s_i}(1-\theta_i)^{f_i}$, which adds exponents to the Beta density. Only the selected route's posterior changes. [Russo and colleagues' *A Tutorial on Thompson Sampling*](https://arxiv.org/html/1707.02038v3), Chapter 3, derives this conjugate update and the selection rule.

With $\operatorname{Beta}(1,1)$ priors and the same 20-trip snapshot:

| Route | Posterior | Posterior mean | Posterior variance |
| --- | --- | ---: | ---: |
| A | Beta(9,3) | 9/12 = 0.7500 | 0.01442 |
| B | Beta(5,2) | 5/7 = 0.7143 | 0.02551 |
| C | Beta(3,4) | 3/7 = 0.4286 | 0.03061 |

For $\operatorname{Beta}(a,b)$, variance is $ab/[(a+b)^2(a+b+1)]$. The prior changes posterior means relative to empirical proportions; the posterior is a distribution over an unknown mean, not a distribution of already observed outcomes.

Thompson sampling draws $\tilde\theta_i$ from each posterior and chooses the largest draw. Illustrative draws $(0.70,0.82,0.51)$ select B, although A has the highest posterior mean. A failure then changes B to Beta(5,3), with mean $5/8=0.625$. These draws are stipulated for teaching, not generated simulation results.

Under this model and tie convention, a route's selection probability equals its posterior probability of being best. It is not its posterior mean, the density at one draw, or the probability of success on the next trip. The algorithm samples plausible success probabilities, not three binary rewards.

UCB1 uses a concentration-based optimistic index; Thompson sampling randomizes through a posterior. Priors, likelihood misspecification, delayed feedback, and computation affect the latter. Bayesian credible uncertainty and frequentist confidence guarantees are not interchangeable, and neither method is universally superior.

The Beta prior contributes pseudo-counts, not extra measured trips. A strong prior can keep a route's posterior concentrated despite limited observations; a weak prior does not guarantee good modeling either. Reusing the same arrival record twice wrongly increases apparent certainty. Posterior confidence is meaningful only relative to the likelihood, prior, and actual observation process.

## 6. Context and Logging Change What Can Be Evaluated

Now suppose weather is observed before departure. A route's conditional mean is $q(x,a)=\mathbb E[r(a)\mid x]$, and a fixed target policy chooses according to $\pi(a\mid x)$. Dry-weather success does not automatically predict wet-weather success.

[Li, Chu, Langford, and Schapire's 2010 contextual-news paper](https://arxiv.org/abs/1003.0146) formalizes context-dependent selection with feedback only for the chosen action. Its Section 4 replay evaluator uses i.i.d. events and uniform randomized logging: retain matching actions and update the evaluated learner only on retained events. That mechanism is not “replay every logged outcome as if the new learner chose it.”

For one-step evaluation, log context $x_t$, eligible actions, chosen action $a_t$, outcome $r_t$, policy version, and the actual collection-time propensity

$$
p_t=b_t(a_t\mid x_t,H_{t-1}),
$$

where $H_{t-1}$ is prior history. Adaptive logging probabilities depend on that history; aggregate route frequencies generally are not substitutes.

Randomness inside an algorithm does not automatically yield a conveniently known propensity. Thompson sampling's probability of selecting a route is the probability its posterior draw wins, not the draw itself. If approximated, propensity error must enter the evaluation analysis.

Deterministic UCB1 can explore over time while assigning zero conditional probability to every unselected route on a given context and history. Aggregate exploration therefore does not guarantee overlap for an arbitrary target. A deliberately specified randomized logging mixture can provide support, but it changes collection behavior and has its own cost and constraints.

Eligibility belongs in the record. If B is closed during rain, a target that assigns it positive probability on those trips is not evaluable under that action set. Also distinguish the proposed route from the route actually taken. A manual override using unrecorded information can invalidate the logged assignment probability; knowing the policy's nominal randomization is then insufficient.

## 7. IPS Corrects Action Proportions, Not Missing Support

Evaluate a frozen policy on the same context population:

$$
V(\pi)=\mathbb E_x\!\left[\sum_a\pi(a\mid x)q(x,a)\right],
\qquad
\hat V_{\mathrm{IPS}}=\frac1N\sum_{t=1}^{N}
\frac{\pi(a_t\mid x_t)}{p_t}r_t.
$$

Required conditions include consistent outcomes, assignment independent of current potential rewards conditional on recorded context and history, correct propensities, and support: $\pi(a\mid x)>0$ implies $b_t(a\mid x,H)>0$ on relevant events. Contexts must represent the intended population; action weights do not correct a separate population shift.

Under these conditions, conditioning on context and history gives

$$
\mathbb E_b\!\left[\frac{\pi(a\mid x)}{b(a\mid x,H)}r(a)
\mid x,H\right]=\sum_a\pi(a\mid x)q(x,a).
$$

Cancellation explains unbiasedness, not precision. With independent stationary contexts, the expectation is $V(\pi)$; adaptive logging still requires the correct conditional probabilities and suitable dependent-data uncertainty analysis.

Consider a separate four-trip evaluation log with eligible routes A and B only. The target uses dry probabilities $(0.8,0.2)$ and wet probabilities $(0.2,0.8)$:

| Weather | Logged route | Propensity | Reward | Target probability | Weight | Weighted reward |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dry | A | 0.50 | 1 | 0.80 | 1.6000 | 1.6000 |
| Dry | B | 0.50 | 0 | 0.20 | 0.4000 | 0 |
| Wet | A | 0.25 | 0 | 0.20 | 0.8000 | 0 |
| Wet | B | 0.75 | 1 | 0.80 | 1.0667 | 1.0667 |

Thus $\hat V_{\mathrm{IPS}}=(1.6+16/15)/4=2/3$. The raw reward average is $1/2$, describing these logged outcomes rather than the target value. Neither statistic reveals the true target value from four observations. The evaluation log is separate from the UCB snapshot, and the target gives C zero mass.

Small propensities cause large weights and unstable estimates. IPS can even exceed one in a finite sample with binary rewards. Self-normalization and clipping change the estimator and generally introduce finite-sample bias. If a target chooses C where its logging probability is zero, adding a tiny denominator cannot create its missing reward evidence.

Report the number of observations together with maximum weights, weight concentration, and effective sample size, often summarized as $(\sum_t w_t)^2/\sum_t w_t^2$. This diagnostic describes unequal contributions, not a proof of identification or a universal confidence interval. A large log can contain little useful evidence for a target concentrated on rarely selected routes.

## 8. Doubly Robust Evaluation Adds a Residual Correction

Let $\hat q(x,a)$ be a reward model fitted independently of the evaluation observations. Define $\hat q_\pi(x)=\sum_a\pi(a\mid x)\hat q(x,a)$. The stochastic-target extension of the doubly robust estimator is

$$
\hat V_{\mathrm{DR}}=\frac1N\sum_t
\left[\hat q_\pi(x_t)+
\frac{\pi(a_t\mid x_t)}{\hat b_t(a_t\mid x_t,H)}
\{r_t-\hat q(x_t,a_t)\}\right].
$$

[Dudík, Langford, and Li's *Doubly Robust Policy Evaluation and Learning*](https://arxiv.org/html/1103.4601v2), Equation 1 and Section 3, combine model predictions with propensity-weighted residuals. Their displayed estimator uses a deterministic target; summing predictions and using target probabilities gives the form above.

For fixed nuisance estimates under overlap, conditional bias is

$$
\sum_a\pi(a\mid x)
\left(1-\frac{b(a\mid x,H)}{\hat b(a\mid x,H)}\right)
\{\hat q(x,a)-q(x,a)\}.
$$

It vanishes if the propensities are exact, even with an inaccurate reward model, or if the reward model is exact, even with inaccurate positive propensity estimates. Both errors remaining gives a product-error term. Consistent fitted models support asymptotic conclusions under additional conditions, not automatic exact finite-sample unbiasedness. Independent fitting or carefully justified cross-fitting matters.

Use illustrative model predictions: dry A $0.75$, B $0.50$; wet A $0.25$, B $0.75$. Target baselines are $0.8(0.75)+0.2(0.50)=0.70$ and $0.2(0.25)+0.8(0.75)=0.65$. With the four logged propensities, DR terms are:

$$
0.70+1.6(1-0.75)=1.10,\quad
0.70+0.4(0-0.50)=0.50,
$$

$$
0.65+0.8(0-0.25)=0.45,\quad
0.65+\frac{16}{15}(1-0.75)=\frac{11}{12}.
$$

Their average is $89/120\approx0.7417$; the direct-model average is $0.675$. DR corrects prediction errors on observed actions rather than replacing all missing outcomes with predictions. Its higher value here is not evidence of greater accuracy or policy improvement. A useful model may reduce residual variance, but DR is not guaranteed to have lower variance in every dataset.

Without support, a model may extrapolate to an unseen route, but logs cannot verify that prediction. “Doubly robust” does not remove this identification gap.

If a reward model memorizes each evaluation outcome, its observed residuals may vanish while its counterfactual predictions remain wrong. The algebra for independently fixed estimates does not justify that procedure. Keep the evaluation observations out of model fitting, and keep policy selection out of the final audit; these are separate protections against different kinds of reuse.

## 9. Separate Exploration, Inference, and Sequential Control

Exploration chooses which observations to obtain. Multiple testing concerns false discoveries across comparisons or repeated looks. Selection bias appears when a policy is chosen for a favorable estimate and the same estimate is reported as independent evidence. Propensity weighting fixes action-distribution mismatch under assumptions, not all three problems at once.

Freeze candidates before an independent audit, separate nuisance fitting from evaluation, and specify comparisons and stopping rules. For adaptive logs, use inference valid for the dependence and monitoring protocol. Inspect weight concentration and support by weather and action. Resampling four observations cannot reveal an unobserved route's outcome, and a narrow interval does not repair a wrong propensity.

Stationarity is also a substantive assumption. Construction, changing departure times, or shifts in commuter mix can change route means. Observed weather can explain some heterogeneity without eliminating residual drift. Windows, discounting, or resets change the algorithm and its target; the stationary UCB1 theorem cannot simply be carried over.

In an adversarial bandit, rewards need not arise from fixed stochastic means. Algorithms such as EXP3 use a different analysis, usually comparing against the best fixed action in hindsight. Nonstationarity does not itself imply an adversary, and dynamic regret against a changing comparator is another benchmark.

Finally, static contextual $V(\pi)$ differs from cumulative reward of an adaptive learner. If route choices alter future congestion, fatigue, or available actions, future contexts become policy-dependent. Full sequential RL then needs state-transition reasoning and evaluation that accounts for visitation changes, not one action ratio per unrelated trip.

Thompson sampling itself can be extended to sequential models; the limitation is not its name. It is the one-step model used here. Before choosing an estimator, specify whether the object is one trip's reward, a fixed policy's long-horizon return, or a learner's performance while adapting. These objects require different data and comparisons.

Related reading: [Offline RL: Support and Conservative Values](/en/posts/offline-rl-support-and-conservative-values/) develops Bellman extrapolation, CQL/IQL, and trajectory-level evaluation. [Designing an Agent Harness from First Principles](/en/posts/agent-harness-from-first-principles/) explains execution records and authority controls. Here the distinctive question is narrower: how allocation gathers evidence, and when one-step logged outcomes identify a frozen policy's value.

## 10. References

1. Auer, Cesa-Bianchi, Fischer. [Finite-time Analysis of the Multiarmed Bandit Problem](https://homes.di.unimi.it/~cesabian/Pubblicazioni/ml-02.pdf). *Machine Learning* 47, 235–256, 2002. UCB1, Figure 1, Theorem 1.
2. Russo, Van Roy, Kazerouni, Osband, Wen. [A Tutorial on Thompson Sampling](https://arxiv.org/abs/1707.02038). First submitted 2017; *Foundations and Trends in Machine Learning* 11(1), 1–96, 2018; arXiv v3, 2020. Chapter 3 supplies the Beta–Bernoulli mechanism.
3. Li, Chu, Langford, Schapire. [A Contextual-Bandit Approach to Personalized News Article Recommendation](https://arxiv.org/abs/1003.0146). WWW 2010; arXiv v2, 2012. Contextual formulation and randomized-log replay in Section 4.
4. Dudík, Langford, Li. [Doubly Robust Policy Evaluation and Learning](https://arxiv.org/abs/1103.4601). ICML 2011; arXiv v2, 2011. Residual correction and product-error bias analysis.
