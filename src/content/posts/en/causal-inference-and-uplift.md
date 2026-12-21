---
title: "Causal Inference and Uplift: From Predicting Responses to Evaluating Interventions"
description: "Define treatment effects, examine overlap and confounding, derive AIPW, and evaluate uplift rankings and policies without confusing response prediction with causality."
date: 2026-12-21T07:04:00Z
lang: en
translationKey: causal-inference-and-uplift
tags: [Causal Inference, Uplift, Doubly Robust Estimation, Experiment Design]
---

Giving coupons to people who would purchase anyway can produce a high treated purchase rate and very few additional purchases. A conventional model asks who is likely to buy. An uplift model asks whose probability of buying would change because of a coupon. These are different ranking problems with different evidential requirements.

The difficulty is that one person cannot simultaneously receive and not receive the intervention in the same outcome window. A counterfactual prediction does not recover a missing observed label. Under appropriate assumptions, it uses other people's observations to estimate an average contrast. Causal engineering therefore begins with treatments, outcomes, populations, timing, and assumptions, not model complexity.

## Define the Intervention Before the Model

Let $T\in\{0,1\}$ denote treatment, $X$ pretreatment features, and $Y(1)$ and $Y(0)$ the potential outcomes under each state. The observed outcome is:

$$
Y=T Y(1)+(1-T)Y(0).
$$

The average treatment effect is $\mathrm{ATE}=E[Y(1)-Y(0)]$. The conditional average treatment effect is $\tau(x)=E[Y(1)-Y(0)\mid X=x]$, or CATE. For a binary purchase outcome, CATE is a probability difference. It is not a definitive “persuadable person” label, nor does it reveal an individual's two potential outcomes.

Treatment needs a reproducible definition. “Send a coupon” requires an amount, eligibility conditions, delivery mechanism, and validity period. “No coupon” needs a definition of other offers that remain available. Separate enrollment and outcome windows, and specify how cancellations or refunds affect the outcome. Different actions, windows, and populations define different effects.

Random assignment to receive a coupon also differs from claiming or redeeming it. An intention-to-treat analysis based on initial assignment estimates the effect of the assignment policy. Restricting analysis to claimants breaks randomization. Estimating the effect of actual use requires a separate design and additional assumptions, not silently redefining treatment as redemption.

## Identification Depends on Three Assumptions

[Hernán and Robins](https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/) provide a systematic treatment of consistency, exchangeability, and positivity. Treatment versions and interference also need explicit boundaries.

Consistency requires the observed outcome under a well-defined treatment to equal the corresponding potential outcome. Pooling coupon types without defining their mixture makes the estimand ambiguous. No interference requires other people's assignments not to change this person's outcome. Inventory competition, social transmission, and shared budgets can violate that condition, motivating cluster randomization or a design that explicitly models spillovers.

Conditional exchangeability is $(Y(1),Y(0))\perp T\mid X$. Randomization supports it through design. Observational data requires enough pretreatment information in $X$ to control common causes of assignment and outcome. Activity influencing both coupon assignment and purchase is a candidate confounder. A click after assignment may be a mediator, not a confounder to adjust routinely. More features are not always safer; conditioning on colliders can introduce bias.

Positivity, or overlap, requires $0<e(x)<1$ in the target population, where $e(x)=P(T=1\mid X=x)$. If a rule always treats one category, comparable untreated observations do not identify its effect. A model can extrapolate, but extrapolation does not create evidence. Practical estimation also needs probabilities not too close to zero or one, because inverse weights can otherwise have enormous variance.

Inspect propensity distributions, covariate support, weighted balance, and effective sample size. These diagnostics can reveal problems, but cannot prove the absence of unmeasured confounding. Weight clipping trades bias against variance. Removing nonoverlapping groups changes the target population and must be accompanied by a revised estimand.

## Learner Architecture Does Not Replace Identification

Define $\mu_t(x)=E[Y\mid X=x,T=t]$. Under the identification assumptions, $\tau(x)=\mu_1(x)-\mu_0(x)$. An S-learner fits one model $\mu(x,t)$ and switches the treatment input to compute a difference. A T-learner fits two outcome models. Both can use trees or neural networks, but neither architecture establishes causality.

| Method | Construction | Useful setting to test | Main risk |
| --- | --- | --- | --- |
| S-learner | Switch treatment in one outcome model | Simple baseline, shared structure | Regularization can ignore treatment |
| T-learner | Subtract two outcome predictions | Distinct response mechanisms | Small treatment arm, difference error |
| X-learner | Regress imputed effects, then combine | Unequal arm sizes, simpler effects | Dependence on outcome imputation |
| Causal forest | Estimate heterogeneous effects locally | Nonlinear heterogeneity and inference | Overlap, sample size, regularity |
| DR-learner | Regress doubly robust pseudo-outcomes | Credible nuisance estimates | Extreme weights, noisy conditional estimation |

[Künzel and colleagues](https://arxiv.org/abs/1706.03461) introduced the X-learner and explicitly found no meta-learner uniformly best. It imputes $Y-\hat\mu_0(X)$ for treated observations and $\hat\mu_1(X)-Y$ for controls, learns effect regressions from each arm, and combines them. An accurate outcome model in a larger arm can help under imbalance. That is not automatic robustness to unmeasured confounding, and the “X” does not mean cross-fitting.

Modern causal forests are more than repeated uplift trees. [Athey and Wager](https://arxiv.org/abs/1902.07409) and the [official grf guide](https://grf-labs.github.io/grf/articles/grf_guide.html) discuss propensity adjustment, local residualization, and clustered errors. Honesty separates data used to choose tree structure from data used to estimate leaf effects, helping control adaptive bias. It does not guarantee arbitrary finite-sample unbiasedness or manufacture absent controls.

Representation learning can improve function approximation or reduce observed distribution differences. Making representations look similar cannot recover an unobserved confounder. Select models through independent effect and policy evaluation rather than assuming that a neural network or forest is inherently more causal.

## AIPW Adds an Explicit Correction to Outcome Predictions

For ATE estimation, train $\hat\mu_1,\hat\mu_0,\hat e$ on other folds and construct the augmented inverse probability weighted score:

$$
\hat\phi_i=
\hat\mu_1(X_i)-\hat\mu_0(X_i)
+\frac{T_i}{\hat e(X_i)}[Y_i-\hat\mu_1(X_i)]
-\frac{1-T_i}{1-\hat e(X_i)}[Y_i-\hat\mu_0(X_i)].
$$

Then $\widehat{\mathrm{ATE}}=n^{-1}\sum_i\hat\phi_i$. The first term is the predicted outcome contrast. The remaining terms correct predictions using observed residuals, weighted by the probability of observing that treatment state.

Double robustness means that, under identification, overlap, and suitable estimation conditions, a consistent propensity model or consistent models for both conditional outcome means can support ATE consistency. It does not mean any one of three models is sufficient, or that all can be wrong without consequence. If the outcome models are correct, residuals have conditional mean zero. If the propensity is correct, weighted residuals correct outcome-model bias. This conditional-expectation argument is more informative than calling the formula a debiasing black box.

Regressing $\hat\phi$ on $X$ motivates a DR-learner, but guarantees for an average do not automatically establish accurate CATE at every point. Pseudo-outcome noise, local sample sizes, and final regression error still matter. An individual score can exceed the possible effect range of a binary outcome; it is not an observed individual treatment effect.

Cross-fitting prevents an observation from training the nuisance models that score it, reducing overfitting bias. The [DML paper](https://arxiv.org/abs/1608.00060) combines cross-fitting with orthogonal scores for several treatment and structural parameters, not only continuous interventions. Its partially linear residual-regression coefficient should not be labeled an arbitrary nonlinear CATE without specifying the model.

Root-sample-size convergence and valid confidence intervals require additional regularity, including sufficiently small products of nuisance errors, moment conditions, and overlap. Repeated user observations require splitting by user and accounting for the randomization or dependence unit in uncertainty estimates. A narrow row-level standard error may simply count one user as many independent observations.

## An Illustrative Example: Response and Incrementality Disagree

These numbers are for explanation only; no experiment is claimed. Suppose a randomized trial has two pretreatment-defined groups, each containing 1,000 treated and 1,000 control participants:

| Group | Purchases with coupon | Purchases without coupon | Treated purchase rate | Probability lift |
| --- | --- | --- | --- | --- |
| Frequent purchasers | 620 | 600 | 62% | 2 percentage points |
| Occasional purchasers | 180 | 100 | 18% | 8 percentage points |

A response model tends to prioritize frequent purchasers. An incremental model favors occasional purchasers. If each additional purchase contributes 30 currency units and every contact costs one unit, ignoring other costs, expected net increment per person is $30\times0.02-1=-0.4$ for frequent purchasers and $30\times0.08-1=1.4$ for occasional purchasers. Fixed contact cost is a deliberate simplification. If subsidies are paid only upon purchase, use the difference in actual subsidy spending under the two policies.

In a balanced randomized experiment, rate differences already estimate subgroup average effects. AIPW may improve precision using pretreatment outcome prediction; it is not a necessary repair for identification. For a single illustrative score, let $T=1,Y=1,\hat e=0.5,\hat\mu_1=0.18,\hat\mu_0=0.10$. Then $\hat\phi=0.08+2(1-0.18)=1.72$. This is a noisy correction contribution that makes sense through aggregation or regression, not as an individual causal label.

An eight-point group effect does not imply that everyone in that group benefits, or identify who will certainly be persuaded. Sample sizes, sparse purchases, and uncertainty must still be reported. If the groups were selected after inspecting those same outcomes, selection bias becomes another reason to validate on independent data.

## Define Uplift Curves Before Comparing Their Areas

On a randomized test set not used for training or threshold selection, rank observations by model score. Let $S_q$ contain the top fraction $q$, with arm sizes $N_1(q),N_0(q)$ and purchase counts $Y_1(q),Y_0(q)$. The prefix average effect estimate is:

$$
\hat\tau(q)=\frac{Y_1(q)}{N_1(q)}-\frac{Y_0(q)}{N_0(q)}.
$$

One cumulative-gain convention, normalized by the whole population, is $G(q)=q\hat\tau(q)$. A common count-scale Qini definition is $Q(q)=Y_1(q)-Y_0(q)N_1(q)/N_0(q)$. These have different scales. AUUC sometimes means the raw area under an uplift curve and sometimes the area above random targeting. Qini coefficients also have normalized variants. Fix axes, baselines, integration, and normalization before comparing identically named numbers from different libraries.

Small prefixes are unstable when either arm has few observations, and rate differences are undefined for empty arms. Stratified randomization or assignment probabilities varying with $X$ may require design adjustment rather than naive arm means. Observational evaluation can use independent IPW or DR policy-value estimates, but still depends on exchangeability and support. Drawing a curve does not turn observational data into randomized evidence.

Report effects at the actual budget, calibration between predicted and observed bucket effects, confidence intervals, and risks in negatively affected groups, not only curve area. Real data does not reveal individual effect squared error; that requires settings such as simulation with known potential outcomes. A good ranking need not imply accurate absolute effect estimates.

## Evaluate a Policy, Not Just a Ranking

For a fixed binary policy $\pi(X)$, the incremental value relative to treating nobody is:

$$
\Delta V(\pi)=E[\pi(X)\{Y(1)-Y(0)\}].
$$

On an independent evaluation set, estimate this with $n^{-1}\sum_i\pi(X_i)\hat\phi_i$. The denominator is the entire evaluation population, not only selected people. Dividing by selected count estimates an average effect within the selected group, not population policy value. If the outcome is net return, the same framework can estimate the contrast in net return between actions.

Under a budget constraint, ranking effects alone may not be optimal. Treatment costs, outcome values, competing actions, and inventory interference require an explicit objective. Choose policies on validation data, freeze thresholds, and evaluate on test data. Repeatedly selecting the best prefix on the test set converts noise into apparent value.

An online experiment can randomize existing policy, model policy, and an appropriate control, specifying assignment units, cost accounting, outcome windows, guardrails, and stopping rules in advance. Analyze initial assignment. The experiment identifies the compared policy contrast; it does not revalidate every individual's CATE or automatically generalize to larger coupons or another season.

Policy comparisons must distinguish equal contact counts from equal budgets. Choosing people with lower subsidy costs can save money at a fixed contact count without establishing a better effect ranking. A fixed-budget comparison needs actual spending and unused-budget records. Combine purchase contribution, subsidies, refund losses, and execution costs into a consistent outcome, while also reporting its components. Only consistent accounting makes the relationship between model selection and return interpretable.

If the original experiment randomized only within one eligible population, policy value initially applies to that population. Generalization requires transportability and support between trial and target populations, not merely scoring everybody. Smooth model predictions outside training support do not establish identified causal effects there.

## Preserve Uncertainty in Engineering Acceptance

A reviewable deliverable states the estimand first, the randomization or confounding assumptions second, and the model last. Data should retain assignment timestamps, pretreatment snapshots, treatment probabilities, outcome maturity, and exclusion reasons. Purchases beyond an unfinished window must not be prematurely classified as absent. Incomplete observation may require delayed evaluation or a dedicated censoring method.

Acceptance checks should cover overlap and weights, cross-fitting boundaries, sample-ratio mismatches, repeated users, and policy-evaluation leakage. Conduct sensitivity analysis for unmeasured confounding and withhold causal conclusions outside supported populations. When samples are small or possible harm remains uncertain, “insufficient evidence to decide” can be more responsible than increasing model complexity.

Temporal change requires separate attention. Effects identified in an older experiment can change with seasons, product experience, and external conditions. Retraining updates the fit but does not replace checking current treatment definitions and support. Where authorized and within a risk budget, retaining randomized exploration that the model policy cannot entirely eliminate can provide new controls. Without such observations, acknowledge weaker ability to validate the current policy.

An uncertainty report can separate sampling uncertainty, addressed by confidence intervals; model-selection uncertainty, examined through independent testing and repeated splits; and identification uncertainty, expressed through assumption audits and sensitivity analysis. Ordinary standard errors do not necessarily cover the latter two. An interval excluding zero is interpretable only within its assumptions and evaluation procedure, not as simultaneous proof of no interference, no hidden confounding, and a stable future environment.

Keep a reproducible baseline policy, such as fixed-rate random contact or the existing rule, and evaluate it on the same data. Beating a weak baseline is less informative than outperforming a deployable alternative at the actual budget. If the confidence interval for the paired return difference includes zero, record the model difference as unresolved rather than declaring a winner solely from curve-area rankings.

Uplift is valuable because it separates what happened additionally from what would have happened anyway, then evaluates that contrast together with costs. Models exploit data to estimate heterogeneity. Experiments and assumptions give that heterogeneity a causal interpretation.

Reading path: [Language models for tabular data](/en/posts/language-models-for-tabular-data/) separates prediction, generation, and exact computation. [RAG as an evidence pipeline](/en/posts/rag-as-an-evidence-pipeline/) applies the same evidential discipline to retrieval and answer verification.

## References

- Hernán and Robins, [Causal Inference: What If](https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/).
- Künzel et al., [Meta-learners for Estimating Heterogeneous Treatment Effects using Machine Learning](https://arxiv.org/abs/1706.03461).
- Chernozhukov et al., [Double/Debiased Machine Learning for Treatment and Causal Parameters](https://arxiv.org/abs/1608.00060).
- Athey and Wager, [Estimating Treatment Effects with Causal Forests: An Application](https://arxiv.org/abs/1902.07409).
- grf authors, [An introduction to grf](https://grf-labs.github.io/grf/articles/grf_guide.html), including AIPW, heterogeneity, and policy evaluation.
