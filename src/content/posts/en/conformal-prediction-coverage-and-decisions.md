---
title: "Conformal Prediction: From Finite-Sample Coverage to Testable Decisions"
description: "Derive the split-conformal rank correction, work through a parcel-transit example, and separate regression, CQR, and classification coverage from conditional validity and decision quality."
date: 2026-12-22T00:50:00Z
lang: en
translationKey: conformal-prediction-coverage-and-decisions
tags: [Conformal Prediction, Uncertainty, Calibration, Statistical Learning, Decisions]
---

A prediction system often hands a single number directly to a decision system. A parcel should arrive in three days, so customer support promises a deadline. A classifier returns one label, so a request is processed automatically. The point prediction leaves another question unanswered: what should happen when reality differs from the prediction?

Conformal prediction converts an existing model into a predictor of sets. Under explicit assumptions, it provides a finite-sample lower bound on coverage without requiring the model to describe the full conditional distribution correctly. That property is useful, but easily overstated. Coverage averaged over requests does not imply coverage for every route, every input, or the subset processed automatically. We will derive the rank calculation first, then examine what an engineering evaluation must still establish.

## 1. Define the Outcome to Cover

Let $X$ denote the input, $Y$ the future outcome, and $C(X)$ the predicted set. The usual objective is

$$
\Pr\{Y_{\mathrm{new}}\in C(X_{\mathrm{new}})\}\ge1-\alpha.
$$

Choose the miscoverage level $\alpha$ before calibration. In regression, the set might contain plausible transit durations; in classification, it might contain candidate labels. This covers a future observation, not an unknown parameter. A prediction interval and a confidence interval for a parameter answer different questions.

The probability averages over calibration data and the new observation. One can state the guarantee after fixing the training procedure and its randomness, but it generally does not hold separately for every realized calibration dataset. Nor must the empirical coverage of one test run equal the target.

[Angelopoulos and Bates](https://arxiv.org/html/2107.07511v6) [1] describe a practical interface: define a nonconformity score, calibrate its threshold, and retain candidate outcomes whose scores do not exceed it. The model controls the shape and efficiency of the sets; rank calibration supplies the coverage guarantee. Returning every possible outcome achieves coverage trivially, so usefulness also requires sets small enough to inform an action.

## 2. Separate Training, Calibration, and Testing

Split conformal prediction fits the model on training data and computes scores on a separate calibration dataset. Choose features, preprocessing, score definitions, and hyperparameters using training and development data. The final test set evaluates the frozen procedure; it does not choose the threshold.

Calibration labels should only evaluate an already fixed score and determine its threshold. Repeatedly inspecting residuals, changing models, and selecting the shortest intervals turns calibration into model selection. The proof that calibration scores and the new score are symmetric after fixing the model no longer applies directly. Reserve fresh calibration data or use a procedure with appropriate theory.

Respect the same separation when fitting normalization, imputation, and feature selection. Duplicate records of one parcel should not casually cross splits. Parcels affected by a shared carrier disruption may also be dependent; random row splitting does not establish the required assumptions. A forecast of a future period must first respect what information was available at prediction time.

Testing must remain able to reveal failure. Once test results influence a revised score or action rule, that dataset has become development evidence. Final evaluation then requires data not used for the revision. Renaming a dataset cannot restore this separation.

## 3. The Finite-Sample Guarantee Is a Rank Argument

Fix a score function $s(x,y)$, with larger values indicating worse conformity. Let $S_1,\ldots,S_n$ be calibration scores. Assume the calibration observations and the next test observation are exchangeable: their joint distribution is unchanged by permuting their order. Independent, identically distributed observations suffice, although exchangeability itself does not require independence.

Write the sorted calibration scores as $S_{(1)}\le\cdots\le S_{(n)}$. Define

$$
k=\left\lceil(n+1)(1-\alpha)\right\rceil,\qquad
\widehat q=
\begin{cases}
S_{(k)},&k\le n,\\
+\infty,&k=n+1.
\end{cases}
$$

Then return $C(x)=\{y:s(x,y)\le\widehat q\}$. This is an order statistic, not an ordinary interpolated percentile. Mathematical ranks start at one; array indices often start at zero. An indexing error can reduce coverage.

Why use $n+1$? Include the unseen test score in the ranking. Without ties, its rank is uniform on $1,\ldots,n+1$. Exceeding the calibration threshold corresponds to a rank greater than $k$, with probability $(n+1-k)/(n+1)\le\alpha$. Ties, handled by including the threshold boundary, can make the procedure conservative while preserving the lower bound [1]. Do not claim exact target coverage without specifying the conditions needed for that claim.

If $\alpha<1/(n+1)$, then $k=n+1$. There is no corresponding calibration observation. The correct convention is infinity, not clipping the rank to the largest observed score. For absolute-residual regression, this returns the entire real line. Too little data and an extremely demanding coverage target need not yield a finite, distribution-free interval.

Save the threshold with its model and score versions. Changing the model can change residuals even when input fields stay identical; changing a scale function can change the threshold's units. A calibration artifact should identify its window, sample count, miscoverage target, and chosen order statistic. A floating-point value alone cannot document which guarantee was used.

## 4. A Nine-Residual Parcel Example

This is a hand-constructed illustration, not an experiment or a description of logistics data. Suppose a model predicts transit duration in days and uses

$$
s(x,y)=|y-\widehat f(x)|.
$$

The nine sorted calibration residuals are explicitly

$$
0.1,\ 0.2,\ 0.3,\ 0.4,\ 0.5,\ 0.6,\ 0.7,\ 0.9,\ 1.2.
$$

With $\alpha=0.2$, we have $n=9$ and $k=\lceil10\times0.8\rceil=8$. The eighth residual is $0.9$. A new point prediction of three days produces

$$
C(x)=[3-0.9,3+0.9]=[2.1,3.9].
$$

This calculation does not establish an eighty-percent conditional probability for this particular parcel. The theorem concerns marginal coverage over exchangeable calibration and new observations. No realized outcome for the new parcel was supplied, so there is no test coverage to report.

If durations are known to be nonnegative, intersecting the interval with $[0,\infty)$ cannot remove a possible true outcome. This example already has a positive lower endpoint. Converting days to hours requires converting predictions, residuals, and thresholds together.

The upper endpoint is not automatically an appropriate customer promise. It belongs to a two-sided prediction set, not a service rule optimized for delay costs. If only lateness matters, define a one-sided score and coverage objective beforehand instead of assigning a different interpretation to a two-sided interval afterward.

## 5. Adapt Regression Width to Difficulty

Absolute-residual calibration gives the same width at a shared threshold. Routes with different variability can then receive intervals that are unnecessarily wide in stable conditions and insufficient locally in difficult conditions. Marginal validity can survive that imbalance.

One alternative uses $|y-\widehat f(x)|/\widehat\sigma(x)$, where a strictly positive scale function is fixed during training. Calibrating normalized residuals gives half-width $\widehat q\widehat\sigma(x)$. The scale model allocates width; predicting local scale does not prove local coverage.

[Romano, Patterson, and Candès introduce conformalized quantile regression, or CQR](https://arxiv.org/abs/1905.03222v1) [2]. Fit lower and upper conditional-quantile predictions $\widehat l(x)$ and $\widehat u(x)$, then use

$$
s(x,y)=\max\{\widehat l(x)-y,\ y-\widehat u(x)\}.
$$

Apply the same finite-sample rank rule and return

$$
C(x)=[\widehat l(x)-\widehat q,\ \widehat u(x)+\widehat q].
$$

The base interval varies with the input, while calibration corrects its aggregate discrepancy. Scores can be negative for observations inside the base interval. Consequently, the threshold can also be negative: calibration may shrink rather than expand an interval. Fix any quantile-crossing correction before calibration, and check whether final endpoints reverse. Under the exact set definition, reversed endpoints mean an empty set; silently swapping them changes the procedure.

CQR's finite-sample marginal validity does not require perfectly fitted quantiles, but efficiency depends on their quality. Conditional-quantile modeling can address heteroskedasticity without supplying a distribution-free guarantee at every input. The rank correction still calibrates a score distribution.

## 6. Classification Sets Are Not an Automation Guarantee

For a classifier with outputs $\widehat p(y\mid x)$, a simple score is $s(x,y)=1-\widehat p(y\mid x)$. Calibrate scores evaluated at the observed labels, then return

$$
C(x)=\{y:1-\widehat p(y\mid x)\le\widehat q\}.
$$

Evaluate every candidate label, not just the highest-probability one. Even imperfectly calibrated model probabilities can produce marginally valid conformal sets under exchangeability [1]. Probability calibration and set coverage are different properties.

Sets may contain one label, several labels, or none. An empty set means this rule retained no candidate; it does not establish a newly discovered unknown class. If the label space omits the true outcome, the original coverage problem has changed. Scores based on cumulative ranked probabilities can adapt set size to difficulty, but require explicit boundary and tie conventions.

An application might automatically process singleton sets, request more information for larger sets, and send empty sets to review. Evaluate that policy separately. Set size depends on the model output, so selecting by size changes the population. **Marginal coverage does not imply conditional accuracy among singleton sets**, or an acceptable risk rate among automatically approved requests.

All errors could, logically, concentrate in a small singleton subset while larger sets cover the remaining observations. That is a counterexample to an inference, not an empirical result here. If automation requires an accuracy bound, assess the selected subset directly and consider methods designed for selective risk control.

## 7. Marginal and Conditional Coverage Differ

Marginal coverage averages over the input distribution. An input-conditional objective instead requires

$$
\Pr\{Y\in C(X)\mid X=x\}\ge1-\alpha
$$

for almost every $x$. This is closer to asking whether a particular route is reliable, but substantially harder. Continuous, high-dimensional inputs rarely supply repeated observations at each location. Over broad distribution classes, exact distribution-free conditional coverage generally cannot coexist with useful short intervals [1].

One compromise is to define a finite partition in advance and calibrate within each group. With a fixed partition and appropriate within-group exchangeability, one can discuss group-conditional guarantees. Smaller groups have fewer calibration examples and coarser thresholds; rare groups may reach the infinity boundary. This does not guarantee coverage at every input within a group or for every slice found after inspecting results.

[Chernozhukov, Wüthrich, and Zhu's distributional conformal approach](https://arxiv.org/abs/1909.07889v3) [3] estimates a conditional distribution to construct scores and studies approximate conditional validity under corresponding consistency conditions. It adds statistical assumptions rather than providing a free finite-sample upgrade. Sparse regions, high dimensionality, and distribution shift can undermine conditional-distribution estimation.

Keep three claims separate: a slice had good observed coverage; a predefined group has a guarantee; every input has a guarantee. Slice evaluation is valuable diagnostic evidence, not a replacement for missing conditional theory.

## 8. Recalibration Must Account for Shift and Selection

When old calibration scores no longer represent future requests, the ordinary exchangeability proof may stop applying. Changes in inputs, outcome mechanisms, label delays, and business actions can all matter. Recomputing a percentile describes the chosen window; it does not establish that the window represents the future.

Rolling calibration should record model versions, window boundaries, outcome-maturity rules, and target populations. If slow parcels have not arrived yet, completed records overrepresent fast parcels. Calibrating only on those records introduces selection bias. Define how delayed outcomes enter the dataset before treating the latest available labels as representative.

Under covariate shift, where the input distribution changes but $Y\mid X$ remains stable, appropriate weighted conformal methods have targeted theory when the needed density ratios are available [1]. This is not an ordinary percentile with arbitrary weights added. The method must account for calibration weights and the new observation. Reweighting inputs alone does not correct a changing conditional outcome mechanism.

Selection also changes the claim. Evaluating only narrow intervals, retaining only model-approved labels, or observing outcomes only for automatically processed requests alters the target population. Without a calibration design or specialized guarantee addressing that selection, do not transfer overall coverage to the selected group. Pausing some automated actions after detecting shift may reduce exposure, but the pause is not a coverage theorem.

## 9. Evaluate Coverage, Width, and Actions Separately

Freeze the model, score, threshold, and action rule for final testing. Record prediction times, returned sets, and outcomes when they mature. Measure coverage using whether each actual outcome belongs to its set. For regression, report the width distribution rather than only its mean. For classification, report set sizes, empty-set frequency, and the singleton fraction. Do not silently discard infinite intervals from width statistics.

Inspect predefined routes, horizons, difficulty groups, and time windows, showing sample counts and uncertainty. Dependent observations do not justify mechanically applying independent Bernoulli error formulas; consider entity-level or time-block evaluation. Coverage below target merits investigation. Coverage slightly above target does not validate every assumption.

For multi-step forecasts, specify the coverage unit. Meeting a marginal target at each future time does not imply simultaneous coverage of the whole trajectory. The probability of at least one miss can be larger. If the task requires an entire window inside a prediction band, one option is to fix per-horizon scales during training and calibrate the maximum normalized error across the trajectory. Each calibration observation is then a complete trajectory. The guarantee concerns the joint set, not independently counted time points from overlapping windows. Bands may become wider, and the trajectories must still meet the chosen method's assumptions.

Actions need their own accounting: automation frequency, review load, costs of uncovered outcomes, and delays caused by requesting more information. Good prediction sets need not produce good net decisions. If actions change routing or resource allocation, they also change outcomes. Historical coverage cannot establish the effectiveness of that new policy; use prospective evaluation or controlled comparisons suited to the task.

My minimum predeployment checks are concrete: use $n+1$ in the rank, return infinity at the edge, prevent calibration labels from choosing the model, identify selected populations, and record action costs separately. Passing these checks does not create a permanent guarantee. It makes one coverage claim traceable to a defined sample boundary and scope.

Related reading: [Time-Series Agents with Tools](/en/posts/time-series-agents-with-tools/) examines prediction-time access and rolling evaluation, useful when checking temporal dependence. [DPO from KL Control to Preference Loss](/en/posts/dpo-from-kl-control-to-preference-loss/) explores a different case where a training objective cannot substitute for downstream evidence; it is not a theoretical prerequisite for conformal prediction.

## 10. Bibliography

1. Angelopoulos, A. N., & Bates, S. *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*. [Public paper and tutorial](https://arxiv.org/html/2107.07511v6). Source for split calibration, finite-sample ranks, and conditional-coverage limitations.
2. Romano, Y., Patterson, E., & Candès, E. J. *Conformalized Quantile Regression*. [Original paper](https://arxiv.org/abs/1905.03222v1). Source for the quantile-based interval and calibration score.
3. Chernozhukov, V., Wüthrich, K., & Zhu, Y. *Distributional Conformal Prediction*. [Original paper](https://arxiv.org/abs/1909.07889v3). Conditional-distribution estimation and approximate conditional validity require corresponding assumptions.
