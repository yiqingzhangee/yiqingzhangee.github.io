---
title: "Bayesian Prediction and Model Uncertainty: From Parameter Integrals to Decision Losses"
description: "Derive posterior prediction, Beta–Bernoulli updates, and total variance through a print-registration example, then examine MC dropout, ensembles, calibration, distribution shift, and decisions."
date: 2026-12-25T01:57:00Z
lang: en
translationKey: bayesian-prediction-and-model-uncertainty
tags: ["Bayesian Prediction", "Model Uncertainty", "Calibration", "Deep Ensembles", "Decision Theory"]
---

## 1. Predicting an Outcome Is Not Estimating a Mechanism

A print shop produces colored packaging. Registration error beyond a predetermined tolerance counts as a defect. “Will the next sheet be defective?” concerns a future outcome. “What is this process's defect probability?” concerns an unknown parameter. These questions are connected, but their random variables differ.

The shop, observations, probabilities, costs, and numerical calculations throughout this lecture are original teaching constructions, not measured data or reproductions of published experiments. Initially fix materials, machine settings, and the defect definition. Assume sheets are independent conditional on a stable defect probability. Later, paper type and humidity will illustrate why the information boundary matters.

Even a known defect probability does not determine the next sheet's outcome. Conversely, many past outcomes need not identify that probability exactly. A model can also become highly concentrated around an answer under incorrect assumptions. Concentration is not correctness.

The practical sequence is to update a distribution over unknown parameters, integrate it into a predictive distribution, and select an action using explicit losses. This is a computational workflow, not a claim about philosophical allegiance.

## 2. Posterior Prediction Marginalizes Unknown Parameters

Let $D=\{(x_i,y_i)\}_{i=1}^n$, with parameters $\theta$ and prior $p(\theta)$. Under conditional independence,

$$
p(\theta\mid D)=
\frac{p(\theta)\prod_i p(y_i\mid x_i,\theta)}
{\int p(\vartheta)\prod_i p(y_i\mid x_i,\vartheta)\,d\vartheta}.
$$

Inputs are treated as given here; an informative input-generation process requires a richer joint model. Duplicating a sheet's record multiplies its likelihood twice and invents evidence.

If the future outcome is conditionally independent of training data given its input and parameters,

$$
p(y_*\mid x_*,D)
=\int p(y_*\mid x_*,\theta)p(\theta\mid D)\,d\theta.
$$

This averages conditional distributions using posterior weights. [Gal and Ghahramani][2] use this predictive integral in their probabilistic formulation and investigate tractable approximations. Writing the integral does not validate the prior, likelihood, or computation.

The plug-in alternative $p(y_*\mid x_*,\hat\theta)$ generally differs, even when $\hat\theta$ is the posterior mean. Nonlinear transformations do not commute with averaging. For classification, average the class probabilities produced by parameter samples, rather than applying softmax to averaged logits.

One can also sum over model classes $m$, weighting each parameter-integrated prediction by $p(m\mid D)$. Mechanisms excluded from those classes remain excluded. Parameter uncertainty is not an inventory of every possible modeling error.

## 3. Derive a Beta–Bernoulli Prediction

Let $Y_i=1$ indicate a registration defect and $Y_i=0$ an acceptable sheet. The unknown probability is $\theta$. Use the teaching prior $\theta\sim\operatorname{Beta}(2,8)$, whose density is proportional to $\theta^{2-1}(1-\theta)^{8-1}$ and whose mean is $0.2$. This choice simplifies arithmetic; it is not advice about printing processes.

Suppose the illustrative observations contain four defective and sixteen acceptable sheets. Their likelihood is proportional to $\theta^4(1-\theta)^{16}$. Multiplication adds exponents:

$$
p(\theta\mid D)\propto
\theta^{2+4-1}(1-\theta)^{8+16-1},
\qquad
\theta\mid D\sim\operatorname{Beta}(6,24).
$$

Generally, Beta$(\alpha,\beta)$ with $s$ defects and $f$ acceptable sheets becomes Beta$(a,b)$, where $a=\alpha+s$ and $b=\beta+f$. This is exact within the conjugate model, not a universal update for binary data.

The next-sheet probability follows by integration:

$$
\Pr(Y_*=1\mid D)
=\int_0^1\theta\,p(\theta\mid D)\,d\theta
=\frac{a}{a+b}=\frac6{30}=0.2.
$$

Prior mean, empirical fraction, and posterior prediction happen to agree. Learning still occurred: the parameter distribution became more concentrated. Inspecting only changes in the mean misses that information. Prior pseudo-counts are not additional measured sheets.

For a teaching sensitivity comparison, the same twenty observations with a Beta$(1,1)$ prior produce Beta$(5,17)$ and a predictive defect probability of $5/22\approx0.2273$. The difference comes from the prior, not additional observations available to one algorithm. Whether that influence is acceptable depends on prior provenance, sample size, and decision losses. Selecting a prior afterward because its answer is more convenient does not produce independent evidence. A useful sensitivity report keeps the data fixed and explains how plausible prior choices affect both predictions and actions.

For $K$, the defect count among $m$ future sheets, condition on one shared $\theta$, then integrate:

$$
\Pr(K=k\mid D)=
\binom mk\frac{B(a+k,b+m-k)}{B(a,b)},
$$

where $B$ is the Beta function. Conditional independence does not imply independence after marginalization. Treating the future sheets as independent Bernoulli$(0.2)$ outcomes discards dependence arising from the shared unknown rate.

## 4. Total Variance Separates Two Sources

For a scalar outcome with a finite second moment, fixing $x_*$ and $D$ gives

$$
\operatorname{Var}(Y_*\mid x_*,D)
=\mathbb E_{\theta\mid D}
\!\left[\operatorname{Var}(Y_*\mid x_*,\theta)\right]
+\operatorname{Var}_{\theta\mid D}
\!\left[\mathbb E(Y_*\mid x_*,\theta)\right].
$$

The first term is outcome variation remaining at fixed parameters, conventionally called aleatoric uncertainty. The second measures variation in conditional means across parameters, conventionally called epistemic uncertainty. [Kendall and Gal][1] discuss this distinction and input-dependent noise. The identity is probability algebra; interpreting its terms depends on the model and available information.

For a Beta$(a,b)$ posterior and Bernoulli outcome, with $t=a+b$,

$$
V_{\mathrm{alea}}=\frac{ab}{t(t+1)},\qquad
V_{\mathrm{epis}}=\frac{ab}{t^2(t+1)}.
$$

Their sum is $\mu(1-\mu)$, where $\mu=a/t$. This table gives exact teaching calculations at a shared predictive mean. Its last row stipulates more evidence preserving the same proportion; no simulation was run.

| Illustrative information | Parameter distribution | Predictive mean | Aleatoric term | Epistemic term | Next-sheet variance |
| --- | --- | ---: | ---: | ---: | ---: |
| Before observations | Beta(2,8) | 0.2 | 0.145455 | 0.014545 | 0.160000 |
| After twenty sheets | Beta(6,24) | 0.2 | 0.154839 | 0.005161 | 0.160000 |
| Hypothetical additional evidence | Beta(60,240) | 0.2 | 0.159468 | 0.000532 | 0.160000 |

The epistemic term shrinks without reducing next-sheet variance; the aleatoric term increases. A binary predictive variable's mean already fixes its variance. Learning changes the decomposition, not necessarily every quantity labeled uncertainty.

Two future sheets have covariance $\operatorname{Var}(\theta\mid D)$. Thus

$$
\operatorname{Var}(K\mid D)
=m\mu(1-\mu)+m(m-1)V_{\mathrm{epis}}.
$$

For the teaching choice $m=10$ and Beta$(6,24)$, this is approximately $2.0645$, versus $1.6$ under an independent plug-in model. Identical single-sheet probabilities can conceal different batch risks.

“Irreducible noise” is relative to current inputs and measurement. Observing humidity might explain previously unexplained variation; a better sensor might change noise. Epistemic uncertainty need not decrease after every dataset update either, particularly with conflicting evidence or drift. These components are not directly observed ground-truth labels.

## 5. Approximate the Integral Without Overstating It

Accurate posterior samples would allow averaging conditional distributions to approximate prediction. Neural networks often provide only an approximation $q(\theta)$. More samples reduce Monte Carlo error relative to $q$; they do not eliminate its discrepancy from the posterior.

[Gal and Ghahramani][2] connect dropout training with variational inference in a specified probabilistic framework. MC dropout retains random masks during prediction and uses repeated forward passes. Its Bayesian interpretation depends on the training setup, mask distribution, and corresponding regularization. Adding random masking to an unrelated trained network does not create posterior samples.

[Lakshminarayanan, Pritzel, and Blundell][3] propose independently trained probabilistic networks whose outputs are mixed. Ordinary random-initialization ensemble members are not independent samples from a specified posterior. Equal mixture weights are not posterior model probabilities derived from evidence. Deep ensembles provide practical uncertainty estimates, not exact Bayesian guarantees.

For regression members with means $\mu_j$ and conditional variances $v_j$, the equal-weight finite mixture has

$$
\bar\mu=\frac1M\sum_j\mu_j,\qquad
V=\frac1M\sum_jv_j+\frac1M\sum_j(\mu_j-\bar\mu)^2.
$$

The denominator is $M$: this is the variance of the finite mixture, not an unbiased population-variance estimator. The terms diagnose within-member noise and between-member disagreement. Without posterior samples, disagreement is not exact posterior epistemic variance. Low disagreement can reflect a shared blind spot.

For classification, average probability vectors. Binary probabilities admit the analogous variance decomposition. Maximum softmax probability or predictive entropy summarizes the overall distribution, not uniquely its uncertainty source. A regression mixture also need not be Gaussian simply because its mean and variance are known.

Numerical checks should precede operational interpretation. Record seeds, member identities, mask rates, and sampling counts. Verify that class probabilities sum to one, conditional variances are nonnegative, and predictive means stabilize as sampling increases. For MC dropout, keep the required random masks active without accidentally updating other layers' training state. Repeating an identical deterministic forward pass supplies no new parameter samples. Adding highly correlated ensemble members may add little useful information. These checks establish implementation consistency, not calibration or posterior accuracy.

## 6. Score Probabilities, Not Just Predicted Labels

The [deep-ensembles paper][3] explicitly advocates proper scoring rules for probabilistic training. Use the lower-is-better loss convention here. Strict propriety means that reporting the true distribution uniquely minimizes expected loss under that distribution; it does not guarantee successful finite-sample optimization.

Binary log loss and the single-probability Brier loss are

$$
\ell_{\log}(p,y)=-y\log p-(1-y)\log(1-p),
\qquad
\ell_{\mathrm{Brier}}(p,y)=(p-y)^2.
$$

If the true conditional probability is $q$, expected Brier loss equals $q(1-q)+(p-q)^2$. Excess expected log loss equals the KL divergence from Bernoulli$(q)$ to Bernoulli$(p)$. Both reward honest probabilities rather than merely crossing a classification threshold.

In a separate teaching population with $q=0.2$, reporting $p=0.2$ gives expected Brier loss $0.16$, whereas $p=0.4$ gives $0.20$. Both may predict “acceptable,” so label accuracy misses the difference. A worse probability can nevertheless win on an individual realized outcome; evaluation needs sufficient observations and uncertainty analysis.

For regression, predictive negative log likelihood evaluates a density, while mean squared error alone cannot assess reported variance. Inflating Gaussian variance carries a log-variance penalty, so widening is not a free improvement. Score the mixture density itself, not the average of members' individual log losses.

## 7. Calibration Checks Frequencies, Not Model Truth

For reported defect probability $P$, one calibration target is $\mathbb E[Y\mid P=p]=p$. This differs from calibration of correctness at the highest multiclass confidence. [Guo and colleagues][4] study the latter, reliability diagrams, and temperature scaling. Specify which event and probability are being checked.

As a teaching illustration, twenty defects among one hundred sheets receiving probabilities near $0.2$ would match the average forecast. This is not a test result here or proof of calibration. Report bin boundaries, mean probabilities, event frequencies, counts, and statistical uncertainty. Sparse bins cannot establish reliability merely by looking diagonal.

Binned calibration error depends on boundaries and bin count; opposing errors can cancel within bins. A constant predictor reporting the population defect rate may be calibrated yet unable to distinguish paper types. Proper scores also assess useful probability differentiation. Aggregate calibration can hide persistent underprediction in one material and overprediction in another.

Temperature scaling divides logits by a positive temperature fitted on held-out data, preserving class order in the usual multiclass setup [4]. It adjusts confidence scale, not missing features or unmodeled mechanisms. It neither guarantees calibration after shift nor converts the network into a Bayesian model.

Separate training, approximation selection, calibration fitting, and final testing. Data used to choose ensemble size or decision thresholds are no longer an independent audit. Report proper scores, calibration on predefined slices, predictive quality, and operational costs rather than treating one low calibration-error number as sufficient.

## 8. Out-of-Distribution Inputs Can Still Look Certain

An unfamiliar coated paper or altered reflectance may lie outside training support. Members might disagree there, but they might also extrapolate along the same incorrect trend. Agreement does not establish understanding.

[Kendall and Gal][1] and the [deep-ensembles paper][3] investigate uncertainty on unfamiliar inputs in their respective settings. Those findings motivate diagnostics, not detection guarantees for arbitrary unknown distributions. Even exact posterior inference remains constrained by the model class, likelihood, and prior.

Distinguish input shift from changes in $Y\mid X$. A revised tolerance or unrecorded machine wear can change defects while inputs appear familiar. Embedding distance and disagreement may miss this.

Predefine unfamiliar-material, future-time, and measurement-perturbation tests. Freeze detection thresholds and report false alarms, missed detections, and predictive quality separately. Without outcome labels, input-support diagnostics cannot validate probability calibration. Human review for unverifiable inputs is a management action, not a statistical theorem.

## 9. Decision Losses Determine the Action

For action $a$, outcome $y$, and loss $L(a,y)$, the Bayesian rule is

$$
a^*(x,D)\in\arg\min_a
\mathbb E_{Y\mid x,D}[L(a,Y)].
$$

Use another explicit teaching assumption: shipping a defective sheet costs ten units, shipping an acceptable sheet costs zero, and perfect inspection plus remediation costs a fixed $1.5$ units. Inspection never misses a defect, its cost includes remediation, and both actions refer to the same pre-inspection defect state. Expected shipping loss is $10p$; inspection loss is $1.5$. Inspect when $p>0.15$, with indifference at equality.

At the example's posterior predictive $p=0.2$, the expected losses are two and $1.5$. The threshold comes from the loss table, not a generic model-confidence requirement. Imperfect inspection, material-dependent costs, or capacity constraints require a revised decision problem.

Under linear single-sheet losses, posteriors with the same mean but different parameter variances can recommend the same action. Batch rejection, clustered defects, or the value of future information require joint predictions and corresponding losses. The Beta–binomial may then matter. Total variance alone does not determine all tail probabilities.

Abstention and human review need costs and availability, not an automatic mapping from “high epistemic uncertainty.” If an action changes the printing process, predicting its effect requires an action-specific outcome model; observational forecasts do not identify the causal benefit of changing materials. Preserve prediction versions, loss assumptions, selected populations, and eventual outcomes, while acknowledging risks outside the quantified model.

Outcome maturity and selection also deserve an audit. Records restricted to shipped sheets without complaints do not represent all production. Defects discovered through inspection should not disappear from training labels. If reviewed sheets lack complete outcome feedback, calibration among automatically processed sheets does not evaluate the whole workflow. Fix the pre-action defect definition, observation time, and treatment of missing outcomes before reporting losses. Otherwise, apparent improvements can mix prediction errors, missing labels, and changes caused by the action itself.

## 10. Related Reading and Boundaries

[Conformal Prediction: From Finite-Sample Coverage to Testable Decisions](/en/posts/conformal-prediction-coverage-and-decisions/) studies prediction-set coverage under specified sampling assumptions. Posterior probabilities instead rely on a probability model. Neither substitutes for the other, and a Bayesian interval does not acquire distribution-free coverage merely from its name.

[Bandit Exploration and Policy Evaluation](/en/posts/bandit-exploration-and-policy-evaluation/) also uses Beta updates, but studies action allocation, feedback acquisition, and policy value. This lecture predicts outcomes at a fixed information boundary rather than deriving Thompson sampling or exploration returns.

[How Language Models Read Tables](/en/posts/language-models-for-tabular-data/) examines semantic priors and evaluation interfaces. A model's verbal self-confidence is not a substitute for a defined probability-estimation procedure. Whatever the architecture, specify the target, how its distribution is obtained, and which loss calculation it supports.

## 11. References

1. Kendall, A., & Gal, Y. [What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?](https://arxiv.org/html/1703.04977) NIPS 2017. Aleatoric and epistemic uncertainty, input-dependent noise, and approximate joint modeling.
2. Gal, Y., & Ghahramani, Z. [Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning](https://proceedings.mlr.press/v48/gal16.html). ICML 2016; [public derivation](https://arxiv.org/html/1506.02142). Predictive marginalization and dropout variational approximation.
3. Lakshminarayanan, B., Pritzel, A., & Blundell, C. [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/html/1612.01474). NIPS 2017. Proper scoring, probabilistic mixtures, and shift evaluation.
4. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). ICML 2017; [public full text](https://arxiv.org/html/1706.04599). Confidence calibration, reliability diagrams, and temperature scaling.

[1]: https://arxiv.org/html/1703.04977
[2]: https://proceedings.mlr.press/v48/gal16.html
[3]: https://arxiv.org/html/1612.01474
[4]: https://proceedings.mlr.press/v70/guo17a.html
