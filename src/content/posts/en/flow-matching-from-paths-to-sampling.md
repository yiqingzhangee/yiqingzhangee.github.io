---
title: "Flow Matching: From Probability Paths to an Executable Sampler"
description: "Derive how conditional velocities learn a marginal field, then use Gaussian transport to examine trajectories, numerical integration, and generation quality."
date: 2026-12-22T00:54:00Z
lang: en
translationKey: flow-matching-from-paths-to-sampling
tags: ["Generative models", "Flow matching", "Numerical methods"]
---

## 1. Why a generative model needs a route

A generative model turns an easily sampled random variable into a new sample with the distribution of observed data. We usually have data samples but no analytic density. We also do not know which noise point should correspond to which data point. A useful training objective must therefore be constructed from samples while leaving inference executable without access to a selected target.

Flow matching addresses this problem by choosing a probability path from noise to data and learning a velocity field that moves probability along that path. At inference, an ordinary differential equation solver starts from noise and follows the field. The model predicts where the current state should move next, rather than directly predicting a complete final image.

Lipman and colleagues formalize this idea in *Flow Matching for Generative Modeling*. Their central result explains how convenient conditional paths can train a marginal velocity field that is difficult to calculate directly. The distinction matters: training knows a selected endpoint, while inference sees only the current state and time. A conditional training label is not necessarily the velocity that the sampler should use at that location.

This article concerns continuous spaces. Generating discrete text requires additional definitions of states and transitions; Euclidean interpolation cannot simply be applied to tokens. Instead of comparing leaderboard numbers, we will derive the mechanism, check it with an analytic transport example, and use that example to examine sampler design.

## 2. Probability paths and conservation of mass

Let noise have distribution $p_0$ and data have distribution $p_1$, with time running from zero to one. We seek intermediate distributions $p_t$ and a velocity field $u_t(x)$ such that

$$
\frac{dX_t}{dt}=u_t(X_t),\qquad X_0\sim p_0
$$

produces distribution $p_t$ at every time. Under suitable smoothness conditions, density and velocity satisfy the continuity equation:

$$
\partial_t p_t(x)+\nabla\cdot\bigl(p_t(x)u_t(x)\bigr)=0.
$$

The equation expresses conservation of probability mass. Probability can enter a region through its boundary, and contraction can concentrate samples, but total probability is not created or destroyed. It also imposes compatibility: an arbitrary regression target does not automatically transport samples along a desired density path.

A probability path need not determine a unique velocity field. In multiple dimensions, additional motion can leave the density evolution unchanged. A conditional construction selects a field to learn rather than enumerating every solution. Path design consequently affects the regression function, trajectory geometry, and numerical difficulty.

The network $v_\theta(t,x)$ approximates the desired field. An exact mathematical endpoint does not imply an exact neural sampler: limited capacity introduces estimation error, and finite solver steps introduce integration error. Path definition, field estimation, and numerical execution are separate layers. A guarantee at one layer does not remove errors at the others.

## 3. How conditional labels learn a marginal velocity

A simple construction samples endpoints $X_0$ and $X_1$, then interpolates:

$$
X_t=(1-t)X_0+tX_1,\qquad U=X_1-X_0.
$$

The joint distribution of endpoints is their coupling. Independent sampling is one option; other couplings preserve the endpoint marginals while changing intermediate distributions and the learning problem.

Training samples a time and regresses the conditional velocity:

$$
\mathcal L(\theta)=
\mathbb E\left[\left\|v_\theta(t,X_t)-(X_1-X_0)\right\|^2\right].
$$

With unrestricted function capacity, the squared-loss minimizer is

$$
v^*(t,x)=\mathbb E[X_1-X_0\mid X_t=x].
$$

To verify this, split the label into its conditional mean and a residual with conditional mean zero. Expanding the square eliminates the cross term in expectation. The loss becomes regression error against the conditional mean plus conditional variance independent of the model. Lipman and colleagues establish the corresponding objective relationship for more general conditional probability paths; this interpolation is a concrete example.

Several endpoint pairs can pass through the same location at the same time. The model does not observe the pair identity, so it learns the average conditional velocity. Large variation between training labels may reflect a coupling with substantial conditional variance rather than a software error.

Endpoints require care as well. Some path parameterizations contain denominators that become small near an endpoint, affecting time sampling and numerical scale. This linear interpolation label has no such denominator, but arbitrary data distributions can still produce a marginal field that is difficult to learn near the boundary.

## 4. An analytic Gaussian transport example

All numbers in this section are illustrative calculations, not reported training experiments. Take independent $X_0\sim\mathcal N(0,1)$ and $X_1\sim\mathcal N(2,1)$. Their interpolated distribution has

$$
m_t=2t,\qquad s_t^2=(1-t)^2+t^2.
$$

Its variance falls to one half at the midpoint and then returns to one. Every conditional segment is straight, yet the distribution contracts and expands. This behavior comes from independent coupling, not from an unavoidable requirement of the endpoint Gaussians.

Gaussian conditioning gives the marginal field explicitly:

$$
u_t(x)=2+\frac{2t-1}{(1-t)^2+t^2}(x-2t).
$$

At $t=1/2$, the marginal velocity equals two everywhere. An individual paired training label might still be negative. There is no contradiction: inference needs the average velocity conditional on the current location. Comparing each label with the prediction checks regression loss, but does not justify demanding zero error for every pair.

The exact marginal ODE trajectory is

$$
X_t=2t+s_tX_0.
$$

Direct differentiation verifies the formula. It also supplies a useful implementation check: solver outputs should approach this analytic trajectory. For a general initial point, the velocity changes with time. Straight training segments therefore do not imply constant-velocity sampling trajectories.

Now change the coupling to $X_1=X_0+2$. Variance remains one and velocity remains two: transport becomes translation. Both constructions share the same start and end distributions while presenting different learning and sampling difficulty. Endpoint correctness alone does not determine computational cost.

## 5. Connections to diffusion and Rectified Flow

Song and colleagues derive a probability-flow ODE for score-based generation. With an exact score and appropriate regularity, it shares time marginals with the corresponding stochastic differential equation. Some diffusion paths can consequently be described through deterministic dynamics. This connection does not remove the need to align parameterization, loss weighting, and time direction.

| Perspective | Object learned directly | Main sampling concerns |
| --- | --- | --- |
| Score-based generation | Time-conditioned density gradient, or an equivalent noise parameterization | Noise schedule, parameter conversion, solver |
| Flow matching | Velocity for a chosen probability path | Conditional path, coupling, velocity integration |
| Rectified Flow | A field from a particular linear interpolation construction, optionally followed by reflow | Learned coupling, curvature, retraining cost |

Liu and colleagues discuss using a learned flow to establish a coupling and applying reflow. Their properties concern the paper's transport objectives and construction. They do not imply that any model trained once on linear interpolation supports accurate one-step generation. The Gaussian example already shows why: straight conditional segments under an independent coupling can yield changing marginal trajectories.

Choose a precise path and output parameterization before arguing that two methods are equivalent. Similar terminology does not make weights interchangeable. If training predicts noise and inference treats that output as velocity, a failed sampler cannot be repaired merely by increasing solver order.

Representation space also matters. Identical numerical errors in pixels and latent coordinates can create different visible distortions, and a latent decoder introduces its own limitations. The transport mechanism does not settle representation design for a complete generative system.

Flow matching usually avoids solving an ODE for each training example, which is a practical attraction of the regression objective. This does not remove integration from inference or make the training loss a negative log likelihood. Evaluating density for a continuous flow additionally requires integrating the field's divergence along a trajectory, under invertibility and regularity assumptions. Computing or estimating high-dimensional divergence has its own cost, so sampling and density evaluation deserve separate budgets.

## 6. Turning a velocity network into a sampler

This illustrative pseudocode uses fixed-step Euler integration:

```python
def sample(velocity, noise, steps):
    x = noise.copy()
    dt = 1.0 / steps
    for i in range(steps):
        t = i * dt
        x = x + dt * velocity(t, x)
    return x
```

There is no stochastic increment. Randomness comes from initial noise; adding a stochastic process would be another explicit sampling choice. Integration direction, time encoding, and the training path must agree. An interface that documents both endpoints is more reliable than a variable merely named `t`.

For our Gaussian field, one Euler step from zero produces $X_1^{\mathrm{Euler}}=2$, because $u_0(x)=2-x$. Every initial sample collapses to the mean. The correct endpoint is $2+X_0$, with variance one. A perfectly known velocity field can therefore produce a badly wrong distribution when integration is too coarse.

Higher-order solvers often reduce discretization error for smooth fields but require more network calls per step. Compare function evaluations, or NFE, rather than step counts alone. Adaptive methods also require error tolerances. Their error estimates depend on field regularity; neural fields and endpoint behavior can complicate local integration.

The official `facebookresearch/flow_matching` repository provides paths, solvers, and examples that help clarify component boundaries. Pin an implementation version and check the meaning of network outputs and solver conventions. Validate an analytic field before adding guidance or latent decoding so that later failures can be assigned to a specific component.

## 7. Choosing paths, couplings, and compute budgets

Independent pairing is straightforward and scales easily, but may create substantial conditional label variance. Minibatch transport pairing can reduce some crossing or distance while adding computation. A batch-level pairing is not proof of globally optimal transport. Its value must be assessed against total training cost and sampling benefit.

The time sampling distribution allocates optimization effort. Uniform time does not mean equal difficulty across the path. Oversampling selected intervals changes the objective unless weights compensate appropriately. A reported loss should not be described as an unbiased estimate of the original uniform-time objective after silently changing sampling.

Changing paths, enlarging networks, and improving solvers address different problems. Path design changes the target field, capacity changes approximation, and numerical methods change execution. Hold two fixed while modifying the third, and record total budgets. Simultaneously replacing all components makes a quality improvement hard to interpret.

For conditional generation, the condition belongs to the model's information set. A condition available only during training creates leakage. Guidance can push the sampling field away from the field defined by the training path. It can be useful, but the original path argument does not automatically guarantee the guided distribution's quality or diversity.

The appropriate decision depends on the application. Image generation may emphasize texture, semantics, and diversity; scientific simulation may prioritize conservation and tail behavior. Sharing a transport equation does not justify sharing acceptance thresholds. The evaluation should state which errors a user can tolerate and which require rejection or further review.

## 8. Separating three sources of error

First, test the solver with an analytic field. The Gaussian example supports checks of mean, variance, endpoint error for a fixed initial point, and convergence as NFE increases. Label these as synthetic calculations. They validate numerical execution, not real image quality.

Second, compare learned fields under a fixed path and solver budget. Held-out regression loss includes irreducible conditional variance, so raw losses from different couplings need not measure comparable difficulty. Combine time-specific error, marginal statistics, and final sample quality to determine whether approximation has improved.

Third, evaluate the full generative system. Observe quality, diversity, condition consistency, latency, and memory while controlling preprocessing, representation, and sampling budgets. Lower velocity loss need not improve every downstream metric. Rare structures can carry little weight in an average objective while being central to a user's requirements.

The boundaries remain clear. Finite data cannot establish all tail behavior; finite networks cannot guarantee exact fields; contraction or poor smoothness can amplify integration error. Distribution transport alone does not guarantee factual correctness, application constraints, or performance on unseen conditions. Those claims require separate evaluation.

A useful experiment sequence is to validate the path and analytic field, then training labels and time conventions, and finally system quality at fixed NFE. It distinguishes a field that was not learned, a trajectory that was integrated inaccurately, and a metric that does not express the requirement. Otherwise every failure risks being attributed to insufficient model size.

Two controls help interpret changes. Keep initial noise fixed while changing the solver to observe integration effects on the same sample, then keep noise and solver fixed while comparing learned fields. Neither control replaces distribution-level evaluation over many independent initial points. An attractive individual output can hide collapsed variance, as one-step Euler does in our example.

If only a few function evaluations are affordable, specify that constraint before training. Alternative couplings, paths, or a separate distillation procedure may help, but each changes something that needs validation. Truncating a multistep model to one step changes execution without supplying a new accuracy guarantee.

## 9. Public sources and further reading

The formulas use publicly defined methods and the independent illustrative derivation above. Relations between probability flow and flow matching require the exact-field and regularity assumptions of the respective papers. Rectified Flow properties should be interpreted within its coupling and reflow setup.

1. Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), checked against v2, 2023. Conditional paths, marginal fields, and the training objective relationship.
2. Song et al., [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456), checked against v2. Shared marginals of probability-flow ODEs and stochastic dynamics.
3. Liu et al., [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003), checked against v1. Coupling, Rectified Flow, and reflow.
4. Meta, [official flow_matching repository](https://github.com/facebookresearch/flow_matching). Paths, solvers, and implementation examples.

Continue with [selective state spaces and SSD](/en/posts/selective-state-spaces-and-ssd/) for another continuous-to-discrete computation problem, or [sparse autoencoders and causal features](/en/posts/sparse-autoencoders-and-causal-features/) to separate a learnable objective, a learned representation, and a verifiable explanation.
