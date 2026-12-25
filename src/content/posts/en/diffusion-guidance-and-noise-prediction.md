---
title: "Diffusion Guidance and Noise Prediction: From DDPM to Checkable Sampling"
description: "Derive forward noising and the epsilon-score identity, distinguish classifier guidance from CFG conventions, and check sampling, rescaling, and scheduler compatibility by hand."
date: 2026-12-25T01:58:00Z
lang: en
translationKey: diffusion-guidance-and-noise-prediction
tags: ["Generative models", "Diffusion models", "Noise prediction", "Classifier-Free Guidance"]
---

## 1. Start with a Folding-Lamp Sketch

Imagine a product-concept tool receiving this request: “folding desk lamp, slender arm, circular base, side-view pencil sketch, no lettering.” The designer wants several hinge mechanisms and proportions, not minor variations of one design. Condition adherence and useful diversity can conflict. This newly constructed task illustrates the mechanism; every numerical value below is an illustrative calculation, not a product experiment or paper reproduction.

Diffusion training does not ask a network to memorize which complete sketch belongs to one random seed. It corrupts known images and regresses a computable noise target. Generation starts from new noise and repeatedly uses predictions. Guidance modifies those predictions to favor condition-related structure. Three questions therefore matter: what does the network predict, how does the sampler interpret it, and what does guidance change?

DDPM supplies the Gaussian forward process and noise parameterization [1]. Classifier guidance adds a noisy-input classifier [2], while classifier-free guidance, or CFG, combines conditional and unconditional predictions [3]. These are method attributions, not guarantees for arbitrary checkpoints and schedules. We will not survey architecture evolution or treat generated sketches as dimensional, mechanical, or manufacturing validation.

## 2. How Forward Noising Supplies Targets

Let $x_0$ denote clean data and let $t=1,\ldots,T$ increase toward noise. Define single-step variance $\beta_t$, $\alpha_t=1-\beta_t$, $\bar\alpha_t=\prod_{j=1}^t\alpha_j$, and $\bar\alpha_0=1$. DDPM specifies

$$
q(x_t\mid x_{t-1})=
\mathcal N(\sqrt{\alpha_t}x_{t-1},\beta_t I).
$$

Combining independent Gaussian increments gives

$$
x_t=a_tx_0+b_t\epsilon,\qquad
a_t=\sqrt{\bar\alpha_t},\quad
b_t=\sqrt{1-\bar\alpha_t},\quad
\epsilon\sim\mathcal N(0,I).
$$

Training can sample $(x_0,c)$, time, and independent noise, construct $x_t$ directly, and minimize

$$
L_{\mathrm{simple}}=
\mathbb E\|\epsilon-\epsilon_\theta(x_t,t,c)\|^2.
$$

There is no need to simulate all preceding transitions. The target is standardized accumulated noise at the selected time, not merely the last increment. An output with image-shaped dimensions still represents noise, not a finished image.

For latent diffusion, $x_0$ means the encoded and correctly scaled latent. Decoder error is separate, and latent coordinates need not have pixel ranges. DDPM relates the simplified objective to reweighted variational-bound terms [1, Section 3]; it is not indiscriminately the exact negative log likelihood.

Time sampling and loss weights allocate optimization effort. Positive time-only weights preserve the ideal conditional-mean solution at each time, but change finite-network tradeoffs. Average losses under different weighting schemes are consequently not directly comparable.

Sketch captions must also match images. A front view mislabeled as a side view has a perfectly computable noise target but incorrect conditioning supervision. Resizing, cropping, and latent encoding require a consistent contract. Cropping away a base while retaining “circular base” creates an unreliable correspondence. Condition dropout should remove the specified conditioning information, not silently change normalization or the noise schedule.

Check three invariants before training: identical data, noise, and time reconstruct the same tensor; recovering clean data with the constructed input and true noise returns $x_0$; batched time coefficients broadcast onto the correct samples. Extra model capacity cannot repair these failures. These tests validate the input contract, not learning quality, and do not require a lossy latent decoder to reproduce the original image pixel for pixel.

## 3. Why Epsilon Is Related to the Score

Define the noisy conditional marginal and its score:

$$
p_t(x\mid c)=\int q(x\mid x_0)p_0(x_0\mid c)\,dx_0,
\qquad s_t(x,c)=\nabla_x\log p_t(x\mid c).
$$

Assume $b_t>0$, differentiable Gaussian kernels, permission to interchange differentiation and integration, and existence of the relevant conditional expectations. Then

$$
\nabla_x\log q(x\mid x_0)
=-\frac{x-a_tx_0}{b_t^2},
$$

and averaging over the posterior of $x_0$ gives

$$
s_t(x,c)
=-\frac{\mathbb E[\epsilon\mid x_t=x,c]}{b_t}.
$$

The ideal squared-loss minimizer is precisely
$\epsilon^*(x,t,c)=\mathbb E[\epsilon\mid x_t=x,c]$. Split the target into this mean and a zero-mean residual; the expanded squared loss has a vanishing expected cross term. Thus $s_\theta=-\epsilon_\theta/b_t$ estimates the score [1][3].

One sampled target $-\epsilon/b_t$ is not generally the marginal score. Multiple clean-sample and noise combinations can produce the same input, so the predictor averages them. High-noise uncertainty cannot be eliminated by supposedly recovering the seed.

An unconstrained neural vector field need not be the gradient of any scalar potential [3, Section 3.2]. Exact-density identities below concern exact, compatible scores, not arbitrary network outputs. Division by $b_t$ is invalid at the clean endpoint, and small $a_t$ amplifies errors when reconstructing clean samples.

The same derivation clarifies the clean estimate. For $a_t>0$,

$$
\mathbb E[x_0\mid x_t=x,c]
=\frac{x+b_t^2s_t(x,c)}{a_t}.
$$

This is a posterior mean, not a complete sketch sampled from the posterior. Several hinges may explain the current noisy input; their mean can lie between designs. Repeated state updates form the final sample. An intermediate clean prediction is not the uniquely justified design, which helps explain blurred previews and why one-step regression error does not measure final diversity.

## 4. Reverse Sampling Is More Than Subtraction

For $a_t>0$, noise prediction gives

$$
\hat x_0=\frac{x_t-b_t\epsilon_\theta}{a_t}.
$$

Substitution into the forward posterior mean produces the usual DDPM parameterization:

$$
\mu_\theta=
\frac1{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{b_t}\epsilon_\theta\right),
\qquad
x_{t-1}=\mu_\theta+\sigma_tz,\quad z\sim\mathcal N(0,I).
$$

One choice is $\sigma_t^2=\tilde\beta_t=\beta_t(1-\bar\alpha_{t-1})/(1-\bar\alpha_t)$; fixed $\beta_t$ or learned variance are other explicit choices [1][2]. A Gaussian posterior with known $x_0$ does not make the exact reverse distribution Gaussian when $x_0$ is unknown. Small-step Gaussian transitions approximate it. The final sampling step commonly omits fresh noise.

DDIM retains the same kind of training marginals while changing generative transitions [4]. For a jump from $t$ to an earlier schedule index $r$,

$$
x_r=\sqrt{\bar\alpha_r}\hat x_0+
\sqrt{1-\bar\alpha_r-\sigma_{t,r}^2}\,\hat\epsilon+
\sigma_{t,r}z,
$$

$$
\sigma_{t,r}=\eta
\sqrt{\frac{1-\bar\alpha_r}{1-\bar\alpha_t}}
\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_r}}.
$$

At $\eta=0$, fixed initial noise and model determine the output; changing initial noise still gives diversity. For positive $\eta$, the direction coefficient must decrease accordingly. Adding noise to an unchanged deterministic formula is incorrect. Skipped steps also cannot reuse adjacent-step DDPM coefficients without adjustment. Sharing a predictor does not make finite-step samplers equally accurate.

## 5. Two Guidance Methods and Two Conventions

Classifier guidance requires $p_\phi(c\mid x_t,t)$ trained on appropriate noisy inputs. With exact compatible distributions, Bayes' rule gives

$$
s_t(x,c)=s_t(x)+\nabla_x\log p_t(c\mid x).
$$

Starting from an unconditional score, define $g_\phi=\nabla_x\log p_\phi(c\mid x_t,t)$ and scale $\gamma$:

$$
s^{\mathrm{CG}}=s_u+\gamma g_\phi,\qquad
\epsilon^{\mathrm{CG}}=\epsilon_u-\gamma b_tg_\phi.
$$

Ideally $\gamma=1$ recovers the conditional score. Adding classifier gradients to an already conditional model instead reinforces an existing condition; its baseline differs. A common DDPM implementation shifts the mean by $\mu'=\mu+\gamma\Sigma g_\phi$. This follows a local first-order expansion of classifier log probability [2, Section 4], not an exact arbitrary-step transition. It need not equal every noise-modification scheme at finite step sizes.

CFG avoids a separate classifier. Random condition dropout trains one network for conditional and null-condition predictions [3]. Write these as $\epsilon_c,\epsilon_u$ and adopt the common interface convention:

$$
\epsilon^{\mathrm{CFG}}=\epsilon_u+s(\epsilon_c-\epsilon_u).
$$

| Convention | Formula | Ordinary conditional prediction | Reinforcement |
| --- | --- | --- | --- |
| This article's interface scale $s$ | $\epsilon_u+s(\epsilon_c-\epsilon_u)$ | $s=1$ | $s>1$ |
| Original CFG paper's $w$ | $(1+w)\epsilon_c-w\epsilon_u$ | $w=0$ | $w>0$ |

They satisfy $s=1+w$. “Zero guidance” is ambiguous without the convention: standard $s=0$ means unconditional prediction. Some pipelines bypass two-branch evaluation below a threshold, so inspect implementation behavior. A negative prompt also replaces the unconditional branch with another conditional distribution; it is no longer strictly an unconditional prior.

## 6. A Changed Score Is Not an Exact Clean Power Law

At the same time and noise schedule, exact branch scores satisfy

$$
s^{\mathrm{CFG}}_t
=s\,\nabla\log p_t(x\mid c)+(1-s)\nabla\log p_t(x)
=\nabla\log h_t(x),
$$

$$
h_t(x)\propto p_t(x\mid c)^s p_t(x)^{1-s}.
$$

This is a spatial-gradient identity at fixed $t$. Calling $h_t$ a density additionally requires a finite normalizer. It does not prove that the full reverse sampler produces $h_0$. For forward-noising operator $K_t$, generally

$$
K_t\!\left[p_0(\cdot\mid c)^s p_0(\cdot)^{1-s}/Z_0\right]
\ne p_t(\cdot\mid c)^s p_t(\cdot)^{1-s}/Z_t.
$$

Integration and nonlinear powers do not commute. Consequently, the family $h_t$ need not solve the original forward diffusion equation. Inserting its scores into the original reverse dynamics does not automatically invoke the theorem for reversing a compatible forward process. The actual forward-noised score of $h_0$ would require a different calculation.

A separate Gaussian illustration makes the mismatch explicit. Let $C\sim\mathcal N(0,3)$ and $X_0=C+U$, with independent $U\sim\mathcal N(0,1)$. The unconditional distribution is $\mathcal N(0,4)$, while conditioning on $c=1$ gives $\mathcal N(1,1)$. At $s=2$, the clean powered density has precision $2/1-1/4=7/4$, variance $4/7$, and mean $8/7$.

Now choose $a_t^2=b_t^2=1/2$. Noising that clean powered density gives variance $11/14$. Alternatively, noising the two original distributions first gives unconditional variance $5/2$ and conditional variance one. Combining their powers then gives variance $1/(2-2/5)=5/8$. Both densities are normalizable, yet their variances differ. No network error or numerical integration was involved: better training cannot repair this temporal incompatibility.

The exact conditional baseline $s=1$, compatible marginals, and correct terminal initialization are special conditions, not a general justification for $s>1$. Real systems add estimation error, finite-step approximation, clipping, and rescaling. CFG changes the sampling field and empirically trades condition-related quality against diversity [3]; it does not generally sample an exact clean powered distribution. This compatibility argument is a mathematical check, not a claimed new experiment.

## 7. A Complete Scalar Hand Calculation

Take one hypothetical sketch-latent coordinate. Set $\bar\alpha_t=0.64$, hence $a_t=0.8,b_t=0.6$, with constructed clean value $x_0=0.5$ and noise $\epsilon=1$:

$$
x_t=0.8\times0.5+0.6\times1=1.
$$

Suppose $\epsilon_u=0.9,\epsilon_c=0.7$. The conditional branch's sampled squared error is $(1-0.7)^2=0.09$, not a known true marginal-score error. With $s=3$, equivalently $w=2$,

$$
\epsilon^{\mathrm{CFG}}=0.9+3(0.7-0.9)=0.3,
\qquad
\hat x_0=\frac{1-0.6\times0.3}{0.8}=1.025.
$$

The score estimate is $-0.3/0.6=-0.5$. The unconditional and conditional estimates are $-1.5$ and $-7/6$; their guided combination also gives $-0.5$. A deliberately constructed classifier gradient $g_\phi=1/3$ at this point and $\gamma=3$ yields $0.9-3\times0.6/3=0.3$ too. Single-point agreement does not establish equivalence between real systems.

Choose adjacent $\bar\alpha_{t-1}=0.81$. Then $\alpha_t=64/81$, $\beta_t=17/81$. Use posterior variance and constructed draw $z=0.2$:

$$
\mu=\frac98\left(1-\frac{17/81}{0.6}\times0.3\right)
=\frac{145}{144}\approx1.006944,
$$

$$
\tilde\beta_t=\frac{0.19}{0.36}\frac{17}{81}
=\frac{323}{2916}\approx0.110768,
\qquad
x_{t-1}\approx1.006944+0.332818\times0.2
=1.073508.
$$

Deterministic DDIM with the same prediction gives

$$
x_{t-1}^{\mathrm{DDIM}}
=0.9\times1.025+\sqrt{0.19}\times0.3
\approx1.053267.
$$

Different updates reflect different sampling rules. Moreover, $\hat x_0=1.025$ is far from the constructed $0.5$: reinforcing a condition is not necessarily recovering the original sample more accurately. This coordinate is not “arm length,” so its increase cannot certify adherence. Semantic evaluation belongs on decoded images.

## 8. Design Schedules, Rescaling, and Acceptance Together

Lin and colleagues analyze training-inference mismatch from nonzero terminal SNR and samplers that do not start at the terminal timestep. They propose coordinated schedule, $v$-prediction, and guidance-rescaling changes [5]. In the unit-scale variance-preserving convention,
$\mathrm{SNR}(t)=\bar\alpha_t/(1-\bar\alpha_t)$. Residual training signal can mismatch pure Gaussian inference input. Their brightness findings concern their models and experiments, not an inevitable failure of every sketch tool.

Changing scheduler `prediction_type` does not retrain a checkpoint. Define

$$
v=a_t\epsilon-b_tx_0,\qquad
\hat x_0=a_tx_t-b_t\hat v,\qquad
\hat\epsilon=b_tx_t+a_t\hat v.
$$

This $v$ is not the flow-matching velocity label. At $a_t=0$, epsilon-to-clean division fails, while the $v$ conversion remains defined; compatible training and interfaces are still required. Altering a schedule changes encountered noise levels and may invalidate existing weights.

Strong CFG may increase circular-base and side-view frequency while reducing hinge variety, exaggerating outlines, or causing overexposure. The rescaling proposal computes output standard deviations per sample [5, Section 3.4]:

$$
\epsilon_{\mathrm{rescaled}}
=\epsilon^{\mathrm{CFG}}
\frac{\operatorname{std}(\epsilon_c)}
{\operatorname{std}(\epsilon^{\mathrm{CFG}})},\qquad
\epsilon_{\mathrm{final}}
=\rho\epsilon_{\mathrm{rescaled}}+(1-\rho)\epsilon^{\mathrm{CFG}}.
$$

Specify nonbatch reduction axes, standard-deviation convention, and zero-denominator protection. Rescaling corrects magnitude; it does not guarantee diversity recovery or distribution correctness, and is not identical to reducing $s$. The single coordinate above cannot validate within-sample standard deviation. If native predictions are $v$ or clean samples, check where the implementation rescales: standard-deviation ratios are not invariant across all parameterizations.

For a separate two-coordinate illustration, take $\epsilon_c=(1,3)$ and $\epsilon_u=(2,2)$. Scale $s=3$ gives $(-1,5)$. Population standard deviations are one and three, so full rescaling gives $(-1/3,5/3)$. Mixing with $\rho=1/2$ yields $(-2/3,10/3)$. The operation multiplies the entire vector, rather than centering and restoring its mean. Its mean changes from two to $4/3$. This checks numerical scaling, not repaired lamp geometry.

| Interface check | Acceptance question |
| --- | --- |
| Data and latent scale | Do encoding, scaling, and decoding match the checkpoint? |
| Time and schedule | How do mathematical and code indices align; is initialization at the intended noise endpoint? |
| Prediction type | Does the scheduler expect epsilon, $v$, or a clean sample? |
| Input scaling and variance | Is required scaling applied; is a variance head mistakenly guided too? |
| Guidance and rescaling | How is null conditioning encoded; which coefficient and reduction conventions apply? |

First fix the model, prompts, initial-noise set, and schedule, then sweep guidance. Next hold guidance fixed and compare rescaling. Measure adherence separately for arm, base, side view, and absence of lettering. Add blinded sketch-usability review, duplicate-design rate, geometric-variant coverage, end-to-end latency, and memory. Include every candidate rather than selected attractive outputs.

Finally compare samplers under matched network-evaluation budgets and record actual two-branch work. One batched call still computes both branches. Validate noising, parameter conversions, and updates on synthetic tensors before image evaluation. Falling noise error, improved adherence, and increased diversity are separate outcomes. If stronger guidance merely darkens contours without improving structure, record that failure instead of assuming a larger coefficient will solve it.

Stratify prompts into simpler and harder subsets: single versus multisegment arms, ordinary side views versus strict no-lettering requests. An average adherence rate can hide collapse on complex hinges. Paired seeds reveal how individual designs change, but coverage requires many independent seeds; a paired image set does not characterize the full distribution. Time-varying guidance is a new sampling policy needing separate acceptance, not an automatic extension of fixed-scale explanations.

Low-guidance exploration and stronger-conditioning modes are possible product choices, not assumed requirements. Whether both help needs actual user testing. Selected concepts still require dimensional and structural review. A generator proposes candidates; it does not approve engineering drawings. This keeps any parameter benefit bounded by the task actually evaluated.

## 9. Related Reading

[Flow Matching: From Paths to Sampling](/en/posts/flow-matching-from-paths-to-sampling/) develops paths, marginal velocities, and integration error. This lecture adds variance-preserving noise prediction and guidance interfaces without repeating that transport overview.

[World Models: From Video to Control](/en/posts/world-models-from-video-to-control/) explains why appearance cannot replace action-consequence validation; sketches likewise need independent structural and manufacturing checks. [Distillation: Supervision and Distribution](/en/posts/distillation-supervision-and-distribution/) separates training conditions from deployment distributions. A few-step student distilled from a guided teacher need not retain the teacher's CFG scale or scheduler contract.

## 10. References

1. Ho, Jain, Abbeel. [Denoising Diffusion Probabilistic Models](https://arxiv.org/html/2006.11239v2). 2020, v2. Sections 2–3: forward marginals, posterior, and epsilon parameterization.
2. Dhariwal, Nichol. [Diffusion Models Beat GANs on Image Synthesis](https://arxiv.org/html/2105.05233v4). 2021, v4. Section 4: noisy classifiers, mean shifts, and score modification.
3. Ho, Salimans. [Classifier-Free Diffusion Guidance](https://arxiv.org/html/2207.12598v1). 2022 arXiv v1. Section 3: condition dropout, the $w$ convention, and exact versus estimated score fields.
4. Song, Meng, Ermon. [Denoising Diffusion Implicit Models](https://arxiv.org/html/2010.02502v4). First released in 2020; checked against v4. Shared training marginals and adjustable stochastic transitions.
5. Lin, Liu, Li, Yang. [Common Diffusion Noise Schedules and Sample Steps are Flawed](https://arxiv.org/html/2305.08891v4). First released in 2023; checked against v4. Section 3: terminal SNR, $v$ parameterization, and guidance rescaling.
6. Hugging Face. [DDIMScheduler Documentation](https://huggingface.co/docs/diffusers/v0.38.0/en/api/schedulers/ddim). v0.38.0 interface: prediction types, timesteps, input scaling, and clipping. Interface documentation does not replace checkpoint-compatibility tests.
