---
title: "Test-Time Adaptation: Gradient Objectives, Online State, and Resets"
description: "Derive the update mechanisms of original TTT, Tent, and CoTTA, examine confident errors, and specify complete resets and delayed-label prequential evaluation."
date: 2026-12-23T00:50:00Z
lang: en
translationKey: test-time-adaptation-objectives-and-state
tags: [Test-Time Adaptation, Self-Supervision, Gradient Optimization, Continual Learning, Evaluation]
---

A camera changes orientation, and a digit classifier starts reading some sixes as nines. Human labels are temporarily unavailable, but images keep arriving. Can those images improve the model? An answer needs a computable objective, a trainable parameter set, a prediction order, and a rule for what the next image inherits.

This article examines original test-time training, or TTT, entropy minimization through Tent, and continual adaptation through CoTTA. The subject is unlabeled parameter optimization. Longer reasoning, conversation storage, and retrieval updates can change behavior, but they do not implement the gradient steps described here.

## 1. Define the Information and Update Boundary

Let the source-trained model be $f_{\theta_0}$, incoming inputs be $x_t$, and unknown labels be $y_t$. Unlabeled adaptation constructs an objective from permitted inputs and current state:

$$
\theta_{t+1}=\theta_t-\eta\nabla_\theta L_{\mathrm{aux}}(x_t;\theta_t).
$$

This equation is incomplete as an algorithm. We still need the trainable subspace, normalization policy, and prediction order. If only selected parameters change, gradients are taken in that subspace. A frozen classifier head does not imply an unchanged classifier function when its input features move.

TTT and TTA do not divide neatly into gradient-based and gradient-free methods. [Tent](https://arxiv.org/abs/2006.10726) performs gradient updates. Original TTT specifically prepares a shared representation by jointly training supervised and auxiliary objectives, then continues auxiliary optimization during testing. Continual learning is broader: it may involve labels, replay, or new classes. Our scope is unlabeled adaptation with fixed classes. Test-time-training layers also require their own definition of fast state; a shared name does not make them interchangeable with these model adaptation algorithms.

## 2. Original TTT Prepares the Auxiliary Task

[Sun et al.](https://arxiv.org/abs/1909.13231) use a shared feature extractor $\theta_e$, a main-task branch $\theta_m$, and a self-supervised branch $\theta_s$. Source training minimizes:

$$
\min_{\theta_e,\theta_m,\theta_s}
\frac1n\sum_i
\left[
\ell_m(x_i,y_i;\theta_e,\theta_m)
+\ell_s(x_i;\theta_e,\theta_s)
\right].
$$

Their auxiliary task predicts which of four right-angle rotations was applied to an image. The transformation supplies its own label; the object class does not. Shared features connect this task to classification. Attaching an arbitrary auxiliary head after source training would not establish the same connection.

At test time, the main branch remains fixed while the shared extractor adapts on the current image and augmented copies:

$$
\theta_e^+=\theta_e-\eta\nabla_{\theta_e}
\ell_s(x;\theta_e,\theta_s),\qquad
\widehat y=f_{\theta_e^+,\theta_m}(x).
$$

The method adapts before predicting. Its standard version starts each sample from source parameters and discards its adapted parameters afterward. The online version starts from the previous sample's adapted parameters. Repeated steps are possible, but over-optimizing the auxiliary task can move features away from what the main head needs.

The paper's main configuration uses Group Normalization rather than treating one image's augmented copies as a reliable BN batch. Its frozen, jointly trained baseline also matters: comparing only ordinary source training against TTT would mix the benefit of joint training with the benefit of test-time updates. No benchmark numbers are needed for this distinction.

A perfectly generated auxiliary label is not necessarily useful task information. The rotation angle is known without annotation error, but features that predict it can be irrelevant to recognition. Better auxiliary accuracy establishes progress on that auxiliary task. Independent main-task evaluation must establish whether the shared representation improved. Deterministic supervision does not make its gradient direction automatically trustworthy.

## 3. Gradient Alignment Is a Local Condition

In the same trainable parameter space, write the true task gradient as $g_m=\nabla\ell_m(x,y;\theta)$ and the auxiliary gradient as $g_a=\nabla\ell_a(x;\theta)$. One plain gradient step gives:

$$
\ell_m(\theta-\eta g_a)-\ell_m(\theta)
=-\eta\,g_m^\top g_a+O(\eta^2).
$$

A positive dot product helps to first order for a sufficiently small step. A negative one indicates interference. If the task loss is $L$-smooth along the step, the descent bound is:

$$
\ell_m(\theta-\eta g_a)
\le\ell_m(\theta)-\eta g_m^\top g_a
+\frac{L\eta^2}{2}\|g_a\|^2.
$$

Positive alignment must still outweigh the quadratic term. [Original TTT's theory](https://arxiv.org/html/1909.13231v3) gives a sufficient condition under smoothness, convexity, and bounded-gradient assumptions. The local expansion here does not require pretending that a whole neural network is convex. It also does not guarantee accuracy improvements for arbitrary networks, step sizes, or repeated updates. Lower task cross-entropy need not change a discrete prediction.

The task gradient contains the unavailable label. It can diagnose objective compatibility on an independent labeled development set, but cannot serve as an unlabeled deployment oracle. With momentum or Adam, the actual displacement differs from $-\eta g_a$. The relevant local quantity is then the task gradient dotted with that displacement, not a mechanically reused raw-gradient condition.

For a nonzero auxiliary gradient and positive alignment, the bound gives strict descent when the step size is below $2g_m^\top g_a/(L\|g_a\|^2)$. This explains the risk of weak alignment combined with large gradients or steps. It is not a deployable learning-rate formula: it still contains unknown task labels and a local smoothness constant. Alignment and curvature can change after each update, so a favorable first step does not justify the remaining steps.

## 4. Tent Differentiates Prediction Entropy

Tent starts with an existing differentiable probabilistic classifier without requiring source joint training. For batch $B_t$, it minimizes:

$$
L_H(B_t;\phi)=
-\frac1{|B_t|}\sum_{x\in B_t}\sum_c
p_\phi(c\mid x)\log p_\phi(c\mid x),\qquad
\phi^+=\phi-\eta\nabla_\phi L_H.
$$

Here $\phi$ contains channel-wise normalization scales and shifts; other weights stay frozen. Batch means and variances are estimated during the forward pass. Affine parameters $\gamma,\beta$ are optimized during backpropagation. Statistical estimation and gradient optimization are separate operations.

[Tent's paper](https://arxiv.org/abs/2006.10726) describes a default online step that predicts the current batch and then updates parameters for subsequent batches. The [official implementation](https://github.com/DequanWang/tent/blob/master/tent.py) returns the outputs computed before that step. With multiple steps, the final returned outputs reflect earlier updates, but still precede the last update.

Thus one update per batch does not necessarily mean a post-update prediction for that batch. Original TTT has a different order. Current-batch normalization already affects Tent's current outputs, so a pre-gradient-update prediction is not equivalent to frozen source inference. A normalization-only control should use the same batch statistics without optimizing affine parameters.

Batch composition is part of the method. Same-domain images and mixed-camera batches can produce different statistics; changing an image's batch companions can change its prediction. Single-image BN viability also depends on spatial dimensions and layer structure. Waiting to collect a larger batch may stabilize statistics but adds service latency. An evaluation should preserve both the batching rule and its waiting cost.

## 5. Camera Orientation and Confident Errors

The following camera case and all numerical values are **original illustrations, not experimental results**. Restrict the classes to six and nine, with labels defined by reading a display in its upright business orientation. Stream A contains clear, upright images; B introduces poor lighting and changed camera orientation; A then returns. Evaluation labels arrive later.

Without a display frame or another orientation cue, a rotated six may be indistinguishable from an upright nine. Knowing the augmentation applied does not make its angle identifiable from pixels. Conversely, a frame can create a shortcut: rotation prediction becomes easy from border position without repairing digit features. Identifiability and semantic relevance are different requirements.

Demanding class invariance under every rotation would be wrong for this task. Retain valid orientation information and choose transformations that preserve the business label. An alternative auxiliary objective requires source preparation and independent validation; it should not be presented as the original paper's configuration.

Now consider a true six with predicted probabilities $(p_6,p_9)=(0.1,0.9)$. An illustrative sharpening produces $(0.01,0.99)$. Using natural logarithms:

$$
H(0.1,0.9)\approx0.325,\quad H(0.01,0.99)\approx0.056,
\qquad
-\log0.1\approx2.303,\quad-\log0.01\approx4.605.
$$

Entropy decreases while true-label loss increases. Both predictions are wrong. This is a feasible probability counterexample, not a claim that a particular BN model necessarily takes this step. If $p=\sigma(a)$ denotes the probability of nine, then $dH/da=p(1-p)\log((1-p)/p)$. For $p>1/2$, entropy descent in $a$ further increases the wrong class probability.

A time block dominated by nines can also bias shared updates against rare sixes. Predicting one class confidently for every input yields low average conditional entropy. Enforcing balanced predictions is not an automatic cure: real class frequencies may be unequal. Inspect per-class recall and labeled class composition, rather than treating the prediction histogram as ground truth.

## 6. Reset the Learning State, Not Just Weights

Episodic adaptation needs a declared boundary: one sample, one batch, or an externally identified session. These define different algorithms. Online adaptation retains previous updates and assumes recent inputs remain useful. Evaluator-only knowledge of A/B transitions must not silently supply reset boundaries unavailable in deployment.

Represent learning state as $S_t=(\theta_t,o_t,b_t,\bar\theta_t,r_t)$: model parameters, optimizer state, normalization state, teacher parameters, and randomness. Methods need only their actual components, but must specify every component they use.

| State | Episodic boundary | Online inheritance | Weight-only reset misses |
| --- | --- | --- | --- |
| Parameters | Restore declared source/start state | Keep adapted weights | Other components can still change outputs |
| Optimizer and scheduler | Restore moments, momentum, and step count | Retain gradient history | Old-domain direction and step size |
| BN configuration and buffers | Restore declared statistics policy and mode | Retain or re-estimate as specified | Stale buffers or changed mode |
| EMA teacher and anchor | Restore teacher; preserve source anchor identity | Retain teacher; keep anchor fixed | Adapted teacher predictions |
| Random generators | Use predefined seeds or streams | Continue predefined streams | Unreproducible augmentations and masks |

For example, $v_t=\mu v_{t-1}+g_t$ retains B-domain momentum after a weight reset unless optimizer state is restored. [Tent's code](https://github.com/DequanWang/tent/blob/master/tent.py) snapshots both model and optimizer. It disables BN running-statistic tracking and forces current-batch statistics, so describing it as accumulating target running means would be inaccurate. Other BN policies require their corresponding buffers.

Exact replay also needs the data cursor and random state. Independent episodes need not repeat identical randomness, but comparisons must predefine their random streams. A forward pass can mutate statistical state before any optimizer step.

An executable episode protocol restores its start state, reads permitted inputs, performs the declared forwards and updates, stores the issued predictions, and discards or archives the resulting state. An online protocol initializes once and inherits state in input order. After interruption, it must resume a complete checkpoint. Reloading source weights halfway through a stream silently converts online adaptation into a sequence of resets.

## 7. CoTTA Adds a Teacher and Source Restoration

[CoTTA](https://arxiv.org/abs/2203.13591) uses a weight-averaged teacher to provide soft pseudo-labels, optionally averages augmented predictions, and fits the student to that target. With teacher target $q_t$:

$$
L_C=-\sum_c q_t(c)\log p_{\theta_t}(c\mid x_t),\qquad
\bar\theta_{t+1}=\alpha\bar\theta_t+(1-\alpha)\theta_{t+1}^{\mathrm{grad}}.
$$

The target is detached during student backpropagation. This is teacher-student consistency, not jointly differentiating one instantaneous entropy objective. Source-model confidence selects whether augmentation averaging is used; it is a proxy for domain difference, not proof of correctness. The method returns a teacher prediction.

Afterward, selected student weight elements are restored to source values:

$$
M_j\sim\mathrm{Bernoulli}(\rho),\qquad
\theta_{t+1}=M\odot\theta_0+(1-M)\odot\theta_{t+1}^{\mathrm{grad}}.
$$

Conditional on the gradient-updated weights, the expected restored weights are $\rho\theta_0+(1-\rho)\theta_{t+1}^{\mathrm{grad}}$. This pulls toward a source anchor without replaying source data or resetting the whole model. For nonlinear networks, predictions at expected parameters do not equal expected predictions.

Teacher smoothing can retain bias, and restoration can limit useful plasticity when the source model is unsuitable. Valid augmentations and restoration probability still need development selection. The [official CIFAR implementation](https://github.com/qinenergy/cotta/blob/main/cifar/cotta.py) updates the student, updates the EMA teacher, and then restores student elements. Stochastic restoration does not clear optimizer moments. A full episodic reset is a separate operation.

## 8. Evaluate Prequentially with Delayed Labels

Freeze the algorithm, not necessarily its parameters. Predeclared unlabeled updates are the object of an online evaluation. Feed frozen, episodic, and online variants the same A→B→A sequence, batch sizes, valid augmentations, and per-step update budget. When objectives differ, account separately for source preparation and teacher computation.

Prequential evaluation records the prediction actually issued at each step and scores it when its label becomes available. For a Tent-style predict-then-update protocol:

$$
\widehat p_t=f_{S_t}(x_t),\qquad
S_{t+1}=U(S_t,x_t),\qquad
a_t=t+d_t.
$$

Here $a_t$ is label arrival time and $d_t$ its delay. Original TTT instead constructs $S_t^+$ from the current unlabeled input before recording $f_{S_t^+}(x_t)$. Changing that order changes the method. Both permit current inputs and prohibit future batches; they have different latency implications.

An illustrative image arrives at 10:00, its prediction is stored, and unlabeled adaptation runs. Its label arrives at 10:10 and scores the original prediction. Do not rerun a stronger checkpoint and overwrite the old answer. Strictly unlabeled protocols keep labels out of the updater. Delayed supervised adaptation requires a separate protocol specifying when labels can influence gradients and stopping.

Log the parameter and statistics versions used for predictions, update counts, and label receipt times. Report pending labels: scoring only quickly annotated cases can introduce selection bias. Waiting for labels to mature after evaluation is acceptable if they cannot retroactively affect the adaptation trajectory.

Report time-block error and cross-entropy, recovery after A returns, per-class recall, and newly introduced versus corrected errors relative to freezing. Entropy, parameter drift, and teacher agreement are diagnostics, not substitutes for truth. Count extra forwards, backward passes, state copies, and teacher/anchor memory. Estimate uncertainty by camera or time block rather than treating neighboring video frames as independent replicates.

Use fresh images when A returns, rather than identical repeated frames, to separate recovery from sample memorization. Every compared method still receives the same fixed stream. At predetermined checkpoints, read-only probes of archived state can measure earlier-domain performance. They must not mutate statistics or feed labels into later adaptation. Such probes distinguish current-domain adaptation, retention, and reacquisition after returning to A.

## 9. Choose an Update and Its Failure Boundary

Original TTT is a clear starting point when source training is controllable and the auxiliary task has a defensible semantic connection. For an existing BN classifier with a small online budget, compare Tent against normalization alone. Consider CoTTA when continual shifts justify teacher smoothing and source anchoring. This article provides no experimentally established ranking.

Freezing or refusing updates may be preferable for short streams, persistent class skew, strong source performance, or unresolved orientation ambiguity. Admission thresholds and reset triggers must be declared before final labels are inspected. Choosing the best reset boundary from test errors tunes the strategy on the test set.

Unlabeled inputs are not inherently trustworthy. Abnormal image streams can corrupt gradients and statistics; detection alone does not establish that adaptation can repair them. Small parameter drift and stochastic restoration provide no general behavioral or safety guarantee.

The preceding batch article, [Offline RL Support and Conservative Values](/en/posts/offline-rl-support-and-conservative-values/), examines values without action evidence; here the unsupported quantity is a proxy gradient without task labels. Existing posts on [time-series agents](/en/posts/time-series-agents-with-tools/), [recursive improvement](/en/posts/recursive-improvement-evidence/), and the [agent harness](/en/posts/agent-harness-from-first-principles/) cover availability, improvement evidence, and execution state. The addition here is the learning state jointly determined by parameters, optimizer history, and teachers.

## References

1. Sun et al., [Test-Time Training with Self-Supervision for Generalization under Distribution Shifts](https://arxiv.org/abs/1909.13231), ICML 2020, arXiv v3. Joint training, per-sample updates, online inheritance, and qualified gradient-alignment theory.
2. Wang et al., [Tent: Fully Test-Time Adaptation by Entropy Minimization](https://arxiv.org/abs/2006.10726), ICLR 2021, arXiv v3. Entropy gradients, normalization affine parameters, and online prediction order.
3. Wang et al., [Continual Test-Time Domain Adaptation](https://arxiv.org/abs/2203.13591), CVPR 2022, arXiv v1. Teacher averaging, augmentation selection, and stochastic source restoration.
4. [Official Tent repository](https://github.com/DequanWang/tent), especially `tent.py`. Model/optimizer snapshots, BN configuration, and returned outputs; illustrative repository examples are not exact paper reproductions.
5. [Official CoTTA repository](https://github.com/qinenergy/cotta), especially `cifar/cotta.py`. Teacher update, restoration, and complete resets; task-specific implementation details require a fixed version in experiments.
