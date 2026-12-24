---
title: "LoRA Optimization and Scaling: Initialization Gradients and Multi-Adapter Capacity"
description: "Derive zero-initialization gradients, work through an original matrix example, and distinguish rank, scaling, module coverage, adapter merging, and QLoRA deployment."
date: 2026-12-24T01:04:00Z
lang: en
translationKey: lora-low-rank-updates-and-capacity
tags: [LoRA, Parameter-Efficient Fine-Tuning, Gradient Optimization, Quantization, Evaluation]
---

Adapting a pretrained model may require changing only a few relationships between input and output directions. Updating every weight is expensive, but fewer trainable parameters do not establish that a task can be learned. LoRA raises three separate questions: which matrices may change, which changes the factors can express, and whether optimization actually learns those changes.

This article concerns low-rank **parameter updates**, not shorter activation sequences or an inevitable advantage for any training order. It uses public LoRA, QLoRA, rsLoRA, and DoRA papers and official PEFT documentation. All concrete matrix values and calculations are original educational illustrations, not measurements or paper reproductions.

## 1. Change the Weight, Not the Whole Model's Rank

[Hu et al.'s LoRA construction][1] modifies a pretrained linear layer as:

$$
y=(W_0+sBA)x,\qquad
A\in\mathbb R^{r\times d_{\mathrm{in}}},\quad
B\in\mathbb R^{d_{\mathrm{out}}\times r}.
$$

Here $x,y$ are input and output column vectors, $W_0$ is frozen, $A,B$ are trainable, $r$ is the configured rank, and $s$ is a scale. The increment $\Delta W=sBA$ has rank at most $r$. The effective weight $W_0+\Delta W$ need not be low-rank. The base path still reads the complete input, and the model's width remains unchanged.

The immediate savings concern gradients and optimizer states for frozen weights, not all base-weight storage or forward computation. Ignoring biases, one target matrix adds $r(d_{\mathrm{in}}+d_{\mathrm{out}})$ parameters. Activations, temporary buffers, and other trainable modules require separate accounting. A small adapter file does not describe peak training memory.

Factorizing a known update and training factors directly are also different operations. The former begins with a target matrix; the latter changes both factors through loss feedback. They can share an expressiveness bound without sharing an optimization trajectory. We do not assume that a full-fine-tuning endpoint is already available.

## 2. How Zero Initialization Produces the First Gradient

Let $G=\nabla_W L$ be the loss gradient for effective weight $W=W_0+sBA$. The chain rule gives:

$$
\nabla_B L=sGA^\top,\qquad
\nabla_A L=sB^\top G.
$$

$G$ has the weight's shape. Current input directions determine the gradient into $B$, and current output directions determine the gradient into $A$. Ordinary LoRA therefore does not remain in one fixed random subspace: both factors can learn, although their current values constrain current gradients.

The original paper initializes $A$ with Gaussian randomness and $B$ with zeros. [PEFT's default][5] uses Kaiming-uniform $A$ and zero $B$. Both start with zero increment and the corresponding base function. Initially $\nabla_A L=0$, while $\nabla_B L$ can be nonzero. If $GA^\top=0$, even that first data update vanishes.

For simultaneous plain SGD, learning rate $\eta$, no momentum, and no regularization:

$$
B_1=-\eta sGA_0^\top,\quad A_1=A_0,\quad
\Delta W_1=-\eta s^2GA_0^\top A_0.
$$

These use one gradient evaluation at the initial point, not an alternating update that recomputes $A$'s gradient after changing $B$. Without orthonormal rows, $A_0^\top A_0$ is not an orthogonal projector. The first displacement reweights the full gradient through those directions. Once $B$ becomes nonzero, a later backward pass can train $A$.

Zero initial gradient describes the data-loss contribution. Weight decay, existing optimizer moments, alternative initialization, or alternating steps can change actual movement. Initializing both factors to zero kills both ordinary data gradients. Inspect gradients and parameter changes; an initially unchanged output alone does not indicate a disconnected adapter.

## 3. Interpret Rank and Scaling Under Explicit Assumptions

Rank bounds one increment matrix. It does not count facts, concepts, or tasks. Factors may learn redundant directions or nearly zero singular values. Multiple layers, nonlinearities, and residuals further prevent summing layer ranks into one behavioral capacity.

Factor coordinates are nonunique: for invertible $r\times r$ matrix $R$, $(BR)(R^{-1}A)=BA$. Identical increments can have different factor norms and optimization conditioning. Comparing individual factor entries or norms is therefore weaker than comparing effective updates and their effects on representative inputs.

Original LoRA uses $s=\alpha/r$. [rsLoRA][3] proposes $s=\alpha/\sqrt r$ and analyzes stable signal and gradient scales under its random-initialization, moment, and limiting-rank assumptions. This addresses scaling-induced learning collapse, not a guarantee that increasing rank improves validation quality. The paper explicitly separates stability from learned feature quality.

The first-step SGD expression contains $s^2$, but factor statistics also change with rank. Adam's adaptive normalization differs from plain SGD, so that coefficient does not predict a complete Adam trajectory. Record scaling, $\alpha$, initialization, and learning rate when comparing ranks. An unfair scale comparison cannot establish capacity saturation.

A larger rank with no gain might reflect insufficient data, unsuitable target modules, incomplete optimization, or a task requiring no additional directions. Enlarging the expressible set neither forces optimization to find a better solution nor guarantees monotonic test performance.

## 4. Module Selection Determines Where Change Is Allowed

Transformer query, key, value, and attention-output projections play different roles, as do feed-forward gate, up, and down projections. Queries and keys affect matching; values affect retrieved content; output projections affect writing back into the residual stream. Feed-forward projections change feature interactions. Extra rank in one location cannot substitute for prohibiting updates elsewhere.

[QLoRA][2] emphasizes broader linear-layer coverage. [PEFT][5] offers `target_modules="all-linear"` and per-module rank and scale settings. These are configuration tools, not universal quality guarantees. Inspect actual matches for output heads, tied weights, fused QKV, and experts implemented as parameter tensors.

A useful comparison begins with query/value adaptation, then expands coverage to attention outputs and feed-forward layers at fixed data and training budget. Record the added parameters. Equal rank with wider coverage changes the parameter budget; lowering local ranks to match that budget studies a coverage-versus-rank tradeoff, not one isolated variable.

New special tokens require an appropriate trainable embedding or output-head path. LoRA cannot automatically repair an entirely frozen new-symbol interface. Additional trainable embeddings, biases, or task heads may be justified, but include them in configuration and saved artifacts rather than attributing their contribution entirely to the factors.

## 5. A Hand-Checkable Gradient and Capacity Example

Every number here is educational. Set $W_0=I_3$, desired weight $W_\star=I_3+D$, and $D=\operatorname{diag}(2,1,0)$. Use coordinate-basis inputs $e_1,e_2,e_3$ with targets $W_\star e_i$. Define half the **sum**, not mean, of squared errors:

$$
L=\frac12\sum_{i=1}^3
\|(W_0+BA)e_i-W_\star e_i\|_2^2
=\frac12\|BA-D\|_F^2.
$$

$I_3$ is the identity matrix, $\|\cdot\|_F$ the square root of the sum of squared entries, and $s=1$. Two independent corrections are needed: the first input coordinate must write an additional amount to the first output, and the second must independently correct the second output. The already full-rank base does not remove the increment's constraint.

For rank one, initialize $A_0=(1,0,0)$ and $B_0=(0,0,0)^\top$, with $\eta=0.5$. Initially $G=-D$, so $\nabla_B L=(-2,0,0)^\top$ and $\nabla_A L=0$. Simultaneous SGD gives $B_1=(1,0,0)^\top$ and increment $\operatorname{diag}(1,0,0)$. Loss decreases from $2.5$ to $1$, but the second coordinate remains uncorrected.

Now $B$ is nonzero, so the next backward pass can give $A$ a nonzero gradient. Initial gradient asymmetry is not permanent freezing. Nevertheless, no rank-one matrix can exactly express $D$. Its singular values are $2,1,0$; the best rank-one approximation retains the first component, leaving minimum loss $0.5$. This bound applies to this matrix-square-loss problem, not language-model error.

Rank two admits an exact representation:

$$
A=\begin{bmatrix}1&0&0\\0&1&0\end{bmatrix},\qquad
B=\begin{bmatrix}2&0\\0&1\\0&0\end{bmatrix}.
$$

Then $BA=D$ and loss is zero. This proves existence, not optimizer convergence. Evaluation on $e_1$ alone would allow both ranks to appear perfect; $e_2$ exposes the missing correction. Real tests likewise need independent requirements. Apparent capacity sufficiency may simply mean the test never asks for another direction.

## 6. Merging and Multi-Adapter Rank Are Different Questions

With adapter dropout disabled for inference, ordinary linear LoRA permits $W_{\mathrm{merged}}=W_0+sBA$, as described by [LoRA][1]. Exact arithmetic makes this equivalent to the parallel branch with the same increment; floating-point operation order can introduce differences. Merging removes explicit adapter computation, not the base matrix multiplication or KV cache.

For compatible adapters sharing a base and target matrix:

$$
\Delta W=\sum_{j=1}^m c_js_jB_jA_j,\qquad
\operatorname{rank}(\Delta W)\le
\min\left(d_{\mathrm{in}},d_{\mathrm{out}},\sum_jr_j\right).
$$

$m$ counts adapters, $c_j$ weights them, and $s_j,r_j$ are their scales and ranks. This is an upper bound: overlap and cancellation reduce rank. Educational increments $\operatorname{diag}(2,0,0)$ and $\operatorname{diag}(0,1,0)$ each have rank one and sum to rank two. Equal and opposite increments instead cancel to zero.

Exact weighted addition can concatenate $[c_1s_1B_1,\ldots,c_ms_mB_m]$ horizontally and stack the $A_j$ vertically, with unit external scale. Multiplication introduces no cross terms. Averaging factors separately generally introduces unwanted $B_iA_j$ terms. Their nonunique coordinates make factor averaging still more problematic.

Continue with the educational values above. The first adapter has $B_1=(2,0,0)^\top,A_1=(1,0,0)$; the second has $B_2=(0,1,0)^\top,A_2=(0,1,0)$, both with unit scale. Their desired average increment is $\operatorname{diag}(1,0.5,0)$. Averaging factors separately instead produces top-left block $\begin{bmatrix}0.5&0.5\\0.25&0.25\end{bmatrix}$. The off-diagonal entries make an input coordinate affect an output that should remain untouched, and even the diagonal entries are wrong. The error comes from composition, not training data or the base model. Declaring whether fusion averages effective weights or factor coordinates is an independently checkable engineering requirement.

Compressing the concatenation back to a smaller rank introduces approximation and requires new evaluation. Routing each request to one adapter still applies only that adapter's update. An inventory's total rank is not each request's capacity. Routing, weight fusion, and output ensembling are distinct mechanisms.

Merging one update and training a fresh low-rank increment can accumulate a change exceeding one round's rank in shared coordinates. It does not force independent directions. The training starting point and optimizer state also change. This algebra establishes no inevitable ranking of training schedules or task quality.

## 7. Separate Low Rank, Quantization, and Direction Decomposition

[QLoRA][2] trains adapters through a frozen four-bit base. The paper distinguishes low-precision storage from computation, typically BF16: weights are dequantized for use, and gradients flow through base computations into adapters. It does not train every base weight as a four-bit variable. NF4, double quantization, and paged optimizers address representation, quantization-constant storage, and memory spikes respectively.

QLoRA does not guarantee identical accuracy or speed in every inference engine. Merging into the original high-precision base, merging into the training-time dequantized base, and requantizing a merged weight produce different effective weights. Quantization generally does not commute with addition. Verify the actual delivery path, not only an unmerged training model.

[DoRA][4] separates magnitude from direction, adapting direction through low-rank factors while learning magnitude separately. This is not simply a larger LoRA rank; the final weight difference does not automatically obey ordinary $sBA$'s rank bound. Paper results apply to their tested settings. [PEFT documentation][5] additionally notes overhead and supported-layer limitations.

Bind saved adapters to the base checkpoint, tokenizer, targets, scales, extra trainable parameters, and numerical types. Exact training continuation also needs optimizer, scheduler, and random state. Record active adapters and merge status at inference to prevent applying an increment twice. Retaining the original base is more reliable for rollback than repeated floating-point merges and subtraction.

Split memory accounting into base weights and quantization metadata, factors and gradients, optimizer states, activations, and temporary workspaces. Freezing base weights does not justify disabling differentiation through the entire base forward: earlier adapters still require gradients through later base computations. Activation checkpointing exchanges recomputation for memory; paged optimizers manage peaks without eliminating host-device transfer costs. Identify the actual peak contributor before choosing lower rank, narrower coverage, or different sequence and batch sizes. A tiny trainable parameter count alone cannot establish that long-sequence training fits. The persistent adapter artifact and the live learning state are different budgets, and both need explicit accounting.

Minimal engineering acceptance reloads the adapter independently, checks targets and parameter counts, then compares fixed-input logits before and after reload and merging. Declare tolerances beforehand. Matching generated text does not establish matching distributions; different text need not establish a faulty merge.

## 8. Evaluate Expressiveness Separately from Learning Failure

Freeze the base checkpoint, data splits, token templates, loss masks, sample order, and update budget before comparing a small rank set. Record scaling convention, learning rate, module coverage, and seeds for every run. Give methods equal tuning budgets and select configurations before inspecting final test results.

Include the frozen base and, when feasible, a full-fine-tuning reference without assuming it reaches an optimum. Evaluate task quality, format correctness, rare combinations, insufficient-information cases, and base behaviors that should not change. Lower training loss establishes neither retained general behavior nor improvement on unseen distributions.

Log factor gradients, actual update norms, effective-update singular values, and $\|\Delta Wx\|$ on representative inputs. Full decomposition need not happen every step; use predetermined offline checkpoints. Higher rank reducing loss and improving independent quality after fair optimization supports a capacity-bottleneck explanation. Two scores alone cannot identify the cause.

Our basis-input example makes matrix error equal sample loss. For real zero-mean inputs with covariance $\Sigma_x$, expected squared linear output error instead depends on $\operatorname{tr}(E\Sigma_xE^\top)$, where $E$ is the approximation-error matrix. Nonzero-mean inputs require the second moment instead. Small singular directions may matter for rare, important inputs. Good matrix reconstruction can still miss application requirements.

Report trainable parameters, peak memory, training throughput, actual inference latency, and switching costs. Measure unmerged and merged states, mixed-adapter batches, and requantized artifacts separately. No such experiments were executed for this article, and no rank or deployment configuration receives an empirical ranking.

## 9. Bound the Capacity Claim

LoRA assumes useful base representations and suitable locations for limited corrections. Missing input information, a new interface, or many incompatible changes may require something other than more rank. Label noise and poor coverage also do not disappear when factors grow.

Low rank is not a safety constraint. Small increments can alter important behavior, and individually useful adapters can conflict when added. Linear weight addition does not make whole-network outputs a weighted sum of component-model outputs: downstream nonlinearities and generation break that equivalence.

The derivations here establish local factor gradients, an illustrative matrix expressiveness bound, and rank upper bounds for compatible linear additions. They establish no universal language-model capacity law, training-order advantage, or guarantee that frozen base weights preserve every original capability. Deployment conclusions require a declared task, distribution, budget, and delivered model state.

## 10. Public References and Related Reading

1. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/html/2106.09685), 2021, v2, especially §4.1: factors, initialization, scaling, and merging.
2. Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/html/2305.14314), 2023, v1, §2–3: frozen quantized weights, compute precision, and training memory.
3. Kalajdzievski, [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/html/2312.03732), 2023, v1, §3: scaling assumptions and limitations.
4. Liu et al., [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/html/2402.09353), 2024, v6: separate magnitude and direction.
5. Hugging Face, [Official PEFT LoRA Guide](https://huggingface.co/docs/peft/en/developer_guides/lora), accessed 2026-12-24: initialization, targeting, rsLoRA, and DoRA. Live documentation changes; pin versions for experiments.

Related reading: [When to Expand or Compress](/en/posts/when-to-expand-or-compress/) supplies the branch-shape background; this article adds gradients, module intervention, and multi-adapter capacity boundaries. [Distillation: Supervision and Distribution](/en/posts/distillation-supervision-and-distribution/) addresses where training targets come from. Low-rank parameterization constrains how a model changes; distillation specifies what it should learn. They can be combined, but neither substitutes for the other.

[1]: https://arxiv.org/html/2106.09685
[2]: https://arxiv.org/html/2305.14314
[3]: https://arxiv.org/html/2312.03732
[4]: https://arxiv.org/html/2402.09353
[5]: https://huggingface.co/docs/peft/en/developer_guides/lora
