---
title: "Post-Training Quantization: Scales, Outlier Channels, and Output Error"
description: "Work from rounding and clipping grids through a hand-checkable numeric example to SmoothQuant, GPTQ, and AWQ, separating low-bit storage from actual inference gains."
date: 2026-12-25T02:00:00Z
lang: en
translationKey: post-training-quantization-scales-and-outliers
tags: [Quantization, Inference Optimization, SmoothQuant, GPTQ, AWQ]
---

A model file can become four times smaller without making inference faster. Small average weight error can also accompany a substantial loss of generation quality. Bitwidth determines representation budget, inputs determine how errors propagate, and kernels determine whether compression reduces memory traffic or computation time.

Post-training quantization is therefore more than labeling a model “four-bit.” We must decide which values share a grid, what happens to extremes, and which errors matter. An original linear-layer example connects these decisions to three different methods: SmoothQuant, GPTQ, and AWQ.

## 1. Define the Quantized Object and the Contract

Post-training quantization, or PTQ, starts from an existing checkpoint. It uses limited calibration data to choose quantization parameters or adjust representations without repeating full pretraining. Search and local reconstruction can belong to PTQ. “Post-training” does not mean no data or no parameter changes.

W4A16 usually denotes four-bit weights and sixteen-bit activations. W8A8 denotes eight-bit weights and activations. Neither label fully specifies accumulation, normalization, output-head precision, KV-cache precision, or compact integer packing. A deliverable needs those details separately.

This article concerns **scalar weight and activation quantization**. Each number maps to a numerical grid, usually without changing tensor shape. Vector quantization instead replaces an entire vector with a codebook representative whose index has no ordinal meaning. A weight group sharing one scale is not a VQ codebook, and channel scaling does not learn new discrete tokens.

Quantization cannot recover missing knowledge or repair incorrect supervision. Establish a satisfactory higher-precision baseline first, then test whether compression preserves its useful behavior. Otherwise, a failure already present in the baseline can be mistaken for a quantization regression.

## 2. Rounding, Zero Points, and Clipping Work Together

For integer endpoints $q_{\min},q_{\max}$, step size $\Delta>0$, and integer zero point $z$, a common affine quantizer is:

$$
q(v)=\operatorname{clip}
\left(\operatorname{round}(v/\Delta)+z,q_{\min},q_{\max}\right),
\qquad \hat v=\Delta(q(v)-z).
$$

The zero point represents real zero exactly. Asymmetric grids accommodate skewed ranges but need metadata and compatible kernels. Symmetric grids commonly use $z=0$. Our pedagogical four-bit grid uses $[-7,7]$, leaving the additional negative code unused. This is not a specification for every INT4 format.

With symmetric clipping threshold $c$, take $\Delta=c/7$. Inside the range, nearest rounding introduces at most $\Delta/2$ absolute error. Outside it, error includes the discarded tail; the same bound no longer applies. A smaller threshold improves ordinary-value resolution while sacrificing extremes. A larger threshold preserves the tail but spreads ordinary values over fewer useful levels.

Min-max calibration, percentiles, and error-based search choose different compromises. A percentile describes how often saturation occurs, not whether those observations matter. Tensor MSE also need not select the best task-level threshold. Specify half-grid tie rules and zero-tensor handling, and use identical conventions during calibration and inference.

Per-tensor scales are simple. Per-output-channel weight scales and smaller groups control more local ranges. Dynamic per-token activation scales adapt to changing input magnitudes but add statistics and conversion work. Finer granularity increases scale and zero-point storage and complicates kernels; accuracy is not free.

## 3. Why Outlier Channels Affect Ordinary Values

Use row-vector notation: $X\in\mathbb R^{T\times d}$ contains token inputs, $W\in\mathbb R^{d\times o}$ contains weights, and $Y=XW$. A channel repeatedly large across tokens differs from a token whose entire vector grows together.

SmoothQuant's public analysis identifies relatively persistent outlier channels in studied models [1]. A per-token scale handles overall magnitude variation, but the same large channel can still dominate every token's grid. Ordinary channels may retain only a few effective levels despite an eight-bit format.

Outliers are not necessarily noise. LLM.int8() treats outlier features with a separate higher-precision path while computing the remaining contribution in INT8 [4]. Whether that decomposition is worthwhile depends on kernels and branch costs. Mixed precision cannot be dismissed as inherently useless for deployment.

With dequantized errors $E_X,E_W$:

$$
\hat X\hat W-XW=E_XW+XE_W+E_XE_W.
$$

Large inputs amplify corresponding weight errors, while weight directions amplify activation errors. Average elementwise weight error ignores input magnitudes and correlations. Conversely, activation maxima alone do not establish task importance.

Record channel maxima, mean absolute values, percentiles, and saturation rates by input type and length. One pooled histogram cannot show whether extremes recur in particular channels, and numerous ordinary examples can hide a rare but important failure.

## 4. A Hand-Checkable Outlier Example

All numbers below are original teaching values, not model samples or a reproduction of any paper. Consider a bias-free three-input, one-output layer:

$$
x=(0.9,1.7,24),\qquad
w=(1,1,0.125)^\top,\qquad y=xw=5.6.
$$

Initially keep weights exact and quantize only activations. Maximum-based scaling gives $\Delta=24/7$, integer codes $(0,0,7)$, and reconstruction $(0,0,24)$. The extreme coordinate survives exactly, but the other contributions disappear. Output becomes $3$, not $5.6$.

Clipping at $c=7$ gives unit steps and reconstruction $(1,2,7)$. Output becomes $3.875$. Ordinary coordinates improve, but the third contribution falls from three to $0.875$. A narrower histogram alone cannot establish success.

Now choose $D=\operatorname{diag}(1,1,8)$, $x'=xD^{-1}$, and $w'=Dw$. Then $x'=(0.9,1.7,3)$ and $w'=(1,1,1)^\top$, preserving floating-point output $5.6$. This manually selected scale illustrates an identity; it is not an algorithm's calibration result.

Quantizing $x'$ with $\Delta'=3/7$ gives $(2,4,7)$. Quantizing $w'$ with a symmetric four-bit step of $1/7$ represents all three ones exactly. Therefore:

$$
\hat y'=(6/7+12/7+3)=39/7\approx5.571429.
$$

| Illustrative choice | Activation step | Reconstructed activation | Output | Absolute output error |
| --- | --- | --- | --- | --- |
| Original maximum scale | $24/7$ | $(0,0,24)$ | $3$ | $2.6$ |
| Original clipping at seven | $1$ | $(1,2,7)$ | $3.875$ | $1.725$ |
| Paired scaling, then quantization | $3/7$ | $(6/7,12/7,3)$ | $39/7$ | $1/35$ |

Reproduce the arithmetic in any floating-point tool: divide by the step, round to nearest, clamp to endpoints, multiply back, and take the dot product. No half-grid ties occur. The result establishes error for these particular values and grids, not language-model accuracy or speed.

## 5. SmoothQuant Redistributes Difficulty Between Operands

For a positive diagonal matrix $D$, exact arithmetic gives:

$$
XW=(XD^{-1})(DW)=X'W'.
$$

SmoothQuant uses this freedom to reduce large activation channels while increasing corresponding weight directions [1]. With activation maxima $a_j=\max_t|X_{tj}|$ and weight maxima $b_j=\max_k|W_{jk}|$, a typical migration scale is:

$$
s_j=\frac{a_j^\alpha}{b_j^{1-\alpha}},\qquad
D=\operatorname{diag}(s_j),\quad 0\le\alpha\le1.
$$

Implementations stabilize tiny magnitudes. Larger $\alpha$ pushes more activation range into weights. That is not monotonically beneficial: enlarged weights also need quantization and can coarsen the grid shared with other weights. The aim is jointly manageable operands, not merely smaller activation maxima.

The coordinate scale $s_j$ differs from the quantization step $\Delta$. Nor does the floating-point identity imply a quantized identity: generally $Q(XD^{-1})Q(DW)\ne XW$. Rounding and clipping still determine the approximation.

The original implementation folds inverse scales into preceding normalization affine parameters and adjusts all consuming linear layers [1]. This can remove explicit runtime scaling where the graph permits it. It does not allow arbitrary movement through nonlinearities or residual additions. Shared Q, K, and V inputs need consistent compensation; modifying only one consumer changes the floating-point function.

SmoothQuant primarily targets hardware-friendly W8A8, not universally lossless four-bit inference. Simple integer GEMM can apply token and output-channel scales after reduction. Input-channel scales lie inside the reduction and cannot simply move to the output. Offline paired scaling addresses that implementation constraint.

## 6. GPTQ Reconstructs Layer Outputs on Calibration Inputs

GPTQ does not merely choose the closest grid point independently for every weight. It measures what weights do to calibration inputs [2]. In our row-vector convention:

$$
\min_{\hat W\in\mathcal G}\|XW-X\hat W\|_F^2,
\qquad H=2X^\top X.
$$

$\mathcal G$ is the allowed quantization grid. This Hessian belongs to a linear-layer squared reconstruction objective, not the complete network language loss. Without centered inputs, $X^\top X$ is a second-moment matrix, not automatically covariance.

The algorithm fixes quantized weights progressively and uses second-order information to adjust unquantized weights, compensating for introduced output error. Correlated input directions can make errors cancel; independent nearest rounding cannot exploit that relationship. Remaining weights eventually need grid assignments too, so local compensation is not a global optimality guarantee.

The paper scales the process through common column ordering, lazy block updates, and a Cholesky reformulation. The original implementation adds diagonal damping and uses a Cholesky factor of the inverse for stable updates [2]. A code variable's name does not guarantee that it still denotes the same mathematical object after reassignment.

Wide layers require substantial second-order statistics, and calibration and factorization cost time. Group scales, damping, ordering, and the source of layer inputs affect results. Activation ordering added to the repository is an optional strategy, not the entire definition of GPTQ.

GPTQ commonly quantizes weights while retaining higher-precision activations. Better local reconstruction neither directly quantizes activations or KV caches nor guarantees unseen-task quality. Reconstruction error is diagnostic evidence, not full acceptance.

## 7. AWQ Uses Activations to Protect Weight Directions

AWQ also targets low-bit weights, but weight magnitude alone does not determine salience [3]. A small weight repeatedly multiplied by a large input can matter. The paper analyzes preserving a small salient fraction, then uses channel scaling to protect it without requiring final higher-precision exception weights.

In our notation, a weight-only candidate output is:

$$
\hat Y_D=(XD^{-1})Q_W(DW).
$$

Enlarging a direction before rounding, then compensating, can reduce its error in original coordinates. However, group step sizes also change with maxima. Keeping only the “divide error by the scale” argument misses possible harm to neighboring channels. Scale choice must consider the whole group.

The original search uses mean absolute activations, enumerates a finite grid of scale exponents, simulates quantization, and scores module output MSE, restoring original state after every candidate [3]. “Without reconstruction” therefore does not mean no output-error calculation. Unlike GPTQ, it does not freely adjust remaining weights to compensate for each quantized decision; it selects a constrained transformation.

Compensation must reach the input path or a preceding operator. Multiplying weights alone is not equivalent. Some graph locations permit offline folding, while others require explicit scaled-activation wrappers. The implementation distinguishes these cases; zero activation-side operations cannot be promised for every architecture.

Activation awareness is also not activation quantization. Typical AWQ W4A16 retains higher-precision activations. Reported cross-domain results apply to tested settings, not a theorem that AWQ ignores calibration distribution or that GPTQ inevitably overfits.

## 8. Compare Deployment Contracts Alongside Methods

| Route | Information used | Main action | Priority check |
| --- | --- | --- | --- |
| RTN | Ranges and scales | Independent nearest rounding, optionally clipping | Baseline error and granularity |
| SmoothQuant | Activation and weight channel magnitudes | Paired migration before quantizing both operands | W8A8 kernels and branch equivalence |
| GPTQ | Input second-order relationships | Compensate unquantized weights | Calibration cost, grouping, ordering |
| AWQ | Activation magnitudes and candidate output error | Search protective channel scales | Compensation and packed kernels |
| LLM.int8() | Outlier-feature identification | INT8 bulk plus higher-precision branch | Branch cost and tail quality |

There is no universal ranking. RTN is a necessary baseline, not inevitably catastrophic. Grouping and moderate bitwidth may already meet requirements. Additional calibration complexity needs demonstrated quality or cost benefits.

With $g$ weights per group, $b$ bits per weight, and $p_s,p_z$ bits for scale and zero point, ideal effective width is $b+(p_s+p_z)/g$. An illustrative $b=4,g=64,p_s=16,p_z=8$ gives $4.375$ bits, before alignment, padding, or unquantized layers. Storage savings are not simply sixteen divided by four.

Fake quantization often stores reconstructed grid values in floating-point tensors. It checks numerics, not memory or speed. Real deployment needs compact packing, appropriate unpacking, operand types, and accumulation types. Dequantizing the entire weight matrix into device memory before multiplication may surrender expected bandwidth benefits.

Small-batch decode often emphasizes weight traffic; larger prefill can emphasize arithmetic throughput. Workspaces, launches, and caches also change. Weight compression does not directly reduce KV elements per token. Long-context and concurrency budgets remain separate.

## 9. Build Three Levels of Evidence

First verify the numerical contract: tensor orientation, group axis, integer endpoints, zero points, and rounding. Before quantization, check that paired transforms preserve floating-point outputs. Then inspect saturation and approximation error. More calibration data cannot repair missing branch compensation.

Second verify the distribution contract. Calibration should cover intended languages, templates, lengths, and modalities while leaving an independent evaluation set. Static scales are fixed during calibration and may saturate on new extremes. Dynamic scales adapt at runtime with additional cost. State which is used.

Third verify tasks and execution. Compare layer outputs, logits, and distribution differences on fixed inputs and prefixes, then evaluate free generation, answer correctness, format, rare cases, and refusals. Teacher-forced comparisons isolate numerical drift but cannot replace testing trajectories after generations diverge.

Benchmark the actual packed artifact on consistent hardware, batches, input/output lengths, and latency constraints. Separate time to first token, time per output token, throughput, and peak memory. Larger batches or shorter outputs must not receive credit as quantization gains.

Retain the original checkpoint and record scales, zero points, groups, transforms, unquantized modules, and kernel versions. Reload and validate the delivered artifact. This article supplies arithmetic and an evaluation method; it performs no model quantization, timing benchmark, or paper reproduction. Conclusions belong to the tasks, distributions, and execution paths actually tested.

## 10. Public References and Related Reading

1. Xiao et al., [SmoothQuant](https://proceedings.mlr.press/v202/xiao23c.html), ICML 2023; [public paper](https://arxiv.org/html/2211.10438) and [original scaling implementation](https://github.com/mit-han-lab/smoothquant/blob/main/smoothquant/smooth.py): channel extremes, migration, normalization folding, and W8A8.
2. Frantar et al., [GPTQ](https://arxiv.org/html/2210.17323), ICLR 2023; [original repository](https://github.com/IST-DASLab/gptq) and [core implementation](https://github.com/IST-DASLab/gptq/blob/main/gptq.py): reconstruction, second moments, damping, and block updates.
3. Lin et al., [AWQ](https://arxiv.org/html/2306.00978), MLSys 2024; [original repository](https://github.com/mit-han-lab/llm-awq) and [scale search](https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/auto_scale.py): activation awareness, candidate MSE, and compensation.
4. Dettmers et al., [LLM.int8()](https://arxiv.org/abs/2208.07339), 2022; [original project repository](https://github.com/bitsandbytes-foundation/bitsandbytes): mixed-precision outlier decomposition.

Public sources were accessed on 2026-12-25. Main branches change; pin versions for experiments. Mechanisms were checked against papers and original implementations. Author-reported scores are not measurements made here.

[AI Foundations for Engineers](/en/posts/ai-foundations-for-engineers/) supplies training and inference context. [Attention Resource Tradeoffs](/en/posts/attention-resource-tradeoffs/) separates weights from KV storage. [DeepSeek Architecture and Training](/en/posts/deepseek-architecture-and-training/) covers mixed-precision training, a different process from this PTQ workflow.

[LoRA Optimization and Scaling](/en/posts/lora-low-rank-updates-and-capacity/) explains updates and requantization boundaries. [Vector Quantization and Rate](/en/posts/vector-quantization-codebooks-and-rate/) addresses learned dictionaries and index budgets rather than scalar numerical grids.
