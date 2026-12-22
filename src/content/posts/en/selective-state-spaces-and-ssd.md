---
title: "Selective State Spaces and SSD: From Retaining State to Chunked Matrix Computation"
description: "Derive exact discretization, associative scans, and semiseparable matrices through an original stream toy, then examine SSD's scalar transition, chunkwise execution, and memory limits."
date: 2026-12-22T00:53:00Z
lang: en
translationKey: selective-state-spaces-and-ssd
tags: [State Space Models, Mamba, SSD, Sequence Modeling]
---

When a record enters a model, how long should it survive? Should the next input leave it alone or replace it? State space models express these decisions through state updates. Selective state space models make parts of the update depend on the input. Structured State Space Duality, or SSD, studies how a restricted family of updates can also be computed through structured matrices.

This article concerns original Mamba and the SSD formulation underlying Mamba-2, not a survey of newer versions. The focus is algebra, implementation, and verification. [Attention resource tradeoffs](/en/posts/attention-resource-tradeoffs/) covers caches and resource budgets; those comparisons are not repeated here.

## 1. A Stream That Needs Retention and Overwrite

**The following is an original illustrative toy, not a paper experiment or a trained model.** A stream contains three operations: `write(v)`, `skip`, and `read`. A read should return the latest written value. A skip must preserve memory. Use one scalar state:

$$
h_t=a_t h_{t-1}+b_t,\qquad y_t=c_t h_t,\qquad h_0=0.
$$

| Operation | Retention $a_t$ | Write amount $b_t$ | Read coefficient $c_t$ |
| --- | --- | --- | --- |
| Write $v$ | 0 | $v$ | 0 |
| Skip | 1 | 0 | 0 |
| Read | 1 | 0 | 1 |

For `write(4), skip, read, write(9), read`, states are $4,4,4,9,9$. The reads return $4$ and $9$. Retention and overwrite can occur at the same elapsed distance; their difference comes from the operation.

A fixed retention below one gradually erases values during skips. Retention fixed at one makes repeated writes accumulate unless another mechanism cancels old information. This task needs coordinated forgetting and writing. The read coefficient has a separate role: stored information need not be exposed at every position.

These exact zeros and ones are manually specified ideal gates. Exponential discretization usually produces strictly positive retention for finite parameters, so this table is not an exact Mamba execution trace. Its purpose is to separate the roles that later equations must implement.

## 2. What Exact Discretization Actually Means

Start with a continuous system, using a vector state and scalar input:

$$
\frac{dh}{d\tau}=Ah+Bx,\qquad y=Ch+Dx.
$$

Assume $A$, $B_t$, and $x_t$ remain constant over an interval of length $\Delta_t$. The exact zero-order-hold solution is:

$$
\bar A_t=e^{\Delta_t A},\qquad
\bar B_t=\left(\int_0^{\Delta_t}e^{sA}\,ds\right)B_t,
\qquad h_t=\bar A_t h_{t-1}+\bar B_t x_t.
$$

For invertible $A$, the integral becomes $A^{-1}(e^{\Delta_t A}-I)B_t$. For singular $A$, keep the integral rather than invoking a nonexistent inverse. At scalar $\lambda=0$, the corresponding coefficient has limit $\Delta_t B_t$. Near zero, subtracting nearly equal floating-point values can also lose accuracy.

“Exact” refers to this linear differential equation under the interval-constant assumptions. It says nothing about whether the model exactly describes a physical process or whether floating-point arithmetic is error-free. $C_t$ reads the updated state at the discrete observation time. The direct term $Dx_t$ does not propagate historical state.

The step size need not measure elapsed physical time. In a sequence model it can be a learned, input-dependent control. For a negative scalar continuous parameter, increasing a positive step reduces retention; a small step leaves old state relatively unchanged. Discretization also changes injection. Changing decay alone while ignoring that change does not preserve the exact solution of the same continuous system.

[S4](https://arxiv.org/abs/2111.00396v3) develops structured state spaces for long sequences. [Mamba](https://arxiv.org/abs/2312.00752v2) introduces input-dependent parameters. Mathematical definitions and implementation choices still need separation: some implementations use $\Delta_t B_t x_t$ for injection rather than the full zero-order-hold integral. A correctness comparison must first specify which discrete update is intended.

## 3. From Fixed Convolution to Input Selection

If $\bar A,\bar B,C$ are constant across positions and $h_0=0$, unrolling gives:

$$
y_t=\sum_{s=1}^{t}C\bar A^{\,t-s}\bar Bx_s+Dx_t.
$$

The kernel $K_k=C\bar A^k\bar B$ depends only on lag $k$. This is causal convolution for a linear time-invariant system. A record receives the same delay-dependent treatment wherever it occurs, and the fixed kernel can be organized for convolution algorithms.

Original Mamba generates $\Delta_t,B_t,C_t$ from the input. The continuous parameter $A$ remains learned and shared across positions. Describing the mechanism as generating a complete new $A$ for every token is incorrect. The step size changes effective decay, the write vector controls what enters the state, and the read vector controls what is extracted.

Equal temporal distances can now have different propagation coefficients, so one fixed convolution kernel no longer applies. In the toy, skips should barely alter memory while writes suppress the old value and inject a new one. A trained model learns continuous gates and vectors, not necessarily these clean operations.

Conditional on all coefficients, the state updates are affine. When nonlinear networks generate those coefficients from the input, the complete input-output map is generally nonlinear. A matrix representation later in the derivation does not remove that dependence.

Selection provides capacity to learn a retention policy, not assurance that the policy is correct. Training streams with writes at predictable positions may encourage positional shortcuts. Varying operation locations and intervening distances tests whether the model responds to content.

## 4. Why Affine Updates Admit an Associative Scan

Represent one step as $F_t(h)=P_t h+q_t$, where $P_t=\bar A_t$ and $q_t=\bar B_t x_t$. Applying step one and then step two gives:

$$
(P_2,q_2)\circ(P_1,q_1)
=(P_2P_1,\;P_2q_1+q_2).
$$

Function composition is associative. A tree can therefore combine updates and compute all prefixes without evaluating one strictly serial chain. The identity is $(I,0)$. Applying each prefix map to $h_0$ recovers every state.

Associativity is not commutativity. Swapping a write and a read changes the answer. A scan can change parenthesization, never temporal order. Original Mamba uses structured, typically diagonal state transitions, making composition cheaper than arbitrary dense matrix multiplication. Its [official implementation](https://github.com/state-spaces/mamba) also uses fusion and memory scheduling; the algebra alone does not guarantee an efficient kernel.

The toy writes $(0,4)$ and $(0,9)$ compose to $(0,9)$ when the second follows the first. Two skips compose to $(1,0)$. These examples catch reversed scan direction or an injection term mistakenly written as $P_1q_2$.

A scan changes execution, not memory capacity. Generic tree scans create intermediates, while forward and backward passes require storage or recomputation decisions. Different parenthesizations agree over real arithmetic but can differ in floating point. Keep a sequential reference for small inputs. It provides a readable oracle for both values and gradients before optimizing the execution path.

## 5. Unrolling Reveals a Semiseparable Matrix

For general time-varying transitions and zero initial state:

$$
h_t=\sum_{s=1}^{t}
\left(\bar A_t\bar A_{t-1}\cdots\bar A_{s+1}\right)
\bar B_sx_s.
$$

The empty product at $s=t$ is the identity. The [SSD paper](https://arxiv.org/html/2405.21060v1) focuses on the stricter discrete transition $\bar A_t=a_t I$. A head can have many state coordinates, but they share one scalar decay. This is more restrictive than an arbitrary diagonal transition.

Absorb discretization into the write vector and let $B_s,C_t$ have dimension $N$. For one scalar value channel:

$$
y_t=\sum_{s\le t}M_{ts}x_s,\qquad
M_{ts}=C_t^\top B_s\prod_{j=s+1}^{t}a_j.
$$

The matrix is lower triangular because the operation is causal. Constant coefficients can recover convolution structure. Selective coefficients generally prevent entries from depending only on lag.

Choose a boundary $k$ and indices $s\le k<t$. Propagation factors into arrival at that boundary and departure from it. The entire block crossing the boundary factors through an $N$-dimensional state, so its rank is at most $N$. These ordered off-diagonal rank bounds are the relevant semiseparable structure. The full triangular matrix can still have high rank.

Explicitly, multiply the left factor $(\prod_{j=k+1}^{t}a_j)C_t^\top$ by the right factor $(\prod_{j=s+1}^{k}a_j)B_s$. Their product is $M_{ts}$. No division is needed, so zero retention does not invalidate this factorization. A nonzero initial state adds $C_t^\top(\prod_{j=1}^{t}a_j)h_0$ to the output. This boundary contribution must not be omitted.

For fixed coefficients, SSD connects the operation to attention-like matrix products with a structured causal mask. There is no generic softmax normalization here and no lossless conversion of arbitrary softmax attention. When coefficients depend on inputs, $M$ does too. This expansion identifies a computational structure, not a fixed linear operator for the complete model.

## 6. How Chunkwise SSD Passes State

Partition the sequence into consecutive chunks of length $Q$. A local triangular matrix computes interactions inside each chunk. Earlier history enters through the incoming state. With a $P$-dimensional row input and an $N\times P$ state:

$$
H_t=a_tH_{t-1}+B_t x_t,\qquad y_t=C_t^\top H_t.
$$

$B_t x_t$ is an outer product. Value channels share the propagation structure. For a chunk with incoming state $H_{\rm in}$:

$$
H_{\rm out}=pH_{\rm in}+U,\qquad
p=\prod_{j\in\mathrm{chunk}}a_j,\qquad
U=\sum_{s\in\mathrm{chunk}}
\left(\prod_{\substack{j>s\\j\in\mathrm{chunk}}}a_j\right)B_sx_s.
$$

Each chunk computes its own injection summary $U$ and decay $p$. An affine scan over these summaries supplies the true incoming state for every chunk. Propagating that state to each local position and reading it adds the contribution missing from the local output.

This corresponds to within-chunk computation, state generation, inter-chunk propagation, and state readout. Independent windows would omit the cross-chunk contribution and implement a different function.

Local matrix products can use dense device operations, while boundary states summarize cross-chunk dependencies. At fixed chunk length, total work scales linearly with sequence length, but local work still contains a $Q^2$ factor. If chunk length grows with sequence length, the fixed-chunk cost conclusion no longer follows.

Larger chunks change arithmetic, temporary storage, and launch overhead. The best size depends on shapes, precision, and kernels. The [minimal official SSD example](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/ssd_minimal.py) explains the decomposition; production training additionally needs backward computation and appropriate device layouts.

## 7. Align Semantics Before Optimizing

Start with a readable recurrence, then implement scan and chunkwise paths. They must share discrete coefficients, readout timing, and initial state. Otherwise, the comparison concerns different models. A minimal SSD reference is:

```text
state = initial_state
for t in sequence_order:
    state = a[t] * state + outer(B[t], x[t])
    output[t] = transpose(C[t]) @ state
```

This is the SSD core, not a full Mamba module. It omits local convolution, gates, projections, and residual connections. If the intended module includes a direct term, include the same term in every path.

Sequence boundaries need explicit handling. Two packed independent samples must not share state; consecutive chunks of one sample must. Padding also needs defined behavior. Masking padding only in the loss does not necessarily prevent padded inputs from modifying state.

Long products can underflow. Positive decays allow some computations in log space, but dividing extreme prefix quantities can turn a stable local product into an unstable calculation. Exact zeros in the toy also invalidate division-based factorizations. Use direct products in the reference.

Parameter, retention, accumulation, and output precision need not be identical. The [official repository](https://github.com/state-spaces/mamba) discusses state space parameter precision and initialization. Check error growth with length and inspect gradients. Agreement on one short sequence is insufficient evidence for a long-stream implementation.

## 8. Evaluate the Mechanism and Execution Separately

First compare recurrence, explicit matrices, affine scans, and chunkwise outputs with small random coefficients. Include nonzero initial states, incomplete final chunks, retention near one, and strong decay. Compare input and parameter gradients too. Document tolerances relative to precision and length; floating-point paths need not agree bit for bit.

Extend the original stream toy by varying skip lengths, adding distractor numbers that are not writes, and moving reads. Measure whether reads recover the latest write, while separating accidental retention from accidental overwrite. Checking only the last answer can hide earlier failures subsequently erased by a correct write.

| Question | Controlled comparison | Unsupported inference |
| --- | --- | --- |
| Does content selection help? | Fixed versus input-dependent decay | Every long-range task improves |
| Do memories interfere? | More independent items at fixed spacing | Every failure is a kernel bug |
| Is chunking correct? | Same parameters, different chunk sizes | Larger chunks are always faster |
| Does error accumulate? | Same stream, different accumulation precision | Short-sequence agreement is enough |

A task with named values needs more capacity than the single-scalar toy. Separate remembering the latest value from retrieving several old values by name. Increasing independent items exposes representation limits rather than merely extending time.

Test resets between independent streams too. Let the second stream read before its first write, with an empty state defined to return zero. This exposes sample leakage. Continuous chunk boundaries require the opposite behavior: preserve state. Boundary semantics, rather than computational partitioning alone, determine whether memory should pass through.

For execution, separate forward training, backward training, and incremental inference. State batch size, shapes, precision, and device. No benchmark numbers are offered here. Algebraic equivalence permits different computational organizations; actual performance depends on matrix utilization, memory traffic, and the rest of the module.

## 9. The Limits of Selective Memory

A fixed-size state folds history into finite coordinates. New writes can suppress old information or superpose it with newer content that becomes difficult to separate. Selection can exclude irrelevant inputs, but it cannot guarantee exact recovery of arbitrarily many independent facts, especially at finite precision.

The scalar-identity transition reduces freedom in how coordinates decay within a head. Multiple heads and input-dependent write and read vectors still provide expressive capacity. They do not make SSD cover every selective SSM. More general diagonal transitions have structure too, but cannot simply reuse the shared-scalar formulas above.

Retention near one can prolong both useful memory and interference. Retention near zero supports replacement but makes a mistaken overwrite costly. The training objective must establish what deserves retention, and long-range gradients and numerical conditioning still affect learning. A read gate may hide an error temporarily; it cannot reconstruct discarded history.

Recurrence, scan, and matrix chunking organize the same core computation. They supply no separate memory guarantees. Tasks requiring exact access to arbitrary historical positions may warrant explicit external memory or hybrid architectures. Decide which compression and forgetting the task permits before choosing the model.

For a related distinction between mathematical objects and execution paths, see [Flow Matching from paths to sampling](/en/posts/flow-matching-from-paths-to-sampling/). [Sparse autoencoders and causal features](/en/posts/sparse-autoencoders-and-causal-features/) distinguishes readable coordinate interpretations from causal effects established by intervention. Neither replaces recurrence consistency checks or memory-capacity tests.

## 10. References

- Gu, Goel, Ré. *Efficiently Modeling Long Sequences with Structured State Spaces*. [S4, arXiv:2111.00396v3](https://arxiv.org/abs/2111.00396v3). Structured state spaces and convolution.
- Gu, Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. [arXiv:2312.00752v2](https://arxiv.org/abs/2312.00752v2). Input selection and hardware-aware scans.
- Dao, Gu. *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*. [arXiv:2405.21060v1](https://arxiv.org/html/2405.21060v1). Scalar-identity transitions, semiseparable matrices, and chunkwise SSD.
- State Spaces. [Official Mamba code](https://github.com/state-spaces/mamba) and [minimal SSD implementation](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/ssd_minimal.py). The repository evolves; this article's mathematical scope remains original Mamba and SSD.
