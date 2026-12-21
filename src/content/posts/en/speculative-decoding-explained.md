---
title: "Speculative Decoding: Cheap Drafts, Fewer Serial Calls, Exact Probability Correction"
description: "Derive the rejection-sampling residual, then connect multi-token verification to cache rollback, draft architectures, and end-to-end performance."
date: 2026-12-21T07:11:00Z
lang: en
translationKey: speculative-decoding-explained
tags: [LLM Inference, Speculative Decoding, Rejection Sampling, Performance]
---

While generating code, a model may assign most of its probability to a bracket, an indentation token, or a familiar variable name. It still runs the full large model to emit that next token. Difficult decisions and predictable continuations pass through the same serial channel. Speculative decoding changes how that channel is scheduled: inexpensive computation proposes a future, and the target model checks several steps together.

Its most important promise is not that the draft is usually right. It is that **even when the draft is wrong, the final output follows the target model's distribution**. That requires a complete sampling algorithm. Similarity, confidence, and plausible-looking text cannot substitute for it. We will first examine exact single-chain speculative sampling, then connect the proof to draft architectures and system costs.

## 1. The Target Is Serial Waiting, Not Every Operation

Ordinary autoregressive generation needs the token just emitted as an input to the next step. Later inputs are therefore unknown. If a draft model supplies those inputs in advance, the target Transformer can score multiple conditional distributions in one forward pass, much as it processes a known text sequence. Causal attention still applies: a position cannot inspect future answers. What runs in parallel is scoring along a known candidate path.

Single-token decoding can be limited by weight reads, KV-cache access, or communication between devices. Processing a short sequence together amortizes some fixed costs, so scoring additional positions need not cost as much as separate decoding calls. Speculation can increase arithmetic while reducing serial target-model invocations. Leviathan and colleagues established this framework; Chen and colleagues independently developed speculative sampling and emphasized the low marginal cost of scoring short continuations.[1][2]

This is not a universal hardware law. Large serving batches may already occupy the compute units, leaving additional candidates to compete for capacity. Very long contexts can make KV access expensive. Applicability should follow from the measured bottleneck of ordinary decoding, not simply the target model's parameter count.

## 2. Specify the Distribution You Actually Want to Reproduce

For a fixed prefix $h$, let $p(v\mid h)$ be the target sampling distribution and $q(v\mid h)$ the distribution actually used to sample drafts. We omit $h$ below. Both distributions must be normalized and defined over the same tokens.

The actual sampling distribution includes temperature, top-k, top-p, repetition penalties, and constraints on valid outputs. If the target uses a truncated distribution but verification uses the original softmax, the algorithm is not reproducing the requested generation process. If a draft always selects one token greedily, its actual $q$ is a point mass on that token, not the unused soft probability vector.[1, Section 2.2]

The classical algorithm samples $d\sim q$ and accepts it using an independent uniform random draw with probability

$$
a(d)=\min\left(1,\frac{p(d)}{q(d)}\right).
$$

Only a proposed token needs this ratio, so mathematically its $q(d)$ is positive. Tokens with $q(v)=0$ and $p(v)>0$ can still receive probability through the replacement step. Different supports do not automatically invalidate the method, although they can reduce efficiency. Numerical underflow or accidentally removing valid residual support is a separate implementation problem.

## 3. Why Rejection Must Not Be Followed by an Ordinary Target Draw

The unconditional probability mass contributed by directly accepting token $v$ is

$$
q(v)a(v)=\min(p(v),q(v)).
$$

This accounts only for the overlap. The target still needs $(p(v)-q(v))_+$, where $(x)_+=\max(x,0)$. Define

$$
Z=\sum_u(p(u)-q(u))_+
  =\sum_u(q(u)-p(u))_+.
$$

The sums are equal because both distributions sum to one. The second sum is the total rejection probability: the acceptance rule removes probability that the proposal assigned in excess. Thus **rejected proposal mass comes from $(q-p)_+$; replacement mass goes to $(p-q)_+$**. Reversing either direction breaks the argument.

When rejection occurs, draw the replacement token from

$$
r(v)=\frac{(p(v)-q(v))_+}{Z}.
$$

The denominator covers the entire vocabulary. No additional exclusion of the original candidate is necessary. A rejected candidate lies in the region where $q>p$, so its residual is already zero. The replacement distribution does not depend on which overrepresented candidate was rejected.[1, Appendix A.1]

The law of total probability gives

$$
\Pr(X=v)=\min(p(v),q(v))+Zr(v)=p(v).
$$

If $Z=0$, the distributions are identical and rejection has zero probability. The algorithm should never enter residual normalization in that case. Resampling from $p$ after rejection would instead contribute $Zp(v)$, which generally does not fill the actual token-specific deficit. The acceptance test is only half the algorithm; the replacement distribution completes probability conservation.

## 4. A Three-Token Example with Every Contribution Accounted For

The following numbers are invented for illustration, not measured model outputs. Represent three tokens by A, B, and C:

| Token | Target $p$ | Draft $q$ | Acceptance $a$ | Directly accepted mass |
| --- | ---: | ---: | ---: | ---: |
| A | 0.40 | 0.65 | $8/13$ | 0.40 |
| B | 0.35 | 0.25 | 1 | 0.25 |
| C | 0.25 | 0.10 | 1 | 0.10 |

The total rejection probability is $0.25$, entirely from proposing A and then rejecting it. B lacks $0.10$ and C lacks $0.15$, so the residual distribution is $r=(0,0.4,0.6)$.

The final probability of A is $0.40$. B receives $0.25+0.25\times0.4=0.35$, while C receives $0.10+0.25\times0.6=0.25$. The draft's strong preference for A changes the frequency of rejection, not the final distribution. Resampling directly from $p$ after rejection would give A a probability of $0.40+0.25\times0.40=0.50$, exposing the error immediately.

The overall acceptance probability is

$$
\alpha=\sum_v\min(p(v),q(v))
=1-\frac12\sum_v|p(v)-q(v)|.
$$

Here it is $0.75$: one minus the total variation distance. This is not top-1 agreement. Two models can always rank the same token first while assigning very different probabilities elsewhere. Conversely, at a high-entropy position, different top-ranked tokens can coexist with substantial distributional overlap.

## 5. Multi-Token Verification Requires a Valid Prefix, Not Independence

The draft model autoregressively proposes $d_1,\ldots,d_K$ and retains the distributions $q_i$ used at each step. The target scores the same path:

$$
p_i(v)=p(v\mid h,d_1,\ldots,d_{i-1}),
$$

and also computes $p_{K+1}$ after the full candidate prefix. Target probability tables can be calculated together, but acceptance has a left-to-right interpretation. The conditioning prefix at position $i$ agrees with the real output only if every preceding candidate has been accepted.[1, Algorithm 1]

Suppose four candidates are proposed, the first two pass, and the third fails. Keep $d_1,d_2$, sample a replacement from the normalized $(p_3-q_3)_+$ residual, and discard the fourth candidate. Its high score on the original draft path does not rescue it: replacing the third token invalidated the prefix on which its probability depended.

If all candidates pass, sample an extra token from $p_{K+1}$. Without an end token or output-length boundary, a round emits between one and $K+1$ tokens. Correct single-step distributions combine through the chain rule:

$$
\Pr(x_1,\ldots,x_n\mid h)
=\prod_{i=1}^n p(x_i\mid h,x_{<i}).
$$

Adjacent tokens need not be independent. What matters is that every continuation uses the actual retained prefix, never an invalidated draft suffix.

## 6. Cache Rollback and Probability Alignment Make or Break the Implementation

A verification pass creates KV entries for tokens not yet accepted. After rejection, both target and draft caches must return to their corresponding valid prefixes. How the replacement token enters the next cache depends on the engine's input convention. Some implementations process the last emitted token in the following round; others insert it immediately. Either can work, but duplicating or skipping it cannot.

Logit alignment is another common source of mistakes. Logits at an input position usually predict the following token, not the input token itself. Check how much prefix is already cached, which tokens are sent again, and which position supplies the extra distribution using a short deterministic sequence. Different tokenizers require a dedicated alignment method; subtracting probabilities by vocabulary index is not sufficient.

In stochastic mode, equal distributions do not imply identical text under the same random seed. The two algorithms consume random numbers in different quantities and orders. Greedy verification can instead compare target argmax tokens position by position, replacing the first mismatch with the target choice. Exact text agreement additionally requires consistent tie-breaking, constraint processing, and numerical behavior.

A useful correctness workflow starts with analytically checkable tiny vocabularies, proceeds to empirical frequencies with prespecified statistical tolerances, and then checks real-model constraints and cache behavior. This is a proposed verification procedure; no experiments were run for this article. Numerical discrepancies deserve their own report. A mathematical proof is not a guarantee of bitwise agreement across arbitrary kernel combinations.[2]

Boundary cases should include rejection of the first candidate, rejection only at the last candidate, complete acceptance, and an end token inside the candidate sequence. Once an end token becomes real output, no extra token should follow. The requested output-length limit requires the same care. Inspect cache contents after rollback, not only final text: a corrupted cache can remain invisible for several rounds.

Log-probabilities can help calculate acceptance ratios stably, but the residual still needs probabilities in the same space. Keeping only the proposed token's probability is sufficient for acceptance, not for sampling the full residual. Discarding the rest of the logits to save memory requires a compatible way to recover the replacement distribution. Missing vocabulary mass cannot simply be treated as zero.

## 7. Draft Architectures Can Change Without Sharing the Same Acceptance Promise

An independent small model is only one source of candidates. Medusa adds heads for future positions to the target's representation. EAGLE builds a lightweight draft from target features and a shifted token sequence. Multi-token prediction can also supply trained modules for candidate generation.[3][4][5]

| Approach | How candidates are produced | Main saving | Boundary to inspect |
| --- | --- | --- | --- |
| Independent small model | Autoregressive draft generation | Serial large-model calls | Draft latency and distribution match |
| Medusa heads | Shared representation predicts future positions | Independent draft backbone | Future dependencies and acceptance setting |
| EAGLE feature draft | Target features plus sampled token information | Recomputing information already supplied by the target | Feature feedback, training, and verification |
| MTP modules | Additional multi-step prediction modules learned in training | Reuse of native prediction modules | Model-specific depth and causal inputs |
| Candidate tree | Multiple continuations share prefixes | Repeated prefix scoring | Ancestor attention and tree-sampling proof |

A candidate tree is not several sentences concatenated under ordinary causal attention. Each node must read only the shared real prefix and its own ancestors; sibling branches must not leak information to one another. Tree verification also needs a probability algorithm matched to its candidate selection. It does not automatically inherit the single-chain proof.

Medusa's discussion of typical acceptance makes the distinction concrete. Relaxing acceptance can improve efficiency, but similar task quality is not strict preservation of the target distribution. Jointly training the main model and additional heads also changes target weights. MTP describes a training or prediction design; speculative decoding describes a generation-and-verification procedure. They are related, not synonymous.

## 8. Put Acceptance Length into a Time Budget

Let $N$ be the number of consecutively accepted candidates, ignoring early termination. A round emits $N+1$ tokens, with mean progress

$$
\tau=1+\sum_{i=1}^{K}\Pr(N\ge i).
$$

Only under the simplifying assumption that every conditional acceptance probability equals $\alpha$ can we write $\tau=1+\alpha+\cdots+\alpha^K$. Real acceptance depends on prefix and depth. A global mean acceptance rate alone does not establish a survival probability of $\alpha^i$.

For another purely illustrative calculation, take $K=3$ and a conditional acceptance probability of $0.75$ at every surviving position. Then $\tau=2.734375$. Suppose ordinary decoding costs $8$ milliseconds per token, drafting costs $2.5$ milliseconds per round, and verification plus cache handling costs $10$ milliseconds. Mean cost is approximately

$$
L=\frac{2.5+10}{2.734375}\approx4.57\text{ milliseconds/token}.
$$

That implies about a $1.75$-fold speedup under these assumptions. It is neither a paper result nor a hardware promise. Increasing draft length with low-quality suffixes can enlarge the numerator while barely improving the denominator. A stronger but slower draft can also lose overall.

If ordinary decoding costs $T_0$ per token, and serial drafting and verification take mean times $T_d,T_v$, a direct break-even condition is $T_d+T_v<\tau T_0$. If a round advances only two tokens and verification already costs nearly two ordinary decoding steps, even a cheap draft leaves little room for improvement. This puts acceptance quality and execution cost on the same scale, making it more interpretable than enabling speculation at an arbitrary acceptance threshold.

A real comparison needs target weights, draft version, sampling configuration, context and output lengths, concurrency, and hardware. Report per-user token rate, total throughput, time to first token, and tail latency separately. Acceptance length alone hides drafting, verification, synchronization, and cache-transfer costs.[1, Section 3][2]

Throughput measurement should also control arrival load, not merely simultaneous request count. At low load, capacity may be available for longer drafts. Near saturation, verification can increase queuing. If one configuration is already queuing while the other is below capacity, mean latency alone cannot explain the algorithmic benefit. Report completed work and the distribution of waiting times together.

Separate loading, compilation, and warm-up from steady-state generation, using the same requests and output-length convention. Short answers that terminate early should not be mistaken for a faster decoder merely because they produce fewer tokens. Count proposed, accepted, replacement, and discarded tokens per round to verify that reported progress matches delivered output rather than candidates later rolled back.

## 9. Begin with an Explainable Baseline

Start deployment decisions by fixing an ordinary-decoding baseline and the target distribution. Use short drafts to establish correctness and cost. Break results down by task, context length, and concurrency, then inspect where rejection occurs by depth. That distinguishes a weak draft from a needlessly long suffix. High acceptance without faster generation should first trigger inspection of draft latency and verification resource usage.

Dynamic length can reduce waste, but stochastic scheduling is also part of correctness. Observing sampled candidate content and then choosing which candidates to verify can alter the proposal distribution. Arbitrary scheduling heuristics should not be assumed lossless. Fixed length is a useful starting point; more elaborate selection rules deserve their own analysis.

Draft training should reflect the target workload. A model with low loss on general text may not supply useful prefixes for code or structured outputs. Evaluate distributional overlap, prefix survival by depth, and drafting latency together. Next-token accuracy alone misses the influence of sampling settings and the target's probability shape. Upgrading the target also requires checking whether the existing draft still matches it.

Separate failures into probability errors, state errors, and cost errors. Distributional discrepancies call for inspection of sampling and residual correction. Problems emerging after several rounds suggest cache or position errors. Correct but slower output calls for resource accounting. These need different evidence. Relaxing acceptance to obtain speed creates an approximate method that requires its own quality evaluation; it cannot retain the exact sampler's guarantee.

The final criterion is whether the same target generation process delivers less real user waiting at an acceptable memory and compute cost. Exact sampling establishes the quality boundary, cache management and scheduling establish the execution boundary, and end-to-end measurement establishes whether enabling the method is worthwhile.

Reading path: [DeepSeek Architecture and Training](/en/posts/deepseek-architecture-and-training/) explains representations and prediction modules that a draft may reuse. [From Supervised Learning to GRPO](/en/posts/reinforcement-learning-to-grpo/) turns to updating the target policy itself. Speculative decoding usually preserves the distribution of a trained target; reinforcement learning deliberately changes it.

## References

1. Leviathan, Kalman, Matias. [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/html/2211.17192v2). ICML 2023. Sampling algorithm, correctness proof, and timing analysis.
2. Chen et al. [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318). 2023. Modified rejection sampling and distributed inference.
3. Cai et al. [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774). 2024. Multi-head candidates and alternative acceptance settings.
4. Li et al. [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077). 2024. Target features and token feedback.
5. Gloeckle et al. [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737). 2024. Multi-token training and self-speculative decoding.
