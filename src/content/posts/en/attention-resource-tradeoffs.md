---
title: "Attention Resource Tradeoffs: Compute, Caches, and Retrieval"
description: "Compare MHA, GQA, MLA, sparse attention, and recurrent state using one cost model, separating implementation changes from changes to accessible information."
date: 2026-12-21T07:13:00Z
lang: en
translationKey: attention-resource-tradeoffs
tags: [Attention, Inference Optimization, KV Cache, Transformer]
---

Two models advertised as supporting long context may retain history very differently. One stores a cache entry for every position; another compresses the past into a fixed-size state. Two methods advertised as reducing attention memory may also do different things: one avoids materializing an intermediate matrix, while another removes history the model could otherwise read.

Three questions organize the comparison: what is stored, what is read, and how is the computation performed? Separating them reveals whether an optimization improves an implementation, restricts access to history, or changes the representation itself. Rather than follow a list of recent model releases, this article uses public papers to build a reusable selection method.

## 1. Two Execution Phases and Four Separate Budgets

For a sequence of length $N$ and hidden width $d$, standard full attention requires approximately $O(N^2d)$ work for query–key interactions and weighted aggregation. Projections and feed-forward networks have their own $O(Nd^2)$ terms. The original Transformer replaced sequence recurrence with parallel attention, improving training parallelism without removing all pairwise interactions [1].

Prefill processes many input positions together and can form large matrix multiplications. Decode adds a small number of positions at a time, with the current query reading historical keys and values. Attention work for one step grows approximately linearly with the history length. Generating a sequence from the beginning adds together those growing histories and can still produce quadratic total work. “Linear per step” does not mean “linear for the entire generation.”

The first budget is arithmetic. The second is storage for weights and historical state. The third is traffic between memory levels. The fourth is task quality. Less arithmetic does not necessarily mean lower latency: irregular reads, kernel launches, and communication can offset the savings. Less state does not necessarily preserve quality: an exact reference to an old position may require details that have not been discarded.

Service measurements should also separate time to first token, time per output token, and concurrent throughput. Long-input, short-answer workloads differ from short-input, long-answer workloads. One average can hide the architecture's useful range.

## 2. A Reproducible KV-Cache Calculation

Assume identical KV-head counts and head dimensions across layers, the same precision for keys and values, and no padding, replication, or metadata. Logical cache size is:

$$
M_{\rm KV}=2BLNh_{\rm KV}d_hs.
$$

$B$ is the number of retained sequences, $L$ the layer count, $N$ the cached token count per sequence, $h_{\rm KV}$ the number of KV heads, $d_h$ the head dimension, and $s$ bytes per element. The factor of two represents keys and values, not the backward pass.

Take an illustrative configuration: $B=1,L=32,N=32768,d_h=128,s=2$, with 32 query heads. MHA also has 32 KV heads. Its cache contains 17,179,869,184 bytes, or 16 GiB. Keeping the other terms unchanged, GQA with eight KV heads requires 4 GiB, and MQA with one KV head requires 0.5 GiB. These are calculations for a teaching configuration, not measurements of a particular model.

Eight concurrent sequences raise the MHA logical cache to 128 GiB before weights are included. Real requests have different lengths, so their lengths should be summed rather than all assigned the same $N$. Cache sharing, quantization, tensor-parallel replication, and allocation granularity also change physical occupancy. Specify whether an estimate concerns logical elements, physical memory, or a per-device shard.

The attention-score matrix is a different object. At this $N$, storing one complete $N\times N$ matrix for one head at two bytes per element requires 2 GiB. That is not the KV cache, nor is it something a modern efficient kernel must allocate. Confusing the two makes avoiding a quadratic intermediate and compressing linear historical state sound like the same optimization.

The cache budget must include future output too. A request whose input nearly fills the budget may run out of memory midway through several thousand permitted output tokens. Plan input length, maximum output, and concurrency together, or make the scheduler explicitly control available cache blocks. Successfully admitting a prompt is not sufficient validation of a long-context deployment. The request must finish the agreed output length.

## 3. MHA, MQA, and GQA Reduce Representation per Position

MHA gives each query head independent key and value projections. MQA retains multiple query heads but makes them share one KV head. GQA groups query heads, with each group sharing its KV representation. For a fixed query-head count $h$, the number of KV heads can range from one to $h$, with MQA and MHA as the endpoints.

These designs do not directly shorten the sequence or prohibit access to early positions. They reduce how many KV representations each position retains, making them particularly relevant to decode capacity and bandwidth. Multiple query heads, output projections, and feed-forward computation remain. Whole-model speed therefore does not increase in exact proportion to cache compression.

The GQA paper also describes converting an existing MHA checkpoint by merging KV projections within groups and continuing training [2]. It reports uptraining with 5% of the original pretraining compute and, in its setting, quality close to MHA with speed comparable to MQA. This is a research result, not a promise that any model conversion needs only 5% of its original budget.

Averaging weights and deploying without training changes the function. It is not a lossless implementation substitution. Tasks can also differ in sensitivity to shared representations. Instead of assuming MHA must always be most accurate, compare whether sharing harms the relationships that matter under a consistent training and evaluation setup.

## 4. MLA Stores a Latent Representation Rather Than Full Multi-Head KV

DeepSeek-V2's MLA takes a different route. It projects a position's hidden state into a joint KV latent and uses head-specific up-projections to produce content keys and values [3]. In column-vector notation, a simplified content path is:

$$
c_t=W^{DKV}h_t,\qquad
k^C_{t,i}=W^{UK}_ic_t,\qquad
v_{t,i}=W^{UV}_ic_t.
$$

Inference can cache $c_t$. With a suitable computation, up-projections can be absorbed into query or output projections, avoiding persistent expanded multi-head vectors for every historical position. The latent is still stored per position, so cache size grows linearly with $N$. It is not a fixed-size memory.

Position encoding complicates this rearrangement. If a complete key undergoes a position-dependent rotation after up-projection, the rotation obstructs simple matrix absorption. MLA uses a decoupled RoPE component and additionally caches a positional key. “Only a latent vector, with nothing else” is therefore an incomplete description.

MLA combines representation compression with computation rearrangement. It is not equivalent to training an arbitrary MHA model and then truncating its cache using a low-rank approximation. Cache-element savings have a clear mathematical basis; latency savings still depend on implementation. An engine that expands every historical key and value and stores them back in device memory may fail to realize the intended data flow.

V2's reported 93.3% cache reduction concerns a deployment comparison with DeepSeek 67B, involving architectural and cache-precision optimizations [3]. It is not a universal percentage for every same-precision MHA-to-MLA conversion.

## 5. Sparse Reading Is Different from Evicting History

Full attention reads all visible positions. Sparse attention reads a subset, using mechanisms such as local windows, global positions, fixed block patterns, or content-dependent selection. Longformer combines local windows with task-motivated global attention in a concrete long-document design [4].

If each position reads a fixed window of width $w$, interaction work is approximately $O(Nwd)$. Complexity analysis must include every branch, however. A selector that scans all history for every query may itself remain expensive. When heads select different regions, the actual KV data transferred is their union, not the budget for one head.

Reading only part of the cache is not the same as storing only part. Content selection may retain the whole cache while choosing different pages for each query. Eviction removes old positions, making them unavailable if a future query needs them. A model trained with local attention from the beginning is also not the same experiment as imposing a window on an already trained full-attention checkpoint.

Multiple local layers expand theoretical receptive fields, but do not guarantee lossless retention of a precise old identifier. Local evidence aggregation may suffice for document classification. Distant cross-references in a contract may need a global route. The right criterion is the information path required by the task, not the label “sparse.”

## 6. Linear Attention and State Spaces Put History into Finite State

Linear attention replaces standard softmax interaction with a feature-map formulation that permits reassociation of matrix products [5]. One causal form maintains:

$$
S_t=S_{t-1}+\phi(k_t)v_t^\top,\qquad
z_t=z_{t-1}+\phi(k_t),
$$

$$
o_t=\frac{\phi(q_t)^\top S_t}
{\phi(q_t)^\top z_t}.
$$

With fixed feature and value dimensions, and appropriate numerical handling of the denominator, state size does not grow with history length and total sequence work can grow linearly with $N$. This changes the attention function. Standard softmax cannot simply be reassociated into exactly the same expression.

State-space models use a different family of recurrences. Mamba introduces input-dependent selection into state updates and a hardware-aware parallel scan [6]. An important detail is that not every parameter becomes input-dependent. In the original selective SSM, $B$, $C$, and step size $\Delta$ can depend on the input. The base state matrix $A$ is learned but is not dynamically generated for each token. The discretized transition can still vary through $\Delta$.

Finite state avoids allocating a growing cache for every historical position during long-running inference. It also requires compression. At fixed precision and finite capacity, the model cannot retain arbitrarily many independent details indefinitely. This warrants testing, but does not establish that all purely linear models have been “disproved.” Practical quality depends on task, capacity, and training.

Hybrid architectures can use inexpensive recurrent state in some layers and global reading in others. The ratio is an evaluated design variable, not a law prescribing one mixture for every task.

## 7. FlashAttention Keeps the Function and Changes Memory Traffic

The basic FlashAttention algorithm computes exact full attention using tiling and online softmax, without writing the complete score matrix to high-bandwidth memory [7]. This differs from reducing attention connections or reducing KV-head count.

Online softmax retains a running maximum, exponential sum, and weighted output for each row. If a new tile has a higher maximum, previous statistics are rescaled to the new reference before the tile is incorporated. The normalized result can thus be computed without materializing all scores at once. The backward pass can also recompute intermediates to reduce storage and transfers.

“Exact” means the algorithm computes the same attention function. It does not require bitwise identity across kernels with different floating-point reduction orders. Numerical checks should use a declared tolerance. Full-attention arithmetic remains quadratic, while intermediate storage and memory access become more efficient. End-to-end gains depend on attention's fraction of total runtime.

Similarly, paged cache management improves fragmentation and sharing; it does not automatically reduce the logical KV elements per valid token. System optimizations can combine with GQA, MLA, or sparsity, subject to implementation compatibility. Checking kernels, batching, and allocation often provides a more attributable first step than immediately changing the trained architecture.

A simple end-to-end calculation constrains expectations. Suppose attention accounts for 40% of runtime in an illustrative workload and everything else accounts for 60%. Making attention twice as fast changes total runtime to $0.4/2+0.6=0.8$ of the original, giving only a 1.25-fold overall speedup. This constructed example is not a hardware measurement, but shows why an operator speedup cannot be copied directly into a service metric. The bottleneck may then move to feed-forward computation, sampling, or communication, requiring another measurement.

Numerical checks also need two levels. First compare operator outputs with a reference implementation using a tolerance. Then check complete generation for task regressions. Small floating-point differences can alter sampling when candidate probabilities are close, so different output tokens do not alone establish a kernel bug. Conversely, large numerical deviations cannot be dismissed as sampling randomness. Fixed inputs and execution settings, together with intermediate error measurements, distinguish the two cases.

## 8. Test the Tradeoff with Distant Exact-Field Retrieval

Construct a teaching task in which a long document begins with “The record identifier is A731,” contains substantial irrelevant text, and ends by requesting that identifier exactly. Create a second document changing only the final digit to A732. Their summaries are nearly identical, but the correct outputs differ. This is a proposed test, not an experiment that has been run, and it does not represent all long-context tasks.

Increase interference length and vary target position, the number of similar identifiers, and query wording. Evaluate exact-field match separately for full attention, compressed KV, local windows, and finite-state architectures. Also evaluate topic classification. Stable classification with declining exact retrieval suggests that summary-like information survives while access to details deteriorates.

| Method | Main Change | History-Length-Dependent State | Priority Check |
| --- | --- | --- | --- |
| MHA | Independent multi-head KV | Linear growth | Capacity under length and concurrency |
| GQA / MQA | Shared KV heads | Linear growth with a smaller coefficient | Quality after representation sharing |
| MLA | Per-position latents and positional keys | Linear growth with compressed representation | Physical cache layout and read performance |
| Sparse attention | Positions read by the current query | Depends on storage policy | Missed evidence and indexing overhead |
| Linear attention / SSM | History compressed into recurrent state | No length growth for a fixed structure | Retention of independent details |
| FlashAttention | Tiled computation and data flow | No direct compression of logical KV | Numerical agreement and end-to-end speed |

For performance, fix hardware, precision, batch size, and input and output lengths. Separate prefill from decode and report peak memory and latency distributions. For quality comparisons involving new architectures, document data, training compute, and whether training was sufficient. A mature checkpoint versus an undertrained new structure cannot isolate an architectural advantage.

Window boundaries deserve specific tests: place the identifier just inside the retained window, just outside it, and before repeated similar identifiers. For dynamic selection, record whether the target block was selected. For finite-state methods, check whether changing state capacity or precision improves the result. If the correct block was read but the answer is wrong, representation or reasoning may be responsible rather than retrieval coverage. That distinction determines whether to enlarge the window, change the selector, or change training data.

Throughput tests should also specify arrival load. Offline tokens per second at a fixed batch describes device utilization. Online requests arriving continuously introduce queues and mixtures of long and short workloads. Increasing batch size may improve throughput while worsening per-request tail latency. For latency-sensitive applications, compare sustainable request volume under the same latency constraint rather than selecting the highest throughput number.

## 9. Position Encoding and Implementation Together Define Useful Length

RoPE applies position-dependent rotations to queries and keys, giving their dot product relative-position dependence [8]:

$$
(R_mq)^\top(R_nk)=q^\top R_{n-m}k.
$$

The identity does not guarantee quality at arbitrary distances. Rotation frequencies, distances encountered during training, context-extension methods, and task distributions matter. Allocating a 128K cache, accepting a 128K request, and correctly using evidence throughout that request are three different conditions.

Choose interventions around an observed bottleneck. If full-attention quality is adequate, first check efficient kernels and cache management. If decode is limited by caching, compare KV sharing or compression. If long-input arithmetic dominates, consider local or sparse reading. If the task tolerates compressed history, evaluate finite state or a hybrid. Retain boundary cases at every step to check that the resource saving has not removed information the task requires.

Reading path: [AI Foundations for Engineers](/en/posts/ai-foundations-for-engineers/) supplies the training and generation framework. [DeepSeek Architecture and Training](/en/posts/deepseek-architecture-and-training/) places MLA alongside MoE, low-precision training, and reasoning post-training, showing why attention is only part of total cost.

## References

1. Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.
2. Ainslie et al., [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245), 2023.
3. DeepSeek-AI, [DeepSeek-V2](https://arxiv.org/abs/2405.04434), 2024.
4. Beltagy et al., [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150), 2020.
5. Katharopoulos et al., [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236), 2020.
6. Gu and Dao, [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752), 2023.
7. Dao et al., [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135), 2022.
8. Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864), 2021.
