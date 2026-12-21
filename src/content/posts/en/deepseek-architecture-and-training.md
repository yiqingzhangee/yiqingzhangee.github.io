---
title: "Understanding DeepSeek V2, V3, and R1: Architecture, Training, and Evidence"
description: "Use public papers to examine MLA, fine-grained MoE, load balancing, FP8, MTP, and reasoning post-training without confusing active parameters, deployment costs, and benchmark claims."
date: 2026-12-21T07:12:00Z
lang: en
translationKey: deepseek-architecture-and-training
tags: [DeepSeek, MoE, MLA, Post-Training, Reinforcement Learning]
---

Describing DeepSeek as “a smarter model trained for less money” misses the most useful engineering lesson. The work does not optimize just one loss function. It addresses historical caches, sparse computation, expert communication, numerical precision, and answer quality together.

This article is limited to the public DeepSeek-V2 and DeepSeek-V3 technical reports and the original DeepSeek-R1 paper. They address architecture efficiency, large-scale training, and reasoning post-training respectively. It does not infer later versions or attribute a product interface's search, network access, or tools to the model weights themselves.

## 1. Three Papers Address Three Different Questions

V2 combines MLA with DeepSeekMoE in a large language model, validating compressed KV representations alongside conditional computation [1]. V3 retains that backbone, increases scale, and adds load-balancing, MTP, low-precision training, and communication improvements [2]. R1 starts from V3-Base and investigates post-training for reasoning on verifiable tasks [3].

| Model | Public Scale | Main Question | Important Boundary |
| --- | --- | --- | --- |
| DeepSeek-V2 | 236B total, 21B active per token | Efficient training and inference | Gains over its predecessor are not gains for arbitrary architectures |
| DeepSeek-V3 | 671B total, 37B active per token | Coordinating larger MoE training and deployment | Active parameters are not all weights that need to be available |
| DeepSeek-R1-Zero | V3-Base foundation, 671B / 37B | Reasoning RL without preliminary SFT | No SFT does not mean no pretraining |
| DeepSeek-R1 | V3-Base foundation, 671B / 37B | Cold start and staged training for reasoning and readability | Not every capability comes from one pure-RL stage |

The scales come from the papers and official repository [1–4]. B denotes a billion parameters. Base, chat, and reasoning models have different behavior even when their architecture and parameter counts match. Their benchmark results are not interchangeable. Distilled models also have independent student architectures; they are not proportional slices of the complete R1 model.

A useful reading order is to ask how each token reads history and selects computation, how the system executes that work, and then how training produces better answers. Reversing the order can make architectural resource savings look like an effect of reinforcement learning itself.

## 2. MLA Compresses Each Position, Not the Entire History

Standard multi-head attention stores multiple heads' keys and values for every historical position. MLA first compresses the hidden state at position $t$ into a joint KV latent:

$$
c_t^{KV}=W^{DKV}h_t,\quad
k^C_{t,i}=W_i^{UK}c_t^{KV},\quad
v_{t,i}=W_i^{UV}c_t^{KV}.
$$

The low-dimensional $c_t^{KV}$ produces content representations for multiple heads. In a suitable decoding implementation, up-projections can be absorbed into query or output projections, avoiding persistent storage of the fully expanded multi-head KV [1]. The low-rank structure is learned within the architecture, not introduced by arbitrarily discarding dimensions after deployment.

RoPE obstructs direct absorption of position-dependent transformations. MLA therefore has a separate positional component and caches both the latent and a shared positional key. With latent dimension $d_c$ and positional-key dimension $d_R$, the core cache contains approximately $d_c+d_R$ elements per position per layer. It still grows with the number of positions. It does not compress the entire conversation into one constant-size vector.

The reported dimensions allow a reproducible structural comparison. With $d_c=512,d_R=64$, the cache contains 576 elements. A standard MHA reference using 128 heads and content width 128 would retain $2\times128\times128=32768$ KV elements. This is a simplified same-precision element-count comparison excluding layout, replication, and other buffers. It is not a measured deployment speedup.

V2's reported 93.3% cache reduction is a specific deployment result relative to DeepSeek 67B, including supporting optimizations such as cache quantization [1]. It must not be combined with the element ratio above as though they used the same accounting. Neither figure implies identical throughput gains in every engine.

## 3. Fine-Grained MoE Increases Capacity but Retains Storage and Communication Costs

MoE retains multiple experts in the feed-forward path, with a router selecting a small subset for each token. DeepSeekMoE uses finer-grained experts and a shared path. The shared experts handle common requirements while routed experts supply conditional computation. This is learned specialization, not a manual rule that a named expert only understands law or another only understands code.

Each V3 MoE layer has 256 routed experts and one shared expert, with eight routed experts selected per token [2]. Conditional activation separates total parameter capacity from per-token computation. However, 671B total parameters and 37B active parameters do not mean only 37B parameters need to be stored.

Deployment must make the selected weights accessible. When experts reside on different devices, token representations must be sent to them and results aggregated. Uneven load can make a few devices dominate tail latency. At small batch sizes, an individual expert may receive too few tokens for efficient matrix multiplication.

MoE cost therefore includes resident weights, routing, expert arithmetic, device communication, and waiting caused by imbalance. A low active-parameter ratio does not automatically make a model suitable for one GPU. It can instead increase reliance on batching and high-bandwidth interconnects.

For a team adopting the idea, the first questions are whether the task benefits from conditional capacity, whether experts receive sufficient training examples, and whether the hardware schedules them effectively. Increasing expert count without adapting data or systems can turn nominal scale into operational pressure.

## 4. V3 Load Balancing Does Not Remove Every Auxiliary Loss

Conventional MoE designs often use an auxiliary loss to encourage even expert loads. This reduces congestion, but excessive weighting can push routing away from the specialization useful to the main task. V3 gives each expert a routing bias and adjusts it dynamically: overloaded experts receive a lower bias, underloaded experts a higher one [2].

The distinction between selection and mixing matters. The bias is used for routing selection; mixture weights for selected expert outputs still come from the original affinity scores. This partly separates “how much work should go where?” from “how should selected outputs be weighted?”, reducing pressure to impose balance through the main optimization gradient.

The report nevertheless retains a complementary sequence-wise balancing auxiliary loss to prevent extreme imbalance within an individual sequence. “Auxiliary-loss-free” describes the main balancing mechanism. It does not mean that the entire objective contains no balancing loss.

Batch-level balance also need not make every sequence use the same expert distribution. Different domains may reasonably use different experts. Enforcing uniformity on every sequence can weaken specialization. Evaluation should examine aggregate load, extreme per-sequence behavior, main-task loss, and tail latency rather than only one balance coefficient.

Routing constraints further connect expert choice to communication topology. Limiting destination nodes can reduce traffic while restricting the selection space. Load balance is thus both a learning problem and a scheduling problem, not merely one mathematical regularizer.

## 5. FP8 and DualPipe Improve Training Execution Together

V3 uses mixed-precision FP8 training, not eight-bit representation for every tensor. The report describes fine-grained quantization scales and higher-precision accumulation, retaining higher precision for sensitive components such as normalization, routing, and attention operations [2].

Scale granularity matters because a few large values can force a global scale that places most ordinary values on a coarse quantization grid. Finer scales control local dynamic ranges but require metadata, conversions, and kernel support. Higher-precision accumulation limits error when many low-precision products are summed.

DualPipe addresses pipeline idle periods and overlap between computation and communication. Cross-node MoE all-to-all does not disappear because only a few experts are active. Scheduling must place communication in intervals where useful computation can overlap it. The reported efficiency results from architecture, parallel scheduling, and communication kernels together, not low-precision peak arithmetic alone.

The public cost accounting is also explicit. V3 pretraining uses 14.8T tokens and 2.664M H800 GPU hours. Context extension uses 0.119M, and post-training uses 0.005M, for a total of 2.788M GPU hours. At an assumed rental rate of two US dollars per GPU hour, the estimate is 5.576M US dollars [2].

That is the report's accounting for official V3 training, explicitly excluding prior research and ablation costs. It is not total company research spending, hardware purchase cost, serving cost, or a separate R1 training bill. A meaningful cost comparison first aligns these boundaries.

Reproducing a low-precision method should begin with a controlled short training comparison, not only agreement between forward outputs. Keep initialization, sample order, and optimization settings fixed, then record loss trajectories, gradient ranges, and numerical incidents before checking validation tasks. Small forward error does not establish that a long optimization trajectory will remain unchanged. One stable short run does not validate large-scale training either. No such experiment was run for this article; the report's stability claims describe the authors' training records.

## 6. MTP Adds Training Signal; Inference Still Needs Verification

A conventional language model predicts the next token at a position. V3's multi-token prediction modules connect sequentially across prediction depth, combining the preceding depth's representation with a later position's token embedding to learn more distant targets [2]. They are not simply independent heads guessing several unrelated tokens at once.

During training, real subsequent tokens are available through teacher forcing. At inference those future tokens are unknown. The modules must use generated tokens or draft candidates rather than access the training inputs. Seeing a future embedding during training is not an ability to know the future during inference.

MTP can supply additional training signal that improves the base model. It can also remain available to generate candidates for speculative decoding. Removing the extra modules during inference need not remove the benefit they provided during training. Keeping them for acceleration requires target-model verification, with acceptance rate, drafting cost, and batching determining the result.

For probabilistic sampling, preserving the target distribution additionally requires the appropriate acceptance rule and corrected sampling after rejection. Accepting only when a draft token matches the highest-probability token is not the general exact algorithm. MTP is a candidate-generation mechanism; speculative decoding is a generation-and-verification protocol. They should not be collapsed into an unqualified speed promise.

An engineering decision should first identify whether the goal is better pretrained representations or faster serving. The former needs training ablations at a controlled budget. The latter needs timing of the complete generation workflow, not just the candidate module.

## 7. R1-Zero and R1 Combine Rewards, Cold Start, and Staged Training

R1-Zero applies RL directly to V3-Base without preliminary supervised fine-tuning. The original paper mainly uses accuracy and format rewards and observes behaviors such as longer reasoning and self-checking [3]. This shows that RL on an existing foundation can change reasoning strategies. It does not show that a randomly initialized model learns all knowledge from a small reward signal.

GRPO samples a group of responses to the same question and estimates relative advantage from their rewards, avoiding a separately trained value critic. A simplified expression is:

$$
A_i=\frac{r_i-\bar r}{\operatorname{std}(r)}.
$$

For an illustrative group with rewards $[1,1,0,0]$, the mean and population standard deviation are both 0.5. Advantages are $[1,1,-1,-1]$. Updates tend to increase the probability of higher-reward responses and decrease that of lower-reward responses, subject to constraints including probability-ratio clipping and reference-policy KL. This is a teaching example, not a training run, and it omits token-level implementation details.

If every answer receives the same reward, variance is zero and the division cannot be applied directly. Implementations must define stable handling. Such a group also supplies no discriminating relative reward. Reward verifiability, candidate diversity, and sampling cost are therefore as important as the formula.

R1-Zero exposes problems including poor readability, language mixing, and repetition. R1 adds a small set of cold-start long-reasoning examples, performs reasoning-oriented RL, uses rejection sampling to collect better reasoning outputs, combines them with non-reasoning data for another SFT stage, and finally applies RL across broader scenarios [3]. This is a staged data and optimization recipe, not simply an instruction to “think longer.”

Additional generated tokens can support checking and correction but also create loops and ineffective derivations. Displayed reasoning is not proof of correctness, nor should it be treated as an exact record of a human-like psychological process.

## 8. Distillation and Evaluation Need Consistent Definitions

The R1 work trains smaller Qwen and Llama students on selected generated data [3,4]. This transfers behavior through text examples and does not require the student to access the teacher's complete probability distribution. Distillation need not always fit teacher logits. Nor does training on R1 outputs make the student inherit MLA or MoE.

One checkable result in the original R1 table is AIME 2024 pass@1 of 79.8%, versus 39.2% for V3 [3]. These are author-reported results under their evaluation setup, not independent measurements made for this article. Sampling-based evaluation generates multiple responses to estimate pass@1; that does not make the reported metric a majority-vote accuracy delivered by one ordinary request.

Pass@1, pass@k where at least one candidate succeeds, and majority-vote results are different metrics with different generation budgets. When a model reasons longer or samples more, report budget and latency alongside accuracy to judge application suitability.

A small verifiable coding task set could compare a V3-like general model, R1, and a distilled student. Fix problems, tests, prompts, and output limits, then measure single-candidate pass rate, total generated tokens, timeouts, and repetition separately. For multi-candidate comparisons, assign the same total budget. This is a proposed evaluation, not an experiment performed here.

Also include factual questions, format constraints, and insufficient-information cases. Improvements driven by mathematics and code rewards do not guarantee live factual updates, robust tool execution, or gains on every open-ended writing task. External retrieval and permission checks still need independent designs.

Usage recommendations must also be tied to the checkpoint. The official R1 repository gives advice on temperature, prompt organization, and mathematical tasks [4], including explicitly requesting step-by-step reasoning for mathematics. “Never request steps from a reasoning model” is therefore not a universal rule. A product API may change templates and defaults, while a local distilled checkpoint has its own tokenizer and configuration. Recording the actual input template before comparison is more reliable than inferring behavior from the model name.

## 9. Transferable Principles and Remaining Unknowns

First, separate capacity from per-token cost. Total parameters describe weights that must be managed; active parameters help describe part of the arithmetic. Caches and communication need their own accounting. Second, compression must appear in the actual data flow. An MLA architecture diagram cannot replace inspection of an engine's cache.

Third, validate training and inference objectives separately. MTP training gains are not deployment speedups, and higher RL reward is not proof that every real task improves. Fourth, both costs and scores have boundaries: official training differs from total research investment, author reports differ from independent reproduction, and one generation differs from selecting among many.

The papers do not disclose every data detail and production setting needed to reproduce the entire training process. A defensible reproduction isolates one mechanism, fixes its baseline, data, and budget, and tests whether it addresses a local bottleneck. It does not fill undisclosed details with guesses and claim to have replicated the complete capability.

Set inference budgets before deployment too. Longer reasoning increases output cost and continues growing the per-position cache. Raising the output limit may change how much concurrency one device can sustain. Compare models with consistent input lengths, output budgets, and latency constraints rather than treating unrestricted long answers and tightly limited short answers as a fair comparison.

Reading path: [Attention Resource Tradeoffs](/en/posts/attention-resource-tradeoffs/) explains the cache and bandwidth pressures behind MLA. [Speculative Decoding Explained](/en/posts/speculative-decoding-explained/) follows the MTP discussion into candidate verification and the sampling semantics required for acceleration.

## References

1. DeepSeek-AI, [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/html/2405.04434v5), 2024.
2. DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/html/2412.19437v2), 2024–2025. See architecture, infrastructure, and the training-cost table.
3. DeepSeek-AI, [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/html/2501.12948v1), 2025. This article uses the original version's training pipeline and evaluation definitions.
4. DeepSeek-AI, [Official DeepSeek-R1 Repository](https://github.com/deepseek-ai/DeepSeek-R1), for base-model relationships, distilled checkpoints, and usage recommendations.
