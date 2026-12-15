---
title: "When Should a Large Language Model Expand or Compress First?"
description: "Survey 100 designs and use SwiGLU, LoRA, and Perceiver IO to work out when to expand features or compress updates and sequences."
date: 2026-12-15
lang: en
translationKey: when-to-expand-or-compress
tags: [Transformer, SwiGLU, LoRA, Perceiver]
---

One shop sold two items yesterday and eight today. Another sold five each day. Keep just the total and both stores show up as 10. That's enough to answer “How many did each shop sell?” Ask which shop's sales are growing, though, and the answer is gone. Expanding 10 into a hundred numbers won't bring it back.

You could keep both daily counts and add a column for the change: `(2, 8, 6)` for the first shop, `(5, 5, 0)` for the second. You've gone from two coordinates to three without making another observation. The new column saves someone a subtraction. If the next layer is linear, it can do that subtraction itself; widening the input this way gives it no new function to compute.

When choosing a model width, I start with the same two questions: **Which inputs will compression make indistinguishable? What will the extra channels actually compute if I expand instead?** SwiGLU, LoRA, and Perceiver IO give three different answers.

## Start with two linear projections

Use column vectors and leave out biases for now. Let `A` map a `d`-dimensional input to `k` dimensions and `B` take it back to `d`. With nothing between them, the two projections amount to:

```text
y = B(Ax) = (BA)x
rank(BA) ≤ min(d, k)
```

When `k ≥ d`, the pair can express any `d × d` linear map. So can a single `d × d` matrix. When `k < d`, some nonzero vector `v` must satisfy `Av = 0`. The first projection then maps `x` and `x + v` to the same `Ax`. Whatever comes next, however wide or complex, sees identical inputs. This restriction applies to the path through `A`. A parallel branch or a skip connection that still sees the original input can tell the two apart.

## 1. SwiGLU: if one channel can gate a signal, what does width buy?

The original Transformer's [position-wise FFN](https://arxiv.org/html/1706.03762#S3.SS3) puts a ReLU between its projections and goes from `512` to `2048` and back to `512`. The gated version adds a parallel projection. With intermediate width `m` and residual stream width `d`, [GLU and SwiGLU](https://arxiv.org/html/2002.05202#S2) take this form:

```text
g = W_gate x                  # d → m
u = W_up x                    # d → m
h = φ(g) ⊙ u                 # m
F(x) = W_down h               # m → d
```

Here `⊙` means elementwise multiplication. A classic GLU uses `φ(t) = σ(t) = 1 / (1 + exp(−t))`: each entry of `g` becomes a weight between 0 and 1, applied to its counterpart in `u`. SwiGLU uses `φ(t) = SiLU(t) = t σ(t)`, which can be negative and has no upper bound. Multiplication itself introduces nonlinearity: even with `φ(t) = t`, a channel can compute the product of two linear responses.

Suppose `b` should control a correction to `a`, while `b` itself passes through unchanged. Start with a classic GLU and omit normalization. This gated branch has **one product channel**:

```text
input                         (a, b)
two projections               u = a, g = b
write to the first coordinate h = a σ(b), F(x) = (h, 0)
add the original input        y = (a + a σ(b), b)
```

The coefficient on `a` is now `1 + σ(b)`. A fixed linear map can't make that coefficient depend on `b`; this one-channel gate can. For the SwiGLU version, replace the product with `a SiLU(b)`. Neither version has to expand a two-dimensional input to three dimensions first. Reading two numbers and then multiplying them is a different computation from squeezing both into a single linear summary before doing anything else. Here each projection reads the input separately, and the residual carries the original pair to the output.

Why, then, are feed-forward layers often wide? The example has one job: use `b` to modulate `a`. A second channel could simultaneously use `a` to modulate `b`, producing `b SiLU(a)`. The output projection could write these two features into different coordinates with different weights. Width `m` sets how many such interactions fit side by side; column `i` of `W_down` tells interaction `i` where to write. Gating computes the interaction, width makes room for more of them, and the residual carries the input through.

The down projection restores the width used by the residual stream. In a block that normalizes first, the update takes the form `y = x + F(Norm(x))`. Gating happens inside `F`, and the residual addition comes after the down projection. The original Transformer normalizes after the addition; either way, the vectors being added need the same width.

There is also a budget to balance. Ignoring biases, a plain FFN has `2dm` weights and a gated FFN has `3dm`. If the plain FFN is `4d` wide, a gated width of roughly `8d/3` matches its parameter count and the bulk of its multiply-adds. Shazeer's [T5 experiments](https://arxiv.org/html/2002.05202#S3) went from `3072` to `2048` on that basis. GEGLU and SwiGLU gave the lowest pretraining perplexities in that comparison. For a new model, measure throughput and peak memory as well; matching parameter counts doesn't settle either.

## 2. LoRA: pick directions for the update first

Suppose a model has two outputs and a new task calls for adding `t` to the first and `2t` to the second, where `t` is a linear combination of the inputs. Both outputs change, but the second correction is always twice the first. Every correction lies on the line through `(1, 2)`. One number, `t`, tells you how far to move along it. That's a rank-one update.

[LoRA](https://arxiv.org/html/2106.09685#S4) extends this idea to `r` directions. It freezes the original matrix `W₀` and trains the two factors in the update `ΔW = sBA`:

```text
A: r × d_in
B: d_out × r
y = W₀x + s B(Ax)
```

The scale `s` is `α/r` in the original paper. Each row of `A` reads one scalar from the input. The corresponding column of `B` turns that scalar into a contribution along one output direction. Written out, `BA` is the sum of `r` rank-one outer products. All update vectors therefore lie in the column space of `B`, and `rank(ΔW) ≤ r`. At `r = 1`, the branch can only move the output along the single column of `B`. How far it moves depends on the scalar read by `A`.

Inputs with the same `Ax` get the same correction. The base matrix still processes the full input, so their final outputs can differ. Compressing first restricts how this task can change the layer. Expanding back lets the branch add the correction to each output coordinate.

For a `4096 × 4096` weight, training the full matrix involves `16,777,216` parameters. LoRA at `r = 8` trains `8 × (4096 + 4096) = 65,536`, or `1/256` as many. The frozen weight still participates in the forward pass. The savings come from the trainable parameters and their gradients and optimizer state. At inference, the branch is linear and `sBA` can be folded into `W₀` ahead of time. Put an activation between `A` and `B` and you have a narrow nonlinear adapter, which generally cannot be folded into the same weight matrix.

To pick `r`, compare a few ranks on the same validation set. Keep training data, target layers, and step count fixed, and record the scaling used. If the average score improves at a higher rank, check whether the examples you care most about benefit enough to justify the cost.

> If you already have a fully fine-tuned checkpoint from the same starting point, inspect the singular values of `W_finetuned − W₀`. Keep the largest `r`. The sum of the squares of the discarded values gives the squared reconstruction error of the best approximation of rank at most `r`, in Frobenius norm. This measures how well the factors reproduce that particular weight update; task quality needs its own test.

## 3. Perceiver IO: run the expensive layers on a shorter sequence

For a long input, you can leave the width of each token alone and change the number of positions. [Perceiver IO](https://arxiv.org/abs/2107.14795) uses `N` latent queries to read `L` input positions. It runs repeated self-attention at the shorter latent length. At the other end, `O` task queries read the latents, producing one output position per query. Classification can use one query; dense prediction can use many. When `O > N`, the sequence shrinks and then expands.

```text
L inputs → N latents     Cross-attention reads in
N latents → N latents    D self-attention layers
N latents → O outputs    O queries read out
```

Hold channel widths fixed and count query–key pairs: `LN` on the way in, `DN²` across `D` latent layers, and `ON` on the way out. With `L = O = 4096`, `N = 256`, and `D = 12`, twelve full self-attention layers on the long input would score about 201 million pairs. The latent route scores about 2.88 million. Wall time also depends on the projections, feed-forward layers, and hardware.

Here's how you might choose `N` for invoice recognition. Take a validation set containing invoices, receipts, and other document types. For each invoice, make a copy that differs only in the last digit of its number. Train variants with 64, 128, and 256 latent positions on the same training data for the same number of steps. Measure document classification accuracy, exact invoice-number accuracy, and latency separately. The two copies should get the same class and different numbers. If classification levels off while number accuracy improves with `N`, a shorter latent sequence may be losing fine print even as it keeps the category cues. Compare the cost of adding slots to every document with the cost of retaining high-resolution features just for reading the number.

## What the 100 designs suggest

The [bilingual index of 100 designs](/research/llm-dimension-designs-100/) illustrates three distinctions that a shape diagram can hide:

- **Reading fewer entries versus storing fewer.** Quest (#45) picks a few cache pages for the current query. The next query can pick different pages. H₂O (#42) decides which entries stay in the cache; an evicted entry is no longer there to read. Measure read cost for the former, and test recall of older details for the latter.
- **Fewer positions versus lost information.** Swin (#62) packs four neighbors into one vector four times as wide. Every entry is still present. The subsequent `4d → 2d` projection halves the entry count.
- **Compressing a correction versus compressing the original weight.** LoRA (#11) and ASVD (#21) both have a `d_in → r → d_out` path. LoRA runs it alongside the base weight; test how well the new task is learned. ASVD replaces the weight with low-rank factors; check how much of the original performance survives.

| What the branch needs to do | Design to try | How to check it |
| --- | --- | --- |
| Build more input-dependent nonlinear features | Expand, do the activation, gating, or interaction, then project to the output width | Compare quality, throughput, and peak memory at a matched parameter or compute budget |
| Constrain a correction or produce a control signal | Narrow the correction branch, keep the base path, and project back to the target width | Sweep ranks with fixed target layers and data; report scaling and cost |
| Reduce expensive work that happens repeatedly | Compress the sequence, state, or cache first; expand or revisit evidence when needed | Measure memory and latency, and test rare cases, small objects, or distant evidence |
| Adapt an interface or trade space on one axis for another | Choose the shape from the output semantics and count entries along each axis | Check whether a rearrangement is reversible and where any actual loss occurs |

For a new task, I'd start by finding two inputs with similar summaries but different correct answers, like the invoices. Keep pairs like those in the validation set while choosing where to put the bottleneck. If another path preserves the distinction, try narrowing this branch. If every path has lost the last digit, no number of output positions will bring it back.

## References

- Vaswani et al. (2017), [Attention Is All You Need, §3.1 and §3.3](https://arxiv.org/html/1706.03762#S3).
- Shazeer (2020), [GLU Variants Improve Transformer, §2–3](https://arxiv.org/html/2002.05202#S2).
- Hu et al. (2021), [LoRA: Low-Rank Adaptation of Large Language Models, §4 and §7](https://arxiv.org/html/2106.09685#S4).
- Jaegle et al. (2021), [Perceiver IO: A General Architecture for Structured Inputs & Outputs, §3 and Appendix E.2](https://arxiv.org/pdf/2107.14795).
