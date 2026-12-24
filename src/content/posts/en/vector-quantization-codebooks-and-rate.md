---
title: "Vector Quantization: Learning Tokens and Accounting for Rate"
description: "Trace VQ-VAE gradients, residual code stacks, and sequential priors, with a worked 2D example that separates nominal bits, encoded size, and task information."
date: 2026-12-24T01:02:00Z
lang: en
translationKey: vector-quantization-codebooks-and-rate
tags: [Vector Quantization, VQ-VAE, Residual Quantization, Neural Codecs]
---

A recording can be represented as a waveform or a sequence of integers. The integers cannot produce sound alone: the receiver needs the vector assigned to each index and a decoder. Images can likewise become discrete code maps that a generative model predicts. These tokens are not predefined written units. They are finite choices learned jointly by an encoder and a codebook.

Two questions follow. How does a continuous representation learn through a nondifferentiable choice? Once it becomes indices, how many bits does it consume, and which distinctions survive? VQ-VAE, RQ-VAE, and SoundStream give connected but different answers. This article concerns input tokenization, not low-precision storage of language-model weights or sparse-autoencoder activation features.

## 1. A Discrete Bottleneck Restricts Values, Not Just Shape

Let an encoder produce $z_e=E(x)\in\mathbb R^m$, with a codebook of $K$ learned vectors. At each latent position, VQ-VAE selects the nearest vector, retains its index, and passes that vector to the decoder [1, §3.1]:

$$
k=\arg\min_j\|z_e-e_j\|_2^2,\qquad
z_q=e_k,\qquad \hat x=G(z_q).
$$

An index has no ordinal meaning. Moving from index three to four does not increase an attribute; it selects another row. Vector distances determine assignment, not numerical distances between indices. Nor is the encoder merely clustering raw pixels. It learns coordinates in which a finite set of representatives can support reconstruction.

This differs from projecting hundreds of coordinates into tens. Quantization can preserve vector width while restricting output to finitely many values. With several image positions, their combined choices form the discrete representation. Positions can reuse one dictionary rather than store separate tables.

Nearest-neighbor lookup merges many continuous inputs. If two inputs produce identical complete code maps and the decoder has no additional conditions, deterministic reconstructions are identical. A stochastic decoder can only give them the same conditional distribution. Plausible detail may come from its prior, but it cannot recover which discarded observation actually occurred. That distinction is fundamental to lossy tokenization.

## 2. Three Losses Send Gradients to Different Parameters

Nearest-neighbor assignment is constant within a region and jumps at its boundaries. Differentiating it directly does not provide the usual smooth learning signal. VQ-VAE uses a straight-through estimate: the forward pass really selects a code vector, while the backward pass copies the decoder-input gradient to the encoder output [1, §3.2]. An equivalent expression is:

$$
z_{\mathrm{ST}}=z_e+\operatorname{sg}(e_k-z_e).
$$

Stop-gradient preserves its argument's forward value and has zero derivative. Forward computation therefore gives $e_k$, while the derivative with respect to $z_e$ is treated as identity. This is a biased surrogate, not a differentiable nearest-neighbor operation. The next forward pass still performs lookup.

The copied gradient can move the encoder output far enough to select a different representative on a later pass. It supplies a direction for learning without calculating the discrete assignment's exact derivative. At inference there is no continuous bypass around the dictionary: the decoder still receives the selected vector. Treating the training surrogate as an extra information channel would misdescribe what the deployed representation contains.

Using a negative-log-likelihood minimization convention, the basic objective is:

$$
\mathcal L=
\underbrace{-\log p_\theta(x\mid z_{\mathrm{ST}})}_{\mathcal L_{\mathrm{recon}}}
+\underbrace{\|\operatorname{sg}(z_e)-e_k\|_2^2}_{\mathcal L_{\mathrm{code}}}
+\beta\underbrace{\|z_e-\operatorname{sg}(e_k)\|_2^2}_{\mathcal L_{\mathrm{commit}}}.
$$

Reconstruction trains the decoder and, through the surrogate, the encoder. In this formulation it does not directly train the dictionary. The codebook term moves the selected representative toward the encoder output, stopping the encoder gradient. Commitment does the reverse: it constrains the encoder toward its representative without moving the dictionary, limiting arbitrary scale drift while the two learn.

The squared distances have equal forward values but opposite gradient destinations. Scalar logs alone conceal that difference. The weight $\beta$ also depends on reconstruction scale, position count, and sum-versus-mean reductions. The paper describes exponential moving averages of assignment counts and vector sums as an alternative dictionary update [1, Appendix A.1], not a reason to route every loss through one optimizer.

## 3. Dead Codes and Perplexity Answer Different Questions

A code rarely selected receives little assignment-driven learning. Active representatives move toward common inputs while unused ones remain distant. A nominally large dictionary can become a much smaller effective vocabulary. This codebook-use collapse differs from posterior collapse, where a powerful decoder ignores latent variables. Avoiding one does not establish immunity to the other.

SoundStream initializes representatives with first-batch clustering, updates them with moving averages, and replaces low-use entries [3, §III-C]. The official RQ-VAE implementation also tracks usage, maintains moving averages, and restarts unused codes [4]. These procedures reconnect representatives with current inputs. Frequent restarts can still indicate unsuitable initialization, feature scales, or capacity.

For usage proportions $p_k$ over a specified window:

$$
H(p)=-\sum_k p_k\log_2p_k,\qquad
P_{\mathrm{use}}=2^{H(p)}.
$$

This perplexity summarizes effective vocabulary use, not a sequential prior's predictive perplexity. The **illustrative distribution** $(1/2,1/4,1/8,1/8)$ has entropy $1.75$ bits and usage perplexity about $3.36$. All four codes are active, unequally. Neither number establishes reconstruction quality or retained task information.

Higher perplexity can reflect richer coverage or unpredictable noise. Lower perplexity can reflect dead codes or genuinely concentrated data. Record the window, input domain, per-layer histograms, and residual errors. Pooling residual layers can hide a nearly constant layer; missing a code in one small batch does not make it dead.

Usage coverage, quantization error, and reconstruction need separate checks across multiple windows and input types. Report restart rules and counts rather than presenting one final perplexity as proof of successful training.

## 4. Residual Quantization Repairs a Vector in Small Steps

Ordinary VQ makes one choice. Residual quantization selects a representative, then quantizes what remains unexplained. Starting with $r_0=z$, each stage subtracts its selected vector; decoding adds the vectors [2, §3.1.2; 3, §III-C]:

$$
k_d=\arg\min_k\|r_{d-1}-e_k^{(d)}\|_2^2,\qquad
r_d=r_{d-1}-e_{k_d}^{(d)},\qquad
\hat z^{(d)}=\sum_{i=1}^{d}e_{k_i}^{(i)}.
$$

The superscript permits different stage dictionaries. RQ-VAE uses a shared codebook; SoundStream cascades stage-specific quantizers. Sharing permits every stage to choose from the same vectors, not necessarily with the same probabilities.

Later stages see residuals rather than original features, so their useful scales and directions can differ from the first stage's. A shared table saves separate dictionary parameters, but it does not make those input distributions identical. This is another reason to inspect usage by depth instead of relying only on a pooled histogram.

Here is a **hand-constructed 2D example, not trained embeddings or a paper configuration**. Use $A=(0,0)$, $B=(2,0)$, $C=(0,1)$, and $D=(0.5,0)$, with $z=(2.6,1.2)$. First-stage squared distances are $8.20,1.80,6.80,5.85$, so choose $B$.

| Stage | Input residual | Code | Partial vector sum | Remaining residual | Squared error |
| --- | --- | --- | --- | --- | --- |
| 1 | $(2.6,1.2)$ | $B$ | $(2,0)$ | $(0.6,1.2)$ | $1.80$ |
| 2 | $(0.6,1.2)$ | $C$ | $(2,1)$ | $(0.6,0.2)$ | $0.40$ |
| 3 | $(0.6,0.2)$ | $D$ | $(2.5,1)$ | $(0.1,0.2)$ | $0.05$ |

Second-stage distances are $1.80,3.40,0.40,1.45$; third-stage distances are $0.40,2.00,1.00,0.05$. Each lookup uses the current residual, not the original vector. Receiving $(B,C,D)$ lets the decoder recover $(2.5,1)$ by addition without receiving three floating-point vectors.

Three four-way indices need six nominal bits. There are at most $4^3$ ordered combinations, not necessarily sixty-four distinct reconstructions. Shared-vector sums can collide under permutations, and greedy lookup may never select some combinations. It is not a global search over all sums.

This dictionary deliberately includes zero, permitting a non-increasing latent squared error at every fixed-dictionary step. A learned dictionary need not include zero. Even declining latent error does not guarantee declining pixel, perceptual, or task error.

## 5. Dictionary Storage, Index Budget, and File Size Differ

With $T=HW$ positions, $D$ stages, and $K$ entries per stage, a common nominal budget is:

$$
B_{\mathrm{nominal}}=TD\log_2K.
$$

If $K$ is not a power of two, independently fixed-packed indices generally require $\lceil\log_2K\rceil$ bits each. The expression is a representation budget, not an exact byte count for every format. Keeping indices as sixty-four-bit integers in memory is another storage choice.

Consider a **separate illustrative spatial budget**. With $K=8$, both $6\times4\times1$ and $3\times2\times4$ use seventy-two nominal bits. The latter has six spatial positions but still twenty-four indices. A single lookup at each of six positions would need $2^{12}=4096$ entries for the same nominal budget. This moves budget between space and depth; it does not establish equal distortion.

Dictionary storage is additional. The preceding four 2D vectors in FP32 occupy 256 bits, excluding encoder and decoder. Six bits describe one input's index payload only when both sides already share the dictionary. Sending the table too cannot yield a six-bit self-contained file. Reuse amortizes model storage, while dimensions, versions, and necessary side information still need recoverable conventions.

The receiver must reconstruct the same lookup and layout as the sender. A version identifier or agreed model installation can provide that contract; counting only indices does not make the contract unnecessary.

Entropy coding depends on symbol distributions and the probability model. Ideal coding shortens common symbols; mismatch yields cross-entropy rather than true entropy. Finite precision, termination, and chunking add costs. For the earlier distribution, one hundred symbols have an ideal expected payload of 175 bits versus 200 fixed-packed bits. This is not a measured archive.

A rate-distortion objective such as $R+\lambda D_{\mathrm{dist}}$ must therefore define $R$: nominal indices, estimated cross-entropy, or actual bytes including headers. Basic VQ-VAE commitment is not an entropy penalty. Equal budgets and combination counts do not determine reconstruction quality.

## 6. Spatial and Depth Axes Need a Matching Prior

RQ-VAE converts an $H\times W\times m$ feature map into $H\times W\times D$ indices. Embedding sums recover width $m$ for the decoder [2, §3.1.3]. Depth adds choices, not a concatenated decoder width of $Dm$.

Its paper constrains every prefix, not only the final sum:

$$
\mathcal L_{\mathrm{commit}}=
\sum_{d=1}^{D}\|Z-\operatorname{sg}(\hat Z^{(d)})\|_2^2.
$$

This gives coarse representations their own targets. Dictionary updates use moving averages and reconstruction uses straight-through gradients [2]. The official `compute_commitment_loss` averages the per-prefix mean-square errors [4], whereas the paper writes a sum. Changing depth without checking reductions changes relative loss scaling. The paper also uses perceptual and adversarial losses; squared reconstruction alone is not the complete recipe.

Extracting codes does not teach unconditional generation. VQ-VAE trains representations with a uniform prior, then fits an autoregressive prior separately [1, §3.3]. RQ-Transformer uses spatial and depth models. Flattening spatial positions, the complete causal relationship is:

$$
p(S)=\prod_{t=1}^{T}\prod_{d=1}^{D}
p(S_{td}\mid S_{<t,:},S_{t,<d}).
$$

The spatial model reads embedding sums of earlier completed positions. The depth model predicts local codes using that context and shallower local prefixes [2, §3.2]. Inputs must be shifted: predicting a position cannot expose its complete target stack, and predicting a depth cannot expose later codes. Reusing input codebook embeddings does not imply output-head weight tying.

Global attention operates over $T$ positions rather than a flat $TD$, but generation still makes $TD$ sequential choices. The paper's attention interaction terms change from $O(NT^2D^2)$ to $O(N_sT^2+N_dTD^2)$ [2]. These are not total-runtime formulas. Projections, caches, local dependencies, and decoding remain costs; no speedup is inferred here.

## 7. Audio Rate Must Include Frames per Second

Images often use a per-image budget. Audio needs a time unit. With sampling rate $f_s$ and encoder stride $s$, the long-sequence latent frame rate is approximately $f_s/s$. Using $n_q$ dictionaries of size $K$ per frame gives:

$$
R_{\mathrm{nominal}}=\frac{f_s}{s}n_q\log_2K.
$$

A **separate illustrative audio configuration** uses 16,000 Hz and stride 400, producing forty latent frames per second. With 256 entries and three stages, its nominal rate is $40\times3\times8=960$ bits per second. Two stages give 640. These are not SoundStream settings and carry no listening-quality result.

SoundStream samples active quantizer prefixes during training so one encoder and decoder encounter multiple rates [3, §III-C]. Additive outputs retain the same width when later stages are omitted. Shape compatibility, however, does not establish useful truncated quality. Arbitrarily deleting stages from a model without corresponding training does not solve rate scalability. The receiver also needs the active-layer count.

The paper operates at constant bitrate and separately estimates potential entropy-coding savings [3, §V-B]. Its estimate treats each quantizer as a memoryless source rather than exploiting all cross-layer and temporal dependencies. An estimated curve is not an implemented shorter bitstream. Nor does an image-generation prior automatically belong to an audio codec.

Transmission can add framing, packetization, checksums, padding, layer metadata, and loss recovery. Boundary-frame counts depend on padding conventions. Low bitrate does not establish low latency: windows, context, queues, and networking matter. A compact, natural-sounding reconstruction can still lose a brief alert that a detection task needs.

## 8. Reconstruction Quality Is Not Task Information

The reconstruction objective determines which differences deserve representation budget. Pixel error rewards pointwise agreement, perceptual loss compares features, and adversarial training encourages natural appearance. None proves retention of every task distinction. A tiny equipment marker or brief alarm can matter disproportionately to its size.

An **evaluation proposal, not an experiment performed here**, is to pair inputs differing only in a critical marker. Compare codes and use a fixed task readout on continuous features, quantized features, and reconstructions. If continuous features already discard the marker, enlarging the dictionary alone may not help. If only quantization loses it, the discrete bottleneck is a more direct suspect.

Separate reconstruction from generation. Reconstruction uses codes extracted from a real input; generation uses prior-predicted codes. Good reconstruction does not establish a learned generative distribution. Prior likelihood measures code predictability, not fidelity to a particular real object or reliable control. Common-looking details can replace rare but essential evidence.

When choosing dictionary size and depth, fix splits, encoder, decoder, and training conventions. Record latent error, reconstruction, task quality, per-stage use, and actual encoded bytes separately. Prior comparisons need their own prediction and generation-cost measurements. Enlarging the decoder while adding stages prevents assigning all changes to residual quantization.

Keep encoder, dictionary, decoder, and prior versions matched. Changed vector assignments can invalidate cached indices and an old prior. The official repository requires matching checkpoints across stages [4]. A reviewable record includes versions, code shape, loss reductions, entropy model, and packing rules, not an isolated compression ratio.

The useful question is how finite choices learn, how their budget is counted, and which unacceptable ambiguities remain. Deeper stacks supply more choices along with more bits and sequential work. They offer a measurable tradeoff, not cost-free recovery of information.

## 9. Related Reading

[World Models: From Generated Video to Trustworthy Action Consequences](/en/posts/world-models-from-video-to-control/) asks whether compressed states preserve action-relevant distinctions. This article supplies discrete-learning mechanics, not proof of control reliability.

[When Should a Large Language Model Expand or Compress First?](/en/posts/when-to-expand-or-compress/) examines width, rank, and position counts. Finite values and bit budgets add another axis: unchanged tensor shapes can still undergo lossy quantization, and shorter spatial sequences can retain the same number of indices.

## 10. References

1. van den Oord, Vinyals, and Kavukcuoglu (2017), [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937). [Public methods](https://arxiv.org/html/1711.00937), §3.1–3.3 and Appendix A.1: lookup, straight-through estimation, gradient destinations, and prior.
2. Lee et al. (2022), [Autoregressive Image Generation using Residual Quantization](https://arxiv.org/abs/2203.01941). [Public methods](https://arxiv.org/html/2203.01941), §3.1–3.2: residuals, shared dictionaries, prefix commitment, and spatial/depth modeling.
3. Zeghidour et al. (2021), [SoundStream: An End-to-End Neural Audio Codec](https://arxiv.org/abs/2107.03312). [Public methods](https://arxiv.org/html/2107.03312), §III-C and V-B: cascaded quantizers, prefix dropout, bitrate, and entropy estimates.
4. [Official RQ-VAE / RQ-Transformer Repository](https://github.com/kakaobrain/rq-vae-transformer) and [quantization implementation](https://github.com/kakaobrain/rq-vae-transformer/blob/main/rqvae/models/rqvae/quantizations.py): moving averages, restarts, straight-through path, commitment reductions, and checkpoint matching.
