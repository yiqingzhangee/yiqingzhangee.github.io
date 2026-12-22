---
title: "Sparse Autoencoders and Causal Features: From Activation Dictionaries to Testable Explanations"
description: "Derive superposition and overcomplete sparse dictionaries, examine reconstruction and decoder scaling, and design residual-preserving interventions with matched controls and explicit causal limits."
date: 2026-12-22T00:52:00Z
lang: en
translationKey: sparse-autoencoders-and-causal-features
tags: [Mechanistic Interpretability, Sparse Autoencoders, Superposition, Causal Evaluation]
---

Suppose a model often answers technical questions with headings, parameter descriptions, and examples. We find a neuron active around those answers. Does it control “documentation format”? Perhaps it responds to code punctuation, represents the task category, or accompanies a direction that actually affects generation. Even an intervention that changes the answer must distinguish a format effect from general damage.

A sparse autoencoder, or SAE, provides another coordinate system for this investigation. It decomposes a layer's activation into a few dictionary directions, allowing us to formulate and test individual hypotheses. The goal here is an auditable experiment, not model compression or representation alignment. A larger latent vector is an analytical tool; evidence comes from held-out examples and controlled interventions.

## 1. Define the Object of Explanation

Fix the model weights, layer, and readout position. Let a token's activation be $x\in\mathbb R^d$. It might be a residual-stream vector or a module output, but those sites are not interchangeable. Before and after normalization, at the end of a prompt and during generation, a similarly named direction may have different effects. Cache these conventions with the data.

Explanation has several strengths. High activation on documentation is association. More headings after increasing a direction is behavioral intervention evidence. Establishing its role in naturally producing documentation requires tracing when it forms and how later modules use it. A visualization cannot establish those stronger claims.

Define the endpoint as structured formatting in technical answers, separately from factual correctness. Prespecified rules can measure headings, parameter entries, and example blocks, while another assessment checks content. An intervention that adds headings but breaks the answer must not count as a capability improvement. A narrow endpoint makes counterexamples easier to construct.

## 2. Polysemanticity and Superposition

Polysemanticity means that a neuron responds to apparently unrelated inputs. Superposition is one possible mechanism: a model stores more features than the space has dimensions. They are not equivalent. A neuron may implement a genuine compound condition, and examples that humans consider unrelated may share a statistical regularity useful to the model.

An idealized representation is:

$$
x\approx\sum_{i=1}^{m}a_i v_i,\qquad m>d.
$$

When few features occur together, their directions need not be mutually orthogonal. The model can tolerate interference in exchange for representing more features. Larger inner products create more interference during coactivation; frequency, importance, and co-occurrence influence the arrangement. [Elhage and colleagues' toy models](https://transformer-circuits.pub/2022/toy_model/index.html) investigate this relationship under controlled assumptions. They do not prove that every language model uses the same geometry.

A neuron is an axis in a particular basis. Rotating coordinates can change the semantic mixture on each axis without changing the overall function. Finding interpretable directions is therefore different from finding monosemantic neurons. An SAE attempts the former, but neither human-readable meanings nor a unique recovery of superposed features is guaranteed.

## 3. An Overcomplete Dictionary Is Not PCA

A common SAE parameterization is:

$$
z=\operatorname{ReLU}(W_e(x-b_d)+b_e),\qquad
\hat x=b_d+Dz.
$$

Here $z\in\mathbb R^m_{\geq0}$, usually with $m>d$, and column $d_i$ of $D$ is a decoder direction. Each example activates few coefficients despite the large latent space. The encoder approximates fast inference; it need not find the optimal sparse code for every input.

PCA finds an orthogonal subspace maximizing retained variance at a chosen dimension. Its coefficients are usually dense. An SAE permits a nonorthogonal, overcomplete dictionary and imposes sparsity per example. It may preserve a low-variance but interpretable pattern or split a frequent pattern across several directions. Low variance does not establish importance, and high variance does not prevent interpretation.

| Question | PCA | Overcomplete SAE |
| --- | --- | --- |
| Capacity | Limited by chosen subspace dimension | More directions than input dimensions |
| Coefficients per example | Usually dense, signed | Commonly nonnegative and sparse |
| Direction relationships | Orthogonal | May be correlated or redundant |
| Optimization preference | Reconstructed variance | Reconstruction plus sparsity |
| Missing guarantee | Semantic axes | Unique, complete, causally independent features |

This is also distinct from compression. Expanding the analytical coordinates does not reduce the original model's inference cost. Reconstruction constrains those coordinates to describe the original activation; deployment efficiency is not the objective of this investigation.

## 4. Reconstruction, Sparsity, and Scale

Consider a basic squared reconstruction objective with a sparsity penalty:

$$
\mathcal L=\mathbb E_x\left[
\frac{\|x-\hat x\|_2^2}{d}
+\lambda\sum_i z_i
\right],\qquad \|d_i\|_2=1.
$$

Nonnegative coefficients make their sum an $L_1$ norm. The decoder constraint matters: multiplying $d_i$ by $c$ and dividing $z_i$ by $c$ preserves reconstruction while reducing the penalty. Without a constraint or equivalent scale correction, optimization can evade sparsity through dictionary growth. [Bricken and colleagues](https://transformer-circuits.pub/2023/monosemantic-features/index.html) discuss this dictionary-learning design and evidence for interpretation.

Activation scale also changes the meaning of $\lambda$. Record centering, normalization, and whether reconstruction error is summed or averaged over dimensions. The equation above specifies one convention, not a universal default. Reusing a coefficient across layers, models, or dictionary widths does not preserve the information-loss tradeoff.

Compare held-out reconstruction against the observed number of nonzero coefficients, rather than ranking training loss alone. Stronger penalties generally reduce activity but may discard rare signals. Weaker penalties may improve reconstruction while producing many fragmented directions. Report dead-feature rates, the distribution of active counts across tokens, and frequently active features. A mean can hide an input class that is barely encoded.

Small mean squared error does not establish behavioral fidelity. A short direction might affect a critical token probability. Replace the activation with $\hat x$ and measure downstream loss and task changes, comparing with crude baselines such as zero replacement. There is no universal acceptable threshold: the tolerance must follow the behavior being explained.

Sampling defines the objective too. Taking every position in a long document gives that document more weight. Reading only prompt endings may miss formatting signals during generation. State whether the analyzed distribution weights tokens or documents, and check the main conclusions under both reasonable conventions. Repeatedly oversampling documentation to make a candidate easier to name cannot establish its coverage on general text. The training corpus determines what the dictionary has an opportunity to represent.

## 5. Feature Names Are Hypotheses

Inspect strongly activating examples, random examples, and semantically similar examples with weak activation. Showing only maxima can turn punctuation into an apparent topic. Repeated text from one template can masquerade as diverse evidence. Splitting by document source tests generalization better than randomly distributing neighboring tokens between training and testing.

“Documentation format” needs an operational boundary. Does the feature respond to producing a format, requesting one, or quoting it? Is it specific to Markdown? Does it activate without familiar heading words? Freeze the definition before evaluating new examples. Expanding it after every counterexample makes the hypothesis difficult to falsify.

Dictionary width changes the granularity of names. A direction in a smaller dictionary might split into parameter lists, examples, and section headings in a larger one. [Templeton and colleagues](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html) discuss feature splitting and incomplete extraction. Splitting may give a finer description, but data correlations and optimization differences can also produce it. A new direction is not automatically an independent mechanism.

Across random seeds, align features by decoder similarity, held-out activation patterns, and behavioral effects, allowing many-to-many matches. Stable names with unstable directions may simply reflect an easily labeled data cluster. Stable directions with unstable effects suggest that position or context still needs better control.

## 6. An Illustrative Documentation-Format Experiment

The following toy is an original teaching design, not a completed experiment or a feature discovered in a real model. Fix the task as explaining a fictional function, `resize_window(width, height)`. Keep the parameter meanings constant while varying formatting instructions and the role of the text.

| Input condition | Competing explanation | Observation to record |
| --- | --- | --- |
| Request headings, parameter entries, and an example | Intended target format | Activation positions and output structure |
| Request continuous prose without headings or lists | Negation control | Dependence on format keywords |
| Put identical heading text inside a code string | Code-context control | Dependence on punctuation or literal templates |
| Quote documentation, then request ordinary explanation | Mention versus execution | Quoted format versus the model's own output |
| Explain the same function without format instructions | Neutral baseline | Spontaneous format preference and correctness |

Match content, length, and keywords where feasible, using several wording templates. Explicitly treat the code string as data. A negated instruction still mentions format words, so activation there does not automatically refute the hypothesis: a model may represent the mentioned format before another pathway suppresses it. It does challenge the stronger claim that activation means the model will follow that format.

These examples may refine a hypothesis during discovery. Confirmation needs unseen functions and wording. If the direction activates while generating headings but not at the prompt's end, report that temporal boundary. Correlation during generation is not evidence of advance planning.

## 7. Preserve the Residual During Intervention

Let the reconstruction residual be $r=x-\hat x$. Change the target coefficient to $\tilde z_i$, keeping all others fixed:

$$
x'=b_d+D\tilde z+r
=x+d_i(\tilde z_i-z_i).
$$

This retains what the SAE did not explain. Injecting only $b_d+D\tilde z$ simultaneously edits the feature and deletes the residual, making attribution ambiguous. For a multiple-feature intervention, explicitly specify the edited set instead of unintentionally replacing the entire activation with its reconstruction.

Start by attenuating or zeroing the coefficient on naturally active examples, then try modest increases on weakly active ones. Choose doses relative to the natural coefficient distribution at that site and report the actual vector displacement. An arbitrary large number is not a meaningful “feature on” setting. Residual preservation removes one confound; the new activation can still be off the natural data manifold.

Controls should include identity intervention, equal-norm nontarget perturbations, and other dictionary features matched as closely as possible on activation frequency and position. Matched sham interventions need the same site, token set, and dose schedule. Random directions may touch sensitive model subspaces less often, so outperforming a random-direction control alone does not establish semantic specificity.

Decoder directions are nonorthogonal. Re-encoding after moving along $d_i$ may change several coefficients. The equation specifies a vector edit, not isolation of a true independent variable. A single-token intervention, an edit at the prompt's end, and a persistent edit at every generated token are different treatments. Persistent steering cannot be reported as evidence for a one-time switch.

## 8. Paired Evaluation and Damage Controls

Compare baseline, target intervention, and matched sham outputs on identical prompts. Shared random numbers can reduce some sampling variance, but repeat across seeds. Once sequences diverge, a shared seed does not guarantee semantically matched continuations. Deterministic decoding helps initial inspection without representing all generation settings.

Let $S$ be a prespecified format score. A paired specificity contrast is:

$$
\Delta_{\text{specific}}
=\mathbb E_p\left[
(S_{\text{target}}(p)-S_{\text{base}}(p))
-(S_{\text{sham}}(p)-S_{\text{base}}(p))
\right].
$$

Also report both raw differences and guardrails for correctness, length, and general language quality. Heading counts can reward empty sections; additional code blocks may merely copy the prompt. Blind evaluators should not know intervention assignments and should check whether parameter explanations remain complete. Retain disagreements between rule-based scores and human judgments.

At a fixed prefix, also consider the log-probability contrast between prespecified formatted and ordinary-prose continuations. This reduces variation from sampling a whole answer, but match their content so that correctness and formatting do not become one contrast. The local measure cannot replace full generation: increasing the probability of a heading opening does not establish that the model can sustain the structure. Agreement between these measurements provides stronger evidence.

Report dose curves separately for negation, code, quotation, and neutral conditions. If all contexts become more documentation-like, the result supports a broad formatting bias, not correct understanding and execution of documentation instructions. If target and sham edits both damage content, investigate general perturbation effects before selecting attractive outputs.

Cluster confidence intervals by prompt or document rather than treating tokens in one answer as independent repetitions. Screening many features requires confirmation on a frozen holdout or an explicit multiple-comparison account. A missing effect can reflect inadequate power, redundant pathways, or the wrong intervention site. It does not automatically establish irrelevance.

## 9. Causal Effects and Completeness Have Limits

A controlled activation intervention identifies a behavioral effect in a fixed model at a specified site and dose. It does not automatically identify the causal effect of the abstract concept “documentation format,” because the edit may change correlated computations. Natural mediation needs more detailed pathway evidence. Results do not transfer automatically to another layer or model.

Loss of format after attenuation supports a limited necessity hypothesis under the tested conditions. Induced formatting after amplification supports a limited sufficiency hypothesis. Neither is absolute proof. Other directions may compensate for attenuation, while large amplification can force a pathway the model rarely uses naturally. Joint tests of correlated directions help, but broader edits need controls matched on total displacement.

Separate several meanings of completeness: adequate activation reconstruction, preservation of the target behavior under reconstruction replacement, coverage of relevant contexts, and explanation of most behavioral variation by named directions. Success on the first few does not establish the last. Residuals and unnamed features may perform much of the computation.

An auditable conclusion includes the readout site, dictionary width, training scale, sparsity, holdout split, counterexamples, doses, and guardrail results. The useful output is a bounded hypothesis, not a claim that the model has been fully understood. For how sequences retain information, continue with [Selective State Spaces and SSD](/en/posts/selective-state-spaces-and-ssd/). For deliberately changing a policy distribution, read [DPO: From KL Control to Preference Loss](/en/posts/dpo-from-kl-control-to-preference-loss/). These examine computation and training objectives, respectively; neither replaces causal testing of features.

## 10. References

- Elhage et al. (2022), [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html). Controlled models of sparse features, interference, and superposition.
- Bricken et al. (2023), [Towards Monosemanticity: Decomposing Language Models With Dictionary Learning](https://transformer-circuits.pub/2023/monosemantic-features/index.html). Dictionary extraction, decoder constraints, and evidence for feature interpretation.
- Templeton et al. (2024), [Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html). Scaling, feature splitting, interventions, and limits of incomplete extraction.

These sources support the methodological background and reported research phenomena. The fictional function, control groups, and scoring design here are independent instructional examples. They describe experiments to run, not model results already obtained.
