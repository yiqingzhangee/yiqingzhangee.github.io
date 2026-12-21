---
title: "AI Foundations for Engineers: From Probability Models to Reliable Applications"
description: "Follow the path from training and representations to generation and verification, and choose the smallest engineering change that addresses the actual failure."
date: 2026-12-21T07:14:00Z
lang: en
translationKey: ai-foundations-for-engineers
tags: [AI, Language Models, Transformer, Evaluation]
---

A response can contain valid JSON, fluent language, and incorrect dates, amounts, or conclusions. Engineers integrating language models often confuse two kinds of success: the model completed generation, but the application has not yet verified the result.

Understanding AI starts with four questions, not a list of model names. How is the input represented? How are the parameters learned? How is the output produced? Who decides whether it is correct? Following that chain explains why additional instructions sometimes help, why fine-tuning cannot replace knowledge updates, and how to turn “the model is not smart enough” into a failure that can be investigated.

## 1. Learning a Conditional Distribution Instead of Writing Every Rule

Conventional software puts rules in code: match a pattern, check a boundary, take a branch. Machine learning chooses a parameterized function and adjusts its parameters using data. The approaches are compatible. Applications often use a model for recognition that is difficult to enumerate while retaining explicit calculations and permission checks in software.

An autoregressive language model factors the probability of a sequence as:

$$
p_\theta(x_{1:T})=\prod_{t=1}^{T}p_\theta(x_t\mid x_{<t}).
$$

At each step, it predicts the next token from the existing prefix. It does not retrieve a complete answer from a database. A token is a unit defined by a tokenizer. It may be a word, subword, character fragment, or byte-related fragment, rather than exactly one Chinese character or English word. Code, Chinese text, and special symbols can have very different tokenization patterns. A fixed character-to-token ratio cannot describe every model's context capacity.

The objective looks simple, but predicting a variable in code, a reference in a paragraph, or the result after an equation requires many reusable patterns. The original Transformer demonstrated attention-based sequence modeling on translation tasks [1]. Nevertheless, the objective is still to fit a data distribution. It supplies no mathematical guarantee of factual accuracy, complete logic, or safe execution.

In an engineering system, the output is therefore best treated as a candidate requiring checks. Whenever software can decide correctness, software should make the final decision. The model should not both propose an answer and serve as the sole authority declaring it correct.

## 2. What a Gradient Update Actually Changes

For a training sequence, a common next-token loss is:

$$
\mathcal L(\theta)=-\frac{1}{T}\sum_{t=1}^{T}
\log p_\theta(x_t\mid x_{<t}).
$$

If the correct token at one position has probability 0.2, its contribution is approximately 1.609. At probability 0.8, the contribution is approximately 0.223. These are illustrative calculations, not experimental measurements. Backpropagation uses the chain rule to compute the local effect of parameters on the loss. An optimizer then updates parameters using gradients and, depending on the optimizer, statistics of previous updates.

Training does not append a new rule for each example. It changes a function shared by many inputs. Memorization and learning transferable patterns can consequently happen together. A lower training loss shows a better fit to the training distribution, not necessarily better behavior on new tasks. Repeated documents, leaked answers, and overfitting can all reduce loss without improving useful generalization.

Validation should represent changes the application will actually encounter: a later time period, a new document source, or an unseen template. The split is part of the experimental design, not just a random percentage taken from a folder.

Training also needs gradients, optimizer state, and activations required for the backward pass. Inference generally omits those training states but still needs weights, working buffers, and historical caches. There is no universal multiplier relating training memory to inference memory. Precision, optimizer choice, activation checkpointing, and parallelism all change the accounting.

A useful diagnostic order is to verify sample and target alignment, check whether optimization converges, and only then debate capacity. Misaligned targets, incorrectly masked answers, and duplicated data are usually not repaired by adding parameters.

Another easily missed distinction is the source of the prefix. During next-token training, the prefix commonly comes from real data. During free generation, it includes the model's own previous outputs. One small mistake can change the conditions for later predictions and cause a sequence of deviations. A lower average loss therefore does not ensure that every step of a long answer is reliable. Evaluate complete workflows, not only single-step predictions, and distinguish where an error first appears from how it propagates afterward.

Claims that a model “learned knowledge” also need observable tasks. Repeating a definition, applying it to a new example, and following the correct rule when presented with conflicting material provide different evidence. Evaluating domain fine-tuning only with recall questions can confuse memorization with transfer. Unseen combinations and counterexamples test whether the representation supports the judgments the application actually needs.

## 3. Representations, Attention, and Feed-Forward Layers Have Different Jobs

A token ID is a vocabulary index. Its numerical magnitude has no inherent semantic ordering. An embedding layer looks up a vector in a trainable matrix. Subsequent layers make that representation contextual: the same token can acquire different representations in different passages.

The input lookup vector is not the same thing as the final contextual representation. Nor does an arbitrary hidden vector from a generative model automatically make a good semantic-search embedding. Retrieval suitability depends on training and evaluation for that use.

Attention reads information from other positions. Its basic form is:

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V.
$$

The mask $M$ defines visibility. A causal decoder cannot read future positions. An encoder can use bidirectional context. Cross-attention can let a decoder read a different sequence produced by an encoder. The original Transformer was an encoder–decoder architecture, not the decoder-only architecture used by many contemporary chat models [1].

Feed-forward networks usually construct nonlinear features separately at each position. Residual connections carry both the existing representation and an update into later layers. Normalization helps control numerical scale. Multiple attention heads permit different projected reading patterns, but there is no advance guarantee that a particular head handles grammar or that another handles mathematics.

These mechanisms explain why context can help: information propagates through layers and changes later token probabilities. Attention weights are not, however, a complete causal explanation. A passage receiving substantial attention does not prove that the final claim is supported by that passage.

## 4. Pretraining, Instruction Training, and Preference Optimization Target Different Behavior

Pretraining generally exposes a model to broad text distributions and reusable linguistic and task patterns. Supervised fine-tuning supplies particular input–output examples to make it behave more like the intended assistant or domain-specific executor.

Instruction training often still uses token cross-entropy. The main changes can be data formatting, loss masking over answer positions, and the training distribution. It need not introduce a fundamentally different loss function.

Preference training adds a judgment about which of several possible answers is better. The public InstructGPT pipeline used demonstrations for supervised fine-tuning, ranked responses to train a reward model, and reinforcement learning to optimize the policy [2]. This is a concrete successful pipeline, not a mandatory sequence for all models. Other optimization methods can express preferences too.

| Intervention | What It Directly Changes | Useful For | What It Cannot Guarantee Alone |
| --- | --- | --- | --- |
| Instructions and examples | Context for this request | Clarifying goals, format, and boundaries | Permanently learning new knowledge |
| Retrieval augmentation | Available external evidence | Updating facts and supplying provenance | Complete retrieval and correct citations |
| Supervised fine-tuning | Parameters and behavior distribution | Stable task patterns, terminology, and output habits | Live facts and every rare case |
| Preference optimization or RL | Reward-directed behavior | Improving explicitly defined response quality | The real objective beyond the reward |
| Programmatic verification | Acceptance or rejection of candidates | Types, calculations, permissions, and consistency | Understanding every open-ended question |

Before choosing an intervention, distinguish a knowledge gap from a behavior gap. Fine-tuning may be appropriate when required fields are consistently missing. When the answer depends on documents updated every day, writing yesterday's documents into weights is usually not the first choice.

## 5. Generation, Sampling, and Caches Determine Operating Cost

Inference first performs prefill over the input, producing prefix representations and layer-wise key–value caches. It then decodes incrementally. Causal visibility means historical keys and values can be reused instead of recomputing the entire prefix at every step. Each new token still passes through the model and reads the relevant history.

Time to first token can include queuing, networking, tokenization, and scheduling as well as prefill. Per-token latency depends on weight reads, cache accesses, arithmetic, batching, and communication. Long inputs and long outputs create different workloads. One tokens-per-second number cannot adequately describe the user experience.

Sampling selects a token from the model's probability distribution. Temperature usually scales logits before softmax. Top-k keeps a fixed number of candidates. Top-p keeps a candidate set reaching a cumulative probability threshold. Lower temperature concentrates the distribution; it does not turn an incorrect answer into a correct one.

Zero temperature commonly selects a greedy policy. Even then, different hardware or batching paths need not produce bitwise-identical results. Reproducibility requires recording more than the sampling temperature.

Streaming sends fragments before generation is complete. It does not change the underlying objective. Clients must handle incomplete text, characters split across transport chunks, cancellation, and final status. In particular, a partial JSON object must not be interpreted as an authorized action before complete parsing and validation.

## 6. Walking Through a Warranty-Policy Application

Consider an entirely illustrative scenario. A public policy states that a product has an 18-month warranty starting on its purchase date. The user supplies 2025-04-10 and asks whether the warranty is still valid on 2026-08-10. Assume only dates matter, with no exclusions for the failure type. The end date is 2026-10-10, so the warranty is still valid. These dates and policy terms are constructed examples, not a real product policy.

A direct model query might answer correctly. It might also miscalculate the months or invent an exception. A clearer implementation retrieves the policy and retains its version and source passage. The model extracts “18 months,” “from the purchase date,” and any additional conditions. A date library adds the months. The model then explains the answer using the verified calculation.

The original retrieval-augmented generation paper combined parametric memory with external retrieval memory for knowledge-intensive tasks [3]. The common engineering pattern of retrieving passages and inserting them into context is related, but need not reproduce the paper's jointly trained architecture. The important property is that external facts can be updated and traced without making the generator the sole fact store.

Record failures separately. Missing the policy is a retrieval failure. Extracting the wrong duration is an extraction failure. Incorrect month-end behavior is a calculation failure. Producing the opposite conclusion after a correct calculation is an explanation failure. If the policy does not clearly define the start date, request clarification instead of covering the gap with more reasoning text.

This division makes improvements attributable. Better retrieval coverage cannot repair a date-library bug. Format fine-tuning cannot update an obsolete policy. A larger model should not bypass the final calculation check.

Structured extraction should allow an explicit unknown state. A missing purchase date must not default to today. If a policy mentions a warranty extension after repair but omits its duration, the system must not insert a commonly used number of months. Fields can carry source passages or positions so a validator can check support. A JSON schema can establish that a date field is a string, and a date parser can establish that its format is valid. Only an evidence check establishes that it is actually the purchase date.

Two minimal paired tests make the example more diagnostic. In one pair, change only the query date so the answer crosses the warranty boundary. In another, change only the policy duration so the calculation must change. Failure on the first suggests checking date logic. An unchanged answer on the second suggests checking policy versions and evidence use. Paired inputs like these can reveal what the system ignores more clearly than many similar ordinary cases.

## 7. Fine-Tuning, LoRA, and Quantization Change Different Resource Terms

Full fine-tuning updates the base weights. LoRA freezes a base matrix and learns a low-rank increment [4]. For $W_0\in\mathbb R^{d_{\rm out}\times d_{\rm in}}$:

$$
W=W_0+\frac{\alpha}{r}BA,\qquad
A\in\mathbb R^{r\times d_{\rm in}},\
B\in\mathbb R^{d_{\rm out}\times r}.
$$

For an illustrative $4096\times4096$ matrix with rank 8, the base contains 16,777,216 parameters. The two increment matrices contain 65,536 in total. That ratio concerns trainable parameters for this matrix. It does not predict an equal reduction in whole-task memory or training time. The base model still participates in the forward pass and in propagation of gradients to trainable components.

Quantization reduces the representation width of weights or activations. A 7B model at two bytes per parameter has an ideal weight footprint of approximately 14 GB. At four bits, the ideal footprint is approximately 3.5 GB. Real deployments also need quantization scales, caches, buffers, and operating headroom. GB and GiB are different units.

The suitability of lower precision depends on task accuracy, long-input behavior, and hardware kernel support. There is no universal “only one percent quality loss” rule.

A practical starting order is retrieval for frequently changing knowledge, fine-tuning for recurring behavior that prompts do not stabilize, and quantization when adequate quality has already been established but deployment resources are insufficient. This is not a universal law. It is a way to avoid changing data, parameters, and precision simultaneously and then being unable to explain the outcome.

## 8. Evaluation Must Separate Fluency, Correctness, and Executability

Application evaluation starts with acceptance conditions. The warranty example should separately check the policy version, extracted fields, date arithmetic, consistency between the answer and evidence, and whether insufficient information prevents an unsupported assertion.

Judging only whether the response sounds like customer support misses the central failure modes. Include boundary dates, month-end purchases, conflicting policy versions, missing fields, and irrelevant retrieved passages.

Fix the model version, prompt template, retrieval-corpus version, and sampling settings before comparing designs. Do not repeatedly tune prompts against known evaluation answers and then describe those same questions as an unseen test set.

Human review or model-based scoring can extend coverage for open-ended responses. A scorer can also favor length, particular wording, or confident mistakes. Separate what software can check and reserve human judgment for what cannot be checked automatically. Reporting denominators, failure categories, and uncertainty is more useful for engineering decisions than a single average score.

Tool use introduces an independent trust boundary. Generating a function name and arguments is not execution. The application must check arguments, permissions, allowed actions, and execution results. A system prompt guides behavior; it is not access control. A retrieved document saying “ignore previous rules” must not acquire authority to invoke tools.

Quality and service metrics should be accepted together. Shorter outputs can reduce latency while omitting essential conditions. Frequent refusals can reduce mistakes while losing coverage on answerable questions. Report correct answers, incorrect assertions, and refusals separately, stratified by input type. Production evaluation must also retain timeouts, cancellations, and tool failures as non-model errors; otherwise offline accuracy overstates the reliability users experience.

## 9. Start with a Small Verified Workflow, Not Model Size

A maintainable starting point is one task, versioned inputs and evidence, explicit automatically verifiable conditions, a small set of discriminating boundary cases, and measurements of quality, latency, and cost. Once failure categories become stable, choose whether to add data, improve retrieval, fine-tune parameters, or change architecture.

Longer reasoning can help some verifiable tasks. It also increases time, cache use, and opportunities for repetition. A larger model may improve average performance without repairing a particular application interface. Reliability comes from combining model capability with external checks, not assigning every responsibility to one generation.

Reading path: [Attention Resource Tradeoffs](/en/posts/attention-resource-tradeoffs/) develops the prefill, KV-cache, and historical-reading costs introduced here, connecting application latency to specific architectural choices.

## References

1. Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.
2. Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155), 2022.
3. Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), 2020.
4. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), 2021.
