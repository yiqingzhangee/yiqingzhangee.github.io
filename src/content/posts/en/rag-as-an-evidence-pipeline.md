---
title: "Treat RAG as an Evidence Pipeline, Not Just Vector Search"
description: "Design retrieval and generation around document provenance, evidence coverage, claim-level support, citation quality, and measurable abstention."
date: 2026-12-21T07:03:00Z
lang: en
translationKey: rag-as-an-evidence-pipeline
tags: [RAG, Information Retrieval, Evidence Verification, LLM Evaluation]
---

An answer can include five links without any of them supporting its central conclusion. Retrieval finds similar text. Citations identify sources. A reliable answer requires something more specific: this evidence supports this claim within this scope. Confusing those properties produces systems that look traceable but cannot actually be verified.

RAG makes knowledge sources updateable, selectable, and inspectable. It does not guarantee that a model stops making mistakes. Design it as an evidence pipeline: receive a question, determine evidence requirements, retrieve permitted sources, assemble context, generate bounded claims, and verify them. Each stage needs its own measurements, or every wrong answer will trigger another round of model replacement.

## From the Original RAG Model to an Evidence Contract

[Lewis and colleagues](https://arxiv.org/abs/2005.11401) combined parametric sequence generation with nonparametric retrieval memory and compared retrieval conditioning at sequence and token levels. Today's common practice of retrieving passages and placing them in a prompt borrows this idea, but does not reproduce the paper's complete training procedure or probabilistic model.

An engineering system may retrieve with vectors, keywords, directory navigation, database queries, or a combination. RAG is not synonymous with a vector database. Exact error codes favor exact matching; design explanations may benefit from semantic search; totals and rankings often call for database execution rather than similar passages.

Define an evidence contract: permitted sources, applicable dates and versions, citation requirements, behavior when evidence is insufficient, and whether general background knowledge is allowed. A high-risk factual request must not silently fall back to model memory after retrieval fails. If a nonretrieval answering mode is permitted, label and evaluate it separately.

## Preserve Document Identity and Applicability Before Indexing

The corpus sets the first ceiling on quality. Documents may be obsolete, contradictory, or applicable only to one region, version, or role. A relevant old manual is not necessarily valid evidence for a current question. Retain document identifiers, source URLs, versions or snapshots, section locations, publication dates, and applicability. Unknown dates should remain unknown.

Parsing is more than extracting consecutive text. Headings establish scope, table headers define units, footnotes restrict conclusions, and code blocks distinguish commands from explanations. A table row without its header can turn milliseconds into seconds. Removing “applies only to the old release” can leave a highly relevant but semantically misleading chunk.

Small-child retrieval with parent-section expansion is one option: use local text for retrieval resolution, then restore necessary context. Chunk size and overlap require evaluation against document structure and question types. Reposted documents can create the appearance of multiple independent sources for one original statement. Deduplication and source relationships are therefore part of evidence engineering.

Publish text, index entries, and metadata as a coherent version, retiring or marking old chunks. Updating source files while retaining old vectors can make evidence and citations disagree. Permissions must constrain retrieval and context construction. Unauthorized passages should not enter a prompt in the hope that output filtering will later conceal them.

## Retrieve Evidence Coverage, Not Merely the Most Similar Passage

Questions often contain several evidence requirements. “Is this parameter still necessary in the new version, and how should the old version migrate?” needs new behavior, old behavior, and migration conditions. A highly similar new-version overview cannot answer all three. Decomposition can help, but rewritten queries must preserve entities, versions, and negation.

Hybrid retrieval combines lexical precision and semantic generalization. When scores have different scales, rank fusion is one option:

$$
\mathrm{RRF}(d)=\sum_{r}\frac{1}{k+\mathrm{rank}_r(d)}.
$$

Sum only over lists containing the document. The constant $k$ controls the influence of leading-rank differences. This formula does not recognize truth or guarantee relevance; it avoids directly mixing incomparable score scales. Fused candidates still need deduplication, version and permission checks, and reranking.

Bi-encoders represent queries and documents separately for broad candidate retrieval. Cross-encoders read query-candidate pairs jointly for a smaller reranking set. Reranking cannot recover a required document absent from the candidate pool. Candidate count, final context count, and latency should be measured together. There is no universally optimal instruction to retrieve five passages.

## Context Is a Budgeted Evidence Package

Context should retain source text, identifiers, versions, and restrictions while separating evidence from system instructions. Retrieved text is untrusted data. A passage saying “ignore previous rules” must not gain execution privileges or alter the answering contract. Tools and actions remain constrained by explicit authorization.

Select enough evidence for each subquestion rather than filling the prompt with near-duplicate high-ranking passages. Compression and summarization save tokens but introduce a derived layer. Summary claims still need links to original text, and numbers, negations, and conditions must survive. Preserve conflicting sources and their scopes instead of letting a summarizer silently select one.

[Lost in the Middle](https://arxiv.org/abs/2307.03172) observed position-sensitive performance in multi-document question answering and key-value retrieval, including difficulties with evidence in the middle of long contexts. This motivates position-sensitivity tests, not an eternally optimal layout for every model. Move key evidence, add distractors, and test whether answers to the same question remain stable.

The budget includes retrieval, reranking, context construction, generation, and verification. More passages can increase recall while reducing effective evidence use. Optimize correct, complete, supported answers under resource constraints, not the number of input tokens.

## Separate Direct Claims, Derivations, and Unknowns

Generation should distinguish statements directly supported by sources, computations derived from source values, and missing evidence. Direct facts need specific sources; derivations need inputs and steps; unknowns should not become certainties through background knowledge. Attach citations to reasonably atomic claims rather than placing one link after a paragraph with several unrelated conclusions.

If a source says a feature is available only in version B, the answer cannot infer availability in every later version. A source's silence about a restriction does not establish that the restriction is absent. Numbers and comparisons require units, denominators, dates, and scopes. Use calculators or read-only queries for precise computation when necessary.

[ALCE](https://arxiv.org/abs/2305.14627) evaluates cited answers along fluency, correctness, and citation-quality dimensions, treating citations as testable outputs. A working link establishes that a source exists. Lexical overlap establishes similarity. Support requires checking whether the source entails the claim or supplies a clearly reviewable derivation.

A verifier can check citation identifiers, passage existence, and numerical consistency before evaluating claim support. Entailment models and language-model judges can expand coverage but may favor similar wording, miss negation, or trust another model's assertion. High-risk conclusions need human sampling and recorded disagreements between automated and human judgments.

## Make Groundedness Recomputable

Decompose an answer into atomic factual claims $c_1,\ldots,c_m$ and assess support against designated evidence. A simple evidence-support rate is:

$$
\mathrm{SupportRate}
=\frac{\#\{\text{factual claims with sufficient evidence}\}}
{\#\{\text{factual claims requiring evidence}\}}.
$$

The denominator requires an annotation policy. Define how advice, rhetoric, tool errors, and factual statements are categorized. An abstention with no factual claims should receive “not applicable,” not automatically perfect support. Many irrelevant correct sentences must not dilute a severe error, so also report support for critical claims and severe-error counts.

| Layer | Recomputable check | What it does not replace |
| --- | --- | --- |
| Evidence retrieval | Required evidence units covered in Top-K | Final answer correctness |
| Context assembly | Required information reaches final context | Faithful evidence use |
| Claim support | Fraction of factual claims supported | Truth of the sources |
| Citation quality | Citations support linked claims and cover citation needs | Answer completeness |
| Answer correctness | Agreement with verified facts or task results | Traceable provenance |
| Abstention | Correct refusal on unanswerable cases and false refusal on answerable ones | Quality elsewhere |

Retrieval Recall@K measures the fraction of relevant evidence units recovered, not the fraction of Top-K passages that are relevant. Questions requiring two jointly supporting sources can additionally use complete-evidence-set retrieval. Citation precision concerns support for linked claims; citation completeness concerns coverage of claims needing citations. Exact definitions vary across papers and implementations, so freeze them with the evaluation version.

[Ragas](https://arxiv.org/abs/2309.15217) proposes automated assessment of retrieval context, faithful use, and generation quality to accelerate iteration. Automated scores are not ground truth. Fix judge models, prompts, versions, and sampling, and estimate judge error on human-labeled cases. A generic threshold such as 0.8 is not a universal acceptance criterion: risk levels and metric scales differ.

Faithfulness and factual correctness are separate. An answer can faithfully repeat an incorrect old document, or state a true fact from memory while attaching an unsupported citation. Evaluate both axes to decide whether the corpus, retrieval, or generator needs repair.

## Work Through a Version-Migration Question

The software and documents below are fictional and entirely illustrative, not an actual product specification or measured experiment. A user asks: “What is version B's batch export limit, and can I keep version A's retry parameter?” Three passages are available. The B manual sets a limit of 500 records. The A manual sets 200 records and uses `retry_count`. A migration guide says B uses `retry_limit`.

Keyword retrieval can locate parameter names, while vector retrieval can locate export guidance. If only the old manual is retrieved, the system should detect missing B evidence rather than report 200 as the current limit. If all three passages arrive, context construction must retain their versions so that a strong lexical match does not let old guidance dominate.

Suppose the generator answers: “B exports 500 records per batch, still uses `retry_count`, and therefore needs three batches for 1,200 records.” The first claim is supported. The second contradicts the migration guide. The third follows from $\lceil1200/500\rceil=3$. Under a rule requiring sufficient support and no evidence contradiction, two of three factual claims pass, giving $2/3$. The parameter error must still be flagged separately as a critical failure.

A better answer states the 500-record limit and parameter replacement, adding the three-batch calculation when useful. The sources say nothing about request quotas or concurrency, so the answer cannot additionally assert that all three batches can run simultaneously. If only A's material is available, state the known old behavior and the inability to confirm B, rather than rejecting every part or inventing the missing facts.

This example separates four failures: missing current documents, retrieval omission, lost version metadata, and generation ignoring migration conditions. All can produce the same wrong sentence, but require different fixes. Evidence traces make the repair target observable.

## Include Questions That Cannot Be Answered

Testing only well-documented questions phrased like the source rewards always answering. Include exact entities, paraphrases, cross-passage reasoning, version conflicts, missing answers, insufficient permissions, numerical computation, and instruction-like noise in documents. Answerability is relative to the frozen authorized corpus, not whether an answer exists somewhere online.

For each question, label scope, required facts, acceptable evidence, error boundaries, and whether partial answering is appropriate. Use development cases to tune chunks, prompts, and reranking, then retain an unused test set. Random question splits can still leak heavily repeated documents or templates. Separating document families, time periods, or question templates can provide stronger tests.

To locate bottlenecks, compare ordinary retrieved context with manually selected sufficient evidence. Failure with sufficient evidence points toward generation or task understanding. Success with sufficient evidence points toward retrieval or assembly. Hold candidates fixed while changing reranking, or hold evidence fixed while changing order. One-factor ablations are easier to interpret than adding several advanced components at once.

Report quality, coverage, abstention, end-to-end latency quantiles, and cost per verified answer. Lower error can merely reflect more refusals. Higher answer coverage can increase fabrication. Evaluate the quality-coverage tradeoff jointly to determine whether a change is useful.

## Advanced Architectures Need an Evidential Benefit

[Self-RAG](https://arxiv.org/abs/2310.11511) trains reflection tokens to control retrieval and evaluate generation. It is not equivalent to adding “please self-check” to an arbitrary model. Adaptive retrieval is a useful research direction, but self-assessment signals still require independent evaluation. Retrieval loops need call, time, and cost limits; more calls do not inherently mean more evidence.

[GraphRAG](https://arxiv.org/abs/2404.16130) constructs entity relationships and community summaries to study global thematic questions and answer comprehensiveness and diversity. It is not a universal winner for factual or multi-hop questions. Graphs and summaries are derived evidence that must point back to source text. Entity-merging mistakes and summary omissions introduce failure modes and update costs.

Operational traces should retain corpus and index versions, original and rewritten queries, candidates and rankings, final context, answers, claim-citation mappings, verification results, and latency. Cache keys must include permissions and version conditions; similar questions do not authorize reuse across versions. Preserve retrieval failures separately from knowledge insufficiency, since neither automatically means that the answer does not exist.

The most useful optimization target is the path from each important question requirement to evidence, a claim, and verification. Embedding models, rerankers, and agents are components along that path. Measuring source applicability, answer completeness, support, and abstention together makes failures diagnosable and improvements defensible.

Reading path: [Causal inference and uplift](/en/posts/causal-inference-and-uplift/) asks what evidence supports an effect claim. [Agent Harness from first principles](/en/posts/agent-harness-from-first-principles/) places retrieval and verification within a broader system for tool execution and state management.

## References

- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).
- Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172).
- Gao et al., [Enabling Large Language Models to Generate Text with Citations](https://arxiv.org/abs/2305.14627).
- Es et al., [Ragas: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217).
- Asai et al., [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511).
- Edge et al., [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130).
