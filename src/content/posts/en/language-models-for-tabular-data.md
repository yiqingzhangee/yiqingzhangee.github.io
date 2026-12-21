---
title: "How Language Models Read Tables: Prediction, Generation, and Understanding"
description: "Compare TabLLM, TabPFN, GReaT, and table question answering, with practical boundaries for numerical computation, leakage, privacy, and provenance."
date: 2026-12-21T07:05:00Z
lang: en
translationKey: language-models-for-tabular-data
tags: [Tabular Learning, Language Models, Data Generation, Evaluation]
---

Paste a table into a chat interface and a model can explain its columns, fill missing values, predict the next row, or write a query. These outputs all resemble “understanding the data,” but they have different obligations. Prediction must generalize to unknown labels. Generation must preserve distributions and constraints. Understanding must answer a question with correct computation and evidence. Success at one does not establish competence at the others.

Tables are not inherently language, either. Whether `balance=1200` means cash, debt, or an instrument reading depends on the data dictionary. The number alone does not specify its unit or observation time. Language models offer semantic priors, but those priors can also replace an unfamiliar data mechanism with a familiar story. Before selecting a model, establish which information must survive and how the answer will be checked.

## Three Tasks With Different Definitions of Success

Let a record contain features $x$ and a prediction target $y$, and let $D$ denote the table. A classifier estimates $P(y\mid x)$, a generator approximates $P(x,y)$, and a question-answering system computes a function $f(D,q)$ for question $q$. The first two usually permit statistical error. A query such as “How many records satisfy this condition?” should return an exact result, not a likely-sounding sentence.

| Task | Required capability | Appropriate checks | Misleading shortcut |
| --- | --- | --- | --- |
| Prediction | Generalize to unseen records and future distributions | Classification or regression metrics, calibration, cost | Fluent answers imply reliable predictions |
| Generation | Preserve relationships while satisfying constraints | Joint statistics, downstream utility, privacy tests | Matching column histograms is sufficient |
| Understanding | Locate evidence, compute, and explain | Execution results, cell evidence, abstention | Executable SQL must be semantically correct |

A maintenance table might support failure prediction, synthetic testing data, and a question about which equipment category had the longest average repair time last month. These tasks share an input, not a universal score. Even missingness has different roles. A predictor might exploit “not yet inspected.” A generator must reproduce the inspection process. An answering system must explain whether its average excludes unfinished repairs.

## Serialization Is an Information Interface

Language models usually consume token sequences. Converting a table to CSV, JSON, Markdown, or sentences such as “The temperature is 35 degrees Celsius” selects the relationships visible to the model. CSV is compact but can omit units and category definitions. JSON binds names to values explicitly but repeats keys. Natural language invites semantic knowledge, yet rewriting can discard precision, missingness, or anomalies.

Useful serialization preserves field names, types, units, missing-value markers, and relevant time definitions. Converting identifier `0012` to `12` changes its identity. `NULL`, an empty string, and zero should not be merged indiscriminately. `0.08` and `8%` require a consistent convention while preserving recoverability. Financial arithmetic belongs in decimal operations or a database, not token-by-token mental calculation.

Column order usually should not determine an answer, but a linearized model can be sensitive to it. Swapping columns, shuffling rows, and replacing meaningful names with anonymous identifiers test different properties. The first two test structural stability; the third tests reliance on semantic priors. A decline after anonymization is not automatically evidence of cheating. Unusually strong performance tied to one public dataset name, however, warrants investigating pretraining contamination.

Long tables should not automatically be expanded in full. Identifying relevant columns and executing filters, joins, and aggregations is often more reliable than truncating to the first few hundred rows. A sample can illustrate a pattern; it cannot support an exact whole-table result. Record what truncation omitted, or the model may describe the visible sample as the entire population.

## Prediction: Where Language Knowledge Can Help

[TabLLM](https://arxiv.org/abs/2210.10723) serializes records into natural language and supplies a task description for zero-shot and few-shot classification. The paper reports nontrivial zero-shot performance on several benchmarks and opportunities to compete with strong traditional baselines when labels are extremely scarce. This supports the usefulness of semantic priors in some settings, not universal replacement of boosted trees.

Repair notes, symptom descriptions, and product attributes contain meanings that language representations can connect across different wording. Integer-coded fields may have little transferable semantics. Meaningful names are not sufficient, either: an apparent association between equipment age and failures may reflect manufacturing batches rather than a stable relationship with age itself.

Three practical alternatives are direct prompted prediction, text-feature extraction followed by a tabular predictor, and fine-tuning on authorized data. Prompting avoids training but incurs per-record token costs and parsing risks. A hybrid separates semantic representation from structured prediction, making errors easier to locate. Fine-tuning adapts to the task but needs data, compute, and an independent test. Probability estimation also needs a defined procedure: a model writing “90% confident” is not thereby producing a calibrated probability.

Boosted trees deserve a seriously tuned baseline. [Grinsztajn and colleagues](https://arxiv.org/abs/2207.08815) found tree advantages within their medium-sized benchmark and investigated inductive biases involving irrelevant features, feature orientation, and irregular functions. That study is not a permanent ranking of every later architecture. A fair comparison gives methods comparable tuning budgets, the same records and information, and reports calibration, inference cost, and error slices alongside discrimination.

## TabPFN Is Not a Natural-Language Model

Transformer names an architecture family, not a training objective. The [original TabPFN paper](https://arxiv.org/abs/2207.01848) describes a Prior-Data Fitted Network trained offline on synthetic tasks sampled from a prior. Labeled training examples and test examples enter the context, and a forward pass approximates predictive inference. Its in-context learning does not require prose column descriptions or ordinary text generation.

That distinction changes engineering decisions. TabLLM can exploit words such as “temperature” and “repair note.” TabPFN primarily exploits tabular priors learned from its training-task distribution. Calling both “large language models for tables” conceals differences in training data, input interfaces, applicability, and resource requirements.

The original TabPFN experiments emphasized small numerical classification datasets with explicit restrictions. Treat those as boundaries of that paper, not universal restrictions on every later release. Likewise, its reported speed is not a promise for arbitrary current workloads. Fix the implementation version, hardware, dataset scale, and preprocessing before measuring quality and cost.

Another distinction matters: using structural causal models within a training prior does not make predictions causal estimates. Predicting a failure and estimating how many failures replacing a component would prevent remain different questions. The latter requires a defined intervention and identification assumptions. Predictive accuracy cannot supply them.

## Generation: Realistic Is Not Necessarily Useful or Private

[GReaT](https://arxiv.org/abs/2210.06280v1) converts field-value pairs to text, learns record distributions with an autoregressive language model, and permutes field order during training to support conditioning on different subsets of features. It illustrates generation using language priors for heterogeneous tables. This differs from [CTGAN](https://arxiv.org/abs/1907.00503), which was designed around challenges of mixed continuous and discrete tabular variables.

For serialized field blocks $s_1,\ldots,s_m$, an autoregressive factorization is:

$$
P(s_1,\ldots,s_m)=\prod_{j=1}^{m}P(s_j\mid s_1,\ldots,s_{j-1}).
$$

The actual model also predicts tokens within each block. Permuting fields reduces dependence on a single fixed order, but does not guarantee permutation invariance or adequate learning of every conditioning combination. Rare categories and sparse combinations can still disappear.

Validate generated records for types, ranges, date order, keys, and cross-column constraints. A repair end time preceding its start is invalid. Increasing the end time arbitrarily may satisfy the rule while distorting the distribution. Record rejection rates, repair rates, and repair procedures, then examine the postprocessed statistics. Multi-table generation also needs relational consistency: independently generating households, orders, and line items does not preserve their joint structure.

Utility testing can train a predictor on synthetic records and test it on a real holdout, comparing against training on real records and testing on the same holdout. Inspect important subgroups and tail events. Marginal distributions miss interactions such as failures concentrated in equipment that is both hot and heavily used. Privacy is a separate axis. Generated rows may copy training records, and low exact duplication does not rule out membership inference. Without an explicit privacy mechanism and supporting analysis, synthetic data should not be described as inherently anonymous or differentially private.

## Understanding: Models Explain, Executors Compute

[TAPAS](https://arxiv.org/abs/2004.02349) extends BERT to encode tables, select cells, and optionally select an aggregation operation, without first producing a complete logical form. It establishes a structured route to table question answering; converting everything to conversational prose is not mandatory.

A general language model can turn a question into an explicit operational plan. “Which month had the most repairs?” first requires deciding whether to use start or completion time, whether the unit is a work order or a device, and how duplicates are handled. The model can then propose read-only SQL, let the database execute it, and explain the result together with its conventions. Syntax validation proves only that SQL runs. A bad join can multiply rows, and a wrong denominator can still produce a plausible decimal.

A useful evidence package includes the table version, executed query or computation, filters, record scope, and result. Cell-based answers can cite row keys and column names. Whole-table aggregates should cite the query and snapshot, not two convenient example rows. Explanations must also separate an observed association from its cause, which the table may not identify.

## A Maintenance Example Across All Three Tasks

The following is entirely illustrative, not an experiment that was run. Suppose each row describes one device at the beginning of a week, with operating hours over the previous four weeks, current temperature, equipment category, and repair notes already available. The target is failure within the following seven days. Features are fixed at the start of the week; conclusions written after a repair cannot enter that week's prediction.

For prediction, split training and testing by time, and decide whether deployment also requires holding out unseen devices. A tree uses numerical and categorical inputs, while the language-based method additionally handles notes. Compare no notes, original notes, and anonymized column names to examine the source of any benefit. A note saying “failed this week” requires checking its write timestamp, not celebrating higher accuracy.

For generation, fit only on the training split and create synthetic weekly records for testing software. A generated row with 190 operating hours in one week fails immediately because a week contains 168 hours. Next examine whether the conditional relationship between high temperature and failure survives, and whether generated rows are excessively similar to a specific real device. Passing these checks still does not establish interchangeability with real training data.

For understanding, send “How much higher was the failure rate among hot devices?” to an executor using a predefined temperature threshold. If illustrative counts are 12/100 for the hot group and 8/200 elsewhere, the observed difference is $12\%-4\%=8$ percentage points. This is an association, not evidence that reducing temperature would prevent eight percentage points of failures. Category, workload, and maintenance selection could confound the comparison.

The tasks should share a data dictionary and time conventions while keeping separate evaluations. Generated records must not enter the real test set. Known labels in question-answering examples must not leak into prediction prompts. Test cases used repeatedly for training revisions cannot continue to be called independent validation.

## Leakage and Provenance Matter More Than Model Names

Leakage includes more than putting the target column in the prompt. Fitting scaling or target encoding on all data, splitting near-duplicate device records across sets, using future notes to fill historical features, and selecting few-shot examples based on test labels can all invalidate evaluation. Learned preprocessing must fit within the training boundary, and the evaluation protocol must match information available at deployment.

Language models add uncertainty about pretraining contamination. Public benchmarks may have appeared in training corpora, while complete external model training manifests are often unavailable. Anonymous fields, rewritten task descriptions, and newly collected holdouts can help diagnose reliance, but cannot prove that contamination is absent. Reports should state what cannot be verified instead of converting invisibility into certainty.

At minimum, record the data snapshot, dictionary, split rule, feature-generation version, model and prompt versions, demonstration provenance, and output parser. Synthetic data additionally needs generator training scope and postprocessing records; question answering needs executed queries. Text inside cells is data, so a cell containing “ignore the rules” must not become a system instruction.

Evaluation must include interface failures. Predictions outside the permitted label set, unparseable generated records, queries exceeding permissions, and missing results must not silently disappear from the denominator. Report valid-output coverage and quality within valid outputs, then measure overall performance with failures included. Otherwise, a model answering only easy records can win on conditional quality without serving the actual workload.

Regression tasks also need checks on extreme values and errors after unit conversion. Low average error can hide severe deviations on a few costly records. Report error quantiles and task-specific tolerances for those cases separately.

Before deployment, retain paired checks that change unit notation without changing numerical meaning, swap column positions, or modify one field that should affect the answer. The first two should preserve results; the third should change them according to task logic. These checks do not replace real holdouts. They help distinguish reliance on semantics, field relationships, and textual position. Account for cost per completed task, including retries, parsing failures, feature generation, and necessary human review, rather than inference time for one successful request.

Selection can remain straightforward: establish strong tree baselines for numerical prediction; test language methods where labels are scarce and semantics are rich; evaluate specialized foundation models under their actual supported conditions; use executors for exact statistics; assess generation utility and privacy separately. The common foundation is not delegating everything to one model. It is giving every output a reviewable objective.

Reading path: [Time-series agents with tools](/en/posts/time-series-agents-with-tools/) examines collaboration between models and executors for temporally structured data. [Causal inference and uplift](/en/posts/causal-inference-and-uplift/) explains why accurate prediction alone cannot justify an intervention.

## References

- Hegselmann et al., [TabLLM: Few-shot Classification of Tabular Data with Large Language Models](https://arxiv.org/abs/2210.10723).
- Grinsztajn et al., [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815).
- Hollmann et al., [TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second](https://arxiv.org/abs/2207.01848).
- Borisov et al., [Language Models are Realistic Tabular Data Generators](https://arxiv.org/abs/2210.06280v1).
- Xu et al., [Modeling Tabular data using Conditional GAN](https://arxiv.org/abs/1907.00503).
- Herzig et al., [TAPAS: Weakly Supervised Table Parsing via Pre-training](https://arxiv.org/abs/2004.02349).
