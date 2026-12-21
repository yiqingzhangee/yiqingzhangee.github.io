---
title: "Rubrics: Turning Open-Ended Evaluation into Auditable Training Signals"
description: "Connect atomic criteria, reward aggregation, judge calibration, and evolving rubrics without confusing model judgments with verifiable outcomes."
date: 2026-12-21T07:09:00Z
lang: en
translationKey: rubrics-for-evaluation-and-training
tags: [Model Evaluation, Rubrics, Reward Modeling, Post-Training, Agents]
---

A technical report can cite many sources without supporting its recommendation. Another can be short but identify the decisive constraints and risks. A judge assigning an overall quality score of eight gives little explanation of that difference and little guidance for training the next model.

A rubric is a task-specific set of evaluation criteria. It decomposes broad quality judgments into inspectable claims: what must be satisfied, what evidence establishes satisfaction, what should incur a penalty, and what cannot be compensated by better style. Its value is not a longer grading prompt. It is the ability to audit the standard, the judgment, and the reward calculation separately.

## 1. Separate Standards, Judges, and Optimizers

A rubric system has at least three layers. The standard might say that a recommendation must account for a given resource constraint. A judge determines whether the answer meets it. An aggregator converts multiple judgments into a score. Only when that score is used for reinforcement learning does a policy optimizer enter the system.

These layers can change independently. The same standard can be checked by a person, a program, or a language model. The same criterion results can be combined with a weighted sum, a threshold, or a worst-item rule. The resulting reward can support reranking, data filtering, or different RL algorithms. A rubric is neither an alternative to GRPO nor a verifier that automatically guarantees correctness.

ResearchRubrics organizes research tasks and expert criteria into an evaluation benchmark. Rubrics as Rewards connects criterion feedback to online policy training. OpenRubrics studies scalable generation of criteria for reward modeling. Their emphasis is, respectively, evaluation infrastructure, training feedback, and data construction.[1][2][3]

Declare the intended use first. Diagnostic rubrics can retain many explanatory items. Training rewards additionally need discrimination, manageable cost, and stable scales. Converting an attractive evaluation report directly into a reward interface tends to overlook those requirements.

## 2. Verifiable Rewards and Rubric Judgments Are Different Evidence

Programmatically checkable conditions include parseability, keyword occurrence, agreement with a known answer, and passing specified code tests. Each has an explicit checking procedure. That procedure can still contain parsing weaknesses, insufficient coverage, or a mismatch with the real task.

Whether an argument is sufficient, a limitation is adequately explained, or a citation supports a conclusion usually requires semantic judgment. A language model can return a binary result under a rubric, but binary output does not turn the judgment into objective truth. The accurate statement is “the judge marked this criterion satisfied,” not “a program proved the answer correct.”

IFEval deliberately uses automatically checkable instruction constraints to reduce subjective evaluation uncertainty. Word counts and formatting still do not measure complete answer quality.[4] Rubrics as Rewards formally includes a single verifiable condition as a special case, but extending to multiple semantic criteria makes reliability depend on rubric quality and judge capability.[2]

| Feedback type | Basis | Useful for | Does not establish |
| --- | --- | --- | --- |
| Format checker | Explicit syntax or counting rules | JSON, length, fields | Factual correctness |
| Outcome verification | Known answers or executable tests | Mathematical results, specified functionality | Every reasoning step or all possible behavior |
| Human rubric | Expert judgment under criteria and evidence | Complex semantics and high-risk boundaries | Absence of disagreement or unlimited scalability |
| Model rubric judge | Criterion-conditioned model judgment | Large-scale semantic evaluation and screening | Unbiased or inherently reliable decisions |

A practical system mixes these approaches: programs check what they can, models assess semantic requirements, and people review uncertain or high-risk cases. Preserve the provenance of each result rather than losing the evidence type inside one scalar.

## 3. Atomic Criteria Need Observable Success and Failure

“Comprehensive, accurate, and clear” is not three executable checks. It does not specify the required coverage or which errors cause failure. A useful criterion has one principal judgment, applicability conditions, and evidence requirements.

For example, replace “adequate comparison” with “explain separately how both candidate designs relate to the stated memory limit, and identify at least one uncertain cost.” This does not dictate the recommendation. It requires the comparison to address the actual constraint. Different conclusions can both qualify. A standard that accepts only one wording turns evaluation into reproduction of a reference answer.

Atomicity does not mean maximum fragmentation. An item combining correctness, length, and tone hides the reason for failure. Ten items repeating “sufficient citations” reward the same property repeatedly. Criteria should cover distinct error modes, not merely increase checklist length.

Handle non-applicability and insufficient evidence explicitly. A task that does not request deployment planning should not lose points for missing migration steps. A judge unable to access a cited source must not pretend to verify it. The protocol must specify whether this becomes an unknown result, a review case, or an invalid evaluation.

Check factual premises inside the rubric itself. An incorrect criterion can penalize every correct answer. Standards need sources, versions, scope, and reasons for revision. Rubrics as Rewards identifies expert grounding, coverage, importance, and self-contained evaluation as core desiderata for rubric generation.[2, Section 3]

## 4. A Design-Report Example Shows Why Aggregation Changes the Goal

The following is an invented teaching scenario, not a real report or experiment. The task asks for a comparison of designs A and B, a recommendation under a supplied budget, and traceable references. Define four criteria:

| Criterion | Satisfaction condition | Weight |
| --- | --- | ---: |
| Constraint coverage | Check both designs against the budget | 3 |
| Evidence support | Source key facts and keep conclusions within the evidence | 2 |
| Boundary disclosure | Separate facts, assumptions, and unmeasured quantities | 2 |
| Organization | Make the comparison and recommendation easy to locate | 1 |

Let $c_j(x,y)\in\{0,1\}$ represent each judgment. With positive weights, a normalized sum is

$$
R_{\mathrm{sum}}(x,y)=
\frac{\sum_jw_jc_j(x,y)}{\sum_jw_j}.
$$

Suppose response A receives $(1,0,1,1)$ and scores $6/8=0.75$, while response B receives $(1,1,1,0)$ and scores $7/8=0.875$. The scalar ranks B above A. The vectors explain that A lacks evidence support while B has an organizational problem. Saving only the scalar loses this diagnostic distinction.

If fabricating key facts is unacceptable, establish a hard gate rather than a finite weight. For example, let $H$ indicate satisfaction of that condition and use $H R_{\mathrm{sum}}$, retaining the gate-failure reason. If A contains a critical fabrication, its reward is zero. Layout and careful caveat language cannot compensate.

Gates can make feedback sparse. If an early policy fails almost everywhere, retain criterion-level diagnosis or stage basic capability learning. Do not quietly relax the gate until the risk requirement disappears. All-or-nothing products, average satisfaction, and gated weighted sums optimize different behavior; they are not interchangeable implementation details.

Negative penalty weights also require a different specification. The positive-weight normalization above cannot be reused mechanically. Define score ranges, penalty caps, and cross-task scaling, or a few negative items may distort the reward and obscure group-relative comparisons.

## 5. Generating Rubrics Must Not Become Rationalizing a Preferred Answer

A straightforward approach gives the generator only the task, extracts explicit constraints, and asks experts to add implicit requirements. Standards can be fixed before candidate answers are seen, reducing attachment to a particular answer style. The drawback is that the generator may miss the task's real discriminating difficulty.

OpenRubrics uses preferred and rejected responses to elicit hard rules and broader principles, then filters noisy rubrics through preference-label consistency.[3] Contrast can reveal important differences. It can also rationalize an existing winner. If the preferred answer is longer, the generator may promote sufficient length even when the decisive difference was factual correctness.

Generating criteria and checking that they choose the original winner on the same pair demonstrates local consistency, not transfer. New answers, different model sources, and expert judgments must test whether the rule handles short correct answers, long incorrect answers, and paraphrases that still satisfy the requirement.

Deduplicate the criterion library and inspect correlations. Highly correlated items can reward the same signal twice. An item that almost always passes offers little discrimination. An item that every model fails requires investigation: is the task difficult, or is the standard unworkable? Review individual failures rather than count generated criteria.

Record relationships among training rubrics, reference answers, and test sets. A generator exposed to test answers can compromise later claims of independent evaluation. Using reference answers to construct training criteria does not authorize feeding frozen test answers to the policy or reward-generation process.

## 6. Judges Need Calibration and Adversarial Checks

A judge should report satisfaction, failure, or unknown for each criterion and identify supporting passages in the answer. Evidence excerpts make review possible, but do not establish correctness. The judge can select an irrelevant passage or mistake the answer's own assertion for external evidence.

A calibration set needs human-labeled positive, negative, and borderline examples. Minimal edits are especially useful: remove one supporting fact, alter one number, or replace one conclusion, then check whether the relevant criterion changes while unrelated judgments remain stable. This reveals whether the judge responds to content or to length and wording.

For pairwise grading, reverse answer order, hide model identities, and control format and length differences. For single-answer grading, test criterion order, repeated calls, and disagreement among judges. Majority voting is not a universal solution because related models can share blind spots.

Report per-criterion accuracy, false positives, false negatives, human agreement, and unknown rates rather than only overall correlation. With imbalanced classes, always marking satisfaction can achieve high accuracy, so inspect confusion matrices. A confidence statement generated by the judge is not a calibrated error probability.

Also test attempts by the evaluated answer to control the judge, such as instructions to ignore the rubric and award full marks. Answers and retrieved sources are evaluation data, not instructions. Structured boundaries, least privilege, and attack examples help, but do not guarantee elimination of prompt injection.

## 7. Training Makes the Policy Actively Exploit Scoring Errors

In offline evaluation, the judge observes a fixed model. In RL, the policy increasingly concentrates on outputs the judge rewards. A rare grading mistake can become a persistent shortcut. Reward validity must therefore hold in the high-score region, not merely correlate with quality on average examples.

Rubrics as Rewards compares explicit aggregation with judge-driven implicit aggregation in medical and science tasks, using GRPO for policy updates.[2] Explicit aggregation makes individual contributions inspectable. Implicit aggregation allows holistic tradeoffs but reintroduces a less transparent scalar judgment. Public results support benefits within specific tasks and settings, not universal reliability across open-ended work.

When multiple responses to one question are scored and normalized, GRPO receives relative advantages. A criterion failed by every response may contribute no relative signal. Tiny judge differences may be amplified by a small group standard deviation. Preserve absolute rewards, criterion vectors, normalized advantages, and judge versions together.

A response-level reward does not automatically solve token-level credit assignment. A passage associated with criterion satisfaction is not necessarily the causal source of success. Projecting relevance scores onto tokens introduces additional assumptions and requires evaluation of its own. Making response-level feedback reliable first usually makes failures easier to diagnose.

Cost is part of the objective. With $P$ prompts, $G$ rollouts per prompt, and $C$ criteria per response, the system produces about $PGC$ logical judgments. Batching can reduce request count but does not eliminate reading long answers or reasoning over each criterion. Budget generation, judging, human review, and policy updates together, not just GPU optimization steps.

## 8. Evolving Rubrics Must Stay Separate from Frozen Evaluation

Long-form research can uncover sources not anticipated by a static rubric. DR Tulu's RLER evolves criteria using searched information and response contrasts to make feedback more discriminative.[5] This supports dynamic training standards, not the claim that more frequent changes are always better.

Changing standards makes historical scores less directly comparable. A model's score can rise because it improved or because the new rubric is easier. Record added, removed, and retained items, their evidence, revision reasons, and effective versions. Regrade a fixed set of answers under both versions to separate model changes from measurement changes.

The most dangerous loop has one model generate an answer, summarize the standard, explain why it passes, and treat that explanation as its training reward. Multiple models do not necessarily provide independence, especially when they share data and stylistic preferences. Experts, programmatic checks, and frozen tests provide constraints from different sources.

Training rubrics can evolve while final evaluation retains standards and examples excluded from those updates. If evaluation errors genuinely require correction, explain the revision and regrade comparable models. Do not change the measuring instrument only for the newest model. Adaptive feedback and independent measurement serve different purposes and need separate reporting.

## 9. Establish Reviewable Evaluation Before Deciding to Train

A minimal workflow starts with one task family, a few expert-defined discriminative criteria, positive and negative examples, and an explicit unknown policy. Combine programmatic and model judging, then inspect errors on a human calibration set. Only then decide whether the score is suitable for reranking, data filtering, or RL.

Before deployment, freeze task samples, scorer versions, aggregation rules, and stopping conditions. Compare overall preference scoring, criterion-based scoring, and independent evaluation grounded in human review. If training is added, control the starting model, rollout count, and total budget. Beyond mean scores, inspect critical-gate failures, actual citation support, cross-task transfer, and behavior under attacks on the judge.

High-scoring answers that humans consider failures are especially valuable. They reveal reward weaknesses better than low-scoring examples. If training scores rise while independent quality falls, pause optimization and revise the reward rather than increase training intensity. Changes to standards require renewed verification; a proposed correction is not an experimental result.

No evaluation or training experiments were run for this article. Rubrics can make open-ended quality judgments more specific, reviewable, and useful for learning. They should not hide uncertainty inside binary labels. Verifiable conditions, semantic judgments, and risk gates jointly form feedback, but independent evidence is still required to establish that the feedback serves the real task.

Reading path: [From Supervised Learning to GRPO](/en/posts/reinforcement-learning-to-grpo/) explains how rewards update a policy. [Evidence for Recursive Improvement](/en/posts/recursive-improvement-evidence/) asks how to establish that a self-modified system really improved. Rubrics suggest a direction; frozen, independent evaluation determines whether that direction is sound.

## References

1. Sharma et al. [ResearchRubrics: A Benchmark of Prompts and Rubrics For Evaluating Deep Research Agents](https://arxiv.org/abs/2511.07685). 2025. Expert criteria and research evaluation protocols.
2. Gunjal et al. [Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains](https://arxiv.org/html/2507.17746v2). 2025. Criterion generation, explicit and implicit aggregation, and online training.
3. Liu et al. [OpenRubrics: Towards Scalable Synthetic Rubric Generation for Reward Modeling and LLM Alignment](https://arxiv.org/html/2510.07743v3). First released in 2025; this article uses v3 for contrastive generation and consistency filtering.
4. Zhou et al. [Instruction-Following Evaluation for Large Language Models](https://arxiv.org/abs/2311.07911). 2023. Automatically checkable instruction constraints.
5. Shao et al. [DR Tulu: Reinforcement Learning with Evolving Rubrics for Deep Research](https://arxiv.org/abs/2511.19399). First released in 2025. Evolving criteria for research-agent training.
