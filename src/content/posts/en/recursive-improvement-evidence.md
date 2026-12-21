---
title: "Recursive Self-Improvement: Evidence That a System Gets Better at Improving"
description: "Separate better artifacts from better update processes, and design independent tests, budget controls, and recovery for self-improving agents."
date: 2026-12-21T07:08:00Z
lang: en
translationKey: recursive-improvement-evidence
tags: [Self-Improvement, Agents, Evaluation, Program Search]
---

A coding agent changes its prompt ten times and eventually fixes more problems. That may be useful optimization. It does not yet establish that the agent has become better at improving itself. Perhaps it simply made more attempts, remembered evaluation questions, or found a prompt suited to one repository. The distinctive question in recursive self-improvement is whether an improvement changes the **ability to produce the next improvement**. Answering it requires examining the artifact, the state retained between rounds, and the subsequent update process.

This article treats recursion as a dependency structure and improvement as an outcome requiring independent evidence. Either can exist without the other. The engineering goal is not to predict unlimited growth, but to build a loop that can be reproduced, challenged, and recovered when it fails.

## 1. Define What “Self” and “Improvement” Mean

The system's “self” need not be its foundation-model weights. It can include prompts, retrieved memory, tool implementations, candidate-selection code, and execution workflows. An agent with frozen weights can change its behavior by modifying these states. Conversely, updating model parameters need not improve the process responsible for training them.

STaR generates reasoning traces, filters them using answers, and fine-tunes on retained traces. This creates a return path from model outputs through training data to model behavior. Correct answers and a small set of rationale demonstrations remain external information, however; describing it as spontaneous learning without supervision would be misleading [1]. Reflexion instead stores linguistic feedback in episodic memory for subsequent trials, without updating language-model weights [2]. Both mechanisms can be useful, but they inherit different objects.

| Operation | State retained across a boundary | Directly testable outcome | What does not follow |
| --- | --- | --- | --- |
| Repeated revision of one answer | Possibly none | A better answer this time | A stronger system on the next question |
| Reflection and memory accumulation | Experience and failure conditions | Reuse and regression on later tasks | A better memory manager |
| Training on generated data | Data or parameters | Independent performance of the frozen model | A better training algorithm |
| Tool and workflow search | Executable programs | Workflow quality and cost | A more effective search process |
| Improver self-modification | Proposal or selection mechanisms | Successor quality from matched starts | Unlimited or reliably accelerating progress |

Persistence needs an explicit boundary. Context growing within a session is not a skill that survives a restart. Temporary inference-time search is not a changed deployment version. An experiment should specify which states are restored at the next task, which are cleared, and how the active version is identified. Otherwise, apparent learning may simply be a cache that was never reset.

## 2. Separate the Task System from the Improver

Let $S_t$ denote the task system at round $t$, and $I_t$ the mechanism that proposes or selects changes. They may share code, but separating their functional roles helps design tests. With development feedback $E_t$ and candidate-selection information $V_t$, a generic loop is:

$$
\widetilde S_{t+1}\sim P_{I_t}(\cdot\mid S_t,E_t),\qquad
(S_{t+1},I_{t+1})=R(S_t,I_t,\widetilde S_{t+1},V_t).
$$

This is an analytical template, not a reproduction of a particular paper's algorithm. The retention rule $R$ may accept, reject, or archive a candidate. Some rounds change only $S$; others also change $I$. A fixed search algorithm can exploit an expanding history to generate better candidates, so unchanged outer-loop code does not imply a completely static search state.

The important object is a testable return path. Adding a patch-validation tool may improve ordinary code repair. If that tool later validates changes to the agent itself, it also enters the update process. That describes a mechanism, not its benefit. It could reduce errors or complicate the interface and slow search. Its net effect needs a separate test.

Objectives, budgets, and independent audit programs should sit outside the editable boundary. An internal judge may evolve, but the system must not also rewrite the criterion used to demonstrate progress. Otherwise, better task completion becomes indistinguishable from an easier way to award itself higher scores.

## 3. What Public Research Actually Supports

STOP starts with an improver that calls a language model and compares candidate programs using a utility function, then applies that improver to its own implementation. The paper evaluates evolved improvers on a limited set of algorithmic tasks and investigates transfer. It explicitly notes that the language model itself is unchanged, so this is not full recursive self-improvement of the model [3]. The evidence concerns an executable scaffold, not a foundation-model training stack.

The Darwin Gödel Machine, or DGM, lets coding agents powered by frozen foundation models modify their own code. It retains an archive of candidates and explores different parent branches. The paper compares this setup with a fixed modifier and a configuration without open-ended archival exploration [4]. It shows that self-modification and archive-based search can discover better coding agents; it does not demonstrate autonomous training of stronger foundation models.

How scores are obtained matters. DGM's SWE-bench search and evaluation use benchmark subsets, and some evaluation tasks participated in search. Its public scores should not all be characterized as completely sealed, independent generalization evidence [4]. Development-task evaluation is useful research evidence, but it measures search performance rather than strict holdout gains. Selecting the best archived answer separately for each problem is also different from deploying one fixed agent.

Those limitations should not be turned into a claim that there is no transfer evidence. Figure 4 of DGM v1 compares initial and discovered agents after replacing their foundation models, and tests transfer from an agent searched only on Python tasks to other programming languages [4]. These are useful probes of model substitution and language tasks outside that search, distinct from within-benchmark search scores. The transferred object is a discovered agent design, not an independently isolated improver. Cross-model, cross-language, and cross-benchmark transfer are different splits. Describe the axis that actually changes rather than label every transfer result “completely independent.”

These studies should be organized by mechanism, not by title: STaR examines a trained solver, Reflexion examines feedback memory, STOP directly addresses the improver, and DGM examines self-modification and open-ended exploration. They do not form a single capability ladder, nor do they jointly establish indefinitely sustained gains.

## 4. A Concrete Coding-Improvement Experiment

The following is a **hypothetical design with illustrative numbers, not a reported experiment**. Suppose an initial agent handles structured-text parsing tasks. Development logs repeatedly show that edits to nested fields break null handling. A proposed change adds an interface check before patch submission and documents the check's failure conditions and applicability.

First restrict the edit space to tools and workflows. The agent cannot access sealed test answers, modify the evaluator, or relax resource limits. Development tasks generate candidates; validation tasks determine the deployment version. Selection must protect existing behavior, not merely count newly solved problems.

For illustration, a candidate solves eight additional tasks in a validation set of one hundred, but breaks six previously successful tasks. Total success rises by only two. Reporting only the eight new successes exaggerates the change. The report should list new successes, regressions, unchanged tasks, and tool-call cost. A stricter gate may reject the candidate because regressions in a critical interface are unacceptable.

Next test whether the system is better at improving. Apply the evolved improver and the initial improver to the same collection of **starting agents excluded from evolution**. Give each the same development information and complete budget. Each generates, validates, and selects a successor; an independent evaluator then measures successor quality. The new improver must not start from an already repaired system while the old one starts from a weaker system.

If a tool implementation serves both solving and improvement, the roles may not be cleanly interchangeable. Narrow the claim accordingly. One experiment could fix the task executor and replace only the patch-proposal strategy. Another could report whole-system transfer while acknowledging that the gain cannot be fully attributed to the improver. Renaming shared state does not remove confounding.

## 5. Artifacts, Retention, and Successors Need Different Tests

Let $Q(S;D)$ be mean utility on task distribution $D$, with larger values better. The task gain of a frozen checkpoint is:

$$
\Delta_t=Q(S_t;D_{\mathrm{test}})-Q(S_0;D_{\mathrm{test}}).
$$

This asks whether the version is better. Retention tests compare later checkpoints on earlier capability groups. Transfer tests change repositories, interfaces, or task types. They establish whether improvements extend beyond the current search distribution. New capabilities must not hide forgotten constraints.

To isolate the improver, let $S^+(I;S,B)$ be the successor selected by improver $I$ from start $S$ within budget $B$. Compare:

$$
\Gamma_t(B)=\mathbb E_{S\sim D_{\mathrm{start}}}
\left[
Q(S^+(I_t;S,B);D_{\mathrm{test}})
-Q(S^+(I_0;S,B);D_{\mathrm{test}})
\right].
$$

$D_{\mathrm{start}}$ is a held-out collection of starting systems, not a training-question set. A positive $\Gamma_t$ supported by repeated runs and uncertainty analysis supports a bounded claim: under these starts, feedback conditions, and budgets, the evolved improver is more effective. The earlier cost of obtaining $I_t$ still belongs in an end-to-end comparison.

Randomness enters at multiple levels. Repeating final inference alone misses variation in search paths. Candidate generation and selection should also be repeated. Tasks may share repositories, so uncertainty estimates should account for their dependence rather than treat every issue in one project as an independent observation. A few favorable seeds do not establish stable growth.

## 6. Keep Independent Tests out of the Feedback Loop

Development, validation, and sealed testing have different jobs. Development information can guide edits, validation can choose candidates, and sealed tests audit outcomes. Even one aggregate success rate becomes feedback if it influences the next edit, early stopping, or checkpoint selection.

At least two controls are needed: freeze the improver while allowing it to update the task system, and retain no updates while permitting additional search on the current task. The first isolates adaptation of the improver; the second asks whether persistent changes beat additional inference. Match data access, foundation model, execution privileges, and budget.

Checkpoint times and selection rules should be fixed before test results are inspected. Picking the “best round” after seeing its test score makes the test set a selection set. The final version, validation-selected version, and best archived version can all be reported, but they answer different questions.

Pretraining contamination is a separate route. A frozen model may already have seen public questions or solutions. Record model versions, task publication dates, duplicate checks, and feasible tests on new tasks. Sealed access prevents leakage during this experiment; it does not prove that relevant material was absent from earlier training.

## 7. Cost and Recovery Determine Whether an Update Is Worth Keeping

The cost of an update is not just the final agent's inference. Proposals, training, validation, failed executions, and rollback all consume resources. A non-overlapping ledger can use:

$$
C_{\mathrm{dev}}=\sum_t
(c_t^{\mathrm{proposal}}+c_t^{\mathrm{train}}
+c_t^{\mathrm{validation}}+c_t^{\mathrm{execution}}).
$$

Count independent audit costs separately. Do not charge a validation execution once as a tool expense and again as validation. When resources include GPU time, API charges, and human hours, report a resource vector rather than adding incompatible units. Equal budget ceilings also do not imply equal actual spending. Compare quality at common cost milestones.

An expensive improvement may be amortized through reuse. For $N$ applicable future tasks, total cost is $C_{\mathrm{dev}}+N\bar c_{\mathrm{task}}$. Applicability must be tested; a tool's benefit in one repository cannot simply be assigned to every future task.

Recovery needs evidence too. Archive model identifiers, prompts, code, tool dependencies, memory schemas, and evaluation records for every version. Restoring the main program while retaining memory written by the new version may not restore the old state. A candidate archive preserves exploratory branches, but does not replace a specific deployment version and rollback protocol.

## 8. Feedback Can Correct Errors or Create New Bias

Answer checks, compilers, environment observations, and human review supply different information. A model's satisfaction with its explanation is not a new fact. Agreement among judges sharing a model does not guarantee correctness. Calibrate feedback independently and examine which errors it repeatedly admits.

Generated-data selection can reduce coverage. Rare correct samples may be filtered out, while common but incorrect patterns become increasingly easy to reward. Research on recursive training with generated data demonstrates degradation, including loss of the original distribution's tails, under the studied schemes [5]. This does not mean all synthetic-data training must fail. Real-data anchors, retention ratios, admission rules, and refresh policies are experimental variables.

Memory can retain errors as well. An experience valid for an old interface may become harmful after a tool upgrade. Record its assumptions and validity conditions, and test whether obsolete guidance can be withdrawn. Alerts and failure logs should not automatically become training targets. Detecting a failure, explaining it, and selecting an effective update are different abilities.

Editable programs introduce evaluation-integrity risks. Protect test labels, resource accounting, and audit logs through access isolation, not a promise in the prompt. Beginning with narrow tasks and strong executable checks, then expanding the editable scope, makes it easier to locate failures in proposal, implementation, or acceptance.

## 9. State Conclusions at the Level the Evidence Reaches

A defensible conclusion might be: “The frozen workflow improves success on held-out tasks while preserving the declared interface behavior.” A stronger conclusion might be: “Under matched starting systems and budgets, the evolved proposer produces better successors.” Both are more precise and more useful than claiming that a system has begun unlimited self-evolution.

Growth across finite rounds does not establish infinite growth. Faster progress per round does not establish acceleration per unit cost. Failure to measure an improver gain does not prove recursive self-improvement impossible; it means the evidence currently supports a narrower statement. Reproducible update histories, negative results, and independent tests matter more than an increasing number of loops.

Reading path: [Rubrics for Evaluation and Training](/en/posts/rubrics-for-evaluation-and-training/) explains how to make judgment criteria explicit; this article adds the requirement that those criteria cannot change arbitrarily with the evaluated system. Next, [World Models from Video to Control](/en/posts/world-models-from-video-to-control/) applies related evidence questions to actions, observations, and long-horizon rollouts.

## References

1. [STaR: Bootstrapping Reasoning With Reasoning](https://arxiv.org/abs/2203.14465), 2022. Generated reasoning, answer filtering, and fine-tuning.
2. [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366), 2023. Feedback memory and subsequent trials.
3. [Self-Taught Optimizer (STOP): Recursively Self-Improving Code Generation](https://arxiv.org/abs/2310.02304), COLM 2024. Editable improvers and limited transfer experiments.
4. [Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents](https://arxiv.org/html/2505.22954v1), 2025 preprint. This article discusses the v1 configuration, controls, and evaluation boundaries.
5. [The Curse of Recursion: Training on Generated Data Makes Models Forget](https://arxiv.org/abs/2305.17493), first released in 2023. Degradation mechanisms and boundaries in recursive generated-data training.
