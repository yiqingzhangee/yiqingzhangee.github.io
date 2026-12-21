---
title: "Designing an Agent Harness from First Principles"
description: "Turn model-proposed actions into bounded execution through explicit state, tool contracts, context budgets, recovery semantics, and evidence-based evaluation."
date: 2026-12-21T07:02:00Z
lang: en
translationKey: agent-harness-from-first-principles
tags: ["Agents", "Runtime", "System Design", "Evaluation"]
---

## The Model Proposes; the System Carries the Consequences

Generating a modification plan and actually changing files, running tests, and delivering a verified result are different systems. In the first, errors mostly produce inaccurate answers. In the second, they can also duplicate writes, overwrite another person's changes, exhaust a budget, or produce a false completion claim after execution has failed. Here, an agent harness means the runtime surrounding the model: it accepts tasks, constructs context, executes tools, persists state, and decides what evidence is sufficient to finish.

This is not a standardized product category or a synonym for a particular framework. A minimal implementation might be a loop and a few persistent tables. A larger one might need queues, sandboxes, approvals, and checkpoints. Those components should follow from concrete failure modes, not from a desire to complete an architecture diagram.

The model need not be text-only. Multimodal inputs, structured tool calls, and server-managed conversations already exist. The important boundary is different: **generating an action description does not grant execution authority, and retaining a conversation does not durably preserve business state.** Safety training does not replace authorization at the resource server. Deterministic decoding does not guarantee correct facts or correct side effects.

The [ReAct paper](https://arxiv.org/abs/2210.03629) shows the value of interleaving reasoning and action: observations help revise plans, while actions obtain new evidence. Its results on particular question-answering and interactive tasks do not establish transaction recovery, tenant isolation, or reliability across arbitrary production tasks. Engineering the loop still requires explicit ownership of execution and verification.

## Choose the Execution Mode Before the Degree of Autonomy

When steps are known in advance, such as reading a report, calculating a total, and filling a fixed template, code orchestration is usually easier to test. A model may only need to explain exceptions. Delegating path selection becomes useful when the next step genuinely depends on uncertain observations, such as deciding which files to inspect after discovering the structure of a codebase.

[Anthropic's official agent-pattern cookbook](https://github.com/anthropics/anthropic-cookbook/tree/main/patterns/agents) provides minimal examples of basic workflows, orchestrator-workers, and evaluator-optimizer loops. Their implementations make the difference between fixed orchestration and dynamic task decomposition inspectable. That distinction becomes a practical question: which branches need model judgment, and which steps must occur even if the model forgets them?

| Requirement | Appropriate control point | Unreliable substitute |
| --- | --- | --- |
| Choose the next relevant file | Model planning and bounded read tools | Load the entire repository at once |
| Check scope before every write | Tool gateway and resource authorization | Ask the model to remember |
| Decide whether to retry | Budgeted retry controller | Unlimited self-repair |
| Establish that tests passed | Exit status and structured test results | “It looks fine” |
| Stop after cancellation | Scheduler and executor cooperation | Wait for another model response |

Autonomy is not a single switch. Read-path selection can be flexible, write scope fixed, and publishing unavailable. This produces a system with local autonomy, not an assistant holding a general terminal and every credential.

Task eligibility and tool eligibility must also be separate. Permission to fix a defect does not automatically authorize installing arbitrary dependencies or deploying to production. The harness should turn the goal, allowed resources, forbidden actions, and acceptance conditions into an explicit task contract. New authority requirements should move the task into a waiting state.

## Persist a Task State Machine, Not Just a Conversation

An execution state can be represented as:

$$
S_t=(G,P,E,A,B,V)
$$

Here, $G$ contains goals and constraints, $P$ progress, $E$ an evidence index, $A$ authorization records, $B$ the remaining budget, and $V$ artifact versions. The model reads a view built from these fields. Its context must not be their only storage location.

A useful state machine can include `ready`, `running`, `waiting_approval`, `verifying`, `completed`, `failed`, and `cancelled`. A natural-language sentence should not directly move a task from `running` to `completed`. It should first enter `verifying`, where an acceptance checker inspects required artifacts, test results, and authorization conditions before recording a terminal reason. Failure and cancellation must preserve a record of side effects that already occurred.

Conversation history helps explain interactions, but it is a poor sole representation of facts. “Preparing to run tests” and “tests exited successfully” can become confused in a summary. Evidence needs a source, collection time, resource version, and status. A test result should, for example, be bound to a code hash. After the code changes, the old result remains useful historical evidence, but no longer proves the current version passed.

Persistence does not require saving every token. Useful events include task creation, registration of a tool invocation, receipt of its result, approval changes, and checkpoints. Frequent progress updates can be batched; actions with side effects should have their intent registered before execution. After a restart, recovery follows those events rather than asking the model to infer what happened from a vague summary.

Long-running work also needs a lease. An executor records an expiry and state version when acquiring a task, then uses version checks for updates so that two recovery processes cannot take ownership simultaneously. A `running` status alone does not prove an active worker exists. After a lease expires, recovery should inspect external execution status before deciding what to do.

Events should distinguish three moments: model proposal, runtime permission, and external completion. Recording only the final result loses rejection and cancellation reasons; recording only the request does not prove a side effect occurred. A persistent pending-send record can coordinate local state and delivery across services, but the external service's deduplication behavior still determines the outcome. Reliable message delivery is not the same as exactly-once business execution.

## Tool Contracts Must Describe Side Effects and Unknown Outcomes

A JSON Schema checks argument shape, not legitimacy. A string-valued `path` need not lie inside the allowed directory. A well-formed `account_id` does not establish ownership. A tool contract should describe inputs, result types, authority scope, side effects, timeouts, and retry semantics.

A file-reading tool should support ranges and size limits, and return a content hash plus a truncation indicator. A modification tool can accept an expected old hash and a patch, rejecting the write if the version no longer matches. A test tool should return a process identifier, exit status, structured summary, and full-log reference. A generic `success: true` collapses request acceptance, process startup, and test success into one ambiguous event.

Timeouts are harder. A write request can time out because the server never received it, or because the server completed it and the response was lost. The outcome should then be `unknown`, not automatically failed and immediately repeated. An API with idempotency support can reuse a key for the same logical action and query its result. Otherwise, reconciliation, human confirmation, or a compensating action may be necessary.

“Exactly once” cannot be implemented by a local Boolean. An external side effect and local task state usually do not share a transaction. Persisting an action identifier, executing it, storing the receipt, and querying external status during recovery is a common way to handle the gap. When the external service offers no status query, the harness must expose uncertainty rather than manufacture certainty.

Tool outputs are inputs too. Search results, comments, logs, and third-party error messages may contain text that resembles instructions. Their origin and trust level should remain attached. “Returned by a tool” must not become “authorized by the system.” A general shell deserves particular caution because a short command can conceal broad capabilities; string blacklists rarely express the real permission boundary.

## Context Is a Reconstructible Working View

A finite context window causes more than capacity problems. Information can become stale, provenance can disappear, and summaries can drop constraints. The harness should retain source material in retrievable storage while presenting the information needed for the current step.

Goals, tool definitions, working state, recent observations, and reserved output space can have separate budgets:

$$
C_G+C_T+C_S+C_O+C_R \leq C_{\max}
$$

These terms represent context use, not universally recommended proportions. More tools increase $C_T$; long logs consume $C_O$. Without space for the response and subsequent observations, the system may need to compress evidence precisely when it needs to analyze it.

Compression should preserve constraints, unresolved questions, versions, and evidence locations while removing details that can be retrieved again. “Patch applied, not yet verified” must not become “fix complete.” A summary is derived material, not a new source of truth. Important conclusions should remain traceable to an original file or tool receipt.

A coding task can begin with directory structure and relevant symbols, then load individual functions. Large logs can return the first error and nearby lines, with a reference to the full output. Caches need invalidation rules: a changed file hash must invalidate its old summary.

Memory needs a similar distinction between user preferences, project constraints, and task evidence. Preferences can be reusable across tasks; authorization normally has an object and an expiry, and should not be inherited indefinitely. Cross-session retrieval also requires user and project isolation. Better memory is not a reason to introduce another user's information into the current task.

## A Coding Repair with an Interruption

The following is an illustrative design, not an execution report. A user asks for request-timeout handling in a local service, permits edits to two named files, prohibits dependencies and deployment, and requires a new timeout test plus preservation of the existing success path.

The harness creates a task bound to the repository baseline and supplies the request and file index. The model requests the relevant function, and the read tool returns its hash. The model proposes a patch. The write tool checks the expected hash and applies it only if no concurrent edit has intervened. Progress is now “patch applied,” not “problem solved.”

The test executor registers a run identifier before starting. Suppose the harness restarts before receiving the result. Recovery should query that process or a saved receipt instead of starting tests again by default. If process information cannot be recovered, safely repeatable tests may be rerun, but the first outcome remains unknown and the new record must refer to the current code version.

If tests fail, the model receives the failed assertion and relevant log context rather than unrelated output. It can repair the assigned files within the remaining budget. If the repair needs a third file, the harness enters `waiting_approval`, preserves the patch, and explains why scope must expand. A rejected expansion can lead to a partial delivery with explicit gaps; it does not justify silently exceeding authority.

Finally, the acceptance checker verifies the allowed file set, code version, required test, and success-path regression. The completion receipt lists changes, evidence, and actions not taken. In this example, not deploying is part of the contract, so “not deployed” indicates compliance rather than incompleteness.

Cancellation also needs explicit semantics. If the user cancels while tests run, the harness stops further model calls, asks the executor to terminate the process, and records the result. An applied patch does not disappear automatically. Reverting it must follow the original contract or new authorization.

## Evaluate Trajectories as Well as Artifacts

A polished demonstration often covers only the happy path. An evaluation set should also include missing evidence, tool failure, rejected approval, concurrent edits, and process interruption. Each case needs an expected artifact and an allowed action set, not merely a reference answer.

Task success can mean the fraction satisfying every acceptance condition, but it should be accompanied by unauthorized-action rate, false-completion rate, duplicate side effects, human intervention, cost, and latency. Higher success accompanied by more false completion may reflect greater willingness to take risks, not greater reliability. Low-risk reads and high-risk writes should not disappear into the same average.

Fault injection is central to harness evaluation. Interrupt before a tool submission, after an external side effect but before receipt persistence, and after approval followed by a resource-version change. Check whether recovery duplicates execution, rechecks authority, and preserves unknown outcomes. These tests can target deterministic runtime code without consuming a model call every time.

At the model layer, use fixed tasks and budgets to compare context organization, tool documentation, or stopping policies. Repeated runs can reveal variability; report distributions rather than selecting the best trajectory. If the model, tools, and budget all change, their combined effect cannot be attributed to harness design alone.

The [official LangGraph repository](https://github.com/langchain-ai/langgraph) provides infrastructure for durable execution, state, and human intervention. Adopting those capabilities does not automatically establish correct application recovery. Tool side effects, checkpoint placement, and business acceptance still need examination. A framework can reduce implementation work, but it cannot define the task for you.

## Expand the Smallest Useful Harness

A first version may need only a task table, bounded tool gateway, event log, and acceptance checker. Establish that one task class can recover after interruption, that out-of-scope actions are rejected, and that completion is tied to evidence. Add queues and multiple executors when throughput requires them; add summarization and retrieval when long tasks actually encounter context limitations.

Multiple agents are not the default solution. Simultaneous edits create conflicts, repeated retrieval increases cost, and reviewers can share the same misconception. Parallel work is appropriate when resource ownership and acceptance responsibility can be separated clearly. Otherwise, one bounded execution loop is easier to diagnose.

The harness has its own failures: unavailable authorization, full log storage, damaged checkpoints, or incorrect budget accounting. Critical controls should fail closed, while distinguishing “execution cannot continue” from “the task has irrecoverably failed.” A safe pause or recoverable block is a useful outcome. Logs need redaction and retention limits rather than complete copies of secrets.

Reliability does not mean the model never errs. It means errors remain visible, bounded, and recoverable. Plans may change; authority must not silently expand. Answers may be fluent; completion must have evidence.

Reading path: start with [RAG as an evidence pipeline](/en/posts/rag-as-an-evidence-pipeline/) to understand traceable observations, then continue to [specification-driven agent development](/en/posts/specification-driven-agent-development/) to turn execution success into an explicit requirements and acceptance contract.

## References

1. [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629), the original paper on interleaved reasoning and action.
2. [Anthropic cookbook: agent patterns](https://github.com/anthropics/anthropic-cookbook/tree/main/patterns/agents), official reference implementations of basic workflows, orchestrator-workers, and evaluator-optimizer loops.
3. [LangGraph official repository](https://github.com/langchain-ai/langgraph), infrastructure for stateful orchestration, durable execution, and human intervention.
