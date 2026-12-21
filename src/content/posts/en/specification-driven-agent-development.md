---
title: "Specification-Driven Agent Development: From Requirements to Acceptance"
description: "Separate the responsibilities of Spec Kit, OpenSpec, and Superpowers, then connect specifications, changes, tests, and execution evidence through a worked export example."
date: 2026-12-21T07:01:00Z
lang: en
translationKey: specification-driven-agent-development
tags: ["Specification-Driven Development", "Agents", "Software Engineering", "Testing"]
---

## Code Generation Does Not Remove Ambiguity

“Add an export feature to the administration interface” sounds sufficient for an agent to begin. It can quickly produce a button, endpoint, and download flow without knowing the time range, authorization rules, behavior after repeated clicks, or how to explain a generation failure. The code can compile before these questions are answered. It can even pass tests that inspect only a successful request.

Specification-driven development exposes those decisions early and makes implementation traceable to them. A specification is not merely a longer prompt, nor a design document prescribing every internal function. It first describes observable behavior, boundaries, and acceptance conditions. A technical plan then explains how to implement that behavior in the existing system.

This distinction matters especially for agents. A model fills gaps, but filling a gap is not receiving authority. An unstated business rule can become an implementation guess and then be reinforced by tests generated from that same guess. Before coding, the first useful activity is identifying ambiguities that would change product behavior, not increasing the number of templates.

Specifications do not remove all uncertainty. A performance limit may require an experiment; legacy behavior may require runtime evidence. Recording an unknown as a hypothesis with a verification method is more useful than producing a document written with unjustified certainty. Exploratory work can happen first, provided it is not mistaken for approved implementation.

## The Three Projects Have Different Responsibilities

The official repositories checked for this article are [github/spec-kit](https://github.com/github/spec-kit), [Fission-AI/OpenSpec](https://github.com/Fission-AI/OpenSpec), and [obra/superpowers](https://github.com/obra/superpowers). The comparison below describes their working forms, not performance rankings. A project's promotional comparison is not independent evaluation evidence.

| Project | Main focus | Typical artifacts or mechanisms | Responsibilities that remain external |
| --- | --- | --- | --- |
| Spec Kit | Structured processes connecting specifications to implementation | Project principles, specifications, plans, tasks, and templates | Domain review, execution authority, real acceptance |
| OpenSpec | Current requirements and incremental changes | Proposals, requirement scenarios, designs, tasks, and archiving | Semantic conflict resolution, migration validation, release governance |
| Superpowers | How coding agents perform development work | Skills, planning, TDD, review, and verification workflows | Tool sandboxing, resource authorization, independent judgment |

Spec Kit documents a path from specification through planning and tasks to implementation, and also supports existing projects. It should not be reduced to “greenfield only” or “necessarily waterfall.” OpenSpec emphasizes change directories and scenarios, making it useful for discussing increments to existing behavior, but that does not exclude new projects. Superpowers consists of composable skills and host integrations rather than a dedicated unified requirements database.

All three can place versioned methods in files for agents to load, but they are not all merely prompts. CLIs, scripts, and integration code also perform deterministic work. Conversely, “tests must run” inside a skill remains an instruction to the model, not proof that CI ran them. A Git worktree separates editing directories; it is not a security sandbox restricting network access, credentials, or system calls.

These repositories continue to evolve. Commands, installation entry points, and host support can change. This article focuses on stable responsibilities rather than fixed skill counts, integration counts, or star totals. Adoption should pin a version, inspect its generated files and loading mechanism, and test it on the team's actual work.

## What Makes a Specification Reviewable?

A useful specification starts with a user goal rather than a database table. For export, that goal might be letting an authorized user download the currently filtered records for offline analysis. Data selection, time semantics, permissions, file format, and state transitions come before endpoint and storage choices.

Explicit non-goals are equally important. This change might exclude scheduled exports, cross-account aggregation, and arbitrary SQL. Non-goals prevent an agent from expanding scope in the name of completeness. They also let reviewers distinguish intentional exclusions from omissions.

Acceptance criteria should be observable or executable. Instead of “exports are reliable,” say that a generation failure produces a failed state, shows a retry message, and never exposes a partial file. Instead of “authorization is correct,” say that users can export only records they may view, with checks at both submission and download.

Requirements, assumptions, and implementation choices should be labeled separately. A request for CSV is a requirement. An expected maximum file size is a capacity assumption. A background queue is a design choice. If the size assumption fails, the design can change without pretending the user changed the requirement. A real requirement change must update acceptance conditions.

Project-level principles should be few and stable: reuse existing authorization, avoid sensitive fields in logs, and make database migrations reversible. They are not a place for every feature detail. Too many principles make conflicts harder to detect and can turn obsolete preferences into apparently permanent rules. Each principle benefits from an owner or maintenance mechanism.

Unresolved questions also need closure conditions. Whether date filtering uses the user's time zone or a common time zone changes the selected set and should be resolved before implementation. Unsettled button text may not block backend work. Distinguishing blocking from nonblocking uncertainty avoids unnecessary waiting.

## Describe the Export as States and Scenarios

The following is a fictional teaching example, not a description of an existing product. An application already has a record list and authorization system. It will add asynchronous CSV export of the permitted fields and records matching the submitted filters. Users can inspect task status and download the resulting file.

First, choose consistency semantics. In this example, submission fixes the export set and data version. Saving filters and rerunning the query later does not guarantee that behavior: records may change or disappear. Depending on storage capabilities, the design could use a database snapshot, a retrievable version identifier, or materialize export data in a controlled transaction.

If the existing system cannot provide this guarantee, revise the specification to “read at execution time and label the file with the read time,” then obtain product approval. That is more honest than promising submission-time consistency while implementing a delayed query. Reusing the word “snapshot” does not erase a semantic mismatch.

Task states can be `queued`, `running`, `succeeded`, `failed`, and `expired`. Success requires both complete file creation and successful metadata commit. Download rechecks identity, resource ownership, and current permissions. Being authorized at submission does not grant perpetual access. Expiry should deny download and clearly define whether another task may be created.

| Scenario | Preconditions | Observable outcome |
| --- | --- | --- |
| Normal export | Authorized user and valid filters | Columns and selected records match the specification |
| No matching records | Valid filters yield an empty set | A valid CSV containing headers only |
| Repeated submission | Same user reuses an idempotency key | The same logical task, without duplicate creation |
| Revoked access | Record-view permission is removed after submission | Download is denied without exposing the file |
| Interrupted generation | File writing or metadata commit fails | No partial file is exposed; failure is recorded |
| Expired file | Retention period has elapsed | Download is denied and expiry is visible |

Filters should not simply replace an idempotency key. A user may intentionally export the same filters at another time. The key identifies a logical submission and needs an expiry policy and defined behavior for mismatched arguments. Reusing a key with changed filters should produce a conflict rather than silently return an old file.

CSV has concrete edge cases: separators, newlines, quotes, encoding, and spreadsheet formula interpretation. The specification can require correct escaping and explicit treatment of user text that spreadsheet software may interpret as formulas. That rule should map to output tests rather than disappear inside “correct formatting.”

## Connect Requirements to Tasks and Evidence

An implementation plan should explain where the existing code lives, what can be reused, and which assumptions lack evidence. Generating a generic queue, permission middleware, and file store before reading the system can create duplicate architecture. Investigation should precede commitments to a technical stack.

Stable identifiers can help: `EXP-01` for the export set, `EXP-02` for download authorization, and `EXP-03` for idempotency. Tasks need not correspond one-to-one with requirements, but each task should identify what it implements, and each requirement should lead to verification evidence. Identifiers support tracing; they need not turn the entire specification into a rigid table.

A useful task might be: add idempotency-key conflict handling to the existing task-creation endpoint, covering both identical and mismatched arguments. It has a scope, inputs, outputs, and tests. “Complete backend logic” has neither a clear finish condition nor a useful handoff boundary.

Decomposition must consider dependencies. A stable interface contract can let frontend and backend work proceed independently. Unsettled permission or consistency semantics should not produce several parallel, incompatible implementations. Two tasks editing the same core file remain a merge risk even in separate worktrees. Parallelism needs clear ownership and stable contracts.

Verification records should associate a specification version, code version, command or inspection method, and result. After a requirement changes, historical evidence can remain, but its validity must be reassessed. Checked task boxes without execution results show reported progress at most.

TDD can orient implementation around executable behavior, and Superpowers explicitly emphasizes that approach. Tests can still be wrong. If a model produces both code and tests from one mistaken assumption, their agreement conceals the defect. Important boundary scenarios need independent domain review or checks against existing protocols and external evidence.

## Change Management Is About Semantic Consistency

Suppose the user later requests another export field and a shorter retention period. Updating a task list is insufficient. Field permissions, headers, generation, download instructions, expiry cleanup, and tests may all change. The change should identify added, modified, or removed behavior and the existing requirements affected.

OpenSpec's official examples organize proposals, specifications, designs, and tasks in change directories, then update specifications through archiving. This helps distinguish current commitments from proposed changes. Directory structure does not automatically resolve semantic conflict. A change that expands exported fields and another that restricts field permissions can each appear reasonable while contradicting one another when combined.

Archiving should not merely move files after tasks are checked. It needs confirmation that the implementation matches the change, tests refer to the latest version, and the current specification describes the behavior actually delivered. If scope was reduced, revise the change and obtain agreement rather than recording a feature that never shipped.

Multiple specification sources create another drift risk. If two tools maintain the same requirements, designate an authority and define whether the other source is a reference or derived artifact. Nonconflicting command prefixes do not prove nonconflicting processes. Requirements ownership, execution order, and acceptance gates need a clear home.

Approvals also require versions. Editing an approved design should not make the old approval automatically cover new permissions, data scope, or irreversible actions. Binding approval to the specification version and action scope prevents “approved to develop” from becoming unlimited future authority.

## Evaluate Whether the Process Is Worth Its Cost

The repositories establish that the tools and methods exist. They do not show that adoption necessarily reduces defects, saves time, or improves a benchmark score. Evaluate through a small pilot inside the existing delivery process, using moderately complex work with clear boundaries rather than moving every project immediately.

Comparisons should keep the model, code baseline, scope, and time budget consistent. Measure total time from clarification to acceptance, including specification writing, review waits, document updates, and rework. Measuring only coding time can exaggerate benefit. Quality measures can include defects found by independent acceptance, missing scenarios, regressions, and out-of-scope edits.

Reviewer burden matters too. More generated documents can reduce conversation or create repetitive reading. Specification length and coverage percentages are not final value measures. Useful questions are whether ambiguity is found earlier, whether the impact of a change is easier to locate, and whether delivery evidence is more trustworthy.

Different tasks need different process weight. A precise wording change may need only a short request and regression check. Permissions, asynchronous state, and data migrations justify structured specifications. Exploratory prototypes may begin with experiments, but require real boundaries before release. Process intensity should follow risk and coordination cost, not a tool's default template.

Pilot conclusions must remain scoped. Benefit on one task class does not establish benefit in every legacy system. A model that cannot understand existing code may not improve merely because more specifications are added. If the process takes longer without reducing omissions, investigate redundant templates, task granularity, and context quality before retaining, simplifying, or stopping it.

## Specifications Make Commitments; Runtimes Enforce Boundaries

A practical combination usually starts with one requirements-management approach and adds execution skills where useful. Spec Kit or OpenSpec can organize specifications and changes; Superpowers can supply planning, testing, and review methods. There is no reason to stack all three just to claim a complete workflow. A team with mature requirements and CI may only need missing traceability and verification links.

Every approach still needs runtime scope controls, resource-server authorization, budgets, and evidence persistence. If the specification forbids deployment, deployment authority should ideally be unavailable. If tests are required, the completion gate should inspect actual test results. Method files explain what the model ought to do; system controls prevent it from continuing across forbidden boundaries.

The goal is not a beautiful collection of Markdown files. It is sustained agreement among three things: what the user approved, what the code does, and what acceptance evidence demonstrates. When they diverge, report the difference rather than hiding it with more documentation.

Reading path: first read [agent harness design from first principles](/en/posts/agent-harness-from-first-principles/) to separate instructions from enforcement, then continue to [LLM security trust boundaries](/en/posts/llm-security-trust-boundaries/) to implement permission and data constraints at system boundaries.

## References

1. [GitHub Spec Kit official repository](https://github.com/github/spec-kit), structured development processes, templates, and integrations.
2. [OpenSpec official repository](https://github.com/Fission-AI/OpenSpec), requirement scenarios, change artifacts, and archiving.
3. [Superpowers official repository](https://github.com/obra/superpowers), composable development skills, TDD, and verification methods.
