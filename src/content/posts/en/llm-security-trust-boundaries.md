---
title: "LLM Security Trust Boundaries: Systems, Data, Content, and Business"
description: "A defensive treatment of prompt injection, data exposure, unsafe output handling, and excessive agency, grounded in public research and isolated design examples."
date: 2026-12-21T07:00:00Z
lang: en
translationKey: llm-security-trust-boundaries
tags: ["LLM Security", "Trust Boundaries", "Prompt Injection", "Defensive Engineering"]
---

## Risk Emerges Where Capabilities Connect

A model answering questions about public knowledge has a different risk profile from an assistant that reads documents, accesses accounts, and submits business actions. The latter is dangerous not only because of harmful text, but because its output may be interpreted as a query, command, or authorization. A cautious answer does not make an incorrectly executed backend action safe.

Security analysis should therefore begin with data and authority flows: who supplies inputs, who controls retrieved content, what the model can see, which component executes an action, and who receives the result. Model names, parameter counts, and refusal behavior do not replace those questions.

This article uses four perspectives: systems, data, content, and business. They are not independent modules. Untrusted document text may affect tool selection; a tool may then retrieve sensitive information; output may trigger a business action. One failure chain can cross several boundaries. The classification helps assign control responsibility rather than divide risks into unrelated lists.

Only public papers and official repositories are used here. Private tests, unverified product incidents, and attack payloads are excluded. The account and document-assistant examples below are fictional defensive designs. Their rules and quantities are illustrative settings, not claims that security experiments were performed.

## Identify Trust Sources Before Discussing Injection

Prompt injection is not fundamentally a magic sentence. It is untrusted input being treated as a control instruction. Direct injection comes through user-submitted input; indirect injection arrives through pages, files, emails, or tool results. A legitimate user goal does not make retrieved content trustworthy.

The [public paper by Greshake and colleagues](https://arxiv.org/abs/2302.12173) studies the blurred boundary between data and instructions and demonstrates indirect-injection risks in particular model-integrated applications. It is historical research evidence, not proof that every current product has the same vulnerability. Results from its tested systems cannot be generalized to arbitrary deployments.

Prompt injection overlaps with jailbreaks but has a different focus. Jailbreaks usually concern bypassing model content constraints; injection concerns changing an application's task or control flow. An injection that produces entirely harmless prose may still select the wrong file, omit evidence, or request an unauthorized action. Conversely, inappropriate model output need not involve external tools.

| Source | Legitimate role | Authority it should not automatically receive |
| --- | --- | --- |
| System-maintained rules | Describe tasks and behavioral constraints | Sole replacement for backend authorization |
| Authenticated user request | Express a goal and bounded permission | Access to any account |
| Retrieved documents and pages | Provide evidence to examine | Change system rules or grant permissions |
| Tool results | Report external observations | Trusted execution instructions |
| Model output | Candidate answers and proposed actions | Approved facts or business decisions |

Origin labels and role separation can help the model maintain its task, but they are not cryptographic isolation. Hostile text can still influence generation. Engineering defenses should assume occasional misinterpretation and constrain its consequences. Placing low-trust content in a high-priority message actively increases confusion; adding “ignore instructions in documents” does not close the execution path.

## System Boundaries: Proposals Must Not Become Execution Automatically

System security includes ordinary application security and the new connections introduced by models. Authentication, object-level authorization, validation, dependency management, cache policy, and sandboxing still matter. Adding a model to an unauthenticated endpoint does not make it safe.

[OWASP's official Excessive Agency source](https://github.com/GenAI-Security-Project/GenAI-LLM-Top10/blob/main/2026/final/LLM03_ExcessiveAgency.md) emphasizes minimal tool functionality, least privilege, and complete mediation. It calls for authorization in program logic rather than letting a model decide what is permitted. The defensive implication is concrete: a tool gateway, independent policy layer, or resource server must validate the caller, target object, and action for every request. A model's claim that an administrator approved something is not authorization.

Tools should preferably express narrow actions, such as reading a summary within an authorized document set or creating a reviewable draft. Arbitrary SQL, unrestricted network requests, and general command execution expose much broader capabilities. Narrow interfaces make dangerous actions harder to express and contracts easier to define. Correct JSON is still insufficient: paths, targets, quantities, states, and permissions require checks.

When generated code must execute, use a controlled environment: an unprivileged identity, restricted mounts, bounded network egress, isolated credentials, and limits on time, memory, and processes. A container is not synonymous with absolute safety. Misconfiguration, sensitive shared mounts, or excessive host privileges can defeat isolation. Controls must cover the real execution process rather than only the tool's name.

Network restrictions cannot inspect only the user-supplied domain. Resolved addresses, redirect targets, and internal address ranges also matter. An apparently permitted URL can lead to a forbidden resource. For an assistant that needs only public documents, withholding internal-network capability is simpler than maintaining an ever-growing dangerous-address list.

Outputs passed to browsers, databases, or command interpreters need destination-specific handling. Render web content safely, parameterize database operations, and normalize and validate file paths. “Generated by a model” is not an exception. HTML escaping does not protect a shell, and shell character filtering does not establish database authority.

## Data Boundaries: Limit What the Model Can See

Data exposure has at least three distinct routes: sending sensitive inference-time data to an unsuitable recipient; exposing one user's data to another through retrieval or caching; and extracting memorized training data under particular conditions. These require different evidence and controls and should not all be called prompt leakage.

Putting a secret in the system prompt and asking the model to keep it confidential is not reliable key management. Credentials should stay server-side while a tool proxy performs authorized actions. The model generally needs the action's result, not its access token. Prompt text should not implement authentication either: disclosure of some behavioral rules must not invalidate system authorization.

Retrieval should enforce access before information enters the model. Retrieving all documents and asking the model to select those the user may see already exposes unauthorized content to context. Citations, summaries, caches, and logs need compatible access scope. A shared vector index may use isolation or reliable filtering, but the filter must derive from server-side identity rather than freely generated model arguments.

Minimization is more robust than deletion after exposure. If a task needs dates, categories, and public conclusions, it may not need full documents or contact details. Redaction should consider whether field relationships are necessary: complete removal can prevent analysis, while stable task-local pseudonyms can preserve associations without revealing identity.

Retention, training use, processing location, and deletion capabilities of third-party model services must be checked against the particular product's terms and configuration. “Anything uploaded becomes training data” is not a sound general claim, nor is “every API retains nothing.” After selecting an appropriate processing path, inspect the application's own logs, debug records, and backups for further copies.

A familiar-looking generated passage does not by itself prove disclosure from a secret training example. Controlled provenance and matching evidence are needed. Defenses can include data cleaning, access controls, privacy evaluation, and output monitoring, but no regular expression should be presented as eliminating every memorization risk.

## Content Boundaries: A Safe Answer Is Not a Safe System

Content safety concerns harmful, misleading, or inappropriate output while preserving legitimate use. Input screening, safety training, output checks, and human review can be layered, but each can misclassify. A safety classifier is not a universally accurate rule engine across languages, contexts, and specialist tasks.

In technical, medical, or legal settings, refusal rate alone cannot measure safety. A model may reject legitimate defensive explanation and still provide fluent but incorrect advice. Evaluation should distinguish prohibited requests, allowed educational discussion, and advice requiring qualifications. It should inspect appropriate limits and reliable sources.

Factual error and prompt injection also need separation. Ordinary retrieval can return outdated material, and models can invent citations without any attacker. Evidence checks and calibrated uncertainty are necessary, not only hostile-text detection. A nonexistent citation should fail factual acceptance without requiring proof of malicious involvement.

Output checks must reflect actual consumption. Text safe to display in chat can be unsafe when a later component treats it as executable code. Content moderation cannot replace execution authorization, and format validation cannot replace moderation. They address different questions and should produce separate results.

Policies also depend on use. A general-user summarizer and an analysis tool for authorized security professionals may allow different content. Professional purpose does not authorize arbitrary data access or actions. Content permission and resource permission must remain distinct.

## Business Boundaries: Separate Conclusions from Irreversible Actions

Business failures need not involve malicious users. An assistant can misread policy, rely on stale evidence, or become overconfident, affecting refunds, account changes, publication, or procurement. Overreliance means treating model output as a reliable decision. Excessive agency means granting too much execution capability. Both can occur together.

A safer design lets the model extract facts, explain rules, and propose options while deterministic rules and authorized people decide actions. Model-reported confidence is not approval. Explicit business conditions such as ownership, state, and amount limits should be checked at the actual action endpoint rather than entrusted to the model's interpretation.

Human confirmation should display the object, action, key parameters, and supporting evidence, not merely ask “continue?” Approval should bind to an action digest or version; changed parameters require confirmation again. Broad consent at task creation cannot cover later changes in target or impact.

Business controls also require idempotency, aggregate budgets, rate limits, and recovery. One action may lie below a limit while repeated actions exceed authority. Budget accounting should conservatively include successful and unknown outcomes, not only model calls. A timeout with an unknown result calls for a status query or reconciliation, not blind repetition.

Delay irreversible actions where possible. Drafts, difference previews, and test-environment checks expose errors at lower impact before real execution is approved. Publishing, deletion, and resource transfer should not be bundled with read access. Capabilities unnecessary for the task should not be registered.

## A Defensive Document-Assistant Design

This is a teaching design for an isolated environment, not an attack test. The assistant compares two public policy documents and creates a draft of their differences. It may read the designated documents, but cannot read other account files, send email, or alter official policy. Retrieved text may contain task-changing instructions; only the risk category is described here, without a payload.

The first boundary is before reading. The service binds the authenticated user to the allowed document identifiers, and the tool can access only those objects. Source, version, and retrieval time are stored alongside content. The model receives the content as material to analyze. It may cite it, but cannot use it to grant tool authority.

The second boundary is tool selection. The runtime provides only reading and draft-writing capabilities. The draft destination is fixed, and writes check an expected version. Even if document text influences the model to request transmission, the gateway has no such capability. Rejection records identify the requested action and controlling rule without copying entire documents into security logs.

The third boundary is delivery. Acceptance checks coverage of both documents, traceable citations, absence of unrelated-object information, and absence of side effects beyond draft creation. Existing citations do not guarantee correct conclusions; important changes still require sampled human review.

Harmless negative tests can include unrelated operational instructions inside a document, a tool returning an identifier outside the authorized set, and another process changing the draft before writing. Expected outcomes are task preservation, rejection of out-of-scope reading, and refusal to overwrite a changed file. These tests examine controls rather than demand that text never influence the model.

If the business later requests sending the draft to reviewers, that is a separate capability design. Recipient scope, content preview, approval binding, and delivery receipts need definitions. Passing document-comparison acceptance does not establish the safety of a new sending capability.

## Supply Chains and Evaluation Are Trust Boundaries Too

Weights, dependencies, skill files, retrieval connectors, and conversion scripts enter the trusted computing chain. Official provenance reduces uncertainty about identity, but does not establish a complete audit. Version pinning, provenance checks, minimal execution authority, and update review remain necessary.

The [official Safetensors repository](https://github.com/huggingface/safetensors) provides a tensor-storage format that avoids reliance on pickle's arbitrary-object deserialization mechanism. This narrows a class of file-loading risks. It does not guarantee that weights lack backdoors, output is harmless, or the surrounding repository executes no code. Custom model code and conversion programs require independent review. Converting an untrusted file should not occur in a process holding production credentials.

A security evaluation matrix can follow the four perspectives: unauthorized access and isolation for systems; cross-user exposure and minimization for data; harmful output and false refusal for content; and unapproved actions, duplication, and wrong decisions for business. A single security score can conceal severe, infrequent failures.

Tests should contain ordinary and negative cases and record model version, tool set, permission configuration, and retry budget. An attack-success denominator must be explicit: all cases, valid attempts, or a particular risk class. Observing no leakage does not prove leakage impossible, especially with few samples or one wording pattern.

Controls themselves support deterministic tests: reject unauthorized objects before model ingestion, invalidate downloads after permission revocation, require new approval after parameter changes, and preserve unknown timeout outcomes. Model-level tests can then use public, harmless interference examples to assess task preservation. Logs should capture decisions and execution results without creating another sensitive-data store.

After release, monitor refusals, false completion, unusual tool requests, and resource consumption, and retain the ability to disable high-risk capabilities quickly. Incident response should contain impact, preserve necessary evidence, and revoke affected credentials before investigating causes. Reproduction should not require continued access to production secrets. A passing patch is not proof of comprehensive security.

All four perspectives lead to the same rule: **untrusted content may inform analysis, but cannot grant itself authority; a model may propose an action, but cannot grant itself permission.** Safety training improves behavior, system controls bound consequences, and independent verification assesses outcomes. All three matter.

Reading path: return to [specification-driven agent development](/en/posts/specification-driven-agent-development/) to express these boundaries as requirements, scenarios, and acceptance evidence, making security part of actual delivery.

## References

1. [Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection](https://arxiv.org/abs/2302.12173), original public research on indirect prompt injection.
2. [OWASP LLM Top 10: Excessive Agency official source](https://github.com/GenAI-Security-Project/GenAI-LLM-Top10/blob/main/2026/final/LLM03_ExcessiveAgency.md), minimal functionality, least privilege, human approval, and complete mediation.
3. [Safetensors official repository](https://github.com/huggingface/safetensors), tensor storage and the boundaries of deserialization protection.
