---
title: "Multimodal Content Moderation with Lean 4: From Model Evidence to Checkable Decisions"
description: "A sponsorship disclosure example separates evidence extraction, three-valued policy checks, and enforcement, showing what Lean can prove and what still needs evaluation."
date: 2026-12-24
lang: en
translationKey: lean-for-multimodal-content-moderation
tags: [Content moderation, Multimodal AI, Lean 4, Formal verification]
---

A video opens with a product introduction, and a sponsorship disclosure appears a little over ten seconds in. A model samples only the first few frames and reports “no disclosure.” That could mean it checked the required scope and found nothing, or that it did not look far enough to know. If the system represents both cases with `false`, a precisely implemented policy can still mistake missing evidence for evidence of a violation.

**I would use Lean 4 at the boundary between evidence and decision.** A multimodal model locates what was seen or heard and where it occurred. A policy checks what those observations mean under a particular version. An enforcement layer decides whether to restrict, allow, or escalate the content. Lean can check that the decision procedure follows the constraints we formalized. Whether the model missed a disclosure, or whether we wrote the right policy in the first place, requires separate evidence.

## 1. Decide what the model can submit

Consider a hypothetical rule: for content in scope, a violation requires confirmed sponsorship and confirmed absence of a qualifying disclosure. The policy must define what qualifies. For example, it might accept a readable on-screen statement or an audible spoken statement within the first thirty seconds. If the policy changes to require audio, it should be possible to replay the same observations and get a different decision.

Ask the model for narrower claims: “the captions include a sponsorship statement,” or “a disclosure appears on screen at 13.2 seconds.” Keep the content revision, modality, time span, and a reference to the source segment. Optical character recognition can also carry a frame number or bounding box. When subtitles, audio, and images disagree, retain their sources rather than asking the model to collapse the disagreement into one Boolean. Input validation can check that a reference points to this video and that a timestamp is in range; it cannot establish that the interpretation is correct.

Give each policy fact three states: `yes` when supported, `no` when the evidence is sufficient to rule it out within the required scope, and `unknown` when coverage is insufficient or sources conflict. “Not found” can become `no` only after the coverage and evidence requirements are met. A sampled frame that misses small print, an undecodable audio track, or a missing subtitle segment is not enough on its own.

## 2. Start with a finite decision procedure

This example models one rule. `sponsored` and `disclosed` are findings derived from the evidence. `clear` only closes **this rule**; it says nothing about other policy obligations. `review` means the available findings do not settle this rule.

```lean
inductive Finding where
  | yes | no | unknown
  deriving DecidableEq

inductive Verdict where
  | clear | violation | review
  deriving DecidableEq

def assess (sponsored disclosed : Finding) : Verdict :=
  match sponsored, disclosed with
  | .no, _ => .clear
  | _, .yes => .clear
  | .yes, .no => .violation
  | _, _ => .review

theorem violation_iff (sponsored disclosed : Finding) :
    assess sponsored disclosed = .violation ↔
      sponsored = .yes ∧ disclosed = .no := by
  cases sponsored <;> cases disclosed <;> decide

theorem missing_disclosure_goes_to_review :
    assess .yes .unknown = .review := by decide
```

The first theorem covers all nine input combinations. The checker returns a violation exactly when sponsorship is confirmed and disclosure is ruled out. The second names an easy regression to miss: confirmed sponsorship with unknown disclosure goes to review. See [Propositions and Proofs][proofs] and the [Lean reference on proof validation and `decide`][validation] for the underlying tools.

| Sponsorship | Qualifying disclosure | Result for this rule | Example |
|---|---|---|---|
| Confirmed | Present | Clear | The spoken statement meets the timing and wording criteria |
| Confirmed | Absent | Violation | All disclosure channels accepted by the policy were adequately checked |
| Confirmed | Unknown | Review | The sampled images show no disclosure and the audio is unavailable |
| Unknown | Present | Clear | Even if sponsorship is later confirmed, this disclosure requirement is met |

The last row shows why one `unknown` does not always require review. If either value of the unknown fact leads to the same outcome, the rule can still be settled. If reviewers disagree with a row, change the rule and check the theorems again. Asking a model to add an undocumented exception after the checker runs would undermine the point of the exercise.

## 3. What should you replay when the policy changes?

Storing only `disclosed=yes` is insufficient. That is a finding under a particular policy. Store what was observed, when, through which modality, and what was inspected. Then replay a given evidence revision under different policy versions. If the old policy accepted visual text and the new one requires speech, do not reuse the old finding automatically. An unchecked audio track can mean review under the new policy, rather than an immediate violation.

[Download the Lean source for all three example policies](/examples/ModerationPolicies.lean) and check it with `lean ModerationPolicies.lean`. The file models the disclosure rules above and the medical teaching scenario from the companion survey. The exact clauses are illustrative and do not represent a platform's current policy.

| Example policy | What the Lean theorems check |
|---|---|
| Visual or spoken disclosure | A violation requires confirmed sponsorship and confirmed absence of a qualifying disclosure in both channels |
| Spoken disclosure only | A violation requires confirmed sponsorship and confirmed absence of spoken disclosure; unchecked audio goes to review |
| Medical teaching exception for restricted images | A violation requires a confirmed restricted image and a ruled-out teaching exception; an unknown exception goes to review |

When several rules apply, separate each rule's verdict from the enforcement action. Restricting distribution, routing to a reviewer, requesting another copy, and removing content can have different thresholds. Useful invariants include: an unconfirmed exception cannot be treated as established; one rule's `clear` cannot override a confirmed violation elsewhere; an unknown policy version cannot authorize an irreversible action. Record the triggered clauses, evidence references, policy version, and checker version to make it possible to tell what went wrong after an appeal.

## 4. Evaluate the model and the checker separately

I would start with one rule with relatively clear evidence requirements. Use public or synthetic material, run the new checker alongside human review without letting it enforce decisions, and test three layers:

1. **Evidence.** Label source segments and coverage independently. Measure missed evidence, wrong references, and how often claims can be verified. Remove key frames or part of the audio to check whether the model changes unknown findings into unjustified negatives.
2. **Rules.** Supply manually curated findings to the checker. Test the truth table, exception precedence, and version changes. Hold the content fixed and swap the policy; include pairs where the verdict should flip and pairs where it should stay the same.
3. **End to end.** Hold policy fixed and vary image quality, sound, captions, and surrounding context. Report false positives, false negatives, and review rates by slice, along with the workload that reaches a reviewer. Run both human and model findings through the same checker to help locate errors at the evidence or rule layer.

The first deployment does not need a new proof for every live decision. Check the program and its invariants before shipping a policy, run the same decision procedure online, and record enough data to replay the result. If the deployed version is a separate Python implementation, the Lean theorem does not automatically cover it. Establish equivalence separately; at a minimum, replay the same truth tables and versioned cases against both implementations.

## 5. What I would formalize first

I would start with policy scope, routing for missing evidence, exceptions, and enforcement thresholds. These are often changeable and their failures can be traced from the inputs through a clause to an action. For a question like “does this satire amount to a personal attack?”, there may be little agreement on an exact predicate. An early version can retain the evidence and disagreements and let a reviewer explain their judgment.

Formalization is useful here because it turns “did the model get it right?” into three questions: **Does the evidence support the finding? Does the finding satisfy the policy? Does the resulting action stay within its authority?** Lean helps with the parts of the last two questions we can state precisely. The model's interpretation of the evidence still needs independent evaluation on representative content.

Related reading: [Rule-conditioned content moderation: nine papers across the pipeline](/en/posts/rule-conditioned-moderation-paper-survey/) compares where policy enters a model's inputs, training, and evaluation. This article takes the next step: making decisions checkable and replayable once the rule is specified.

[proofs]: https://lean-lang.org/theorem_proving_in_lean4/propositions_and_proofs.html
[validation]: https://lean-lang.org/doc/reference/latest/ValidatingProofs/
