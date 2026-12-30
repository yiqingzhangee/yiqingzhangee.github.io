---
title: "Should Moderation Prompts Match the Language of the Content?"
description: "What multilingual prompting studies tell us, and how to design a paired experiment that separates instruction language from policy language in content moderation."
date: 2026-12-30
lang: en
translationKey: prompt-language-and-source-language-in-moderation
tags: ["Research survey", "Content moderation", "Multilingual NLP", "Evaluation"]
---

A Chinese post says, roughly: “He said ‘it will definitely work if you take it.’ I’m quoting him to warn people against believing that claim.” Suppose a moderation policy prohibits unsupported claims about a product’s effects and allows quotations that explicitly debunk them. If the model blocks the post, it may have attributed the quoted words to the author. It may also have understood who said what and missed the exception. Now suppose translating the entire prompt from English into Chinese changes the verdict to allow. Did Chinese make the instructions easier to follow, or did the translation make the exception clearer?

Published studies show that language choice can change model performance and that the direction depends on the model, task, and labels. For moderation, an interpretable comparison keeps the content fixed and varies the instruction and policy languages independently. The post and policy above are invented; the study results below are reported by their authors.

## A prompt contains several things you can translate

“English prompt” can refer to the system message alone or to a bundle of system instructions, policy text, candidate labels, and examples. Those components perform different jobs, even when they travel in a single message.

| Component | Question it answers | Example |
|---|---|---|
| Source content | What did the author actually say? | The original post with quotation marks and context |
| Task instructions | What steps should the model take? | Attribute the claim and identify evidence for the verdict |
| Policy and label descriptions | Which conditions and exceptions govern the decision? | Unsupported claims, debunking exceptions, and rules for insufficient evidence |
| Output contract | What does the downstream system consume? | Stable JSON fields, verdict codes, and evidence quoted from the source |

Few-shot examples add another language choice. Translating the content creates another input condition: an omitted subject or an ambiguous negation can become explicit, and the translator can resolve it incorrectly. Keeping the source fixed lets you test the prompt side of the system.

## What happens when researchers use naturally written instructions?

Enomoto et al. compared English instructions, naturally written target-language instructions, and machine-translated target-language instructions at NAACL 2025. Their task data originated in the target languages, reducing the influence of translationese. In Table 1, target-language instructions generally worked better for lexical simplification, while English instructions generally worked better for machine reading comprehension. Review classification depended on the labels. With target-language labels, all three models scored higher on average with target-language instructions. With English labels, two models did better by a clearer margin with English instructions, and the third was nearly tied. [Paper, Table 1](https://aclanthology.org/2025.naacl-short.55/)

This suggests a variable worth testing in moderation. A service can emit a stable code such as `ALLOW` or `VIOLATION` while describing the meaning of those codes in Chinese. The codes support downstream parsing; the descriptions define the model’s semantic choice. The paper tested classification labels, so a moderation team would still need to measure how its own label descriptions interact with instructions.

## What do studies that hold the content fixed find?

*Cross-Lingual Prompt Steerability* compares English system prompts with system prompts in the question’s language, while keeping each question in its original evaluation language. Across the three models and benchmarks tested in English, Chinese, Spanish, French, and Hindi, matching yielded slightly higher mean accuracy and answer consistency. It also reduced variation in accuracy and output length across languages. The average performance difference was small in that benchmark suite. [Preprint, Section 4.1](https://arxiv.org/html/2512.02841v1#S4.SS1)

A study of Arabic social and news media found that English configurations generally performed better in zero-shot classification. With demonstrations, the mixed-language configuration performed best for Llama 3.1 8B. The original Arabic content was held fixed, but the conditions also varied label language. This supports treating mixed-language prompts as a candidate and leaves the isolated effect of instruction language open. [Native vs. Non-Native Language Prompting](https://arxiv.org/html/2409.07054)

Another study held French and Hindi utterances fixed for dialogue intent classification, selectively translating role descriptions, task rules, and candidate intent descriptions. The usefulness of localization varied with model and language. The researchers added the correct intent when retrieval missed it, so the comparison primarily measures selection given a candidate set that contains the answer. If a moderation pipeline retrieves policy clauses, record whether the applicable clause was retrieved and measure decision quality given that it was. [How and Where to Translate?](https://arxiv.org/html/2507.22923v1)

## Moderation also depends on whose standard is being applied

Multi3Hate comes closer to a moderation workload: annotators with different cultural backgrounds judge memes, and the study compares vision-language models against the resulting label sets. In the setting that includes captions as text, prompting in the dominant language of the target culture changed alignment with some annotator groups. The models still displayed high agreement with US annotations. This establishes differences in agreement with the annotator groups; deciding which policy a deployed system should follow requires an explicit standard. [Multi3Hate, Table 6](https://arxiv.org/html/2411.03888v1)

Consider the post at the start. A policy that exempts explicit criticism and a policy that exempts any quotation can require different answers for neutral reporting. Record separate policy versions and label examples under each one if the rules differ. To measure language alone, have bilingual reviewers check whether both versions cover the same actors, negations, exceptions, and boundary cases.

## Run a paired 2×2 experiment

Start with the same batch of naturally authored Chinese posts. Use zero-shot prompts initially, with a fixed model version, decoding setup, output schema, label order, and content boundaries. Treat translation equivalence as part of test preparation. “Exempt only explicit debunking” and “exempt quotations” will give different reference labels for some cases.

| Condition | Task instructions | Policy and label descriptions | Source content |
|---|---|---|---|
| A | Chinese | Chinese | Same original Chinese posts |
| B | English | Chinese | Same original Chinese posts |
| C | Chinese | English | Same original Chinese posts |
| D | English | English | Same original Chinese posts |

Compare A with B to estimate the instruction effect under the Chinese policy, and C with D to estimate it under the English policy. If those differences have opposite signs, report them by policy language. A versus C and B versus D estimate the effect of changing the language of the policy and label descriptions together. If that effect is large, hold the descriptions fixed in a follow-up to isolate the policy text. Repeat the experiment with naturally authored content in each language you plan to support.

## Examine disagreements before choosing a default

**Track verdict changes on the same item.** Count incorrect judgments that become correct and correct judgments that become incorrect. Report missed violations, false enforcement actions, human-review referrals, and invalid outputs. Give confidence intervals for paired differences. When several posts come from the same thread, resampling at the thread level accounts for some of the dependence between observations.

**Locate the error.** Ask for original evidence spans and the applicable clause. For the opening example, a reviewer should check whether the evidence captures both the attribution and the warning, then check whether the debunking exception applies. Add a follow-up condition that supplies the same human-selected evidence to every prompt variant. A smaller gap under that condition supports investigating evidence extraction; a persistent gap points toward rule application or output constraints. Compare the original-input and supplied-evidence conditions separately. [Related reading: Ten papers on content moderation](/en/posts/rule-conditioned-moderation-paper-survey/)

**Check where the cost falls.** Stratify by sarcasm, reported speech, code-switching, policy exceptions, and insufficient evidence. Include slice sizes so readers can judge how much weight to put on each difference. For Chinese content under a policy maintained in Chinese, a Chinese prompt is a practical baseline. For a single English policy applied across markets, start with the English policy and preserve the original content. Choose among them using per-language misses, false enforcement, review workload, and translation maintenance cost. If you evaluate translating the posts themselves, run it as a separate experiment and check whether it preserves speaker attribution and actionable evidence.
