---
title: "Is Recursive Self-Improvement a Form of Distillation?"
description: "STaR, on-policy self-distillation, and DeepSeek-R1 show how to separate the teacher's training signal from the feedback loop that carries improvement forward."
date: 2026-12-24
lang: en
translationKey: is-recursive-self-improvement-distillation
tags: [Self-improvement, Knowledge distillation, Post-training, Reinforcement learning]
---

A model gets a math problem wrong. We could show a copy of the model the verified solution, then train the original to imitate that copy's prediction at the point where it went wrong. Or we could give the failed attempt a reward of zero and update the policy with reinforcement learning. Both procedures can repeat. Both can use the updated model to produce attempts for the next round. Only the first explicitly tries to match a teacher's prediction.

**Recursive self-improvement (RSI) can use distillation as its update mechanism. RSI itself is not a form of distillation.** Distillation asks whose behavior the student learns to imitate. Recursion asks how an improvement in one round changes the process that produces the next improvement. A paper can answer yes to both, but a loss function does not prove that the teacher gets better at teaching, and a rising score does not prove that the student is imitating a teacher.

## 1. Look at the target, not the number of models

[Hinton, Vinyals, and Dean][kd] trained a student on a teacher's soft predictions. For the same input, the teacher can give some probability to several plausible options. The student then gets more information than a label specifying the correct option. Compression is a common reason to distill a model; a smaller student is not a requirement. Different checkpoints can be teacher and student, and a single checkpoint can play both roles under different contexts.

Language-model work also uses *distillation* in a wider sense. If a teacher supplies a complete answer and the student imitates it through supervised fine-tuning (SFT), that is sequence-level distillation. The student gets the chosen answer and does not learn directly from the teacher's probabilities for alternatives at every token. Authors sometimes also call training on filtered generations from the same model *self-distillation*. Here I call it *self-training* first, and use *hard-target self-distillation* when the broader definition matters.

One useful test: remove the generated demonstrations and keep the final scores. Can you still define the same update? A policy-gradient update can use a score as a reward; the score doesn't specify a teacher distribution over actions. If you use that same score to select a trace and then fit its tokens with SFT, the trace is now a demonstration. Training on the same problems with the same answer checker can yield either mechanism.

## 2. On-policy determines who acts; distillation determines who teaches

Each token a language model generates changes the prefix it will see next. Training only on static teacher answers rarely exposes the student to its own mistakes. In [Generalized Knowledge Distillation (GKD)][gkd], Agarwal and colleagues let the student generate and ask the teacher for next-token guidance along the student's trajectory. That is one form of on-policy distillation (OPD).

Let $x$ be the problem and $y_{<t}$ the student's sampled prefix at position $t$. A forward KL distillation term can be written as:

$$
D_{\mathrm{KL}}\!\left(q(\cdot\mid x,y_{<t})\,\Vert\,p_\theta(\cdot\mid x,y_{<t})\right).
$$

Here $q$ is the teacher prediction treated as the target, and $p_\theta$ is the student being updated. *On-policy* tells us where the prefixes come from; *distillation* tells us what the student is trying to match. A fixed teacher still gives different predictions on different prefixes. As the student changes, the teacher will see a different distribution of prefixes even if its checkpoint, prompt, and rules for assembling context never change. That alone is no evidence that the teacher has learned how to teach.

## 3. A paper that does both: send the improved student back to the teacher

[Yin and colleagues' 2026 preprint][dce] is a direct example. The student sees only the problem. The teacher also sees a verified solution and instructions for giving revision guidance. Both score the same positions on the trajectory the student generated. Even with the same checkpoint, the extra context can produce a different target distribution. The student tries to learn a useful next step without seeing the solution at inference. That division of information is the basis of **on-policy self-distillation (OPSD)** here.

With a frozen privileged teacher, updates change the student's behavior but cannot put newly learned repair skills into the teacher's weights. The paper's **Dynamic Co-Evolution (DCE)** adds that connection. After each update, the new checkpoint produces the next student's trajectories and initializes the next privileged teacher. During an update the teacher supplies a detached target and receives no gradient. Between rounds it gets replaced. If the model learns to recognize and revisit a bad deduction, the next teacher can bring that ability to its guidance on similar prefixes.

The paper adds **Self-Refined Concise Learning (SRCL)** to control the extra length that revision can introduce. The model writes shorter versions of its responses, and accepted, answer-verified rewrites become training targets. DCE matches soft predictions on the same prefixes; SRCL imitates selected complete sequences. Describing the combined recipe as RSI via self-distillation is reasonable, but the two losses teach different behaviors in different ways.

For Qwen3-8B in Table 1, the authors report an aggregate **Average@12** of 30.35% for frozen-teacher OPSD, 65.76% for DCE, and 65.97% for DCE plus SRCL, across four competition math benchmarks. Mean output length is 19,046 tokens for DCE and 17,561 with SRCL. Average@12 measures average correctness over 12 samples, not the probability that at least one of the 12 is correct, as in Pass@12. The paper also compares teacher update schedules and probes how the teachers respond to the same incorrect prefixes. These comparisons are closer to testing the proposed teaching mechanism than the headline score alone. The setting still assumes access to verified solutions, and the experiment does not establish unbounded improvement or transfer to open-ended tasks.

## 4. STaR and DeepSeek-R1 show where the terminology gets slippery

The [Self-Taught Reasoner (STaR)][star] generates rationales and keeps those that yield the correct answer. On problems it missed, it can also see the answer and generate a rationale for it. It then fine-tunes from the base model and uses the new fine-tuned model to generate the next round's examples. The feedback runs through the dataset, so it does not require continuing training from the last checkpoint. This is iterative self-training, or sequence-level self-distillation under the broad definition. It supplies no teacher probability distribution on the prefix where the student's original answer went wrong.

The [DeepSeek-R1 report][r1] contains a useful contrast in a single document. Reasoning reinforcement learning on R1-Zero uses verifiable rewards. The update does not become distillation simply because the current model generated the attempts. Fine-tuning smaller Qwen or Llama models on demonstrations generated by R1, on the other hand, does qualify as sequence-level distillation. The presence of both mechanisms in the same report does not imply that the distilled model is fed back as the next teacher.

| Procedure | What the student learns from | Is this step distillation? | What changes in the next round? |
|---|---|---|---|
| Fixed-teacher GKD | Teacher distributions on student prefixes | Yes, on-policy | The student's prefixes change; the teacher stays fixed |
| STaR | Self-generated rationales selected by answer checking | Self-training; hard-target self-distillation in the broad sense | The updated generator produces the next dataset |
| DCE | Predictions from a teacher that sees the verified solution | Yes, on-policy self-distillation | The new checkpoint becomes both sampler and teacher |
| Reward-driven reasoning RL | Rewards on sampled trajectories and the resulting advantage estimates | The reward update itself is not distillation | The policy changes; effects on the improvement process need a separate test |
| Fine-tuning other models on R1 demonstrations | Teacher-generated answers | Yes, sequence-level | A one-way transfer does not close a teacher update loop |

## 5. What would show that better teaching drives the loop?

Measure two things separately: whether the student solves more held-out problems, and whether the updated teacher produces a better next student under the same budget. To measure the second, start two students at the same checkpoint. Let the old and new teachers score the same incorrect prefixes using the same verified solutions and instructions. Give their students the same training budget and compare the resulting checkpoints on held-out problem families. This is more informative than comparing two successive students that already started from different levels of ability.

Two other controls help. Let a student keep generating new trajectories while holding the teacher fixed, to see how much of the benefit comes from coverage. Then keep the same verifier but train on selected sequences or with outcome rewards alone, to see whether teacher distributions add value. Count generation, rewriting, scoring, and training in the budget. More training steps or longer inference can raise scores without improving the return on a fixed amount of compute.

There are failure cases worth checking directly. An answer checker may accept flawed reasoning that happens to land on the right number. A teacher that saw the solution may favor a next step the student cannot infer from its own context. On independently checked error prefixes, measure recovery, damage to previously correct answers, and output length. Report these by round rather than reporting only the best checkpoint. The companion piece on [evidence for recursive self-improvement](/en/posts/recursive-improvement-evidence/) extends this distinction between outcomes and mechanisms to prompts, memory, and systems that edit their own improvers.

## 6. What I would call it

Follow two paths in the diagram of any claimed RSI system. Follow the loss to see whether a model's demonstrations or predictions supply a target for imitation. Then follow the feedback across rounds to identify what persists and changes the next attempt at improvement. If you see the first path, you have evidence for distillation. If you see the second, ask whether it changes the sampler, the data, the teacher, or the improver itself. DCE has both paths: **it updates the model with on-policy self-distillation and feeds the updated model back into the teacher role.** That description says what the system actually does.

## References

- Hinton, Vinyals, and Dean. [Distilling the Knowledge in a Neural Network][kd]. arXiv, 2015.
- Agarwal et al. [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes][gkd]. ICLR, 2024.
- Zelikman et al. [STaR: Bootstrapping Reasoning With Reasoning][star]. NeurIPS, 2022.
- DeepSeek-AI. [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning][r1]. 2025 arXiv version.
- Yin et al. [Recursive Self-Improvement via On-Policy Distillation for Reasoning][dce]. arXiv preprint, September 2026.

[kd]: https://arxiv.org/abs/1503.02531
[gkd]: https://arxiv.org/abs/2306.13649
[star]: https://arxiv.org/abs/2203.14465
[r1]: https://arxiv.org/abs/2501.12948
[dce]: https://arxiv.org/html/2609.30652v1
