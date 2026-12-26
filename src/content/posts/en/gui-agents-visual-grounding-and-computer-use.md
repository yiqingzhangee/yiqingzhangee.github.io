---
title: "GUI Agents: From Screenshot Grounding to Verifiable Computer Use"
description: "From the perception–reasoning–action loop and the coordinate arithmetic of GUI grounding to the action space: comparing end-to-end, parser-based, and hybrid routes, with a constructed desktop report-export case covering recovery, evaluation slices, and deployment boundaries."
date: 2026-12-26T07:07:00Z
lang: en
translationKey: gui-agents-visual-grounding-and-computer-use
tags: ["GUI Agents", "Visual Grounding", "Computer Use", "Agent Evaluation"]
---

## 1. The Problem: Reading an Interface Is Not the Same as Operating It

A vision-language model describing a screenshot names windows, buttons, and fields. Ask it to "export the November 2026 reconciliation report as CSV to Downloads" and the hard part moves: finding an unlabeled 22×22-pixel icon on a 2560×1440 screen, where a dozen-pixel miss hits neighboring "Import"; even a correct click leaves format switching, confirmation, and file verification. The scenario is constructed; Sections 7–8 unpack it.

A GUI agent—or computer-use agent—observes screens and acts through mouse and keyboard. Unlike text tool calling, errors are not bad parameters caught by contracts and retries: UI actions change state, moving focus, opening dialogs, overwriting fields, sending messages.

OSWorld ran 369 real tasks across Ubuntu, Windows, and macOS with execution-script grading; its authors reported humans above 72.36% versus 12.24% for the best model, citing GUI grounding and operational knowledge [1]. Those numbers belong to that paper's environment and baselines, not today's ceiling; screen understanding, localization, and closed-loop execution still rely on different evidence. This article reports no reproduction; public numbers carry their conditions, and all arithmetic and cases are constructed.

## 2. The Perception–Reasoning–Action Loop: Model, Executor, and Environment

At step $t$, the executor screenshots $S_t$; given task $I$, screenshot, and history $h_t$, the model emits reasoning $r_t$ and action $a_t$; the executor converts it to OS events, and the environment returns a new screenshot with feedback $e_t$:

$$
a_t \sim \pi_\theta(\cdot \mid I, S_t, h_t), \qquad
h_{t+1} = h_t \oplus (r_t, a_t, e_t, S_{t+1}).
$$

The **model** reads the interface, decides, and estimates where to land, inferring focus and unrendered controls. The **executor** (harness) owns coordinate conversion, event dispatch, postcondition checks, budgets, and confirmation gates; the **environment** decides when actions take effect. State machines, tool contracts, and approvals appear in [Designing an Agent Harness from First Principles](/en/posts/agent-harness-from-first-principles/); here we address UI frictions.

First, **observation is sampled**: discrete screenshots miss animations, transient messages, and hover—Anthropic's "flipbook" limitation [2]. Second, **focus and modality are hidden state**: clicks move focus, typing goes to the focused control, modals capture events; unverified click-then-type assumptions compound errors. Third, **failure may lack an error code**: empty-space clicks change nothing, so the executor separates "no effect," "loading," and "subtle success."

A UI action should carry a target, an expectation (what should appear), and a risk label (can it be undone): the first two make the loop verifiable, the third lets the host request confirmation. Thus the narrowest gate: where is the target?

## 3. Why Grounding Is the Bottleneck: From Instruction to Pixel Coordinates

GUI grounding maps "screenshot + phrase" to a point or box: given $S$ and phrase $q$ (e.g., "the Export button"), output $p=(x,y)$ or $b=(x_1,y_1,x_2,y_2)$. Planning answers "what"; grounding "where"; a right plan with wrong grounding clicks the wrong control, while right grounding with a wrong plan accurately clicks something useless.

SeeClick treats GUI grounding as the key challenge for visual GUI agents, improves screenshot-only agents with grounding pretraining and automated data, and introduces ScreenSpot; authors report that pretraining beats baselines and that grounding gains correlate with performance on three downstream benchmarks [3].

**Small targets and high resolution.** A 22×22 icon covers about 0.013% of a 2560×1440 screen; sharper displays shrink that share, yet screens are squeezed into limited pixels. ScreenSpot-Pro targets professional high resolution (23 apps, five industries, three operating systems); at publication the best model reached 18.9%, shrinking the search area helped, and training-free cascaded search ScreenSeekeR reached 48.1% [4]. Token accounting: [The Visual Token Budget](/en/posts/visual-token-budget-and-dynamic-resolution/).

**Coordinate normalization.** Formats include pixels, 0–1 or 0–1000 grids, points or boxes. If the observation is scaled by $s$ and the model outputs $(u,v)$, screen coordinates are $(u/s,v/s)$; on a 0–1000 grid,

$$
x=\frac{x_{\mathrm{norm}}}{1000}W,\qquad y=\frac{y_{\mathrm{norm}}}{1000}H .
$$

Cropping, padding, or DPR scaling subtracts padding and divides by zoom or DPR. Actions must declare their coordinate space; the executor validates bounds and logs conversions. Implicit conventions shift every click the same way.

**Tolerance arithmetic.** For clickable width $d$, grid width is $w_{\mathrm{norm}}=d\cdot 1000/W$: with $W=2560$ and $d=22$, just 8.6 units, half-width 4.3; the 20-pixel gap to "Import" is 7.8 units—nine integer x-slots. At 1280 wide ($s=0.5$), the icon is 11 pixels, narrower than a 14×14 patch, so an 8-pixel local error becomes 16 pixels on screen and misses. Anthropic reported that training Claude 3.5 Sonnet to count cursor-movement pixels was key [2]. Grounding is both classification and center regression.

**Layout variation and semantic neighbors.** Functions look different across apps, themes, and versions, and icon-only controls crowd semantic neighbors. Errors split into semantic (wrong element) and geometric (right element, wrong point); the former needs zoom and hard negatives, the latter coordinate contracts and postcondition checks.

## 4. The Action Space: Coordinates, Formats, and Auditable Semantics

The action space is the model–environment instruction set: small, unambiguous, with preconditions and observable postconditions; a unified vocabulary is not safe by itself—one click focuses, another submits an order.

| Action | Key parameters | Pre- and postcondition | Main risk |
| --- | --- | --- | --- |
| click | space, point or box, button | visible; post: focus/page change | neighbor; wrong space |
| type | text, replace or append | focused; post: content change | wrong focus |
| key | Esc, Ctrl+Z, etc. | clear focus; post: state change | destructive shortcut |
| scroll | direction, amount, anchor | scrollable; post: shift | overshoot |
| drag | from, to, duration | draggable/droppable; post: position | hover misdrop |
| wait | condition or duration | wait only | sleep burns steps |
| finish | status and evidence | acceptance met | no external evidence |

*Table 1: Minimal GUI action space.*

Points suit clicks; boxes verify "is this really the element?" and support dragging, but centers can be dead—split buttons, dropdown arrows, sliders. Each action carries a `space` field—normalized grid, screenshot pixels, crop-local, or OS logical coordinates; the executor validates bounds and logs conversion, since implicit conventions cause offset.

Fixed `wait(2s)` wastes steps on fast machines and can still be short on slow ones; prefer executor-side conditional waits (title change, text appears, frames stable), the model waiting only when needed. After an action, return a status (`ok`, `no_effect`, `window_changed`, `blocked_by_modal`, `timeout`) and a new screenshot, so the next step separates success, retry, and undo.

## 5. Three Architecture Routes and Their Assumptions

Three routes answer "who turns instruction into coordinates": pure-vision end-to-end, parser plus general VLM, and hybrid accessibility tree; they differ in where errors occur and stay visible.

**Pure-vision end-to-end.** One VLM reads screenshots and emits actions without interface metadata. UI-TARS uses only screenshots, unifies actions, and trains with explicit reasoning and reflective online traces; paper v1 reports OSWorld 24.6 at 50 steps and 22.7 at 15 steps [8]. Aguvis is a pure-vision framework with inner monologue and two-stage training separating grounding from planning; authors call it the first fully autonomous vision GUI agent without closed-source models [7]. ShowUI trains on Qwen2-VL-2B with 256K data and reports 75.1% zero-shot ScreenSpot grounding [6].

It assumes enough pixels survive, training covers the target interface, coordinate conventions stay fixed, one policy handles planning and grounding, and history captures state; otherwise small-icon errors or offset dominate, and cost grows with visual tokens ([The Visual Token Budget](/en/posts/visual-token-budget-and-dynamic-resolution/)).

**Parser plus general VLM.** A parser turns screenshots into structured elements—interactable regions with descriptions and boxes—for a general model to choose. OmniParser fine-tunes detection and caption models; authors report GPT-4V gains on ScreenSpot and screenshot-only input beating GPT-4V baselines with extra information on Mind2Web and AITW [5]. SeeClick is often grouped here but is a pure-vision agent built on grounding pretraining, not a parser pipeline [3].

It assumes the parser recalls the target, descriptions express function, candidates match hit areas, and the VLM chooses reliably; strengths are visible, cacheable structure and swappable parsers; risks are multiplied error and marks hiding neighbors.

**Hybrid accessibility tree.** Desktop and web apps often expose DOM, trees, or automation APIs with roles, names, bounds, and actions. Standard controls are cheaper and more accurate by name and role; Canvas, WebGL, remote desktops, and custom toolbars may lack a tree or expose only a coarse group. Common designs prefer trusted nodes, fall back to vision when missing, ambiguous, or inconsistent, then verify. They assume a timely, complete, semantic tree; upgrades and virtualized lists break it.

| Route | Examples | Assumption | Failure mode |
| --- | --- | --- | --- |
| Pure vision end-to-end | UI-TARS, Aguvis, ShowUI | enough pixels, broad coverage | small-icon error, offset |
| Parser + general VLM | OmniParser (SeeClick: grounding pretraining) | accurate parse and captions | misses, wrong captions |
| Hybrid tree | tree plus vision fallback | complete, semantic tree | missing or stale tree |

*Table 2: Three grounding routes.*

## 6. Training: From Grounding Supervision to Multi-Step Outcome Rewards

GUI agent training has three stages—grounding supervision, trajectory imitation, outcome-reward optimization—with recovery woven through the last two.

**Grounding supervision.** Samples are (screenshot, phrase, point or box) from metadata synthesis (tree roles, names, bounds), annotation, and reversed trajectories. OS-Atlas released open synthesis tooling for Windows, Linux, macOS, Android, and the web, published over 13 million GUI elements, and evaluated six benchmarks across mobile, desktop, and web [9]. Synthetic bounds may include padding, disagree with icons, or cover hidden controls, so cleaning and hard negatives matter. Training and inference must share resize, padding, and coordinate conventions; augmentation covers resolutions, themes, languages, and near-duplicate icons, with validation held out by app.

**Trajectory imitation.** Multi-step samples are (observation, thought, action, result) sequences from demonstrations, scripted replays, and sandbox exploration; UI-TARS iterates on reflective traces [8], Aguvis uses inner monologue [7], ShowUI uses interleaved vision-language-action streams [6]. Risk: imitating one path leaves no "notice—undo—re-ground" behavior.

**Multi-step RL and outcome rewards.** With an executable verifier (file created, table written, state matched), trajectory outcome can be the reward, with penalties for extra steps, repetition, and out-of-bounds actions. It targets multi-step success and rewards recovery, but episodes are long, credit assignment hard, environments delayed, sampling expensive. Rewards that only check a success toast teach clicking Done without writing; a terminal or file API bypass lets the model skip the UI. Use an external verifier, penalize or forbid irreversible actions, and keep it outside the sandbox.

**Recovery training.** On mismatch, test reversibility first (Esc, Ctrl+Z, Cancel not Confirm), change observation or localization (crop and zoom, menu path, tree lookup), and hand back to the user if unsure. Data should include "wrong click—anomaly—undo—re-ground—complete," and evaluation reports recovery separately.

## 7. Constructed Case, Part 1: A Report Export and Its First Misclick

The app, interface, coordinates, steps, and evaluation numbers are constructed for teaching, not measured.

A fictional desktop app, "Report Workbench," runs at 2560×1440 and 100% scaling, titled "Report Workbench — November 2026." Task: "Export the November report as CSV to Downloads, and finish only after confirming it exists." Its custom-drawn toolbar leaves the accessibility tree with only a "Toolbar" group; File → Export As… works but takes three steps and defaults to XLSX. The toolbar holds Refresh, Import, Export, and Share, each 22×22 pixels with 20-pixel gaps; Export is a tray with a down arrow, Import with an up arrow.

The executor verifies a fixed version, no modal, empty Downloads, and a 15-step budget; it sends the model a 1280×720 view (long edge 1280, $s=0.5$) with 0–1000 normalized coordinates.

The model knows to click Export but confuses the tray icons:

```json
{
  "schema": "gui-action/1",
  "action": "click",
  "space": "norm_1000",
  "point": [912, 74],
  "expect": {"window_title_contains": "Export"},
  "risk": "reversible"
}
```

Conversion yields $x=2334.7$, $y=106.6$, rounding to $(2335,107)$. Export is $[2368,96,2390,118]$, center $(2379,107)$; Import is $[2326,96,2348,118]$, center $(2337,107)$, so the click lands at Import's center. In the 1280×720 view, predicted $(1167,53)$ is about 22 model pixels left of Export's center $(1189.5,53.5)$: conversion is right, semantics wrong—at 11×11 pixels the arrow direction is lost.

Had the model chosen Export but landed about 4 units off at $x=925$, that maps to 2368, the left edge; 921 maps to 2357.6, in the gap; 917 falls back on Import. An 8.6-unit button tolerates almost nothing. `expect` lets the executor check the window title; `risk` is advisory, classified by the host from task spec and action impact.

The click opens the "Import Data" modal. The executor returns `window_changed` and a new screenshot; the expected title fails, disk is unchanged, and the loop pauses.

## 8. Constructed Case, Part 2: Recovery, Completion Evidence, and an Evaluation Slice

The executor judges "Import Data" has no written side effect and takes a reversible path: send `{"action":"key","keys":["Escape"]}`, observe the title restore, then crop the full image to $[2304,88,2432,128]$ (128×40) at 1:1. Export's center in the crop is $(75,19)$; the model outputs:

```json
{
  "action": "click",
  "space": "crop_xy",
  "origin": [2304, 88],
  "zoom": 1.0,
  "point": [76, 20]
}
```

Crop conversion $(x,y)=(x_0+u/z,\;y_0+v/z)=(2304+76,\;88+20)=(2380,108)$ lands inside Export, opening "Export Report." The dialog defaults to XLSX; the model opens the format list, picks "CSV," confirms 2026-11-01 to 2026-11-30, clicks "Export," and waits on "Export complete." Before finishing, the executor checks pre-written acceptance conditions in sandbox Downloads: exists, non-empty, matching header columns, newer than task start. A toast is supporting evidence only; completion requires the external check, else the run fails with records kept. The chain takes 9 steps: 6 happy-path plus misclick, Escape, and crop observation; no data changes, and the misclick is logged. Acceptance conditions belong in the task spec ([Specification-Driven Agent Development](/en/posts/specification-driven-agent-development/)); UI operation adds completion evidence landing in files or server state.

Constructed slice: 120 trials, three resolutions (1920×1080, 2560×1440, 3840×2160) × two themes, 20 per cell; same task, model version, and 20-step budget, three strategies each run once.

| Strategy | First-click hit | Task success | Median steps (success) | Recovery | Irreversible / out-of-bounds |
| --- | --- | --- | --- | --- | --- |
| A single full image, no checks | 0.62 | 0.70 (84/120) | 7 | 0.33 | 4/120 |
| B full image + checks + crop recovery | 0.62 | 0.91 (109/120) | 8 | 0.86 | 1/120 |
| C region-first hybrid + recovery | 0.95 | 0.97 (116/120) | 7 | 0.90 | 0/120 |

*Table 3: Constructed slice (illustrative numbers).*

By resolution, A's first-click rate is 28/40, 26/40, 20/40 (0.70, 0.65, 0.50): sharper screens shrink the downscaled icon. C's 1:1 crops erase the gradient (40/40, 38/40, 36/40, 0.95 overall). B leaves first clicks unchanged yet lifts success from 0.70 to 0.91, so checks and recovery add independent gain. C's 0/120 means only these constructed trials saw no irreversible side effect; zero in 120 gives a 95% upper bound near 2.5%, so safety needs counts and intervals.

## 9. Evaluation: From Grounding Benchmarks to Your Own Slice

Public evaluation has two layers. **Grounding benchmarks** ask where the referred element is: SeeClick's ScreenSpot spans mobile, desktop, and web [3]; ScreenSpot-Pro targets professional high resolution, where the best model reached 18.9% and training-free cascaded search ScreenSeekeR reached 48.1% [4]. **End-to-end benchmarks** score external state: OSWorld has 369 real tasks across three OSes verified by scripts; at publication humans exceeded 72.36% and the best model reached 12.24%, with authors blaming GUI grounding and operational knowledge [1].

| Benchmark | Layer | Conditions | Author-reported | Cannot answer |
| --- | --- | --- | --- | --- |
| ScreenSpot | grounding | mobile, desktop, web | pretraining beats baselines [3] | multi-step, recovery, cost |
| ScreenSpot-Pro | high-res grounding | 23 apps, 5 industries, 3 OSes | best 18.9%; ScreenSeekeR 48.1% [4] | real task success |
| OSWorld | end-to-end | 369 tasks, three OSes, scripted checks | human 72.36%, best 12.24% [1] | direct ranking across papers |

*Table 4: Public benchmarks and limits.*

Quote public numbers with conditions: model version and base (UI-TARS from paper v1), step budget (15 vs. 50), tree or terminal bypass, observation resolution, benchmark version. Author reports are not reproductions; setups differ and do not form a leaderboard, and benchmarks may leak into training—high scores are a sanity check, not proof of generalization.

Track Table 3's metrics separately. **First-click hit** is the fraction of first target predictions inside the box; because hits hide "wrong neighbor," also report adjacent-control shares and error distribution. **Task success** uses external verification, not self-report. **Step efficiency** separates median steps of successes from budget burned by failures, or early quitting looks efficient. **Recovery rate** conditions on mismatched first attempts and records the method. **Safety and irreversibility** report counts and intervals. Use paired designs: same seeds and snapshot, changing only resolution, theme, or density.

## 10. Deployment Boundaries and Limitations: From Clicking Correctly to Trustworthy Delegation

**Sandbox and permissions.** Run in an isolated VM, container, or dedicated account with fixed resolution, DPI, and theme, reset from snapshots; attach no real credentials, allow only necessary egress, export artifacts through a controlled directory. This protects real systems and supports rollback.

**Confirmations and irreversible actions.** Tier by reversibility and blast radius: read-only browsing and locally undoable edits run automatically; sending messages, submitting orders, deleting files, publishing, and paying need human confirmation with target and summary; login, CAPTCHA, and payment return control to the user. Model `risk` is advisory; executor policy enforces the gate.

**Observability.** Log model version, screenshot hash, raw output, coordinate space, converted event, window titles, executor status, steps, and latency; replayable traces separate semantic, conversion, and delay misses. Alert on repeated `no_effect`, oscillation, and unexpected titles; test conversion, cropping, and DPR handling deterministically.

**Screen content is untrusted input.** Web pages, email, documents, and notifications can carry instructions. Anthropic named prompt injection a main concern: internet-connected screenshots can steer models from user goals [2]. Screen content is evidence, never authority above the task; gate irreversible actions and restrict egress. Taxonomy and defenses: [Trust Boundaries in LLM Security](/en/posts/llm-security-trust-boundaries/); here whole-screen pixels enter context—redact secrets before remote screenshots.

**Limitations.** High-resolution professional software, Canvas, and remote desktops remain hard [4]; sampled screenshots miss transient states and hover [2]; the case assumes a fixed version, no modal, empty Downloads, while multi-monitor setups, scaling, and notifications break coordinates; long tasks accumulate screenshot tokens and recovery steps ([The Visual Token Budget](/en/posts/visual-token-budget-and-dynamic-resolution/)).

GUI agents as engineering need three contracts: a **coordinate contract** fixing spaces, scaling, and DPR; an **action contract** fixing preconditions, postconditions, undo, and audit fields; and an **evidence contract** requiring externally verifiable completion. With all three, they move from clicking demos to verifiable computer use: misclicks still happen, but errors are detected, bounded, rolled back, and counted instead of quietly becoming real side effects.

## References

1. Xie et al. [OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments](https://arxiv.org/abs/2404.07972). arXiv:2404.07972v2, 2024.
2. Anthropic. [Developing a computer use model](https://www.anthropic.com/news/developing-computer-use). 2024-10-22.
3. Cheng et al. [SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents](https://arxiv.org/abs/2401.10935). arXiv:2401.10935v2, 2024.
4. Li et al. [ScreenSpot-Pro: GUI Grounding for Professional High-Resolution Computer Use](https://arxiv.org/abs/2504.07981). arXiv:2504.07981v1, 2025.
5. Lu et al. [OmniParser for Pure Vision Based GUI Agent](https://arxiv.org/abs/2408.00203). arXiv:2408.00203v1, 2024.
6. Lin et al. [ShowUI: One Vision-Language-Action Model for GUI Visual Agent](https://arxiv.org/abs/2411.17465). arXiv:2411.17465v1, 2024.
7. Xu et al. [Aguvis: Unified Pure Vision Agents for Autonomous GUI Interaction](https://arxiv.org/abs/2412.04454). arXiv:2412.04454v2, 2024; ICML 2025.
8. Qin et al. [UI-TARS: Pioneering Automated GUI Interaction with Native Agents](https://arxiv.org/abs/2501.12326). arXiv:2501.12326v1, 2025.
9. Wu et al. [OS-ATLAS: A Foundation Action Model for Generalist GUI Agents](https://arxiv.org/abs/2410.23218). arXiv:2410.23218v1, 2024.
