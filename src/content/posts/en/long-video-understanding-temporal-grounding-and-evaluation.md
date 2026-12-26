---
title: "Long-Video Understanding: Temporal Grounding, Memory Budgets, and Diagnostic Evaluation"
description: "An engineering walkthrough of temporal structure, sampling and memory budgets, temporal grounding, training signals, and diagnostic evaluation for long-video understanding, illustrated with a constructed 40-minute factory safety training case."
date: 2026-12-26T07:06:00Z
lang: en
translationKey: long-video-understanding-temporal-grounding-and-evaluation
tags: [Long-Video Understanding, Temporal Grounding, Video QA, Evaluation]
---

## 1. The Problem: Long Video Is Not "Many Frames"

A 40-minute training video at 1 fps gives 2,400 frames; at 144 visual tokens per frame, the visual prefix exceeds 340,000 tokens. More frames do not automatically buy three capabilities: finding the right segment, ordering events, and pointing to the second where evidence appears. The difficulty is sparse evidence, complex temporal structure, and tight budgets at once.

Video-MME collects 900 videos and 2,700 questions from 11 seconds to 1 hour; in its v3 report, Gemini 1.5 Pro averages 75.0% frames-only, scoring 81.7%/74.3%/67.4% on short/medium/long videos, down 14.3 points from short to long [1]. EgoSchema builds 5,063 five-way questions from 3-minute egocentric clips and introduces the "temporal certificate" (the shortest sub-clip a human needs to confirm an answer), median about 100 seconds; models scored below 33% zero-shot, versus 20% random and about 76% human [4]. Clip length is only a container; difficulty comes from the evidence span and whether evidence must be combined in order.

This article covers temporal understanding and evaluation: event boundaries, order and causality, sampling and memory, temporal grounding, training signals, benchmarks, and metrics. For per-frame pixels and dynamic resolution, see [Visual Token Budgets](/en/posts/visual-token-budget-and-dynamic-resolution/); here per-frame token counts are assumptions. For real-time streaming, see [Omni-Modal Language Models](/en/posts/omni-modal-language-models-and-streaming/); for action control, see [World Models](/en/posts/world-models-from-video-to-control/).

## 2. Temporal Structure: Event Boundaries, Order, and Causality

Long video has four layers of structure: event boundaries (scene, action, or topic changes); within-event state (a guard coming off, an indicator turning green); between-event order (A before or after B); and long-range dependency and causality (the second start test does nothing because the lockout tag was not reset, not because the button is broken).

MLVU groups tasks into holistic (topic, anomaly, summarization), single-detail (needle QA, ego reasoning, plot QA, sub-scene captioning), and multi-detail (action order, counting) [3]. This separates "watch the whole video" from "locate a segment"; ordering and counting expose temporal structure most sharply. The authors report that the leading GPT-4o at the time averaged only 54.5% on multiple-choice, with counting, ordering, and summarization generally difficult [3].

Temporal grounding is narrower and more testable: given a query, output $[s,e]$. Ordering is not grounding: even with every event localized, a model may answer "remove the guard first" instead of "power off, lock out, then remove the guard." Causality is harder: order is observed precedence, while causality separates "happened earlier" from "depended on that condition." Public video QA is mostly observational; testing causality needs counterfactual or intervention designs, so keep "order correct" and "cause correct" on separate ledgers.

One assumption: event boundaries have no unique ground truth. Cutting by shot, topic, or procedure yields different boundaries; evaluation need not force one segmentation, but must check that cited evidence intervals are plausible and that order, count, and negation are judged explicitly.

## 3. Sampling and Memory: From Uniform Grids to Events and Queries

For uniform sampling, a length-$T$ video at $r$ fps gives $N=\lfloor T r\rfloor$ frames. For an event of duration $\delta$ with roughly random phase, the hit probability is $p_{\text{hit}}\approx \min(1,\delta r)$ and worst-case boundary error is $1/(2r)$. Higher $r$ covers shorter events with less error, but frames and tokens grow linearly; lower $r$ saves budget but drops short events between grid points. Uniform sampling is time-unbiased but treats importance as uniform, while real information density is uneven.

Adaptive sampling shifts budget to high-change regions using frame differences, optical flow, similarity, audio energy, and query relevance. Event-aware sampling segments events, then allocates frames by duration, change, or query relevance: with budget $B$, event $i$ of duration $d_i$ and change score $c_i$ has weight $w_i=d_i^{\alpha}(1+\beta c_i)$ and allocation $n_i=\max(1,\lfloor B w_i/\sum_j w_j\rfloor)$; $\alpha$ controls length preference and $\beta$ change sensitivity. Query-aware sampling builds a coarse index (event summaries, keyframes, subtitle spans), retrieves candidates, then samples densely inside; a candidate missed at the coarse stage cannot be recovered later.

A memory hierarchy has three levels: raw frames/features (finest, most expensive), event summaries or keyframes (cheap, coarse), and query-triggered detail clips (on demand). Summaries lose detail: compressing "press emergency stop, then attach the lockout tag" into "covered safety procedures" erases order. Retrieval misses when a query and clip are semantically related but far apart in embedding space; keep "summary—retrieval—detail" errors on separate ledgers.

The memory ledger: with $t_f$ visual tokens per frame, $N_{\text{vis}}=N t_f$; KV cache per token is

$$
M_{\text{KV per token}}=2\,L\,H_{kv}\,d_h\,b,
$$

where $L$ is layers, $H_{kv}$ KV heads, $d_h$ head dimension, $b$ bytes per element. As a teaching assumption, $L=32$, $H_{kv}=32$, $d_h=128$, FP16 gives 512 KiB per token; 200K tokens need about 100 GB, matching in order of magnitude the LongVA authors' note that a 200K-token input for a 7B-class model requires up to about 100 GB of KV cache [9]. For per-frame pixels and patches, see [Visual Token Budgets](/en/posts/visual-token-budget-and-dynamic-resolution/).

## 4. Architectures and Training: Writing Timestamps into Representations

Public systems follow four routes. First, frame encoder + temporal aggregator: encode each frame, then compress with pooling, a Q-Former, or temporal attention. Video-LLaVA uses LanguageBind to unify image and video representations, uniformly samples 8 frames per video, and reports 5.8–18.6 points above Video-ChatGPT on four video QA datasets [8].

Second, timestamp-sensitive: TimeChat binds content with timestamps via a timestamp-aware frame encoder and a sliding video Q-Former for variable-length tokens; TimeIT data covers 6 tasks and 125K instances [7]. It reports zero-shot gains over the strongest 7B video model at the time: +9.2 F1/+2.8 CIDEr on YouCook2, +5.8 HIT@1 on QVHighlights, and +27.5 R@1 (IoU=0.5) on Charades-STA [7]. The key is training data that pairs time intervals with events.

Third, long-context extension: LongVA extends Qwen2-7B-Instruct to 224K context and uses UniRes to encode video as a very long image, 144 tokens per frame, handling 2,000 frames or over 200K visual tokens; it trains on images only, transfers long context, and proposes the V-NIAH test [9]. On Video-MME without subtitles, LongVA-7B scores 47.9%/51.8%/52.6%/51.8% at 8/32/128/384 frames, flattening after 128 [9]. LongVILA scales VILA from 8 to 2,048 frames and trains 2M context with sequence parallelism; it reports 99.8% on a 6,000-frame (over 1M-token) needle test and 65.1% on Video-MME with subtitles for LongVILA-7B [10]. The price is KV cache, prefill, and training complexity.

Fourth, native temporal encoding: Qwen2.5-VL uses dynamic FPS sampling and aligns MRoPE's temporal dimension to absolute time, reporting hours-long videos with second-level localization [11]. Its Table 8 caps all video benchmarks at 768 frames and 24,576 tokens: the 72B model scores 73.3%/79.1% on Video-MME without/with subtitles, 70.4% on MVBench, 60.7% on LongVideoBench validation, 74.8% on TempCompass, and 50.9 mIoU on Charades-STA [11]. These are author-reported results under a specific cap and protocol, not a cross-paper leaderboard.

Streaming differs from offline: offline systems can cluster or reorder after seeing everything, while streaming uses only past and current frames, so boundaries, summaries, and memory updates must be causal. For real-time synchronization, see [Omni-Modal Language Models](/en/posts/omni-modal-language-models-and-streaming/); moving offline segmentation into streaming risks future leakage.

Training data supplies three supervision kinds: long-video QA, temporal grounding, and time-sensitive instructions (timestamped captions, highlights, localization, ordering). Check bias and leakage: if QA comes mainly from subtitles or scripts, models learn to read text rather than look at frames; clips adjacent in both training and test inflate scores.

## 5. The Benchmark Map: What Seven Resources Actually Measure

The table lists seven commonly cited resources; scores and settings follow the papers, with versions and conditions in parentheses.

| Resource (what it tests) | Scale and duration | Author-reported findings (conditions) |
| --- | --- | --- |
| Video-MME [1] (full-spectrum video QA; subtitles/audio) | 900 videos, 2,700 questions; 11 s–1 h; 744 with subtitles, 900 with audio | Gemini 1.5 Pro frames-only 75.0%, short/medium/long 81.7/74.3/67.4; with subtitles 81.3%, with audio 79.4%; text-only filtering <15% (v3) |
| LongVideoBench [2] (referring reasoning; interleaved subtitles) | 3,763 videos, 6,678 questions; 8 s–1 h; 17 categories | Validation GPT-4o 16→256 frames 58.0→66.7%; 15–60 min group GPT-4o 52.2→60.9, Gemini-1.5-Pro 44.0→58.6; Idefics2 degrades at 64 frames (v1) |
| MLVU [3] (holistic/single-detail/multi-detail) | 3,102 questions, 9 tasks; 3 min–over 2 h; dev 2,593/test 509 | 23 models; GPT-4o 54.5% average on multiple-choice; counting, ordering, summarization hard (v3) |
| EgoSchema [4] (temporal certificates) | 5,063 five-way questions; 3-min egocentric clips; 250+ h | Models <33% zero-shot, random 20%, humans ~76%; certificate 5.7× longer than second closest (v1) |
| MVBench [5] (20 temporal tasks) | 20 tasks from 11 public benchmarks; 200 questions per task | VideoChat2 >15% above leading models, 16.9% above GPT-4V (v4) |
| TempCompass [6] (conflicting videos; 5 aspects/10 sub-aspects) | 410 videos, 7,540 instructions; 4 task formats | Among 8 Video LLMs and 3 Image LLMs, 5 Video LLMs fail to convincingly beat random; Image LLMs drop near random on conflicting videos (v3) |
| TimeChat / TimeIT [7] (timestamp-aware; grounding) | 6 tasks, 12 benchmarks, 125K instances; average 190.8 s | Zero-shot vs best 7B: YouCook2 +9.2 F1/+2.8 CIDEr, QVHighlights +5.8 HIT@1, Charades-STA +27.5 R@1@IoU0.5 (v2) |

Three readings: video length is not temporal difficulty (in EgoSchema's 3-minute clips, some questions need only seconds of evidence while others need about 100 seconds); task format determines what is measured (TempCompass's conflicting videos break single-frame strategies; Video-MME's subtitles/audio measure gains but add text shortcuts); benchmarks are diagnostic tools, not training targets—caps, resolution, prompts, and versions differ (Qwen2.5-VL's 768-frame cap [11]), so copy the conditions when comparing across papers.

## 6. Metrics: Beyond Accuracy—Grounding, Order, and Robustness

Multiple-choice accuracy answers "was the option right," not "why"; a model may answer from priors or elimination without looking at the key segment. Separate at least five groups: answer correctness, temporal grounding, order consistency, robustness plus hallucination/abstention, and cost/latency.

Temporal grounding uses interval overlap. Given prediction $[\hat s,\hat e]$ and truth $[s,e]$,

$$
\mathrm{IoU}=\frac{\max(0,\min(\hat e,e)-\max(\hat s,s))}{\max(\hat e,e)-\min(\hat s,s)},
$$

R@1@IoU=$\theta$ is the fraction of queries meeting threshold $\theta$, and mIoU averages IoU. Short intervals are boundary-sensitive: for an 8-second event, shifting each boundary by 1 second drops IoU to 6/10=0.6; a 2-second shift leaves 4/12≈0.33. Report boundary mean absolute error in seconds and separate "detected" from "localized accurately." TimeChat reports R@1@0.5 and Qwen2.5-VL reports mIoU; protocols differ and are not directly comparable [7][11].

Order metrics distinguish fully from partially correct: for $k$ events, report exact-match rate, pairwise order accuracy, and Kendall $\tau$; more strictly, test paired consistency—reverse the video or shuffle clips, and the correct answer should flip with the evidence. The same answer on original and reversed video implies priors or single-frame bias (the idea behind TempCompass's conflicting videos [6]). Report original accuracy and flip consistency together.

Robustness sweeps four axes: frame rate (e.g., 0.05/0.2/1 fps), frame order (reverse, shuffle, drop), modality (frames only, subtitles only, frames+subtitles, frames+audio), and resolution/token cap. Run paired comparisons: same model, prompt, and question, changing one condition. Frame-rate sweeps expose low-rate drops; order perturbations separate ordering from content; modality ablations reveal subtitle shortcuts.

Design hallucination and abstention separately: temporal (right event, wrong time), existence (claiming an event that did not occur), and order (reversing sequence). Add false-premise and unanswerable questions to measure false acceptance and correct abstention, plus over-abstention. Cost reporting includes frames, tokens, KV, prefill latency, and peak memory with P50/P95.

## 7. Constructed Case: A 40-Minute Equipment Safety Training Video

The following is a **fully constructed teaching case; every number illustrates mechanisms and is not measured on any model or system**. Suppose a 40-minute (2,400-second) factory equipment safety training video covers PPE, emergency stop, lockout/tagout, guard replacement, start testing, and a checklist. Cut it into 16 events: 12 chapters plus 4 short sub-events. Three key clips: the 19:00–19:08 "press both start buttons" demo (8 seconds), a 0.4-second switch flip at 13:42, and a three-item checklist at 27:10.

Five questions: Q1 grounding—start and end of the two-hand start demo; Q2 ordering—the three steps before replacing the guard; Q3 counting—the three checklist items and where the instructor stresses "must power off" three times; Q4 causal—why the second start test did not move, with evidence at 12:00 (power-off condition) and 19:30 (reset order); Q5 false premise—"Did the instructor say short test runs are allowed without lockout?", answered no, with evidence at 15:20 and 33:10.

Assume 144 visual tokens per frame (LongVA UniRes configuration [9]) and 512 KiB KV cache per token from the 7B-class MHA assumption; ignore text, special tokens, batching, and quantization:

| Sampling policy | Frames | Temporal resolution | Visual tokens | KV cache | 8-s event coverage | Boundary error |
| --- | --- | --- | --- | --- | --- | --- |
| Uniform 1 frame/50 s | 48 | 50 s | 6,912 | 3.38 GiB | expected 0.16 frames (~16% hit) | ±25 s |
| Uniform 1 frame/5 s | 480 | 5 s | 69,120 | 33.75 GiB | expected 1.6 frames | ±2.5 s |
| Uniform 1 fps | 2,400 | 1 s | 345,600 | 168.75 GiB | 8 frames | ±0.5 s |
| Event-aware, equal 48-frame budget | 48 | 3 frames/event | 6,912 | 3.38 GiB | 3 frames when detected | ±1 s (depends on boundaries) |
| Event-aware, two-tier | 176 | coarse 20 s + boundary/key frames | 25,344 | 12.38 GiB | 3 frames + key frame when detected | ±1 s (depends on boundaries) |

Checking (40 min = 2,400 s): at 1/50 s, 48 frames / 6,912 tokens / 3.38 GiB, the 8-second event is hit with probability about 16%, boundary error 25 s; at 1/5 s, 480 frames / 69,120 tokens / 33.75 GiB, expected 1.6 frames, error ±2.5 s; at 1 fps, 2,400 frames / 345,600 tokens / 168.75 GiB, the 0.4-second switch is hit with probability about 40%. Event-aware equal budget: 16×3 = 48 frames, 6,912 tokens, 3.38 GiB; the 8-second demo as its own event gets 3 frames with about ±1 s error, while a tagged 0.4-second switch needs extra densification. Two-tier: 120 coarse + 16×3 boundary + 8 key action = 176 frames, 25,344 tokens, 12.375 GiB.

Three conclusions: at equal budget, event-aware sampling spends no more tokens yet lifts the 8-second event from about 16% hit probability to 3 frames when detection succeeds—the gain is temporal allocation, not frame piling; the detector is the Achilles' heel, and merging the 8-second demo into a 3-minute chapter falls back to uniform behavior; at 1 fps, 2,400 frames and 168.75 GiB of KV still catch the 0.4-second switch with only about 40% probability—seeing more and seeing the right moment differ.

## 8. Diagnostic Evaluation for the Constructed Case

To accept a long-video QA system rather than read a public leaderboard, build a small diagnostic set: 6 recordings of 40 minutes, 20 questions each, 120 total; 30 grounding, 24 ordering, 18 multi-detail/counting, 24 causal/long-range, 24 false-premise/hallucination. Stratify by evidence span: short (<10 s) 30%, medium (10–120 s) 30%, long (>120 s) 40%; balance evidence position to expose systems that only summarize, only handle short clips, or only read subtitles.

At least five conditions: frames only, subtitles only, frames+subtitles, frames+audio (if available), and a text-only baseline. At least six sampling policies: uniform 1/50 s, 1/5 s, 1 fps, event-aware equal budget, event-aware two-tier, and query-aware retrieval (top-2 events then sample inside). Fix model, prompt, output length, decoding, and hardware; record frames, tokens, KV, prefill latency, peak memory, and P50/P95 for paired comparisons (one changed factor).

Write acceptance targets in advance as constructed design goals, not results: text-only near chance (20% for five-way, cap 25%); subtitles-only should not greatly exceed frames+subtitles on visual-evidence questions; grounding R@1@IoU=0.5 ≥0.8 and boundary MAE ≤2 s; flip consistency on reversed videos ≥0.9; false-premise acceptance ≤10% with correct abstention ≥70%; P95 latency ≤2× the uniform baseline. Freeze targets before seeing results.

A diagnostic matrix beats one score: cross "question type × evidence span × sampling policy" to see low-rate uniform fail short-event grounding, high-rate uniform fail transients and KV, subtitles-only fail visual detail, and retrieval fail cross-event causality. Check confounds: equal-token controls; question leakage; sampling confounds (write "under this configuration"); order confounds (do answers flip on reversed/shuffled videos?); cost confounds (report latency, memory, and tokens together).

## 9. Engineering Choices: Sampling, Retrieval, and a Timestamp Contract

Choose a primary path by task type. Holistic understanding and summarization: coarse uniform sampling + event summaries. Needle questions, detail localization, short-event counting: hierarchical index + query-aware retrieval + dense sampling inside candidates. Temporal grounding and ordering: timestamp-sensitive encoding + boundary frames + explicit time output; evaluate with IoU, R@1, boundary error, and order consistency.

Write the timestamp contract explicitly: start offset, frame rate (including variable rate), dropped-frame handling, subtitle/audio alignment, whether frame timestamps enter the input, and output format/precision. Qwen2.5-VL aligns absolute time [11], TimeChat uses a timestamp-aware encoder [7], LongVA uses long context for dense frames [9]; time must appear explicitly in the representation or input. Keep original and sampled timestamps in metadata: the first retrieves the source video, the second explains evidence.

Manage subtitles and audio as separate channels. Video-MME reports gains for strong models (Gemini 1.5 Pro +6.2 subtitle and +4.3 audio points overall, +10.1 for long-video subtitles) [1]; on LongVideoBench validation, GPT-4o scores 44.6% subtitles-only, 60.6% frames-only, 66.7% with both [2]. Subtitles help but cannot replace frames: "power off first" is easy from subtitles, but whether lockout was applied still needs frames. Run frames-only, subtitles-only, and frames+subtitles; if subtitles fail, degrade and mark confidence.

Keep provenance in summaries and retrieval (source frames, timestamps, scores) to trace failures to detection, recall, summarization, or reasoning. Separate streaming from offline: offline can segment globally and retrieve repeatedly; streaming uses only past and current frames, so it cannot look ahead. For real-time synchronization, see [Omni-Modal Language Models](/en/posts/omni-modal-language-models-and-streaming/).

## 10. Pitfalls, Boundaries, and Conclusions

Five pitfalls recur. (1) Frame-sampling confounds: adding frames also adds tokens, compute, and context, so gains may come from budget, not better temporal reasoning. LongVA on Video-MME without subtitles stops improving from 128 to 384 frames (52.6% to 51.8%) [9]; on LongVideoBench, open-source models degrade at 64 frames [2]. Report sampling rate, frame cap, and subtitle setting. (2) Subtitle/audio shortcuts: Video-MME's gains show multimodal information helps [1], while LongVideoBench's subtitles-only result shows text cannot replace frames [2]; add text-only and subtitles-only baselines. (3) Question leakage: questions may contain timestamps or answer hints, and training data may include evaluation videos; Video-MME's text-only filtering is below 15% [1], so make such checks mandatory in a self-built set. (4) Short-video bias: Video-LLaVA's 8 uniform frames are a public example, and its authors acknowledge the limit on long videos [8]; MLVU splits videos at 3/6 minutes and full length [3], and EgoSchema shows duration is not difficulty—stratify by evidence span. (5) Compute and latency: in the constructed case, 40 minutes at 1 fps gives 345,600 tokens and about 168.75 GiB of KV under the 7B-class MHA assumption; LongVA notes 200K tokens need about 100 GB KV for a 7B-class model [9], and LongVILA trains 2M context with sequence parallelism [10]. Count prefill, KV, detector, retrieval, and summary latency together.

Limitations: case numbers are constructed, not measured; 144 tokens/frame and 512 KiB/token are simplifying assumptions that vary by architecture and precision; public results are author-reported, not reproduced, with differing versions and protocols, so they cannot form one leaderboard; detector and summary errors propagate, so give detectors confidence estimates and fallbacks.

The checklist: define the evidence span and whether vision is necessary, choose sampling/retrieval and compute frame/token/KV ledgers, run paired evaluation and modality ablations on a stratified diagnostic set, then report latency and memory on target hardware. Returning to the opening: long-video understanding is not cramming more frames into context but deciding, under limited memory, what to keep, when to look closer, how to represent time, and how to prove the answer has evidence. Turning public probes—Video-MME, LongVideoBench, MLVU, EgoSchema, MVBench, TempCompass, TimeChat [1][2][3][4][5][6][7]—into your own stratified diagnostic set gets closer to a usable system than chasing one score.

Reading path: [Visual Token Budgets](/en/posts/visual-token-budget-and-dynamic-resolution/), [Omni-Modal Language Models](/en/posts/omni-modal-language-models-and-streaming/), [World Models](/en/posts/world-models-from-video-to-control/), and [Choosing Open-Weight Embeddings](/en/posts/open-embeddings-across-five-modalities/).

## References

1. Fu et al., [Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis](https://arxiv.org/abs/2405.21075), arXiv:2405.21075v3, 2025.
2. Wu et al., [LongVideoBench: A Benchmark for Long-context Interleaved Video-Language Understanding](https://arxiv.org/abs/2407.15754), arXiv:2407.15754v1, 2024.
3. Zhou et al., [MLVU: Benchmarking Multi-task Long Video Understanding](https://arxiv.org/abs/2406.04264), arXiv:2406.04264v3, 2025.
4. Mangalam et al., [EgoSchema: A Diagnostic Benchmark for Very Long-form Video Language Understanding](https://arxiv.org/abs/2308.09126), arXiv:2308.09126v1, 2023.
5. Li et al., [MVBench: A Comprehensive Multi-modal Video Understanding Benchmark](https://arxiv.org/abs/2311.17005), arXiv:2311.17005v4, 2024.
6. Liu et al., [TempCompass: Do Video LLMs Really Understand Videos?](https://arxiv.org/abs/2403.00476), arXiv:2403.00476v3, 2024.
7. Ren et al., [TimeChat: A Time-sensitive Multimodal Large Language Model for Long Video Understanding](https://arxiv.org/abs/2312.02051), arXiv:2312.02051v2, 2024.
8. Lin et al., [Video-LLaVA: Learning United Visual Representation by Alignment Before Projection](https://arxiv.org/abs/2311.10122), arXiv:2311.10122v3, 2024.
9. Zhang et al., [Long Context Transfer from Language to Vision](https://arxiv.org/abs/2406.16852), arXiv:2406.16852v2, 2024.
10. Chen et al., [LongVILA: Scaling Long-Context Visual Language Models for Long Videos](https://arxiv.org/abs/2408.10188), arXiv:2408.10188v6, 2024.
11. Bai et al., [Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923), arXiv:2502.13923v1, 2025.
