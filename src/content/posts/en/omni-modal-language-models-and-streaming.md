---
title: "Omni-Modal Language Models: From Multimodal Inputs to Real-Time Audio-Visual Interaction"
description: "An engineering walkthrough of encoding, alignment, interaction, generation, timing, and streaming constraints in omni-modal models, with a screen-sharing support case for evaluating conflicting, missing, and desynchronized modalities."
date: 2026-12-25T01:59:00Z
lang: en
translationKey: omni-modal-language-models-and-streaming
tags: [Omni-Modal Models, Multimodal Alignment, Speech Interaction, Streaming Inference, Evaluation]
---

Adding an audio encoder to a vision-language model and routing its projector into the same language model looks like one more adapter. In live sessions, inputs arrive in blocks, screens change, users interrupt, and answers must start within a few hundred milliseconds. Interfaces attach quickly; timing, conflict, and latency do not vanish. This article covers omni-modal input understanding and real-time audio-visual interaction; image-generation tokenizers, embedding retrieval, and video world models are linked at the end.

## 1. Why Another Adapter Is Not Enough

A vision-language model has a modality encoder, a connector, and a language-model backbone. Images are static and complete, answers are text, and encode-project-concatenate handles many tasks. Audio, video, and speech break three premises.

Input is incomplete: live audio arrives in blocks, screens update on change, users interrupt; the model must judge with partial evidence and let later blocks revise.

Output is not only text: speech needs prosody and timbre, playback takes time, and audio token rates exceed text by over an order of magnitude, so pacing is its own problem.

Supervision is not equivalent: captions teach "there is a cat," not "the bark comes from the right" or "this sentence was spoken at 10:02 while the screen shows a 10:02 submission." Timing, conflict, and interruption need synchronized data.

Survey [1] splits omni-modal models into encoding, alignment, interaction, and generation, with alignment pretraining and instruction tuning. The map describes interfaces, not capability: identical components can differ in whether evidence is truly used.

## 2. Encoders and Tokenization: Turning Continuous Signals into Readable Sequences

Raw signals must become sequences. Continuous encoding uses pretrained encoders—a vision Transformer for frames, a speech encoder for waveforms; discrete encoding quantizes signals into codebook indices so the model predicts audio or visual tokens like words.

AnyGPT unifies speech, text, images, and music with discrete tokens, unchanged architecture [8]; Unified-IO 2 tokenizes images, text, audio, and actions into one space with a single encoder-decoder [7]; Moshi's Mimi uses residual vector quantization, distilling semantics into the first acoustic level [3].

Qwen2.5-Omni processes audio and vision in blocks, giving perception to encoders and long-range modeling to the language model [2]. Output length is a compression choice: frame rate, pooling, and tokens per frame set visible temporal resolution.

Let modality $m$ produce $r_m$ tokens per second; over a window of $T$ seconds, context grows by:

$$
N(T)=\sum_m r_m T .
$$

Illustrative: a speech codec at 12.5 frames/s with 8 codebooks yields 100 tokens/s; a screen at 1 fps with 64 tokens/frame yields 64 tokens/s; chat adds about 4 tokens/s. One minute grows by about 10,080 tokens, audio near 60%; cost depends on rates and compression, not modality count.

Granularity mismatch starts here: a text token is a word or subword, a vision patch a local region, an audio frame about 80 ms, while tasks care about "one click" or "one beep." A persistent banner is caught at 1 fps; a 150 ms beep may fall between frames.

## 3. Alignment and Interaction: A Shared Interface Is Not Joint Reasoning

Alignment addresses the interface. Continuous models train a projector or embedding layer on modality-text pairs:

$$
\min_{\phi}\ \mathbb{E}_{(x,y)\sim\mathcal{D}_{X\text{-}Text}}
\left[-\log p_\theta\big(y\mid \phi(\mathrm{Enc}_X(x))\big)\right].
$$

Only the connector or embedding updates; the backbone stays frozen. Multi-branch projection gives each modality a connector; single-branch shares one; discrete encoding aligns via expanded vocabulary and embeddings [1]. Pre-aligned encoders in one space let image-text data transfer other modalities, making text a low-cost hub.

A text hub has limits. Paired descriptions capture concept co-occurrence, not relations, time, or causality: a dog on the left and a bark on the right do not say where the sound came from. Text rarely records the second or tone; concept alignment is necessary, not sufficient for joint reasoning.

Interaction happens inside the language model. Input concatenation puts modality and text tokens in one sequence for self-attention to exchange information; another injects features into intermediate layers so evidence re-enters the backbone [1]. A query compressor summarizes long sequences with fixed queries, controlling length but averaging away detail in long video or multi-speaker audio.

Early, mid, and late fusion are conflated. Separate stages: early input concatenation, cross-modal attention or layer injection in the backbone, separate output decoding. Parameter sharing is not early fusion; check whether evidence changes the output.

Position encoding is part of alignment. Qwen2.5-Omni interleaves audio chunks and video frames and proposes time-aligned multimodal rotary position embeddings (TMRoPE), locating blocks by timestamp, not arrival order [2]. Time must enter representations before attention; guessing correspondence later is too late.

## 4. Generation: How Text and Speech Streams Share the Work

Generation has three routes [1]: text-driven (describe, then speech synthesis or Text-to-X), modality-token-driven (predict audio tokens, then decode), representation-driven (hidden states projected into a decoder or diffusion condition). Real-time speech depends on how streams couple and where latency sits.

Qwen2.5-Omni's Thinker-Talker separates them: Thinker generates text; Talker is a dual-track autoregressive model reading Thinker hidden states to produce audio tokens; a sliding-window DiT cuts first-packet delay [2]. Authors report speech instruction following close to text on MMLU and GSM8K and state-of-the-art results on OmniBench and AV-Odyssey; reports are under specific settings.

Moshi models dialogue as speech-to-speech generation with two parallel streams for user and model speech, removing explicit turns; Inner Monologue predicts time-aligned text tokens before audio tokens [3]. It always listens and sounds, speech or silence, with author-reported latency of 160 ms theoretical, about 200 ms practical [3]. The cost is learning when to speak and handling overlap.

Mini-Omni adds streaming speech via text-instructed speech generation and batch-parallel inference [4]; authors call it the first end-to-end, open-source real-time speech interaction model [4]. GPT-4o's system card describes one end-to-end network for text, vision, and audio, with audio responses as fast as 232 ms, 320 ms average [5].

A schematic objective makes decoupling concrete:

$$
\mathcal{L}=\mathcal{L}_{\text{text}}+\lambda\,\mathcal{L}_{\text{speech}} .
$$

When one head predicts text and high-bitrate audio tokens, vocabulary size, sequence length, and error tolerance differ sharply, so gradients pull against each other. A separate speech module conditioned on text hidden states is a compromise: streams may desync, and truncation needs handling.

## 5. Time, Granularity, and Conflict: Three Structural Mismatches

Time has four synchronization scales: sampling clock, event boundary, semantic reference, and causal lag. "Click now" may precede the action by half a second; a dropped object is seen before heard, physical delay rather than misalignment. Separate capture time from arrival time:

$$
\delta=(t_a^{\text{cap}}+\Delta_a)-(t_v^{\text{cap}}+\Delta_v),
$$

where $t^{\text{cap}}$ is capture time and $\Delta$ is encoding and transport delay. Arrival-order concatenation lets $\delta$ drift with jitter; writing capture time into position encoding, reordering by timestamp, or dropping stale blocks is more direct.

Granularity mismatch spans quantity, semantics, and hierarchy: audio token rates far exceed text; codec frames do not map to phonemes, vision patches do not map to words; scene judgment needs coarse summaries, while locating a transient error needs fine events. Uniform compression cannot serve both; use a global track plus event segments.

Conflict is the third mismatch. Modalities may be complementary, redundant, or conflicting (the user says a refund succeeded yesterday while the screen shows a submission today still processing). Models often show modality bias, following the stronger or better-trained channel. Fixed-weight fusion

$$
\hat{y}=\arg\max_y \sum_m w_m \log p(y\mid e_m)
$$

is unreliable when reliability shifts: an old screen recording, live faint speech, or a pasted typo. Treat conflict as detectable: estimate each source and freshness, and allow "inconsistent" or a clarification request.

Missing modalities are common: muted microphones, black or paused screens, occlusion, packet loss. Training on complete inputs alone makes the model rely on the easiest channel and fabricate when it is missing; missing branches belong in training and evaluation.

Negative transfer and catastrophic forgetting occur after training: new modalities update shared parameters and can hurt old ones. The survey lists training efficiency, forgetting, low-resource modalities, long context, modality bias, and temporal alignment as main challenges [1]; its summary table suggests most omni-modal models still trail specialized ones on unimodal understanding, though settings differ. Mitigations: modality mixing, replay, adapters, staged training; see [Continual Learning](/en/posts/continual-learning-retention-and-replay/).

## 6. Training: What Alignment Pretraining and Instruction Tuning Each Solve

Alignment pretraining builds the interface: input alignment trains connectors or embeddings on modality-text pairs; output alignment appears only for non-language outputs. Modality-token routes train an expanded head with discrete-token loss; representation routes constrain text generation, output-to-decoder condition distance, and denoising loss; text-driven routes need none [1]. Key assumption: text-semantic translation makes modalities interoperable.

Instruction tuning teaches joint use: unimodal instructions cover one channel; cross-modal instructions require two or more, mixed or introduced by curriculum [1]. If a cross-modal question is answerable from text alone, the model learns to ignore audio and video; only a necessary-modality set, where no single channel suffices, forces joint reasoning.

Data imbalance compounds: image-text pairs are abundant; synchronized audio-video-text triples and real duplex dialogue are scarce. Synthesis helps (templates, LLM-generated QA, speech synthesis, Text-to-X [1]) but adds template bias, metadata errors, and artifacts; report real and synthetic data separately.

Streaming data leave another gap: public corpora are mostly offline clips, lacking overlap, interruptions, pauses, background voices, and synchronized "describing while operating a screen" samples. Moshi's parallel streams [3] and Mini-Omni's speech instruction data [4] cover parts, but real interaction remains hard to cover; offline-QA tuning often fails not by misunderstanding but by not knowing when to speak or stop.

## 7. A Complete Illustrative Case: Screen-Sharing Support Session

The following is a **fictional teaching case**; all numbers are illustrative, not measurements.

A user shares a screen, speaks, and types in chat for 60 seconds. The screen shows a refund page: order A7-2048-97, submitted 10:02, status "processing." The user says, "I clicked refund yesterday, the page said it succeeded, but the money never arrived." Chat pastes order A7-2048-91: "this is the order." A background voice announces another number.

The channels are not simply right or wrong: voice is user memory, screen is system state, chat is user input. "Yesterday, succeeded" versus "today 10:02, processing" could mean misremembering, mistaking submission for success, or another order's recording; the chat order differs by one digit, possibly a typo or another order. The background voice is not the customer.

With Section 2's assumptions, 60 s of audio is about 6,000 tokens; screen at 1 fps about 3,840; 12 keyframes about 768; chat about 40. Totals: about 9,880 uniformly, 6,808 with change detection, audio near 90%. Compressing the screen alone does not fix the budget; audio bitrate or hierarchical summaries matter more.

| Channel | Example | Rate | Time basis | Action |
| --- | --- | --- | --- | --- |
| Screen | Refund page, order | 1 fps × 64 tokens | Capture | Change detection, redaction, timestamps |
| Voice | Statement, background voice | 12.5 fps × 8 codebooks | Frames, endpoints | Separation, endpointing, duplex |
| Chat | Order number | ~4 tokens/s | Send time | Quote, cross-check screen |

Reply in three steps: state verifiable facts (10:02 submission still processing; order numbers differ by one digit); ask whether the user means A7-2048-91 or A7-2048-97; give a conditional next step (screen order: processing, 1-3 business days; chat order: request details or query the system). Do not assert whether the refund succeeded or repeat "yesterday succeeded."

To start "Let me check the order on your screen" within 1.5 s after the user stops, an illustrative budget:

| Stage | Budget (ms) |
| --- | --- |
| Uplink | 80 |
| Endpointing | 200 |
| Audio encoding | 60 |
| Prefill | 150 |
| First text | 120 |
| First speech packet | 160 |
| Decode buffer | 140 |
| Total | 910 |

Total 910 ms leaves about 590 ms for jitter, retries, and longer screen encoding. Tradeoffs: 100 ms endpointing reacts faster but cuts users off more often; larger decoding blocks improve quality but delay the first sentence; with 160 ms chunks, barge-in stops within about one chunk.

Missing-modality branches: if the screen stalls or goes black, say so and ask the user to dictate or retry; if the mic is muted, fall back to chat and keep screen evidence; without an order number, answer from screen and voice only and mark it unconfirmed.

## 8. Evaluation: Turning Conflict, Missing Modalities, and Desync into Controls

Evaluation most easily fails by testing only complete, consistent inputs: the model answers from the strongest channel and scores well without using the others. Minimum control: a four-way sample—original, remove a key modality, replace it with a conflict, shift time; only changes matching causal expectations show reliance.

Separate metrics: after removal, accuracy should fall toward "missing information" with uncertainty or a request; after conflict, test detecting it, locating its source, and answering safely; after time shift, check event binding against offset; the original confirms normal quality is intact.

Public benchmarks are a start: Qwen2.5-Omni reports OmniBench, AV-Odyssey [2]; Unified-IO 2 reports GRIT and 35+ benchmarks [7]; AnyGPT reports results close to specialized models [8]. Protocols differ; many items are solvable from one modality, and benchmarks do not label necessary-modality sets.

Live interaction needs evaluation beyond offline benchmarks: interruptions, overlapping speech, long silences, background voices, pause/resume, jitter. Metrics include first-packet and steady-state latency, barge-in reaction, false-interrupt rate, intelligibility, and token growth; mean latency hides tails, offline WER hides turn-taking failures.

Three habits: fix model version, prompt template, chunk size, and timestamp policy; report by noise, language, device, and missing type; compare paired variants with grouped confidence intervals, and hold out data when tuning thresholds.

## 9. Latency, Cost, and Streaming Constraints

Four cost entries: input token growth (audio and screen push context up; long sessions need rolling windows or hierarchical summaries); attention and cache (longer context raises prefill and KV-cache cost; see [Attention Resource Tradeoffs](/en/posts/attention-resource-tradeoffs/)); output (a few text tokens/s versus hundreds of audio tokens/s); systems (dual models such as Thinker-Talker add weights and scheduling overhead, and concurrency retains per-session state).

Streaming reduces to three parameters: input chunk size, endpointing, output chunk size. Smaller input chunks cut first-packet latency but shorten encoder context; shorter endpointing responds faster but cuts users off more often; smaller output chunks improve barge-in but shorten acoustic context. Full duplex must model silence and overlap: Moshi's parallel streams always listen and sound, speech or silence [3], at the cost of training coverage; turn-based pipelines move the problem into voice activity detection and scheduling.

The table compares representative systems from public reports by design orientation and author claims, not a unified benchmark; differing tasks, data, sizes, and latency definitions prevent ranking.

| System | Input→output | Key design | Streaming | Author-reported highlight | Boundary |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-Omni [2] | Text/image/audio/video→text+speech | Block encoders, TMRoPE, Thinker-Talker, sliding-window DiT | Streaming input, text, speech | Speech instruction following close to text (MMLU, GSM8K); OmniBench, AV-Odyssey reported best | Version/benchmark specific; no arbitrary-load guarantee |
| Moshi [3] | Speech→speech | Mimi RVQ, two parallel streams, Inner Monologue | Full duplex, always listening/sounding | 160 ms theoretical, ~200 ms practical | Speech only; latency defined in its system |
| Mini-Omni [4] | Audio/text→text+speech | Text-instructed speech, batch-parallel inference, VoiceAssistant-400K | Streaming speech | First end-to-end open-source real-time speech model (author claim) | Speech-centric; robustness needs review |
| AnyGPT [8] | Speech/text/image/music→multiple | Discrete tokens, unchanged architecture | Offline any-to-any | Close to specialized models; 108k instruction samples | Not real-time duplex; quantization loss |
| Unified-IO 2 [7] | Image/text/audio/action→multiple | Shared token space, one encoder-decoder | Offline understanding/generation | State of the art on GRIT; strong on 35+ benchmarks | Breadth, not low-latency dialogue |
| GPT-4o [5] | Text/audio/image/video→text/audio/image | One end-to-end network (system card) | Real-time speech | 232 ms minimum, 320 ms average audio response | Closed; architecture undisclosed |
| Gemini 1.5 [6] | Text/image/video/audio→text | Long-context multimodal | Long-context understanding | Near-perfect cross-modal retrieval; >99% to 10M tokens | Not real-time duplex; long context is not streaming |

Read the boundary column first. Omni-modality has no single capability scale: some systems excel at live speech, some at modality breadth, some at long context, and some only convert modalities offline. State modality necessity, timing constraints, and output form before choosing.

## 10. Limits, an Engineering Checklist, and Conclusions

Structural limits remain. Definitions inflate: treating video as frames does not create temporal modeling or cross-sensory interaction; the survey bounds omni-modal models by multiple non-language modalities and their interaction [1]. Evaluation lags: benchmarks under-cover conflict, missing modalities, desync, interruption, and long sessions. Data is scarce: synchronized triples and real duplex dialogue are far rarer than image-text pairs. Compression tensions persist: long context demands compression while temporal localization and transient events demand detail. Safety and privacy: screen sharing holds personal data; voice spoofing complicates verification.

Checklist:

1. Label necessary-modality sets so no single channel suffices;
2. Define the timestamp contract: capture, arrival, chunking, reordering;
3. Specify conflict policy: which facts follow which channel, when to clarify or refuse;
4. Design missing-modality fallbacks and cover them in evaluation;
5. Run per-modality regression before and after adding a modality;
6. Track first-packet, steady-state, barge-in, concurrency, and token cost separately.

Reading path: [AI Foundations for Engineers](/en/posts/ai-foundations-for-engineers/); [Attention Resource Tradeoffs](/en/posts/attention-resource-tradeoffs/); [Choosing Open-Weight Embeddings](/en/posts/open-embeddings-across-five-modalities/); [World Models: From Generated Video to Trustworthy Action Consequences](/en/posts/world-models-from-video-to-control/); [Continual Learning: Retention, Fisher Constraints, and Replay](/en/posts/continual-learning-retention-and-replay/).

Closing: the bar is not more encoders, but verifiable joint judgments when evidence arrives at different rates, conflicts, goes missing, and users interrupt, plus knowing when to ask and when to stop. Writing that into interfaces, training objectives, and evaluation samples matters more than a larger model.

## References

1. Jiang et al., [From Specific-MLLMs to Omni-MLLMs](https://arxiv.org/abs/2412.11694), 2025.
2. Xu et al., [Qwen2.5-Omni Technical Report](https://arxiv.org/abs/2503.20215), 2025; [model card](https://huggingface.co/Qwen/Qwen2.5-Omni-7B).
3. Défossez et al., [Moshi](https://arxiv.org/abs/2410.00037), 2024; [repository](https://github.com/kyutai-labs/moshi).
4. Xie and Wu, [Mini-Omni](https://arxiv.org/abs/2408.16725), 2024.
5. OpenAI, [GPT-4o System Card](https://arxiv.org/abs/2410.21276), 2024.
6. Gemini Team Google, [Gemini 1.5](https://arxiv.org/abs/2403.05530), 2024.
7. Lu et al., [Unified-IO 2](https://arxiv.org/abs/2312.17172), 2023.
8. Zhan et al., [AnyGPT](https://arxiv.org/abs/2402.12226), 2025.
