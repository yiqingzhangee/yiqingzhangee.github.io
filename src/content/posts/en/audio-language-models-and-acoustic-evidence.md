---
title: "Audio Language Models: Making Answers Depend on Acoustic Evidence"
description: "Use SALMONN, CLAP, and AudioCaps to understand dual encoders, windowed Q-Former compression, task overfitting, and evidence-based evaluation beyond speech transcripts."
date: 2026-12-29T01:43:00Z
lang: en
translationKey: audio-language-models-and-acoustic-evidence
tags: [Audio language models, SALMONN, Acoustic evidence, Multimodal evaluation]
---

A recording contains someone saying, “The water has boiled,” while the background contains only a brief metallic impact. A transcription system can understand the sentence without determining whether the sounds support it. Conversely, a recording with no speech may contain the event that matters. An audio language model must connect these observations to language reasoning without quietly replacing evidence with a plausible story.

This article draws on SALMONN by Tang and colleagues [1], CLAP by Wu and colleagues [2], and AudioCaps by Kim and colleagues [3]. It focuses on non-speech evidence and the task restrictions that training can introduce. Every kitchen scene, timing arrangement, and proposed experiment below is illustrative. None describes collected data or a reproduced result.

## 1. Separate spoken content, acoustic events, and interpretation

Speech recognition answers what was said. Event recognition answers what was heard. Reasoning asks which conclusions those observations support. These tasks overlap but cannot substitute for one another. Footsteps need no words to exist, while the same sentence spoken with different intonation may convey a different attitude. Recognizing a sharp sound does not establish which particular object broke.

A transcript is a lossy transformation of a waveform. It preserves lexical sequence while typically discarding pitch variation, amplitude envelopes, spatial cues, and much of the background. A language model reading the transcript cannot recover evidence already removed. Adding a label such as “noisy background” does not restore the temporal structure of individual events.

A useful answer distinguishes observation from interpretation. “Continuous running water followed by a soft impact” is an acoustic description. “Someone finished washing a cup and put it down” is an interpretation with additional assumptions. Similar sounds can arise from other actions. Fluency does not establish that those assumptions are justified.

This distinction sets the product boundary. A transcript pipeline may be cheaper and easier to audit for conversation search. A task that depends on environmental events needs the waveform or a representation that preserves them. Define the questions before selecting the model; accepting audio input is not a uniform guarantee of auditory competence.

## 2. Why dual encoders help, and what they do not guarantee

SALMONN uses a speech encoder from Whisper and an audio encoder from BEATs [1]. The former supplies representations biased toward linguistic content; the latter supplies more general acoustic information. A recording can contain words, music, and environmental events together, and a single pretraining objective need not preserve all three equally well.

Let the waveform be $a$, with encoder outputs $H_s=f_s(a)$ and $H_e=f_e(a)$. After temporal alignment, a joint representation can be written as $H=[H_s;H_e]$. The semicolon denotes combination along feature dimensions, not concatenating two recordings in time. An implementation must account for sample rates, strides, and sequence lengths rather than merely making tensor shapes compatible.

Having both branches does not ensure that the language model uses both. If most training questions request transcription, the system can continue to ignore environmental features. Both encoders may also share weaknesses on unusual timbres. Evaluate recordings with identical speech but different background events, and check whether relevant answers change with the acoustic evidence.

Caching encoder features can reduce the cost of repeated questions. The cache must identify the audio version, crop, and preprocessing configuration. Repeated questions about one unchanged recording need not repeat feature extraction. A resampled or recropped recording should not silently inherit stale features.

## 3. A windowed Q-Former converts time sequences into language inputs

Audio encoders produce long sequences that can consume substantial language-model context. SALMONN uses a window-level Q-Former to compress local features into augmented audio tokens [1]. The connector extracts representations with trainable queries; it does not first produce a definitive caption for the whole recording.

For window $w$, let its features be $H_w$ and its queries be $Q$. A simplified connector gives $Z_w=g(Q,H_w)$. Placing outputs in temporal order gives $Z=(Z_1,\ldots,Z_W)$, and the language model generates an answer conditioned on the question and audio representations:

$$
p(y\mid a,q)=\prod_j p(y_j\mid y_{<j},q,Z).
$$

These tokens remain learned representations, not an event inventory with a truth guarantee. Compression can lose brief sounds, and the downstream model must recover relationships across windows. Shorter windows may improve temporal resolution while increasing token count and cost. Average answer quality alone is insufficient for choosing the compression budget.

Test event order separately. An illustrative counterfactual exchanges two events while keeping vocabulary and other content similar. If the same narrative appears for both versions, the model may be following a familiar story template. Preserve temporal indices in the pipeline, but do not present a window number as a precise event timestamp.

## 4. Alignment training can teach a task and confine the model to it

SALMONN trains the connector and LoRA adaptation components in its language model. The public paper discusses cross-modal pretraining, instruction tuning, and an additional activation-tuning stage [1]. The issue here is how these objectives change responses, rather than the matrix algebra of low-rank updates.

A standard supervised objective is reference-answer negative log likelihood, $\mathcal L=-\log p_\theta(y^*\mid a,q)$. It rewards useful transcription or captioning. With narrow reference formats, it also rewards habitual output structures. The system may interpret every question as “transcribe this,” or offer a short event title when the user requests joint reasoning about speech and background sounds.

The SALMONN authors call this restriction task overfitting and investigate LoRA scaling and few-shot activation tuning [1]. Their findings belong to a particular model and evaluation setup. They do not imply that a few examples reliably restore every reasoning ability. Reported performance on untrained tasks also cannot replace evaluation in a new application.

Hold the recording fixed and request transcription, event description, ordering, and evidence explanation. Repeatedly returning the same caption suggests a failure to distinguish task instructions. More elaborate storytelling is not automatically an improvement: it can introduce unsupported details. Measure retention on trained tasks alongside factuality on the newly requested tasks.

## 5. CLAP supplies retrieval evidence rather than complete reasoning

CLAP uses contrastive audio–text training to bring paired representations together [2]. Given audio vector $u$ and candidate text vectors $v_i$, cosine similarity can rank descriptions. This is useful for candidate selection and for an audio-retrieval baseline.

A strong match does not verify every clause. “Water and an impact” may fit a recording; “someone washed a red cup” adds color and an actor that the sound cannot establish. Whole-sentence similarity does not inherently locate each event or determine its logical relationship to another. Displaying a ranking score as a probability requires separate calibration evidence.

| Component | Useful evidence | Unsupported direct promise |
| --- | --- | --- |
| Speech transcription | Recognizable words and order | Complete background events |
| CLAP retrieval | Relative candidate-description match | Exact probabilities or full causal explanations |
| Audio-conditioned generation | Answers organized around a question | Acoustic support for every generated detail |
| Human event annotation | Agreed categories and temporal scope | Unobservable real-world intentions |

A practical design retrieves candidates and then asks a generator which sounds support a selection and which details remain uncertain. Retrieved text is still a hypothesis, not a definitive answer to inject into the model. Running retrieval and generation independently on the same recording helps distinguish perception failure from response-organization failure.

## 6. A complete example: what do the kitchen sounds establish?

Consider an illustrative recording with running water, a reduction in that sound, and a final soft impact. The question asks whether the recording supports the statement that water has boiled. This description is a test design, not an audio sample that has already been created and evaluated.

First record observations independently: are there sustained bubbling sounds, steam-like bursts, or only running water and an impact? Next separate a spoken claim from background evidence. The speaker may refer to an event outside the microphone’s range. Not hearing boiling therefore does not logically establish that boiling did not occur.

Construct controlled variants with the same sentence over running-water, boiling, and quiet backgrounds. Then keep the background fixed and change the sentence to an unrelated one. The goal is to test whether evidence strength changes appropriately, not to train the system to contradict every speaker. Control mixing levels so that performance differences do not merely reflect audibility.

A defensible response is: “I hear running water and a soft impact, but no clearly identifiable boiling sound. This recording alone does not confirm that the water has boiled.” Failures include inventing a stove, pot material, or specific action, and treating the spoken sentence as an acoustic conclusion. Scoring observations, interpretations, and unresolved questions separately makes review more consistent.

Retain the original audio and annotation scope for review. A generated explanation is not a new ground-truth label. Record genuine annotator disagreement about ambiguous events instead of concealing it with an unexplained majority vote. This example tests evidence use; it cannot demonstrate general physical causal understanding.

## 7. Evaluate perception, instruction understanding, and evidence dependence

AudioCaps provides a public reference for audio-captioning tasks [3]. Caption quality is a starting point, but it does not independently establish temporal understanding, separation of speech and background, or appropriate uncertainty. A dataset’s label vocabulary is also not an exhaustive inventory of audible events.

Report transcription error, event recognition, temporal ordering, and factuality of open answers separately. Checking entities, events, and relations is closer to the engineering objective than a single text-similarity score. For unanswerable questions, measure appropriate abstention and distinguish it from blanket refusal caused by poor perception.

Split data by recording source or scene so that crops from one recording cannot appear on both sides of the split. Reused backgrounds, transcoded copies, and near-identical effects can inflate apparent generalization. Label synthetic mixtures explicitly and retain a separate natural-recording evaluation, since a system might learn artifacts of the mixing process.

Every specific timestamp should be traceable to the audio. Without temporal supervision or a suitable localization mechanism, the system should not claim millisecond precision. An evaluation tolerance is a scoring convention, not proof of the model’s temporal resolution. Stratify noise, overlapping speech, and weak events because an aggregate score can hide consequential failures.

## 8. Engineering choices start with an evidence-preservation budget

Compare a transcription baseline, a CLAP retrieval baseline, and an audio language model. If transcripts already solve the target task, demonstrate the benefit of another branch on questions that require non-speech evidence. If candidate retrieval works but free generation invents details, constrained selection with an explanation may be the better interface.

Cropping, resampling, and normalization affect weak sounds. Global scaling may elevate noise, while aggressive speech denoising may remove precisely the environmental event of interest. Validate preprocessing through controlled versions of the same recording. A speech-enhancement pipeline is not necessarily a sensible default for an environmental-audio task.

Maintain a minimal evidence record: the time span used by an answer, the associated event category, and whether the interpretation exceeds what is audible. This need not expose an entire recording. It should let an authorized reviewer inspect the same segment. When several windows contribute, preserve their relationship so that an observation from one segment is not attributed to another event.

Multi-turn dialogue can introduce contamination from language history. A previous guess that “someone is holding a cup” may become an assumed fact in a later answer, making the story more confident without adding acoustic evidence. Separate verified observations from generated hypotheses and allow subsequent questions to revisit the original representation. Compare independent single-turn responses with history-conditioned responses to detect accumulating errors.

For weak events, a coarse category may be more appropriate than a unique source identification. Whether it is more reliable requires comparison on the same evaluation set; a cautious explanation alone does not establish accuracy. The interface should expose the observation scope and unresolved details so users can see which evidence supports the answer.

Measure encoder, connector, and language-generation costs separately, recording audio duration and input/output text lengths. Segmenting long recordings requires an explicit strategy for cross-segment relationships. A summary that preserves only prominent events can discard the weak sound required by a later question. Retaining original or intermediate evidence is more auditable than caching only a sentence.

## 9. Limitations: sound does not uniquely determine the world

Different objects can produce similar sounds, and microphones can miss relevant events. Distinguish “sounds like” from “confirmed.” Color, identity, and actual intention usually cannot be uniquely inferred from a waveform. Language priors should not fill those gaps as facts, and increasing model size does not remove this ambiguity.

Annotation conventions introduce another limitation. Captions often describe salient foreground events and omit weak backgrounds or absent events. An incomplete caption is not evidence that an unmentioned sound does not occur. Negative examples need review, especially when they are generated from missing caption terms.

SALMONN, CLAP, and AudioCaps provide architectural, retrieval, and dataset references respectively. Combining their ideas does not constitute a validated production system. Deployment still requires checking model licenses, audio permissions, and task-specific costs. The evaluation framework here is a proposal whose effects require independent testing.

## 10. Public sources and further reading

1. Tang et al., [SALMONN: Towards Generic Hearing Abilities for Large Language Models](https://arxiv.org/abs/2310.13289), using v2 dated April 8, 2024; [public implementation](https://github.com/bytedance/SALMONN).
2. Wu et al., [Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation](https://arxiv.org/abs/2211.06687).
3. Kim et al., [AudioCaps: Generating Captions for Audios in The Wild](https://aclanthology.org/N19-1011/); [official project](https://audiocaps.github.io/).

Continue with [omni-modal models and streaming](/en/posts/omni-modal-language-models-and-streaming/) for real-time interfaces, [missing modalities and subset training](/en/posts/missing-modalities-subset-training-and-robustness/) for unavailable inputs, and [multimodal hallucination](/en/posts/vlm-hallucination-causes-and-mitigation/) for the distinction between perception failure and language completion.

<style>
  .reading-sheet table { overflow-wrap: normal; }
</style>
