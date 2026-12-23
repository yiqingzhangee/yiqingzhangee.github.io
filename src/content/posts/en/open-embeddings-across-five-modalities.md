---
title: "Choosing Open-Weight Embeddings for Text, Images, Video, Audio, and Time Series"
description: "Compare open-weight models for text, images, video, audio, and sequences, with separate guidance for numeric time series and discrete event logs."
date: 2026-12-23T15:58:13+08:00
lang: en
translationKey: open-embeddings-across-five-modalities
tags: [Embedding, Representation Learning, Multimodal AI, Retrieval]
---

One video can have five useful kinds of neighbors: text about the same subject, a photograph of the same object, a clip of the same action, a recording of the same sound, and a sensor window with a similar vibration pattern. All five can be encoded as floating-point vectors. Each, however, asks the system to keep a different kind of information. Making the vectors all 768 dimensions wide gives them a common shape, but no shared meaning.

This survey uses representative checkpoints available from Hugging Face as of December 2026. Each can generate features locally, subject to the access and license terms listed below. “General purpose” means that a frozen model can support several downstream tasks, with suitable pooling or a small head where necessary. It does not imply equal usefulness for every task in the modality. The benchmark figures are from published model cards or papers. They are neither a new experimental run nor a live leaderboard.

## 1. Define the relationship you want to retrieve

An embedding pipeline makes four decisions: how to prepare the input, how to encode it into token or patch features, how to pool those features, and how to compare the resulting representations. Training determines which distinctions the encoder tends to keep. Pooling determines which of those distinctions make it into the index. A global image vector can be useful for finding similar objects, while spatial features are easier to use when the task turns on where a part appears. An average over an entire recording can capture the acoustic scene and still miss a short alert.

| Task | First candidates | Control to keep |
|---|---|---|
| Search Chinese, English, or cross-language text | MiniLM for short text; BGE-M3 and Qwen3-Embedding-0.6B for document search | BM25; separate dense from hybrid retrieval |
| Search images by image or text | DINOv2 for visual search; CLIP first and then SigLIP 2 for text-to-image search | Distinguish same instance, same category, and text relevance |
| Find an action or search for a moment in video | Start with frames; VideoMAE for research, then V-JEPA 2 or Qwen3-VL as the task demands | Framewise image embeddings under the same frame budget |
| Search by what an audio clip sounds like | CLAP HTSAT Unfused; HuBERT or wav2vec 2.0 for speech features | Fixed windows; test ASR plus text embeddings for spoken meaning |
| Find numeric sequences with similar shapes or states | MOMENT, Chronos‑2 encoder | Summary statistics, standardized Euclidean distance, or DTW |
| Find similar behavior or process paths in event logs | Transition counts and frozen MiniLM; try FIM-PP or a small GRU when timing matters | Shuffle events, remove time gaps, and keep the observation window fixed |

Within-modality search can use independent indexes. Cross-modal dot products require encoders trained or otherwise aligned to share a space, such as the paired image and text branches of SigLIP 2. Another approach is to search separate indexes and fuse ranks. Normalizing all vectors to unit length does not make their scores interchangeable.

**Prefer the smaller model when quality is close.** Set an acceptable gap for the task in advance, for example 0.01 absolute nDCG@10. Check critical slices and use a paired confidence interval to rule out a loss greater than that margin. If the interval is too wide, gather more evidence. M and B in the tables denote millions and billions of parameters. Counts are rounded from model cards or Hugging Face weight metadata; where necessary they are estimated from the published size or FP32 weight files. Counts for paired encoders cover the complete checkpoint. Measure the resources used by a single deployed branch separately.

## 2. Text: compare dense retrieval before adding lexical signals

| Checkpoint | Output and access | Best starting point |
|---|---|---|
| [Multilingual MiniLM-L12][minilm] · 118M | 384 dimensions; 128 tokens in the card's configuration; Apache-2.0 | Low-cost baseline for short text; test long documents and asymmetric retrieval separately |
| [EmbeddingGemma][gemma] · 303M | 768 dimensions, with 512/256/128 options; 2048 tokens; gated under Gemma terms | Short inputs and devices with tighter memory budgets |
| [Multilingual E5 Large Instruct][e5] · 560M | 1024 dimensions; 512 tokens; query instructions and masked mean pooling; MIT | Short multilingual retrieval tasks with a clear query intent |
| [BGE-M3][bge] · about 0.57B | 1024-dimensional dense output plus sparse weights and ColBERT multivectors; 8192 tokens; MIT | Hybrid search across semantic queries, names, and exact identifiers |
| [Qwen3-Embedding-0.6B][qwen] · 596M | 1024 dimensions, truncation from 32 to 1024; 32K context; Apache-2.0 | Multilingual and instruction-aware retrieval; move to 4B or 8B only if quality warrants it |

In the **May 2025 multilingual MTEB comparison** reproduced in Qwen's model card, Qwen3-Embedding-0.6B and BGE-M3 score 64.33 and 59.56 on Mean(Task), and 64.64 and 54.60 in the retrieval column. The order reverses for bitext mining: 72.22 versus 79.11. Within the Qwen family, moving to 4B and 8B raises the reported retrieval scores to 69.60 and 70.88. Those numbers are a useful comparison under one reported benchmark setup. They do not answer whether adding BGE-M3's sparse channel pays off in your corpus, or whether moving up a size is worth the latency.

Start with the same chunk boundaries and candidate pool. Use Qwen's model-card query instruction and its separate document convention. With BGE-M3, retrieve using `dense_vecs` first, then measure what `lexical_weights` or its multivectors add. Consider an illustrative query: “When can I roll back error E1142?” A dense model may retrieve a relevant rollback guide. A lexical branch can rescue the release note that actually contains the identifier. Report exact-term and paraphrase queries separately so that the average does not hide the value of either branch.

Here is a minimal extraction example adapted from the Qwen model card. For an experiment, pin the weight revision and `sentence-transformers` version, and store the query template with the results.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
queries = model.encode(
    ["How do I roll back the latest release?"], prompt_name="query",
    normalize_embeddings=True,
)
docs = model.encode(
    ["Select the previous stable release when a deployment fails.",
     "How to add a deployment environment."],
    normalize_embeddings=True,
)
scores = queries @ docs.T
```

## 3. Images: test visual neighbors and text relevance separately

| Checkpoint | Feature extraction | What to test |
|---|---|---|
| [DINOv2 Base][dino] · 87M, Apache-2.0 | Last-layer CLS for a 768-dimensional global vector; patch tokens for spatial features | Visual neighbors or a frozen classification probe; no native text branch |
| [DINOv3 ViT-B/16][dino3] · 86M, gated under the custom DINOv3 license | Keep CLS and spatial patch features separate | A similarly sized visual candidate once access and use terms have been checked |
| [CLIP ViT-B/32][clip] · about 151M; OpenAI project uses [MIT][clip-license] | Paired 512-dimensional projections | Smaller text-to-image baseline; test multilingual relevance, local details, and fine print separately |
| [SigLIP 2 Base Patch16 224][siglip] · 375M, Apache-2.0 | Checkpoint processor and paired image and text feature outputs | Text-to-image search and open-vocabulary classification; test what it adds over CLIP |

The self-supervised DINO approach and the image–text training used by SigLIP 2 make different first bets. Two backpacks that look alike but have different serial numbers can be hard negatives when the task is to identify the same item. Both can be positives for a text query such as “backpack with reflective strips.” The [SigLIP 2 paper][siglip-paper] evaluates cross-modal retrieval, classification, and dense vision tasks. These measurements cannot tell you which model will be best at finding the same physical item in your catalog.

Use a benchmark such as revisited Oxford or Paris for instance retrieval, and report mAP under a named protocol. Use COCO or Flickr30k for paired image–text Recall@K, with the search direction stated. Start with the prescribed preprocessing and a global vector. If an edge marking or a small object matters, compare aspect-ratio preservation, local crops, or multivectors on that subset. Keep a perceptual hash baseline for near-duplicates. If the query depends on words in the image, OCR plus a text index is also a useful separate test.

## 4. Video: check that the task actually needs time

| Checkpoint or method | Feature extraction | What to test |
|---|---|---|
| Framewise SigLIP 2 or DINOv2 | Mean of frame vectors, or index frames individually | Low-cost baseline; the mean is invariant to frame order |
| [VideoMAE Base][videomae] · 94M including the pretraining head; CC BY-NC 4.0 | Extract encoder tokens from 16 frames and pool consistently | Smaller native-video research baseline; no paired text branch |
| [V-JEPA 2 ViT-L, 64 frames][vj] · 326M, MIT | Video processor and `get_vision_features` for spatiotemporal tokens; mean pooling as a first clip representation | Frozen features for action recognition or video-to-video search; no paired text branch |
| [Qwen3-VL-Embedding-2B][qvl] · about 2.13B, Apache-2.0 | Official `Qwen3VLEmbedder.process`; shared space for text, images, and video; up to 2048 dimensions | Text-to-clip search and mixed candidates; compare against framewise image–text retrieval first |

“Taking a part out” and “putting a part in” can contain remarkably similar frames. Include examples with reversed order or competing actions when direction matters. The [V-JEPA 2 paper][vj-paper] offers evidence for learned video representations, including action understanding. A trained probe's accuracy shows what can be decoded with that head; it does not measure nearest-neighbor retrieval with raw pooled vectors. The Qwen3-VL card reports MMEB‑V2 Video RET of 53.9 for 2B and 58.7 for 8B, and Video MRET of 53.3 and 56.1. Those figures compare sizes on the same reported table. They cannot be placed on the same scale as V-JEPA's action classification results.

For a frozen probe, start with action labels from Something-Something V2. For text-to-video retrieval, use a named MSR-VTT split and a fixed query direction. Add annotated time intervals for your own video corpus and report moment-level Recall@K or temporal intersection over union. Index long videos as timestamped windows so a result can point to a location. Hold the frame budget fixed and vary temporal coverage: 32 frames from ten seconds and 32 frames from a minute are different inputs. Measure decoding, frame selection, the forward pass, and lookup separately. If people search for what they heard, evaluate the audio track independently.

## 5. Audio: keep acoustics, spoken meaning, and music distinct

| Checkpoint | Output and access | Best starting point |
|---|---|---|
| [LAION CLAP HTSAT Unfused][clap-small] · about 154M | Paired audio and text projections in 512 dimensions; Apache-2.0 | Smaller starting point for text-to-sound search |
| [LAION Larger CLAP General][clap] · about 194M | Same output width of 512; Apache-2.0 | Larger generalist comparison; adopt it if measured quality improves |
| [wav2vec 2.0 Base][w2v] · about 95M / [HuBERT Base][hubert] · about 94M | Hidden temporal features from 16 kHz audio; pool valid positions; Apache-2.0 | Speech acoustics and frozen probes; not a replacement for audio–text alignment |
| [MERT-v1-95M][mert] · about 95M | Layerwise temporal features via its processor; CC BY-NC 4.0 | Music research; choose a layer on validation for the target task |

For CLAP, prepare 48 kHz input with the checkpoint processor and use `get_audio_features` and `get_text_features`. Check the return type in the Transformers release you pin before extracting the projection. Someone saying “it's raining” and the sound of actual rain may satisfy different queries. To search what was said, transcribe with a public ASR checkpoint such as [Whisper Small][whisper], then embed the transcript with a text model. To retrieve an alarm with no words, use the audio branch. For music, decide whether relevance means timbre, genre, or another recording of the same composition.

AudioCaps or Clotho gives a starting point for caption-to-audio and audio-to-caption retrieval. ESC-50 provides a classification check under its published folds. Evaluate speech-content retrieval on transcript relevance, rather than assuming a low word error rate guarantees a good ranking. For long recordings, compare whole-clip pooling with overlapping windows and the best window score. Split by original recording where possible, so excerpts of a single source do not appear on both sides.

## 6. Numeric time series: forecasting skill does not establish retrieval quality

Here “sequence” means numeric time series with regular sampling or a defensible alignment. Decide if relevance depends on shape, absolute amplitude, phase, trend, or predictive behavior. Two vibration traces with the same shape and a tenfold difference in amplitude can be positives for pattern matching and negatives for a machine-state diagnosis.

| Checkpoint or baseline | Feature extraction | What to test |
|---|---|---|
| [MOMENT-1-base][moment] · 113M, MIT | `MOMENTPipeline` with `task_name='embedding'` and a validity mask; defaults to pooling across channels and patches; the implementation can keep unpooled features | Fixed-window transfer; check whether channel averaging discards sensor identity |
| [Chronos‑2][chronos] · 119M, Apache-2.0 | Official `Chronos2Pipeline.embed` gives per-variate, per-patch features and scaling information; aggregate valid history patches and exclude register and masked output tokens | Similar parameter count to MOMENT; choose based on task results and multivariate requirements |
| Non-neural baseline | Mean, variance, slope, autocorrelation; standardized Euclidean distance or DTW | Expose scale effects, shifts, and the cost of alignment |

The [Chronos‑2 forecasting results][chronos-paper] and the [tasks studied for MOMENT][moment-paper] tell you why each encoder deserves a test. They do not establish retrieval quality for an arbitrary pooling rule. A nearest-neighbor classifier or frozen probe on named UCR/UEA splits is one check. A separate graded retrieval set is needed when “similar” has a task-specific meaning. Split by entity and time to prevent overlapping windows or nearby observations from appearing across splits. Report performance on missing samples, short windows, and scale changes. When absolute magnitude matters, keep separately calibrated amplitude features.

## 7. Event sequences: preserve type, order, and elapsed time

Clickstreams, orders, and process logs record what happened and when. The observations need not be evenly spaced. Represent an event as `(event type, time since the previous event, optional attributes)`. “View → add to cart → order” and “view → order → add to cart” have the same event counts, yet describe different paths. Even with the same order, buying ten seconds after adding an item to the cart may call for different neighbors than buying three days later. Passing integer event IDs directly to a numeric time-series model imposes a magnitude relationship those IDs do not have.

| Approach | Weights, size, and license | Vector extraction |
|---|---|---|
| Counts and transitions | No neural parameters | Concatenate event frequencies, directed adjacent-event counts, and gap buckets grouped by event type. Start with cosine similarity |
| [Multilingual MiniLM-L12][minilm] | 118M, Apache-2.0, downloadable | Serialize types and gaps into short text with a fixed vocabulary, then extract a 384-dimensional vector. Window sequences over the default 128 tokens to avoid silently dropping key events |
| [Qwen3-Embedding-0.6B][qwen] / [BGE-M3][bge] | 596M / about 570M; Apache-2.0 / MIT; both downloadable | Encode the same event text into separate 1024-dimensional spaces. Qwen accepts a task instruction for natural-language queries; BGE-M3 can also emit sparse weights |
| [FIM-PP][fim] | About 16.1M from Hub weight metadata, MIT, downloadable; this checkpoint supports up to 22 event marks | The native output is conditional intensity. Fix the support set, event vocabulary, time unit, and future time grid, then flatten the predicted intensities into a derived vector |
| Small GRU or [RecBole SASRec][sasrec] | Requires training; size depends on vocabulary and hidden width. RecBole's implementation is MIT | A GRU can add event and gap embeddings and return the last valid hidden state. SASRec suits item-ID histories: use the last valid position's vector. Its standard implementation uses positions and does not directly encode elapsed time |

At 16.1M parameters, FIM-PP is smaller than MiniLM, but its vector describes a different relationship: which events are likely to happen next and on what timescale. MiniLM can instead compare the meanings of event labels and descriptions. The intensity vector has one entry for every combination of event type and time grid point. If you use cosine distance, retain total intensity as a separate feature and test whether it matters: normalization can erase a change in overall activity. Keep the support set fixed and exclude information after the query cutoff. The model card's loading workflow runs custom code; inspect the implementation and pin the revision for reproducibility.

The [FIM-PP paper][fim-paper] studies conditional intensity inference across processes. The [FEP preprint][fep] evaluates next-event category and time on 50 held-out logs and reports that FEP leads the foundation models it compares. Its FIM-PP comparison maps tail activities to “other” when the dataset exceeds the 22-mark limit. These are event prediction results, so they do not rank embeddings for similarity search. For opaque identifiers, start with counts and then test a small GRU. For example, with 512 event types, 16 gap buckets, and input and hidden widths of 64, additive embeddings and one biased PyTorch GRU layer yield about **59,000 encoder parameters**, excluding the prediction head. This is a configuration estimate, not a pretrained checkpoint or a benchmark result.

For retrieval, start with a public process log such as [BPI Challenge 2012][bpi]. Query with the prefix observed up to a cutoff. Decide whether relevance means the same process branch, a similar pace, or the same eventual outcome. Keep prefixes of a case within one split, separate train and test by time, and hold the candidate pool fixed for Recall@10 and nDCG@10. Run one control that permutes events without changing counts and another that changes elapsed times without reordering events. Use the smallest method that meets the quality and cost targets on the slices that matter.

### Option 1: using Qwen3-Embedding-0.6B with event names alone

The input is a `list[str]` already in occurrence order. Standardize synonymous event names, then write one name per line. Omit timestamps, gaps, counts, and position numbers. If an event occurs more than once, keep each occurrence in its original position rather than deduplicating or adding a count. The first two sample sessions swap “add to cart” and “place order,” so you can check whether the model distinguishes their order. Use `sentence-transformers` 5.x and a `transformers` version supported by the [Qwen model card][qwen].

```python
from sentence_transformers import SentenceTransformer

def serialize(events):
    return "\n".join(events)

sessions = [
    ["view product", "add to cart", "place order"],
    ["view product", "place order", "add to cart"],
    ["view product", "add to favorites", "leave page"],
]
docs = [serialize(session) for session in sessions]

qwen = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
index = qwen.encode(docs, prompt="", normalize_embeddings=True)

# Incoming session: reuse the index formatting and prompt.
incoming = ["add to cart", "place order"]
similar_query = qwen.encode(
    [serialize(incoming)], prompt="", normalize_embeddings=True,
)
similar = similar_query @ index.T

# Natural language to session: instruct the query and reuse the same index.
task = "Retrieve sessions that match the event names and order described in the query."
query = qwen.encode(
    ["Find sessions where adding to cart came before placing an order"],
    prompt=f"Instruct: {task}\nQuery: ",
    normalize_embeddings=True,
)
search = query @ index.T
```

**Integration:** Batch-encode historical sessions offline and store each vector with its `session_id`. Keep the original event list for verification. At query time, encode the incoming list in the same format and retrieve the top K vectors by dot product, which equals cosine similarity for unit vectors. Exclude the query's `session_id` if it is already indexed. Pin the event vocabulary, model revision, and windowing policy. Start with 1024 dimensions; if you try `truncate_dim=256`, use that width on both sides. Split long sessions at event boundaries to avoid truncating key events.

Sessions with reversed order can still score similarly. If adding to cart before ordering is a strict requirement, check the original list for an ordered pair. A condition such as “within one minute” cannot be recovered from names alone.

### Options 2 and 3: MiniLM and BGE-M3

Reuse the `docs` from above. **Try the 118M MiniLM first for short sessions.** If it meets the quality target, keep it. Compare Qwen or BGE-M3 when longer windows or exact terms such as product identifiers and error codes matter. The BGE-M3 example also requires `FlagEmbedding`.

```python
from FlagEmbedding import BGEM3FlagModel

mini = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
mini_index = mini.encode(docs, normalize_embeddings=True)  # [sessions, 384]
mini_similar = mini_index[0] @ mini_index[1:].T

bge = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)
bge_index = bge.encode(docs, max_length=512)["dense_vecs"]  # [sessions, 1024]
bge_similar = bge_index[0] @ bge_index[1:].T
```

The BGE-M3 dense baseline does not use Qwen's query template. For exact terms, test `return_sparse=True` and its `lexical_weights` separately, and report dense and hybrid retrieval scores on different rows. Compare the models on the same event windows first and check each tokenizer's resulting lengths. If windowing is needed, cut at event boundaries and fix how scores are aggregated, for example by taking the best window score. Changes to time units, the event dictionary, or windowing define a new experiment.

## 8. Turn the shortlist into a controlled experiment

1. **Record the embedding contract.** Pin weights, code, and licenses. Record input units, crop or slice strategy, feature layer, pooling, normalization, dimensions, and distance function. Treat changes to the query template or window definition as separate runs.
2. **Control the data and the search.** Start with a small public benchmark to validate the extraction path, then use an annotated sample with your own relevance rules. Hold splits and candidate pools fixed. Measure exact vector search before approximate nearest neighbors so the index does not obscure the encoder comparison.
3. **Report quality and cost together.** Use Recall@10 and nDCG@10 for ranked retrieval, with mAP or moment localization where needed. Keep probe scores in a separate table. Record decoding, encoder latency, index bytes, and end-to-end p95. When comparing compressed vectors, hold the quantization policy fixed or explicitly sweep it.
4. **Keep hard cases visible.** Include domain terminology, small visual markings, reversed actions, short sounds, and missing or rescaled time-series values. Ask whether preprocessing dropped the evidence, the representation lost it, or the index failed to retrieve it. For small samples, use intervals grouped by query or source.

For an illustrative million float32 vectors, 1024 dimensions take about 4.10 GB and 256 dimensions take about 1.02 GB, before indexes, metadata, and replicas. Matryoshka-trained outputs let you test that trade-off directly; keeping an arbitrary prefix of an ordinary vector is a different experiment. Video and audio multiply the number of vectors when one item becomes many windows. Measure that increase alongside the width of each vector.

The useful output is a small decision table per task: checkpoint, extraction rule, common failures, and the cost of improving them. With that evidence, decide which tasks benefit from a shared space and which need an independent encoder and index.

## 9. Public sources

- Text: [MTEB][mteb], [Qwen3-Embedding model card][qwen], [BGE-M3 model card][bge], and [EmbeddingGemma technical report][gemma-paper].
- Images: [DINOv2 paper][dino-paper], [SigLIP 2 paper][siglip-paper], and [DINOv3 weights and license][dino3].
- Video: [V-JEPA 2 paper][vj-paper], [V-JEPA 2 Transformers feature API][vj-doc], and the [Qwen3-VL-Embedding report][qvl-paper] and [evaluation table][qvl].
- Audio: [CLAP checkpoint and extraction example][clap], [wav2vec 2.0 paper][w2v-paper], and [MERT weights and license][mert].
- Time series: [MOMENT paper][moment-paper] and [encoder implementation][moment-code]; [Chronos‑2 paper][chronos-paper] and [feature extraction source][chronos-code].
- Event sequences: [FIM-PP weights][fim] and [paper][fim-paper], [FEP cross-log evaluation][fep], [RecBole SASRec][sasrec], and the [BPI Challenge 2012 log][bpi].

[qwen]: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
[bge]: https://huggingface.co/BAAI/bge-m3
[minilm]: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
[e5]: https://huggingface.co/intfloat/multilingual-e5-large-instruct
[gemma]: https://huggingface.co/google/embeddinggemma-300m
[gemma-paper]: https://arxiv.org/abs/2509.20354
[mteb]: https://arxiv.org/abs/2210.07316
[dino]: https://huggingface.co/facebook/dinov2-base
[dino-paper]: https://arxiv.org/abs/2304.07193
[siglip]: https://huggingface.co/google/siglip2-base-patch16-224
[clip]: https://huggingface.co/openai/clip-vit-base-patch32
[clip-license]: https://github.com/openai/CLIP/blob/main/LICENSE
[siglip-paper]: https://arxiv.org/abs/2502.14786
[dino3]: https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m
[vj]: https://huggingface.co/facebook/vjepa2-vitl-fpc64-256
[videomae]: https://huggingface.co/MCG-NJU/videomae-base
[vj-paper]: https://arxiv.org/abs/2506.09985
[vj-doc]: https://huggingface.co/docs/transformers/model_doc/vjepa2
[qvl]: https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B
[qvl-paper]: https://arxiv.org/abs/2601.04720
[clap]: https://huggingface.co/laion/larger_clap_general
[clap-small]: https://huggingface.co/laion/clap-htsat-unfused
[hubert]: https://huggingface.co/facebook/hubert-base-ls960
[w2v]: https://huggingface.co/facebook/wav2vec2-base
[w2v-paper]: https://arxiv.org/abs/2006.11477
[mert]: https://huggingface.co/m-a-p/MERT-v1-95M
[whisper]: https://huggingface.co/openai/whisper-small
[moment]: https://huggingface.co/AutonLab/MOMENT-1-base
[moment-paper]: https://arxiv.org/abs/2402.03885
[moment-code]: https://github.com/moment-timeseries-foundation-model/moment/blob/main/momentfm/models/moment.py
[chronos]: https://huggingface.co/amazon/chronos-2
[chronos-paper]: https://arxiv.org/abs/2510.15821
[chronos-code]: https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py
[fim]: https://huggingface.co/FIM4Science/fim-pp
[fim-paper]: https://openreview.net/forum?id=h9HwUAODFP
[fep]: https://arxiv.org/abs/2610.17503
[sasrec]: https://recbole.io/docs/recbole/recbole.model.sequential_recommender.sasrec.html
[bpi]: https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f
