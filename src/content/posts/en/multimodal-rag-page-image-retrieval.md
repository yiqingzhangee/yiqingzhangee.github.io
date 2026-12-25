---
title: "Multimodal RAG: From OCR Pipelines to Page-Image Retrieval"
description: "Compare OCR text, image captions, single-vector visual embeddings, and page-image late interaction through ColBERT, ColPali, DSE, VisRAG, and M3DocRAG, with costs and evaluation guidance."
date: 2026-12-25T01:56:00Z
lang: en
translationKey: multimodal-rag-page-image-retrieval
tags: [Multimodal RAG, Document Retrieval, Late Interaction, Vision-Language Models]
---

A 40-page equipment manual asks which terminal the emergency-stop loop uses and what torque the 15 kW motor terminals need. Text RAG tends to return a similar maintenance paragraph while missing both: PDF-to-text conversion and chunking may already erase the wiring relation and the row-and-column identity of the torque.

This article compares OCR text, image captions, single-vector visual embeddings, and page-image late interaction, and asks when a page image belongs in the index. Evidence contracts and citation checks are covered in [RAG as an evidence pipeline](/en/posts/rag-as-an-evidence-pipeline/).

## Where the OCR Pipeline Loses the Page

A text pipeline extracts the PDF text layer or runs OCR, recognizes layout and tables, chunks text, and builds sparse and dense indexes. It serves prose but leaks page information:

- **Charts.** OCR reads titles, ticks, and legends, not which bar is which year, which curve uses which axis, or whether the y-axis starts at zero; "how much higher was 2024 than 2023?" becomes isolated numbers.
- **Tables.** A two-dimensional relation becomes a string. When merged headers, row-spanning units, empty cells, and footnotes drift, rows of numbers remain without column names; continued tables split in two.
- **Layout and figures.** Columns, sidebars, and captions rely on reading order; linear extraction merges columns or moves captions away from figures. A wiring diagram is nodes and edges: OCR gets `K1`, `24V`, `X1:14`, not which wire reaches which terminal.
- **Scanned pages.** Without a text layer, skew, low resolution, stamps, and handwriting corrupt characters: 6 A becomes 8 A, F3 becomes FB.

What disappears is relational and geometric, not lexical; chunking further separates headers from data and captions from figures.

OCR still matters: on born-digital documents it preserves exact part numbers, error codes, clauses, and steps cheaply, and structure-aware parsing restores reading order and tables. The real question is which page elements and queries lose evidence, and what recovery costs.

## Four Routes: Text, Captions, Single Vectors, and Page Late Interaction

**OCR text RAG** chunks structure-aware parsing or OCR output, runs sparse and dense retrieval, and sends top-k chunks to a language model. Exact terms are strong and indexes cheap, but diagram topology, chart encodings, and most layout vanish.

**Caption-then-text** has a vision-language model (VLM) write tags and summaries for figures and tables, indexed in place or separately, optionally with OCR. It reuses the text stack, but captions are lossy and may omit or misstate values, units, negations, and rare labels. In the ColPali paper's ViDoRe baselines, captions with BM25 or BGE-M3 average 65.1 and 67.0 nDCG@5, close to OCR text (65.5, 66.1) and far below ColPali (81.3); the prompt asked for qualitative summaries, exposing the limit of caption-first retrieval.

**Single-vector visual embedding** encodes the screenshot into one vector, skipping layout and table extraction; pooling averages away cells, terminal numbers, and small print.

**Page-image late interaction** encodes the page as patch vectors and the query as token vectors with a VLM, then matches them with MaxSim. It keeps local evidence without OCR but stores thousands of vectors per page and costs most; ColPali is the representative.

| Route | Index unit | Preserves well | Main loss | Vectors per 1,000 pages | Fits |
| --- | --- | --- | --- | --- | --- |
| OCR text | Chunk vectors + sparse index | Exact terms, narrative | Charts, table relations, topology, layout | ~8.6 MB (8.60 KB/page) + source text | Part numbers, codes, clauses |
| Image captions | Caption and tag chunks | Topical semantics | Values, units, fine relations | Same order as text, plus generation cost | Finding a figure about a topic |
| Single visual vector | One vector per page | Overall layout, graphic topic | Cells, terminals, small print | ~2–3 MB (1024–1536 dims, fp16) | Page-level topical recall |
| Page late interaction | ~1,030 vectors of 128 dims per page | Layout, tables, charts, scan detail | Exact values still need crops or OCR | ~257.5 MB (fp16) | Visually dense pages, weak OCR |

The 8.60 and 257.5 KB/page figures are the ColPali paper's reported values on ViDoRe's DocVQA subset; the rest are estimates. Routes are often combined (below), and visual indexes need an image-capable reader or a page-to-text step.

## MaxSim: Keeping Token-Level Evidence Until the End

One vector compresses a page's patches into one point: topic survives, rare details are averaged away, and a query with "F3", "X1:14", or "3.5 N·m" may not survive the page mean.

ColBERT (Khattab and Zaharia, SIGIR 2020) proposed late interaction: query and document are encoded separately, but every token keeps a vector. Both sides share BERT; outputs are projected to $m=128$ dimensions and L2-normalized. Queries are padded to $N_q=32$ with `[mask]` tokens for query augmentation, a soft differentiable expansion; documents filter punctuation. MaxSim scores relevance:

$$
S(q,d)=\sum_{i=1}^{|E_q|}\max_{j=1}^{|E_d|} E_{q_i}^{\top}E_{d_j}.
$$

MaxSim sums, over query tokens, the maximum cosine against document tokens; it has no trained parameters and needs only the closest document vector per query token, enabling pruning and end-to-end retrieval. On MS MARCO Dev, re-ranking BM25 top-1000 reaches 34.9 MRR@10 at 61 ms (7B FLOPs), versus 36.5 at 32,900 ms and 340T FLOPs for BERT-large (Tesla V100); end-to-end retrieval reaches 36.0 at 458 ms.

Hand example: query tokens $q_1=(0.8,0.6,0)$ and $q_2=(0.6,0.8,0)$; page A patches $(0.8,0.6,0)$, $(0.6,0.8,0)$, $(0,0,1)$; page B $(1,0,0)$, $(0,1,0)$; page C $(0,0,1)$. Page A: $q_1$ similarities 1.00, 0.96, 0 give max 1.00; $q_2$ gives 0.96, 1.00, 0, max 1.00; MaxSim is 2.00. Page B scores $0.80+0.80=1.60$; page C scores 0. Mean-pooled vectors reverse the order: page B matches the query mean at 1.000, page A at 0.892.

The standard-library code below is hand-checkable:

```python
from math import sqrt

def dot(a, b): return sum(x * y for x, y in zip(a, b))
def normalize(v):
    n = sqrt(dot(v, v))
    return tuple(x / n for x in v)
def maxsim(q, page):
    return sum(max(dot(qi, p) for p in page) for qi in q)

q = [(0.8, 0.6, 0.0), (0.6, 0.8, 0.0)]
pages = {"A": [(0.8, 0.6, 0.0), (0.6, 0.8, 0.0), (0.0, 0.0, 1.0)],
         "B": [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
         "C": [(0.0, 0.0, 1.0)]}
print({k: round(maxsim(q, v), 3) for k, v in pages.items()})
```

The output is `{'A': 2.0, 'B': 1.6, 'C': 0.0}`.

Real models use 128-dimensional vectors and thousands of patches. MaxSim assumes independent per-token matching, so function words can hit arbitrary patches; more patches mean more spurious maxima, so scores are not length-normalized; wires, arrows, and table relations come from encoder context, not an explicit graph.

## ColPali: Turning a Page Image into Patch Multi-Vectors

ColPali (Faysse et al., ICLR 2025) renders each page for PaliGemma-3B: SigLIP-So400m/14 yields 1,024 patches, contextualized by the language model, projected to $D=128$, L2-normalized, plus six text tokens—about 1,030 vectors per page. Queries add five `<unused0>` tokens for soft expansion and score against patches by MaxSim.

Training uses in-batch contrastive loss with LoRA ($r=\alpha=32$), 118,695 pairs, one epoch. Ablations: halving to 512 patches lowers average nDCG@5 by 24.8; factor-3 pooling drops 66.7% of vectors while keeping 97.8% of average performance (except the text-dense Shift task); late interaction on contrastive SigLIP (ColSigLIP) performs poorly, so the VLM's contextual space matters; dropping the five augmentation tokens leaves English unchanged but shifts French tasks (Shift +9.8, TabFQuAD +6.3).

ViDoRe results (ColPali v1, PaliGemma-3B; ten-task average nDCG@5; not reproduced):

| Method | Average nDCG@5 |
| --- | --- |
| Layout parse + OCR text + BM25 | 65.5 |
| Layout parse + OCR text + BGE-M3 | 66.1 |
| Layout parse + image captions + BM25 | 65.1 |
| Layout parse + image captions + BGE-M3 | 67.0 |
| Single-vector SigLIP | 51.4 |
| BiSigLIP (contrastive fine-tuning) | 58.6 |
| BiPali (VLM hidden states pooled to one vector) | 58.8 |
| ColPali (patch multi-vectors + MaxSim) | 81.3 |

Costs: per-page indexing on an L4 (batch 4, 100-page average) takes 7.22 s for layout, OCR, captioning, and encoding, versus 0.39 s for ColPali and 0.12 s for SigLIP; storage is 257.5 KB/page fp16 versus 8.60 KB for BGE-M3. Query encoding takes about 30 ms; late interaction over a small corpus costs about 1 ms per 1,000 pages, while a million pages need approximate indexes and compression.

Gains: tables, charts, and scans stay visual; pages keep headers, footnotes, and captions; scores keep local matches. Costs: storage, indexing, and an image-capable generator; errors shift from extraction to reading.

## Single-Vector Visual Retrieval: DSE and VisRAG

DSE (Ma et al., EMNLP 2024) encodes a screenshot into one dense vector with a VLM (Phi-3-vision), trained with InfoNCE and hard/in-batch negatives. On about 1.3 million Wikipedia screenshots (Wiki-SS) for Natural Questions, DSE reaches 46.2% top-1 on text-dense pages versus BM25 29.5%, but a Phi-3 text retriever reaches 50.6% and E5 47.6%. On SlideVQA-open (50,000 slides), DSE gets 75.3 nDCG@10 and 84.6 Recall@10, above OCR BM25 (55.8/63.7), E5 (59.3/69.6), and screenshot CLIP (61.7/74.7); 22 of 50 analyzed failures were OCR errors and 28 needed visual context.

VisRAG (Yu et al., 2024) adds VisRAG-Ret (MiniCPM-V 2.0, position-weighted mean pooling, one vector per page) and VisRAG-Gen (reads top-k pages, with page concatenation and weighted selection for single-image models). On six datasets it reports 40% average relative end-to-end accuracy gain over text RAG (MiniCPM-V 2.6 generator; InfographicsVQA 25% to 51%) and about 20% with GPT-4o.

Against ColPali, this is one vector versus a thousand: single vectors take 2–3 KB/page and fit ANN indexes but blur details; multi-vectors keep local evidence at two orders of magnitude more storage and cost. Both need large-scale training and an image-capable generator; start with one vector for wrong-page errors, and late interaction or crops when retrieved pages are misread.

## Multi-Page, Multi-Document: M3DocRAG and M3DocVQA

M3DocRAG (Cho et al., 2024) retrieves top-k pages with visual vectors (e.g., ColPali) and MaxSim, then a multimodal language model (e.g., Qwen2-VL 7B) answers; IVF-style indexes handle open domains. It supports closed/open domains, single/multi-hop questions, and text, table, chart, and image evidence. M3DocVQA spans 2,441 questions, 3,368 PDFs, and 41,005 pages; the paper also evaluates MP-DocVQA (20 pages max) and MMLongBench-Doc (120 pages max).

On M3DocVQA (top-4 pages, answer F1; one H100; ColPali v1 + Qwen2-VL 7B versus OCR text RAG of ColBERTv2 + Llama 3.1 8B; author-reported):

| Evidence or question type | Text RAG (OCR) | M3DocRAG (page images) |
| --- | --- | --- |
| Image evidence | 7.8 | 24.7 |
| Table evidence | 21.0 | 30.4 |
| Text evidence | 34.1 | 41.2 |
| Single-hop | 29.4 | 43.2 |
| Multi-hop | 15.2 | 26.6 |
| Overall F1 | 23.7 | 36.5 |

The gap is largest for image evidence and smallest for text; absolute scores are low. On MP-DocVQA, page R@1 is 81.05 versus 75.33 (5.7 points) while ANLS is 0.8444 versus 0.5603: even with the right page, OCR text handed to a text-only model loses layout and visuals. On MMLongBench-Doc, M3DocRAG has higher F1 (22.6 vs 19.7) but lower ACC (21.0 vs 23.5), and ColPali v1 and ColQwen v0.1 trade places (M3DocVQA F1 36.5 vs 32.1; MP-DocVQA ANLS 0.84 vs 0.86).

Exact FlatIP takes 21.0 s per query, IVFFlat 1.8 s, and IVFPQ 0.2 s, with top-1 F1 of 33.7, 32.3, and 30.3: approximate indexes trade little accuracy for two orders of magnitude in latency, but large corpora need partitioning, pruning, or compression.

## Structure-Aware Parsing and Hybrid Retrieval: Docling Alongside OCR and Page Images

Docling (Auer et al., 2024) raises the text ceiling: an MIT-licensed PDF converter that restores reading order, tables, and captions with DocLayNet layout analysis and TableFormer table-structure recognition, outputs Markdown or JSON, runs OCR optionally, and runs on commodity CPUs (0.6–2.2 pages/s, OCR off). It keeps exact terms and robust headers, rows, and order, but cannot recover wiring topology, complex merged tables, handwriting, or poor scans.

Hybrid systems are common:

1. **Dual indexes.** Sparse+dense text handles exact terms and prose; a page-image index handles visually dense, scanned, or layout-critical pages; both share page IDs, versions, and permissions.
2. **Page-level fusion.** Aggregate each channel to pages, deduplicate, then fuse; text chunks outnumber pages and would drown the page channel, so use channel quotas or reciprocal-rank fusion, with weights calibrated on labeled queries.
3. **Multimodal reranking.** Cross-encoders for text candidates, a VLM or late-interaction scores for visual candidates, over a few dozen candidates; see the [evidence-pipeline article](/en/posts/rag-as-an-evidence-pipeline/) for general tradeoffs.
4. **Context and versions.** Pair text hits with page images or crops and image hits with structured text or OCR; a text-only model can only use "text + caption + image link," while a multimodal model has a page budget (4 pages max in M3DocRAG's single-H100 runs). Update derived artifacts together.

Page-image retrieval pays off for diagram connections, chart trends, layout, scans, or handwriting, or uneven OCR quality; for clean text, part numbers, or clauses with good parsing, text is cheaper and exact. Start with text and add the page index as a second channel or reranker.

## A Worked Case: Three Indexes for a 40-Page Equipment Manual

The manual, queries, and numbers are illustrative.

A 40-page pump-set manual has 10 narrative pages (clean text), 10 table pages (spares, torque, fuses, terminals), 10 wiring diagrams, and 10 scanned legacy pages (no text layer, handwriting). Fifty queries cover five types, 10 each: narrative, table, wiring, scan, cross-page. Recall@4 requires all required pages in the top four for cross-page queries; A feeds OCR chunks to a text-only model, B and C feed the top four page images to the same VLM.

| Query type (10 each) | Recall A: OCR | Recall B: page images | Recall C: hybrid | Correct A | Correct B | Correct C |
| --- | --- | --- | --- | --- | --- | --- |
| Narrative / steps | 9 | 9 | 10 | 8 | 8 | 10 |
| Table values | 6 | 8 | 9 | 4 | 7 | 8 |
| Wiring connections | 3 | 8 | 8 | 1 | 6 | 7 |
| Scanned / handwritten | 4 | 7 | 8 | 2 | 5 | 6 |
| Cross-page | 2 | 6 | 7 | 1 | 4 | 5 |
| Total | 24/50 (48%) | 38/50 (76%) | 42/50 (84%) | 16/50 (32%) | 30/50 (60%) | 36/50 (72%) |

A works on narrative questions but fails on wiring (recall 3, correct 1) and scans (4, 2): OCR gets `K1` and `24V` but not which wire reaches which terminal; scans turn `3.5 N·m` into `35 N·m`, `F3` into `FB`. B lifts those categories to 8 and 7, but 8 of its 38 recalls are answered wrong; cross-page questions win only 4 because the top four often hold one required page. C is best in every category yet misses pages for 8 queries and errs on 6 recalled. Gold pages given to the same VLM (oracle) score 40/50, so C is 4 short; the reader fails 10 even with gold pages, mostly on dense tables, terminal labels, and cross-page integration.

Costs: a page index (1,024 patches + 6 tokens, 128 dims, fp16) is about 257.5 KB/page—10.3 MB for 40 pages, or 3.4 MB with factor-3 pooling (97.8% average retention; validate dense tables locally). A text index (3 chunks/page, 1,024 dims, fp32) is 0.49 MB, a single-vector page encoding (1,024 dims, fp16) is 80 KiB, and one million pages take about 257.5 GB (86 GB pooled). Per-page indexing (7.22 s versus 0.39 s for ColPali) scales to 289 s versus 15.6 s for 40 pages; MaxSim is about 0.2 GFLOPs over 40 pages with 20 query vectors, but about 8.4 TFLOPs per query at one million pages with 32 query vectors, requiring approximate indexing.

Parsing plus text search suffices for narrative and simple tables; the page-image channel pays off when wiring, scans, and tables are a substantial share. Start with text and parsing, measure failure rates by type, then decide whether all or only high-risk pages need a visual index.

## Evaluation: Separating Page Recall from Answer Quality

Evaluate two layers: page retrieval checks whether required pages enter top-k; the answer layer checks correctness and citation location. Page recall bounds answer accuracy unless the model guesses, yet gaps often exceed ten points: in the case, B is 76% versus 60% and C 84% versus 72%; on MP-DocVQA, text RAG's recall is only 5.7 points lower while ANLS is 0.28 lower.

Public benchmarks test different things. **ViDoRe** (with ColPali) benchmarks page-level retrieval on ten tasks (scans, infographics, reports, figures, French tables, domain reports; 100–1,600 queries and 210–1,600 pages each, nDCG@5); it measures finding pages, not answering, and some practical queries were VLM-generated and human-filtered. **DocVQA** (50,000 questions, 12,000+ images) tests reading and localization on a given page (human accuracy about 94.36%), not retrieval. **M3DocVQA** adds open-domain retrieval to multi-page QA (2,441 questions, 3,368 PDFs, 41,005 pages, EM/F1), with low absolute scores.

For local evaluation:

1. Sample real queries by evidence type (narrative, table, chart, diagram, scan, cross-page, unanswerable), label required pages and full evidence sets, freeze the corpus, and separate development from test.
2. Report page Recall@k (full-evidence recall for cross-page questions), nDCG@k or MRR, answer accuracy, and citation hit rate; use oracle pages for the reader ceiling and one-factor comparisons.
3. Slice by evidence type, page quality, language, and source; with 50 queries one query is 2 points, so report paired comparisons with intervals. Add unanswerable and access-denied queries; record indexing time, vector size, query latency, and reader pages separately; hold out real logs and new pages.

Record model versions, baselines, metrics, and hardware with every author-reported number; numbers here are as reported, not reproduced.

## Limits, Privacy, and a Selection Checklist

Limits: at 1,024 patches per page, small footnotes, dense cells, and tiny labels may occupy only a few patches, so exact values need crops, OCR fallback, or source tables; patch vectors do not amount to wiring topology; MaxSim is not normalized by patch count, so long or blank pages add noise; a page hit does not show which region supports the answer.

Privacy and access control have four commonly missed points. First, pixels leak what text redaction misses—handwriting, signatures, stamps, watermarks, screenshot sidebars; redaction does not alter images, so detect and visually redact sensitive regions at index time or vectorize only authorized pages. Second, filter permissions before scoring and truncation: page and vector records carry source, tenant, classification, and access lists filtered at candidate generation, or unauthorized pages occupy top-k and leak through thumbnails or citations; vector stores and caches are sensitive, cache keys include permissions and versions, and deletion covers all derived data. Third, external model calls cross data boundaries, exposing page images beyond approved extracts; check residency, retention, and training terms and prefer local models. Fourth, retrieved pages are untrusted input—OCR or diagram text can instruct the model to ignore rules—so the reader treats pages as evidence only, following the [evidence-pipeline article](/en/posts/rag-as-an-evidence-pipeline/).

Checklist:

1. Fix the text route first with structure-aware parsing, then measure recall and accuracy by evidence type; if pages are right but answers wrong, try crops, higher resolution, OCR fallback, or structured tables; if pages are missed, consider a page-image index or routing.
2. Under tight storage for page-level topical search, single-vector screenshot retrieval (DSE, VisRAG) often suffices; for fine-grained chart, diagram, and scan queries, consider page late interaction (ColPali); when exact terms and visuals both matter, use dual indexes.
3. Budget with a formula: vector size ≈ pages × vectors per page × dimensions × bytes per dimension, plus replicas and metadata; evaluate approximate indexes as query cost grows; report page recall, accuracy, oracle ceiling, and abstention together, with permission filtering before recall.

Page-image retrieval is not an OCR replacement: measure where evidence is lost, then decide which pages are worth paying for.

Reading path: [RAG as an evidence pipeline](/en/posts/rag-as-an-evidence-pipeline/) for evidence contracts; [Choosing open-weight embeddings](/en/posts/open-embeddings-across-five-modalities/) for multimodal models; [How language models read tables](/en/posts/language-models-for-tabular-data/) for tables.

## References

- Khattab & Zaharia, [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832).
- Santhanam et al., [ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction](https://arxiv.org/abs/2112.01488).
- Santhanam et al., [PLAID: An Efficient Engine for Late Interaction Retrieval](https://arxiv.org/abs/2205.09707).
- Faysse et al., [ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449); official repo [illuin-tech/colpali](https://github.com/illuin-tech/colpali); [ViDoRe](https://github.com/illuin-tech/vidore-benchmark).
- Yu et al., [VisRAG: Vision-based Retrieval-augmented Generation on Multi-modality Documents](https://arxiv.org/abs/2410.10594).
- Cho et al., [M3DocRAG: Multi-modal Retrieval is What You Need for Multi-page Multi-document Understanding](https://arxiv.org/abs/2411.04952).
- Ma et al., [Unifying Multimodal Retrieval via Document Screenshot Embedding](https://arxiv.org/abs/2406.11251).
- Auer et al., [Docling Technical Report](https://arxiv.org/abs/2408.09869).
- Mathew et al., [DocVQA: A Dataset for VQA on Document Images](https://arxiv.org/abs/2007.00398).
