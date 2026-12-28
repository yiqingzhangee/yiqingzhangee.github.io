---
title: "OCR-Free Document Parsing: Turning Layout, Tables, and Formulas into Structured Output"
description: "From OCR pipeline error propagation to Donut, LayoutLMv3, UDOP, Nougat, DeepSeek-OCR, and olmOCR: layout, reading order, tables, formulas, visual-token compression, benchmarks, metrics, and failure boundaries, with a constructed 2480×3508 financial report page."
date: 2026-12-28T07:08:00Z
lang: en
translationKey: ocr-free-document-parsing-layout-tables-and-formulas
tags: [Multimodal LLMs, Document Parsing, OCR-Free, Layout Understanding, Evaluation]
---

## 1. The Problem: Where the OCR Pipeline Loses Structure

A 300 dpi A4 financial report has two-column text, a spanning table, footnotes, headers, and a formula. A traditional parser runs layout analysis, then OCR, then concatenates text in reading order. Each step loses information: layout analysis cuts the table into wrong regions, OCR reads "0" as "O" or drops a decimal, reading order joins the right column into the middle of the left, table structure vanishes in concatenation, and formulas become unparseable character streams. The language model receives text that looks complete but is misaligned.

OCR-free document understanding skips the two-stage "recognize then understand" pipeline and maps the page image directly to structured output: text, Markdown, HTML, JSON, tables, or formulas. It does not mean OCR ideas disappear; an end-to-end model learns layout, reading, and structure together. Donut is an early representative: the authors identify three problems with OCR-based methods—high OCR compute, inflexibility across languages/document types, and OCR error propagation—and use a Transformer with cross-entropy to understand documents directly, plus a synthetic data generator [1].

This article covers representations, compression, benchmarks, and engineering for OCR-free parsing. It differs from [Multimodal RAG](/en/posts/multimodal-rag-page-image-retrieval/), which retrieves evidence and answers from page images; here the question is what structure to parse and whether it is correct. It differs from [Chart Understanding](/en/posts/chart-understanding-extraction-and-reasoning/), which focuses on quantitative charts; here the focus is layout, reading order, tables, and formulas. It differs from [The Visual Token Budget](/en/posts/visual-token-budget-and-dynamic-resolution/), which covers general visual front ends; here the budget lands on page resolution, patch count, compression ratio, and long-document throughput.

## 2. Two Routes: OCR Pipeline vs OCR-Free End-to-End

The OCR pipeline is modular: layout analysis, OCR, table recognition, and formula recognition can be replaced and debugged separately, and errors are easier to locate. Its weaknesses are equally clear. First, error propagation: a wrong layout region cannot be fixed by perfect OCR; a missing character corrupts tables, QA, and retrieval. Second, information loss: OCR output is usually text plus boxes, dropping fonts, colors, lines, merged cells, and two-dimensional formula structure. Third, adaptation cost across languages and layouts is high: new scripts, layouts, or scan quality often require new models or rules.

OCR-free end-to-end maps the page image directly to a target sequence. Donut encodes the image with a Transformer and decodes text, reporting strong speed and accuracy across document understanding tasks, with a synthetic generator for languages and domains [1]. Pix2Struct pretrains by parsing masked web screenshots into simplified HTML, treating visual-to-structured-text as a general pretraining objective; it achieves state-of-the-art results on six of nine tasks across documents, illustrations, UI, and natural images [8]. Nougat targets academic PDFs, converting page images into Markdown/LaTeX-style markup to preserve mathematical semantics [4].

End-to-end does not mean "no structure." The model still learns layout, reading order, and table structure internally, but structure is implicit in sequence generation rather than explicit module output. Engineering usually needs two outputs: human-facing Markdown/HTML preserving headings, lists, tables, and formulas; and machine-facing JSON/tables preserving cell coordinates, merges, reading order, and confidence. A plain text stream forces downstream retrieval and QA to guess structure again.

## 3. Representation and Output: Layout, Reading Order, Tables, Formulas, and Markdown/HTML

Document representation has four layers. First, text content: characters, words, numbers, formula symbols. Second, layout structure: headings, paragraphs, columns, headers/footers, figures, tables, footnotes. Third, reading order: in two-column documents read the left column before the right; spanning titles cover both columns; footnotes follow body text. Fourth, semantic structure: table rows/columns and merged cells, formula superscripts/subscripts/fractions/matrices, list hierarchy, and references.

LayoutLMv3 unifies text, image, and layout in a Transformer with unified text/image masking and a word-patch alignment objective; it handles text-centric tasks such as forms, receipts, and DocVQA as well as image-centric tasks such as document image classification and layout analysis [2]. UDOP unifies vision, text, and layout in a Vision-Text-Layout Transformer, using prompt-based sequence generation for document understanding and generation; the authors report state-of-the-art results on eight Document AI tasks [3]. Layout is not an auxiliary feature but a modality alongside text and image.

Tables and formulas are the most error-prone structures. A table is not "rows concatenated into text": merged cells, multi-level headers, cross-page tables, and footnotes require two-dimensional understanding. A formula is not a linear character stream: fractions, superscripts, subscripts, matrices, and integral limits need 2D structure. Nougat outputs Markdown/LaTeX-style markup for academic formulas [4], but generative parsing can still produce "formula-looking" wrong symbols; rendering checks or symbol-level comparison are needed.

Output format affects downstream use. Markdown suits reading and retrieval but expresses merged cells and precise coordinates poorly; HTML expresses table structure but is verbose; JSON suits programmatic consumption but needs a schema; LaTeX suits formulas but needs a renderer for validation. Systems can emit multiple formats: Markdown for retrieval/display, JSON for structured extraction, HTML/LaTeX for table/formula verification, linked by a common block id.

## 4. Compression and Budget: Visual Tokens, Resolution, and Long Documents

Document pages have far higher resolution than ordinary photos. An A4 page at 300 dpi is about 2480×3508 pixels; encoding directly with 14-pixel patches gives

$$
N_{\rm patch}
=
\left\lceil\frac{2480}{14}\right\rceil
\left\lceil\frac{3508}{14}\right\rceil
=
178\times251
\approx 44{,}678.
$$

Merging each 2×2 patch block still leaves about 11,170 visual tokens; one page exceeds many context budgets. Real systems downscale to 1024×1448 or lower, then merge/compress. At 1024×1448 with 14-pixel patches, roughly $73\times103\approx7{,}519$ patches remain; 2×2 merging gives about 1,880 visual tokens. If a page has 3,000 text tokens, the compression ratio is about $3000/1880\approx1.6\times$.

DeepSeek-OCR pushes toward "contexts optical compression": DeepEncoder compresses a page into few visual tokens, and DeepSeek3B-MoE-A570M decodes. The authors report about 97% OCR precision when the text-token/vision-token ratio is below 10×, and about 60% at 20×. On OmniDocBench, 100 visual tokens surpass GOT-OCR2.0 (256 tokens/page), and fewer than 800 tokens outperform MinerU2.0 (6,000+ tokens/page on average); in production, a single A100-40G can generate 200k+ pages of training data per day [5]. These are author-reported numbers under their evaluation settings and versions, not universal guarantees.

Higher compression is not always better. Tables, formulas, small print, and handwriting need higher resolution; plain text with simple layout tolerates aggressive compression. Systems should stratify by page type: detect tables/formulas/small text, then choose resolution and token budget; keep original images and coordinates for high-risk pages, and use high compression for ordinary pages. Long documents also require page order, cross-page table merging, and repeated header/footer removal.

## 5. Benchmarks and Metrics: DocVQA, Edit Distance, TEDS, and olmOCR-Bench

Document parsing evaluation has four families. First, document QA: DocVQA contains 50,000 questions over 12,000+ document images; the authors report human accuracy of 94.36%, with a large gap on questions requiring document structure [7]. Second, text recognition/sequence generation: normalized edit distance, character error rate, and word error rate between prediction and truth. Third, table/formula structure: TEDS (tree edit distance similarity) or cell-level accuracy for tables; symbol-level edit distance or rendering similarity for formulas. Fourth, end-to-end parsing benchmarks: olmOCR-Bench contains 1,400 PDFs covering formulas, tables, tiny fonts, old scans, and other difficult types [6].

olmOCR trains a 7B VLM on olmOCR-mix-0225, 260k pages sampled from over 100k crawled PDFs, and reports about $176 per million PDF pages; the authors report outperforming GPT-4o, Gemini Flash 2, and Qwen-2.5-VL on their benchmark [6]. These are author-reported results; cost depends on hardware, batching, and inference stack. They show that document parsing competition is not only accuracy but also tokens per page, dollars, and latency.

Metrics must match the task. For retrieval, text recall and reading order matter more than formula symbols; for financial extraction, table cell accuracy and numeric precision matter most; for academic knowledge bases, formulas and references matter most. A single average hides failures on tables, formulas, and small print. Evaluation should report page type (scan/native PDF/screenshot), language, resolution, presence of tables/formulas, compression ratio, output format, and failure examples.

## 6. Constructed Case: A 2480×3508 Financial Report Page and 100-Token Compression

The following is a **fully constructed teaching case; every number illustrates mechanisms and is not measured on any model or system**. Suppose a 300 dpi A4 financial report page is 2480×3508 pixels, with two-column text, a 6-column × 8-row table, one formula, and a footer; text plus table total about 3,000 text tokens. Compare four parsing configurations:

| Configuration | Input/compression | Estimated visual tokens | Text/vision compression | Fit and risk |
| --- | --- | ---: | ---: | --- |
| Native resolution | 2480×3508, 14 px patches, no merge | about 44,678 | about 0.07× | Most detail, but token explosion; unsuitable for long documents |
| 2×2 merge, 1024×1448 | 73×103 patches, 2×2 merge | about 1,880 | about 1.6× | General high-resolution parsing; tables/formulas still need checks |
| 2×2 merge, 512×724 | 37×52 patches, 2×2 merge | about 481 | about 6.2× | Near 10× compression; small text/formula risk rises |
| High compression (e.g., 100 tokens/page) | Model-internal optical compression | 100 | about 30× | Preview/retrieval; authors report ~60% accuracy at 20× |

Checking: 2480/14≈177.1→178, 3508/14≈250.6→251, $178\times251=44{,}678$; 1024/14≈73.1 and 1448/14≈103.4, so 73×103=7,519 patches, about 1,880 tokens after 2×2 merge; 512/14≈36.6→37 and 724/14≈51.7→52, so $37\times52=1{,}924$ patches, 481 tokens after merge. Compression uses 3,000 text tokens divided by visual tokens: 3,000/1,880≈1.60, 3,000/481≈6.24, 3,000/100=30. DeepSeek-OCR's authors report ~97% OCR precision below 10× and ~60% at 20× [5]; a 30×, 100-token configuration is therefore unsuitable for exact tables/formulas unless downstream only needs coarse retrieval or summaries.

Error propagation next. Suppose OCR reads "1,280" correctly but turns a minus sign into an em dash, reads "0.5%" correctly, and splits a merged header into two columns; even with 100% character accuracy, the table structure error makes "Q3 gross margin" wrong. An end-to-end model may output a Markdown table directly, yet merged cells and cross-page tables can still fail; TEDS or cell-level checks are needed. Formulas are similar: flattening a fraction into one line can look plausible while changing meaning; LaTeX rendering or symbol-level comparison is needed.

The case concludes: allocate tokens by page complexity. Plain-text pages can compress 6×–10×; pages with tables/formulas/small print need higher resolution or a finer parser; 100 tokens/page suits coarse retrieval, not exact extraction. Record compression ratio, resolution, page type, and output format together in evaluation to judge usability.

## 7. Engineering: Parsing, Verification, Fallback, and Privacy

A deployable parser has six layers. First, preprocessing: deskew, denoise, crop, rotation detection, separating scans from native PDFs. Second, page classification: plain text, table, formula, chart, handwriting, stamps, multi-column; route to the right path. Third, parsers: OCR-free models output Markdown/HTML/JSON/LaTeX; tables/formulas can use specialist parsers or rendering checks. Fourth, structural verification: table row/column counts, merged cells, numeric totals, formula rendering, reading order, header/footer dedup. Fifth, fallback: low-confidence pages go to higher resolution, OCR+layout analysis, or human review. Sixth, privacy/compliance: documents may contain personal data, contract amounts, or medical records; redact and enforce permissions, and avoid storing sensitive raw text in logs.

The output schema should be stable: every block has type (heading/paragraph/table/formula/figure/footnote), page number, bbox, reading order, text/structured content, confidence, and model version. Downstream retrieval/extraction links Markdown and JSON by block id; errors trace back to the original page and coordinates. Cross-page tables preserve relationships; multi-column documents output reading order rather than coordinate-sorted text.

Quality monitoring is layered: character errors (OCR), structure errors (tables/formulas/reading order), semantic errors (numbers/units/negation), and system errors (timeout/truncation/duplication). Each uses different metrics and human sampling; do not watch only average character accuracy. High-risk documents—financial reports, contracts, medical records—need automatic parsing plus human spot checks or key-field review, not fully automatic ingestion.

## 8. Failure Boundaries: Tables, Formulas, Reading Order, Hallucination, and Long Documents

Five failures recur. First, table structure: merged cells, multi-level headers, and cross-page tables are flattened or misaligned; use table-specialist models, TEDS/cell checks, and cross-page merging. Second, formulas: superscripts, fractions, and matrices become linear; output LaTeX, render-check, and compare symbols. Third, reading order: two columns, sidebars, footnotes, and headers scramble text; use layout analysis, reading-order annotations, and downstream QA spot checks. Fourth, hallucination: generative models invent text or numbers absent from the page; use character alignment, confidence, source comparison, and abstention. Fifth, long documents: context truncation, lost cross-page references, repeated headers; parse page by page, merge structures, and build a global index.

One neglected boundary: OCR-free does not mean "no OCR evaluation." An end-to-end model may get the overall answer right while misreading local characters, or get characters right while misreading structure; evaluation must separate characters, structure, and semantics. For multilingual/low-resource languages, insufficient training data compounds character and reading-order errors; report language subsets and font/scan-quality subsets.

## 9. Conclusion: Parse Pages into Auditable Structure, Not a Text Stream

Return to the opening: the OCR pipeline's problem is not just recognition accuracy; layout, reading order, tables, and formulas can lose structure at every step. Donut skips the OCR pipeline with an end-to-end Transformer [1]; LayoutLMv3 and UDOP model text, image, and layout together [2][3]; Nougat outputs formula markup for academic PDFs [4]; DeepSeek-OCR compresses long context into visual tokens [5]; olmOCR uses a 7B model and large page corpora for low-cost batch parsing [6]; DocVQA reminds us that document structure remains a QA bottleneck [7].

For engineers, the goal is not "a fluent text stream" but "auditable structure": every block has type, coordinates, reading order, confidence, and provenance; tables/formulas are verifiable; errors trace back; high-risk pages fall back to humans. Allocate resolution and tokens by page complexity, choose Markdown/JSON/HTML/LaTeX by downstream task, and evaluate characters/structure/semantics separately. Only then does OCR-free parsing reach production.

Reading path: [Multimodal RAG](/en/posts/multimodal-rag-page-image-retrieval/), [Chart Understanding](/en/posts/chart-understanding-extraction-and-reasoning/), [The Visual Token Budget](/en/posts/visual-token-budget-and-dynamic-resolution/), and [Spatial Intelligence](/en/posts/spatial-reasoning-and-3d-grounding-in-vision-language-models/).

## References

1. Kim et al., [OCR-free Document Understanding Transformer](https://arxiv.org/abs/2111.15664), arXiv:2111.15664, 2022.
2. Huang et al., [LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking](https://arxiv.org/abs/2204.08387), arXiv:2204.08387, 2022.
3. Tang et al., [Unifying Vision, Text, and Layout for Universal Document Processing](https://arxiv.org/abs/2212.02623), arXiv:2212.02623, 2023.
4. Blecher et al., [Nougat: Neural Optical Understanding for Academic Documents](https://arxiv.org/abs/2308.13418), arXiv:2308.13418, 2024.
5. Wei et al., [DeepSeek-OCR: Contexts Optical Compression](https://arxiv.org/abs/2510.18234), arXiv:2510.18234, 2025.
6. Poznanski et al., [olmOCR: Unlocking Trillions of Tokens in PDFs with Vision Language Models](https://arxiv.org/abs/2502.18443), arXiv:2502.18443, 2025.
7. Mathew et al., [DocVQA: A Dataset for VQA on Document Images](https://arxiv.org/abs/2007.00398), arXiv:2007.00398, 2021.
8. Lee et al., [Pix2Struct: Screenshot Parsing as Pretraining for Visual Language Understanding](https://arxiv.org/abs/2210.03347), arXiv:2210.03347, 2023.
