---
title: "Chart Understanding: From Pixel Reading to Executable Reasoning"
description: "Chart visual encoding, data extraction, plot-to-table and chart-to-code routes, compared across ChartQA, PlotQA, ChartX, CharXiv, and ChartMimic, with a constructed quarterly revenue chart with a truncated axis to explain metrics, budgets, and failure boundaries."
date: 2026-12-27T07:08:00Z
lang: en
translationKey: chart-understanding-extraction-and-reasoning
tags: [Multimodal LLMs, Chart Understanding, Visual Reasoning, Data Extraction, Evaluation]
---

## 1. The Problem: A Chart Is Not a "Picture with Text"

A quarterly revenue chart contains four stacked bars, a legend for three regions, y-axis ticks, a unit note, and a footnote. Asked "What was Q3 total revenue, and what was the quarter-over-quarter growth?", a model must at least: map legend colors to regions, read each segment's height or label, sum the stack, locate Q2 and Q3, and subtract and divide. Any reading error corrupts the final answer; strong language arithmetic cannot recover a misread number.

Chart understanding therefore differs from general VQA. VQA often asks about objects, attributes, or scene relations; charts encode data as geometry—length, position, area, color, angle—and require understanding axes, ticks, legends, grouping, stacking, error bars, and annotations. It tests visual perception, symbol reading, data modeling, and numerical reasoning at once. Models often look competent yet compute poorly: they can say "Q3 is highest" without reading the exact value, or recite the title while swapping legend colors.

This article covers three technical routes, public benchmarks, metrics, and engineering design. It differs from [How Language Models Read Tables](/en/posts/language-models-for-tabular-data/): tabular inputs are already structured cells, while charts are pixels from which data must first be recovered. It differs from [Multimodal RAG](/en/posts/multimodal-rag-page-image-retrieval/): RAG retrieves evidence from page images, while this article extracts data and performs quantitative reasoning. It differs from [The Visual Token Budget](/en/posts/visual-token-budget-and-dynamic-resolution/): the budget article covers general front-end resolution and tokens; here the ledger lands on chart axes, legends, and small print.

## 2. Chart Grammar: From Pixels to Data Tables

Chart understanding can be decomposed into four representational layers. The first is visual elements: bars, lines, points, sectors, axes, gridlines, legends, labels, titles, and footnotes. The second is structure: which legend maps to which color, which bar belongs to which category, how stacked segments sum, whether the x-axis is time or category, and which curve belongs to which y-axis. The third is a data table: mapping visual elements to "category, series, value," e.g., "2025-Q3, Region B, 13 million." The fourth is reasoning: sums, differences, growth, shares, ranking, outliers, and trend judgments.

The second layer is the most underestimated. Visual encoding is not always "bar height equals value": in stacked bars, each segment is a component and the full bar is the total; pie sectors encode proportion by angle or area; logarithmic axes encode multiples at equal spacing; truncated y-axes distort apparent height ratios; dual axes can make a crossing look meaningful when the scales differ. A model that only reads bar heights fails on these structures.

A concrete example is a truncated y-axis. Suppose the axis starts at 20 rather than 0, Q2 revenue is 30, and Q3 is 36. Judging by bar height alone, Q2 spans 10 units and Q3 spans 16, so Q3 looks 1.6 times taller while actual growth is 20%. The model must read tick labels, detect the axis origin, or convert the chart to a table; otherwise visual proportion is mistaken for numerical proportion.

## 3. Three Routes: End-to-End, Plot-to-Table, and Chart-to-Code

The first route is an end-to-end VLM: feed the chart image and question, generate the answer. It is short and needs no explicit intermediate representation, but numerical precision depends on vision encoding and the language model, exact reading, summing, and comparison are error-prone, and it is hard to tell whether an error came from seeing or computing.

The second route is plot-to-table plus a language model: first convert the chart into a linearized table, then reason over it with an LLM or table QA module. DePlot translates plots into linearized tables and uses few-shot LLM reasoning; the authors report a 24.0% improvement over the finetuned SOTA on human-written ChartQA queries with one-shot prompting [4]. MatCha pretrains with math reasoning and chart derendering tasks and reports gains of up to nearly 20% over prior methods on PlotQA and ChartQA [3]. This route decouples reading from arithmetic and makes the intermediate table auditable, at the cost of table-conversion errors.

The third route is chart-to-code plus execution: generate plotting code or data tables, execute to render charts or compute results. ChartMimic evaluates chart-to-code generation with 4,800 (figure, instruction, code) triplets covering 18 regular and 4 advanced chart types and 201 subcategories [7]. This turns answers into executable, checkable programs, useful for reproduction, extraction, and programmatic verification; it requires an execution environment, and correct code does not guarantee correct visual understanding—the model may produce something that looks like the chart while encoding wrong data.

The routes are complementary. A common pipeline uses an end-to-end model for triage and routing, plot-to-table plus computation for exact numbers, and chart-to-code plus rendering comparison for reproduction and audit. Choose by required precision, interpretability, and latency, not by a few leaderboard points.

## 4. Data and Pretraining: Synthetic Charts, Derendering, and Instructions

Charts have a natural data advantage: tables can be rendered into charts automatically, enabling large-scale synthesis. PlotQA constructs 28.9M question-answer pairs over 224,377 plots from real-world data sources and crowd-sourced templates; the authors note that 80.76% of out-of-vocabulary questions have answers outside a fixed vocabulary and require numerical reasoning [2]. Synthetic data offers scale and controllable labels; its distribution may differ from real scientific charts, so models can learn templates instead of reading plots.

ChartLlama uses GPT-4 to generate tabular data, charts, and instructions through a multi-step pipeline, then trains a multimodal model; the authors report gains over prior methods on ChartQA, chart-to-text, and chart-extraction [9]. Instruction data unifies extraction, trend summarization, and comparison as QA, broadening task coverage; synthetic charts are typically clean, high-contrast, and simple, so transfer to paper screenshots, financial reports, and noisy scans faces domain shift.

Pix2Struct offers another pretraining idea: mask web screenshots and parse them into simplified HTML, pretraining on visual-to-structured-text; it introduces variable-resolution input and achieves state-of-the-art results on six of nine tasks across documents, illustrations, UI, and natural images [5]. This shows that "recover structure from an image" can be a general pretraining objective rather than a chart-specific task. For charts, the target structure can be a data table, SVG/code, or scene graph, each supporting different downstream abilities.

## 5. The Benchmark Map: What Five Benchmarks Measure

The table groups five common benchmarks by construction, scale, target, and caution:

| Benchmark | Construction and scale | Focus | Caution |
| --- | --- | --- | --- |
| ChartQA [1] | 9.6K human-written questions + 23.1K questions generated from human-written chart summaries | Visual and logical reasoning, complex arithmetic | Synthetic and human questions differ in difficulty; report separately |
| PlotQA [2] | 28.9M QA pairs over 224,377 plots; template-generated questions | Scientific plots, out-of-vocabulary numerical answers | Templates may overestimate template ability; answers are not limited to a fixed vocabulary |
| ChartX [8] | 18 chart types, 7 tasks, 22 disciplinary topics | Diverse chart types and complex reasoning | Broad coverage diagnoses weaknesses; not a real business distribution |
| CharXiv [6] | 2,323 real charts from arXiv papers; descriptive and reasoning questions | Real scientific chart understanding | Authors report GPT-4o 47.1%, InternVL Chat V1.5 29.2%, humans 80.5%; slight perturbations can drop performance by up to 34.5% |
| ChartMimic [7] | 4,800 figure-instruction-code triplets; 18 regular + 4 advanced types, 201 subcategories | Cross-modal chart-to-code generation | Evaluates code and rendered charts, not just a final answer |

These benchmarks expose two difficulty sources. ChartQA and PlotQA test reading and computing from charts, with PlotQA emphasizing real-valued, out-of-vocabulary answers; CharXiv emphasizes realistic paper charts and splits descriptive from reasoning questions; ChartMimic changes the output to code, requiring understanding of structure, library choice, data organization, and executable programs. ChartX broadens chart types and disciplinary topics to expose coverage blind spots.

When reading results, separate ChartQA human from augmented questions; do not treat PlotQA templates as open-ended queries; CharXiv's arXiv charts differ from financial dashboards, textbooks, and scans; ChartMimic's code evaluation depends on execution environment and rendering tolerance. Cross-paper comparisons must record model version, prompt, whether a data table is provided, whether code execution is allowed, image resolution, and split.

## 6. Metrics: Beyond Accuracy, Measure Extraction and Execution

Four metric families matter. First, answer accuracy: for numeric answers, relaxed accuracy tolerates relative error; for open answers, exact match or human/model grading. Second, extraction metrics: compare the predicted data table with ground truth via cell accuracy, row/column matching, or TEDS; these separate "read wrong" from "computed wrong." Third, execution metrics: whether generated code runs, renders a chart, and matches the reference visually or structurally; ChartMimic uses multi-level evaluation over code and rendered charts [7]. Fourth, cost and latency: image resolution, visual tokens, code execution, and end-to-end time.

Match metrics to risk. A financial summary that only needs trend direction may accept relaxed accuracy; a report requiring exact figures must inspect extraction accuracy and the error distribution, not a single accuracy number. If the system outputs code for human review, runnable rate and rendering similarity are more direct than answer accuracy. Every benchmark should report a text-only baseline and a gold-table baseline: the first checks whether titles or priors leak the answer, the second isolates losses caused by reading the chart.

A common trap is testing only the final answer. A model may read wrong data yet compute a coincidentally correct answer, or read right data and compute wrong; the final answer cannot localize the failure. Report extraction accuracy and gold-table reasoning accuracy separately to see whether the bottleneck is vision or numerical reasoning. Another trap is answer format: numbers, percentages, units, and rounding rules vary, turning formatting differences into false reasoning errors; normalize units and precision before scoring.

## 7. Constructed Case: A Quarterly Revenue Chart with a Truncated Axis

The following is a **fully constructed teaching case; every number illustrates mechanisms and is not measured on any model or system**. Suppose a 1600×1000 stacked bar chart shows 2025 Q1–Q4 on the x-axis and revenue in millions on the y-axis, running from 20 to 45; three regions A, B, C are stacked in three colors. Data:

| Quarter | Region A | Region B | Region C | Total |
| --- | ---: | ---: | ---: | ---: |
| Q1 | 12 | 8 | 5 | 25 |
| Q2 | 14 | 10 | 6 | 30 |
| Q3 | 16 | 13 | 7 | 36 |
| Q4 | 18 | 14 | 8 | 40 |

Question 1: Q3 total revenue? 36 million. Question 2: Q2-to-Q3 growth? $(36-30)/30=20\%$. Question 3: which region contributed most to the Q2-to-Q3 increase? Differences are A +2, B +3, C +1; B contributes 3/6=50% and is largest.

Suppose the plot area is 600 pixels tall and the y-axis spans 20 to 45, or 25 million, giving about $600/25=24$ pixels per million. If the model estimates Q2 and Q3 total heights by eye with a 5-pixel error per bar, that is about $5/24\approx0.21$ million per reading; subtracting two quarters can yield about 0.42 million of error, or about $0.42/30\approx1.4$ percentage points of growth error. If the axis started at 0 with the same 600 pixels, each million would be only 13.3 pixels and a 5-pixel error would be 0.38 million; two bars would give about 0.75 million of error and about 2.5 percentage points of growth error—worse. The arithmetic shows why, on a truncated axis, visual height ratios cannot be treated as numerical ratios; exact growth requires reading ticks or recovering a data table.

Compare the three routes. An end-to-end VLM may answer "36, 20%, B" without showing that the numbers came from the legend and ticks. Plot-to-table generates a three-column by four-row table, then lets a language model sum and compute, making checks easy. Chart-to-code generates data and plotting code whose bars, legend, and totals can be inspected after execution. In this constructed case, the safest route is "table + computation + label checks on key numbers," because if legend colors and stacked segments are misbound, no arithmetic can fix the answer.

## 8. Engineering Design and Evaluation Protocol

A deployable chart system can have five layers. First, chart detection and classification: decide whether the input is a chart and whether it is bar, line, pie, scatter, mixed, multi-panel, dual-axis, logarithmic, or truncated. Second, structural parsing: detect axes, ticks, legends, data labels, titles, and footnotes; map legends to series and colors to categories. Third, data extraction: output a structured table with category, series, value, unit, confidence, and source region. Fourth, reasoning: prefer code or a table engine for sums, differences, growth, and ranking; the language model selects operations and explains. Fifth, verification: check values lie within axis ranges, components sum to totals, growth direction matches, and key numbers have labels or OCR evidence.

Allocate resolution to chart elements, not uniformly. Legends and axis labels are small and blur under full-image downscaling; use a thumbnail for layout, then crop the legend, y-axis, and key segments at high resolution. With 12 subplots, per-subplot crops may cost fewer tokens than one high-resolution full image. Dense line charts may have overlapping points; pixel reading is unreliable, so prefer data labels, attached tables, or original data. For 3D pies, gradients, and overlapping bars, reading errors grow; expose confidence and allow human review.

Stratify evaluation by chart type × question type × visual distractor. Question types include single-value reading, aggregation, comparison/ranking, trend, outlier, cross-subplot reasoning, and chart-to-code. Distractors include truncated axes, log axes, dual axes, stacking, similar legend colors, low resolution, rotation/skew, and handwritten annotations. Report the gold-table ceiling and image-only performance to separate vision from reasoning.

## 9. Failure Boundaries and Conclusions

Six failures recur. First, legend-binding errors: colors map to the wrong series and every number is wrong; output the legend mapping explicitly for rule or human checks. Second, axis and unit misreads: truncated/log axes, percentages versus decimals; parse axis type, unit, and ticks instead of treating pixel height as value. Third, aggregation errors: reading only one stacked segment, double-counting pies, mixing dual-axis curves; use executable sums and shares and check components against totals. Fourth, small print and low resolution: axis labels, legends, and footnotes vanish when downscaled; crop elements, raise effective resolution, and use OCR when needed. Fifth, data leakage: questions or titles reveal answers; add text-only baselines and mask numerical hints in titles/questions. Sixth, "looks-right" code: code runs but data or style is wrong; check code, data, and rendered chart together.

The conclusion: chart understanding is not just making a VLM look harder; it is converting visual encoding into checkable data structures and reasoning over them. End-to-end models suit fast answers and routing; plot-to-table suits precise extraction and audit; chart-to-code suits reproduction and programmatic verification. ChartQA, PlotQA, ChartX, CharXiv, and ChartMimic cover human questions, out-of-vocabulary numbers, diverse chart types, realistic paper charts, and code generation [1][2][8][6][7]; MatCha, DePlot, and Pix2Struct show different pretraining and intermediate-representation choices [3][4][5]. Keeping extraction accuracy, reasoning accuracy, execution/rendering results, and cost as separate ledgers gets closer to a usable chart system than chasing one score.

Reading path: [How Language Models Read Tables](/en/posts/language-models-for-tabular-data/), [Multimodal RAG](/en/posts/multimodal-rag-page-image-retrieval/), [The Visual Token Budget](/en/posts/visual-token-budget-and-dynamic-resolution/), and [Thinking with Images](/en/posts/thinking-with-images-active-visual-reasoning/).

## References

1. Masry et al., [ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning](https://arxiv.org/abs/2203.10244), arXiv:2203.10244, 2022.
2. Methani et al., [PlotQA: Reasoning over Scientific Plots](https://arxiv.org/abs/1909.00997), arXiv:1909.00997, 2020.
3. Liu et al., [MatCha: Enhancing Visual Language Pretraining with Math Reasoning and Chart Derendering](https://arxiv.org/abs/2212.09662), arXiv:2212.09662, 2023.
4. Liu et al., [DePlot: One-shot visual language reasoning by plot-to-table translation](https://arxiv.org/abs/2212.10505), arXiv:2212.10505, 2023.
5. Lee et al., [Pix2Struct: Screenshot Parsing as Pretraining for Visual Language Understanding](https://arxiv.org/abs/2210.03347), arXiv:2210.03347, 2023.
6. Wang et al., [CharXiv: Charting Gaps in Realistic Chart Understanding in Multimodal LLMs](https://arxiv.org/abs/2406.18521), arXiv:2406.18521, 2024.
7. Yang et al., [ChartMimic: Evaluating LMM's Cross-Modal Reasoning Capability via Chart-to-Code Generation](https://arxiv.org/abs/2406.09961), arXiv:2406.09961, 2025.
8. Xia et al., [ChartX & ChartVLM: A Versatile Benchmark and Foundation Model for Complicated Chart Reasoning](https://arxiv.org/abs/2402.12185), arXiv:2402.12185, 2025.
9. Han et al., [ChartLlama: A Multimodal LLM for Chart Understanding and Generation](https://arxiv.org/abs/2311.16483), arXiv:2311.16483, 2023.
