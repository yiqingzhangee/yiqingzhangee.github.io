---
title: "Time-Series Agents with Tools: Make Forecasts and Explanations Auditable"
description: "Design numerical tools, evidence logs, and point-in-time access for rolling forecasts without future leakage, and separate prediction from diagnosis and decisions."
date: 2026-12-21T07:06:00Z
lang: en
translationKey: time-series-agents-with-tools
tags: [Time Series, Agents, Forecasting, Data Leakage, Tool Use]
---

Putting months of sensor readings into a prompt and asking a language model to predict tomorrow is rarely the most reliable starting point. Numerical sequences are long, time units can be confused, missing readings may be mistaken for zeros, and the model may use events known afterward as though they were known at forecast time. A fluent explanation does not establish numerical reliability.

A more useful division of labor lets the language model organize the question and choose evidence-based analysis, while reproducible tools perform numerical computation. The agent need not generate every forecast value itself. It can identify data problems, call suitable models, compare evidence, and communicate uncertainty. The entire workflow must nevertheless respect the information boundary at the forecast origin.

## 1. Decide What the Agent Must Produce

Forecasting, anomaly detection, diagnosis, and control often appear in the same conversation, but require different evidence. Forecasting produces a future distribution at a cutoff. Detection identifies observations that depart from expectations. Diagnosis proposes explanations for that departure. Control chooses actions that alter subsequent data. Successful detection does not establish a correct diagnosis; accurate prediction does not establish an effective action.

ReAct interleaves reasoning and external actions so that tool observations can change the next plan [1]. In time-series work, this can mean reading history, checking missingness, comparing models, and verifying outputs. The original paper does not guarantee performance on all time-series tasks.

The public TS-Agent research delegates statistical and structural extraction from raw sequences to analytical tools. The language model performs iterative evidence-based reasoning, records intermediate results, and uses criticism and answer verification [2]. This supports separating planning from computation, but its time-series understanding and reasoning evaluations should not be generalized into future numerical forecasting or actual control benefits.

| Objective | Evidence tools should supply | Endpoint to verify | Unsupported escalation |
| --- | --- | --- | --- |
| Forecasting | History, available covariates, predictive distribution | Error and calibration on unseen futures | The true cause was discovered |
| Detection | Residuals, thresholds, seasonal context | Alert precision, recall, and delay | The root cause is known |
| Diagnosis | Logs, temporal relationships, counter-evidence | Independent confirmation or controlled intervention | Correlation establishes causation |
| Decision support | Feasible actions, costs, constraints, forecasts | Closed-loop outcomes and constraint violations | Backtests equal deployment benefit |

Specify the target series, frequency, units, horizon, and permitted actions before designing the workflow. Otherwise, an agent may use a daily-average temperature model for hourly peaks, or mistake a tool explaining the past for a tool predicting the future.

## 2. Establish the Time Boundary Before Choosing Models

Let the forecast cutoff be $t$ and the horizon $H$. Denote available information by $\mathcal F_t$. Forecasting should have the form:

$$
\widehat p(y_{t+1:t+H})=
f(y_{\le t},u_{\mathrm{known\ at}\ t},m_t).
$$

The variable $u$ includes external conditions known at the cutoff, and $m_t$ includes metadata and memory retrievable then. An event timestamp earlier than $t$ does not establish availability. Delayed reports, revised data, and late announcements have their own availability times.

Distinguish event time, receipt or publication time, and revision time. A weather forecast may describe future hours if it was published before the cutoff. Realized weather for those same hours is unavailable. Future-dated values are not always leakage; **values unavailable at prediction time** are the problem.

Enforce cutoffs in the data-access layer rather than show future information to the model and ask it not to use it. Retrieval, logs, feature tables, and memory require the same boundary. Truncating the numerical array while keeping a later-written summary still leaks information. A case library containing diagnoses from the test period also changes the information set.

Pretraining knowledge is harder to isolate. A language model may know public historical events, and a time-series foundation model may have trained on benchmark sequences. Retrospective forecasts should disclose model and data versions and, where feasible, add new periods, unseen series, or forward evaluation. Restricting tools does not prove the model never encountered the answer.

## 3. Specify What Numerical Tools Return

A data tool should return more than an array: series identity, units, frequency, time zone, cutoff, availability rules, and missingness. Preprocessing tools should record the actual scope of resampling, interpolation, and scaling. Forecasting tools should return model versions, training windows, horizons, point forecasts or quantiles, and execution status.

The purpose is not more logging for its own sake. Each conclusion needs a corresponding input. A claim that “volatility recently increased” should point to a calculation window and statistic. Choosing a shorter training window should rely on development validation, not final test error.

StatsForecast supplies statistical forecasting models and baselines, including automatic ARIMA, ETS, and seasonal-naive methods [3]. They can be executable tools, not computations replaced by the agent's prose. If a simple model meets the objective, there is no reason to regenerate its numbers merely to involve a language model.

Stronger time-series models can also be tools. Chronos scales and quantizes series into tokens and obtains probabilistic forecasts by sampling future trajectories [4]. PatchTST uses subseries patches and a channel-independent design for long-term forecasting [5]. Both are forecasting components. A Transformer or language-model architecture does not automatically make a component an agent that chooses its workflow.

Prefer typed tool interfaces. Incompatible units, invalid windows, and excessive missingness should produce explicit states rather than vague success messages. An execution failure does not establish poor predictive quality. It is first a workflow failure, which should be counted separately.

## 4. Keep the Forecasting Pipeline Auditable

A minimal workflow can have five stages: read the cutoff snapshot, check quality, run fixed candidate models, select using development rules, and produce an evidence-linked forecast. Add adaptive agent behavior only when intermediate results genuinely change the next choice. Splitting a fixed script among multiple roles usually just adds cost.

Quality checks must distinguish zero, unreported data, and sensor failure. Bidirectional interpolation uses values after a gap; near the forecast boundary, that may violate online conditions. Restrict preprocessing to available data at every origin. Do not preprocess the whole sequence and split it afterward.

An evidence log records tool calls, input windows, configurations, results, and selection reasons. It need not disclose a complete free-form reasoning trace. Every final number should be reproducible outside the language model. If an explanation contradicts a tool result, verification should reject the explanation rather than alter the numbers to fit the story.

Memory can contain factual records and analytical experience. The former stores a forecast and, later, its realized outcome. The latter stores conditional strategies, such as a sensor's tendency to miss readings during maintenance. Experience has an availability time too. Replaying an earlier forecast must not retrieve guidance learned afterward.

Start with one planner and a deterministic verifier. Add multiple agents only when genuinely distinct evidence sources need coordination or parallel candidates provide value. Agreement among identical models is not independent evidence, and debate length is not an accuracy metric.

## 5. An Electricity Forecast with Publication Times

The following is a **fictional teaching scenario with illustrative values; no experiment was run**. The task is to forecast a building's electricity use for the next three hours, measured in kWh, at a 10 a.m. cutoff. Available inputs are hourly readings received before 10 a.m., a workday calendar, and a weather forecast published at 9 a.m.

A maintenance report published in the afternoon cannot support the 10 a.m. forecast, even if it says a failure began at 9:30. Actual temperature at 11 a.m. is unavailable, but the 11 a.m. temperature in the 9 a.m. forecast is usable. Store forecast publication time separately from its valid time to avoid joining weather data on one misleading timestamp.

Begin with a seasonal-naive candidate and a statistical model with external variables. Selection uses rolling validation on earlier dates, not today's future. A time-series foundation model lacking the same covariate interface should be compared as a distinct configuration. An interface mismatch does not invalidate the entire model family.

Suppose the illustrative three-hour outcomes are $[100,110,105]$, candidate A predicts $[98,115,101]$, and candidate B predicts $[101,108,104]$. The arithmetic is:

$$
\mathrm{MAE}_A=(2+5+4)/3=11/3,\qquad
\mathrm{MAE}_B=(1+2+1)/3=4/3.
$$

This says only that B has lower absolute error in this fictional window. It establishes neither general superiority nor a basis for selecting B at 10 a.m. Choosing the model using these later errors and reporting the same window as its final score merges selection with testing.

Explanations must respect the same boundary. A forecast report can state that the published weather forecast suggested temperature changes and that the candidate included that variable. It cannot claim temperature caused electricity use to rise without causal evidence. Recommending early equipment activation also requires action costs, constraints, and intervention evaluation. The forecast is only one input.

## 6. Rolling Validation Must Enclose the Entire Agent

StatsForecast's official cross-validation tutorial predicts windows after multiple historical cutoffs and retains the cutoff for error calculation [6]. Agent evaluation should extend that principle to the whole workflow: reconstruct the historical snapshot, restrict retrieval and memory, and rerun preprocessing, selection, and output verification at every origin.

A common design uses an early period for training and development, an intermediate period for selecting rules, and a later period for frozen evaluation. If deployment permits periodic updates, specify update frequency, data-admission rules, and feedback delay in advance, then replay that same regime. Do not claim frozen testing while continuously changing strategy in response to test errors.

Overlapping forecast windows produce correlated errors, and neighboring origins from one series are not independent samples. State the aggregation level and estimate uncertainty by series or time block. Averaging across series can prevent large-scale series from dominating, but may downplay high-load situations. Report both perspectives where useful rather than silently changing the definition.

Model selection, normalization, feature selection, and anomaly thresholds are part of learning. Fit them within each permitted training range. Random row shuffling, scaling with full-series means, and using realized future covariates can all make forecasts look unrealistically good. Labels crossing a split and overlapping training windows may also require a separation gap.

Include simple naive forecasts, a fixed strong forecaster, and a nonadaptive pipeline with the same tools. These controls distinguish gains from a better numerical model, more data, or agent selection. Count failed calls and retries, not only successful forecasts.

## 7. Evaluate Calibration and Workflow, Not Just Accuracy

MAE is interpretable; squared error emphasizes large misses. Series with different scales need suitable scaling or grouped metrics. Percentage errors may be unstable near zero and should not be selected merely because the results look favorable. Define metrics together with horizons, aggregation levels, and application losses.

Probabilistic forecasts need both coverage and width checks. Very wide intervals can increase coverage without being useful for decisions. Quantile predictions can use pinball loss:

$$
L_\tau(y,q)=
\begin{cases}
\tau(y-q),&y\ge q,\\
(1-\tau)(q-y),&y<q.
\end{cases}
$$

Here $\tau$ is the target quantile. Examine short horizons, long horizons, and critical operating regimes separately. Overall calibration may conceal errors in extreme conditions. A prediction interval is not a guarantee for each future observation.

Workflow metrics include cutoff violations, tool failures, reproducibility, accurate numerical references, refusal and fallback frequency, call costs, and latency. Wrapping a forecaster in a more complex agent can leave its numbers unchanged while improving explanations, or degrade forecasts through incorrect preprocessing. Report these changes separately.

Anomaly detection has additional metric boundaries. Pointwise, event-level, and point-adjusted scores measure different things. Counting an entire anomaly interval as successful after detecting one point can inflate results. Examine alert delay, false alarms, and event duration as well. A high F1 score does not confirm a root cause.

## 8. Updating and Acting Introduce Additional Risks

Streaming systems must adapt, but should not absorb every anomaly into a new normal. Separate alert decisions from update admission. Temporary faults, maintenance periods, and known adversarial data may need isolation. Memory refresh should also check whether its assumptions remain valid. More records are not necessarily better.

Temporal order offers clues in diagnosis, not proof. Two sensors may change together because of a common environmental factor. One may appear to change first only because it reports sooner. Tools can inspect lagged correlations, logs, and counter-evidence, but causal conclusions still require mechanism assumptions or intervention evidence.

Control changes the future distribution. Once the system adjusts equipment using a forecast, later observations no longer represent the outcome under no action. Offline forecast error and closed-loop policy value therefore require different endpoints. Simulators can screen actions, but policies can exploit their errors; constraints still need checking before actual execution.

In high-feedback settings such as trading, backtests must account for point-in-time availability, transaction costs, action timing, and training contamination. Adding analyst roles does not remove these biases. High historical returns establish neither future returns nor a guaranteed risk bound.

## 9. Start with the Smallest Verifiable Workflow

First make snapshots correct, numerical tools reproducible, and simple baselines credible. Then ask whether the language model genuinely improves selection or explanation. Making every stage an agent does not automatically add information. Many tasks are clearer and cheaper with a fixed pipeline.

A language model is especially useful when it asks verifiable questions under weak evidence, preserves uncertainty when tools disagree, and stops when data violates the cutoff. It should not invent numbers or turn correlation into causation. A final report should state when the forecast was generated, what information was available then, how error was measured, and where the approach fails.

Reading path: [World Models from Video to Control](/en/posts/world-models-from-video-to-control/) examines action-state feedback; this article emphasizes point-in-time information and forecasting evaluation. Next, [Language Models for Tabular Data](/en/posts/language-models-for-tabular-data/) extends numerical-tool and evidence constraints to structured fields and table tasks.

## References

1. [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629), first released in 2022. Interleaving reasoning, action, and observation.
2. [TS-Agent: Understanding and Reasoning Over Raw Time Series via Iterative Insight Gathering](https://arxiv.org/abs/2510.07432v2), April 2026 v2. Raw-series tools, evidence logs, and answer verification; understanding benchmarks are not treated as forecasting gains here.
3. [Official StatsForecast Repository](https://github.com/Nixtla/statsforecast). Statistical forecasting tools and naive baselines.
4. [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815), 2024. Scaling, quantization, and probabilistic forecasting.
5. [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/abs/2211.14730), ICLR 2023. PatchTST's patching and channel-independent design.
6. [Official StatsForecast Cross-Validation Tutorial](https://nixtlaverse.nixtla.io/statsforecast/docs/tutorials/crossvalidation.html). Forecasts from multiple historical cutoffs and error evaluation.
