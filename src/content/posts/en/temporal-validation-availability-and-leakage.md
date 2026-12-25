---
title: "Temporal Validation: What Did the Model Know at Prediction Time?"
description: "Use availability times and label intervals to understand rolling evaluation, purging, and embargo, and why a chronological split can still leak information."
date: 2026-12-25T01:56:00Z
lang: en
translationKey: temporal-validation-availability-and-leakage
tags: [Time Series, Data Leakage, Cross Validation, Forecasting]
---

A cafe decides each morning how much stock to prepare for tomorrow. Its offline model uses sales, weather, and promotion records and achieves a small validation error. In daily operation, predictions often miss. The cause may be the historical table: weather is an observation recorded afterward, sales already include later refunds, and promotions use their final revised descriptions.

Those values belong to earlier dates, but they were not necessarily available then. Temporal validation must therefore answer a more precise question than whether training dates precede test dates: what information could the model and its entire processing pipeline access at each prediction time?

This article examines the evaluation protocol. The existing [time-series Agent article](/en/posts/time-series-agents-with-tools/) addresses tools, analysis, and execution. Here we separate availability, future labels, and dependent observations to construct an auditable replay. The cafe, times, quantities, and windows are illustrative; no real training or reproduced benchmark is claimed.

## 1. A Sample Has More Than One Clock

Write prediction sample $i$ as $(t_i,x_i,y_i)$, where $t_i$ is when the forecast is issued. These fields are insufficient. Each feature record has an event time, a receipt time, and possibly a separate availability time for every revision. Its label depends on observations collected over a later interval.

Suppose a forecast issued at eight on Monday predicts Tuesday sales. A Sunday purchase occurred before the forecast, but an offline order arrives at nine on Monday. Tuesday's actual rainfall belongs to the target date but becomes known afterward. A forecast for Tuesday weather published before eight on Monday is usable; the later observation cannot silently replace it.

Let $a(r,v)$ be the first availability time of version $v$ of record $r$. A legitimate feature construction satisfies:

$$
x_i=\phi_{\eta_i}\bigl(\{(r,v):a(r,v)\le t_i\}\bigr).
$$

The state $\eta_i$ includes normalization statistics, category mappings, and missing-value rules. It must also have been learned before $t_i$. This condition restricts availability, not necessarily event time. Calendars and announced promotions can describe the future while being known today.

A label may represent tomorrow's sales or cumulative demand over three days. Let $I_i=[b_i,e_i)$ denote the observation interval that determines it, and let $\ell_i$ be when the finalized label becomes available for training. Interval end and confirmation time may differ because refunds arrive later or review takes time. A training cutoff cannot treat a pending label as already observed.

Availability should be defined relative to the actual application. A weather forecast may already exist on an external site while the prediction job has not received it. Replay should use the version accessible through the declared workflow. An assumption of immediate access is a separate idealized condition that needs to be stated.

## 2. Leakage Travels Through More Than Input Columns

The scikit-learn leakage guide identifies the central failure: building a model with information that would not be available at prediction time produces optimistic evaluation.[1] Splitting two tables by date blocks some pathways, but does not constrain all derived artifacts.

Unsupervised preprocessing is an easy omission. Normalizing with the mean of the complete historical table lets future distribution information influence training, even without reading a test label. Full-data vocabularies, principal components, feature selection, and imputation statistics have similar problems. The guide recommends splitting first, fitting on training data, and only transforming test data.

Selection can leak too. After trying several forecast windows, a developer chooses the one with the smallest test error. After noticing bad test days, they revise the outlier rule and report the same test period again. No target was inserted into a feature, but test results became development feedback. That period is now functioning as validation data.

| Information pathway | Why it appears reasonable | Required check |
|---|---|---|
| Final historical sales | The date precedes testing | Were late orders and refunds already available? |
| Target-day weather | Weather predicts demand | Is this an available forecast or a later observation? |
| Full-history scaling | No labels were read | Were parameters estimated using future samples? |
| Randomly split rolling windows | Every row is different | Do rows share a label interval or parent event? |
| Test-driven threshold changes | Only configuration changed | Did testing participate in model selection? |

The table traces information pathways. Input versions, fitted processing state, and issuance times can be more useful replay evidence than the model checkpoint alone.

## 3. Rolling Origins Simulate Repeated Encounters with the Future

Hyndman and Athanasopoulos describe rolling-origin evaluation in *Forecasting: Principles and Practice*: fit using observations preceding each origin and evaluate subsequent forecasts.[2] The protocol turns “predict the future” into a sequence of executable decisions.

An expanding window accumulates history; a sliding window retains a fixed recent span. They answer different questions. Expanding training can exploit more data, whereas a sliding window may respond better to a changing distribution while discarding older seasons and rare events. Window length is a validation choice, not something to select after inspecting final test performance.

The cafe might refit every Monday and predict the following week. If production updates daily, evaluation should reflect daily updates. If production retrains monthly, refitting each day with newly available labels overestimates its adaptation. Replay should distinguish parameter refitting, online-state updates, and inference with a frozen model.

Report multi-step errors by horizon. Tomorrow's error and next week's error should not disappear into one average. Direct multi-horizon models must check maturity of every target. Recursive prediction should consume earlier predictions rather than quietly substituting future true sales.

At fitting cutoff $c$, a candidate training set is:

$$
\mathcal T(c)=\{i:t_i<c,\ \ell_i\le c\}.
$$

Test labels can enter later fitting only under the declared update protocol. This is stricter than an index slice: a forecast issued earlier may still have a pending three-day outcome.

Keep a final period for testing. Select the model, window, and thresholds on earlier rolling training and validation folds, freeze the protocol, and evaluate the final period. Multiple rolling folds provide different historical environments; they do not restore independence to a final test repeatedly used for development. Record actual fitting times to detect differences between the planned and executed protocol.

## 4. Purging Removes Shared Label Information

Suppose each sample predicts the next three days of sales. Thursday and Friday are distinct issuance dates, yet both labels may include Saturday demand. Putting one row in training and the other in testing can let the same future event influence model selection.

Purging, introduced by López de Prado and explained in the mlfinlab cross-validation documentation, removes training observations whose label information overlaps test label intervals.[3] For half-open intervals:

$$
I_i\cap I_j\ne\varnothing
\quad\Longleftrightarrow\quad
b_i<e_j\ \land\ b_j<e_i.
$$

Half-open intervals distinguish adjacent observations without shared coverage. If a target includes its endpoint or depends on irregular events, specify that convention before applying the condition.

Consider an illustrative test label interval $[10,13)$ and training candidates with intervals $[6,9)$, $[8,11)$, and $[13,16)$. The first does not overlap, the second must be purged, and the third does not overlap. However, the third comes after the test period. A deployable past-training protocol cannot use it simply because intervals are disjoint.

Purging addresses shared label information; it does not make future training legitimate. A chronological deployment simulation also needs availability and label-maturity checks. A retrospective study that trains on both sides of a test period estimates a different task and should say so.

Feature-window overlap requires judgment. Two forecasts sharing recent, already known sales are normal in deployment. If the objective is generalization to independent events or new entities, group those events or entities. If the objective is continued forecasting for the same cafe, legitimate shared history can remain, while dependence between errors must be acknowledged.

## 5. Gap and Embargo Are Different Operations

scikit-learn defines `TimeSeriesSplit.gap` as a number of observations excluded from the end of the training set.[4] It does not inspect calendar durations, label spans, or version arrival times. Six rows represent six hours only under the corresponding regular sampling assumption. For irregular transactions, their duration varies.

With fixed label lengths and equally spaced observations, an appropriate gap can implement boundary separation. With event-dependent label lengths, explicit interval checks are clearer. After receiving indices from a library, verify that they satisfy the task's information conditions.

Embargo usually excludes an additional region of training observations after testing, especially in purged cross-validation that allows future-side training.[3] It reduces dependence near a test interval but cannot guarantee removal of every long-memory effect, linked event, or revision pathway. Strict past-only rolling evaluation has no future-side training observations, so that post-test operation is generally unnecessary in the same form.

Write three separate requirements: remove training labels sharing test information; keep a boundary gap where the task needs one; and ensure fitting inputs and targets were available at the fitting time. An arbitrary percentage of excluded observations cannot substitute for these checks.

Lookback length alone is insufficient. A sales label may finish today but require two more days for refund confirmation; a one-day gap in issuance dates can still admit an immature label. Conversely, a published holiday calendar can describe a distant future without requiring exclusion. Information use and publication time determine legality.

## 6. An Executable Replay Starts from Historical Versions

Consider the illustrative Monday-eight fitting job that predicts Tuesday demand. Sales settle daily, some revisions arrive one day later, and weather forecasts are repeatedly updated. Actual weather is retained separately. Historical storage should preserve event time, version availability, value, and target-confirmation time.

At eight on Monday, retrieve the available sales versions and latest accessible weather forecast. Select historical training rows whose labels have matured, fit imputation and scaling, and train. Tuesday's eventual sales can score the forecast, but cannot be written back into Monday's input snapshot.

This pure Python example demonstrates interval purging and target availability, rather than implementing feature generation. Hours are relative units and every number is a teaching construction:

```python
rows = [
    {"name": "A", "issued": 6, "start": 6, "end": 9, "ready": 9},
    {"name": "B", "issued": 8, "start": 8, "end": 11, "ready": 11},
    {"name": "C", "issued": 13, "start": 13, "end": 16, "ready": 16},
]
test = [(10, 13)]
cutoff = 10

def overlaps(left, right):
    return left[0] < right[1] and right[0] < left[1]

retrospective = [
    r["name"] for r in rows
    if not any(overlaps((r["start"], r["end"]), j) for j in test)
]
deployable = [
    r["name"] for r in rows
    if r["issued"] < cutoff and r["ready"] <= cutoff
    and not any(overlaps((r["start"], r["end"]), j) for j in test)
]
print(retrospective)  # ['A', 'C']
print(deployable)     # ['A']
```

A random seed cannot repair this distinction: the lists encode different information conditions. Complete replay additionally checks that every feature version was available at issuance and records the fitted training set. Without historical versions, inability to reconstruct past inputs must be reported.

A useful diagnostic comparison holds model choices fixed and replaces the final revised table with the historical available snapshot. Any error change measures the effect of revisions on evaluation; it is not a model improvement and does not prove all leakage is gone.

## 7. Scoring Must Preserve Horizons and Dependence

Only after the time protocol is valid do metrics become interpretable. For demand forecasting, report MAE, RMSE, bias, and shortage cost by horizon. Specify weights for high-volume days before evaluating, and retain results by cafe or period so that aggregate averages do not hide persistent errors.

Compare models on the same origins, legal inputs, and scored observations. Yesterday's sales, the same weekday's sales, and a simple seasonal model are useful baselines. If a complex model cannot improve under equal information conditions, increasing its size does not fix the evaluation.

Consecutive origins and multi-step targets share observations, so errors are often dependent. Treating every row as independent can produce unjustifiably narrow uncertainty intervals. Block resampling is one engineering option, but its block length should reflect seasons, label spans, and event duration. Report sensitivity instead of calling one block size universally correct.

For anomaly detection, labels may describe persistent events. Evaluate event detection, first-detection delay, and alert burden together; many correlated positive points should not become many independent successes.[5] Tatbul and colleagues' range-based precision and recall framework makes overlap, position, and fragmentation explicit.

Unlabeled periods are not automatically normal. Recall cannot be estimated in a fold with no positive events. Keep denominators and unavailable metrics visible. A long sequence can contain few independent events: record count and evidence count are different quantities.

## 8. What an Honest Protocol Can and Cannot Establish

Training on the past and testing on the future estimates continued forecasting for existing cafes; it does not establish new-cafe generalization. Holding cafes out tests entity transfer, but if training observations come from after the test date, it still does not simulate deployment then. Time and entity separation are different axes to combine according to the intended task.

Rolling validation cannot ensure the future resembles history. Supply interruptions, a new menu, or changed recording rules can make historical errors unrepresentative. Multiple folds expose some variation but cannot cover mechanisms that have never occurred. Continue monitoring inputs, target delays, and prediction errors after deployment.

A stricter protocol may lower offline scores and reduce training data. The benefit is explicit information conditions. Severe label delay may require shorter targets, later training, or additional independent history. Treating pending labels as available is not a legitimate way to retain sample count.

The first valuable artifacts are availability times and version history, followed by fitted sample sets and processing state. Without them, replay tests today's reconstructed past rather than forecasts that could have been made then. Model selection, purging, gap, and embargo should all be organized around that distinction.

Continue with [tabular modeling and evaluation boundaries](/en/posts/language-models-for-tabular-data/) and [conformal prediction's coverage conditions](/en/posts/conformal-prediction-coverage-and-decisions/). Their feature interfaces and statistical guarantees also depend on legitimate temporal information.

## 9. Public References

1. [scikit-learn: Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage), leakage and the distinction between fitting training data and transforming testing data.
2. [Hyndman and Athanasopoulos: Forecasting: Principles and Practice, Time series cross-validation](https://otexts.com/fpp3/tscv.html), rolling origins and multi-step forecast evaluation.
3. [mlfinlab 0.12.0: Cross Validation](https://random-docs.readthedocs.io/en/latest/implementations/cross_validation.html), concepts of label-interval purging and embargo based on López de Prado's *Advances in Financial Machine Learning*. The versioned conceptual documentation is cited; no software run is claimed.
4. [scikit-learn: TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html), expanding training windows, row-count gaps, and equal-spacing conditions.
5. [Tatbul et al.: Precision and Recall for Time Series](https://arxiv.org/abs/1803.03639), evaluation of persistent labeled ranges.
