---
title: "Continual Learning: Retention, Fisher Constraints, and Replay"
description: "Derive supervised forgetting, EWC's diagonal Fisher penalty, iCaRL replay, and GEM constraints, then measure retention without hiding class-incremental difficulty."
date: 2026-12-24T01:01:00Z
lang: en
translationKey: continual-learning-retention-and-replay
tags: [Continual Learning, Supervised Learning, Catastrophic Forgetting, Experience Replay, Evaluation]
---

A classroom recognition model learns pens and markers, then rulers and protractors, and finally erasers and sharpeners. Each lesson has correct training labels. Yet a later model can recognize the newest objects while misclassifying objects it recognized last week. Reliable supervision for the current lesson does not protect previous decision boundaries.

This is supervised sequential continual learning: acquire new competence while retaining declared old competence under restricted historical-data access. The interesting question is not whether parameters changed, but what information about earlier problems survives, how it affects updates, and whether independent tests show retention.

## 1. Define the Learning Contract Before the Method

At stage $t$, training data $D_t$ contains labeled pairs $(x,y)$. Historical datasets are unavailable except for a permitted memory $M_{t-1}$. A simple current-stage objective is

$$
L_t(\theta)=\frac1{|D_t|}\sum_{(x,y)\in D_t}
-\log p_\theta(y\mid x).
$$

Optimizing this loss alone makes no explicit request to preserve old predictions. Continual learning specifies that request through an evaluation contract and a retention mechanism. Full joint retraining on all historical data is an informative reference, but violates a restricted-memory contract.

State whether stages are announced, whether data can be revisited within a stage, and when labels become available. Our classroom design permits multiple passes over the current lesson and provides training boundaries. It is not a single-pass online benchmark. Test labels never enter updates.

For the original classroom design, imagine 200 labeled training photographs per class, with separate validation and test objects. These counts are illustrative. Split by physical object before taking photographs: alternate views of the same pen must not cross partitions. At each lesson boundary, discard ordinary access to that lesson's training images; only explicitly selected memory survives.

This differs from unlabeled test-time adaptation, where an auxiliary objective must stand in for missing task labels. It also differs from reinforcement learning, where sampled actions receive rewards rather than supplied class targets. Retaining a supervised classifier does not establish that a system has improved its own improvement algorithm.

## 2. Task, Domain, and Class Incremental Are Different Tests

[Van de Ven, Tuytelaars, and Tolias](https://doi.org/10.1038/s42256-022-00568-3) distinguish three supervised scenarios through the mapping required at inference, not just the arrangement of training files.

| Scenario | Classroom interpretation | Information and required output |
| --- | --- | --- |
| Task incremental | Choose pen versus marker when told which lesson applies | Task identity available; task-specific heads or masks permitted |
| Domain incremental | Recognize the same objects under different lighting | No domain identity supplied; fixed output meanings |
| Class incremental | Recognize any object introduced so far | No lesson identity supplied; choose across the growing class set |

Task-incremental label spaces need not always be disjoint; available task identity is the important boundary. Domain-incremental learning here remains supervised during training, even though domain identity is absent at testing.

Our main sequence is class incremental. At the final stage, a pen must compete with all six classes. Restricting its prediction to the first lesson's two classes would quietly change the problem into an easier task-informed evaluation.

Known training boundaries and unknown inference identity are compatible. A class-incremental predictor need not output a separate task identifier, but must resolve cross-lesson alternatives. Unknown classes and rejection require an additional open-set protocol; neither follows automatically from adding new output classes.

## 3. Why Correct New Labels Can Cause Interference

Write $g_{\mathrm{old}}=\nabla L_{\mathrm{old}}(\theta)$ and $g_{\mathrm{new}}=\nabla L_{\mathrm{new}}(\theta)$. A plain gradient step on new data gives

$$
L_{\mathrm{old}}(\theta-\eta g_{\mathrm{new}})
-L_{\mathrm{old}}(\theta)
=-\eta g_{\mathrm{old}}^\top g_{\mathrm{new}}+O(\eta^2).
$$

A negative dot product predicts an old-loss increase to first order. The gradients share features and classifier parameters: improving a ruler feature can disturb a pen boundary. In a growing softmax classifier, new-class supervision also pressures competing old-class probabilities.

At an exact old optimum, the old gradient can be zero. Interference can still appear through curvature:

$$
\Delta L_{\mathrm{old}}\approx
\frac12\delta^\top H_{\mathrm{old}}\delta,
\qquad \delta=-\eta g_{\mathrm{new}}.
$$

Thus gradient alignment alone is not a complete theory of forgetting. Loss changes and accuracy changes are also distinct: probabilities can deteriorate before the winning class changes.

Large measured performance loss is commonly called catastrophic forgetting; there is no universal percentage threshold. Changed normalization buffers, preprocessing, or label definitions can also cause regressions. Preserve the old test distribution when diagnosing parameter interference, and separate legitimate semantic revisions from accidentally erased competence.

## 4. Derive EWC's Diagonal Fisher Penalty

[Kirkpatrick et al.'s EWC](https://arxiv.org/abs/1612.00796) retains an old parameter solution and estimates which changes are costly. For two datasets $A$ and $B$, conditional independence gives

$$
p(\theta\mid D_A,D_B)\propto
p(D_B\mid\theta)p(\theta\mid D_A).
$$

Let $\theta_A^*$ be a mode of the old posterior. A second-order expansion of its negative logarithm yields a local quadratic with posterior curvature. EWC motivates an approximation using a diagonal Fisher-based precision:

$$
-\log p(\theta\mid D_A)\approx C+
\frac{\lambda}{2}\sum_iF_{A,i}(\theta_i-\theta_{A,i}^*)^2.
$$

For a conditional probabilistic model, define the model Fisher diagonal as

$$
F_{A,i}=
\mathbb E_{x\sim D_A,\ \widetilde y\sim p_{\theta_A^*}(\cdot\mid x)}
\left[
\left(\frac{\partial\log p_{\theta_A^*}(\widetilde y\mid x)}
{\partial\theta_i}\right)^2
\right].
$$

Fisher is positive semidefinite. Its relationship to expected likelihood curvature requires regularity assumptions; it is not identically the arbitrary training-loss Hessian. Prior curvature and dataset-size scaling also matter when interpreting a posterior precision.

The resulting training objective and penalty gradient are

$$
L_{\mathrm{EWC}}=L_B+
\frac{\lambda}{2}\sum_iF_{A,i}(\theta_i-\theta_{A,i}^*)^2,
\qquad
\partial_iL_{\mathrm{penalty}}=
\lambda F_{A,i}(\theta_i-\theta_{A,i}^*).
$$

High-Fisher coordinates resist displacement more strongly; low-Fisher coordinates allow movement. This is a soft constraint, not freezing, and differs from an equal-strength penalty on every parameter.

For illustration only, let two coordinates have Fisher values $(100,1)$, displacements $(0.1,0.1)$, and $\lambda=1$. Their penalty contributions are $0.5$ and $0.005$; gradients are $10$ and $0.1$. Equal displacement receives unequal resistance. These numbers describe the formula, not retention measured on a network.

## 5. Fisher Summaries Are Local and Incomplete

An observed-label empirical estimate replaces model-sampled $\widetilde y$ with dataset labels. It can be useful, but is not the same expectation. Compute squared per-example score gradients before averaging. Squaring a batch-averaged gradient allows cancellation and gives a different statistic.

With average cross-entropy rather than a summed likelihood, $\lambda$ absorbs a different scale. Report loss reduction, Fisher normalization, sample count, and label-sampling convention. Otherwise two identically named EWC configurations can impose very different constraints.

Diagonalization drops parameter correlations. If two weights can move together without changing predictions, separate penalties may obstruct that useful direction. Conversely, a locally cheap coordinate may become damaging far from the anchor. Fisher estimated on common examples can miss rare distinctions.

An important parameter is not an important example, and neither is automatically a protected capability. A large Fisher entry says that the model's local predictive distribution is sensitive along that coordinate under the estimation distribution. It does not identify a semantic concept or supply an independent test of its preservation.

Across several stages, retaining separate anchors and importance vectors costs $O(TP)$ storage for $T$ stages and $P$ protected parameters. Quadratic terms can be consolidated algebraically, but re-estimating importance and recentering at a new solution changes the approximation. Keeping only the latest task's Fisher does not automatically summarize all earlier data.

Excessive protection can preserve old performance by preventing new learning. Small parameter drift is not behavioral proof, and an incompatible set of tasks may have no satisfactory shared solution. EWC's original supervised evidence includes permuted MNIST; it does not establish universal six-class recognition, unbounded retention, or privacy protection.

## 6. Replay and iCaRL Preserve Different Information

A simple replay baseline mixes current data with retained labeled examples:

$$
L_{\mathrm{mix}}=
(1-\alpha)\mathbb E_{D_t}\ell_\theta(x,y)
+\alpha\mathbb E_{M_{t-1}}\ell_\theta(x,y),
\qquad 0\le\alpha\le1.
$$

This defines expected weighting, not a guarantee that every minibatch contains the same proportions. Replay supplies historical inputs at which current boundaries can be corrected. Memory selection determines which history is represented.

Reservoir sampling approximates uniform sampling over the observed stream. Class-balanced memory answers a different question and can overrepresent rare classes relative to deployment prevalence. Neither objective should be silently substituted for the other.

[Rebuffi et al.'s iCaRL](https://arxiv.org/abs/1611.07725) combines exemplar replay, representation learning with old-output distillation, and nearest-mean-of-exemplars inference. With total exemplar budget $K$ and $C_t$ seen classes, the allocation is approximately $\lfloor K/C_t\rfloor$ per class. Herding builds an ordered subset whose running feature mean approximates the class mean; it is not merely choosing individually nearest images.

For normalized features $\phi_\theta$, recompute and normalize each exemplar mean under the current representation:

$$
\mu_c=\operatorname{normalize}
\left(\frac1{|M_c|}\sum_{x\in M_c}\phi_\theta(x)\right),
\qquad
\widehat y=\arg\min_{c\le C_t}\|\phi_\theta(x)-\mu_c\|^2.
$$

Original iCaRL learns with sigmoid outputs: old-class targets come from pre-update predictions on current data plus exemplars, while new-class targets use class indicators. Its inference rule is not simply the training head's argmax. Distillation transfers old responses; exemplars supply places where those responses are relevant.

Using an illustrative $K=60$, the classroom allocation shrinks from 30 to 15 to 10 examples per class. Re-embedding retained images allows prototypes to follow representation changes, but cannot recover discarded modes. A mean can poorly represent multiple appearance clusters. Fixed exemplar count also leaves class weights and prototypes growing; eventually insufficient exemplars make this design untenable.

Suppose the retained pen images all have dark barrels. Repeated replay can preserve that appearance while missing transparent pens. A good buffer score then measures rehearsal success, not class coverage. Compare independent slices by material, viewing angle, and background; augmentations cannot manufacture every missing distinction. Exemplar selection and replay frequency are separate decisions.

## 7. GEM Constrains Updates Using Remembered Examples

[Lopez-Paz and Ranzato's GEM](https://arxiv.org/abs/1706.08840) uses per-task memories to constrain the new gradient. Let $g$ be the current gradient and $g_j$ the gradient of old memory loss. It solves

$$
\min_v\frac12\|v-g\|^2
\quad\text{subject to}\quad g_j^\top v\ge0
\ \text{for each old task }j,
\qquad \theta^+=\theta-\eta v.
$$

The sign follows from $\Delta L_{M_j}\approx-\eta g_j^\top v$. A feasible direction allows old memory loss to decrease, rather than forcing predictions to stay identical. For an illustrative $g=(-1,1)$ and $g_1=(1,0)$, projection gives $v=(0,1)$.

This is a first-order constraint on selected memories, not an exact guarantee for finite steps or unseen examples. Curvature, unrepresentative memory, and repeated updates can still produce forgetting. Momentum or Adam can turn a projected raw gradient into a different displacement; the actual update must be considered.

Per-task gradient computation and the quadratic program add cost as tasks accumulate. The original GEM framework supplies task descriptors. Applying its constraint idea to a task-agnostic class-incremental classifier requires an explicit implementation and evaluation, not relabeling its reported results.

EWC preserves a parameter-space sensitivity summary, replay preserves inputs, and GEM uses remembered inputs to restrict directions. They are complementary information choices, not three synonyms for remembering.

## 8. Read a Retention Matrix Without Conflating Metrics

The following is an **original hypothetical classroom example; all numbers are illustrative, not experimental or paper results**. Each lesson introduces two classes. Independent test sets contain fresh objects, not replay images. Let $a_{t,j}$ be accuracy on lesson $j$ after stage $t$. Every populated cell uses all classes seen at that stage, with no lesson mask.

| Trained through | Pen / marker | Ruler / protractor | Eraser / sharpener |
| --- | --- | --- | --- |
| Stage 1 | 92% | Not evaluated | Not evaluated |
| Stage 2 | 89% | 90% | Not evaluated |
| Stage 3 | 85% | 94% | 91% |

Final average accuracy is

$$
AA_T=\frac1T\sum_{j=1}^Ta_{T,j}=90\%.
$$

Following GEM's diagonal-baseline convention,

$$
BWT_T=\frac1{T-1}\sum_{j<T}(a_{T,j}-a_{j,j})
=\frac{-7+4}{2}=-1.5
\ \text{percentage points}.
$$

One lesson lost seven points while another gained four. Their average hides the largest regression. The new lesson's 91% measures acquisition, not retention.

Declare the forgetting convention separately. A signed historical-peak definition excluding the final stage is

$$
f_j=\max_{j\le s<T}a_{s,j}-a_{T,j}.
$$

Here $(f_1,f_2)=(7,-4)$ points, averaging 1.5. A nonnegative version uses $\max(0,f_j)$ and averages 3.5. Including the final stage in the peak produces that nonnegative version. Signed forgetting equals $-BWT$ here only because historical peaks equal diagonal values; if an old lesson improved at an intermediate stage and later declined, the metrics would differ.

Average incremental accuracy averages stage-level $AA_t$: $(92+89.5+90)/3=90.5\%$, not final accuracy. GEM-style forward transfer compares pre-training performance on a future task with an initialization baseline. This growing-class example provides no comparable output space for unintroduced classes, so it does not report FWT. Faster acquisition requires its own matched learning-curve comparison.

Because later stages introduce more competing classes, these retention metrics include cross-class discrimination difficulty as well as representation interference. Optional task-masked diagnostics can help locate errors, but must not replace the main class-incremental score.

The table gives each lesson equal weight. Since each contains two classes, this can match a class-macro average when class sampling is balanced. With unequal lesson sizes, equal-lesson and equal-class weighting differ. Sample-weighted accuracy answers yet another question and can hide a rare class behind common objects; report the chosen denominator.

## 9. Evaluate Under Memory, Privacy, and Cost Limits

Compare sequential fine-tuning, a frozen-representation baseline with an expanding classifier, EWC, and simple replay before adding combinations. A full-history joint reference is useful when allowed, but is neither an admissible restricted-memory method nor a guaranteed mathematical upper bound.

Match class order, initialization, current-data access, and tuning budget. Report multiple orders and seeds. Freeze validation rules for $\lambda$, replay weighting, memory selection, and stopping. Final test labels cannot select exemplars or the best checkpoint.

Changing the order changes which distinctions must survive longest and which classes meet only through memory. Report both final outcomes and stage trajectories. Also distinguish a permanently frozen classifier from frozen features with trainable new-class weights: the former cannot meaningfully acquire the new categories and is only an old-capability reference.

Separate memory examples from independent old-class tests. Report per-class recall, cross-lesson confusion, calibration, acquisition curves, and the full retention matrix. Use confidence intervals respecting dependence between objects or capture sessions. Mean accuracy and mean BWT cannot certify every class.

Count bytes, not just exemplars: raw inputs, labels, stored outputs, prototypes, Fisher vectors, anchors, optimizer state, and checkpoints. Track current/replayed example presentations, teacher forwards, Fisher estimation, GEM projections, wall time, and peak memory separately. Equal update counts do not mean equal cost.

Replay data needs consent, access control, retention limits, and deletion handling. Features, logits, and model weights are not automatically anonymous. Removing an exemplar prevents future replay but does not erase its past influence from weights or Fisher summaries. Synthetic replay adds generator cost and its own forgetting risk; it provides no automatic privacy guarantee.

Record preprocessing, label mappings, normalization buffers, memory membership, and prototype versions with each checkpoint. Rollback must restore compatible state, not weights alone. If old labels legitimately change meaning, define the new policy explicitly rather than protect obsolete targets.

For classroom adoption, predeclare minimum old-class recall and an acceptable new-class acquisition level on validation data, then audit both independently. A candidate that preserves pens but fails sharpeners has not solved the learning contract. Rejecting it may be the correct deployment decision, but is not evidence that the update algorithm learned successfully.

This article runs no training experiment. The public evidence supports concrete retention mechanisms under particular protocols. A deployment claim requires new evidence at the actual class counts, label quality, memory permissions, and resource budget.

## 10. Public References and Related Reading

1. Kirkpatrick et al., [Overcoming catastrophic forgetting in neural networks](https://arxiv.org/abs/1612.00796), PNAS 2017; arXiv v2. Bayesian motivation and diagonal Fisher-weighted EWC.
2. Rebuffi et al., [iCaRL: Incremental Classifier and Representation Learning](https://arxiv.org/abs/1611.07725), CVPR 2017; arXiv v2. Exemplar management, representation learning, and class-incremental inference.
3. Lopez-Paz and Ranzato, [Gradient Episodic Memory for Continual Learning](https://arxiv.org/abs/1706.08840), NIPS 2017. Memory-gradient constraints and ACC/BWT/FWT definitions.
4. Van de Ven, Tuytelaars, and Tolias, [Three types of incremental learning](https://doi.org/10.1038/s42256-022-00568-3), Nature Machine Intelligence 2022; [public full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC9771807/). Task, domain, and class-incremental evaluation distinctions.

[Test-Time Adaptation: Objectives and State](/en/posts/test-time-adaptation-objectives-and-state/) addresses updates without task labels; this article supplies supervised historical constraints. [Distillation: Supervision and Distribution](/en/posts/distillation-supervision-and-distribution/) examines what teacher targets transfer and where they apply; iCaRL adds a bounded historical-input memory.

[From Supervised Learning to GRPO](/en/posts/reinforcement-learning-to-grpo/) follows reward-based policy updates. [Recursive Improvement: Evidence](/en/posts/recursive-improvement-evidence/) separates better task systems from better improvers. Neither is a substitute for measuring the old supervised competencies retained after each new lesson.
