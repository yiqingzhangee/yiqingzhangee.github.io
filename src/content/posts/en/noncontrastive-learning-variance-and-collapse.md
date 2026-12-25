---
title: "Why Representations Should Not Collapse Without Negatives"
description: "Work through a catalog-image covariance calculation, distinguish constant from dimensional collapse, compare four noncontrastive methods, and derive the Gram identity with exact normalization assumptions."
date: 2026-12-25T01:59:00Z
lang: en
translationKey: noncontrastive-learning-variance-and-collapse
tags: [Self-Supervised Learning, Representation Learning, VICReg, Barlow Twins, BYOL, SimSiam]
---

A lighting retailer wants to organize its image catalog. One lamp appears in a white-background photograph, a furnished room, and a detail shot. The representation should retain shade shape, support structure, and the presence of a dimmer knob while ignoring photographic backgrounds. Suppose we create two views of each image and make their embeddings agree, without designating any negatives.

This avoids explicitly repelling different lamps, but introduces a more basic problem: identical outputs for every photograph guarantee perfect agreement. A subtler failure has thousands of changing coordinates, all recording only background brightness.

This fictional catalog supplies the examples below. Every numerical value is a teaching construction, not a training measurement. The subject is usable variation and the distinction between objective values and learning dynamics, rather than candidate classification, negative mining, or cross-modal alignment theorems.

## 1. Constant and Dimensional Collapse Differ

Let the backbone produce $h=f(x)$ and the projector produce $z=g(h)\in\mathbb R^d$. Stack a batch into $Z\in\mathbb R^{n\times d}$, with samples in rows. Two views produce $Z,Z'$. A direct invariance objective is

$$
s(Z,Z')=\frac1n\sum_{i=1}^n\|z_i-z'_i\|_2^2.
$$

Setting $z_i=z'_i=b$ for every input gives $s=0$. The constant can be nonzero, so monitoring vector norms alone misses this failure. Unit normalization also permits every image to occupy the same unit vector.

**Constant collapse** removes all differences between inputs: centered covariance is zero. **Dimensional collapse** preserves differences in only a few linear directions. For $z=(u,u,u)$, every coordinate varies but the point cloud lies on a line. Near-collapse matters too: small, nonzero eigenvalues may be practically unreliable.

Low rank is not automatically failure. A task requiring one binary attribute may need little capacity. The risk is unintended loss of distinctions the task needs. Conversely, independent photographic noise can create a full-rank covariance without supporting lamp recognition. Statistical spread and semantic usefulness are separate properties.

## 2. VICReg Gives Three Terms Different Jobs

VICReg [1, §4.1] regularizes each branch separately. Center the samples and use the sample-covariance convention:

$$
\bar z=\frac1n\sum_i z_i,\qquad
\widetilde Z=Z-\mathbf1\bar z^\top,\qquad
C(Z)=\frac{\widetilde Z^\top\widetilde Z}{n-1},\quad n>1.
$$

Coordinate variance is $C_{jj}$. The variance term is actually a hinge on standard deviation:

$$
v(Z)=\frac1d\sum_{j=1}^d
\max\left(0,\gamma-\sqrt{C_{jj}(Z)+\epsilon}\right).
$$

Here $\gamma>0$ supplies a lower threshold and $\epsilon>0$ stabilizes the square root. This does not force variance to equal one: exceeding the threshold earns no further reward from this term. Precisely, zero penalty requires $C_{jj}\geq\gamma^2-\epsilon$; penalizing constants requires $\gamma>\sqrt\epsilon$.

The covariance term discourages redundant variation:

$$
c(Z)=\frac1d\sum_{j\ne k}C_{jk}(Z)^2,\qquad
\mathcal L=\lambda s+\mu[v(Z)+v(Z')]
+\nu[c(Z)+c(Z')].
$$

Positive weights balance agreement, coordinate variation, and decorrelation. Covariance alone accepts the zero matrix. Variance alone accepts copying one changing signal into every coordinate.

Strictly positive diagonal variances and exactly zero off-diagonal covariances would produce a full-rank covariance. Finite-weight soft penalties do not establish those conditions. With the stabilizer, the variance gradient with respect to outputs can still vanish at an exactly constant representation. Giving constants a higher objective value is not proof that every initialization escapes them. Effective training evidence must remain distinct from universal convergence guarantees.

Scale also matters. Multiplying outputs by a positive scalar scales squared agreement quadratically and the squared covariance penalty quartically; the standard-deviation hinge changes according to which coordinates remain below its threshold. Interpret weights together with output units. A small covariance penalty may reflect shrinking outputs rather than resolved redundancy, so read it alongside standard deviations and total variance.

## 3. Calculate Covariance for Four Lamps

Consider these projected outputs. Coordinate two duplicates coordinate one at twice its scale; coordinate three varies differently. The descriptions identify rows, not proven meanings of coordinates.

| Sample | Catalog description | Coordinate 1 | Coordinate 2 | Coordinate 3 |
| --- | --- | --- | --- | --- |
| A | Round shade, short support | 1 | 2 | 0 |
| B | Round shade, long support | 2 | 4 | 1 |
| C | Square shade, short support | 3 | 6 | 1 |
| D | Square shade, long support | 4 | 8 | 0 |

The mean is $(2.5,5,0.5)$, giving

$$
\widetilde Z=
\begin{pmatrix}
-1.5&-3&-0.5\\
-0.5&-1&0.5\\
0.5&1&0.5\\
1.5&3&-0.5
\end{pmatrix}.
$$

Column squared sums are $5,20,1$. The first two columns have product sum $10$. Products for columns one and three sum to $0.75-0.25+0.25-0.75=0$; columns two and three give $1.5-0.5+0.5-1.5=0$. Divide by $n-1=3$:

$$
C=\begin{pmatrix}
5/3&10/3&0\\
10/3&20/3&0\\
0&0&1/3
\end{pmatrix}.
$$

Choose $\gamma=1$ and, only for this calculation, $\epsilon=0$. Standard deviations are $(\sqrt{5/3},\sqrt{20/3},\sqrt{1/3})$, so

$$
v=\frac{1-\sqrt{1/3}}3\approx0.1409,\qquad
c=\frac{2(10/3)^2}{3}=\frac{200}{27}\approx7.4074.
$$

The off-diagonal sum includes both $(1,2)$ and $(2,1)$. Eigenvalues are $25/3,1/3,0$: only two independent directions remain. Identical outputs in the other view give $s=0$, but the two branches still contribute $2\mu v+2\nu c$.

Replacing column two with $(0,1,1,0)$ merely makes it duplicate column three. Alternatively, set every column to $(-1,-1,1,1)$. Each standard deviation exceeds one, so the variance penalty vanishes, yet covariance has every entry equal to $4/3$ and rank one. Passing coordinate-variance checks does not exclude dimensional collapse.

Set every row to $(2,2,2)$ instead. Covariance and its penalty vanish, but $v=1$. These counterexamples isolate adequate variation from independent variation. The unstabilized teaching calculation is not a recommended training configuration.

## 4. Barlow Twins Uses Cross-View Correlation

Barlow Twins [2, §2.1] is not VICReg with renamed terms. For column-centered outputs, define

$$
R_{jk}=
\frac{\sum_i\widetilde Z_{ij}\widetilde Z'_{ik}}
{\sqrt{\sum_i\widetilde Z_{ij}^2}
\sqrt{\sum_i(\widetilde Z'_{ik})^2}},
\qquad
\mathcal L_{\mathrm{BT}}=
\sum_j(1-R_{jj})^2+\alpha\sum_{j\ne k}R_{jk}^2.
$$

The denominator requires nonzero columns; implementation stabilizers alter the exact formula. Diagonal entries near one encourage corresponding coordinates to agree across views. Off-diagonal entries near zero discourage cross-view redundancy between different coordinates. VICReg instead computes scale-sensitive covariance within each branch.

For the example with $Z'=Z$,

$$
R=\begin{pmatrix}1&1&0\\1&1&0\\0&0&1\end{pmatrix}.
$$

The diagonal loss is zero and the redundancy loss is $2\alpha$. Coordinate three has small variance but perfect self-correlation. The ideal Barlow Twins formula does not apply VICReg's standard-deviation penalty to it. Correlation measures relative shared variation; covariance also depends on magnitude.

Only when the two views coincide does this become a single-branch correlation matrix. Cross-view correlation is not generally interchangeable with within-branch covariance. Standardization removes scale differences without creating information, and zero correlation does not establish statistical independence: nonlinear dependence may remain.

## 5. BYOL and SimSiam Also Depend on Updates

BYOL [3, §3.1] has an online backbone, projector, and predictor $p_\theta$. Its target branch has a backbone and projector, but no predictor. It matches normalized online predictions to target projections:

$$
\ell=\left\|
\frac{p_\theta(z_\theta)}{\|p_\theta(z_\theta)\|_2}
-\operatorname{sg}\left(
\frac{z'_\xi}{\|z'_\xi\|_2}\right)
\right\|_2^2,\qquad
\xi\leftarrow m\xi+(1-m)\theta.
$$

EMA applies only to corresponding online and target parameters, not to a nonexistent target predictor. Gradients update the online network; exponential averaging updates the target. Swapping views supplies another loss term. Stop-gradient, $\operatorname{sg}$, leaves forward values unchanged but blocks the target gradient path.

SimSiam [4, §3] has no EMA encoder. The views share backbone and projector weights, while a predictor makes the paths asymmetric:

$$
\mathcal L_{\mathrm{SS}}=
-\frac12\left[
\widehat{p(z_1)}^\top\operatorname{sg}(\hat z_2)
+\widehat{p(z_2)}^\top\operatorname{sg}(\hat z_1)
\right].
$$

Hats denote unit normalization. A branch stopped in the first term still receives gradients through its prediction path in the second. Stop-gradient does not permanently freeze half the model.

Both forward matching objectives admit suitable constant outputs with perfect agreement. Stop-gradient changes the optimization vector field; it does not insert an explicit variance threshold into the forward loss. SimSiam's ablations support its importance under the studied settings, but the authors explicitly state that their alternating-optimization hypothesis does not explain why collapse is prevented [4, §5.3]. BYOL's optimal-predictor interpretation also uses simplifying assumptions [3, §3.2].

None of EMA, predictors, or stop-gradient alone establishes a universal no-collapse theorem. Changes to normalization, predictor learning speed, capacity, or views require new spectrum and task checks. Objective values, update rules, and empirical outcomes are distinct evidence.

## 6. Where the Two Gram Views Are Equal

Garrido and colleagues [5, §3] study squared off-diagonal penalties. Retaining samples in rows, take any real $A\in\mathbb R^{n\times d}$:

$$
G_s=AA^\top,\qquad G_d=A^\top A,\qquad
\|G_s\|_F^2=\|G_d\|_F^2=\sum_r\sigma_r(A)^4.
$$

Cyclic trace identities prove this without centering or normalization. The matrices usually have different sizes; they are not elementwise equal. Let $\operatorname{off}$ remove the diagonal, and define $L_s=\|\operatorname{off}(G_s)\|_F^2$ and $L_d=\|\operatorname{off}(G_d)\|_F^2$. Then

$$
L_s+\sum_i\|A_{i,:}\|_2^4
=L_d+\sum_j\|A_{:,j}\|_2^4.
$$

Deleting diagonals requires fourth-power norm corrections. If every row norm is fixed to $a$ and every column norm to $b$ on the same feasible set,

$$
L_s-L_d=db^4-na^4,\qquad na^2=db^2.
$$

The difference is constant, so the squared penalties have the same minimizers, not necessarily equal values. A rectangular matrix cannot generally have all row and column norms equal to one simultaneously. Fixing only row norms leaves the column fourth-power sum variable, and conversely.

To connect this to sample covariance, set $A=\widetilde Z/\sqrt{n-1}$. Then $G_d=C(Z)$ and $G_s=\widetilde Z\widetilde Z^\top/(n-1)$. Comparing uncentered cosine similarities with centered sample covariance skips required transformations. VICReg's variance hinge fixes neither all column norms nor all row norms.

The identity does not cover full InfoNCE exponentials, temperature, or candidate denominators. It does not replace two-view cross-correlation with one matrix's self-product or equate BYOL and SimSiam dynamics. Its contribution is a precise connection between two views of second-order redundancy, not universal equivalence of self-supervised methods.

A small counterexample tests whether row normalization alone suffices. Let $A_1=I_2$ and let both rows of $A_2$ equal $(1,0)$. All row norms are one. For $A_1$, both penalties vanish; for $A_2$, $L_s=2$ but $L_d=0$. The column fourth-power sum changes from two to four, explaining the difference exactly. The latter dimension penalty vanishes because one column is dead, not because both coordinates are healthy.

## 7. Diagnose Spectra With Scale and Readout Fixed

On a fixed held-out catalog, calculate centered covariance eigenvalues $\lambda_1\geq\cdots\geq\lambda_d\geq0$. Near-zero total variance suggests constant collapse. Dominance by a few eigenvalues suggests limited effective dimensionality. One summary is

$$
q_j=\frac{\lambda_j}{\sum_k\lambda_k},\qquad
r_{\mathrm{eff}}=\exp\left(-\sum_{q_j>0}q_j\log q_j\right).
$$

This is undefined at zero total variance: report collapse rather than silently dividing by a tiny substitute. The example has nonzero proportions $25/26,1/26$, giving effective rank about $1.177$, which captures imbalance better than its strict rank of two.

Measure backbone $h$, projection $z$, and prediction outputs separately. Healthy projector statistics do not certify backbone quality. Distinguish original scale from normalized directions. Whitening can flatten eigenvalues within a retained nonzero subspace, but cannot restore lost directions and may amplify estimation noise.

Centered sample rank is at most $\min(d,n-1)$. A few dozen images cannot establish full covariance rank for thousands of coordinates. Fix sample count, object weighting, and numerical thresholds. Additional independent lamps provide stronger evidence than repeated shots of one lamp.

With limited computation, report cumulative variance in leading directions and the number distinguishable at a fixed threshold, without declaring unestimated tails zero. A catalog dominated by round shades also produces a distribution-specific spectrum. Natural and model-balanced sampling can be reported separately; balanced sampling helps inspect rare structures but does not represent actual traffic.

## 8. Test Whether Healthy Statistics Serve the Catalog

Split by lamp model into training, validation, and testing. Audit near-duplicate main images and photographic-template leakage separately. Mild exposure, background, and crop changes may be reasonable views, but regularly removing the dimmer knob conflicts with a task that needs it. Color-specific product variants also make arbitrary color invariance inappropriate.

Freeze the backbone and train linear probes with a fixed labeling budget for shade shape, support structure, knob presence, and photographic source. The first three test useful readout; the last tests shortcuts. Probe failure does not prove that information is absent, and success does not establish that the deployed retrieval interface uses it.

Use paired tests: preserve the lamp while changing its background, then preserve the background while changing the support or knob. The first should produce stability; the second should produce sensitivity. Report individual attributes and rare models rather than one aggregate category score. A well-spread representation that recognizes only studios still fails the catalog.

Compare methods with backbone, data, views, and training budget controlled. Record projector width, the scope of batch statistics, optimizer, and elapsed time. Removing variance, covariance, or stop-gradient can isolate a mechanism in that comparison; it does not prove a cross-architecture theorem. No negatives also does not mean independent examples: batch means, covariances, and normalization still couple photographs.

Keep three acceptance checks together: matching loss, scale and spectrum, and held-out attribute performance. The first two diagnose training; the third tests task value. No lamp experiment has been run here, so this article supplies neither a performance ranking nor optimal hyperparameters.

Freeze probe labels, regularization selection, and preprocessing. Select the readout interface on validation data rather than choosing a projection layer after seeing test results. Aggregate uncertainty by lamp model, not by correlated photographs.

Separate bad view semantics from statistical collapse. If shade probes work but knob probes fail despite a healthy spectrum, inspect knob-removing crops first. If every attribute fails and total variance vanishes, investigate constant outputs and scale. If variance remains substantial in one dominant direction, investigate redundant coordinates and background shortcuts. Observations, rather than method names, should determine this diagnostic order.

## 9. Related Reading and Boundaries

[Contrastive negatives and geometry](/en/posts/contrastive-learning-negatives-and-geometry/) concerns candidate competition. This article adds constant-output counterexamples, a full second-order calculation, and asymmetric update analysis rather than repeating negative sampling. [JEPA representation alignment](/en/posts/platonic-representation-jepa/) studies shared cross-modal structure; single-space decorrelation here implies no cross-modal isomorphism.

[World models](/en/posts/world-models-from-video-to-control/) require representations useful for action consequences, illustrating why noncollapse does not establish decision sufficiency. [Sparse autoencoders and causal features](/en/posts/sparse-autoencoders-and-causal-features/) test intervention effects. Covariance coordinates here acquire no causal interpretation from being decorrelated.

The independent additions are the teaching structure, lamp counterexamples, and evaluation design, not a new anti-collapse theorem. Variance, correlation, and spectra describe retained changes; view semantics and downstream tests establish whether those changes matter.

## 10. References

- **[1]** Adrien Bardes, Jean Ponce, Yann LeCun. [VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning](https://arxiv.org/html/2105.04906v3), ICLR 2022. Checked v3, §4.1: standard-deviation hinge, $n-1$ covariance, and both branch penalties.
- **[2]** Jure Zbontar et al. [Barlow Twins: Self-Supervised Learning via Redundancy Reduction](https://arxiv.org/html/2103.03230v3), ICML 2021. Checked §2.1: centered cross-view correlation and diagonal/off-diagonal objectives.
- **[3]** Jean-Bastien Grill et al. [Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning](https://arxiv.org/html/2006.07733v3), NeurIPS 2020. Checked §3: online predictor, target EMA, and conditional behavioral interpretation.
- **[4]** Xinlei Chen, Kaiming He. [Exploring Simple Siamese Representation Learning](https://arxiv.org/html/2011.10566v1), CVPR 2021. Checked §3, §4.1, and §5.3: stop-gradient ablation versus noncollapse remaining an empirical observation.
- **[5]** Quentin Garrido, Yubei Chen, Adrien Bardes, Laurent Najman, Yann LeCun. [On the duality between contrastive and non-contrastive self-supervised learning](https://arxiv.org/html/2206.02574v2), 2022 preprint v2. Checked §3 and Appendix A.
