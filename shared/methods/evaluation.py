"""shared.methods.evaluation — diagnostic accuracy, ROC, agreement, calibration and cross-validation from scratch
(module 29). Labels are 0/1 with 1 = condition present."""
from __future__ import annotations

import math

import numpy as np

__all__ = ["confusion", "diagnostic_metrics", "predictive_values", "roc_points", "sensitivity_at_specificity", "auc_trapezoid", "auc_rank", "auc_midrank", "auc_at_risk", "mcc",
           "cohens_kappa", "brier_score", "kfold_indices", "pr_points", "average_precision", "calibration_bins",
           "regression_metrics", "lognormal_best_point"]


def confusion(y_true, y_pred) -> tuple[int, int, int, int]:
    """The two-by-two table: (true negatives, false positives, false negatives, true positives).

    🗣️ Plain: count the four kinds of result — well and told well, well but flagged, ill but missed, ill and caught.
    💻 Developer: four boolean sums; O(n); same order as sklearn's confusion_matrix(...).ravel().
    🔬 Technical: TN = Σ(1 − y)(1 − ŷ), FP = Σ(1 − y)ŷ, FN = Σ y(1 − ŷ), TP = Σ yŷ.

    Hand-derived: confusion([0, 0, 1, 1], [0, 1, 1, 0]) = (1, 1, 1, 1).
    """
    y, p = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    return int((~y & ~p).sum()), int((~y & p).sum()), int((y & ~p).sum()), int((y & p).sum())


def diagnostic_metrics(y_true, y_pred) -> dict:
    """Sensitivity, specificity, PPV and NPV at the sample's own prevalence.

    🗣️ Plain: sensitivity — of the ill, how many were caught; specificity — of the well, how many were cleared; PPV — of
    those flagged, how many are ill; NPV — of those cleared, how many are well.
    💻 Developer: ratios of the confusion counts; O(n); NaN where a denominator is zero.
    🔬 Technical: sens = TP/(TP + FN), spec = TN/(TN + FP), PPV = TP/(TP + FP), NPV = TN/(TN + FN); PPV and NPV depend
    on prevalence, sensitivity and specificity do not.

    Hand-derived: y = [1,1,1,1,0,0,0,0,0,0], ŷ = [1,1,1,0,1,0,0,0,0,0] → TP 3, FN 1, FP 1, TN 5 → sensitivity 0.75,
    specificity 5/6 = 0.83333333, PPV 0.75, NPV 0.83333333.
    """
    tn, fp, fn, tp = confusion(y_true, y_pred)
    div = lambda a, b: a / b if b else float("nan")
    return {"sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp), "ppv": div(tp, tp + fp), "npv": div(tn, tn + fn)}


def predictive_values(sensitivity: float, specificity: float, prevalence: float) -> tuple[float, float]:
    """PPV and NPV of a test with known sensitivity and specificity, at any prevalence.

    🗣️ Plain: the same test means something different in a clinic where the condition is common and in a population
    screen where it is rare.
    💻 Developer: Bayes' rule for each; returns (ppv, npv); O(1).
    🔬 Technical: PPV = sens·π / (sens·π + (1 − spec)(1 − π)), NPV = spec(1 − π) / (spec(1 − π) + (1 − sens)π).

    Hand-derived: predictive_values(0.9, 0.95, 0.01) = (0.009/0.0585, 0.9405/0.9415) = (0.15384615, 0.99893787).
    """
    p, s, c = prevalence, sensitivity, specificity
    return s * p / (s * p + (1 - c) * (1 - p)), c * (1 - p) / (c * (1 - p) + (1 - s) * p)


def roc_points(y_true, score) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ROC curve: false-positive rate and sensitivity at every threshold on the score.

    🗣️ Plain: slide the cut-off from "flag nobody" to "flag everybody" and record, at each step, how many ill patients
    are caught and how many well ones are wrongly flagged.
    💻 Developer: thresholds are +inf then the distinct scores, descending; a patient is flagged when score ≥
    threshold; returns (fpr, tpr, thresholds); O(n log n).
    🔬 Technical: {(FPR(t), TPR(t)) : t ∈ ℝ}, a monotone step curve from (0, 0) to (1, 1); invariant to any strictly
    increasing transform of the score.

    Hand-derived: y = [0, 0, 1, 1], score = [0.1, 0.4, 0.35, 0.8] → fpr [0, 0, 0.5, 0.5, 1], tpr [0, 0.5, 0.5, 1, 1].
    """
    y, s = np.asarray(y_true).astype(bool), np.asarray(score, float)
    thr = np.r_[np.inf, np.unique(s)[::-1]]
    tpr = np.array([(s[y] >= t).mean() for t in thr])
    fpr = np.array([(s[~y] >= t).mean() for t in thr])
    return fpr, tpr, thr


def sensitivity_at_specificity(y_true, score, specificity: float = 0.9) -> float:
    """The largest sensitivity any threshold on the score reaches while keeping specificity at or above a floor.

    🗣️ Plain: decide first how many well patients may be wrongly flagged (at most 1 in 10 for a specificity of 0.90),
    set the cut-off as low as that allows, and count the share of ill patients it catches.
    💻 Developer: fpr, tpr = roc_points(y, score)[:2]; max(tpr[fpr ≤ 1 − specificity]); O(n·T) for T distinct scores,
    as roc_points.
    🔬 Technical: sup{TPR(t) : FPR(t) ≤ 1 − s}, one point of the ROC curve; thresholds are taken at observed scores,
    with no interpolation, so a score with heavy ties can fall short of the floor's exact value. Invariant to any
    strictly increasing transform of the score.

    Hand-derived: y = [0, 0, 1, 1], score = [0.1, 0.4, 0.35, 0.8]: fpr [0, 0, 0.5, 0.5, 1], tpr [0, 0.5, 0.5, 1, 1];
    specificity 0.9 allows fpr 0 → 0.5; specificity 0.5 allows fpr 0.5 → 1.
    """
    fpr, tpr, _ = roc_points(y_true, score)
    return float(tpr[fpr <= 1 - specificity + 1e-12].max())


def auc_trapezoid(fpr, tpr) -> float:
    """Area under a ROC curve by the trapezoid rule.

    🗣️ Plain: one number for the whole curve: 0.5 is guessing, 1 is perfect ranking.
    💻 Developer: Σ (x₂ − x₁)(y₁ + y₂)/2 over consecutive points; O(n).
    🔬 Technical: ∫₀¹ TPR d(FPR); for the empirical step curve with ties joined linearly it equals the Mann–Whitney
    estimate (auc_rank).

    Hand-derived: the points from roc_points' example give 0.5·0.5 + 0.5·1 = 0.75.
    """
    x, y = np.asarray(fpr, float), np.asarray(tpr, float)
    return float(((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2).sum())


def auc_rank(y_true, score) -> float:
    """AUC as a probability: how often an ill patient scores above a well one (ties count half).

    🗣️ Plain: pick one ill and one well patient at random; the AUC is the chance the score puts the ill one higher.
    💻 Developer: compare every ill–well pair; O(n_pos·n_neg) as written.
    🔬 Technical: AUC = P(S⁺ > S⁻) + ½P(S⁺ = S⁻) = U/(n₊n₋), the Mann–Whitney statistic; says nothing about calibration
    or about any one threshold.

    Hand-derived: y = [0, 0, 1, 1], score = [0.1, 0.4, 0.35, 0.8]: of the four ill–well pairs, three are ordered
    correctly → 0.75.
    """
    y, s = np.asarray(y_true).astype(bool), np.asarray(score, float)
    pos, neg = s[y][:, None], s[~y][None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def auc_midrank(y_true, score) -> float:
    """AUC from ranks: the same number as auc_rank, in O(n log n) time and O(n) memory, for tens of thousands of patients.

    🗣️ Plain: line every patient up by score; the AUC is how far up the line the ill patients sit on average, scaled so
    that 0.5 is guessing and 1 is every ill patient above every well one.
    💻 Developer: midranks of the scores (ties share the average of their ranks), via argsort and np.unique; AUC =
    (sum of the ill patients' ranks − n₊(n₊ + 1)/2) / (n₊n₋). O(n log n).
    🔬 Technical: the Mann–Whitney U statistic U = R₊ − n₊(n₊ + 1)/2 with midranks for ties, U/(n₊n₋) = P(S⁺ > S⁻) +
    ½P(S⁺ = S⁻), identical to auc_rank.

    Hand-derived: y = [0, 0, 1, 1], score = [0.1, 0.4, 0.35, 0.8]: ranks [1, 3, 2, 4]; the ill hold 2 + 4 = 6;
    (6 − 3)/4 = 0.75. With score = [0, 1, 1, 1] the three tied share rank 3: (3 + 3 − 3)/4 = 0.75.
    """
    y, s = np.asarray(y_true).astype(bool), np.asarray(score, float)
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    mid = np.cumsum(counts) - (counts - 1) / 2                           # midrank of each distinct score
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((mid[inv][y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc_at_risk(p, score) -> float:
    """The AUC a score is expected to reach when each patient's outcome is drawn from a known true risk p.

    🗣️ Plain: on synthetic data each patient's true chance of the outcome is known. Instead of judging a model on one
    roll of the dice (who in fact had the outcome), weigh every pair of patients by how likely it is that the first
    has the outcome and the second does not, and count how often the score puts the first higher.
    💻 Developer: group patients by distinct score (np.unique); with P_g = Σ p and N_g = Σ (1 − p) in group g,
    concordant = Σ_g P_g·(N of all lower groups) + ½ Σ_g (P_g N_g − Σ_{i∈g} p_i(1 − p_i)); pairs = Σp·Σ(1 − p) −
    Σ p_i(1 − p_i); AUC = concordant / pairs. O(n log n), memory O(n).
    🔬 Technical: AUC* = Σ_{i≠j} p_i(1 − p_j)[1(s_i > s_j) + ½·1(s_i = s_j)] / Σ_{i≠j} p_i(1 − p_j): the expected
    number of correctly ordered case–non-case pairs over the expected number of such pairs, outcomes independent
    Bernoulli(p_i). A ratio of expectations, not the expectation of the ratio; with p ∈ {0, 1} it is the ordinary AUC.

    Hand-derived: p = [1, 0, 1, 0], score = [0.9, 0.1, 0.4, 0.5]: three of four case–non-case pairs are ordered
    correctly → 0.75 (auc_midrank's answer). p = [0.8, 0.2], score = [2, 1]: 0.8·0.8 / (0.8·0.8 + 0.2·0.2) = 0.64/0.68 =
    0.9412; tied scores [1, 1] give 0.5.
    """
    p, s = np.asarray(p, float), np.asarray(score, float)
    _, inv = np.unique(s, return_inverse=True)
    P, N = np.bincount(inv, p), np.bincount(inv, 1 - p)
    self_pairs = p * (1 - p)
    below = np.concatenate([[0.0], np.cumsum(N)[:-1]])
    conc = (P * below).sum() + 0.5 * ((P * N).sum() - self_pairs.sum())
    return float(conc / (p.sum() * (1 - p).sum() - self_pairs.sum()))


def mcc(tn: int, fp: int, fn: int, tp: int) -> float:
    """Matthews correlation coefficient: one balanced score from all four boxes of the table.

    🗣️ Plain: +1 for perfect, 0 for no better than chance, −1 for always wrong — and, unlike accuracy, not fooled when
    almost everyone is well.
    💻 Developer: (TP·TN − FP·FN)/√((TP+FP)(TP+FN)(TN+FP)(TN+FN)); 0 when a margin is empty; O(1).
    🔬 Technical: the Pearson correlation between the 0/1 truth and the 0/1 prediction (the φ coefficient).

    Hand-derived: mcc(1, 1, 1, 1) = 0; mcc(5, 0, 0, 5) = 1.
    """
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den else 0.0


def cohens_kappa(a, b) -> float:
    """Agreement between two raters beyond what chance alone would give.

    🗣️ Plain: two clinicians who both call almost everyone "normal" agree a lot by luck; kappa counts only the
    agreement left after that.
    💻 Developer: (p_o − p_e)/(1 − p_e), p_e from each rater's own label frequencies; O(n).
    🔬 Technical: κ = (p_o − p_e)/(1 − p_e), p_e = Σ_c p_a(c)p_b(c); depends on prevalence, so equal κ in two settings
    need not mean equal reliability.

    Hand-derived: a = [1, 1, 0, 0], b = [1, 0, 0, 0]: p_o = ¾, p_e = ½·¼ + ½·¾ = ½ → κ = 0.5.
    """
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in np.union1d(a, b)))
    return (po - pe) / (1 - pe)


def brier_score(y_true, p) -> float:
    """Mean squared error of predicted probabilities against what happened.

    🗣️ Plain: small when the model says 80% for things that happen and 10% for things that do not; it rewards honest
    probabilities, not just correct ranking.
    💻 Developer: mean((p − y)²); O(n).
    🔬 Technical: BS = (1/n) Σ(pᵢ − yᵢ)², a strictly proper scoring rule; decomposes into reliability, resolution and
    uncertainty.

    Hand-derived: brier_score([1, 0], [0.8, 0.3]) = (0.04 + 0.09)/2 = 0.065.
    """
    y, p = np.asarray(y_true, float), np.asarray(p, float)
    return float(((p - y) ** 2).mean())


def kfold_indices(n: int, k: int, seed: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold cross-validation splits: every patient is in exactly one test fold.

    🗣️ Plain: split the patients into k groups; fit on k − 1 of them and test on the one left out, k times over.
    💻 Developer: optional shuffle with seed, then np.array_split into k folds; returns [(train, test), …]; O(n). Not
    grouped and not temporal: repeat patients or time order need their own splits.
    🔬 Technical: the mean of the k test scores estimates the error of the procedure trained on (k − 1)n/k patients;
    folds are not independent, so its naive standard error is too small.

    Hand-derived: kfold_indices(10, 5) → five folds, each testing 2 patients, the test folds disjoint and covering all
    10.
    """
    idx = np.arange(n) if seed is None else np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, k)
    return [(np.concatenate([f for j, f in enumerate(folds) if j != i]), folds[i]) for i in range(k)]


def pr_points(y_true, score) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision–recall curve: at every threshold on the score, the share of ill patients caught and the share of the
    flagged who are ill.

    🗣️ Plain: slide the cut-off down from the highest score; at each step count how many of the ill are now flagged
    (recall, the same as sensitivity) and, of everyone flagged so far, how many are ill (precision, the same as the
    positive predictive value). When the condition is rare, precision falls fast as the cut-off comes down, because
    each step flags many well patients for every ill one.
    💻 Developer: sort by score, descending; cumulative true and false positives at the last row of each distinct
    score; recall = TP/P, precision = TP/(TP + FP); returns (recall, precision, thresholds) with thresholds the
    distinct scores, descending; O(n log n) time, O(n) memory.
    🔬 Technical: {(TPR(t), PPV(t)) : t a distinct score}, PPV(t) = π·TPR(t) / (π·TPR(t) + (1 − π)·FPR(t)) with π the
    share of ill patients: unlike the ROC curve it depends on π, and a score with no skill has PPV = π at every t.
    Invariant to any strictly increasing transform of the score.

    Hand-derived: y = [0, 0, 1, 1], score = [0.1, 0.4, 0.35, 0.8]: thresholds [0.8, 0.4, 0.35, 0.1], TP [1, 1, 2, 2],
    FP [0, 1, 1, 2] → recall [0.5, 0.5, 1, 1], precision [1, 0.5, 0.6667, 0.5].
    """
    y, s = np.asarray(y_true).astype(bool), np.asarray(score, float)
    o = np.argsort(-s, kind="stable")
    y, s = y[o], s[o]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]       # last row of each run of equal scores
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    return tp / y.sum(), tp / (tp + fp), s[last]


def average_precision(y_true, score) -> float:
    """Average precision: the area under the precision–recall curve, as a step sum (often called PR-AUC).

    🗣️ Plain: walk down the list from the highest score; every time another ill patient is caught, note what share of
    those flagged so far are ill; average those shares. 1 means every ill patient was ranked above every well one; a
    score with no skill gets the share of ill patients, not one half.
    💻 Developer: recall, precision = pr_points(y, score)[:2]; Σ (R_k − R_{k−1})·P_k with R_0 = 0; O(n log n). The same
    value as sklearn.metrics.average_precision_score.
    🔬 Technical: AP = Σ_k (R_k − R_{k−1}) P_k, the PR curve integrated as a right-continuous step function (no
    trapezoids, which overstate it); its expected value for a random score is π, and it changes with π for a fixed
    score, whereas the ROC AUC does not.

    Hand-derived: the pr_points example: 0.5·1 + 0·0.5 + 0.5·0.6667 + 0·0.5 = 0.8333.
    """
    r, p, _ = pr_points(y_true, score)
    return float(np.sum(np.diff(np.r_[0.0, r]) * p))


def calibration_bins(y_true, p, n_bins: int = 10) -> dict:
    """Reliability table: patients grouped by predicted risk into equal-sized bins, each bin's average predicted risk
    against the share who had the condition, and the expected calibration error (ECE) that sums the gaps.

    🗣️ Plain: sort the patients by the risk the model gave them and cut the list into, say, ten equal groups. In each
    group, set the model's average risk beside the share who really had the condition. A model whose risks can be taken
    at their word has the two close in every group. The ECE is the average gap, each group counted by its size: 0.02
    means the model's risks were 2 points off, on average.
    💻 Developer: stable argsort of p; np.array_split into n_bins groups of (nearly) equal count; per group mean p,
    mean y and size; ece = Σ (n_b/n)|obs_b − pred_b|. Returns {"pred", "obs", "n", "ece"}; O(n log n) time, O(n)
    memory. Tied risks can fall either side of a cut; a risk taking few values (a staircase) can give two bins the same
    "pred".
    🔬 Technical: estimates E|E[Y | p(X)] − p(X)| by binning p(X) at its empirical quantiles. It depends on n_bins and
    on the binning; with few patients per bin the observed share carries Binomial noise of variance
    obs(1 − obs)/n_b, so even a perfectly calibrated model has ECE > 0 in a finite sample. It says nothing about
    ranking: a risk that is the same for every patient and equals the prevalence has population ECE 0.

    Hand-derived: y = [0, 0, 1, 1], p = [0.1, 0.3, 0.6, 0.8], 2 bins: {0.1, 0.3} → pred 0.2, obs 0; {0.6, 0.8} →
    pred 0.7, obs 1; ece = ½·0.2 + ½·0.3 = 0.25.
    """
    y, p = np.asarray(y_true, float), np.asarray(p, float)
    groups = np.array_split(np.argsort(p, kind="stable"), n_bins)
    pred = np.array([p[g].mean() for g in groups])
    obs = np.array([y[g].mean() for g in groups])
    n = np.array([len(g) for g in groups])
    return {"pred": pred, "obs": obs, "n": n, "ece": float(np.sum(n / n.sum() * np.abs(obs - pred)))}


# ── regression metrics (29.02.01) ───────────────────────────────────────────────────────────────────────────────────
def regression_metrics(y, yhat) -> dict:
    """MSE, RMSE, MAE, MAPE (in %) and R² of predictions against outcomes; one set per row when y is 2-D.

    🗣️ Plain: five ways to score how far predicted stays fell from actual stays. The *error* is actual minus predicted.
    MSE averages the squared errors; RMSE is its square root, back in days; MAE averages the errors with their sign
    dropped, in days; MAPE averages each error as a percentage of that patient's actual stay; R² is the share of the
    spread in stays between patients that the predictions account for (1 perfect, 0 no better than giving everyone
    the average stay of the patients scored, below 0 worse).
    💻 Developer: e = y − ŷ along the last axis; O(n) time per row, O(m·n) memory for an (m, n) y; ŷ broadcasts against
    y. Returns floats for 1-D y, arrays of length m for (m, n) y. MAPE needs every y ≠ 0.
    🔬 Technical: MSE = n⁻¹Σeᵢ², RMSE = √MSE, MAE = n⁻¹Σ|eᵢ|, MAPE = 100·n⁻¹Σ|eᵢ|/|yᵢ|, R² = 1 − Σeᵢ²/Σ(yᵢ − ȳ)² with ȳ
    the mean of the y scored, so on fixed y, R² is a decreasing linear function of MSE. On 1-D input R² equals
    regression.r_squared.

    Hand-derived: y = [1, 2, 4], ŷ = [2, 2, 2] → e = [−1, 0, 2]: MSE 5/3 = 1.66666667, RMSE √(5/3) = 1.29099445,
    MAE 3/3 = 1, MAPE 100·(1/1 + 0/2 + 2/4)/3 = 50, R² = 1 − 5/(14/3) = −1/14 = −0.07142857.
    """
    y = np.asarray(y, float)
    e = y - np.asarray(yhat, float)
    mse = (e ** 2).mean(axis=-1)
    tot = ((y - y.mean(axis=-1, keepdims=True)) ** 2).sum(axis=-1)
    out = {"MSE": mse, "RMSE": np.sqrt(mse), "MAE": np.abs(e).mean(axis=-1), "MAPE": 100 * np.abs(e / y).mean(axis=-1),
           "R2": 1 - (e ** 2).sum(axis=-1) / tot}
    return {k: float(v) for k, v in out.items()} if y.ndim == 1 else out


def lognormal_best_point(mu, sigma: float, loss: str, tau: float = 0.5):
    """The one predicted value with the smallest expected loss when the outcome is log-normal.

    🗣️ Plain: when stays are spread the way this generator spreads them (most short, a long tail of long ones), each
    score is best served by a different single guess: squared error by the average stay, absolute error by the middle
    stay (half stay longer), percentage error by a shorter one, and a cost that charges tau per day a stay runs past
    the guess and 1 − tau per day it falls short by the stay that a share 1 − tau of patients outlast.
    💻 Developer: closed form, vectorised over mu; loss in {"squared", "absolute", "percentage", "quantile"}; O(1) per
    value; scipy.stats.norm.ppf for the quantile.
    🔬 Technical: Y = exp(μ + σZ), Z ~ N(0, 1). argmin_c E(Y − c)² = EY = exp(μ + σ²/2). argmin_c E|Y − c| = the
    median, exp(μ). argmin_c E|Y − c|/Y is the median of the density ∝ f(y)/y, which is log-normal(μ − σ², σ²) (with
    u = ln y, e^(−u)·exp(−(u − μ)²/2σ²) ∝ exp(−(u − μ + σ²)²/2σ²)), so exp(μ − σ²). argmin_c E ρ_τ(Y − c) is the
    τ-quantile, exp(μ + σΦ⁻¹(τ)) (regression.pinball_loss).

    Hand-derived: μ = 0, σ = 1: squared e^0.5 = 1.64872127; absolute 1; percentage e^−1 = 0.36787944; quantile at
    τ = 0.5 → 1, at τ = Φ(1) = 0.84134475 → e = 2.71828183.
    """
    from scipy.stats import norm
    mu = np.asarray(mu, float)
    shift = {"squared": sigma ** 2 / 2, "absolute": 0.0, "percentage": -sigma ** 2}.get(loss)
    if shift is None:
        if loss != "quantile":
            raise ValueError(f"loss must be squared, absolute, percentage or quantile, not {loss!r}")
        shift = sigma * norm.ppf(tau)
    out = np.exp(mu + shift)
    return float(out) if out.ndim == 0 else out
