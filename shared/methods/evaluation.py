"""shared.methods.evaluation — diagnostic accuracy, ROC, agreement, calibration, cross-validation, and clustering and
ranking metrics, from scratch (module 29). Labels are 0/1 with 1 = condition present; group labels may be any values."""
from __future__ import annotations

import math

import numpy as np

__all__ = ["confusion", "diagnostic_metrics", "predictive_values", "roc_points", "sensitivity_at_specificity", "cut_at_specificity", "chance_bins", "auc_trapezoid", "auc_rank", "auc_midrank", "auc_at_risk", "mcc",
           "cohens_kappa", "brier_score", "kfold_indices", "pr_points", "average_precision", "calibration_bins",
           "regression_metrics", "lognormal_best_point", "silhouette_values", "adjusted_rand_index",
           "normalised_mutual_information", "ndcg", "ranked_average_precision", "mean_average_precision",
           "stratified_kfold_indices", "group_kfold_indices", "temporal_kfold_indices", "cv_select", "nested_cv",
           "paired_cv_t", "five_by_two_t", "calibration_measures", "platt_fit", "platt_predict", "group_audit",
           "fairness_gaps", "group_cutoffs", "equalised_odds_fit", "equalised_odds_flag",
           "referral", "interval_score", "onset_alarms"]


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


def cut_at_specificity(y_true, score, specificity=0.9) -> np.ndarray:
    """The lowest observed cut-off that leaves at least this share of the well patients unflagged, for many scores at once.

    🗣️ Plain: line up the well patients by score and put the line where the wanted share of them sits at or below it.
    Anyone above the line is flagged. The same line can then be used to count how many ill patients it catches.
    💻 Developer: sort the n₀ well patients' scores and take the ⌈specificity·n₀⌉-th; score may be (…, patients), and
    specificity a number or an array shaped like score without its last axis. Flag score > cut. Returns that shape.
    O(n log n) per score, against O(n·T) for sensitivity_at_specificity.
    🔬 Technical: the empirical quantile inf{c : F̂₀(c) ≥ s} of the score given y = 0, so FPR(score > cut) ≤ 1 − s, and
    mean(score > cut | y = 1) equals sensitivity_at_specificity, ties included.

    Hand-derived: well patients scored 1, 2, 3, 4, 5 and specificity 0.8: ⌈4⌉ = the 4th → 4, one of the five above it;
    specificity 0.5: ⌈2.5⌉ = the 3rd → 3, two of the five above it.
    """
    s, y = np.asarray(score, float), np.asarray(y_true).astype(bool)
    well = np.sort(s[..., ~y], axis=-1)
    at = np.maximum(np.ceil(np.asarray(specificity, float) * well.shape[-1] - 1e-9).astype(int) - 1, 0)
    return np.take_along_axis(well, np.broadcast_to(at, well.shape[:-1])[..., None], axis=-1)[..., 0]


def chance_bins(y_true, p, edges, weights=None) -> dict:
    """Group patients by the chance they were given, and set the average stated chance beside the share who were ill.

    🗣️ Plain: take everyone who was told "between 1 and 5 in 100". How many of them turned out to be ill? If the answer
    is 18 in 100, the stated chance cannot be taken at its word.
    💻 Developer: edges are the inner and outer bin limits; p may be (…, patients), pooled over the leading axes; weights
    (patients,) count a patient more or less, for instance to give a study sample the clinic's share of ill patients.
    Returns {'said', 'real', 'share'} per bin (NaN in an empty bin), lower limit included. O(size).
    🔬 Technical: estimates E[p | bin] and P(y = 1 | bin) under the weighted law; with weights π₁/π̂₁ for y = 1 and
    (1 − π₁)/(1 − π̂₁) for y = 0 this is the prevalence-π₁ population, valid if p(x | y) is the same in both.

    Hand-derived: p = [0.1, 0.2, 0.8, 0.9], y = [0, 1, 1, 1], edges [0, 0.5, 1]: said 0.15 and 0.85, real 0.5 and 1,
    share 0.5 and 0.5. With weights [3, 1, 1, 1] the first bin says (0.3 + 0.2)/4 = 0.125 and holds 1/4 ill.
    """
    p, edges = np.asarray(p, float), np.asarray(edges, float)
    y = np.broadcast_to(np.asarray(y_true, float), p.shape)
    w = np.broadcast_to(np.ones(p.shape[-1]) if weights is None else np.asarray(weights, float), p.shape)
    b = np.digitize(p, edges[1:-1]).ravel()
    tot, said, real = (np.bincount(b, (w * v).ravel(), len(edges) - 1) for v in (np.ones_like(p), p, y))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"said": said / tot, "real": real / tot, "share": tot / tot.sum()}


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


# ── clustering and ranking metrics (29.03.01) ───────────────────────────────────────────────────────────────────────
def silhouette_values(X, labels, chunk: int = 1024) -> np.ndarray:
    """The silhouette of every patient: how much nearer they sit to their own group than to the nearest other group.

    🗣️ Plain: for one patient, take the average distance to the others in their own group (a) and the average
    distance to the patients of the nearest other group (b). The silhouette is b − a divided by the larger of the two:
    near 1 deep inside their own group, near 0 on the border between two groups, below 0 nearer another group than
    their own. Averaged over all patients it scores a whole grouping without any true labels, an *internal* score.
    💻 Developer: labels → one-hot H (n, K); for each block of rows, Euclidean distances to all n patients
    (block, n) @ H gives each patient's summed distance to every group; a = own sum / (own size − 1), b = least
    other sum / that group's size; s = (b − a)/max(a, b), and 0 for a patient alone in a group. O(n²p) time,
    O(chunk·n) memory, so 10,000 patients take seconds. The same values as sklearn.metrics.silhouette_samples; the
    silhouette score is their mean.
    🔬 Technical: a(i) = (|C_i| − 1)⁻¹ Σ_{j∈C_i} d(i, j), b(i) = min_{C≠C_i} |C|⁻¹ Σ_{j∈C} d(i, j),
    s(i) = (b(i) − a(i))/max(a(i), b(i)) ∈ [−1, 1], s(i) := 0 when |C_i| = 1 (Rousseeuw 1987). Needs K ≥ 2. It reads
    only X, the metric and the labels, so it rewards compact, well-separated groups in that metric, whatever the
    true groups are; rescaling a column changes it.

    Hand-derived: X = [[0], [1], [10], [11]], labels [0, 0, 1, 1]: a = 1 for each; b = 10.5 for 0 and 11, 9.5 for 1
    and 10 → s = [1 − 1/10.5, 1 − 1/9.5, 1 − 1/9.5, 1 − 1/10.5] = [0.9047619, 0.8947368, 0.8947368, 0.9047619].
    """
    X = np.asarray(X, float).reshape(len(labels), -1)
    X = X - X.mean(0)                                               # centring keeps the distance expansion accurate
    _, lab = np.unique(np.asarray(labels), return_inverse=True)
    K = lab.max() + 1
    if K < 2:
        raise ValueError("the silhouette needs at least two groups")
    H, sq, s = np.eye(K)[lab], (X ** 2).sum(1), np.zeros(len(X))
    size = H.sum(0)
    for lo in range(0, len(X), chunk):
        i = np.arange(lo, min(lo + chunk, len(X)))
        r = np.arange(len(i))
        D = np.sqrt(np.maximum(sq[i, None] + sq[None, :] - 2 * X[i] @ X.T, 0))
        D[r, i] = 0.0
        S, own = D @ H, lab[i]                                      # (block, K) summed distance to each group
        a = S[r, own] / np.maximum(size[own] - 1, 1)
        S[r, own] = np.inf
        b = (S / size).min(1)
        m = np.maximum(a, b)
        s[i] = np.where((size[own] > 1) & (m > 0), (b - a) / np.where(m > 0, m, 1), 0.0)
    return s


def _contingency(a, b) -> np.ndarray:
    """Counts of patients in each (group of a, group of b) pair."""
    _, ia = np.unique(np.asarray(a), return_inverse=True)
    _, ib = np.unique(np.asarray(b), return_inverse=True)
    T = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(T, (ia, ib), 1)
    return T


def adjusted_rand_index(a, b) -> float:
    """Adjusted Rand index: agreement between two groupings of the same patients, pair by pair, corrected for chance.

    🗣️ Plain: take every pair of patients. The two groupings agree on a pair when both put the pair together or both
    keep it apart. The adjusted index takes the number of pairs both put together, subtracts what a random grouping
    with the same group sizes would give, and rescales: 1 means identical groupings, about 0 no better than chance,
    below 0 worse. Comparing a grouping with the true groups, it is an *external* score: it needs the truth.
    💻 Developer: contingency table n_ij; c2(x) = x(x − 1)/2; E = Σc2(rows)·Σc2(columns)/c2(n);
    ARI = (Σc2(n_ij) − E)/(½(Σc2(rows) + Σc2(columns)) − E), and 1.0 when the denominator is 0 (both one group, or
    both all singletons). O(n + K_a·K_b) time and memory. The same value as sklearn.metrics.adjusted_rand_score.
    🔬 Technical: ARI = (index − E[index])/(max index − E[index]) with E under the permutation model (margins fixed,
    generalised hypergeometric) (Hubert & Arabie 1985). Symmetric, invariant to relabelling, at most 1, expectation
    exactly 0 for a random grouping with fixed margins; it weighs pairs, so big groups dominate it.

    Hand-derived: a = [0, 0, 0, 1, 1, 1], b = [0, 0, 1, 1, 2, 2]: n_ij = [[2, 1, 0], [0, 1, 2]] → Σc2(n_ij) = 2; rows
    [3, 3] → 6; columns [2, 2, 2] → 3; c2(6) = 15, E = 6·3/15 = 1.2, max = 4.5 → ARI = 0.8/3.3 = 0.24242424.
    """
    T = _contingency(a, b)
    c2 = lambda x: (x * (x - 1) / 2).sum()
    rows, cols, n = c2(T.sum(1)), c2(T.sum(0)), T.sum()
    expected = rows * cols / (n * (n - 1) / 2)
    top = 0.5 * (rows + cols) - expected
    return 1.0 if top == 0 else float((c2(T) - expected) / top)


def normalised_mutual_information(a, b) -> float:
    """Normalised mutual information: how much knowing one grouping tells you about the other, as a share, 0 to 1.

    🗣️ Plain: if you know which group a patient is in under one grouping, how much of the doubt about their group
    under the other is removed? 1 means all of it (each grouping fixes the other), 0 none (unrelated). Comparing a
    grouping with the true groups, it is an *external* score. It is not corrected for chance: two unrelated
    groupings with many small groups still score above 0.
    💻 Developer: joint = contingency / n; I = probability.mutual_information(joint); H(a), H(b) =
    probability.entropy of its margins; NMI = I/((H(a) + H(b))/2), and 1.0 when both entropies are 0. O(n + K_a·K_b).
    The same value as sklearn.metrics.normalized_mutual_info_score (arithmetic mean, its default).
    🔬 Technical: NMI = 2I(A; B)/(H(A) + H(B)) ∈ [0, 1], the arithmetic-mean normalisation (equal to the V-measure
    with β = 1; Strehl & Ghosh 2002 used the geometric mean). The plug-in I is biased upwards: for independent
    labels E[Î] ≈ (K_a − 1)(K_b − 1)/(2n) nats, so NMI rises with the number of groups at no real agreement; the
    adjusted mutual information subtracts E[I] under the permutation model (Vinh, Epps & Bailey 2010).

    Hand-derived: a = [0, 0, 1, 1], b = [0, 0, 0, 1]: H(a) = 1 bit; H(b) = H(¾, ¼) = 0.8112781; H(a | b) =
    ¾·H(⅔, ⅓) = ¾·0.9182958 = 0.6887219 → I = 0.3112781; NMI = 0.3112781/0.9056391 = 0.3437110.
    """
    from .probability import entropy, mutual_information
    J = _contingency(a, b)
    J = J / J.sum()
    ha, hb = entropy(J.sum(1)), entropy(J.sum(0))
    return 1.0 if ha + hb == 0 else float(mutual_information(J) / ((ha + hb) / 2))


def ndcg(relevance, score, k: int | None = None, gain: str = "exponential") -> float:
    """Normalised discounted cumulative gain of a ranked list, at depth k: 1 when no reordering could do better.

    🗣️ Plain: a worklist is read from the top. Each patient on it is worth a *gain* set by their grade of need, and
    a patient further down is worth less, because they are reached later: the gain at place r is divided by
    log₂(r + 1), so place 1 counts in full, place 3 half and place 7 a third. Adding these over the first k places
    gives the discounted cumulative gain (DCG); dividing by the DCG of the best possible order of the same patients
    gives NDCG, so 1 is the best order. The gain is the grade itself (linear) or 2^grade − 1 (exponential), which
    makes the top grades count far more than the rest.
    💻 Developer: order = argsort(−score, stable); g = G(relevance[order][:k]), G(x) = x ('linear') or 2^x − 1
    ('exponential'); DCG = Σ g/log₂(2, …, k + 1); IDCG the same on relevance sorted descending; NDCG = DCG/IDCG, NaN
    when IDCG = 0. O(n log n) time, O(n) memory. Tied scores keep the order given, so a list with ties has no single
    NDCG: shuffle the input to see its spread. With gain='linear' and no ties it equals sklearn.metrics.ndcg_score.
    🔬 Technical: DCG@k = Σ_{r=1}^{k} G(rel_{π(r)})/log₂(r + 1), NDCG@k = DCG@k/IDCG@k (Järvelin & Kekäläinen 2002);
    G(x) = 2^x − 1 (Burges et al. 2005) or x. Invariant to strictly increasing transforms of the score; depends on G,
    on k and on the tie order. A random order scores well above 0: E[DCG@k] = ḡ Σ_{r≤k} 1/log₂(r + 1), ḡ the mean
    gain over the list, so its floor rises with the share of patients who carry gain.

    Hand-derived: relevance [2, 0, 1], score [3, 2, 1]: linear DCG = 2/1 + 0/1.5849625 + 1/2 = 2.5, IDCG (order
    2, 1, 0) = 2 + 1/1.5849625 = 2.6309298 → 0.9502344; exponential gains [3, 0, 1]: 3.5/3.6309298 = 0.9639404; k = 1:
    1.
    """
    rel, s = np.asarray(relevance, float), np.asarray(score, float)
    G = {"linear": lambda x: x, "exponential": lambda x: 2.0 ** x - 1}.get(gain)
    if G is None:
        raise ValueError(f"gain must be linear or exponential, not {gain!r}")
    k = len(rel) if k is None else min(k, len(rel))
    disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = (G(rel[np.argsort(-s, kind="stable")][:k]) * disc).sum()
    ideal = (G(np.sort(rel)[::-1][:k]) * disc).sum()
    return float(dcg / ideal) if ideal > 0 else float("nan")


def ranked_average_precision(relevant, score, k: int | None = None) -> float:
    """Average precision of one ranked list: the share of patients who are relevant, read at each relevant patient's
    place, averaged over the relevant patients the first k places could hold.

    🗣️ Plain: walk down the worklist from the top. Each time you reach a patient who should be on it (relevant), note
    the share of the patients so far who were relevant (the *precision* at that place). Add these up and divide by
    the number of relevant patients (or by k, if the list is cut at k places and k is fewer). 1 means every relevant
    patient came before every other; every grade of need above the cut counts the same.
    💻 Developer: order = argsort(−score, stable); hit = relevant[order][:k]; precision_r = cumsum(hit)/r;
    AP = Σ precision_r·hit_r / min(R, k), R the number relevant in the whole list; NaN when R = 0. O(n log n). Tied
    scores keep the order given. With no ties and k = None it equals average_precision and
    sklearn.metrics.average_precision_score.
    🔬 Technical: AP@k = min(R, k)⁻¹ Σ_{r=1}^{k} P@r · 1[π(r) relevant], P@r = r⁻¹ Σ_{j≤r} 1[π(j) relevant]; a
    binary-gain score whose weight on place r is set by the hits above it, not by a fixed discount. Its random-order
    expectation is about the share relevant, R/n, for k = n. Mean average precision (MAP) is its mean over lists.

    Hand-derived: relevant [1, 0, 1, 0, 1], score [5, 4, 3, 2, 1]: hits at places 1, 3, 5 with precision 1, 2/3,
    3/5 → AP = (1 + 0.6666667 + 0.6)/3 = 0.7555556; k = 3: (1 + 0.6666667)/3 = 0.5555556.
    """
    y, s = np.asarray(relevant, float), np.asarray(score, float)
    R = y.sum()
    k = len(y) if k is None else min(k, len(y))
    if R == 0:
        return float("nan")
    hit = y[np.argsort(-s, kind="stable")][:k]
    return float((np.cumsum(hit) / np.arange(1, k + 1) * hit).sum() / min(R, k))


def mean_average_precision(relevant, score, groups, k: int | None = None) -> float:
    """Mean average precision (MAP): ranked_average_precision on each list (one per group, e.g. one per practice),
    averaged over the lists that hold at least one relevant patient.

    🗣️ Plain: score each practice's worklist by its average precision, then average over practices, so a small
    practice counts as much as a large one.
    💻 Developer: for g in unique(groups): ranked_average_precision(relevant[g], score[g], k); nanmean. O(n log n).
    🔬 Technical: MAP@k = |Q|⁻¹ Σ_{q∈Q} AP@k(q), Q the lists with R_q > 0. A list with no relevant patient has no AP
    and is left out, which changes |Q|.

    Hand-derived: list A = relevant [1, 0, 1, 0, 1], score [5, 4, 3, 2, 1] → 0.7555556; list B = relevant [0, 1],
    score [2, 1] → 0.5; list C has no relevant patient and is left out → MAP = (0.7555556 + 0.5)/2 = 0.6277778.
    """
    y, s, g = np.asarray(relevant, float), np.asarray(score, float), np.asarray(groups)
    aps = [ranked_average_precision(y[g == q], s[g == q], k) for q in np.unique(g)]
    return float(np.nanmean(aps))


# ── cross-validation schemes, nested selection and paired tests (29.04.01) ──────────────────────────────────────────
def _pairs(n: int, fold_of: np.ndarray, k: int) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(np.flatnonzero(fold_of != i), np.flatnonzero(fold_of == i)) for i in range(k)]


def stratified_kfold_indices(y, k: int, seed: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold splits in which every fold holds the outcome's own share, to within one patient per outcome group.

    🗣️ Plain: deal one outcome group's cards round the k piles, then the other group's, carrying on from the pile
    where the first deal stopped, so every pile gets its fair share of readmissions and the piles end up the same
    size, give or take one card.
    💻 Developer: order = each class's rows in turn (classes sorted), shuffled within class when seed is given; the
    j-th row in that order goes to fold j mod k; returns [(train, test), …] as sorted index arrays; O(n).
    🔬 Technical: each fold's count of class c is ⌊n_c/k⌋ or ⌈n_c/k⌉, so its outcome share differs from n_c/n by
    less than 1/|fold| (unstratified folds have a hypergeometric count); fold sizes differ by at most one.

    Hand-derived: y = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0], k = 3, no shuffle: order rows 3–9, then 0–2; test folds
    {2, 3, 6, 9}, {0, 4, 7}, {1, 5, 8}, each with one readmitted.
    """
    y, rng = np.asarray(y), np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(np.flatnonzero(y == c)) if seed is not None else np.flatnonzero(y == c)
                            for c in np.unique(y)])
    fold_of = np.empty(len(y), int)
    fold_of[order] = np.arange(len(y)) % k
    return _pairs(len(y), fold_of, k)


def group_kfold_indices(groups, k: int, seed: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold splits that keep each patient's admissions together, in one test fold.

    🗣️ Plain: take the patients one at a time, in a shuffled order, and put all of a patient's admission cards on
    whichever of the k piles is smallest so far; no patient is ever both taught and tested on.
    💻 Developer: u = unique groups (shuffled when seed is given); each goes to argmin(fold sizes so far), the first
    fold on ties; test fold i = every row of the groups in fold i; returns [(train, test), …]; O(n log n + G·k).
    🔬 Technical: a partition of the groups, so no group has rows on both sides: an effect shared by a group's rows
    and learned in training cannot reach its test rows. Least-loaded assignment keeps the largest and smallest fold
    within one largest group of each other.

    Hand-derived: groups [a, a, b, b, b, c, d, d, e, f], k = 3, no shuffle: a → 0, b → 1, c → 2, d → 2, e → 0, f → 0
    (sizes tied at 3, first fold): test folds {0, 1, 8, 9}, {2, 3, 4}, {5, 6, 7}.
    """
    g = np.asarray(groups)
    u, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(u)) if seed is not None else np.arange(len(u))
    size, fold_of_group = np.zeros(k, int), np.empty(len(u), int)
    for q in order:
        f = int(np.argmin(size))
        fold_of_group[q], size[f] = f, size[f] + cnt[q]
    return _pairs(len(g), fold_of_group[inv.ravel()], k)


def temporal_kfold_indices(times, k: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Forward-chaining folds: the admissions in time order are cut into k + 1 blocks; fold j trains on the blocks
    before block j and tests on block j, so every test admission is later than every admission its model learned from.

    🗣️ Plain: line the admission cards up by date and cut the line into k + 1 stretches. Test on the second stretch
    with a model taught on the first, then on the third with a model taught on the first two, and so on: always
    tested on later patients, with the teaching pile growing each time.
    💻 Developer: s = sort(times); cuts c_j = s[⌊j·n/(k + 1)⌋ − 1], j = 1…k; block(t) = #{j: t > c_j}; fold j:
    train = block < j, test = block = j; ties at a cut stay in the earlier block; returns k pairs; O(n log n).
    🔬 Technical: an expanding-window (rolling-origin) evaluation. Fold j trains on about j·n/(k + 1) rows, so the k
    scores estimate performance at training sizes n/(k + 1) to k·n/(k + 1), all below n: under a law that does not
    change with time their mean is biased against the model fitted on all n; under drift each score is one step ahead.

    Hand-derived: times [1, 2, 2, 3, 4, 5, 6, 7, 8, 9], k = 4: cuts 2, 3, 5, 7; blocks 0 0 0 1 2 2 3 3 4 4; test
    folds {3}, {4, 5}, {6, 7}, {8, 9}, trained on rows 0–2, 0–3, 0–5, 0–7.
    """
    t = np.asarray(times)
    s, n = np.sort(t), len(t)
    cuts = np.array([s[(j * n) // (k + 1) - 1] for j in range(1, k + 1)])
    block = (t[:, None] > cuts[None, :]).sum(axis=1)
    return [(np.flatnonzero(block < j), np.flatnonzero(block == j)) for j in range(1, k + 1)]


def cv_select(score, candidates, folds) -> dict:
    """Cross-validate every candidate on the same folds and pick the lowest mean score (a cost or an error: lower is
    better).

    🗣️ Plain: give each candidate model the same k practice exams and keep the one with the best average mark. That
    average was the best of several tries, so as a forecast of the winner's real mark it flatters the winner.
    💻 Developer: table[g, i] = score(candidates[g], train_i, test_i); means = table.mean(1); best = argmin, the first
    on ties; returns {"table", "means", "best", "best_score"}; O(G·k) calls to score.
    🔬 Technical: with CV estimates m̂_g, each unbiased for its candidate's expected risk m_g at the folds' training
    size, best_score = min_g m̂_g and E[min_g m̂_g] ≤ min_g m_g ≤ E[m_ĝ]: biased low for the selected candidate's
    risk unless one candidate wins by far more than the spread of the m̂_g (Varma and Simon 2006; Cawley and Talbot
    2010).

    Hand-derived: y = [0, 0, 0, 1, 1, 1], candidates the constant predictions 0 and 1, score = mean |y[test] − c|,
    unshuffled folds {0, 1}, {2, 3}, {4, 5}: table [[0, 0.5, 1], [1, 0.5, 0]], means [0.5, 0.5], best 0 (first on the
    tie), best_score 0.5.
    """
    table = np.array([[float(score(c, tr, te)) for tr, te in folds] for c in candidates])
    means = table.mean(axis=1)
    best = int(np.argmin(means))
    return {"table": table, "means": means, "best": best, "best_score": float(means[best])}


def nested_cv(score, candidates, outer, make_inner) -> dict:
    """Nested cross-validation: an honest estimate of the procedure "pick the candidate with the best cross-validated
    score, then refit it". Inside each outer training set cv_select picks on inner folds; the pick is refitted on the
    whole outer training set and scored once on the outer test fold, which played no part in the choice.

    🗣️ Plain: to mark a way of choosing a model, run the whole choosing on each practice exam's study material, then
    mark the chosen model on an exam paper the choosing never saw. The marks belong to the way of choosing, not to
    any one model.
    💻 Developer: for (tr, te) in outer: sel = cv_select(score, candidates, make_inner(tr)); s = score(candidates[
    sel["best"]], tr, te); make_inner(tr) returns folds of absolute row indices inside tr; returns {"scores", "chosen",
    "inner_best", "estimate" = mean(scores)}; O(k_out·(G·k_in + 1)) calls to score.
    🔬 Technical: each outer score is a held-out estimate of the risk of the whole procedure (select by inner CV, then
    refit) trained on |tr| rows, because te is independent of the selection; the mean estimates that procedure's
    expected risk at training size about n(k_out − 1)/k_out, not the risk of the model the procedure picks on all n.

    Hand-derived: y = [0, 0, 0, 1, 1, 1], candidates 0 and 1, score = mean |y[test] − c|, outer folds {0, 1},
    {2, 3}, {4, 5}, inner = two unshuffled folds of each outer training set: picks 1, 0 (tie), 0; outer scores 1,
    0.5, 1; estimate 0.8333, against cv_select's 0.5 on the same outer folds.
    """
    scores, chosen, inner_best = [], [], []
    for tr, te in outer:
        sel = cv_select(score, candidates, make_inner(tr))
        scores.append(float(score(candidates[sel["best"]], tr, te)))
        chosen.append(sel["best"])
        inner_best.append(sel["best_score"])
    return {"scores": np.array(scores), "chosen": np.array(chosen), "inner_best": np.array(inner_best),
            "estimate": float(np.mean(scores))}


def paired_cv_t(d, test_train_ratio: float = 0.0, level: float = 0.95) -> dict:
    """Paired t-test and interval for the mean of per-fold differences between two models scored on the same folds;
    test_train_ratio = n_test/n_train gives the Nadeau–Bengio corrected resampled t, 0 the naive t.

    🗣️ Plain: on each practice exam, subtract model B's mark from model A's, and ask whether the average difference
    is bigger than its wobble. The naive version treats the exams as unrelated; but they are set from the same
    patients, so their differences rise and fall together and the true wobble is bigger. The correction widens it.
    💻 Developer: J = len(d); d̄ = mean(d); s² = var(d, ddof=1); se = √((1/J + ratio)·s²); t = d̄/se; df = J − 1;
    p = 2·P(T_df > |t|); interval d̄ ± t_{df,(1+level)/2}·se; returns {"mean", "se", "t", "df", "p", "lo", "hi"}; O(J).
    🔬 Technical: if the J differences share variance σ² and pairwise correlation ρ, Var(d̄) = σ²(ρ + (1 − ρ)/J), and
    E s² = (1 − ρ)σ², so Var(d̄) = E s²·(1/J + ρ/(1 − ρ)). The naive t takes ρ = 0. Nadeau and Bengio (2003) take
    ρ = n_test/(n_train + n_test), so ρ/(1 − ρ) = n_test/n_train: a heuristic, not a derivation, and the df stay J − 1.

    Hand-derived: d = [1, 2, 3, 4, 5]: mean 3, s² = 2.5; naive se = √0.5 = 0.7071, t = 4.2426, df 4; with ratio
    0.25, se = √(0.45·2.5) = 1.0607, t = 2.8284.
    """
    from scipy.stats import t as tdist
    d = np.asarray(d, float).ravel()
    J, m = len(d), float(d.mean())
    se = math.sqrt((1 / J + test_train_ratio) * d.var(ddof=1))
    q = float(tdist.ppf((1 + level) / 2, J - 1))
    t = m / se if se > 0 else math.copysign(math.inf, m) if m else 0.0
    return {"mean": m, "se": se, "t": t, "df": J - 1, "p": float(2 * tdist.sf(abs(t), J - 1)),
            "lo": m - q * se, "hi": m + q * se}


def five_by_two_t(d, level: float = 0.95) -> dict:
    """Dietterich's 5×2cv paired t-test: five replications of 2-fold cross-validation; the first difference divided by
    the pooled within-replication spread, on 5 degrees of freedom.

    🗣️ Plain: split the patients in half five times; each time teach both models on one half and test on the other,
    then swap. The two halves of one split share no patients, so how far a split's two differences disagree is a
    fair measure of the wobble.
    💻 Developer: d has shape (5, 2); d̄_i = mean(d_i); s_i² = Σ_j (d_ij − d̄_i)²; se = √(mean_i s_i²); t = d_11/se;
    df = 5; p = 2·P(T_5 > |t|); interval d_11 ± t_{5,(1+level)/2}·se; returns {"mean" (= d_11), "se", "t", "df", "p",
    "lo", "hi"}; O(1).
    🔬 Technical: if d_i1 and d_i2 are Normal, independent, with mean 0 and variance σ² under H₀, then s_i²/σ² ~ χ²₁;
    treating the five s_i² as independent of each other and of d_11 gives t ~ t₅ (Dietterich 1998). It compares the
    two procedures at training size n/2, and its numerator is a single difference, so its power is low.

    Hand-derived: d = [[1, 3], [2, 2], [0, 4], [1, 1], [3, 1]]: s² = 2, 0, 8, 0, 2, mean 2.4; se = 1.5492,
    t = 1/1.5492 = 0.6455, df 5.
    """
    from scipy.stats import t as tdist
    d = np.asarray(d, float).reshape(5, 2)
    s2 = ((d - d.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    se, m = math.sqrt(s2.mean()), float(d[0, 0])
    q = float(tdist.ppf((1 + level) / 2, 5))
    t = m / se if se > 0 else math.copysign(math.inf, m) if m else 0.0
    return {"mean": m, "se": se, "t": t, "df": 5, "p": float(2 * tdist.sf(abs(t), 5)), "lo": m - q * se,
            "hi": m + q * se}


# ── calibration: TRIPOD summaries and Platt scaling (29.05.01) ─────────────────────────────────────────────────────
def calibration_measures(y_true, p) -> dict:
    """Calibration in the large, the calibration intercept and the calibration slope: the summary numbers a validation
    reports beside its calibration plot (TRIPOD).

    🗣️ Plain: three checks on whether a model's risks can be taken at their word. *Calibration in the large* sets the
    average risk the model gave beside the share of patients who had the condition: 100 patients given an average of
    0.21, of whom 15 had it, were over-promised. The *calibration intercept* is the same check on the log-odds scale:
    0 when the two agree, below 0 when the risks ran too high. The *calibration slope* asks whether the risks were
    spread too far apart or not far enough: 1 is right; below 1, the high risks were too high and the low ones too low
    (the model was too sure of itself); above 1, the reverse.
    💻 Developer: η = logit(p); mean risk p̄, observed ȳ, O/E = ȳ/p̄; the intercept a solves Σ(y − σ(a + η)) = 0 by
    one-dimensional Newton steps (η an offset, slope held at 1); the slope b and its own intercept c come from
    statistics.logistic_newton(η, y). Returns {"mean_risk", "observed", "oe", "citl", "slope", "slope_intercept",
    "slope_se"}; "citl", "slope", "slope_intercept" and "slope_se" are NaN when any p is exactly 0 or 1, where the
    logit is undefined. O(n) per Newton step; a handful of steps.
    🔬 Technical: calibration intercept a in logit P(Y = 1 | p) = a + η (calibration-in-the-large on the log-odds
    scale); calibration slope b in logit P(Y = 1 | p) = c + bη (Cox 1958), both by maximum likelihood. A calibrated
    risk, P(Y = 1 | p) = p, has a = 0, b = 1, c = 0; the converse fails: (a, b) = (0, 1) is "weak" calibration, a
    calibration curve on the diagonal is "moderate", and calibration within every covariate pattern is "strong"
    (Van Calster et al. 2016). Measured on the patients a logistic re-mapping (hard targets) was fitted to, c = 0 and b = 1
    by construction; only patients the re-mapping did not see can test it.

    Hand-derived: η = [0, 0, 0, 0, 1, 1, 1, 1] (p = 0.5 four times, σ(1) = 0.73105858 four times), y = [0, 0, 0, 1, 0,
    1, 1, 1]: mean risk 0.61552929, observed 0.5, O/E 0.81230903; σ(a) + σ(a + 1) = 1 gives citl a = −½ by symmetry;
    slope 2 ln 3 = 2.19722458 with intercept −ln 3 = −1.09861229 (statistics.logistic_newton's own example).
    """
    from .classification import sigmoid
    from .statistics import logistic_newton
    y, p = np.asarray(y_true, float), np.asarray(p, float)
    out = {"mean_risk": float(p.mean()), "observed": float(y.mean()), "oe": float(y.mean() / p.mean())}
    if np.any((p <= 0) | (p >= 1)):
        return {**out, "citl": math.nan, "slope": math.nan, "slope_intercept": math.nan, "slope_se": math.nan}
    eta, a = np.log(p / (1 - p)), 0.0
    for _ in range(100):
        q = sigmoid(a + eta)
        step = (y - q).sum() / (q * (1 - q)).sum()
        a += step
        if abs(step) < 1e-12:
            break
    fit = logistic_newton(eta, y)
    return {**out, "citl": float(a), "slope": float(fit["beta"][1]), "slope_intercept": float(fit["beta"][0]),
            "slope_se": float(fit["se"][1])}


def platt_fit(score, y, soft_targets: bool = True) -> dict:
    """Platt scaling: a two-number S-shaped re-mapping from a model's score to a risk, fitted to patients whose outcome
    is known.

    🗣️ Plain: a model can put patients in the right order and still give the wrong chances. Platt scaling keeps the
    order and redraws the link from score to risk as an S-shaped curve with two settings: one slides every risk up or
    down, the other spreads the risks apart or squeezes them together. Both are set so that the curve best matches who
    in fact had the condition among patients set aside for the purpose. Platt softened each outcome a little first: with
    N₁ patients who had it and N₀ who did not, a 1 counts as (N₁ + 1)/(N₁ + 2) and a 0 as 1/(N₀ + 2). That keeps a
    small or lucky sample from pushing the curve to "certain".
    💻 Developer: t = y, or the soft targets above; (a, b) = statistics.logistic_newton(score, t)["beta"]; returns
    {"a", "b", "targets" (t₀, t₁), "converged", "loglik"}; read new patients with platt_predict. Newton's method, O(n)
    per step, a handful of steps; memory O(n). The same curve as sklearn.calibration._sigmoid_calibration, which
    writes it P = 1/(1 + exp(A·f + B)), so A = −b and B = −a, up to that optimiser's tolerance.
    🔬 Technical: P̂(Y = 1 | s) = σ(a + bs) with (a, b) = argmax Σᵢ tᵢ log σ(a + bsᵢ) + (1 − tᵢ) log(1 − σ(a + bsᵢ))
    (Platt 1999). With s the logit of the model's risk and hard targets this is logistic recalibration (Cox 1958): b is
    the calibration slope, and a fitted b < 1 shrinks the log-odds towards their centre. The log-likelihood is concave;
    with every target in (0, 1) it tends to −∞ in every direction that moves some aᵢᵀ(a, b), so the maximiser is finite
    even when the score separates the outcomes, and unique unless every score is equal. The score equations give
    Σ σ̂ᵢ = Σ tᵢ: on its own patients the mean re-mapped risk equals the mean target.

    Hand-derived: score = [0, 0, 0, 0, 1, 1, 1, 1], y = [0, 0, 0, 1, 0, 1, 1, 1]. Hard targets: a = −ln 3 =
    −1.09861229, b = 2 ln 3 = 2.19722458. Soft: N₁ = N₀ = 4, t₁ = 5/6, t₀ = 1/6; the mean target is 1/3 at score 0
    and 2/3 at score 1, and two scores leave the fit saturated, so σ(a) = 1/3 and σ(a + b) = 2/3: a = −ln 2 =
    −0.69314718, b = 2 ln 2 = 1.38629436. Separated outcomes, score = [0, 1], y = [0, 1]: hard targets have no finite
    fit; soft targets 1/3 and 2/3 give the same a = −ln 2, b = 2 ln 2.
    """
    from .statistics import logistic_newton
    s, y = np.asarray(score, float).ravel(), np.asarray(y, float).ravel()
    n1, n0 = float(y.sum()), float(len(y) - y.sum())
    t0, t1 = (1 / (n0 + 2), (n1 + 1) / (n1 + 2)) if soft_targets else (0.0, 1.0)
    fit = logistic_newton(s, np.where(y > 0, t1, t0))
    return {"a": float(fit["beta"][0]), "b": float(fit["beta"][1]), "targets": (t0, t1), "converged": fit["converged"],
            "loglik": fit["loglik"]}


def platt_predict(model: dict, score) -> np.ndarray:
    """Read a fitted Platt curve at new scores.

    🗣️ Plain: put a new patient's score through the S-shaped curve to get their re-mapped risk. The order of patients
    never changes; only the numbers attached to them do.
    💻 Developer: sigmoid(model["a"] + model["b"]·score); O(m) for m scores.
    🔬 Technical: σ(a + bs), strictly increasing in s when b > 0, so the AUC of the re-mapped risk equals the score's.

    Hand-derived: a = −ln 2, b = 2 ln 2: score 1 → σ(ln 2) = 2/3; score ½ → σ(0) = ½; score 0 → 1/3.
    """
    from .classification import sigmoid
    return np.atleast_1d(sigmoid(model["a"] + model["b"] * np.asarray(score, float)))


# ── fairness: the audit by group and the rules that equalise it (29.07.01) ─────────────────────────────────────────
def group_audit(y_true, risk, flag, groups, n_bins: int = 10) -> dict:
    """One row per group: how many have the condition, what share is flagged, how often the flags are right, and whether
    the risks can be taken at their word.

    🗣️ Plain: mark the model separately for each group of patients. Of everybody, what share was flagged? Of those with
    the condition, what share was caught (sensitivity)? Of those without it, what share was left alone (specificity)? Of
    those flagged, what share had it (positive predictive value)? And was the average risk given close to the share who
    had it (calibration)?
    💻 Developer: flag is 0/1, or a chance of being flagged between 0 and 1 (a rule that tosses a coin), and then every
    count is an expected count. Returns {"group", "n", "with_condition", "flagged", "sensitivity", "specificity", "ppv",
    "mean_risk", "ece"}, arrays in np.unique(groups) order; NaN where a denominator is 0. n_bins is for the ECE and must
    not exceed the smallest group. O(n log n).
    🔬 Technical: for Q ∈ [0, 1] the chance of a flag given the data, P̂(Ŷ = 1 | A = a) = mean Q; P̂(Ŷ = 1 | Y = 1, A = a) =
    ΣYQ/ΣY; P̂(Ŷ = 0 | Y = 0, A = a) = 1 − Σ(1 − Y)Q/Σ(1 − Y); PPV = ΣYQ/ΣQ; all sums within a. Demographic parity asks the
    first to be equal across a, equalised odds the second and third, calibration within groups E[Y | R, A] = R.

    Hand-derived: group a: y = [0, 0, 0, 0, 1], risk = [0.04, 0.06, 0.1, 0.3, 0.5]; group b: y = [0, 1, 0, 1, 1], risk =
    [0.1, 0.5, 0.6, 0.85, 0.95]; flagged at risk 0.2 or more: flagged 0.4 and 0.8, sensitivity 1 and 1, specificity 3/4
    and 1/2, PPV 1/2 and 3/4, mean risk 0.2 and 0.6 against 0.2 and 0.6 with the condition.
    """
    y, r, q, g = np.asarray(y_true, float), np.asarray(risk, float), np.asarray(flag, float), np.asarray(groups)
    div = lambda a, b: float(a / b) if b > 0 else float("nan")
    rows = []
    for a in np.unique(g):
        Y, R, Q = y[g == a], r[g == a], q[g == a]
        tp, fp = (Y * Q).sum(), ((1 - Y) * Q).sum()
        rows.append({"group": a, "n": len(Y), "with_condition": Y.mean(), "flagged": Q.mean(), "sensitivity": div(tp, Y.sum()),
                     "specificity": 1 - div(fp, (1 - Y).sum()), "ppv": div(tp, tp + fp), "mean_risk": R.mean(),
                     "ece": calibration_bins(Y, R, n_bins)["ece"]})
    return {k: np.array([row[k] for row in rows]) for k in rows[0]}


def fairness_gaps(audit: dict) -> dict:
    """The audit in four numbers: the widest difference between any two groups, for each meaning of "fair".

    🗣️ Plain: from the table of groups, take the group flagged most and the group flagged least: the difference is the
    gap in share flagged. Do the same for sensitivity and for specificity. For calibration, take the group whose average
    risk was furthest from the share who had the condition. Nought everywhere would satisfy every definition at once.
    💻 Developer: audit from group_audit; max − min over groups (NaN ignored) for flagged, sensitivity, specificity;
    max |mean_risk − with_condition| for calibration. O(groups). With many small groups max − min is above 0 by chance
    alone, and grows with the number of groups.
    🔬 Technical: demographic parity difference max_a P(Ŷ = 1 | a) − min_a P(Ŷ = 1 | a); equalised odds holds iff the
    sensitivity and specificity gaps are both 0; the calibration entry is calibration in the large per group, necessary
    and not sufficient for E[Y | R, A] = R.

    Hand-derived: group_audit's example: flagged 0.4, sensitivity 0, specificity 0.25, calibration 0.
    """
    spread = lambda k: float(np.nanmax(audit[k]) - np.nanmin(audit[k]))
    return {"flagged": spread("flagged"), "sensitivity": spread("sensitivity"), "specificity": spread("specificity"),
            "calibration": float(np.max(np.abs(audit["mean_risk"] - audit["with_condition"])))}


def group_cutoffs(risk, groups, workload: float, among=None) -> dict:
    """One cut-off per group, so that the same share of every group is flagged, at a fixed total number of tests.

    🗣️ Plain: line up each group by risk and flag the same share from the top of every line (equal shares: demographic
    parity). Or count only the patients known to have the condition in each line, and flag down to the risk that takes in
    the same share of them (equal sensitivity). Either way the groups end up with different cut-offs, and the share is
    set so that the total number of patients flagged is what the clinic can test.
    💻 Developer: among = None for equal shares, y == 1 for equal sensitivity, y == 0 for equal specificity. Sort each
    group; cut-off(s) = the round(s·m)-th highest risk among the m reference patients (inf when 0); bisect s until the
    share of everybody at or above their own cut-off reaches workload. Returns {"cutoffs": {group: cut-off}, "share": s,
    "flagged": share of everybody flagged}. Flag a new patient when risk ≥ cutoffs[group]. O(n log n).
    🔬 Technical: cut-offs c_a = F_a⁻¹(1 − s), F_a the distribution of R given A = a (demographic parity) or given A = a,
    Y = 1 (equal opportunity; Hardt et al. 2016); Σ_a P(A = a)P(R ≥ c_a | a) is non-decreasing in s, so bisection finds the
    smallest s reaching the workload. With ties or few patients the shares are equal only to about 1/m.

    Hand-derived: group_audit's ten patients, workload 0.6: three flagged in each group, cut-offs 0.1 (a) and 0.6 (b).
    Among those with the condition, workload 0.6: at s = 1 the cut-offs are 0.5 and 0.5, which flag 1 + 4 = 5 of 10; no
    s flags more, so share is 1 and flagged 0.5.
    """
    r, g = np.asarray(risk, float), np.asarray(groups)
    keep = np.ones(len(r), bool) if among is None else np.asarray(among).astype(bool)
    up = {a: np.sort(r[g == a]) for a in np.unique(g)}
    ref = {a: np.sort(r[(g == a) & keep])[::-1] for a in up}

    def cuts(s):
        k = {a: int(round(s * len(v))) for a, v in ref.items()}
        return {a: float(v[k[a] - 1]) if k[a] else math.inf for a, v in ref.items()}

    def load(c):
        return sum(len(v) - np.searchsorted(v, c[a], "left") for a, v in up.items()) / len(r)

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if load(cuts(mid)) < workload - 1e-12 else (lo, mid)
    c = cuts(hi)
    return {"cutoffs": c, "share": hi, "flagged": float(load(c))}


def _roc_hull(y, r):
    """Vertices (false-positive rate, sensitivity, cut-off) of the upper hull of one group's ROC curve; O(n log n)."""
    o = np.argsort(-r, kind="stable")
    y, r = y[o], r[o]
    last = np.r_[np.flatnonzero(np.diff(r)), len(r) - 1]
    t = np.r_[0.0, np.cumsum(y)[last] / y.sum()]
    f = np.r_[0.0, np.cumsum(~y)[last] / (~y).sum()]
    c, keep = np.r_[np.inf, r[last]], []
    for i in range(len(f)):
        while len(keep) > 1:
            a, b = keep[-2], keep[-1]
            if (f[b] - f[a]) * (t[i] - t[a]) < (t[b] - t[a]) * (f[i] - f[a]):
                break                                            # b stands above the line a–i: it stays
            keep.pop()
        keep.append(i)
    return f[keep], t[keep], c[keep]


def equalised_odds_fit(y_true, risk, groups, workload: float) -> dict:
    """The rule that gives every group the same sensitivity and the same specificity, at a fixed number of tests.

    🗣️ Plain: a group in which the model tells ill from well less surely can reach only so high a sensitivity at a given
    specificity. Equalised odds asks every group to have both the same, so the other groups must be brought down to the
    worst one's level. The standard way is to ignore the risk for some of their patients and toss a weighted coin instead.
    💻 Developer: per group, the upper hull of its ROC curve, t_a(f); for a false-positive rate f the sensitivity all
    can share is t(f) = min_a t_a(f); bisect f until Σ_a [P(a, Y = 1)·t(f) + P(a, Y = 0)·f] = workload. Returns {"fpr": f,
    "sensitivity": t, "specificity": 1 − f, "rule": {a: {"high", "low", "mix", "use_risk"}}}; apply with
    equalised_odds_flag. Every group needs patients with and without the condition; a workload below P(Y = 1)·t(0) is
    returned as f = 0, which flags slightly more than asked. O(n log n).
    🔬 Technical: the achievable (FPR, TPR) pairs of a group's randomised cut-off rules at f are the segment from the
    diagonal (f, f) to its ROC hull (f, t_a(f)) and below (Hardt, Price and Srebro 2016). (f, t) is reached by using the
    hull rule with chance (t − f)/(t_a(f) − f) and otherwise flagging with chance f, whatever the risk. Within the derived
    rules at this workload, t(f) is the largest common sensitivity, since both terms rise with f.

    Hand-derived: group_audit's ten patients. Hull of a: (0, 0), (0, 1), (1, 1); of b: (0, 0), (0, 2/3), (1/2, 1), (1, 1).
    Workload 0.7: 0.4·t + 0.6·f = 0.7 with t = min(1, 2/3 + 2f/3) → f = 1/2, t = 1. Workload 0.6: 0.4(2/3 + 2f/3) + 0.6f =
    0.6 → f = 5/13, t = 12/13; a uses its risk for (12/13 − 5/13)/(1 − 5/13) = 7/8 of its patients.
    """
    y, r, g = np.asarray(y_true).astype(bool), np.asarray(risk, float), np.asarray(groups)
    hull = {a: _roc_hull(y[g == a], r[g == a]) for a in np.unique(g)}

    def own(a, f):  # the highest sensitivity at f: the top of a vertical stretch, not its foot
        F, T, _ = hull[a]
        return float(T[F <= f].max() if np.any(F == f) else np.interp(f, F, T))

    common = lambda f: min(own(a, f) for a in hull)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        f = (lo + hi) / 2
        lo, hi = (f, hi) if y.mean() * common(f) + (~y).mean() * f < workload else (lo, f)
    f, rule = hi, {}
    t = common(f)
    for a, (F, T, C) in hull.items():
        j = int(np.clip(np.searchsorted(F, f, "right"), 1, len(F) - 1))
        top = own(a, f)
        rule[a] = {"high": float(C[j - 1]), "low": float(C[j]), "mix": float((f - F[j - 1]) / (F[j] - F[j - 1])) if F[j] > F[j - 1] else 1.0,
                   "use_risk": float((t - f) / (top - f)) if top > f else 0.0}
    return {"fpr": f, "sensitivity": t, "specificity": 1 - f, "rule": rule}


def equalised_odds_flag(model: dict, risk, groups) -> np.ndarray:
    """Each patient's chance of being flagged under an equalised-odds rule: 0 or 1 where the risk decides, in between where
    a coin does.

    🗣️ Plain: look up the patient's group. For most patients the risk decides, with a small toss-up near the cut-off.
    For the rest a coin decides, whatever their risk.
    💻 Developer: q = use_risk·[(1 − mix)·(risk ≥ high) + mix·(risk ≥ low)] + (1 − use_risk)·fpr, per group. Feed q to
    group_audit for expected counts, or draw one uniform per patient and flag when it is below q. O(n).
    🔬 Technical: a randomised predictor derived from (R, A): Ŷ ⊥ Y | R, A. On the patients it was fitted to, its
    sensitivity and specificity are equal across groups exactly; on others, up to sampling error.

    Hand-derived: workload 0.7 on group_audit's ten: group a (hull segment (0, 1)–(1, 1), from cut-off 0.5 to 0.04,
    mix 1/2) gives chances 0.5, 0.5, 0.5, 0.5, 1, so FPR 0.5 and sensitivity 1; group b (from 0.85 to 0.5, mix 1):
    0, 1, 1, 1, 1.
    """
    r, g = np.asarray(risk, float), np.asarray(groups)
    q = np.empty(len(r))
    for a, u in model["rule"].items():
        k = g == a
        by_risk = (1 - u["mix"]) * (r[k] >= u["high"]) + u["mix"] * (r[k] >= u["low"])
        q[k] = u["use_risk"] * by_risk + (1 - u["use_risk"]) * model["fpr"]
    return q


# ── sending the doubtful to a person (23.02.01) ─────────────────────────────────────────────────────────────────────
def referral(wrong, doubt, shares) -> dict:
    """Send the most doubtful patients to a person: how many of the model's mistakes go with them, and how many stay?

    🗣️ Plain: line the patients up from most to least doubtful and hand the first 5%, say, to a clinician. A useful measure of
    doubt puts the model's mistakes at the front of the line. What matters to patients is what stays behind: answers that
    are wrong, and that nobody will look at again.
    💻 Developer: wrong (…, n) of 0/1 and doubt (…, n), one row per model; for each share q the round(q·n) highest doubts go
    (ties in row order). Returns {"left" (shares, …): mistakes kept, as a share of all n patients, "caught" (shares, …):
    share of that row's mistakes referred, NaN where it made none}. O(n log n) per row.
    🔬 Technical: "left" at share q, over 1 − q, is the selective risk at coverage 1 − q (El-Yaniv and Wiener 2010). Compare models
    on "left": "caught" is relative to each model's own number of mistakes. It depends on doubt only through its order, so
    any increasing transformation of the doubt gives the same curve. The person is taken to be right.

    Hand-derived: five patients, wrong = [1, 0, 0, 1, 0], doubt = [0.9, 0.8, 0.1, 0.2, 0.3]: referring 0.2 takes the first, so
    one of two mistakes is caught and 0.2 of patients are left wrong; referring 0.6 still leaves it; 0.8 catches both.
    """
    w, d = np.asarray(wrong, float), np.asarray(doubt, float)
    n = w.shape[-1]
    gone = np.cumsum(np.take_along_axis(w, np.argsort(-d, axis=-1, kind="stable"), -1), -1)
    gone = np.concatenate([np.zeros(gone.shape[:-1] + (1,)), gone], -1)
    k = [int(round(float(q) * n)) for q in np.atleast_1d(shares)]
    took, total = np.moveaxis(gone[..., k], -1, 0), gone[..., -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"left": (total - took) / n, "caught": np.where(total > 0, took / total, np.nan)}


# ── bands around a forecast, and alarms on a patient who starts to deteriorate (23.02.02) ───────────────────────────
def interval_score(y, lo, hi, level: float = 0.95) -> np.ndarray:
    """The penalty for a forecast band: its width, plus a steep charge for a reading that falls outside it.

    🗣️ Plain: a band wide enough to hold anything is useless, and a narrow one that is often wrong is worse. This adds the
    two costs up. You pay for every breath a minute of width; if the reading lands outside, you also pay 40 times the
    distance it missed the edge by (for a 95% band). Lower is better.
    💻 Developer: (hi − lo) + (2/α)·max(lo − y, 0) + (2/α)·max(y − hi, 0), α = 1 − level; broadcasts, O(n). NaN in, NaN out.
    Average it over forecasts to compare methods; split the average by group before trusting it.
    🔬 Technical: the Winkler or interval score (Gneiting and Raftery 2007), strictly proper for the pair of central
    quantiles at α/2 and 1 − α/2: its expectation is least when they are the true ones. It is (2/α) times the sum of the
    pinball losses at the two quantiles.

    Hand-derived: level 0.95 (2/α = 40), band 10 to 14: a reading of 12 scores 4; 15 scores 4 + 40·1 = 44; 9.5 scores
    4 + 40·0.5 = 24.
    """
    y, lo, hi = (np.asarray(v, float) for v in (y, lo, hi))
    return hi - lo + 2 / (1 - level) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def onset_alarms(score, onset, cut: float, first: int = 0) -> dict:
    """An alarm that rings whenever a patient's score passes a cut-off: how soon after onset, and how often for nothing?

    🗣️ Plain: every reading gets a score, and the alarm rings when the score is above the line. For patients who start to
    deteriorate, count the readings from the moment it began to the first ring. For patients who never do, every ring is
    a false alarm. A line set low rings early and often; one set high rings late and seldom. Both numbers belong together.
    💻 Developer: score (patients, n); onset (patients,), the index of the last reading before the change, NaN if it never
    comes; readings before index `first` are ignored. Returns {"delay" (one per patient with an onset): index of the first
    score > cut after onset, minus onset, np.inf if none; "false": share of the never-patients' scored readings above the
    cut; "ever": share of those patients it rang for at least once}. NaN scores never ring. O(patients × n).
    🔬 Technical: "false" estimates the per-reading false-alarm probability over the stays observed, not per patient; with
    n readings a day a patient has n × false false alarms a day. Compare rules at equal "false", since any rule's delay
    falls as its cut-off is lowered. A ring before onset in a patient who later deteriorates is not counted in either.

    Hand-derived: scores [0, 2, 0, 1, 3] with onset index 1 and cut 2: the first later score above 2 is at index 4, delay
    3; with cut 0.5, at index 3, delay 2; with cut 5, inf. A never-patient scoring [0, 3, 1, 0, 3] rings on 2 of 5 at cut 2.
    """
    s, o = np.atleast_2d(np.asarray(score, float)), np.atleast_1d(np.asarray(onset, float))
    with np.errstate(invalid="ignore"):
        ring = s > cut
    ring[:, :first] = False
    sick, at = np.isfinite(o), np.arange(s.shape[1])
    after = ring[sick] & (at > o[sick][:, None])
    delay = np.where(after.any(1), after.argmax(1) - o[sick], np.inf)
    well = ring[~sick][:, first:]
    return {"delay": delay, "false": float(well.mean()) if well.size else np.nan,
            "ever": float(well.any(1).mean()) if well.size else np.nan}
