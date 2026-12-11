"""shared.methods.ensembles — bootstrap, regression trees, bagging, random forests (with out-of-bag estimates, strength
and correlation, and impurity and permutation importance), extremely randomised trees, voting, stumps, AdaBoost (on
stumps, or on small weighted trees with a record of the patient weights), gradient boosting (on stumps, or on small
regression trees with shrinkage, a held-out loss path and early stopping) and XGBoost (second-order, regularised trees
with learnt directions for blank items and monotone constraints) from scratch (module 06), and LightGBM's histogram
split search (items cut into ordered bins once; each question found by scanning per-bin gradient sums), with
scikit-learn's HistGradientBoosting binning rule and its search for where blank items go; and stacking and blending
(out-of-fold risks from several models, combined by a logistic regression on their log-odds); isolation forests
(random cuts on small samples; anomaly score from the mean path length) and rotation forests (every tree grown on all
patients after its own block-wise principal-component rotation of the items).
Stumps here are one-split trees: (feature, threshold, left value, right value). Regression trees and weighted trees use
the flat layout of classification.tree_fit, so classification.tree_apply walks them."""
from __future__ import annotations

import math

import numpy as np

from .classification import tree_apply

__all__ = ["bootstrap_sample", "regression_tree_fit", "regression_tree_predict", "bagging_fit", "bagging_predict",
           "oob_predict", "majority_vote", "soft_vote", "fit_stump", "stump_predict", "adaboost_step",
           "adaboost", "adaboost_predict", "gradient_boost", "gradient_boost_predict", "forest_tree_fit", "forest_fit",
           "forest_votes", "forest_predict_proba", "oob_mask", "forest_oob_proba", "strength_correlation",
           "mdi_importance", "permutation_importance", "forest_oob_permutation", "extra_tree_fit", "extra_trees_fit",
           "weighted_tree_fit", "adaboost_fit", "adaboost_score", "gradient_boosting_fit",
           "gradient_boosting_predict", "gradient_boosting_path", "xgb_tree_fit", "xgb_tree_apply", "xgb_fit", "xgb_predict",
           "histogram_bins", "histogram_split", "histogram_bins_sklearn", "histogram_split_blanks", "out_of_fold",
           "stacking_fit", "blending_fit", "stacking_predict", "isolation_c", "isolation_tree_fit",
           "isolation_forest_fit", "isolation_path_length", "isolation_score", "rotation_matrix", "rotation_forest_fit",
           "rotation_forest_predict_proba"]


def _X(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X[:, None] if X.ndim == 1 else X


def bootstrap_sample(n: int, seed: int = 42) -> np.ndarray:
    """Indices of n patients drawn with replacement — one bagging resample.

    🗣️ Plain: a new cohort the same size as the old one, where some patients appear twice and about a third not at all;
    the left-out third can check the model fitted on the rest.
    💻 Developer: rng.integers(0, n, n); O(n).
    🔬 Technical: each index is left out with probability (1 − 1/n)ⁿ → e⁻¹ ≈ 0.368, so about 63.2% are unique.

    Hand-derived: for n = 10,000, the unique fraction is within 0.01 of 1 − e⁻¹ = 0.632.
    """
    return np.random.default_rng(seed).integers(0, n, n)


def _sse_split(X, y, min_leaf: int) -> tuple[int, float, float]:
    """(feature, threshold, gain) of the split of one node that most lowers the sum of squared errors; feature −1 if
    none is allowed. Gain = S_L²/n_L + S_R²/n_R − S²/n, the fall in the sum of squares."""
    m = len(y)
    o = np.argsort(X, axis=0, kind="stable")
    xs, ys = np.take_along_axis(X, o, 0), y[o]
    cs = np.cumsum(ys, axis=0)[:-1]                                    # left-side sums at each cut, per feature
    nl = np.arange(1, m)[:, None]
    ok = (xs[1:] > xs[:-1]) & (nl >= min_leaf) & (m - nl >= min_leaf)
    if not ok.any():
        return -1, float("nan"), 0.0
    S = cs[-1] + ys[-1]
    score = np.where(ok, cs ** 2 / nl + (S - cs) ** 2 / (m - nl), -np.inf).T.ravel()  # feature-major: ties to the lowest
    b = int(np.argmax(score))                                          # feature, then the lowest threshold
    j, k = divmod(b, m - 1)
    return j, float((xs[k, j] + xs[k + 1, j]) / 2), float(score[b] - S[j] ** 2 / m)


def regression_tree_fit(X, y, max_depth: int | None = None, min_leaf: int = 1) -> dict:
    """A regression tree grown greedily (CART): at each node, the one yes/no question that most lowers the squared error.

    🗣️ Plain: split the patients by the single question (one item, one cut-off) that leaves the two halves' stays most
    alike within each half; split each half the same way, and stop when a group is too small to split or all its stays
    are equal. Every patient who ends in a final group (a leaf) is given that group's average.
    💻 Developer: depth-first with a stack. At each node all features at once: argsort the node's values per column,
    cumulative sums of y in that order, and for every cut between distinct values the score S_L²/n_L + S_R²/n_R; the
    largest wins, ties to the lowest feature, then the lowest threshold; x ≤ threshold goes left. Returns flat arrays in
    classification.tree_fit's layout (feature −1 at a leaf, threshold, left, right, n, depth) with value (the node's mean
    y) and impurity (the node's mean squared deviation), nodes in preorder. O(d·n log n) per level; memory O(nodes).
    🔬 Technical: node t splits on argmin_{j,s} Σ_{L}(yᵢ − ȳ_L)² + Σ_{R}(yᵢ − ȳ_R)², s at midpoints of the sorted xⱼ,
    n_L, n_R ≥ min_leaf; it stops at max_depth, when no split is allowed, or when no split lowers the sum (Breiman et
    al. 1984; ESL §9.2.2). The fit is a piecewise-constant f̂(x) = Σ_m ȳ_m 1[x ∈ R_m]: it cannot predict outside the
    range of the y it saw, and a deep tree's leaf means are averages of few patients, so f̂ changes a lot from sample to
    sample (high variance).

    Hand-derived: X = [[1], [2], [3], [4]], y = [1, 1, 3, 5]. The root's sum of squares is 11; cuts at 1.5, 2.5, 3.5
    leave 8, 2 and 24/9, so it splits at 2.5 into leaves 1 and 4 (max_depth 1). Unlimited, the right node splits again
    at 3.5 into 3 and 5: feature [0, −1, 0, −1, −1], value [2.5, 1, 4, 3, 5], n [4, 2, 2, 1, 1].
    """
    X, y = _X(X), np.asarray(y, float)
    cols = {k: [] for k in ("feature", "threshold", "left", "right", "n", "value", "depth", "impurity")}
    stack = [(np.arange(len(y)), 0, -1, "left")]
    while stack:
        idx, d, parent, side = stack.pop()
        node, yt = len(cols["n"]), y[idx]
        if parent >= 0:
            cols[side][parent] = node
        mu = float(yt.mean())
        mse = float(((yt - mu) ** 2).mean())
        for k, v in zip(cols, (-1, float("nan"), -1, -1, len(idx), mu, d, mse)):
            cols[k].append(v)
        if (max_depth is not None and d >= max_depth) or len(idx) < 2 * min_leaf or mse <= 1e-14 * (1 + mu * mu):
            continue
        j, t, gain = _sse_split(X[idx], yt, min_leaf)
        if j < 0 or gain <= 1e-12 * (1 + len(idx) * mse):
            continue
        cols["feature"][node], cols["threshold"][node] = j, t
        m = X[idx, j] <= t
        stack += [(idx[~m], d + 1, node, "right"), (idx[m], d + 1, node, "left")]
    return {k: np.asarray(v, float if k in ("threshold", "value", "impurity") else np.int64) for k, v in cols.items()}


def regression_tree_predict(tree: dict, X, max_depth: int | None = None) -> np.ndarray:
    """Each patient's prediction from a regression tree: the average of the past patients in their leaf.

    🗣️ Plain: answer the tree's questions for the patient and read off the average stay of the group they end in.
    💻 Developer: value[classification.tree_apply(tree, X, max_depth)]; O(n·depth).
    🔬 Technical: f̂(x) = ȳ_{t(x)}, the mean of y over the training patients in x's region (or in its node at depth
    max_depth).

    Hand-derived: the unlimited tree from regression_tree_fit's example predicts [1, 1, 3, 5] on its own X, [1, 4] for
    x = [0, 9] at max_depth 1, and 2.5 for everyone at max_depth 0.
    """
    return tree["value"][tree_apply(tree, X, max_depth)]


def bagging_fit(X, y, n_trees: int = 100, max_depth: int | None = None, min_leaf: int = 5, seed: int = 42,
                idx=None) -> dict:
    """Bootstrap aggregating (bagging) of regression trees: one tree per bootstrap resample of the patients.

    🗣️ Plain: make many new cohorts by drawing patients from the old one with replacement, so in each some patients
    appear twice and about a third not at all; grow one tree on each. Each tree has learned the quirks of its own
    cohort; their quirks differ, so averaging the trees' answers cancels much of the quirkiness.
    💻 Developer: idx = default_rng(seed).integers(0, n, (n_trees, n)) unless the caller passes its own (n_trees, n)
    index rows; tree b = regression_tree_fit(X[idx[b]], y[idx[b]], max_depth, min_leaf). Returns {"trees", "idx", "n"};
    the in-bag rows are kept so oob_predict can find each patient's out-of-bag trees. O(n_trees) tree fits; memory
    O(n_trees·(nodes + n)). Trees are independent given the data, so the loop parallelises.
    🔬 Technical: f̂_bag(x) = (1/B) Σ_b f̂*_b(x), f̂*_b fitted to the b-th bootstrap sample (Breiman 1996; ESL §8.7).
    Given the data, B → ∞ gives E*[f̂*(x)], so B only removes Monte Carlo noise. Over samples, trees with variance σ²(x)
    and pairwise correlation ρ(x) give Var f̂_bag(x) = ρσ² + (1 − ρ)σ²/B (ESL eq. 15.1): the first term is what no
    number of trees removes. E f̂_bag(x) = E f̂*(x) for every B, so bagging leaves the bootstrap tree's bias untouched.

    Hand-derived: X = [[1], [2], [3], [4]], y = [1, 1, 3, 5], idx = [[0, 0, 1, 2], [1, 2, 3, 3]], max_depth 0: the
    two trees are the means of their resamples, 6/4 = 1.5 and 14/4 = 3.5.
    """
    X, y = _X(X), np.asarray(y, float)
    n = len(y)
    idx = np.random.default_rng(seed).integers(0, n, (n_trees, n)) if idx is None else np.asarray(idx, np.int64)
    return {"trees": [regression_tree_fit(X[i], y[i], max_depth, min_leaf) for i in idx], "idx": idx, "n": n}


def bagging_predict(model: dict, X, sizes=None) -> np.ndarray:
    """The bag's prediction: the average of its trees' predictions, for the whole bag or for its first s trees.

    🗣️ Plain: ask every tree for the patient's stay and take the average answer.
    💻 Developer: a running sum over trees in order; with sizes = [1, 10, 100] returns a (3, m) array, row k the mean
    of the first sizes[k] trees, so one pass gives every ensemble size; without sizes, a length-m array over all trees.
    O(B·m·depth); memory O(len(sizes)·m).
    🔬 Technical: f̂_B(x) = (1/B) Σ_{b ≤ B} f̂*_b(x); nested in B, so the sizes share their first trees.

    Hand-derived: the bag from bagging_fit's example predicts (1.5 + 3.5)/2 = 2.5 for every patient; sizes [1, 2]
    give [1.5] and [2.5].
    """
    X = _X(X)
    want = [len(model["trees"])] if sizes is None else [int(s) for s in sizes]
    acc, snap = np.zeros(len(X)), {}
    for b, tree in enumerate(model["trees"][:max(want)]):
        acc += regression_tree_predict(tree, X)
        if b + 1 in want:
            snap[b + 1] = acc / (b + 1)
    out = np.array([snap[s] for s in want])
    return out[0] if sizes is None else out


def oob_predict(model: dict, X, n_trees: int | None = None) -> dict:
    """Out-of-bag (OOB) predictions: each past patient predicted only by the trees that never saw them.

    🗣️ Plain: about a third of the trees were grown without a given patient, so those trees can be tested on that
    patient as if on a new one. Averaging their answers gives every past patient an honest prediction, and comparing it
    with what happened estimates how the bag does on new patients, with no patients held back and no refitting.
    💻 Developer: X is the training X, in the order bagging_fit saw it. For each of the first n_trees trees, the rows
    absent from its idx row get its prediction; returns {"pred": sum ÷ count (NaN where a patient was in every bag),
    "n_trees": count}. O(B·n·depth).
    🔬 Technical: f̂_oob(xᵢ) = Σ_b 1[i ∉ S_b] f̂*_b(xᵢ) / Σ_b 1[i ∉ S_b]. Each patient is out of a bag with probability
    (1 − 1/n)ⁿ → e⁻¹ ≈ 0.368, so it averages about 0.368·B trees: (1/n) Σ(yᵢ − f̂_oob(xᵢ))² estimates the error of a
    bag of about 0.37·B trees, and overstates the B-tree bag's error when B is small. A patient is in every one of B
    resamples, and so has no OOB prediction, with probability (1 − (1 − 1/n)ⁿ)^B ≈ 0.632^B.

    Hand-derived: the bag from bagging_fit's example: patient 0 is missing only from resample 2, so it gets 3.5;
    patient 3 only from resample 1, so 1.5; patients 1 and 2 are in both, so NaN. n_trees = [1, 0, 0, 1].
    """
    X = _X(X)
    n, k = model["n"], len(model["trees"]) if n_trees is None else int(n_trees)
    acc, cnt = np.zeros(n), np.zeros(n, np.int64)
    for tree, i in zip(model["trees"][:k], model["idx"][:k]):
        out = np.bincount(i, minlength=n) == 0
        acc[out] += regression_tree_predict(tree, X[out])
        cnt[out] += 1
    return {"pred": np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan), "n_trees": cnt}


def majority_vote(preds) -> np.ndarray:
    """Hard vote: each model's label counts once; ties go to the smaller label.

    🗣️ Plain: ask several models and go with what most of them say.
    💻 Developer: preds is (n_models, n_patients); per column, the most frequent label; O(models·patients).
    🔬 Technical: if models err independently with error < ½, the vote's error falls with the number of models
    (Condorcet); correlated errors remove the gain.

    Hand-derived: majority_vote([[1, 0, 1], [1, 1, 0], [0, 1, 1]]) = [1, 1, 1].
    """
    P = np.asarray(preds)
    labels = np.unique(P)
    counts = np.stack([(P == c).sum(0) for c in labels])
    return labels[counts.argmax(0)]


def soft_vote(probas, weights=None) -> np.ndarray:
    """Soft vote: average the models' predicted probabilities, optionally weighted.

    🗣️ Plain: average how sure each model is, rather than counting their yes/no answers.
    💻 Developer: probas is (n_models, n_patients); weighted mean over models; O(models·patients).
    🔬 Technical: p̄ = Σₘ wₘpₘ / Σₘ wₘ; well-defined only if each model's probabilities are calibrated.

    Hand-derived: soft_vote([[0.9], [0.2], [0.4]]) = [0.5].
    """
    P = np.asarray(probas, float)
    w = np.ones(len(P)) if weights is None else np.asarray(weights, float)
    return (w[:, None] * P).sum(0) / w.sum()


def fit_stump(X, y, w=None) -> tuple[int, float, float, float]:
    """The one-split tree that minimises weighted squared error.

    🗣️ Plain: one yes/no question on one test, and a single answer for each side.
    💻 Developer: for each feature and each midpoint, side values are the weighted means of y; returns
    (feature, threshold, left, right); O(d·n²) as written. With y in {−1, +1} the side values are in [−1, 1] and their
    sign is the class.
    🔬 Technical: argmin_{j,t} Σᵢ wᵢ(yᵢ − c(xᵢⱼ ≤ t))², c the weighted mean of each side.

    Hand-derived: fit_stump([1, 2, 3, 4], [−1, −1, 1, 1]) = (0, 2.5, −1, 1).
    """
    X, y = _X(X), np.asarray(y, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    best, best_err = (0, float(np.median(X[:, 0])), float(np.average(y, weights=w)), float(np.average(y, weights=w))), np.inf
    for j in range(X.shape[1]):
        vals = np.unique(X[:, j])
        for t in (vals[:-1] + vals[1:]) / 2:
            m = X[:, j] <= t
            lv, rv = np.average(y[m], weights=w[m]), np.average(y[~m], weights=w[~m])
            err = (w * (y - np.where(m, lv, rv)) ** 2).sum()
            if err < best_err - 1e-12:
                best, best_err = (j, float(t), float(lv), float(rv)), err
    return best


def stump_predict(stump, X) -> np.ndarray:
    """Values a stump gives each patient.

    🗣️ Plain: answer the stump's one question for each patient and read off that side's value.
    💻 Developer: where(X[:, j] ≤ t, left, right); O(n).
    🔬 Technical: h(x) = c_L·1[xⱼ ≤ t] + c_R·1[xⱼ > t].

    Hand-derived: stump_predict((0, 2.5, −1, 1), [1, 3]) = [−1, 1].
    """
    j, t, lv, rv = stump
    return np.where(_X(X)[:, j] <= t, lv, rv)


def adaboost_step(w, y, yhat) -> tuple[float, np.ndarray]:
    """One AdaBoost reweighting: the learner's vote, and new patient weights that favour its mistakes.

    🗣️ Plain: a rule that gets few patients wrong earns a strong say; the patients it got wrong count for more next
    round, so the next rule concentrates on them.
    💻 Developer: labels ±1; err = Σ w·[y ≠ ŷ] / Σ w; α = ½ ln((1 − err)/err); w ← w·exp(−α y ŷ), renormalised; O(n).
    🔬 Technical: the exact line-search step of forward stagewise fitting under exponential loss; after the update the
    weak learner's weighted error is exactly ½.

    Hand-derived: four patients at weight ¼, one wrong → err = ¼, α = ½ ln 3 = 0.54930614; new weights ½ for the
    wrong one and ⅙ for each of the others.
    """
    w, y, yhat = np.asarray(w, float), np.asarray(y, float), np.asarray(yhat, float)
    err = w[y != yhat].sum() / w.sum()
    err = min(max(err, 1e-12), 1 - 1e-12)
    alpha = 0.5 * math.log((1 - err) / err)
    w = w * np.exp(-alpha * y * yhat)
    return alpha, w / w.sum()


def adaboost(X, y, n_rounds: int = 50) -> list[tuple[float, tuple]]:
    """AdaBoost with stumps; labels 0/1 or ±1.

    🗣️ Plain: build many one-question rules in turn, each focused on the patients the earlier ones got wrong, and let
    them vote with weights earned by accuracy.
    💻 Developer: returns [(alpha, stump), …]; each round fit_stump on the current weights, adaboost_step to reweight;
    O(rounds · d · n²) as written.
    🔬 Technical: minimises Σᵢ exp(−yᵢF(xᵢ)), F = Σₘ αₘhₘ, greedily; training error falls exponentially while each
    weak learner beats chance; sensitive to label noise, which it keeps upweighting.

    Hand-derived: on x = [1, 2, 3, 4], y = [0, 0, 1, 1] one stump separates the classes, so training error is 0.
    """
    X, s = _X(X), np.where(np.asarray(y) > 0, 1.0, -1.0)
    w = np.full(len(s), 1 / len(s))
    model = []
    for _ in range(n_rounds):
        st = fit_stump(X, s, w)
        yhat = np.sign(stump_predict(st, X))
        yhat[yhat == 0] = 1
        alpha, w = adaboost_step(w, s, yhat)
        model.append((alpha, st))
        if np.all(yhat == s):
            break
    return model


def adaboost_predict(model, X) -> np.ndarray:
    """0/1 predictions from an AdaBoost model: the sign of the weighted vote.

    🗣️ Plain: add up the rules' weighted votes for each patient and report which side wins.
    💻 Developer: Σ α·sign(stump) > 0; O(rounds·n).
    🔬 Technical: ŷ = 1[Σₘ αₘhₘ(x) > 0].

    Hand-derived: the model from adaboost([1, 2, 3, 4], [0, 0, 1, 1]) predicts [0, 0, 1, 1] on the same x.
    """
    F = sum(a * np.where(stump_predict(st, X) > 0, 1.0, -1.0) for a, st in model)
    return (F > 0).astype(int)


def gradient_boost(X, y, n_rounds: int = 100, lr: float = 0.1) -> tuple[float, list[tuple]]:
    """Gradient boosting for squared error with stumps: each stump fits what the model so far gets wrong.

    🗣️ Plain: start from the average stay, then add small corrections, each aimed at the patients the current
    prediction misses by most.
    💻 Developer: F₀ = mean(y); each round fit_stump to the residuals y − F and add lr × its prediction; returns
    (F₀, stumps); O(rounds · d · n²) as written. Small lr needs more rounds and overfits more slowly.
    🔬 Technical: functional gradient descent on Σ(yᵢ − F(xᵢ))²/2, whose negative gradient is the residual; lr is
    shrinkage.

    Hand-derived: x = [1, 2], y = [0, 2], lr = 1, one round: F₀ = 1, residuals [−1, 1], the stump at 1.5 fits them
    exactly, so the predictions are [0, 2].
    """
    X, y = _X(X), np.asarray(y, float)
    f0 = float(y.mean())
    F = np.full(len(y), f0)
    stumps = []
    for _ in range(n_rounds):
        st = fit_stump(X, y - F)
        F += lr * stump_predict(st, X)
        stumps.append(st)
    return f0, [(lr, st) for st in stumps]


def gradient_boost_predict(model, X) -> np.ndarray:
    """Predictions from a gradient-boosting model.

    🗣️ Plain: the starting average plus every correction for this patient.
    💻 Developer: F₀ + Σ lr·stump(x); O(rounds·n).
    🔬 Technical: F_M(x) = F₀ + Σₘ ν hₘ(x).

    Hand-derived: gradient_boost_predict((1.0, []), [5]) = [1.0] — with no stumps, every patient gets F₀.
    """
    f0, stumps = model
    X = _X(X)
    return f0 + sum((lr * stump_predict(st, X) for lr, st in stumps), np.zeros(len(X)))


def _gini_split_cols(X, y, min_leaf: int) -> tuple[int, float, float]:
    """(column, threshold, weighted Gini) of the best binary split of one node over the columns of X, all columns in one
    vectorised pass; column −1 if no split is allowed. Ties go to the earlier column, then the lower threshold."""
    m, c = len(y), int(y.sum())
    o = np.argsort(X, axis=0, kind="stable")
    xs = np.take_along_axis(X, o, 0)
    cl = np.cumsum(y[o], axis=0)[:-1]                                   # cases on the left at each cut, per column
    nl = np.arange(1, m)[:, None]
    nr = m - nl
    ok = (xs[1:] > xs[:-1]) & (nl >= min_leaf) & (nr >= min_leaf)
    if not ok.any():
        return -1, float("nan"), float("inf")
    g = np.where(ok, 2 * (cl * (1 - cl / nl) + (c - cl) * (1 - (c - cl) / nr)) / m, np.inf).T.ravel()
    b = int(np.argmin(g))
    j, k = divmod(b, m - 1)
    return j, float((xs[k, j] + xs[k + 1, j]) / 2), float(g[b])


def forest_tree_fit(X, y, max_features: int | None = None, min_leaf: int = 1, max_depth: int | None = None,
                    seed: int = 42) -> dict:
    """One random-forest tree: a classification tree (CART, Gini) that may look at only a random few items at each split.

    🗣️ Plain: grow a yes/no flowchart as an ordinary decision tree does, with one change: before each question, draw a
    few items at random (say 3 of the 15) and pick the best question about those items only. The best item overall is
    often not on offer, so trees grown this way differ from one another more than ordinary trees do.
    💻 Developer: depth-first with a stack. At each node, the items not constant in the node are shuffled and the first
    max_features of them are scored together (_gini_split_cols: argsort per column, running case counts, weighted
    Gini at every midpoint; ties to the lowest item, then the lowest cut, as classification.tree_fit); the best
    (item, cut) splits the node even when it lowers Gini by nothing, as sklearn does,
    so the tree grows until its leaves are pure, smaller than 2·min_leaf, or at max_depth. Returns the flat layout of
    classification.tree_fit (feature −1 at a leaf, threshold, left, right, n, n1, depth, impurity), so
    classification.tree_apply walks it, plus "drawn", the items offered at each node. O(F·n log n) per level for
    F = max_features; memory O(nodes).
    🔬 Technical: node t splits on argmin over j ∈ J_t and s of (n_L G(L) + n_R G(R))/n_t, J_t a uniform draw of
    min(F, |V_t|) items without replacement from the items V_t that vary in t, G the Gini impurity (Breiman 2001
    "Forest-RI"; ESL Algorithm 15.1). F = d gives the ordinary CART tree; F = 1 picks the item at random and only the
    cut is chosen.

    Hand-derived: X = [[1, 0], [2, 1], [3, 0], [4, 1]], y = [0, 0, 1, 1], max_features = 2: item 0 cut at 2.5 leaves
    Gini 0, item 1 leaves 0.5, so the root splits item 0 at 2.5 into pure leaves: feature [0, −1, −1], n [4, 2, 2],
    n1 [2, 0, 2], impurity [0.5, 0, 0], drawn at the root {0, 1}.
    """
    X, y = _X(X), np.asarray(y).astype(np.int64)
    d = X.shape[1]
    F = d if max_features is None else max(1, min(int(max_features), d))
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("feature", "threshold", "left", "right", "n", "n1", "depth", "impurity")}
    drawn = []
    stack = [(np.arange(len(y)), 0, -1, "left")]
    while stack:
        idx, dep, parent, side = stack.pop()
        node, nt, ct = len(cols["n"]), len(idx), int(y[idx].sum())
        if parent >= 0:
            cols[side][parent] = node
        for k, v in zip(cols, (-1, float("nan"), -1, -1, nt, ct, dep, 2 * (ct / nt) * (1 - ct / nt))):
            cols[k].append(v)
        drawn.append(())
        if (max_depth is not None and dep >= max_depth) or ct in (0, nt) or nt < 2 * min_leaf:
            continue
        Xn = X[idx]
        vary = np.flatnonzero(Xn.max(0) > Xn.min(0))
        if not len(vary):
            continue
        J = np.sort(rng.permutation(vary)[:F])                          # ties go to the lowest item, as in tree_fit
        drawn[node] = tuple(int(j) for j in J)
        k, t, _ = _gini_split_cols(Xn[:, J], y[idx], min_leaf)
        if k < 0:
            continue
        j = int(J[k])
        cols["feature"][node], cols["threshold"][node] = j, t
        m = Xn[:, j] <= t
        stack += [(idx[~m], dep + 1, node, "right"), (idx[m], dep + 1, node, "left")]
    out = {k: np.asarray(v, float if k in ("threshold", "impurity") else np.int64) for k, v in cols.items()}
    out["drawn"] = drawn
    return out


def forest_fit(X, y, n_trees: int = 100, max_features: int | None = None, min_leaf: int = 1,
               max_depth: int | None = None, seed: int = 42, idx=None) -> dict:
    """A random forest of classification trees: bagging plus a random few items offered at each split.

    🗣️ Plain: make many new cohorts by drawing past patients with replacement (some twice, about a third not at all),
    and grow one random-item tree (forest_tree_fit) on each. Each tree is a weak, quirky judge; because each saw a
    different cohort and different items, their quirks differ, and the forest's answer is their average.
    💻 Developer: idx = default_rng(seed).integers(0, n, (n_trees, n)) unless given; tree b uses the b-th row and its
    own feature-draw seed from default_rng([seed, 1]), so the first k trees of a forest are the k-tree forest with the
    same seed, and forests with different max_features share their resamples. Returns {"trees", "idx", "n",
    "max_features"}. O(n_trees) tree fits; memory O(n_trees·(nodes + n)); the loop parallelises.
    🔬 Technical: h(x, Θ_b), Θ_b = (bootstrap draw, item draws) i.i.d. (Breiman 2001, Definition 1.1); the forest's
    risk is p̂(x) = (1/B) Σ_b n₁(t_b(x))/n(t_b(x)), which with pure leaves is the share of trees voting 1. As B → ∞ the
    forest converges almost surely (Breiman's Theorem 1.2), so more trees do not overfit.

    Hand-derived: X = [[1, 0], [2, 1], [3, 0], [4, 1]], y = [0, 0, 1, 1], idx = [[0, 1, 2, 3], [0, 1, 1, 2]],
    max_features = 2: tree 1 splits item 0 at 2.5 (pure leaves); tree 2's resample has y = [0, 0, 0, 1] and item 0 cut
    at 2.5 leaves Gini 0 (item 1 leaves 0.25), so it splits there too, into leaves of n 3 (n1 0) and n 1 (n1 1).
    """
    X, y = _X(X), np.asarray(y).astype(np.int64)
    n = len(y)
    idx = np.random.default_rng(seed).integers(0, n, (n_trees, n)) if idx is None else np.asarray(idx, np.int64)
    seeds = np.random.default_rng([seed, 1]).integers(0, 2 ** 31 - 1, len(idx))
    trees = [forest_tree_fit(X[i], y[i], max_features, min_leaf, max_depth, seed=int(s)) for i, s in zip(idx, seeds)]
    return {"trees": trees, "idx": idx, "n": n, "max_features": max_features}


def forest_votes(model: dict, X, soft: bool = False, n_trees: int | None = None) -> np.ndarray:
    """Every tree's answer for every patient: its vote (0 or 1), or the share with the outcome in the patient's leaf.

    🗣️ Plain: ask each tree separately. A tree's vote is 1 if most past patients in the patient's final group had the
    outcome; its share is how many of them did.
    💻 Developer: (B, m) array; row b = n1/n at classification.tree_apply(tree_b, X); with soft = False, 1 where that
    share exceeds 0.5. O(B·m·depth); memory O(B·m).
    🔬 Technical: h(x, Θ_b) = 1[n₁(t_b(x)) / n(t_b(x)) > ½]; soft, the leaf frequency itself. With pure leaves
    (min_leaf 1, grown to purity) the two coincide.

    Hand-derived: the forest from forest_fit's example votes [[0, 1], [0, 1]] for x = [[1.5, 0], [3, 0]]. Cut to
    max_depth 0 (one leaf each), the trees' shares are 2/4 = 0.5 and 1/4 = 0.25, and their votes are 0 and 0.
    """
    X = _X(X)
    leaves = [(t, tree_apply(t, X)) for t in model["trees"][:n_trees]]
    out = np.array([t["n1"][leaf] / t["n"][leaf] for t, leaf in leaves])
    return out if soft else (out > 0.5).astype(np.int64)


def forest_predict_proba(model: dict, X, n_trees: int | None = None) -> np.ndarray:
    """The forest's risk for each patient: the average over trees of the share with the outcome in the patient's leaf.

    🗣️ Plain: average the trees' answers; with trees grown until each final group is all one outcome, this is the share
    of trees that vote yes.
    💻 Developer: forest_votes(model, X, soft=True).mean(0), over the first n_trees trees if given (as sklearn's
    RandomForestClassifier.predict_proba). O(B·m·depth).
    🔬 Technical: p̂(x) = (1/B) Σ_b n₁(t_b(x))/n(t_b(x)); not a calibrated probability in general.

    Hand-derived: the max_depth 0 forest from forest_votes' example gives (0.5 + 0.25)/2 = 0.375 to everyone.
    """
    return forest_votes(model, X, soft=True, n_trees=n_trees).mean(0)


def oob_mask(model: dict, n_trees: int | None = None) -> np.ndarray:
    """Which patients each tree never saw: True where patient i is out of tree b's resample.

    🗣️ Plain: for each tree, tick the past patients left out of its cohort; those are the patients it can be tested on.
    💻 Developer: (B, n) bool from the in-bag rows model["idx"] (bagging_fit or forest_fit); bincount(row) == 0;
    O(B·n).
    🔬 Technical: 1[i ∉ S_b]; P(i ∉ S_b) = (1 − 1/n)ⁿ → e⁻¹ ≈ 0.368.

    Hand-derived: idx = [[0, 1, 2, 3], [0, 1, 1, 2]] gives [[F, F, F, F], [F, F, F, T]]: only patient 3, only tree 2.
    """
    return np.array([np.bincount(i, minlength=model["n"]) == 0 for i in model["idx"][:n_trees]])


def forest_oob_proba(model: dict, X, n_trees: int | None = None, soft: bool = True) -> dict:
    """Out-of-bag risk for each past patient: the forest's answer from only the trees that never saw that patient.

    🗣️ Plain: about a third of the trees were grown without a given patient; their average answer is an honest
    prediction for that patient, as if they were new, with no patients held back and no refitting.
    💻 Developer: X is the training X in forest_fit's order; V = forest_votes(model, X, soft), M = oob_mask(model);
    returns {"pred": (V·M).sum(0) / M.sum(0), NaN where M.sum(0) = 0, "n_trees": M.sum(0)}. O(B·n·depth).
    🔬 Technical: p̂_oob(xᵢ) = Σ_b 1[i ∉ S_b] h_b(xᵢ) / Σ_b 1[i ∉ S_b], about 0.368·B trees per patient (Breiman 2001
    §3.1): it estimates the error of a forest of about B/e trees, a little worse than the B-tree forest's.

    Hand-derived: the forest from forest_fit's example: only patient 3 is out of bag, only from tree 2, which puts
    x = [4, 1] in its leaf of n 1 (n1 1): pred [NaN, NaN, NaN, 1], n_trees [0, 0, 0, 1].
    """
    V, M = forest_votes(model, X, soft=soft, n_trees=n_trees), oob_mask(model, n_trees)
    k = M.sum(0)
    return {"pred": np.where(k > 0, (V * M).sum(0) / np.maximum(k, 1), np.nan), "n_trees": k}


def strength_correlation(votes, y, mask=None) -> dict:
    """Breiman's strength and correlation of a two-class forest's trees, and his bound on its error.

    🗣️ Plain: strength is how far, on average, the trees' vote for the right answer beats the vote for the wrong one
    (1 if every tree is always right, 0 for a coin toss); correlation is how alike the trees' right-and-wrong patterns
    are across patients. A forest errs little when its trees are strong and unalike; the bound puts a ceiling on its
    error from those two numbers alone.
    💻 Developer: votes (B, n) of 0/1, y (n,) of 0/1, mask (B, n) bool of the (tree, patient) pairs to use (oob_mask
    for Breiman's out-of-bag estimates; all pairs if None). Q = per-patient share of counted trees voting the true
    class; margin = 2Q − 1; strength s = mean margin; var = mean margin² − s²; per tree, p = its share right over its
    counted patients, sd = √(1 − (2p − 1)²); correlation ρ̄ = var / (mean sd)²; returns {"strength", "correlation",
    "c_s2", "bound", "error", "margin"}; error = share of patients with margin < 0 (the majority vote's error, ties not
    counted). O(B·n).
    🔬 Technical: two classes: mr(x, y) = 2P_Θ(h(x, Θ) = y) − 1, s = E mr, PE* = P(mr < 0) ≤ ρ̄(1 − s²)/s² for s > 0
    (Breiman 2001, Theorem 2.3), with ρ̄ = var(mr)/(E_Θ sd(Θ))² (eq. 7) and sd(Θ)² = 1 − (2p_Θ − 1)² the variance of
    the raw margin 2·1[h(X, Θ) = Y] − 1; c/s² = ρ̄/s². Appendix II's out-of-bag estimates use only pairs with
    i ∉ S_b. The bound comes from Chebyshev's inequality and is usually loose.

    Hand-derived: votes [[1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 0, 1]], y = [1, 1, 0, 0]: each tree is right on 3 of 4
    (sd √0.75); Q = [1, 2/3, 2/3, 2/3], margins [1, 1/3, 1/3, 1/3]; s = 0.5, var = 1/3 − 1/4 = 1/12, ρ̄ = (1/12)/0.75
    = 1/9, c/s² = 4/9, bound = (1/9)(0.75/0.25) = 1/3, error 0.
    """
    V, y = np.asarray(votes, float), np.asarray(y, float)
    M = np.ones(V.shape, bool) if mask is None else np.asarray(mask, bool)
    right = (V == y[None, :]) * M
    use = M.sum(0) > 0
    Q = right.sum(0)[use] / M.sum(0)[use]
    mr = 2 * Q - 1
    s = float(mr.mean())
    var = float((mr ** 2).mean() - s ** 2)
    keep = M.sum(1) > 0
    p = right.sum(1)[keep] / M.sum(1)[keep]
    sd = np.sqrt(np.clip(1 - (2 * p - 1) ** 2, 0, None))
    rho = var / float(sd.mean()) ** 2
    return {"strength": s, "correlation": rho, "c_s2": rho / s ** 2, "bound": rho * (1 - s ** 2) / s ** 2,
            "error": float((mr < 0).mean()), "margin": mr}


def mdi_importance(model: dict, n_features: int) -> np.ndarray:
    """Mean decrease in impurity (MDI, "Gini importance"): how much each item's splits purified the trees' groups.

    🗣️ Plain: every question a tree asks makes its groups less mixed; credit that improvement to the item the question
    was about, weighted by how many patients the question sorted, and add it up over all the trees.
    💻 Developer: per tree, gain_t = n_t·G_t − n_L·G_L − n_R·G_R at every split node, summed by item, divided by the
    root's n and normalised to sum 1; then averaged over trees and normalised again (sklearn's
    feature_importances_). Computed from the training (in-bag) patients only; no data needed. O(nodes).
    🔬 Technical: MDI(j) ∝ (1/B) Σ_b Σ_{t ∈ b: v(t) = j} p(t) ΔG(t), p(t) = n_t/n (Breiman et al. 1984; ESL §15.3.2).
    It is measured on the data the trees were grown on, so it credits items with many possible cuts for the noise they
    fitted (Strobl et al. 2007), and an item and its stand-in split the credit between them.

    Hand-derived: the forest from forest_fit's example splits only item 0 (gains 4·0.5 − 0 = 2 and 4·0.375 − 0 = 1.5),
    so MDI = [1, 0].
    """
    out = np.zeros(n_features)
    for t in model["trees"]:
        inner = np.flatnonzero(t["feature"] >= 0)
        if not len(inner):
            continue
        L, R, nG = t["left"][inner], t["right"][inner], t["n"] * t["impurity"]
        g = np.bincount(t["feature"][inner], weights=nG[inner] - nG[L] - nG[R], minlength=n_features) / t["n"][0]
        out += g / g.sum() if g.sum() > 0 else g
    return out / out.sum() if out.sum() > 0 else out


def permutation_importance(predict, X, y, metric, n_repeats: int = 5, seed: int = 42) -> dict:
    """Permutation importance: how much a score falls when one item's values are shuffled among the patients.

    🗣️ Plain: scramble one item, say severity, so that each patient gets another patient's value, leave everything else
    alone, and see how much worse the model does. An item the model relies on costs a lot to scramble; an item it
    ignores costs nothing.
    💻 Developer: predict(X) → scores, metric(y, scores) → higher is better (e.g. AUC). base = metric on X; for each
    column j and each of n_repeats shuffles (default_rng(seed), one shared stream), drop = base − metric on X with
    column j permuted. Returns {"base", "importance": mean drop per column, "sd": SD over repeats, "drops"
    (n_repeats, d)}. O(d·n_repeats) predictions. Model-agnostic; X should be patients the model did not see.
    🔬 Technical: I(j) = S(f; X, y) − E_π S(f; X^{π_j}, y) (Breiman 2001 §10; Fisher, Rudin and Dominici 2019). The
    shuffle breaks the item's link with the outcome and with the other items alike, so a correlated item is scored at
    combinations of values no patient has.

    Hand-derived: predict = the first column, y = [0, 1], metric = −mean squared error: base 0; a shuffle of two
    patients either keeps the order (drop 0) or swaps them (drop 1), so item 0's importance is the share of swaps;
    an item the prediction ignores scores exactly 0.
    """
    X, y = _X(X), np.asarray(y)
    rng = np.random.default_rng(seed)
    base = float(metric(y, predict(X)))
    drops = np.zeros((n_repeats, X.shape[1]))
    for r in range(n_repeats):
        for j in range(X.shape[1]):
            Xp = X.copy()
            Xp[:, j] = X[rng.permutation(len(X)), j]
            drops[r, j] = base - float(metric(y, predict(Xp)))
    return {"base": base, "importance": drops.mean(0), "sd": drops.std(0), "drops": drops}


def forest_oob_permutation(model: dict, X, seed: int = 42, soft: bool = True) -> np.ndarray:
    """Breiman's out-of-bag permutation: each past patient's out-of-bag risk with one item shuffled, item by item.

    🗣️ Plain: for each tree, shuffle one item among the patients that tree never saw, and ask the tree again; average
    those answers per patient as out-of-bag risk does. Comparing the result with the untouched out-of-bag risk shows
    how much the forest leans on the item, using past patients only.
    💻 Developer: X is the training X in forest_fit's order. For each tree b and item j, its out-of-bag rows get item j
    permuted among themselves (default_rng(seed)), are sent down tree b, and their answers accumulate; returns a (d, n)
    array, row j the out-of-bag risk with item j shuffled (NaN where a patient is in every resample). Score each row
    against y with any metric and subtract from the unshuffled forest_oob_proba's score. O(B·d·n·depth).
    🔬 Technical: Breiman (2001) §10: per tree, the out-of-bag values of x_j are permuted and the out-of-bag data run
    down that tree; the plurality of out-of-bag votes with x_j noised is compared with the truth. A shuffle within one
    tree's out-of-bag patients keeps the item's marginal distribution there and breaks its link with y and with the
    other items.

    Hand-derived: in the forest from forest_fit's example only patient 3 is out of bag, in tree 2 alone; a shuffle of
    one patient changes nothing, so both rows equal forest_oob_proba: [NaN, NaN, NaN, 1].
    """
    X = _X(X)
    rng = np.random.default_rng(seed)
    d, n = X.shape[1], model["n"]
    acc, cnt = np.zeros((d, n)), np.zeros(n)
    for t, i in zip(model["trees"], model["idx"]):
        out = np.flatnonzero(np.bincount(i, minlength=n) == 0)
        cnt[out] += 1
        for j in range(d):
            Xp = X[out].copy()
            Xp[:, j] = Xp[rng.permutation(len(out)), j]
            leaf = tree_apply(t, Xp)
            share = t["n1"][leaf] / t["n"][leaf]
            acc[j, out] += share if soft else (share > 0.5)
    return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)


def extra_tree_fit(X, y, max_features: int | None = None, min_leaf: int = 1, max_depth: int | None = None,
                   seed: int = 42) -> dict:
    """One extremely randomised tree (Extra-Trees): at each split a random few items, each with a random cut-off.

    🗣️ Plain: grow a yes/no flowchart, but do not search for the best cut-off. Before each question, draw a few items
    at random and, for each, a cut-off anywhere between the lowest and highest value among the patients in the group
    (say severity above 6.3); ask whichever of those ready-made questions best separates readmitted patients from the
    rest. Each tree is cruder than a searched tree, and trees differ from one another far more.
    💻 Developer: depth-first with a stack. At each node, the items not constant in the node are shuffled and the first
    max_features kept (J); for each j in J one cut c_j = lo_j + u·(hi_j − lo_j), u ~ U[0, 1), lo/hi the node's minimum and
    maximum; the K candidate splits are scored by weighted Gini in one vectorised pass (x ≤ c_j goes left) and the best
    taken, ties to the lowest item; a candidate leaving fewer than min_leaf on a side is not allowed, and a node with no
    allowed candidate is a leaf. Stops as forest_tree_fit does (pure, < 2·min_leaf, max_depth, or no item varies).
    Returns forest_tree_fit's flat layout (plus "drawn"), so classification.tree_apply and forest_votes read it. O(K·n)
    per level for K = max_features (no sort); memory O(nodes).
    🔬 Technical: Geurts, Ernst and Wehenkel (2006), Algorithm 1 (Split_a_node, Pick_a_random_split): node t splits on
    the best of K pairs (j, c_j), j uniform without replacement from the items that vary in t, c_j ~ U[min_t x_j,
    max_t x_j]; scored here by the Gini decrease (the paper uses a normalised Shannon information; sklearn's
    ExtraTreesClassifier uses Gini). K = 1 gives totally randomised trees, whose structure does not depend on y.

    Hand-derived: X = [[0], [1]], y = [0, 1], max_depth = 1: the root cuts at c = u ~ U[0, 1); a patient at x is sent
    right, to the leaf with risk 1, exactly when c < x, so the tree says 1 with probability x (forest_tree_fit cuts at
    the midpoint 0.5 every time). With X = [[1, 7], [2, 7]] item 1 never varies, so every split is on item 0.
    """
    X, y = _X(X), np.asarray(y).astype(np.int64)
    d = X.shape[1]
    F = d if max_features is None else max(1, min(int(max_features), d))
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("feature", "threshold", "left", "right", "n", "n1", "depth", "impurity")}
    drawn = []
    stack = [(np.arange(len(y)), 0, -1, "left")]
    while stack:
        idx, dep, parent, side = stack.pop()
        node, nt, ct = len(cols["n"]), len(idx), int(y[idx].sum())
        if parent >= 0:
            cols[side][parent] = node
        for k, v in zip(cols, (-1, float("nan"), -1, -1, nt, ct, dep, 2 * (ct / nt) * (1 - ct / nt))):
            cols[k].append(v)
        drawn.append(())
        if (max_depth is not None and dep >= max_depth) or ct in (0, nt) or nt < 2 * min_leaf:
            continue
        Xn = X[idx]
        lo, hi = Xn.min(0), Xn.max(0)
        vary = np.flatnonzero(hi > lo)
        if not len(vary):
            continue
        J = np.sort(rng.permutation(vary)[:F])
        cut = lo[J] + rng.random(len(J)) * (hi[J] - lo[J])
        drawn[node] = tuple(int(j) for j in J)
        go = Xn[:, J] <= cut                                            # (nt, K): who each candidate sends left
        nl = go.sum(0)
        nr = nt - nl
        cl = y[idx] @ go
        ok = (nl >= max(min_leaf, 1)) & (nr >= max(min_leaf, 1))
        if not ok.any():
            continue
        L, Rn = np.maximum(nl, 1), np.maximum(nr, 1)
        g = np.where(ok, 2 * (cl * (1 - cl / L) + (ct - cl) * (1 - (ct - cl) / Rn)) / nt, np.inf)
        k = int(np.argmin(g))
        j, t = int(J[k]), float(cut[k])
        cols["feature"][node], cols["threshold"][node] = j, t
        m = go[:, k]
        stack += [(idx[~m], dep + 1, node, "right"), (idx[m], dep + 1, node, "left")]
    out = {k: np.asarray(v, float if k in ("threshold", "impurity") else np.int64) for k, v in cols.items()}
    out["drawn"] = drawn
    return out


def extra_trees_fit(X, y, n_trees: int = 100, max_features: int | None = None, min_leaf: int = 1,
                    max_depth: int | None = None, seed: int = 42, bootstrap: bool = False) -> dict:
    """Extra-Trees: many extremely randomised trees (extra_tree_fit), each grown on every past patient, averaged.

    🗣️ Plain: grow many crude flowcharts whose cut-offs were drawn at random, all on the same past patients, and
    average their answers. One tree's cut-offs fall in odd places; averaged over hundreds, the cut-offs spread out, so
    the forest's risk climbs by many small steps where a random forest's climbs by a few large ones.
    💻 Developer: no resampling by default (Geurts et al.): idx is every row for every tree, a read-only view, so
    oob_mask is all False and there is no out-of-bag estimate; bootstrap = True draws forest_fit's resamples instead
    (the same rows for the same seed). Tree b gets its own seed from default_rng([seed, 1]), as in forest_fit, so the
    first k trees are the k-tree forest. Returns {"trees", "idx", "n", "max_features"}: forest_votes,
    forest_predict_proba and mdi_importance read it unchanged. O(n_trees·K·n·depth) to fit, no sorting.
    🔬 Technical: p̂(x) = (1/M) Σ_m n₁(t_m(x))/n(t_m(x)) over M trees grown on the full learning sample (Geurts, Ernst
    and Wehenkel 2006). The average over trees of a step at a cut drawn from a density is a ramp, so as M → ∞ the
    forest becomes a continuous function of each item, an argument Geurts et al. make; a forest of searched cuts keeps
    its steps at midpoints between patients' values. Randomising the cut lowers variance and can add bias.

    Hand-derived: X = [[0], [1]], y = [0, 1], max_depth = 1: each tree's cut is uniform on [0, 1), so the forest's
    risk at x is the share of trees cutting below x, which tends to x itself (0.3 at x = 0.3; a searched cut gives 0
    there). With bootstrap = True and the same seed, idx equals forest_fit's.
    """
    X, y = _X(X), np.asarray(y).astype(np.int64)
    n = len(y)
    idx = (np.random.default_rng(seed).integers(0, n, (n_trees, n)) if bootstrap
           else np.broadcast_to(np.arange(n), (n_trees, n)))
    seeds = np.random.default_rng([seed, 1]).integers(0, 2 ** 31 - 1, len(idx))
    trees = [extra_tree_fit(X[i], y[i], max_features, min_leaf, max_depth, seed=int(s)) for i, s in zip(idx, seeds)]
    return {"trees": trees, "idx": idx, "n": n, "max_features": max_features}


def _wgini_split(X, y, w, min_leaf: int) -> tuple[int, float, float]:
    """(column, threshold, weighted Gini) of the best binary split of one node by weighted Gini, every column in one
    vectorised pass; column −1 if no split is allowed. Ties (within 1e-12) go to the earlier column, then the lower
    threshold."""
    m, W, W1 = len(y), w.sum(), (w * y).sum()
    o = np.argsort(X, axis=0, kind="stable")
    xs = np.take_along_axis(X, o, 0)
    wl, w1l = np.cumsum(w[o], axis=0)[:-1], np.cumsum((w * y)[o], axis=0)[:-1]     # weight and case weight on the left
    wr, w1r = W - wl, W1 - w1l
    nl = np.arange(1, m)[:, None]
    ok = (xs[1:] > xs[:-1]) & (nl >= min_leaf) & (m - nl >= min_leaf) & (wl > 0) & (wr > 0)
    if not ok.any():
        return -1, float("nan"), float("inf")
    with np.errstate(divide="ignore", invalid="ignore"):
        g = 2 * (w1l * (1 - w1l / wl) + w1r * (1 - w1r / wr)) / W
    g = np.where(ok, g, np.inf).T.ravel()
    b = int(np.flatnonzero(g <= g.min() + 1e-12)[0])
    j, k = divmod(b, m - 1)
    return j, float((xs[k, j] + xs[k + 1, j]) / 2), float(g[b])


def weighted_tree_fit(X, y, w=None, max_depth: int = 1, min_leaf: int = 1) -> dict:
    """A small classification tree grown on weighted patients, each final group voting for its weighted majority:
    AdaBoost's weak learner (a stump at max_depth 1).

    🗣️ Plain: a short flowchart of yes/no questions about the tests, built as a decision tree is, except that some
    patients count for more than others: a patient of weight 3 pulls on every question as three patients would. Each
    final group says "disease" if the patients with the disease hold at least half of the group's weight.
    💻 Developer: depth-first with a stack. At each node every column is sorted (argsort); running sums of weight and of
    case weight give the weighted Gini at every midpoint between distinct values in one vectorised pass; ties to the
    earliest column, then the lowest cut; a split is kept only if it lowers the weighted Gini. Returns the flat layout
    of classification.tree_fit (feature −1 at a leaf, threshold, left, right, n, n1, depth, impurity), plus "w" and
    "w1" (each node's weight and case weight) and "vote" (±1 per node: +1 when w1 ≥ w/2), so classification.tree_apply
    walks it. w defaults to equal weights. O(d·n log n) per level of depth; memory O(nodes).
    🔬 Technical: node t splits on argmin_{j,s} Σ_{c∈{L,R}} W_c·2p_c(1 − p_c), p_c = W₁(c)/W(c), the Gini impurity of
    the weighted empirical distribution (as sklearn's DecisionTreeClassifier with sample_weight). Each leaf predicts its
    weighted majority, so the tree's weighted error is Σ_leaves min(W₁, W − W₁)/W ≤ ½, with equality only when every
    leaf is exactly balanced: on its own weights a weighted-majority tree never does worse than chance.

    Hand-derived: x = [1, 2, 3, 4], y = [0, 1, 0, 1]. With equal weights the cuts at 1.5 and 3.5 tie (Gini 1/3) and
    the lower, 1.5, is kept. With w = [0.1, 0.1, 0.1, 0.7] the cut at 1.5 leaves 0.9·2·(8/9)(1/9) = 0.1778 and the cut
    at 3.5 leaves 0.3·2·(1/3)(2/3) = 0.1333, so the root cuts at 3.5 and its leaves vote [−1, +1].
    """
    X, y = _X(X), np.asarray(y).astype(np.int64)
    w = np.full(len(y), 1 / len(y)) if w is None else np.asarray(w, float)
    cols = {k: [] for k in ("feature", "threshold", "left", "right", "n", "n1", "depth", "impurity", "w", "w1", "vote")}
    stack = [(np.arange(len(y)), 0, -1, "left")]
    while stack:
        idx, dep, parent, side = stack.pop()
        node, nt, ct, wt, w1 = len(cols["n"]), len(idx), int(y[idx].sum()), w[idx].sum(), (w[idx] * y[idx]).sum()
        if parent >= 0:
            cols[side][parent] = node
        p = w1 / wt if wt > 0 else 0.0
        for k, v in zip(cols, (-1, float("nan"), -1, -1, nt, ct, dep, 2 * p * (1 - p), wt, w1, 1 if p >= 0.5 else -1)):
            cols[k].append(v)
        if dep >= max_depth or p in (0.0, 1.0) or nt < 2 * min_leaf:
            continue
        j, t, gs = _wgini_split(X[idx], y[idx], w[idx], min_leaf)
        if j < 0 or gs >= 2 * p * (1 - p) - 1e-12:
            continue
        cols["feature"][node], cols["threshold"][node] = j, t
        m = X[idx, j] <= t
        stack += [(idx[~m], dep + 1, node, "right"), (idx[m], dep + 1, node, "left")]
    return {k: np.asarray(v, float if k in ("threshold", "impurity", "w", "w1") else np.int64) for k, v in cols.items()}


def adaboost_fit(X, y, n_rounds: int = 100, max_depth: int = 1, keep_weights: bool = False) -> dict:
    """Discrete AdaBoost on small weighted trees (stumps at max_depth 1): each round a tree is fitted to the current
    patient weights, earns a say α from its weighted error, and the weight moves onto the patients it got wrong.

    🗣️ Plain: every past patient starts with the same weight. A one-question rule is fitted; the patients it gets
    wrong have their weight raised and the rest lowered, so that, judged on the new weights, that rule is no better
    than a coin toss. The next rule is fitted to the new weights, so it has to attend to the patients the last one
    missed. Each rule gets a say that grows the fewer (weighted) patients it got wrong.
    💻 Developer: labels 0/1 → s = ±1; w = 1/n each. For m = 1..M: h = weighted_tree_fit(X, y, w, max_depth); ŝ = h's
    leaf vote; ε = Σ w·[ŝ ≠ s]; stop (round not kept) if ε ≥ ½; α = ½ ln((1 − ε)/ε), ε floored at 1e-12;
    Z = Σ w·exp(−α s ŝ) = 2√(ε(1 − ε)); w ← w·exp(−α s ŝ)/Z; stop after the round if ε = 0. Returns {"trees", "alpha",
    "error", "Z", "max_depth"} and, with keep_weights, "weights": the (rounds + 1) × n array of w before each round and
    after the last. O(M·d·n log n) for stumps; memory O(M·nodes), plus O(M·n) with keep_weights.
    🔬 Technical: Freund and Schapire (1997); Mohri, Rostamizadeh and Talwalkar (2018, ch. 7). D₁ = uniform;
    D_{m+1}(i) = D_m(i)·exp(−α_m sᵢh_m(xᵢ))/Z_m; after the update h_m has weighted error exactly ½ under D_{m+1}. The
    training error of sign F_M, F_M = Σ α_m h_m, is at most Π_m Z_m = Π_m 2√(ε_m(1 − ε_m)) ≤ exp(−2 Σ_m (½ − ε_m)²).
    AdaBoost is coordinate descent on the exponential loss (1/n) Σᵢ exp(−sᵢF(xᵢ)) = Π_m Z_m, with α_m the exact line
    search; D_{m+1}(i) ∝ exp(−sᵢF_m(xᵢ)), so a patient's weight is set by how far the vote so far is on the wrong side.

    Hand-derived: x = [1, 2, 3, 4], y = [0, 1, 0, 1], two stumps. Round 1 cuts at 1.5 and votes [−1, +1, +1, +1]: the
    3rd patient is wrong, ε = ¼, α = ½ ln 3 = 0.5493, Z = 2√(3/16) = 0.8660, and the weights become [⅙, ⅙, ½, ⅙], under
    which round 1's stump has weighted error ½. Round 2 cuts at 3.5 and votes [−1, −1, −1, +1]: ε = ⅙, α = ½ ln 5 =
    0.8047.
    """
    X, y = _X(X), np.asarray(y).astype(np.int64)
    y = (y > 0).astype(np.int64)
    s = np.where(y > 0, 1.0, -1.0)
    w = np.full(len(y), 1 / len(y))
    out = {"trees": [], "alpha": [], "error": [], "Z": [], "max_depth": max_depth}
    W = [w]
    for _ in range(n_rounds):
        t = weighted_tree_fit(X, y, w, max_depth)
        sh = t["vote"][tree_apply(t, X)].astype(float)
        eps = float(w[sh != s].sum() / w.sum())
        if eps >= 0.5 - 1e-12:
            break
        a = 0.5 * math.log((1 - max(eps, 1e-12)) / max(eps, 1e-12))
        u = w * np.exp(-a * s * sh)
        out["trees"].append(t)
        out["alpha"].append(a)
        out["error"].append(eps)
        out["Z"].append(float(u.sum() / w.sum()))
        w = u / u.sum()
        W.append(w)
        if eps == 0:
            break
    out["alpha"], out["error"], out["Z"] = (np.asarray(out[k]) for k in ("alpha", "error", "Z"))
    if keep_weights:
        out["weights"] = np.asarray(W)
    return out


def adaboost_score(model: dict, X, rounds=None, proba: bool = False) -> np.ndarray:
    """AdaBoost's weighted vote F(x) = Σ α_m h_m(x), after every round or after each round count listed; with proba,
    the vote read as a risk, 1/(1 + e^(−2F)).

    🗣️ Plain: each rule votes +α for "disease" or −α for "no disease"; the patient's score is the total. A large
    positive total is a strong "disease", a large negative one a strong "no disease". To read the total as a risk
    between 0 and 1, pass twice the total through the logistic curve, the S-shaped curve that turns any number into a
    proportion.
    💻 Developer: h_m(x) = vote[tree_apply(tree_m, X)]; running sum over m, kept at each count in rounds (sorted
    ascending; counts beyond the model's length keep the full sum). Returns (n,) for rounds None, else
    (len(rounds), n); proba maps F to 1/(1 + exp(−2F)). O(M·n·depth); memory O(len(rounds)·n).
    🔬 Technical: F_M(x) = Σ_{m≤M} α_m h_m(x). The population minimiser of E[exp(−sF(x))] is F*(x) =
    ½ ln(η(x)/(1 − η(x))), η(x) = P(s = 1 | x) (Friedman, Hastie and Tibshirani 2000), hence the link 1/(1 + e^(−2F)).
    That link estimates η only insofar as F_M is near F*; the exponential loss on a finite sample is driven towards 0 by
    letting |F| grow, so after many rounds the risks it gives need not be calibrated.

    Hand-derived: the two-round model of adaboost_fit's example gives F = [−α₁ − α₂, α₁ − α₂, α₁ − α₂, α₁ + α₂] =
    [−1.3540, −0.2554, −0.2554, 1.3540]; after round 1 alone, F = [−0.5493, 0.5493, 0.5493, 0.5493]; the last patient's
    risk is 1/(1 + e^(−ln 3 − ln 5)) = 15/16 = 0.9375.
    """
    X = _X(X)
    F, out = np.zeros(len(X)), []
    want = None if rounds is None else sorted(int(r) for r in rounds)
    k = 0
    for m, (a, t) in enumerate(zip(model["alpha"], model["trees"]), start=1):
        F = F + a * t["vote"][tree_apply(t, X)]
        while want is not None and k < len(want) and want[k] == m:
            out.append(F.copy())
            k += 1
    if want is not None:
        out += [F.copy()] * (len(want) - k)
        F = np.asarray(out)
    return 1 / (1 + np.exp(-2 * F)) if proba else F


def gradient_boosting_fit(X, y, n_rounds: int = 100, lr: float = 0.1, max_depth: int = 1, min_leaf: int = 1,
                          X_val=None, y_val=None, patience: int | None = None) -> dict:
    """Gradient boosting for squared error with small regression trees: each round a tree is fitted to the residuals of
    the model so far, shrunk by the learning rate and added; given patients set aside, it can stop early.

    🗣️ Plain: start every patient at the average. Then, round after round, work out what the current guess gets wrong
    for each past patient (the residual: what happened minus what was guessed), grow a small flowchart of yes/no
    questions that predicts those misses from the admission items, and add a fraction of its answer (the learning
    rate) to every patient's guess. Each round corrects part of what is still wrong. With some past patients set aside
    (a validation set), their error is checked after every round; once it has gone a set number of rounds (the
    patience) without a new low, growth stops and the model is read at its best round (early stopping).
    💻 Developer: F = mean(y); for m = 1..M: r = y − F; tree = regression_tree_fit(X, r, max_depth, min_leaf);
    F += lr·tree(X); with X_val, also F_val += lr·tree(X_val), record its mean squared error, and break after
    `patience` rounds with no new minimum. Returns {"f0", "lr", "trees", "train_loss", "val_loss", "best_round",
    "rounds"}: losses are mean squared errors after rounds 0..M (round 0 is the mean alone); best_round is the round of
    the lowest val_loss (the earliest on ties), or M with no validation set; rounds is the number of trees grown.
    O(M·d·n log n) for trees of fixed depth; memory O(M·nodes + n).
    🔬 Technical: Friedman (2001); ESL §10.10, Algorithm 10.3. Gradient descent in function space on
    L(F) = Σᵢ ½(yᵢ − F(xᵢ))²: the negative gradient at the data, −∂L/∂F(xᵢ) = yᵢ − F(xᵢ), is the residual; the tree is
    its least-squares fit among trees of the given depth, and for squared error the tree's leaf means are already the
    line-search step in each leaf (Friedman's γ_jm). Shrinkage, F_m = F_{m−1} + ν·h_m with 0 < ν ≤ 1, takes shorter
    steps along the same directions; the number of rounds M is then the regulariser, chosen on held-out loss (early
    stopping; ESL §10.12.1).

    Hand-derived: x = [1, 2, 3, 4], y = [1, 1, 3, 5], stumps, lr 0.5, two rounds. F₀ = 2.5 and the residuals are
    [−1.5, −1.5, 0.5, 2.5]; the stump cuts at 2.5 (leaves −1.5 and 1.5), so F₁ = [1.75, 1.75, 3.25, 3.25]; the
    residuals [−0.75, −0.75, −0.25, 1.75] are cut at 3.5 (leaves −7/12 and 1.75), so F₂ = [1.4583, 1.4583, 2.9583,
    4.125]. Mean squared error 2.75, 1.0625, 0.296875. With one patient set aside at x = 4, y = 3, the held-out error
    is 0.25, 0.0625, 1.265625: best round 1, and with patience 1 the fit stops after growing 2 trees.
    """
    X, y = _X(X), np.asarray(y, float)
    f0 = float(y.mean())
    F = np.full(len(y), f0)
    out = {"f0": f0, "lr": float(lr), "trees": [], "train_loss": [float(np.mean((y - F) ** 2))], "val_loss": []}
    val = X_val is not None
    if val:
        Xv, yv = _X(X_val), np.asarray(y_val, float)
        Fv = np.full(len(yv), f0)
        out["val_loss"].append(float(np.mean((yv - Fv) ** 2)))
    best, wait = 0, 0
    for m in range(1, n_rounds + 1):
        t = regression_tree_fit(X, y - F, max_depth, min_leaf)
        F = F + lr * regression_tree_predict(t, X)
        out["trees"].append(t)
        out["train_loss"].append(float(np.mean((y - F) ** 2)))
        if val:
            Fv = Fv + lr * regression_tree_predict(t, Xv)
            out["val_loss"].append(float(np.mean((yv - Fv) ** 2)))
            if out["val_loss"][-1] < out["val_loss"][best]:
                best, wait = m, 0
            else:
                wait += 1
            if patience is not None and wait >= patience:
                break
    out["rounds"] = len(out["trees"])
    out["best_round"] = best if val else out["rounds"]
    out["train_loss"], out["val_loss"] = np.asarray(out["train_loss"]), np.asarray(out["val_loss"])
    return out


def gradient_boosting_predict(model: dict, X, rounds=None) -> np.ndarray:
    """A boosted model's predictions after all its rounds, or after each round count listed.

    🗣️ Plain: the average every patient started from, plus the shrunken correction of every round so far.
    💻 Developer: F = f0 + Σ_{m ≤ M} lr·tree_m(X), a running sum; with rounds (any order, 0 allowed, counts beyond the
    model's length read the full model) returns a (len(rounds), n) array in the order given; without, a length-n
    array. O(M·n·depth); memory O(len(rounds)·n).
    🔬 Technical: F_M(x) = F₀ + ν Σ_{m ≤ M} h_m(x), nested in M, so one pass gives every round count.

    Hand-derived: the model from gradient_boosting_fit's example predicts 2.5, 3.25 and 4.125 at x = 4 after rounds 0,
    1 and 2, and [1.4583, 1.4583, 2.9583, 4.125] on its own x after both.
    """
    X = _X(X)
    want = None if rounds is None else [int(r) for r in rounds]
    stop = len(model["trees"]) if want is None else min(max(want), len(model["trees"]))
    F, snap = np.full(len(X), model["f0"]), {}
    if want is not None and 0 in want:
        snap[0] = F.copy()
    for m, t in enumerate(model["trees"][:stop], start=1):
        F = F + model["lr"] * regression_tree_predict(t, X)
        if want is not None and m in want:
            snap[m] = F.copy()
    if want is None:
        return F
    return np.array([snap.get(min(r, stop), F) for r in want])


def gradient_boosting_path(model: dict, X, targets) -> np.ndarray:
    """Mean squared error of a boosted model after every round, 0 to M, against one or more target vectors.

    🗣️ Plain: score the model on a set of patients after each round, to see where adding rounds stops helping.
    💻 Developer: one running sum F over the trees; after each round, mean((t − F)²) for every target t (for example the
    stays that happened and the generator's own mean). targets: one length-n vector or a (k, n) array; returns
    (k, M + 1), or (M + 1,) for one vector. Stores no (M, n) array. O(M·n·(depth + k)); memory O(k·n).
    🔬 Technical: the path m ↦ (1/n) Σᵢ (tᵢ − F_m(xᵢ))². Against new outcomes it estimates expected prediction error;
    against the true regression function it is the excess error (squared bias plus variance at the data, given the
    fitted model), whose minimum over m is the best stopping point that model allows.

    Hand-derived: the model from gradient_boosting_fit's example, scored on its own x and y, gives 2.75, 1.0625,
    0.296875, its train_loss; scored at x = 4 against 3, 0.25, 0.0625, 1.265625.
    """
    X = _X(X)
    T = np.atleast_2d(np.asarray(targets, float))
    F = np.full(len(X), model["f0"])
    out = [((T - F) ** 2).mean(1)]
    for t in model["trees"]:
        F = F + model["lr"] * regression_tree_predict(t, X)
        out.append(((T - F) ** 2).mean(1))
    out = np.asarray(out).T
    return out[0] if np.ndim(targets) == 1 else out


def _X32(X) -> np.ndarray:
    """Items held in single precision, as the xgboost library holds them, so cuts and routing match it exactly."""
    X = np.asarray(X, np.float32).astype(float)
    return X[:, None] if X.ndim == 1 else X


def _xgb_leaf(G, H, lam, lo, hi):
    """Leaf weight −G/(H + λ), clipped to [lo, hi], and the fall in the second-order objective it buys."""
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.clip(-G / (H + lam), lo, hi)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
    return w, -(G * w + 0.5 * (H + lam) * w * w)


def _xgb_split(X, g, h, lam, gamma, mcw, mono, lo, hi, colmiss):
    """(feature, threshold, gain, default_left) of one node's best split by the regularised gain, or None.

    The xgboost library's exact search, item by item in index order: a forward scan with the blanks sent right (run
    only for items blank somewhere in the training records, `colmiss`), ending with every present value left and every
    blank right; then a backward scan with the blanks sent left, ending with every present value right and every blank
    left. Gains are compared in single precision and ties go to the first candidate in that order, so at a node holding
    no blanks of an item that is blank elsewhere the blanks default right, and for an item never blank, left."""
    m, d = X.shape
    o = np.argsort(X, axis=0, kind="stable")                       # blanks (NaN) sort last
    xs, go, ho = np.take_along_axis(X, o, 0), g[o], h[o]
    nm = ~np.isnan(xs)
    npres, has = nm.sum(0), ~nm.all(0)                             # present values per item; does the node hold blanks
    z = np.zeros((1, d))
    GL, HL = np.vstack([z, np.cumsum(go * nm, 0)]), np.vstack([z, np.cumsum(ho * nm, 0)])   # row i: i present left
    Gm, Hm = (go * ~nm).sum(0), (ho * ~nm).sum(0)                  # the node's blanks, per item (0 where none)
    G, H = g.sum(), h.sum()
    i = np.arange(m + 1)[:, None]
    reg = np.zeros((m + 1, d), bool)
    reg[1:m] = nm[1:] & (xs[1:] > xs[:-1])                         # a cut between two present values
    base = _xgb_leaf(G, H, lam, lo, hi)[1]

    def scan(gl, hl, ok):
        (wl, sl), (wr, sr) = _xgb_leaf(gl, hl, lam, lo, hi), _xgb_leaf(G - gl, H - hl, lam, lo, hi)
        good = ok & (hl >= mcw) & (H - hl >= mcw) & (mono * (wl - wr) <= 0)
        return np.where(good, sl + sr - base, -np.inf)

    fwd = scan(GL, HL, (reg | ((i == npres) & has)) & colmiss)     # blanks right
    bwd = scan(GL + Gm, HL + Hm, reg | ((i == 0) & has))           # blanks left
    seq = np.vstack([fwd, bwd[::-1]]).astype(np.float32)           # per item: forward ascending, then backward descending
    b = int(np.argmax(seq.T.ravel()))                              # the first best: lowest item, then scan order
    j, k = divmod(b, 2 * (m + 1))
    left = k > m                                                   # blanks go left
    k = 2 * m + 1 - k if left else k                               # the number of present values on the left
    gain = float((bwd if left else fwd)[k, j]) - gamma
    if not np.isfinite(gain) or gain <= 1e-12:
        return None
    if k == 0 or k == npres[j]:                                    # present against blank: every present value one way
        t = -np.inf if k == 0 else np.inf
    else:
        t = float(np.float32((np.float32(xs[k - 1, j]) + np.float32(xs[k, j])) * np.float32(0.5)))
    return j, t, gain, bool(left)


def xgb_tree_fit(X, g, h, max_depth: int = 3, lam: float = 1.0, gamma: float = 0.0, min_child_weight: float = 1.0,
                 monotone=None) -> dict:
    """One XGBoost tree: grown on each patient's gradient and curvature, scored by the regularised gain, with a learnt
    direction for blank items and optional monotone constraints.

    🗣️ Plain: each past patient carries two numbers from the model so far: how far, and which way, its risk is off
    (the gradient g), and how sure the model already is (the curvature h, near 0 when the risk is near 0 or 1). A
    question (one item, one cut-off) is worth asking if the two groups it makes each pull their risk clearly one way:
    the gain. A penalty λ makes small groups pull less, and a fee γ is charged for every extra group, so a question that
    gains less than γ is not asked. A patient whose item is blank goes whichever way the past blanks fitted best. A
    monotone constraint forbids a question that would give a higher item a lower risk.
    💻 Developer: exact greedy split finding (Chen and Guestrin 2016, Alg. 1 and 3), depth-first. At each node, every
    item at once: argsort (blanks last), running sums G_L, H_L over present values, and for every cut between distinct
    present values the gain ½[G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ)] − γ with the blanks sent right, then left, plus
    every present value against every blank, both ways; a split needs gain > 0 and H ≥ min_child_weight on each side.
    Ties go as in the library's exact search (blanks right first, for items blank anywhere in X; ties in single
    precision), so a node holding no blanks of an item blank elsewhere sends future blanks right, of an item never
    blank, left. monotone (one of −1, 0, +1 per
    item) rejects splits whose clipped weights go the wrong way and passes the midpoint of the two weights down as a
    bound (xgboost's rule). x < threshold goes left; items held in single precision with cuts at single-precision
    midpoints, as in the xgboost library. Returns flat arrays: feature (−1 at a leaf), threshold, left, right,
    default_left, weight (−G/(H+λ), clipped to the node's bounds), gain, cover (H), n, depth. O(d·n log n) per level;
    memory O(nodes).
    🔬 Technical: second-order objective at round t, L̃ = Σᵢ[gᵢf(xᵢ) + ½hᵢf(xᵢ)²] + γT + ½λΣⱼwⱼ² (eq. 3), minimised
    for a fixed structure by wⱼ* = −Gⱼ/(Hⱼ+λ) (eq. 5) with value −½ΣⱼGⱼ²/(Hⱼ+λ) + γT (eq. 6); a split's loss reduction
    is eq. 7. With bounds [lo, hi] (monotone constraints) the weight is clipped and a leaf's reduction is
    −(Gw + ½(H+λ)w²), which equals ½G²/(H+λ) when nothing is clipped. Splits are made only when the reduction exceeds γ
    (pre-pruning); the xgboost library grows first, prunes after, and reports and compares its gamma with twice this
    reduction.

    Hand-derived: x = [1, 2, 3, 4, blank], g = [0.5, 0.5, −0.5, −0.5, −0.5], h = 0.25 each, λ = 1, min_child_weight 0,
    depth 1. Root G = −0.5, H = 1.25, ½G²/(H+λ) = 0.055556. The cut at 2.5 with the blank sent right gives
    ½[1/1.5 + 2.25/1.75 − 0.25/2.25] = 0.920635 (sent left: 0.349206), the best: weights −1/1.5 = −0.666667 and
    1.5/1.75 = 0.857143, root weight 0.222222, default_left False. With γ = 1 no split is allowed and the tree is one
    leaf of weight 0.222222. With monotone [−1] every cut is refused but the blank alone on the left (threshold −inf):
    weights 0.5/1.25 = 0.4 and 0, gain ½[0.25/1.25 − 0.25/2.25] = 0.044444. With x = [1, …, 6, blank], g = [.5, .5,
    −.5, −.5, .5, .5, .5], depth 2: root cut 4.5, blank right, gain ½[2.25/1.75 − 2.25/2.75] = 0.233766; its left
    child (no blanks) cuts 2.5, gain ½[1/1.5 + 1/1.5] = 0.666667, default_left False (the xgboost library agrees).
    """
    X, g, h = _X32(X), np.asarray(g, float), np.asarray(h, float)
    mono = np.zeros(X.shape[1]) if monotone is None else np.asarray(monotone, float)
    colmiss = np.isnan(X).any(0)                                   # items blank somewhere in these records
    cols = {k: [] for k in ("feature", "threshold", "left", "right", "default_left", "weight", "gain", "cover", "n", "depth")}
    stack = [(np.arange(len(g)), 0, -1, "left", -np.inf, np.inf)]
    while stack:
        idx, dep, parent, side, lo, hi = stack.pop()
        node = len(cols["n"])
        if parent >= 0:
            cols[side][parent] = node
        G, H = g[idx].sum(), h[idx].sum()
        for k, v in zip(cols, (-1, np.nan, -1, -1, True, _xgb_leaf(G, H, lam, lo, hi)[0], 0.0, H, len(idx), dep)):
            cols[k].append(v)
        s = None if dep >= max_depth or len(idx) < 2 else _xgb_split(X[idx], g[idx], h[idx], lam, gamma,
                                                                      min_child_weight, mono, lo, hi, colmiss)
        if s is None:
            continue
        j, t, gain, dl = s
        cols["feature"][node], cols["threshold"][node], cols["gain"][node], cols["default_left"][node] = j, t, gain, dl
        v = X[idx, j]
        mL = np.where(np.isnan(v), dl, v < t)
        GL, HL = g[idx[mL]].sum(), h[idx[mL]].sum()
        mid = (_xgb_leaf(GL, HL, lam, lo, hi)[0] + _xgb_leaf(G - GL, H - HL, lam, lo, hi)[0]) / 2
        bl, br = ((lo, min(hi, mid)), (max(lo, mid), hi)) if mono[j] > 0 else \
                 ((max(lo, mid), hi), (lo, min(hi, mid))) if mono[j] < 0 else ((lo, hi), (lo, hi))
        stack += [(idx[~mL], dep + 1, node, "right", *br), (idx[mL], dep + 1, node, "left", *bl)]
    out = {k: np.asarray(v) for k, v in cols.items()}
    for k in ("feature", "left", "right", "n", "depth"):
        out[k] = out[k].astype(np.int64)
    out["default_left"] = out["default_left"].astype(bool)
    out["threshold"], out["weight"] = out["threshold"].astype(float), out["weight"].astype(float)
    return out


def xgb_tree_apply(tree: dict, X) -> np.ndarray:
    """The leaf each patient ends in on an XGBoost tree, blanks following the node's learnt default direction.

    🗣️ Plain: answer the tree's questions for each patient; where the item asked about is blank, go the way the tree
    learnt for blanks.
    💻 Developer: all patients descend together, one level per pass: blank → default_left, else x < threshold → left.
    Items are compared in single precision, as the tree was grown. O(n·depth).
    🔬 Technical: q(x), the map from a patient to a leaf index (Chen and Guestrin 2016, eq. 1), with the default
    direction of Fig. 4 for missing entries.

    Hand-derived: the tree from xgb_tree_fit's example sends x = [0, 3, blank] to nodes [1, 2, 2].
    """
    X = _X32(X)
    node = np.zeros(len(X), np.int64)
    f, t, L, R, D = (tree[k] for k in ("feature", "threshold", "left", "right", "default_left"))
    while True:
        go = f[node] >= 0
        if not go.any():
            return node
        i = np.flatnonzero(go)
        nd = node[i]
        v = X[i, f[nd]]
        node[i] = np.where(np.where(np.isnan(v), D[nd], v < t[nd]), L[nd], R[nd])


def _log_loss(y, F) -> float:
    return float(np.mean(np.logaddexp(0, F) - y * F))


def xgb_fit(X, y, n_rounds: int = 100, lr: float = 0.3, max_depth: int = 3, lam: float = 1.0, gamma: float = 0.0,
            min_child_weight: float = 1.0, monotone=None, base_score: float | None = None, X_val=None, y_val=None,
            patience: int | None = None) -> dict:
    """XGBoost for a yes/no outcome (log loss): each round grows one regularised tree on the gradient and curvature of
    the current risks, shrinks it by the learning rate and adds it.

    🗣️ Plain: start every patient at the ward's overall rate. Each round, work out for every past patient how far and
    which way their risk is off and how sure the model already is, grow one small tree of questions that corrects
    that, with a brake on small groups (λ) and a fee per group (γ), and add a fraction (the learning rate) of its
    answer. With patients set aside, their log loss is checked after every round, so the best number of rounds can be
    read off.
    💻 Developer: F = logit(base_score) (default the share of y = 1); for m = 1..M: p = σ(F); g = p − y; h = p(1 − p);
    tree = xgb_tree_fit(X, g, h, …); F += lr·w[q(X)]. With X_val, val_loss[m] is the log loss after m rounds and
    best_round its first minimum; patience stops after that many rounds with no new minimum. Returns {"f0", "lr",
    "trees", "train_loss", "val_loss", "best_round", "rounds"}. O(M·depth·d·n log n); memory O(M·nodes + n).
    🔬 Technical: Chen and Guestrin (2016) §2: additive training ŷ⁽ᵗ⁾ = ŷ⁽ᵗ⁻¹⁾ + ηf_t with the second-order
    approximation of l(y, ŷ) = log(1 + e^ŷ) − yŷ, gᵢ = σ(ŷᵢ) − yᵢ, hᵢ = σ(ŷᵢ)(1 − σ(ŷᵢ)) (Newton boosting, Friedman,
    Hastie and Tibshirani 2000); λ = γ = min_child_weight = 0 leaves unpenalised Newton boosting. A monotone
    constraint per tree makes the sum monotone in that item.

    Hand-derived: x = [1, 2, 3, 4], y = [0, 0, 1, 1], lr 1, λ = 1, min_child_weight 0, depth 1, two rounds. F₀ = 0;
    round 1 cuts at 2.5 with weights ∓0.666667; then p = 0.339244 / 0.660756, h = 0.224158, and round 2 cuts at 2.5
    again with weights ∓0.678488/1.448316 = ∓0.468467, so F = ∓1.135133 and the risks are 0.243215 and 0.756785.
    """
    X, y = _X32(X), np.asarray(y, float)
    p0 = float(y.mean()) if base_score is None else float(base_score)
    f0 = math.log(p0 / (1 - p0))
    F = np.full(len(y), f0)
    out = {"f0": f0, "lr": float(lr), "trees": [], "train_loss": [_log_loss(y, F)], "val_loss": []}
    val = X_val is not None
    if val:
        Xv, yv = _X32(X_val), np.asarray(y_val, float)
        Fv = np.full(len(yv), f0)
        out["val_loss"].append(_log_loss(yv, Fv))
    best, wait = 0, 0
    for m in range(1, n_rounds + 1):
        p = 1 / (1 + np.exp(-F))
        t = xgb_tree_fit(X, p - y, p * (1 - p), max_depth, lam, gamma, min_child_weight, monotone)
        F = F + lr * t["weight"][xgb_tree_apply(t, X)]
        out["trees"].append(t)
        out["train_loss"].append(_log_loss(y, F))
        if val:
            Fv = Fv + lr * t["weight"][xgb_tree_apply(t, Xv)]
            out["val_loss"].append(_log_loss(yv, Fv))
            best, wait = (m, 0) if out["val_loss"][-1] < out["val_loss"][best] else (best, wait + 1)
            if patience is not None and wait >= patience:
                break
    out["rounds"] = len(out["trees"])
    out["best_round"] = best if val else out["rounds"]
    out["train_loss"], out["val_loss"] = np.asarray(out["train_loss"]), np.asarray(out["val_loss"])
    return out


def xgb_predict(model: dict, X, rounds=None, proba: bool = True) -> np.ndarray:
    """An XGBoost model's risks (or log-odds) after all its rounds, or after each round count listed.

    🗣️ Plain: the ward's starting rate, plus every round's shrunken correction, turned into a risk between 0 and 1.
    💻 Developer: F = f0 + Σ_{m ≤ M} lr·w_m[q_m(X)], one running sum; with rounds (any order, 0 allowed, counts beyond
    the model read the full model) returns (len(rounds), n), else n; proba=False returns the log-odds F.
    O(M·n·depth); memory O(len(rounds)·n).
    🔬 Technical: ŷ = σ(φ(x)), φ(x) = F₀ + η Σ_k f_k(x) (Chen and Guestrin 2016, eq. 1, with shrinkage), nested in
    the number of trees.

    Hand-derived: the model from xgb_fit's example gives x = 1 and x = 4 the risks 0.5, 0.339244, 0.243215 and 0.5,
    0.660756, 0.756785 after rounds 0, 1, 2; their log-odds after both are ∓1.135133.
    """
    X = _X32(X)
    want = None if rounds is None else [int(r) for r in rounds]
    stop = len(model["trees"]) if want is None else min(max(want), len(model["trees"]))
    F = np.full(len(X), model["f0"])
    snap = {0: F.copy()}
    for m, t in enumerate(model["trees"][:stop], start=1):
        F = F + model["lr"] * t["weight"][xgb_tree_apply(t, X)]
        if want is not None and m in want:
            snap[m] = F.copy()
    out = F if want is None else np.array([snap.get(min(r, stop), F) for r in want])
    return 1 / (1 + np.exp(-out)) if proba else out


def histogram_bins(x, max_bin: int = 255) -> tuple[np.ndarray, np.ndarray]:
    """Each patient's bin on one item, and the bins' upper edges: the item cut into at most max_bin ordered buckets.

    🗣️ Plain: instead of remembering every patient's exact blood pressure, put each patient in one of a fixed number of
    ordered buckets (say 120–125, 125–130 …). A later question can then only ask "bucket 7 or below?", so there are
    at most max_bin − 1 questions to try, however many patients there are.
    💻 Developer: v = unique(x); if len(v) ≤ max_bin, one bin per value, upper edges at the midpoints between
    consecutive values (+inf last); else edges = unique(quantile(x, k/max_bin)), k = 1 … max_bin − 1, +inf last.
    bins = searchsorted(edges, x, side='left'), so x ≤ edge goes in that bin. O(n log n) once per item; memory O(n).
    🔬 Technical: a monotone map b: ℝ → {0, …, B − 1}, B ≤ max_bin, fixed before boosting starts (Ke et al. 2017, Alg. 1).
    Every split "b(x) ≤ k" is a split "x ≤ edge_k", so the search space shrinks from (distinct values − 1) cuts to
    B − 1 per item and node; with one bin per distinct value nothing is lost. The equal-count edges used when values
    outnumber bins are in the spirit of LightGBM's binning, not its exact rule (which also balances distinct values).

    Hand-derived: x = [3, 1, 2, 2, 5], max_bin 255: values 1, 2, 3, 5 → bins [2, 0, 1, 1, 3], edges 1.5, 2.5, 4, inf.
    x = 1 … 8 with max_bin 4: quantile edges 2.75, 4.5, 6.25 → bins [0, 0, 1, 1, 2, 2, 3, 3].
    """
    x = np.asarray(x, float).ravel()
    v = np.unique(x)
    if len(v) <= max_bin:
        edges = np.r_[(v[:-1] + v[1:]) / 2, np.inf]
    else:
        edges = np.r_[np.unique(np.quantile(x, np.arange(1, max_bin) / max_bin)), np.inf]
    return np.searchsorted(edges, x, side="left"), edges


def histogram_split(bins, g, h, n_bins: int | None = None, lam: float = 0.0, min_hessian: float = 0.0) -> dict:
    """The best yes/no question on one binned item, found from per-bin sums of gradients and curvatures (the histogram).

    🗣️ Plain: for each bucket, add up how far its patients' current risks are from their outcomes (gradient) and how
    unsettled those risks are (curvature). Then walk along the buckets once: "this bucket and below" against "above"
    is scored by how much it would improve the fit. The best one is the question asked. The patients are read once to
    fill the buckets; after that only the buckets are scanned.
    💻 Developer: G_b = bincount(bins, g), H_b = bincount(bins, h), N_b = counts; prefix sums give G_L, H_L for
    "bin ≤ k goes left", k = 0 … B − 2; gain_k = G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ); a cut with an empty side
    or a side whose H is below min_hessian is NaN. Returns G, H, count, gains, best (k, −1 if none), gain, and the
    leaf weights −G_L/(H_L+λ), −G_R/(H_R+λ). O(n) to fill, O(B) to scan; memory O(B).
    🔬 Technical: the second-order loss change of a split (Chen and Guestrin 2016, eq. 7, without the ½ and without γ:
    LightGBM's scale; Ke et al. 2017, Alg. 1), maximised over the B − 1 bin boundaries instead of the n − 1 sorted
    positions. With one bin per distinct value the maximiser equals the exact greedy one. A child's histogram is its
    parent's minus its sibling's, so only the smaller child need be filled.

    Hand-derived: bins [0, 0, 1, 2], g [1, 1, −1, −1], h 1 each, λ = 0: G_b = 2, −1, −1; H_b = 2, 1, 1; G = 0. Cut
    after bin 0: 4/2 + 4/2 − 0 = 4; after bin 1: 1/3 + 1/1 = 1.3333. Best k = 0, gain 4, weights −1 and 1. With
    λ = 1: 4/3 + 4/3 = 2.6667 and 1/4 + 1/2 = 0.75; weights −2/3 and 2/3.
    """
    b, g, h = np.asarray(bins, int).ravel(), np.asarray(g, float).ravel(), np.asarray(h, float).ravel()
    B = int(b.max()) + 1 if n_bins is None else int(n_bins)
    G, H, N = np.bincount(b, g, B), np.bincount(b, h, B), np.bincount(b, minlength=B)
    GL, HL, NL = np.cumsum(G)[:-1], np.cumsum(H)[:-1], np.cumsum(N)[:-1]
    Gt, Ht, Nt = G.sum(), H.sum(), N.sum()
    ok = (NL > 0) & (NL < Nt) & (HL >= min_hessian) & (Ht - HL >= min_hessian) & (HL + lam > 0) & (Ht - HL + lam > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        gains = GL ** 2 / (HL + lam) + (Gt - GL) ** 2 / (Ht - HL + lam) - Gt ** 2 / (Ht + lam)
    gains = np.where(ok, gains, np.nan)
    best = int(np.nanargmax(gains)) if ok.any() else -1
    w = (-GL[best] / (HL[best] + lam), -(Gt - GL[best]) / (Ht - HL[best] + lam)) if best >= 0 else (np.nan, np.nan)
    return {"G": G, "H": H, "count": N, "gains": gains, "best": best,
            "gain": float(gains[best]) if best >= 0 else float("nan"), "weights": w}


def histogram_bins_sklearn(x, max_bins: int = 255) -> tuple[np.ndarray, np.ndarray]:
    """Each patient's bin on one item and the bin thresholds, by scikit-learn's HistGradientBoosting rule; a blank
    (NaN) gets a bin of its own.

    🗣️ Plain: put each patient in one of at most max_bins ordered buckets of the item. If the item takes few enough
    different values, every value gets its own bucket and nothing is lost; otherwise the buckets are cut so that each
    holds about the same number of past patients. A patient with nothing recorded goes in a separate "blank" bucket.
    💻 Developer: v = unique(present x); thresholds t = midpoints of consecutive v if len(v) ≤ max_bins, else
    unique(percentile(present x, linspace(0, 100, max_bins + 1)[1:-1], method="averaged_inverted_cdf")); bin =
    searchsorted(t, x, side="left") (bin i holds t[i−1] < x ≤ t[i]); blanks get bin max_bins, the index scikit-learn
    reserves for them. O(n log n) once per item; memory O(n). Matches HistGradientBoostingClassifier's
    _bin_mapper.transform for numeric items when n ≤ 200,000 (above that scikit-learn sets the thresholds on a
    random subsample of 200,000).
    🔬 Technical: a monotone map b: ℝ → {0, …, B − 1}, B = len(t) + 1 ≤ max_bins, fixed on the fitting data before
    boosting; every split "b(x) ≤ k" is the split "x ≤ t_k". With one bin per distinct value (len(v) ≤ max_bins) the
    candidate partitions of the fitting patients are those of exact greedy search; where values outnumber bins, the
    cuts are restricted to the equal-count thresholds. Unlike exact search, a threshold is fixed globally, so a node
    whose patients skip a value keeps the global midpoint rather than its own.

    Hand-derived: x = [3, 1, 2, 2, 5, blank], max_bins 255: values 1, 2, 3, 5 → thresholds 1.5, 2.5, 4 and bins
    [2, 0, 1, 1, 3, 255]. x = 1 … 8, max_bins 4: the averaged-inverted-CDF quartiles are 2.5, 4.5, 6.5 (8 × 0.25 = 2
    is a whole number, so the 2nd and 3rd values are averaged) → bins [0, 0, 1, 1, 2, 2, 3, 3]. x = [0, 0, 0, 0, 1, 2],
    max_bins 2: the median is 0 → one threshold, 0; bins [0, 0, 0, 0, 1, 1].
    """
    x = np.asarray(x, float).ravel()
    nan = np.isnan(x)
    v = np.unique(x[~nan])
    if len(v) <= 1:
        t = np.array([])
    elif len(v) <= max_bins:
        t = (v[:-1] + v[1:]) / 2
    else:
        t = np.unique(np.percentile(x[~nan], np.linspace(0, 100, max_bins + 1)[1:-1], method="averaged_inverted_cdf"))
    b = np.searchsorted(t, x, side="left")
    b[nan] = max_bins
    return b, t


def histogram_split_blanks(bins, g, h, blank=None, n_bins: int | None = None, lam: float = 0.0, min_leaf: int = 1,
                           min_hessian: float = 1e-3, seen_blanks: bool | None = None) -> dict:
    """The best yes/no question on one binned item when some patients' item is blank, by scikit-learn's
    HistGradientBoosting search: the blanks' sums are tried on the right, then on the left.

    🗣️ Plain: fill the buckets as usual, and keep the patients with nothing recorded in a bucket of their own. Walk
    along the buckets twice: once with the blank bucket joining the upper group, once joining the lower group; the
    question that improves the fit most wins, and with it the side blanks will take from then on. If no past patient
    had the item blank, nothing can be learnt: a later blank simply follows the larger group.
    💻 Developer: per-bin G_b, H_b, N_b over present patients; G_m, H_m, N_m over blanks. Blanks right: left = bins
    ≤ k, k = 0 … B − 2, plus k = B − 1 (every present value left, blanks alone right) when blanks were seen. Blanks
    left (only when seen): left = bins ≤ k plus the blanks, k = 0 … B − 2. gain = G_L²/(H_L+λ) + G_R²/(H_R+λ) −
    G²/(H+λ), kept only if each side has ≥ min_leaf patients and ≥ min_hessian curvature and gain > 0. The right scan
    is read upwards and the left scan downwards, and a later candidate wins only if strictly better (scikit-learn's
    order, so ties send blanks right). If blanks were never seen at fitting, blanks_left = (n_left > n_right).
    Returns G, H, count, blank sums, gains_right, gains_left (NaN where not allowed), best (k, −1 if none),
    blanks_left, gain, weights −G/(H+λ) of each side, n_left, n_right. O(n) to fill, O(B) to scan; memory O(B).
    🔬 Technical: the second-order loss change of eq. 7 of Chen and Guestrin (2016) without the ½ and γ,
    maximised over B − 1 bin boundaries and both default directions (their Alg. 3, on histograms). seen_blanks is
    whether the item was blank anywhere in the fitting data (default: anywhere in this call); at a node holding no
    blanks of an item blank elsewhere both scans tie and blanks default right. For an item never blank at fitting,
    scikit-learn sends a later blank to the child with more fitting patients (n_left > n_right → left): a rule of
    counts, not of outcome.

    Hand-derived: present bins [0, 0, 1, 2], g = [1, 1, −1, −1], one blank with g = 1, h = 1 each, λ = 0. G = 1,
    H = 5. Blanks right: k = 0 gives 4/2 + 1/3 − 1/5 = 2.1333, k = 1 gives 0.1333, k = 2 (blank alone right) 0.8;
    blanks left: k = 0 gives 9/3 + 4/2 − 0.2 = 4.8, k = 1 gives 1.8. Best: k = 0, blanks left, gain 4.8, weights −1
    and 1. With the blank's g = −1 instead: best k = 0, blanks right, gain 4.8. Never blank: bins [0, 0, 0, 1, 2],
    g = [1, 1, 1, −1, −1]: k = 0, gain 9/3 + 4/2 − 1/5 = 4.8, 3 patients left against 2, so a later blank goes left.
    """
    b = np.asarray(bins, int).ravel()
    g, h = np.asarray(g, float).ravel(), np.asarray(h, float).ravel()
    m = np.zeros(len(g), bool) if blank is None else np.asarray(blank, bool).ravel()
    B = int(b[~m].max()) + 1 if n_bins is None else int(n_bins)
    G, H, N = np.bincount(b[~m], g[~m], B), np.bincount(b[~m], h[~m], B), np.bincount(b[~m], minlength=B)
    Gm, Hm, Nm = float(g[m].sum()), float(h[m].sum()), int(m.sum())
    Gt, Ht, Nt = float(g.sum()), float(h.sum()), len(g)
    seen = Nm > 0 if seen_blanks is None else bool(seen_blanks)
    cG, cH, cN = np.cumsum(G), np.cumsum(H), np.cumsum(N)

    def gain(GL, HL, NL):
        GR, HR, NR = Gt - GL, Ht - HL, Nt - NL
        ok = (NL >= min_leaf) & (NR >= min_leaf) & (HL >= min_hessian) & (HR >= min_hessian)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - Gt ** 2 / (Ht + lam)
        return np.where(ok & (v > 0), v, np.nan)

    kr = B if seen else B - 1
    gr = gain(cG[:kr], cH[:kr], cN[:kr])
    gl = gain(cG[:B - 1] + Gm, cH[:B - 1] + Hm, cN[:B - 1] + Nm) if seen else np.full(B - 1, np.nan)
    best, left, top = -1, False, 0.0
    for k in range(len(gr)):                                       # blanks right, read upwards
        if gr[k] > top:
            best, left, top = k, False, gr[k]
    for k in range(len(gl) - 1, -1, -1):                           # blanks left, read downwards
        if gl[k] > top:
            best, left, top = k, True, gl[k]
    if best < 0:
        return {"G": G, "H": H, "count": N, "G_blank": Gm, "H_blank": Hm, "n_blank": Nm, "gains_right": gr,
                "gains_left": gl, "best": -1, "blanks_left": False, "gain": float("nan"), "weights": (np.nan, np.nan),
                "n_left": 0, "n_right": Nt}
    GL, HL, NL = cG[best] + (Gm if left else 0), cH[best] + (Hm if left else 0), int(cN[best]) + (Nm if left else 0)
    if not seen:
        left = NL > Nt - NL
    return {"G": G, "H": H, "count": N, "G_blank": Gm, "H_blank": Hm, "n_blank": Nm, "gains_right": gr,
            "gains_left": gl, "best": best, "blanks_left": bool(left), "gain": float(top),
            "weights": (-GL / (HL + lam), -(Gt - GL) / (Ht - HL + lam)), "n_left": NL, "n_right": Nt - NL}


def _logit(p, eps: float) -> np.ndarray:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def out_of_fold(X, y, learners: dict, k: int = 5, seed: int | None = 42) -> np.ndarray:
    """Every past patient's risk from every model, each fitted without that patient: the data a stack learns from.

    🗣️ Plain: split the past patients into k groups. For each group, fit every model on the other groups and score
    the group's patients. Every patient then has one risk per model from models that never saw them, so how those risks
    line up with what happened is how the models do on patients they have not met.
    💻 Developer: learners is {name: (fit, predict)} with fit(X, y) → model and predict(model, X) → risks; folds from
    evaluation.kfold_indices(n, k, seed) (seed None: unshuffled); returns (n, m), columns in the learners' order.
    k·m fits; memory O(n·m).
    🔬 Technical: Wolpert's (1992) level-one data, zᵢⱼ = f̂ⱼ⁽⁻ᵏ⁽ⁱ⁾⁾(xᵢ), with k(i) the fold holding i: model j fitted
    without fold k(i), so zᵢ does not depend on yᵢ given the other folds. A model of y on z then estimates how each
    member's risks relate to outcomes in patients it was not fitted on (Breiman 1996, stacked regressions).

    Hand-derived: x = 1..8, y = [0, 1, 0, 0, 1, 1, 0, 1], one learner that gives each side of 4.5 its fitted rate
    (n₁ + 1)/(n + 2), k = 4 unshuffled folds of two: the left side's rate without patients 0–1 is 1/4, without 2–3 is
    2/4; the right side's without 4–5 is 2/4, without 6–7 is 3/4: [0.25, 0.25, 0.5, 0.5, 0.5, 0.5, 0.75, 0.75].
    """
    from .evaluation import kfold_indices
    X, y = _X(X), np.asarray(y)
    Z = np.zeros((len(y), len(learners)))
    for tr, te in kfold_indices(len(y), k, seed):
        for j, (fit, predict) in enumerate(learners.values()):
            Z[te, j] = predict(fit(X[tr], y[tr]), X[te])
    return Z


def _combine(Z, y, eps: float) -> dict:
    from .statistics import logistic_newton
    m = logistic_newton(_logit(Z, eps), y)
    return {"beta": m["beta"], "se": m["se"], "converged": m["converged"]}


def stacking_fit(X, y, learners: dict, k: int = 5, seed: int | None = 42, eps: float = 1e-3,
                 level_one: str = "out-of-fold") -> dict:
    """A stack: several models' risks combined by a logistic regression fitted on their out-of-fold risks.

    🗣️ Plain: each model gives every past patient a risk from a version of it that never saw that patient
    (out_of_fold). A second, simple model (the combiner) then learns how much to trust each one: it weighs the models'
    risks, on the log-odds scale, so the combined risk best matches who was readmitted. Every model is then refitted on
    all past patients, and a new patient's risk is the combiner applied to their risks. With level_one="in-sample" the
    combiner learns from the risks the models give the very patients they were fitted on, the mistake stacking exists to
    avoid: a model that has memorised its patients looks perfect there and gets all the trust.
    💻 Developer: Z = out_of_fold(X, y, learners, k, seed) (or each full fit's own risks); β = statistics.
    logistic_newton(logit(clip(Z, eps, 1 − eps)), y); models = {name: fit(X, y)}. Returns {"names", "models",
    "predict", "beta", "se", "converged", "eps", "level_one"}; stacking_predict scores new patients. (k + 1)·m fits plus
    one Newton fit on (n, m + 1); memory O(n·m) plus the models.
    🔬 Technical: Wolpert (1992); Breiman (1996); ESL §8.8. Level-one data zᵢ as in out_of_fold; the combiner is
    P(y = 1 | z) = σ(β₀ + Σⱼ βⱼ logit zⱼ), maximum likelihood, unconstrained (weights may be negative, and need not sum to
    1). Fitted on in-sample risks, the combiner sees zⱼ = f̂ⱼ(xᵢ) with f̂ⱼ fitted on yᵢ itself, so it favours the member
    that fits its own sample best, not the one that predicts best; with separation the likelihood has no finite maximum
    and converged is False.

    Hand-derived: the out_of_fold example: the out-of-fold log-odds −ln 3, 0, ln 3 each hold a 1/2 readmitted share,
    so β = [0, 0] and every new patient gets 0.5. In-sample, the full fit gives the sides 2/6 and 4/6 (log-odds ∓ln 2)
    and the sides' shares are 1/4 and 3/4, so β = [0, ln 3/ln 2] = [0, 1.5849625] and x = 2 gets
    σ(1.5849625 · −ln 2) = σ(−ln 3) = 0.25.
    """
    X, y = _X(X), np.asarray(y)
    models = {name: fit(X, y) for name, (fit, _) in learners.items()}
    if level_one == "out-of-fold":
        Z = out_of_fold(X, y, learners, k, seed)
    elif level_one == "in-sample":
        Z = np.column_stack([learners[name][1](m, X) for name, m in models.items()])
    else:
        raise ValueError("level_one is 'out-of-fold' or 'in-sample'")
    return {"names": list(learners), "models": models, "predict": {n: p for n, (_, p) in learners.items()},
            **_combine(Z, y, eps), "eps": eps, "level_one": level_one, "Z": Z}


def blending_fit(X, y, learners: dict, holdout: float = 0.25, seed: int = 42, eps: float = 1e-3, idx=None) -> dict:
    """A blend: the models fitted on most of the past patients, the combiner on the rest.

    🗣️ Plain: set a share of the past patients aside (the hold-out). Fit every model on the others, score the
    set-aside patients with them, and fit the combiner on those risks and outcomes. Nothing is refitted: the models a new
    patient meets are the ones fitted without the hold-out, so the blend learns from fewer patients than a stack, but
    fits each model only once.
    💻 Developer: perm = default_rng(seed).permutation(n); hold = perm[:round(holdout·n)], fit = the rest (or
    idx = (fit, hold)); models = {name: fit(X[fit], y[fit])}; β as in stacking_fit on the hold-out's risks. Returns
    the same keys as stacking_fit (level_one "hold-out"), so stacking_predict scores it. m fits; memory O(n_hold·m).
    🔬 Technical: the hold-out risks zᵢ, i ∈ hold, do not depend on yᵢ, as in out_of_fold, but only |hold| patients
    inform β and only |fit| patients the members; stacking uses every patient for both at k + 1 times the fitting.

    Hand-derived: the out_of_fold example, fitted on patients 2 and 4 (x = 3, y = 0; x = 5, y = 1): the sides' rates
    are 1/3 and 2/3. The hold-out (0, 1, 3, 5, 6, 7) has readmitted shares 1/3 and 2/3 on the two sides, so
    β = [0, 1], and x = 2 gets 1/3.
    """
    X, y = _X(X), np.asarray(y)
    if idx is None:
        perm = np.random.default_rng(seed).permutation(len(y))
        cut = int(round(holdout * len(y)))
        fit_i, hold = perm[cut:], perm[:cut]
    else:
        fit_i, hold = (np.asarray(i, np.int64) for i in idx)
    models = {name: fit(X[fit_i], y[fit_i]) for name, (fit, _) in learners.items()}
    Z = np.column_stack([learners[name][1](m, X[hold]) for name, m in models.items()])
    return {"names": list(learners), "models": models, "predict": {n: p for n, (_, p) in learners.items()},
            **_combine(Z, y[hold], eps), "eps": eps, "level_one": "hold-out", "Z": Z, "hold": hold}


def stacking_predict(model: dict, X) -> dict:
    """A stack's or blend's risks for new patients, with each member's risk.

    🗣️ Plain: score the patient with every model, turn each risk into log-odds, weigh them with the combiner's
    weights, add its starting value and turn the total back into a risk.
    💻 Developer: P = [predict_j(model_j, X)] (m, n); risk = σ(β₀ + logit(clip(P, eps, 1 − eps))ᵀβ₁..ₘ); returns
    {"members": P, "risk": risk}. O(cost of the members' predictions + n·m).
    🔬 Technical: p̂(x) = σ(β₀ + Σⱼ βⱼ logit f̂ⱼ(x)), with f̂ⱼ the members fitted on all past patients (stack) or on the
    fitting part (blend).

    Hand-derived: the stacking_fit example: out-of-fold β = [0, 0] gives x = 2 and x = 7 (members 1/3, 2/3) 0.5 each;
    the in-sample β gives 0.25 and 0.75; the blending_fit example gives x = 2 1/3.
    """
    X = _X(X)
    P = np.array([model["predict"][n](model["models"][n], X) for n in model["names"]])
    z = model["beta"][0] + _logit(P, model["eps"]).T @ model["beta"][1:]
    return {"members": P, "risk": 1 / (1 + np.exp(-z))}


def isolation_c(n):
    """c(n): how many random cuts it takes, on average, to single out one patient among n — isolation forest's yardstick.

    🗣️ Plain: keep cutting a group of n patients at random until one stands alone; c(n) is about how many cuts that
    takes for a typical member of the group. A patient singled out in far fewer cuts than c(n) is unusual.
    💻 Developer: 0 for n ≤ 1, 1 for n = 2, else 2(ln(n − 1) + γ) − 2(n − 1)/n with γ = 0.5772156649 (Euler's
    constant); vectorised over n, as scikit-learn's _average_path_length. O(1) per n.
    🔬 Technical: c(n) = 2H(n − 1) − 2(n − 1)/n with the harmonic number H(i) ≈ ln i + γ (Liu, Ting and Zhou 2008,
    eq. 1). With H exact, c(n) = 2H(n) − 2: the mean depth of an unsuccessful search in a random binary search tree of
    n − 1 keys, whose n empty slots stand for the n records (c(2) = 1: one key, two slots at depth 1); it grows as 2 ln n.

    Hand-derived: c(1) = 0; c(2) = 1; c(3) = 2(ln 2 + γ) − 4/3 = 1.2074; c(4) = 2(ln 3 + γ) − 3/2 = 1.8517;
    c(256) = 2(ln 255 + γ) − 510/256 = 10.2448.
    """
    n = np.asarray(n, float)
    big = 2 * (np.log(np.maximum(n - 1, 1)) + np.euler_gamma) - 2 * (n - 1) / np.maximum(n, 1)
    out = np.where(n <= 1, 0.0, np.where(n <= 2, 1.0, big))
    return float(out) if out.ndim == 0 else out


def isolation_tree_fit(X, max_depth: int | None = None, seed: int = 42) -> dict:
    """One isolation tree: cut a random item at a random point, again and again, until every patient stands alone.

    🗣️ Plain: pick one recorded item at random (say length of stay) and a cut anywhere between the group's smallest and
    largest value; the patients fall into two smaller groups. Do the same inside each group, and keep going until each
    patient is alone or the tree reaches its depth limit. Nothing is learnt about any outcome: the cuts are random.
    💻 Developer: depth-first with a stack. At a node with 2 or more patients and depth below max_depth (default
    ⌈log₂ n⌉, as scikit-learn), draw one item uniformly from the items that vary in the node and a cut uniformly in
    [min, max) of that item; x ≤ cut goes left. Returns the flat layout of classification.tree_fit (feature −1 at a
    leaf, threshold, left, right, n, depth), so classification.tree_apply walks it. O(n log n) expected; memory O(n).
    🔬 Technical: iTree (Liu, Ting and Zhou 2008, Algorithm 2): a proper binary tree on a sample of ψ points, the
    attribute q and split p ~ U(min q, max q) drawn independently of the data's labels; growth stops at |X| ≤ 1, when
    no attribute varies, or at the height limit l = ⌈log₂ ψ⌉, the mean height of a random binary tree.

    Hand-derived: X = [[1], [2]]: the only item varies, the root's cut lies in [1, 2), so patient 1 goes left and 2
    right: feature [0, −1, −1], n [2, 1, 1], depth [0, 1, 1] (limit ⌈log₂ 2⌉ = 1). X = [[5, 1], [5, 3]]: only item 1
    varies, so the root cuts item 1. X = [[3], [3], [3]]: nothing varies, so the root is a leaf with n 3.
    """
    X = _X(X)
    n = len(X)
    L = int(math.ceil(math.log2(max(n, 2)))) if max_depth is None else int(max_depth)
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("feature", "threshold", "left", "right", "n", "depth")}
    stack = [(np.arange(n), 0, -1, "left")]
    while stack:
        idx, dep, parent, side = stack.pop()
        node = len(cols["n"])
        if parent >= 0:
            cols[side][parent] = node
        for k, v in zip(cols, (-1, float("nan"), -1, -1, len(idx), dep)):
            cols[k].append(v)
        if dep >= L or len(idx) < 2:
            continue
        Xn = X[idx]
        lo, hi = Xn.min(0), Xn.max(0)
        vary = np.flatnonzero(hi > lo)
        if not len(vary):
            continue
        j = int(rng.choice(vary))
        t = float(rng.uniform(lo[j], hi[j]))
        cols["feature"][node], cols["threshold"][node] = j, t
        m = Xn[:, j] <= t
        stack += [(idx[~m], dep + 1, node, "right"), (idx[m], dep + 1, node, "left")]
    return {k: np.asarray(v, float if k == "threshold" else np.int64) for k, v in cols.items()}


def isolation_forest_fit(X, n_trees: int = 100, sample_size: int = 256, max_depth: int | None = None,
                         seed: int = 42) -> dict:
    """An isolation forest: many isolation trees, each grown on a small random sample of the patients.

    🗣️ Plain: draw a small sample of past patients (256 by default), grow one isolation tree on it, and repeat, say
    100 times. Each tree is a different set of random cuts; the forest remembers how quickly each part of the data
    could be cut off.
    💻 Developer: ψ = min(sample_size, n); tree b is isolation_tree_fit on ψ patients drawn without replacement
    (default_rng(seed)), with its own seed from default_rng([seed, 1]) and depth limit ⌈log₂ ψ⌉ unless max_depth is
    given. Returns {"trees", "idx", "psi", "max_depth", "c": isolation_c(ψ)}. O(t·ψ log ψ) time, O(t·ψ) memory,
    whatever n is.
    🔬 Technical: iForest (Liu, Ting and Zhou 2008, Algorithm 1): t iTrees on sub-samples of size ψ drawn without
    replacement. Small ψ is deliberate: it thins out clustered anomalies (masking) and normal points near them
    (swamping), and the expected path length converges as t grows.

    Hand-derived: X = [[0], [1], …, [7]], sample_size 4, 3 trees: idx has shape (3, 4) with 4 different patients in
    each row; every root holds n 4; the depth limit is ⌈log₂ 4⌉ = 2; c = c(4) = 1.8517.
    """
    X = _X(X)
    n = len(X)
    psi = min(int(sample_size), n)
    rng = np.random.default_rng(seed)
    idx = np.array([rng.choice(n, psi, replace=False) for _ in range(n_trees)])
    seeds = np.random.default_rng([seed, 1]).integers(0, 2 ** 31 - 1, n_trees)
    L = int(math.ceil(math.log2(max(psi, 2)))) if max_depth is None else int(max_depth)
    trees = [isolation_tree_fit(X[i], L, int(s)) for i, s in zip(idx, seeds)]
    return {"trees": trees, "idx": idx, "psi": psi, "max_depth": L, "c": isolation_c(psi)}


def isolation_path_length(model: dict, X, n_trees: int | None = None) -> np.ndarray:
    """Each tree's path length for each patient: how many cuts it took to reach the patient's final group.

    🗣️ Plain: drop a patient's record down each tree, answering the random cuts, and count the cuts until the record
    lands in a final group. If that group still held several past patients (the tree stopped at its depth limit),
    add the c(n) cuts it would have taken to separate them.
    💻 Developer: for each of the first n_trees trees, leaf = classification.tree_apply(tree, X); h = depth[leaf] +
    isolation_c(n[leaf]). Returns a (B, m) array. O(B·m·depth).
    🔬 Technical: h(x) = e + c(T.size), e the number of edges from the root to the external node x ends in and T.size
    the training points there (Liu, Ting and Zhou 2008, Algorithm 3); E[h(x)] is the mean over trees.

    Hand-derived: trees grown on [[1], [2]] give x = 0, 1.5 and 3 path length 1 (a one-patient leaf at depth 1);
    trees grown on [[0], [1], [10]] with max_depth 0 give every x 0 + c(3) = 1.2074.
    """
    X = _X(X)
    out = []
    for t in model["trees"][:n_trees]:
        leaf = tree_apply(t, X)
        out.append(t["depth"][leaf] + isolation_c(t["n"][leaf]))
    return np.array(out, float)


def isolation_score(model: dict, X, n_trees: int | None = None) -> np.ndarray:
    """The isolation forest's anomaly score: near 1 for patients cut off in few cuts, near or below 0.5 for the rest.

    🗣️ Plain: average a patient's path length over the trees and compare it with c(ψ), the cuts a typical member of
    a sample needs. A record singled out in very few cuts scores close to 1; one that needs about the typical number
    scores 0.5; one buried deep in the crowd scores below 0.5.
    💻 Developer: 2 ** (−isolation_path_length(model, X, n_trees).mean(0) / model["c"]). O(B·m·depth).
    🔬 Technical: s(x, ψ) = 2^(−E[h(x)]/c(ψ)) (Liu, Ting and Zhou 2008, eq. 2): s → 1 as E[h] → 0, s = 0.5 when
    E[h] = c(ψ), s → 0 as E[h] → ψ − 1; a monotone transform of E[h], so it ranks patients exactly as E[h] does.

    Hand-derived: the forest grown on [[1], [2]] (ψ 2, c(2) = 1) gives every x E[h] = 1, so s = 2^(−1) = 0.5; with
    max_depth 0 on [[0], [1], [10]], E[h] = c(3) = c(ψ), so s = 0.5 again.
    """
    return 2.0 ** (-isolation_path_length(model, X, n_trees).mean(0) / model["c"])


def rotation_matrix(X, y, subset_size: int = 3, keep: float = 0.75, seed: int = 42) -> np.ndarray:
    """One rotation forest rotation: the items split into random groups, each group turned to its own principal axes.

    🗣️ Plain: shuffle the recorded items and deal them into small groups (3 by default). For each group, take a
    random three quarters of the patients (from one or both outcome groups, chosen at random) and find the directions
    in which that group's items spread most: principal components, new items that are weighted sums of the old. The
    new items replace the old ones; nothing is thrown away.
    💻 Developer: perm = rng.permutation(d); groups = perm in chunks of subset_size. For each group: classes kept, each
    with chance ½, redrawn until at least one; rows = those patients; draw round(keep·len(rows)) of them with
    replacement; V = eigenvectors of their covariance (numpy.linalg.eigh), largest variance first; R[g, g] = V.
    Returns R (d × d), with X @ R the rotated items. O(d·n + d·s²) for groups of s; memory O(d²).
    🔬 Technical: Rodríguez, Kuncheva and Alonso (2006), Algorithm 1: R = Π·blockdiag(A₁, …, A_K)·Πᵀ, A_k the PCA
    loadings of a bootstrap of 75% of the patients of a random non-empty subset of classes on items F_k; every block
    is orthogonal, so RᵀR = I and the rotation keeps all the variance and every distance between patients.

    Hand-derived: X = [[0, 0], [1, 1], …, [7, 7]] (two items on one line), y all 0, subset_size 2: the sample's main
    axis is (1, 1)/√2, so every entry of R is ±1/√2 and RᵀR = I. With subset_size 1 every group is one item and R is
    diagonal with entries ±1.
    """
    X, y = _X(X), np.asarray(y)
    n, d = X.shape
    rng = np.random.default_rng(seed)
    perm, classes, R = rng.permutation(d), np.unique(y), np.zeros((d, d))
    for g in (perm[k:k + subset_size] for k in range(0, d, subset_size)):
        pick = classes[rng.random(len(classes)) < 0.5]
        while not len(pick):
            pick = classes[rng.random(len(classes)) < 0.5]
        rows = np.flatnonzero(np.isin(y, pick))
        draw = rows[rng.integers(0, len(rows), max(2, int(round(keep * len(rows)))))]
        C = np.atleast_2d(np.cov(X[np.ix_(draw, g)], rowvar=False))
        R[np.ix_(g, g)] = np.linalg.eigh(C)[1][:, ::-1]
    return R


def rotation_forest_fit(X, y, n_trees: int = 100, subset_size: int = 3, keep: float = 0.75, min_leaf: int = 1,
                        max_depth: int | None = None, scale: bool = True, seed: int = 42) -> dict:
    """A rotation forest: every tree sees all the patients, but through its own rotation of the items.

    🗣️ Plain: a random forest makes its trees differ by giving each a different resample of patients and only a few
    items per question; every question still cuts one item at a time. A rotation forest gives every tree all the past
    patients and all the items, but first turns the items into weighted sums (rotation_matrix), different for each
    tree. A single question about a weighted sum, such as "age and severity together above a line", can then follow a
    boundary that cuts across items, which one-item questions can only follow as a staircase.
    💻 Developer: if scale, items are standardised (training mean and SD; a choice made here). For tree b:
    R_b = rotation_matrix(Z, y, subset_size, keep), then forest_tree_fit(Z @ R_b, y, max_features=None, min_leaf,
    max_depth): a CART tree with every item on offer at every node, on every patient, no resample. Returns
    {"trees", "rotations", "mean", "sd"}. O(B·(d·n + d² n + tree)) time; memory O(B·(nodes + d²)).
    🔬 Technical: Rodríguez, Kuncheva and Alonso (2006): D_b trained on (X R_b, Y), R_b block-diagonal PCA loadings
    (rotation_matrix); diversity comes from the random partition of items, the class subsets and the bootstraps, and
    accuracy from keeping every principal component and every patient. The published base learner is a C4.5 tree; a
    Gini CART tree is used here.

    Hand-derived: X = [[0, 0], [1, 1], [2, 2], [3, 3]], y = [0, 0, 1, 1], one tree, subset_size 2: the standardised
    items are equal, the rotation carries them into one item (the other is a constant or a multiple of it), and the
    tree splits once into two pure leaves: n [4, 2, 2].
    """
    X, y = _X(X), np.asarray(y).astype(np.int64)
    d = X.shape[1]
    sd = X.std(0)
    mu, sd = (X.mean(0), np.where(sd > 0, sd, 1.0)) if scale else (np.zeros(d), np.ones(d))
    Z = (X - mu) / sd
    seeds = np.random.default_rng(seed).integers(0, 2 ** 31 - 1, (n_trees, 2))
    Rs = [rotation_matrix(Z, y, subset_size, keep, int(a)) for a, _ in seeds]
    trees = [forest_tree_fit(Z @ R, y, None, min_leaf, max_depth, seed=int(b)) for R, (_, b) in zip(Rs, seeds)]
    return {"trees": trees, "rotations": Rs, "mean": mu, "sd": sd}


def rotation_forest_predict_proba(model: dict, X, n_trees: int | None = None) -> np.ndarray:
    """The rotation forest's risk for each patient: the trees' shares with the outcome in the patient's leaf, averaged.

    🗣️ Plain: put the new patient's items through each tree's own rotation, ask that tree, and average the answers.
    💻 Developer: Z = (X − mean)/sd; for each of the first n_trees trees, leaf = classification.tree_apply(tree,
    Z @ R_b); risk = mean over trees of n1[leaf]/n[leaf]. O(B·m·(d² + depth)).
    🔬 Technical: p̂(x) = (1/B) Σ_b n₁(t_b(x R_b))/n(t_b(x R_b)), the average of the trees' class proportions
    (Rodríguez, Kuncheva and Alonso 2006 average the classifiers' confidences); not calibrated in general.

    Hand-derived: the rotation_forest_fit example gives its own patients [0, 0, 1, 1], x = [0.5, 0.5] 0 and
    x = [2.5, 2.5] 1.
    """
    Z = (_X(X) - model["mean"]) / model["sd"]
    out = []
    for t, R in list(zip(model["trees"], model["rotations"]))[:n_trees]:
        leaf = tree_apply(t, Z @ R)
        out.append(t["n1"][leaf] / t["n"][leaf])
    return np.mean(out, 0)
