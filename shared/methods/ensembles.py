"""shared.methods.ensembles — bootstrap, regression trees, bagging, voting, stumps, AdaBoost and gradient boosting from
scratch (module 06). Stumps here are one-split trees: (feature, threshold, left value, right value). Regression trees use
the flat layout of classification.tree_fit, so classification.tree_apply walks them."""
from __future__ import annotations

import math

import numpy as np

from .classification import tree_apply

__all__ = ["bootstrap_sample", "regression_tree_fit", "regression_tree_predict", "bagging_fit", "bagging_predict",
           "oob_predict", "majority_vote", "soft_vote", "fit_stump", "stump_predict", "adaboost_step",
           "adaboost", "adaboost_predict", "gradient_boost", "gradient_boost_predict"]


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
