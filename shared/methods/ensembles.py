"""shared.methods.ensembles — bootstrap, voting, stumps, AdaBoost and gradient boosting from scratch (module 06).
Stumps here are one-split trees: (feature, threshold, left value, right value)."""
from __future__ import annotations

import math

import numpy as np

__all__ = ["bootstrap_sample", "majority_vote", "soft_vote", "fit_stump", "stump_predict", "adaboost_step",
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
