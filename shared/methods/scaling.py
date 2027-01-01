"""shared.methods.scaling — feature scaling from scratch (module 03, Feature Scaling, 01): standardisation (mean and
SD), min-max normalisation (minimum and range) and robust scaling (median and interquartile range), each fitted on one
set of patients and applied to another; each measurement's share of the squared distance to a patient's nearest
neighbours, which is what scaling changes for a distance-based model; and scale-then-fit pipelines that fit the scaler
either on the training patients only or, leakily, on every patient before cross-validation.

A scaler is the pair (centre, spread), one number per column: z = (x − centre)/spread. A model is anything with
fit(X, y) and either decision_function(X) or predict_proba(X) (scikit-learn's interface); its score for a patient is the
decision value if the model has one, else the predicted probability of the condition.
"""
from __future__ import annotations

import numpy as np

__all__ = ["fit_scaler", "transform", "neighbour_share", "fit_and_score", "oof_scores"]

KINDS = ("standard", "minmax", "robust")


def _X(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X.reshape(-1, 1) if X.ndim == 1 else X


def fit_scaler(X, kind: str = "standard") -> tuple[np.ndarray, np.ndarray]:
    """The centre and spread of each column, by one of three rules; a column with no spread gets a spread of 1.

    🗣️ Plain: three ways to put measurements on a common ruler. Standardisation: how many standard deviations (SD, the
    typical distance from the average) a patient sits from the average. Min-max: where the patient sits between the
    lowest and highest value seen, 0 to 1. Robust: how many middle-half widths (the interquartile range, IQR, the
    distance between the value a quarter of patients are below and the value three quarters are below) a patient sits
    from the middle patient (the median).
    💻 Developer: standard: (X.mean(0), X.std(0)) (divisor n, as scikit-learn's StandardScaler); minmax: (X.min(0),
    X.max(0) − X.min(0)); robust: (median, q75 − q25) with np.percentile's linear interpolation (as RobustScaler).
    spread = 1 where it is 0. O(n·d) time, O(n·d) memory for the robust rule's sort.
    🔬 Technical: (c_j, s_j) = (x̄_j, σ̂_j), (min_i x_ij, max_i x_ij − min_i x_ij) or (Q₂, Q₃ − Q₁) of column j. All three
    are location–scale equivariant: for x' = a·x + b with a > 0, c' = a·c + b and s' = a·s, so (x' − c')/s' = (x − c)/s.
    Breakdown points (the share of values that can be moved arbitrarily far before the statistic is): mean, SD, min,
    max 1/n; median 1/2; IQR 1/4.

    Hand-derived: X = [1, 2, 3, 10]: standard → mean 4, SD √12.5 = 3.5355; minmax → (1, 9); robust → median 2.5,
    q25 = 1 + 0.75·1 = 1.75, q75 = 3 + 0.25·7 = 4.75, IQR 3. A constant column [5, 5] → spread 1.
    """
    X = _X(X)
    if kind == "standard":
        c, s = X.mean(0), X.std(0)
    elif kind == "minmax":
        c, s = X.min(0), X.max(0) - X.min(0)
    elif kind == "robust":
        q1, c, q3 = np.percentile(X, [25, 50, 75], axis=0)
        s = q3 - q1
    else:
        raise ValueError(f"kind must be one of {KINDS}")
    return c, np.where(s > 0, s, 1.0)


def transform(X, centre, spread) -> np.ndarray:
    """Apply a fitted scaler: subtract each column's centre and divide by its spread.

    🗣️ Plain: re-read every patient's measurements on the ruler set by the patients the scaler was fitted on. New
    patients are read on the old ruler; the ruler is not refitted to them.
    💻 Developer: (X − centre)/spread, broadcast over rows; O(n·d).
    🔬 Technical: z_ij = (x_ij − c_j)/s_j, a per-column affine map with positive slope, so it keeps every column's order
    (a tree's splits are unchanged) and changes Euclidean distances between patients.

    Hand-derived: transform([[10]], [4], [3]) = [[2]]; transform([[1, 10]], [1, 0], [1, 5]) = [[0, 2]].
    """
    return (_X(X) - np.asarray(centre, float)) / np.asarray(spread, float)


def neighbour_share(X_train, X_query, k: int, chunk: int = 512) -> np.ndarray:
    """Each column's share of the squared Euclidean distance from query patients to their k nearest training patients.

    🗣️ Plain: when a nearest-neighbour model looks for the patients most like this one, how much of "how different"
    comes from each measurement. A share near 1 means one measurement alone decides who counts as similar.
    💻 Developer: squared distances by ‖a‖² + ‖b‖² − 2a·b in chunks of queries, the k smallest per query by
    argpartition, then Σ over queries and neighbours of (x_qj − x_ij)² per column j, divided by the total.
    O(n_query·n_train·d) time, O(chunk·n_train + n_query·k·d) memory. Ties at the k-th distance are broken arbitrarily.
    🔬 Technical: share_j = Σ_q Σ_{i∈N_k(q)} (x_qj − x_ij)² / Σ_q Σ_{i∈N_k(q)} ‖x_q − x_i‖², with N_k(q) the k nearest
    training patients to q. Over all pairs, rather than nearest ones, E(X_j − X'_j)² = 2·Var X_j, so the global share is
    Var X_j/Σ Var; among near neighbours it is smaller for a column the search has already matched closely.

    Hand-derived: train [[0, 0], [3, 0], [0, 1]], query [[1, 0]]: squared distances 1, 4, 2; k = 1 picks (0, 0) →
    shares [1, 0]; k = 2 picks (0, 0) and (0, 1): column 0 gives 1 + 1 = 2, column 1 gives 0 + 1 = 1 → [2/3, 1/3].
    """
    A, Q = _X(X_train), _X(X_query)
    num, a2 = np.zeros(A.shape[1]), (A ** 2).sum(1)
    for lo in range(0, len(Q), chunk):
        q = Q[lo:lo + chunk]
        d2 = (q ** 2).sum(1)[:, None] + a2[None, :] - 2 * q @ A.T
        nn = np.argpartition(d2, k - 1, axis=1)[:, :k]
        num += ((q[:, None, :] - A[nn]) ** 2).sum((0, 1))
    return num / num.sum()


def _score(model, X) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), float)
    return np.asarray(model.predict_proba(X), float)[:, 1]


def fit_and_score(make_model, X_train, y_train, X_new, kind: str | None = "standard") -> np.ndarray:
    """Fit the scaler on the training patients, fit the model on them scaled, and score new patients on that scale.

    🗣️ Plain: set the ruler from the patients the model learns from, teach the model on that ruler, then measure each
    new patient with the same ruler before asking the model about them. kind=None skips the ruler (raw units).
    💻 Developer: c, s = fit_scaler(X_train, kind); m = make_model().fit(transform(X_train, c, s), y_train);
    return m.decision_function(transform(X_new, c, s)) if the model has one, else m.predict_proba(...)[:, 1].
    O(n·d) for the scaler plus the model's own cost.
    🔬 Technical: ŝ(x) = f̂((x − ĉ)/ŝ_x), with (ĉ, ŝ_x) and f̂ functions of the training sample only, so a new patient's
    score does not depend on any other new patient.

    Hand-derived: a model that scores a patient by its first scaled column, trained on [[0], [2]] (mean 1, SD 1):
    new patient [4] scores (4 − 1)/1 = 3 standardised; minmax (0, 2) gives 2; kind=None gives 4.
    """
    Xtr, Xnew = _X(X_train), _X(X_new)
    c, s = fit_scaler(Xtr, kind) if kind else (0.0, 1.0)
    m = make_model().fit(transform(Xtr, c, s), np.asarray(y_train))
    return _score(m, transform(Xnew, c, s))


def oof_scores(make_model, X, y, folds, kind: str = "standard", leaky: bool | str = False) -> np.ndarray:
    """Out-of-fold scores from cross-validation, the scaler fitted inside each fold (clean) or on every patient (leaky);
    leaky="centre" or "spread" leaks that half of the scaler only.

    🗣️ Plain: to estimate how well a model ranks patients it has not seen, hide one group, learn from the rest, score
    the hidden group, and repeat until every patient has been hidden once. Clean: the ruler is set from the patients
    the model learns from each time. Leaky: the ruler is set once from every patient, the hidden ones included. A ruler
    has a zero and a unit; either can be set from every patient while the other is not, to see which one a model notices.
    💻 Developer: for (train, test) in folds: (c, s) = fit_scaler(X[train]) clean, or fit_scaler(X) if leaky is True;
    "centre" takes c from fit_scaler(X) and s from fit_scaler(X[train]), "spread" the reverse; out[test] = score of
    make_model().fit(transform(X[train]), y[train]) on transform(X[test]). Every patient must be in exactly one test
    fold. O(folds × fit cost).
    🔬 Technical: clean CV estimates the error of the procedure "scale on n(K−1)/K patients, then fit"; the leaky
    version lets each held-out x enter (ĉ, ŝ), so its score is a function of itself through the scaler. The scaler uses
    no labels; with K folds, ĉ_leaky − ĉ_fold = (x̄_test − x̄_train)/K, of order σ/√n. A model that reads only
    differences between patients (Euclidean nearest neighbours, an RBF kernel of fixed width) never sees c, since
    (x − c)/s − (x' − c)/s = (x − x')/s: for it "centre" equals clean and "spread" equals leaky, up to rounding.

    Hand-derived: X = [0, 2, 4, 10], folds ({0, 1} | {2, 3}) and ({2, 3} | {0, 1}), a model scoring by its first scaled
    column: clean → fold 1 fits (1, 1) so [4, 10] → [3, 9]; fold 2 fits (7, 3) so [0, 2] → [−7/3, −5/3]. Leaky → (4, √14)
    for all → [−4, −2, 0, 6]/√14 = [−1.0690, −0.5345, 0, 1.6036]. "centre" → (4, 1) and (4, 3) → [−4/3, −2/3, 0, 6];
    "spread" → (1, √14) and (7, √14) → [−7, −5, 3, 9]/√14 = [−1.8708, −1.3363, 0.8018, 2.4054].
    """
    if leaky not in (False, True, "centre", "spread"):
        raise ValueError('leaky must be True, False, "centre" or "spread"')
    X, y = _X(X), np.asarray(y)
    out = np.full(len(y), np.nan)
    c_all, s_all = fit_scaler(X, kind)
    for tr, te in folds:
        c, s = fit_scaler(X[tr], kind)
        c = c_all if leaky in (True, "centre") else c
        s = s_all if leaky in (True, "spread") else s
        m = make_model().fit(transform(X[tr], c, s), y[tr])
        out[te] = _score(m, transform(X[te], c, s))
    if np.isnan(out).any():
        raise ValueError("every patient must be in exactly one test fold")
    return out
