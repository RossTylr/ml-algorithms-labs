"""shared.methods.serving — training–serving skew: the input transform a model is trained with, the ways a live system
computes it differently, and two checks that look for the difference (module 31, 31.08.01).

A model is trained on inputs made by a transform whose constants were fitted once, on the training patients (`fit_scaler`,
then `scale` with those constants). Serving must apply the same transform with the same constants. A classic skew is to
refit the constants on whatever the live system holds at the moment of scoring, one request or one day's batch
(`refit_scale`). Two checks look for skew: `parity_check` sets the inputs the live system logged for each patient beside
the inputs the training pipeline makes from the same patient's record, patient by patient; `ks_check` compares the
distribution of the logged inputs with the training inputs, input by input, without pairing patients.

Conventions. X is (n, d), one row per patient, one column per input, before any intercept column. A scaler is a dict
{"mean", "sd"} of (d,) arrays. Weights, where given, are the model's slopes, (d,), without the intercept."""
from __future__ import annotations

import numpy as np

from .probability import ks_two_sample

__all__ = ["fit_scaler", "scale", "refit_scale", "parity_check", "ks_check"]


def fit_scaler(X) -> dict:
    """Each input's mean and standard deviation over the patients given: the constants a z-score transform is fitted with.

    🗣️ Plain: before training, every input is put on a common scale, "how many usual spreads above or below the average
    patient". The average and the usual spread are worked out once, on the training patients, and written down; the live
    system must use those written-down numbers. An input that takes one value among the patients given has no spread, and is
    then divided by 1, so it becomes 0.
    💻 Developer: mean = X.mean(0); sd = X.std(0) (ddof 0); a column whose largest and smallest values are equal gets mean =
    that value and sd = 1 (scikit-learn's StandardScaler also divides such a column by 1), so rounding cannot leave a tiny sd.
    Returns {"mean", "sd"}; O(n·d) time, O(d) memory.
    🔬 Technical: μ̂_j = n⁻¹Σᵢ x_ij, σ̂_j = (n⁻¹Σᵢ (x_ij − μ̂_j)²)^½; when x_1j = … = x_nj, (μ̂_j, σ̂_j) := (x_1j, 1). Fitted on one
    row, every column is constant, so the transform it defines sends that row to 0 exactly.

    Hand-derived: fit_scaler([[1, 5], [3, 5]]) → mean [2, 5], sd [1, 1] (the second input is constant: sd 1);
    fit_scaler([[0.1], [0.1], [0.1]]) → mean [0.1], sd [1], so scale gives [[0], [0], [0]] exactly.
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    const = X.max(0) == X.min(0)
    return {"mean": np.where(const, X[0], X.mean(0)), "sd": np.where(const, 1.0, X.std(0))}


def scale(X, scaler: dict) -> np.ndarray:
    """z-scores with constants fitted elsewhere: the transform the model was trained with, applied to any patients.

    🗣️ Plain: take each input, subtract the training patients' average and divide by their usual spread. A patient scored
    this way gets the same numbers whether they are scored alone, in a batch, or in training.
    💻 Developer: (X − scaler["mean"]) / scaler["sd"]; O(n·d). Row i depends only on row i and the constants.
    🔬 Technical: T(x) = (x − μ̂)/σ̂ elementwise, with (μ̂, σ̂) fixed: a per-patient map, so T(x_i) does not depend on which
    other patients are scored with x_i.

    Hand-derived: scale([[4, 5]], {"mean": [2, 5], "sd": [1, 1]}) = [[2, 0]].
    """
    X = np.asarray(X, float)
    return (X - np.asarray(scaler["mean"], float)) / np.asarray(scaler["sd"], float)


def refit_scale(X, batch) -> np.ndarray:
    """The skew: z-scores whose constants are refitted on each batch of live patients, not taken from training.

    🗣️ Plain: what happens when the live system works out the average and spread again from the patients it is scoring at
    that moment. A patient is then compared with that day's patients, not with the training patients: on a day of very
    ill patients, a very ill patient looks average. Scored alone, every input equals its own average, so every patient
    gets the same numbers (all 0) and the same risk.
    💻 Developer: group the rows by batch (one stable sort, O(n log n)); for each batch's rows, out[rows] = scale(X[rows],
    fit_scaler(X[rows])): O(n·d) in all, plus one small call per batch. batch is any array of labels (a day, a request number).
    🔬 Technical: T_s(x_i) = (x_i − μ̂_{b(i)})/σ̂_{b(i)} with (μ̂_b, σ̂_b) fitted on batch b; T_s(x_i) − T(x_i) depends on the
    other patients in i's batch, and for |b| = 1 it is −T(x_i).

    Hand-derived: refit_scale([[1], [3], [10]], [0, 0, 1]) = [[−1], [1], [0]] (batch 0: mean 2, sd 1; batch 1 alone).
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    _, inv, counts = np.unique(np.asarray(batch), return_inverse=True, return_counts=True)
    order = np.argsort(inv.ravel(), kind="stable")             # rows grouped by batch, each batch in its original order
    out = np.empty_like(X)
    for rows in np.split(order, np.cumsum(counts)[:-1]):
        out[rows] = scale(X[rows], fit_scaler(X[rows]))
    return out


def parity_check(logged, recomputed, tol: float = 1e-9, weights=None) -> dict:
    """Patient by patient, do the inputs the live system logged equal the inputs the training pipeline makes from the same
    record? And, given the model's weights, how far apart are the two log-odds?

    🗣️ Plain: for each patient scored live, keep a copy of exactly what the model was given. Later, run the same
    patient's record through the code that made the training data and set the two copies side by side, number by number.
    Any difference means the live system computes the inputs differently from training (skew), whatever the patients are
    like; the weights turn each difference into how far that patient's score moved.
    💻 Developer: diff = logged − recomputed (n, d); mismatch = (|diff| > tol).any(1). Returns {"mismatch" (n,) bool,
    "share" float, "by_feature" (d,) share of patients differing on each input, "max_abs" (d,), "first" index of the
    first mismatched row in log order or −1, "gap" (n,) = diff @ weights or None}. O(n·d).
    🔬 Technical: a per-patient test of T_s(x_i) = T_t(x_i) on the record both read. If a share s of patients have
    T_s ≠ T_t, m logged patients contain a mismatch with probability 1 − (1 − s)^m. The check is blind to an error in the
    record itself, which both transforms read alike, and a mismatch it finds says nothing about harm until weighted:
    gap_i = βᵀ(T_s(x_i) − T_t(x_i)) is the change in patient i's log-odds.

    Hand-derived: logged [[0, 1], [2, 3]], recomputed [[0, 1], [2, 3.5]], weights [1, 2] → mismatch [False, True],
    share 0.5, by_feature [0, 0.5], max_abs [0, 0.5], first 1, gap [0, −1].
    """
    L, R = np.asarray(logged, float), np.asarray(recomputed, float)
    L, R = (L[:, None] if L.ndim == 1 else L), (R[:, None] if R.ndim == 1 else R)
    if L.shape != R.shape:
        raise ValueError("logged and recomputed must have the same shape")
    diff = L - R
    off = np.abs(diff) > tol
    mismatch = off.any(1)
    hit = np.flatnonzero(mismatch)
    return {"mismatch": mismatch, "share": float(mismatch.mean()), "by_feature": off.mean(0), "max_abs": np.abs(diff).max(0),
            "first": int(hit[0]) if hit.size else -1, "gap": None if weights is None else diff @ np.asarray(weights, float)}


def ks_check(reference, live, alpha: float = 0.01) -> dict:
    """Input by input, is the distribution of the logged live inputs far from the training inputs? Patients are not paired.

    🗣️ Plain: line up the training patients by one input, and the week's live patients by the same input, and find where
    the two shares "at or below this value" differ most (the Kolmogorov–Smirnov distance, 0 for identical spreads, 1 for no
    overlap). The check rings if any input's distance passes a line set so that, for a continuous input with nothing
    changed, it would be passed about once in a hundred weeks.
    💻 Developer: for each column j: D_j = probability.ks_two_sample(live[:, j], reference[:, j]); crit = c(α)·√((n + m)/(n·m))
    with c(α) = √(−½ ln(α/2)), n the reference size and m the live; alarm = any D_j > crit. Returns {"D" (d,), "crit",
    "alarm"}. The reference is sorted on every call: O(n log n + m log n) per input.
    🔬 Technical: the asymptotic two-sample Kolmogorov–Smirnov test at level α per input (Smirnov 1948). With ties
    (discrete inputs) the test is conservative, so the actual rate under no change is at most about α per input; over d
    inputs the chance that any rings is at most dα. A pure relabelling that leaves each input's distribution unchanged
    (a reversed code of a uniform quintile) is invisible to it, and any change in P(X) rings it, skew or not.

    Hand-derived: reference [[1], [2]], live [[2], [3]] → D [0.5]; c(0.01) = √(−½ ln 0.005) = 1.62762, crit 1.62762·√(4/4)
    = 1.62762; no alarm.
    """
    A, B = np.asarray(reference, float), np.asarray(live, float)
    A, B = (A[:, None] if A.ndim == 1 else A), (B[:, None] if B.ndim == 1 else B)
    ref = np.sort(A, axis=0)
    D = np.array([ks_two_sample(B[:, j], ref[:, j]) for j in range(A.shape[1])])
    n, m = len(A), len(B)
    crit = float(np.sqrt(-0.5 * np.log(alpha / 2)) * np.sqrt((n + m) / (n * m)))
    return {"D": D, "crit": crit, "alarm": bool((D > crit).any())}
