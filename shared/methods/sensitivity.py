"""shared.methods.sensitivity — which uncertain input moves a model's output most, and where a decision built on it flips (module 30).

one_at_a_time moves each input across its range with the others held at a best guess; oat_additive says what those
lines imply anywhere else if the inputs' effects simply added. pick_freeze and sobol_indices vary every input together and
split the output's variance into the share each input carries alone (first order) and with its interactions (total);
sobol_exact does the same split exactly when the inputs take a few equally likely values. flip_point finds where a curve
crosses a decision bar.

The model is any function of the inputs: in module 30, a queue simulator run for one week. An input may be the run's own
random stream, so chance gets an index like any other input.
"""
from __future__ import annotations

import numpy as np

__all__ = ["one_at_a_time", "oat_additive", "pick_freeze", "sobol_indices", "sobol_exact", "flip_point"]


def one_at_a_time(f, base, low, high, n: int = 2) -> dict:
    """Move one input at a time across its range, the others held at the best guess.

    🗣️ Plain: turn one dial from its lowest to its highest setting with every other dial left where it is, note how far
    the answer moves, put the dial back and try the next. The dial that moves the answer furthest looks the most important,
    but only around the place where the other dials were left.
    💻 Developer: f takes one input vector and returns a number; low ≤ high. For input i, grid[i] = linspace(low[i],
    high[i], n) and
    out[i][j] = f(base with input i set to grid[i][j]). Returns {"base": f(base), "grid", "out", "swing"}; swing[i] is
    max − min of out[i] (for a curve that turns, f(high) − f(low) would understate it). k·n + 1 calls of f.
    🔬 Technical: the one-way sections m(x₀ + (t − x₀ᵢ)eᵢ), t ∈ [lowᵢ, highᵢ], of the response surface through x₀. They
    show main effects at x₀ only: interactions, and curvature in other directions, are invisible.

    Hand-derived: f(x) = x₀ + 2x₁², base (0, 0), low (−1, −1), high (1, 1), n = 3: out[0] = [−1, 0, 1], swing 2;
    out[1] = [2, 0, 2], swing 2, where f(high) − f(low) would give 0.
    """
    base, low, high = (np.asarray(v, float) for v in (base, low, high))
    if not (base.shape == low.shape == high.shape) or base.ndim != 1 or n < 2 or (low > high).any():
        raise ValueError("base, low and high must be one-dimensional and the same length, low ≤ high, and n at least 2")
    grid, out = [], []
    for i in range(len(base)):
        g, y = np.linspace(low[i], high[i], n), []
        for t in g:
            x = base.copy()
            x[i] = t
            y.append(float(f(x)))
        grid.append(g)
        out.append(np.array(y))
    return {"base": float(f(base)), "grid": grid, "out": out, "swing": np.array([y.max() - y.min() for y in out])}


def oat_additive(oat: dict, X) -> np.ndarray:
    """What the one-at-a-time lines predict at other points, if the inputs' effects simply added up.

    🗣️ Plain: if turning dial A up adds 10 minutes and turning dial B up adds 20, the one-at-a-time picture says turning
    both adds 30. Comparing that sum with what the model really gives when both are turned shows what the picture missed.
    💻 Developer: oat is one_at_a_time's result; X is (rows, k). Each line is read at X[:, i] by linear interpolation:
    prediction = base + Σᵢ (line_i(X[:, i]) − base). O(rows·k·n).
    🔬 Technical: the first-order cut-HDMR (anchored ANOVA) expansion at x₀: m(x) ≈ m(x₀) + Σᵢ [m(x₀ with xᵢ) − m(x₀)].
    Exact when m is additive; its error at x is the sum of the interaction terms anchored at x₀.

    Hand-derived: f(x) = x₀ + x₁ + x₀x₁, base (0, 0), low (0, 0), high (1, 1), n = 2: lines [0, 1] and [0, 1]; at (1, 1)
    the sum predicts 0 + 1 + 1 = 2, where f(1, 1) = 3; at (0.5, 0) it predicts 0.5, which is f(0.5, 0).
    """
    X = np.atleast_2d(np.asarray(X, float))
    if X.shape[1] != len(oat["grid"]):
        raise ValueError("X must have one column per input in oat")
    return oat["base"] + sum(np.interp(X[:, i], g, y) - oat["base"] for i, (g, y) in enumerate(zip(oat["grid"], oat["out"])))


def pick_freeze(A, B) -> np.ndarray:
    """The mixed designs of a variance-based analysis: A with one column at a time taken from B.

    🗣️ Plain: draw two independent lists of plausible worlds, A and B. For each input, make a third list that is A in
    every respect except that input, which comes from B. If the answer changes a lot when only that input is swapped, the
    input matters.
    💻 Developer: A and B are (N, k) draws of the k inputs, rows independent. Returns AB of shape (k, N, k) with
    AB[i] = A except AB[i][:, i] = B[:, i]. The model is then run on A, B and each AB[i]: N(k + 2) runs. O(N·k²) memory.
    🔬 Technical: the radial design of Saltelli (2002, 2010): rows of A and AB[i] share every coordinate but i, so
    f(A) − f(AB[i]) isolates input i given the rest; rows of B and AB[i] share only coordinate i.

    Hand-derived: A = [[1, 2], [3, 4]], B = [[5, 6], [7, 8]]: AB[0] = [[5, 2], [7, 4]], AB[1] = [[1, 6], [3, 8]].
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    if A.ndim != 2 or A.shape != B.shape:
        raise ValueError("A and B must be two-dimensional and the same shape")
    AB = np.repeat(A[None], A.shape[1], axis=0)
    for i in range(A.shape[1]):
        AB[i, :, i] = B[:, i]
    return AB


def sobol_indices(yA, yB, yAB, n_boot: int = 1000, level: float = 0.95, seed: int = 42) -> dict:
    """Variance-based sensitivity: the share of the output's variance each input carries, alone and with interactions.

    🗣️ Plain: if one input were known exactly, how much of the uncertainty in the answer would go? That share is the
    input's first-order index. Its total index adds the uncertainty it causes only in combination with other inputs, such
    as a slower treatment that only matters on busy days. An input whose total index is near zero can be left alone.
    💻 Developer: yA, yB are the model's outputs on A and B (length N); yAB is (k, N), the outputs on pick_freeze's AB.
    V = var(yA ∪ yB), ȳ = mean(yA ∪ yB); first_i = mean((yB − ȳ)·(yAB_i − yA))/V; total_i = mean((yA − yAB_i)²)/(2V).
    Percentile intervals from
    n_boot resamples of the N rows (A, B and AB rows kept together). Returns {"first", "total", "first_lo", "first_hi",
    "total_lo", "total_hi", "var", "boot_first", "boot_total", "boot_var"}. O(n_boot·N·k).
    🔬 Technical: for independent inputs, V = Var Y, S_i = Var(E[Y | X_i])/V and S_Ti = E[Var(Y | X_~i)]/V. first is
    Saltelli et al. (2010)'s estimator of V_i with the output centred: E[yAB_i − yA] = 0, so subtracting ȳ leaves its
    expectation unchanged up to O(1/N) and cuts its variance when the mean is large against the spread. total is Jansen
    (1999)'s estimator of V_Ti. Their sampling error falls as N^(−1/2) with a constant set by the fourth moments of Y, so
    heavy tails slow them. Σ S_i ≤ 1 ≤ Σ S_Ti, with equality when the model is additive; the estimates can break these
    bounds, or fall below zero, through sampling error.

    Hand-derived: yA = [1, 3], yB = [2, 4], yAB = [[1, 4]]: ȳ = 2.5, V = var(1, 3, 2, 4) = 1.25; first =
    mean(−0.5·0, 1.5·1)/1.25 = 0.6; total = mean(0, 1)/2.5 = 0.2 (two rows: the formulas only). Y = X₁ + 2X₂, X uniform on [0, 1]²: V₁ = 1/12, V₂ = 4/12,
    so first = total = (0.2, 0.8); Y = X₁X₂ on [−1, 1]²: first = (0, 0), total = (1, 1).
    """
    yA, yB, yAB = np.asarray(yA, float), np.asarray(yB, float), np.atleast_2d(np.asarray(yAB, float))
    if yA.ndim != 1 or yA.shape != yB.shape or yAB.shape[1] != len(yA) or len(yA) < 2:
        raise ValueError("yA and yB must be one-dimensional and equal in length (at least 2), yAB (k, N)")

    def est(a, b, ab):
        both = np.concatenate([a, b], axis=-1)
        v, c = both.var(axis=-1), both.mean(axis=-1, keepdims=True)
        return (np.mean((b - c)[..., None, :] * (ab - a[..., None, :]), axis=-1) / v[..., None],
                np.mean((a[..., None, :] - ab) ** 2, axis=-1) / (2 * v[..., None]), v)

    first, total, v = est(yA, yB, yAB)
    idx = np.random.default_rng(seed).integers(len(yA), size=(n_boot, len(yA)))
    parts = [est(yA[c], yB[c], np.moveaxis(yAB[:, c], 0, 1)) for c in np.array_split(idx, max(1, n_boot // 50))]
    bf, bt, bv = (np.concatenate([p[j] for p in parts]) for j in range(3))
    q = [(1 - level) / 2, (1 + level) / 2]
    (flo, fhi), (tlo, thi) = np.quantile(bf, q, axis=0), np.quantile(bt, q, axis=0)
    return {"first": first, "total": total, "first_lo": flo, "first_hi": fhi, "total_lo": tlo, "total_hi": thi,
            "var": float(v), "boot_first": bf, "boot_total": bt, "boot_var": bv}


def sobol_exact(Y) -> dict:
    """The variance-based split worked exactly, when each input takes a few equally likely values.

    🗣️ Plain: with two settings per dial and three dials there are eight versions of the world. Average the answer over
    the versions with dial A low and over those with it high: the gap between the two averages is A's effect on its own.
    Whatever variation is left once the other dials are fixed, averaged over their settings, is A's total share.
    💻 Developer: Y is a k-dimensional array; axis i holds input i's levels, all combinations present. first_i =
    var over axis i of the mean over the other axes, ÷ V; total_i = mean over the other axes of the var along axis i, ÷ V;
    V = var of all of Y (population variances). Returns {"first", "total", "var", "mean"}. O(Y.size·k).
    🔬 Technical: S_i = Var(E[Y | X_i])/Var Y and S_Ti = E[Var(Y | X_~i)]/Var Y for independent X_i uniform on their
    levels, computed exactly by enumeration; the quantities sobol_indices estimates by sampling.

    Hand-derived: Y = x₁ + x₂ + x₁x₂ on {0, 1}², the table [[0, 1], [1, 3]]: mean 5/4, V = 11/4 − 25/16 = 19/16; the means
    at x₁ = 0, 1 are 1/2 and 2, so V₁ = 9/16 and first = 9/19 each; the variances given x₂ = 0, 1 are 1/4 and 1, so
    V_T1 = 5/8 and total = 10/19 each.
    """
    Y = np.asarray(Y, float)
    v = float(Y.var())
    if Y.ndim < 1 or v == 0:
        raise ValueError("Y must vary")
    axes = range(Y.ndim)
    first = np.array([Y.mean(axis=tuple(j for j in axes if j != i)).var() for i in axes]) / v
    total = np.array([Y.var(axis=i).mean() for i in axes]) / v
    return {"first": first, "total": total, "var": v, "mean": float(Y.mean())}


def flip_point(x, y, bar: float) -> float:
    """Where a curve first meets a decision bar: the input value at which the decision flips.

    🗣️ Plain: if waits above an hour mean rostering another clinician, follow the wait as the arrival rate rises and mark
    where it first reaches an hour. Below that mark one decision is right, above it the other.
    💻 Developer: x increasing, y the curve's values there. Returns the first x at which the straight-line interpolant
    through (x, y) equals bar, or nan if it never does on the grid. O(len(x)).
    🔬 Technical: the smallest root of the piecewise-linear interpolant of y − bar on [x₀, x_n]; the one-way threshold of
    a threshold analysis when y is the one-way section of the model at the best guess. The grid's spacing bounds its error
    only where y is smooth and monotone between nodes.

    Hand-derived: x = [0, 1, 2], y = [0, 10, 20]: bar 15 gives 1.5, bar 25 gives nan; y = [20, 10, 0], bar 15 gives 0.5.
    """
    x, d = np.asarray(x, float), np.asarray(y, float) - bar
    if x.ndim != 1 or x.shape != d.shape or (np.diff(x) <= 0).any():
        raise ValueError("x must be increasing and y the same length")
    for j in range(len(x)):
        if d[j] == 0:
            return float(x[j])
        if j + 1 < len(x) and d[j] * d[j + 1] < 0:
            return float(x[j] + (x[j + 1] - x[j]) * d[j] / (d[j] - d[j + 1]))
    return float("nan")
