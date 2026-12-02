"""shared.methods.arrays — NumPy array patterns for a lesion-patch reader (module 01, NumPy, 01): window a stack of
patches, subtract each patch's own background, take 3×3 local means as a matrix product (einsum) or through a
sliding-window view, keep the brightest block, and set a cut-off; the same reader written as pure-Python loops; and the
truth from the generator's lesion masks.

A stack of patches is an array of shape (n, h, w): patient, row, column. The reader's score for a patch is

    score = max over 3×3 blocks of mean(window(x) in the block) − median(window(x) over the patch)

so it is the brightest block's contrast against the patch's own background, in window units (0 = the window's floor,
1 = its ceiling). A patch is called "lesion" when score ≥ cut."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .evaluation import roc_points

__all__ = ["window", "box_matrix", "local_mean", "local_mean_view", "background", "peak", "contrast_scores",
           "contrast_scores_loop", "youden_cut", "true_contrast"]


def window(X, level, width):
    """Intensity windowing: map [level − width/2, level + width/2] onto [0, 1] and clip everything outside it.

    🗣️ Plain: like setting the brightness and contrast on a viewing screen. Everything darker than the window's floor
    shows black, everything brighter than its ceiling shows white, and the range in between is stretched over the
    whole grey scale, so small differences inside it become easier to see.
    💻 Developer: np.clip((X − (level − width/2)) / width, 0, 1). level and width may be scalars or any arrays that
    broadcast against X (a per-patch level of shape (n, 1, 1), say). One pass, O(X.size) time; returns a new float
    array (the input is never written to). An integer X with a Python float level gives a float result; see the
    notebook's failure cell for what integer limits do.
    🔬 Technical: w(x) = min(1, max(0, (x − ℓ + W/2)/W)), a monotone, piecewise-linear map, constant outside the
    window, so any ordering of pixels inside the window is kept and any ordering outside it is lost.

    Hand-derived: window([0.3, 0.6, 0.9, 1.0], 0.6, 0.6) = [0, 0.5, 1, 1].
    """
    return np.clip((np.asarray(X) - (level - width / 2)) / width, 0.0, 1.0)


def box_matrix(size: int, k: int = 3) -> np.ndarray:
    """The (size − k + 1) × size matrix whose row a averages pixels a … a + k − 1: a 1-D k-wide moving average.

    🗣️ Plain: a ruler with a k-pixel-wide slot. Slide it one pixel at a time along a row, and at each stop write down
    the average of what shows through the slot.
    💻 Developer: B = zeros((size − k + 1, size)); B[a, a:a + k] = 1/k. O(size²) memory. B @ row gives the moving
    averages of one row; B @ P @ B.T gives the k × k block means of a square patch P.
    🔬 Technical: B is banded Toeplitz with rows summing to 1, so B·c1 = c1 for a constant vector: a constant
    background passes through unchanged.

    Hand-derived: box_matrix(4, 3) = [[1/3, 1/3, 1/3, 0], [0, 1/3, 1/3, 1/3]].
    """
    B = np.zeros((size - k + 1, size))
    for a in range(size - k + 1):
        B[a, a:a + k] = 1.0 / k
    return B


def local_mean(X, k: int = 3, optimize=True) -> np.ndarray:
    """k × k block means of every patch in a stack, as two matrix products written in one einsum.

    🗣️ Plain: lay a k × k frame on the patch at every position and write down the average brightness inside it. One
    bright pixel of noise is diluted by its neighbours; a lesion several pixels wide is not.
    💻 Developer: B = box_matrix(w, k); np.einsum('ai,...ij,bj->...ab', B, X, B, optimize=optimize) — for a stack
    (n, w, w) it returns (n, w − k + 1, w − k + 1). With optimize=True einsum contracts B with X first, then the
    result with B (two matrix products, O(n·w³)); optimize=False sums over i and j together for every output entry,
    O(n·w⁴). Square patches only.
    🔬 Technical: S = B X Bᵀ, S_ab = (1/k²) Σ_{i=a}^{a+k−1} Σ_{j=b}^{b+k−1} X_ij: a separable box filter, linear in X,
    with B·1 = 1 so S(X − c) = S(X) − c for any per-patch constant c.

    Hand-derived: local_mean(arange(16).reshape(4, 4)) = [[5, 6], [9, 10]].
    """
    X = np.asarray(X, float)
    B = box_matrix(X.shape[-1], k)
    return np.einsum("ai,...ij,bj->...ab", B, X, B, optimize=optimize)


def local_mean_view(X, k: int = 3) -> np.ndarray:
    """The same k × k block means through a sliding-window view: no matrix, no copy of the windows.

    🗣️ Plain: instead of copying out every 3 × 3 square onto its own card, keep one patch and a set of instructions
    for where each square starts. Averaging then reads the squares in place.
    💻 Developer: V = sliding_window_view(X, (k, k), axis=(-2, -1)) has shape (..., h − k + 1, w − k + 1, k, k) and
    shares X's memory (its strides repeat X's, so building it allocates no pixel data); V.mean(axis=(-2, -1)).
    V.copy() would hold (h − k + 1)(w − k + 1)k² numbers per patch against X's h·w. Writing into V would write into
    X; NumPy returns it read-only.
    🔬 Technical: identical to local_mean up to floating-point summation order.

    Hand-derived: local_mean_view(arange(16).reshape(4, 4)) = [[5, 6], [9, 10]].
    """
    return sliding_window_view(np.asarray(X, float), (k, k), axis=(-2, -1)).mean(axis=(-2, -1))


def background(W) -> np.ndarray:
    """Each patch's own background level: its median pixel, kept with shape (n, 1, 1) so it broadcasts per patch.

    🗣️ Plain: the typical brightness of the tissue in this one patch, so that "bright" is judged against the patient's
    own background and not against everyone else's.
    💻 Developer: np.median(W, axis=(-2, -1), keepdims=True). keepdims leaves the two pixel axes as size 1, so
    W − background(W) subtracts patch i's median from patch i only, whatever n is. O(n·h·w) with a partial sort.
    🔬 Technical: the median of the h·w pixel values (the mean of the two middle values when h·w is even); robust to
    a lesion covering fewer than half the pixels.

    Hand-derived: background([[[0, 1], [2, 3]]]) = [[[1.5]]], shape (1, 1, 1).
    """
    return np.median(np.asarray(W, float), axis=(-2, -1), keepdims=True)


def peak(S) -> tuple[np.ndarray, np.ndarray]:
    """(the largest block mean of each patch, the (row, column) of the block's top-left pixel).

    🗣️ Plain: for each patch, the brightest square and where it sits.
    💻 Developer: flat = S.reshape(n, −1); j = flat.argmax(1); returns flat.max(1) and np.unravel_index(j, S.shape[1:])
    stacked as (n, 2). Ties go to the first block in row-major order. O(n·h·w).
    🔬 Technical: score_n = max_{a,b} S_nab; the location is the first maximiser in row-major order.

    Hand-derived: peak([[[1, 3], [2, 0]]]) = ([3], [[0, 1]]).
    """
    S = np.asarray(S, float)
    flat = S.reshape(len(S), -1)
    j = flat.argmax(1)
    return flat.max(1), np.stack(np.unravel_index(j, S.shape[1:]), axis=1)


def contrast_scores(X, level, width, k: int = 3, optimize=True) -> tuple[np.ndarray, np.ndarray]:
    """The reader, vectorised over a whole stack: window, subtract each patch's median, k × k means, keep the peak.

    🗣️ Plain: adjust the screen, find the patch's normal tissue brightness, look for the brightest small square, and
    measure how much brighter it is than the normal tissue. The bigger the difference, the more lesion-like the patch.
    💻 Developer: W = window(X, level, width); score, rc = peak(local_mean(W − background(W), k, optimize)). One call
    for the whole (n, h, w) stack; the shapes do the bookkeeping: (n, h, w) − (n, 1, 1) → (n, h, w) → (n, h − k + 1,
    w − k + 1) → (n,). Memory: several (n, h, w) float temporaries; tracemalloc put the peak at about 4.5 times
    X.nbytes for a (4000, 16, 16) float64 stack.
    🔬 Technical: score = max_{a,b} (B W Bᵀ)_ab − median(W), since B·1 = 1; invariant to adding a constant to a patch
    that stays inside the window.

    Hand-derived: a 4 × 4 patch of 0.5 with a 2 × 2 block of 0.8 at rows 1–2, columns 1–2, window level 0.6 width 0.6:
    pixels map to 1/3 and 5/6, the median is 1/3, every 3 × 3 block holds the four bright pixels, so every block mean
    is (5·1/3 + 4·5/6)/9 = 5/9 and the score is 5/9 − 1/3 = 2/9, at block (0, 0).
    """
    W = window(np.asarray(X, float), level, width)
    return peak(local_mean(W - background(W), k, optimize))


def contrast_scores_loop(patches, level, width, k: int = 3) -> tuple[list[float], list[tuple[int, int]]]:
    """The same reader as contrast_scores, written as pure-Python loops over nested lists.

    🗣️ Plain: the same steps done pixel by pixel, one patient at a time, the way they would be done by hand.
    💻 Developer: for each patch (a list of rows of floats): window each pixel; sort the h·w values and average the
    two middle ones (h·w even) for the median; for every k × k block, sum its pixels minus the median and divide by
    k²; keep the largest and its first position. O(n·h·w·k²) interpreted steps; no NumPy anywhere.
    🔬 Technical: the same arithmetic as contrast_scores; results agree up to floating-point summation order.

    Hand-derived: the contrast_scores example as nested lists gives ([2/9], [(0, 0)]).
    """
    lo, scores, where = level - width / 2, [], []
    for p in patches:
        w_ = [[min(1.0, max(0.0, (v - lo) / width)) for v in row] for row in p]
        flat = sorted(v for row in w_ for v in row)
        m = len(flat)
        med = flat[m // 2] if m % 2 else (flat[m // 2 - 1] + flat[m // 2]) / 2
        best, at = -float("inf"), (0, 0)
        for a in range(len(w_) - k + 1):
            for b in range(len(w_[0]) - k + 1):
                s = sum(w_[i][j] - med for i in range(a, a + k) for j in range(b, b + k)) / (k * k)
                if s > best:
                    best, at = s, (a, b)
        scores.append(best)
        where.append(at)
    return scores, where


def youden_cut(y_true, score) -> float:
    """The cut-off on a score that maximises sensitivity + specificity − 1 (Youden's J) on the patients given.

    🗣️ Plain: try every possible cut-off and keep the one that gets the most of the ill flagged and the most of the
    well cleared, counting both equally.
    💻 Developer: fpr, tpr, thr = roc_points(y, score); thr[argmax(tpr − fpr)] (the first, i.e. highest, cut among
    ties). A patient is called positive when score ≥ cut. O(n²) through roc_points as written.
    🔬 Technical: argmax_t TPR(t) − FPR(t) = argmax_t sens(t) + spec(t) − 1; it weights a miss and a false alarm
    equally, whatever the prevalence. Set it on training patients and score it on others, or it flatters itself.

    Hand-derived: y = [0, 0, 1, 1], score = [0.1, 0.2, 0.3, 0.4] → J is 0, 0.5, 1, 0.5, 0 at cuts ∞, 0.4, 0.3, 0.2, 0.1
    → cut 0.3.
    """
    fpr, tpr, thr = roc_points(y_true, score)
    return float(thr[int(np.argmax(tpr - fpr))])


def true_contrast(X, M) -> np.ndarray:
    """The generator's truth: mean brightness inside the lesion mask minus mean brightness outside it, per patch.

    🗣️ Plain: with the answer key showing exactly which pixels are lesion, how much brighter the lesion is than the
    rest of its patch. Patches with no lesion have no such number.
    💻 Developer: inside = einsum('nij,nij->n', X, M) / M.sum((1, 2)); outside likewise with 1 − M; NaN where a patch
    has no lesion pixel. O(n·h·w).
    🔬 Technical: c_n = ⟨X_n, M_n⟩/|M_n| − ⟨X_n, 1 − M_n⟩/(hw − |M_n|), with ⟨·,·⟩ the Frobenius inner product.

    Hand-derived: true_contrast([[[1, 0], [0, 0]]], [[[1, 0], [0, 0]]]) = [1.0]; a patch with an empty mask gives NaN.
    """
    X, M = np.asarray(X, float), np.asarray(M, float)
    n_in, n_out = M.sum((-2, -1)), (1 - M).sum((-2, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        inside = np.einsum("nij,nij->n", X, M) / n_in
        outside = np.einsum("nij,nij->n", X, 1 - M) / n_out
    return np.where(n_in > 0, inside - outside, np.nan)
