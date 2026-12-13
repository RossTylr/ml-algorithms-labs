"""shared.methods.decomposition — principal component analysis and its sparse variant from scratch (module 08, PCA
family, 01): the axes of greatest spread, each patient's coordinates on them and the record rebuilt from a few; the split
of a covariance into a between-group and a within-group part, and the share of either that a set of axes keeps;
eigenvalues of column-shuffled copies (parallel analysis); sparse principal components by soft-thresholding; and how
far two sets of axes agree.

Conventions. X is patients × features. Covariances divide by n, so on columns standardised with the population SD the
covariance is the correlation matrix and its eigenvalues sum to the number of features. A set of axes V is k × p, one
axis per row; for PCA the rows are orthonormal, for sparse PCA they need not be.
"""
from __future__ import annotations

import numpy as np

from .linalg import eigh_jacobi

__all__ = ["pca_fit", "pca_scores", "reconstruct", "between_within", "captured_share", "parallel_analysis", "sparse_pca",
           "subspace_overlap"]


def _X(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X.reshape(-1, 1) if X.ndim == 1 else X


def _cov(Xc) -> np.ndarray:
    return Xc.T @ Xc / len(Xc)


def _flip(V) -> np.ndarray:
    """Each row's largest-magnitude entry made positive (an axis and its negative are the same axis)."""
    V = np.array(V, float, copy=True)
    for r in V:
        if r[np.argmax(np.abs(r))] < 0:
            r *= -1
    return V


def pca_fit(X) -> dict:
    """Principal component analysis: the axes along which the patients spread most, each at right angles to the last.

    🗣️ Plain: picture every patient as a point in a room with one direction per measurement. The first principal
    component is the direction in which the points are most spread out; the second is the most spread-out direction at
    right angles to the first; and so on, one per measurement. The *variance* (the average squared distance from the
    average patient) along each direction says how much of the patients' differences it carries.
    💻 Developer: centre each column; covariance C = XcᵀXc / n; eigh_jacobi(C) → eigenvalues descending, eigenvectors as
    rows; each row's largest-magnitude entry made positive. Returns {'mean', 'components' (p × p, rows), 'variances'
    (p,), 'share' (p,)}. O(n·p²) for C plus O(p³) per Jacobi sweep; memory O(n·p + p²). Matches scikit-learn's PCA
    (components up to sign; its explained_variance_ divides by n − 1, so it is n/(n − 1) times larger; share equal).
    🔬 Technical: C = (1/n) Σᵢ (xᵢ − x̄)(xᵢ − x̄)ᵀ = VΛVᵀ (spectral theorem), λ₁ ≥ … ≥ λ_p ≥ 0. vⱼ maximises vᵀCv over
    unit v orthogonal to v₁…vⱼ₋₁, with maximum λⱼ (Rayleigh–Courant–Fischer). Equal eigenvalues leave their axes defined
    only up to rotation within their span. Share ⱼ = λⱼ / tr C.

    Hand-derived: X = [[1, 1], [−1, −1], [1, 1], [−1, −1], [1, −1], [−1, 1]]: mean 0, variances 1, covariance 2/6 = 1/3;
    eigenvalues 1 ± 1/3 = [4/3, 2/3], share [2/3, 1/3], first axis [1, 1]/√2.
    """
    X = _X(X)
    mean = X.mean(0)
    vals, V = eigh_jacobi(_cov(X - mean))
    vals = np.clip(vals, 0, None)
    return {"mean": mean, "components": _flip(V.T), "variances": vals, "share": vals / vals.sum()}


def pca_scores(model: dict, X, k: int | None = None) -> np.ndarray:
    """Each patient's coordinates on the first k principal components.

    🗣️ Plain: where each patient sits along each of the chosen directions, measured from the average patient: a
    patient's score on the first component says how far along the most spread-out direction they are.
    💻 Developer: (X − mean) @ components[:k].T; O(n·p·k). k = None keeps every component.
    🔬 Technical: tᵢⱼ = vⱼᵀ(xᵢ − x̄); on the patients the model was fitted on the scores are uncorrelated with variances
    λⱼ; on other patients neither holds exactly.

    Hand-derived: with the pca_fit example's model, the patient [1, 1] scores √2 = 1.41421 on the first component and
    0 on the second.
    """
    V = model["components"] if k is None else model["components"][:k]
    return (_X(X) - model["mean"]) @ V.T


def reconstruct(X, V, mean) -> np.ndarray:
    """Each patient rebuilt from a set of axes: the nearest point to them in the flat space the axes span.

    🗣️ Plain: keep only a patient's positions along the chosen directions and rebuild the record from those alone. What
    the rebuilt record misses is the part of the patient that lies off those directions.
    💻 Developer: P = Vᵀ(VVᵀ)⁻¹V, the projector onto the row space of V (for orthonormal rows, VᵀV); returns
    mean + (X − mean) P. O(n·p² + k³). V is k × p, any full-rank rows (sparse axes included).
    🔬 Technical: x̂ = x̄ + P(x − x̄) minimises ‖x − x̂‖₂ over x̂ ∈ x̄ + row(V). With V the first k principal axes, the mean
    of ‖x − x̂‖² over the fitted patients is Σⱼ₍>k₎ λⱼ, the least any k-dimensional flat through x̄ achieves
    (Eckart–Young).

    Hand-derived: V = [[1, 1]]/√2, mean 0: [1, −1] → [0, 0]; [2, 0] → [1, 1]. V = [[2, 2]] gives the same.
    """
    X, V = _X(X), np.atleast_2d(np.asarray(V, float))
    P = V.T @ np.linalg.solve(V @ V.T, V)
    return mean + (X - mean) @ P


def between_within(X, groups) -> dict:
    """Split the covariance into the part that comes from the groups' averages differing and the part inside groups.

    🗣️ Plain: patients differ partly because they belong to different groups (a frail patient is older than a healthy
    one on average) and partly because patients in the same group still differ. The first part is *between-group*
    spread, the second *within-group*; the two add up to the whole.
    💻 Developer: T = cov(X); W = Σ_g n_g/n · cov(X_g); B = Σ_g n_g/n · (x̄_g − x̄)(x̄_g − x̄)ᵀ; all divide by n.
    Returns {'T', 'B', 'W'}. O(n·p²).
    🔬 Technical: T = W + B exactly (law of total covariance, with sample weights n_g/n). rank B ≤ G − 1 for G groups.
    If the columns are independent given the group, W's off-diagonal entries are 0 in expectation, so the off-diagonal
    part of T is B's.

    Hand-derived: X = [0, 2, 10, 12], groups [a, a, b, b]: mean 6; T = (36 + 16 + 16 + 36)/4 = 26; W = 1; B = 25.
    """
    X, g = _X(X), np.asarray(groups)
    mean = X.mean(0)
    B, W = np.zeros((X.shape[1],) * 2), np.zeros((X.shape[1],) * 2)
    for lab in np.unique(g):
        Xg = X[g == lab]
        w, d = len(Xg) / len(X), Xg.mean(0) - mean
        B += w * np.outer(d, d)
        W += w * _cov(Xg - Xg.mean(0))
    return {"T": _cov(X - mean), "B": B, "W": W}


def captured_share(S, V) -> float:
    """The share of a covariance's total variance that lies in the flat space a set of axes spans.

    🗣️ Plain: of all the spread in a set of patients (or of the spread between groups' averages), how much is kept when
    every patient is rebuilt from the chosen directions alone.
    💻 Developer: P = Vᵀ(VVᵀ)⁻¹V; tr(P S)/tr(S). O(p³). V is k × p with full-rank rows; orthonormal rows not required.
    🔬 Technical: tr(PS)/tr(S) = 1 − E‖(I − P)x‖²/E‖x‖² for x with second-moment matrix S; for S = C and V the first k
    principal axes it equals Σⱼ≤ₖ λⱼ / Σⱼ λⱼ. For non-orthogonal sparse axes this is Shen and Huang's (2008) cumulative
    percentage of explained variance, the projection of X onto span(V).

    Hand-derived: S = diag(3, 1): V = [[1, 0]] → 3/4 = 0.75; V = [[1, 1]]/√2 → (3 + 1)/2/4 = 0.5; V = [[2, 0]] → 0.75.
    """
    S, V = np.asarray(S, float), np.atleast_2d(np.asarray(V, float))
    P = V.T @ np.linalg.solve(V @ V.T, V)
    return float(np.trace(P @ S) / np.trace(S))


def parallel_analysis(X, n_perm: int = 100, seed: int = 42) -> np.ndarray:
    """Eigenvalues of the correlation matrix of copies of X in which every column is shuffled on its own.

    🗣️ Plain: shuffle each measurement's values among the patients separately, so every measurement keeps its own
    spread but no longer moves with any other. Whatever big directions PCA finds in the shuffled copies are what chance
    alone produces with this many patients; a real direction must beat them.
    💻 Developer: for each of n_perm copies, permute every column independently (one numpy Generator, seeded), take the
    correlation matrix, eigh_jacobi; returns an (n_perm, p) array, each row descending. O(n_perm·(n·p² + p³)).
    🔬 Technical: Horn (1965). Permuting columns independently keeps each marginal and makes the columns exchangeable
    with independence, so the population correlation is I and every population eigenvalue is 1; the sample eigenvalues
    spread around 1 by sampling alone (for Gaussian columns, roughly over (1 ± √(p/n))², Marchenko–Pastur). Retain
    component j while λⱼ(X) exceeds the chosen quantile of λⱼ over the copies.

    Hand-derived: X = [[0, 0], [1, 1]]: any shuffle leaves the two columns correlated +1 or −1, so every row is [2, 0];
    each row of any output sums to p, the number of columns.
    """
    X = _X(X)
    rng = np.random.default_rng(seed)
    out = np.empty((n_perm, X.shape[1]))
    for b in range(n_perm):
        P = np.column_stack([rng.permutation(col) for col in X.T])
        P = (P - P.mean(0)) / P.std(0)
        out[b] = eigh_jacobi(_cov(P))[0]
    return out


def sparse_pca(X, k: int, alpha: float, max_iter: int = 1000, tol: float = 1e-10) -> dict:
    """Sparse principal components: axes allowed to use only some measurements, by shrinking small loadings to zero.

    🗣️ Plain: an ordinary principal component mixes a little of every measurement, which makes it hard to read. Sparse
    PCA adds a rule: a measurement only joins a direction if it moves with that direction by more than a cut-off, α
    (alpha); the rest get a weight of exactly zero. A larger α leaves fewer measurements per direction and keeps less of
    the spread.
    💻 Developer: R = (X − mean)/√n. For each of k components: v ← R's top right singular vector (dense start); repeat
    u = Rv/‖Rv‖, w = soft(Rᵀu, α) = sign·max(|Rᵀu| − α, 0), v = w/‖w‖ until v moves less than tol; if w = 0 the
    component is empty (a zero row) and the rest are too. Deflate R ← R − (Rv)vᵀ. Returns {'components' (k × p rows,
    unit or zero), 'n_iter' (k,), 'n_nonzero' (k,)}. O(n·p) per iteration; memory O(n·p).
    🔬 Technical: Shen and Huang (2008), sPCA-rSVD with the soft-threshold (L1) penalty: each component minimises
    ‖R − u ṽᵀ‖²_F + 2α‖ṽ‖₁ over ‖u‖ = 1 by alternating exact block updates, so the objective never rises; the result is a
    stationary point, not a guaranteed global minimum. On standardised columns (Rᵀu)ⱼ = corr(zⱼ, Zv) for the first
    component, so α is a correlation cut-off; later components act on the deflated R. α = 0 gives the principal axes.
    Projection deflation leaves no spread along a removed axis (Rv = 0) and keeps the deflated covariance positive
    semidefinite; neither the loadings nor the scores of different components need be orthogonal (Mackey 2009).

    Hand-derived: three standardised columns with corr(z₁, z₂) = 0.8 and corr(z₁, z₃) = corr(z₂, z₃) = 0.2, α = 0.5:
    along t = (z₁ + z₂)/√2, var t = (1 + 1 + 1.6)/2 = 1.8, corr(z₁, t) = 1.8/√3.6 = 0.9487 and corr(z₃, t) = 0.4/√3.6 =
    0.2108 < 0.5, so z₃ drops: first axis [1, 1, 0]/√2.
    """
    X = _X(X)
    R = (X - X.mean(0)) / np.sqrt(len(X))
    p = X.shape[1]
    comps, iters = np.zeros((k, p)), np.zeros(k, int)
    for c in range(k):
        v = np.linalg.svd(R, full_matrices=False)[2][0]
        w = np.zeros(p)
        for it in range(1, max_iter + 1):
            Rv = R @ v
            if np.linalg.norm(Rv) == 0:
                w[:] = 0
                break
            a = R.T @ (Rv / np.linalg.norm(Rv))
            w = np.sign(a) * np.maximum(np.abs(a) - alpha, 0.0)
            if not w.any():
                break
            v_new = w / np.linalg.norm(w)
            done = np.linalg.norm(v_new - v) < tol
            v = v_new
            if done:
                break
        iters[c] = it
        if not w.any():
            break
        comps[c] = _flip(v[None])[0]
        R = R - np.outer(R @ comps[c], comps[c])
    return {"components": comps, "n_iter": iters, "n_nonzero": (comps != 0).sum(1)}


def subspace_overlap(V1, V2) -> float:
    """How far two sets of k axes span the same flat space: 1 the same, 0 at right angles, in between partly shared.

    🗣️ Plain: fit the directions twice, say on two different practices, and ask whether they point the same way. 1 means
    the same pair of directions (perhaps turned within their plane), 0 that every direction of one is at right angles to
    every direction of the other.
    💻 Developer: orthonormalise each set's rows (QR), then ‖Q₁Q₂ᵀ‖²_F / k; O(k²·p). Sign- and rotation-blind.
    🔬 Technical: the mean of cos² θᵢ over the k principal angles between row(V₁) and row(V₂) (Björck and Golub 1973);
    equals tr(P₁P₂)/k for the two orthogonal projectors.

    Hand-derived: [[1, 0]] against [[1, 1]]/√2 → cos² 45° = 0.5; against [[0, 1]] → 0; the plane of the first two axes
    in ℝ³ against itself turned within the plane → 1.
    """
    Q1 = np.linalg.qr(np.atleast_2d(np.asarray(V1, float)).T)[0]
    Q2 = np.linalg.qr(np.atleast_2d(np.asarray(V2, float)).T)[0]
    return float(np.sum((Q1.T @ Q2) ** 2) / Q1.shape[1])
