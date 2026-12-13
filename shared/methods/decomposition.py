"""shared.methods.decomposition — principal component analysis and its sparse variant from scratch (module 08, PCA
family, 01): the axes of greatest spread, each patient's coordinates on them and the record rebuilt from a few; the split
of a covariance into a between-group and a within-group part, and the share of either that a set of axes keeps;
eigenvalues of column-shuffled copies (parallel analysis); sparse principal components by soft-thresholding; and how
far two sets of axes agree. Added for 08.02.01 (other linear methods): term weights for notes (TF-IDF), truncated SVD
(latent semantic analysis), maximum-likelihood factor analysis by EM with its scores, the varimax rotation, and
symmetric FastICA with its sources. Added for 08.02.02 (NMF and supervised LDA): non-negative matrix factorisation by
multiplicative updates, each patient's non-negative weights on fixed parts, Fisher's discriminant directions, and the
between-to-within ratio along any axis.

Conventions. X is patients × features. Covariances divide by n, so on columns standardised with the population SD the
covariance is the correlation matrix and its eigenvalues sum to the number of features. A set of axes V is k × p, one
axis per row; for PCA the rows are orthonormal, for sparse PCA they need not be.
"""
from __future__ import annotations

import numpy as np

from .linalg import eigh_jacobi

__all__ = ["pca_fit", "pca_scores", "reconstruct", "between_within", "captured_share", "parallel_analysis", "sparse_pca",
           "subspace_overlap", "idf_weights", "tfidf", "truncated_svd", "factor_analysis", "fa_scores", "varimax", "fastica",
           "ica_sources", "nmf", "nmf_weights", "lda_directions", "fisher_ratio"]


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


# ── other linear methods (08.02.01): TF-IDF, truncated SVD, factor analysis, varimax, ICA ──────────────────────────────
def idf_weights(counts) -> np.ndarray:
    """Inverse document frequency: how rare each word is across the notes, as a weight that grows with rarity.

    🗣️ Plain: a word that turns up in every note ("presents") tells you nothing about which note is which; a word in
    one note in a hundred ("slurred") tells you a lot. Each word gets a weight that is 1 for a word in every note and
    larger the fewer notes use it.
    💻 Developer: df = number of notes (rows) with a count > 0 per word (column); idf = ln((1 + n)/(1 + df)) + 1, the
    smoothed form scikit-learn uses by default. O(n·V); returns (V,).
    🔬 Technical: idfⱼ = ln((1 + n)/(1 + dfⱼ)) + 1 (Spärck Jones 1972, with add-one smoothing so an unseen word is
    finite); monotone decreasing in dfⱼ, equal to 1 when dfⱼ = n.

    Hand-derived: counts [[2, 1], [0, 1]]: df = [1, 2], n = 2; idf = [ln(3/2) + 1, ln(3/3) + 1] = [1.405465, 1].
    """
    C = _X(counts)
    df = (C > 0).sum(0)
    return np.log((1 + len(C)) / (1 + df)) + 1.0


def tfidf(counts, idf) -> np.ndarray:
    """Each note's word counts times the words' rarity weights, scaled so every note has length 1 (TF-IDF).

    🗣️ Plain: a note's profile counts each word, boosts rare words and shrinks common ones, then scales the whole
    profile so a long note and a short note weigh alike.
    💻 Developer: W = counts · idf (each column times its weight); each row divided by its Euclidean length (a row of
    zeros stays zero). O(n·V). idf comes from idf_weights on the notes the model is fitted on, and is reused unchanged
    for any later notes.
    🔬 Technical: w_ij = c_ij·idfⱼ / ‖c_i ⊙ idf‖₂ (Salton and Buckley 1988); rows lie on the unit sphere, so the inner
    product of two rows is their cosine similarity.

    Hand-derived: counts [[2, 1], [0, 1]] with idf [1.405465, 1]: row 1 = [2.810930, 1]/2.983508 = [0.942156, 0.335176];
    row 2 = [0, 1].
    """
    W = _X(counts) * np.asarray(idf, float)
    nrm = np.linalg.norm(W, axis=1, keepdims=True)
    return W / np.where(nrm > 0, nrm, 1.0)


def truncated_svd(X, k: int) -> dict:
    """Truncated singular value decomposition: the k directions that rebuild the table best, with no centring first.

    🗣️ Plain: a table with one row per note and one column per word is squeezed into k new columns, each a weighted
    mix of words that tend to appear together. Unlike PCA it does not first subtract the average note, so the first
    new column is usually "what every note has in common". Applied to word tables this is latent semantic analysis.
    💻 Developer: U, s, Vt = svd(X) (thin); keep the first k rows of Vt as 'components' (k × V), each flipped so its
    largest-magnitude entry is positive; scores = X @ components.T. Returns {'components', 'singular_values' (k,),
    'share' (k,) = s² / ‖X‖²_F}. O(n·V·min(n, V)) for the thin SVD; memory O(n·V) (dense).
    🔬 Technical: X = UΣVᵀ; X_k = U_kΣ_kV_kᵀ minimises ‖X − Y‖_F over rank-k Y (Eckart–Young), with error
    Σⱼ>ₖ σⱼ². Without centring, v₁ tracks the mean row when one direction is shared by all rows (Deerwester et al.
    1990). Equal singular values leave their directions defined only up to rotation within their span.

    Hand-derived: X = [[1, 1], [1, 1], [1, −1]]: XᵀX = [[3, 1], [1, 3]], eigenvalues 4 and 2, so σ = [2, 1.414214],
    first direction [1, 1]/√2, share [4/6, 2/6] = [0.666667, 0.333333].
    """
    X = _X(X)
    _, s, Vt = np.linalg.svd(X, full_matrices=False)
    return {"components": _flip(Vt[:k]), "singular_values": s[:k], "share": s[:k] ** 2 / (X ** 2).sum()}


def factor_analysis(X, k: int, max_iter: int = 5000, tol: float = 1e-10, min_psi: float = 1e-12) -> dict:
    """Factor analysis by maximum likelihood: k hidden factors that explain why measurements move together.

    🗣️ Plain: each word's weight in a note is treated as a few hidden *factors* (say, "a cardiac story") mixed in fixed
    proportions, the *loadings*, plus a private wobble of its own, the *uniqueness*. Only the part words share is
    put down to factors; a word that moves with nothing else is left to its uniqueness. Words that always appear
    together, such as the parts of one fixed phrase, are explained perfectly by one factor.
    💻 Developer: Ψ = 1 (every uniqueness); repeat: scale each centred column by 1/√(nψⱼ); thin SVD; with the top-k
    squared singular values s², Λ = Ψ^½ V_k diag(√max(s² − 1, 0)); Ψ ← max(var(X) − rowsums(Λ²), min_psi); until the
    average log-likelihood rises by less than tol. Returns {'mean', 'loadings' (V × k), 'uniquenesses' (V,),
    'loglik' (per patient), 'n_iter'}. O(n·V·min(n, V)) per step for the SVD; memory O(n·V). The same iteration as
    scikit-learn's FactorAnalysis(svd_method='lapack').
    🔬 Technical: x = μ + Λz + ε, z ~ N(0, I_k), ε ~ N(0, Ψ) with Ψ diagonal, so x ~ N(μ, ΛΛᵀ + Ψ). For fixed Ψ the
    likelihood is maximised by the top-k eigenvectors of Ψ^(−½)SΨ^(−½) with eigenvalues s², giving Λ above; Ψ is then
    re-fitted to the diagonal of S − ΛΛᵀ (Barber 2012, ch. 21). ΛR fits exactly as well as Λ for any orthogonal R
    (rotational indeterminacy), so the loadings are fixed only up to rotation. A uniqueness driven to its floor is a
    Heywood case: that word is explained entirely by the factors, as happens to words whose columns are exact copies.

    Hand-derived: correlations 0.72, 0.63, 0.56 between three standardised items are exactly one factor with loadings
    l₁² = 0.72·0.63/0.56 = 0.81 → (0.9, 0.8, 0.7) and uniquenesses 1 − l² = (0.19, 0.36, 0.51).
    """
    X = _X(X)
    mean = X.mean(0)
    Xc = X - mean
    n, p = Xc.shape
    var, psi, ll, it = Xc.var(0), np.ones(p), -np.inf, 0
    for it in range(1, max_iter + 1):
        sq = np.sqrt(psi)
        _, s, Vt = np.linalg.svd(Xc / (sq * np.sqrt(n)), full_matrices=False)
        s2 = s ** 2
        L = (np.sqrt(np.maximum(s2[:k] - 1.0, 0.0))[:, None] * Vt[:k] * sq).T
        new = -0.5 * (p * np.log(2 * np.pi) + k + np.log(s2[:k]).sum() + s2[k:].sum() + np.log(psi).sum())
        psi = np.maximum(var - (L ** 2).sum(1), min_psi)
        done = new - ll < tol
        ll = new
        if done:
            break
    return {"mean": mean, "loadings": _flip(L.T).T, "uniquenesses": psi, "loglik": float(ll), "n_iter": it}


def fa_scores(model: dict, X, loadings=None) -> np.ndarray:
    """Each patient's estimated factor values: the expected hidden factors given their measurements.

    🗣️ Plain: from a note's word weights, the best guess of how much of each hidden factor it carries, leaning on the
    words each factor explains well and discounting words with a large private wobble.
    💻 Developer: M = I + ΛᵀΨ⁻¹Λ; scores = (X − mean) Ψ⁻¹Λ M⁻¹. Pass rotated loadings (e.g. from varimax) to score on
    the rotated factors. O(n·V·k + k³).
    🔬 Technical: the posterior mean E[z | x] = (I + ΛᵀΨ⁻¹Λ)⁻¹ΛᵀΨ⁻¹(x − μ) (Thomson's regression scores). For rotated
    loadings ΛR the scores are Rᵀ times the unrotated ones, an invertible linear map, so a model fitted on all k scores
    by unpenalised least squares or logistic regression predicts exactly the same.

    Hand-derived: loadings (0.9, 0.8, 0.7), uniquenesses (0.19, 0.36, 0.51), x − μ = (1, 0, 0): ΛᵀΨ⁻¹Λ = 0.81/0.19 +
    0.64/0.36 + 0.49/0.51 = 7.0017; score = (0.9/0.19)/(1 + 7.0017) = 0.5920.
    """
    L = model["loadings"] if loadings is None else np.asarray(loadings, float)
    PL = L / model["uniquenesses"][:, None]
    M = np.eye(L.shape[1]) + L.T @ PL
    return (_X(X) - model["mean"]) @ PL @ np.linalg.inv(M)


def varimax(L, max_iter: int = 1000, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Varimax rotation: turn a set of factors, without changing what they explain, so each uses few variables.

    🗣️ Plain: factor analysis can turn its factors like the hands of a clock without fitting any worse. Varimax picks
    the turn at which each factor is made of a few words with big weights and the rest near zero, which is easier to
    read. The fit, and anything predicted from all the factors together, stays exactly the same.
    💻 Developer: R = I; repeat Λ* = ΛR; U, s, Vᵀ = svd(Λᵀ(Λ*³ − Λ*·diag(mean of Λ*² per column))); R = UVᵀ; until Σs
    stops rising (relative change < tol). Returns (ΛR, R). No Kaiser row normalisation (as scikit-learn). O(V·k²) per
    step.
    🔬 Technical: maximises Σⱼ [Σᵢ λ*ᵢⱼ⁴/V − (Σᵢ λ*ᵢⱼ²/V)²]·V over orthogonal R (Kaiser 1958), the summed variance of
    squared loadings per factor; the SVD step is the projected-gradient (Procrustes) update. ΛR(ΛR)ᵀ = ΛΛᵀ, so the
    model covariance is unchanged.

    Hand-derived: simple structure turned by 30°, Λ = [[cos 30°, sin 30°], [−sin 30°, cos 30°], [0.5 cos 30°,
    0.5 sin 30°]], turns back: |ΛR| = [[1, 0], [0, 1], [0.5, 0]]. (Λ with every |entry| equal is a stationary point
    of the criterion, so varimax leaves it where it is.)
    """
    L = _X(L)
    k = L.shape[1]
    R, prev = np.eye(k), 0.0
    for _ in range(max_iter):
        Lr = L @ R
        u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - Lr * (Lr ** 2).mean(0)))
        R = u @ vt
        if prev and s.sum() < prev * (1 + tol):
            break
        prev = s.sum()
    return L @ R, R


def fastica(X, k: int, max_iter: int = 2000, tol: float = 1e-6, seed: int = 42) -> dict:
    """Independent component analysis (FastICA): unmix k sources that were added together, by making each as far from
    bell-shaped as possible.

    🗣️ Plain: two people talk at once and two microphones each record a different blend. ICA recovers each voice by
    first rescaling the blends to equal spread (whitening), so this is not a pure turn, and then turning them until
    every output is as unlike a bell curve as it can be, because a mixture of independent sources is closer to a bell
    curve than any one source (the central limit theorem). It finds the sources, but not
    their order, their size or their sign.
    💻 Developer: centre; whiten with PCA to k dimensions (K = D^(−½)Eᵀ, so Z = (X − mean)Kᵀ has identity covariance);
    W ← symmetric-decorrelated random k × k (seeded); repeat W ← E[g(ZWᵀ)ᵀZ] − diag(E[g′(ZWᵀ)])W with g = tanh, then
    W ← (WWᵀ)^(−½)W, until max |1 − |diag(W_new W_oldᵀ)|| < tol. Each source's sign is set so its skew is positive.
    Returns {'mean', 'components' (k × V) = WK, 'n_iter', 'converged'}. O(n·k²) per step after an O(n·V²) whitening.
    🔬 Technical: x = As with independent non-Gaussian sᵢ; maximises Σᵢ (E[G(wᵢᵀz)] − E[G(ν)])² with G = log cosh,
    ν ~ N(0, 1), over orthonormal W (Hyvärinen 1999, symmetric fixed point, locally cubic convergence). Identifiable
    only if at most one source is Gaussian, and only up to permutation, sign and scale. Assumes the sources are
    independent and that there are no more of them than k.

    Hand-derived: two independent ±1 coin flips mixed by a 30° turn (four patients, one per corner) come back as ±1
    on both sources, in some order and sign.
    """
    X = _X(X)
    mean = X.mean(0)
    Xc = X - mean
    vals, vecs = np.linalg.eigh(_cov(Xc))
    vals, vecs = vals[::-1][:k], vecs[:, ::-1][:, :k]
    K = (vecs / np.sqrt(vals)).T
    Z = Xc @ K.T

    def sym(W):
        d, E = np.linalg.eigh(W @ W.T)
        return E @ np.diag(1 / np.sqrt(d)) @ E.T @ W

    W = sym(np.random.default_rng(seed).normal(size=(k, k)))
    converged, it = False, 0
    for it in range(1, max_iter + 1):
        G = np.tanh(Z @ W.T)
        W_new = sym(G.T @ Z / len(Z) - np.diag((1 - G ** 2).mean(0)) @ W)
        lim = np.max(np.abs(np.abs(np.sum(W_new * W, 1)) - 1))
        W = W_new
        if lim < tol:
            converged = True
            break
    comp = W @ K
    S = Xc @ comp.T
    comp *= np.where((S ** 3).mean(0) < 0, -1.0, 1.0)[:, None]
    return {"mean": mean, "components": comp, "n_iter": it, "converged": converged}


def ica_sources(model: dict, X) -> np.ndarray:
    """Each patient's value on each unmixed source.

    🗣️ Plain: apply the unmixing recipe to each patient's record to read off how much of each recovered source it
    holds.
    💻 Developer: (X − mean) @ components.T; O(n·V·k). On the patients the model was fitted on, each source has mean 0
    and variance 1, and the sources are uncorrelated.
    🔬 Technical: ŝ = WK(x − μ); an invertible linear map of the k whitened coordinates, so a model fitted on all k
    sources by unpenalised least squares or logistic regression predicts exactly what it would from the k principal
    component scores.

    Hand-derived: model {'mean': [1, 1], 'components': [[1, 0], [0, 2]]}, x = [3, 2] → [2, 2].
    """
    return (_X(X) - model["mean"]) @ np.asarray(model["components"], float).T


# ── NMF and supervised LDA (08.02.02) ──────────────────────────────────────────────────────────────────────────────────
def nmf(X, k: int, max_iter: int = 5000, tol: float = 1e-5, seed: int = 42, init=None) -> dict:
    """Non-negative matrix factorisation: every patient's record rebuilt as a sum of k non-negative parts, each added in
    a non-negative amount.

    🗣️ Plain: a patch of tissue is treated as layers laid on top of each other, like transparencies on a light box.
    Each *part* is a picture with no negative brightness, and each patient gets a *weight* per part, also never
    negative, saying how strongly that part is laid down. Nothing can be subtracted, so a part cannot cancel another
    one out; parts often come out as pieces of the picture, such as a bright spot in one place, though nothing
    guarantees it, and a different start can give different parts.
    💻 Developer: X ≈ H W with H (n × k) the weights and W (k × p) the parts, one per row. Start: H, W =
    √(mean X / k)·|N(0, 1)| (seeded), or init = (H0, W0). Repeat H ← H ⊙ (XWᵀ) ⊘ (HWWᵀ); W ← W ⊙ (HᵀX) ⊘ (HᵀHW)
    (denominators floored at 1e-12) until the loss ‖X − HW‖²_F falls by less than tol of itself in one step.
    Returns {'components' W, 'weights' H, 'loss', 'n_iter', 'converged'}. O(n·p·k) per step; memory O(n·p).
    Matches scikit-learn's NMF(solver='mu') from the same start.
    🔬 Technical: minimises ‖X − HW‖²_F subject to H, W ≥ 0 elementwise, for X ≥ 0 (Paatero and Tapper 1994; Lee and
    Seung 1999). The multiplicative rules are gradient steps with elementwise step sizes H/(HWWᵀ) and W/(HᵀHW); each
    rule never raises the loss (Lee and Seung 2001, by an auxiliary function), so the loss sequence converges, but the
    limit is not guaranteed to be a global minimum, nor even a stationary point (Lin 2007), and an entry that reaches 0
    stays 0. The problem is non-convex and the factorisation is not unique: HW = (HD)(D⁻¹W) for any positive diagonal
    D, and other invertible maps can keep both factors non-negative, so the parts depend on the start. The loss can
    never be below the rank-k truncated SVD's (Eckart–Young), which drops the sign constraints.

    Hand-derived: X = [[3, 4], [6, 8]], k = 1, start H = [[1], [1]], W = [[1, 1]]: XWᵀ = [7, 14], WWᵀ = 2, so H ← [3.5,
    7]; HᵀX = [52.5, 70], HᵀH = 61.25, so W ← [6/7, 8/7] = [0.857143, 1.142857], and HW = X exactly after one step.
    """
    X = _X(X)
    if (X < 0).any():
        raise ValueError("NMF needs a non-negative table")
    if init is None:
        g, a = np.random.default_rng(seed), np.sqrt(X.mean() / k)
        H, W = a * np.abs(g.normal(size=(len(X), k))), a * np.abs(g.normal(size=(k, X.shape[1])))
    else:
        H, W = (np.array(m, float, copy=True) for m in init)
    xx, prev, converged, it = (X ** 2).sum(), np.inf, False, 0
    for it in range(1, max_iter + 1):
        H *= (X @ W.T) / np.maximum(H @ (W @ W.T), 1e-12)
        XH, HH = H.T @ X, H.T @ H
        W *= XH / np.maximum(HH @ W, 1e-12)
        loss = max(xx - 2 * (XH * W).sum() + (HH * (W @ W.T)).sum(), 0.0)
        if loss == 0 or (np.isfinite(prev) and prev - loss <= tol * prev):
            converged = True
            break
        prev = loss
    return {"components": W, "weights": H, "loss": float(((X - H @ W) ** 2).sum()), "n_iter": it, "converged": converged}


def nmf_weights(X, components) -> np.ndarray:
    """Each patient's non-negative weights on fixed parts: the closest rebuild from the parts with no weight below zero.

    🗣️ Plain: once the parts are fixed, a new patient's patch is matched by laying down each part in the amount that
    rebuilds the patch most closely, with the rule that no part may be laid down a negative amount.
    💻 Developer: for each row x, h = argmin_{h ≥ 0} ‖x − Wᵀh‖₂ by Lawson–Hanson non-negative least squares
    (scipy.optimize.nnls); returns n × k. O(n·p·k²) roughly; memory O(n·k + p·k).
    🔬 Technical: a convex quadratic programme per patient, with a unique minimiser when W has full row rank. The
    Karush–Kuhn–Tucker conditions: hⱼ > 0 ⇒ ∂/∂hⱼ = 0 and hⱼ = 0 ⇒ ∂/∂hⱼ ≥ 0. Using this for the fitted patients as well
    as for new ones puts both on the same footing; nmf's own weights equal it only at an exact stationary point.

    Hand-derived: parts [[1, 0], [0, 1]], x = [3, −2] → [3, 0]; parts [[1, 1]], x = [1, 3] → (1 + 3)/2 = 2.
    """
    from scipy.optimize import nnls
    W = np.atleast_2d(np.asarray(components, float))
    return np.array([nnls(W.T, x)[0] for x in _X(X)])


def lda_directions(X, y) -> dict:
    """Fisher's linear discriminant directions: the axes along which the groups' averages sit furthest apart relative to
    the spread inside each group.

    🗣️ Plain: PCA looks for the direction in which patients differ most, whatever the reason. LDA is told who has the
    condition and looks for the direction that best keeps the two groups apart: far apart on average, with each group
    as tightly bunched as possible. With two groups there is one such direction; with g groups, at most g − 1.
    💻 Developer: B, W = between_within(X, y) (both divide by n); Cholesky W = LLᵀ; eigh(L⁻¹BL⁻ᵀ) → λ, u descending;
    v = L⁻ᵀu, scaled to length 1, sign set so the last group's mean scores above the first's. Returns {'mean',
    'components' ((g − 1) × p, rows), 'ratios' (g − 1,)}. Raises ValueError if W is singular. O(n·p² + p³); memory
    O(p²).
    🔬 Technical: maximises the Rayleigh quotient J(v) = vᵀBv / vᵀWv (Fisher 1936; Rao 1948). Stationary points solve
    Bv = λWv; rank B ≤ g − 1, so at most g − 1 non-zero λ, each the value of J along its v. For two groups B =
    π₀π₁(μ₁ − μ₀)(μ₁ − μ₀)ᵀ and v ∝ W⁻¹(μ₁ − μ₀), the direction of the LDA classifier's weights, J = π₀π₁ Δ² with Δ the
    Mahalanobis distance between the means. J is maximised on the patients used to fit, so on them no direction beats it;
    on new patients it need not hold.

    Hand-derived: [0, 0], [2, 0], [0, 2], [2, 2] (group 0) and [4, 4], [6, 4], [4, 6], [6, 6] (group 1): W = I,
    B = [[4, 4], [4, 4]]; direction [1, 1]/√2, ratio 8/1 = 8.
    """
    X, y = _X(X), np.asarray(y)
    S = between_within(X, y)
    try:
        L = np.linalg.cholesky(S["W"])
    except np.linalg.LinAlgError as e:
        raise ValueError("the within-group covariance is singular: LDA needs more patients than features per spread") from e
    Li = np.linalg.inv(L)
    lam, U = np.linalg.eigh(Li @ S["B"] @ Li.T)
    g = len(np.unique(y)) - 1
    lam, U = lam[::-1][:g], U[:, ::-1][:, :g]
    V = (Li.T @ U).T
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    lab = np.unique(y)
    d = X[y == lab[-1]].mean(0) - X[y == lab[0]].mean(0)
    V *= np.where(V @ d < 0, -1.0, 1.0)[:, None]
    return {"mean": X.mean(0), "components": V, "ratios": np.clip(lam, 0, None)}


def fisher_ratio(X, y, V) -> np.ndarray:
    """Along each axis, the spread between the groups' averages divided by the spread inside the groups.

    🗣️ Plain: score every patient along a direction. If the groups' average scores are far apart compared with how
    much scores vary inside each group, the ratio is large and the direction tells the groups apart; near 0 it does
    not.
    💻 Developer: B, W = between_within(X, y); for each row v of V, (vᵀBv)/(vᵀWv); returns one ratio per row.
    O(n·p² + k·p²).
    🔬 Technical: J(v) = vᵀBv / vᵀWv, Fisher's criterion, invariant to the length and sign of v; B and W with divisor n
    and weights n_g/n, as in between_within. For two groups J = π₀π₁(m₁ − m₀)²/s²_w on the scores.

    Hand-derived: the lda_directions example: along [1, 1] the ratio is 8; along [1, −1] the groups' means coincide,
    so 0; along [1, 0], 4/1 = 4.
    """
    X, y = _X(X), np.asarray(y)
    S = between_within(X, y)
    V = np.atleast_2d(np.asarray(V, float))
    return np.einsum("kp,pq,kq->k", V, S["B"], V) / np.einsum("kp,pq,kq->k", V, S["W"], V)
