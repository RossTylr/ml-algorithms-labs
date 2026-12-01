"""shared.methods.linalg — vectors, matrices and decompositions from scratch (module 00, linear algebra)."""
from __future__ import annotations

import numpy as np

__all__ = ["dot", "norm", "cosine_similarity", "matmul", "rank", "power_iteration", "eigh_jacobi", "svd_via_eigh", "low_rank",
           "low_rank_stack"]


def _vec(a) -> np.ndarray:
    return np.asarray(a, dtype=float).ravel()


def dot(a, b) -> float:
    """Dot product of two patient vectors.

    🗣️ Plain: multiply two patients' results test by test and add the products; it is large when both are high on the
    same tests.
    💻 Developer: a running sum of a[i] * b[i]; O(d) time, O(1) memory; matches np.dot on 1-D input.
    🔬 Technical: ⟨a, b⟩ = Σᵢ aᵢbᵢ, the standard inner product on ℝᵈ; symmetric and bilinear.

    Hand-derived: dot([1, 2, 3], [4, 5, 6]) = 4 + 10 + 18 = 32.
    """
    a, b = _vec(a), _vec(b)
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {a.shape} vs {b.shape}")
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return float(total)


def norm(a) -> float:
    """Euclidean length of a patient vector.

    🗣️ Plain: how far a patient's results sit from all-zero, measured as a straight line across every test at once.
    💻 Developer: sqrt(dot(a, a)); O(d).
    🔬 Technical: ‖a‖₂ = (Σᵢ aᵢ²)^½, the norm induced by the inner product.

    Hand-derived: norm([3, 4]) = √(9 + 16) = 5.
    """
    return float(np.sqrt(dot(a, a)))


def cosine_similarity(a, b) -> float:
    """Cosine of the angle between two patient vectors: direction alike, whatever the size.

    🗣️ Plain: 1 when two patients' results rise and fall together across the tests, 0 when they are unrelated, −1 when
    one is high wherever the other is low. Doubling every result of one patient does not change it.
    💻 Developer: dot(a, b) / (norm(a) * norm(b)); O(d); raises on a zero vector, whose direction is undefined.
    🔬 Technical: cos θ = ⟨a, b⟩ / (‖a‖₂‖b‖₂) ∈ [−1, 1] by Cauchy–Schwarz; invariant to positive rescaling of either
    vector, not to rescaling one coordinate (test) for both.

    Hand-derived: cosine_similarity([1, 0], [1, 1]) = 1 / (1 · √2) = 0.70710678.
    """
    na, nb = norm(a), norm(b)
    if na == 0 or nb == 0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    return dot(a, b) / (na * nb)


def matmul(A, B) -> np.ndarray:
    """Matrix product by the definition: each entry is a row of A dotted with a column of B.

    🗣️ Plain: to combine a panel of patients (rows) with a set of weightings of the tests (columns), score every patient
    under every weighting.
    💻 Developer: three nested loops; O(n·k·m) time for (n×k)(k×m); np.matmul does the same with BLAS.
    🔬 Technical: (AB)ᵢⱼ = Σₗ AᵢₗBₗⱼ; defined when A's column count equals B's row count; associative, not commutative.

    Hand-derived: matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]) = [[19, 22], [43, 50]].
    """
    A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"inner dimensions differ: {A.shape} @ {B.shape}")
    C = np.zeros((A.shape[0], B.shape[1]))
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            C[i, j] = dot(A[i, :], B[:, j])
    return C


def rank(A, tol: float = 1e-10) -> int:
    """Number of independent columns, by Gaussian elimination with partial pivoting.

    🗣️ Plain: how many of the tests carry information the others do not; a test that is a fixed mix of other tests adds
    nothing and does not count.
    💻 Developer: reduce to row-echelon form, count pivots larger than tol; O(n·d·min(n, d)).
    🔬 Technical: rank(A) = dim col(A) = number of non-zero pivots of the echelon form; in floating point a pivot below
    tol is treated as zero, so the answer depends on tol when columns are nearly dependent.

    Hand-derived: rank([[1, 2], [2, 4]]) = 1 (row two is twice row one); rank of the 3×3 identity = 3.
    """
    M = np.array(A, dtype=float, copy=True)
    n, d = M.shape
    r = 0
    for c in range(d):
        if r == n:
            break
        p = r + int(np.argmax(np.abs(M[r:, c])))
        if abs(M[p, c]) <= tol:
            continue
        M[[r, p]] = M[[p, r]]
        M[r + 1:] -= np.outer(M[r + 1:, c] / M[r, c], M[r])
        r += 1
    return r


def power_iteration(A, n_iter: int = 1000, tol: float = 1e-12, seed: int = 42) -> tuple[float, np.ndarray]:
    """Largest-magnitude eigenvalue and its eigenvector, by repeated multiplication.

    🗣️ Plain: push any starting direction through the matrix again and again; it swings round to the one direction the
    matrix stretches most, and the stretch factor is the eigenvalue.
    💻 Developer: v ← Av / ‖Av‖ until v stops moving; λ = vᵀAv; O(d²) per step.
    🔬 Technical: converges at rate |λ₂/λ₁| per step when |λ₁| > |λ₂| and the start has a component along v₁; it stalls
    when the top two eigenvalues are close.

    Hand-derived: power_iteration([[2, 0], [0, 1]]) → λ = 2, v = ±[1, 0].
    """
    A = np.asarray(A, float)
    v = np.random.default_rng(seed).normal(size=A.shape[0])
    v /= np.linalg.norm(v)
    for _ in range(n_iter):
        w = A @ v
        w /= np.linalg.norm(w)
        if min(np.linalg.norm(w - v), np.linalg.norm(w + v)) < tol:
            v = w
            break
        v = w
    return float(v @ A @ v), v


def eigh_jacobi(A, tol: float = 1e-12, max_sweeps: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """All eigenvalues and eigenvectors of a symmetric matrix, by Jacobi rotations.

    🗣️ Plain: turn the axes a little at a time until the spread of the patients is lined up with them; the amount of
    spread along each lined-up axis is an eigenvalue.
    💻 Developer: repeatedly zero the largest off-diagonal entry with a 2×2 rotation; accumulate the rotations as the
    eigenvector matrix; O(d³) per sweep; returns values descending, vectors as columns.
    🔬 Technical: A = VΛVᵀ for real symmetric A (spectral theorem); each rotation is orthogonal and reduces the
    off-diagonal Frobenius norm, so the iteration converges. Eigenvectors of equal eigenvalues are not unique.

    Hand-derived: eigh_jacobi([[2, 1], [1, 2]]) → values [3, 1]; vectors ±[1, 1]/√2 and ±[1, −1]/√2.
    """
    A = np.array(A, dtype=float, copy=True)
    if not np.allclose(A, A.T):
        raise ValueError("eigh_jacobi needs a symmetric matrix")
    d = A.shape[0]
    V = np.eye(d)
    for _ in range(max_sweeps * d * d):
        off = np.abs(np.triu(A, 1))
        p, q = np.unravel_index(np.argmax(off), off.shape)
        if off[p, q] < tol:
            break
        theta = 0.5 * np.arctan2(2 * A[p, q], A[q, q] - A[p, p])
        c, s = np.cos(theta), np.sin(theta)
        J = np.eye(d)
        J[p, p], J[q, q], J[p, q], J[q, p] = c, c, s, -s
        A = J.T @ A @ J
        V = V @ J
    vals = np.diag(A).copy()
    order = np.argsort(vals)[::-1]
    return vals[order], V[:, order]


def svd_via_eigh(A) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Singular value decomposition built from the eigen-decomposition of AᵀA.

    🗣️ Plain: split a table of patients × tests into layers, biggest first; each layer is one pattern across the tests
    times how strongly each patient shows it.
    💻 Developer: eigh_jacobi(AᵀA) gives V and σ² ; U = AV/σ. Returns U (n×r), s (r,), Vt (r×d) with r = min(n, d);
    U columns for σ = 0 are left as zeros.
    🔬 Technical: A = UΣVᵀ with σᵢ = √λᵢ(AᵀA). Forming AᵀA squares the condition number, so relative accuracy of the
    smallest σ falls as cond(A)² · machine epsilon; at cond(A) ≈ 10 nothing measurable is lost, at 10⁸ it is.

    Hand-derived: svd_via_eigh([[3, 0], [0, 4]]) → s = [4, 3].
    """
    A = np.asarray(A, float)
    vals, V = eigh_jacobi(A.T @ A)
    r = min(A.shape)
    s = np.sqrt(np.clip(vals[:r], 0, None))
    V = V[:, :r]
    U = np.zeros((A.shape[0], r))
    nz = s > 1e-12 * max(s.max(initial=0), 1)
    U[:, nz] = (A @ V[:, nz]) / s[nz]
    return U, s, V.T


def low_rank(A, k: int) -> np.ndarray:
    """Best rank-k approximation: keep the k largest singular layers.

    🗣️ Plain: rebuild the table from only its k strongest patterns; small k saves space and loses detail.
    💻 Developer: U[:, :k] · diag(s[:k]) · Vt[:k]; O(n·d·k) once the SVD is known.
    🔬 Technical: Eckart–Young: Aₖ minimises ‖A − B‖_F over rank(B) ≤ k, with error² = Σ_{i>k} σᵢ². "Best" is in squared
    error over the whole table, not for any one feature such as a small lesion.

    Hand-derived: low_rank([[4, 0], [0, 3]], 1) = [[4, 0], [0, 0]].
    """
    U, s, Vt = svd_via_eigh(A)
    return (U[:, :k] * s[:k]) @ Vt[:k]


def low_rank_stack(X, ks) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Singular values and best rank-k copies of every matrix in a stack (one image patch per patient), for several k.

    🗣️ Plain: do what low_rank does to one patch for a whole archive of patches at once, and for several numbers of
    layers, so the archive can be compared at rank 1, 2, 4 … without splitting each patch again.
    💻 Developer: one batched SVD of the (n, m, d) stack (LAPACK via np.linalg.svd; low_rank's from-scratch route gives
    the same answer and is used for checking); then for each k, Σᵢ≤ₖ sᵢ uᵢ vᵢᵀ per patch. Returns (s, {k: (n, m, d)}),
    s of shape (n, min(m, d)), descending. O(n·m·d·min(m, d)) for the SVDs plus O(n·m·d·k) per k; memory n·m·d per k.
    Storing a rank-k copy of an m×d patch costs k(m + d + 1) numbers, against m·d raw.
    🔬 Technical: Xᵢ = UᵢΣᵢVᵢᵀ for each i; the copy Xᵢ,ₖ = Uᵢ[:, :k]Σᵢ[:k, :k]Vᵢ[:, :k]ᵀ minimises ‖Xᵢ − B‖_F over
    rank(B) ≤ k (Eckart–Young), with ‖Xᵢ − Xᵢ,ₖ‖_F² = Σ_{j>k} σᵢⱼ². A k above min(m, d) returns the matrix itself.

    Hand-derived: low_rank_stack([[[4, 0], [0, 3]], [[1, 1], [1, 1]]], [1]) → s = [[4, 3], [2, 0]];
    rank-1 copies [[4, 0], [0, 0]] and [[1, 1], [1, 1]] (the second matrix already has rank 1).
    """
    A = np.asarray(X, dtype=float)
    if A.ndim == 2:
        A = A[None]
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    out = {}
    for k in ks:
        k = int(k)
        if k < 1:
            raise ValueError("rank k must be at least 1")
        out[k] = np.einsum("nik,nk,nkj->nij", U[..., :k], s[:, :k], Vt[:, :k])
    return s, out
