"""shared.methods.numerics — floating-point precision, compensated summation, cancellation, condition numbers and least
squares in a chosen precision (module 00, numerical methods, 01).

A float of precision p keeps p significant binary digits: 11 for float16, 24 for float32, 53 for float64. Rounding one
result to the nearest float changes it by at most half a unit in the last place (ulp), a relative change of at most
u = 2⁻ᵖ (the unit roundoff, half the machine epsilon ε = 2¹⁻ᵖ). How far those tiny changes travel to the answer is the
problem's condition number; whether an algorithm keeps the answer as good as the condition number allows is its
stability."""
from __future__ import annotations

from fractions import Fraction

import numpy as np

__all__ = ["machine_epsilon", "running_total", "cancellation_factor", "condition_number", "least_squares",
           "least_squares_exact"]


def machine_epsilon(dtype=np.float64) -> float:
    """The gap between 1 and the next number the format can store, found by halving until 1 + gap rounds back to 1.

    🗣️ Plain: a calculator that keeps only so many digits cannot tell 1 from 1 plus anything smaller than this. Every
    sum it does can be off by up to half this much of the size of the answer.
    💻 Developer: e = 1; while dtype(1) + dtype(e / 2) != dtype(1): e /= 2; return e. O(p) for p significant bits;
    equals np.finfo(dtype).eps.
    🔬 Technical: ε = 2¹⁻ᵖ for a binary format with p significant bits (p = 11, 24, 53 for IEEE 754 half, single,
    double); round-to-nearest gives fl(x) = x(1 + d) with |d| ≤ u = ε/2 (Higham 2002, §2.2).

    Hand-derived: half precision keeps 11 bits, so ε = 2⁻¹⁰ = 0.0009765625; single 2⁻²³; double 2⁻⁵².
    """
    one, e = np.dtype(dtype).type(1), 1.0
    while one + np.dtype(dtype).type(e / 2) != one:
        e /= 2
    return float(e)


def running_total(x, dtype=np.float32, compensated: bool = False) -> np.ndarray:
    """The running total after each dose, kept in the given precision, plainly or with Kahan's compensation.

    🗣️ Plain: a counter that keeps only so many digits drops the part of each small dose that falls below its last
    digit. Kahan's method writes the dropped part on a slip and adds it back with the next dose, so it is not lost.
    💻 Developer: plain: np.cumsum in dtype (sequential, as a device adds one dose at a time). Compensated:
    s = c = 0; for each dose d: y = d − c; t = s + y; c = (t − s) − y; s = t. Returns s after each dose, in dtype.
    O(n) time, O(n) memory; the compensated loop runs in Python, about a second per million doses.
    🔬 Technical: plain recursive summation has error ≤ (n − 1)u Σ|xᵢ| + O(u²); with xᵢ ≥ 0 and the total T far
    larger than each xᵢ, each addition can lose up to ulp(T)/2. Kahan's compensated sum has error ≤ 2u Σ|xᵢ| + O(nu²)
    Σ|xᵢ| (Kahan 1965; Higham 2002, §4.3): the bound no longer grows with n. Rounding is to nearest, ties to even.

    Hand-derived: in half precision the spacing from 2048 to 4096 is 2, so 2048 + 1 is a tie and rounds to 2048
    (ties to even). running_total([2048, 1, 1, 1, 1], float16) = [2048, 2048, 2048, 2048, 2048]; with compensation
    = [2048, 2048, 2050, 2052, 2052], the exact total 2052 at the end.
    """
    x = np.asarray(x, dtype=dtype)
    if not compensated:
        return np.cumsum(x, dtype=dtype)
    f = np.dtype(dtype).type
    s, c, out = f(0), f(0), np.empty(len(x), dtype=dtype)
    for i, d in enumerate(x):
        y = d - c
        t = s + y
        c = (t - s) - y
        s = t
        out[i] = s
    return out


def cancellation_factor(a, b) -> float:
    """How much subtracting b from a magnifies relative errors already in a and b: (|a| + |b|) / |a − b|.

    🗣️ Plain: the dose given in the last hour is today's running total minus the total an hour ago. If both totals
    are large and nearly equal, a tiny slip in either becomes a large share of the small difference.
    💻 Developer: (abs(a) + abs(b)) / abs(a − b); O(1); inf when a == b.
    🔬 Technical: if â = a(1 + d₁), b̂ = b(1 + d₂) with |dᵢ| ≤ δ, then |(â − b̂) − (a − b)| / |a − b| ≤ δ(|a| + |b|) /
    |a − b|: the condition number of subtraction. The subtraction itself is exact when b/2 ≤ a ≤ 2b (Sterbenz 1974),
    so the error it shows was already in a and b (Higham 2002, §1.7).

    Hand-derived: cancellation_factor(1000.5, 1000) = 2000.5 / 0.5 = 4001; cancellation_factor(3, 1) = 4 / 2 = 2.
    """
    a, b = float(a), float(b)
    return float("inf") if a == b else (abs(a) + abs(b)) / abs(a - b)


def condition_number(A) -> float:
    """Ratio of a matrix's largest to smallest singular value: how much it can magnify a small relative change.

    🗣️ Plain: if two of a model's inputs nearly always move together, the data can barely tell their effects apart.
    The condition number says how badly: 10 means a tiny change in the data can move the answer ten times as much,
    a million means a million times as much.
    💻 Developer: s = np.linalg.svd(A, compute_uv=False) in float64; s[0] / s[-1]; inf if s[-1] == 0. O(n·d²).
    🔬 Technical: κ₂(A) = σ_max/σ_min for full column rank. For Ax = b, ‖Δx‖/‖x‖ ≲ κ₂(A)(‖ΔA‖/‖A‖ + ‖Δb‖/‖b‖); for
    least squares the bound adds κ₂(A)² · ‖r‖/(‖A‖‖x‖), and κ₂(AᵀA) = κ₂(A)² (Golub and Van Loan 2013, §5.3).

    Hand-derived: condition_number(diag(1, 0.001)) = 1 / 0.001 = 1000; condition_number(identity) = 1.
    """
    s = np.linalg.svd(np.asarray(A, float), compute_uv=False)
    return float("inf") if s[-1] == 0 else float(s[0] / s[-1])


def _design(X, dtype):
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    return np.column_stack([np.ones(len(X)), X]).astype(dtype)


def least_squares(X, y, method: str = "qr", dtype=np.float64, alpha: float = 0.0) -> np.ndarray:
    """Least squares (ridge when alpha > 0) with an intercept, solved by the normal equations or by QR, in one precision.

    🗣️ Plain: fit the line that misses the patients' outcomes by least, squared and added up. The normal equations
    square the problem's condition number before solving; QR does not. A ridge term adds alpha times the squared
    slopes to what is minimised, which pulls near-duplicate inputs' weights together and makes the problem better
    conditioned.
    💻 Developer: A = [1 | X] cast to dtype; D = diag(0, 1, …, 1) (the intercept is not penalised).
    'normal': np.linalg.solve(AᵀA + αD, Aᵀy) (LU, in dtype). 'qr': Householder QR of [A; √α·D[1:]], then solve
    R β = Qᵀ[y; 0]. Returns float64 [b0, b1, …]. O(n·d²) either way; QR does about twice the work.
    🔬 Technical: argmin_β ‖y − Aβ‖² + α‖β₁:‖². Normal equations: forward error ~ κ₂(A)²u. Householder QR is backward
    stable: the computed β solves a nearby problem with ‖ΔA‖ ≲ d·n·u‖A‖, so forward error ~ κ₂(A)u +
    κ₂(A)²u‖r‖/(‖A‖‖β‖) (Higham 2002, §20). The ridge system's condition number is (σ₁² + α)/(σ_d² + α) when the
    columns are centred.

    Hand-derived: least_squares([0, 1, 2], [1, 3, 5]) = [1, 2] (y = 1 + 2x exactly), by either method and in either
    precision; least_squares([−1, 1], [−1, 1], alpha=2): AᵀA + αD = [[2, 0], [0, 4]], Aᵀy = [0, 2], so [0, 0.5].
    """
    dt = np.dtype(dtype).type
    A, y = _design(X, dtype), np.asarray(y, float).astype(dtype)
    d = A.shape[1]
    D = np.eye(d, dtype=dtype)
    D[0, 0] = 0
    if method == "normal":
        return np.linalg.solve(A.T @ A + dt(alpha) * D, A.T @ y).astype(float)
    if method != "qr":
        raise ValueError(f"method must be 'normal' or 'qr', not {method!r}")
    if alpha:
        A = np.vstack([A, np.sqrt(dt(alpha)) * D[1:]])
        y = np.concatenate([y, np.zeros(d - 1, dtype=dtype)])
    Q, R = np.linalg.qr(A)
    return np.linalg.solve(R, Q.T @ y).astype(float)


def least_squares_exact(X, y, alpha: float = 0.0) -> np.ndarray:
    """The same intercept-plus-ridge least squares solved with exact fractions: the answer with no rounding at all.

    🗣️ Plain: do the sums with whole fractions, never rounding, so the answer is the one the data really imply. Every
    rounded method is judged against it.
    💻 Developer: every float64 entry is an exact fraction; form AᵀA + αD and Aᵀy exactly with fractions.Fraction,
    solve by Gauss–Jordan elimination, round the answer once to float64. O(n·d²) big-number operations; about 0.01 s
    for 400 patients and 5 columns.
    🔬 Technical: β* = (AᵀA + αD)⁻¹Aᵀy over ℚ, with α converted exactly from its float64 value; the only error is the
    final rounding, |fl(β*ᵢ) − β*ᵢ| ≤ u|β*ᵢ|.

    Hand-derived: least_squares_exact([0, 1, 2], [1, 3, 5]) = [1, 2]; least_squares_exact([−1, 1], [−1, 1],
    alpha=2) = [0, 0.5].
    """
    A = [[Fraction(v) for v in row] for row in _design(X, np.float64)]
    yf = [Fraction(float(v)) for v in np.asarray(y, float)]
    n, d = len(A), len(A[0])
    a = Fraction(float(alpha))
    M = [[sum(A[k][i] * A[k][j] for k in range(n)) + (a if i == j and i > 0 else 0) for j in range(d)]
         + [sum(A[k][i] * yf[k] for k in range(n))] for i in range(d)]
    for c in range(d):
        p = next(r for r in range(c, d) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        for r in range(d):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [u - f * v for u, v in zip(M[r], M[c])]
    return np.array([float(M[i][d] / M[i][i]) for i in range(d)])
