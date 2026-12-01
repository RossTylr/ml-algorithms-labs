"""shared.methods.calculus — derivatives, gradients, Jacobians and Hessians by finite differences, the analytic
derivatives of a polynomial and of a least-squares loss, and gradient ascent (module 00, calculus).

Finite differences check an analytic derivative; they do not replace it. Coefficient vectors put the intercept first,
as in shared.methods.regression: beta = [b0, b1, b2, …] means b0 + b1·x + b2·x² + …"""
from __future__ import annotations

import numpy as np

__all__ = ["derivative", "gradient", "jacobian", "hessian", "polynomial_derivative", "mse_gradient", "mse_hessian",
           "gradient_ascent"]


def derivative(f, x, h: float = 1e-5, scheme: str = "central"):
    """Slope of a one-input function at x (or at each x in an array), by a finite difference.

    🗣️ Plain: nudge the dose a tiny amount, see how much the response moves, and divide one by the other. Nudging both
    up and down and splitting the difference (central) is fairer than nudging only up (forward).
    💻 Developer: forward (f(x + h) − f(x)) / h; central (f(x + h) − f(x − h)) / (2h); two calls to f, vectorised
    over x; O(cost of f). Too large an h bends the answer; too small an h drowns it in rounding.
    🔬 Technical: for f with a continuous second derivative, forward truncation error = h·f''(ξ)/2 for some ξ in
    [x, x + h]; for f with a continuous third derivative, central truncation error = h²·f'''(ξ)/6, ξ in [x − h, x + h].
    Rounding adds O(ε|f|/h), ε ≈ 2.2e-16. For a quadratic f, f''' ≡ 0, so the central difference has no truncation error.

    Hand-derived: f(x) = x² at x = 3, h = 0.1: forward (3.1² − 9)/0.1 = 6.1; central (3.1² − 2.9²)/0.2 = 6.0.
    """
    x = np.asarray(x, float)
    if scheme == "forward":
        return (f(x + h) - f(x)) / h
    if scheme == "central":
        return (f(x + h) - f(x - h)) / (2 * h)
    raise ValueError(f"scheme must be 'forward' or 'central', not {scheme!r}")


def gradient(f, x, h: float = 1e-5, scheme: str = "central") -> np.ndarray:
    """Gradient of a scalar function of several inputs: one finite-difference slope per input, the others held still.

    🗣️ Plain: the slope along each input in turn; together they point the way the output rises fastest.
    💻 Developer: for i in range(p): e = unit vector i; g[i] = (f(x + h·e) − f(x − h·e)) / (2h) (or forward);
    2p calls to f (p + 1 forward); O(p) memory.
    🔬 Technical: ∇f(x)ᵢ = ∂f/∂xᵢ; ∇f is normal to the level set through x, and −∇f/‖∇f‖ is the direction of steepest
    descent in the Euclidean norm. Error per component as in `derivative`.

    Hand-derived: f(x, y) = x² + 3y at (1, 2): ∇f = (2x, 3) = (2, 3).
    """
    x = np.asarray(x, float)
    g = np.zeros_like(x)
    fx = f(x) if scheme == "forward" else None                 # forward: f(x) once, so p + 1 calls in all
    for i in range(x.size):
        e = np.zeros_like(x)
        e.flat[i] = h
        g.flat[i] = (f(x + e) - fx) / h if scheme == "forward" else (f(x + e) - f(x - e)) / (2 * h)
    return g


def jacobian(F, x, h: float = 1e-5) -> np.ndarray:
    """Jacobian of a vector-valued function: row j is the gradient of output j.

    🗣️ Plain: when one change moves many outputs at once (every patient's fitted response), the Jacobian is the table
    of how much each output moves per unit of each input.
    💻 Developer: J[:, i] = (F(x + h·eᵢ) − F(x − h·eᵢ)) / (2h); 2p calls to F; an m×p array.
    🔬 Technical: Jⱼᵢ = ∂Fⱼ/∂xᵢ; the chain rule composes Jacobians, J_{g∘F}(x) = J_g(F(x)) · J_F(x).

    Hand-derived: F(x, y) = (x·y, x + y) at (2, 3): J = [[y, x], [1, 1]] = [[3, 2], [1, 1]].
    """
    x = np.asarray(x, float)
    cols = []
    for i in range(x.size):
        e = np.zeros_like(x)
        e.flat[i] = h
        cols.append((np.asarray(F(x + e), float) - np.asarray(F(x - e), float)) / (2 * h))
    return np.column_stack(cols)


def hessian(f, x, h: float = 1e-4) -> np.ndarray:
    """Hessian of a scalar function: the table of second derivatives, by central differences.

    🗣️ Plain: how the slope itself changes — whether the surface curves down like a hilltop, up like a bowl, or down
    one way and up the other like a saddle.
    💻 Developer: H[i, j] = (f(x+hᵢ+hⱼ) − f(x+hᵢ−hⱼ) − f(x−hᵢ+hⱼ) + f(x−hᵢ−hⱼ)) / (4h²); 4p² calls to f; symmetrised.
    Rounding error grows like ε/h², so h is larger than for a first derivative.
    🔬 Technical: Hᵢⱼ = ∂²f/∂xᵢ∂xⱼ, symmetric when f is C². At a stationary point (∇f = 0), all eigenvalues of H < 0 is
    a strict local maximum, all > 0 a strict local minimum, both signs a saddle.

    Hand-derived: f(x, y) = x²·y at (1, 2): H = [[2y, 2x], [2x, 0]] = [[4, 2], [2, 0]].
    """
    x = np.asarray(x, float)
    p = x.size
    H = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            ei, ej = np.zeros_like(x), np.zeros_like(x)
            ei.flat[i], ej.flat[j] = h, h
            H[i, j] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    return (H + H.T) / 2


def polynomial_derivative(beta, x, order: int = 1):
    """Analytic derivative of an intercept-first polynomial b0 + b1·x + b2·x² + … at x.

    🗣️ Plain: the exact slope (order 1) or bend (order 2) of a fitted dose–response curve at any dose, read off its
    coefficients with the power rule — no nudging needed.
    💻 Developer: np.polyder on the reversed coefficients, then np.polyval; O(len(beta)) per x, vectorised over x.
    🔬 Technical: dᵏ/dxᵏ Σⱼ bⱼxʲ = Σ_{j≥k} bⱼ · j!/(j−k)! · x^{j−k} (power rule applied k times).

    Hand-derived: beta = [1, 2, 3] (1 + 2x + 3x²) at x = 2: order 1 gives 2 + 6·2 = 14; order 2 gives 6.
    """
    coefs = np.polyder(np.asarray(beta, float)[::-1], order)
    return np.polyval(coefs, np.asarray(x, float))


def mse_gradient(A, y, beta) -> np.ndarray:
    """Analytic gradient of the mean squared error of a linear-in-coefficients model, by the chain rule.

    🗣️ Plain: for each coefficient, how fast the average squared miss over all patients would change if that
    coefficient were nudged — the direction in which fitting moves the curve.
    💻 Developer: r = y − A @ beta; return −(2/n) · Aᵀ r; O(n·p) time, O(n) memory. A is the design matrix, intercept
    column included (regression.add_intercept).
    🔬 Technical: L(β) = (1/n)‖y − Aβ‖²; ∂L/∂β = (∂L/∂ŷ)(∂ŷ/∂β) = (−(2/n) r)ᵀ A, since the Jacobian of ŷ = Aβ in β is A.

    Hand-derived: A = [[1, 0], [1, 1]], y = [1, 3], beta = [0, 0]: r = [1, 3]; −(2/2)·Aᵀr = −[4, 3] = [−4, −3].
    """
    A, y, beta = np.asarray(A, float), np.asarray(y, float), np.asarray(beta, float)
    return -(2 / len(y)) * A.T @ (y - A @ beta)


def mse_hessian(A) -> np.ndarray:
    """Analytic Hessian of the mean squared error of a linear-in-coefficients model: the same at every beta.

    🗣️ Plain: how the steepness of the fitting error changes as the coefficients move. For a straight-line or
    quadratic fit it never changes, and the error surface is a bowl.
    💻 Developer: (2/n) · AᵀA; O(n·p²) time, O(p²) memory.
    🔬 Technical: ∇²L = (2/n)AᵀA, positive semi-definite, so L is convex; positive definite when A has full column
    rank, giving one minimiser, the least-squares β̂. Its condition number sets how slowly gradient descent converges.

    Hand-derived: A = [[1, 0], [1, 1]]: (2/2)·AᵀA = [[2, 1], [1, 1]].
    """
    A = np.asarray(A, float)
    return (2 / len(A)) * A.T @ A


def gradient_ascent(grad, x0, lr: float, n_steps: int) -> np.ndarray:
    """Climb a function by repeated steps along its gradient; returns the whole path.

    🗣️ Plain: at each visit, move the dose in the direction that raises the response, by an amount proportional to how
    steep the curve is there; repeat. Near the top the slope flattens and the steps shrink.
    💻 Developer: x = x0; path = [x]; repeat n_steps: x = x + lr · grad(x); path.append(x); O(n_steps · cost of grad);
    path has n_steps + 1 rows. Works elementwise on an array of independent one-input starts.
    🔬 Technical: x_{k+1} = x_k + η∇f(x_k). On a concave quadratic with curvature −c (c > 0), the error to the maximiser
    shrinks by the factor |1 − ηc| per step: monotone for η < 1/c, one-step (Newton) at η = 1/c, oscillating for
    1/c < η < 2/c and divergent for η > 2/c.

    Hand-derived: f(x) = −(x − 2)², grad = −2(x − 2), x0 = 0, lr = 0.25, 3 steps: 0 → 1 → 1.5 → 1.75.
    """
    x = np.asarray(x0, float)
    path = [x.copy()]
    for _ in range(n_steps):
        x = x + lr * np.asarray(grad(x), float)
        path.append(x.copy())
    return np.array(path)
