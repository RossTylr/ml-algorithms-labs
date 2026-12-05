"""shared.methods.classification — logistic regression, nearest neighbours, trees, naive Bayes and the perceptron
from scratch (module 05). Labels are 0/1; coefficient vectors put the intercept first."""
from __future__ import annotations

import re

import numpy as np

__all__ = ["sigmoid", "log_loss", "log_loss_gradient", "log_loss_hessian", "logistic_fit", "logistic_predict_proba",
           "logistic_lambda_max", "logistic_path", "linearly_separable", "knn_predict", "knn_neighbours", "knn_proba",
           "gini", "best_split",
           "gaussian_nb_fit", "gaussian_nb_predict_proba", "word_counts", "multinomial_nb_fit", "bernoulli_nb_fit",
           "complement_nb_fit", "nb_log_joint", "nb_predict_proba", "perceptron"]


def _X(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X[:, None] if X.ndim == 1 else X


def _A(X) -> np.ndarray:
    X = _X(X)
    return np.column_stack([np.ones(len(X)), X])


def sigmoid(z):
    """Squash any score into a probability between 0 and 1.

    🗣️ Plain: turns a risk score that can run from very negative to very positive into a chance between 0 and 1; a
    score of 0 means even odds.
    💻 Developer: 1/(1 + e^−z), computed without overflow for large |z|; vectorised.
    🔬 Technical: σ(z) = 1/(1 + e^−z), the inverse of the log-odds; σ′ = σ(1 − σ).

    Hand-derived: sigmoid(0) = 0.5; sigmoid(ln 3) = 3/4 = 0.75.
    """
    z = np.asarray(z, float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1 + ez)
    return out if out.ndim else float(out)


def log_loss(y, p, eps: float = 1e-15) -> float:
    """Average surprise of the true labels under the predicted probabilities (cross-entropy, natural log).

    🗣️ Plain: punishes a confident wrong answer far more than a hesitant one.
    💻 Developer: −mean(y log p + (1 − y) log(1 − p)), p clipped to [eps, 1 − eps]; O(n).
    🔬 Technical: the negative Bernoulli log-likelihood per observation; minimised in expectation by the true probability.

    Hand-derived: log_loss([1, 0], [0.5, 0.5]) = ln 2 = 0.69314718.
    """
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def log_loss_gradient(X, y, beta, per_patient: bool = False) -> np.ndarray:
    """Gradient of the average log loss of a logistic model: the direction in which the fitting error rises fastest.

    🗣️ Plain: for each weight in the risk score, how much the average penalty for wrong predictions would grow if that
    weight were nudged up. Each patient pushes in proportion to how wrong their predicted risk is.
    💻 Developer: A = [1 | X]; r = sigmoid(A @ beta) − y; mean gradient Aᵀr / n, O(n·d) time; per_patient=True returns
    the n×(d + 1) rows rᵢ·aᵢ instead (their column means are the mean gradient), O(n·d) memory.
    🔬 Technical: ℓᵢ(β) = −yᵢ log σ(aᵢᵀβ) − (1 − yᵢ) log(1 − σ(aᵢᵀβ)); ∇ℓᵢ = (σ(aᵢᵀβ) − yᵢ) aᵢ, since σ′ = σ(1 − σ).
    ‖∇ℓᵢ‖ ≤ ‖aᵢ‖, so the gradient is bounded whatever β is.

    Hand-derived: x = [0, 1], y = [0, 1], beta = [0, 0]: both risks 0.5; rows 0.5·[1, 0] = [0.5, 0] and
    −0.5·[1, 1] = [−0.5, −0.5]; mean [0, −0.25].
    """
    A, y = _A(X), np.asarray(y, float)
    G = (sigmoid(A @ np.asarray(beta, float)) - y)[:, None] * A
    return G if per_patient else G.mean(0)


def log_loss_hessian(X, beta) -> np.ndarray:
    """Hessian of the average log loss of a logistic model: how fast its gradient changes as the weights move.

    🗣️ Plain: how sharply the fitting error curves around the current weights. Patients whose predicted risk is near
    0.5 add the most curve; patients predicted near 0 or 1 add almost none.
    💻 Developer: A = [1 | X]; w = p(1 − p) with p = sigmoid(A @ beta); Aᵀ diag(w) A / n; O(n·d²) time, O(d²) memory.
    🔬 Technical: ∇²L(β) = (1/n) Σᵢ σᵢ(1 − σᵢ) aᵢaᵢᵀ, positive semi-definite (L is convex) and ⪯ AᵀA/(4n), since
    σ(1 − σ) ≤ ¼. Its largest eigenvalue at the minimiser sets the largest step size at which gradient descent can
    settle there (2/λ_max).

    Hand-derived: x = [0, 1], beta = [0, 0]: w = [¼, ¼]; (1/2)·¼·([[1, 0], [0, 0]] + [[1, 1], [1, 1]])
    = [[0.25, 0.125], [0.125, 0.125]].
    """
    A = _A(X)
    p = sigmoid(A @ np.asarray(beta, float))
    return A.T @ (A * (p * (1 - p))[:, None]) / len(A)


def logistic_fit(X, y, lr: float = 0.5, n_iter: int = 20000, l2: float = 0.0) -> np.ndarray:
    """Logistic regression by gradient descent on the log loss, with an optional L2 penalty on the slopes.

    🗣️ Plain: find the weights for each test so that the predicted chance of disease matches who actually had it.
    💻 Developer: β ← β − lr · (Aᵀ(σ(Aβ) − y)/n + l2·[0, β₁…]); O(n·d) per step. With perfectly separated classes and
    l2 = 0 the slopes grow without limit.
    🔬 Technical: maximises Σ yᵢ log σ(aᵢᵀβ) + (1 − yᵢ) log(1 − σ(aᵢᵀβ)) − (l2/2)‖β₁…‖²; convex, so the optimum is
    global; no finite maximiser under separation when l2 = 0.

    Hand-derived: x = [0,0,0,0,1,1,1,1], y = [0,0,0,1,0,1,1,1]: the rate is 1/4 at x = 0 and 3/4 at x = 1, so
    β = [logit ¼, logit ¾ − logit ¼] = [−ln 3, 2 ln 3] = [−1.09861229, 2.19722458].
    """
    A, y = _A(X), np.asarray(y, float)
    beta = np.zeros(A.shape[1])
    pen = np.r_[0.0, np.ones(A.shape[1] - 1)]
    for _ in range(n_iter):
        beta -= lr * (A.T @ (sigmoid(A @ beta) - y) / len(y) + l2 * pen * beta)
    return beta


def logistic_predict_proba(X, beta) -> np.ndarray:
    """Predicted probability of the positive class.

    🗣️ Plain: the model's chance of disease for each patient.
    💻 Developer: sigmoid([1 | X] @ beta); O(n·d).
    🔬 Technical: P̂(y = 1 | x) = σ(β₀ + xᵀβ).

    Hand-derived: logistic_predict_proba([1], [0, ln 3]) = [0.75].
    """
    return np.atleast_1d(sigmoid(_A(X) @ np.asarray(beta, float)))


def logistic_lambda_max(X, y) -> float:
    """The smallest L1 penalty at which a penalised logistic regression keeps no marker at all.

    🗣️ Plain: charge enough for every weight and the risk score drops every marker; each patient is then given the
    clinic's overall share with the disease. This is the charge at which the first marker is just about to come in.
    💻 Developer: max_j |Σᵢ xᵢⱼ(yᵢ − ȳ)| / n over the slope columns; O(n·d).
    🔬 Technical: at β₁… = 0 the intercept's optimum is logit ȳ, and the subgradient condition for slope j is
    |(1/n) Σᵢ xᵢⱼ(ȳ − yᵢ)| ≤ λ; so all slopes are 0 iff λ ≥ ‖Xᵀ(y − ȳ)‖_∞ / n. Not scale-free: standardise X first.

    Hand-derived: x = [0,0,0,0,1,1,1,1], y = [0,0,0,1,0,1,1,1]: ȳ = ½; the x = 1 patients give
    (−½ + ½ + ½ + ½)/8 = 1/8 = 0.125.
    """
    X, y = _X(X), np.asarray(y, float)
    return float(np.abs(X.T @ (y - y.mean())).max() / len(y))


def logistic_path(X, y, lams, penalty: str = "l1", n_iter: int = 20000, tol: float = 1e-10) -> np.ndarray:
    """Penalised logistic regression at each penalty in `lams`, by accelerated proximal gradient with warm starts.

    🗣️ Plain: refit the risk score again and again, each time charging a different amount for large weights. Under a
    heavy enough charge every weight is zero (L1) or close to it (L2), and every patient gets about the clinic's
    average risk; as the charge falls, markers come in. The L1 charge, on each weight's size, holds a weak marker at
    exactly zero; the L2 charge, on each weight's square, only shrinks it, and shares weight between two markers that
    copy each other.
    💻 Developer: A = [1 | X]; L = ‖A‖₂²/(4n) (+ λ for L2); for each λ in the order given, start from the previous β:
    FISTA — z = β + momentum; g = Aᵀ(σ(Az) − y)/n (+ λ·[0, z₁…] for L2); β ← z − g/L, then for L1 each slope is
    soft-thresholded by λ/L; stop when max|Δβ| < tol or after n_iter steps. Returns (len(lams), d + 1), intercept first;
    O(n·d) per step, O(n·d) memory.
    🔬 Technical: β̂(λ) = argmin (1/n) Σᵢ ℓᵢ(β) + λ‖β₁…‖₁ (L1) or + (λ/2)‖β₁…‖₂² (L2), intercept unpenalised; ℓᵢ the
    log loss. Convex; ∇ is L-Lipschitz since the Hessian ⪯ AᵀA/(4n), so FISTA's objective error falls as O(1/k²)
    (Beck and Teboulle 2009). L1 slopes are all 0 iff λ ≥ logistic_lambda_max; L2 at λ is logistic_fit(l2=λ). Without
    a penalty (λ = 0) and with separated classes there is no finite minimiser, and the slopes grow until n_iter; with
    one class only, neither penalty stops the unpenalised intercept running off.

    Hand-derived: x = [0,0,0,0,1,1,1,1], y = [0,0,0,1,0,1,1,1]. The intercept condition gives p₀ + p₁ = 1 (p₀, p₁ the
    risks at x = 0, 1) and the slope condition (p₁ − ¾)/2 + λ·∂pen = 0. L1 at λ = 1/16: p₁ = ¾ − 2λ = 5/8, so
    β = [−ln(5/3), 2 ln(5/3)] = [−0.51082562, 1.02165125]. L2 at λ = 1/(48 ln 2) = 0.03005643: p₁ = 2/3 gives slope
    2 ln 2 and (2/3 − ¾)/2 + λ·2 ln 2 = 0, so β = [−ln 2, 2 ln 2] = [−0.69314718, 1.38629436]. L1 at λ = 1/8: [0, 0].
    """
    if penalty not in ("l1", "l2"):
        raise ValueError("penalty must be 'l1' or 'l2'")
    A, y = _A(X), np.asarray(y, float)
    n, lip = len(y), np.linalg.norm(A, 2) ** 2 / (4 * len(y))
    pen = np.r_[0.0, np.ones(A.shape[1] - 1)]
    beta, out = np.zeros(A.shape[1]), []
    for lam in np.asarray(lams, float):
        L = lip + (lam if penalty == "l2" else 0.0)
        z, prev, t = beta.copy(), beta.copy(), 1.0
        for _ in range(n_iter):
            g = A.T @ (sigmoid(A @ z) - y) / n + (lam * pen * z if penalty == "l2" else 0.0)
            beta = z - g / L
            if penalty == "l1":
                beta = np.where(pen > 0, np.sign(beta) * np.maximum(np.abs(beta) - lam / L, 0.0), beta)
            t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
            z = beta + (t - 1) / t_new * (beta - prev)
            if np.abs(beta - prev).max() < tol:
                break
            prev, t = beta, t_new
        out.append(beta.copy())
    return np.array(out)


def linearly_separable(X, y) -> bool:
    """Whether some straight line (plane) puts every patient with the condition strictly on one side and every patient
    without it on the other.

    🗣️ Plain: if a single ruler-straight cut sorts the sample perfectly, an unpenalised logistic regression has no best
    answer: making the risk score steeper always fits these patients better, so the fit heads for "certain" for
    everyone. A sample with no case at all counts as separated.
    💻 Developer: s = ±1 labels, A = [1 | X]; feasibility linear programme: find β with sᵢ·aᵢᵀβ ≥ 1 for every i
    (scipy.optimize.linprog, HiGHS); True if feasible. O(LP in n constraints, d + 1 variables).
    🔬 Technical: complete separation ⇔ ∃β: sᵢaᵢᵀβ > 0 ∀i ⇔ (by scaling) ∃β: sᵢaᵢᵀβ ≥ 1 ∀i. Under complete
    separation the logistic log-likelihood has no finite maximiser (Albert and Anderson 1984). Quasi-complete
    separation (some sᵢaᵢᵀβ = 0) is not detected; it has probability zero for continuous markers in both classes.

    Hand-derived: x = [0, 1, 2, 3], y = [0, 0, 1, 1] → True (cut at 1.5); x = [0, 2, 1, 3], y = [0, 0, 1, 1] → False;
    AND on {0,1}² → True; XOR on {0,1}² → False; y all 0 → True.
    """
    from scipy.optimize import linprog
    A, s = _A(X), np.where(np.asarray(y) > 0, 1.0, -1.0)
    r = linprog(np.zeros(A.shape[1]), A_ub=-(s[:, None] * A), b_ub=-np.ones(len(s)),
                bounds=[(None, None)] * A.shape[1], method="highs")
    return bool(r.status == 0)


def knn_predict(X_train, y_train, X_test, k: int) -> np.ndarray:
    """k-nearest-neighbour vote, Euclidean distance; ties go to the smaller label.

    🗣️ Plain: label a new patient the way most of the k most similar past patients were labelled.
    💻 Developer: all pairwise distances, argsort, majority of the first k; O(n_test·n_train·d) time and memory. Scale
    the features first: unscaled, the test with the largest units decides who is "near".
    🔬 Technical: ŷ(x) = argmax_c Σ_{i ∈ N_k(x)} 1[yᵢ = c]; consistent as n → ∞ with k → ∞, k/n → 0; degrades in high
    dimension as distances concentrate.

    Hand-derived: train x = [0, 1, 10], y = [0, 0, 1]: query 2 with k = 1 → 0; query 8 with k = 1 → 1; with k = 3 → 0.
    """
    Xtr, Xte, ytr = _X(X_train), _X(X_test), np.asarray(y_train)
    d = np.sqrt(((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1))
    nn = np.argsort(d, axis=1, kind="mergesort")[:, :k]
    labels = np.unique(ytr)
    votes = np.stack([(ytr[nn] == c).sum(1) for c in labels], axis=1)
    return labels[votes.argmax(1)]


def knn_neighbours(X_train, X_query, k: int, loo: bool = False, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """The k nearest training patients to each query patient, nearest first, with their Euclidean distances.

    🗣️ Plain: for each new patient, list the k past patients whose measurements sit closest to theirs, closest first,
    and how far away each one is. "Distance" squares the difference on every measurement, adds them up and takes the
    square root, so a measurement recorded in bigger numbers counts for more. loo=True ("leave one out") asks the
    question of the past patients themselves, each one barred from being its own neighbour.
    💻 Developer: squared distances by ‖q‖² + ‖a‖² − 2q·a in chunks of queries, the k smallest per query by
    argpartition; the chosen k distances are then recomputed exactly from the differences and sorted. loo=True needs
    X_query to be X_train and gives each patient +inf distance to itself. Returns (idx, dist), each n_query × k.
    O(n_query·n_train·d) time, O(chunk·(n_train + k·d) + n_query·k) memory. Ties at the k-th distance are broken arbitrarily.
    🔬 Technical: N_k(x) = the k indices i with the smallest ‖x − xᵢ‖₂ (under loo, over i ≠ the query's own index);
    Euclidean distance weights every column equally in its own units, so it is not invariant to rescaling a column.

    Hand-derived: train x = [0, 1, 10], query 2, k = 2 → idx [1, 0], dist [1, 2]. loo on [0, 1, 10] with k = 1 →
    idx [[1], [0], [1]], dist [[1], [1], [9]].
    """
    A, Q = _X(X_train), _X(X_query)
    if loo and A.shape != Q.shape:
        raise ValueError("loo=True needs X_query to be X_train")
    a2, idx, dist = (A ** 2).sum(1), np.empty((len(Q), k), dtype=np.int64), np.empty((len(Q), k))
    for lo in range(0, len(Q), chunk):
        q = Q[lo:lo + chunk]
        d2 = (q ** 2).sum(1)[:, None] + a2[None, :] - 2 * q @ A.T
        if loo:
            d2[np.arange(len(q)), np.arange(lo, lo + len(q))] = np.inf
        i = np.argpartition(d2, k - 1, axis=1)[:, :k]
        d = np.sqrt(((q[:, None, :] - A[i]) ** 2).sum(-1))
        order = np.argsort(d, axis=1, kind="stable")
        idx[lo:lo + chunk], dist[lo:lo + chunk] = np.take_along_axis(i, order, 1), np.take_along_axis(d, order, 1)
    return idx, dist


def knn_proba(X_train, y_train, X_query, k, loo: bool = False, chunk: int = 512) -> np.ndarray:
    """kNN's risk: the share of the k nearest training patients who have the condition, for one k or for several.

    🗣️ Plain: find the k past patients most like this one and count how many of them had the disease; 3 of 10 gives
    a risk of 0.3. With k = 1 the risk can only be 0 or 1; with k equal to every past patient it is the share with the
    disease among them all, whoever the new patient is.
    💻 Developer: idx = knn_neighbours(X_train, X_query, max(k), loo)[0]; cumulative sums of y_train[idx] along each
    row, divided by k, give every k from one neighbour search. An int k returns a vector of n_query; a list returns
    n_query × len(k). O(n_query·n_train·d) time, O(n_query·max k) memory.
    🔬 Technical: p̂_k(x) = (1/k) Σ_{i ∈ N_k(x)} yᵢ, a local average of the 0/1 labels; for binary labels and odd k,
    p̂_k > ½ is knn_predict's majority vote. Given the neighbours' positions its bias is their mean risk minus p(x)
    and its variance k⁻² Σ p(xᵢ)(1 − p(xᵢ)) ≤ 1/(4k); it is consistent for P(Y = 1 | x) when k → ∞ and k/n → 0
    (Stone 1977).

    Hand-derived: train x = [0, 1, 10], y = [0, 0, 1]: query 8, k = 1 → 1; k = 3 → 1/3. Query 2 with k = [1, 2, 3] →
    [0, 0, 1/3].
    """
    ks = np.atleast_1d(np.asarray(k, dtype=np.int64))
    idx = knn_neighbours(X_train, X_query, int(ks.max()), loo, chunk)[0]
    votes = np.cumsum(np.asarray(y_train, float)[idx], axis=1)[:, ks - 1] / ks
    return votes[:, 0] if np.ndim(k) == 0 else votes


def gini(y) -> float:
    """Gini impurity of a group of labels: the chance two patients drawn at random disagree.

    🗣️ Plain: 0 for a group that is all one diagnosis; highest when diagnoses are evenly mixed.
    💻 Developer: 1 − Σ p_c²; O(n).
    🔬 Technical: G = 1 − Σ_c p_c², maximal at 1 − 1/C for C equally likely classes.

    Hand-derived: gini([0, 0, 1, 1]) = 1 − (¼ + ¼) = 0.5; gini([1, 1]) = 0.
    """
    _, counts = np.unique(np.asarray(y), return_counts=True)
    p = counts / counts.sum()
    return float(1 - (p ** 2).sum())


def best_split(x, y) -> tuple[float, float]:
    """The threshold on one feature that leaves the two sides purest (lowest weighted Gini).

    🗣️ Plain: the single cut-off on one test that best separates the diagnoses — the first question of a decision tree.
    💻 Developer: try the midpoint between each pair of adjacent distinct values; return (threshold, weighted Gini);
    O(n²) as written (O(n log n) with running counts).
    🔬 Technical: argmin_t (n_L/n) G(L_t) + (n_R/n) G(R_t), L_t = {x ≤ t}; greedy, so a tree built from it need not be
    the best tree.

    Hand-derived: best_split([1, 2, 3, 4], [0, 0, 1, 1]) = (2.5, 0.0).
    """
    x, y = np.asarray(x, float), np.asarray(y)
    vals = np.unique(x)
    best = (float("nan"), float("inf"))
    for t in (vals[:-1] + vals[1:]) / 2:
        left, right = y[x <= t], y[x > t]
        g = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
        if g < best[1]:
            best = (float(t), float(g))
    return best


def gaussian_nb_fit(X, y, var_floor: float = 1e-9) -> dict:
    """Naive Bayes with a Normal distribution per feature per class.

    🗣️ Plain: learn, for each diagnosis, the typical value and spread of each test, as if the tests had nothing to do
    with each other.
    💻 Developer: returns {"classes", "priors", "means", "vars"}; variances use ddof=0 and are floored at var_floor;
    O(n·d).
    🔬 Technical: models p(x | c) = Πⱼ N(xⱼ; μ_cj, σ²_cj) — conditional independence of features given the class,
    rarely true, often harmless for ranking and harmful for calibration.

    Hand-derived: X = [0, 2, 4, 6], y = [0, 0, 1, 1] → means [[1], [5]], vars [[1], [1]], priors [0.5, 0.5].
    """
    X, y = _X(X), np.asarray(y)
    classes = np.unique(y)
    return {
        "classes": classes,
        "priors": np.array([np.mean(y == c) for c in classes]),
        "means": np.array([X[y == c].mean(0) for c in classes]),
        "vars": np.array([X[y == c].var(0) for c in classes]) + var_floor,
    }


def gaussian_nb_predict_proba(model: dict, X) -> np.ndarray:
    """Class probabilities from a fitted Gaussian naive Bayes model.

    🗣️ Plain: for a new patient, how well each diagnosis's typical test values fit, weighted by how common it is.
    💻 Developer: log prior + Σ log N(x; μ, σ²) per class, then a stable softmax; O(n·d·C).
    🔬 Technical: P(c | x) ∝ P(c) Πⱼ N(xⱼ; μ_cj, σ²_cj).

    Hand-derived: with the model from X = [0, 2, 4, 6], y = [0, 0, 1, 1], the midpoint x = 3 → [0.5, 0.5].
    """
    X = _X(X)
    m, v = model["means"], model["vars"]
    ll = -0.5 * (np.log(2 * np.pi * v)[None] + (X[:, None, :] - m[None]) ** 2 / v[None]).sum(-1) + np.log(model["priors"])
    ll -= ll.max(1, keepdims=True)
    p = np.exp(ll)
    return p / p.sum(1, keepdims=True)


# ── naive Bayes for words and checklists (05.03.01) ─────────────────────────────────────────────────────────────────
def word_counts(texts, vocab=None) -> tuple[np.ndarray, list[str]]:
    """Bag of words: how many times each word appears in each note.

    🗣️ Plain: turn each free-text note into a tally sheet with one column per word, counting how often the note uses
    it. Word order is thrown away; numbers and punctuation are dropped.
    💻 Developer: tokens = re.findall("[a-z]+", text.lower()); vocab = sorted distinct tokens of `texts` unless given
    (tokens outside a given vocab are ignored); returns (counts, vocab) with counts an int array, n × V; O(total tokens)
    time, O(n·V) memory (dense).
    🔬 Technical: maps note i to xᵢ ∈ ℕ^V with x_ij = number of occurrences of word j, the sufficient statistic of the
    multinomial event model (Manning et al. 2009, ch. 13).

    Hand-derived: word_counts(["Chest pain, chest", "pain 7/10"]) → vocab ['chest', 'pain'], counts [[2, 1], [0, 1]].
    """
    toks = [re.findall(r"[a-z]+", str(t).lower()) for t in texts]
    vocab = sorted({w for tk in toks for w in tk}) if vocab is None else list(vocab)
    col = {w: j for j, w in enumerate(vocab)}
    X = np.zeros((len(toks), len(vocab)), int)
    for i, tk in enumerate(toks):
        for w in tk:
            if w in col:
                X[i, col[w]] += 1
    return X, vocab


def _priors(y, classes) -> np.ndarray:
    return np.array([np.mean(y == c) for c in classes])


def multinomial_nb_fit(X, y, alpha: float = 1.0) -> dict:
    """Multinomial naive Bayes: for each class, how often each word is used, out of all the words that class wrote.

    🗣️ Plain: pool every urgent note into one long note and every routine note into another; for each word, work out
    what share of the urgent pile and of the routine pile it makes up. Add one to every tally first, so that a word
    never seen in one pile is rare there rather than impossible.
    💻 Developer: N_cj = Σ_{i: yᵢ=c} x_ij; θ_cj = (N_cj + α)/(Σ_j N_cj + αV); returns {"kind": "multinomial",
    "classes", "priors", "log_theta"} with log_theta C × V; O(n·V) time, O(C·V) memory.
    🔬 Technical: the multinomial event model p(x | c) ∝ Πⱼ θ_cjˣʲ, words drawn independently given the class (the
    naive assumption); θ̂ is the posterior mean under a symmetric Dirichlet(α) prior (Laplace smoothing at α = 1).

    Hand-derived: X = [[3, 1], [1, 3]], y = [0, 1], α = 1 → θ = [[2/3, 1/3], [1/3, 2/3]], priors [0.5, 0.5].
    """
    X, y = _X(X), np.asarray(y)
    classes = np.unique(y)
    N = np.array([X[y == c].sum(0) for c in classes], float) + alpha
    return {"kind": "multinomial", "classes": classes, "priors": _priors(y, classes),
            "log_theta": np.log(N / N.sum(1, keepdims=True))}


def bernoulli_nb_fit(X, y, alpha: float = 1.0) -> dict:
    """Bernoulli naive Bayes: for each class, the share of its patients with each item ticked on a checklist.

    🗣️ Plain: a symptom checklist, ticked yes or no. For urgent patients, what share had each box ticked; the same for
    routine patients. Unlike the word tally, a box left empty is evidence too: an empty "chest pain" box counts against
    a cardiac story.
    💻 Developer: x binarised as x > 0; p_cj = (#{i: yᵢ=c, x_ij=1} + α)/(n_c + 2α); returns {"kind": "bernoulli",
    "classes", "priors", "p"} with p C × V; O(n·V) time, O(C·V) memory.
    🔬 Technical: p(x | c) = Πⱼ p_cjˣʲ (1 − p_cj)¹⁻ˣʲ, items independent given the class; p̂ is the posterior mean under
    a Beta(α, α) prior.

    Hand-derived: X = [[1, 0], [1, 1], [0, 1], [1, 1]], y = [0, 0, 1, 1], α = 1 → p = [[3/4, 1/2], [1/2, 3/4]].
    """
    X, y = (_X(X) > 0).astype(float), np.asarray(y)
    classes = np.unique(y)
    p = np.array([(X[y == c].sum(0) + alpha) / ((y == c).sum() + 2 * alpha) for c in classes])
    return {"kind": "bernoulli", "classes": classes, "priors": _priors(y, classes), "p": p}


def complement_nb_fit(X, y, alpha: float = 1.0, norm: bool = False) -> dict:
    """Complement naive Bayes (Rennie et al. 2003): word shares estimated from every class except the one scored.

    🗣️ Plain: to judge "urgent", ask how badly the note fits the notes that were *not* urgent. Each class's word shares
    come from the other classes' pooled notes, which are many even when the class itself is rare. The class whose
    complement fits worst wins. No allowance is made for how common each class is.
    💻 Developer: θ̃_cj = (Σ_{i: yᵢ≠c} x_ij + α)/(Σ_{i: yᵢ≠c} Σ_j x_ij + αV); w_cj = log θ̃_cj, divided by Σ_j |w_cj|
    when norm; returns {"kind": "complement", "classes", "w"}; score_c(x) = −Σ_j x_j w_cj via nb_log_joint; O(n·V).
    🔬 Technical: decision argmax_c −Σⱼ xⱼ log θ̃_cj, the class prior dropped. With two classes the complement of one
    class is the other, so θ̃_1 = θ̂_0 and θ̃_0 = θ̂_1: with norm=False, score₁ − score₀ equals the multinomial log-odds
    minus log(π₁/π₀) for every x, the same ranking with the prior removed.

    Hand-derived: X = [[3, 1], [1, 3]], y = [0, 1], α = 1 → w = log [[1/3, 2/3], [2/3, 1/3]]; with norm, each row
    divided by ln 3 + ln 1.5 = 1.5041 → [[−0.7304, −0.2696], [−0.2696, −0.7304]].
    """
    X, y = _X(X), np.asarray(y)
    classes = np.unique(y)
    N = np.array([X[y != c].sum(0) for c in classes], float) + alpha
    w = np.log(N / N.sum(1, keepdims=True))
    if norm:
        w = w / np.abs(w).sum(1, keepdims=True)
    return {"kind": "complement", "classes": classes, "w": w}


def nb_log_joint(model: dict, X, prior: bool = True) -> np.ndarray:
    """Each class's log score for each patient under a fitted naive Bayes model: log prior plus the sum of log
    likelihoods of the features (Gaussian, multinomial, Bernoulli), or the complement score.

    🗣️ Plain: for every class, add up the evidence each feature gives, as if each feature were a separate witness who
    had not spoken to the others, then add how common the class is. The class with the bigger total is the guess.
    💻 Developer: gaussian (a gaussian_nb_fit dict): −½ Σⱼ [log 2πσ²_cj + (x_j − μ_cj)²/σ²_cj]; multinomial: X @ log_θᵀ;
    bernoulli: B @ log pᵀ + (1 − B) @ log(1 − p)ᵀ with B = X > 0; complement: −X @ wᵀ, never a prior. prior=True adds
    log π_c (not to complement). Returns n × C. Log scores from different models of different features add (one prior
    only) to give one naive Bayes model over all of them; O(n·V·C).
    🔬 Technical: log π_c + Σⱼ log p(x_j | c), the unnormalised log posterior; the multinomial coefficient is dropped
    because it does not depend on c. The binary log-odds is row[1] − row[0].

    Hand-derived: multinomial_nb_fit([[3, 1], [1, 3]], [0, 1]) at x = [1, 0] → row[1] − row[0] = ln(1/3) − ln(2/3) =
    −ln 2 = −0.6931; gaussian_nb_fit([0, 2, 4, 6], [0, 0, 1, 1]) at x = 5 → row[1] − row[0] = 16/2 = 8.
    """
    X = _X(X)
    kind = model.get("kind", "gaussian")
    if kind == "gaussian":
        m, v = model["means"], model["vars"]
        ll = -0.5 * (np.log(2 * np.pi * v)[None] + (X[:, None, :] - m[None]) ** 2 / v[None]).sum(-1)
    elif kind == "multinomial":
        ll = X @ model["log_theta"].T
    elif kind == "bernoulli":
        B, p = (X > 0).astype(float), model["p"]
        ll = B @ np.log(p).T + (1 - B) @ np.log(1 - p).T
    elif kind == "complement":
        return -X @ model["w"].T
    else:
        raise ValueError(f"unknown naive Bayes kind {kind!r}")
    return ll + np.log(model["priors"]) if prior else ll


def nb_predict_proba(model: dict, X, priors=None) -> np.ndarray:
    """Class probabilities from any fitted naive Bayes model; priors, if given, replace the ones learned in training.

    🗣️ Plain: turn the class totals into chances that add up to one. If the training notes had a different share of
    urgent patients from the clinic where the model is used, give it the clinic's share instead.
    💻 Developer: L = nb_log_joint(model, X, prior=False) + log(priors or the fitted priors); stable softmax over
    classes; returns n × C; O(n·C) after the log joint. For a complement model the fitted prior is none: priors, if
    given, are added; the softmax of complement scores is a score scaled to 0–1, not a probability model.
    🔬 Technical: P(c | x) = π_c p(x | c)/Σ_k π_k p(x | k). Replacing π by the deployment prevalence is the correct
    adjustment if only the class balance differs between training and use (p(x | c) the same).

    Hand-derived: multinomial_nb_fit([[3, 1], [1, 3]], [0, 1]) → P(1 | [1, 0]) = 1/3, P(1 | [2, 0]) = 1/5; with
    priors [0.2, 0.8], P(1 | [1, 0]) = 2/3. bernoulli_nb_fit([[1, 0], [1, 1], [0, 1], [1, 1]], [0, 0, 1, 1]) →
    P(1 | [1, 0]) = (1/2·1/4)/(3/4·1/2 + 1/2·1/4) = 1/4.
    """
    L = nb_log_joint(model, X, prior=False)
    if priors is not None:
        L = L + np.log(np.asarray(priors, float))
    elif model.get("kind", "gaussian") != "complement":
        L = L + np.log(model["priors"])
    L = L - L.max(1, keepdims=True)
    p = np.exp(L)
    return p / p.sum(1, keepdims=True)


def perceptron(X, y, n_epochs: int = 100, lr: float = 1.0) -> tuple[np.ndarray, list[int]]:
    """Rosenblatt's perceptron: update the weights only on mistakes.

    🗣️ Plain: go through the patients one at a time; whenever the rule gets one wrong, tilt the dividing line towards
    getting that patient right.
    💻 Developer: labels 0/1 mapped to ±1; for each patient, if y·(aᵀβ) ≤ 0 then β ← β + lr·y·a; stops after an epoch
    with no mistakes; returns (beta, mistakes per epoch); O(n·d) per epoch.
    🔬 Technical: on linearly separable data with margin γ and radius R it makes at most (R/γ)² mistakes (Novikoff);
    on non-separable data (XOR) it never settles.

    Hand-derived: on AND over {0,1}² (separable), it reaches an epoch with zero mistakes and predicts [0, 0, 0, 1].
    """
    A, s = _A(X), np.where(np.asarray(y) > 0, 1.0, -1.0)
    beta = np.zeros(A.shape[1])
    mistakes = []
    for _ in range(n_epochs):
        m = 0
        for a, t in zip(A, s):
            if t * (a @ beta) <= 0:
                beta += lr * t * a
                m += 1
        mistakes.append(m)
        if m == 0:
            break
    return beta, mistakes
