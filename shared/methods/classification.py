"""shared.methods.classification — logistic regression, nearest neighbours, trees, naive Bayes, the perceptron, the
support vector machine, linear and quadratic discriminant analysis, nearest (shrunken) centroids and Gaussian process
classification from scratch (module 05). Labels are 0/1;
coefficient vectors put the intercept first."""
from __future__ import annotations

import re

import numpy as np

__all__ = ["sigmoid", "log_loss", "log_loss_gradient", "log_loss_hessian", "logistic_fit", "logistic_predict_proba",
           "logistic_lambda_max", "logistic_path", "linearly_separable", "logistic_separated", "knn_predict",
           "knn_neighbours", "knn_proba",
           "gini", "best_split", "split_scores", "tree_fit", "tree_apply", "tree_predict_proba", "ccp_path", "tree_prune",
           "tree_rules",
           "gaussian_nb_fit", "gaussian_nb_predict_proba", "word_counts", "multinomial_nb_fit", "bernoulli_nb_fit",
           "complement_nb_fit", "nb_log_joint", "nb_predict_proba", "perceptron", "online_fit", "svm_kernel", "svm_fit", "svm_decision",
           "lda_fit", "qda_fit", "da_log_joint", "da_predict_proba", "centroid_fit", "centroid_scores",
           "centroid_predict_proba", "centroid_rates", "sigmoid_normal_mean", "gpc_laplace", "gpc_predict", "gpc_fit",
           "gpc_sample", "gpc_sample_predict"]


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


def logistic_separated(X, y) -> np.ndarray:
    """Which patients an unpenalised logistic regression pushes towards a risk of exactly 0 or 1: True for each patient
    whom some combination of its columns separates. If any is True, the model has no finite best fit.

    🗣️ Plain: the model looks for the weights that make these patients' outcomes most likely. If some mix of the
    columns points the right way for a few patients and the wrong way for nobody, turning that mix up always fits
    better, so its weights grow for ever and those few patients' risks run to 0 or 1. One GP practice whose patients
    all stayed long is enough, even the practice left without a column as the reference.
    💻 Developer: s = ±1 labels, A = [1 | X], each column divided by its largest absolute value; linear programme over
    (β, t): maximise Σ tᵢ subject to sᵢ·aᵢᵀβ ≥ tᵢ and 0 ≤ tᵢ ≤ 1, β free (scipy.optimize.linprog, HiGHS, sparse
    constraints); returns t > 0.5, one boolean per patient. O(LP in n constraints, n + d + 1 variables).
    🔬 Technical: the log-likelihood has a finite maximiser iff no β has sᵢaᵢᵀβ ≥ 0 ∀i with > 0 for some i, that is,
    neither complete nor quasi-complete separation (Albert and Anderson 1984); it is unique iff A has full column rank,
    which is not checked here. Such β form a convex cone, so one of them separates every patient that any of them does
    and, scaled up, reaches tᵢ = 1 for each: the optimum counts them. All True is complete separation, the only kind
    linearly_separable detects.

    Hand-derived: x = [0, 1, 1, 2], y = [0, 0, 1, 1]: the cut at 1 is wrong for nobody and leaves the two patients at 1
    on the line → [True, False, False, True]; x = [0, 2, 1, 3], same y → nobody. Practices a, b, c with outcomes [1, 1],
    [0, 1], [0, 1], one-hot with a dropped: no single column separates, but intercept 1, b −1, c −1 gives a's two
    patients +1 and everyone else 0 → only a's two are True; with a's outcomes [0, 1] → nobody.
    """
    from scipy import sparse
    from scipy.optimize import linprog
    A, s = _A(X), np.where(np.asarray(y) > 0, 1.0, -1.0)
    size = np.abs(A).max(0)
    S = sparse.csr_matrix(s[:, None] * (A / np.where(size > 0, size, 1.0)))
    n, d = S.shape
    r = linprog(np.r_[np.zeros(d), -np.ones(n)], A_ub=sparse.hstack([-S, sparse.identity(n)], format="csr"),
                b_ub=np.zeros(n), bounds=[(None, None)] * d + [(0, 1)] * n, method="highs")
    if r.status != 0:                                  # feasible at 0 and bounded by n, so only a numerical failure
        raise RuntimeError(f"linear programme not solved: {r.message}")
    return r.x[d:] > 0.5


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


def _bits(counts) -> float:
    p = np.asarray(counts, float)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def split_scores(y, branch) -> dict:
    """How much one split purifies a group of patients, by four yardsticks: Gini decrease, information gain, split
    information and gain ratio.

    🗣️ Plain: a question sorts patients into branches. Gini impurity and entropy both measure how mixed the diagnoses
    are (0 when everyone shares one); the gain is how much the question lowers that mix. Information gain flatters a
    question with many answers, because tiny branches are pure by accident; split information measures how finely the
    question chops the group, and gain ratio divides the gain by it, so chopping alone earns little.
    💻 Developer: y 0/1 labels, branch any labels (2 for a yes/no split, k for a k-way split); child impurities are
    averaged with weights n_b/n; returns {"gini", "gini_after", "gini_gain", "entropy", "entropy_after", "info_gain",
    "split_info", "gain_ratio"}, entropies in bits; O(n log n) for the grouping.
    🔬 Technical: with branch shares w_b = n_b/n, ΔG = G(S) − Σ_b w_b G(S_b); IG = H(S) − Σ_b w_b H(S_b) = I(Y; B);
    SI = H(B) = −Σ_b w_b log₂ w_b; GR = IG/SI (Quinlan 1993), NaN when SI = 0. A k-way split into singletons has
    IG = H(S) and SI = log₂ n.

    Hand-derived: y = [0, 0, 1, 1]. branch [0, 0, 1, 1]: Gini 0.5 → 0, IG 1, SI 1, GR 1. branch [0, 1, 2, 3]: IG 1,
    SI 2, GR 0.5. branch [0, 1, 0, 1]: ΔG 0, IG 0, SI 1, GR 0.
    """
    y = np.asarray(y)
    _, inv = np.unique(np.asarray(branch), return_inverse=True)
    w = np.bincount(inv) / len(y)
    kids = [y[inv == k] for k in range(len(w))]
    ent = lambda v: _bits(np.unique(v, return_counts=True)[1])
    g_after = float(sum(wk * gini(v) for wk, v in zip(w, kids)))
    h_after = float(sum(wk * ent(v) for wk, v in zip(w, kids)))
    ig, si = ent(y) - h_after, _bits(np.bincount(inv))
    return {"gini": gini(y), "gini_after": g_after, "gini_gain": gini(y) - g_after, "entropy": ent(y),
            "entropy_after": h_after, "info_gain": ig, "split_info": si, "gain_ratio": ig / si if si > 0 else float("nan")}


def _gini_split(X, y, min_leaf: int) -> tuple[int, float, float]:
    """(feature, threshold, weighted Gini) of the best binary split of one node; feature −1 if none is allowed."""
    n, c = len(y), int(y.sum())
    nl = np.arange(1, n)
    nr = n - nl
    best = (-1, float("nan"), float("inf"))
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j], kind="stable")
        xs, cl = X[o, j], np.cumsum(y[o])[:-1]
        ok = (xs[1:] > xs[:-1]) & (nl >= min_leaf) & (nr >= min_leaf)
        if not ok.any():
            continue
        g = np.where(ok, 2 * (cl * (1 - cl / nl) + (c - cl) * (1 - (c - cl) / nr)) / n, np.inf)
        k = int(np.argmin(g))
        if g[k] < best[2] - 1e-12:
            best = (j, float((xs[k] + xs[k + 1]) / 2), float(g[k]))
    return best


def tree_fit(X, y, max_depth: int | None = None, min_leaf: int = 1) -> dict:
    """A classification tree grown greedily (CART): at each node, the one yes/no question that most lowers Gini impurity.

    🗣️ Plain: ask the single question (one test, one cut-off) that best separates patients with the disease from
    those without; then ask the next best question inside each half, and so on, until a group is all one diagnosis,
    too small to split, or the depth limit is reached. The share with the disease in each final group (a leaf) is the
    risk given to every patient who lands there.
    💻 Developer: depth-first with a stack. At each node and each feature: sort the node's values, keep running counts
    of cases, score every midpoint between distinct values in one vector pass; keep the lowest weighted Gini, ties to
    the lowest feature, then the lowest threshold; x ≤ threshold goes left. Returns flat arrays in sklearn's tree_
    layout: feature (−1 at a leaf), threshold, left, right, n, n1 (cases), depth, impurity (Gini), node 0 the root,
    each node before its children (preorder). O(d·n log n) per level of depth; memory O(nodes).
    🔬 Technical: node t splits on argmin_{j,s} (n_L G(L) + n_R G(R))/n_t, s at midpoints of the sorted xⱼ, with
    n_L, n_R ≥ min_leaf; it stops when G(t) = 0, depth = max_depth, or no split lowers G. Greedy: each split is the best
    given its ancestors, not jointly (Breiman et al. 1984; ESL §9.2). The partition is unchanged by any strictly
    increasing transform of a feature, so scaling does not matter.

    Hand-derived: X = [[1], [2], [3], [4]], y = [0, 0, 1, 1]: the root splits feature 0 at 2.5 (Gini 0.5 → 0);
    feature [0, −1, −1], left [1, −1, −1], right [2, −1, −1], n [4, 2, 2], n1 [2, 0, 2], depth [0, 1, 1].
    """
    X, y = _X(X), np.asarray(y).astype(np.int64)
    cols = {k: [] for k in ("feature", "threshold", "left", "right", "n", "n1", "depth", "impurity")}
    stack = [(np.arange(len(y)), 0, -1, "left")]
    while stack:
        idx, d, parent, side = stack.pop()
        node, nt, ct = len(cols["n"]), len(idx), int(y[idx].sum())
        if parent >= 0:
            cols[side][parent] = node
        g = 2 * (ct / nt) * (1 - ct / nt)
        for k, v in zip(cols, (-1, float("nan"), -1, -1, nt, ct, d, g)):
            cols[k].append(v)
        if (max_depth is not None and d >= max_depth) or ct in (0, nt) or nt < 2 * min_leaf:
            continue
        j, t, gs = _gini_split(X[idx], y[idx], min_leaf)
        if j < 0 or gs >= g - 1e-12:
            continue
        cols["feature"][node], cols["threshold"][node] = j, t
        m = X[idx, j] <= t
        stack += [(idx[~m], d + 1, node, "right"), (idx[m], d + 1, node, "left")]
    return {k: np.asarray(v, float if k in ("threshold", "impurity") else np.int64) for k, v in cols.items()}


def tree_apply(tree: dict, X, max_depth: int | None = None) -> np.ndarray:
    """The node each patient ends in: a leaf, or the node where a depth limit stops them.

    🗣️ Plain: answer the tree's questions for each patient, from the first down, and note the group they finish in.
    💻 Developer: all patients descend together, one level per pass: x[feature] ≤ threshold → left, else right; with
    max_depth they stop at that depth, which gives exactly the tree tree_fit would grow with that max_depth, since a
    node's split never depends on the limit. O(n·depth).
    🔬 Technical: returns t(x) with x ∈ region R_t; nodes at depth max_depth are treated as leaves.

    Hand-derived: the tree from tree_fit's example sends [[0], [2.5], [3]] to nodes [1, 1, 2]; with max_depth 0, to [0, 0, 0].
    """
    X = _X(X)
    node = np.zeros(len(X), dtype=np.int64)
    f, t, L, R, D = (tree[k] for k in ("feature", "threshold", "left", "right", "depth"))
    while True:
        go = f[node] >= 0
        if max_depth is not None:
            go &= D[node] < max_depth
        if not go.any():
            return node
        i = np.flatnonzero(go)
        nd = node[i]
        node[i] = np.where(X[i, f[nd]] <= t[nd], L[nd], R[nd])


def tree_predict_proba(tree: dict, X, max_depth: int | None = None) -> np.ndarray:
    """Each patient's risk: the share with the disease among the past patients in their leaf.

    🗣️ Plain: find the patient's group and read off how many of the past patients in that group had the disease.
    💻 Developer: leaf = tree_apply(tree, X, max_depth); return n1[leaf] / n[leaf]. O(n·depth).
    🔬 Technical: p̂(x) = n₁(t(x))/n(t(x)), the maximum-likelihood Bernoulli estimate in the region; with pure leaves it
    is 0 or 1, so the Brier score of an unpruned tree on its own past patients is 0.

    Hand-derived: the tree from tree_fit's example gives [[0], [3]] the risks [0, 1], and at max_depth 0 both get 0.5.
    """
    leaf = tree_apply(tree, X, max_depth)
    return tree["n1"][leaf] / tree["n"][leaf]


def _weakest_links(tree: dict):
    """Yield (alpha, pruned node, total leaf impurity, leaves) for the full tree (alpha 0, node −1), then after each
    weakest-link prune, one node at a time (ties to the lowest node), until only the root is left. Nodes are in
    preorder, so a node's subtree is the slice [k, k + size_k)."""
    f, L, R = tree["feature"], tree["left"], tree["right"]
    r = tree["n"] / tree["n"][0] * tree["impurity"]           # R(t) = (n_t/N)·G(t)
    inner = np.flatnonzero(f >= 0)
    parent = np.full(len(f), -1)
    parent[L[inner]], parent[R[inner]] = inner, inner
    size, Rs, Ls = np.ones(len(f), np.int64), r.copy(), np.ones(len(f), np.int64)
    for i in inner[::-1]:                                     # children before parents
        size[i], Rs[i], Ls[i] = 1 + size[L[i]] + size[R[i]], Rs[L[i]] + Rs[R[i]], Ls[L[i]] + Ls[R[i]]
    live, alpha, node = f >= 0, 0.0, -1                       # live: internal and still reachable
    while True:
        yield alpha, node, float(Rs[0]), int(Ls[0])
        cand = np.flatnonzero(live)
        if not len(cand):
            return
        g = (r[cand] - Rs[cand]) / (Ls[cand] - 1)
        k = int(np.argmin(g))
        alpha, node = max(float(g[k]), 0.0), int(cand[k])
        live[node:node + size[node]] = False
        dR, dL, a = r[node] - Rs[node], Ls[node] - 1, node
        while a >= 0:                                         # the pruned node and its ancestors
            Rs[a], Ls[a], a = Rs[a] + dR, Ls[a] - dL, parent[a]


def ccp_path(tree: dict) -> dict:
    """The cost-complexity pruning path: the penalties at which weakest-link pruning removes each branch.

    🗣️ Plain: charge a fee for every leaf. At a fee of zero, the full tree wins. Raise the fee and, one at a time, the
    branch that buys the least purity per extra leaf is cut back to a single leaf, until only the first group is left.
    💻 Developer: R(t) = (n_t/N)·Gini(t); for each internal node, g(t) = (R(t) − R(T_t)) / (|leaves(T_t)| − 1); prune
    the smallest (ties to the lowest node), update its ancestors, repeat. Returns {"alpha", "impurity" (total leaf R),
    "leaves", "node" (pruned node, −1 first)}; on the same tree, the same path as sklearn's
    cost_complexity_pruning_path. O(nodes) per prune, O(nodes·leaves) in all; memory O(nodes).
    🔬 Technical: minimises R_α(T) = Σ_{leaves} R(t) + α|T̃| over subtrees of the full tree; the minimisers are nested and
    change only at the recorded α (Breiman et al. 1984, §3.3; ESL §9.2.2). Here R is Gini-weighted, as in sklearn;
    Breiman's original R is the misclassification rate.

    Hand-derived: X = [[1], [2], [3], [4]], y = [0, 1, 1, 1]: the root (Gini 0.375) splits at 1.5, then nothing. R(root)
    = 0.375, R(leaves) = 0; one extra leaf, so g = 0.375: alpha [0, 0.375], impurity [0, 0.375], leaves [2, 1].
    """
    steps = list(_weakest_links(tree))
    return {"alpha": np.array([s[0] for s in steps]), "node": np.array([s[1] for s in steps]),
            "impurity": np.array([s[2] for s in steps]), "leaves": np.array([s[3] for s in steps])}


def tree_prune(tree: dict, alpha: float, path: dict | None = None) -> dict:
    """The subtree cost-complexity pruning keeps at penalty alpha, as a tree of its own.

    🗣️ Plain: cut back every branch whose extra leaves do not buy at least alpha of purity each.
    💻 Developer: follow ccp_path's weakest links while their alpha ≤ the given alpha, turn those nodes into leaves,
    then copy the reachable nodes in preorder into fresh arrays. Pass path=ccp_path(tree) to prune one tree at many
    alphas: each call is then O(nodes). The result works with tree_apply, tree_predict_proba, ccp_path and tree_rules
    like any tree.
    🔬 Technical: T(α) = the smallest minimiser of R_α(T) among subtrees of the full tree; α = 0 gives the full tree
    and α ≥ the path's last value gives the root alone.

    Hand-derived: for ccp_path's example, tree_prune(tree, 0.3) keeps 2 leaves and tree_prune(tree, 0.375) keeps the
    root alone (n [4], n1 [3]).
    """
    path = ccp_path(tree) if path is None else path
    over = np.flatnonzero(path["alpha"] > alpha + 1e-15)
    leaf = tree["feature"] < 0
    leaf[path["node"][1:over[0] if len(over) else len(path["node"])]] = True
    keep, stack = [], [0]
    while stack:
        i = stack.pop()
        keep.append(i)
        if not leaf[i]:
            stack += [int(tree["right"][i]), int(tree["left"][i])]
    new = {old: k for k, old in enumerate(keep)}
    out = {k: v[keep].copy() for k, v in tree.items()}
    for k, old in enumerate(keep):
        if leaf[old]:
            out["feature"][k], out["threshold"][k], out["left"][k], out["right"][k] = -1, np.nan, -1, -1
        else:
            out["left"][k], out["right"][k] = new[int(tree["left"][old])], new[int(tree["right"][old])]
    return out


def tree_rules(tree: dict, names, digits: int = 2) -> list[str]:
    """The tree written out as nested if-then lines, one per node, each leaf with its count and share.

    🗣️ Plain: the decision rule on paper, as a clinician would read it: question, then the answer for each branch.
    💻 Developer: preorder walk; an internal node gives two lines, "name ≤ t" and "name > t", each followed by its
    subtree indented four spaces; a leaf gives "→ n1 of n with the disease (share)". O(nodes).
    🔬 Technical: each root-to-leaf path is a conjunction of axis-aligned half-spaces; the leaves partition the
    feature space.

    Hand-derived: the tree from tree_fit's example with names ["x"] gives ["x ≤ 2.50", "    → 0 of 2 with the disease
    (0.00)", "x > 2.50", "    → 2 of 2 with the disease (1.00)"].
    """
    def walk(i, pad):
        if tree["feature"][i] < 0:
            n, c = int(tree["n"][i]), int(tree["n1"][i])
            return [f"{pad}→ {c} of {n} with the disease ({c / n:.{digits}f})"]
        nm, t = names[int(tree["feature"][i])], tree["threshold"][i]
        return ([f"{pad}{nm} ≤ {t:.{digits}f}"] + walk(int(tree["left"][i]), pad + "    ")
                + [f"{pad}{nm} > {t:.{digits}f}"] + walk(int(tree["right"][i]), pad + "    "))
    return walk(0, "")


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


def online_fit(X, y, rule: str = "perceptron", lr: float = 1.0, C: float = np.inf, schedule: str = "constant") -> dict:
    """One pass over a stream of patients, in arrival order: score each patient with the current line, then update it.

    🗣️ Plain: patients arrive one at a time. Before the rule learns from a patient it gives its answer, so every
    answer is an honest test on someone it has not seen. Then it moves its dividing line. The perceptron moves the line
    only when the answer was wrong, by a fixed amount. Passive-aggressive (PA) moves it just far enough that this
    patient would now be clearly right, however many patients came before, but never more than a cap C. Stochastic
    gradient descent (SGD) on the logistic loss moves it after every patient, a little: more for a confident wrong
    answer, less for a hesitant right one; the step η sets how much.
    💻 Developer: A = [1 | X], s = ±1 for labels 0/1, β = 0; for t = 1..n: m = aₜᵀβ (stored as score), then
    β ← β + kₜ·sₜ·aₜ with kₜ = lr·[sₜm ≤ 0] (rule "perceptron"), min(C, max(0, 1 − sₜm)/‖aₜ‖²) ("pa"), or
    ηₜ·σ(−sₜm) ("sgd"; ηₜ = lr for schedule "constant", lr/√t for "invsqrt"). Returns dict(beta, path (n + 1, d + 1):
    β before patient 1 and after each patient, score (n,), step k (n,), mistake (n,) = sₜm ≤ 0, a tie counted wrong).
    O(n·d) time; the model is O(d) memory, the stored path O(n·d).
    🔬 Technical: the perceptron is SGD with step lr on max(0, −s·aᵀβ); from β = 0 every β is lr times the lr = 1 β, so
    its answers do not depend on lr. If some unit u gives sᵢaᵢᵀu ≥ γ > 0 for all i and ‖aᵢ‖ ≤ R, it makes at most
    (R/γ)² mistakes in any order (Novikoff 1962); without separability there is no such bound and it never settles.
    PA-I (Crammer et al. 2006) solves min ½‖β′ − β‖² + Cξ s.t. s·aᵀβ′ ≥ 1 − ξ, ξ ≥ 0, in closed form τ = min(C, ℓ/‖a‖²)
    with hinge loss ℓ = max(0, 1 − s·aᵀβ); when 0 < τ < C the patient's margin after the step is exactly 1. SGD takes one
    step on log(1 + e^(−s·aᵀβ)), whose gradient has norm at most ‖a‖; with ηₜ ∝ 1/√t the regret against the best
    fixed β grows as O(√n) for convex Lipschitz losses over a bounded set of β (Zinkevich 2003); a constant η never
    settles on noisy labels but keeps tracking.

    Hand-derived: X = [[1, 0], [0, 1]], y = [1, 0]. perceptron: two mistakes, path (0, 0, 0) → (1, 1, 0) → (0, 1, −1).
    pa, C = ∞: τ = 1/2 then (1 + 1/2)/2 = 3/4, β = (−0.25, 0.5, −0.75), and patient 2's margin after is exactly 1;
    C = 0.5: β = (0, 0.5, −0.5). sgd, lr 1, constant: k = σ(0) = 0.5, then σ(0.5) = 0.62245933, β = (−0.12245933,
    0.5, −0.62245933); invsqrt: second k = σ(0.5)/√2 = 0.44014. One perceptron epoch of `perceptron` gives the same β.
    """
    if rule not in ("perceptron", "pa", "sgd"):
        raise ValueError(f"rule must be 'perceptron', 'pa' or 'sgd', not {rule!r}")
    A, s = _A(X), np.where(np.asarray(y) > 0, 1.0, -1.0)
    beta = np.zeros(A.shape[1])
    path, score, step = np.empty((len(A) + 1, A.shape[1])), np.empty(len(A)), np.empty(len(A))
    path[0] = beta
    for t, (a, st) in enumerate(zip(A, s), 1):
        m = float(a @ beta)
        if rule == "perceptron":
            k = lr * float(st * m <= 0)
        elif rule == "pa":
            k = min(C, max(0.0, 1.0 - st * m) / float(a @ a))
        else:
            k = (lr if schedule == "constant" else lr / np.sqrt(t)) * sigmoid(-st * m)
        beta = beta + k * st * a
        path[t], score[t - 1], step[t - 1] = beta, m, k
    return {"beta": beta, "path": path, "score": score, "step": step, "mistake": s * score <= 0}


# ── support vector machines ─────────────────────────────────────────────────────────────────────────────────────────
_SVM_TAU = 1e-12  # LIBSVM's floor for a non-positive curvature in the two-patient step


def svm_kernel(A, B, kind: str = "linear", degree: int = 2, gamma: float = 1.0, coef0: float = 1.0) -> np.ndarray:
    """The kernel matrix: how alike each patient in A is to each patient in B, by the rule an SVM compares them with.

    🗣️ Plain: an SVM never looks at a patient alone, only at how alike two patients are. The linear kernel multiplies
    their measurements and adds up (the dot product). The polynomial kernel takes that, adds 1 and squares it, which
    gives exactly the dot product of six made-up measurements built from the two real ones (each one, each squared, and
    their product); so a straight line among the made-up measurements is a curve among the real ones. The RBF (radial
    basis function) kernel is 1 for identical patients and falls towards 0 as they move apart; gamma sets how fast.
    💻 Developer: linear A·Bᵀ; poly (A·Bᵀ + coef0)^degree; rbf exp(−gamma·‖a − b‖²) with ‖a − b‖² = ‖a‖² + ‖b‖² − 2a·b
    clipped at 0. Returns n_A × n_B. O(n_A·n_B·d) time, O(n_A·n_B) memory.
    🔬 Technical: K(u, v) = u·v; (u·v + c)^d (Cortes and Vapnik 1995, eq. 37); exp(−γ‖u − v‖²). Each satisfies Mercer's
    condition, so K(u, v) = φ(u)·φ(v) for some feature map φ: for d = 2, c = 1 in two dimensions
    φ(u) = (1, √2u₁, √2u₂, u₁², u₂², √2u₁u₂); for the rbf, φ has infinitely many coordinates.

    Hand-derived: u = [1, 2], v = [3, 4]: linear 11; poly (11 + 1)² = 144, and φ(u)·φ(v) = 1 + 6 + 16 + 9 + 64 + 48 =
    144; rbf with γ = 0.5: ‖u − v‖² = 8, so e⁻⁴ = 0.018316.
    """
    A, B = _X(A), _X(B)
    G = A @ B.T
    if kind == "linear":
        return G
    if kind == "poly":
        return (G + coef0) ** degree
    if kind == "rbf":
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * G
        return np.exp(-gamma * np.maximum(d2, 0.0))
    raise ValueError("kind must be 'linear', 'poly' or 'rbf'")


def _svm_step(a, G, Q, QD, s, Cv, i, j) -> None:
    """LIBSVM's exact two-variable update of α_i, α_j (Solver::Solve), clipped to the box; updates a and G in place."""
    ai, aj = a[i], a[j]
    if s[i] != s[j]:
        quad = QD[i] + QD[j] + 2 * Q[i, j]
        delta, diff = (-G[i] - G[j]) / (quad if quad > 0 else _SVM_TAU), a[i] - a[j]
        a[i] += delta
        a[j] += delta
        if diff > 0 and a[j] < 0:
            a[j], a[i] = 0.0, diff
        elif diff <= 0 and a[i] < 0:
            a[i], a[j] = 0.0, -diff
        if diff > Cv[i] - Cv[j]:
            if a[i] > Cv[i]:
                a[i], a[j] = Cv[i], Cv[i] - diff
        elif a[j] > Cv[j]:
            a[j], a[i] = Cv[j], Cv[j] + diff
    else:
        quad = QD[i] + QD[j] - 2 * Q[i, j]
        delta, tot = (G[i] - G[j]) / (quad if quad > 0 else _SVM_TAU), a[i] + a[j]
        a[i] -= delta
        a[j] += delta
        if tot > Cv[i]:
            if a[i] > Cv[i]:
                a[i], a[j] = Cv[i], tot - Cv[i]
        elif a[j] < 0:
            a[j], a[i] = 0.0, tot
        if tot > Cv[j]:
            if a[j] > Cv[j]:
                a[j], a[i] = Cv[j], tot - Cv[j]
        elif a[i] < 0:
            a[i], a[j] = 0.0, tot
    G += Q[i] * (a[i] - ai) + Q[j] * (a[j] - aj)


def svm_fit(X, y, C=1.0, kernel: str = "linear", degree: int = 2, gamma: float = 1.0, coef0: float = 1.0,
            tol: float = 1e-3, max_iter: int = 1_000_000) -> dict:
    """The soft-margin support vector machine, fitted by solving its dual with sequential minimal optimisation (SMO).

    🗣️ Plain: draw the boundary between two diagnoses that leaves the widest empty corridor (the margin) either side
    of it. Only the patients on the corridor's edge, inside it or on the wrong side (the support vectors) set its
    direction: removing any other patient keeps the direction, and the place too unless no support vector sits exactly
    on the edge (then b is a midpoint that other patients help bound, and it can shift). C is the price of each unit
    by which a patient falls short of the corridor's edge: a large C buys a narrow corridor with few patients inside; a small C a wide
    corridor with many inside, each support vector's say (α) capped at C.
    💻 Developer: labels 0/1 → s = ±1; K = svm_kernel(X, X); Q = ssᵀ∘K; α = 0, G = −1 (the dual's gradient). Repeat:
    i = the patient whose α can still move and whose −sᵢGᵢ is largest; j = the partner that gives the largest
    second-order fall in the dual (Fan, Chen and Lin 2005, as in LIBSVM); solve the two-variable problem exactly, clip
    to [0, Cᵢ], update G with two rows of Q. Stop when the largest violation m − M < tol. b is the mean over free
    support vectors (0 < α < C), else the midpoint of the feasible interval. C may be one number or one per patient
    (class weights). Returns dict(alpha, b, sv, coef = αₛᵥ·sₛᵥ, X_sv, s, C, kernel settings, w (linear kernel only),
    norm_w, dual, n_iter, converged). O(n²) memory for K, O(n) per iteration; no shrinking or caching.
    🔬 Technical: primal min_{w,b,ξ} ½‖w‖² + Σ Cᵢξᵢ s.t. sᵢ(w·φ(xᵢ) + b) ≥ 1 − ξᵢ, ξᵢ ≥ 0 (Cortes and Vapnik 1995,
    eq. 24 with σ = 1 and F(u) = u). Dual max_α Σαᵢ − ½ΣΣαᵢαⱼsᵢsⱼK(xᵢ, xⱼ) s.t. Σαᵢsᵢ = 0, 0 ≤ αᵢ ≤ Cᵢ;
    w = Σαᵢsᵢφ(xᵢ). KKT: αᵢ = 0 ⇒ sᵢf(xᵢ) ≥ 1; 0 < αᵢ < Cᵢ ⇒ sᵢf(xᵢ) = 1; αᵢ = Cᵢ ⇒ sᵢf(xᵢ) ≤ 1. A convex QP; SMO
    with second-order working-set selection converges to a tol-approximate optimum (Chen, Fan and Lin 2006). The margin
    width is 2/‖w‖, ‖w‖² = ΣΣαᵢαⱼsᵢsⱼKᵢⱼ; at the optimum the dual equals the primal.

    Hand-derived: hard margin (C = 1000) on X = [0,0], [1,0], [0,1], [−1,−1], [0,−1] (y = 0) and [2,2], [3,2], [2,3],
    [3,3], [4,1] (y = 1): support vectors [1,0], [0,1], [2,2] with α = 2/9, 2/9, 4/9; w = (2/3, 2/3), b = −5/3,
    margin 2/‖w‖ = 3/√2 = 2.1213, dual = ½‖w‖² = 4/9. Soft margin x = [−1, 1], y = [0, 1], C = 0.1: α = [0.1, 0.1]
    (both capped), w = 0.2, b = 0, primal = dual = 0.18. XOR [0,0], [0,1], [1,0], [1,1] (y = 0, 1, 1, 0), poly degree
    2, C = 100: α = 10/3, 8/3, 8/3, 2 and b = −1.
    """
    X = _X(X)
    s = np.where(np.asarray(y) > 0, 1.0, -1.0)
    n = len(s)
    Cv = np.broadcast_to(np.asarray(C, float), (n,)).astype(float)
    K = svm_kernel(X, X, kernel, degree, gamma, coef0)
    Q = s[:, None] * s[None, :] * K
    QD = np.diag(Q).copy()
    a, G = np.zeros(n), -np.ones(n)
    it, converged = 0, False
    while it < max_iter:
        up = ((s > 0) & (a < Cv)) | ((s < 0) & (a > 0))
        low = ((s < 0) & (a < Cv)) | ((s > 0) & (a > 0))
        v = -s * G
        vu = np.where(up, v, -np.inf)
        i = int(vu.argmax())
        if vu[i] - np.where(low, v, np.inf).min() < tol:
            converged = True
            break
        quad = QD[i] + QD - 2 * s[i] * s * Q[i]
        obj = np.where(low & (v < vu[i]), -((vu[i] - v) ** 2) / np.where(quad > 0, quad, _SVM_TAU), np.inf)
        _svm_step(a, G, Q, QD, s, Cv, i, int(obj.argmin()))
        it += 1
    yG = s * G
    free = (a > 0) & (a < Cv)
    if free.any():
        rho = yG[free].mean()
    else:
        ub_m = ((a >= Cv) & (s < 0)) | ((a <= 0) & (s > 0))
        lb_m = ((a >= Cv) & (s > 0)) | ((a <= 0) & (s < 0))
        rho = (np.min(yG[ub_m], initial=np.inf) + np.max(yG[lb_m], initial=-np.inf)) / 2
    sv = np.flatnonzero(a > 0)
    coef = a[sv] * s[sv]
    norm_w = float(np.sqrt(max(coef @ K[np.ix_(sv, sv)] @ coef, 0.0)))
    return {"alpha": a, "b": float(-rho), "sv": sv, "coef": coef, "X_sv": X[sv], "s": s, "C": Cv, "kernel": kernel,
            "degree": degree, "gamma": gamma, "coef0": coef0, "w": coef @ X[sv] if kernel == "linear" else None,
            "norm_w": norm_w, "dual": float(a.sum() - 0.5 * norm_w ** 2), "n_iter": it, "converged": converged}


def svm_decision(model: dict, X) -> np.ndarray:
    """An SVM's score for each patient: positive means diagnosis 1, and ±1 are the edges of the margin.

    🗣️ Plain: a new patient's score is a vote by the support vectors alone, each counted by its say (α) and by how
    alike it is to the new patient (the kernel), plus a fixed offset (b). The sign gives the diagnosis. The size says
    how far the patient sits from the boundary, in units where the corridor's edges are at −1 and +1. It is not a
    probability.
    💻 Developer: f = svm_kernel(X, X_sv) @ coef + b, coef = αₛᵥ·sₛᵥ; O(n·n_sv·d) time and memory.
    🔬 Technical: f(x) = Σ_{i∈SV} αᵢsᵢK(xᵢ, x) + b; the distance from the boundary in feature space is f(x)/‖w‖. The
    score orders patients but carries no calibration: Platt (1999) fits a sigmoid to it for that.

    Hand-derived: the hard-margin model in svm_fit's example (w = (2/3, 2/3), b = −5/3): f([1, 1]) = −1/3, f([2, 2]) =
    1, f([0, 0]) = −5/3.
    """
    K = svm_kernel(X, model["X_sv"], model["kernel"], model["degree"], model["gamma"], model["coef0"])
    return K @ model["coef"] + model["b"]


# ── discriminant analysis (05.06.01) ────────────────────────────────────────────────────────────────────────────────
def _da_groups(X, y):
    """Classes, counts, means and within-class scatter matrices Σᵢ(xᵢ − μ_c)(xᵢ − μ_c)ᵀ."""
    X, y = _X(X), np.asarray(y)
    classes = np.unique(y)
    n = np.array([int(np.sum(y == c)) for c in classes])
    means = np.array([X[y == c].mean(0) for c in classes])
    scatter = np.array([(X[y == c] - m).T @ (X[y == c] - m) for c, m in zip(classes, means)])
    return X, classes, n, means, scatter


def lda_fit(X, y) -> dict:
    """Linear discriminant analysis: one bell-shaped cloud per diagnosis, every cloud the same shape (one shared
    covariance matrix), each centred on its own mean.

    🗣️ Plain: learn each diagnosis's typical panel (its mean) and one shared pattern of spread and of how the tests rise
    and fall together (the covariance), pooled from every patient. Because the spread is shared, the line where the two
    diagnoses are equally likely is straight.
    💻 Developer: μ_c = class means; Σ = Σ_c Σ_{i∈c}(xᵢ − μ_c)(xᵢ − μ_c)ᵀ/(n − K), the pooled within-class covariance
    with the unbiased divisor; π_c = n_c/n. Returns {"kind": "lda", "classes", "n", "priors", "means", "pooled", "covs"
    (the pooled matrix once per class)}, and for two classes "w" = Σ⁻¹(μ₁ − μ₀) and "b" = −½(μ₁ + μ₀)ᵀw + log(π₁/π₀),
    so the log-odds is b + xᵀw. Raises ValueError if n − K < d or Σ is singular. O(n·d² + d³) time, O(K·d²) memory.
    🔬 Technical: the plug-in rule for x | c ~ N(μ_c, Σ): log P(1 | x)/P(0 | x) = (μ₁ − μ₀)ᵀΣ⁻¹x − ½(μ₁ᵀΣ⁻¹μ₁ −
    μ₀ᵀΣ⁻¹μ₀) + log(π₁/π₀), linear in x (Fisher 1936). The log-odds has d + 1 free numbers; the fit estimates
    K·d + d(d + 1)/2 + K − 1. The population w equals the Bayes log-odds slope whenever that slope is linear and the
    within-class covariance is shared; Normality is sufficient, not necessary.

    Hand-derived: X = [0, 2, 4, 6], y = [0, 0, 1, 1] → means [1], [5]; pooled variance (1 + 1 + 1 + 1)/(4 − 2) = 2;
    w = 4/2 = 2, b = −½·6·2 = −6; P(1 | x = 4) = σ(2) = 0.88079708. Two markers: [0,0], [2,0], [0,2], [2,2] (y = 0)
    and [4,4], [6,4], [4,6], [6,6] (y = 1) → pooled 8/6·I = 4/3·I, w = (3, 3), b = −18.
    """
    X, classes, n, means, scatter = _da_groups(X, y)
    N, d, K = len(X), X.shape[1], len(classes)
    if N - K < d:
        raise ValueError(f"{N} patients in {K} classes leave {N - K} degrees of freedom for {d} features; LDA needs n − K ≥ d")
    pooled = scatter.sum(0) / (N - K)
    if np.linalg.matrix_rank(pooled) < d:
        raise ValueError("the pooled covariance is singular: some feature is an exact combination of others")
    model = {"kind": "lda", "classes": classes, "n": n, "priors": n / N, "means": means, "pooled": pooled,
             "covs": np.repeat(pooled[None], K, 0)}
    if K == 2:
        w = np.linalg.solve(pooled, means[1] - means[0])
        model["w"], model["b"] = w, float(-0.5 * (means[1] + means[0]) @ w + np.log(n[1] / n[0]))
    return model


def qda_fit(X, y) -> dict:
    """Quadratic discriminant analysis: one bell-shaped cloud per diagnosis, each with its own shape (its own
    covariance matrix).

    🗣️ Plain: learn each diagnosis's typical panel and, separately for each diagnosis, its own pattern of spread and of
    how the tests rise and fall together. Because the spreads may differ, the line where the two diagnoses are equally
    likely can curve. Each diagnosis needs more patients than there are tests, or its spread cannot be pinned down.
    💻 Developer: μ_c = class means; Σ_c = Σ_{i∈c}(xᵢ − μ_c)(xᵢ − μ_c)ᵀ/(n_c − 1); π_c = n_c/n. Returns {"kind":
    "qda", "classes", "n", "priors", "means", "covs"}. Raises ValueError if any class has n_c ≤ d patients (Σ_c then
    has rank at most n_c − 1 < d) or a singular Σ_c. O(n·d² + K·d³) time, O(K·d²) memory.
    🔬 Technical: the plug-in rule for x | c ~ N(μ_c, Σ_c): log P(1 | x)/P(0 | x) = −½ log(|Σ₁|/|Σ₀|) − ½(x −
    μ₁)ᵀΣ₁⁻¹(x − μ₁) + ½(x − μ₀)ᵀΣ₀⁻¹(x − μ₀) + log(π₁/π₀), quadratic in x with matrix −½(Σ₁⁻¹ − Σ₀⁻¹). Its
    log-odds has 1 + d + d(d + 1)/2 free numbers; the fit estimates K·d + K·d(d + 1)/2 + K − 1. When Σ₀ = Σ₁ the
    population rule is LDA's and the quadratic matrix is 0, but its estimate is not, and when the classes differ in size
    it is biased too: E[Σ̂_c⁻¹] = (n_c − 1)/(n_c − d − 2)·Σ⁻¹ for Normal x (statistics.inverse_cov_inflation).

    Hand-derived: X = [0, 2, 3, 5, 7], y = [0, 0, 1, 1, 1] → means 1 and 5, variances 2 and 4, priors 0.4 and 0.6;
    log-odds at x = 3 = ln 1.5 − ½ ln 4 + ½ ln 2 − 4/8 + 4/4 = 0.55889152, so P(1 | 3) = 0.63619602. A class of 2
    patients in 2 features raises ValueError.
    """
    X, classes, n, means, scatter = _da_groups(X, y)
    d = X.shape[1]
    for c, nc in zip(classes, n):
        if nc <= d:
            raise ValueError(f"class {c} has {nc} patients for {d} features: its covariance is singular; QDA needs at least d + 1 = {d + 1} per class")
    covs = scatter / (n - 1)[:, None, None]
    for c, S in zip(classes, covs):
        if np.linalg.matrix_rank(S) < d:
            raise ValueError(f"class {c}'s covariance is singular")
    return {"kind": "qda", "classes": classes, "n": n, "priors": n / len(X), "means": means, "covs": covs}


def da_log_joint(model: dict, X) -> np.ndarray:
    """Each class's log prior plus the log of its Normal density at each patient, under a fitted LDA or QDA model.

    🗣️ Plain: for each diagnosis, how typical the patient's panel is of that diagnosis's cloud, judged by the
    distance from its centre in that cloud's own units of spread, plus how common the diagnosis is.
    💻 Developer: per class, L = cholesky(Σ_c); z = L⁻¹(x − μ_c); out[:, c] = log π_c − ½(d log 2π + 2 Σ log diag L +
    ‖z‖²). Returns n × K. The binary log-odds is out[:, 1] − out[:, 0]. O(K·(d³ + n·d²)) time, O(n·K + d²) memory.
    🔬 Technical: log π_c + log N(x; μ_c, Σ_c); ‖z‖² = (x − μ_c)ᵀΣ_c⁻¹(x − μ_c) is the squared Mahalanobis distance.
    For LDA every Σ_c is the pooled Σ, so the d log 2π, log|Σ| and xᵀΣ⁻¹x terms cancel between classes.

    Hand-derived: lda_fit([0, 2, 4, 6], [0, 0, 1, 1]) at x = 4 → ln 0.5 − ½ ln(4π) − 9/4 = −4.20865930 and
    ln 0.5 − ½ ln(4π) − 1/4 = −2.20865930; their difference is 2 = b + w·4.
    """
    X = _X(X)
    d = X.shape[1]
    out = np.empty((len(X), len(model["classes"])))
    for k, (m, S, p) in enumerate(zip(model["means"], model["covs"], model["priors"])):
        L = np.linalg.cholesky(S)
        z = np.linalg.solve(L, (X - m).T)
        out[:, k] = np.log(p) - 0.5 * (d * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + (z ** 2).sum(0))
    return out


def da_predict_proba(model: dict, X) -> np.ndarray:
    """Class probabilities from a fitted LDA or QDA model.

    🗣️ Plain: turn each diagnosis's score into chances that add up to one.
    💻 Developer: stable softmax of da_log_joint over classes; returns n × K; O(n·K) after the log joint.
    🔬 Technical: P(c | x) = π_c N(x; μ_c, Σ_c)/Σ_k π_k N(x; μ_k, Σ_k), the posterior if the Normal model and the
    priors hold; a plug-in estimate, so its calibration rests on how well μ, Σ and π were estimated.

    Hand-derived: lda_fit([0, 2, 4, 6], [0, 0, 1, 1]) → P(1 | 3) = 0.5, P(1 | 4) = σ(2) = 0.88079708;
    qda_fit([0, 2, 3, 5, 7], [0, 0, 1, 1, 1]) → P(1 | 3) = 0.63619602.
    """
    L = da_log_joint(model, X)
    L = L - L.max(1, keepdims=True)
    p = np.exp(L)
    return p / p.sum(1, keepdims=True)


# ── nearest (shrunken) centroids (05.08.01) ─────────────────────────────────────────────────────────────────────────
def centroid_fit(X, y, shrink: float = 0.0, s0: float | None = 0.0) -> dict:
    """Nearest (shrunken) centroids: each diagnosis's average panel (its centroid), with every marker's gap from the
    overall average pulled towards 0 by `shrink` (Tibshirani, Hastie, Narasimhan and Chu 2002).

    🗣️ Plain: average the past patients with the disease, and separately those without, marker by marker: two
    "typical patients". Shrinkage then asks, marker by marker, whether the gap between a group's average and everyone's
    average is bigger than chance would give; a gap smaller than the threshold is set to nothing, and a bigger one is
    cut down by the threshold. A marker whose gaps all vanish no longer counts.
    💻 Developer: x̄_kj class means, x̄_j overall mean; s_j² = Σ_k Σ_{i∈k}(x_ij − x̄_kj)²/(n − K), the pooled
    within-class variance; m_k = √(1/n_k − 1/n); t_kj = (x̄_kj − x̄_j)/(m_k(s_j + s0)); t'_kj = sign(t_kj)·max(|t_kj| −
    shrink, 0); centroid c_kj = x̄_j + m_k(s_j + s0)t'_kj. s0=None uses the median s_j (Tibshirani's default). Returns
    {"classes", "n", "priors", "overall", "s", "s0", "m", "t", "t_shrunk", "centroids", "active"} (active: any t'_kj ≠ 0
    for marker j). shrink = 0 gives the plain class means. O(n·d) time, O(K·d) memory.
    🔬 Technical: t_kj is a t-like statistic for centroid k against the overall centroid on marker j; soft thresholding
    at Δ is the lasso's solution for an orthogonal design, so a marker leaves once Δ ≥ max_k |t_kj|. With Δ = 0 and
    s0 = 0 the scoring rule (centroid_scores) is diagonal linear discriminant analysis: the Gaussian Bayes rule when the
    markers are independent within each class with a shared variance, and not otherwise.

    Hand-derived: X = [0, 2, 4, 6, 8], y = [0, 0, 0, 1, 1] → means 2 and 7, overall 4; pooled variance (8 + 2)/(5 − 2)
    = 10/3; m = √(2/15), √(3/10), so m_k·s = 2/3 and 1; t = −3, +3. shrink = 1 → t' = −2, +2 → centroids 4 − 4/3 =
    2.6666667 and 6; shrink = 3 → both 4, marker inactive.
    """
    X, classes, n, means, scatter = _da_groups(X, y)
    N, K = len(X), len(classes)
    overall = X.mean(0)
    s = np.sqrt(np.diag(scatter.sum(0)) / (N - K))
    s0 = float(np.median(s)) if s0 is None else float(s0)
    if np.any(s + s0 <= 0):
        raise ValueError("a marker has zero within-class spread and s0 = 0: its standardised gap is undefined")
    m = np.sqrt(1 / n - 1 / N)
    t = (means - overall) / (m[:, None] * (s + s0))
    ts = np.sign(t) * np.maximum(np.abs(t) - shrink, 0.0)
    return {"classes": classes, "n": n, "priors": n / N, "overall": overall, "s": s, "s0": s0, "m": m, "t": t,
            "t_shrunk": ts, "centroids": overall + m[:, None] * (s + s0) * ts, "active": np.any(ts != 0, axis=0)}


def centroid_scores(model: dict, X, prior: bool = True) -> np.ndarray:
    """Each patient's squared standardised distance to each centroid, less twice the log of the class's share.

    🗣️ Plain: how far the patient's panel sits from each typical patient, marker by marker in units of that marker's
    usual spread, squared and added up. The nearer typical patient wins. Counting how common each diagnosis is
    (prior=True) handicaps the rarer one, so a patient must sit clearly nearer to it to be called.
    💻 Developer: Z = (x − c_k)/(s + s0) per class; out[:, k] = Σ_j Z²_kj − 2·log π_k (the log term only if prior).
    Returns n × K; the call is argmin over k. O(n·K·d) time and memory.
    🔬 Technical: D²_k(x) − 2 log π_k (Tibshirani et al. 2002, eq. 3). Under x | k ~ N(c_k, diag((s + s0)²)) this is
    −2 log[π_k N(x; c_k, ·)] up to a constant shared by every class, so argmin is the Bayes rule for that model.

    Hand-derived: centroid_fit([0, 2, 4, 6], [0, 0, 1, 1]) (pooled variance 2) at x = 4 → D² = 9/2 = 4.5 and 1/2 =
    0.5; with prior (π = ½ each) 4.5 + 2 ln 2 = 5.88629436 and 1.88629436.
    """
    X = _X(X)
    Z = (X[:, None, :] - model["centroids"][None]) / (model["s"] + model["s0"])
    out = (Z ** 2).sum(2)
    return out - 2 * np.log(model["priors"]) if prior else out


def centroid_predict_proba(model: dict, X, prior: bool = True) -> np.ndarray:
    """Class probabilities from the centroid distances.

    🗣️ Plain: turn "how much nearer to one typical patient than the other" into chances that add up to one.
    💻 Developer: softmax over classes of −½(D²_k − min_l D²_l) + log π_k (the log term only if prior); subtracting
    each patient's smallest D² first keeps it stable and makes classes with identical centroids tie exactly, so a fit
    whose markers have all been shrunk away gives every patient the same risk. Returns n × K; O(n·K·d).
    🔬 Technical: P(k | x) = π_k exp(−½D²_k)/Σ_l π_l exp(−½D²_l); for two classes the log-odds is ½(D²₀ − D²₁) +
    log(π₁/π₀), linear in x. It is the posterior only when the diagonal Normal model holds; correlated markers are
    each counted in full, so their evidence is added more than once.

    Hand-derived: centroid_fit([0, 2, 4, 6], [0, 0, 1, 1]) → P(1 | 4) = σ(2) = 0.88079708, as LDA. X = [0, 2, 4, 6,
    8], y = [0, 0, 0, 1, 1] at x = 5: D² = 2.7 and 1.2 → log-odds 0.75 + ln(2/3) = 0.34453489, P(1) = 0.58529168;
    prior=False → σ(0.75) = 0.67917870.
    """
    D = centroid_scores(model, X, prior=False)
    L = -0.5 * (D - D.min(1, keepdims=True)) + (np.log(model["priors"]) if prior else 0.0)
    p = np.exp(L - L.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def centroid_rates(sep, prevalence: float | None = None) -> dict:
    """Population sensitivity, specificity and AUC of the nearest-centroid rule for two Normal groups whose centres sit
    `sep` standardised units apart, with or without counting how common the disease is.

    🗣️ Plain: if the typical patient with the disease and the typical patient without it sit `sep` spreads apart, the
    two groups overlap, and the overlap alone fixes how many patients a nearest-centroid call gets right. Ignoring how
    common the disease is, it catches as many with the disease as it clears without (sensitivity = specificity).
    Counting a rare disease's rarity moves the line towards the disease's centre: fewer flagged, more missed.
    💻 Developer: c = 0 if prevalence is None else ln((1 − π)/π); sensitivity = Φ(sep/2 − c/sep), specificity =
    Φ(sep/2 + c/sep), auc = Φ(sep/√2). Vectorised over sep; at sep = 0 with c > 0 the rule flags nobody (sensitivity
    0, specificity 1). Returns {"sensitivity", "specificity", "auc"}; O(len(sep)).
    🔬 Technical: x | k ~ N(μ_k, D), D diagonal and shared, sep² = (μ₁ − μ₀)ᵀD⁻¹(μ₁ − μ₀). The rule's log-odds without
    the prior term, u = (μ₁ − μ₀)ᵀD⁻¹(x − (μ₀ + μ₁)/2), is N(+sep²/2, sep²) given disease and N(−sep²/2, sep²) given
    none; the rule flags u > c. Population parameters only: estimated centroids add error, and correlated markers break
    D's diagonality (then sep is not the rule's separation).

    Hand-derived: sep = 2, no prevalence → sensitivity = specificity = Φ(1) = 0.84134475, auc = Φ(√2) = 0.92135040.
    sep = 2, prevalence 0.2 → c = ln 4, c/sep = ln 2: sensitivity Φ(1 − ln 2) = 0.62052230, specificity Φ(1 + ln 2) =
    0.95478627. sep = 0, prevalence 0.2 → 0 and 1.
    """
    from scipy.special import ndtr
    sep = np.asarray(sep, float)
    c = 0.0 if prevalence is None else float(np.log((1 - prevalence) / prevalence))
    shift = np.where(sep > 0, c / np.where(sep > 0, sep, 1.0), np.inf if c > 0 else -np.inf if c < 0 else 0.0)
    return {"sensitivity": ndtr(sep / 2 - shift), "specificity": ndtr(sep / 2 + shift), "auc": ndtr(sep / np.sqrt(2))}


# ── Gaussian process classification, Laplace approximation (05.09.01) ─────────────────────────────────────────────
def _gpc_cov(A, B, sd: float, ell: float) -> np.ndarray:
    """sd²·exp(−‖a − b‖²/(2ell²)): the squared-exponential kernel, as svm_kernel's rbf with γ = 1/(2ell²), scaled."""
    return sd ** 2 * svm_kernel(A, B, "rbf", gamma=1.0 / (2.0 * ell ** 2))


def _log_lik(y, f) -> float:
    """Σ log p(yᵢ | fᵢ) for the logistic link with 0/1 labels: Σ yf − log(1 + eᶠ), computed stably."""
    return float(np.sum(y * f - np.logaddexp(0.0, f)))


def sigmoid_normal_mean(mu, var, chunk: int = 500) -> np.ndarray:
    """The average of σ(z) when z is Normal with mean mu and variance var: a chance averaged over a bell of scores.

    🗣️ Plain: if a patient's score (log-odds) is not known exactly but lies somewhere on a bell curve, the chance of
    the diagnosis is the average of the chances along that bell. A wide bell straddling 0 averages near-certain "yes"
    with near-certain "no" and comes out near one half; a bell of zero width just gives the chance at its centre.
    💻 Developer: z ~ N(0, 1) on a fixed grid of 1,801 points from −9 to 9 (step 0.01); weights φ(z), normalised;
    out = Σ σ(mu + √var·z)·w, broadcast over mu and var, computed in chunks of `chunk` patients. O(1801) per patient
    in time, O(chunk·1801) memory. No approximation formula: compare σ(mu/√(1 + π·var/8)) (MacKay's), which this
    integral checks.
    🔬 Technical: E[σ(Z)], Z ~ N(μ, v), = ∫σ(μ + √v z)φ(z)dz, by the trapezoid rule on the whole line. The integrand is
    analytic in a strip of half-width π/√v around the real axis (σ's poles at ±iπ), so the rule converges
    geometrically, error of order exp(−2π(π/√v)/0.01) plus the tail beyond |z| = 9 (below 1e-17): machine precision
    for √v up to about 100. E[σ(Z)] is odd about ½ in μ (E at −μ is 1 − E at μ), equals ½ at μ = 0 for every v, and
    σ(μ) at v = 0.

    Hand-derived: mu 0, any var → 0.5; var 0 → σ(mu), so mu = ln 3 gives 0.75; mu 0.40105814, var 0.80631473 (gpc_predict's
    one-patient example) → 0.58468155, as numerical integration gives; mu −0.40105814 → 0.41531845.
    """
    mu, var = np.broadcast_arrays(np.asarray(mu, float), np.asarray(var, float))
    z = np.linspace(-9.0, 9.0, 1801)
    w = np.exp(-z ** 2 / 2)
    w /= w.sum()
    m, sv = mu.ravel(), np.sqrt(np.maximum(var, 0.0)).ravel()
    out = np.concatenate([sigmoid(m[k:k + chunk, None] + sv[k:k + chunk, None] * z) @ w for k in range(0, len(m), chunk)]) \
        if len(m) else np.empty(0)
    return out.reshape(mu.shape) if mu.ndim else float(out[0])


def gpc_laplace(X, y, sd: float, ell: float, mean: float = 0.0, tol: float = 1e-10, max_iter: int = 100) -> dict:
    """Gaussian process classification fitted by the Laplace approximation, for fixed kernel settings.

    🗣️ Plain: behind every patient sits an unseen score, the log-odds of the diagnosis; the chance is that score
    squashed into 0 to 1. Before any patient is seen, the kernel says how the score may vary across the markers: patients
    whose markers are close (within about ell) have similar scores, and the score strays from the prior mean by about
    sd. Fitting finds the single most probable set of scores given each past patient's recorded diagnosis: high where
    diagnosis 1 was recorded and its neighbours agree, low where diagnosis 0 was. The Laplace approximation then treats
    the uncertainty about those scores as a bell curve centred on that most probable set.
    💻 Developer: K = sd²·exp(−‖xᵢ − xⱼ‖²/(2ell²)); f = mean·1. Newton (Rasmussen and Williams 2006, Algorithm 3.1),
    on g = f − mean: π = σ(f), W = π(1 − π), B = I + W^½KW^½ = LLᵀ, b = Wg + (y − π),
    a = b − W^½Lᵀ\\(L\\(W^½Kb)), g = Ka; the step is halved while it lowers ψ = −½aᵀg + Σlog p(y | f); stop when ψ
    rises by less than tol. Then W and L are recomputed at the mode and lml = ψ − Σlog Lᵢᵢ. Returns {"X", "y", "sd",
    "ell", "mean", "f", "pi", "grad" (y − π), "sW", "L", "lml", "n_iter", "converged"}. O(n³) per Newton step (the
    Cholesky), O(n²) memory; a handful of steps.
    🔬 Technical: prior f ~ GP(m, k), likelihood p(yᵢ | fᵢ) = σ(fᵢ)^yᵢ(1 − σ(fᵢ))^(1−yᵢ). The posterior p(f | X, y) is
    not Gaussian; Laplace replaces it by q(f) = N(f̂, (K⁻¹ + W)⁻¹), with f̂ the posterior mode and W = −∇∇log p(y | f̂)
    diagonal. Since log p(y | f) is concave in f, Ψ(f) = log p(y | f) − ½(f − m)ᵀK⁻¹(f − m) is strictly concave and the
    mode is unique; Newton converges to it (the halving keeps every step uphill). The approximate log evidence is
    log q(y | X, θ) = −½(f̂ − m)ᵀK⁻¹(f̂ − m) + log p(y | f̂) − ½log|B| (R&W eq. 3.32). At the mode
    f̂ − m = K(y − σ(f̂)), so every patient pushes the curve by y − π̂: a patient already called confidently and
    correctly pushes little.

    Hand-derived: one patient, y = 1, sd 1 (k = 1), mean 0: the mode solves f = 1 − σ(f), f̂ = 0.40105814,
    π̂ = 0.59894186, W = 0.24021051; lml = log π̂ − f̂²/2 − ½log(1 + W) = −0.70065512. The exact evidence is
    ∫σ(f)N(f; 0, 1)df = ½ (log ½ = −0.69314718) for any sd, so the Laplace value is an approximation. Two patients far
    apart (K diagonal), y = [0, 1]: f̂ = [−0.40105814, 0.40105814], lml = 2 × −0.70065512 = −1.40131025.
    """
    X, y = _X(X), np.asarray(y, float).ravel()
    n = len(y)
    K = _gpc_cov(X, X, sd, ell)
    g, a = np.zeros(n), np.zeros(n)
    psi_old, converged, it = -np.inf, False, 0
    while it < max_iter:
        f = g + mean
        pi = sigmoid(f)
        W = pi * (1 - pi)
        sW = np.sqrt(W)
        L = np.linalg.cholesky(np.eye(n) + sW[:, None] * K * sW[None, :])
        b = W * g + (y - pi)
        c = np.linalg.solve(L.T, np.linalg.solve(L, sW * (K @ b)))
        a_new = b - sW * c
        step = 1.0
        while True:
            a_try = a + step * (a_new - a)
            g_try = K @ a_try
            psi = -0.5 * a_try @ g_try + _log_lik(y, g_try + mean)
            if psi >= psi_old - 1e-12 or step < 1e-6:
                break
            step /= 2
        a, g = a_try, g_try
        it += 1
        if psi - psi_old < tol:
            converged = True
            break
        psi_old = psi
    f = g + mean
    pi = sigmoid(f)
    sW = np.sqrt(pi * (1 - pi))
    L = np.linalg.cholesky(np.eye(n) + sW[:, None] * K * sW[None, :])
    lml = -0.5 * a @ g + _log_lik(y, f) - np.log(np.diag(L)).sum()
    return {"X": X, "y": y, "sd": float(sd), "ell": float(ell), "mean": float(mean), "f": f, "pi": pi, "grad": y - pi,
            "sW": sW, "L": L, "lml": float(lml), "n_iter": it, "converged": converged}


def gpc_predict(model: dict, X_new) -> dict:
    """A Gaussian process classifier's view of new patients: the score's best guess, how unsure it is, and two chances.

    🗣️ Plain: for a new patient the model gives a best guess of the unseen score and a spread, how far the true score
    could be from that guess. Near many past patients the spread is small. Far from all of them it grows back to the
    prior's sd and the best guess returns to the prior mean. The chance can be read two ways: squash the best guess
    alone (p_map), or average the chance over every score the spread allows (p). Averaging pulls the chance towards
    one half wherever the spread is wide, so a patient the model knows little about is not given a confident chance.
    On which side of one half a patient falls, the two readings never differ.
    💻 Developer: k* = sd²·exp(−‖x − x*‖²/(2ell²)); mean* = mean + k*ᵀ(y − π̂); v = L\\(W^½k*);
    var* = sd² − Σv²; p_map = σ(mean*); p = σ(mean*/√(1 + π·var*/8)); p_bell = the same average integrated
    numerically (sigmoid_normal_mean), with no formula. Returns {"mean", "var", "sd", "p_map", "p", "p_bell"};
    O(n·s) memory and O(n²·s) time for s new patients.
    🔬 Technical: under q, f* | X, y, x* ~ N(m + k*ᵀ∇log p(y | f̂), k** − k*ᵀ(K + W⁻¹)⁻¹k*) (R&W eqs. 3.21 and 3.24).
    The averaged chance π̄* = ∫σ(z)N(z; μ*, v*)dz has no closed form for the logistic link; p uses the probit-matching
    approximation σ(κμ*), κ = (1 + πv*/8)^(−½) (MacKay 1992), which keeps the sign of μ* and so the 0.5 decision; its
    error against numerical integration is at most about 0.02. Far from every past patient, k* → 0, so μ* → m and
    v* → sd²: the model's chance there is set by the prior, not by any patient.

    Hand-derived: gpc_laplace's one patient (y = 1 at 0, sd 1): at x* = 0, mean* = 1 − π̂ = f̂ = 0.40105814,
    var* = 1/(1 + W) = 0.80631473, p_map = 0.59894186, p = σ(0.40105814/√(1 + π·0.80631473/8)) = 0.58650155,
    p_bell = 0.58468155 (the integral over the same bell). Far away (k* = 0): mean* = 0, var* = 1, p = p_bell = 0.5.
    """
    Xs = _X(X_new)
    ks = _gpc_cov(model["X"], Xs, model["sd"], model["ell"])
    mu = model["mean"] + ks.T @ model["grad"]
    v = np.linalg.solve(model["L"], model["sW"][:, None] * ks)
    var = np.maximum(model["sd"] ** 2 - np.sum(v ** 2, 0), 0.0)
    return {"mean": mu, "var": var, "sd": np.sqrt(var), "p_map": sigmoid(mu),
            "p": sigmoid(mu / np.sqrt(1 + np.pi * var / 8)), "p_bell": sigmoid_normal_mean(mu, var)}


def gpc_fit(X, y, sds, ells, mean: float = 0.0) -> dict:
    """A Gaussian process classifier whose kernel settings are chosen by the Laplace evidence over a grid.

    🗣️ Plain: how far the score may stray (sd) and how quickly it may change across the markers (ell) are not known in
    advance. Try every pair on a grid and keep the pair under which the past patients' recorded diagnoses were most
    probable (the evidence). The evidence rewards a curve that explains the diagnoses and penalises one so flexible it
    could explain anything, so no patients have to be held back to choose.
    💻 Developer: for each (sd, ell) in sds × ells, gpc_laplace(X, y, sd, ell, mean)["lml"]; keep the largest (the first
    on ties, sds outer, ells inner). Returns the best gpc_laplace dict plus "grid" (len(sds) × len(ells) lml), "sds",
    "ells". O(|sds|·|ells|·n³) time.
    🔬 Technical: type-II maximum likelihood on the Laplace approximation to log p(y | X, θ), searched on a grid rather
    than by gradient (R&W Algorithm 5.1 gives the gradient). The chosen θ̂ is plugged in; its own uncertainty is
    ignored, so every var* is conditional on θ̂. The Laplace evidence is itself an approximation (gpc_laplace) and can
    rank θ differently from the exact evidence.

    Hand-derived: one patient, y = 1, sds [0.5, 1, 2], ells [1]: Laplace lml −0.69394517 (sd 0.5; mode 0.11765503),
    −0.70065512 (sd 1), −0.72358722 (sd 2), so sd 0.5 is chosen.
    """
    sds, ells = np.atleast_1d(np.asarray(sds, float)), np.atleast_1d(np.asarray(ells, float))
    grid = np.empty((len(sds), len(ells)))
    best = None
    for i, sd in enumerate(sds):
        for j, ell in enumerate(ells):
            m = gpc_laplace(X, y, sd, ell, mean)
            grid[i, j] = m["lml"]
            if best is None or m["lml"] > best["lml"]:
                best = m
    best.update({"grid": grid, "sds": sds, "ells": ells})
    return best


def gpc_sample(X, y, sd: float, ell: float, mean: float = 0.0, n_samples: int = 2000, burn: int = 2000,
               thin: int = 20, seed: int = 42, jitter: float = 1e-8) -> dict:
    """Draws from the exact posterior of a Gaussian process classifier's scores, by elliptical slice sampling.

    🗣️ Plain: the Laplace approximation (gpc_laplace) replaces the scores' true uncertainty by a symmetric bell. This
    does not approximate: it wanders through sets of scores for the past patients, each step mixing the current set with
    a fresh curve drawn from the prior, and keeps a set only if it explains the recorded diagnoses at least as well as a
    randomly lowered bar. Run long enough, the kept sets are draws from the true posterior, lopsided or not, so they
    show what the Laplace bell gets wrong.
    💻 Developer: K + jitter·sd²·I = LLᵀ; g = 0. Each step: ν = Lz (z standard Normal); log bar = log p(y | m + g) +
    log u; angle θ ~ U(0, 2π), bracket [θ − 2π, θ]; propose g′ = g·cos θ + ν·sin θ; if log p(y | m + g′) > bar accept,
    else shrink the bracket towards 0 on θ's side and redraw θ. Keep every thin-th g after burn steps. Returns {"X",
    "y", "sd", "ell", "mean", "L", "samples" (n_samples × n, the scores f = m + g)}. O(n²) per step after one O(n³)
    Cholesky; O(n_samples·n) memory. Seeded: the same seed gives the same draws.
    🔬 Technical: elliptical slice sampling (Murray, Adams and MacKay 2010) targets p(f | y) ∝ p(y | f)N(f; m, K)
    exactly. Each step is a slice-sampling move on the ellipse through g and ν, which leaves the posterior invariant and
    always accepts after a finite number of shrinks; it has no step size to tune. Draws are correlated, so the effective
    sample size is below n_samples; thin and burn trade time against that.

    Hand-derived: one patient, y = 1, sd 1: the exact posterior has E[σ(f) | y] = ∫σ(f)²N(f; 0, 1)df / ½ = 0.58675807
    and E[f | y] = 1 − 0.58675807 = 0.41324193 (Stein's lemma), both by quadrature; E[f² | y] = sd² = 1 exactly, since
    f²σ(f) + f²σ(−f) = f². The draws' averages land within Monte Carlo error of these.
    """
    X, y = _X(X), np.asarray(y, float).ravel()
    n = len(y)
    L = np.linalg.cholesky(_gpc_cov(X, X, sd, ell) + jitter * sd ** 2 * np.eye(n))
    rng = np.random.default_rng(seed)
    g = np.zeros(n)
    cur = _log_lik(y, g + mean)
    out = np.empty((n_samples, n))
    for it in range(burn + n_samples * thin):
        nu = L @ rng.standard_normal(n)
        bar = cur + np.log(rng.random())
        th = rng.uniform(0.0, 2 * np.pi)
        lo, hi = th - 2 * np.pi, th
        while True:
            gp = g * np.cos(th) + nu * np.sin(th)
            lp = _log_lik(y, gp + mean)
            if lp > bar:
                g, cur = gp, lp
                break
            lo, hi = (th, hi) if th < 0 else (lo, th)
            th = rng.uniform(lo, hi)
        if it >= burn and (it - burn) % thin == 0:
            out[(it - burn) // thin] = g + mean
    return {"X": X, "y": y, "sd": float(sd), "ell": float(ell), "mean": float(mean), "L": L, "samples": out}


def gpc_sample_predict(model: dict, X_new, draws: bool = False, score_seed: int | None = None) -> dict:
    """New patients' chances averaged over gpc_sample's draws: the exact posterior's answer, up to Monte Carlo error.

    🗣️ Plain: each drawn set of past patients' scores implies a best guess of a new patient's score, with a little
    spread of its own. Turn each into a chance and average over the draws. Where the draws agree the chance is firm;
    where they disagree it is pulled towards one half, by exactly as much as the true posterior says, not as much as a
    symmetric bell says.
    💻 Developer: A = K⁻¹k* (by the Cholesky factor); per draw s, μₛ = m + (fₛ − m)ᵀA; v = sd² − Σk*∘A (the same for
    every draw); p = meanₛ σ(μₛ/√(1 + πv/8)). Returns {"p", "mean" (meanₛ μₛ), "sd" (√(varₛ μₛ + v)), "v"}, and with
    draws=True also "p_draws" (n_samples × s, each draw's chance, already averaged over v, so its spread leaves v out:
    use it for p and its Monte Carlo error, or where v is near 0). With score_seed set, also "p_star" (n_samples × s): σ(μₛ + √v·z), z a standard
    Normal drawn afresh per draw and patient, so the full spread of the new patient's score is in it; its quantiles are
    the range for the chance. O(n²·s) time for s new patients, O(n_samples·s) memory.
    🔬 Technical: p(f* | y) = ∫N(f*; m + k*ᵀK⁻¹(f − m), k** − k*ᵀK⁻¹k*)p(f | y)df, estimated by the draws; the inner
    Gaussian integral of σ uses the probit-matching approximation, whose error is small when v is (v is the spread left
    once the past patients' scores are known, small near them). Far from every past patient k* → 0, so every μₛ = m and
    p = σ(m/√(1 + π·sd²/8)): 0.5 when m = 0. Each p_draws column is E[σ(f*) | f], which collapses to that constant far
    away; each p_star column is a sample from the posterior of σ(f*) itself, which there is σ of the prior N(m, sd²).

    Hand-derived: gpc_sample's one patient (y = 1 at 0, sd 1): at x* = 0, v = 0 up to jitter, so p is the draws' mean
    σ(f), near 0.58675807, and p_draws[:, 0] is σ of each draw; far away, p = 0.5 exactly and every p_draws is 0.5,
    while p_star is σ(z), with 5th and 95th percentiles σ(∓1.64485363) = 0.16181, 0.83819.
    """
    from scipy.linalg import cho_solve
    Xs = _X(X_new)
    ks = _gpc_cov(model["X"], Xs, model["sd"], model["ell"])
    A = cho_solve((model["L"], True), ks)
    mu = model["mean"] + (model["samples"] - model["mean"]) @ A
    v = np.maximum(model["sd"] ** 2 - np.sum(ks * A, 0), 0.0)
    pd_ = sigmoid(mu / np.sqrt(1 + np.pi * v / 8))
    out = {"p": pd_.mean(0), "mean": mu.mean(0), "sd": np.sqrt(mu.var(0) + v), "v": v}
    if score_seed is not None:
        out["p_star"] = sigmoid(mu + np.sqrt(v) * np.random.default_rng(score_seed).standard_normal(mu.shape))
    return {**out, "p_draws": pd_} if draws else out
