"""shared.methods.semisupervised — self-training and co-training (module 14, Pseudo-Labelling): a classifier fitted on
the few labelled patients labels the unlabelled patients it is surest about, and is fitted again with them.

The base learner is a logistic regression with an L2 penalty on its slopes, fitted by Newton's method. Labels are 0/1;
−1 marks a patient with no label. Coefficient vectors put the intercept first.
"""
from __future__ import annotations

import numpy as np

__all__ = ["ridge_logistic", "self_training", "co_training", "co_training_score"]


def _A(X) -> np.ndarray:
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    return np.column_stack([np.ones(len(X)), X])


def _logit(X, beta) -> np.ndarray:
    return _A(X) @ np.asarray(beta, float)


def _pick(z, cut, quota):
    """Rows of the pool to label and their labels: |z| ≥ cut (threshold rule), or the quota (k₁, k₀) most confident
    each way (the k₁ highest z labelled 1, then the k₀ lowest of the rest labelled 0)."""
    if quota is None:
        rows = np.flatnonzero(np.abs(z) >= cut)
        return rows, (z[rows] > 0).astype(int)
    order = np.argsort(-z, kind="stable")
    k1 = min(quota[0], len(z))
    pos, rest = order[:k1], order[k1:]
    neg = rest[::-1][:min(quota[1], len(rest))]
    return np.r_[pos, neg], np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)]


def _quota(y, per_round, prior):
    """(k₁, k₀): per_round split by the labelled share of positives (or `prior`), at least one each way."""
    if per_round is None:
        return None
    lab = np.asarray(y)[np.asarray(y) >= 0]
    pi = float(lab.mean()) if prior is None else float(prior)
    k1 = int(min(max(1, round(per_round * pi)), per_round - 1))
    return k1, int(per_round) - k1


def ridge_logistic(X, y, l2: float = 1.0, tol: float = 1e-10, max_iter: int = 100) -> np.ndarray:
    """Logistic regression with an L2 penalty on the slopes (not the intercept), fitted by Newton's method.

    🗣️ Plain: a risk score fitted to the labelled patients, with a charge on large weights so that a handful of
    patients who happen to split cleanly cannot push a weight to infinity.
    💻 Developer: A = [1 | X]; β = 0; repeat: p = σ(Aβ); g = Aᵀ(p − y) + l2·[0, β₁…]; H = Aᵀdiag(p(1 − p))A +
    l2·diag(0, 1, …, 1); step = H⁻¹g, halved until the penalised loss does not rise; stop when max|step| < tol.
    O(n·d² + d³) per Newton step, O(n·d) memory. Both classes must be present.
    🔬 Technical: minimises J(β) = Σᵢ [log(1 + e^{aᵢᵀβ}) − yᵢaᵢᵀβ] + (l2/2)‖β₁…‖². J is convex, and strictly convex
    when l2 > 0 and the column of ones is not degenerate, so the minimiser is unique and finite even when the classes
    are separated (the unpenalised fit then has no finite maximiser). The penalty is on the sum scale, so its weight
    against the data falls as n grows. Newton with step halving converges to the minimiser.

    Hand-derived: x = [−1, 1], y = [0, 1], l2 = 1/(2 ln 3): the intercept is 0 by symmetry and the slope solves
    l2·β₁ = 2σ(−β₁); at β₁ = ln 3, σ(−ln 3) = ¼ and 2·¼ = ½ = ln 3/(2 ln 3), so β = [0, ln 3] = [0, 1.09861229].
    With l2 = 0 on x = [0,0,0,0,1,1,1,1], y = [0,0,0,1,0,1,1,1]: β = [−ln 3, 2 ln 3].
    """
    A, y = _A(X), np.asarray(y, float)
    if not (0 < y.sum() < len(y)):
        raise ValueError("both classes must be present")
    pen = np.r_[0.0, np.full(A.shape[1] - 1, float(l2))]
    J = lambda b: float(np.sum(np.logaddexp(0, A @ b) - y * (A @ b)) + 0.5 * np.sum(pen * b * b))
    beta = np.zeros(A.shape[1])
    for _ in range(max_iter):
        z = A @ beta
        p = 0.5 * (1 + np.tanh(z / 2))                                  # σ(z) without overflow
        g = A.T @ (p - y) + pen * beta
        H = A.T @ (A * (p * (1 - p))[:, None]) + np.diag(pen)
        step = np.linalg.solve(H, g)
        t, j0 = 1.0, J(beta)
        while J(beta - t * step) > j0 + 1e-12 and t > 1e-8:
            t /= 2
        beta = beta - t * step
        if np.abs(t * step).max() < tol:
            break
    return beta


def self_training(X, y, threshold: float = 0.9, per_round: int | None = None, prior: float | None = None,
                  l2: float = 1.0, max_rounds: int = 100, oracle=None) -> dict:
    """Self-training: fit on the labelled patients, label the unlabelled patients the model is surest about, fit again
    on both, and repeat; a pseudo-label, once given, is never revisited.

    🗣️ Plain: a junior doctor reads the 50 notes a consultant has marked, then marks the unmarked notes they are
    surest about, studies their own marks alongside the consultant's, and marks again. Nobody checks the junior's
    marks, so a mistake made early is studied as if it were right.
    💻 Developer: label = y; for k = 1..max_rounds: β = ridge_logistic(X[label ≥ 0], label[label ≥ 0], l2);
    z = [1 | X_pool]β; pick by one of two rules — threshold (per_round None): every pool patient with
    max(p, 1 − p) ≥ threshold, labelled 1[z > 0]; quota (per_round = m): the k₁ highest z labelled 1 and the k₀ lowest
    labelled 0, k₁ = max(1, round(m·π̂)), k₀ = m − k₁, π̂ the labelled share with the condition (or `prior`); stop when
    nothing is picked or the pool is empty; round[pick] = k. Then one last fit. Returns {"beta" (the last fit), "betas"
    (betas[k]: the fit after k rounds of adding; betas[0] on the labelled patients alone), "label" (−1 where never
    picked), "round" (0 labelled, k picked in round k, −1 never), "guess" (the model's label for each picked patient
    when picked, −1 otherwise), "n_rounds", "quota" ((k₁, k₀) or None)}. oracle (an array of true labels) is a check,
    not the method: the picked patients are then given their true labels, so the model never trains on its own
    mistakes, while "guess" still records what it would have said. O(rounds·Newton steps·n·d²).
    🔬 Technical: hard-label self-training (Scudder 1965; Yarowsky 1995). Threshold rule: round k adds
    {i ∈ U : |aᵢᵀβ̂_{k−1}| ≥ logit τ} with ŷᵢ = 1[aᵢᵀβ̂_{k−1} > 0], and stops when that set is empty, so it need not
    label every patient. Quota rule: a fixed k₁ : k₀ per round until U is empty, so the share of pseudo-labels that
    are 1 is fixed by design at about π̂. Every added label agrees with the current linear boundary, so the labels add
    nothing the fit did not already say; what moves the refit is where the picked patients lie, which helps when each
    class gathers in its own region of x and hurts when the picks are wrong (Chapelle, Schölkopf and Zien 2006).

    Hand-derived: x = [−1, 1, −3, 0.5, 3], y = [0, 1, −1, −1, −1], τ = 0.9, l2 = 1/(2 ln 3). Round 0 on x = ±1 gives
    β = [0, ln 3] (ridge_logistic), so p(3) = 27/28, p(−3) = 1/28, p(0.5) = √3/(1 + √3) = 0.634: round 1 labels x = 3
    as 1 and x = −3 as 0. Refit on four points: the slope solves l2·β₁ = 2σ(−β₁) + 6σ(−3β₁), β₁ ≈ 1.26, so
    p(0.5) ≈ 0.65 < 0.9 and it stops: label [0, 1, 0, −1, 1], round [0, 0, 1, −1, 1]. Quota rule, per_round = 2:
    π̂ = ½ gives (1, 1); round 1 takes x = 3 as 1 and x = −3 as 0, round 2 takes x = 0.5 as 1 (the only one left).
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    label = np.asarray(y).astype(int).copy()
    rnd, guess = np.where(label >= 0, 0, -1), np.full(len(label), -1)
    cut, quota, betas, k = np.log(threshold / (1 - threshold)), _quota(label, per_round, prior), [], 0
    for k in range(1, max_rounds + 1):
        have = label >= 0
        betas.append(ridge_logistic(X[have], label[have], l2))
        pool = np.flatnonzero(~have)
        rows, lab = _pick(_logit(X[pool], betas[-1]), cut, quota) if len(pool) else (np.array([], int), None)
        if not len(rows):
            k -= 1
            break
        idx = pool[rows]
        guess[idx], rnd[idx] = lab, k
        label[idx] = lab if oracle is None else np.asarray(oracle).astype(int)[idx]
    else:
        have = label >= 0
        betas.append(ridge_logistic(X[have], label[have], l2))
    return {"beta": betas[-1], "betas": betas, "label": label, "round": rnd, "guess": guess, "n_rounds": k,
            "quota": quota}


def co_training(X, y, views, threshold: float = 0.9, per_round: int | None = None, prior: float | None = None,
                l2: float = 1.0, max_rounds: int = 100) -> dict:
    """Co-training (Blum and Mitchell 1998): two models, each on its own set of columns (a view), label unlabelled
    patients for one shared training set; each round both are fitted again on it.

    🗣️ Plain: two juniors mark notes, one reading only the blood results and one only the scan reports. Each marks the
    notes they are surest about, and both study all the marks. When the two kinds of evidence are unrelated apart from
    the diagnosis, a blood-result mistake is no more likely on a note whose scan misleads, so each can learn from the
    other's marks something it could not have worked out alone.
    💻 Developer: label = y; for k = 1..max_rounds: for v in (A, B): β_v = ridge_logistic(X[label ≥ 0][:, view_v],
    label[label ≥ 0], l2) and z_v = [1 | X_pool[:, view_v]]β_v; each view picks by self_training's rule (threshold, or
    its own quota (k₁, k₀) of per_round); a patient picked by both views with different labels takes the label of the
    view with the larger |z|; by[pick] = that view (0 = A, 1 = B); stop when nothing is picked. Then one last pair of
    fits. Returns {"betas" (betas[k] = (β_A, β_B) after k rounds), "label", "round", "by", "n_rounds", "quota"}.
    Twice self-training's cost per round. Score new patients with co_training_score.
    🔬 Technical: views x = (x_A, x_B). Blum and Mitchell's rule is the quota: each view adds its p most confident
    positives and n most confident negatives per round (they drew them from a random sub-pool U′ of 75; here from all
    of U). The guarantee (PAC learning from a weak initial rule) assumes that each view suffices to classify and that
    x_A ⫫ x_B | y: view A's picks are then chosen on x_A alone, and act on view B as label noise independent of x_B.

    Hand-derived: views A = column 0, B = column 1; patients (−1, −1) y = 0, (1, 1) y = 1, then (3, 0), (0, −3),
    (0.5, 0.5) unlabelled; τ = 0.9, l2 = 1/(2 ln 3). Round 0: each view's β = [0, ln 3] (ridge_logistic). View A is
    27/28 sure that (3, 0) has the condition and view B 1/2; view B is 27/28 sure (0, −3) does not. Round 1: label
    [0, 1, 1, 0, −1], by [−1, −1, 0, 1, −1]; (0.5, 0.5) has p = 0.634 in both views.
    """
    X = np.asarray(X, float)
    vs = [list(v) for v in views]
    label = np.asarray(y).astype(int).copy()
    rnd, by = np.where(label >= 0, 0, -1), np.full(len(label), -1)
    cut, quota, betas, k = np.log(threshold / (1 - threshold)), _quota(label, per_round, prior), [], 0
    fit = lambda have: tuple(ridge_logistic(X[have][:, v], label[have], l2) for v in vs)
    for k in range(1, max_rounds + 1):
        have = label >= 0
        betas.append(fit(have))
        pool = np.flatnonzero(~have)
        if not len(pool):
            k -= 1
            break
        Z = np.column_stack([_logit(X[pool][:, v], b) for v, b in zip(vs, betas[-1])])
        lab, conf, who = np.full(len(pool), -1), np.zeros(len(pool)), np.full(len(pool), -1)
        for j in (0, 1):
            rows, l = _pick(Z[:, j], cut, quota)
            win = np.abs(Z[rows, j]) > conf[rows]                       # the more confident view keeps the patient
            lab[rows[win]], conf[rows[win]], who[rows[win]] = l[win], np.abs(Z[rows[win], j]), j
        rows = np.flatnonzero(lab >= 0)
        if not len(rows):
            k -= 1
            break
        label[pool[rows]], rnd[pool[rows]], by[pool[rows]] = lab[rows], k, who[rows]
    else:
        betas.append(fit(label >= 0))
    return {"betas": betas, "label": label, "round": rnd, "by": by, "n_rounds": k, "quota": quota}


def co_training_score(X, pair, views) -> np.ndarray:
    """The two views' log-odds added: Blum and Mitchell's combined rule, on the log-odds scale.

    🗣️ Plain: each junior gives their odds of disease; the combined odds are the two multiplied together, which is
    right only when the two kinds of evidence are unrelated apart from the diagnosis.
    💻 Developer: [1 | X[:, A]]β_A + [1 | X[:, B]]β_B; O(n·d). σ of it is the combined probability.
    🔬 Technical: Blum and Mitchell rank by P̂_A(y | x_A)·P̂_B(y | x_B); normalised over y its log-odds is
    logit P̂_A + logit P̂_B. Under x_A ⫫ x_B | y this equals logit P(y | x) + logit P(y), the prior counted twice, which
    shifts the score by a constant and leaves every ranking (AUC, sensitivity at a fixed specificity) unchanged.

    Hand-derived: β_A = [0, ln 3] on column 0, β_B = [1, 0] on column 1, patient (1, 5): ln 3 + 1 = 2.09861229.
    """
    X = np.asarray(X, float)
    return sum(_logit(X[:, list(v)], b) for v, b in zip(views, pair))
