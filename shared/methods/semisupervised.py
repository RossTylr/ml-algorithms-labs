"""shared.methods.semisupervised — self-training and co-training (module 14, Pseudo-Labelling): a classifier fitted on
the few labelled patients labels the unlabelled patients it is surest about, and is fitted again with them. Then the
transductive SVM, FixMatch and MixMatch (14.03.01, Deep Semi-Supervised): a margin pushed through the unlabelled
patients, and a network asked to give the same answer for two altered copies of each unlabelled image patch.

The base learner of self- and co-training is a logistic regression with an L2 penalty on its slopes, fitted by
Newton's method. Labels are 0/1; −1 marks a patient with no label. Coefficient vectors put the intercept first. The
TSVM calls classification.svm_fit; FixMatch and MixMatch train a convolution.cnn_init network (a block whose stencil
covers the whole patch is a dense layer) with autoencoders.adam_step.
"""
from __future__ import annotations

import numpy as np

from .autoencoders import adam_step
from .classification import svm_decision, svm_fit
from .convolution import _params as _cnn_params
from .convolution import cnn_init, cnn_loss_grad, cnn_predict_proba, dihedral
from .evaluation import auc_midrank

__all__ = ["ridge_logistic", "self_training", "co_training", "co_training_score", "tsvm_fit", "augment_patches",
           "sharpen", "mixup", "fixmatch_fit", "mixmatch_fit", "auc_gap_bootstrap"]

SEED = 42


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


# ── transductive SVM, FixMatch, MixMatch (14.03.01) ─────────────────────────────────────────────────────────────────
def tsvm_fit(X, y, C: float = 1.0, C_star: float = 1.0, r: float | None = None, start: float = 1e-5,
             max_switch: int = 1000, **kernel) -> dict:
    """The transductive SVM (Joachims 1999): an SVM whose margin must also keep clear of the unlabelled patients, who are
    given the labels that make the margin widest, with a fixed share of them labelled 1.

    🗣️ Plain: an SVM draws the boundary that leaves the widest empty corridor between the labelled lesions and the
    labelled clear patches. With 20 labelled patches the corridor can run straight through a crowd of unlabelled ones.
    The transductive SVM moves the corridor to where few patches of either kind lie, by guessing a label for every
    unlabelled patch and swapping a pair of guesses (one lesion, one clear) whenever the swap lets the corridor widen.
    It is told in advance what share of the unlabelled patches are lesions.
    💻 Developer: m₀ = svm_fit(labelled, C); f = svm_decision(m₀, unlabelled); the round(r·k) highest f labelled 1, the
    rest 0 (r = the labelled share of 1s unless given; k unlabelled). C*₋ = start, C*₊ = start·n₊/n₋. Repeat: fit
    svm_fit on all patients with Cᵢ = C (labelled), C*₊ or C*₋ (unlabelled, by current label); slacks ξ*ⱼ = max(0,
    1 − sⱼfⱼ); while some unlabelled 1 and 0 both have ξ* > 0 and ξ*ₘ + ξ*ₗ > 2: swap those pairs (the largest slacks
    of each label paired in order, as long as the pair's sum exceeds 2) and refit; then double C*₋ and C*₊ up to C_star;
    stop after the fit at C_star. Returns {"svm" (the last fit, for svm_decision), "svm0" (labelled only), "label" (the
    unlabelled patients' labels, in the order they appear in X), "unlabelled" (their rows), "n_switched" (pairs swapped),
    "n_fits", "history" ([(C*, pairs swapped at that C*)…])}. Each fit is one svm_fit on n patients: O(n²) memory for
    the kernel matrix; the number of fits is the number of doublings plus one per swap round.
    🔬 Technical: min over w, b, y*₁…y*ₖ of ½‖w‖² + C Σᵢ ξᵢ + C*₋ Σ_{y*ⱼ=0} ξ*ⱼ + C*₊ Σ_{y*ⱼ=1} ξ*ⱼ subject to
    sᵢ(w·xᵢ + b) ≥ 1 − ξᵢ, s*ⱼ(w·x*ⱼ + b) ≥ 1 − ξ*ⱼ, ξ ≥ 0, with the count of y*ⱼ = 1 fixed at n₊ (Joachims
    1999). Combinatorial and not convex: with w, b fixed, swapping a 1 and a 0 whose slacks are positive and add to
    more than 2 (then the 0 scores above the 1) lowers ξ*ₘ + ξ*ₗ (Joachims's label-switching step), so with C*₊ = C*₋ every swap round and refit lowers the
    objective and the loop ends; the result is a local optimum reached from the labelled SVM's ranking, not the global
    one. Annealing C* from small to large lets the unlabelled patients bend the margin gradually. The method assumes
    the classes are separated by a region where few patients lie (the low-density, or cluster, assumption) and that r
    is the unlabelled share of 1s.

    Hand-derived: x = [−1, 3] labelled 0 and 1, x = [−2, 0, 2.2, 4] unlabelled, C = C* = 1000 (a hard margin). The
    labelled SVM's boundary is at 1, w = 0.5, b = −0.5, and its corridor (−1, 3) holds 0 and 2.2. r = ½ labels 2.2 and
    4 as 1. The widest corridor with those labels runs from 0 to 2.2: w = 2/2.2 = 0.909091, b = −1, no patient inside,
    labels [0, 0, 1, 1], no pair swapped (in one dimension the ranking never changes).
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    y = np.asarray(y).astype(int)
    lab, unl = np.flatnonzero(y >= 0), np.flatnonzero(y < 0)
    m0 = svm_fit(X[lab], y[lab], C=C, **kernel)
    k = len(unl)
    pi = float(y[lab].mean()) if r is None else float(r)
    n_pos = int(round(pi * k))
    yu = np.zeros(k, int)
    yu[np.argsort(-svm_decision(m0, X[unl]), kind="stable")[:n_pos]] = 1
    cm, cp = start, start * n_pos / max(k - n_pos, 1)
    XA = np.r_[X[lab], X[unl]]
    fit = lambda: svm_fit(XA, np.r_[y[lab], yu], C=np.r_[np.full(len(lab), C), np.where(yu == 1, cp, cm)], **kernel)
    n_fits, n_sw, hist = 1, 0, []
    while True:
        m, swapped = fit(), 0
        n_fits += 1
        for _ in range(max_switch):
            xi = np.maximum(0, 1 - np.where(yu == 1, 1.0, -1.0) * svm_decision(m, X[unl]))
            P, N = np.flatnonzero((yu == 1) & (xi > 0)), np.flatnonzero((yu == 0) & (xi > 0))
            P, N = P[np.argsort(-xi[P], kind="stable")], N[np.argsort(-xi[N], kind="stable")]
            j = min(len(P), len(N))
            q = int(np.sum(np.cumprod(xi[P[:j]] + xi[N[:j]] > 2)))       # pairs, largest first, while the sum is > 2
            if not q:
                break
            yu[P[:q]], yu[N[:q]] = 0, 1
            swapped += q
            m = fit()
            n_fits += 1
        n_sw += swapped
        hist.append((max(cp, cm), swapped))
        if cp >= C_star and cm >= C_star:
            break
        cp, cm = min(2 * cp, C_star), min(2 * cm, C_star)
    return {"svm": m, "svm0": m0, "label": yu, "unlabelled": unl, "n_switched": n_sw, "n_fits": n_fits,
            "history": hist}


_DIHEDRAL = {}


def _dihedral_index(H) -> np.ndarray:
    """(8, H·H): for each of dihedral's eight turns, the flat index of the pixel each pixel is taken from."""
    if H not in _DIHEDRAL:
        _DIHEDRAL[H] = dihedral(np.broadcast_to(np.arange(H * H).reshape(H, H), (8, H, H)), np.arange(8)).reshape(8, -1)
    return _DIHEDRAL[H]


def augment_patches(X, rng, turns: bool = False, shift: int = 0, noise: float = 0.0, cutout: int = 0,
                    masks=None, spare: float | None = None) -> dict:
    """Altered copies of image patches: turned or flipped, moved a few pixels, speckled with noise, and with a square
    blanked out, each drawn at random per patch.

    🗣️ Plain: the ways a patch can be changed that a radiologist would still read the same way, or nearly: laid
    face down or turned (eight ways), slid a pixel or two, made grainier. Blanking a square (cutout) is different: if
    the square lands on a small lesion, the copy no longer shows one, and its true answer has changed.
    💻 Developer: X (n, H, W) with H = W; rng a numpy Generator. turns: k ∈ 0–7 per patch, dihedral(X, k). shift = s:
    pad by s with each edge pixel repeated, then crop H × W at an offset in −s…s on each axis. noise = σ: add N(0, σ²)
    per pixel, clip to [0, 1]. cutout = c: a c × c square centred on a random pixel, clipped at the border, set to the
    copy's own median. Draws in that order, only for the options switched on; turn and shift are one gather of pixels
    (edge padding then cropping is the same as clipping the source pixel to the patch). masks (n, H, W) are moved
    with the patches; then "hidden" is the share of each lesion's pixels under the square (NaN with no lesion).
    spare = s (needs masks): a square that would hide more than s of a lesion is drawn again, up to 100 times — a
    check that uses the lesion's outline, which a real pipeline does not have. Returns {"X", "M" (moved masks or
    None), "hidden" (or None)}. O(n·H·W).
    🔬 Technical: the weak augmentation of FixMatch (flip and translate by up to 12.5%) and its strong one (RandAugment
    then Cutout, DeVries and Taylor 2017; Sohn et al. 2020) in miniature. Consistency training assumes the label is
    invariant to every transformation used: true for the dihedral group and small shifts of a patch whose lesion lies
    inside it, not for a square that can cover the lesion.

    Hand-derived: with no option on, the copy equals X. A 4 × 4 patch with cutout = 4 centred anywhere covers at least
    a 2 × 2 corner; centred at pixel (2, 2) it covers the whole patch, which becomes its median, and a lesion mask
    anywhere in it has hidden = 1; with spare = 0 and a one-pixel lesion, a 2 × 2 square never covers it (hidden 0).
    turns with a Generator whose first integer is k equals dihedral(X, k).
    """
    X = np.asarray(X, float)
    n, H, W = X.shape
    k = rng.integers(0, 8, n) if turns else np.zeros(n, int)
    pos = np.broadcast_to(np.arange(H * W), (n, H * W))
    if shift:                                          # edge padding then cropping = clipping the source pixel
        d = rng.integers(-shift, shift + 1, (n, 2))
        rr = np.clip(np.arange(H)[None, :, None] + d[:, 0, None, None], 0, H - 1)
        cc = np.clip(np.arange(W)[None, None, :] + d[:, 1, None, None], 0, W - 1)
        pos = (rr * W + cc).reshape(n, -1)
    src = _dihedral_index(H).ravel()[k[:, None] * H * W + pos] + np.arange(n)[:, None] * H * W   # flat gathers
    out = X.ravel()[src].reshape(n, H, W)
    M = None if masks is None else np.asarray(masks, float).ravel()[src].reshape(n, H, W)
    if noise:
        out = np.clip(out + rng.normal(0, noise, out.shape), 0, 1)
    hidden = None
    if cutout:
        rr, ccol = np.arange(H)[None, :, None], np.arange(W)[None, None, :]
        r0, c0 = rng.integers(0, H, n) - cutout // 2, rng.integers(0, W, n) - cutout // 2
        square = lambda: ((rr >= r0[:, None, None]) & (rr < r0[:, None, None] + cutout) &
                          (ccol >= c0[:, None, None]) & (ccol < c0[:, None, None] + cutout))
        tot = None if M is None else M.sum((1, 2))
        share = lambda b: np.where(tot > 0, (M * b).sum((1, 2)) / np.maximum(tot, 1), np.nan)
        box = square()
        for _ in range(100 if spare is not None and M is not None else 0):
            bad = np.nan_to_num(share(box)) > spare
            if not bad.any():
                break
            r0[bad], c0[bad] = rng.integers(0, H, bad.sum()) - cutout // 2, rng.integers(0, W, bad.sum()) - cutout // 2
            box = square()
        out = np.where(box, np.median(out.reshape(n, -1), 1)[:, None, None], out)
        hidden = None if M is None else share(box)
    return {"X": out, "M": M, "hidden": hidden}


def sharpen(p, T: float = 0.5) -> np.ndarray:
    """MixMatch's sharpening of a guessed chance: pushed away from ½ towards the nearer of 0 and 1.

    🗣️ Plain: a guess of 70% lesion is turned into a firmer 84% before the network is asked to match it, so that it
    learns to commit rather than sit on the fence; a guess of exactly 50% stays at 50%.
    💻 Developer: p^(1/T) / (p^(1/T) + (1 − p)^(1/T)), elementwise; T = 1 leaves p as it is, T → 0 rounds it. O(n).
    🔬 Technical: Berthelot et al. (2019), for two classes: the temperature-T renormalisation of (p, 1 − p).
    Lowering T lowers the entropy of the target, an implicit entropy minimisation (Grandvalet and Bengio 2005): the
    network is pushed to put the boundary where its guesses are not near ½, i.e. where few patches lie.

    Hand-derived: p = 0.7, T = 0.5: 0.49/(0.49 + 0.09) = 0.844828; p = 0.5 stays 0.5; T = 1 returns p.
    """
    p = np.asarray(p, float)
    a, b = p ** (1 / T), (1 - p) ** (1 / T)
    return a / (a + b)


def mixup(X1, Y1, X2, Y2, lam):
    """MixMatch's mixup: each patch blended with a partner, and its answer blended in the same proportion, the share of
    the first patch never below one half.

    🗣️ Plain: lay one patch over another at 70% and 30% strength and say the answer is 70% the first patch's answer
    and 30% the other's. The first patch always dominates, so a blended labelled patch still mostly carries its own
    radiologist's label.
    💻 Developer: λ' = max(λ, 1 − λ) per row; X = λ'·X1 + (1 − λ')·X2 (λ' broadcast over the pixels); Y = λ'·Y1 +
    (1 − λ')·Y2. Returns (X, Y). O(n·H·W).
    🔬 Technical: Zhang et al. (2018) mixup with λ ~ Beta(α, α) drawn by the caller; Berthelot et al. (2019)
    take λ' = max(λ, 1 − λ) so that a mixed labelled batch stays closer to its labelled patches than to its partners.
    It assumes the network's answer should change linearly between two patches.

    Hand-derived: X1 = [[1]], Y1 = [1], X2 = [[0]], Y2 = [0.5], λ = 0.3: λ' = 0.7, X = [[0.7]], Y = 0.7 + 0.15 = 0.85.
    """
    lam = np.asarray(lam, float)
    lam = np.maximum(lam, 1 - lam)
    X1, X2 = np.asarray(X1, float), np.asarray(X2, float)
    L = lam.reshape(-1, *([1] * (X1.ndim - 1)))
    return L * X1 + (1 - L) * X2, lam * np.asarray(Y1, float) + (1 - lam) * np.asarray(Y2, float)


def _cnn_flat(net, g) -> list:
    return [gK for gK, t in zip(g["K"], net["train"]) if t] + list(g["c"]) + [g["w"], g["b"]]


def _grad_dz(net, X, dz) -> list:
    """The weights' gradient of any loss whose slope in each patch's logit is dz (cnn_loss_grad computes Σ(p − y)/n
    times the logit's gradient, so y = p − n·dz gives Σ dz times it)."""
    p = cnn_predict_proba(net, X)
    return _cnn_flat(net, cnn_loss_grad(net, X, p - len(X) * np.asarray(dz, float))["grads"])


def fixmatch_fit(X_lab, y_lab, X_unl, blocks=((16, 16, 1),), steps: int = 1000, mu: int = 7, tau: float = 0.95,
                 lambda_u: float = 1.0, weak=None, strong=None, lr: float = 0.003, seed: int = SEED,
                 truth=None) -> dict:
    """FixMatch (Sohn et al. 2020): where the network is sure about a lightly altered copy of an unlabelled patch, it
    is trained to give that answer for a heavily altered copy of the same patch.

    🗣️ Plain: a trainee looks at a slightly turned copy of an unmarked patch. If they are at least 95% sure of the
    answer, the answer is written down, and they are then shown a grainier, blanked-out copy of the same patch and
    marked against what they wrote. Patches they are unsure about are skipped this time round. The radiologist's own
    labelled patches are studied at every step as well.
    💻 Developer: net = cnn_init(blocks, H, seed). Each step: g = cnn_loss_grad(net, weak(X_lab), y_lab) (every labelled
    patch, freshly altered); if lambda_u > 0: μ·B unlabelled patches drawn without replacement (B = labelled count),
    q = p(weak copy); keep = max(q, 1 − q) ≥ τ; ŷ = 1[q > ½]; g += lambda_u·(|keep|/μB)·cnn_loss_grad(net,
    strong(kept), ŷ); adam_step(lr). weak and strong are augment_patches keyword dicts (None = no alteration). Two
    random streams, labelled default_rng(seed + 1) and unlabelled default_rng(seed + 2), so a run with lambda_u = 0
    sees exactly the labelled copies and starting weights that the semi-supervised run sees. truth = y_unl, or
    (y_unl, masks_unl), is a check, never used in training unless strong sets spare (augment_patches: squares kept
    off the lesion, an oracle arm for testing what blanked lesions cost). Returns {"net", "mask" (share kept per step), "pos" (share
    of kept labelled 1), "acc" (share of kept labels correct, if truth), "hid" (share of kept lesion labels whose strong
    copy hid at least half the lesion, if masks)}. O(steps·(B + 2μB)·cost of one patch).
    🔬 Technical: minimises ℓ_s + λ_u·ℓ_u with ℓ_s = (1/B)Σ H(yᵢ, p(α(xᵢ))) and ℓ_u = (1/μB)Σ 1[max qⱼ ≥ τ]·H(ŷⱼ,
    p(A(uⱼ))), qⱼ = p(α(uⱼ)) held fixed (no gradient), α weak and A strong augmentation (Sohn et al. 2020).
    Pseudo-labelling with a confidence threshold plus consistency between two views. It assumes the label survives A:
    a strong copy whose lesion has been blanked out is still trained towards "lesion". The objective is non-convex and
    the target moves with the network, so training converges, if at all, to a stationary point; a wrong confident
    pseudo-label is reinforced (confirmation bias). The paper's τ = 0.95, μ = 7, λ_u = 1; it samples B labelled per
    step and uses weight decay and an average of the weights, neither of which is used here.

    Hand-derived: steps = 0 returns cnn_init(blocks, H, seed). With τ > 1 no pseudo-label is ever kept, so the network
    equals that of the run with lambda_u = 0 and the same seed, and "mask" is 0 at every step.
    """
    X_lab, y_lab, X_unl = np.asarray(X_lab, float), np.asarray(y_lab, float), np.asarray(X_unl, float)
    weak, strong = weak or {}, strong or {}
    y_true, M_true = (truth if isinstance(truth, tuple) else (truth, None)) if truth is not None else (None, None)
    rl, ru = np.random.default_rng(seed + 1), np.random.default_rng(seed + 2)
    net = cnn_init(blocks, X_lab.shape[-1], seed=seed)
    params, state, B = _cnn_params(net), {}, len(X_lab)
    hist = {"mask": [], "pos": [], "acc": [], "hid": []}
    for _ in range(steps):
        g = _cnn_flat(net, cnn_loss_grad(net, augment_patches(X_lab, rl, **weak)["X"], y_lab)["grads"])
        if lambda_u > 0:
            idx = ru.choice(len(X_unl), min(mu * B, len(X_unl)), replace=False)
            q = cnn_predict_proba(net, augment_patches(X_unl[idx], ru, **weak)["X"])
            keep = np.maximum(q, 1 - q) >= tau
            yh = (q[keep] > 0.5).astype(float)
            hist["mask"].append(keep.mean())
            hist["pos"].append(yh.mean() if keep.any() else np.nan)
            if y_true is not None:
                hist["acc"].append((yh == y_true[idx][keep]).mean() if keep.any() else np.nan)
            if keep.any():
                a = augment_patches(X_unl[idx][keep], ru, masks=None if M_true is None else M_true[idx][keep], **strong)
                if a["hidden"] is not None:
                    h = a["hidden"][(yh == 1) & ~np.isnan(a["hidden"])]
                    hist["hid"].append(np.mean(h >= 0.5) if len(h) else np.nan)
                gu = _cnn_flat(net, cnn_loss_grad(net, a["X"], yh)["grads"])
                w = lambda_u * keep.sum() / len(idx)
                g = [x + w * u for x, u in zip(g, gu)]
        adam_step(params, g, state, lr)
    return {"net": net, **{k: np.array(v, float) for k, v in hist.items()}}


def mixmatch_fit(X_lab, y_lab, X_unl, blocks=((16, 16, 1),), steps: int = 1000, K: int = 2, T: float = 0.5,
                 alpha: float = 0.75, lambda_u: float = 100.0, ramp: float = 0.4, aug=None, lr: float = 0.003,
                 seed: int = SEED) -> dict:
    """MixMatch (Berthelot et al. 2019): guess each unlabelled patch's answer by averaging the network over K altered
    copies, sharpen the guess, blend labelled and unlabelled patches with mixup, and train on all of them at once.

    🗣️ Plain: the trainee looks at two differently turned copies of each unmarked patch, averages their two answers
    and firms the average up (sharpen). Then patches are blended in pairs, marked and unmarked alike, and the trainee
    is marked on the blends: against the radiologist's label for blends that are mostly a labelled patch, and against
    the firmed-up guess for the rest. How much the guesses count is set by a weight that starts at 0 and grows.
    💻 Developer: net = cnn_init(blocks, H, seed). Each step (B = labelled count): X̂ = aug(X_lab); B unlabelled patches
    without replacement, K copies Ûₖ = aug(U); q = sharpen(mean_k p(Ûₖ), T); W = [X̂, Û₁…Û_K] with targets [y, q…q];
    a random permutation π of W and λ ~ Beta(α, α) per row; X′ = mixup(X̂, W_π[:B]); U′ = mixup(Û, W_π[B:]); g =
    cnn_loss_grad(net, X′, Y′) (log loss on soft targets) + w_t·∇ mean (p(U′) − Q′)², w_t = lambda_u·min(1, t/(ramp·
    steps)); adam_step(lr). Labelled stream default_rng(seed + 1), unlabelled default_rng(seed + 2). Returns {"net",
    "guess" (mean sharpened guess per step)}. O(steps·(K + 2)·B·cost of one patch).
    🔬 Technical: L = L_X + λ_U·L_U, L_X = (1/|X′|)Σ H(p, p(x)), L_U = (1/(L|U′|))Σ‖q − p(u)‖² with L = 2 classes,
    which for one sigmoid output is (1/|U′|)Σ(q − p)² (Berthelot et al. 2019). Squared error is bounded,
    so a wrong guess costs at most 1. It assumes the label survives aug, that the boundary lies where guesses are far
    from ½ (sharpening), and that the answer changes linearly between patches (mixup). Non-convex with moving targets;
    nothing stops every guess drifting to one side, which leaves the patches' order (AUC) intact but moves them all
    across ½. The paper's T = 0.5, K = 2, α = 0.75 and λ_U = 100 as a starting point, ramped up over 16,000 steps; it
    also uses weight decay and an average of the weights, not used here. K = 0 with lambda_u = 0 admits no
    unlabelled patch: the labelled copies are blended only with each other (a supervised run with mixup), and "guess"
    is NaN.

    Hand-derived: steps = 0 returns cnn_init(blocks, H, seed). The same seed gives the same network twice. With K = 0
    and lambda_u = 0, replacing X_unl by other patches of the same shape leaves the network unchanged.
    """
    X_lab, y_lab, X_unl = np.asarray(X_lab, float), np.asarray(y_lab, float), np.asarray(X_unl, float)
    aug = aug or {}
    rl, ru = np.random.default_rng(seed + 1), np.random.default_rng(seed + 2)
    net = cnn_init(blocks, X_lab.shape[-1], seed=seed)
    params, state, B, guess = _cnn_params(net), {}, len(X_lab), []
    for t in range(steps):
        Xl = augment_patches(X_lab, rl, **aug)["X"]
        idx = ru.choice(len(X_unl), min(B, len(X_unl)), replace=False)
        Us = [augment_patches(X_unl[idx], ru, **aug)["X"] for _ in range(K)]
        q = sharpen(np.mean([cnn_predict_proba(net, U) for U in Us], 0), T) if K else np.zeros(0)
        guess.append(q.mean() if K else np.nan)
        WX, WY = np.concatenate([Xl] + Us), np.r_[y_lab, np.tile(q, K)]
        perm, lam = ru.permutation(len(WX)), ru.beta(alpha, alpha, len(WX))
        Xm, Ym = mixup(WX[:B], WY[:B], WX[perm[:B]], WY[perm[:B]], lam[:B])
        Um, Qm = mixup(WX[B:], WY[B:], WX[perm[B:]], WY[perm[B:]], lam[B:])
        g = _cnn_flat(net, cnn_loss_grad(net, Xm, Ym)["grads"])
        w = lambda_u * min(1.0, (t + 1) / max(ramp * steps, 1))
        if w > 0 and K:
            p = cnn_predict_proba(net, Um)
            g = [x + w * u for x, u in zip(g, _grad_dz(net, Um, 2 * (p - Qm) * p * (1 - p) / len(Um)))]
        adam_step(params, g, state, lr)
    return {"net": net, "guess": np.array(guess)}


def auc_gap_bootstrap(y, A, B, n_boot: int = 1000, seed: int = SEED) -> dict:
    """The mean AUC gap between two sets of fitted models on one test set, and how much it would move if the test
    patients were drawn again, with every fit held fixed.

    🗣️ Plain: each pair of rows is two models fitted on the same few labelled patches, scored on the same test
    patches. Their AUC gap is averaged over the pairs. Then a new test set of the same size is made up by picking test
    patients at random, putting each back (lesions from lesions, clear from clear), and the average gap is worked out
    again, a thousand times: the spread of those answers is how much of the gap the particular test set could explain.
    💻 Developer: A, B (fits, patients) scores, y (patients,) 0/1. est = mean_f [AUC(y, A_f) − AUC(y, B_f)]; each
    replicate resamples the positives and the negatives separately with replacement (default_rng(seed)) and recomputes
    est with the same indices for every fit; se = SD of the replicates (ddof 1). auc_midrank. Returns {"est", "se",
    "reps"}. O(n_boot·fits·n log n).
    🔬 Technical: a stratified bootstrap over test patients conditional on the fitted models (Efron 1979). It leaves
    out the variation between fits (which labelled patches were drawn, the starting weights), which the SE over fits
    measures; together the two bound how far the gap would move in a repeat.

    Hand-derived: y = [0, 1], A = [[0, 1]], B = [[1, 0]]: every replicate keeps one patient of each kind, so every
    gap is 1 − 0 = 1 and se = 0. y = [0, 0, 1, 1], A = [[0.1, 0.4, 0.35, 0.8]], B = [[0.1, 0.2, 0.3, 0.4]]: est =
    0.75 − 1 = −0.25.
    """
    y = np.asarray(y).astype(int)
    A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
    gap = lambda i: float(np.mean([auc_midrank(y[i], a[i]) - auc_midrank(y[i], b[i]) for a, b in zip(A, B)]))
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    reps = np.array([gap(np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n_boot)])
    return {"est": gap(np.arange(len(y))), "se": float(reps.std(ddof=1)), "reps": reps}
