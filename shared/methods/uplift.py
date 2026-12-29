"""shared.methods.uplift — who gains from a treatment, read from a randomised trial (module 31, 31.10.01): the T-learner
(one outcome model per arm; the gap between them is a patient's estimated effect), honest regression and causal forests
from scratch, the causal tree's split score, and what a rule that treats patients in a score's order gains.

Conventions. X is (n, d), one row per patient, holding facts recorded before randomisation. y is the outcome and t is 1 if
treated and 0 if not. An effect is treated minus untreated, in the units of y; where a lower y is better, the benefit is
minus the effect. Trees use classification.tree_fit's flat layout (feature −1 at a leaf, x ≤ threshold goes left), so
classification.tree_apply walks them. Forests here are grown as in Wager and Athey (2018) and the grf package's defaults:
each tree on half the patients drawn without replacement, honest (that half split again: one part chooses the questions,
the other fills the leaves), every leaf holding at least min_leaf patients of each arm it estimates from, in both parts."""
from __future__ import annotations

import numpy as np

from .classification import tree_apply

__all__ = ["t_learner", "effect_split", "regression_forest_fit", "causal_forest_fit", "forest_predict", "top_share",
           "policy_summary"]

SEED = 42


def _X(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X[:, None] if X.ndim == 1 else X


def _flag(t) -> np.ndarray:
    t = np.asarray(t, float)
    if t.ndim != 1 or not np.isin(t, (0, 1)).all():
        raise ValueError("t must be a list of 0s and 1s")
    return t


def t_learner(X, y, t, fit, predict, X_new=None) -> dict:
    """Each patient's estimated effect from two outcome models: one learnt on the treated, one on the untreated.

    🗣️ Plain: learn from the treated patients how patients like this one did on the treatment, and from the untreated how
    they did without it. The difference between the two guesses is the patient's estimated effect. Nobody is seen both
    ways, so each guess borrows from other patients like them.
    💻 Developer: m1 = fit(X[t == 1], y[t == 1]); m0 = fit(X[t == 0], y[t == 0]); mu1 = predict(m1, X_new), mu0 = predict(m0,
    X_new), tau = mu1 − mu0. fit(X, y) returns any model; predict(model, X) returns an array. X_new defaults to X. Returns
    {'mu0', 'mu1', 'tau', 'models'}. Costs two fits, each on about half the patients.
    🔬 Technical: τ̂(x) = μ̂₁(x) − μ̂₀(x) with μ̂_a an estimate of μ_a(x) = E[Y | X = x, T = a] (Künzel et al. 2019). Under
    randomisation μ₁ − μ₀ = E[Y(1) − Y(0) | X = x], the conditional average treatment effect. Each μ̂_a is regularised for
    its own fit, not for the difference, so a smooth τ beside a steep μ_a is estimated as the gap of two rough fits.

    Hand-derived: one fact, x = 0, 0, 1, 1 in each arm; treated y = 1, 3, 4, 6, untreated y = 2, 2, 2, 4; models that take
    the mean at each x: mu1 = 2, 5, mu0 = 2, 3, so tau = 0 at x = 0 and 2 at x = 1.
    """
    X, y, t = _X(X), np.asarray(y, float), _flag(t)
    if t.min() == t.max():
        raise ValueError("both arms are needed")
    X_new = X if X_new is None else _X(X_new)
    m1, m0 = fit(X[t == 1], y[t == 1]), fit(X[t == 0], y[t == 0])
    mu1, mu0 = np.asarray(predict(m1, X_new), float), np.asarray(predict(m0, X_new), float)
    return {"mu0": mu0, "mu1": mu1, "tau": mu1 - mu0, "models": (m0, m1)}


def _cuts(xs, ys, ts, xe, te, min_leaf: int, causal: bool):
    """Every allowed cut of one feature: (threshold, score, τ or mean on the left, on the right, n left, n right).

    xs, ys, ts are the choosing patients, sorted by xs; xe, te the filling patients (te None for a regression tree)."""
    m = len(xs)
    k = np.arange(1, m)
    ok = xs[1:] > xs[:-1]
    thr = (xs[:-1] + xs[1:]) / 2
    if causal:
        n1 = np.cumsum(ts)[:-1]; n0 = k - n1
        s1 = np.cumsum(ts * ys)[:-1]; s0 = np.cumsum((1 - ts) * ys)[:-1]
        N1, N0, S1, S0 = ts.sum(), m - ts.sum(), (ts * ys).sum(), ((1 - ts) * ys).sum()
        ok &= (n1 >= min_leaf) & (n0 >= min_leaf) & (N1 - n1 >= min_leaf) & (N0 - n0 >= min_leaf)
        with np.errstate(divide="ignore", invalid="ignore"):
            left = s1 / n1 - s0 / n0
            right = (S1 - s1) / (N1 - n1) - (S0 - s0) / (N0 - n0)
        if xe is not None:
            e1, e0 = np.sort(xe[te == 1]), np.sort(xe[te == 0])
            l1, l0 = np.searchsorted(e1, thr, "right"), np.searchsorted(e0, thr, "right")
            ok &= (l1 >= min_leaf) & (l0 >= min_leaf) & (len(e1) - l1 >= min_leaf) & (len(e0) - l0 >= min_leaf)
    else:
        sl = np.cumsum(ys)[:-1]; S = ys.sum()
        ok &= (k >= min_leaf) & (m - k >= min_leaf)
        left, right = sl / k, (S - sl) / (m - k)
        if xe is not None:
            le = np.searchsorted(np.sort(xe), thr, "right")
            ok &= (le >= min_leaf) & (len(xe) - le >= min_leaf)
    lz, rz = np.where(ok, left, 0.0), np.where(ok, right, 0.0)
    score = np.where(ok, k * lz ** 2 + (m - k) * rz ** 2, -np.inf)
    return thr, score, left, right, k, m - k


def effect_split(x, y, t, min_leaf: int = 1) -> dict:
    """Every cut of one fact a causal tree may make, with the effect on each side and the score it is chosen by.

    🗣️ Plain: try each place to draw a line through the patients, say "baseline score up to 0.3" against "above 0.3". On each
    side, take the treated patients' average outcome minus the untreated patients' average: that side's estimated effect.
    The tree keeps the line whose two sides' effects differ most, counting bigger groups for more.
    💻 Developer: sort by x; cumulative counts and sums of y for each arm; for each cut between distinct values with at least
    min_leaf patients of each arm on each side, tau_left, tau_right and score = n_left·tau_left² + n_right·tau_right².
    Returns {'cut', 'tau_left', 'tau_right', 'n_left', 'n_right', 'score', 'best'} (best = index of the top score, ties to
    the lowest cut; −1 if no cut is allowed). O(n log n).
    🔬 Technical: with τ̂_c the difference in means in child c, the split maximises Σ_c n_c τ̂_c², which, for a fixed parent,
    is maximising the variance of τ̂ over the patients (Athey and Imbens 2016, the adaptive criterion; Wager and Athey 2018).
    It equals minimising the estimated mean squared error of τ̂ up to a constant, without the honest variance penalty.

    Hand-derived: x = 1, 2, 3, 4, 5, 6; t = 1, 0, 1, 0, 1, 0; y = 0, 2, 1, 1, 3, 1; min_leaf 1. Cuts at 1.5 and 5.5 leave
    one arm alone on a side; at 2.5, 3.5 and 4.5 the left effects are 0 − 2 = −2, 0.5 − 2 = −1.5 and 0.5 − 1.5 = −1, the
    right effects 2 − 1 = 1, 3 − 1 = 2 and 3 − 1 = 2; scores 2·4 + 4·1 = 12, 3·2.25 + 3·4 = 18.75 and 4·1 + 2·4 = 12, so
    3.5 is best.
    """
    x, y, t = np.asarray(x, float), np.asarray(y, float), _flag(t)
    o = np.argsort(x, kind="stable")
    thr, score, left, right, nl, nr = _cuts(x[o], y[o], t[o], None, None, int(min_leaf), True)
    keep = np.isfinite(score)
    out = {"cut": thr[keep], "tau_left": left[keep], "tau_right": right[keep], "n_left": nl[keep], "n_right": nr[keep],
           "score": score[keep]}
    out["best"] = int(np.argmax(out["score"])) if keep.any() else -1
    return out


def _tree(Xs, ys, ts, Xe, ye, te, min_leaf, max_features, max_depth, rng, causal):
    """One honest tree: questions chosen on (Xs, ys, ts), leaves filled from (Xe, ye, te)."""
    d = Xs.shape[1]
    cols = {k: [] for k in ("feature", "threshold", "left", "right", "n", "value", "depth")}
    stack = [(np.arange(len(ys)), np.arange(len(ye)), 0, -1, "left")]
    while stack:
        i_s, i_e, dep, parent, side = stack.pop()
        node = len(cols["n"])
        if parent >= 0:
            cols[side][parent] = node
        yv, tv = ye[i_e], (te[i_e] if causal else None)
        val = float(yv[tv == 1].mean() - yv[tv == 0].mean()) if causal else float(yv.mean())
        for k, v in zip(cols, (-1, np.nan, -1, -1, len(i_e), val, dep)):
            cols[k].append(v)
        if max_depth is not None and dep >= max_depth:
            continue
        feats = rng.choice(d, max_features, replace=False) if max_features < d else np.arange(d)
        best = (-np.inf, -1, np.nan)
        for j in np.sort(feats):
            o = np.argsort(Xs[i_s, j], kind="stable")
            xs = Xs[i_s, j][o]
            thr, score, *_ = _cuts(xs, ys[i_s][o], ts[i_s][o] if causal else None, Xe[i_e, j],
                                   te[i_e] if causal else None, min_leaf, causal)
            if len(score) and score.max() > best[0]:
                b = int(np.argmax(score))
                best = (float(score[b]), int(j), float(thr[b]))
        if best[1] < 0:
            continue
        j, c = best[1], best[2]
        cols["feature"][node], cols["threshold"][node] = j, c
        ls, le = Xs[i_s, j] <= c, Xe[i_e, j] <= c
        stack += [(i_s[~ls], i_e[~le], dep + 1, node, "right"), (i_s[ls], i_e[le], dep + 1, node, "left")]
    return {k: np.asarray(v, float if k in ("threshold", "value") else np.int64) for k, v in cols.items()}


def _forest(X, y, t, n_trees, min_leaf, max_features, max_depth, sample_share, honest, seed, causal):
    X, y = _X(X), np.asarray(y, float)
    t = _flag(t) if causal else np.zeros(len(y))
    n, d = X.shape
    mf = d if max_features is None else int(max_features)
    s = int(sample_share * n)
    rng = np.random.default_rng(seed)
    trees = []
    for _ in range(n_trees):
        sub = rng.choice(n, s, replace=False)
        a, b = (sub[: s // 2], sub[s // 2:]) if honest else (sub, sub)
        trees.append(_tree(X[a], y[a], t[a], X[b], y[b], t[b], int(min_leaf), mf, max_depth, rng, causal))
    return {"trees": trees, "causal": causal, "n": n, "honest": honest}


def regression_forest_fit(X, y, n_trees: int = 200, min_leaf: int = 5, max_features: int | None = None,
                          max_depth: int | None = None, sample_share: float = 0.5, honest: bool = True,
                          seed: int = SEED) -> dict:
    """A forest of honest regression trees: each patient's expected outcome, as the average of many trees' leaf means.

    🗣️ Plain: each tree sees a different half of the patients. It uses one quarter to choose its questions ("baseline score
    above 0.4?") and the other quarter to fill in the average outcome of each final group, so no patient both drew a line
    and was averaged inside it. A new patient's answer is the average of every tree's answer.
    💻 Developer: per tree, sub = choice(n, sample_share·n, replace=False); split it in two halves (honest) or use it twice;
    grow on the first half with the CART cut S_L²/n_L + S_R²/n_R over max_features features drawn per node (None = all),
    allowing a cut only if both sides keep min_leaf patients of each half; leaf value = mean y of the second half. Returns
    {'trees', 'causal': False, 'n', 'honest'}. O(n_trees · d · s log s · depth); memory O(n_trees · nodes).
    🔬 Technical: μ̂(x) = B⁻¹ Σ_b ȳ_{L_b(x)}, the leaf means taken over the estimation half (honesty: Wager and Athey 2018,
    Athey, Tibshirani and Wager 2019). Their asymptotic normality needs subsamples that grow, but slower than n, honesty,
    α-regular splits (a fixed share of the node on each side) and a positive chance of cutting on every feature; this
    code imposes neither split condition. At fixed s the trees' step-wise bias remains, worst where few patients sit
    beyond x (at the edge of the data a leaf can only average patients on one side).

    Hand-derived: x = 1, 2, 3, 4, y = 1, 1, 3, 5, one tree, honest False, sample_share 1, min_leaf 1, max_depth 1: the cut at
    2.5 (sums of squares 8, 2, 24/9), leaves 1 and 4.
    """
    return _forest(X, y, None, n_trees, min_leaf, max_features, max_depth, sample_share, honest, seed, False)


def causal_forest_fit(X, y, t, n_trees: int = 200, min_leaf: int = 5, max_features: int | None = None,
                      max_depth: int | None = None, sample_share: float = 0.5, honest: bool = True,
                      seed: int = SEED) -> dict:
    """A forest of honest causal trees: each patient's estimated effect, as the average of many trees' leaf effects.

    🗣️ Plain: like a regression forest, but each tree's questions are chosen to separate patients whose treatment effects
    differ, not whose outcomes differ. In each final group the effect is the treated patients' average outcome minus the
    untreated patients' average, taken from the quarter of patients that did not choose the questions.
    💻 Developer: as regression_forest_fit, with effect_split's score n_L·τ_L² + n_R·τ_R² and a cut allowed only if both sides
    keep min_leaf treated and min_leaf untreated patients of each half; leaf value = mean y of the treated minus mean y of the
    untreated, second half. Trees grow until no cut is allowed (or max_depth). Returns {'trees', 'causal': True, 'n',
    'honest'}. Same cost as regression_forest_fit.
    🔬 Technical: τ̂(x) = B⁻¹ Σ_b [ȳ₁ − ȳ₀]_{L_b(x)} (Wager and Athey 2018, double-sample trees). Under randomisation the
    difference in means within a leaf fixed by other patients is unbiased for the leaf's average effect; τ̂(x) is then
    biased only by how much τ varies inside the leaves around x. The split score is effect_split's, the adaptive criterion,
    not grf's gradient pseudo-outcomes.

    Hand-derived: effect_split's six patients, one tree, honest False, sample_share 1, min_leaf 1, max_depth 1: the cut at
    3.5, leaf effects −1.5 and 2.
    """
    return _forest(X, y, t, n_trees, min_leaf, max_features, max_depth, sample_share, honest, seed, True)


def forest_predict(model: dict, X) -> np.ndarray:
    """A forest's answer for each patient: the average over its trees of the leaf the patient falls in.

    🗣️ Plain: answer every tree's questions for the patient and average the numbers in the groups they end in: an expected
    outcome for a regression forest, an estimated treatment effect for a causal forest.
    💻 Developer: mean over trees of tree['value'][classification.tree_apply(tree, X)]. O(n_trees · m · depth).
    🔬 Technical: f̂(x) = B⁻¹ Σ_b v_b(L_b(x)), v_b a leaf's honest mean (or difference in means). Bounded by the leaf values:
    it cannot go beyond the most extreme leaf any tree holds.

    Hand-derived: the one-tree causal forest of causal_forest_fit's example gives −1.5 at x = 2 and 2 at x = 5.
    """
    X = _X(X)
    return np.mean([tr["value"][tree_apply(tr, X)] for tr in model["trees"]], axis=0)


def top_share(score, share: float) -> np.ndarray:
    """Which patients a rule treats when it treats a given share of them, highest score first.

    🗣️ Plain: line the patients up by the score and offer treatment from the top until the share is reached.
    💻 Developer: k = round(share · n); the k highest scores (ties to the earlier patient) are True. O(n log n).
    🔬 Technical: π_q(x_i) = 1[rank(s_i) ≤ ⌊qn⌉], the treat-the-top-q rule.

    Hand-derived: scores 0.1, 0.4, 0.3, 0.4 at share 0.5 treat patients 2 and 4 (0.4 and 0.4); at share 0.25 patient 2 only.
    """
    s = np.asarray(score, float)
    k = int(round(share * len(s)))
    pick = np.zeros(len(s), bool)
    pick[np.argsort(-s, kind="stable")[:k]] = True
    return pick


def policy_summary(benefit, treat, cost: float = 0.0) -> dict:
    """What a treatment rule gains, against patients' true benefits, and how often it is wrong in each direction.

    🗣️ Plain: a patient is worth treating when their benefit beats what the treatment costs them (side effects, time). The
    rule's gain is the benefit it delivers, less the cost, averaged over every patient, treated or not. Sensitivity is the
    share of the patients worth treating whom the rule treated; specificity the share of those not worth treating whom it
    left alone.
    💻 Developer: worth = benefit > cost; net = mean(treat · (benefit − cost)); returns {'share', 'gain' (mean treat ·
    benefit), 'net', 'sensitivity', 'specificity', 'worth'}; a rate with no patients to count is NaN. O(n).
    🔬 Technical: V(π) − V(π₀) = E[π(X)(τ(X) − c)] for the rule π against treating nobody, with τ the true benefit;
    sensitivity P(π = 1 | τ > c), specificity P(π = 0 | τ ≤ c). The rule maximising V is π* = 1[τ > c].

    Hand-derived: benefits 0.5, 0.1, 0.3, −0.1, cost 0.2, treating the first two: gain (0.5 + 0.1)/4 = 0.15, net
    (0.3 − 0.1)/4 = 0.05; worth treating patients 1 and 3, so sensitivity 1/2; not worth 2 and 4, specificity 1/2.
    """
    b, tr = np.asarray(benefit, float), np.asarray(treat, bool)
    worth = b > cost
    rate = lambda hit, of: float(hit.sum() / of.sum()) if of.any() else float("nan")  # noqa: E731
    return {"share": float(tr.mean()), "gain": float((tr * b).mean()), "net": float((tr * (b - cost)).mean()),
            "sensitivity": rate(tr & worth, worth), "specificity": rate(~tr & ~worth, ~worth), "worth": float(worth.mean())}
