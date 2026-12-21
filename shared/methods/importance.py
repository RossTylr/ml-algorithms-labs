"""shared.methods.importance — global importance for any fitted model (module 27): drop-column importance (refit
without an item, score on the same held-out patients), permutation importance with several columns shuffled as one
item, the bridge that lets ensembles.mdi_importance read a scikit-learn forest, and how often one item outranks another
over redraws; and, where the process is known, the best risk anyone could give with one item hidden (the target
drop-column aims at). ensembles.mdi_importance and ensembles.permutation_importance (module 06) are the other two methods."""
from __future__ import annotations

import numpy as np

__all__ = ["forest_from_sklearn", "permutation_importance_groups", "drop_column_importance", "risk_without_item",
           "order_stability"]


def forest_from_sklearn(est) -> dict:
    """A fitted scikit-learn tree, forest or boosted ensemble, laid out as ensembles.forest_fit's trees, so that
    ensembles.mdi_importance can read it.

    🗣️ Plain: scikit-learn keeps each tree as lists of questions and group sizes; this copies those lists into the shape
    our own forest code uses, without changing a number, so the same impurity-credit sum can be run on either.
    💻 Developer: for each tree in est.estimators_ (or est itself if it has none; a 2-D array of trees is flattened):
    feature (−1 at a leaf, where sklearn writes −2), threshold, left, right, n = weighted_n_node_samples (in-bag counts:
    a patient drawn twice counts twice), impurity. Returns {"trees": [...]}. O(nodes); copies, does not refit.
    🔬 Technical: sklearn's node impurity is the weighted Gini (classification) or squared-error criterion of the node's
    in-bag patients, so ensembles.mdi_importance on the result is (1/B) Σ_b ĝ_b/Σ_j ĝ_b(j), ĝ_b(j) = Σ_{t: v(t) = j}
    [n_t G_t − n_L G_L − n_R G_R]/n_root, which is RandomForestClassifier.feature_importances_. sklearn's gradient
    boosting averages the trees' gains before normalising, so its feature_importances_ differs from this.

    Hand-derived: DecisionTreeClassifier(max_depth=1) on X = [[0], [1], [2], [3]], y = [0, 0, 1, 1] splits at 1.5:
    feature [0, −1, −1], n [4, 2, 2], impurity [0.5, 0, 0]; mdi_importance of it is [1].
    """
    trees = np.ravel(getattr(est, "estimators_", [est]))
    out = []
    for t in trees:
        s = t.tree_
        out.append({"feature": np.where(s.children_left >= 0, s.feature, -1).astype(np.int64),
                    "threshold": np.asarray(s.threshold, float).copy(), "left": s.children_left.astype(np.int64),
                    "right": s.children_right.astype(np.int64), "n": np.asarray(s.weighted_n_node_samples, float).copy(),
                    "impurity": np.asarray(s.impurity, float).copy()})
    return {"trees": out}


def permutation_importance_groups(predict, X, y, metric, groups, n_repeats: int = 5, seed: int = 42,
                                  batch: bool = False) -> dict:
    """Permutation importance where an item may be several columns (a one-hot block, or two twins) shuffled together.

    🗣️ Plain: to ask how much the model leans on a GP practice written as 400 yes/no boxes, shuffle the patients' whole
    rows of boxes at once, so each patient gets another patient's practice, and see how much worse the model ranks them.
    💻 Developer: groups = list of column-index lists. base = metric(y, predict(X)); for r in range(n_repeats), for each
    group k (one shared default_rng(seed) stream, r outer, k inner), one row permutation π is applied to all the group's
    columns: drop[r, k] = base − metric(y, predict(X with X[:, g] = X[π, g])). With singleton groups this is
    ensembles.permutation_importance exactly. batch=True stacks the groups' shuffled copies of one repeat and calls
    predict once (predict must score rows independently, as forests do). Returns {"base", "importance" (mean drop),
    "sd" (SD over repeats), "drops" (n_repeats, k)}. O(k·n_repeats) predictions; batch memory O(k·n·d).
    🔬 Technical: I(G) = S(f; X, y) − E_π S(f; X^{π_G}, y): the block keeps its joint values within each patient and
    loses its link with y and with the other columns (Fisher, Rudin and Dominici 2019). For a one-hot block this is the
    single categorical item permuted; for two twin columns it removes both at once, which shuffling either alone does
    not.

    Hand-derived: predict = the first column, X = [[0, 0, 5], [1, 1, 7]], y = [0, 1], metric = −mean squared error:
    base 0; group [0, 1] shuffled together either keeps the order (drop 0) or swaps both rows (drop 1); group [1] or
    [2] alone never changes the prediction (drop exactly 0).
    """
    X, y = np.asarray(X, float), np.asarray(y)
    groups = [list(g) for g in groups]
    rng = np.random.default_rng(seed)
    base = float(metric(y, predict(X)))
    drops = np.zeros((n_repeats, len(groups)))
    n = len(X)
    for r in range(n_repeats):
        copies = []
        for k, g in enumerate(groups):
            Xp = X.copy()
            Xp[:, g] = X[np.ix_(rng.permutation(n), g)]
            if batch:
                copies.append(Xp)
            else:
                drops[r, k] = base - float(metric(y, predict(Xp)))
        if batch:
            p = np.asarray(predict(np.vstack(copies)))
            drops[r] = [base - float(metric(y, p[k * n:(k + 1) * n])) for k in range(len(groups))]
    return {"base": base, "importance": drops.mean(0), "sd": drops.std(0), "drops": drops}


def drop_column_importance(fit, predict, X_train, y_train, X_test, y_test, metric, groups=None) -> dict:
    """Drop-column importance: how much worse a model refit without an item does on the same held-out patients.

    🗣️ Plain: train the model again from scratch with one item hidden, with the same settings, and score both versions
    on the same new patients. If the other items can stand in for the hidden one, the score barely moves, however much
    the first model used it.
    💻 Developer: full = fit(X_train, y_train); base = metric(y_test, predict(full, X_test)). For each group g (default:
    each column alone), keep = the other columns; m = fit(X_train[:, keep], y_train); score = metric(y_test,
    predict(m, X_test[:, keep])); importance = base − score. fit must fix its own seed and settings. Returns {"base",
    "score", "importance", "full", "models", "keep"}. Cost: one refit per group, O(k·fit) time, k + 1 models in memory.
    🔬 Technical: I(j) = S(f̂_D; test) − S(f̂_{D∖j}; test), the estimated loss from removing x_j from the learning
    problem: it targets how much x_j adds given the other items (a conditional importance), not how much the first
    model f̂_D uses it. Two items that copy each other both score near 0 alone; drop them as one group to see their
    joint value. Each value carries the learner's refit noise (seed, sample), so it needs a noise yardstick.

    Hand-derived: least squares with an intercept, X = [[0, 0, 1], [1, 1, 0], [2, 2, 0], [3, 3, 1]] (column 1 copies
    column 0), y = [0, 1, 2, 3], scored on the same rows by −mean squared error: base 0; dropping column 0, 1 or 2
    alone leaves an exact fit (importance 0); dropping [0, 1] leaves y on column 2, fitted 1.5 everywhere, mean squared
    error (2.25 + 0.25 + 0.25 + 2.25)/4 = 1.25, importance 1.25.
    """
    Xtr, Xte = np.asarray(X_train, float), np.asarray(X_test, float)
    d = Xtr.shape[1]
    groups = [[j] for j in range(d)] if groups is None else [list(g) for g in groups]
    full = fit(Xtr, y_train)
    base = float(metric(y_test, predict(full, Xte)))
    score, models, keeps = [], [], []
    for g in groups:
        keep = np.setdiff1d(np.arange(d), g)
        m = fit(Xtr[:, keep], y_train)
        score.append(float(metric(y_test, predict(m, Xte[:, keep]))))
        models.append(m)
        keeps.append(keep)
    score = np.array(score)
    return {"base": base, "score": score, "importance": base - score, "full": full, "models": models, "keep": keeps}


def risk_without_item(values, counts, risk, loglik=None) -> np.ndarray:
    """The best risk anyone could give each patient with one item hidden, when the process that made the data is known.

    🗣️ Plain: hide a patient's severity. Try every severity they might have had, work out the risk each would give, and
    average those risks, counting a severity more if it is common and if it fits what is still on the chart (a long
    stay suggests a high one). No model without severity can rank patients better on average.
    💻 Developer: values, counts = the hidden item's possible values and how common each is (np.unique(...,
    return_counts=True)); risk(v) → (n,) each patient's risk if the item were v; loglik(v) → (n,) or a number, the log
    likelihood of what else was recorded and depends on the item, if it were v (None: nothing does). Running sums on
    the log scale: returns exp(logsumexp(log c + l + log risk) − logsumexp(log c + l)). O(n·len(values)) time, O(n) memory.
    🔬 Technical: E[P(y = 1 | x) | x_{−j}] = Σ_v P(y = 1 | x_{−j}, v) π(v) L(x_{−j} | v) / Σ_v π(v) L(x_{−j} | v), Bayes'
    rule for a discrete x_j with prior π independent of the items L leaves out. It is the Bayes risk given x_{−j}, which
    maximises AUC among scores that use x_{−j} alone (Neyman–Pearson), so S(P(y | x)) − S(it) is drop-column's target.

    Hand-derived: values 0 and 1, seen 3 times and once, risks 0.2 and 0.6: 0.75·0.2 + 0.25·0.6 = 0.3. For a patient
    whose stay is 3 times as likely under 1 the weights are 3 and 3: 0.4.
    """
    logw = logr = -np.inf
    for v, c in zip(values, counts):
        lw = np.log(c) + (0.0 if loglik is None else loglik(v))
        logw, logr = np.logaddexp(logw, lw), np.logaddexp(logr, lw + np.log(risk(v)))
    return np.exp(logr - logw)


def order_stability(values) -> dict:
    """Ranks of the items in each redraw, and how often each item outranks each other item over the redraws.

    🗣️ Plain: line the items up by importance in every redraw of the data; then, for any two items, count the share of
    redraws in which the first came out above the second. A pair split 1.0 to 0 always keeps its order; one split near
    0.5 to 0.5 swaps back and forth, so one redraw cannot say which is larger.
    💻 Developer: values (R redraws, d items). rank[r, i] = 1 + number of items with a strictly larger value in redraw
    r (ties share the better rank); above[i, k] = mean over r of 1[values[r, i] > values[r, k]]. Returns {"ranks",
    "above"}. O(R·d²) time and memory.
    🔬 Technical: above[i, k] estimates P(Î_i > Î_k) over the redraw distribution (data, patients, seeds or tuning);
    above[i, k] + above[k, i] = 1 − P(tie). With R redraws a share of 1 says only P > 1 − 3/R or so (rule of three),
    so a short run of agreeing redraws does not establish an order.

    Hand-derived: values [[3, 2, 1], [3, 1, 2]]: ranks [[1, 2, 3], [1, 3, 2]]; above[0, 1] = 1, above[1, 2] = 0.5,
    above[2, 1] = 0.5, above[1, 0] = 0; a tie [[1, 1]] gives ranks [[1, 1]] and above 0 both ways.
    """
    V = np.atleast_2d(np.asarray(values, float))
    ranks = 1 + (V[:, None, :] > V[:, :, None]).sum(2)
    above = (V[:, :, None] > V[:, None, :]).mean(0)
    return {"ranks": ranks, "above": above}
