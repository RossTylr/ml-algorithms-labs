"""shared.methods.shapley — Shapley values for one prediction (module 27): the value of every coalition of items, with
the missing items filled in from background patients (marginal, also called interventional) or from patients like
this one under a known law (conditional); exact Shapley values from that table of coalition values; the same values
estimated from random orderings; and the closed form for a model that adds its items up. A model here is any function
from rows of items to answers, on whatever scale it returns (risk or log-odds): the values are on that scale."""
from __future__ import annotations

import itertools
import math

import numpy as np

__all__ = ["coalition_values", "conditional_coalition_values", "shapley_from_values", "shapley_orderings",
           "linear_shap", "main_reason"]


def _groups(groups, d):
    return [[c] for c in range(d)] if groups is None else [list(g) for g in groups]


def _known(masks, groups, d):
    """(len(masks), d) booleans: the columns a coalition takes from the patient (bit j of a mask = item group j)."""
    G = np.zeros((len(groups), d), bool)
    for j, g in enumerate(groups):
        G[j, g] = True
    bits = (np.asarray(masks, np.int64)[:, None] >> np.arange(len(groups))) & 1
    return (bits @ G.astype(np.int64)) > 0


def coalition_values(predict, X, background, groups=None, masks=None, chunk_rows: int = 200_000) -> np.ndarray:
    """The marginal (interventional) value of every coalition of items: the model's average answer when the items in
    the coalition are the patient's own and every other item is a background patient's.

    🗣️ Plain: to ask what severity and comorbidities alone say about Mrs A, copy the records of a group of other
    patients (the background), write Mrs A's severity and comorbidities over theirs, leave everything else as it was,
    and average the model's answers. Doing that for every group of items the patient could reveal gives a table; the
    empty group gives the background's own average and the full group gives Mrs A's own answer.
    💻 Developer: items are groups of columns (default one column each), k = len(groups); coalition S is the integer
    mask whose bit j says item j is known. For each patient x and mask: Z = background copy with the known columns set
    to x; value = mean(predict(Z)). Columns in no group always come from the background. masks (default all 2ᵏ) picks
    which coalitions to fill; predict is called on stacked copies of about chunk_rows rows. Returns (n, len(masks)),
    or (len(masks),) for one patient given as a 1-D row. O(n·len(masks)·m) predictions; memory O(chunk_rows·d).
    🔬 Technical: v_x(S) = (1/m) Σ_b f(x_S, b_{−S}), the empirical version of E[f(x_S, X_{−S})] under the marginal law
    of X_{−S} (Janzing et al. 2020; Sundararajan and Najmi 2020, "baseline Shapley" averaged over baselines). It cuts
    every link between the known and the hidden items, so an item f never reads changes no coalition's value; it also
    asks f about records no patient has when items are linked.

    Hand-derived: predict = x₀·x₁, x = [1, 1], background [[0, 0], [0, 1]]: v(∅) = (0 + 0)/2 = 0, v({0}) = (1·0 + 1·1)/2
    = 0.5, v({1}) = (0 + 0)/2 = 0, v({0, 1}) = 1, so the table in mask order is [0, 0.5, 0, 1].
    """
    one = np.ndim(X) == 1
    X, B = np.atleast_2d(np.asarray(X, float)), np.atleast_2d(np.asarray(background, float))
    n, d = X.shape
    groups = _groups(groups, d)
    masks = np.arange(2 ** len(groups)) if masks is None else np.asarray(masks, np.int64)
    K = _known(masks, groups, d)
    step = max(1, chunk_rows // (len(masks) * len(B)))
    out = np.empty((n, len(masks)))
    for a in range(0, n, step):
        Xa = X[a:a + step]
        Z = np.where(K[None, :, None, :], Xa[:, None, None, :], B[None, None, :, :])
        out[a:a + step] = np.asarray(predict(Z.reshape(-1, d)), float).reshape(len(Xa), len(masks), len(B)).mean(2)
    return out[0] if one else out


def conditional_coalition_values(predict, X, pool, log_weight, groups=None, masks=None,
                                 chunk_rows: int = 400_000) -> dict:
    """The conditional value of every coalition: the model's average answer over patients who share the known items,
    under a law of the records that the caller knows, estimated by weighting a pool of drawn records.

    🗣️ Plain: to ask what a long stay alone says about Mrs A, do not pair her stay with any patient's severity. Pair it
    with patients' severities in proportion to how often each severity comes with a stay that long. Each pool record
    gets Mrs A's known items written over its own and a weight for how likely that mixed record is; the value is the
    weighted average answer. A model that never reads stay can still change its answer when stay is known, because stay
    says something about the severity it does read.
    💻 Developer: pool (m, d), drawn from a proposal law g for the hidden items; log_weight(H, known) → (rows,) the log
    of p(record H)/g(its hidden part) up to a constant, where H is a stack of mixed records and known (rows, d) marks
    the columns taken from the patient. For each patient and mask: H = pool with the known columns set to x; w =
    exp(log_weight); value = Σ w·predict(H)/Σ w; ess = (Σ w)²/Σ w², the effective number of pool records. Columns in
    no group always come from the pool (hidden draws such as a department nobody records). Returns {"values", "ess"},
    each (n, len(masks)). O(n·len(masks)·m) predictions and weights; memory O(chunk_rows·d).
    🔬 Technical: v_x(S) = E[f(X) | X_S = x_S] = ∫ f(x_S, z) p(z | x_S) dz, estimated by self-normalised importance
    sampling, Σᵢ wᵢ f(x_S, zᵢ)/Σᵢ wᵢ with wᵢ ∝ p(x_S, zᵢ)/g(zᵢ); consistent as m → ∞ when g covers p(· | x_S). Items f
    does not read may be left out of p (integrated out), and only factors that change with i matter. Under this value
    function the Shapley values describe f together with the law of X: an item f never reads can get credit when it is
    linked to one f does read, so the dummy axiom holds for the game, not for f (Janzing et al. 2020; Aas et al. 2021).

    Hand-derived: predict = x₁; two 0/1 items always equal (p(0, 0) = p(1, 1) = ½); pool = the four records [0, 0],
    [0, 1], [1, 0], [1, 1] drawn from a uniform g, log_weight = log p. For x = [1, 1]: v(∅) = ½, v({0}) = 1 (only
    [1, 1] has weight), v({1}) = 1, v({0, 1}) = 1, so the table is [0.5, 1, 1, 1].
    """
    one = np.ndim(X) == 1
    X, P = np.atleast_2d(np.asarray(X, float)), np.atleast_2d(np.asarray(pool, float))
    n, d = X.shape
    m = len(P)
    groups = _groups(groups, d)
    masks = np.arange(2 ** len(groups)) if masks is None else np.asarray(masks, np.int64)
    K = _known(masks, groups, d)
    step = max(1, chunk_rows // m)
    vals, ess = np.empty((n, len(masks))), np.empty((n, len(masks)))
    for i in range(n):
        for a in range(0, len(masks), step):
            Kc = K[a:a + step]
            H = np.where(Kc[:, None, :], X[i][None, None, :], P[None, :, :]).reshape(-1, d)
            known = np.broadcast_to(Kc[:, None, :], (len(Kc), m, d)).reshape(-1, d)
            lw = np.broadcast_to(np.asarray(log_weight(H, known), float), (len(H),)).reshape(len(Kc), m)
            w = np.exp(lw - lw.max(1, keepdims=True))
            f = np.asarray(predict(H), float).reshape(len(Kc), m)
            vals[i, a:a + step] = (w * f).sum(1) / w.sum(1)
            ess[i, a:a + step] = w.sum(1) ** 2 / (w ** 2).sum(1)
    return {"values": vals[0] if one else vals, "ess": ess[0] if one else ess}


def shapley_from_values(v) -> np.ndarray:
    """Exact Shapley values from a full table of coalition values: each item's extra, averaged over every coalition it
    could join, with the weights that make every order of arrival equally likely.

    🗣️ Plain: line the items up in every possible order and let them join one at a time; each time an item joins,
    write down how much the answer moves. An item's Shapley value is its average move over all the orders. The values
    always add up to the patient's answer minus the background's average, whatever the model, so adding up is no sign
    that they are right about anything.
    💻 Developer: v (..., 2ᵏ), indexed by mask (bit j = item j known). For each item j: the masks S without bit j,
    weights |S|!(k − |S| − 1)!/k!, φⱼ = Σ weight·(v[S + j] − v[S]). Returns (..., k). O(k·2ᵏ) time; the table needs
    2ᵏ model averages, which is what makes exact values dear beyond about 20 items.
    🔬 Technical: φⱼ(v) = Σ_{S ⊆ N∖{j}} |S|!(k − |S| − 1)!/k! [v(S ∪ {j}) − v(S)] (Shapley 1953), the unique value with
    efficiency (Σⱼ φⱼ = v(N) − v(∅)), symmetry (items that add the same to every coalition get the same), dummy (an item
    that adds nothing to any coalition gets 0) and additivity (φ(v + w) = φ(v) + φ(w)). An interaction shared by a set
    T of items (v = c·[T ⊆ S]) is split c/|T| to each.

    Hand-derived: the table [0, 0.5, 0, 1] gives φ₀ = ½(0.5 − 0) + ½(1 − 0) = 0.75 and φ₁ = ½(0 − 0) + ½(1 − 0.5) = 0.25,
    which add up to v(N) − v(∅) = 1. Three items, v = 1 when items 0 and 1 are both known (else 0): [0.5, 0.5, 0].
    """
    v = np.asarray(v, float)
    k = int(round(math.log2(v.shape[-1])))
    if 2 ** k != v.shape[-1]:
        raise ValueError("the table needs 2**k coalition values")
    masks = np.arange(2 ** k)
    size = np.array([bin(s).count("1") for s in masks])
    phi = np.zeros(v.shape[:-1] + (k,))
    for j in range(k):
        S = masks[(masks >> j) & 1 == 0]
        w = np.array([math.factorial(s) * math.factorial(k - s - 1) / math.factorial(k) for s in size[S]])
        phi[..., j] = ((v[..., S | (1 << j)] - v[..., S]) * w).sum(-1)
    return phi


def shapley_orderings(value_of, k: int, n_orderings: int | None = None, seed: int = 42) -> dict:
    """Shapley values from orderings of the items: let the items join one at a time in each order and average each
    item's extra. Every order (k! of them) gives the exact values; a random sample of orders estimates them.

    🗣️ Plain: with nine items there are 362,880 orders of arrival. Rather than walk all of them, draw a few hundred at
    random and average; the estimate wobbles less the more orders are drawn, and never needs the full table.
    💻 Developer: value_of(masks) → values with the masks on the last axis (for example lambda m: table[..., m], or a
    call to coalition_values with masks=m, so only the coalitions visited are filled). n_orderings None: every
    permutation (itertools, sensible for k ≤ 8); otherwise that many rows of default_rng(seed).permutation(k), shared
    by every patient. One call of value_of on the unique masks met. contributions[o, ..., π_t] = v(first t items of
    order o) − v(first t − 1). Returns {"phi": mean over orders, "contributions" (n_orders, ..., k), "orders"}.
    O(n_orders·k) coalitions, at most min(2ᵏ, n_orders·k + 1) distinct.
    🔬 Technical: φⱼ = E_π[v(Pre_π(j) ∪ {j}) − v(Pre_π(j))] over uniform permutations π, the Shapley value's random
    order form; the sample mean over R independent orders is unbiased with variance Var_π(Δⱼ)/R (Castro, Gómez and
    Tejada 2009; Štrumbelj and Kononenko 2014). Efficiency holds exactly for every single order.

    Hand-derived: the table [0, 0.5, 0, 1] has two orders. Item 0 first: item 0 adds 0.5, item 1 adds 0.5. Item 1
    first: item 1 adds 0, item 0 adds 1. Averages 0.75 and 0.25, as from the table's weights.
    """
    if n_orderings is None:
        orders = np.array(list(itertools.permutations(range(k))), np.int64)
    else:
        rng = np.random.default_rng(seed)
        orders = np.array([rng.permutation(k) for _ in range(n_orderings)], np.int64)
    chain = np.zeros((len(orders), k + 1), np.int64)
    for t in range(k):
        chain[:, t + 1] = chain[:, t] | (np.int64(1) << orders[:, t])
    uniq, where = np.unique(chain, return_inverse=True)
    vals = np.asarray(value_of(uniq), float)
    walk = vals[..., where.reshape(chain.shape)]                       # (..., n_orders, k + 1)
    step = np.diff(walk, axis=-1)                                      # extra of the t-th item to join
    contrib = np.zeros(step.shape)
    np.put_along_axis(contrib, np.broadcast_to(orders, step.shape), step, axis=-1)
    contrib = np.moveaxis(contrib, -2, 0)                              # (n_orders, ..., k)
    return {"phi": contrib.mean(0), "contributions": contrib, "orders": orders}


def linear_shap(beta, X, background, groups=None) -> np.ndarray:
    """Shapley values of a model that adds its items up, in closed form: each item's weight times how far the patient
    sits from the background's average on that item.

    🗣️ Plain: if the score is "0.22 a point of severity plus 0.35 a comorbidity", then a patient with severity 8 among
    background patients averaging 5.5 gets 0.22 × 2.5 = 0.55 from severity, whatever else is on the chart. No table of
    coalitions is needed: for an additive score every coalition gives an item the same extra.
    💻 Developer: φ[i, j] = Σ_{c ∈ group j} beta[c]·(X[i, c] − mean(background[:, c])); groups default one column each;
    the intercept is not passed. Returns (n, k). O(n·d).
    🔬 Technical: for f(x) = β₀ + Σ_c β_c x_c, v_x(S) − v_x(S ∖ {j}) = Σ_{c ∈ j} β_c(x_c − b̄_c) for every S under the
    marginal value function, so φⱼ is that difference (and Σⱼ φⱼ = f(x) − f̄_background exactly). Under the conditional
    value function it holds only when the items are independent; on a curved scale such as risk = σ(f) it does not hold.

    Hand-derived: beta [2, 0], X [[3, 5]], background [[1, 1], [3, 9]]: the background averages [2, 5], so φ = [[2·(3 −
    2), 0·(5 − 5)]] = [[2, 0]]; with both columns as one group, [[2]].
    """
    X = np.atleast_2d(np.asarray(X, float))
    part = (X - np.asarray(background, float).mean(0)) * np.asarray(beta, float)
    return np.column_stack([part[:, g].sum(1) for g in _groups(groups, X.shape[1])])


def main_reason(phi) -> np.ndarray:
    """The item that raised each patient's answer most: the column of the largest Shapley value, or −1 when no value is
    above 0.

    🗣️ Plain: a waterfall's longest bar pointing up is the reason a report would give first for a flag. When every bar
    points down or none is there, the patient sits at or below the comparison group and no item raised them.
    💻 Developer: phi (n, k) → argmax over k where the row's maximum is > 0, else −1; ties go to the first column.
    Returns (n,) integers. O(n·k).
    🔬 Technical: r(x) = argmax_j φⱼ(x) on {x: maxⱼ φⱼ(x) > 0}. It inherits every choice behind φ: the value function,
    the background (φⱼ is relative to it), the scale and the model; two of these changed can change r with the model
    held fixed.

    Hand-derived: [[0.2, 0.5, −0.1], [−0.3, 0, −0.2]] gives [1, −1]: the second row's largest value is 0, not above 0.
    """
    P = np.atleast_2d(np.asarray(phi, float))
    return np.where(P.max(1) > 0, P.argmax(1), -1)
