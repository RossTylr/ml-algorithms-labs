"""shared.methods.local — local explanations of one model's answer for one patient (module 27.02): a straight line
fitted to the model's answers on made-up records around the patient, each weighted by how close it is (LIME); a rule
made of the patient's own item bins that keeps the model's answer on records sharing those bins (anchors); and the
nearest change to the patient's record that takes the answer under a line (counterfactuals). A model is any function
from rows of items to answers; each explanation here describes that function, on the scale it returns, and says
nothing by itself about the process that made the data."""
from __future__ import annotations

import numpy as np

__all__ = ["kernel_weights", "effective_sample_size", "independent_draws", "weighted_line", "lime_weights",
           "item_bins", "rule_masks", "rule_counts", "anchor_precision", "choose_anchor", "nearest_change"]


def kernel_weights(distance, width: float) -> np.ndarray:
    """How much a made-up record counts in a local fit: fully at the patient, less with distance, at a rate set by
    the kernel width.

    🗣️ Plain: a record identical to the patient counts fully; one a kernel width away counts 0.61 of that; two widths
    away 0.14. A narrow width makes the fit listen only to the closest few records; a wide one to all of them, so the
    "local" line turns into one line for every patient.
    💻 Developer: w = exp(−d² / (2·width²)), elementwise, for distances d ≥ 0 in the caller's units (in module 27.02,
    standard deviations of each item). Returns an array the shape of distance. O(size).
    🔬 Technical: the Gaussian kernel π_x(z) = exp(−D(x, z)²/(2σ²)) with width σ. Ribeiro, Singh and Guestrin (2016)
    write exp(−D²/σ²), the same family with σ scaled by √2.

    Hand-derived: distances [0, 1, 2] at width 1 give [1, e^−0.5, e^−2] = [1, 0.6065, 0.1353]; at width 2, distance 2
    gives e^−0.5 = 0.6065.
    """
    d = np.asarray(distance, float)
    return np.exp(-d ** 2 / (2.0 * float(width) ** 2))


def effective_sample_size(weights, axis: int = -1) -> np.ndarray:
    """How many equally weighted records a set of weights is worth.

    🗣️ Plain: 2,000 records whose weights are nearly all close to zero behave like a handful of records that count
    equally. The effective sample size is that handful: a fit resting on six of them is a fit to six records, however
    many were drawn.
    💻 Developer: (Σw)² / Σw² along axis; weights ≥ 0, not all zero. Returns a float or an array without that axis.
    O(size).
    🔬 Technical: Kish's n_eff = (Σᵢ wᵢ)² / Σᵢ wᵢ²: the variance of a weighted mean of independent values with common
    variance s² is s²/n_eff. It equals m for equal weights and 1 when one weight carries everything.

    Hand-derived: [1, 1, 1, 1] → 16/4 = 4; [1, 0.5] → 1.5²/1.25 = 1.8; [1, 0, 0] → 1.
    """
    w = np.asarray(weights, float)
    return w.sum(axis) ** 2 / (w ** 2).sum(axis)


def independent_draws(pool, shape, seed: int = 42) -> np.ndarray:
    """Made-up records with every item drawn on its own from the pool's recorded values, so the links between items
    are cut.

    🗣️ Plain: to make a record, pick one patient's age, a second patient's severity, a third patient's length of
    stay, and so on. Each item on its own looks real; together they can describe a patient nobody has seen, such as a
    25-day stay at the lowest severity.
    💻 Developer: pool (N, d); shape an int or tuple; for every cell an independent row index from
    default_rng(seed).integers(0, N), so out[..., j] = pool[idx[..., j], j]. Returns (*shape, d). O(prod(shape)·d).
    🔬 Technical: draws from ∏ⱼ P̂ⱼ, the product of the pool's empirical marginals, not from its joint law P̂: any
    dependence between items is lost. LIME's tabular code also draws each item on its own (Ribeiro, Singh and Guestrin
    2016 leave the sampler to the data type).

    Hand-derived: a pool whose two items are always equal, [[0, 0], [1, 1]], gives each item 0 or 1 with chance ½
    on its own, so [0, 1] and [1, 0], records no row holds, each come up ¼ of the time.
    """
    P = np.asarray(pool, float)
    shape = (shape,) if np.isscalar(shape) else tuple(shape)
    idx = np.random.default_rng(seed).integers(0, len(P), size=shape + (P.shape[1],))
    return P[idx, np.arange(P.shape[1])]


def weighted_line(X, y, w, ridge: float = 0.0) -> dict:
    """The straight line, with an intercept, that best fits y from X when each row counts by its weight.

    🗣️ Plain: ordinary least squares, except that rows with a large weight pull the line towards themselves and rows
    with a weight near zero hardly count. R² says how much of the weighted spread of y the line accounts for: 1 is a
    perfect fit, 0 no better than the weighted average.
    💻 Developer: X (..., m, d), y (..., m), w (..., m), batched over the leading axes. A = [1, X]; solve
    (AᵀWA + ridge·diag(0, 1, …, 1)) β = AᵀWy with a pseudo-inverse, so a fit resting on too few records still returns
    numbers (unstable ones); the intercept is never penalised. Returns {"coef" (..., d), "intercept" (...), "r2" (...)},
    with r2 = 1 − Σw(y − ŷ)² / Σw(y − ȳ_w)². O(m·d²) per fit.
    🔬 Technical: β̂ = argmin Σᵢ wᵢ(yᵢ − β₀ − xᵢᵀβ)² + ridge·‖β‖²; with ridge 0, β̂ reproduces exactly any y that is
    linear in X whenever AᵀWA has full rank, whatever the weights.

    Hand-derived: x = [0, 1, 2], y = [0, 1, 4], equal weights: x̄ = 1, ȳ = 5/3, slope Σ(x − 1)(y − 5/3)/Σ(x − 1)² = 4/2
    = 2, intercept 5/3 − 2 = −1/3; the residuals [1/3, −2/3, 1/3] leave R² = 1 − (2/3)/(26/3) = 12/13. Weights
    [1, 1, 0] fit the first two rows exactly: slope 1, intercept 0, R² 1. Equal weights with ridge 2: slope
    4/(2 + 2) = 1 and, unpenalised, intercept 5/3 − 1 = 2/3.
    """
    X, y, w = np.asarray(X, float), np.asarray(y, float), np.asarray(w, float)
    A = np.concatenate([np.ones(X.shape[:-1] + (1,)), X], -1)
    AtW = np.swapaxes(A * w[..., None], -1, -2)
    G = AtW @ A
    if ridge:
        G = G + ridge * np.diag(np.r_[0.0, np.ones(X.shape[-1])])
    beta = (np.linalg.pinv(G) @ (AtW @ y[..., None]))[..., 0]
    fit = (A @ beta[..., None])[..., 0]
    ybar = (w * y).sum(-1, keepdims=True) / w.sum(-1, keepdims=True)
    r2 = 1 - (w * (y - fit) ** 2).sum(-1) / (w * (y - ybar) ** 2).sum(-1)
    return {"coef": beta[..., 1:], "intercept": beta[..., 0], "r2": r2}


def lime_weights(x, Z, fZ, scale, widths, ridge: float = 0.0) -> dict:
    """LIME's local surrogate for each patient: the weighted straight line through the model's answers on records
    around the patient, at each kernel width, with the weights in units of each item's scale.

    🗣️ Plain: ask the model about many made-up records, count each by how close it is to the patient, and draw the
    straight line that best fits the answers. The line's slope for an item is the explanation: how far the model's
    answer moves, near this patient, per unit of that item. The kernel width says what "near" means; R² says how well
    the line fits the records it listened to, and the effective sample size how many records that was.
    💻 Developer: x (n, d) patients, Z (n, m, d) records, fZ (n, m) the model's answers on them (one stacked call to
    the model), scale (d,), widths (k,). U = (Z − x)/scale; distance ‖U‖ (Euclidean); for each width
    w = kernel_weights(distance, width) and weighted_line(U, fZ, w, ridge). Returns {"coef" (n, k, d) per unit of
    scale, "intercept" (n, k) the line's answer at the patient, "r2" (n, k), "ess" (n, k), "distance" (n, m)}.
    O(n·k·m·d²) time; memory O(n·m·d).
    🔬 Technical: ĝ_x = argmin_g Σᵢ π_x(zᵢ)(f(zᵢ) − g(zᵢ))² over affine g, with π_x the Gaussian kernel on the scaled
    Euclidean distance (Ribeiro, Singh and Guestrin 2016, with all items kept and no penalty unless ridge > 0). If f is
    affine in the items, ĝ_x = f for every x, width and sampler; otherwise ĝ_x depends on all three.

    Hand-derived: f(z) = 3 + 2·z₀ − z₁ with scale [2, 1] gives coef [4, −1] (2 per unit × 2 units per scale step),
    the intercept f(x) and R² 1 at every width, since the line is the model itself.
    """
    x, Z, fZ = np.asarray(x, float), np.asarray(Z, float), np.asarray(fZ, float)
    U = (Z - x[:, None, :]) / np.asarray(scale, float)
    dist = np.sqrt((U ** 2).sum(-1))
    widths = np.atleast_1d(np.asarray(widths, float))
    out = {k: [] for k in ("coef", "intercept", "r2", "ess")}
    for s in widths:
        w = kernel_weights(dist, s)
        fit = weighted_line(U, fZ, w, ridge)
        for k in ("coef", "intercept", "r2"):
            out[k].append(fit[k])
        out["ess"].append(effective_sample_size(w))
    res = {k: np.stack(v, 1) for k, v in out.items()}
    res["distance"] = dist
    return res


def item_bins(X, cuts) -> np.ndarray:
    """Each item's bin for each record, cut at given points: a bin runs from its lower cut (included) to its upper
    cut (excluded).

    🗣️ Plain: severity cut at 3.2, 5.3 and 7.5 gives four bins: below 3.2, 3.2 up to 5.3, 5.3 up to 7.5, and 7.5 or
    more. A value exactly on a cut goes into the bin above, so every record falls in exactly one bin.
    💻 Developer: X (n, d); cuts a list of d sorted arrays of cut points (an empty array puts every value in bin 0).
    bin = number of cuts ≤ value (np.searchsorted, side "right"). Returns (n, d) integers. O(n·d·log cuts).
    🔬 Technical: bᵢⱼ = #{c ∈ Cⱼ : c ≤ xᵢⱼ}, so bin k of item j is the half-open interval [c_k, c_{k+1}) with
    c₀ = −∞ and the last bin unbounded above; the bins partition the line.

    Hand-derived: cuts [3.2, 5.3, 7.5]: 1.0 → 0, 3.2 → 1, 7.49 → 2, 7.5 → 3, 10 → 3.
    """
    X = np.atleast_2d(np.asarray(X, float))
    return np.column_stack([np.searchsorted(np.asarray(c, float), X[:, j], side="right") for j, c in enumerate(cuts)])


def rule_masks(d: int, max_items: int) -> np.ndarray:
    """Every rule of one to max_items items, as integer masks (bit j set: item j is held at the patient's bin),
    shortest first.

    🗣️ Plain: with nine items, the rules of one item are nine, of two items 36, of three 84 and of four 126: 255 in
    all. Listing every one means the search for the best rule misses none of them.
    💻 Developer: the masks in range(1, 2**d) with 1 to max_items bits set, sorted by number of bits and then by value.
    Returns (r,) int64. O(2ᵈ).
    🔬 Technical: the subsets S ⊆ {0, …, d − 1} with 1 ≤ |S| ≤ L, Σ_{l=1}^{L} C(d, l) of them; an anchor is one such
    S, read as the conjunction ⋀_{j∈S} [bin_j(z) = bin_j(x)].

    Hand-derived: d = 3, up to 2 items: [1, 2, 4] (one item each), then [3, 5, 6] (two items): 6 rules.
    """
    m = np.arange(1, 2 ** d, dtype=np.int64)
    size = np.array([bin(int(v)).count("1") for v in m])
    keep = size <= max_items
    return m[keep][np.lexsort((m[keep], size[keep]))]


def rule_counts(x_bins, pool_bins, values=None) -> dict:
    """For every rule over d items: how many pool records share the patient's bin on every item of the rule, and the
    sums of any value columns over those records.

    🗣️ Plain: a rule such as "severity 7.5 or more and three or more comorbidities" covers the records that match on
    both. Counting the matches gives the rule's coverage; summing the model's flag over them gives how often the flag
    held among real records that match (precision on real records), and summing true risk gives their average true
    risk.
    💻 Developer: x_bins (d,), pool_bins (N, d), values None or (N, k). Each record's agreement pattern with the
    patient is coded as a d-bit integer; bincount by pattern, then a sum over supersets (one pass per item) gives, for
    every mask S, the records matching on every item of S. Returns {"n" (2ᵈ,), "sums" (2ᵈ, k)}; mask 0 counts all N.
    O(N·d + d·2ᵈ).
    🔬 Technical: n(S) = Σᵢ ∏_{j∈S} [bᵢⱼ = b_xj] = Σ_{T ⊇ S} c(T), with c(T) the number of records whose set of
    agreeing items is exactly T: the superset (zeta) transform over the lattice of subsets. Coverage is n(S)/N and
    precision on real records is sums(S)/n(S).

    Hand-derived: pool bins [[0, 0], [0, 1], [1, 1]] against the patient's [0, 1]: agreement patterns 01, 11 and 10
    (codes 1, 3, 2), so rule {item 0} matches 2, {item 1} matches 2, {both} matches 1, and the empty rule all 3.
    """
    B = np.atleast_2d(np.asarray(pool_bins))
    d = B.shape[1]
    code = (B == np.asarray(x_bins)[None, :]).astype(np.int64) @ (np.int64(1) << np.arange(d, dtype=np.int64))
    n = np.bincount(code, minlength=2 ** d).astype(float)
    V = np.zeros((len(B), 0)) if values is None else np.asarray(values, float).reshape(len(B), -1)
    sums = np.column_stack([np.bincount(code, weights=V[:, k], minlength=2 ** d) for k in range(V.shape[1])]) \
        if V.shape[1] else np.zeros((2 ** d, 0))
    masks = np.arange(2 ** d)
    for j in range(d):
        low = masks[(masks >> j) & 1 == 0]
        n[low] += n[low | (1 << j)]
        sums[low] += sums[low | (1 << j)]
    return {"n": n, "sums": sums}


def anchor_precision(same, x_bins, pool, pool_bins, masks, n_samples: int = 200, seed: int = 42) -> np.ndarray:
    """Each rule's precision on filled-in records: hold the rule's items in the patient's bins, take everything else
    from a random pool record, and count how often the model's answer stays the patient's.

    🗣️ Plain: to test "severity 7.5 or more", take 200 records at random, give each a severity drawn from records with
    severity 7.5 or more, leave their other items as they were, and ask the model. If 196 of the 200 are still
    flagged, the rule's precision is 0.98. The filled-in records keep the rule's items and borrow the rest, so they can
    be patients nobody has seen.
    💻 Developer: same(records (r, d)) → booleans, True where the model's answer equals the patient's. One draw per
    patient, shared by every rule (common random numbers): base = n_samples random pool rows; for each item j a column
    of n_samples values drawn from pool rows in the patient's bin of j. Rule S's records are base with columns S
    replaced. One call of same on len(masks)·n_samples stacked records. Returns (len(masks),) shares.
    O(len(masks)·n_samples·d) memory and model calls.
    🔬 Technical: estimates prec(S) = P_D(f(z) = f(x) | bin_S(z) = bin_S(x)) with D the pool's product law
    D(z | S) = ∏_{j∈S} P̂(zⱼ | bin of x) × P̂(z_{−S}): the rule's items are drawn independently of the rest, in the
    spirit of Ribeiro, Singh and Guestrin (2018), whose search samples from the data with the anchor's items fixed.
    Each estimate is a mean of n_samples Bernoulli draws; picking the best of many rules on the same draws flatters it.

    Hand-derived: pool records [[0, 0], [1, 0], [1, 1], [0, 1]] (two 0/1 items, bins equal to values), model "flag
    when item 0 is 1", patient [1, 1]: holding item 0 keeps every record flagged (precision 1); holding item 1 alone
    leaves item 0 to chance, so precision is ½ in expectation.
    """
    P, B = np.asarray(pool, float), np.asarray(pool_bins)
    rng = np.random.default_rng(seed)
    d = P.shape[1]
    base = P[rng.integers(0, len(P), n_samples)]
    repl = np.column_stack([P[rng.choice(np.flatnonzero(B[:, j] == x_bins[j]), n_samples), j] for j in range(d)])
    masks = np.asarray(masks, np.int64)
    keep = ((masks[:, None] >> np.arange(d)) & 1).astype(bool)                     # (r, d) items held
    Z = np.where(keep[:, None, :], repl[None, :, :], base[None, :, :])           # (r, n_samples, d)
    return np.asarray(same(Z.reshape(-1, d)), float).reshape(len(masks), n_samples).mean(1)


def choose_anchor(masks, precision, coverage, tau: float = 0.95) -> int:
    """The anchor: among rules whose precision reaches tau, the one that covers the most records; −1 when none does.

    🗣️ Plain: a rule must keep the model's answer at least, say, 95 times in 100; of the rules that do, the most useful
    is the one that applies to the most patients. When no rule reaches the line, there is no anchor, and saying so is
    the honest answer.
    💻 Developer: masks (r,), precision (r,), coverage (r,). Valid = precision ≥ tau. Among valid rules: largest
    coverage, then fewer items, then higher precision, then the earlier mask. Returns an index into masks, or −1. O(r).
    🔬 Technical: S* = argmax {cov(S) : prec(S) ≥ τ} (Ribeiro, Singh and Guestrin 2018), with prec and cov estimated as
    the caller chose; their search adds a confidence bound on prec, this choice takes the estimate as it is.

    Hand-derived: masks [1, 2, 3], precision [0.90, 0.96, 1.00], coverage [0.5, 0.3, 0.1]: at tau 0.95 the valid rules
    are masks 2 and 3, and mask 2 covers more, so index 1; at tau 0.99 only mask 3 is valid (index 2); at tau 1.01
    none (−1).
    """
    m, p, c = np.asarray(masks, np.int64), np.asarray(precision, float), np.asarray(coverage, float)
    ok = np.flatnonzero(p >= tau)
    if not len(ok):
        return -1
    size = np.array([bin(int(v)).count("1") for v in m[ok]])
    order = np.lexsort((m[ok], -p[ok], size, -c[ok]))
    return int(ok[order[0]])


def nearest_change(predict, X, grids, scale, line: float, floor=None) -> dict:
    """For each patient, the smallest change to one item that takes the model's answer below a line, searched over a
    grid of allowed values for every item.

    🗣️ Plain: for a flagged patient, try every allowed value of every item, one item at a time, and keep the changes
    that bring the model's answer under the flag line; the explanation is the smallest of them, measured in each item's
    own spread. It says what would change the model's mind, not what would change the patient's outcome, and an item
    can only move as far as its grid allows: whole numbers, ranges, and items that cannot fall.
    💻 Developer: predict(records (r, d)) → answers; X (n, d); grids a list of d arrays of allowed values (empty: the
    item may not change); scale (d,); floor (d,) booleans, True where the item may not fall below the patient's value.
    One stacked call of predict on n·Σ|grid| records. Distance |v − xⱼ|/scaleⱼ; ties go to the lower item index and
    then the smaller value. Returns {"item" (n,) (−1: no change works), "value" (n,), "distance" (n,) (inf: none),
    "answer" (n,), "item_value" (n, d), "item_distance" (n, d)} — the last two the nearest working change per item.
    O(n·Σ|grid|·d) memory and model calls.
    🔬 Technical: x′ = argmin {‖x′ − x‖_{1,s} : f(x′) < t, x′ − x has one non-zero entry, x′ⱼ ∈ Gⱼ}, a one-item,
    grid-restricted form of Wachter, Mittelstadt and Russell (2018), who minimise a scaled L1 distance (by the median
    absolute deviation) plus a penalty on missing the target; with one item changed the L1 and every other p-norm
    agree. Nothing in the objective asks whether moving xⱼ changes the outcome.

    Hand-derived: f(z) = z₀ + 2·z₁, patient [1, 1] (answer 3), line 2, grids z₀ ∈ {0, 0.5, 1, 1.5}, z₁ ∈ {0, 0.5, 1},
    scale [1, 1]: no z₀ on the grid gets under 2 (z₀ = 0 gives exactly 2); z₁ = 0 gives 1, distance 1, so the answer
    is item 1, value 0. With −0.5 added to z₀'s grid (answer 1.5, distance 1.5) and scale [2, 1], item 0 is nearer
    (0.75); with floor [False, True], z₁ may not fall and item 0 wins at scale [1, 1] (distance 1.5).
    """
    X = np.atleast_2d(np.asarray(X, float))
    n, d = X.shape
    scale = np.asarray(scale, float)
    floor = np.zeros(d, bool) if floor is None else np.asarray(floor, bool)
    item_value, item_dist = np.full((n, d), np.nan), np.full((n, d), np.inf)
    blocks = [(j, np.asarray(g, float)) for j, g in enumerate(grids) if len(g)]
    recs = []
    for j, g in blocks:
        Z = np.repeat(X[:, None, :], len(g), 1)
        Z[:, :, j] = g[None, :]
        recs.append(Z.reshape(-1, d))
    ans_all = np.asarray(predict(np.concatenate(recs)), float) if recs else np.zeros(0)
    item_ans, at = np.full((n, d), np.nan), 0
    for j, g in blocks:
        a = ans_all[at:at + n * len(g)].reshape(n, len(g))
        at += n * len(g)
        dist = np.abs(g[None, :] - X[:, [j]]) / scale[j]
        ok = (a < line) & (g[None, :] != X[:, [j]]) & (~floor[j] | (g[None, :] >= X[:, [j]]))
        dist = np.where(ok, dist, np.inf)
        k = np.lexsort((np.broadcast_to(g, dist.shape), dist), axis=1)[:, 0]
        best = dist[np.arange(n), k]
        has = np.isfinite(best)
        item_dist[has, j], item_value[has, j], item_ans[has, j] = best[has], g[k[has]], a[np.flatnonzero(has), k[has]]
    item = np.where(np.isfinite(item_dist).any(1), np.argmin(item_dist, 1), -1)
    rows = np.arange(n)
    pick = np.maximum(item, 0)
    return {"item": item, "value": np.where(item >= 0, item_value[rows, pick], np.nan),
            "distance": np.where(item >= 0, item_dist[rows, pick], np.inf),
            "answer": np.where(item >= 0, item_ans[rows, pick], np.nan),
            "item_value": item_value, "item_distance": item_dist}
