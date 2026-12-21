"""shared.methods.patterns — shapes in a series of readings (module 22, 22.05.01): how alike two records are once their timing may
stretch (dynamic time warping), which stretch of one record has no look-alike anywhere else in it (the matrix profile), where a
finished record changes (PELT), and how likely it is, reading by reading, that a change has just happened (Bayesian online
changepoint detection, BOCPD), with the running sum (CUSUM) as the plain rule beside it.

Conventions. Time is the last axis; any leading axes are separate records, run together. Indices count from 0. A change "at s" means
reading s is the first of a new segment. Nothing here fills a gap: every function expects a number at every hour, so a missing reading
needs a rule before it arrives. `bocpd` and `cusum` use, at hour t, readings up to hour t and nothing later; `pelt` and `matrix_profile`
read the whole record."""
from __future__ import annotations

import numpy as np

__all__ = ["dtw", "dtw_path", "znorm_distance", "matrix_profile", "discords", "segment_cost", "pelt", "bocpd", "cusum"]

COSTS = ("mean", "linear")


def _band(n: int, m: int, band) -> int:
    b = max(n, m) if band is None else int(band)
    if b < 0:
        raise ValueError("band must be 0 or more")
    if abs(n - m) > b:
        raise ValueError("no warping path fits: the lengths differ by more than the band")
    return b


def dtw(a, b, band=None) -> np.ndarray:
    """How far apart two records are once each is allowed to run faster or slower than the other (dynamic time warping).

    🗣️ Plain: lay two heart-rate traces side by side. Plain distance compares 9 o'clock with 9 o'clock. Warping may pair one patient's
    9 o'clock with the other's 10 o'clock, if that makes the two climbs line up, but it must keep the order of the hours and pair the
    first hours and the last hours. The band says how far apart in time a pair may be; a band of 0 is plain distance.
    💻 Developer: a (..., n) and b (..., m), broadcast against each other over the leading axes; band = largest |i − j| allowed
    (None: any). Returns the distance, shape of the broadcast leading axes. Fills the table row by row, keeping two rows: O(n·m) steps
    (O(n·band) with a band), each a vector operation over all pairs; memory O(pairs·m).
    🔬 Technical: D(i, j) = (a_i − b_j)² + min(D(i−1, j−1), D(i−1, j), D(i, j−1)), D(0, 0) = 0, and DTW = √D(n, m). Boundary: the path
    starts at (1, 1) and ends at (n, m); monotone and continuous steps. Band: |i − j| ≤ w (Sakoe–Chiba). DTW is not a metric: two
    different records can be 0 apart, and the triangle inequality can fail. With w = 0 and n = m it is the Euclidean distance.

    Hand-derived: a = [0, 0, 1, 3], b = [0, 1, 3, 3] (b one hour ahead): Euclidean √(0 + 1 + 4 + 0) = √5 = 2.236 (band 0); warping
    pairs a's second 0 with b's first 0 and a's 3 with both of b's 3s, so DTW = 0 with band 1.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    n, m = a.shape[-1], b.shape[-1]
    w = _band(n, m, band)
    lead = np.broadcast_shapes(a.shape[:-1], b.shape[:-1])
    prev = np.full(lead + (m + 1,), np.inf)
    prev[..., 0] = 0.0
    for i in range(1, n + 1):
        cur = np.full(lead + (m + 1,), np.inf)
        for j in range(max(1, i - w), min(m, i + w) + 1):
            best = np.minimum(np.minimum(prev[..., j - 1], prev[..., j]), cur[..., j - 1])
            cur[..., j] = (a[..., i - 1] - b[..., j - 1]) ** 2 + best
        prev = cur
    return np.sqrt(prev[..., m])


def dtw_path(a, b, band=None) -> tuple[float, list]:
    """The warping itself: which hour of one record is paired with which hour of the other.

    🗣️ Plain: the list of pairs that gives the warped distance. A long run of pairs that share one hour means that hour was
    stretched to cover several hours of the other record.
    💻 Developer: a (n,), b (m,), band as in `dtw`. Returns (distance, path), path a list of (i, j) from (0, 0) to (n − 1, m − 1).
    Keeps the whole table: O(n·m) time and memory.
    🔬 Technical: the same recursion as `dtw`, then a walk back from (n, m) choosing at each step the predecessor that achieved the
    minimum (ties: diagonal first, then i − 1, then j − 1).

    Hand-derived: a = [0, 0, 1, 3], b = [0, 1, 3, 3] → distance 0, path (0,0) (1,0) (2,1) (3,2) (3,3).
    """
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    n, m = len(a), len(b)
    w = _band(n, m, band)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - w), min(m, i + w) + 1):
            D[i, j] = (a[i - 1] - b[j - 1]) ** 2 + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    i, j, path = n, m, [(n - 1, m - 1)]
    while (i, j) != (1, 1):
        steps = [(i - 1, j - 1), (i - 1, j), (i, j - 1)]
        i, j = min(steps, key=lambda s: D[s])
        path.append((i - 1, j - 1))
    return float(np.sqrt(D[n, m])), path[::-1]


def _znorm(W) -> np.ndarray:
    W = np.asarray(W, float)
    sd = W.std(-1, keepdims=True)
    flat = sd < 1e-9
    return np.where(flat, 0.0, (W - W.mean(-1, keepdims=True)) / np.where(flat, 1.0, sd))


def znorm_distance(a, b) -> np.ndarray:
    """How different the shapes of two stretches are, once each has its own level and its own size taken away.

    🗣️ Plain: each stretch is shifted to average 0 and stretched or squeezed to the same size before comparing. Only the shape is left,
    so a 60-beat spike and a 1-beat blip in the same place look identical. A perfectly flat stretch has no shape at all: two flat
    stretches count as identical, and a flat stretch sits a fixed distance from every stretch that is not flat.
    💻 Developer: a, b (..., m), broadcast. Returns (...,) distances. O(m). A flat stretch (SD 0) becomes all zeros, so two flat stretches
    are 0 apart and a flat one is √m from any stretch that is not flat.
    🔬 Technical: ẑ = (x − x̄)/s with s the population SD; d = ‖ẑ_a − ẑ_b‖ = √(2m(1 − ρ)) for Pearson correlation ρ, so 0 ≤ d ≤ 2√m,
    with √(2m) for uncorrelated shapes. The flat convention corresponds to ρ = ½ against any non-flat stretch.

    Hand-derived: [1, 2, 1] and [1, 9, 1] are 0 apart; [1, 2, 3] and [3, 2, 1] are 2√3 = 3.464 apart; a flat [5, 5, 5] is √3 = 1.732
    from [1, 2, 3].
    """
    za, zb = _znorm(a), _znorm(b)
    return np.sqrt(((za - zb) ** 2).sum(-1))


def matrix_profile(x, m: int, exclusion: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """For every stretch of m hours in a record, how far it is from its closest look-alike elsewhere in the same record.

    🗣️ Plain: slide a window of m hours along the record. For each window, find the most similar window anywhere else in the same
    record, comparing shapes only. A low value means the shape happens again (a *motif*); a high value means nothing else in the record
    looks like it (a *discord*). Windows that overlap too much are not allowed to count as look-alikes of each other.
    💻 Developer: x (..., T) with no gaps; m window length; exclusion = how many starts either side are barred (default ⌈m/2⌉).
    Returns (profile, index), each (..., T − m + 1): the distance to the nearest neighbour and where it starts (−1 if every other window
    is barred). Brute force on all pairs: O(T²·m) time, O(T²) memory per record; records run together.
    🔬 Technical: P_i = min_{|i − j| > e} d(x_{i:i+m}, x_{j:j+m}), d the z-normalised Euclidean distance of `znorm_distance` (so
    0 ≤ P ≤ 2√m). The exclusion zone e removes trivial matches with the window's own shifts. Z-normalising discards level and scale,
    so the profile sees shape only. A flat window has none; by the convention of `znorm_distance` it is √m from every window that is
    not flat and 0 from another flat window, so a flat window with a flat look-alike outside the exclusion zone has P = 0.

    Hand-derived: x = [1, 2, 1, 2, 1, 9, 1, 2], m = 3, exclusion 1: windows [1,2,1] (start 0), [1,2,1] (start 2) and [1,9,1] (start 4)
    have the same shape, so P = 0 at starts 0, 2 and 4. x = [5, 5, 5, 1, 2, 3, 7, 7, 7], m = 3, exclusion 1: the flat windows at starts
    0 and 6 are each other's look-alike, P = 0; in [5, 5, 5, 1, 2, 3, 4, 1] the one flat window has P = √3 = 1.732.
    """
    x = np.asarray(x, float)
    T = x.shape[-1]
    if not 2 <= m <= T:
        raise ValueError("m must lie between 2 and the record's length")
    e = int(np.ceil(m / 2)) if exclusion is None else int(exclusion)
    Z = _znorm(np.lib.stride_tricks.sliding_window_view(x, m, axis=-1))
    sq = (Z * Z).sum(-1)
    D2 = sq[..., :, None] + sq[..., None, :] - 2 * np.einsum("...im,...jm->...ij", Z, Z)
    k = Z.shape[-2]
    near = np.abs(np.arange(k)[:, None] - np.arange(k)[None, :]) <= e
    D2 = np.where(near, np.inf, np.clip(D2, 0, None))
    idx = D2.argmin(-1)
    prof = np.sqrt(np.take_along_axis(D2, idx[..., None], -1)[..., 0])
    return prof, np.where(np.isfinite(prof), idx, -1)


def discords(profile, m: int, cut: float) -> list:
    """The stretches with no close look-alike, most unusual first, never two that overlap.

    🗣️ Plain: from a record's matrix profile, take the window whose nearest look-alike is furthest away, mark it, set aside every
    window that overlaps it, and repeat while the next one is still above the line. Each mark is one *discord*: a find to go and check.
    💻 Developer: profile (T') or (N, T') from `matrix_profile`; m its window length; cut the line. Returns a list of (record, start)
    pairs, records in order and, within one, highest first. O(N·T'·finds).
    🔬 Technical: greedy top-k discord search with a threshold stop: s_1 = argmax P, then s_{k+1} = argmax over |s − s_i| ≥ m for
    every earlier i, while P(s) > cut. The answer depends on m, on the exclusion zone used to build P, and on the cut.

    Hand-derived: profile [0.1, 2.0, 1.9, 0.2, 1.5, 0.3], m = 2, cut 1: start 1 (2.0), then 2 overlaps it and is set aside, then 4 (1.5).
    """
    P = np.atleast_2d(np.asarray(profile, float))
    out = []
    for i, row in enumerate(P):
        r = row.copy()
        while True:
            j = int(np.argmax(r))
            if not r[j] > cut:
                break
            out.append((i, j))
            r[max(0, j - m + 1): j + m] = -np.inf
    return out


def _sums(X):
    X = np.asarray(X, float)
    t = np.broadcast_to(np.arange(X.shape[-1], dtype=float), X.shape)
    z = np.zeros(X.shape[:-1] + (1,))
    c = lambda v: np.concatenate([z, np.cumsum(v, -1)], -1)  # noqa: E731
    return c(np.ones_like(X)), c(t), c(t * t), c(X), c(X * X), c(t * X)


def _cost(S, s, t, kind):
    """Cost of segments [s, t) from the prefix sums S; s and t broadcast against the leading axes."""
    n, si, sii, sx, sxx, sxi = (np.take_along_axis(v, np.asarray(t), -1) - np.take_along_axis(v, np.asarray(s), -1) for v in S)
    with np.errstate(divide="ignore", invalid="ignore"):
        yy = sxx - sx * sx / n
        if kind == "mean":
            return np.where(n > 0, yy, 0.0)
        tt, ty = sii - si * si / n, sxi - si * sx / n
        return np.where(n > 0, np.where(tt > 1e-12, yy - ty * ty / tt, np.where(n > 0, yy, 0.0)), 0.0)


def segment_cost(x, start: int, end: int, cost: str = "mean", sigma: float = 1.0) -> float:
    """What it costs to describe readings start … end − 1 as one piece: a flat level, or a straight line.

    🗣️ Plain: draw the best flat line (or the best sloping line) through a stretch of readings and add up the squared misses, measured in
    units of the usual hour-to-hour scatter. A stretch that really is one piece costs little.
    💻 Developer: x (T,), 0 ≤ start < end ≤ T, cost "mean" or "linear", sigma the scatter. Returns a float. O(end − start).
    🔬 Technical: C = Σ (x_i − x̄)²/σ² for "mean"; for "linear", the residual sum of squares of the least-squares line in i, over σ².
    This is −2 log-likelihood of a Gaussian segment with known σ, up to a constant. Both costs satisfy C(a, b) ≥ C(a, t) + C(t, b), the
    condition PELT's pruning needs.

    Hand-derived: [0, 0, 1] costs 2/3 as a level (mean 1/3); [2, 3, 3] costs 2/3; [1, 2, 3, 3] costs 0.3 as a line (slope 0.7) and
    2.75 as a level.
    """
    if cost not in COSTS:
        raise ValueError(f"cost must be one of {COSTS}")
    x = np.asarray(x, float).ravel()
    if not 0 <= start < end <= len(x):
        raise ValueError("need 0 <= start < end <= len(x)")
    return float(_cost(_sums(x), [start], [end], cost)[0]) / sigma ** 2


def pelt(x, penalty: float, cost: str = "mean", sigma: float = 1.0, min_size: int = 2):
    """Where a finished record changes: the set of change hours that best trades closeness of fit against a charge for each change.

    🗣️ Plain: after the stay is over, cut the record into pieces so that each piece is well described by one flat level (or one
    straight line). Every cut is charged a fixed price, the *penalty*, so a cut is made only where it buys more fit than it costs. A low
    price cuts at every wobble; a high price cuts only at a large change. It needs the whole record, so it dates a change after the fact.
    💻 Developer: x (T,) or (N, T); penalty in the same units as `segment_cost`; min_size the shortest piece (use 3 or more for
    "linear"). Returns an int array of change hours for (T,), a list of them for (N, T). Optimal partitioning over all records at once,
    one hour at a time: F[t] = min over kept s of F[s] + C(s, t) + penalty, then candidates that can never win again are dropped
    (pruning). Worst case O(N·T²) time, O(N·T) memory.
    🔬 Technical: minimise Σ_k C(segment_k) + β·(number of changes) exactly (Killick, Fearnhead & Eckley 2012). Pruning: if
    F(s) + C(s, t) > F(t), s is never again the best last change, provided C(a, b) ≥ C(a, t) + C(t, b) (true for both costs here);
    with a minimum piece length the drop takes effect min_size hours later. The answer equals optimal partitioning without pruning.
    The model is a sequence of flat (or straight) pieces with Gaussian noise of known σ; a gradual climb is not one.

    Hand-derived: [0, 0, 0, 3, 3, 3], mean cost, σ 1, penalty 2: one cut costs 2, none costs 13.5, so the change is at 3. On a climb
    [0, 0, 1, 2, 3, 3]: none 9.5, a cut at 3 costs 2/3 + 2/3 + 2 = 3.33, two cuts (2, 4) cost 0.5 + 4 = 4.5, so the cut is at 3,
    an hour after the climb began at 2.
    """
    if cost not in COSTS:
        raise ValueError(f"cost must be one of {COSTS}")
    X = np.asarray(x, float)
    one = X.ndim == 1
    X = np.atleast_2d(X)
    N, T = X.shape
    S, k = _sums(X), int(min_size)
    F = np.full((N, T + 1), np.inf)
    F[:, 0] = -penalty
    last = np.zeros((N, T + 1), int)
    dropped = np.full((N, T + 1), np.inf)                         # the hour at which each candidate was found unable to win
    rows = np.arange(N)[:, None]
    for t in range(k, T + 1):
        s = np.arange(0, t - k + 1)
        c = _cost(S, np.broadcast_to(s, (N, len(s))), np.full((N, len(s)), t), cost) / sigma ** 2
        tot = F[:, s] + c + penalty
        tot[dropped[:, s] <= t - k] = np.inf
        best = tot.argmin(1)
        F[:, t], last[:, t] = tot[rows[:, 0], best], s[best]
        lose = (F[:, s] + c > F[:, t][:, None]) & np.isinf(dropped[:, s])
        dropped[:, s] = np.where(lose, t, dropped[:, s])
    out = []
    for i in range(N):
        cps, t = [], T
        while t > 0:
            t = last[i, t]
            if t > 0:
                cps.append(t)
        out.append(np.array(cps[::-1], int))
    return out[0] if one else out


def bocpd(x, hazard: float, sigma: float, mu0: float = 0.0, sigma0: float = 10.0) -> np.ndarray:
    """After each reading, the chance that the current stretch began 0, 1, 2, … readings ago: the run length.

    🗣️ Plain: at every hour keep a list of guesses about when the present stretch began, each with a chance. A new reading that fits
    the long-standing level keeps the old guesses alive; one that does not fit shifts the chance onto "it began just now". A small, fixed
    chance of a change every hour (the *hazard*) is the only thing that lets a new stretch start. It uses only readings so far, so it can
    run as the readings arrive.
    💻 Developer: x (T,) or (N, T); hazard = chance of a change in any hour (1/expected run); sigma = known reading scatter; the level of
    each stretch is drawn from N(mu0, sigma0²). Returns R (..., T, T + 1): R[..., t, r] = P(run length r | readings 0 … t). O(T²) time
    and memory for each record; records run together.
    🔬 Technical: Adams & MacKay (2007) with a constant hazard H and a Gaussian of known variance with a conjugate Gaussian prior on its
    mean. Growth: P(r_t = r + 1, x_{1:t}) = P(r_{t−1} = r, x_{1:t−1}) π_t^{(r)} (1 − H); change: P(r_t = 0, x_{1:t}) =
    Σ_r P(r_{t−1} = r, x_{1:t−1}) π_t^{(r)} H, with π_t^{(r)} = N(x_t | m_r, σ² + 1/τ_r), τ_r = 1/σ0² + r/σ², m_r = (μ0/σ0² + Σ x/σ²)/τ_r
    over the r readings before x_t. With this convention P(r_t = 0) = H at every t, and r_t = r ≥ 1 means x_t is the r-th reading of
    its stretch. Exact under its model: level shifts, independent Gaussian noise of known σ, memoryless changes; a gradual climb is none.

    Hand-derived: x = [0, 3], H = 0.1, σ = 1, σ0 = 1, μ0 = 0. After 0: P(r = 0) = 0.1, P(r = 1) = 0.9. Reading 3: a stretch begun
    just before it predicts N(0, 2), density 0.0297; the old stretch, having seen one 0, predicts N(0, 1.5), density 0.0162. So
    P(r = 1) ∝ 0.1 × 0.0297 and P(r = 2) ∝ 0.9 × 0.0162, shared out over 0.9: P(r = 1) = 0.152, P(r = 2) = 0.748, P(r = 0) = 0.1.
    """
    X = np.asarray(x, float)
    one = X.ndim == 1
    X = np.atleast_2d(X)
    N, T = X.shape
    lh, l1h = np.log(hazard), np.log1p(-hazard)
    C = np.concatenate([np.zeros((N, 1)), np.cumsum(X, 1)], 1)
    logR = np.full((N, T + 1), -np.inf)
    logR[:, 0] = 0.0
    out = np.zeros((N, T, T + 1))
    for t in range(T):
        r = np.arange(t + 1)                                      # run lengths before reading t
        S = C[:, t][:, None] - C[:, t - r]                        # sum of the r readings before x_t
        tau = 1 / sigma0 ** 2 + r / sigma ** 2
        mean = (mu0 / sigma0 ** 2 + S / sigma ** 2) / tau
        var = sigma ** 2 + 1 / tau
        lp = -0.5 * (np.log(2 * np.pi * var) + (X[:, t][:, None] - mean) ** 2 / var)
        a = logR[:, : t + 1] + lp
        new = np.full((N, T + 1), -np.inf)
        new[:, 1 : t + 2] = a + l1h
        top = a.max(1, keepdims=True)
        new[:, 0] = (top + np.log(np.exp(a - top).sum(1, keepdims=True)))[:, 0] + lh
        top = new.max(1, keepdims=True)
        new -= top + np.log(np.exp(new - top).sum(1, keepdims=True))
        logR = new
        out[:, t] = np.exp(new)
    return out[0] if one else out


def cusum(z, k: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Two running sums that grow while readings sit above (or below) their usual level by more than an allowance, and empty otherwise.

    🗣️ Plain: each hour, add how far the reading is above usual, less a small allowance; never let the total drop below zero. A run of
    raised readings piles up; ordinary scatter keeps emptying it. A second sum does the same for readings below usual. Ring when either
    passes a line. It uses only readings so far.
    💻 Developer: z (..., T) readings already put in units of the usual scatter around the usual level; k the allowance. Returns
    (upper, lower), each (..., T), both ≥ 0. O(T).
    🔬 Technical: S⁺_t = max(0, S⁺_{t−1} + z_t − k), S⁻_t = max(0, S⁻_{t−1} − z_t − k), S_0 = 0 before the first reading (Page 1954).
    For a step of size δ (in SDs) from a known level, k = δ/2 with a line h is the classic choice; it assumes independent readings.

    Hand-derived: z = [0, 1, 2, −3], k = 0.5: upper 0, 0.5, 2.0, 0; lower 0, 0, 0, 2.5.
    """
    z = np.asarray(z, float)
    up, lo = np.zeros_like(z), np.zeros_like(z)
    u = d = np.zeros(z.shape[:-1])
    for t in range(z.shape[-1]):
        u = np.maximum(0, u + z[..., t] - k)
        d = np.maximum(0, d - z[..., t] - k)
        up[..., t], lo[..., t] = u, d
    return up, lo
