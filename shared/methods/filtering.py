"""shared.methods.filtering — where is it now, given noisy reports so far? (module 24, 24.03.01). Four filters for a state that
moves between reports: Kalman (straight-line motion and reports), extended (a slope stands in for a curve), unscented (a few
chosen points stand in for a slope) and particle (many guesses stand in for a bell curve).

Conventions. Everything runs on a batch: any leading axes are separate tracks. Reports `z` are (..., T, d), one row for each time step;
a row holding a NaN is a lost report and is skipped whole. `mean` (..., n) and `cov` (..., n, n) are the belief at the time of the
first row, before that row is used, so the order is: correct with row 0, predict one step, correct with row 1, and so on. Nothing
returned at step t has used a report after t. `F`, `Q`, `H` are (n, n), (n, n), (d, n), or carry the batch axes; `R` is (d, d), or
(..., T, d, d) when the noise differs from report to report. Functions given by the caller act on the last axis and take any
number of leading axes. `residual(a, b)` is a − b unless a report is an angle, which must be wrapped.

The road functions let a state be "how much of the planned drive is done", one number, while reports are places on a map: `way` (D, K, 2) holds one
road for each of D tracks, as its place at planned time 0, slot, 2·slot, …, with straight lines between; before the start and past the end the first
and last pieces carry straight on."""
from __future__ import annotations

import heapq

import numpy as np

__all__ = ["kalman_predict", "kalman_correct", "kalman_filter", "extended_kalman_filter", "sigma_points", "unscented_kalman_filter",
           "systematic_resample", "particle_filter", "cheapest_road", "timed_road", "road_place", "road_slope", "road_nearest"]

SEED = 42


def _t(A):
    return np.swapaxes(A, -1, -2)


def _mv(A, x):
    return (A @ np.asarray(x)[..., None])[..., 0]


def _sym(P):
    return (P + _t(P)) / 2


def _gauss(e, S):
    """log N(e | 0, S) on the last axis."""
    return -0.5 * ((e * np.linalg.solve(S, e[..., None])[..., 0]).sum(-1) + np.linalg.slogdet(S)[1] + e.shape[-1] * np.log(2 * np.pi))


def _start(z, mean, cov):
    z, mean, cov = np.asarray(z, float), np.asarray(mean, float), np.asarray(cov, float)
    lead, n = z.shape[:-2], mean.shape[-1]
    return z, np.broadcast_to(mean, (*lead, n)).copy(), np.broadcast_to(cov, (*lead, n, n)).copy()


def _noise(R, t):
    R = np.asarray(R, float)
    return R if R.ndim == 2 else R[..., t, :, :]


def _keep(seen, new, old):
    """The new belief where a report came, the old one where it was lost."""
    return np.where(seen.reshape(seen.shape + (1,) * (new.ndim - seen.ndim)), new, old)


def _run(z, mean, cov, predict, correct) -> dict:
    """The loop all three bell-curve filters share: correct with row t if it came, store, predict to t + 1."""
    z, m, P = _start(z, mean, cov)
    out = {k: [] for k in ("mean", "cov", "mean_before", "cov_before", "loglik_steps")}
    for t in range(z.shape[-2]):
        if t:
            m, P = predict(m, P)
        out["mean_before"].append(m)
        out["cov_before"].append(P)
        seen = np.isfinite(z[..., t, :]).all(-1)
        ll = np.zeros(seen.shape)
        if seen.any():
            m1, P1, l1 = correct(m, P, np.where(seen[..., None], z[..., t, :], 0.0), t)
            m, P, ll = _keep(seen, m1, m), _keep(seen, P1, P), np.where(seen, l1, 0.0)
        out["mean"].append(m)
        out["cov"].append(P)
        out["loglik_steps"].append(ll)
    lead = z.ndim - 2
    out = {k: np.stack(v, axis=lead) for k, v in out.items()}
    out["loglik"] = out["loglik_steps"].sum(-1)
    return out


def kalman_predict(mean, cov, F, Q, steps: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Carry a bell-shaped belief forward with no new report: the middle moves, and the spread grows.

    🗣️ Plain: you know roughly where the vehicle was and how fast it was going, so you move your pencil mark along the road. The longer
    you go without hearing, the bigger the circle you must draw round the mark.
    💻 Developer: mean (..., n), cov (..., n, n); returns the pair after `steps` steps. O(steps·n³). With many steps it is a forecast.
    🔬 Technical: m ← F m, P ← F P Fᵀ + Q, repeated. Exact for x' = F x + w, w ~ N(0, Q) independent of x and from step to step. The mean and
    the covariance are right for any noise with those two moments; that the belief is a bell curve needs x and w to be Gaussian.

    Hand-derived: place 4 with variance 0.27, moving on 1 a step with variance 0.09: written as the state (place, 1), 5 with variance 0.36.
    """
    m, P = np.asarray(mean, float), np.asarray(cov, float)
    F, Q = np.asarray(F, float), np.asarray(Q, float)
    for _ in range(steps):
        m, P = _mv(F, m), _sym(F @ P @ _t(F) + Q)
    return m, P


def kalman_correct(mean, cov, z, H, R) -> dict:
    """Weigh one report against the belief: the surer of the two pulls harder, and the spread shrinks.

    🗣️ Plain: your pencil mark says one place and the radio says another. You settle between them, nearer to whichever you trust more. The
    share of the gap you move is called the gain. Afterwards you are surer than either was alone.
    💻 Developer: z (..., d). Returns {"mean", "cov", "gain" (..., n, d), "loglik": how likely that report was beforehand}. O(n²d + d³).
    🔬 Technical: S = H P Hᵀ + R, K = P Hᵀ S⁻¹, m ← m + K(z − H m), P ← (I − K H) P (I − K H)ᵀ + K R Kᵀ (Joseph form, which stays symmetric and
    positive). This is the Gaussian posterior if z = H x + v with v ~ N(0, R) independent of x ~ N(m, P). Needs S invertible.

    Hand-derived: belief 5 with variance 0.36, report 6 with variance 0.64: gain 0.36, so 5.36 with variance 0.36 × 0.64 = 0.2304.
    """
    m, P, z = np.asarray(mean, float), np.asarray(cov, float), np.asarray(z, float)
    H, R = np.asarray(H, float), np.asarray(R, float)
    return _correct(m, P, z - _mv(H, m), H, R)


def _correct(m, P, e, H, R) -> dict:
    S = _sym(H @ P @ _t(H) + R)
    K = _t(np.linalg.solve(S, H @ P))
    A = np.eye(m.shape[-1]) - K @ H
    return {"mean": m + _mv(K, e), "cov": _sym(A @ P @ _t(A) + K @ R @ _t(K)), "gain": K, "loglik": _gauss(e, S)}


def kalman_filter(z, F, Q, H, R, mean, cov) -> dict:
    """Predict, correct, predict, correct: the belief about a moving thing after each noisy report, from the past only.

    🗣️ Plain: move the pencil mark on, hear a report, settle between the two, and go round again. If a report is lost, just move the
    mark on and draw a bigger circle.
    💻 Developer: z (..., T, d), NaN rows skipped. Returns "mean" (..., T, n) and "cov" after each row, "mean_before" and "cov_before" it,
    "loglik_steps" (..., T) and their sum "loglik" (...,), which can be maximised to learn Q and R from past tracks. O(T·(n³ + d³)), O(1) live memory.
    🔬 Technical: the exact posterior p(x_t | z_1:t) for x_t = F x_{t−1} + w, z_t = H x_t + v, Gaussian start and noises, all independent, with
    F, Q, H, R known. It then has the least mean squared error of any estimate. If the noises are not Gaussian but have these
    variances, it is still the best linear estimate. With a wrong F, Q or R neither holds. Skipping a lost report is right only if
    its loss says nothing about the state beyond what the reports in hand already say.

    Hand-derived: start 4 with variance 0.27, one step moves on with variance 0.09, no report at the start, then a report 1 above the prediction
    with variance 0.64: the estimate rises by 0.36 and its variance is 0.2304. A lost report leaves 0.36.
    """
    F, Q, H = np.asarray(F, float), np.asarray(Q, float), np.asarray(H, float)

    def correct(m, P, row, t):
        o = kalman_correct(m, P, row, H, _noise(R, t))
        return o["mean"], o["cov"], o["loglik"]
    return _run(z, mean, cov, lambda m, P: kalman_predict(m, P, F, Q), correct)


def extended_kalman_filter(z, f, jac_f, Q, h, jac_h, R, mean, cov, residual=None) -> dict:
    """The Kalman filter for curved motion or curved reports: replace the curve by its slope at the current best guess.

    🗣️ Plain: a station reads distance and direction, and neither changes in a straight line as a vehicle drives past. Near your best
    guess a short piece of the curve looks straight, so pretend it is. That is fine while your guess is good and the bend is gentle.
    💻 Developer: f, h map (..., n) to (..., n) and (..., d); jac_f, jac_h return (..., n, n) and (..., d, n). Returns what `kalman_filter` does. `residual`
    wraps angles. One evaluation of f, h and each slope a step; the rest costs the same as the Kalman filter.
    🔬 Technical: first-order Taylor expansion of f at the corrected mean and h at the predicted mean. Equals the Kalman filter when both are linear.
    Otherwise the belief is an approximation with no guarantee: the error grows with curvature × variance, and it can drift
    away from the truth while stating a small spread. Needs f and h differentiable at the mean.

    Hand-derived: h(x) = x², belief 1 with variance 1, report 2 with variance 2: slope 2, S = 4 + 2 = 6, gain 1/3, so 1 + (2 − 1)/3 = 4/3 with variance 1/3.
    """
    sub = residual or np.subtract

    def predict(m, P):
        J = jac_f(m)
        return f(m), _sym(J @ P @ _t(J) + Q)

    def correct(m, P, row, t):
        o = _correct(m, P, sub(row, h(m)), np.asarray(jac_h(m), float), _noise(R, t))
        return o["mean"], o["cov"], o["loglik"]
    return _run(z, mean, cov, predict, correct)


def sigma_points(mean, cov, spread: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """A handful of points that carry a belief's middle and spread, so a curve can be applied to points and not to a slope.

    🗣️ Plain: to see what a bend in the road does to your circle of doubt, do not measure the bend at the centre only. Send the centre and a
    few places on the edge round the bend, and see where they come out.
    💻 Developer: mean (..., n), cov (..., n, n). Returns points (..., 2n + 1, n), centre first, and weights (2n + 1,) adding to 1. One Cholesky: O(n³).
    `spread` is n + κ: edge points lie √spread standard deviations out. Below n the centre weight is negative and a variance can come out negative.
    🔬 Technical: x_0 = m, x_±i = m ± √(n + κ) L_i with P = L Lᵀ; weights κ/(n + κ) and 1/(2(n + κ)). The weighted mean and covariance equal m and P.
    For a Gaussian belief the mean of g(x) is exact for polynomials g up to degree 3; n + κ = 3 also matches the fourth moment along each axis L_i.

    Hand-derived: mean 1, variance 1, spread 3: points 1 and 1 ± √3 with weights 2/3, 1/6, 1/6. The mean of x² is 2/3 + 8/6 = 2 = 1² + 1; the slope alone says 1.
    """
    m, P = np.asarray(mean, float), np.asarray(cov, float)
    n = m.shape[-1]
    L = _t(np.linalg.cholesky(P)) * np.sqrt(spread)                          # rows are the columns of the Cholesky factor
    w = np.full(2 * n + 1, 1 / (2 * spread))
    w[0] = (spread - n) / spread
    c = m[..., None, :]
    return np.concatenate([c, c + L, c - L], axis=-2), w


def _through(X, w, g, sub):
    """Push points through g: the outputs' weighted mean, and deviations from it. Deviations go through `sub`, so angles wrap."""
    Y = g(X)
    c = Y[..., :1, :]
    off = sub(Y, c)
    mid = (w[:, None] * off).sum(-2, keepdims=True)
    return (c + mid)[..., 0, :], off - mid


def unscented_kalman_filter(z, f, Q, h, R, mean, cov, residual=None, spread: float | None = None) -> dict:
    """The Kalman filter for curved motion or curved reports, using a few well-placed points and no slope.

    🗣️ Plain: instead of pretending the bend is straight at your best guess, try the best guess and a few places on the edge of your
    circle, see what the station would read from each, and draw the new circle round those.
    💻 Developer: as `extended_kalman_filter` without the two slope functions. f and h are called on (..., 2n + 1, n). `spread` defaults to max(3, n).
    Costs 2n + 1 evaluations of f and h a step, and two Cholesky factorisations.
    🔬 Technical: sigma points of the corrected belief go through f, Q is added, and new points are drawn from the prediction to go through h: K = P_xz S⁻¹,
    P ← P − K S Kᵀ. Equals the Kalman filter when f and h are linear. Otherwise still one Gaussian, updated linearly in z, so an
    approximation: better means than one slope when the curve is smooth, with no promise of better estimates.

    Hand-derived: h(x) = x², belief 1 with variance 1, report 2 with variance 2: predicted report 2, its variance 6 + 2 = 8, covariance with x 2, gain 1/4: estimate 1
    with variance 1/2, where the extended filter says 4/3 with 1/3.
    """
    sub = residual or np.subtract
    spread = float(max(3, np.shape(mean)[-1])) if spread is None else spread

    def predict(m, P):
        X, w = sigma_points(m, P, spread)
        mid, D = _through(X, w, f, np.subtract)
        return mid, _sym(_t(D) @ (w[:, None] * D) + Q)

    def correct(m, P, row, t):
        X, w = sigma_points(m, P, spread)
        zhat, D = _through(X, w, h, sub)
        S = _sym(_t(D) @ (w[:, None] * D) + _noise(R, t))
        C = _t(X - m[..., None, :]) @ (w[:, None] * D)
        K = _t(np.linalg.solve(S, _t(C)))
        e = sub(row, zhat)
        return m + _mv(K, e), _sym(P - K @ S @ _t(K)), _gauss(e, S)
    return _run(z, mean, cov, predict, correct)


def systematic_resample(weights, u) -> np.ndarray:
    """Copy the likely guesses and drop the unlikely ones, keeping the number of guesses the same.

    🗣️ Plain: lay the guesses end to end, each as long as its weight, and walk along in equal strides from a random first step. A long guess is
    stepped on several times, a short one perhaps never. Each footprint becomes a guess with an equal say.
    💻 Developer: weights (..., N) adding to 1, u (...,) in [0, 1), one draw for each track. Returns indices (..., N) into the last axis. O(N).
    🔬 Technical: index of the first cumulative weight above (i + u)/N, i = 0..N−1. Particle j is copied ⌊N w_j⌋ or ⌈N w_j⌉ times, and N w_j on average. Unbiased,
    but a particle with N w_j < 1 may vanish for good, which is how a small cloud loses a minority peak.

    Hand-derived: weights 0.5, 0.1, 0.1, 0.3 with u = 0.5: marks at 0.125, 0.375, 0.625, 0.875 land in guesses 0, 0, 2, 3 (ends 0.5, 0.6, 0.7, 1.0).
    """
    w = np.asarray(weights, float)
    N = w.shape[-1]
    ends = np.cumsum(w, axis=-1)
    ends = ends / ends[..., -1:]
    marks = (np.arange(N) + np.asarray(u, float)[..., None]) / N
    flat_e, flat_m = ends.reshape(-1, N), np.broadcast_to(marks, w.shape).reshape(-1, N)
    row = np.arange(len(flat_e))[:, None]
    idx = np.searchsorted((flat_e + row).ravel(), (flat_m + row).ravel(), side="right").reshape(-1, N) - row * N
    return np.clip(idx, 0, N - 1).reshape(w.shape)


def particle_filter(z, move, loglik, start, seed: int = SEED, resample_below: float = 0.5, look=None) -> dict:
    """Follow a moving thing with many guesses: move each one, weigh each by the report, copy the good ones.

    🗣️ Plain: send out a thousand imaginary drivers. Each drives on in its own way. When a report comes, those near it count for more and
    those far off count for less; now and then drop the hopeless ones and copy the good ones. Where they crowd is where the vehicle probably is,
    and they can crowd in two places at once.
    💻 Developer: start (..., N, n); move(x, rng) advances one step, noise included; loglik(row, x) → (..., N), where `row` is z[..., t, :]; −inf rules a
    guess out. Lost rows are skipped. look(t, x, w) is called after each correction and its results come back in "seen". Also "mean" (..., T, n),
    "cov", "ess" (..., T) and "loglik". O(T·N·n) time, O(N·n) memory for each track. Same seed, same answer; its random numbers are not those of
    default_rng(seed), so `start` may be drawn from that.
    🔬 Technical: sequential importance resampling with the motion model as proposal. w ∝ w·p(z_t | x); systematic resampling when the effective sample size 1/Σw² falls
    below resample_below·N. Any motion and any report density are allowed, many peaks included. Under mild conditions (bounded likelihood, a model
    that forgets its past) averages converge to the true posterior's with error O(1/√N) for a fixed state size; N must grow
    fast with that size. A part of the state that never moves, such as a choice of road, is not refreshed: once lost it stays lost.

    Hand-derived: guesses 0, 1, 2 with equal weights, a report at 0 with variance 1: weights in ratio 1 : e^−½ : e^−2, so 0.5741, 0.3482, 0.0777 and mean 0.5036.
    """
    z, x = np.asarray(z, float), np.array(start, float)
    # its own stream: a caller who draws `start` from default_rng(seed) must not hand the first move the same numbers
    N, rng = x.shape[-2], np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    lw = np.full(x.shape[:-1], -np.log(N))
    total = np.zeros(x.shape[:-2])
    out, seen_by_look = {"mean": [], "cov": [], "ess": []}, []
    for t in range(z.shape[-2]):
        if t:
            x = move(x, rng)
        row = z[..., t, :]
        seen = np.isfinite(row).all(-1)
        if seen.any():
            lw = lw + np.where(seen[..., None], loglik(np.where(seen[..., None], row, 0.0), x), 0.0)
            top = lw.max(-1, keepdims=True)
            if not np.isfinite(top).all():
                raise ValueError(f"every particle of a track is ruled out by the report at step {t}")
            s = top[..., 0] + np.log(np.exp(lw - top).sum(-1))
            total, lw = total + s, lw - s[..., None]
        w = np.exp(lw)
        m = (w[..., None] * x).sum(-2)
        d = x - m[..., None, :]
        ess = 1 / (w * w).sum(-1)
        out["mean"].append(m)
        out["cov"].append(_t(d) @ (w[..., None] * d))
        out["ess"].append(ess)
        if look is not None:
            seen_by_look.append(look(t, x, w))
        thin = ess < resample_below * N
        if thin.any():
            idx = systematic_resample(w, rng.random(ess.shape))
            x = np.where(thin[..., None, None], np.take_along_axis(x, idx[..., None], axis=-2), x)
            lw = np.where(thin[..., None], -np.log(N), lw)
    lead = z.ndim - 2
    out = {k: np.stack(v, axis=lead) for k, v in out.items()}
    return {**out, "loglik": total, "seen": seen_by_look, "particles": x, "weights": np.exp(lw)}


def cheapest_road(price, start, goal, shut=()) -> list:
    """The road across a square grid that costs least, paying each cell's price on entering it; some cells may be shut.

    🗣️ Plain: spread out from the start, always from the cheapest place reached so far, and note which cell you came from. When you reach the goal,
    walk the notes back.
    💻 Developer: price (rows, cols), start and goal as (row, col), shut a collection of cells. Returns the cells from start to goal, or [] if there is no
    way. Moves are up, down, left and right. O(n log n) for n cells. Among equally cheap roads it returns one, the same one every time.
    🔬 Technical: Dijkstra's algorithm. Prices must not be negative; a cell's cost is then final when it leaves the queue.

    Hand-derived: prices [[0, 5, 1], [1, 1, 1]] from (0, 0) to (0, 2): along the top costs 6; down, along and up costs 1 + 1 + 1 + 1 = 4 and wins. With (1, 1) shut, the top.
    """
    price = np.asarray(price, float)
    if (price < 0).any():
        raise ValueError("prices must not be negative")
    start, goal, shut = tuple(start), tuple(goal), {tuple(c) for c in shut}
    best, came, queue = {start: 0.0}, {}, [(0.0, start)]
    while queue:
        paid, cell = heapq.heappop(queue)
        if cell == goal:
            road = [cell]
            while road[-1] != start:
                road.append(came[road[-1]])
            return road[::-1]
        if paid > best[cell]:
            continue
        for i, j in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            nxt = (cell[0] + i, cell[1] + j)
            if nxt in shut or not (0 <= nxt[0] < price.shape[0] and 0 <= nxt[1] < price.shape[1]):
                continue
            total = paid + price[nxt]
            if total < best.get(nxt, np.inf):
                best[nxt], came[nxt] = total, cell
                heapq.heappush(queue, (total, nxt))
    return []


def timed_road(places, minutes, slot, pieces: int) -> tuple[np.ndarray, float]:
    """Turn a list of places and the planned minutes between them into a timetable: the place at every `slot` planned minutes.

    🗣️ Plain: if it is 4 minutes to the bridge and 12 more to the village, write down where you should be at 4, 8, 12 and 16 minutes.
    💻 Developer: places (n, 2), minutes (n − 1,). Returns (way (pieces + 1, 2), planned minutes to the last place). Past the last place the road carries
    straight on, so a guess may overshoot. Stack the ways of several tracks to feed the other road functions.
    🔬 Technical: linear interpolation of the places at 0, slot, 2·slot, …; exact at every place if each step takes a whole number of slots, otherwise
    corners are cut.

    Hand-derived: (0, 0), (2, 0), (2, 1) with 4 and 8 minutes, a place every 4: (0, 0), (2, 0), (2, 0.5), (2, 1), then (2, 1.5); 12 minutes to the end.
    """
    xy, at = np.asarray(places, float), np.r_[0, np.cumsum(np.asarray(minutes, float))]
    u = slot * np.arange(pieces + 1)
    way = np.stack([np.interp(u, at, xy[:, k]) for k in range(2)], -1)
    return way + np.maximum(u - at[-1], 0)[:, None] * (xy[-1] - xy[-2]) / (at[-1] - at[-2]), float(at[-1])


def _leg(way, u, slot):
    """Piece number, where it starts and the step along it, for planned times u (D, ...)."""
    way, u = np.asarray(way, float), np.asarray(u, float)
    i = np.clip(np.floor_divide(u, slot), 0, way.shape[1] - 2).astype(int)
    d = np.arange(len(u)).reshape(-1, *[1] * (u.ndim - 1))
    return u / slot - i, way[d, i], way[d, i + 1] - way[d, i]


def road_place(way, u, slot) -> np.ndarray:
    """Where on the map a vehicle is when so many planned minutes of its drive are done.

    🗣️ Plain: a railway timetable says where the train should be at each minute. Read it at "18 minutes done" and it gives the place, even if
    the train took 25 minutes to get there.
    💻 Developer: way (D, K, 2), u (D, ...); returns (D, ..., 2). A table look-up and one interpolation: O(1) for each number.
    🔬 Technical: p(u) = w_i + (u/slot − i)(w_{i+1} − w_i), i = ⌊u/slot⌋ held to 0..K−2. Continuous, piecewise linear, and not differentiable where the
    road bends or the going changes.

    Hand-derived: places (0, 0), (2, 0), (2, 1) at 0, 4 and 8 minutes: 6 minutes done is (2, 0.5); 10 carries straight on to (2, 1.5).
    """
    f, a, step = _leg(way, u, slot)
    return a + step * f[..., None]


def road_slope(way, u, slot) -> np.ndarray:
    """Which way the road runs there, and how far one planned minute carries a vehicle along it.

    🗣️ Plain: at that point on the timetable, which way is the train facing, and how far does it go in the next minute?
    💻 Developer: as `road_place`; returns (D, ..., 2), distance per planned minute. This is the slope an extended Kalman filter needs.
    🔬 Technical: p'(u) = (w_{i+1} − w_i)/slot inside a piece. At a join the piece ahead is used; the true derivative does not exist there.

    Hand-derived: places (0, 0), (2, 0), (2, 1) at 0, 4 and 8 minutes: (0.5, 0) at 2 minutes, (0, 0.25) at 6, where the going is half as fast.
    """
    return _leg(way, u, slot)[2] / slot


def road_nearest(way, xy, slot) -> tuple[np.ndarray, np.ndarray]:
    """Turn a reported place into planned minutes done, by moving it to the nearest point of the road.

    🗣️ Plain: the radio gives a spot in a field. The vehicle keeps to the road, so slide the spot to the nearest bit of road and read
    off the timetable there.
    💻 Developer: way (D, K, 2), xy (D, T, 2), NaN rows give NaN. Returns planned minutes (D, T) and planned minutes for each unit of distance there (D, T): times
    the report's spread, that is its spread in minutes. O(D·T·K).
    🔬 Technical: argmin over pieces of |xy − a − f·step|², with f = ⟨xy − a, step⟩/|step|² held to [0, 1] except at the two open ends. On one long straight
    piece, noise of variance σ² in each direction becomes Gaussian with variance σ²/|p'|². Near a bend, a change of going, or a second piece close by it does not.

    Hand-derived: places (0, 0), (2, 0), (2, 1) at 0, 4 and 8 minutes: a report at (1, 0.3) slides to (1, 0), 2 minutes, 2 minutes a unit; (2.5, 0.75) to 7, 4 a unit.
    """
    way, xy = np.asarray(way, float), np.asarray(xy, float)
    a, step, p = way[:, None, :-1], np.diff(way, axis=1)[:, None], xy[:, :, None]
    size = (step ** 2).sum(-1)
    f = ((p - a) * step).sum(-1) / size
    f[..., 1:] = np.maximum(f[..., 1:], 0)
    f[..., :-1] = np.minimum(f[..., :-1], 1)
    i = ((p - a - f[..., None] * step) ** 2).sum(-1).argmin(-1)[..., None]
    u = slot * (i + np.take_along_axis(f, i, -1))[..., 0]
    return u, np.take_along_axis(np.broadcast_to(slot / np.sqrt(size), f.shape), i, -1)[..., 0]
