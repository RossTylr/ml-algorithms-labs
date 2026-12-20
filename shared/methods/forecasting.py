"""shared.methods.forecasting — what comes next in a series, from its own past (module 22, 22.01.01). Moving averages with even,
straight-line and fading weights, the mean for each weekday, Holt-Winters (a level, a slope and a weekly shape, each kept up to date), and rolling-origin
forecasts, where each forecast is made from the days before it and from nothing later.

Conventions. Time is the last axis; any leading axes are separate series. An average stored at day t has used day t and earlier days, so
as a forecast it is for day t + 1 or later: shift it before scoring. `holt_winters` does that shift itself: `forecast[..., t]` is the
forecast *for* day t, made with days up to t − horizon. Weights are listed newest day first.

The ARIMA family (22.02.01) is below them: autocorrelations, ARIMA with a weekly season and outside columns fitted by exact Gaussian likelihood, and
vector autoregression. Its signs are those of statsmodels: x_t = φ x_{t−1} + e_t + θ e_{t−1}, so an MA term that damps a difference is negative.

The decomposition models (22.03.01) are last: Prophet's joined-up line with bends and seasons of smooth waves, the Theta method, and a TBATS-type model. Their
seasons are sine and cosine columns, and their forecasts are paths: from one day on, for as many days as asked."""
from __future__ import annotations

import numpy as np
from scipy.optimize import leastsq
from scipy.signal import lfilter
from scipy.stats import chi2
from scipy.stats import f as f_dist

__all__ = ["smoothing_weights", "lag_and_noise", "setting_for_age", "moving_average", "weighted_moving_average", "exponential_smoothing",
           "seasonal_mean", "holt_winters_start", "holt_winters", "rolling_origin", "acf", "pacf", "ar_from_pacf", "ljung_box", "arima_polynomials",
           "arma_sample", "arima_fit", "arima_forecast", "var_fit", "var_forecast", "granger", "waves", "bend_places", "one_bend", "prophet_fit",
           "prophet_path", "prophet_objective", "theta_path", "trig_season_path"]

KINDS = ("simple", "weighted", "exponential")


def _kind(kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    return kind


def _window(k) -> int:
    if int(k) != k or k < 1:
        raise ValueError("a window is a whole number of days, 1 or more")
    return int(k)


def _share(a, name: str) -> np.ndarray:
    a = np.asarray(a, float)
    if not ((a >= 0) & (a <= 1)).all():
        raise ValueError(f"{name} must lie between 0 and 1")
    return a


def smoothing_weights(kind: str, setting, n: int | None = None) -> np.ndarray:
    """How much each past day counts in an average, newest day first; the weights add up to 1.

    🗣️ Plain: a simple average listens equally to each of the last k days. A weighted one listens most to today and a little less to each
    day before. A fading (exponential) one never quite forgets: each older day counts a fixed share less than the day after it.
    💻 Developer: kind "simple" or "weighted" with setting = window k; "exponential" with setting = alpha and `n` days kept (default: until what
    is left out is below 1e-12). Returns a 1-d array. O(n).
    🔬 Technical: w_j = 1/k; w_j = 2(k − j)/(k(k + 1)); w_j = α(1 − α)^j, for ages j = 0, 1, …. The exponential weights, cut at n, are rescaled to sum to 1.

    Hand-derived: simple 4 gives 0.25 four times; weighted 4 gives 0.4, 0.3, 0.2, 0.1; exponential 0.5 gives 0.5, 0.25, 0.125, ….
    """
    if _kind(kind) == "exponential":
        a = float(_share(setting, "alpha"))
        if a == 0:
            raise ValueError("alpha must be above 0")
        n = n or (1 if a == 1 else int(np.ceil(np.log(1e-12) / np.log1p(-a))))
        w = a * (1 - a) ** np.arange(n)
        return w / w.sum()
    k = _window(setting)
    return np.full(k, 1 / k) if kind == "simple" else 2 * np.arange(k, 0, -1) / (k * (k + 1))


def lag_and_noise(weights) -> tuple[float, float]:
    """What an average costs and what it buys: (average age of the days in it, share of day-to-day chance left in it).

    🗣️ Plain: an average is always a little out of date, because it is made of old days. Its average age says how out of date. In return the
    lucky and unlucky days partly cancel; the second number is the share of the day-to-day wobble that is left.
    💻 Developer: weights newest first, summing to 1. O(n).
    🔬 Technical: age = Σ j w_j, left = √(Σ w_j²). On a straight ramp the average is exactly `age` days behind the newest day it used (so age + 1
    behind as a forecast of the next day); on a step, a curve or a season it is not. `left` is sd(average)/sd(one day) for uncorrelated days of equal
    variance.

    Hand-derived: four equal days: age (0 + 1 + 2 + 3)/4 = 1.5 and √(1/4) = 0.5. Weights 0.4, 0.3, 0.2, 0.1: age 1.0 and √0.30 = 0.5477.
    """
    w = np.asarray(weights, float)
    if abs(w.sum() - 1) > 1e-9:
        raise ValueError("weights must sum to 1")
    return float(np.arange(len(w)) @ w), float(np.sqrt((w ** 2).sum()))


def setting_for_age(kind: str, age):
    """The window or the alpha that gives an average a chosen average age, so that the three kinds can be compared at equal lag.

    🗣️ Plain: a 7-day simple average, a 10-day weighted one and a fading one that gives today a quarter of the say are all, on average, 3 days out
    of date. Turn one dial, the age, and read off the setting for each.
    💻 Developer: returns an int window, or a float alpha. Ages 0, 1, 2, … always give whole windows; other ages may not, and then it raises.
    🔬 Technical: average ages are (k − 1)/2, (k − 1)/3 and (1 − α)/α, so k = 2a + 1, k = 3a + 1 and α = 1/(1 + a). At equal age a simple and an
    exponential average (with a long past) also leave the same noise, 1/√(2a + 1); a weighted one leaves √(2(6a + 3)/(3(3a + 1)(3a + 2))), less for any a ≥ 1.

    Hand-derived: age 3: windows 7 and 10, and alpha 1/4.
    """
    if age < 0:
        raise ValueError("an average age is 0 days or more")
    if _kind(kind) == "exponential":
        return 1 / (1 + float(age))
    return _window(round((2 if kind == "simple" else 3) * age + 1, 9))


def _trailing(x, w) -> np.ndarray:
    x = np.asarray(x, float)
    out = np.full(x.shape, np.nan)
    k, T = len(w), x.shape[-1]
    if k <= T:
        out[..., k - 1:] = sum(w[j] * x[..., k - 1 - j:T - j] for j in range(k))
    return out


def moving_average(x, k: int) -> np.ndarray:
    """The simple moving average (SMA): the plain mean of the last k days, up to and including each day.

    🗣️ Plain: add up the last k days and divide by k. Tomorrow, drop the oldest day and add the newest.
    💻 Developer: x (..., T) → (..., T); the first k − 1 entries are NaN. O(T·k) here, O(T) with a running sum. Memory: the last k days.
    🔬 Technical: m_t = (1/k) Σ_{j<k} x_{t−j}. A window that is a multiple of a season's length removes that season exactly if it is additive.

    Hand-derived: 1, 2, 3, 4 with k = 3: nothing, nothing, 2, 3.
    """
    return _trailing(x, smoothing_weights("simple", k))


def weighted_moving_average(x, k: int) -> np.ndarray:
    """The weighted moving average (WMA): the last k days, the newest counting k times, the one before k − 1 times, down to once.

    🗣️ Plain: like the simple average, but yesterday's news counts for less than today's, and the day before for less again.
    💻 Developer: x (..., T) → (..., T); the first k − 1 entries are NaN. O(T·k). Memory: the last k days.
    🔬 Technical: m_t = Σ_{j<k} 2(k − j)/(k(k + 1)) x_{t−j}.

    Hand-derived: 1, 1, 1, 2 with k = 4: (4·2 + 3·1 + 2·1 + 1·1)/10 = 1.4.
    """
    return _trailing(x, smoothing_weights("weighted", k))


def exponential_smoothing(x, alpha, start=None) -> np.ndarray:
    """The exponential moving average (EMA), also called simple exponential smoothing: move a fixed share of the way to each new day.

    🗣️ Plain: keep one number, your running idea of a normal day. Each day close a fixed share of the gap between it and what happened.
    💻 Developer: x (..., T) → (..., T). `alpha` and `start` may carry leading axes that broadcast with x's. `start` is the level before the first day
    (default: the first day itself). O(T), memory one number a series.
    🔬 Technical: l_t = α x_t + (1 − α) l_{t−1}. Best possible one-step forecast (least squares) if the series is a random walk seen through
    uncorrelated noise and α is matched to their two sizes; otherwise a convenient rule.

    Hand-derived: 1, 2, 2 with alpha 0.5 from a start of 1: 1, 1.5, 1.75.
    """
    x, a = np.asarray(x, float), _share(alpha, "alpha")
    level = x[..., 0] if start is None else np.asarray(start, float)
    out = []
    for t in range(x.shape[-1]):
        level = a * x[..., t] + (1 - a) * level
        out.append(level)
    return np.stack(np.broadcast_arrays(*out), axis=-1)


def seasonal_mean(x, period: int) -> np.ndarray:
    """The plain mean of every day so far at the same place in the cycle, such as every Monday up to and including this one.

    🗣️ Plain: to guess next Monday, average all the Mondays on record.
    💻 Developer: x (..., T) → (..., T). As a forecast h days ahead, shift by the smallest multiple of `period` that is at least h. O(T), memory one sum and
    one count for each place in the cycle.
    🔬 Technical: m_t = mean of x_t, x_{t−p}, x_{t−2p}, …. The least-squares forecast if each place in the cycle has its own fixed mean and
    the days are uncorrelated with equal variance; it never forgets, so it cannot follow a level that moves.

    Hand-derived: 2, 6, 4, 8 with period 2: 2, 6, 3, 7.
    """
    x, p = np.asarray(x, float), _window(period)
    out = x.copy()
    for t in range(p, x.shape[-1]):
        out[..., t] += out[..., t - p]
    return out / (np.arange(x.shape[-1]) // p + 1)


def holt_winters_start(x, period: int, cycles: int = 2, multiplicative: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Starting values for Holt-Winters from the first few whole cycles: (level, trend, season), with the trend set to 0.

    🗣️ Plain: before you can update a guess you need one. Take the first few weeks: their mean is the starting level, and how Mondays compare with
    that mean is the starting figure for Mondays.
    💻 Developer: uses x[..., :cycles·period]. Level and trend have x's leading shape; season is (..., period), its first entry belonging to the
    series' first day. Start the recursion at a whole number of cycles after that day.
    🔬 Technical: level = mean of those days; season_i = (mean of position i)/level, or minus level if additive. A slope is not estimated: 0 is a
    neutral start which the recursion moves away from when β > 0.

    Hand-derived: 2, 6, 4, 8 with period 2: level 5; positions average 3 and 7; seasons 0.6 and 1.4, or −2 and 2 if additive.
    """
    x = np.asarray(x, float)
    if x.shape[-1] < cycles * period:
        raise ValueError("not enough days for that many cycles")
    part = x[..., :cycles * period]
    level = part.mean(-1)
    pos = part.reshape(*x.shape[:-1], cycles, period).mean(-2)
    return level, np.zeros_like(level), pos / level[..., None] if multiplicative else pos - level[..., None]


def holt_winters(x, alpha, beta=0.0, gamma=0.0, period: int = 1, level=0.0, trend=0.0, season=None, multiplicative: bool = True,
                 damping=1.0, horizon: int = 1) -> dict:
    """Holt-Winters: keep a level, a slope and a seasonal shape up to date, and forecast from the three together.

    🗣️ Plain: three running ideas in place of one: what a normal day looks like now, whether that is creeping up or down, and how each day of
    the week compares with a normal day. After each day, nudge all three towards what happened.
    💻 Developer: x (..., T). `alpha`, `beta`, `gamma`, `damping`, `level` and `trend` broadcast with x's leading axes, so a grid of settings runs in one call;
    `season` is (..., period), its first entry for x's first day. Returns {"forecast": (..., T), for day t from days up to t − horizon, with NaN before
    that is possible; "level", "trend", "season": the state after the last day, season starting at the next day}. beta = 0 and trend = 0
    switch the slope off; gamma = 0 holds the seasonal shape still. O(T), memory period + 2 numbers a series.
    🔬 Technical: with b' = φ b_{t−1} and p = l_{t−1} + b': l_t = α(x_t/s_{t−m}) + (1 − α)p, b_t = β(l_t − l_{t−1}) + (1 − β)b', s_t = γ(x_t/p) + (1 − γ)s_{t−m};
    additive: subtract in place of dividing. Forecast (l + (φ + … + φ^h)b)·s, or + s. This is the component form used by statsmodels; Winters' own
    seasonal step divides by l_t and not by p. Dividing needs s > 0, and p > 0 unless γ = 0. One step ahead the two agree everywhere; at steps m, 2m, …
    `forecast` in statsmodels 0.15.0 uses the season value from before the last update, and this uses the updated one (as its own `simulate` does).

    Hand-derived: level 4, trend 0, factor 1.25, so the forecast is 5; 6 come. With α = β = γ = 0.5: level 0.5·4.8 + 0.5·4 = 4.4, trend 0.2,
    factor 0.5·1.5 + 0.5·1.25 = 1.375.
    """
    x = np.asarray(x, float)
    a, b, g, phi = _share(alpha, "alpha"), _share(beta, "beta"), _share(gamma, "gamma"), _share(damping, "damping")
    m, h, T = _window(period), _window(horizon), x.shape[-1]
    neutral = 1.0 if multiplicative else 0.0
    s0 = np.full(m, neutral) if season is None else np.asarray(season, float)
    if s0.shape[-1] != m:
        raise ValueError("season must hold one value for each position in the period")
    lead = np.broadcast_shapes(x.shape[:-1], a.shape, b.shape, g.shape, phi.shape, np.shape(level), np.shape(trend), s0.shape[:-1])
    lev, tre = np.broadcast_to(np.asarray(level, float), lead), np.broadcast_to(np.asarray(trend, float), lead)
    s = [np.broadcast_to(s0[..., i], lead) for i in range(m)]
    reach = sum(phi ** i for i in range(1, h + 1))
    out = np.full((*lead, T), np.nan)
    for t in range(T + 1):
        if t + h - 1 < T:                                          # the state here has used days 0 … t − 1
            base, shape = lev + reach * tre, s[(t + h - 1) % m]
            out[..., t + h - 1] = base * shape if multiplicative else base + shape
        if t == T:
            break
        y, old, slope = x[..., t], s[t % m], phi * tre
        p = lev + slope
        new = a * (y / old if multiplicative else y - old) + (1 - a) * p
        tre = b * (new - lev) + (1 - b) * slope
        if g.any():                                                # held still otherwise, so p = 0 cannot spoil it
            s[t % m] = g * (y / p if multiplicative else y - p) + (1 - g) * old
        lev = new
    return {"forecast": out, "level": lev, "trend": tre, "season": np.stack([s[(T + i) % m] for i in range(m)], axis=-1)}


def rolling_origin(x, forecast, first: int, horizon: int = 1, step: int = 1) -> dict:
    """Forecast again and again from a moving "today", each time showing the method the days before it and nothing else.

    🗣️ Plain: pretend it is the end of some past day. Hide everything after it, make the forecast, then look. Move on a day and repeat. That is how the
    method would have done in use.
    💻 Developer: forecast(past, horizon) → (..., horizon), given a copy of x[..., :origin]. Returns {"origin": (N,), "target": (N, horizon),
    "forecast": (..., N, horizon), "actual": the same shape}. N calls of `forecast`; origins are first, first + step, … while the whole horizon fits.
    🔬 Technical: forecasts x̂_{o+i | o} for i = 0 … horizon − 1, o = number of days seen. It guards the data handed to `forecast`, not settings
    chosen elsewhere on later days. Errors from neighbouring origins overlap when horizon > 1, so they are not independent.

    Hand-derived: 1, 2, 4, 8 with "same as the last day", first = 2: forecasts 2 and 4 for actuals 4 and 8.
    """
    x = np.asarray(x, float)
    first, h, step = _window(first), _window(horizon), _window(step)
    origin = np.arange(first, x.shape[-1] - h + 1, step)
    if not len(origin):
        raise ValueError("no origin leaves room for the horizon")
    target = origin[:, None] + np.arange(h)
    F = np.stack([np.broadcast_to(np.asarray(forecast(x[..., :o].copy(), h), float), (*x.shape[:-1], h)) for o in origin], axis=-2)
    return {"origin": origin, "target": target, "forecast": F, "actual": x[..., target]}


# ── the ARIMA family (22.02.01) ────────────────────────────────────────────────────────────────────────────────────
def acf(x, lags: int) -> np.ndarray:
    """Autocorrelation: how alike days are that sit a fixed number of days apart.

    🗣️ Plain: lay the record beside a copy of itself slid along by a day, a week, a fortnight. If busy days tend to line up with busy days the number is
    near 1, if busy lines up with quiet it is near −1, and if there is no pattern it is near 0.
    💻 Developer: x (..., T) → (..., lags + 1); entry k is lag k, entry 0 is 1. O(T·lags).
    🔬 Technical: r_k = Σ_t (x_t − x̄)(x_{t+k} − x̄)/Σ_t (x_t − x̄)². Every lag shares one mean and one divisor, so |r_k| ≤ 1 and long lags shrink a little. If the
    days are uncorrelated r_k is about N(0, 1/T), which gives the band ±1.96/√T: about 1 lag in 20 falls outside it by chance.

    Hand-derived: 2, 1, 3, 1, 3 has mean 2 and differences 0, −1, 1, −1, 1 from it: r_1 = (0 − 1 − 1 − 1)/4 = −0.75, r_2 = (0 + 1 + 1)/4 = 0.5.
    """
    x, T = np.asarray(x, float), np.shape(x)[-1]
    if not 0 <= lags < T:
        raise ValueError("lags must be at least 0 and fewer than the days")
    d = x - x.mean(-1, keepdims=True)
    c = np.stack([(d[..., :T - k] * d[..., k:]).sum(-1) for k in range(lags + 1)], -1)
    return c / c[..., :1]


def ar_from_pacf(r) -> np.ndarray:
    """Turn partial autocorrelations into the weights of an autoregression (the Durbin-Levinson steps).

    🗣️ Plain: the partial numbers say what each older day adds. This rewrites them as how much to lean on each past day when all are used together.
    💻 Developer: r (..., p), lags 1 … p → weights (..., p), lag 1 first. O(p²). Every set of r inside (−1, 1) gives a steady (stationary) model, so a
    fitter can search over r and never leave it.
    🔬 Technical: φ_{kk} = r_k and φ_{kj} = φ_{k−1,j} − r_k φ_{k−1,k−j}. A one-to-one map from (−1, 1)^p onto the stationary AR(p) weights. With the signs
    turned round it gives the invertible MA weights.

    Hand-derived: r = (0.5, 0.2): first 0.5, then 0.5 − 0.2·0.5 = 0.4 and 0.2.
    """
    r = np.asarray(r, float)
    phi = r[..., :0]
    for k in range(r.shape[-1]):
        phi = np.concatenate([phi - r[..., k:k + 1] * phi[..., ::-1], r[..., k:k + 1]], -1)
    return phi


def pacf(x, lags: int) -> np.ndarray:
    """Partial autocorrelation: what a day k days back adds once the days in between are known.

    🗣️ Plain: if yesterday resembles today, and the day before resembles yesterday, then the day before resembles today too, second-hand. This number takes
    the second-hand part out.
    💻 Developer: x (..., T) → (..., lags + 1), entry 0 is 1. O(T·lags + lags²).
    🔬 Technical: the last weight of an AR(k) fitted by the Yule-Walker equations, solved by Durbin-Levinson: φ_kk = (r_k − Σ_j φ_{k−1,j} r_{k−j})/(1 − Σ_j φ_{k−1,j} r_j).
    For a stationary AR(p) it is 0 beyond lag p; for an invertible MA(q) the autocorrelation is 0 beyond lag q and this one fades.

    Hand-derived: with r_1 = −0.75 and r_2 = 0.5: −0.75, then (0.5 − 0.5625)/(1 − 0.5625) = −1/7.
    """
    rho, out = acf(x, lags), []
    for k in range(1, lags + 1):
        phi = ar_from_pacf(np.stack(out, -1)) if out else rho[..., :0]
        out.append((rho[..., k] - (phi * rho[..., k - 1:0:-1]).sum(-1)) / (1 - (phi * rho[..., 1:k]).sum(-1)))
    return np.stack([np.ones_like(rho[..., 0]), *out], -1)


def ljung_box(x, lags: int, fitted: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """One test for many lags: are the first few autocorrelations together larger than chance would make them? Returns (Q, p).

    🗣️ Plain: look at enough lags and one will stick out by luck. This adds them up and asks whether the whole set is surprising.
    💻 Developer: x (..., T) → two arrays (...). `fitted` is the number of ARMA weights estimated if x is what a model left over. O(T·lags).
    🔬 Technical: Q = T(T + 2) Σ_{k≤K} r_k²/(T − k), about χ² with K − fitted degrees of freedom if the days are uncorrelated. A large p is not proof of no
    pattern.

    Hand-derived: 2, 1, 3, 1, 3 at 2 lags: 5·7·(0.5625/4 + 0.25/3) = 7.838.
    """
    r, T = acf(x, lags)[..., 1:], np.shape(x)[-1]
    if fitted >= lags:
        raise ValueError("more lags than fitted weights are needed")
    q = T * (T + 2) * (r ** 2 / (T - np.arange(1, lags + 1))).sum(-1)
    return q, chi2.sf(q, lags - fitted)


def arima_polynomials(ar=(), ma=(), sar=(), sma=(), d: int = 0, D: int = 0, period: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Write a seasonal ARIMA as three lists of weights by lag: (autoregressive, moving average, differencing), each starting with 1 for lag 0.

    🗣️ Plain: "lean on yesterday" and "lean on this day last week" combine into a leaning on 1, 7 and 8 days back. This does the combining.
    💻 Developer: returns 1-d arrays a, m, c with a·(c·x) = m·e, where · is np.convolve and x, e start with the newest. O(short).
    🔬 Technical: a(L) = φ(L)Φ(L^s), m(L) = θ(L)Θ(L^s), c(L) = (1 − L)^d (1 − L^s)^D, with φ(L) = 1 − φ₁L − … and θ(L) = 1 + θ₁L + ….

    Hand-derived: ma = −0.5, sma = −0.8, period 3: (1 − 0.5L)(1 − 0.8L³) = 1 − 0.5L − 0.8L³ + 0.4L⁴; d = D = 1, period 3: 1 − L − L³ + L⁴.
    """
    s = _window(period)
    far = lambda c: np.r_[1.0, np.kron(np.asarray(c, float), np.eye(s)[-1])] if len(c) else np.ones(1)          # noqa: E731
    a = np.convolve(np.r_[1.0, -np.asarray(ar, float)], far(-np.asarray(sar, float)))
    m = np.convolve(np.r_[1.0, np.asarray(ma, float)], far(sma))
    c = np.ones(1)
    for step in [np.array([1.0, -1])] * d + [far([-1.0])] * D:
        c = np.convolve(c, step)
    return a, m, c


def arma_sample(ar, ma, shape, rng, burn: int = 500) -> np.ndarray:
    """Made-up series whose order is known, for checking whether a method finds it.

    🗣️ Plain: to test a detective, stage the crime yourself.
    💻 Developer: shape (..., T); rng a numpy Generator. Mean 0, standard normal shocks; the first `burn` days are made and thrown away. O(size).
    🔬 Technical: φ(L)x_t = θ(L)e_t, e_t independent N(0, 1), from a zero start that a stationary model forgets during the burn-in.

    Hand-derived: ar = ma = () returns the shocks themselves; ar = 0.5 has variance 1/(1 − 0.25) = 4/3.
    """
    a, m, _ = arima_polynomials(ar, ma)
    return lfilter(m, a, rng.normal(size=(*shape[:-1], shape[-1] + burn)))[..., burn:]


def _start_spread(a, m) -> np.ndarray:
    """Not public. The symmetric square root of the spread of the filter's memory before day one (σ = 1): z ← Fz + ge for ever, so P = FPF' + gg', summed by
    doubling. Symmetric, so that it moves smoothly with the weights: a fitter takes differences of it."""
    r = max(len(a), len(m)) - 1
    b, c = (np.r_[v, np.zeros(r + 1 - len(v))][1:] for v in (a, m))
    F, g = np.diag(np.ones(r - 1), 1), (b - c)[:, None]
    F[:, 0] -= b
    P = g @ g.T
    for _ in range(40):
        add = F @ P @ F.T
        P, F = P + add, F @ F
        if np.abs(add).max() <= 1e-12 * np.abs(P).max():
            break
    v, U = np.linalg.eigh(P)
    return U * np.sqrt(np.clip(v, 0, None)) @ U.T


def _columns(regressors, d: int, T: int) -> np.ndarray:
    Z = np.zeros((0, T)) if regressors is None else np.atleast_2d(np.asarray(regressors, float))
    if Z.shape[1] != T:
        raise ValueError("regressors need one value for each day")
    return np.r_[np.ones((1, T)), Z] if d == 0 else Z


def _arima_one(x, order, seasonal, period, regressors, starts) -> dict:
    (p, d, q), (P, D, Q), T, k = order, seasonal, len(x), order[0] + order[2] + seasonal[0] + seasonal[2]
    diff, Z = arima_polynomials(d=d, D=D, period=period)[2], _columns(regressors, d + D, len(x))
    n, kb = T - len(diff) + 1, len(Z)
    W = np.stack([np.convolve(c, diff)[T - n:T] for c in [x, *Z]])

    def weights(u):
        s = np.split(0.9999 * np.tanh(u), np.cumsum([p, q, P]))
        return ar_from_pacf(s[0]), -ar_from_pacf(s[1]), ar_from_pacf(s[2]), -ar_from_pacf(s[3])

    def solve(u):                                                  # given the ARMA weights, the column weights and the start are ordinary least squares
        a, m, _ = arima_polynomials(*weights(u), period=period)
        r = max(len(a), len(m)) - 1
        E, C, H, logdet = lfilter(a, m, W), np.zeros((r, r)), np.zeros((r, n)), 0.0
        if r:
            C = _start_spread(a, m)
            H = lfilter(np.r_[1.0, np.zeros(r)], np.r_[m, np.zeros(r + 1 - len(m))], H, zi=C.T)[0]
            logdet = np.linalg.slogdet(H @ H.T + np.eye(r))[1]
        X = np.r_[E[1:], H]
        b = np.linalg.solve(X @ X.T + np.diag(np.r_[np.zeros(kb), np.ones(r)]), X @ E[0]) if len(X) else np.zeros(0)
        return np.r_[E[0] - b @ X, b[kb:]] * np.exp(logdet / (2 * n)), b[:kb], -C @ b[kb:], np.exp(logdet / n)

    best = None
    for ar0, ma0 in starts if k else starts[:1]:
        u, ok = np.zeros(0), True
        if k:
            u, _, _, _, flag = leastsq(lambda v: solve(v)[0], np.r_[np.resize(ar0, p), np.resize(ma0, q), [0.1] * P, [0.8] * Q], full_output=True, ftol=1e-7, xtol=1e-5, epsfcn=1e-10)
            ok = flag in (1, 2, 3, 4)
        sse = float((solve(u)[0] ** 2).sum())
        if best is None or sse < best[0] - 1e-9:
            best = (sse, u, ok)
    sse, u, ok = best
    _, beta, state, scale = solve(u)
    aic = n * (np.log(2 * np.pi * sse / n) + 1) + 2 * (k + kb + 1)
    return dict(zip(("ar", "ma", "sar", "sma"), weights(u))) | {"beta": beta, "state": state, "sigma2": sse / scale / n, "aic": aic, "converged": ok}


def arima_fit(x, order, seasonal=(0, 0, 0), period: int = 1, regressors=None, starts=((0.1, 0.1), (0.9, 0.8), ((2.5, -1.5), (2.5, -1.5)))) -> dict:
    """Fit an ARIMA, with a season and outside columns if wanted, by exact Gaussian likelihood.

    🗣️ Plain: it looks for how hard to lean on past days, and on past surprises, so that each day's forecast would have missed by as little as possible.
    💻 Developer: x (..., T); order (p, d, q), seasonal (P, D, Q) every `period` days; `regressors` (m, T), shared by every series (a mean is added when d = D = 0).
    Returns arrays with x's leading axes: "ar", "ma", "sar", "sma", "beta" (the mean first, if any), "state", "sigma2", "aic", "converged", plus the settings.
    Each series is fitted from every (AR, MA) pair in `starts`, each a number or one
    number for each lag, on the scale artanh(partial autocorrelation), and the best is kept. O(T·r) a step, r the longest lag; memory O(T·r).
    🔬 Technical: regression with ARIMA errors, c(L)(x_t − β'z_t) = w_t, φ(L)Φ(L^s)w_t = θ(L)Θ(L^s)e_t, e_t ~ N(0, σ²), w stationary from the first day. The
    likelihood is that of the differenced series. Given the ARMA weights, β and the pre-sample memory solve a linear least-squares problem with sum of squares S, so
    −2 log L = n log(2πS|G|^{1/n}/n) + n, minimised over partial autocorrelations inside (−1, 1): stationary and invertible throughout, −1 approached but not
    reached. AIC adds 2 for each weight, each β and σ². Compare AICs only at equal d, D and period: differencing changes the data whose likelihood this is. The
    surface can have several low points; `converged` says that the search settled, not that it settled on the lowest. With p = q = 2 an AR and an MA pair can
    nearly cancel at almost any cycle length, so low points are many and narrow: offer more `starts` and check that the answer stays put.

    Hand-derived: order (0, 0, 0) on 1, 2, 3: mean 2, σ² = 2/3, AIC = 3(log(2π·2/3) + 1) + 4.
    """
    x, T = np.asarray(x, float), np.shape(x)[-1]
    order, seasonal, period = tuple(order), tuple(seasonal), _window(period)
    if T <= order[1] + seasonal[1] * period + max(order[0] + seasonal[0] * period, order[2] + seasonal[2] * period) + 1:
        raise ValueError("too few days for that order")
    if not np.isfinite(x).all():
        raise ValueError("fit on days that have counts")
    fits = [_arima_one(v, order, seasonal, period, regressors, starts) for v in x.reshape(-1, T)]
    out = {k: np.array([f[k] for f in fits]).reshape((*x.shape[:-1], *np.shape(fits[0][k])))[()] for k in fits[0]}
    return out | {"order": order, "seasonal": seasonal, "period": period}


def arima_forecast(x, fit: dict, regressors=None, horizon: int = 1) -> np.ndarray:
    """Forecast every day from the days up to `horizon` before it, with the weights held where `arima_fit` left them.

    🗣️ Plain: each evening it looks at how far today fell from what it expected, keeps the agreed share of that surprise, and says what to expect next.
    💻 Developer: x (..., T) with the leading axes of the fit, starting on the same first day; T may run past the fitted days. Entry t is FOR day t, from days up to
    t − horizon, NaN where the lags reach back before the start. To go past the record pad x with NaN. `regressors` (m, T) must hold the columns of the day being
    forecast, so they must be known that far ahead. Days inside the fit used weights and a start learnt from all of it: score later days only. O(T·r·horizon).
    🔬 Technical: x̂_{t+i|t} = −Σ_j A_j x̂_{t+i−j|t} + Σ_{j≥i} m_j e_{t+i−j}, A = a·c, with known days in place of forecasts where they exist: the conditional mean.
    As i grows a stationary model's forecast fades to the mean, geometrically in the end. With no constant, once the MA terms have run out and any AR terms have
    faded: d = 1 alone settles at a level; D = 1 alone repeats one season; d = D = 1 repeats a season's shape on a straight line, each season differing from the
    last by a constant that need not be 0.

    Hand-derived: (0, 1, 1) with θ = −0.5, expected 2 and 3 came: next 3 − 0.5·1 = 2.5, the fading average with α = 0.5. ar = −0.75, mean 2, today 3: 1.25,
    then 2.5625. d = D = 1 with period 2 is x̂ = the last day + the one before − the one before that: 1, 4, 3 goes on 6, 5, 8, 7, up 2 a season.
    """
    x, h, T = np.asarray(x, float), _window(horizon), np.shape(x)[-1]
    d, D = fit["order"][1], fit["seasonal"][1]
    Z, names, out = _columns(regressors, d + D, T), ("ar", "ma", "sar", "sma", "beta", "state"), []
    for i, v in enumerate(x.reshape(-1, T)):
        ar, ma, sar, sma, beta, state = (fit[k].reshape(-1, fit[k].shape[-1])[i] if fit[k].shape[-1] else np.zeros(0) for k in names)
        a, m, c = arima_polynomials(ar, ma, sar, sma, d, D, fit["period"])
        base, lost, r = beta @ Z if len(beta) else np.zeros(T), len(c) - 1, max(len(a), len(m)) - 1
        u, A = v - base, np.convolve(a, c)
        w = np.convolve(u, c)[lost:T]
        e = np.r_[np.zeros(lost), lfilter(a, m, w, zi=state)[0] if r else w]
        back = lambda y, j: np.r_[np.zeros(j), y[:T - j]]                                                         # noqa: E731
        path = []
        for s in range(1, h + 1):
            known = sum((-A[j] * (path[s - j - 1] if j < s else back(u, j - s)) for j in range(1, len(A))), np.zeros(T))
            path.append(known + sum((m[j] * back(e, j - s) for j in range(s, len(m))), np.zeros(T)))
        f = np.r_[np.full(h, np.nan), path[-1][:T - h]]
        f[:lost + r + h - 1] = np.nan
        out.append(f + base)
    return np.array(out).reshape(x.shape)


def _var_design(x, lags: int, regressors) -> np.ndarray:
    K, T = x.shape[-2:]
    past = [np.concatenate([np.zeros((*x.shape[:-1], j)), x[..., :T - j]], -1) for j in range(1, lags + 1)]
    fixed = np.broadcast_to(_columns(regressors, 0, T), (*x.shape[:-2], len(_columns(regressors, 0, T)), T))
    return np.concatenate([fixed, *past], -2)


def _ols(X, y, start: int) -> tuple[np.ndarray, np.ndarray]:
    X, y = X[..., start:], y[..., start:]
    b = np.linalg.solve(X @ np.swapaxes(X, -1, -2), X @ np.swapaxes(y, -1, -2))
    return np.swapaxes(b, -1, -2), ((y - np.swapaxes(b, -1, -2) @ X) ** 2).sum(-1)


def var_fit(x, lags: int, regressors=None, start: int = 0) -> dict:
    """Vector autoregression (VAR): several daily series at once, each forecast from the last few days of them all.

    🗣️ Plain: tomorrow's occupied beds may depend on yesterday's beds and on yesterday's admissions. This learns how much to lean on each.
    💻 Developer: x (..., K, T), K series; `regressors` (m, T) go into every equation beside a constant. Days before max(start, lags) are not fitted to. Returns
    {"coef": (..., K, 1 + m + K·lags), a row for each series: constant, regressors, then every series at lag 1, every series at lag 2, …; "sse": (..., K); "lags"}.
    O(T·c²), c the number of columns.
    🔬 Technical: x_t = c + Bz_t + Σ_j A_j x_{t−j} + e_t. Every equation has the same columns, so least squares one equation at a time is also the Gaussian maximum
    likelihood given the first days. The weights are predictions from what moves together, not effects.

    Hand-derived: one series 1, 2, 4, 8 at 1 lag: constant 0, weight 2, nothing left over.
    """
    x, first = np.asarray(x, float), max(start, lags)
    if x.shape[-1] - first <= x.shape[-2] * lags + len(_columns(regressors, 0, x.shape[-1])):
        raise ValueError("too few days for that many lags")
    coef, sse = _ols(_var_design(x, _window(lags), regressors), x, first)
    return {"coef": coef, "sse": sse, "lags": lags}


def var_forecast(x, fit: dict, regressors=None) -> np.ndarray:
    """Forecast every series one day ahead from the days before it, with the weights `var_fit` learnt.

    🗣️ Plain: each evening, put the last few days of every series into the learnt sum.
    💻 Developer: x (..., K, T) → (..., K, T), entry t FOR day t from days up to t − 1; the first `lags` are NaN. O(T·c·K).
    🔬 Technical: x̂_{t|t−1} = c + Bz_t + Σ_j A_j x_{t−j}.

    Hand-derived: 1, 2, 4, 8 with weight 2: NaN, 2, 4, 8.
    """
    f = fit["coef"] @ _var_design(np.asarray(x, float), fit["lags"], regressors)
    f[..., :fit["lags"]] = np.nan
    return f


def granger(x, cause: int, effect: int, lags: int, regressors=None, start: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Granger's test: does the past of one series help to forecast another, beyond that other's own past? Returns (F, p).

    🗣️ Plain: forecast beds from past beds. Now add past admissions. If the misses shrink by more than luck would shrink them, admissions are said to
    "Granger-cause" beds. The name promises too much: it is about forecasting, and two series driven by one calendar pass it too.
    💻 Developer: x (..., K, T); cause and effect are row numbers; only those two rows are used. `regressors` (m, T) go into both forecasts, such as the calendar.
    O(T·c²).
    🔬 Technical: F = ((S₀ − S₁)/L)/(S₁/(n − c₁)) on L and n − c₁ degrees of freedom, S₀ and S₁ the sums of squares without and with the L lags of the cause.
    Assumes that the equation holds and errors of one size, uncorrelated; then p < 0.05 for 1 in 20 unlinked pairs.

    Hand-derived: if the added lags explain nothing, S₀ = S₁, so F = 0 and p = 1.
    """
    x, first = np.asarray(x, float), max(start, lags)
    pair, y = np.stack([x[..., effect, :], x[..., cause, :]], -2), x[..., effect:effect + 1, :]
    X1, X0 = _var_design(pair, _window(lags), regressors), _var_design(y, lags, regressors)
    s1, s0 = (_ols(X, y, first)[1][..., 0] for X in (X1, X0))
    df = x.shape[-1] - first - X1.shape[-2]
    if df < 1:
        raise ValueError("too few days for that many lags")
    stat = (s0 - s1) / lags / (s1 / df)
    return stat, f_dist.sf(stat, lags, df)


# ── the decomposition models (22.03.01) ────────────────────────────────────────────────────────────────────────────
def waves(T: int, period: float, k: int) -> np.ndarray:
    """Smooth repeating columns: k sine waves and k cosine waves that fit 1, 2, …, k times into one period.

    🗣️ Plain: any repeating shape can be built by adding smooth waves. A few waves give a gentle shape; many can follow every bump, and every fluke.
    💻 Developer: returns (2k, T), sine then cosine of wave 1, then of wave 2, …, day 0 first. O(kT).
    🔬 Technical: rows sin(2πjt/P) and cos(2πjt/P), j = 1 … k, t = 0 … T − 1: a Fourier basis. With P = 7 and k = 3 it spans every weekly pattern of mean 0. An equal normal
    prior on each pair does not depend on which day is called 0.

    Hand-derived: period 4, one wave: sine 0, 1, 0, −1 and cosine 1, 0, −1, 0.
    """
    turn = 2 * np.pi * np.arange(T) / period
    return np.array([f(j * turn) for j in range(1, k + 1) for f in (np.sin, np.cos)]).reshape(2 * k, T)


def bend_places(n: int, count: int = 25, share: float = 0.8) -> np.ndarray:
    """The days on which Prophet lets its line bend, unless told otherwise: `count` of them, evenly spread over the first `share` of the n days seen.

    🗣️ Plain: the line may bend only at set places, and by default none lies in the last fifth of the record. A change that recent cannot be placed.
    💻 Developer: returns day numbers (day 0 is the first). Prophet's own rule, rounding included. O(count).
    🔬 Technical: s_j = round(j·(⌊share·n⌋ − 1)/count), j = 1 … count.

    Hand-derived: 11 days, 2 bends, all of the record: days 5 and 10. With 730 days and the defaults the first is day 23 and the last day 583.
    """
    last = int(np.floor(n * share)) - 1
    if count and last < count:
        raise ValueError("too few days for that many bends")
    return np.linspace(0, last, count + 1).round().astype(int)[1:]


def one_bend(rest, hinge, tau: float, sigma: float = 1.0) -> float:
    """How much one bend survives a prior that expects no bend: the least-squares answer, pulled towards 0 and set to 0 if it is small.

    🗣️ Plain: the data ask for a bend of some size. The prior takes a fixed toll. A bend that cannot pay the toll is dropped altogether.
    💻 Developer: rest (T,) is what is left to explain, hinge (T,) is 0 before the bend and 1, 2, 3, … after it. O(T).
    🔬 Technical: argmin_δ Σ(r − δh)²/(2σ²) + |δ|/τ = sign(h·r)·max(|h·r| − σ²/τ, 0)/(h·h): the soft threshold, the most probable value (MAP) under a Laplace(0, τ) prior
    when everything else is known.

    Hand-derived: rest = hinge = 0, 0, 0, 1, 2: h·r = h·h = 5, so τ = 1 gives 4/5, τ = 0.5 gives 3/5 and τ = 0.2 or less gives 0.
    """
    r, h = np.asarray(rest, float), np.asarray(hinge, float)
    return float(np.sign(h @ r) * max(abs(h @ r) - sigma ** 2 / tau, 0) / (h @ h))


def _line(n: int, T: int, places) -> np.ndarray:
    t, at = np.arange(T) / (n - 1), np.asarray(places, int)
    return np.r_[[t, np.ones(T)], np.maximum(0, t - at[:, None] / (n - 1))]


def _cost(n, sse, s2, h, S, tau, scale, slope_scale):
    k = h[..., 0] ** 2 / (2 * slope_scale ** 2) if slope_scale else 0
    return n / 2 * np.log(s2) + sse / (2 * s2) + 2 * s2 + k + h[..., 1] ** 2 / 50 + np.abs(h[..., 2:2 + S]).sum(-1) / tau + (h[..., 2 + S:] ** 2).sum(-1) / (2 * scale ** 2)


def _bend_search(G, b, yy, n, S, tau, scale, slope_scale, s2, tol, steps):
    """Not public. MAP for a linear model with Laplace(0, τ) on columns 2 … S + 1 and normal priors on the rest: |δ| is replaced by the parabola that touches it
    from above at the last answer, so each step is a ridge regression and the cost never rises; σ² has a closed form."""
    p, h, s2 = G.shape[-1], np.zeros(b.shape), s2.copy()
    D, old, live = np.tile(np.r_[slope_scale, 5.0, np.full(S, tau), np.full(p - 2 - S, scale)], (len(b), 1)), np.full(len(b), np.inf), np.arange(len(b))
    for _ in range(steps):
        d, s, Gl = D[live], s2[live], G if G.ndim == 2 else G[live]
        g = d * np.linalg.solve(Gl * d[:, :, None] * d[:, None, :] / s[:, None, None] + np.eye(p), (b[live] * d / s[:, None])[..., None])[..., 0]
        sse = (yy[live] - 2 * (g * b[live]).sum(-1) + ((g[:, None] @ Gl)[:, 0] * g).sum(-1)).clip(1e-12)
        s = (np.sqrt(n * n + 16 * sse) - n) / 8
        now = _cost(n, sse, s, g, S, tau, scale, slope_scale)
        h[live], s2[live], D[live, 2:2 + S] = g, s, np.sqrt(tau * np.abs(g[:, 2:2 + S])).clip(1e-12)
        done = old[live] - now < tol
        old[live] = now
        live = live[~done]
        if not len(live):
            break
    return h, s2, old, len(live) == 0


def prophet_fit(x, places, columns, tau: float = 0.05, multiplicative: bool = False, scale: float = 10.0, slope_scale: float = 5.0, tol: float = 1e-6, steps: int = 3000) -> dict:
    """Prophet's model (Taylor and Letham, 2018): a joined-up line that may bend at set places, plus seasons, with a prior that doubts every bend.

    🗣️ Plain: lay a ruler along the record, add a weekly and a yearly shape, and let the ruler bend at a few set days. `tau` says how easily it bends: near 0 it stays one
    straight ruler, large it bends for every wobble. What it carries forward is its last piece.
    💻 Developer: x (R, n) series that share a calendar; places: day numbers of the bends (may be empty); columns (m, ≥ n): waves and outside columns. slope_scale = 0 gives a
    flat line with no slope. Returns arrays with R first: "line" (slope, offset, bends), "beta", "sigma", in Prophet's own units (counts over the series' largest, time from 0 to 1 over
    the record), "objective", "top", and the settings. Cost about (2 + S + m)³ for each series and step; memory the same squared. A multiplied season rebuilds its
    cross-products as it goes and is several times slower.
    🔬 Technical: y = g(t) + Xβ + e, or g(t)(1 + Xβ) + e, with g(t) = kt + m + Σ_j δ_j (t − s_j)₊, δ_j ~ Laplace(0, τ), k and m ~ N(0, 25), β ~ N(0, scale²), σ ~ N⁺(0, 1/4), e ~ N(0, σ²). It
    minimises −log posterior (MAP) by majorising |δ| with a quadratic; for the added form and a given σ this is convex, so there is one lowest value. Prophet minimises the same
    function by L-BFGS, which expects a smooth one, and |δ| has a corner at 0: where it stops early the two differ. The multiplied form is linearised again
    at each outer round and may have more than one low point.

    Hand-derived: no bends, no columns, no slope: the offset is Σy/(n + σ²/25), the plain mean all but exactly.
    """
    x = np.atleast_2d(np.asarray(x, float))
    (R, n), X = x.shape, np.asarray(columns, float)[:, :x.shape[1]]
    top = np.abs(x).max(-1, keepdims=True)
    y, A, S = x / top, _line(n, n, places), len(places)
    h, s2 = np.zeros((R, 2 + S + len(X))), y.var(-1) + 1e-6
    B, settled = np.r_[A, X], True
    if not multiplicative:
        h, s2, cost, settled = _bend_search(B @ B.T, y @ B.T, (y ** 2).sum(-1), n, S, tau, scale, slope_scale, s2, tol, steps)
    else:
        h[:, 1], last = y.mean(-1), np.inf
        for _ in range(40):                                            # linearise g·(1 + Xβ) round the last answer, solve, repeat
            g, s = h[:, :2 + S] @ A, h[:, 2 + S:] @ X
            J = np.concatenate([A * (1 + s)[:, None], X * g[:, None]], 1)
            z = y + g * s
            h, s2, cost, settled = _bend_search(J @ J.transpose(0, 2, 1), (J @ z[..., None])[..., 0], (z ** 2).sum(-1), n, S, tau, scale, slope_scale, s2, tol, steps)
            if np.abs(cost - last).max() < 1e-4:
                break
            last = cost
        sse = ((y - h[:, :2 + S] @ A * (1 + h[:, 2 + S:] @ X)) ** 2).sum(-1)
        cost = _cost(n, sse, s2, h, S, tau, scale, slope_scale)
    return {"line": h[:, :2 + S], "beta": h[:, 2 + S:], "sigma": np.sqrt(s2), "objective": cost, "converged": settled, "top": top, "n": n, "places": np.asarray(places, int),
            "tau": tau, "multiplicative": multiplicative, "scale": scale, "slope_scale": slope_scale}


def prophet_path(fit: dict, T: int, columns, line_only: bool = False) -> np.ndarray:
    """Days 0 … T − 1 as a fitted Prophet model sees them: the days it learnt from, then the last slope and the same seasons carried on.

    🗣️ Plain: past the end of the record the ruler runs on straight, at whatever slope it ended with, for as long as you ask.
    💻 Developer: returns (R, T) in patients; columns (m, T) must be known for every day asked for. line_only leaves the seasons out. O(R·T·(2 + S + m)).
    🔬 Technical: ĝ(t) = k̂t + m̂ + Σ δ̂_j (t − s_j)₊ for all t, so beyond the record the slope is k̂ + Σ δ̂_j. A point forecast: no future bends are drawn.

    Hand-derived: offset 1, slope 0, one bend of 1 a day at day 2: 1, 1, 1, 2, 3, then 4, 5.
    """
    g = fit["line"] @ _line(fit["n"], T, fit["places"])
    if not line_only:
        s = fit["beta"] @ np.asarray(columns, float)[:, :T]
        g = g * (1 + s) if fit["multiplicative"] else g + s
    return g * fit["top"]


def prophet_objective(x, line, beta, sigma, places, columns, tau: float, multiplicative: bool = False, scale: float = 10.0) -> float:
    """The quantity Prophet's search tries to make small, at any set of weights: for checking where a search stopped.

    🗣️ Plain: a score for an answer, lower is better. If another answer scores lower, the search gave up too soon.
    💻 Developer: one series, weights in Prophet's units, as `prophet_fit` and `Prophet.params` give them. O(n·(2 + S + m)).
    🔬 Technical: −log posterior without constants: n log σ + SSE/(2σ²) + 2σ² + (k² + m²)/50 + Σ|δ|/τ + Σβ²/(2·scale²).

    Hand-derived: counts 1, 1, offset 1, all else 0, σ = 1: 0 + 0 + 2 + 1/50 = 2.02.
    """
    x, h, n = np.asarray(x, float), np.r_[line, beta], len(x)
    g, s = line @ _line(n, n, places), beta @ np.asarray(columns, float)[:, :n]
    e = x / np.abs(x).max() - (g * (1 + s) if multiplicative else g + s)
    return float(_cost(n, e @ e, sigma ** 2, h, len(places), tau, scale, 5.0))


def theta_path(x, alpha, horizon: int, slope_share: float = 0.5, start=None) -> np.ndarray:
    """The Theta method: a fading average, carried forward along part of the straight line through the whole record (half of it, as published).

    🗣️ Plain: start from "as lately", an average in which old days fade, then lean the way a straight line through the whole record points, at half its slope, with a little added
    because such an average runs behind a steady climb. Take a weekly pattern out first and put it back afterwards.
    💻 Developer: x (..., n) with any season already divided out, alpha broadcasting with x's leading axes → (..., horizon), days n, n + 1, …. slope_share = 0 is the fading average alone.
    `start` as in `exponential_smoothing`. O(n).
    🔬 Technical: x̂_{n+h} = l_n + c·b·(h − 1 + (1 − (1 − α)^n)/α), b the least-squares slope, c = (θ − 1)/θ, so θ = 2 gives 1/2: simple exponential smoothing with drift
    (Hyndman and Billah, 2003). The bracket's second part is how far behind a steady climb the average lags. As published it is the equal-weight average of two lines: the
    least-squares line itself, and the series with its distances from that line doubled, forecast by a fading average. It is not the midpoint of the line and the fading average.

    Hand-derived: 1, 1, 1, 2, 3 with alpha 0.5: slope 5/10 = 0.5, average 2.25, so 2.25 + 0.25·(1 − 1/32)/0.5 = 2.734, then 0.25 more each day.
    """
    x, a = np.asarray(x, float), np.asarray(alpha, float)
    n, t = x.shape[-1], np.arange(x.shape[-1]) - (x.shape[-1] - 1) / 2
    level, b = exponential_smoothing(x, a, start)[..., -1], x @ t / (t @ t)
    return level[..., None] + slope_share * b[..., None] * (np.arange(horizon) + ((1 - (1 - a) ** n) / a)[..., None])


def trig_season_path(x, settings, periods, origins, horizon: int, slope: bool = False, damping: float = 0.98) -> dict:
    """A TBATS-type model: a level, a slope if wanted, and seasons kept as turning clock hands, each nudged by every day's miss.

    🗣️ Plain: a season is a hand going round a clock face, once a week or once a year; its height is how far today is above or below normal. Each day the hands turn. Then the miss
    pushes the level and the hands a little towards what happened.
    💻 Developer: x (R, T). settings (G, 2 + len(periods)): weights for the level, the slope (0 if slope is False) and each season; periods ((length, waves), …). For each origin o
    it starts every setting at its best-fitting start, keeps for each series the setting with the lowest AIC on days before o, and forecasts days o … o + horizon − 1.
    Returns {"path": (O, R, horizon), "aic": (O, R), "setting": (O, R)}. One pass over the days for all origins: O(T·G·R·p²), p = 1 + slope + 2·waves states.
    🔬 Technical: x_t = l_{t−1} + φb_{t−1} + Σ s_{j,t−1}(1) + e_t; l and b move by αe and βe; each pair (s, s*) turns through λ_j = 2πj/P and then s gains γe. With D = F − gw′ the misses are
    linear in the start, e_t = ỹ_t − w′D^t z₀, so z₀ is least squares (De Livera, Hyndman and Snyder, 2011, section 3). AIC = n log(SSE/n) + 2(states + weights above 0 + 1).
    TBATS also has Box-Cox, ARMA errors, two weights a season, a number of waves picked by AIC, weights found by a search, not a grid, and a damping it learns: all left out.

    Hand-derived: 3, 2, 1, 2 again and again, one four-day wave: level 2, height 1, no misses, so it goes on 3, 2, 1, 2 whatever the weights.
    """
    x, Q, origins = np.asarray(x, float), np.atleast_2d(np.asarray(settings, float)), np.asarray(origins, int)
    (R, T), turn = x.shape, [2 * np.pi * j / P for P, k in periods for j in range(1, k + 1)]
    q = 1 + slope
    p = q + 2 * len(turn)
    F, w, g = np.eye(p), np.zeros(p), np.zeros((len(Q), p))
    w[0], g[:, 0] = 1, Q[:, 0]
    if slope:
        F[0, 1] = F[1, 1] = w[1] = damping
        g[:, 1] = Q[:, 1]
    which = [i for i, (_, k) in enumerate(periods) for _ in range(k)]
    for j, a in enumerate(turn):                                       # the state holds tomorrow's height: turned already, so w reads it directly
        i = q + 2 * j
        F[i:i + 2, i:i + 2] = [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
        w[i], g[:, i], g[:, i + 1] = 1, Q[:, 2 + which[j]] * np.cos(a), -Q[:, 2 + which[j]] * np.sin(a)
    D = F - g[:, :, None] * w
    far, v = [], w.copy()
    for _ in range(horizon):
        far.append(v)
        v = v @ F
    far, free = np.array(far), p + 1 + (Q[:, :1 + slope] > 0).sum(1) + (Q[:, 2:] > 0).sum(1)
    z, M = np.zeros((len(Q), R, p)), np.tile(np.eye(p), (len(Q), 1, 1))             # the state from a start of 0, and what a start of z₀ adds to it
    WW, Wy, yy, out = np.zeros((len(Q), p, p)), np.zeros((len(Q), R, p)), np.zeros((len(Q), R)), {k: [] for k in ("path", "aic", "setting")}
    for t in range(origins.max() + 1):
        if t in origins:
            z0 = np.linalg.solve(WW + 1e-9 * t * np.eye(p), Wy.transpose(0, 2, 1)).transpose(0, 2, 1)
            aic = t * np.log((yy - (z0 * Wy).sum(-1)) / t) + 2 * free[:, None]
            i = aic.argmin(0)
            last = z[i, np.arange(R)] + (M[i] @ z0[i, np.arange(R)][..., None])[..., 0]
            for k, val in zip(out, (last @ far.T, aic.min(0), i)):
                out[k].append(val)
        if t == T:
            break
        row, e = w @ M, x[:, t] - z @ w                                # this day's miss is e − row·z₀
        WW += row[:, :, None] * row[:, None, :]
        Wy += e[..., None] * row[:, None, :]
        yy += e ** 2
        z = z @ F.T + e[..., None] * g[:, None, :]
        M = D @ M
    return {k: np.array(v) for k, v in out.items()}
