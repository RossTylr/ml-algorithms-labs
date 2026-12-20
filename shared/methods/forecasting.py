"""shared.methods.forecasting — what comes next in a series, from its own past (module 22, 22.01.01). Moving averages with even,
straight-line and fading weights, the mean for each weekday, Holt-Winters (a level, a slope and a weekly shape, each kept up to date), and rolling-origin
forecasts, where each forecast is made from the days before it and from nothing later.

Conventions. Time is the last axis; any leading axes are separate series. An average stored at day t has used day t and earlier days, so
as a forecast it is for day t + 1 or later: shift it before scoring. `holt_winters` does that shift itself: `forecast[..., t]` is the
forecast *for* day t, made with days up to t − horizon. Weights are listed newest day first.

The ARIMA family (22.02.01) is below them: autocorrelations, ARIMA with a weekly season and outside columns fitted by exact Gaussian likelihood, and
vector autoregression. Its signs are those of statsmodels: x_t = φ x_{t−1} + e_t + θ e_{t−1}, so an MA term that damps a difference is negative."""
from __future__ import annotations

import numpy as np
from scipy.optimize import leastsq
from scipy.signal import lfilter
from scipy.stats import chi2
from scipy.stats import f as f_dist

__all__ = ["smoothing_weights", "lag_and_noise", "setting_for_age", "moving_average", "weighted_moving_average", "exponential_smoothing",
           "seasonal_mean", "holt_winters_start", "holt_winters", "rolling_origin", "acf", "pacf", "ar_from_pacf", "ljung_box", "arima_polynomials",
           "arma_sample", "arima_fit", "arima_forecast", "var_fit", "var_forecast", "granger"]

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
