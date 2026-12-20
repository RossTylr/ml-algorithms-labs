"""shared.methods.forecasting — what comes next in a series, from its own past (module 22, 22.01.01). Moving averages with even,
straight-line and fading weights, the mean for each weekday, Holt-Winters (a level, a slope and a weekly shape, each kept up to date), and rolling-origin
forecasts, where each forecast is made from the days before it and from nothing later.

Conventions. Time is the last axis; any leading axes are separate series. An average stored at day t has used day t and earlier days, so
as a forecast it is for day t + 1 or later: shift it before scoring. `holt_winters` does that shift itself: `forecast[..., t]` is the
forecast *for* day t, made with days up to t − horizon. Weights are listed newest day first."""
from __future__ import annotations

import numpy as np

__all__ = ["smoothing_weights", "lag_and_noise", "setting_for_age", "moving_average", "weighted_moving_average", "exponential_smoothing",
           "seasonal_mean", "holt_winters_start", "holt_winters", "rolling_origin"]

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
