"""shared.methods.seriesfm — a time-series foundation model in miniature, from scratch in NumPy (module 33, Time-Series
Foundation Models, 33.04.01): made-up series drawn from a prior of trends, cycles, steps, spikes and noise (in the spirit of
the synthetic series behind Chronos, Ansari et al. 2024, and TimesFM, Das et al. 2024), a forecaster pretrained on them
alone and then used, unchanged, on series it has never seen (zero-shot); and the two rules it is set against: the seasonal
naive forecast with its textbook interval (Hyndman and Athanasopoulos 2021, §5.5) and one linear map from the past window
to every line of the fan on the window's own scale (the linear rival of Zeng et al. 2022).

Conventions as in shared.methods.deepforecast: a series is a row, time the last axis, oldest first; `taus` are quantile
levels; a direct model gives (n, ahead, Q) lines, sorted along Q. The pretrained network is deepforecast's PatchTST-type
transformer (patch_init, direct_forward, direct_loss_grad, fan_fit); `forecast` and `loss_grad` here send a transformer
there and handle the linear map themselves, so one training loop (deepforecast.fan_fit) serves both. Both rescale each
window by its own mean and SD (floored at 1e-3), exactly as deepforecast does. Scores pooled over the hours of many
overlapping windows are given with a standard error over patients (cluster_mean), since hours of one patient are not
independent."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .deepforecast import direct_forward, direct_loss_grad, pinball

__all__ = ["prior_series", "seasonal_naive", "linear_init", "forecast", "loss_grad", "cluster_mean"]

SEED = 42


def _log_uniform(rng, lo, hi, n):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), n))


def prior_series(n: int, length: int, seed: int = SEED, periods=(3, 48), season: float = 0.6, trend: float = 0.5,
                 bends: int = 2, step: float = 0.15, spikes: float = 0.15, ar=(0.0, 0.95), cycle=(0.2, 5.0),
                 rise=(0.5, 20.0), dtype=np.float32) -> dict:
    """Made-up series from the prior: the only data the pretrained forecaster ever learns from.

    🗣️ Plain: a machine that invents squiggly lines. Each line gets some background jitter, which may drift slowly or
    jump about; in some lines a repeating cycle (anything from 3 to 48 steps long, smooth or lumpy); in some a slope that
    can bend up to twice; in a few a sudden step up or down, or one to three wild single readings. How strong each part
    is, against the jitter, is drawn at random too. Nothing in it comes from patients or from any real measurement.
    💻 Developer: per series: noise z, AR(1) with unit variance, φ ~ U(ar) in half the series and 0 in the rest; cycle
    (chance `season`): period P ~ U{periods}, harmonic 1 always and harmonics 2 and 3 each with chance ½, coefficients
    N(0, 1/k²), scaled to SD c ~ logU(cycle) over the series; slope (chance `trend`): a line plus up to `bends` bends
    (number U{0..bends}, places U(0, length), changes N(0, 1)), centred and scaled to a range r ~ logU(rise); step (chance
    `step`): one jump ±U(1, 6) at a place U(0.2, 0.9)·length; spikes (chance `spikes`): U{1..3} single readings ±U(4, 12).
    y = cycle + slope + step + z + spikes, level 0, noise SD 1. Returns {'y' (n, length) in `dtype`, and in float64 the
    parts 'season', 'trend', 'step', 'noise', 'spike', 'period' (0 = no cycle), 'phi', 'bends' (n,)}. O(n·length).
    🔬 Technical: a hierarchical prior p(φ) over series laws, y_t = s_t + g_t + j·1(t ≥ t_j) + z_t + Σ spikes, with
    z_t = φ z_{t−1} + √(1 − φ²) ε_t, ε_t ~ N(0, 1), z_0 = ε_0, so Var z_t = 1 for every t; s periodic with integer period P;
    g continuous and piecewise linear. A direct quantile model fitted to windows of it estimates the conditional quantiles
    of the future given the past under this prior, and under no other: every constant here is an assumption about which
    series are plausible. A forecaster that rescales each window by its own mean and SD cannot see the level or the units.

    Hand-derived: the parts add up to y exactly; a series with a cycle of period P repeats it, s_{t+P} = s_t, and has
    sample SD c; a slope with no bend has second differences 0, and each bend makes at most two of them non-zero; with
    every part switched off (season = trend = step = spikes = 0, ar = (0, 0)) y is white noise, SD 1 within 0.01 over 10⁶
    values.
    """
    rng = np.random.default_rng(seed)
    n, T = int(n), int(length)
    t = np.arange(T, dtype=float)
    phi = np.where(rng.random(n) < 0.5, rng.uniform(ar[0], ar[1], n), 0.0)
    e, z = rng.normal(size=(n, T)), np.empty((n, T))
    z[:, 0] = e[:, 0]
    root = np.sqrt(1 - phi ** 2)
    for j in range(1, T):
        z[:, j] = phi * z[:, j - 1] + root * e[:, j]
    P = rng.integers(periods[0], periods[1] + 1, n)
    keep = np.c_[np.ones(n), rng.random((n, 2)) < 0.5]
    a, b = (rng.normal(size=(n, 3)) / np.arange(1, 4) * keep for _ in range(2))
    ang = 2 * np.pi * t[None, :, None] * np.arange(1, 4)[None, None, :] / P[:, None, None]
    s = (a[:, None, :] * np.cos(ang) + b[:, None, :] * np.sin(ang)).sum(-1)
    on = rng.random(n) < season
    s = s / np.maximum(s.std(1, keepdims=True), 1e-12) * (_log_uniform(rng, *cycle, n) * on)[:, None]
    nb = rng.integers(0, bends + 1, n)
    places, changes = rng.uniform(0, T, (n, bends)), rng.normal(size=(n, bends)) * (np.arange(bends)[None, :] < nb[:, None])
    g = rng.normal(size=(n, 1)) * t + (changes[:, None, :] * np.maximum(t[None, :, None] - places[:, None, :], 0)).sum(-1)
    g = g - g.mean(1, keepdims=True)
    span = np.ptp(g, axis=1, keepdims=True)
    on = rng.random(n) < trend
    g = np.where(span > 1e-12, g / np.maximum(span, 1e-12), 0.0) * (_log_uniform(rng, *rise, n) * on)[:, None]
    at = (rng.uniform(0.2, 0.9, n) * T).astype(int)
    size = rng.uniform(1, 6, n) * rng.choice([-1.0, 1.0], n) * (rng.random(n) < step)
    j = size[:, None] * (t[None, :] >= at[:, None])
    sp = np.zeros((n, T))
    many, on = rng.integers(1, 4, n), rng.random(n) < spikes
    for k in range(3):
        where, big = rng.integers(0, T, n), rng.uniform(4, 12, n) * rng.choice([-1.0, 1.0], n)
        live = on & (k < many)
        sp[np.flatnonzero(live), where[live]] += big[live]
    y = s + g + j + z + sp
    return {"y": y.astype(dtype), "season": s, "trend": g, "step": j, "noise": z, "spike": sp,
            "period": np.where(np.abs(s).max(1) > 0, P, 0), "phi": phi, "bends": nb}


def seasonal_naive(X, period: int, ahead: int, taus) -> np.ndarray:
    """The seasonal rule: each coming step is the value one cycle earlier, and its fan from how far that rule missed in the window.

    🗣️ Plain: tomorrow at 3 o'clock will be what it was today at 3 o'clock. How wrong that rule has been inside the window,
    reading each hour against the same hour a day before, sets how wide the band around it is; beyond one cycle ahead the
    rule copies its own copies, so the band grows.
    💻 Developer: X (n, L), L > period → (n, ahead, Q). Line at h = X[L − period + (h − 1) mod period] + z_τ·σ̂·√(k + 1),
    k = ⌊(h − 1)/period⌋, z_τ the standard normal quantile, σ̂² the mean square of the window's own seasonal differences
    X_t − X_{t−period} (no centring). O(n·(L + ahead·Q)).
    🔬 Technical: ŷ_{T+h|T} = y_{T+h−m(k+1)}, σ_h = σ̂√(k + 1) (Hyndman and Athanasopoulos 2021, §5.5, Table 5.2), the
    interval of a seasonal random walk with normal, independent, homoscedastic errors. Where the series is a fixed cycle
    plus white noise of SD σ, the rule's error y_{T+h} − y_{T+h−m} has SD √2·σ, which σ̂ estimates.

    Hand-derived: X = 1, 2, 3, 1, 2, 5, period 3, ahead 4: lines at 1, 2, 5, 1; seasonal differences 0, 0, 2, so
    σ̂ = √(4/3) = 1.1547; the 0.9 line at h = 1 is 1 + 1.28155·1.1547 = 2.4798, at h = 4 (k = 1) 1 + 1.28155·1.1547·√2 = 3.0928.
    """
    X = np.asarray(X, float)
    n, L = X.shape
    if L <= period:
        raise ValueError("the window must be longer than one cycle")
    h = np.arange(1, ahead + 1)
    point = X[:, L - period + (h - 1) % period]
    d = X[:, period:] - X[:, :-period]
    sig = np.sqrt((d * d).mean(1))
    return point[..., None] + sig[:, None, None] * np.sqrt((h - 1) // period + 1)[None, :, None] * norm.ppf(np.asarray(taus, float))


def linear_init(length: int, ahead: int, quantiles: int, dtype=np.float32) -> dict:
    """A fresh linear forecaster: one weighted sum of the past window for every line of the fan and every step ahead.

    🗣️ Plain: for each hour ahead and each line of the band, multiply each of the past readings by its own weight and
    add them up, on the window's own scale. Starting from all weights 0, every line is the window's average.
    💻 Developer: {'kind': 'linear', 'quantiles': Q, 'p': {'W' (L, ahead·Q) zeros, 'b' (ahead·Q,) zeros}}. L·ahead·Q + ahead·Q
    weights.
    🔬 Technical: q = m + s·(W x̃ + b), x̃ = (x − m)/s, m and s the window's mean and SD: linear in x̃, so its pinball loss is
    convex in (W, b). DLinear's trend and remainder split spans exactly these maps (shared.methods.convseq.dlinear_fit).

    Hand-derived: length 48, ahead 24, three lines: 48·72 + 72 = 3,528 weights.
    """
    k = ahead * quantiles
    return {"kind": "linear", "quantiles": quantiles, "p": {"W": np.zeros((length, k), dtype), "b": np.zeros(k, dtype)}}


def _scale(X):
    return X.mean(1, keepdims=True), np.maximum(X.std(1, keepdims=True), 1e-3)


def forecast(net, X) -> np.ndarray:
    """Every line of the fan for every step ahead, from a linear map or from deepforecast's direct networks.

    🗣️ Plain: put the window on its own scale, apply the forecaster, and put the answer back into the window's units.
    💻 Developer: X (n, L) → (n, ahead, Q), sorted along Q. A 'linear' net is handled here; any other kind goes to
    deepforecast.direct_forward. O(n·L·ahead·Q) for the linear map.
    🔬 Technical: reversible instance normalisation without a learnt scale: the forecast of a·x + c is a·(forecast of x) + c
    for a > 0. Sorting never raises the summed pinball loss (Chernozhukov et al. 2010).

    Hand-derived: all weights 0 give the window's average for every line: 2, 4 → 3; with W = 0 and b = (−1, 0, 1) the
    window 2, 4 (mean 3, SD 1) gives lines 2, 3, 4.
    """
    if net["kind"] != "linear":
        return direct_forward(net, X)
    X = np.asarray(X, net["p"]["W"].dtype)
    m, s = _scale(X)
    z = ((X - m) / s) @ net["p"]["W"] + net["p"]["b"]
    return np.sort(m[..., None] + s[..., None] * z.reshape(len(X), -1, net["quantiles"]), -1)


def loss_grad(net, X, Y, taus) -> dict:
    """The average pinball loss on the window's own scale and its slope in every weight, for a linear map or a direct network.

    🗣️ Plain: how much the lines pay on average, in units of each window's spread, and which way to nudge each weight.
    💻 Developer: X (n, L), Y (n, ahead) → {'loss', 'grads'}, for deepforecast.fan_fit. Non-linear kinds go to
    deepforecast.direct_loss_grad. Lines are not sorted here. O(n·L·ahead·Q).
    🔬 Technical: slope of ρ_τ in q is 1(y < q) − τ (at y = q, −τ, a valid subgradient); W's slope is x̃ᵀ G, b's the column
    sums of G, G the per-line slopes divided by the number of lines.

    Hand-derived: weights all 0, window 2, 4 (average 3, spread 1), target 5, τ = 0.9: loss 0.9·2 = 1.8, slope in b −0.9,
    in W (−1, 1)ᵀ·(−0.9) = (0.9, −0.9).
    """
    if net["kind"] != "linear":
        return direct_loss_grad(net, X, Y, taus)
    X, Y = np.asarray(X, net["p"]["W"].dtype), np.asarray(Y, net["p"]["W"].dtype)
    taus, (m, s) = np.asarray(taus, X.dtype), _scale(X)
    x, y = (X - m) / s, ((Y - m) / s)[..., None]
    q = (x @ net["p"]["W"] + net["p"]["b"]).reshape(len(X), -1, len(taus))
    g = (((y < q) - taus) / q.size).reshape(len(X), -1).astype(X.dtype)
    return {"loss": float(pinball(q, y[..., 0], taus).mean()), "grads": {"W": x.T @ g, "b": g.sum(0)}}


def cluster_mean(v, groups) -> tuple[float, float]:
    """A mean pooled over every unit, with a standard error that treats each group (a patient) as one independent draw.

    🗣️ Plain: the hours of one patient's windows overlap and share that patient's quirks, so 1,000 hours from 40 patients are
    worth far fewer than 1,000 independent readings. The average is taken over every hour; how much it would move with
    other patients is judged from how much the patients' own totals stray from it.
    💻 Developer: v (N,) values, NaN skipped; groups (N,) labels → (mean, SE). mean = Σv/N; rₖ = Σ_{i in group k}(vᵢ − mean);
    SE = √(G/(G − 1)·Σₖ rₖ²)/N over the G groups. O(N log N).
    🔬 Technical: the linearised (sandwich) variance of a ratio estimator Σv/Σ1 with clusters as the sampling units; with
    equal group sizes it equals the SD of the group means divided by √G. Consistent as G grows; it says nothing of error
    that every group shares.

    Hand-derived: v = 1, 3, 5, 7 in groups a, a, b, b: mean 4, rₐ = −4, r_b = 4, SE = √(2·32)/4 = 2, the SD of the group
    means 2 and 6 (2.828) over √2.
    """
    v, groups = np.asarray(v, float).ravel(), np.asarray(groups).ravel()
    ok = ~np.isnan(v)
    v, groups = v[ok], groups[ok]
    mean = float(v.mean())
    _, k = np.unique(groups, return_inverse=True)
    r = np.bincount(k, weights=v - mean)
    G = len(r)
    return mean, float(np.sqrt(G / (G - 1) * (r * r).sum()) / len(v)) if G > 1 else float("nan")
