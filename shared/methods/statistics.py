"""shared.methods.statistics — summaries, tests, resampling and association from scratch (module 02)."""
from __future__ import annotations

import itertools
import math

import numpy as np

__all__ = ["mean", "variance", "standardise", "welch_t", "permutation_test", "bootstrap_ci", "cohens_d",
           "pearson_r", "spearman_rho"]


def mean(x) -> float:
    """Arithmetic mean.

    🗣️ Plain: share the total out equally; one very long stay pulls it up a lot.
    💻 Developer: sum(x) / n; O(n).
    🔬 Technical: x̄ = (1/n) Σ xᵢ, the least-squares centre; unbounded influence of a single observation.

    Hand-derived: mean([1, 2, 3, 4]) = 10/4 = 2.5.
    """
    x = np.asarray(x, float)
    return float(x.sum() / len(x))


def variance(x, ddof: int = 1) -> float:
    """Spread around the mean; ddof=1 for the sample estimate, ddof=0 for the plain average squared deviation.

    🗣️ Plain: how far, on average, values sit from the middle, measured in squared units.
    💻 Developer: Σ(x − x̄)² / (n − ddof); O(n). np.var defaults to ddof=0, np.cov and pandas to ddof=1.
    🔬 Technical: s² = Σ(xᵢ − x̄)²/(n − 1) is unbiased for σ²; dividing by n is the MLE under a Normal model.

    Hand-derived: variance([1, 2, 3, 4]) = 5/3 = 1.66666667; with ddof=0, 5/4 = 1.25.
    """
    x = np.asarray(x, float)
    return float(((x - x.mean()) ** 2).sum() / (len(x) - ddof))


def standardise(X, ddof: int = 0) -> np.ndarray:
    """Centre each column and divide by its standard deviation (z-scores).

    🗣️ Plain: put every test on the same scale — "how many usual spreads above or below average" — so that units stop
    mattering.
    💻 Developer: (X − mean) / std, column-wise; O(n·d). Mixing ddof matters: the np.cov (ddof=1) of data standardised
    with ddof=0 has diagonal n/(n − 1), not 1, so its trace is d·n/(n − 1).
    🔬 Technical: zᵢⱼ = (xᵢⱼ − x̄ⱼ)/sⱼ; the covariance of z (same ddof) is the correlation matrix, with trace d.

    Hand-derived: standardise([[1], [3]]) = [[−1], [1]] (mean 2, ddof-0 sd 1).
    """
    X = np.asarray(X, float)
    return (X - X.mean(0)) / X.std(0, ddof=ddof)


def welch_t(a, b) -> tuple[float, float]:
    """Welch's two-sample t statistic and its degrees of freedom (unequal variances allowed).

    🗣️ Plain: how many standard errors apart two groups' averages are; bigger means the gap is harder to explain by
    chance alone, not that the gap is big.
    💻 Developer: (ā − b̄)/√(s_a²/n_a + s_b²/n_b); df by Welch–Satterthwaite; O(n).
    🔬 Technical: t = (ā − b̄)/SE, df = (v_a + v_b)² / (v_a²/(n_a − 1) + v_b²/(n_b − 1)) with v = s²/n; approximately
    t-distributed under H₀: μ_a = μ_b with Normal data.

    Hand-derived: welch_t([1, 2, 3], [4, 5, 6]) = (−3/√(2/3), 4) = (−3.67423461, 4.0).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = variance(a) / len(a), variance(b) / len(b)
    t = (a.mean() - b.mean()) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return float(t), float(df)


def permutation_test(a, b, n_perm: int = 10000, seed: int = 42) -> float:
    """Two-sided p-value for a difference in means, by relabelling patients between the groups.

    🗣️ Plain: if the treatment did nothing, the group labels are arbitrary; shuffle them many times and see how often a
    gap as large as the real one appears.
    💻 Developer: exact over every relabelling when there are at most n_perm of them, else n_perm random shuffles;
    returns the share with |gap| ≥ observed (ties count); O(n_perm · n).
    🔬 Technical: under exchangeability (H₀: the labels carry no information) the permutation distribution is the exact
    null distribution of the statistic; no Normality assumption.

    Hand-derived: permutation_test([1, 2], [3, 4]): observed |gap| = 2; of the six relabellings, two reach it → 1/3.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled, na = np.concatenate([a, b]), len(a)
    obs = abs(a.mean() - b.mean())
    total = pooled.sum()
    if math.comb(len(pooled), na) <= n_perm:
        splits = [np.array(c) for c in itertools.combinations(range(len(pooled)), na)]
    else:
        rng = np.random.default_rng(seed)
        splits = [rng.permutation(len(pooled))[:na] for _ in range(n_perm)]
    hits = 0
    for idx in splits:
        sa = pooled[idx].sum()
        hits += abs(sa / na - (total - sa) / (len(pooled) - na)) >= obs - 1e-12
    return hits / len(splits)


def bootstrap_ci(x, stat=np.median, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for any statistic.

    🗣️ Plain: re-draw the patients with replacement many times, recompute the statistic each time, and keep the middle
    95% of the answers as the range of plausible values.
    💻 Developer: n_boot resamples of size n; quantiles alpha/2 and 1 − alpha/2 of the resampled statistic; O(n_boot·n).
    🔬 Technical: approximates the sampling distribution of θ̂ by that of θ̂* under the empirical distribution; fails
    for statistics that depend on the extremes (the maximum) or with very small n.

    Hand-derived: bootstrap_ci([5, 5, 5, 5]) = (5, 5) — every resample is identical.
    """
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    boots = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def cohens_d(a, b) -> float:
    """Standardised mean difference: the gap between two groups in units of their pooled spread.

    🗣️ Plain: how big a difference is compared with the usual variation between patients, whatever the sample size —
    unlike a p-value, it does not shrink as more patients are added.
    💻 Developer: (ā − b̄) / s_pooled, s_pooled² = ((n_a − 1)s_a² + (n_b − 1)s_b²)/(n_a + n_b − 2); O(n).
    🔬 Technical: d estimates (μ_a − μ_b)/σ under equal variances; slightly biased upward in small samples (Hedges' g
    corrects it).

    Hand-derived: cohens_d([1, 2, 3], [3, 4, 5]) = (2 − 4) / 1 = −2.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = math.sqrt(((len(a) - 1) * variance(a) + (len(b) - 1) * variance(b)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp)


def pearson_r(x, y) -> float:
    """Pearson correlation: how well a straight line describes two measurements together.

    🗣️ Plain: +1 when one test rises in exact step with another, 0 when no straight-line pattern, −1 when one falls as
    the other rises. A strong curve can still give a small value.
    💻 Developer: covariance / (sd_x · sd_y); O(n).
    🔬 Technical: r = Σ(xᵢ − x̄)(yᵢ − ȳ) / √(Σ(xᵢ − x̄)² Σ(yᵢ − ȳ)²); invariant to positive linear rescaling of either.

    Hand-derived: pearson_r([1, 2, 3], [2, 4, 6]) = 1; pearson_r([1, 2, 3], [3, 2, 1]) = −1.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx, dy = x - x.mean(), y - y.mean()
    return float((dx * dy).sum() / math.sqrt((dx ** 2).sum() * (dy ** 2).sum()))


def _ranks(x) -> np.ndarray:
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):  # ties share the average rank
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman_rho(x, y) -> float:
    """Spearman correlation: Pearson's r on the ranks, so any always-rising pattern scores 1.

    🗣️ Plain: do patients who are higher on one test tend to be higher on the other, whatever the shape of the rise?
    💻 Developer: pearson_r(ranks(x), ranks(y)), ties given their average rank; O(n log n).
    🔬 Technical: ρ = corr(rank x, rank y); equals 1 for any strictly increasing relation; robust to outliers in value,
    not in rank.

    Hand-derived: spearman_rho([1, 2, 3, 4], [1, 4, 9, 16]) = 1 (monotone though not linear).
    """
    return pearson_r(_ranks(x), _ranks(y))
