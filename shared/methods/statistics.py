"""shared.methods.statistics — summaries, tests, resampling and association from scratch (module 02)."""
from __future__ import annotations

import itertools
import math

import numpy as np

__all__ = ["mean", "variance", "standardise", "welch_t", "permutation_test", "bootstrap_ci", "cohens_d",
           "pearson_r", "spearman_rho", "median", "quantile", "iqr", "mad", "trimmed_mean", "skewness",
           "excess_kurtosis", "describe", "welch_test", "mann_whitney"]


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


# ── descriptive summaries: centre, spread, shape (02.01.01) ──────────────────────────────────────────────────────────
def median(x) -> float:
    """The middle value once the values are sorted; with an even count, halfway between the two middle values.

    🗣️ Plain: line the patients up from shortest stay to longest and read off the stay of the one in the middle: half
    stayed no longer, half no shorter. With an even number of patients two stand in the middle, and the median is
    halfway between their stays, so it need not be anyone's actual stay.
    💻 Developer: sort, then x[(n − 1)/2] for odd n, (x[n/2 − 1] + x[n/2])/2 for even n; O(n log n) time (a selection
    algorithm such as np.partition gives O(n)), O(n) memory: unlike the mean it cannot be kept as a running total.
    🔬 Technical: m with F̂(m⁻) ≤ ½ ≤ F̂(m), the midpoint convention for even n; it minimises Σ|xᵢ − m|. Breakdown
    point ⌊(n − 1)/2⌋/n → ½; influence function sign(x − m)/(2f(m)), bounded.

    Hand-derived: median([3, 1, 2]) = 2; median([4, 1, 3, 2]) = (2 + 3)/2 = 2.5.
    """
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float(x[n // 2]) if n % 2 else float((x[n // 2 - 1] + x[n // 2]) / 2)


def quantile(x, q: float) -> float:
    """The value below which a share q of the values lie, interpolating linearly between neighbours (numpy's default).

    🗣️ Plain: with the patients lined up by stay, walk a share q of the way along the line and read off the stay
    there; if the spot falls between two patients, take the stay that far between theirs. q = 0.5 is the median;
    q = 0.25 and 0.75 are the quartiles, which fence off the middle half of patients.
    💻 Developer: h = (n − 1)q; lo = ⌊h⌋; x₍lo₎ + (h − lo)(x₍lo+1₎ − x₍lo₎) on the sorted values; O(n log n). Equals
    np.quantile(x, q) and pandas' .quantile(q); other software (R type 6, SAS, Excel's QUARTILE.EXC) can differ in
    small samples.
    🔬 Technical: Hyndman and Fan (1996) definition 7: Q(q) = x₍⌊h⌋+1₎ + (h − ⌊h⌋)(x₍⌊h⌋+2₎ − x₍⌊h⌋+1₎), h = (n − 1)q,
    order statistics indexed from 1. Consistent for F⁻¹(q) where F is continuous and increasing at F⁻¹(q).

    Hand-derived: quantile([1, 2, 3, 4], 0.25) = 1 + 0.75 × (2 − 1) = 1.75; quantile([1, 2, 3, 4], 0.5) = 2.5.
    """
    x = np.sort(np.asarray(x, float))
    h = (len(x) - 1) * q
    lo = int(math.floor(h))
    hi = min(lo + 1, len(x) - 1)
    return float(x[lo] + (h - lo) * (x[hi] - x[lo]))


def iqr(x) -> float:
    """Interquartile range: the width of the middle half of the values, upper quartile minus lower quartile.

    🗣️ Plain: drop the quarter of patients with the shortest stays and the quarter with the longest; the IQR is how
    far apart the shortest and longest of the half that is left are. A few extreme stays cannot stretch it.
    💻 Developer: quantile(x, 0.75) − quantile(x, 0.25), linear interpolation; O(n log n).
    🔬 Technical: IQR = Q(¾) − Q(¼); breakdown point ¼; for a Normal(μ, σ²) it is 2 × 0.6745σ ≈ 1.349σ.

    Hand-derived: iqr([1, 2, 3, 4]) = 3.25 − 1.75 = 1.5.
    """
    return quantile(x, 0.75) - quantile(x, 0.25)


def mad(x, scale: float = 1.0) -> float:
    """Median absolute deviation: the median distance of the values from their median, times an optional scale.

    🗣️ Plain: find the middle stay; for each patient note how many days their stay is from it, ignoring whether
    longer or shorter; the MAD is the middle of those distances. Half the patients sit within one MAD of the median.
    💻 Developer: median(|x − median(x)|) · scale; O(n log n). scale = 1.4826 makes it estimate σ for Normal data
    (scipy.stats.median_abs_deviation(x, scale="normal")); the default 1 leaves it in days.
    🔬 Technical: MAD = med|xᵢ − med x|; breakdown point ½, the highest possible; 1.4826 = 1/Φ⁻¹(¾) gives
    consistency for σ under Normality only.

    Hand-derived: mad([1, 2, 3, 4, 100]) = median(2, 1, 0, 1, 97) = 1; with scale=1.4826 it is 1.4826.
    """
    x = np.asarray(x, float)
    return median(np.abs(x - median(x))) * scale


def trimmed_mean(x, prop: float = 0.1) -> float:
    """Mean after dropping the same number of values, ⌊prop·n⌋, from each end of the sorted values.

    🗣️ Plain: set aside the shortest tenth and the longest tenth of stays, then average the rest. It sits between
    the mean, which uses every stay, and the median, which uses only the middle one.
    💻 Developer: k = ⌊prop·n⌋; mean(sorted(x)[k : n − k]); O(n log n). Matches scipy.stats.trim_mean(x, prop).
    🔬 Technical: x̄_α = (n − 2k)⁻¹ Σ_{i=k+1}^{n−k} x₍ᵢ₎; breakdown point ≈ α; its influence function is bounded, so
    values beyond the trimmed ends move it only through their rank, not their size.

    Hand-derived: trimmed_mean([1, 2, 3, 4, 100], 0.2) = mean(2, 3, 4) = 3; with prop 0.1, k = 0 and it is the mean, 22.
    """
    x = np.sort(np.asarray(x, float))
    k = int(math.floor(prop * len(x)))
    return float(x[k:len(x) - k].mean())


def skewness(x) -> float:
    """Moment coefficient of skewness: the average cubed distance from the mean, in units of the SD cubed.

    🗣️ Plain: a number for lopsidedness. 0 when long and short stays straggle out equally on both sides of the
    average; positive when a tail of long stays stretches out to the right. Cubing makes the few patients furthest out
    count most, so a handful of very long stays can set it almost on their own.
    💻 Developer: m₂ = mean((x − x̄)²), m₃ = mean((x − x̄)³); m₃ / m₂^1.5; O(n). Equals scipy.stats.skew(x) (bias=True);
    pandas' .skew() applies the small-sample adjustment √(n(n − 1))/(n − 2).
    🔬 Technical: g₁ = m₃/m₂^{3/2}, the plug-in estimate of E[(X − μ)³]/σ³. Biased towards 0 for small n from
    long-tailed parents; its variance is 6/n only for Normal data and is far larger when the fourth and sixth moments
    are large. Its influence function is unbounded (cubic in the value), yet in a sample of n, |g₁| ≤ (n − 2)/√(n − 1):
    k equal values far beyond the rest drive it towards (1 − 2p)/√(p(1 − p)), p = k/n, whatever the rest look like.

    Hand-derived: skewness([0, 0, 3]) = 2 / 2^1.5 = 0.70710678 (mean 1, m₂ = 6/3 = 2, m₃ = 6/3 = 2);
    skewness([1, 2, 3]) = 0.
    """
    x = np.asarray(x, float)
    d = x - x.mean()
    return float((d ** 3).mean() / (d ** 2).mean() ** 1.5)


def excess_kurtosis(x) -> float:
    """Moment coefficient of kurtosis minus 3: how much of the spread comes from rare, far-out values.

    🗣️ Plain: a number for how heavy the tails are compared with the bell-shaped Normal curve, which scores 0. A
    large positive value means a few patients far from the average account for much of the spread.
    💻 Developer: mean((x − x̄)⁴) / mean((x − x̄)²)² − 3; O(n). Equals scipy.stats.kurtosis(x) (fisher=True, bias=True).
    🔬 Technical: g₂ = m₄/m₂² − 3, the plug-in estimate of E[(X − μ)⁴]/σ⁴ − 3; ≥ −2 always; 0 for any Normal. Its
    influence function is quartic in the value, so it is even more sensitive to the extremes than g₁; in a sample of n,
    g₂ ≤ n − 5 + 1/(n − 1), reached with one value far beyond n − 1 equal ones.

    Hand-derived: excess_kurtosis([0, 0, 3]) = 6/4 − 3 = −1.5 (m₂ = 2, m₄ = 18/3 = 6); excess_kurtosis([−1, 1]) = −2.
    """
    x = np.asarray(x, float)
    d = x - x.mean()
    return float((d ** 4).mean() / (d ** 2).mean() ** 2 - 3)


def describe(x, prop: float = 0.1) -> dict:
    """Centre, spread and shape in one dict: n, mean, median, trimmed mean, SD, IQR, MAD, skewness, excess kurtosis.

    🗣️ Plain: the standard description of a group of stays: where the middle is (three ways), how spread out the
    stays are (three ways) and how lopsided and heavy-tailed they are (two numbers).
    💻 Developer: {"n", "mean", "median", "trimmed_mean", "sd", "iqr", "mad", "skewness", "excess_kurtosis"} from
    this module's functions; sd uses n − 1; O(n log n) for the sorts.
    🔬 Technical: (n, x̄, med, x̄_α, s, IQR, MAD, g₁, g₂) with s² = Σ(xᵢ − x̄)²/(n − 1) and α = prop; the first of each
    group (x̄, s, g₁, g₂) has an unbounded influence function; med, x̄_α, IQR and MAD have bounded ones.

    Hand-derived: describe([1, 2, 3, 4, 100]) has n 5, mean 22, median 3, iqr 2, mad 1, sd √1902.5 = 43.61765697.
    """
    x = np.asarray(x, float)
    return {"n": len(x), "mean": mean(x), "median": median(x), "trimmed_mean": trimmed_mean(x, prop),
            "sd": math.sqrt(variance(x)), "iqr": iqr(x), "mad": mad(x), "skewness": skewness(x),
            "excess_kurtosis": excess_kurtosis(x)}


# ── hypothesis tests: parametric, rank-based, exact (02.02.01) ──────────────────────────────────────────────────────
def welch_test(a, b, level: float = 0.95) -> dict:
    """Welch's two-sample t-test: the gap in means, its confidence interval and a two-sided p-value.

    🗣️ Plain: how far apart the two groups' average stays are, a range of gaps the data are compatible with, and how
    often a gap at least this many standard errors from zero would turn up if the two groups really had the same
    average. A small p says the data sit badly with "no difference"; it does not say how big the difference is.
    💻 Developer: (t, df) from welch_t; p = 2·T_df(−|t|) with scipy.special.stdtr; interval diff ± T_df⁻¹((1 + level)/2)·se
    with stdtrit. Returns {"diff", "se", "t", "df", "p", "lo", "hi"}; O(n) time, O(1) extra memory.
    🔬 Technical: diff = ā − b̄, se = √(s_a²/n_a + s_b²/n_b), t = diff/se referred to Student's t with Welch–Satterthwaite
    df; exact only for Normal data, otherwise justified by the central limit theorem as n grows; H₀: μ_a = μ_b.

    Hand-derived: welch_test([1, 2, 3], [4, 5, 6]): diff −3, se √(2/3) = 0.81649658, t −3.67423461, df 4,
    p = 2·T₄(−3.674) = 0.02131164, interval −3 ± 2.77644511 × 0.81649658 = (−5.26695794, −0.73304206).
    """
    from scipy.special import stdtr, stdtrit
    a, b = np.asarray(a, float), np.asarray(b, float)
    t, df = welch_t(a, b)
    diff = float(a.mean() - b.mean())
    se = math.sqrt(variance(a) / len(a) + variance(b) / len(b))
    q = float(stdtrit(df, (1 + level) / 2))
    return {"diff": diff, "se": se, "t": t, "df": df, "p": float(2 * stdtr(df, -abs(t))),
            "lo": diff - q * se, "hi": diff + q * se}


def _midranks(x) -> tuple[np.ndarray, np.ndarray]:
    """Ranks 1..n with ties given their average rank, and the size of each tie group; O(n log n)."""
    _, inv, counts = np.unique(np.asarray(x, float), return_inverse=True, return_counts=True)
    top = np.cumsum(counts)
    return (top - (counts - 1) / 2)[inv], counts


_SPLITS: dict = {}


def _splits(n: int, k: int) -> np.ndarray:
    """Every way to choose k of n positions, as a (C(n, k), k) index array; cached."""
    if (n, k) not in _SPLITS:
        _SPLITS[(n, k)] = np.array(list(itertools.combinations(range(n), k)), dtype=np.int64).reshape(-1, k)
    return _SPLITS[(n, k)]


def mann_whitney(a, b, exact: bool | None = None, max_exact: int = 20000) -> dict:
    """Mann–Whitney U (Wilcoxon rank-sum) test: does a patient from one group tend to sit above one from the other?

    🗣️ Plain: line every patient up from shortest stay to longest, forget the stays and keep only the places in the
    line. If the protocol did nothing, its patients' places would be scattered at random; the test asks how often a
    random scatter gives places as lopsided as these. A 90-day stay counts only as "last in line", so one extreme
    patient cannot swamp it.
    💻 Developer: midranks of the pooled values; U = R_a − n_a(n_a + 1)/2; auc = U/(n_a·n_b). Exact (default when
    C(n, n_a) ≤ max_exact): enumerate every split of the ranks, p = share with |R − E R| ≥ |R_obs − E R|. Otherwise
    Normal approximation with tie and continuity corrections (as scipy's 'asymptotic'). Returns {"U", "auc", "p",
    "method"}; exact is O(C(n, n_a)·n_a) time and memory, the approximation O(n log n).
    🔬 Technical: U counts pairs (aᵢ, bⱼ) with aᵢ > bⱼ, ties ½, so U/(n_a n_b) estimates P(A > B) + ½P(A = B). Under H₀
    (the two samples are exchangeable) the permutation distribution of R_a is exact for any distribution;
    Var(U) = n_a n_b/12 · [(n + 1) − Σ(t³ − t)/(n(n − 1))] over tie groups t. It tests stochastic ordering, not
    equality of means or of medians.

    Hand-derived: mann_whitney([1, 2, 3], [4, 5, 6]): U 0, auc 0; exact over C(6, 3) = 20 splits, 2 as extreme → p 0.1.
    mann_whitney([1, 1, 2, 3], [2, 4, 5, 5], exact=False): R_a = 1.5 + 1.5 + 3.5 + 5 = 11.5, U 1.5; Var(U) = 16/12 ×
    (9 − 18/56) = 11.5714; z = (6.5 − 0.5)/3.4017 = 1.7638; p 0.07775990.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    n = na + nb
    r, counts = _midranks(np.concatenate([a, b]))
    ra = float(r[:na].sum())
    u = ra - na * (na + 1) / 2
    if exact is None:
        exact = math.comb(n, na) <= max_exact
    if exact:
        sums = r[_splits(n, na)].sum(axis=1)
        centre = na * (n + 1) / 2
        p = float(np.mean(np.abs(sums - centre) >= abs(ra - centre) - 1e-9))
    else:
        from scipy.special import ndtr
        var = na * nb / 12 * ((n + 1) - float((counts ** 3 - counts).sum()) / (n * (n - 1)))
        z = (abs(u - na * nb / 2) - 0.5) / math.sqrt(var) if var > 0 else 0.0
        p = float(min(1.0, 2 * ndtr(-max(z, 0.0))))
    return {"U": float(u), "auc": float(u / (na * nb)), "p": p, "method": "exact" if exact else "normal"}
