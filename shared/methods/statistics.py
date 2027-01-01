"""shared.methods.statistics — summaries, tests, resampling and association from scratch (module 02)."""
from __future__ import annotations

import itertools
import math

import numpy as np

__all__ = ["mean", "variance", "standardise", "welch_t", "permutation_test", "bootstrap_ci", "cohens_d",
           "pearson_r", "spearman_rho", "partial_corr", "correlation_interval", "compare_correlations", "median",
           "quantile", "iqr", "mad", "trimmed_mean", "skewness", "excess_kurtosis", "describe", "total_limit", "welch_test",
           "mann_whitney", "sample_means", "clt_moments", "berry_esseen", "clt_interval", "median_se",
           "two_proportion_test", "power_two_proportions", "n_two_proportions", "design_effect",
           "bootstrap_distribution", "permutation_distribution", "jackknife", "lognormal_median_interval",
           "poisson_loglik", "mle_poisson", "newton_mle", "logistic_overlap", "logistic_newton", "logistic_risk_interval",
           "best_gaussian", "gaussian_mixture", "normal_posterior", "prior_patients",
           "d_interval", "nnt", "nnt_from_d", "n_two_means", "significance_filter", "inverse_variance_pool", "box_m",
           "inverse_cov_inflation"]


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
    """Ranks 1..n, ties sharing their average rank; O(n log n), so a million values rank in well under a second."""
    return _midranks(x)[0]


def spearman_rho(x, y) -> float:
    """Spearman correlation: Pearson's r on the ranks, so any always-rising pattern scores 1.

    🗣️ Plain: do patients who are higher on one test tend to be higher on the other, whatever the shape of the rise?
    💻 Developer: pearson_r(ranks(x), ranks(y)), ties given their average rank; O(n log n).
    🔬 Technical: ρ = corr(rank x, rank y); equals 1 for any strictly increasing relation; robust to outliers in value,
    not in rank.

    Hand-derived: spearman_rho([1, 2, 3, 4], [1, 4, 9, 16]) = 1 (monotone though not linear).
    """
    return pearson_r(_ranks(x), _ranks(y))


def partial_corr(x, y, z) -> float:
    """Partial correlation: Pearson's r between two measurements after a straight-line fit on a third (or several) has
    been taken out of each.

    🗣️ Plain: two blood tests both run higher in older patients, so they rise together across a clinic even if neither
    touches the other. Work out what each test would be expected to read for a patient of that age, keep only how far
    each patient sits above or below that expectation, and correlate those leftovers. What remains is the link that
    age, fitted as a straight line, does not account for.
    💻 Developer: Z = [1, z] (n × (1 + k)); rx = x − Z·lstsq(Z, x); ry = y − Z·lstsq(Z, y); return pearson_r(rx, ry).
    O(n·k²) time, O(n·k) memory.
    🔬 Technical: r_{xy·z} = corr(x − P_Z x, y − P_Z y), P_Z the least-squares projection onto span{1, z}. For one z it
    equals (r_xy − r_xz r_yz)/√((1 − r_xz²)(1 − r_yz²)). It estimates the conditional correlation corr(x, y | z) when
    E[x | z] and E[y | z] are linear in z and the conditional covariance of (x, y) does not depend on z (for example,
    jointly Gaussian); otherwise it is the correlation of linear-projection residuals, nothing more.

    Hand-derived: partial_corr([1, 2, 3, 4], [1, 3, 2, 4], [1, 1, 2, 2]): z's slope takes 2 off x and 1 off y per unit,
    leaving [−0.5, 0.5, −0.5, 0.5] and [−1, 1, −1, 1], so 1 (raw r 0.8). partial_corr([1, 2, 3, 4], [2, 1, 4, 3],
    [1, 1, 2, 2]) = −1 against a raw r of 3/5 = 0.6: within each z group y falls as x rises (a reversal).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    Z = np.column_stack([np.ones(len(x)), np.asarray(z, float).reshape(len(x), -1)])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return pearson_r(rx, ry)


def correlation_interval(r: float, n: int, k: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Confidence interval for a correlation (or a partial correlation with k measurements held fixed), by Fisher's z.

    🗣️ Plain: a correlation from 2000 patients would come out a little different from another 2000. The interval is
    the range of true correlations the data fit; it narrows with the square root of the number of patients and is
    lopsided near +1 or −1, where a correlation cannot go further.
    💻 Developer: q = Φ⁻¹((1 + level)/2); se = 1/√(n − 3 − k); return tanh(atanh(r) ∓ q·se). O(1).
    🔬 Technical: for bivariate Normal data atanh(r) ≈ N(atanh ρ, 1/(n − 3)) (Fisher 1921); holding k variables fixed
    uses n − 3 − k. Under independence √n·r ⇒ N(0, 1) for any finite-variance data, so near ρ = 0 the interval is
    roughly right whatever the shape; away from 0 non-Normal data change the variance and the interval is approximate.

    Hand-derived: correlation_interval(0, 103) = ±tanh(1.95996398/10) = (−0.19352466, 0.19352466).
    """
    from scipy.special import ndtri
    q, c = float(ndtri((1 + level) / 2)), math.atanh(max(min(r, 1 - 1e-15), -1 + 1e-15))
    se = 1 / math.sqrt(n - 3 - k)
    return math.tanh(c - q * se), math.tanh(c + q * se)


def compare_correlations(r1: float, n1: int, r2: float, n2: int, k: int = 0) -> dict:
    """Test whether two correlations from separate groups of patients differ, by Fisher's z.

    🗣️ Plain: two groups, say women and men, each give a correlation. Two intervals overlapping does not say the
    groups agree; this asks directly how far apart the two are, in units of how far apart chance alone would put them.
    💻 Developer: d = atanh r1 − atanh r2; se = √(1/(n1 − 3 − k) + 1/(n2 − 3 − k)); z = d/se; p = 2Φ(−|z|);
    return {"diff_z", "se", "z", "p"}. O(1).
    🔬 Technical: with independent groups and bivariate Normal data, atanh r1 − atanh r2 ≈ N(atanh ρ1 − atanh ρ2,
    1/(n1 − 3 − k) + 1/(n2 − 3 − k)) (Fisher 1921); the same caveats as correlation_interval hold for non-Normal data.

    Hand-derived: compare_correlations(tanh(1), 103, 0, 103): d = 1, se = √(2/100) = 0.14142136, z = 7.07106781,
    p = 1.5374598e-12; compare_correlations(0.5, 103, 0.5, 53) has z 0 and p 1.
    """
    from scipy.special import ndtr
    d = math.atanh(r1) - math.atanh(r2)
    se = math.sqrt(1 / (n1 - 3 - k) + 1 / (n2 - 3 - k))
    return {"diff_z": d, "se": se, "z": d / se, "p": float(2 * ndtr(-abs(d / se)))}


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


def total_limit(x, N: int, risk=0.05):
    """Upper prediction limit for a future total: the level that the sum of the next N values passes with probability
    about `risk`, worked out from the n values already seen.

    🗣️ Plain: how many bed-days to set aside for the next 1000 patients if the plan may be overrun only 1 time in 20.
    Past patients' average stay times 1000 is the middle of what the next 1000 may use, so a plan set there is overrun
    about half the time. The limit adds room for two things: the average was read from a limited number of past
    patients, and the next patients will be different people. The average's own 95% interval allows only for the first.
    💻 Developer: N·mean(x) + Φ⁻¹(1 − risk)·√(variance(x)·(N + N²/n)); O(n). risk = 0.5 returns N·mean(x). risk may be
    an array: one limit for each risk.
    🔬 Technical: for n past and N future i.i.d. values with variance σ², and S the sum of the future ones, S − N·x̄ has
    mean 0 and variance Nσ² + N²σ²/n: chance among the N to come, then the error of x̄, the larger part once N > n. By
    the CLT and Slutsky's lemma P(S > limit) → risk as n, N → ∞. At finite n a right-skewed parent makes S pass the
    limit slightly more often than `risk`, because a low x̄ tends to come with a low s. Values that rise together (stays
    lengthening in a winter wave) give S more variance than Nσ², and the limit is then too low. If one unit short costs
    r idle ones, a plan p's expected cost E[r(S − p)⁺ + (p − S)⁺] is least where P(S > p) = 1/(1 + r), the newsvendor
    rule, so risk = 1/(1 + r).

    Hand-derived: total_limit([1, 2, 3, 4], 4): x̄ 2.5, s² 5/3, √(5/3 × (4 + 16/4)) = √(40/3) = 3.65148372, so
    10 + 1.64485363 × 3.65148372 = 16.00615624; with risk = 0.5 it is 10; total_limit([5, 5, 5], 10) = 50.
    """
    from scipy.special import ndtri
    out = N * mean(x) + ndtri(1 - np.asarray(risk, float)) * math.sqrt(variance(x) * (N + N * N / len(x)))
    return out if np.ndim(risk) else float(out)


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


# ── the central limit theorem: sampling distribution of a mean (02.04.01) ───────────────────────────────────────────
def sample_means(x, n: int, reps: int, seed: int = 42, chunk: int = 2_000_000) -> np.ndarray:
    """Means of `reps` samples of n values drawn at random, with replacement, from x: the sampling distribution of the
    mean, by simulation.

    🗣️ Plain: run the same small trial many times over, each time picking n patients at random from a very large
    group, and write down each trial's average. How those averages spread, and their shape, is what one trial's
    average could have turned out to be.
    💻 Developer: rng = default_rng(seed); in blocks of at most `chunk` indices: idx = rng.integers(0, len(x),
    (rows, n)); x[idx].mean(1). O(reps·n) time; O(reps + chunk) memory, so reps·n can far exceed RAM.
    🔬 Technical: X̄*_r = n⁻¹ Σᵢ x_{I_ri}, I_ri i.i.d. uniform on {1, …, N}: n i.i.d. draws from the empirical
    distribution F_N of x, so E X̄* = x̄ and Var X̄* = σ_N²/n exactly (σ_N² the ddof-0 variance of x). With N large,
    F_N stands in for the population; draws from a finite x always have finite moments.

    Hand-derived: sample_means([5, 5, 5], 4, 3) = [5, 5, 5]; from [0, 1] with n = 2 every mean is 0, 0.5 or 1, and
    over 40,000 reps the mean of the means is 0.5 and their variance 0.25/2 = 0.125, each to within 0.01.
    """
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    out, rows = np.empty(reps), max(1, chunk // max(n, 1))
    for s in range(0, reps, rows):
        k = min(rows, reps - s)
        out[s:s + k] = x[rng.integers(0, len(x), (k, n))].mean(1)
    return out


def clt_moments(x, n: int) -> dict:
    """Mean, standard error, skewness and excess kurtosis of the average of n values drawn with replacement from x:
    exact, not simulated.

    🗣️ Plain: the average of n patients is centred where single patients are, but its spread (the standard error)
    shrinks with the square root of n, its lopsidedness (skewness) with the square root of n, and its share of
    far-out values (excess kurtosis) with n itself. Four times the patients halve the spread and the lopsidedness.
    💻 Developer: μ, σ (ddof 0), g₁, g₂ of x via skewness/excess_kurtosis; return {"mean": μ, "se": σ/√n,
    "skewness": g₁/√n, "excess_kurtosis": g₂/n}. O(len(x)).
    🔬 Technical: cumulants of a sum of i.i.d. terms add, κ_r(ΣXᵢ) = nκ_r, so κ_r(X̄) = κ_r/n^{r−1}; standardising
    gives γ₁(X̄) = γ₁/√n and γ₂(X̄) = γ₂/n. Exact for every n whenever the moments exist; the central limit theorem is
    the statement that all of them (r ≥ 3) vanish in the limit.

    Hand-derived: clt_moments([0, 0, 3], 2): the 9 equally likely pairs give means 0 (4 pairs), 1.5 (4) and 3 (1), so
    mean 1, variance 4/9·1 + 4/9·0.25 + 1/9·4 = 1 (se 1), third moment −4/9 + 0.5/9 + 8/9 = 0.5 (skewness 0.5),
    fourth 4/9 + 0.25/9 + 16/9 = 2.25 (excess kurtosis −0.75); g₁ = 0.70710678/√2 and g₂ = −1.5/2 agree.
    """
    x = np.asarray(x, float)
    sd = math.sqrt(variance(x, ddof=0))
    return {"mean": mean(x), "se": sd / math.sqrt(n), "skewness": skewness(x) / math.sqrt(n),
            "excess_kurtosis": excess_kurtosis(x) / n}


def berry_esseen(x, n: int, C: float = 0.4748) -> float:
    """Berry–Esseen bound: the largest possible gap, at any value, between the distribution of the standardised mean
    of n draws from x and the Normal curve.

    🗣️ Plain: a guarantee, worked out before any simulation, of how far the averages of n patients can sit from the
    bell curve at worst. Lopsided values with far-out patients make it large; it shrinks with the square root of n.
    💻 Developer: ρ = mean(|x − μ|³), σ³ = variance(x, ddof=0)^1.5; return C·ρ/(σ³·√n). O(len(x)).
    🔬 Technical: for i.i.d. Xᵢ with E|X − μ|³ = ρ < ∞, sup_z |P(√n(X̄ − μ)/σ ≤ z) − Φ(z)| ≤ C ρ/(σ³√n), with
    C ≤ 0.4748 (Shevtsova 2011). The n^{−1/2} rate cannot be improved in general: lattice (discrete) X attain it.

    Hand-derived: berry_esseen([−1, 1], 4) = 0.4748 × 1/(1 × 2) = 0.2374; berry_esseen([0, 0, 3], 1):
    ρ = (1 + 1 + 8)/3 = 10/3, σ³ = 2^1.5, so 0.4748 × 1.17851130 = 0.55955716.
    """
    x = np.asarray(x, float)
    d = x - x.mean()
    return float(C * np.mean(np.abs(d) ** 3) / np.mean(d ** 2) ** 1.5 / math.sqrt(n))


def clt_interval(x, y=None, level: float = 0.95) -> dict:
    """Normal-approximation (central limit theorem) interval for a mean, or for a difference of two means.

    🗣️ Plain: the average plus or minus about two standard errors. The standard error is the spread of single
    patients divided by the square root of how many there are, so the interval narrows as patients are added, and
    four times the patients halve its width. It is only as good as the bell-curve shape of the average.
    💻 Developer: one sample: est = mean(x), se = s/√n; two: est = mean(x) − mean(y), se = √(s_x²/n_x + s_y²/n_y)
    (s with ddof 1); z = Φ⁻¹((1 + level)/2); return {"est", "se", "lo", "hi"} = est ∓ z·se. O(n). If every value is
    equal, se = 0 and the interval has no width.
    🔬 Technical: by the CLT and Slutsky's lemma (X̄ − μ)/(s/√n) ⇒ N(0, 1), so P(lo ≤ μ ≤ hi) → level as n → ∞, for
    i.i.d. data with finite variance. At finite n, for non-lattice data, a one-sided bound errs in coverage at order
    n^{−1/2}, through the skewness, and the two-sided interval at order n^{−1}, through the squared skewness and the
    kurtosis (Hall 1992); for lattice data (a yes/no outcome) coverage swings with n at order n^{−1/2} (Brown, Cai and
    DasGupta 2001). Unlike welch_test it uses z, not Student's t.

    Hand-derived: clt_interval([1, 2, 3, 4]): est 2.5, s² = 5/3, se 0.64549722, z 1.95996398, interval
    2.5 ∓ 1.26515131 = (1.23484869, 3.76515131). clt_interval([1, 2, 3], [4, 5, 6]): est −3, se √(2/3) = 0.81649658,
    interval −3 ∓ 1.60030389 = (−4.60030389, −1.39969611).
    """
    from scipy.special import ndtri
    x = np.asarray(x, float)
    est, v = mean(x), variance(x) / len(x)
    if y is not None:
        y = np.asarray(y, float)
        est, v = est - mean(y), v + variance(y) / len(y)
    se, z = math.sqrt(v), float(ndtri((1 + level) / 2))
    return {"est": est, "se": se, "lo": est - z * se, "hi": est + z * se}


def median_se(density_at_median: float, n: int) -> float:
    """Large-sample standard error of the median of n values, from the height of their density curve at the median.

    🗣️ Plain: the middle patient's value wobbles from trial to trial by less when many patients crowd near the
    middle. It needs no average, so a few enormous values cannot drag it, which is why it settles where a mean
    cannot.
    💻 Developer: 1/(2·f(m)·√n); O(1). For a standard Normal f(0) = 1/√(2π); for a standard Cauchy f(0) = 1/π.
    🔬 Technical: for i.i.d. X with density f continuous and positive at the median m, √n(med − m) ⇒ N(0, 1/(4f(m)²))
    (Bahadur representation); no moment of X needs to exist.

    Hand-derived: median_se(1/π, 100) = π/20 = 0.15707963 (Cauchy); median_se(1/√(2π), 100) = √(π/2)/10 = 0.12533141,
    1.2533 times the Normal mean's standard error of 0.1.
    """
    return 1.0 / (2.0 * density_at_median * math.sqrt(n))


# ── A/B tests on a yes/no outcome: two proportions, power and sample size (02.06.01) ────────────────────────────────
def two_proportion_test(x_a, n_a, x_b, n_b, level: float = 0.95) -> dict:
    """Two-proportion z-test: do two arms' rates of a yes/no outcome differ? The gap, its interval and a two-sided p.

    🗣️ Plain: count, in each group, how many patients had the outcome (say, missed their appointment) and divide by the
    group's size. The test asks how many "usual wobbles" (standard errors) apart the two rates are, where the usual
    wobble is worked out as if both groups shared one rate. A small p says a gap this large would rarely turn up if the
    two groups really had the same rate; it does not say how large the true gap is: the interval does that.
    💻 Developer: p̂ = x/n per arm; pooled p̄ = (x_a + x_b)/(n_a + n_b); se0 = √(p̄(1 − p̄)(1/n_a + 1/n_b)); z = (p̂_a − p̂_b)/se0;
    p = 2Φ(−|z|) (scipy.special.ndtr). Interval: diff ± Φ⁻¹((1 + level)/2)·se with the unpooled
    se = √(p̂_a(1 − p̂_a)/n_a + p̂_b(1 − p̂_b)/n_b). Vectorised: counts may be arrays (one entry per simulated trial).
    When no patient in either arm has the outcome, se0 = 0 and the test returns z = 0, p = 1. Returns {"p_a", "p_b", "diff",
    "se0", "z", "p", "se", "lo", "hi"}; O(1) per trial.
    🔬 Technical: X_a ~ Bin(n_a, π_a), X_b ~ Bin(n_b, π_b), independent. Under H₀: π_a = π_b = π, (p̂_a − p̂_b)/se0 ⇒ N(0, 1) as
    n_a, n_b → ∞ (CLT and Slutsky), so P(p ≤ α) → α; z² is Pearson's χ² (no continuity correction) on the 2 × 2 table.
    The counts are whole numbers, so at finite n the true size is not exactly α and moves irregularly with n; with
    expected counts below about 5 the approximation is poor and an exact test (Fisher's, conditional on the margins)
    is the usual alternative. The interval is the Wald interval on the unpooled se, which under-covers when counts are
    small. Valid only when the units counted are independent: the units randomised, not repeated visits of one patient.

    Hand-derived: two_proportion_test(1, 5, 0, 5): diff 0.2, p̄ 0.1, se0 = √(0.1 × 0.9 × 0.4) = 0.18973666, z 1.05409255,
    p = 2Φ(−1.0541) = 0.29184055; se = √(0.2 × 0.8/5) = 0.17888544, interval 0.2 ∓ 1.95996398 × 0.17888544 =
    (−0.15060902, 0.55060902). two_proportion_test(30, 100, 20, 100): p̄ 0.25, se0 0.06123724, z 1.63299316, p 0.10247043.
    """
    from scipy.special import ndtr, ndtri
    x_a, n_a, x_b, n_b = (np.asarray(v, float) for v in (x_a, n_a, x_b, n_b))
    p_a, p_b = x_a / n_a, x_b / n_b
    pbar = (x_a + x_b) / (n_a + n_b)
    se0 = np.sqrt(pbar * (1 - pbar) * (1 / n_a + 1 / n_b))
    diff = p_a - p_b
    z = np.divide(diff, se0, out=np.zeros(np.broadcast(diff, se0).shape), where=se0 > 0)
    se = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    q = float(ndtri((1 + level) / 2))
    out = {"p_a": p_a, "p_b": p_b, "diff": diff, "se0": se0, "z": z, "p": 2 * ndtr(-np.abs(z)), "se": se,
           "lo": diff - q * se, "hi": diff + q * se}
    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in out.items()}


def power_two_proportions(p_a: float, p_b: float, n, alpha: float = 0.05):
    """Power of the two-sided two-proportion z-test with n patients in each arm: the chance it reaches p < alpha when
    the true rates are p_a and p_b.

    🗣️ Plain: before the test starts, how often a test of this size would detect a real difference of this size. With
    too few patients a real improvement is usually missed; power rises with the number of patients, and halving the
    difference to be detected needs about four times the patients for the same power.
    💻 Developer: z = Φ⁻¹(1 − alpha/2); s0 = √(2p̄(1 − p̄)), p̄ = (p_a + p_b)/2; s1 = √(p_a(1 − p_a) + p_b(1 − p_b));
    d = |p_a − p_b|·√n; power = Φ((d − z·s0)/s1) + Φ((−d − z·s0)/s1). Vectorised over n; O(len(n)).
    🔬 Technical: under H₁ the gap p̂_a − p̂_b ≈ N(δ, s1²/n) while the test rejects when |gap| > z·s0/√n (the null se at the
    pooled rate, taken at p̄ for equal arms); the two terms are the two rejection tails. A Normal approximation: at small
    n·p the lattice gives the true size and power swings around it. Equals alpha when p_a = p_b.

    Hand-derived: power_two_proportions(0.5, 0.3, 100): s0 = √0.48 = 0.69282032, s1 = √0.46 = 0.67823300, d = 2,
    Φ((2 − 1.95996398 × 0.69282032)/0.67823300) = Φ(0.94672) = 0.82810977 (the other tail adds 4e-7);
    power_two_proportions(0.1, 0.1, 100) = 0.05.
    """
    from scipy.special import ndtr, ndtri
    z = float(ndtri(1 - alpha / 2))
    pbar = (p_a + p_b) / 2
    s0, s1 = math.sqrt(2 * pbar * (1 - pbar)), math.sqrt(p_a * (1 - p_a) + p_b * (1 - p_b))
    d = abs(p_a - p_b) * np.sqrt(np.asarray(n, float))
    out = ndtr((d - z * s0) / s1) + ndtr((-d - z * s0) / s1)
    return float(out) if np.ndim(out) == 0 else out


def n_two_proportions(p_a: float, p_b: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Patients needed in each arm for the two-sided two-proportion z-test to have the given power against true rates
    p_a and p_b: the sample-size calculation done before an A/B test starts.

    🗣️ Plain: decide in advance the smallest difference worth finding, how often a useless change may be allowed to
    look like a win (alpha, usually one test in twenty) and how often a real difference of that size must be found
    (power, often eight in ten); the formula then gives the number of patients per group. Small differences in rare
    outcomes need very many patients.
    💻 Developer: n = ⌈(z_{1−α/2}·√(2p̄(1 − p̄)) + z_{power}·√(p_a(1 − p_a) + p_b(1 − p_b)))² / (p_a − p_b)²⌉, p̄ = (p_a + p_b)/2;
    O(1). The inverse of power_two_proportions, ignoring its far tail.
    🔬 Technical: solve z·s0 + z_β·s1 = |δ|√n for n (Fleiss, Levin and Paik 2003, without continuity correction): the
    gap's distribution under H₁, N(δ, s1²/n), puts mass `power` beyond the rejection point z·s0/√n. Requires p_a ≠ p_b.

    Hand-derived: n_two_proportions(0.5, 0.3): p̄ 0.4, (1.95996398 × 0.69282032 + 0.84162123 × 0.67823300)² / 0.04 =
    1.92871828² / 0.04 = 92.9988 → 93. n_two_proportions(0.1, 0.082) = ⌈4006.546⌉ = 4007.
    """
    from scipy.special import ndtri
    if p_a == p_b:
        raise ValueError("p_a and p_b must differ")
    za, zb = float(ndtri(1 - alpha / 2)), float(ndtri(power))
    pbar = (p_a + p_b) / 2
    s0, s1 = math.sqrt(2 * pbar * (1 - pbar)), math.sqrt(p_a * (1 - p_a) + p_b * (1 - p_b))
    return int(math.ceil((za * s0 + zb * s1) ** 2 / (p_a - p_b) ** 2))


def design_effect(m, icc: float) -> float:
    """Design effect of counting every visit when whole patients (clusters) are randomised: the factor by which the
    variance of a rate exceeds the variance a test that treats every visit as independent assumes.

    🗣️ Plain: a patient who missed one appointment is more likely to miss the next. Counting each of their appointments
    as a separate patient pretends to more information than there is, so the usual wobble is underestimated. The
    design effect says by how much: the true wobble is √(design effect) times the one the simple test uses.
    💻 Developer: m = visits per patient (array), icc = within-patient correlation of the yes/no outcome;
    return 1 + (Σm²/Σm − 1)·icc. O(len(m)). Σm²/Σm is the visit-weighted mean visits per patient: a visit's patient
    is, on average, a frequent attender.
    🔬 Technical: with patient i's chance πᵢ i.i.d. (mean p, variance V) and yᵢ | πᵢ ~ Bin(mᵢ, πᵢ),
    Var yᵢ = mᵢp(1 − p) + mᵢ(mᵢ − 1)V, so Var Σyᵢ = p(1 − p)Σmᵢ·[1 + (Σmᵢ²/Σmᵢ − 1)·icc], icc = V/(p(1 − p)),
    conditional on the mᵢ (Kish 1965; Donner and Klar 2000). For πᵢ ~ Beta(a, b), icc = 1/(a + b + 1). The binomial
    test's se is too small by √deff, so its size is about 2Φ(−z_{α/2}/√deff) rather than α.

    Hand-derived: design_effect([1, 1, 4], 0.2): Σm = 6, Σm² = 18, 1 + (3 − 1) × 0.2 = 1.4; design_effect([1, 1, 1], 0.5) = 1.
    """
    m = np.asarray(m, float)
    return float(1 + ((m ** 2).sum() / m.sum() - 1) * icc)


# ── resampling: bootstrap, permutation and jackknife for any statistic (02.07.01) ──────────────────────────────────
def _resample_stat(x, stat, n_boot: int, rng, chunk: int) -> np.ndarray:
    """stat of n_boot resamples of x, drawn with replacement in blocks of at most `chunk` indices."""
    n, out = len(x), np.empty(n_boot)
    rows = max(1, chunk // max(n, 1))
    for s in range(0, n_boot, rows):
        k = min(rows, n_boot - s)
        out[s:s + k] = stat(x[rng.integers(0, n, (k, n))], axis=1)
    return out


def bootstrap_distribution(x, y=None, stat=np.median, n_boot: int = 2000, level: float = 0.95, seed: int = 42,
                           chunk: int = 2_000_000) -> dict:
    """Bootstrap distribution of a statistic of one sample, or of the gap stat(x) − stat(y) between two samples, with
    its standard error and percentile interval.

    🗣️ Plain: the trial's patients stand in for every patient like them. Make up a new trial of the same size from
    them by picking patients at random and putting each back after picking, so some are picked twice and some not at
    all; work the statistic out again; repeat a few thousand times. How widely those answers spread is how much the
    statistic would wobble from one trial to the next, and the middle 95% of them is the interval. With two groups,
    each group is re-drawn from its own patients, so each keeps its size.
    💻 Developer: rng = default_rng(seed); reps = stat(x[rng.integers(0, n_x, (n_boot, n_x))], axis=1), minus the same for
    y when given (drawn in blocks of at most `chunk` indices); est = stat(x) [− stat(y)]; se = SD(reps, ddof 1);
    lo, hi = the (1 − level)/2 and (1 + level)/2 quantiles of reps (linear, numpy's default). `stat` must accept
    axis=1 (np.median, np.mean). Returns {"est", "se", "lo", "hi", "reps"}. O(n_boot·n) time, O(n_boot + chunk) memory.
    🔬 Technical: Efron (1979). θ̂* = θ(F̂*), F̂* the empirical distribution of n i.i.d. draws from F̂_n (each sample from
    its own F̂ when there are two: a stratified bootstrap); the law of θ̂* − θ̂ given the data stands in for that of
    θ̂ − θ. The percentile interval is [G*⁻¹((1 − level)/2), G*⁻¹((1 + level)/2)], G* the law of θ̂*. For the sample
    median it is consistent when F has a positive density at the median (Bickel and Freedman 1981), but G* is a
    lattice on the order statistics and the bootstrap variance converges slowly, with relative error of order n^{−1/4}
    (Hall and Martin 1988). It fails for the sample maximum.

    Hand-derived: bootstrap_distribution([5, 5, 5, 5]): every resample is identical, est 5, se 0, interval (5, 5).
    bootstrap_distribution([0, 1]): a resample is (0, 0), (0, 1), (1, 0) or (1, 1), median 0, 0.5, 0.5 or 1, so the
    replicates have mean 0.5 and SD √0.125 = 0.35355339 (each within 0.01 over 40,000 replicates) and the interval
    is (0, 1). bootstrap_distribution([3, 3], [1, 1]): every replicate gap is 2, se 0.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    reps, est = _resample_stat(x, stat, n_boot, rng, chunk), float(stat(x))
    if y is not None:
        y = np.asarray(y, float)
        reps, est = reps - _resample_stat(y, stat, n_boot, rng, chunk), est - float(stat(y))
    lo, hi = np.quantile(reps, [(1 - level) / 2, (1 + level) / 2])
    return {"est": est, "se": float(reps.std(ddof=1)), "lo": float(lo), "hi": float(hi), "reps": reps}


def permutation_distribution(a, b, stat=np.median, n_perm: int = 10000, seed: int = 42) -> dict:
    """Permutation (re-randomisation) test of the gap stat(a) − stat(b) between two groups, for any statistic: the
    gap's distribution when the group labels are shuffled, and the two-sided p-value.

    🗣️ Plain: if the treatment did nothing, each patient would have had the same stay whichever group the coin put
    them in, so the labels are arbitrary. Keep every patient's stay, deal the labels out again at random, and work out
    the gap again; do it thousands of times. The p-value is the share of re-dealt labels that give a gap at least as
    large, either way, as the one seen: how often chance alone would produce it.
    💻 Developer: obs = stat(a) − stat(b); pool = a ++ b. If C(n, n_a) ≤ n_perm, every split is enumerated (exact) and
    p = share(|null| ≥ |obs|); else n_perm random relabellings (argsort of uniforms) and
    p = (1 + #{|null| ≥ |obs|})/(1 + n_perm), never 0. `stat` must accept axis=1. Returns {"obs", "null", "p", "exact"}.
    O(n_perm·n) time and memory.
    🔬 Technical: Fisher (1935), Pitman (1937). Under H₀: the labels are exchangeable (F_a = F_b, or the sharp null that
    treatment changes no patient's outcome, which randomisation makes exact), the permutation law of T is its exact
    null law, so P(p ≤ α) ≤ α for every α. The Monte Carlo p with the +1 keeps that guarantee (Phipson and Smyth
    2010). It tests F_a = F_b, not equal medians: with different shapes and equal medians the size is not controlled
    (Romano 1990).

    Hand-derived: permutation_distribution([1, 2], [3, 4], stat=np.mean): obs −2; the six splits give gaps −2, −1, 0,
    0, 1, 2; two reach |2|, p = 1/3 (as permutation_test). permutation_distribution(range(10), range(10, 20),
    n_perm=99): no random relabelling reaches the observed median gap −10, so p = (1 + 0)/(1 + 99) = 0.01.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    pool, na = np.concatenate([a, b]), len(a)
    obs = float(stat(a) - stat(b))
    exact = math.comb(len(pool), na) <= n_perm
    if exact:
        idx = np.array(list(itertools.combinations(range(len(pool)), na)))
        rest = np.array([np.setdiff1d(np.arange(len(pool)), i) for i in idx])
    else:
        order = np.random.default_rng(seed).random((n_perm, len(pool))).argsort(axis=1)
        idx, rest = order[:, :na], order[:, na:]
    null = stat(pool[idx], axis=1) - stat(pool[rest], axis=1)
    hits = int(np.sum(np.abs(null) >= abs(obs) - 1e-12))
    p = hits / len(null) if exact else (1 + hits) / (1 + n_perm)
    return {"obs": obs, "null": null, "p": float(p), "exact": exact}


def jackknife(x, stat=np.median) -> dict:
    """Jackknife: leave each patient out in turn, recompute the statistic, and read its bias and standard error from
    how much the answers move.

    🗣️ Plain: take one patient out, work the statistic out on the rest, put them back, and do the same for every
    patient. If no single patient moves the answer much, the statistic is steady. For an average every patient moves
    it a little; for a median only the patients in the middle of the line can move it at all.
    💻 Developer: loo[i] = stat(x without x[i]) for i = 1..n, via an (n, n − 1) index array and stat(..., axis=1);
    bias = (n − 1)(mean(loo) − stat(x)); se = √((n − 1)/n · Σ(loo − mean(loo))²), exactly 0 when every loo value is
    equal (no floating-point residue). `stat` must accept axis=1. Returns {"est", "loo", "bias", "se"}. O(n²) time
    and memory.
    🔬 Technical: Quenouille (1949) for bias, Tukey (1958) for variance: v_J = (n − 1)/n Σ(θ̂₍ᵢ₎ − θ̂₍·₎)². For the mean
    v_J = s²/n exactly; for smooth functions of means it is consistent. For the sample median it is not: with n = 2m
    the leave-one-out medians take only the two middle values, so se_J = √(n − 1)·(x₍ₘ₊₁₎ − x₍ₘ₎)/2, and
    n·v_J·4f(θ)² ⇒ (χ²₂/2)² (Efron 1982): se_J divided by the true standard error tends to an Exp(1) variable.

    Hand-derived: jackknife([1, 2, 3, 4], np.mean): loo 3, 8/3, 7/3, 2; se = √(3/4 × 5/9) = 0.64549722 = s/√n; bias 0.
    jackknife([1, 2, 3, 4]): loo medians 3, 3, 2, 2; se = √(3/4 × 1) = 0.8660254 = √3 × (3 − 2)/2; bias 0.
    jackknife([1, 2, 2, 4]): every loo median is 2, se 0.
    """
    x = np.asarray(x, float)
    n = len(x)
    keep = np.arange(n)[None, :].repeat(n, 0)[~np.eye(n, dtype=bool)].reshape(n, n - 1)
    loo, est = stat(x[keep], axis=1), float(stat(x))
    spread = 0.0 if np.ptp(loo) == 0 else (n - 1) / n * float(((loo - loo.mean()) ** 2).sum())  # identical loo: se exactly 0
    return {"est": est, "loo": loo, "bias": float((n - 1) * (loo.mean() - est)), "se": math.sqrt(spread)}


def lognormal_median_interval(x, y=None, level: float = 0.95) -> dict:
    """Parametric interval for a median under a log-normal model, or for the gap between two groups' medians.

    🗣️ Plain: assume stays follow one particular lopsided curve, the log-normal, which is a bell curve once each stay
    is replaced by its logarithm. The curve's middle is then the exponential of the average log-stay, and its wobble
    follows from the spread of the log-stays. If the curve is right this uses every patient's stay, not just the
    middle ones, and gives a narrower interval; if it is wrong, the interval can sit in the wrong place.
    💻 Developer: l = log(x); m = exp(mean(l)); se = m·SD(l, ddof 1)/√n (delta method); for two groups est = m_x − m_y,
    se = √(se_x² + se_y²); z = Φ⁻¹((1 + level)/2); returns {"est", "se", "lo", "hi"} = est ∓ z·se. O(n). Values must
    be positive.
    🔬 Technical: if log X ~ N(μ, σ²), the median is e^μ and its maximum-likelihood estimate e^{μ̂}, μ̂ the mean
    log; by the delta method Var e^{μ̂} ≈ e^{2μ}σ²/n. The sample median's asymptotic variance under the same model is
    (π/2)e^{2μ}σ²/n, so when the model holds this interval is √(2/π) = 0.798 times as wide. When it does not, e^{μ̂}
    estimates e^{E log X}, which need not be the median.

    Hand-derived: lognormal_median_interval([1, e², e⁴]): logs 0, 2, 4, mean 2, SD 2; est e² = 7.3890561,
    se = 7.3890561 × 2/√3 = 8.53214706, interval −9.33364484 to 24.11175704. lognormal_median_interval([e, e], [1, 1]):
    est e − 1 = 1.71828183, se 0.
    """
    from scipy.special import ndtri

    def one(v):
        lv = np.log(np.asarray(v, float))
        m = math.exp(lv.mean())
        return m, m * math.sqrt(variance(lv)) / math.sqrt(len(lv))
    est, se = one(x)
    if y is not None:
        my, sy = one(y)
        est, se = est - my, math.sqrt(se ** 2 + sy ** 2)
    z = float(ndtri((1 + level) / 2))
    return {"est": est, "se": se, "lo": est - z * se, "hi": est + z * se}


# ── maximum likelihood in practice: formula, Newton, curvature, wrong family (02.08.01) ──────────────────────────────
def poisson_loglik(lam, counts):
    """Poisson log-likelihood of a rate, given counts: how well each guessed rate explains the counts seen.

    🗣️ Plain: guess an average number of cases per session; this scores how likely that guess makes the counts the
    clinic actually saw. The guess with the highest score is the maximum-likelihood rate. Scores are on a log scale, so
    they are negative and only differences between guesses matter.
    💻 Developer: S·ln λ − m·λ − Σ ln kⱼ!, S = Σkⱼ, m = len(counts); vectorised over λ; O(m + len(λ)). Returns nan for
    λ < 0 (no such rate) and −inf at λ = 0 when S > 0.
    🔬 Technical: ℓ(λ) = Σⱼ [kⱼ ln λ − λ − ln kⱼ!] for kⱼ i.i.d. Poisson(λ); strictly concave on λ > 0 when S > 0,
    with score U(λ) = S/λ − m and observed information J(λ) = S/λ².

    Hand-derived: poisson_loglik(2, [1, 3]) = 4 ln 2 − 4 − ln 6 = −3.01917075.
    """
    from scipy.special import gammaln
    k = np.asarray(counts, float)
    lam = np.asarray(lam, float)
    S, m = k.sum(), len(k)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(lam < 0, np.nan, S * np.log(np.where(lam < 0, 1.0, lam)) - m * lam) - gammaln(k + 1).sum()
    out = np.where((lam == 0) & (S == 0), -gammaln(k + 1).sum(), out)
    return out if out.ndim else float(out)


def mle_poisson(counts) -> dict:
    """Maximum-likelihood rate of a Poisson count, and its standard error, by formula.

    🗣️ Plain: the best single guess of the average number of cases per session is simply the average seen. Its
    standard error says how far that guess would typically move between clinics of the same size, if the counts really
    follow the Poisson shape (independent arrivals at one steady rate).
    💻 Developer: λ̂ = mean(counts); se = √(λ̂/m); returns {"lam", "se", "m"}; O(m).
    🔬 Technical: U(λ̂) = 0 gives λ̂ = S/m; J(λ̂) = S/λ̂² = m/λ̂, so se = J(λ̂)^(−1/2) = √(λ̂/m). The se is model-based:
    if the counts follow another law with mean λ, λ̂ still estimates λ but Var λ̂ = Var(K)/m.

    Hand-derived: mle_poisson([1, 3]) = {lam 2, se 1, m 2}; mle_poisson([2, 4, 6]): lam 4, se √(4/3) = 1.15470054.
    """
    k = np.asarray(counts, float)
    lam = float(k.mean())
    return {"lam": lam, "se": math.sqrt(lam / len(k)), "m": len(k)}


def newton_mle(loglik, theta0: float, h: float = 1e-4, tol: float = 1e-10, max_iter: int = 100) -> dict:
    """Maximum-likelihood estimate of one parameter found numerically: Newton's method on the log-likelihood, its slope
    and bend taken by finite differences, so no formula is needed.

    🗣️ Plain: when there is no formula for the top of the likelihood hill, stand somewhere, feel how steep the ground is
    and how it bends, and jump to where the top would be if the hill were a perfect dome. Repeat until the jumps are
    tiny. How sharply the top bends gives the standard error: a sharp peak means a sure estimate.
    💻 Developer: repeat: g = (ℓ(θ+h) − ℓ(θ−h))/2h; c = (ℓ(θ+h) − 2ℓ(θ) + ℓ(θ−h))/h²; θ ← θ − g/c; stop when
    |g/c| < tol·(1 + |θ|) (converged) or at max_iter, or with converged False as soon as ℓ is not finite or c ≥ 0.
    Returns {"theta", "se" = 1/√(−c), "n_iter", "converged", "path"}; 3 calls to ℓ per step, O(max_iter) memory.
    🔬 Technical: θₜ₊₁ = θₜ + U(θₜ)/J(θₜ), U and J replaced by central differences with error O(h²). Convergence is
    locally quadratic when J(θ̂) > 0 and ℓ is three times differentiable; there is no global guarantee, and from a poor
    start an iterate can leave the parameter space. se = J(θ̂)^(−1/2), the model-based standard error.

    Hand-derived: ℓ(θ) = −(θ − 3)²: from θ₀ = 0, g = 6, c = −2, θ₁ = 3 (to rounding in c), after which the steps are
    rounding-sized; se = 1/√2 = 0.70710678.
    """
    theta, path, c = float(theta0), [float(theta0)], float("nan")
    for _ in range(max_iter):
        lo, mid, hi = loglik(theta - h), loglik(theta), loglik(theta + h)
        if not np.isfinite([lo, mid, hi]).all():
            return {"theta": theta, "se": float("nan"), "n_iter": len(path) - 1, "converged": False, "path": path}
        g, c = (hi - lo) / (2 * h), (hi - 2 * mid + lo) / h ** 2
        if not c < 0:
            return {"theta": theta, "se": float("nan"), "n_iter": len(path) - 1, "converged": False, "path": path}
        step = -g / c
        theta += step
        path.append(theta)
        if abs(step) < tol * (1 + abs(theta)):
            return {"theta": theta, "se": 1 / math.sqrt(-c), "n_iter": len(path) - 1, "converged": True, "path": path}
    return {"theta": theta, "se": 1 / math.sqrt(-c), "n_iter": len(path) - 1, "converged": False, "path": path}


def logistic_overlap(x, y) -> bool:
    """Whether a one-marker logistic risk score has a finite maximum-likelihood fit: both groups present and their
    readings overlapping.

    🗣️ Plain: if every patient with the disease reads higher than every patient without it, or no patient has the
    disease at all, the likelihood keeps rising as the score gets steeper, so there is no best score and the fit heads
    for "certain" for every patient. A finite fit needs the two groups' readings to overlap.
    💻 Developer: x1, x0 = x[y == 1], x[y == 0]; both non-empty and x1.min() < x0.max() and x0.min() < x1.max(); O(n).
    🔬 Technical: with aᵢ = (1, xᵢ) the data are completely or quasi-completely separated iff some β ≠ 0 has aᵢᵀβ ≥ 0
    for every yᵢ = 1 and ≤ 0 for every yᵢ = 0; with one marker that is a class empty, min x₁ ≥ max x₀, or
    max x₁ ≤ min x₀. Otherwise the maximum-likelihood estimate is finite and unique (Albert and Anderson 1984).

    Hand-derived: logistic_overlap([0, 1, 2, 3], [0, 0, 1, 1]) = False (both cases above both non-cases);
    logistic_overlap([0, 2, 1, 3], [0, 0, 1, 1]) = True (the case at 1 reads below the non-case at 2);
    logistic_overlap([0, 1], [0, 0]) = False (no case).
    """
    x, y = np.asarray(x, float), np.asarray(y)
    x1, x0 = x[y == 1], x[y == 0]
    return bool(len(x1) and len(x0) and x1.min() < x0.max() and x0.min() < x1.max())


def logistic_newton(X, y, tol: float = 1e-10, max_iter: int = 100) -> dict:
    """Logistic risk score fitted by maximum likelihood with Newton's method (iteratively reweighted least squares), with
    standard errors from the curvature of the log-likelihood at its peak.

    🗣️ Plain: the risk score turns a marker reading into a chance of disease. Its two weights are the values under
    which the patients' actual outcomes were most likely; there is no formula for them, so the computer climbs to them
    in a few Newton jumps. How sharply the likelihood bends at the top says how sure each weight, and each patient's
    predicted risk, is.
    💻 Developer: A = [1 | X]; β = 0; repeat: p = σ(Aβ); g = Aᵀ(y − p); H = Aᵀ diag(p(1 − p)) A; step = H⁻¹g; β += step
    until max|step| < tol (converged) or max_iter; converged False also if H is singular or β is not finite (separated
    data: β grows without limit). Returns {"beta", "cov" = H⁻¹, "se", "n_iter", "converged", "loglik"}; O(n·d²) per step.
    🔬 Technical: ℓ(β) = Σ yᵢaᵢᵀβ − ln(1 + e^{aᵢᵀβ}); U = Aᵀ(y − p), J = AᵀWA, W = diag(p(1 − p)). ℓ is concave, so a
    finite maximiser is unique when it exists, and it exists iff the classes are not separated (Albert and Anderson
    1984). cov = J(β̂)⁻¹; se = √diag(cov), model-based.

    Hand-derived: x = [0,0,0,0,1,1,1,1], y = [0,0,0,1,0,1,1,1]: β̂ = [−ln 3, 2 ln 3]; every W = 3/16, so
    J = [[1.5, 0.75], [0.75, 0.75]], J⁻¹ = [[4/3, −4/3], [−4/3, 8/3]], se = [1.15470054, 1.63299316].
    """
    from .classification import sigmoid
    X = np.asarray(X, float)
    A = np.column_stack([np.ones(len(X)), X])
    y = np.asarray(y, float)
    beta, H, ok, it = np.zeros(A.shape[1]), None, False, 0
    for it in range(1, max_iter + 1):
        p = sigmoid(A @ beta)
        H = A.T @ (A * (p * (1 - p))[:, None])
        try:
            step = np.linalg.solve(H, A.T @ (y - p))
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(step).all():
            break
        beta = beta + step
        if np.abs(step).max() < tol:
            ok = True
            break
    p = sigmoid(A @ beta)
    H = A.T @ (A * (p * (1 - p))[:, None])
    with np.errstate(all="ignore"):
        try:
            cov = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            cov = np.full(H.shape, np.nan)
        ll = float(np.sum(y * (A @ beta) - np.logaddexp(0, A @ beta)))
    return {"beta": beta, "cov": cov, "se": np.sqrt(np.abs(np.diag(cov))), "n_iter": it, "converged": ok, "loglik": ll}


def logistic_risk_interval(x0, beta, cov, level: float = 0.95):
    """A one-marker risk score's predicted chance of disease at a reading x0, with its interval from the fit's curvature.

    🗣️ Plain: the score's chance of disease for one patient, and a range for that chance reflecting how sure the fit
    is. The range is built on the log-odds scale and then turned into chances, so it never leaves 0 to 1.
    💻 Developer: a = [1, x0]; η = a·β; s = √(aᵀ cov a); z = Φ⁻¹((1 + level)/2); returns (σ(η), σ(η − z·s), σ(η + z·s));
    vectorised over x0; O(len(x0)).
    🔬 Technical: delta method on the linear predictor: Var(aᵀβ̂) ≈ aᵀJ(β̂)⁻¹a; the interval for p = σ(η) is
    σ(η̂ ± z·se(η̂)), the image under the monotone σ of a Wald interval for η.

    Hand-derived: beta = [−ln 3, 2 ln 3], cov = [[4/3, −4/3], [−4/3, 8/3]]: at x0 = 1, η = ln 3, s² = 4/3 − 8/3 + 8/3 =
    4/3, risk 0.75, interval (σ(ln 3 − 1.959964·1.15470054), σ(ln 3 + 1.959964·1.15470054)) = (0.23783984, 0.96648860).
    """
    from scipy.special import ndtri

    from .classification import sigmoid
    x0 = np.asarray(x0, float)
    beta, cov = np.asarray(beta, float), np.asarray(cov, float)
    eta = beta[0] + beta[1] * x0
    s = np.sqrt(cov[0, 0] + 2 * x0 * cov[0, 1] + x0 ** 2 * cov[1, 1])
    z = float(ndtri((1 + level) / 2))
    return sigmoid(eta), sigmoid(eta - z * s), sigmoid(eta + z * s)


def best_gaussian(weights, means, sds) -> tuple[float, float]:
    """The Normal curve that maximum likelihood settles on when the data are really a mixture of Normal curves: the
    one with the mixture's own mean and SD.

    🗣️ Plain: fit one bell curve to a population that is really two groups, most well and a few ill with higher
    readings, and with enough patients it lands on the bell curve with the population's average and spread. It is the
    closest bell curve, not a true one, and its tails are where it goes wrong.
    💻 Developer: m = Σwⱼμⱼ; v = Σwⱼ(σⱼ² + μⱼ²) − m²; returns (m, √v); O(k).
    🔬 Technical: for any density g with finite variance, argmin over (μ, σ) of KL(g ‖ N(μ, σ²)) is (E_g X, SD_g X),
    since E_g[−ln φ_{μ,σ}(X)] = ½ ln 2πσ² + E_g(X − μ)²/(2σ²). The Normal MLE converges to it (White 1982).

    Hand-derived: best_gaussian([0.5, 0.5], [0, 2], [1, 1]) = (1, √2) = (1, 1.41421356);
    best_gaussian([0.85, 0.15], [0, 1.6], [1, 1]) = (0.24, √1.3264) = (0.24, 1.1516944).
    """
    w, mu, sd = (np.asarray(a, float) for a in (weights, means, sds))
    m = float((w * mu).sum())
    return m, math.sqrt(float((w * (sd ** 2 + mu ** 2)).sum()) - m ** 2)


def gaussian_mixture(x, weights, means, sds):
    """Density and upper-tail share of a mixture of Normal curves at x.

    🗣️ Plain: when a population is a few groups, each with its own bell curve, how crowded the readings are at x and
    the share reading above x: each group's value, weighted by the group's size.
    💻 Developer: pdf = Σwⱼ φ((x − μⱼ)/σⱼ)/σⱼ; sf = Σwⱼ(1 − Φ((x − μⱼ)/σⱼ)); returns (pdf, sf); vectorised over x;
    O(len(x)·k).
    🔬 Technical: f(x) = Σⱼ wⱼ φ_{μⱼ,σⱼ}(x), S(x) = Σⱼ wⱼ Φ̄((x − μⱼ)/σⱼ), with Σwⱼ = 1.

    Hand-derived: gaussian_mixture(0, [0.5, 0.5], [0, 2], [1, 1]): sf = ½·½ + ½·Φ(2) = 0.73862493;
    pdf = ½(φ(0) + φ(2)) = ½(0.39894228 + 0.05399097) = 0.22646663.
    """
    from scipy.special import ndtr
    x = np.asarray(x, float)[..., None]
    w, mu, sd = (np.asarray(a, float) for a in (weights, means, sds))
    z = (x - mu) / sd
    pdf = (w * np.exp(-0.5 * z ** 2) / (sd * math.sqrt(2 * math.pi))).sum(-1)
    sf = (w * ndtr(-z)).sum(-1)
    return (pdf, sf) if pdf.ndim else (float(pdf), float(sf))


# ── a Normal prior meets a trial's estimate (02.09.01) ─────────────────────────────────────────────────────────────
def normal_posterior(est, se, prior_mean=0.0, prior_sd=math.inf, level: float = 0.95, below: float = 0.0) -> dict:
    """Posterior of an effect when a Normal prior meets a trial's estimate and standard error (the conjugate update).

    🗣️ Plain: before the trial there is a belief about the drug's effect, a best guess and how sure (the prior). The
    trial gives its own best guess and how sure (the estimate and its standard error). The answer after both (the
    posterior) sits between the two guesses, closer to whichever is surer, and is surer than either. With no prior
    belief at all the answer is the trial's own, and its credible interval is the usual estimate ± 1.96 standard errors.
    💻 Developer: w = 1/(1 + se²/prior_sd²) (the data's share); mean = prior_mean + w·(est − prior_mean);
    sd = √(w)·se; (lo, hi) = mean ∓ Φ⁻¹((1 + level)/2)·sd; p_below = Φ((below − mean)/sd). prior_sd = inf is a flat
    prior (w = 1). Vectorised over arrays of est, se and the prior; O(1) per estimate. Returns
    {"mean", "sd", "lo", "hi", "p_below", "weight"}.
    🔬 Technical: with θ ~ N(m₀, s₀²) and θ̂ | θ ~ N(θ, se²), se treated as known, θ | θ̂ ~ N(m₁, s₁²), precisions adding:
    1/s₁² = 1/s₀² + 1/se², m₁ = s₁²(m₀/s₀² + θ̂/se²). Equal-tailed credible interval m₁ ∓ z·s₁. With s₀ → ∞ it is the
    Wald interval θ̂ ∓ z·se, and P(θ ≥ 0 | θ̂) = Φ(θ̂/se) is the one-sided z p-value for H₀: θ ≥ 0 against θ < 0, so
    p_below (below = 0) is 1 − p.

    Hand-derived: normal_posterior(−0.5, 0.5, 0, 0.5): w = 0.5, mean −0.25, sd √0.125 = 0.35355339,
    interval (−0.94295191, 0.44295191), p_below = Φ(0.70710678) = 0.76024994. Flat: normal_posterior(−0.5, 0.5) gives
    mean −0.5, sd 0.5, interval (−1.47998199, 0.47998199), p_below Φ(1) = 0.84134475. normal_posterior(0.1, 0.4, −0.3,
    0.2): w = 6.25/31.25 = 0.2, mean −0.22, sd 1/√31.25 = 0.17888544, p_below 0.89062100.
    """
    from scipy.special import ndtr, ndtri
    est, se = np.asarray(est, float), np.asarray(se, float)
    m0, s0 = np.asarray(prior_mean, float), np.asarray(prior_sd, float)
    w = 1 / (1 + se ** 2 / s0 ** 2)                                    # s0 = inf gives w = 1: a flat prior
    mean, sd = m0 * (1 - w) + w * est, np.sqrt(w) * se
    z = float(ndtri((1 + level) / 2))
    out = {"mean": mean, "sd": sd, "lo": mean - z * sd, "hi": mean + z * sd, "p_below": ndtr((below - mean) / sd), "weight": w}
    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in out.items()}


def prior_patients(prior_sd, sd: float):
    """How many patients a Normal prior on a difference in means is worth, in a trial split equally between two arms.

    🗣️ Plain: a prior belief can be counted in patients: a trial of this many patients would give an estimate exactly
    as sure as the prior is. A prior worth 40 patients outweighs a 10-patient trial four to one, and is a fifth of the
    weight of a 200-patient trial.
    💻 Developer: n₀ = 4·sd²/prior_sd², sd the outcome's SD within an arm; vectorised over prior_sd; O(1).
    🔬 Technical: with n patients split equally, the difference in means has variance σ²(2/n + 2/n) = 4σ²/n; setting it to
    s₀² gives n₀ = 4σ²/s₀². The posterior weight on the data is then n/(n + n₀) (normal_posterior's w).

    Hand-derived: prior_patients(0.5, 1.0) = 4·1/0.25 = 16; prior_patients(1.0, 1.0) = 4.
    """
    n0 = 4 * sd ** 2 / np.asarray(prior_sd, float) ** 2
    return float(n0) if np.ndim(n0) == 0 else n0


# ── effect sizes: practical against statistical significance (02.10.01) ─────────────────────────────────────────────
def d_interval(d, n_a, n_b, level: float = 0.95) -> dict:
    """Standard error and confidence interval for Cohen's d, the standardised difference between two groups' means.

    🗣️ Plain: d says how big a difference is in units of the usual spread between patients; this says how sure that
    number is. The range narrows as patients are added, while d itself does not drift towards zero or away from it.
    💻 Developer: se = √((n_a + n_b)/(n_a·n_b) + d²/(2(n_a + n_b))); (lo, hi) = d ∓ Φ⁻¹((1 + level)/2)·se. Vectorised
    over d, n_a, n_b; O(1) per estimate. Returns {"d", "se", "lo", "hi"}.
    🔬 Technical: for Normal data with equal variances, d = (x̄_a − x̄_b)/s_p is asymptotically N(δ, se²) with the
    large-sample variance (n_a + n_b)/(n_a n_b) + δ²/(2(n_a + n_b)) (Hedges and Olkin 1985), d plugged in for δ.
    The first term is the variance of the mean difference in SD units; the second is the extra from estimating s_p.
    A Wald interval: approximate at small n, where d is also biased away from 0 by about 3/(4(n_a + n_b) − 9) of itself.

    Hand-derived: d_interval(0.5, 50, 50): se² = 100/2500 + 0.25/200 = 0.04125, se 0.20310096, interval
    0.5 ∓ 1.95996398 × 0.20310096 = (0.10192943, 0.89807057).
    """
    from scipy.special import ndtri
    d, n_a, n_b = (np.asarray(v, float) for v in (d, n_a, n_b))
    se = np.sqrt((n_a + n_b) / (n_a * n_b) + d ** 2 / (2 * (n_a + n_b)))
    z = float(ndtri((1 + level) / 2))
    out = {"d": d, "se": se, "lo": d - z * se, "hi": d + z * se}
    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in out.items()}


def nnt(x_t, n_t, x_c, n_c, level: float = 0.95) -> dict:
    """Number needed to treat, counted: how many patients must be given the treatment for one more good outcome than
    the comparison would give, with its confidence interval.

    🗣️ Plain: if 60 in 100 treated patients do well against 40 in 100 untreated, treating 100 patients buys 20 extra
    good outcomes, one for every 5 treated: the NNT is 5. Smaller is better. When the range of plausible differences
    includes zero, the NNT's range runs out to "treat forever for one more" (infinity) and back from the harm side.
    💻 Developer: arr = x_t/n_t − x_c/n_c (the absolute difference in the good-outcome rate) and its Wald interval
    (lo, hi) from two_proportion_test; nnt = 1/arr; nnt_lo = 1/hi, nnt_hi = 1/lo. If lo ≤ 0 ≤ hi, nnt_hi is ≤ 0 or
    infinite: the interval is "nnt_lo to ∞ to a number needed to harm of |nnt_hi|" (Altman 1998). Vectorised; O(1).
    Returns {"arr", "lo", "hi", "nnt", "nnt_lo", "nnt_hi", "crosses"}.
    🔬 Technical: NNT = 1/(π_t − π_c) for good-outcome probabilities π (Laupacis, Sackett and Roberts 1988). The
    interval is the reciprocal of the unpooled Wald interval for π_t − π_c; the map is monotone only on one side of 0,
    so an interval for the difference that contains 0 maps to two disjoint rays. NNT depends on the outcome chosen
    and on π_c, the comparison group's rate, not only on the treatment.

    Hand-derived: nnt(3, 5, 2, 5): arr 0.6 − 0.4 = 0.2, nnt 5; se √(0.24/5 + 0.24/5) = 0.30983867, interval
    0.2 ∓ 0.60727263 = (−0.40727263, 0.80727263), nnt_lo 1.23873889, nnt_hi −2.45535773 (harm side), crosses.
    nnt(60, 100, 40, 100): se 0.06928203, interval (0.06420971, 0.33579029), NNT 5 (2.97804920 to 15.57396802).
    """
    r = two_proportion_test(x_t, n_t, x_c, n_c, level)
    arr, lo, hi = (np.asarray(r[k], float) for k in ("diff", "lo", "hi"))
    with np.errstate(divide="ignore"):
        out = {"arr": arr, "lo": lo, "hi": hi, "nnt": 1 / arr, "nnt_lo": 1 / hi, "nnt_hi": 1 / lo, "crosses": (lo <= 0) & (hi >= 0)}
    return {k: (v.item() if np.ndim(v) == 0 else v) for k, v in out.items()}


def nnt_from_d(d, cer):
    """Number needed to treat implied by a standardised difference d, for a good outcome with comparison-group rate cer,
    if the outcome is Normal with equal spread in both groups.

    🗣️ Plain: shift a bell curve of patients' scores by d spreads and count how many more patients now land on the good
    side of a fixed line. The same d buys more extra good outcomes when the line sits in the crowded middle of the curve
    than out in its tail, so one d gives different NNTs for different outcomes and different untreated rates.
    💻 Developer: eer = Φ(Φ⁻¹(cer) + d); return 1/(eer − cer). d > 0 means the treatment raises the chance of the good
    outcome. Vectorised over d and cer; O(1).
    🔬 Technical: with Y_c ~ N(μ, σ²), Y_t ~ N(μ + dσ, σ²) and the good outcome Y > c, P(Y_c > c) = cer gives
    (μ − c)/σ = Φ⁻¹(cer), so P(Y_t > c) = Φ(Φ⁻¹(cer) + d) (Furukawa 1999). Exact under the model; departures from
    Normality, unequal spread or an effect that differs between patients move the counted NNT away from it.

    Hand-derived: nnt_from_d(0.5, 0.5) = 1/(Φ(0.5) − 0.5) = 1/0.19146246 = 5.22295594; nnt_from_d(0.2, 0.5) =
    12.61675077; nnt_from_d(0.5, 0.2): eer Φ(−0.84162123 + 0.5) = 0.36631798, NNT 6.01257912.
    """
    from scipy.special import ndtr, ndtri
    cer = np.asarray(cer, float)
    out = 1 / (ndtr(ndtri(cer) + np.asarray(d, float)) - cer)
    return float(out) if np.ndim(out) == 0 else out


def n_two_means(d, power: float = 0.8, alpha: float = 0.05):
    """Patients needed in each arm for a two-sided two-sample test of means to have the given power at a true
    standardised difference d: the usual sample-size sum for a trial with a continuous outcome.

    🗣️ Plain: the smaller the difference worth finding, the more patients: halve it and four times as many are needed.
    Trials each sized this way for their own expected effect give p-values from about the same spread whatever those
    effects are, so across such trials p says little about which effect was bigger.
    💻 Developer: n = ⌈2(z_{1−α/2} + z_{power})²/d²⌉ per arm, z = Φ⁻¹; vectorised over d; O(1).
    🔬 Technical: with n per arm and known σ, the z statistic is N(d√(n/2), 1); setting d√(n/2) = z_{1−α/2} + z_{power}
    puts mass `power` beyond the critical value (the far tail ignored). The expected z is then the same for every d,
    so E[−log p] does not depend on the effect being studied. Student's t would add about one patient per arm.

    Hand-derived: n_two_means(0.5) = ⌈2 × (1.95996398 + 0.84162123)²/0.25⌉ = ⌈62.79103787⌉ = 63;
    n_two_means(0.2) = ⌈392.44398672⌉ = 393.
    """
    from scipy.special import ndtri
    za, zb = float(ndtri(1 - alpha / 2)), float(ndtri(power))
    n = np.ceil(2 * (za + zb) ** 2 / np.asarray(d, float) ** 2)
    return int(n) if np.ndim(n) == 0 else n.astype(int)


def significance_filter(effect, se, alpha: float = 0.05) -> dict:
    """What a significance filter does to the effects that pass it: the chance a trial passes (p < alpha in the
    treatment's favour) and the average estimate among those that pass, against the true effect.

    🗣️ Plain: if journals print only trials that cleared the usual p-value line in the treatment's favour, the trials
    that clear it are the ones that happened to land high. A small trial clears the line only when its estimate is
    far above the truth, so the printed record overstates the benefit, most of all for small trials.
    💻 Developer: a = z_{1−α/2} − effect/se; power = 1 − Φ(a); mean_published = effect + se·φ(a)/(1 − Φ(a));
    exaggeration = mean_published/effect. Vectorised over effect and se; O(1). Returns
    {"power", "mean_published", "exaggeration"}.
    🔬 Technical: with θ̂ ~ N(θ, s²) and the filter θ̂/s > z_{1−α/2}, E[θ̂ | pass] is the mean of a Normal truncated
    below at z·s: θ + s·λ(a), λ the inverse Mills ratio φ/(1 − Φ). The exaggeration ratio (type M error, Gelman and
    Carlin 2014) falls towards 1 as θ/s grows. Normal approximation; ignores the far (harmful) tail, which this filter
    does not print.

    Hand-derived: significance_filter(0.5, 0.25): a = 1.95996398 − 2 = −0.04003602, power Φ(0.04003602) =
    0.51596779, φ(a) = 0.39862268, mean 0.5 + 0.25 × 0.39862268/0.51596779 = 0.69314320, exaggeration 1.38628640.
    significance_filter(0, 1): power 0.025, mean φ(1.95996398)/0.025 = 0.05844507/0.025 = 2.33780279, exaggeration
    undefined (returned as inf) because the true effect is 0.
    """
    from scipy.special import ndtr, ndtri
    effect, se = np.asarray(effect, float), np.asarray(se, float)
    a = float(ndtri(1 - alpha / 2)) - effect / se
    power = 1 - ndtr(a)
    mean = effect + se * np.exp(-a ** 2 / 2) / math.sqrt(2 * math.pi) / power
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {"power": power, "mean_published": mean, "exaggeration": mean / effect}
    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in out.items()}


def inverse_variance_pool(est, se, level: float = 0.95) -> dict:
    """Fixed-effect pooled estimate of several trials' results: each weighted by how sure it is (one over its squared
    standard error), as in the simplest meta-analysis.

    🗣️ Plain: combine several trials' answers into one, letting the larger, surer trials count for more. The pooled
    answer is only as good as the set of trials pooled: if some were never published, it pools a biased set.
    💻 Developer: w = 1/se²; est = Σw·est/Σw; se = 1/√Σw; (lo, hi) = est ∓ Φ⁻¹((1 + level)/2)·se. O(k) for k trials.
    Returns {"est", "se", "lo", "hi"}.
    🔬 Technical: the minimum-variance unbiased linear combination of independent unbiased estimates of one common θ
    with known variances; unbiased only if every trial is (selection on the estimate breaks this). It assumes one θ
    for all trials (no between-trial variance τ²).

    Hand-derived: inverse_variance_pool([1, 3], [1, 1]): est 2, se 1/√2 = 0.70710678. inverse_variance_pool([0, 3],
    [1, 2]): w = 1, 0.25; est 0.75/1.25 = 0.6, se 1/√1.25 = 0.89442719, interval (−1.15304508, 2.35304508).
    """
    from scipy.special import ndtri
    est, w = np.asarray(est, float), 1 / np.asarray(se, float) ** 2
    m, s = float((w * est).sum() / w.sum()), float(1 / math.sqrt(w.sum()))
    z = float(ndtri((1 + level) / 2))
    return {"est": m, "se": s, "lo": m - z * s, "hi": m + z * s}


def box_m(X, y) -> dict:
    """Box's M test: do two or more groups of patients share one covariance matrix (the same spreads, and the same
    way their measurements rise and fall together)?

    🗣️ Plain: compare how spread out each group's measurements are, and how they move together, with one shared
    pattern pooled from everyone. A small p says the groups' spreads differ by more than chance alone would make them
    differ; a large p says the data cannot tell them apart. It is easily fooled by measurements that are not
    bell-shaped.
    💻 Developer: S_k = group covariance (divisor n_k − 1); S_p = Σ(n_k − 1)S_k/(N − K); M = (N − K) log|S_p| − Σ(n_k
    − 1) log|S_k|; c = (2d² + 3d − 1)/(6(d + 1)(K − 1))·(Σ 1/(n_k − 1) − 1/(N − K)); χ² = (1 − c)M on d(d + 1)(K − 1)/2
    degrees of freedom; p = P(χ²_df ≥ χ²). Returns {"M", "c", "chi2", "df", "p"}. O(N·d² + K·d³).
    🔬 Technical: M is −2 log of the likelihood-ratio statistic for H₀: Σ₁ = … = Σ_K with the maximum-likelihood
    divisors replaced by the unbiased ones (Box 1949); (1 − c)M is Box's χ² approximation, adequate when every n_k is
    large against d. Under multivariate Normality and H₀, p is approximately uniform; heavy tails inflate M even when
    H₀ holds, so a small p is not proof of unequal covariance unless Normality is credible.

    Hand-derived: one measurement, groups [0, 2] (variance 2) and [3, 5, 7] (variance 4): S_p = (2 + 2·4)/3 = 10/3;
    M = 3 ln(10/3) − (ln 2 + 2 ln 4) = 0.14618251; c = (4/12)(1 + 1/2 − 1/3) = 0.38888889; χ² = 0.08933376 on 1
    degree of freedom; p = 0.76502586.
    """
    from scipy.special import gammaincc
    X, y = np.asarray(X, float), np.asarray(y)
    X = X[:, None] if X.ndim == 1 else X
    groups = np.unique(y)
    N, d, K = len(X), X.shape[1], len(groups)
    n = np.array([np.sum(y == g) for g in groups])
    S = np.array([np.atleast_2d(np.cov(X[y == g].T, ddof=1)) for g in groups])
    Sp = ((n - 1)[:, None, None] * S).sum(0) / (N - K)
    M = (N - K) * np.linalg.slogdet(Sp)[1] - sum((nk - 1) * np.linalg.slogdet(Sk)[1] for nk, Sk in zip(n, S))
    c = (2 * d * d + 3 * d - 1) / (6 * (d + 1) * (K - 1)) * ((1 / (n - 1)).sum() - 1 / (N - K))
    df = d * (d + 1) * (K - 1) / 2
    chi2 = (1 - c) * M
    return {"M": float(M), "c": float(c), "chi2": float(chi2), "df": float(df), "p": float(gammaincc(df / 2, chi2 / 2))}


def inverse_cov_inflation(n, d: int):
    """How much the inverse of a sample covariance matrix overstates the true inverse, on average, for n Normal
    patients measured on d columns.

    🗣️ Plain: a spread estimated from a few patients looks too tight in some directions, and turning it upside down
    (inverting it, as LDA and QDA do to measure distance) makes those directions count for too much. On average the
    inverse comes out (n − 1)/(n − d − 2) times too large: close to 1 for a big group, well above 1 for a small one.
    💻 Developer: returns (n − 1)/(n − d − 2) for n > d + 2, inf otherwise; n may be an array; O(1).
    🔬 Technical: S = W/(n − 1) with W ~ Wishart_d(n − 1, Σ), the unbiased covariance of n i.i.d. N(μ, Σ) rows; E[W⁻¹]
    = Σ⁻¹/(n − 1 − d − 1) for n − 1 > d + 1, so E[S⁻¹] = (n − 1)/(n − d − 2)·Σ⁻¹ (the inverse-Wishart mean). S is
    unbiased for Σ but S⁻¹ is biased for Σ⁻¹, by a factor that falls towards 1 as n grows; two groups of different
    size therefore get different inflations, so a difference of two estimated inverses is biased even when the true
    covariances are equal.

    Hand-derived: n = 305, d = 13 → 304/290 = 1.04827586; n = 1695, d = 13 → 1694/1680 = 1.00833333; n = 10, d = 2 →
    9/6 = 1.5; n = 15, d = 13 → inf.
    """
    n = np.asarray(n, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(n > d + 2, (n - 1) / (n - d - 2), np.inf)
    return float(out) if out.ndim == 0 else out
