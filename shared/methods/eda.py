"""shared.methods.eda — a systematic walk through an extract nobody has explained (module 03, Exploratory Data
Analysis, 01): hide the column names, sort the columns by kind, screen for values that look wrong without knowing what
a column measures, find the humps in one column, correlate inside groups as well as across them, score candidate
numbers of groups, and an automatic profile with alerts in the style of ydata-profiling, to set beside the walk.

Nothing here knows clinical limits or what a column means: that is what makes the walk blind. Every threshold is an
argument with a stated default, and every default is an assumption, not a standard."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = ["deidentify", "column_kinds", "oddities", "humps", "within_group_corr", "k_criteria", "profile"]

SEED = 42


def _numeric(df) -> pd.DataFrame:
    return df.select_dtypes("number")


def deidentify(df, hide=("segment",), seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """A table → (the same rows with the hidden columns removed and every other column renamed c01, c02, … in a
    shuffled order, the key from each code to its real name).

    🗣️ Plain: a practice sends a spreadsheet with the column headings blacked out and the order shuffled, so nobody
    can tell from the heading or its place which column is age and which is blood pressure; the list of headings is
    kept in a sealed envelope (the key). Columns named in `hide`, such as the answer the analysis is meant to find,
    are left out of the spreadsheet altogether.
    💻 Developer: cols = [c for c in df.columns if c not in hide]; order = default_rng(seed).permutation(len(cols));
    code f"c{i + 1:02d}" ↦ cols[order[i]]; returns (df[[cols[j] for j in order]] renamed to the codes, key dict).
    O(n·p) for the copy.
    🔬 Technical: a relabelling π of the column set followed by a projection that drops H = hide; no value changes,
    so any statistic T of the extract satisfies T(extract) = T(df∖H) ∘ π⁻¹.

    Hand-derived: deidentify(pd.DataFrame({'a': [1], 'b': [2], 'y': [0]}), hide=('y',)) has columns ['c01', 'c02'],
    no 'y', and its key maps each code to the column whose values it holds: extract[c] equals df[key[c]].
    """
    cols = [c for c in df.columns if c not in set(hide)]
    order = np.random.default_rng(seed).permutation(len(cols))
    key = {f"c{i + 1:02d}": cols[j] for i, j in enumerate(order)}
    out = df[[key[c] for c in key]].copy()
    out.columns = list(key)
    return out.reset_index(drop=True), key


def column_kinds(df) -> pd.DataFrame:
    """One row per column: its kind ('text', 'binary', 'whole' or 'decimal'), distinct values, blanks, min and max.

    🗣️ Plain: before reading any number, sort the columns the way a clerk sorts boxes on a form: words (such as F or
    M), a yes/no box with only two answers, whole numbers (a count of visits, an age in years), and numbers with
    decimals (a weight, a blood test).
    💻 Developer: text if the dtype is not numeric; else binary if 2 distinct non-blank values; else whole if every
    non-blank value equals its rounding; else decimal. Columns distinct, blanks, min, max (numeric only). O(n·p).
    🔬 Technical: a type lattice over observed values only: a column of reals that happen to be integers is 'whole',
    so the kind is a property of the sample, not of the instrument that produced it.

    Hand-derived: column_kinds(pd.DataFrame({'s': ['F', 'M', 'F'], 'b': [0, 1, 1], 'w': [1.0, 3.0, 7.0],
    'd': [0.5, 2.0, 3.0]})).kind gives text, binary, whole, decimal; w has min 1, max 7 and 3 distinct values.
    """
    rows = {}
    for c in df.columns:
        x = df[c].dropna()
        num = pd.api.types.is_numeric_dtype(df[c])
        k = x.nunique()
        kind = "text" if not num else "binary" if k == 2 else "whole" if bool((x == np.round(x)).all()) else "decimal"
        rows[c] = {"kind": kind, "distinct": int(k), "blanks": int(df[c].isna().sum()),
                   "min": float(x.min()) if num else np.nan, "max": float(x.max()) if num else np.nan}
    return pd.DataFrame.from_dict(rows, orient="index")


def oddities(df, z: float = 4.0, sign_share: float = 0.99) -> dict:
    """Cells that look wrong without knowing what the column measures: 'negative' (below 0 in a column where at least
    sign_share of values are 0 or more) and 'far' (more than z SDs from the column's mean).

    🗣️ Plain: without knowing a column is, say, hours of exercise, two things still look wrong: a handful of minus
    signs in a column that is otherwise never below zero, and a value so far from the rest (more than four times the
    column's usual spread from its average) that it is worth checking. Neither proves a value impossible; both say
    look here. Yes/no and word columns are skipped.
    💻 Developer: for each numeric column with more than 2 distinct values: share = mean(x ≥ 0); negative = (x < 0)
    if share ≥ sign_share else False; far = |x − mean| > z·SD (SD with ddof = 0). Returns {'negative': bool frame,
    'far': bool frame} over those columns. O(n·p).
    🔬 Technical: two screens with no reference to the column's meaning: a sign screen, P̂(X ≥ 0) ≥ s ∧ x < 0, and a
    z screen, |x − x̄|/σ̂ > z. Under a single Normal the z screen flags 2Φ(−z) of values (6.3 × 10⁻⁵ at z = 4); in a
    mixture σ̂ includes the spread between groups, so values that are extreme for their own group can pass.

    Hand-derived: 98 ones, one 0 and one −30: 0.99 of values are ≥ 0, so −30 is 'negative'; mean 0.68, SD
    √9.5176 = 3.0851, so −30 lies 30.68/3.0851 = 9.94 SDs out ('far' at z = 4) and the 0 lies 0.22 SDs out.
    """
    num = _numeric(df)
    num = num[[c for c in num if num[c].nunique() > 2]]
    neg = pd.DataFrame({c: (num[c] < 0) & ((num[c] >= 0).mean() >= sign_share) for c in num}, index=df.index)
    far = pd.DataFrame({c: (num[c] - num[c].mean()).abs() > z * num[c].std(ddof=0) for c in num}, index=df.index)
    return {"negative": neg, "far": far}


def humps(x, min_share: float = 0.01, min_ratio: float = 1.25, max_bins: int = 40) -> dict:
    """The humps (peaks) in one column's histogram and the dips between them.

    🗣️ Plain: stack the patients in piles by their value: one pile per whole number (a few whole numbers per pile
    when a column such as age spans more than forty), or forty piles of equal width for values with decimals. A hump
    is a pile taller than its neighbours that holds at least one patient in a hundred. Two humps count as separate
    only if the lowest pile between them is clearly lower than both (the smaller hump at least 1.25 times as tall as
    it); otherwise the smaller is treated as a wobble of the larger. A column with two or more humps suggests two or
    more kinds of patient mixed together.
    💻 Developer: counts c over bins of w = ⌈span/max_bins⌉ whole values if x is whole (one value per bin when it
    spans ≤ max_bins), else max_bins equal bins between the 0.5th and 99.5th centiles; candidates = local maxima
    with c ≥ min_share·n; repeat: for neighbouring peaks p < q with m = min c between them, if min(c_p, c_q) <
    min_ratio·m drop the smaller (q on a tie); stop when none is dropped. Returns {'peaks': bin values, 'dips': bin
    values, 'depth': c_dip / min(c_p, c_q), 'counts': Series}. O(n + B²) for B bins.
    🔬 Technical: a prominence filter on a histogram estimate of the density; a mixture Σ wⱼ N(μⱼ, σⱼ²) shows a
    separate mode for neighbours j, j + 1 only when |μⱼ₊₁ − μⱼ| is large against σⱼ and σⱼ₊₁ (for equal weights and
    spreads, more than 2σ), so the number of humps is a lower bound on the number of groups, not an estimate of it.

    Hand-derived: ten 0s, fifty 1s, twenty 2s, forty 3s and ten 4s: peaks [1, 3], dip [2], depth 20/40 = 0.5;
    with forty-five 2s and forty-eight 3s instead, 48 < 1.25 × 45 = 56.25, so the hump at 3 merges: peaks [1].
    """
    x = pd.Series(np.asarray(x, float)).dropna()
    n = len(x)
    whole = bool((x == np.round(x)).all())
    if whole:  # whole numbers: bins of w whole values each, so no bin holds more values than another
        w = max(1, math.ceil((x.max() - x.min() + 1) / max_bins))
        c, edges = np.histogram(x, bins=np.arange(x.min() - 0.5, x.max() + w, w))
        vals = edges[:-1] + w / 2
    else:
        c, edges = np.histogram(x, bins=max_bins, range=(x.quantile(0.005), x.quantile(0.995)))
        vals = (edges[:-1] + edges[1:]) / 2
    B = len(c)
    peaks = [i for i in range(B)
             if c[i] >= min_share * n and (i == 0 or c[i] > c[i - 1]) and (i == B - 1 or c[i] >= c[i + 1])]
    dropped = True
    while dropped:
        dropped = False
        for p, q in zip(peaks[:-1], peaks[1:]):
            m = c[p:q + 1].min()
            if min(c[p], c[q]) < min_ratio * m:
                peaks.remove(q if c[q] <= c[p] else p)
                dropped = True
                break
    dips = [p + int(np.argmin(c[p:q + 1])) for p, q in zip(peaks[:-1], peaks[1:])]
    depth = [float(c[d] / min(c[p], c[q])) for d, p, q in zip(dips, peaks[:-1], peaks[1:])]
    return {"peaks": [float(vals[i]) for i in peaks], "dips": [float(vals[d]) for d in dips], "depth": depth,
            "counts": pd.Series(c, index=vals)}


def within_group_corr(X, groups) -> pd.DataFrame:
    """Pooled within-group correlation: each patient's values minus their group's means, then Pearson correlation of
    what is left.

    🗣️ Plain: two columns can rise together across a clinic only because the clinic mixes groups, such as younger
    patients on few medicines and older ones on many. Take away each group's own average first; if the columns still
    rise together, the link is inside the groups; if not, the overall link came from the mixing alone.
    💻 Developer: R = X − X.groupby(groups).transform('mean'); return R.corr(). O(n·p²). groups is any label per row.
    🔬 Technical: r_W(a, b) = Σ_g Σ_{i∈g} (a_i − ā_g)(b_i − b̄_g) / √(Σ_g Σ_{i∈g}(a_i − ā_g)² · Σ_g Σ_{i∈g}(b_i −
    b̄_g)²), the correlation of the within-group sums of squares and products matrix W (the total T = W + B, B the
    between-group part). Under conditional independence of the columns given the group, E W_ab = 0, so r_W sits near
    0 whatever r_T is.

    Hand-derived: (0, 1), (1, 0), (0, 0), (1, 1) in group 1 and the same plus 10 in group 2: within r = 0, overall
    r = 200/202 = 0.990099.
    """
    X = pd.DataFrame(X)
    R = X - X.groupby(np.asarray(groups)).transform("mean")
    return R.corr()


def k_criteria(Z, ks, seed: int = SEED, n_init: int = 10) -> tuple[pd.DataFrame, dict]:
    """For each candidate number of groups k: the mean silhouette of k-means groups and the BIC of a Gaussian mixture
    with diagonal spreads (best of n_init starts each), with the fitted k-means models.

    🗣️ Plain: two ways of asking how many groups the patients fall into. The silhouette asks each patient how much
    nearer they sit to their own group than to the next nearest (1 = far nearer, 0 = on the border), averaged; the
    best k is the highest. The BIC asks how well k bell-shaped groups describe the patients, with a penalty for each
    extra group; the best k is the lowest. The two can disagree.
    💻 Developer: for k in ks: km = KMeans(k, n_init=n_init, random_state=seed).fit(Z); silhouette_score(Z,
    km.labels_); GaussianMixture(k, covariance_type='diag', n_init=n_init, random_state=seed).fit(Z).bic(Z).
    Returns (DataFrame indexed by k with columns silhouette, bic; {k: km}). O(n² p) for the silhouette per k;
    O(n k p · iterations · n_init) for the fits.
    🔬 Technical: s(i) = (b_i − a_i)/max(a_i, b_i), a_i the mean distance to i's own cluster, b_i the least mean
    distance to another; BIC = −2 ln L̂ + d ln n with d = k(2p + 1) − 1 for a diagonal mixture. EM reaches a local
    maximum of the likelihood, so L̂ is the best of n_init starts: one start can stop far short, and since a
    (k + 1)-group mixture contains every k-group one, BIC(k + 1) − BIC(k) ≤ (2p + 1) ln n holds only at the maxima.
    Both assume the columns' scale is meaningful; BIC also assumes each group is Normal in every column, which
    whole-number and yes/no columns break, and it can then favour more groups than there are.

    Hand-derived: Z = [[0], [1], [10], [11]], k = 2: groups {0, 1} and {10, 11}; s = 1 − 1/10.5 = 0.904762 for 0 and
    11, 1 − 1/9.5 = 0.894737 for 1 and 10; mean silhouette 0.899749.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.mixture import GaussianMixture
    Z = np.asarray(Z, float)
    rows, models = {}, {}
    for k in ks:
        km = KMeans(k, n_init=n_init, random_state=seed).fit(Z)
        gm = GaussianMixture(k, covariance_type="diag", n_init=n_init, random_state=seed).fit(Z)
        rows[k] = {"silhouette": float(silhouette_score(Z, km.labels_)), "bic": float(gm.bic(Z))}
        models[k] = km
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("k"), models


def profile(df, corr: float = 0.5, zeros: float = 0.1, skew: float = 20.0, uniform: float = 0.1,
            imbalance: float = 0.5) -> tuple[dict, pd.DataFrame]:
    """An automatic profile: an overview (rows, columns, blank cells, repeated rows) and a list of alerts of the kinds
    ydata-profiling raises, at the stated thresholds.

    🗣️ Plain: a machine reads every column and prints a warning list without being asked a question: columns with
    blanks, columns with one value, columns where every value differs, columns that are mostly zero, very lopsided
    columns, columns whose few values come up equally often, yes/no or word columns dominated by one answer, pairs of
    columns that rise or fall together, and repeated rows. It knows nothing about what the columns mean.
    💻 Developer: per column: MISSING if blanks > 0; CONSTANT if 1 distinct; UNIQUE if every value distinct; for
    numeric columns with > 2 distinct, ZEROS if share of 0 > zeros and SKEWED if |skewness| > skew; UNIFORM if 3–10
    distinct (not unique) and every level's share within uniform·(1/k) of 1/k; for text or binary columns,
    IMBALANCE if 1 − H/ln k > imbalance (H the entropy of the level shares); per numeric pair, HIGH_CORRELATION if
    |Pearson r| ≥ corr; DUPLICATES if any repeated row. Returns (overview dict, alerts DataFrame with columns column,
    alert, value). O(n·p²).
    🔬 Technical: each alert is a fixed univariate or pairwise statistic against a fixed threshold; none conditions on
    a third column or a latent group, so a correlation that exists only between groups (r_T ≠ 0, r_W = 0) is reported
    as HIGH_CORRELATION and a mixture is never reported at all.

    Hand-derived: a = [0, 0, 0, 0, 1, 2], b = [1, 2, 3, 4, 5, 6], c = six 'x': a ZEROS (4/6 = 0.6667), b UNIQUE,
    c CONSTANT, and a ~ b HIGH_CORRELATION at r = 6.5/√(3.5 × 17.5) = 0.830540: four alerts.
    """
    n = len(df)
    overview = {"rows": n, "columns": df.shape[1], "blank cells": int(df.isna().sum().sum()),
                "repeated rows": int(df.duplicated().sum())}
    out = []
    for c in df.columns:
        x, num = df[c].dropna(), pd.api.types.is_numeric_dtype(df[c])
        k = x.nunique()
        if df[c].isna().any():
            out.append((c, "MISSING", float(df[c].isna().mean())))
        if k == 1:
            out.append((c, "CONSTANT", 1.0))
            continue
        if k == len(x):
            out.append((c, "UNIQUE", float(k)))
        if num and k > 2:
            if (x == 0).mean() > zeros:
                out.append((c, "ZEROS", float((x == 0).mean())))
            m2, m3 = ((x - x.mean()) ** 2).mean(), ((x - x.mean()) ** 3).mean()
            if m2 > 0 and abs(m3 / m2 ** 1.5) > skew:
                out.append((c, "SKEWED", float(m3 / m2 ** 1.5)))
        if 3 <= k <= 10 and k < len(x):
            share = x.value_counts(normalize=True)
            if bool((share - 1 / k).abs().max() <= uniform / k):
                out.append((c, "UNIFORM", float(share.max())))
        if not num or k == 2:
            p = x.value_counts(normalize=True).to_numpy()
            score = 1 - float(-(p * np.log(p)).sum() / math.log(k))
            if score > imbalance:
                out.append((c, "IMBALANCE", score))
    R = _numeric(df).corr()
    cols = list(R.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if abs(R.loc[a, b]) >= corr:
                out.append((f"{a} ~ {b}", "HIGH_CORRELATION", float(R.loc[a, b])))
    if overview["repeated rows"]:
        out.append(("(all)", "DUPLICATES", float(overview["repeated rows"])))
    return overview, pd.DataFrame(out, columns=["column", "alert", "value"])
