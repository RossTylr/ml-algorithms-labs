"""shared.methods.wrangling — missing values, outliers and type coercion for an admissions extract (module 01, data
wrangling, 01): an admission CRP (C-reactive protein, a blood test of inflammation) made from the generator's own
columns; blanks put into it by a stated mechanism (MCAR, MAR, MNAR); three ways to fill them (the column mean, the k
nearest neighbours, chained equations); faults put into the recorded length of stay; and Tukey's fence and capping for
the outlier treatments (remove, cap; log is numpy's).

No generator in datasets/ emits a lab result or a faulty length of stay, so both are made here from a seed and every
parameter is an assumption (CRP, LOS_FAULTS). The clean columns are the truth every repair is checked against. Each
function draws from its own stream, default_rng((seed, k)) with a different k, so a mask drawn with seed 42 is
independent of the CRP noise drawn with seed 42."""
from __future__ import annotations

import numpy as np

__all__ = ["admission_crp", "missing_mask", "impute_mean", "impute_knn", "impute_regression", "impute_chained", "rubin_pool",
           "los_faults", "tukey_fence", "cap"]

SEED = 42
# ASSUMED: ln CRP (mg/L) = 0.8 + 0.30·severity + 0.5·1[emergency] + 0.008·(age − 62) + N(0, 0.6²), floor 0.1 mg/L
CRP = {"intercept": 0.8, "severity": 0.30, "emergency": 0.5, "age": 0.008, "sd": 0.6}
# ASSUMED: chance per admission that the recorded stay carries each fault; at most one fault per admission
LOS_FAULTS = {"reversed": 0.02, "hours": 0.02, "code_999": 0.01}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def admission_crp(df, seed=SEED, coef=None) -> np.ndarray:
    """Each admission's CRP on arrival (mg/L, one decimal), made from its severity, admission type and age.

    🗣️ Plain: a blood test of inflammation taken on arrival. Sicker patients, and emergencies, run higher; the same
    illness gives different readings in different people, so the test tracks the illness only roughly. The generator
    has no lab, so this one is made up from the patient's hidden severity score, with stated weights.
    💻 Developer: ln CRP = b0 + b_sev·severity + b_em·1[emergency] + b_age·(age − 62) + N(0, sd²) drawn with
    default_rng((seed, 0)); exp, floor 0.1, round to 0.1. df needs severity, admission_type, age. coef overrides CRP.
    O(n).
    🔬 Technical: log-normal given (severity, type, age), with σ = 0.6 on the log scale. Severity is uniform on [1, 10]
    and independent of type and age in load_admissions, and it also drives length of stay there, so CRP carries
    information about the stay that age, type and comorbidity do not.

    Hand-derived: one emergency of severity 5 and age 62 with sd 0 → ln CRP = 0.8 + 1.5 + 0.5 = 2.8, CRP = e^2.8 =
    16.4 mg/L.
    """
    c = {**CRP, **(coef or {})}
    rng = np.random.default_rng((seed, 0))
    sev, age = np.asarray(df["severity"], float), np.asarray(df["age"], float)
    em = (np.asarray(df["admission_type"]) == "emergency").astype(float)
    ln = c["intercept"] + c["severity"] * sev + c["emergency"] * em + c["age"] * (age - 62) + rng.normal(0, c["sd"], len(sev))
    return np.round(np.maximum(np.exp(ln), 0.1), 1)


def missing_mask(x, mechanism: str, rate: float, seed: int = SEED, driver=None, strength: float = 1.5) -> np.ndarray:
    """Which values go blank, under one of Rubin's three mechanisms, at a set overall rate.

    🗣️ Plain: MCAR — a sample is lost by pure chance, like a dropped tube. MAR — the chance of a blank depends on
    something else we can see in the record (here, an elective admission or a younger patient), not on the result
    itself. MNAR — the chance depends on the result we cannot see: here, the higher the CRP, the likelier it is
    missing, as if high results went off for re-testing and were not back when the extract was taken.
    💻 Developer: p_i = rate (MCAR) or σ(a + strength·z_i) with z the standardised driver (MAR) or the standardised
    x itself (MNAR); a is found by bisection so that mean(p) = rate; blank where u_i < p_i, u from
    default_rng((seed, 1)). The same seed gives the same u under every mechanism. O(n).
    🔬 Technical: with R_i = 1[x_i blank], MCAR: P(R | x, w) = P(R); MAR: P(R | x, w) = P(R | w) for observed w; MNAR:
    P(R | x, w) depends on x. Under MAR the observed x is a biased sample of x but x | w is not, so a fill that
    conditions on w can be unbiased; under MNAR no fill from the observed data alone can, without a model of P(R | x).

    Hand-derived: x = [1, 2, 3, 4], MCAR at rate 0 blanks none and at rate 1 blanks all; MNAR with strength 50 and
    rate 0.5 blanks exactly [3, 4] (p ≈ 0 for the two lower, ≈ 1 for the two higher); MAR on driver [4, 3, 2, 1] with
    strength 50 blanks exactly [1, 2].
    """
    x = np.asarray(x, float)
    u = np.random.default_rng((seed, 1)).random(len(x))
    if mechanism == "MCAR":
        return u < rate
    if mechanism not in ("MAR", "MNAR"):
        raise ValueError("mechanism must be 'MCAR', 'MAR' or 'MNAR'")
    if mechanism == "MAR" and driver is None:
        raise ValueError("MAR needs an observed driver")
    d = np.asarray(driver if mechanism == "MAR" else x, float)
    z = (d - d.mean()) / (d.std() or 1.0)
    lo, hi = -60.0, 60.0
    for _ in range(200):
        a = (lo + hi) / 2
        lo, hi = (a, hi) if _sigmoid(a + strength * z).mean() < rate else (lo, a)
    return u < _sigmoid((lo + hi) / 2 + strength * z)


def impute_mean(X, ref=None) -> np.ndarray:
    """Fill every blank with its column's mean.

    🗣️ Plain: where a result is missing, write in the average of the results we have. Every patient without a CRP
    gets the same CRP.
    💻 Developer: mu = nanmean(ref, axis=0) (ref defaults to X; pass the training rows to fill new patients from the
    training average); out[i, j] = mu[j] where X[i, j] is NaN. O(n·d). sklearn: SimpleImputer(strategy='mean').
    🔬 Technical: x̃_ij = x̄_j(obs). It leaves the observed mean unchanged, shrinks the column's variance by the blank
    share, and sets every filled value's covariance with every other column to zero; under MAR or MNAR x̄_j(obs) is
    itself biased.

    Hand-derived: [[1, 2], [nan, 4], [3, nan]] → [[1, 2], [2, 4], [3, 3]].
    """
    X = np.array(X, float)
    mu = np.nanmean(X if ref is None else np.asarray(ref, float), axis=0)
    i, j = np.nonzero(np.isnan(X))
    X[i, j] = mu[j]
    return X


def impute_knn(X, k: int = 5, ref=None) -> np.ndarray:
    """Fill each blank with the average of the k most similar patients' values (k nearest neighbours).

    🗣️ Plain: for a patient with no CRP, find the five patients most like them on everything else we know (age,
    comorbidities, how they came in) who did have a CRP, and write in the average of those five.
    💻 Developer: columns are z-scored with ref's observed mean and SD (ref defaults to X); for each column j and each
    row blank in j, donors are ref rows with j observed; distance is nan-Euclidean over the other columns observed in
    both, scaled by sqrt(d / observed); the k smallest (stable sort: ties go to the earlier donor) are averaged in
    original units. Chunks of 256 rows: O(n_blank · n_donor · d) time, O(256 · n_donor · d) memory. sklearn's
    KNNImputer does not z-score.
    🔬 Technical: x̃_ij = (1/k) Σ_{l ∈ N_k(i)} x_lj, a local estimate of E[x_j | x_-j]; consistent for it under MAR
    on the observed columns as n grows and k/n → 0, and only as good as x_-j's information about x_j.

    Hand-derived: column 0 = [0, 1, 10, 0.9], column 1 = [5, 7, 100, nan], k = 2 → the blank row's two nearest
    (0.9 is 0.1 from 1 and 0.9 from 0) give (7 + 5)/2 = 6.
    """
    X = np.array(X, float)
    R = X.copy() if ref is None else np.array(ref, float)
    mu, sd = np.nanmean(R, 0), np.nanstd(R, 0)
    sd[~(sd > 0)] = 1.0
    Xz, Rz, out, d = (X - mu) / sd, (R - mu) / sd, X.copy(), X.shape[1]
    for j in np.flatnonzero(np.isnan(X).any(0)):
        donors, rows = np.flatnonzero(~np.isnan(R[:, j])), np.flatnonzero(np.isnan(X[:, j]))
        D, vals = Rz[donors], R[donors, j]
        for chunk in np.array_split(rows, max(1, len(rows) // 256)):
            diff = Xz[chunk][:, None, :] - D[None, :, :]
            diff[:, :, j] = np.nan
            seen = ~np.isnan(diff)
            cnt = seen.sum(-1)
            dist = np.sqrt(np.where(seen, diff, 0.0) ** 2 @ np.ones(d) * d / np.maximum(cnt, 1))
            dist[cnt == 0] = np.inf
            out[chunk, j] = vals[np.argsort(dist, axis=1, kind="stable")[:, :k]].mean(1)
    return out


def impute_regression(X, n_iter: int = 10, ref=None) -> np.ndarray:
    """Fill each blank with its regression prediction from the patient's other columns: one completed table, no scatter.

    🗣️ Plain: predict the missing CRP from everything else we know about the patient (age, comorbidities, how they came
    in, the triage score) with a straight-line formula learnt from the patients who did have a CRP, and write the
    prediction in. Two patients alike on everything else get the same filled value; the fill is the typical result for
    patients like them, never an unusually high or low one.
    💻 Developer: start from impute_mean(ref) (ref defaults to X); n_iter times, for each column j with a blank, fit
    least squares of ref[:, j] on [1, other columns] over rows where j is observed, and replace ref's blanks in j with
    the fitted values. With ref given, the last equations then fill X the same way from impute_mean(X, ref) (new
    patients filled by the training equations, no refit). O(n_iter · J · (n·d² + d³)). sklearn:
    IterativeImputer(estimator=LinearRegression(), sample_posterior=False).
    🔬 Technical: x̃_ij = [1, x_i,-j]β̂_j, the least-squares estimate of E[x_j | x_-j] under a linear model; with one
    incomplete column the chain has one link and converges at the first pass. The fill keeps the observed rows'
    regression of x_j on x_-j but has no residual spread: var(x̃_j) < var(x_j), and the filled rows add no information
    about x_j beyond x_-j. Unbiased for E[x_j | x_-j] under MAR on x_-j; under MNAR biased in the direction of the
    blanking.

    Hand-derived: X = [[0, 1], [1, 2], [2, 6], [3, nan]]: over the three complete rows x̄ = 1, ȳ = 3, Sxy = 5, Sxx = 2 →
    slope 2.5, intercept 0.5 → fill 0.5 + 2.5·3 = 8; with ref = the first three rows, a new patient [4, nan] gets 10.5.
    """
    X = np.array(X, float)
    R = X if ref is None else np.array(ref, float)
    mR, mX = np.isnan(R), np.isnan(X)
    cols = np.flatnonzero(mR.any(0) | mX.any(0))
    design = lambda M, j: np.column_stack([np.ones(len(M)), np.delete(M, j, 1)])
    Rc, par = impute_mean(R), {}
    for _ in range(n_iter):
        for j in cols:
            A = design(Rc, j)
            par[j] = np.linalg.lstsq(A[~mR[:, j]], R[~mR[:, j], j], rcond=None)[0]
            if mR[:, j].any():
                Rc[mR[:, j], j] = A[mR[:, j]] @ par[j]
    if ref is None:
        return Rc
    Xc = impute_mean(X, ref=R)
    for _ in range(n_iter):
        for j in cols:
            if mX[:, j].any():
                Xc[mX[:, j], j] = design(Xc, j)[mX[:, j]] @ par[j]
    return Xc


def _norm_draw(A, y, rng, ridge=1e-5):
    """One draw of (β, σ) from the posterior of y = Aβ + N(0, σ²) under a flat prior (van Buuren 2018, Algorithm 3.1)."""
    V = np.linalg.inv(A.T @ A + ridge * np.eye(A.shape[1]))
    b = V @ A.T @ y
    ss = float(((y - A @ b) ** 2).sum())
    sigma = np.sqrt(ss / rng.chisquare(max(len(y) - A.shape[1], 1)))
    return b + sigma * np.linalg.cholesky(V) @ rng.standard_normal(A.shape[1]), sigma


def impute_chained(X, m: int = 5, n_iter: int = 10, seed: int = SEED, ref=None) -> list:
    """Multiple imputation by chained equations (MICE): m completed copies, each blank drawn from a regression on the
    other columns.

    🗣️ Plain: predict the missing CRP from everything else we know about the patient, then add the kind of scatter real
    results have around such a prediction, so a filled value is a plausible result rather than an average. Do it five
    times with different scatter; where the five copies disagree, the blank was uncertain.
    💻 Developer: for each of m copies: start from impute_mean(ref); n_iter times, for each column j with a blank,
    draw (β*, σ*) from the Bayesian linear regression of ref[:, j] on [1, other columns] over rows where j is observed
    (_norm_draw) and replace the blanks with Aβ* + σ*·ε. With ref given, the last draws then fill X the same way from
    impute_mean(X, ref) (new patients filled by the training equations, no refit). Returns a list of m arrays.
    default_rng((seed, 2)). O(m · n_iter · J · (n·d² + d³)).
    🔬 Technical: a Gibbs-type sampler over the full conditionals x_j | x_-j ~ N(x_-jβ_j, σ_j²) (Bayesian "norm"
    method: σ*² = SS/χ²_{n−p}, β* ~ N(β̂, σ*²(AᵀA)⁻¹)). Proper under MAR when every conditional is correctly
    specified; with one incomplete column the chain has one link and n_iter does not matter. Estimates are pooled by
    Rubin's rules (the point estimate is the mean over the m copies).

    Hand-derived: column 1 = 1 + 2 × column 0 exactly, X = [[0, 1], [1, 3], [2, 5], [3, nan]] → the residual is 0, so
    σ* = 0 and every copy fills 1 + 2·3 = 7; with ref = the first three rows, a new patient [4, nan] gets 1 + 2·4 = 9.
    """
    X = np.array(X, float)
    R = X if ref is None else np.array(ref, float)
    rng = np.random.default_rng((seed, 2))
    mR, mX = np.isnan(R), np.isnan(X)
    cols = np.flatnonzero(mR.any(0) | mX.any(0))
    design = lambda M, j: np.column_stack([np.ones(len(M)), np.delete(M, j, 1)])
    out = []
    for _ in range(m):
        Rc, par = impute_mean(R), {}
        for _ in range(n_iter):
            for j in cols:
                A = design(Rc, j)
                par[j] = _norm_draw(A[~mR[:, j]], R[~mR[:, j], j], rng)
                if mR[:, j].any():
                    Rc[mR[:, j], j] = A[mR[:, j]] @ par[j][0] + par[j][1] * rng.standard_normal(mR[:, j].sum())
        if ref is None:
            out.append(Rc)
            continue
        Xc = impute_mean(X, ref=R)
        for _ in range(n_iter):
            for j in cols:
                if mX[:, j].any():
                    Xc[mX[:, j], j] = design(Xc, j)[mX[:, j]] @ par[j][0] + par[j][1] * rng.standard_normal(mX[:, j].sum())
        out.append(Xc)
    return out


def rubin_pool(estimates, variances, level: float = 0.95) -> dict:
    """Rubin's rules: one estimate, standard error and interval from the same model fitted to each of m imputed copies.

    🗣️ Plain: each completed copy of the records gives its own answer and its own margin of error. The pooled answer is
    the average of the copies' answers. Its margin of error adds two things: the typical margin within one copy, and
    how much the copies disagree with each other, which is the doubt the blanks themselves bring. A single filled copy
    has only the first, so it claims more certainty than the records hold.
    💻 Developer: Q (m,) or (m, k) estimates, U the matching squared standard errors; Q̄ = mean(Q), Ū = mean(U),
    B = var(Q, ddof=1), T = Ū + (1 + 1/m)·B, df = (m − 1)·(1 + Ū/((1 + 1/m)·B))² (inf where B = 0); interval
    Q̄ ± t_df·√T. Returns {"estimate", "se", "df", "lo", "hi", "within", "between", "lam"}, lam = (1 + 1/m)·B/T, the
    share of the variance due to the blanks. Needs m ≥ 2. O(m·k).
    🔬 Technical: Rubin (1987): with proper imputations, (Q − Q̄)/√T is approximately t with df degrees of freedom;
    (1 + 1/m)B is the between-copy variance inflated for a finite m. Proper requires each copy drawn from the posterior
    predictive of the blanks under a model that holds (MAR, correct conditionals, the analysis model's variables,
    outcome included, in the imputation model); otherwise T can be right in size and the interval still miss, through
    bias in Q̄.

    Hand-derived: Q = [1, 2, 3], U = [0.5, 0.5, 0.5]: Q̄ = 2, Ū = 0.5, B = 1, T = 0.5 + 4/3 = 11/6, se = 1.35401,
    r = (4/3)/0.5 = 8/3, df = 2·(1 + 3/8)² = 3.78125, lam = (4/3)/(11/6) = 0.72727.
    """
    from scipy.stats import t as student_t

    Q, U = np.asarray(estimates, float), np.asarray(variances, float)
    m = Q.shape[0]
    if m < 2:
        raise ValueError("Rubin's rules need at least two imputed copies")
    qbar, ubar, b = Q.mean(0), U.mean(0), Q.var(0, ddof=1)
    tot = ubar + (1 + 1 / m) * b
    with np.errstate(divide="ignore", invalid="ignore"):
        df = np.where(b > 0, (m - 1) * (1 + ubar / ((1 + 1 / m) * b)) ** 2, np.inf)
    half = student_t.ppf((1 + level) / 2, df) * np.sqrt(tot)
    return {"estimate": qbar, "se": np.sqrt(tot), "df": df, "lo": qbar - half, "hi": qbar + half, "within": ubar,
            "between": b, "lam": (1 + 1 / m) * b / tot}


def los_faults(los, seed: int = SEED, rates=None):
    """A recorded length of stay with three kinds of entry error, and the answer key to them.

    🗣️ Plain: the stay as the system holds it, after three slips: admission and discharge dates entered the wrong way
    round (a negative stay), the stay typed in hours instead of days (24 times too long), and 999 typed for "not
    known". Genuinely long stays are left alone: they are real patients, not errors.
    💻 Developer: one categorical draw per admission from default_rng((seed, 3)) with probabilities rates (LOS_FAULTS by
    default) and the rest none: 'reversed' → −los, 'hours' → 24·los, 'code_999' → 999. Returns (recorded, truth) with
    truth = {fault: boolean mask}. O(n).
    🔬 Technical: faults are independent of every column, so the faulty rows are an MCAR subset; the recorded stay is
    a mixture of the true stay and three deterministic corruptions of it, which no rule on the recorded value alone can
    undo without the key (a stay of 30 recorded days may be a true 30 or no fault at all).

    Hand-derived: los [2, 3, 4] with rates reversed 1, others 0 → [−2, −3, −4]; with code_999 1 → [999, 999, 999].
    """
    rates = {**LOS_FAULTS, **(rates or {})}
    los = np.asarray(los, float)
    kinds = ("reversed", "hours", "code_999")
    p = np.array([rates[k] for k in kinds] + [max(0.0, 1 - sum(rates[k] for k in kinds))])
    f = np.random.default_rng((seed, 3)).choice(4, len(los), p=p / p.sum())
    rec = np.select([f == 0, f == 1, f == 2], [-los, 24 * los, np.full(len(los), 999.0)], los)
    return rec, {k: f == i for i, k in enumerate(kinds)}


def tukey_fence(x, k: float = 1.5) -> tuple[float, float]:
    """Tukey's fences: the limits beyond which a value is called an outlier.

    🗣️ Plain: line the stays up, find the middle half (from the quarter mark to the three-quarter mark), and call
    anything more than one and a half times that middle half's width below or above it an outlier. The rule knows
    nothing about which values are possible; it only knows which are unusual.
    💻 Developer: q1, q3 = np.percentile(x, [25, 75]) (linear interpolation, NaN ignored); (q1 − k·(q3 − q1),
    q3 + k·(q3 − q1)). O(n log n). Remove: keep lo ≤ x ≤ hi. Cap: cap(x, lo, hi).
    🔬 Technical: for a normal sample the upper fence at k = 1.5 sits at about 2.7σ (0.35% beyond each fence); for a
    right-skewed sample, such as a log-normal length of stay, far more genuine values lie above it.

    Hand-derived: x = 1, 2, …, 9, 100 → q1 = 3.25, q3 = 7.75, IQR 4.5 → (−3.5, 14.5).
    """
    x = np.asarray(x, float)
    q1, q3 = np.nanpercentile(x, [25, 75])
    return float(q1 - k * (q3 - q1)), float(q3 + k * (q3 - q1))


def cap(x, lo: float, hi: float) -> np.ndarray:
    """Cap (winsorise) values at two limits: anything below lo becomes lo, anything above hi becomes hi.

    🗣️ Plain: keep every patient, but pull any stay past the fence back to the fence, so one wild value cannot drag the
    average far. A 999 becomes the fence; so does a genuine 60-day stay.
    💻 Developer: np.clip(x, lo, hi); NaN stays NaN. O(n).
    🔬 Technical: x̃ = min(max(x, lo), hi); bounded influence, but every capped value is biased toward the fence, and
    errors and genuine extremes are capped alike.

    Hand-derived: cap([−5, 3, 100], −3.5, 14.5) = [−3.5, 3, 14.5].
    """
    return np.clip(np.asarray(x, float), lo, hi)
