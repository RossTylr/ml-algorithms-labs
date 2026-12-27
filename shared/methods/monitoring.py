"""shared.methods.monitoring — watching a deployed model for dataset shift, one day at a time (module 31, 31.02.01).

A deployed alert is watched through numbers worked out once a day: the day's mean of each input (input monitoring, known the
same day) and the alert's misses and false alerts among patients whose outcome is now known (outcome monitoring, known only
after a delay). `reference_z` puts each daily number in units of its own day-to-day spread over a reference period before any
change (`patient_table` and `day_stats` define those numbers); `cusum_alarms` runs Page's running sums over those units and rings when any sum reaches a line; `first_alarm` and
`alarm_rate` turn the rings into days to detection and false alarms per year. `ward_days` and `day_sums` draw simulated ward
days from a pool of patients summarised one row each, so that many days can be drawn without regenerating patients.

Conventions. Days run along the second-to-last axis of a (…, days, m) array of m daily statistics; leading axes are separate
simulated wards (streams). Day 1 is the first day watched. A missing daily number (NaN) leaves every running sum as it was."""
from __future__ import annotations

import numpy as np

__all__ = ["patient_table", "day_stats", "ward_days", "day_sums", "reference_z", "cusum_alarms", "first_alarm", "alarm_rate"]

SIDES = ("both", "up", "down")


def patient_table(ids, X, y, flag) -> np.ndarray:
    """One row per patient: each input's sum and count of readings, then event hours, events flagged, other hours, false flags.

    🗣️ Plain: boil each patient's day down to a handful of counts: for each vital sign, the readings added up and how many
    there were; how many hours they were deteriorating and in how many of those the alert rang; how many other hours and in how
    many of those it rang anyway (false alerts). A ward day's figures are then these counts added over its patients.
    💻 Developer: ids (n_hours,) patient numbers 0…P−1; X (n_hours, m) readings, NaN where missing; y (n_hours,) 1 in an event
    hour; flag (n_hours,) the alert's 0/1. Returns (P, 2m + 4): [sum₁, n₁, …, sum_m, n_m, event hours, flagged events, other
    hours, false flags], NaN readings left out of both sum and count. O(n_hours · m).
    🔬 Technical: for patient i, Σ_t x_itj·1[x_itj observed], Σ_t 1[observed], Σ_t y_it, Σ_t y_it·f_it, Σ_t (1 − y_it),
    Σ_t (1 − y_it)·f_it: sufficient for every ratio statistic of a group of patients (`day_stats`).

    Hand-derived: ids [0, 0, 1], X [[1], [nan], [5]], y [1, 0, 0], flag [1, 1, 0] → [[1, 1, 1, 1, 1, 1], [5, 1, 0, 0, 1, 0]].
    """
    ids, X = np.asarray(ids, int), np.asarray(X, float)
    y, f = np.asarray(y, float), np.asarray(flag, float)
    if X.ndim != 2 or not len(ids) == len(X) == len(y) == len(f):
        raise ValueError("X must be (n_hours, m) and ids, y, flag one entry per hour")
    P, ok = ids.max() + 1, ~np.isnan(X)
    cols = []
    for j in range(X.shape[1]):
        cols += [np.bincount(ids, np.where(ok[:, j], X[:, j], 0), P), np.bincount(ids, ok[:, j], P)]
    cols += [np.bincount(ids, y, P), np.bincount(ids, y * f, P), np.bincount(ids, 1 - y, P), np.bincount(ids, (1 - y) * f, P)]
    return np.column_stack(cols)


def day_stats(S) -> np.ndarray:
    """A day's monitoring statistics from its totals: each input's mean reading, the miss rate, the false-alert rate.

    🗣️ Plain: from the day's added-up counts, three kinds of figure: the average of each vital sign over every reading taken
    that day (input monitoring, known at once); the share of deteriorating hours the alert did not ring for (misses, 1 −
    sensitivity); and the share of other hours it rang for anyway (false alerts, 1 − specificity). The last two need to know
    who deteriorated, so in practice they arrive only once each patient's course is clear.
    💻 Developer: S (…, 2m + 4) day totals in `patient_table`'s layout. Returns (…, m + 2): m input means, then miss rate, then
    false-alert rate; NaN where a denominator is 0. O(m) per day.
    🔬 Technical: x̄_j = Σ sum_j / Σ n_j; miss = 1 − TP / P; false alerts = FP / N; ratios of totals, so each patient-hour
    weighs the same and a patient with more hours weighs more.

    Hand-derived: S [1, 1, 1, 1, 1, 1] + [5, 1, 0, 0, 1, 0] = [6, 2, 1, 1, 2, 1] → [3, 0, 0.5]; with no event hours
    [6, 2, 0, 0, 2, 1] → [3, nan, 0.5].
    """
    S = np.asarray(S, float)
    m = (S.shape[-1] - 4) // 2
    if S.shape[-1] != 2 * m + 4 or m < 1:
        raise ValueError("S must hold 2m + 4 columns, as patient_table makes them")
    with np.errstate(invalid="ignore", divide="ignore"):
        means = S[..., 0:2 * m:2] / S[..., 1:2 * m:2]
        miss = np.where(S[..., -4] > 0, 1 - S[..., -3] / S[..., -4], np.nan)
        fa = np.where(S[..., -2] > 0, S[..., -1] / S[..., -2], np.nan)
    return np.concatenate([means, miss[..., None], fa[..., None]], -1)


def ward_days(rng, events, others, rate, n_per_day: int, n_streams: int) -> np.ndarray:
    """Which pooled patients fill each simulated ward day: each bed holds an event patient with chance `rate`, else another.

    🗣️ Plain: a ward of n beds, refilled every day. For each bed, toss a weighted coin: with chance `rate` it gets a patient who
    will deteriorate, drawn from the pile of such patients; otherwise a patient from the other pile. Raising `rate` from one day on
    changes the ward's case mix from that day without changing what any one patient looks like.
    💻 Developer: events, others are 1-D arrays of row numbers into a per-patient table; rate is a number or a (days,) array (one
    share per day). Returns an int array (n_streams, days, n_per_day), drawn with replacement. O(streams · days · n) time and memory.
    🔬 Technical: beds are independent; the event count on a day is Binomial(n, rate_d) and, given status, each patient is a
    uniform draw from that status's pool, so P(X | status) is the pool's own and only P(status) moves with rate (label shift).

    Hand-derived: rate 0 fills every bed from `others`, rate 1 every bed from `events`: events [7], others [3], rate [0, 1], n 2,
    one stream → [[[3, 3], [7, 7]]].
    """
    events, others = np.asarray(events), np.asarray(others)
    r = np.atleast_1d(np.asarray(rate, float))
    if len(events) == 0 or len(others) == 0 or ((r < 0) | (r > 1)).any():
        raise ValueError("both pools need at least one patient and every rate must lie in [0, 1]")
    shape = (n_streams, len(r), n_per_day)
    ev = rng.random(shape) < r[None, :, None]
    return np.where(ev, events[rng.integers(0, len(events), shape)], others[rng.integers(0, len(others), shape)])


def day_sums(table, idx, chunk: int = 20000) -> np.ndarray:
    """Each simulated day's totals: the per-patient rows of `table` added up over the patients `idx` names for that day.

    🗣️ Plain: each patient's day is already boiled down to a few counts (hours watched, readings added up, alerts that were
    right or wrong). A ward day's figures are those counts added over the patients on the ward that day.
    💻 Developer: table (n_patients, q); idx (…, n_per_day) int row numbers. Returns (…, q) = table[idx].sum(−2), worked out
    `chunk` days at a time to bound memory at chunk · n_per_day · q numbers. O(idx.size · q).
    🔬 Technical: every daily statistic used here (a mean reading, a miss rate) is a ratio of two such totals, so the day's
    statistic is exact for the drawn patients, with no averaging of per-patient ratios.

    Hand-derived: table [[1, 0], [0, 1], [2, 2]], idx [[0, 2], [1, 1]] → [[3, 2], [0, 2]].
    """
    T, idx = np.asarray(table, float), np.asarray(idx)
    flat = idx.reshape(-1, idx.shape[-1])                                  # one row per day
    out = np.concatenate([T[flat[i:i + chunk]].sum(-2) for i in range(0, len(flat), chunk)])
    return out.reshape(idx.shape[:-1] + (T.shape[1],))


def reference_z(stat, n_ref: int) -> np.ndarray:
    """Each day after the reference period, in units of the reference period's day-to-day spread: (x − mean) / SD.

    🗣️ Plain: before watching, record the alert's daily figures for a while when nothing is known to have changed. That period
    says what a usual day looks like and how much one day differs from the next. Every later day is then scored as how many of
    those usual differences it sits above (positive) or below (negative) the usual level.
    💻 Developer: stat (…, days, m) or (days,); the first n_ref days are the reference. Returns (…, days − n_ref, m) (or 1-D):
    (stat[n_ref:] − nanmean(ref)) / nanstd(ref, ddof=1), per stream and per statistic. NaN days stay NaN. O(days · m).
    🔬 Technical: z_t = (x_t − x̄_ref) / s_ref. With x̄ and s estimated from R days, z_t is not exactly standard normal even
    when nothing changes: its spread carries the estimation error of s, of relative size about 1/√(2(R − 1)), which shifts the
    false-alarm rate of any rule built on z away from its value for known parameters.

    Hand-derived: stat [1, 3, 5, 7], n_ref 2: mean 2, SD √2 → [3/√2, 5/√2] = [2.12132034, 3.53553391].
    """
    x = np.asarray(stat, float)
    one = x.ndim == 1
    if one:
        x = x[:, None]
    if not 2 <= n_ref < x.shape[-2]:
        raise ValueError("the reference needs at least 2 days and must leave at least one day to watch")
    ref = x[..., :n_ref, :]
    z = (x[..., n_ref:, :] - np.nanmean(ref, -2, keepdims=True)) / np.nanstd(ref, -2, ddof=1, keepdims=True)
    return z[:, 0] if one else z


def cusum_alarms(z, k: float = 0.5, h: float = 4.0, sides="both", restart: bool = True) -> dict:
    """Days on which any of Page's running sums reaches the line h; after a ring, every sum starts again from zero.

    🗣️ Plain: for each daily figure keep a running tally. Each day add how far the figure sits above usual, less a small
    allowance k, and never let the tally fall below zero; ordinary ups and downs keep emptying it, a lasting rise fills it. A
    second tally does the same for falls. Ring when any tally reaches the line h, investigate, and start every tally again. A
    higher line means fewer false rings and later true ones.
    💻 Developer: z (…, days, m) or (days,) daily z-scores; sides 'both', 'up' or 'down', one for all m statistics or a sequence
    of m. Returns {'alarm': (…, days) bool, 'over': (…, days, m) bool, which statistics' sums had reached h that day, 'rise' and
    'fall': the same split by S⁺ and S⁻, so a ring's direction is kept}. NaN leaves a sum unchanged. O(days · m) per stream,
    vectorised across streams.
    🔬 Technical: S⁺_t = max(0, S⁺_{t−1} + z_t − k), S⁻_t = max(0, S⁻_{t−1} − z_t − k), S_0 = 0 (Page 1954); ring at t if any
    S ≥ h, then set every S to 0 when restart. For one statistic with independent N(0, 1) days and a shift of δ, k = δ/2 is the
    classic choice; h sets the average run length with no change (ARL₀, rising roughly exponentially in h) against the delay
    after a shift (rising roughly linearly in h). With m statistics watched, false rings add up across them.

    Hand-derived: z [3, 3, 0], k 0.5, h 2, 'up': S⁺ 2.5 → ring, reset; 2.5 → ring, reset; 0 → [True, True, False]; without
    restart S⁺ runs 2.5, 5, 4.5 → [True, True, True]. z [0, 1, 2, −3], 'both': S⁺ 0, 0.5, 2 → ring at day 3; then S⁻ 2.5 →
    ring at day 4 → [False, False, True, True]; 'rise' true on day 3 only, 'fall' on day 4 only.
    """
    x = np.asarray(z, float)
    one = x.ndim == 1
    if one:
        x = x[:, None]
    m = x.shape[-1]
    sd = np.array([sides] * m if isinstance(sides, str) else list(sides))
    if sd.shape != (m,) or not np.isin(sd, SIDES).all():
        raise ValueError(f"sides must be one of {SIDES} or a sequence of them, one per statistic")
    use_u, use_d = np.isin(sd, ("both", "up")), np.isin(sd, ("both", "down"))
    u = np.zeros(x.shape[:-2] + (m,))
    d = np.zeros_like(u)
    rise = np.zeros(x.shape, bool)
    fall = np.zeros(x.shape, bool)
    for t in range(x.shape[-2]):
        zt = x[..., t, :]
        miss = np.isnan(zt)
        u = np.where(miss, u, np.where(use_u, np.maximum(0, u + np.nan_to_num(zt) - k), 0))
        d = np.where(miss, d, np.where(use_d, np.maximum(0, d - np.nan_to_num(zt) - k), 0))
        rise[..., t, :], fall[..., t, :] = u >= h, d >= h
        if restart:
            ring = (rise[..., t, :] | fall[..., t, :]).any(-1, keepdims=True)
            u, d = np.where(ring, 0, u), np.where(ring, 0, d)
    over = rise | fall
    return {"alarm": over.any(-1), "over": over, "rise": rise, "fall": fall}


def first_alarm(alarm, delay: int = 0) -> np.ndarray:
    """Days to detection: the day number (1 = first day watched) of the first ring, plus any delay; infinite if none rang.

    🗣️ Plain: count the days from the change to the first ring. When the figures a ring rests on arrive late (outcomes known
    only once each patient's course is clear), add that wait: the ring cannot come before the data does.
    💻 Developer: alarm (…, days) bool. Returns float (…): argmax + 1 + delay where any ring, inf elsewhere. O(days).
    🔬 Technical: with the change on day 1 and the running sums at zero, this is the zero-state run length; its mean over
    streams is the ARL₁ (average run length after a change), its distribution right-censored at the number of days watched.

    Hand-derived: [False, False, True, True] → 3; with delay 2 → 5; [False, False] → inf.
    """
    a = np.asarray(alarm, bool)
    return np.where(a.any(-1), a.argmax(-1) + 1.0 + delay, np.inf)


def alarm_rate(alarm, per: int = 365) -> np.ndarray:
    """Rings per `per` days watched, for each stream: with no change, false alarms per year.

    🗣️ Plain: on a ward where nothing has changed, every ring is a false alarm, each costing an investigation. Count them over
    the days watched and scale to a year.
    💻 Developer: alarm (…, days) bool. Returns (…) = alarm.sum(−1) · per / days. O(days).
    🔬 Technical: with restart after each ring the rings form a renewal process, so the rate per day tends to 1/ARL₀ as the days
    watched grow; over a finite run it is an estimate with sampling error, and it is a property of the world it was measured in.

    Hand-derived: 2 rings in 730 days, per 365 → 1.0.
    """
    a = np.asarray(alarm, bool)
    return a.sum(-1) * per / a.shape[-1]
