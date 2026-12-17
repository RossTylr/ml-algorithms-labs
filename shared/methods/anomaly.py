"""shared.methods.anomaly — known oddities to look for, and the scores that look (module 10).

Monitor faults and the items that show them (Isolation Forest, 01); the local outlier factor and an illness hidden in a
healthy-looking record (LOF, 01).

datasets.load_vitals holds spikes, stuck values and dropouts at a low rate and no drift. inject_monitor_faults adds spikes,
stuck values and drift at a chosen share of hours, and history_items sets each reading beside the same patient's own last
day. The detectors live elsewhere: ensembles.isolation_* for the forest, scaling.fit_scaler and transform for a Z-score.

For the monitor functions d holds one row per patient-hour, whole stays of equal length, sorted by patient then hour, as
load_vitals returns it. For the LOF functions X holds one row per patient, items already on a common scale.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import norm

__all__ = ["inject_monitor_faults", "history_items", "nearest", "lof_fit", "lof_score", "hide_illness", "cohort_surprise"]

VITALS = ("hr", "rr", "spo2", "sbp", "temp")
_COHORT = {  # load_cohort's segment means for the items LOF uses; its SD rule is max(0.18 * mean, 0.3)
    "healthy": dict(age=38, gp_visits=1, ed_visits=0.1, meds=0.5, sbp=118, hba1c=5.3, egfr=95, ldl=2.8),
    "rising_risk": dict(age=52, gp_visits=3, ed_visits=0.3, meds=2, sbp=134, hba1c=5.9, egfr=85, ldl=3.4),
    "chronic_stable": dict(age=66, gp_visits=6, ed_visits=0.6, meds=5, sbp=138, hba1c=7.1, egfr=70, ldl=2.5),
    "complex": dict(age=74, gp_visits=12, ed_visits=2.2, meds=9, sbp=142, hba1c=7.8, egfr=52, ldl=2.3),
    "frail": dict(age=84, gp_visits=15, ed_visits=3.5, meds=11, sbp=130, hba1c=6.4, egfr=40, ldl=2.0),
}
_ROUNDED = ("age", "gp_visits", "ed_visits", "meds")  # cut off at 0 and recorded in whole numbers


def _stays(d, names) -> dict:
    """Each named column as a patients × hours array; raises unless the stays are whole, equal in length and in order."""
    hours = d.groupby("patient_id", sort=False).size().unique()
    H = int(hours[0])
    if len(hours) != 1 or not (d["hour"].to_numpy().reshape(-1, H) == np.arange(H)).all():
        raise ValueError("d must hold whole stays of equal length, sorted by patient and hour")
    return {v: d[v].to_numpy(float).reshape(-1, H).copy() for v in names}


def inject_monitor_faults(d, share: float = 0.05, seed: int = 42, start: int = 24, spike: float = 60, stuck_hours: int = 6,
                          drift_hours: int = 12, drift_per_hour: float = 3) -> pd.DataFrame:
    """Make a known share of hourly readings faulty: spikes, stuck values and drift, a third of the faulty hours each.

    🗣️ Plain: break the monitor on purpose, and keep a note of when. A spike throws one heart rate 60 beats up or down.
    A stuck sensor repeats one heart rate and one oxygen level for 6 hours. A drifting sensor adds 3 mmHg an hour to the
    blood pressure, or takes it off, for 12 hours.
    💻 Developer: share/3 of the hours from `start` on goes to each kind; events = round(that / event length), each at a
    random stay and hour, redrawn if it would overlap another fault. Returns a copy of d with the readings changed and two
    columns: fault ('none', 'spike', 'stuck', 'drift') and fault_hour (1, 2, … within the event, 0 if none). Raises
    ValueError if the faults do not fit. O(n) memory.
    🔬 Technical: x′ = x + s·A at one hour (spike); x′(t) = x(t₀) for t₀ ≤ t < t₀ + L on hr and spo2 (stuck, so the first
    frozen hour is a true reading); x′(t₀ + k − 1) = x + s·b·k, k = 1, …, L on sbp (drift), s = ±1 with equal chance.
    Spike and stuck are load_vitals' own mechanisms; the drift, and the share, are ASSUMED. Which
    hours are faulty is drawn without looking at the patient, so a fault is as likely in a sick patient as in a well one.

    Hand-derived: 10 stays of 60 hours from hour 24 give 360 hours; share 0.2 gives each kind 0.2/3 · 360 = 24 hours: 24
    spikes, 24/6 = 4 stuck events, 24/12 = 2 drifts, whose last hour is off by 3 · 12 = 36 mmHg.
    """
    A, d, rng = _stays(d, ("hr", "spo2", "sbp")), d.copy(), np.random.default_rng(seed)
    n, H = A["hr"].shape
    kind, step = np.full((n, H), "none", object), np.zeros((n, H), int)
    for name, L in (("drift", int(drift_hours)), ("stuck", int(stuck_hours)), ("spike", 1)):  # longest first, while there is room
        left = int(round(share / 3 * n * (H - start) / L))
        for _ in range(200 * left + 1):
            if not left:
                break
            p, h, s = int(rng.integers(n)), int(rng.integers(start, H - L + 1)), int(rng.choice([-1, 1]))
            at = slice(h, h + L)
            if (kind[p, at] != "none").any():
                continue
            kind[p, at], step[p, at], left = name, np.arange(1, L + 1), left - 1
            if name == "spike":
                A["hr"][p, h] += s * spike
            elif name == "stuck":
                A["hr"][p, at], A["spo2"][p, at] = A["hr"][p, h], A["spo2"][p, h]
            else:
                A["sbp"][p, at] += s * drift_per_hour * np.arange(1, L + 1)
        if left:
            raise ValueError(f"{left} {name} events did not fit: lower the share")
    for v, a in A.items():
        d[v] = a.ravel()
    d["fault"], d["fault_hour"] = kind.ravel(), step.ravel()
    return d


def history_items(d, window: int = 24, names=VITALS) -> pd.DataFrame:
    """Each reading set beside the same patient's own past: how far from usual, and for how many hours unchanged.

    🗣️ Plain: two questions per vital sign that a nurse would ask. How far is this from the patient's usual, the middle
    value of their last 24 hours? And for how many hours has the number on the screen not changed at all?
    💻 Developer: for each v in names, `v from usual` = x[t] − median(x[t − window : t]) (fewer hours near the start, NaN
    at hour 0) and `v unchanged` = the count of hours up to t with x equal to the hour before, 0 if it has just changed.
    Looks only backwards, so it can run live. O(n·window) per vital; returns one row per row of d, usual items first.
    🔬 Technical: u_t = x_t − med(x_{t−w}, …, x_{t−1}) and r_t = (r_{t−1} + 1)·1(x_t = x_{t−1}), r_0 = 0. The median ignores
    a single spike in the window. For continuous readings r_t = 0 almost surely; recording to whole units makes short
    runs ordinary.

    Hand-derived: hr 70, 72, 72, 72, 130 gives from usual NaN, 72 − 70 = 2, 72 − 71 = 1, 72 − 72 = 0, 130 − 72 = 58, and
    unchanged 0, 0, 1, 2, 0.
    """
    usual, same = {}, {}
    for v, a in _stays(d, names).items():
        u, r = np.full(a.shape, np.nan), np.zeros(a.shape)
        for t in range(1, a.shape[1]):
            u[:, t] = a[:, t] - np.median(a[:, max(0, t - window):t], axis=1)
            r[:, t] = np.where(a[:, t] == a[:, t - 1], r[:, t - 1] + 1, 0)
        usual[f"{v} from usual"], same[f"{v} unchanged"] = u.ravel(), r.ravel()
    return pd.DataFrame(usual | same, index=d.index)


def nearest(X, X_new=None, k: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Each patient's k nearest patients in X: how far away they are, and which rows.

    🗣️ Plain: for each patient, find the k patients most like them, nearest first. A patient is never their own neighbour.
    💻 Developer: returns (D, I), both n × k, nearest first; X_new None asks it of X itself with each row left out of its own
    list. Ask once for the largest k you need and slice: D[:, :k], I[:, :k]. D[:, k − 1] is the distance to the k-th nearest,
    the plain global outlier score. A k-d tree: O(n log n) to build, about O(log n + k) a query in few items, towards O(n) in
    many; O(n·k) memory.
    🔬 Technical: N_k(x) = the k points o ∈ X minimising ‖x − o‖₂, ties broken by the tree, so |N_k| = k exactly; Breunig et
    al. (2000) keep every tied point.

    Hand-derived: X = 0, 1, 2, 10 and k = 2 give 0 the distances 1, 2, and 10 the distances 8, 9 to rows 2 and 1.
    """
    X = np.asarray(X, float)
    if not 1 <= k <= len(X) - (X_new is None):
        raise ValueError("k must be at least 1 and no more than the patients available as neighbours")
    tree = cKDTree(X)
    if X_new is not None:
        D, I = tree.query(np.asarray(X_new, float), k, workers=-1)
        return D.reshape(-1, k), I.reshape(-1, k)
    D, I = tree.query(X, k + 1, workers=-1)
    own = I == np.arange(len(X))[:, None]
    own[~own.any(1), -1] = True                       # more than k exact twins: the row itself may not be listed
    return D[~own].reshape(-1, k), I[~own].reshape(-1, k)


def _lrd(D, I, k_distance, step: int = 2000) -> np.ndarray:
    """Local reachability density of each row of D, I; in steps, so that k = 2,000 does not need three n × k tables."""
    return np.concatenate([1 / (np.maximum(k_distance[I[a:a + step]], D[a:a + step]).mean(1) + 1e-10) for a in range(0, len(D), step)])


def lof_fit(X, k: int = 20, near=None) -> dict:
    """Local outlier factor: how crowded each patient's surroundings are, against how crowded their neighbours' are.

    🗣️ Plain: ask how far you must walk to reach your k nearest neighbours, then ask your neighbours how far they must walk
    to reach theirs. If everybody walks about the same, the score is near 1, in the city or in the country. If you walk
    twice as far as your own neighbours do, the score is about 2.
    💻 Developer: near = nearest(X, k=K) with K ≥ k may be passed in and is sliced. Returns {X, k, k_distance, lrd, lof}, the
    last three one value per row of X, each row left out of its own neighbours. O(n·k) after the neighbour search.
    🔬 Technical: reach(x, o) = max(d_k(o), ‖x − o‖), d_k(o) the distance from o to its k-th nearest;
    lrd(x) = 1 / mean over o ∈ N_k(x) of reach(x, o); LOF(x) = mean over o ∈ N_k(x) of lrd(o) / lrd(x). 1e-10 is added to the
    mean, as in scikit-learn, so more than k exact twins score 1, not 0/0.

    Hand-derived: X = 0, 1, 2, 10, k = 2: k-distances 2, 1, 2, 9; lrd 2/3, 1/2, 2/3, 2/17; LOF 7/8, 4/3, 7/8, 119/24 = 4.96.
    """
    X = np.asarray(X, float)
    D, I = nearest(X, k=k) if near is None else (near[0][:, :k], near[1][:, :k])
    kd = D[:, -1].copy()
    lrd = _lrd(D, I, kd)
    return {"X": X, "k": k, "k_distance": kd, "lrd": lrd, "lof": lrd[I].mean(1) / lrd}


def lof_score(model: dict, X_new, near=None) -> np.ndarray:
    """LOF of new patients against the batch the model was fitted on; new patients are never each other's neighbours.

    🗣️ Plain: each new patient is compared with past patients only, so what one scores does not depend on who else is new.
    💻 Developer: near = nearest(model["X"], X_new, K) with K ≥ k may be passed in and is sliced. Returns one score per row of
    X_new; higher is odder. O(n_new·k) after the neighbour search.
    🔬 Technical: LOF(x) = mean over o ∈ N_k(x) ⊂ X of lrd(o) / lrd(x), with d_k(o) and lrd(o) as fitted. This is
    scikit-learn's LocalOutlierFactor(novelty=True), whose score_samples is −LOF.

    Hand-derived: against X = 0, 1, 2, 10 with k = 2, a new patient at 4 reaches 2 and 1 at 2 and 3, so lrd = 2/5 and
    LOF = (7/12)/(2/5) = 35/24 = 1.46.
    """
    k = model["k"]
    D, I = nearest(model["X"], X_new, k) if near is None else (near[0][:, :k], near[1][:, :k])
    return model["lrd"][I].mean(1) / _lrd(D, I, model["k_distance"])


def hide_illness(d, n: int, seed: int = 42, items=("sbp", "hba1c", "egfr", "ldl"), host: str = "healthy",
                 source=("chronic_stable", "complex", "frail")) -> pd.DataFrame:
    """Give n healthy patients the test results of ill ones, and keep a note of who: an illness the record does not show.

    🗣️ Plain: pick some healthy people and swap their test results for those of people who are ill. Each result is one that
    somebody really has; it is only out of place beside the rest of the record: young, few visits, few medicines.
    💻 Developer: d as load_cohort returns it. Draws n rows of segment `host` and n of the `source` segments, each without
    replacement, and copies `items` from the second to the first, all together. Returns a copy with one more column,
    hidden_from: the segment the results came from, 'none' for everybody else. Raises ValueError if there are too few rows.
    🔬 Technical: (x_who, x_items) ~ p(x_who | host) · p(x_items | s), s drawn in proportion to the source segments' sizes. The
    marginal of every item stays inside the cohort's own range; only the joint is new. The mechanism and n are ASSUMED:
    load_cohort has no such patients.

    Hand-derived: one healthy and one frail patient, n = 1: the healthy one's four results become the frail one's, nothing
    else changes, and hidden_from is 'frail', 'none'.
    """
    d, rng, seg = d.copy(), np.random.default_rng(seed), d["segment"].to_numpy()
    to, frm = np.flatnonzero(seg == host), np.flatnonzero(np.isin(seg, list(source)))
    if n > min(len(to), len(frm)):
        raise ValueError("too few patients in the host or the source segments")
    to, frm = rng.choice(to, n, replace=False), rng.choice(frm, n, replace=False)
    tag = np.full(len(d), "none", object)
    tag[to] = seg[frm]
    for v in items:
        x = d[v].to_numpy(float).copy()
        x[to] = x[frm]
        d[v] = x
    d["hidden_from"] = tag
    return d


def cohort_surprise(d, items=tuple(_COHORT["healthy"])) -> np.ndarray:
    """How surprising each recorded item is for a patient of that segment, by load_cohort's own recipe.

    🗣️ Plain: the made-up patients come from a known recipe, so for each group of patients the true chance of every value can
    be worked out instead of guessed. A value that is common in the patient's own group scores low, a rare one high.
    💻 Developer: d needs `segment` and the items; returns one column per item, −2 log p. Add up the columns you want. To
    compare patients of different segments, take each segment's own average away first: a segment with wider spreads has a
    higher average. Copies the means in datasets.load_cohort; the test fails if the two part. O(n · items).
    🔬 Technical: −2 log p(x_j | s), with μ = μ_sj and σ = max(0.18 μ, 0.3). For sbp, hba1c, egfr, ldl p is the normal density,
    so the value is ((x − μ)/σ)² + log(2πσ²). For age, visits and medicines p is the chance of the whole number recorded:
    Φ((x + ½ − μ)/σ) − Φ((x − ½ − μ)/σ), and Φ((½ − μ)/σ) at 0. Items are independent given s, so columns add up to
    −2 log p(x | s).

    Hand-derived: a healthy patient. No emergency visit, mean 0.1: Φ(0.4/0.3) = 0.9088, −2 log 0.9088 = 0.191; one visit:
    Φ(1.4/0.3) − 0.9088 = 0.0912, 4.789. eGFR 95, the mean, σ = 17.1: log(2π · 17.1²) = 7.516.
    """
    seg, out = d["segment"].to_numpy(), np.empty((len(d), len(items)))
    for j, v in enumerate(items):
        mu = np.array([_COHORT[s][v] for s in seg], float)
        sd, x = np.maximum(0.18 * mu, 0.3), d[v].to_numpy(float)
        if v not in _ROUNDED:
            out[:, j] = -2 * norm.logpdf(x, mu, sd)
            continue
        a, b = np.where(x > 0, (x - 0.5 - mu) / sd, -np.inf), (x + 0.5 - mu) / sd
        a, b = np.where(a > 0, -b, a), np.where(a > 0, -a, b)      # work in the lower tail, where logcdf keeps its digits
        out[:, j] = -2 * (norm.logcdf(b) + np.log1p(-np.exp(norm.logcdf(a) - norm.logcdf(b))))
    return out
