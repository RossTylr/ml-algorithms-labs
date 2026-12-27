"""shared.methods.anomaly — known oddities to look for, and the scores that look (module 10).

Monitor faults and the items that show them (Isolation Forest, 01); the local outlier factor and an illness hidden in a
healthy-looking record (LOF, 01); two boundaries around normal readings, the one-class SVM and the elliptic envelope (02);
the scores that take one item at a time: Grubbs' test, HBOS, COPOD and ECOD (03); strips of each patient's last hours for
an autoencoder to redraw (last_hours; the network is in autoencoders); and several detectors run as one team, with SUOD's
three shortcuts (04). The Z-score and Tukey's fences are in scaling.fit_scaler and wrangling.tukey_fence.

datasets.load_vitals holds spikes, stuck values and dropouts at a low rate and no drift. inject_monitor_faults adds spikes,
stuck values and drift at a chosen share of hours, and history_items sets each reading beside the same patient's own last
day. The detectors live elsewhere: ensembles.isolation_* for the forest, scaling.fit_scaler and transform for a Z-score.

For the monitor functions d holds one row per patient-hour, whole stays of equal length, sorted by patient then hour, as
load_vitals returns it. For the LOF functions X holds one row per patient, items already on a common scale. For the two
boundaries X holds one row per reading; the one-class SVM needs a common scale too, the envelope does not.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import chi2, norm
from scipy.stats import t as t_law

from .classification import _svm_step, svm_kernel
from .manifold import rp_matrix, rp_transform

__all__ = ["inject_monitor_faults", "history_items", "last_hours", "nearest", "lof_fit", "lof_score", "hide_illness", "cohort_surprise",
           "one_class_svm_fit", "one_class_svm_score", "envelope_fit", "mahalanobis_sq", "vitals_law", "grubbs_critical",
           "grubbs", "hbos_fit", "hbos_score", "tails_fit", "tail_surprise", "copod_score", "ecod_score",
           "team_fit", "team_score", "share_jobs"]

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


def last_hours(d, hours: int = 12, names=VITALS) -> np.ndarray:
    """One row per reading: the same patient's last few hours laid side by side, oldest first within each vital.

    🗣️ Plain: instead of one column of an observation chart, hand over a strip of it: the newest hour and the hours just
    before it, for every vital sign. One strip ends at each hour, as soon as the stay is long enough to fill it.
    💻 Developer: a sliding window over each stay; returns (patients · (H − hours + 1)) × (len(names) · hours), in the order
    of d's rows with hour ≥ hours − 1. Columns run vital by vital, so .reshape(-1, len(names), hours)[:, :, -1] is the
    newest hour. Looks only backwards, so it can run live. NaN in, NaN out. O(rows · names · hours) memory.
    🔬 Technical: x_t ↦ (x_{j, t−w+1}, …, x_{j, t})_{j = 1…p} ∈ ℝ^{p·w}. Windows of one patient share w − 1 of their w
    hours, so rows are far from independent.

    Hand-derived: hr 1, 2, 3 and rr 7, 8, 9 with hours = 2 give [1, 2, 7, 8] and [2, 3, 8, 9]; with hours = 1, one row per
    hour, [1, 7], [2, 8], [3, 9].
    """
    A = np.stack(list(_stays(d, names).values()), 1)                                     # patients × vitals × hours
    if not 1 <= hours <= A.shape[2]:
        raise ValueError("hours must lie between 1 and the length of a stay")
    w = np.lib.stride_tricks.sliding_window_view(A, hours, axis=2)                       # … × ends × hours
    return w.transpose(0, 2, 1, 3).reshape(-1, A.shape[1] * hours).copy()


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


def one_class_svm_fit(X, nu: float = 0.05, gamma: float = 0.2, tol: float = 1e-3, max_iter: int = 1_000_000) -> dict:
    """One-class support vector machine: a boundary around most of the past readings, with no examples of illness.

    🗣️ Plain: every past reading may cast a vote for "this looks like us", and votes fade with distance. The program gives
    each reading as little say as it can while keeping the total fixed, so only readings on the rim keep a say. nu is the
    largest share of past readings that may be left outside. gamma sets how fast a vote fades: small draws a smooth
    outline, large hugs each little group of readings.
    💻 Developer: K = svm_kernel(X, X, 'rbf', gamma); start with the first nu·n readings at full say; then the same
    two-at-a-time step and second-order choice of pair as classification.svm_fit, with no labels and no linear term.
    Returns {X_sv, coef, rho, alpha, sv, nu, gamma, slack, n_iter, converged}; alpha sums to 1. The solver stops within slack of
    the optimum, so call a reading outside when its score is above slack, not above 0. O(n²) memory, O(n) an iteration.
    🔬 Technical: min_{w, ξ, ρ} ½‖w‖² + (1/νn) Σ ξᵢ − ρ s.t. w·φ(xᵢ) ≥ ρ − ξᵢ, ξᵢ ≥ 0 (Schölkopf et al. 2001). Dual
    min_α ½ αᵀKα s.t. 0 ≤ αᵢ ≤ 1/(νn), Σαᵢ = 1. Outside ⇒ αᵢ = 1/(νn), so the share outside is at most ν and the share
    of support vectors at least ν. Solved as LIBSVM does, on α′ = νn·α in [0, 1], to tolerance tol on that scale. ρ is the
    mean of (Kα)ᵢ over 0 < αᵢ < 1/(νn), else the midpoint of the interval the KKT conditions allow.

    Hand-derived: X = 0, 1, 2, gamma = ln 2, so K is 1/2 between neighbours and 1/16 between the ends. nu = 2/3 (α at most 1/2):
    α = 8/17, 1/17, 8/17 makes all three (Kα)ᵢ = 9/17 = ρ. nu = 0.8 (α at most 5/12): α = 5/12, 1/6, 5/12; the middle one sets
    ρ = 1 − 5/12 = 7/12 and both ends, at 101/192, are outside: 2/3 of the readings, under 0.8.
    """
    X = np.asarray(X, float)
    n = len(X)
    if not 0 < nu <= 1:
        raise ValueError("nu must lie in (0, 1]")
    Q, total = svm_kernel(X, X, "rbf", gamma=gamma), nu * n
    a, one, QD = np.zeros(n), np.ones(n), np.ones(n)
    a[:int(total)] = 1
    if int(total) < n:
        a[int(total)] = total - int(total)
    G, it, converged = Q @ a, 0, False
    while it < max_iter:
        v = -G
        vu = np.where(a < 1, v, -np.inf)
        i = int(vu.argmax())
        if vu[i] - np.where(a > 0, v, np.inf).min() < tol:
            converged = True
            break
        quad = np.maximum(2 - 2 * Q[i], 1e-12)
        _svm_step(a, G, Q, QD, one, one, i, int(np.where((a > 0) & (v < vu[i]), -((vu[i] - v) ** 2) / quad, np.inf).argmin()))
        it += 1
    free = (a > 0) & (a < 1)
    rho = G[free].mean() if free.any() else (G[a >= 1].max() + np.min(G[a <= 0], initial=np.inf)) / 2 if (a <= 0).any() else G.max()
    sv = np.flatnonzero(a > 0)
    return {"X_sv": X[sv], "coef": a[sv] / total, "rho": float(rho / total), "alpha": a / total, "sv": sv, "nu": nu, "gamma": gamma,
            "slack": tol / total, "n_iter": it, "converged": converged}


def one_class_svm_score(model: dict, X) -> np.ndarray:
    """How far outside the one-class boundary each reading lies: above 0 is outside.

    🗣️ Plain: add up the votes of the rim readings for the new one and take them from the total a reading on the boundary
    gets. Few votes, high score.
    💻 Developer: rho − svm_kernel(X, X_sv, 'rbf', gamma) @ coef, in steps of 20,000 rows. O(n_new · n_sv · d).
    🔬 Technical: −f(x) with f(x) = Σᵢ αᵢ K(xᵢ, x) − ρ. scikit-learn's OneClassSVM.decision_function is νn·f(x).

    Hand-derived: with one past reading at 0, nu = 1 and gamma = ln 2, α = 1 and ρ = 1: a reading at 1 scores 1 − 1/2 = 1/2.
    """
    X, g = np.asarray(X, float), model["gamma"]
    return np.concatenate([model["rho"] - svm_kernel(X[a:a + 20000], model["X_sv"], "rbf", gamma=g) @ model["coef"] for a in range(0, len(X), 20000)])


def mahalanobis_sq(X, mean, cov) -> np.ndarray:
    """Squared Mahalanobis distance: how far a reading is from the average, each direction in its own usual spread.

    🗣️ Plain: a nurse does not weigh 2 degrees of fever like 2 beats of heart rate. Measure every gap in units of how much
    that item usually varies, allow for items that usually move together, square and add up.
    💻 Developer: D = X − mean; sum over columns of D · solve(cov, Dᵀ)ᵀ. O(p³ + n·p²).
    🔬 Technical: d²(x) = (x − μ)ᵀ Σ⁻¹ (x − μ). If x ~ N_p(μ, Σ), d² ~ χ²_p, so P(d² > χ²_{p, 1−a}) = a.

    Hand-derived: mean 0, cov [[2, 1], [1, 2]], whose inverse is [[2, −1], [−1, 2]]/3: (1, 1) scores 2/3 and (1, −1) 2.
    """
    D = np.asarray(X, float) - np.asarray(mean, float)
    return (D * np.linalg.solve(np.asarray(cov, float), D.T).T).sum(1)


def envelope_fit(X, robust: bool = False, keep: float = 0.5, starts: int = 100, seed: int = 42) -> dict:
    """The elliptic envelope: an average and a spread, so that 'normal' is everything inside one egg-shaped outline.

    🗣️ Plain: the plain version averages all past readings. The robust version first looks for the most tightly packed part
    of them (half, unless told otherwise), measures the average and the spread there, then takes back in whatever fits.
    Odd readings cannot drag the average if they are never in the packed part.
    💻 Developer: robust=False: mean and np.cov. robust=True, FastMCD: from each of `starts` random p + 1 rows take two
    C-steps (distances → keep the h nearest → mean, cov); run the ten lowest determinants to a standstill; scale up for
    having kept only the middle; refit on rows with d² below the 0.975 point of χ²_p, scale again. Returns {mean, cov, kept (the
    rows the final fit used), core (the h rows), robust}. O(starts · n · p²).
    🔬 Technical: minimum covariance determinant (Rousseeuw and Van Driessen 1999): the h-subset with the smallest
    det(S_h), h = ⌈keep·n⌉. A C-step never raises det. The consistency factor for a share q of N_p is
    q / F_{χ²_{p+2}}(χ²_{p,q}). With h near n/2 the estimate survives just under half of the rows being arbitrary. The search is
    random, so the global minimum is likely, not certain.

    Hand-derived: X = 0, 1, 2, 3, 100, keep 0.6: h = 3, and 0, 1, 2 (or 1, 2, 3) has variance 2/3 (divisor h); the plain
    mean is 21.2. Consistency factor for p = 2, q = 1/2: χ²_{2, 1/2} = 2 ln 2, F_{χ²_4}(2 ln 2) = (1 − ln 2)/2 = 0.15343, so 3.2589.
    """
    X = np.asarray(X, float)
    n, p = X.shape
    if not robust:
        return {"mean": X.mean(0), "cov": np.cov(X, rowvar=False).reshape(p, p), "kept": np.ones(n, bool), "core": np.ones(n, bool), "robust": False}
    h, rng = int(np.ceil(keep * n - 1e-9)), np.random.default_rng(seed)
    if not p < h <= n:
        raise ValueError("keep must leave more rows than items and no more than all of them")
    est = lambda rows: (X[rows].mean(0), np.cov(X[rows], rowvar=False, bias=True).reshape(p, p))
    factor = lambda q: q / chi2.cdf(chi2.ppf(q, p), p + 2) if q < 1 else 1.0

    def step(m, S):
        rows = np.argpartition(mahalanobis_sq(X, m, S), h - 1)[:h]
        return rows, *est(rows)
    runs = []
    for _ in range(starts):
        rows = rng.choice(n, p + 1, replace=False)
        m, S = est(rows)
        while np.linalg.slogdet(S)[1] < -50 and len(rows) < n:         # a flat start: add rows until it has volume
            rows = np.append(rows, rng.choice(np.setdiff1d(np.arange(n), rows)))
            m, S = est(rows)
        for _ in range(2):
            rows, m, S = step(m, S)
        runs.append((np.linalg.det(S), rows, m, S))
    best = None
    for det, rows, m, S in sorted(runs, key=lambda r: r[0])[:10]:
        while True:
            new, m2, S2 = step(m, S)
            if np.linalg.det(S2) >= det * (1 - 1e-12):
                break
            rows, m, S, det = new, m2, S2, np.linalg.det(S2)
        if best is None or det < best[0]:
            best = det, rows, m, S
    core = np.zeros(n, bool)
    core[best[1]] = True
    kept = mahalanobis_sq(X, best[2], best[3] * factor(h / n)) <= chi2.ppf(0.975, p)
    m, S = est(np.flatnonzero(kept))
    return {"mean": m, "cov": S * factor(0.975), "kept": kept, "core": core, "robust": True}


def vitals_law() -> tuple[np.ndarray, np.ndarray]:
    """The true average and spread of a stable patient's reading, by load_vitals' own recipe: the answer to check against.

    🗣️ Plain: the made-up patients come from a known recipe, so the outline a perfect envelope would draw can be worked out
    instead of estimated.
    💻 Developer: returns (mean, cov) for hr, rr, spo2, sbp, temp. Copies the numbers in datasets.load_vitals; the test fails
    if the two part. Hold for a patient and an hour picked at random, before deterioration, with no monitor fault.
    🔬 Technical: x = b + a·sin(2πh/24) + e, b ~ N(μ, diag σ_b²), e ~ N(0, diag σ_e²), recorded to a step r. Over whole days
    E sin = 0 and E sin² = ½, so Σ = diag(σ_b² + σ_e² + r²/12) + ½aaᵀ. Almost, not exactly, Gaussian: sin of a random hour is
    not. SpO2's cap at 100 is ignored.

    Hand-derived: hr: 8² + 3² + 1/12 + 3²/2 = 77.583; hr with sbp: ½ · 3 · 5 = 7.5.
    """
    b, a, e, r = (np.array(v, float) for v in ((8, 2, 1.2, 12, 0.25), (3, 0.8, -0.3, 5, 0.2), (3, 1, 0.6, 5, 0.15), (1, 1, 0.1, 1, 0.1)))
    return np.array([78, 16, 96.5, 125, 36.8]), np.diag(b ** 2 + e ** 2 + r ** 2 / 12) + np.outer(a, a) / 2


def grubbs_critical(n, alpha: float = 0.05):
    """Grubbs' line: how many SDs from its own group's average the furthest of n readings may lie before we call it odd.

    🗣️ Plain: the furthest of a thousand patients is further out than the furthest of ten, with nobody ill. So the line has
    to move out as the group grows. It is set so that a group with nobody odd in it is wrongly called 1 time in 20.
    💻 Developer: vectorised over n ≥ 3; alpha is for the whole group, both sides. Testing m vital signs: pass alpha/m. O(1).
    🔬 Technical: G* = (n − 1)/√n · √(t²/(n − 2 + t²)), t the 1 − α/(2n) point of Student's t with n − 2 degrees of freedom
    (Grubbs 1950, 1969), for n independent normal readings. A Bonferroni bound over the n readings, so the true error rate is at
    most α, and almost α in practice. G itself can never exceed (n − 1)/√n.

    Hand-derived: n = 3: one degree of freedom, t = tan(π(½ − α/6)); α = 0.05: t = 38.188, and G* = (2/√3)·√(t²/(1 + t²)) =
    1.1543. Printed tables give 2.290 for n = 10.
    """
    n = np.asarray(n, float)
    t2 = t_law.ppf(1 - alpha / (2 * n), n - 2) ** 2
    out = (n - 1) / np.sqrt(n) * np.sqrt(t2 / (n - 2 + t2))
    return float(out) if out.ndim == 0 else out


def grubbs(x, alpha: float = 0.05) -> dict:
    """Grubbs' test: is the furthest reading in this group too far out to belong to it?

    🗣️ Plain: take one round of readings, find the patient furthest from the average, and ask whether a group of that size
    often has somebody that far out. It names one patient at most. Two odd patients can hide each other, since both stretch
    the SD they are measured with.
    💻 Developer: x is one vital sign for one group. Returns {G, line, index, outlier, z}; z holds every reading's signed
    distance in SDs (divisor n − 1), index the row of the largest. O(n). No spread at all: G = 0.
    🔬 Technical: G = max_i |x_i − x̄|/s, against grubbs_critical(n, alpha). The reading under test is in x̄ and s, so
    G ≤ (n − 1)/√n whatever its value: for n = 10 that is 2.85, and a rule "flag beyond 3" can never fire.

    Hand-derived: nine 0s and one 10: x̄ = 1, s = √10, G = 9/√10 = 2.846, the largest possible; beyond 2.290. With two 10s
    among ten, x̄ = 2, s = √(160/9) = 4.216, G = 8/4.216 = 1.897: not beyond, so nobody is called.
    """
    x = np.asarray(x, float)
    s = x.std(ddof=1)
    z = (x - x.mean()) / (s if s > 0 else 1.0)
    i = int(np.abs(z).argmax())
    G, line = float(np.abs(z[i])), grubbs_critical(len(x), alpha)
    return {"G": G, "line": line, "index": i, "outlier": G > line, "z": z}


def hbos_fit(X, bins: int = 10) -> dict:
    """Histogram-based outlier score: count past readings in equal-width bins, one histogram for each item.

    🗣️ Plain: draw a bar chart of past readings for each vital sign. A new reading is odd if it lands where the bar is short.
    💻 Developer: returns {lo, hi, width, counts (bins × p)}. O(n·p) time; stores (bins + 2)·p numbers, however many readings.
    🔬 Technical: static histograms of Goldstein and Dengel (2012). Bin edges run from the smallest to the largest past value, so
    one wild value in the past widens every bin.

    Hand-derived: X = 0, 1, 2, 10 with two bins: width 5, counts 3 and 1.
    """
    X = np.asarray(X, float)
    lo, hi = X.min(0), X.max(0)
    width = np.where(hi > lo, (hi - lo) / bins, 1.0)
    at = np.clip(((X - lo) / width).astype(int), 0, bins - 1)
    return {"lo": lo, "hi": hi, "width": width, "counts": np.stack([np.bincount(a, minlength=bins) for a in at.T], 1)}


def hbos_score(model: dict, X) -> np.ndarray:
    """How short the bars are where this patient lands, added up over the items. Higher is odder.

    🗣️ Plain: for each vital sign, how many times shorter is the bar the patient falls in than the tallest bar?
    💻 Developer: O(p) a reading, whatever n was. Returns one score per row.
    🔬 Technical: Σ_j log((max_b c_jb + ½)/(c_j(x_j) + ½)), with c_j = 0 outside the past range. The ½ is ours: the 2012 paper
    scores only the batch it was fitted on, where no bin is empty. Adding logs treats the items as independent.

    Hand-derived: counts 3 and 1: a reading of 1 scores log(3.5/3.5) = 0, 10 scores log(3.5/1.5) = 0.847, and 20, beyond the
    past, log(3.5/0.5) = 1.946; 2,000 scores the same 1.946.
    """
    X, C = np.asarray(X, float), model["counts"]
    at = np.clip(((X - model["lo"]) / model["width"]).clip(0, len(C) - 1).astype(int), 0, len(C) - 1)
    c = np.where((X < model["lo"]) | (X > model["hi"]), 0, np.take_along_axis(C, at, 0))
    return np.log((C.max(0) + 0.5) / (c + 0.5)).sum(1)


def tails_fit(X) -> dict:
    """Past readings put in order, one list for each item: all that COPOD and ECOD need to know.

    🗣️ Plain: line up every past reading from lowest to highest, one line for each vital sign.
    💻 Developer: returns {sorted (n × p), n, skew}. O(p·n log n) once; stores all n·p readings.
    🔬 Technical: the empirical cumulative distribution function F̂_j and the sign of the sample skewness m₃/m₂^1.5 for each j.

    Hand-derived: X = 0, 0, 3: mean 1, m₂ = 2, m₃ = (−1 − 1 + 8)/3 = 2, skew 2/2^1.5 = 0.707.
    """
    X = np.asarray(X, float)
    c = X - X.mean(0)
    m2 = (c ** 2).mean(0)
    return {"sorted": np.sort(X, 0), "n": len(X), "skew": (c ** 3).mean(0) / np.where(m2 > 0, m2, 1.0) ** 1.5}


def tail_surprise(model: dict, X) -> tuple[np.ndarray, np.ndarray]:
    """How rare it is to be this low, and how rare to be this high, for each item; both as −log of a share.

    🗣️ Plain: what share of past readings were this low or lower? And this high or higher? The smaller the share, the bigger
    the surprise. A reading beyond everything in the past gets the same surprise however far beyond it is.
    💻 Developer: returns (left, right), each m × p, by binary search: O(p log n) a reading. Scores do not depend on who else
    is in X.
    🔬 Technical: −log F̂_j(x) with F̂_j(x) = (1 + #{past ≤ x})/(n + 1), and the same with ≥: the new reading is ranked with the
    past, alone. So 0 ≤ surprise ≤ log(n + 1). For past n readings this is the in-batch score of the n + 1st.

    Hand-derived: past 1, 2, 3, 4: at 4 left −log(5/5) = 0, right −log(2/5) = 0.916; at 9 or 900 right −log(1/5) = 1.609.
    """
    X, S, n = np.asarray(X, float), model["sorted"], model["n"]
    le = np.stack([np.searchsorted(s, x, "right") for s, x in zip(S.T, X.T)], 1)
    ge = n - np.stack([np.searchsorted(s, x, "left") for s, x in zip(S.T, X.T)], 1)
    return -np.log((le + 1) / (n + 1)), -np.log((ge + 1) / (n + 1))


def copod_score(model: dict, X) -> np.ndarray:
    """COPOD: add up the surprise of being low on everything, or of being high on everything, and keep the larger.

    🗣️ Plain: three totals for each patient: how rare their lows are, how rare their highs are, and a mix in which each vital
    sign is judged on the side where the past has its longer tail. The largest total counts. A patient with some vital signs
    high and others low has the surprise split between two totals.
    💻 Developer: L, R = tail_surprise(model, X); row-wise max of L.sum, R.sum and the skew-chosen sum. O(p log n) a reading.
    🔬 Technical: max{Σ_j L_j, Σ_j R_j, Σ_j (L_j if skew_j < 0 else R_j)} (Li et al. 2020). The ECOD paper (Li et al. 2022) ends
    in the same formula. Adding logs takes the independence copula; no dependence between items enters.

    Hand-derived: past rows (1, 1), (2, 2), (3, 3), (4, 4); a patient at (0, 9): low total log 5, high total log 5, mixed (no
    skew, so high) log 5: COPOD 1.609, ECOD 2 log 5 = 3.219.
    """
    L, R = tail_surprise(model, X)
    return np.max([L.sum(1), R.sum(1), np.where(model["skew"] < 0, L, R).sum(1)], 0)


def ecod_score(model: dict, X) -> np.ndarray:
    """ECOD as the PyOD library scores it: for each item take the rarer side, then add up.

    🗣️ Plain: for each vital sign ask which is rarer, being this low or being this high; add up the five answers.
    💻 Developer: np.maximum(*tail_surprise(model, X)).sum(1); O(p log n) a reading. PyOD is not installed here, so its rule is
    written from memory, not compared with its output.
    🔬 Technical: Σ_j max(L_j, R_j). The published ECOD takes the maximum after the sums (see copod_score); the library takes it
    before. Never below COPOD. Any one-to-one, order-keeping or order-reversing change of units leaves it unchanged.

    Hand-derived: as in copod_score: (0, 9) scores 2 log 5 = 3.219; (9, 9) scores the same, and there COPOD does too.
    """
    return np.maximum(*tail_surprise(model, X)).sum(1)


def team_fit(Z, learners: dict, project=(), k: int | None = None, stand_in: dict | None = None, seed: int = 42) -> dict:
    """Several detectors taught on the same past readings and put on one scale, with SUOD's two shortcuts if asked.

    🗣️ Plain: ask several nurses with different habits about the same reading. One marks out of 10, another out of 1,000, so
    first turn every mark into "how far above this nurse's usual mark?". Two ways to save time: let a slow nurse work from a
    shortened chart, or let an assistant who has watched that nurse mark the past charts do the marking from then on.
    💻 Developer: learners maps a name to learn(Z, seed) → score function, higher is odder. Names in `project` see the rows
    after a random projection to k columns, each member its own. Names in `stand_in` map to a factory seed → regressor with
    fit(Z, scores) and predict(Z): the detector scores the past, the regressor learns those scores and answers for every new
    reading. Returns {name: {R, score, centre, spread}}. Teaching costs more with a stand-in, never less: the detector is
    taught first. From memory of Zhao et al. (2021); the suod library is not installed here.
    🔬 Technical: member j scores s_j(x) = f_j(R_j x), R_j = I or a k × p Gaussian matrix with E‖Rx‖² = ‖x‖². Pseudo-supervised
    approximation: g_j = argmin_g Σᵢ (g(R_j xᵢ) − f_j(R_j xᵢ))² over the regressor's class. centre and spread are the mean and SD
    (divisor n) of f_j over the past, with or without a stand-in. g_j is only fitted where past readings lie.

    Hand-derived: past −1, 0, 1. Scores |x| are 1, 0, 1: centre 2/3, spread √2/3; scores 10x² are 10, 0, 10: 20/3 and 10√2/3.
    """
    Z, stand_in, team = np.asarray(Z, float), stand_in or {}, {}
    for i, (name, learn) in enumerate(learners.items()):
        R = rp_matrix(Z.shape[1], k or Z.shape[1], seed=seed + i) if name in project else None
        A = Z if R is None else rp_transform(Z, R)
        score = learn(A, seed)
        past = np.asarray(score(A), float)
        if name in stand_in:
            g = stand_in[name](seed)
            g.fit(A, past)
            score = g.predict
        team[name] = {"R": R, "score": score, "centre": past.mean(), "spread": past.std() or 1.0}
    return team


def team_score(team: dict, Z) -> np.ndarray:
    """Every member's verdict on each new reading, in that member's own usual spread; average the row for the team's.

    🗣️ Plain: each nurse says how far above their own usual mark this chart is. The team's verdict is the average.
    💻 Developer: returns n × m, one column per member in the order taught: .mean(1) is the average, .max(1) the loudest voice.
    A reading's score does not depend on who else is in Z.
    🔬 Technical: t_j(x) = (s_j(x) − mean_past s_j) / SD_past s_j; the average is m⁻¹ Σ_j t_j(x). Scores have different
    shapes, so equal spreads do not give equal say far from the past: a squared score grows faster than the rest.

    Hand-derived: past −1, 0, 1 with scores |x| and 10x². A new 2 scores (2 − 2/3)/(√2/3) = 2.828 and (40 − 20/3)/(10√2/3) =
    7.071, average 4.950. Let a tree stand in for 10x²: beyond 1/2 it has seen only 10, so it says 10: 0.707, average 1.768.
    """
    Z = np.asarray(Z, float)
    return np.stack([(np.asarray(m["score"](Z if m["R"] is None else rp_transform(Z, m["R"])), float) - m["centre"]) / m["spread"]
                     for m in team.values()], 1)


def share_jobs(costs, workers: int = 2) -> tuple[list[list[int]], np.ndarray]:
    """Share jobs of known length among workers so that the last one finishes early: longest job first, to whoever is freest.

    🗣️ Plain: two porters, five trolleys. Hand out the heaviest trolley first, and each next one to the porter with the least
    so far. Handing out the first half of the list to one and the rest to the other can leave one waiting.
    💻 Developer: returns (jobs of each worker by index, each worker's total). O(m log m + m·workers). The finish time is
    totals.max(). No sharing beats the longest single job.
    🔬 Technical: Graham's (1969) longest-processing-time rule: makespan ≤ (4/3 − 1/(3t)) times the best possible on t workers.
    SUOD as we remember it balances the sum of the ranks of forecast costs; the aim is the same.

    Hand-derived: costs 7, 5, 4, 3, 3 on two workers: 7 | 5, then 4 to the second (9), 3 to the first (10), 3 to the second (12):
    finish 12. In the order given, three and two: 16. The best possible is 11: 7 + 4 | 5 + 3 + 3.
    """
    costs, jobs, total = np.asarray(costs, float), [[] for _ in range(workers)], np.zeros(workers)
    for j in np.argsort(-costs, kind="stable"):
        w = int(total.argmin())
        jobs[w].append(int(j))
        total[w] += costs[j]
    return jobs, total
