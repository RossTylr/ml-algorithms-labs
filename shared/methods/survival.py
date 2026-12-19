"""shared.methods.survival — time until an event when some patients leave before it: Kaplan-Meier, the log-rank test, Cox's
proportional hazards model and its check, a random survival forest and a neural Cox model (module 28, Survival Analysis,
28.01.01).

Conventions: `time` is follow-up in any unit, `event` is 1 if it ended in the event and 0 if the patient was censored (left,
or the study stopped, before any event). At a tied time events come before censorings, so a patient censored on day t is at
risk on day t. Covariates X are (patients, features); no intercept, which the baseline hazard absorbs.

Cost: everything up to the forest is one sort and cumulative sums, O(n log n + n·p²) a pass."""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2, norm

__all__ = ["km_curve", "km_at", "restricted_mean", "logrank", "cox_fit", "ph_test", "breslow_hazard", "concordance",
           "rsf_fit", "rsf_hazard", "cox_loss_grad", "neural_cox_fit", "neural_cox_score"]

SEED = 42


def _arrays(time, event):
    t, e = np.asarray(time, float), np.asarray(event).astype(int)
    if t.shape != e.shape or t.ndim != 1:
        raise ValueError("time and event must be two lists of the same length")
    return t, e


def _counts(t, e):
    """Distinct event times with the patients at risk and the events at each."""
    u = np.unique(t[e == 1])
    s = np.sort(t)
    return u, len(t) - np.searchsorted(s, u, side="left"), np.bincount(np.searchsorted(u, t[e == 1]), minlength=len(u))


def km_curve(time, event, level: float = 0.95) -> dict:
    """The Kaplan-Meier estimate: the share of patients still event-free at each time, using everyone while they are seen.

    🗣️ Plain: on each day somebody has the event, work out the share of those still being followed who got through that day,
    and multiply the shares together. A patient who leaves early counts in every day up to the day they leave, and in none
    after.
    💻 Developer: at each distinct event time j: n_j at risk, d_j events; S = cumprod(1 − d_j/n_j); Greenwood sum =
    cumsum(d_j/(n_j(n_j − d_j))). Returns {'time', 'at_risk', 'events', 'surv', 'se', 'lo', 'hi', 'median'}; the median is
    the first time S ≤ 0.5 (inf if never). O(n log n).
    🔬 Technical: Ŝ(t) = Π_{t_j ≤ t}(1 − d_j/n_j) (Kaplan and Meier 1958), the nonparametric maximum-likelihood estimate if
    censoring is independent of the event time. Var Ŝ = Ŝ² Σ d_j/(n_j(n_j − d_j)) (Greenwood). The interval is symmetric on
    the log(−log S) scale, which keeps it inside 0 to 1.

    Hand-derived: times 1, 2, 2, 3, 4 with events 1, 1, 0, 1, 0: S = 4/5 = 0.8, then 0.8 × 3/4 = 0.6, then 0.6 × 1/2 = 0.3;
    the variance at time 2 is 0.36 × (1/20 + 1/12) = 0.048; the median is 3.
    """
    t, e = _arrays(time, event)
    u, n, d = _counts(t, e)
    S = np.cumprod(1 - d / n)
    with np.errstate(all="ignore"):
        green = np.cumsum(d / (n * (n - d).astype(float)))
        half = norm.ppf(0.5 + level / 2) * np.sqrt(green) / np.abs(np.log(S))
        lo, hi = S ** np.exp(half), S ** np.exp(-half)
        se = S * np.sqrt(green)
    dead = S <= 0
    below = np.flatnonzero(S <= 0.5 + 1e-12)
    return {"time": u, "at_risk": n, "events": d, "surv": S, "se": np.where(dead, 0.0, se), "lo": np.where(dead, 0.0, lo),
            "hi": np.where(dead, 0.0, hi), "median": u[below[0]] if len(below) else np.inf}


def km_at(curve: dict, at, key: str = "surv"):
    """Read a Kaplan-Meier staircase at any times: the value of the last step at or before each.

    🗣️ Plain: between two event days the curve is flat, so to read it on a given day, look back to the most recent step.
    Before the first step everybody is event-free.
    💻 Developer: searchsorted(curve['time'], at, 'right') − 1; `key` is 'surv', 'lo', 'hi' or 'se'. O(k log n).
    🔬 Technical: the estimate is right-continuous: an event at t lowers Ŝ(t) itself. Before the first event Ŝ = 1 with
    standard error 0.

    Hand-derived: the curve of km_curve's example read at 0.5, 2 and 2.9 gives 1, 0.6 and 0.6.
    """
    i = np.searchsorted(curve["time"], np.asarray(at, float), side="right")
    return np.r_[0.0 if key == "se" else 1.0, curve[key]][i]


def restricted_mean(curve: dict, until: float) -> tuple[float, float]:
    """The average event-free time up to a horizon: the area under the Kaplan-Meier curve, with its standard error.

    🗣️ Plain: of the first `until` days, how many does a patient spend event-free on average? It is a number of days, so two
    arms are compared by subtracting.
    💻 Developer: Σ S × step width from 0 to `until`; returns (area, se). O(n).
    🔬 Technical: RMST(τ) = ∫₀^τ S(t)dt, with variance Σ_{t_j ≤ τ} A_j² d_j/(n_j(n_j − d_j)), A_j = ∫_{t_j}^τ Ŝ. It needs no
    proportional hazards, only that τ lies inside follow-up.

    Hand-derived: the curve of km_curve's example to time 4: 1 + 0.8 + 0.6 + 0.3 = 2.7. Areas after each step 1.7, 0.9, 0.3:
    variance 1.7²/20 + 0.9²/12 + 0.3²/2 = 0.2570.
    """
    keep = curve["time"] < until
    u, n, d = (curve[k][keep] for k in ("time", "at_risk", "events"))
    piece = np.r_[1.0, curve["surv"][keep]] * np.diff(np.r_[0.0, u, until])
    after = np.cumsum(piece[::-1])[::-1][1:]
    with np.errstate(all="ignore"):
        v = np.where(n > d, after**2 * d / (n * (n - d).astype(float)), 0.0)
    return float(piece.sum()), float(np.sqrt(v.sum()))


def logrank(time, event, group) -> dict:
    """The log-rank test: are events shared between two groups as they would be if the groups faced the same risk?

    🗣️ Plain: each time somebody has the event, ask what share of those still at risk is in group 1. If the groups face the
    same risk, group 1 should supply that share of the events. Add up what it should have had, and compare with what it had.
    💻 Developer: expected = Σ d_j n₁_j/n_j; variance = Σ d_j (n₁_j/n_j)(1 − n₁_j/n_j)(n_j − d_j)/(n_j − 1);
    χ² = (observed − expected)²/variance on 1 degree of freedom. Returns {'observed', 'expected', 'stat', 'p'} for group 1.
    🔬 Technical: the score test of β = 0 in the Cox model with the group as its only covariate (Mantel 1966; Cox 1972):
    most powerful when hazards are proportional, weak when curves cross.

    Hand-derived: group 1 has events at 1 and 3, group 0 at 2 and 4. Expected 1/2 + 1/3 + 1/2 + 0 = 4/3 against 2 observed;
    variance 1/4 + 2/9 + 1/4 = 13/18; χ² = (2/3)²/(13/18) = 8/13 = 0.6154.
    """
    t, e = _arrays(time, event)
    g = np.asarray(group).astype(int)
    u, n, d = _counts(t, e)
    n1 = (g == 1).sum() - np.searchsorted(np.sort(t[g == 1]), u, side="left")
    share = n1 / n
    obs, exp = int(e[g == 1].sum()), float((d * share).sum())
    var = (d * share * (1 - share) * np.where(n > 1, (n - d) / np.maximum(n - 1, 1), 0)).sum()
    stat = (obs - exp) ** 2 / var
    return {"observed": obs, "expected": exp, "stat": float(stat), "p": float(chi2.sf(stat, 1))}


def _risk_sums(X, t, e, w):
    """Per event (sorted by time, Efron ties): the covariate row, the weighted at-risk mean and covariance, the weight sum."""
    n, p = X.shape
    u, j = np.unique(t, return_inverse=True)
    XX = X[:, :, None] * X[:, None, :]
    def back(a):                                              # sums over everyone still at risk at each distinct time
        s = np.zeros((len(u),) + a.shape[1:]); np.add.at(s, j, a)
        return np.cumsum(s[::-1], 0)[::-1]
    def tied(a):                                              # sums over the events at each distinct time
        s = np.zeros((len(u),) + a.shape[1:]); np.add.at(s, j[e == 1], a[e == 1])
        return s
    ev = np.flatnonzero(e == 1)[np.argsort(t[e == 1], kind="stable")]
    k = j[ev]
    m = np.bincount(k, minlength=len(u))
    phi = (np.arange(len(ev)) - np.r_[0, np.cumsum(m)][k]) / m[k]
    A0 = back(w)[k] - phi * tied(w)[k]
    A1 = back(w[:, None] * X)[k] - phi[:, None] * tied(w[:, None] * X)[k]
    A2 = back(w[:, None, None] * XX)[k] - phi[:, None, None] * tied(w[:, None, None] * XX)[k]
    mean = A1 / A0[:, None]
    return ev, mean, A2 / A0[:, None, None] - mean[:, :, None] * mean[:, None, :], A0


def cox_fit(X, time, event, max_iter: int = 30, tol: float = 1e-9) -> dict:
    """Cox's proportional hazards model: how much each covariate multiplies the rate of events, whatever that rate's shape.

    🗣️ Plain: each time somebody has the event, ask who among those still followed was the likeliest to be the one. The
    model picks the multipliers that make the patients who did have the event look most likely, event after event. It never
    has to say how the risk rises and falls over the year.
    💻 Developer: Newton-Raphson on the log partial likelihood from β = 0, halving a step that lowers it; weighted sums over
    the risk set by reverse cumulative sums. Returns {'beta', 'se', 'cov', 'hr', 'loglik', 'null', 'score_stat', 'iter'}.
    O(n·p²) an iteration, usually 4 to 6 of them; memory O(n·p²).
    🔬 Technical: h(t | x) = h₀(t)exp(xᵀβ). ℓ(β) = Σ_events [x_iᵀβ − log Σ_{j: t_j ≥ t_i} exp(x_jᵀβ)] is free of h₀ (Cox 1972),
    concave, with information Σ Var_{R(t_i)}(x); ties by Efron (1977). Needs censoring independent of the event time given x
    and a ratio that is constant over time. Non-collapsible: leaving out a covariate that predicts the event pulls the other
    ratios towards 1 even in a randomised trial.

    Hand-derived: x = 1 with events at 1 and 3, x = 0 with events at 2 and 4. ℓ = 2 log θ − 2 log(1 + θ) − log(2 + θ) +
    constant, so θ² − θ − 4 = 0 and θ = (1 + √17)/2 = 2.5616. The score statistic at β = 0 is the log-rank's 8/13.
    """
    X = np.asarray(X, float); X = X[:, None] if X.ndim == 1 else X
    t, e = _arrays(time, event)
    X = X - X.mean(0)
    beta = np.zeros(X.shape[1])
    def parts(b):
        ev, mean, var, A0 = _risk_sums(X, t, e, np.exp(X @ b))
        return (X[ev] @ b).sum() - np.log(A0).sum(), (X[ev] - mean).sum(0), var.sum(0)
    ll, g, H = parts(beta)
    null, score = ll, float(g @ np.linalg.solve(H, g))
    for it in range(1, max_iter + 1):
        step, size = np.linalg.solve(H, g), 1.0
        new = parts(beta + step)
        while not new[0] >= ll - 1e-10 and size > 1e-6:
            size /= 2; new = parts(beta + size * step)
        beta, done = beta + size * step, abs(new[0] - ll) < tol
        ll, g, H = new
        if done:
            break
    cov = np.linalg.inv(H)
    return {"beta": beta, "se": np.sqrt(np.diag(cov)), "cov": cov, "hr": np.exp(beta), "loglik": float(ll), "null": float(null),
            "score_stat": score, "iter": it}


def ph_test(fit: dict, X, time, event, transform: str = "identity") -> dict:
    """Is a covariate's multiplier the same all the way through follow-up? Schoenfeld residuals and the test on their slope.

    🗣️ Plain: at each event compare the patient who had it with the patient the model expected. If the model's multiplier
    is right all year, the differences scatter evenly from first to last. If they drift, the multiplier was changing.
    💻 Developer: r_k = x_k − weighted mean of x over those at risk; scaled s_k = β + d·cov·r_k, whose running mean traces
    β(t); test the slope of s on g(t), g = 'identity', 'rank' or 'km'. Returns {'time', 'scaled' (events, features), 'stat',
    'p'}. O(n·p²).
    🔬 Technical: Grambsch and Therneau (1994): E[s_k] ≈ β(t_k). With centred g, T_j = (Σ g_k s_kj)²/(d·V_jj·Σ g_k²) is
    approximately χ²₁ when β_j is constant, taking the covariance of x among those at risk as the same at every event. It sees
    only a trend in g(t), one covariate at a time.

    Hand-derived: cox_fit's example has residuals 0.2808, −0.5616, 0.2808 and 0, which sum to 0; against times 1 to 4 their
    slope is −1.5 × 0.2808 + 0.5 × 0.5616 + 0.5 × 0.2808 = 0, so the statistic is 0 and p is 1.
    """
    X = np.asarray(X, float); X = X[:, None] if X.ndim == 1 else X
    t, e = _arrays(time, event)
    ev, mean, _, _ = _risk_sums(X, t, e, np.exp((X - X.mean(0)) @ fit["beta"]))
    d, at = len(ev), t[ev]
    _, first, m = np.unique(at, return_index=True, return_counts=True)
    mean = np.repeat(np.add.reduceat(mean, first) / m[:, None], m, axis=0)      # tied events share one mean: their order is unknown
    dev = d * (X[ev] - mean) @ fit["cov"]
    if transform == "km":
        c = km_curve(t, e); g = 1 - np.r_[1.0, c["surv"]][np.searchsorted(c["time"], at)]   # just before each event
    elif transform in ("identity", "rank"):
        g = at if transform == "identity" else np.argsort(np.argsort(at, kind="stable"), kind="stable").astype(float)
    else:
        raise ValueError("transform is 'identity', 'rank' or 'km'")
    g = g - g.mean()
    stat = (g @ dev) ** 2 / (d * np.diag(fit["cov"]) * (g @ g))
    return {"time": at, "scaled": fit["beta"] + dev, "stat": stat, "p": chi2.sf(stat, 1)}


def breslow_hazard(time, event, score, at) -> np.ndarray:
    """The baseline cumulative hazard that goes with a Cox-type score, so that the score can be turned into a chance.

    🗣️ Plain: the Cox model says who is at more risk than whom, not how much risk there is. This adds that back: each event
    is divided among everyone then at risk, in proportion to the model's multipliers, and the shares are added up over time.
    💻 Developer: H₀(t) = Σ_{t_j ≤ t} d_j/Σ_{at risk} exp(score); event-free chance at t = exp(−H₀(t)·exp(score)). With every
    score 0 it is the Nelson-Aalen estimate. O(n log n).
    🔬 Technical: Breslow (1972), the maximum-likelihood step estimate of H₀ given β.

    Hand-derived: times 1, 2, 2, 3, 4, events 1, 1, 0, 1, 0, scores 0: 1/5 + 1/4 + 1/2 = 0.95 at time 4, and 0.2 at time 1.
    """
    t, e = _arrays(time, event)
    o = np.argsort(t, kind="stable")
    total = np.cumsum(np.exp(np.asarray(score, float))[o][::-1])[::-1]
    u, _, d = _counts(t, e)
    H = np.cumsum(d / total[np.searchsorted(t[o], u, side="left")])
    return np.r_[0.0, H][np.searchsorted(u, np.asarray(at, float), side="right")]


def concordance(time, event, score) -> float:
    """Harrell's C: of pairs where we know who had the event first, the share in which that patient had the higher score.

    🗣️ Plain: take two patients. If one had the event while the other was still being followed, we know who was first. Did
    the score put that one higher? 0.5 is a coin toss, 1 is always right.
    💻 Developer: pairs (i, j) with event_i = 1 and t_i < t_j; tied scores count a half. O(events × n) memory.
    🔬 Technical: Harrell et al. (1982). Pairs whose order is hidden by censoring are left out, so the value depends on the
    censoring pattern; Uno's weighting removes that.

    Hand-derived: events at 1, 2, 3 with scores 3, 1, 2: pairs (1, 2) and (1, 3) right, (2, 3) wrong: 2/3. If the first is
    censored, only (2, 3) can be ordered: 0.
    """
    t, e = _arrays(time, event)
    s = np.asarray(score, float)
    i = e == 1
    known = t[i][:, None] < t[None, :]
    win = (s[i][:, None] > s[None, :]) + 0.5 * (s[i][:, None] == s[None, :])
    return float((known * win).sum() / known.sum())


def _split_stats(G, t, e):
    """|log-rank z| for each column of the yes/no matrix G; t must be sorted upwards."""
    u, first = np.unique(t, return_index=True)
    d = np.add.reduceat(e, first)
    use = d > 0
    n = (len(t) - first)[use].astype(float)
    n1 = np.cumsum(G[::-1], 0)[::-1][first][use]
    d = d[use].astype(float)
    share = n1 / n[:, None]
    diff = (G * e[:, None]).sum(0) - (d[:, None] * share).sum(0)
    var = ((d * (n - d) / np.maximum(n - 1, 1))[:, None] * share * (1 - share)).sum(0)
    return np.abs(diff) / np.sqrt(np.where(var > 0, var, np.inf))


def rsf_fit(X, time, event, trees: int = 100, min_leaf: int = 15, mtry: int | None = None, nsplit: int = 10,
            bootstrap: bool = True, seed: int = SEED) -> dict:
    """A random survival forest: many trees, each splitting patients where the log-rank test says the two sides differ most.

    🗣️ Plain: a tree asks yes-or-no questions (older than 60? on the drug?) and always picks the question that best parts
    patients who have the event soon from those who do not. Each end group keeps its own event record. A hundred trees, each
    grown on a different reshuffle of the patients and allowed to look at only a few facts at a time, are then averaged.
    💻 Developer: per tree a bootstrap sample; per node `mtry` random features (None: ceil(sqrt(p))), up to `nsplit` random
    cuts each, the cut with the largest |log-rank z| leaving `min_leaf` patients a side; a leaf stores its Nelson-Aalen
    hazard at every event time of the data. Returns {'trees', 'times'}. About trees × leaves × n × mtry × nsplit work.
    🔬 Technical: Ishwaran et al. (2008), with random split points. No proportional hazards and no additive form is assumed.
    It is consistent only if every leaf's censoring is independent of the event time, and with few features per node a weak
    covariate such as a randomised arm is often not on offer, so its effect is shrunk.

    Hand-derived: x = 0, 0, 1, 1 with events at 1, 2, 3, 4, one tree without resampling, 2 patients a leaf: one split, and
    each leaf's hazard climbs to 1/2 + 1 = 1.5, by time 2 on the left and by time 4 on the right.
    """
    X = np.asarray(X, float); X = X[:, None] if X.ndim == 1 else X
    t, e = _arrays(time, event)
    rng, (n, p) = np.random.default_rng(seed), X.shape
    mtry, times = mtry or int(np.ceil(np.sqrt(p))), np.unique(t[e == 1])
    forest = []
    for _ in range(trees):
        idx = rng.integers(0, n, n) if bootstrap else np.arange(n)
        idx = idx[np.argsort(t[idx], kind="stable")]
        feature, cut, left, right, hazard, todo = [], [], [], [], [], [(idx, None, False)]
        while todo:
            k, parent, side = todo.pop()
            me = len(feature)
            for a, v in ((feature, -1), (cut, 0.0), (left, -1), (right, -1), (hazard, None)):
                a.append(v)
            if parent is not None:
                (right if side else left)[parent] = me
            best = None
            if len(k) >= 2 * min_leaf and e[k].sum() > 0:
                fs, cs = [], []
                for f in rng.permutation(p)[:mtry]:
                    v = np.unique(X[k, f]); mid = (v[1:] + v[:-1]) / 2
                    mid = mid if len(mid) <= nsplit else rng.choice(mid, nsplit, replace=False)
                    fs += [f] * len(mid); cs += mid.tolist()
                if fs:
                    G = (X[k][:, fs] > np.array(cs)).astype(float)
                    ok = (G.sum(0) >= min_leaf) & ((1 - G).sum(0) >= min_leaf)
                    z = np.where(ok, _split_stats(G, t[k], e[k]), -1)
                    b = int(z.argmax())
                    best = (fs[b], cs[b], G[:, b] > 0) if z[b] > 0 else None
            if best is None:
                hazard[me] = breslow_hazard(t[k], e[k], np.zeros(len(k)), times)
            else:
                feature[me], cut[me], hazard[me] = best[0], best[1], np.zeros(len(times))
                todo += [(k[best[2]], me, True), (k[~best[2]], me, False)]
        forest.append(tuple(np.array(a) for a in (feature, cut, left, right, hazard)))
    return {"trees": forest, "times": times}


def rsf_hazard(forest: dict, X, at) -> np.ndarray:
    """The forest's cumulative hazard for each patient at each time: the average over its trees.

    🗣️ Plain: send the patient down every tree, read the event record of the group they land in, and average.
    💻 Developer: descend every tree, look up the leaf's step function at `at`, take the mean; returns (patients, times).
    Event-free chance = exp(−hazard). O(trees × depth × patients).
    🔬 Technical: the ensemble cumulative hazard of Ishwaran et al. (2008). Averaging hazards and then exponentiating gives a
    slightly lower event-free chance than averaging the chances (Jensen).

    Hand-derived: rsf_fit's example read at times 2 and 4: x = 0 gives 1.5 and 1.5, x = 1 gives 0 and 1.5.
    """
    X = np.asarray(X, float); X = X[:, None] if X.ndim == 1 else X
    col = np.searchsorted(forest["times"], np.atleast_1d(np.asarray(at, float)), side="right")
    out = np.zeros((len(X), len(col)))
    for feature, cut, left, right, hazard in forest["trees"]:
        node = np.zeros(len(X), int)
        while (inner := feature[node] >= 0).any():
            f = feature[node[inner]]
            go = X[np.flatnonzero(inner), f] > cut[node[inner]]
            node[inner] = np.where(go, right[node[inner]], left[node[inner]])
        out += np.c_[np.zeros(len(hazard)), hazard][node][:, col]
    return out / len(forest["trees"])


def cox_loss_grad(score, time, event) -> tuple[float, np.ndarray]:
    """The Cox loss of any score, and its slope for each patient: what a neural network needs to be trained on survival.

    🗣️ Plain: for each patient, compare what happened (1 event or 0) with how much risk the model says they had built up by
    the time they left. If they had the event with little risk built up, push their score up; if they lasted through a lot
    of it, push it down.
    💻 Developer: loss = −(1/d)Σ_events [s_i − log Σ_{at risk} exp(s)]; slope_i = −(event_i − exp(s_i)·H₀(t_i))/d, d the events.
    Breslow ties. O(n log n), no loop over pairs.
    🔬 Technical: the negative log partial likelihood. Its slope is minus the martingale residual, observed minus expected
    events, with H₀ from breslow_hazard, and sums to 0: adding a constant to every score changes nothing.

    Hand-derived: events at 1, 2, 3 with scores 0: loss (log 3 + log 2 + 0)/3 = 0.5973; H₀ = 1/3, 5/6, 11/6, so the slopes are
    −2/9, −1/18 and 5/18.
    """
    t, e = _arrays(time, event)
    s = np.asarray(score, float)
    o = np.argsort(t, kind="stable")
    total = np.cumsum(np.exp(s)[o][::-1])[::-1][np.searchsorted(t[o], t, side="left")]
    H, d = breslow_hazard(t, e, s, t), e.sum()
    return float(-(s - np.log(total))[e == 1].sum() / d), -(e - np.exp(s) * H) / d


def neural_cox_fit(X, time, event, hidden=(16, 16), lr: float = 0.01, epochs: int = 300, weight_decay: float = 1e-3,
                   X_held=None, time_held=None, event_held=None, seed: int = SEED) -> dict:
    """DeepSurv: the Cox model with a neural network in place of the weighted sum of covariates.

    🗣️ Plain: Cox's model adds up one number per fact about a patient. Here a small network, layers of adding-up units, may
    bend and combine the facts first. It is trained on the same question: who, of those still followed, had the event next?
    💻 Developer: tanh layers, one output, no bias on it (the baseline hazard absorbs it); full-batch Adam on cox_loss_grad
    plus weight_decay·‖W‖²/2. With held-out patients it returns the weights of the pass with the lowest held-out loss.
    Returns {'W', 'b', 'loss', 'held', 'best'}; O(epochs · n · Σ n_in·n_out).
    🔬 Technical: h(t | x) = h₀(t)exp(f_θ(x)) (Faraggi and Simon 1995; Katzman et al. 2018). Hazards are still proportional:
    only the log-linear form is given up. Non-convex in θ, f_θ identified up to a constant; hidden = () is Cox's model with
    Breslow ties.

    Hand-derived: with hidden = () and no decay it finds cox_fit's log 2.5616 = 0.9406 on the same four patients.
    """
    X = np.asarray(X, float); X = X[:, None] if X.ndim == 1 else X
    rng, sizes = np.random.default_rng(seed), (X.shape[1], *hidden, 1)
    W = [rng.normal(0, np.sqrt(1 / a), (a, b)) if hidden else np.zeros((a, b)) for a, b in zip(sizes, sizes[1:])]
    b = [np.zeros(k) for k in sizes[1:]]
    params = W + b[:-1]                                       # the output's bias would change nothing, so it is never moved
    m, v = [np.zeros_like(a) for a in params], [np.zeros_like(a) for a in params]
    loss, held, best, L = [], [], (np.inf, 0, None), len(W)
    for k in range(1, epochs + 1):
        acts = [X]
        for i in range(L):
            z = acts[-1] @ W[i] + b[i]
            acts.append(np.tanh(z) if i < L - 1 else z)
        value, slope = cox_loss_grad(acts[-1][:, 0], time, event)
        delta, gW, gb = slope[:, None], [None] * L, [None] * L
        for i in range(L - 1, -1, -1):
            gW[i], gb[i] = acts[i].T @ delta + weight_decay * W[i], delta.sum(0)
            if i:
                delta = (delta @ W[i].T) * (1 - acts[i] ** 2)
        for j, g in enumerate(gW + gb[:-1]):
            m[j] = 0.9 * m[j] + 0.1 * g; v[j] = 0.999 * v[j] + 0.001 * g * g
            params[j] -= lr * (m[j] / (1 - 0.9**k)) / (np.sqrt(v[j] / (1 - 0.999**k)) + 1e-8)
        loss.append(value)
        if X_held is not None:
            held.append(cox_loss_grad(neural_cox_score({"W": W, "b": b}, X_held), time_held, event_held)[0])
            if held[-1] < best[0]:
                best = (held[-1], k, [a.copy() for a in params])
    if best[2] is not None:
        W, b = best[2][:L], best[2][L:] + [b[-1]]
    return {"W": W, "b": b, "loss": np.array(loss), "held": np.array(held), "best": best[1] or epochs}


def neural_cox_score(net: dict, X) -> np.ndarray:
    """The network's score for each patient: the log of their hazard, up to a constant shared by all.

    🗣️ Plain: pass the patient's facts through the layers; a higher number means the event is expected sooner.
    💻 Developer: tanh(XW + b) per hidden layer, then the linear output; O(n · Σ n_in·n_out).
    🔬 Technical: f_θ(x) of h₀(t)exp(f_θ(x)). Only differences between patients mean anything; a hazard ratio is
    exp(f(x) − f(x′)).

    Hand-derived: one layer with weight 2 and bias 0 gives x = 3 the score 6; with a hidden tanh unit of weight 1 and an
    output weight of 2, x = 0 gives 0 and a large x gives 2.
    """
    A = np.asarray(X, float); A = A[:, None] if A.ndim == 1 else A
    for i, (W, b) in enumerate(zip(net["W"], net["b"])):
        A = A @ W + b
        A = np.tanh(A) if i < len(net["W"]) - 1 else A
    return A[:, 0]
