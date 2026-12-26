"""shared.methods.simulation — a waiting room run patient by patient, and the checks that say whether to believe it (module 30).

queue_streams draws who arrives when and how long each treatment takes, from two separate random streams; queue_run sends
those patients through one or more clinicians, first come first served; queue_theory gives the textbook long-run waits for
the same clinic; queue_balance counts the patients at any moment, so that one the engine lost cannot go unnoticed.

This is Monte Carlo: independent draws pushed through a model. It is not MCMC, which draws from a posterior by a chain.
datasets.load_ed_queue uses queue_run, so the data and the notebooks share one engine. Times are in any one unit, used
throughout; load_ed_queue uses minutes.
"""
from __future__ import annotations

import heapq

import numpy as np

__all__ = ["queue_streams", "queue_run", "queue_theory", "queue_balance"]


def queue_streams(n: int, arrival_rate: float, service_mean: float, seed: int = 42) -> dict:
    """Who arrives when, and how long each will need, from two random streams that never touch.

    🗣️ Plain: roll one pair of dice for arrivals and a different pair for treatment times. If you then ask "what if it were
    busier?", every patient still needs exactly the treatment they needed before, so any change in waiting is due to the
    busier door and not to a different set of patients.
    💻 Developer: SeedSequence(seed).spawn(2) gives one generator each. Returns {arrival, service}, two arrays of length n.
    The same seed in two scenarios shares both streams; different seeds make them independent. O(n).
    🔬 Technical: gaps are Exp(arrival_rate), so arrivals are a Poisson process; services are Exp with mean service_mean,
    independent of the arrivals. Both are scale families, so reusing a seed gives common random numbers across rates.

    Hand-derived: gaps scale as 1/rate, so doubling arrival_rate halves every arrival time and leaves every service time
    unchanged; doubling service_mean doubles every service time and leaves every arrival unchanged.
    """
    if arrival_rate <= 0 or service_mean <= 0:
        raise ValueError("arrival_rate and service_mean must be positive")
    door, room = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    return {"arrival": np.cumsum(door.standard_exponential(n)) / arrival_rate, "service": room.standard_exponential(n) * service_mean}


def queue_run(arrival, service, servers: int = 1) -> dict:
    """Send patients through the clinicians, first come first served.

    🗣️ Plain: each patient takes the clinician who comes free first. If somebody is already free they start at once;
    otherwise they wait until that clinician finishes. No one leaves before being seen and no one jumps the queue.
    💻 Developer: a heap of (time free, clinician number); one pop and one push per patient, O(n log servers). arrival must be
    in time order. Returns {arrival, start, wait, departure, server}, one entry per patient. The clinic starts empty.
    🔬 Technical: G/G/c, first come first served: start_i = max(a_i, min_k F_k), then F_k ← start_i + s_i. For c = 1 this is
    Lindley's recursion, W_{i+1} = max(0, W_i + s_i − (a_{i+1} − a_i)).

    Hand-derived: arrivals 0, 1, 2, each needing 3. One clinician: starts 0, 3, 6, waits 0, 2, 4. Two clinicians: starts
    0, 1, 3, waits 0, 0, 1, seen by clinicians 0, 1, 0.
    """
    a, s = np.asarray(arrival, float), np.asarray(service, float)
    if a.ndim != 1 or a.shape != s.shape:
        raise ValueError("arrival and service must be one-dimensional and the same length")
    if servers < 1:
        raise ValueError("servers must be at least 1")
    if (np.diff(a) < 0).any() or (s < 0).any():
        raise ValueError("arrivals must be in time order and service times must not be negative")
    free = [(-np.inf, k) for k in range(servers)]
    start, who = np.empty(len(a)), np.empty(len(a), int)
    for i, (t, need) in enumerate(zip(a.tolist(), s.tolist())):
        ready, k = heapq.heappop(free)
        begin = max(t, ready)
        start[i], who[i] = begin, k
        heapq.heappush(free, (begin + need, k))
    return {"arrival": a, "start": start, "wait": start - a, "departure": start + s, "server": who}


def queue_theory(arrival_rate: float, service_mean: float, servers: int = 1) -> dict:
    """The textbook long-run waits for the same clinic, to hold the simulator against.

    🗣️ Plain: for the simplest clinic the average wait can be worked out on paper. If the simulator and the paper disagree
    there, do not plan staffing with the simulator. Waits climb steeply as the clinicians approach being busy all the time.
    💻 Developer: returns {utilisation, p_wait, mean_wait, mean_time, mean_queue}; mean_wait excludes treatment, mean_time
    includes it. O(servers). Raises ValueError at utilisation 1 or more, where the queue grows without limit.
    🔬 Technical: M/M/c in steady state, offered load a = λ·E[S], ρ = a/c < 1. Erlang B by recursion, B_k = aB_{k−1}/(k + aB_{k−1});
    Erlang C = B/(1 − ρ(1 − B)); W_q = C·E[S]/(c(1 − ρ)); W = W_q + E[S]; L_q = λW_q (Little). For c = 1, C = ρ.

    Hand-derived: rate 1/2, mean 1, one clinician: ρ = 1/2, W_q = 1, W = 2, L_q = 1/2. Rate 1, mean 1, two clinicians:
    ρ = 1/2, B_1 = 1/2, B_2 = 1/5, C = 1/3, W_q = 1/3.
    """
    if arrival_rate <= 0 or service_mean <= 0 or servers < 1:
        raise ValueError("arrival_rate and service_mean must be positive and servers at least 1")
    load = arrival_rate * service_mean
    rho = load / servers
    if rho >= 1:
        raise ValueError(f"utilisation {rho:.3g} is not below 1: there is no steady state")
    blocked = 1.0
    for k in range(1, servers + 1):
        blocked = load * blocked / (k + load * blocked)
    p_wait = blocked / (1 - rho * (1 - blocked))
    wait = p_wait * service_mean / (servers * (1 - rho))
    return {"utilisation": rho, "p_wait": p_wait, "mean_wait": wait, "mean_time": wait + service_mean, "mean_queue": arrival_rate * wait}


def queue_balance(door, run: dict, at) -> dict:
    """At a given moment, is everyone who came through the door somewhere?

    🗣️ Plain: count the people who have arrived, then count those waiting, being treated and gone home. The two counts must
    match. If they do not, the simulator has mislaid a patient, and its average wait is an average over the ones it kept.
    💻 Developer: door is the arrival times written down outside the engine; run is queue_run's result, or any dict with
    arrival, start and departure. at is one time or several. Returns {arrived, waiting, in_treatment, departed, lost}, one
    count per time; lost = arrived minus the other three. A patient dropped from run, or left as NaN in it, counts as lost;
    one recorded twice makes lost negative. O(patients × times).
    🔬 Technical: conservation of flow, A(t) = Q(t) + B(t) + D(t) for every t. It holds for any arrival law, service law or
    queue discipline, so it tests the bookkeeping and says nothing about whether the model is right.

    Hand-derived: arrivals 0, 1, 2, each needing 3, one clinician, at time 2.5: arrived 3 = waiting 2 + in treatment 1 +
    departed 0, lost 0. Drop the third patient from the run: waiting 1, lost 1.
    """
    t = np.atleast_1d(np.asarray(at, float))[:, None]
    a, s, d = (np.asarray(run[k], float) for k in ("arrival", "start", "departure"))
    out = {"arrived": (np.asarray(door, float) <= t).sum(1), "waiting": ((a <= t) & (t < s)).sum(1),
           "in_treatment": ((s <= t) & (t < d)).sum(1), "departed": (d <= t).sum(1)}
    out["lost"] = out["arrived"] - out["waiting"] - out["in_treatment"] - out["departed"]
    return out
