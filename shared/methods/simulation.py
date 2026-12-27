"""shared.methods.simulation — a waiting room run patient by patient, and the checks that say whether to believe it (module 30).

queue_streams draws who arrives when and how long each treatment takes, from two separate random streams; queue_run sends
those patients through one or more clinicians, first come first served; queue_theory gives the textbook long-run waits for
the same clinic; queue_balance counts the patients at any moment, so that one the engine lost cannot go unnoticed.
queue_rota lets the number of clinicians follow a shift pattern; queue_forward gives exact expected waits hour by hour for a
clinic whose arrival rate follows the clock; replication_interval and replications_needed turn independent runs of two
scenarios into a confidence interval for the gap between them, and say how many runs a given width takes.
rate_posterior and rate_predictive turn a count of arrivals into a gamma posterior for the rate, and the chance of each
count to come; profile_arrivals, queue_run_many and present_on_arrival run many weeks at once, each at its own rate, so
that draws from that posterior can be pushed through the queue (30.04.01).

This is Monte Carlo: independent draws pushed through a model. It is not MCMC, which draws from a posterior by a chain.
datasets.load_ed_queue uses queue_run, so the data and the notebooks share one engine. Times are in any one unit, used
throughout; load_ed_queue uses minutes.
"""
from __future__ import annotations

import heapq

import numpy as np

__all__ = ["queue_streams", "queue_run", "queue_theory", "queue_balance", "queue_rota", "queue_forward",
           "replication_interval", "replications_needed", "rate_posterior", "rate_predictive", "profile_arrivals",
           "queue_run_many", "present_on_arrival"]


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


def queue_rota(arrival, service, rota, slot: float = 60.0) -> dict:
    """First come first served when the number of clinicians on duty follows a rota.

    🗣️ Plain: the same waiting room as queue_run, but a clinician takes a new patient only while on shift. One who comes on
    at 22:00 starts with whoever is waiting then; one whose shift ends finishes the patient in front of them and takes no
    more. Run the same patients through two rotas and any change in waiting is due to the rota alone.
    💻 Developer: rota[j] clinicians are on duty in slot j (slot time units long, repeating every len(rota) slots from time
    0); clinician k works the slots where k < rota[j], so clinicians 0 .. min(rota) − 1 never leave. Per patient and
    clinician: e_k = the first on-duty time at or after max(arrival, time k is free); the patient takes the smallest e_k
    (ties: free longest, then lowest number). O(n·c) after an O(c·L²) table for L slots and c clinicians. Arrivals must be
    in time order and not negative. Returns the same keys as queue_run.
    🔬 Technical: G/G/c(t), first come first served, shift ends non-pre-emptive (a treatment under way is finished).
    start_i = min_k e_k(max(a_i, F_k)) with e_k(t) = inf{u ≥ t : k < rota[⌊u/slot⌋ mod L]}, then F_k ← start_i + s_i.
    Starts are non-decreasing in i. A constant rota [c] reproduces queue_run(arrival, service, c) patient for patient,
    clinicians included.

    Hand-derived: arrivals 0, 1, 2, each needing 3, slot 1, rota [1, 1, 2] (a second clinician on duty from time 2 to 3):
    starts 0, 2, 3, waits 0, 1, 1, clinicians 0, 1, 0; the second clinician starts at 2 and works on to 5, past the shift's
    end. Rota [1, 1, 1]: starts 0, 3, 6, as queue_run with one clinician.
    """
    a, s = np.asarray(arrival, float), np.asarray(service, float)
    r = np.asarray(rota, int)
    if a.ndim != 1 or a.shape != s.shape:
        raise ValueError("arrival and service must be one-dimensional and the same length")
    if r.ndim != 1 or len(r) == 0 or r.min() < 1 or slot <= 0:
        raise ValueError("rota must list at least one clinician in every slot, and slot must be positive")
    if (np.diff(a) < 0).any() or (s < 0).any() or (len(a) and a[0] < 0):
        raise ValueError("arrivals must be in time order and not negative, and service times must not be negative")
    L, c = len(r), int(r.max())
    gap = np.array([[next(g for g in range(L) if k < r[(j + g) % L]) for j in range(L)] for k in range(c)])
    free = [-np.inf] * c
    start, who = np.empty(len(a)), np.empty(len(a), int)
    for i, (t, need) in enumerate(zip(a.tolist(), s.tolist())):
        best = None
        for k in range(c):
            e = max(t, free[k])
            j = int(e // slot)
            if gap[k, j % L]:
                e = (j + gap[k, j % L]) * slot
            if best is None or (e, free[k], k) < best:
                best = (e, free[k], k)
        start[i], who[i] = best[0], best[2]
        free[best[2]] = best[0] + need
    return {"arrival": a, "start": start, "wait": start - a, "departure": start + s, "server": who}


def queue_forward(rates, service_mean: float, servers: int = 1, slot: float = 60.0, days: int = 1, cap: int = 200,
                  steps: int = 6) -> dict:
    """Exact expected waits, slot by slot, for a clinic that opens empty and whose arrival rate follows the clock.

    🗣️ Plain: instead of simulating many days and averaging, work out the chance of every queue length at every moment,
    then the wait a patient arriving at that moment can expect. It needs patients arriving at random at a known rate for
    each hour, treatment times that vary at random around their average (exponential), and the same number of clinicians
    all day. It is the answer a simulation of that clinic should approach as its runs pile up.
    💻 Developer: a birth–death chain on 0..cap patients; per slot, one matrix exponential of its generator over slot/steps;
    step the queue-length distribution p forward from empty; expected wait at t = Σ_n p_n(t)·max(0, n − c + 1)·E[S]/c;
    Simpson's rule over each slot (steps even). rates are arrivals per slot. Returns {"wait": days × slots expected wait of
    an arrival in each slot, "day_mean": arrival-weighted mean wait per day, "tail": largest probability on the last 10
    states, which should be ~0}. O(L·cap³) for the exponentials, O(days·L·steps·cap²) to step.
    🔬 Technical: M(t)/M/c with piecewise-constant λ_j: p'(t) = p(t)Q_j, birth rate λ_j/slot, death rate min(n, c)/E[S];
    arrivals are blocked at cap. By PASTA an arrival at t sees p(t); under first come first served with all c busy its wait
    is the time for n − c + 1 departures at rate c/E[S]. Exact up to truncation and Simpson's rule. With a periodic λ the
    distribution converges to a periodic steady state, and day_mean to its arrival-weighted mean wait.

    Hand-derived: cap 1, rate 1, mean 1, one clinician, slot 1: p_1(t) = (1 − e^{−2t})/2, so slot 0 averages
    1/2 − (1 − e^{−2})/4 = 0.28383382 (Simpson's rule, 6 steps: 0.28381919). A constant rate settles to queue_theory's
    Erlang C wait: rate 0.5, mean 1, one clinician gives 1; rate 1, mean 1, two clinicians gives 1/3.
    """
    from scipy.linalg import expm
    lam = np.asarray(rates, float)
    if lam.ndim != 1 or (lam < 0).any() or service_mean <= 0 or servers < 1 or steps < 2 or steps % 2 or cap < servers:
        raise ValueError("rates must be non-negative, service_mean positive, servers ≥ 1, steps even, cap ≥ servers")
    n = np.arange(cap + 1)
    step = []
    for rate in lam:
        Q = np.zeros((cap + 1, cap + 1))
        Q[n[:-1], n[1:]] = rate / slot
        Q[n[1:], n[:-1]] = np.minimum(n[1:], servers) / service_mean
        Q[n, n] = -Q.sum(1)
        step.append(expm(Q * slot / steps))
    ahead = np.maximum(n - servers + 1, 0) * service_mean / servers
    simpson = np.r_[1, np.tile([4, 2], steps // 2)[:-1], 1] / (3 * steps)
    p, wait, tail = np.eye(cap + 1)[0], np.zeros((days, len(lam))), 0.0
    for d in range(days):
        for j in range(len(lam)):
            at = [p @ ahead]
            for _ in range(steps):
                p = p @ step[j]
                at.append(p @ ahead)
            wait[d, j] = simpson @ np.array(at)
            tail = max(tail, float(p[-10:].sum()))
    return {"wait": wait, "day_mean": (wait * lam).sum(1) / lam.sum(), "tail": tail}


def replication_interval(x, y=None, paired: bool = False, level: float = 0.95) -> dict:
    """A confidence interval from independent simulation runs: for one scenario's mean, or for the gap between two.

    🗣️ Plain: one run of a simulator is one roll of the dice. Repeat the run with fresh dice, average, and say how far the
    average could plausibly be from the answer an endless number of runs would give: the 95% interval. For two rotas,
    either give each its own dice (independent) or replay the same dice through both (shared); shared dice cancel the luck
    both rotas meet, so the gap between them is pinned down with fewer runs.
    💻 Developer: one scenario: est = mean(x), se = sd(x)/√R, df = R − 1. paired=True (shared streams, x[r] and y[r] from
    the same seed): the same on d = x − y. paired=False: Welch, se = √(s_x²/R_x + s_y²/R_y), Welch–Satterthwaite df.
    half = t_{df}^{-1}((1 + level)/2)·se. Returns {"est", "se", "df", "half", "lo", "hi", "r"}. O(R).
    🔬 Technical: run outputs Y_r are i.i.d. across runs (independent seeds), so (Ȳ − μ)/(s/√R) is approximately t_{R−1},
    exactly for normal Y_r; the correlated waits inside a run never enter. With common random numbers the pair (Y_r^A, Y_r^B)
    is dependent within a run and independent across runs, and Var(Ȳ^A − Ȳ^B) = (σ_A² + σ_B² − 2ρσ_Aσ_B)/R, smaller than
    the independent design's (σ_A² + σ_B²)/R whenever ρ > 0. Coverage falls short of level for skewed Y_r at small R.

    Hand-derived: x = [1, 2, 3]: est 2, se 1/√3 = 0.57735027, df 2, t 4.30265273, half 2.48413771. x = [3, 5, 4] against
    y = [1, 2, 3] paired: d = [2, 3, 1], est 2, half 2.48413771; independent: se √(1/3 + 1/3) = 0.81649658, df 4,
    half 2.77644511 × 0.81649658 = 2.26695794.
    """
    from scipy.special import stdtrit
    x = np.asarray(x, float)
    if y is None or paired:
        v = x if y is None else x - np.asarray(y, float)
        if len(v) < 2:
            raise ValueError("an interval needs at least two runs")
        est, se, df = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))), float(len(v) - 1)
    else:
        y = np.asarray(y, float)
        if min(len(x), len(y)) < 2:
            raise ValueError("an interval needs at least two runs of each scenario")
        va, vb = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
        est, se = float(x.mean() - y.mean()), float(np.sqrt(va + vb))
        df = float((va + vb) ** 2 / (va ** 2 / (len(x) - 1) + vb ** 2 / (len(y) - 1))) if va + vb > 0 else float(len(x) + len(y) - 2)
    half = float(stdtrit(df, (1 + level) / 2)) * se
    return {"est": est, "se": se, "df": df, "half": half, "lo": est - half, "hi": est + half, "r": len(x)}


def replications_needed(sd: float, half_width: float, level: float = 0.95, r_min: int = 2, r_max: int = 1_000_000) -> int:
    """How many independent runs make the interval's half-width no wider than asked.

    🗣️ Plain: the interval narrows with the square root of the number of runs, so halving its width takes four times the
    runs. Given how much single runs vary (from a pilot), this is the number of runs a chosen width costs.
    💻 Developer: the smallest R ≥ r_min with t_{R−1}^{-1}((1 + level)/2)·sd/√R ≤ half_width, by stepping R up. sd is the
    spread of one run's output (for a gap from shared streams, of one run's difference; for independent streams with R
    runs each, √(s_A² + s_B²), where t_{R−1} is then a slight overstatement of Welch's df). Raises if r_max is passed.
    🔬 Technical: solves t_{R−1, (1+level)/2} σ̂/√R ≤ h for R; approximately (z σ̂/h)² for large R. It treats the pilot's σ̂
    as exact, so the realised half-width scatters around h.

    Hand-derived: sd 1, half-width 1: R = 6 gives 2.57058184/√6 = 1.04944 (too wide), R = 7 gives 2.44691185/√7 =
    0.92485, so 7.
    """
    from scipy.special import stdtrit
    if sd < 0 or half_width <= 0 or r_min < 2:
        raise ValueError("sd must be non-negative, half_width positive, r_min at least 2")
    r = r_min
    while float(stdtrit(r - 1, (1 + level) / 2)) * sd / np.sqrt(r) > half_width:
        r += 1
        if r > r_max:
            raise ValueError(f"more than {r_max} runs needed")
    return r


def rate_posterior(count, exposure, shape0: float = 0.5, rate0: float = 0.0, level: float = 0.95) -> dict:
    """What the arrival rate could be, after counting arrivals: a gamma distribution over the rate.

    🗣️ Plain: count the casualties who came in a known stretch of time. The count divided by the time is one guess at
    the rate, but a short count could have come from a quieter or a busier rate. This gives every rate a weight for how
    well it explains the count, and a range that holds the rate with the stated probability under the model.
    💻 Developer: shape = shape0 + count, rate = rate0 + exposure (exposure in the units the rate is per). Returns {shape,
    rate, mean, sd, lo, hi}; lo and hi are the equal-tailed level interval. Draw from it with
    rng.gamma(shape, 1 / rate, size). O(1).
    🔬 Technical: arrivals Poisson with mean θ·E over exposure E; prior Gamma(a₀, b₀) (rate parametrisation); posterior
    Gamma(a₀ + N, b₀ + E), mean (a₀ + N)/(b₀ + E), sd √(a₀ + N)/(b₀ + E). The default a₀ = ½, b₀ = 0 is Jeffreys'
    prior, improper but with a proper posterior once E > 0.

    Hand-derived: 7 arrivals in 2 hours, Jeffreys: shape 7.5, rate 2, mean 3.75, sd √7.5/2 = 1.36930639. No arrivals in
    1 hour with shape0 = 1: Gamma(1, 1), so lo = −ln 0.975 = 0.02531781 and hi = −ln 0.025 = 3.68887945.
    """
    from scipy.special import gammaincinv
    if count < 0 or exposure < 0 or shape0 <= 0 or rate0 < 0 or rate0 + exposure <= 0:
        raise ValueError("count and exposure must not be negative, shape0 must be positive, and rate0 + exposure positive")
    a, b = shape0 + count, rate0 + exposure
    return {"shape": float(a), "rate": float(b), "mean": a / b, "sd": float(np.sqrt(a)) / b,
            "lo": float(gammaincinv(a, (1 - level) / 2)) / b, "hi": float(gammaincinv(a, (1 + level) / 2)) / b}


def rate_predictive(k, exposure, shape: float, rate: float):
    """The chance of exactly k arrivals in the time to come, when the rate itself is only known as a gamma posterior.

    🗣️ Plain: if the rate were known, the next count would vary only by chance. When the rate is an estimate, a busier
    or a quieter rate is also possible, so very low and very high counts become more likely than chance alone allows.
    💻 Developer: k is one count or several; exposure is the time to come in the rate's units; shape and rate are
    rate_posterior's. Returns the probability of each k (the negative binomial), computed in logs. O(len(k)).
    🔬 Technical: K | θ ~ Poisson(θt), θ ~ Gamma(α, β): P(K = k) = Γ(k + α)/(Γ(α) k!) · (β/(β + t))^α · (t/(β + t))^k,
    mean αt/β, variance αt/β + αt²/β² (chance plus rate uncertainty: E[Var(K | θ)] + Var(E[K | θ])).

    Hand-derived: α = 1, β = 1, t = 1 gives P(k) = (1/2)^(k+1): 0.5, 0.25, 0.125 for k = 0, 1, 2. α = 7.5, β = 2,
    t = 1: P(0) = (2/3)^7.5 = 0.04778764.
    """
    from scipy.special import gammaln
    k = np.asarray(k, float)
    if (k < 0).any() or exposure <= 0 or shape <= 0 or rate <= 0:
        raise ValueError("k must not be negative; exposure, shape and rate must be positive")
    logp = (gammaln(k + shape) - gammaln(shape) - gammaln(k + 1) + shape * np.log(rate / (rate + exposure))
            + k * np.log(exposure / (rate + exposure)))
    return np.exp(logp)


def profile_arrivals(work, rates, slot: float = 60.0, until: float = np.inf) -> np.ndarray:
    """Arrival times for a door whose rate follows the clock, from a stream of equally spaced-out random steps.

    🗣️ Plain: imagine a clock that runs fast in the busy afternoon and slow at night. Patients arrive at random but
    evenly on that clock; read back on the wall clock, they bunch where the rate is high. Feeding the same random steps
    through a busier version of the clock gives the same patients, only closer together.
    💻 Developer: work is the running total of standard exponential gaps (any shape: one row per run); rates[j] is the
    expected arrivals in slot j, repeating every len(rates) slots from time 0. Returns arrival times of the same shape;
    work beyond the expected arrivals up to until (or beyond the last finite work, when until is infinite) gives inf, so
    rows can be padded. O(size of work · log slots).
    🔬 Technical: time change of a unit-rate Poisson process: t_i = Λ⁻¹(W_i) with Λ(t) the cumulative expected arrivals,
    piecewise linear over slots, so the t_i are a Poisson process with rate λ_j/slot in slot j. Scaling rates by c gives
    the same W_i through Λ_c = cΛ, a common-random-numbers coupling across rates.

    Hand-derived: rates [1, 2], slot 1: work 0.5, 1.5, 3, 4 gives times 0.5, 1.25, 2, 3 (Λ is 1 at time 1, 3 at time 2,
    4 at time 3); with until 2.5 the last becomes inf.
    """
    w = np.asarray(work, float)
    r = np.asarray(rates, float)
    if r.ndim != 1 or len(r) == 0 or (r <= 0).any() or slot <= 0:
        raise ValueError("rates must be positive, one per slot, and slot positive")
    finite = w[np.isfinite(w)]
    if (finite < 0).any():
        raise ValueError("work must not be negative")
    top = until / slot if np.isfinite(until) else (finite.max() if finite.size else 0.0) / r.min() + 1
    slots = np.arange(int(np.ceil(top)) + 1)
    cum = np.r_[0.0, np.cumsum(r[slots[:-1] % len(r)])]
    t = np.interp(w, cum, slots * slot)
    t[~(w <= cum[-1])] = np.inf
    t[t > until] = np.inf
    return t


def queue_run_many(arrival, service, servers: int = 1) -> dict:
    """Many independent runs of the same waiting room at once, one run per row: queue_run, vectorised over runs.

    🗣️ Plain: the same rules as queue_run (first come first served, the clinician who comes free first takes the next
    patient), applied to thousands of separate weeks side by side, so that thousands of plausible weeks cost seconds.
    💻 Developer: arrival and service are R × n; row r is one run, its arrivals in time order, padded at the end with inf
    for patients who never come (rows can hold different numbers of patients). One pass over the n columns, each a
    vectorised step over the R rows: O(R·n·servers) time, O(R·n) memory. Returns {start, wait, departure, server}, R × n;
    padded entries get start and departure inf, wait nan, server −1.
    🔬 Technical: per row the G/G/c first-come-first-served recursion of queue_run, start_i = max(a_i, min_k F_k), then
    F_k ← start_i + s_i; ties go to the lowest-numbered clinician, as in queue_run's heap, so every row equals queue_run
    on that row's finite entries, clinicians included.

    Hand-derived: rows [0, 1, 2] and [0, 1, inf], each patient needing 3, one clinician: starts [0, 3, 6] and [0, 3, inf],
    waits [0, 2, 4] and [0, 2, nan]. Two clinicians, first row: starts [0, 1, 3], clinicians [0, 1, 0].
    """
    a, s = np.asarray(arrival, float), np.asarray(service, float)
    if a.ndim != 2 or a.shape != s.shape:
        raise ValueError("arrival and service must be two-dimensional (runs × patients) and the same shape")
    if servers < 1:
        raise ValueError("servers must be at least 1")
    came = np.isfinite(a)
    with np.errstate(invalid="ignore"):
        late = (np.diff(np.where(came, a, np.inf), axis=1) < 0).any()
    if late or (came[:, 1:] & ~came[:, :-1]).any():
        raise ValueError("each row's arrivals must be in time order, padded with inf only at the end")
    if (s[came] < 0).any() or np.isnan(a).any():
        raise ValueError("service times must not be negative, and arrivals must not be nan")
    R, n = a.shape
    free, rows = np.full((R, servers), -np.inf), np.arange(R)
    start, who = np.empty((R, n)), np.empty((R, n), int)
    s = np.where(came, s, 0.0)
    for i in range(n):
        k = free.argmin(1)
        f = free[rows, k]
        begin = np.maximum(a[:, i], f)                       # inf for a patient who never comes
        start[:, i], who[:, i] = begin, np.where(came[:, i], k, -1)
        free[rows, k] = np.where(came[:, i], begin + s[:, i], f)
    wait = np.where(came, start - np.where(came, a, 0.0), np.nan)
    return {"start": start, "wait": wait, "departure": np.where(came, start + s, np.inf), "server": who}


def present_on_arrival(arrival, departure) -> np.ndarray:
    """How many patients are in the department just after each one arrives, the new arrival included.

    🗣️ Plain: every time someone comes through the door, count heads: those waiting plus those being treated. The
    number of beds or stretcher spaces a stretch of time needs is the largest of these counts, because the count only
    goes up when someone arrives.
    💻 Developer: arrival and departure are one run (length n) or many (R × n, padded with inf arrivals as in
    queue_run_many). Per row, arrivals so far minus departures so far, by binary search: O(R·n log n). Returns integer
    counts of the same shape; padded entries get 0.
    🔬 Technical: N(t) = #{j : a_j ≤ t < d_j}, evaluated at t = a_i: #{j : a_j ≤ a_i} − #{j : d_j ≤ a_i}. N(t) is
    right-continuous and rises only at arrivals, so sup over [u, v) of N is the larger of N(u) and the largest N(a_i)
    with u ≤ a_i < v. It equals queue_balance's waiting + in_treatment at each arrival time.

    Hand-derived: arrivals 0, 1, 2 leaving at 3, 5, 7: counts 1, 2, 3. Leaving at 1.5, 5, 7 instead: 1, 2, 2 (the first
    has gone by time 2).
    """
    a, d = np.asarray(arrival, float), np.asarray(departure, float)
    if a.shape != d.shape or a.ndim not in (1, 2):
        raise ValueError("arrival and departure must be the same shape, one run or runs × patients")
    one = a.ndim == 1
    a, d = np.atleast_2d(a), np.atleast_2d(d)
    came = np.isfinite(a)
    d = np.where(came, d, np.inf)
    ar, dr, out = np.sort(a, 1), np.sort(d, 1), np.zeros(a.shape, int)
    for r in range(a.shape[0]):
        out[r] = np.searchsorted(ar[r], a[r], side="right") - np.searchsorted(dr[r], a[r], side="right")
    return np.where(came, out, 0)[0] if one else np.where(came, out, 0)
