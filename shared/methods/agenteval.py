"""shared.methods.agenteval — judging an agent by its record of runs (module 33, Agent Evaluation, 01).

An agent here is a program that does a whole task on its own (writes a notebook, drafts a discharge letter); a harness is
the set of checks around it. Each run ends clean or not by some named check. These functions turn a sequence of such
verdicts into the numbers a decision to leave the agent unattended needs: the failure rate a run of clean results can
certify (the zero-failure, or success-run, bound), the number of clean runs a tolerated rate requires, the chance that
k tries give at least one clean result (pass@k) or k clean results (pass^k), how long streaks are and when the first
one of a given length ends, how likely a streak is by luck, what a rule "stop checking after n clean in a row" would
have cost on a record, and whether a record's failures are spread as one constant rate would spread them."""
from __future__ import annotations

import math

import numpy as np

__all__ = ["failure_bound", "runs_needed", "pass_at_k", "pass_hat_k", "longest_streak", "streak_end",
           "streak_probability", "expected_wait", "stop_rule_replay", "segment_probability", "span_probability"]


def failure_bound(k, n, level: float = 0.95) -> float:
    """One-sided exact upper bound on a failure rate after k failures in n runs.

    🗣️ Plain: if a new assistant took 3 blood pressures and got all 3 right, we cannot say they never get one wrong; we
    can only say their error rate is probably below some ceiling. This gives that ceiling: the highest error rate that
    would still make the record seen at least 5% likely (for level 0.95). With no runs there is no ceiling (1).
    💻 Developer: k = 0: 1 − (1 − level)^{1/n}; k = n: 1; otherwise Beta⁻¹(level; k + 1, n − k) (scipy.stats.beta.ppf).
    n = 0 gives 1. O(1).
    🔬 Technical: the one-sided Clopper–Pearson bound θ_U solving P(X ≤ k | n, θ_U) = 1 − level for X ~ Bin(n, θ); since
    P(X ≤ k | n, θ) is decreasing in θ, P_θ(θ_U < θ) ≤ 1 − level for every θ. At k = 0 it is the success-run bound
    1 − α^{1/n} (α = 1 − level), which is about −ln α / n, 2.996/n at 95% ("rule of three"). It assumes the n runs are
    independent with one common θ and that n was fixed before the runs were looked at.

    Hand-derived: failure_bound(0, 3) = 1 − 0.05^{1/3} = 0.6315968; failure_bound(0, 59) = 1 − 0.05^{1/59} = 0.0495076;
    failure_bound(1, 5) = 0.6574083 (it solves (1 − θ)^5 + 5θ(1 − θ)^4 = 0.05); failure_bound(0, 0) = 1;
    failure_bound(5, 5) = 1.
    """
    k, n = int(k), int(n)
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    if n == 0 or k == n:
        return 1.0
    if k == 0:
        return float(1 - (1 - level) ** (1 / n))
    from scipy.stats import beta
    return float(beta.ppf(level, k + 1, n - k))


def runs_needed(q: float, level: float = 0.95) -> int:
    """The fewest clean runs, with no failure, that certify a failure rate below q at the given level.

    🗣️ Plain: decide first how often the agent may be wrong, say 1 time in 20. This says how many runs in a row you must
    watch, every one right, before you can say that with 95% confidence: an agent that is wrong 1 time in 20 or more
    would get that many right in a row less than 5% of the time.
    💻 Developer: ⌈ln(1 − level) / ln(1 − q)⌉, with the ratio rounded to 9 decimals before the ceiling so that an exact
    integer is not pushed up by floating-point error. 0 < q < 1. O(1).
    🔬 Technical: the smallest n with (1 − q)^n ≤ α, α = 1 − level, i.e. failure_bound(0, n) ≤ q: for every θ ≥ q,
    P_θ(n clean in n) = (1 − θ)^n ≤ α. Since −ln(1 − q) ≥ q, n ≤ ⌈−ln α / q⌉, about 3/q at 95%. Same assumptions as
    failure_bound: independent runs, one common θ, n fixed in advance.

    Hand-derived: runs_needed(0.05) = ⌈2.995732 / 0.051293⌉ = ⌈58.40⌉ = 59; runs_needed(0.10) = ⌈28.43⌉ = 29;
    runs_needed(0.01) = ⌈298.07⌉ = 299; runs_needed(0.5) = ⌈4.32⌉ = 5; runs_needed(0.5, level=0.75) = 2 exactly.
    """
    if not 0 < q < 1:
        raise ValueError("need 0 < q < 1")
    return int(math.ceil(round(math.log(1 - level) / math.log(1 - q), 9)))


def pass_at_k(p, k: int):
    """The chance that at least one of k independent tries is clean (pass@k).

    🗣️ Plain: if each try comes out right with chance p, and someone picks the right one afterwards, k tries give at
    least one right answer with this chance. It suits a watched agent, where a person can choose; it says nothing about
    an agent left alone, whose every answer is used.
    💻 Developer: 1 − (1 − p)^k, vectorised over p. O(1) per value.
    🔬 Technical: for k independent Bernoulli(p) tries, P(at least one success) = 1 − (1 − p)^k. If p varies across tasks
    with mean p̄, E[1 − (1 − p)^k] ≤ 1 − (1 − p̄)^k by Jensen's inequality (the map is concave in p), so the formula at p̄
    is an upper bound on the average pass@k of independent retries.

    Hand-derived: pass_at_k(0.5, 2) = 0.75; pass_at_k(0.039, 2) = 1 − 0.961² = 0.076479; pass_at_k(0, 3) = 0;
    pass_at_k(1, 1) = 1.
    """
    p = np.asarray(p, float)
    out = 1 - (1 - p) ** k
    return float(out) if out.ndim == 0 else out


def pass_hat_k(p, k: int):
    """The chance that all of k independent runs are clean (pass^k).

    🗣️ Plain: if each run comes out right with chance p, and nobody checks, the chance that the next k runs are all right
    is p multiplied by itself k times. It falls fast: at p = 0.9, ten runs in a row are all right only 0.35 of the time.
    💻 Developer: p ** k, vectorised over p. O(1) per value.
    🔬 Technical: for k independent Bernoulli(p) runs, P(all k succeed) = p^k, the reliability an unattended agent needs;
    pass@k = 1 − (1 − p)^k is its mirror for a watched one. With p varying across tasks, E[p^k] ≥ p̄^k (Jensen, convex
    map), so p̄^k is a lower bound on the average.

    Hand-derived: pass_hat_k(0.5, 2) = 0.25; pass_hat_k(0.9, 10) = 0.3486784; pass_hat_k(0.19, 3) = 0.006859;
    pass_hat_k(1, 7) = 1.
    """
    p = np.asarray(p, float)
    out = p ** k
    return float(out) if out.ndim == 0 else out


def longest_streak(flags) -> int:
    """The longest run of consecutive clean results (True values) in a sequence.

    🗣️ Plain: line up the results in the order they happened and count the longest unbroken stretch of right answers.
    💻 Developer: one pass, a counter reset at every False, its maximum returned. O(N) time, O(1) memory.
    🔬 Technical: max over windows of the window's length among windows holding only successes. Read off one record it is
    a maximum over many overlapping windows, so it is at least as long as the streak in any window fixed in advance: the
    success-run bound read from it is optimistic (streak_probability gives by how much).

    Hand-derived: longest_streak([1, 1, 0, 1, 1, 1, 0]) = 3; longest_streak([0, 0]) = 0; longest_streak([]) = 0;
    longest_streak([True] * 4) = 4.
    """
    best = cur = 0
    for x in flags:
        cur = cur + 1 if bool(x) else 0
        best = max(best, cur)
    return best


def streak_end(flags, n: int):
    """The position (from 0) of the result that completes the first run of n clean results, or None.

    🗣️ Plain: walking along the results in order, this is where you would first have seen n right answers in a row.
    💻 Developer: one pass with a counter reset at every False; return the index i at which it first reaches n. O(N).
    🔬 Technical: the stopping time T_n = min{t : Y_{t−n+1} = … = Y_t = 1} (0-based), None if the record holds no such t.
    A rule that stops checking at T_n looks at the record as it grows, so it is a sequential rule, not a fixed block.

    Hand-derived: streak_end([0, 1, 1, 0, 1, 1, 1], 2) = 2; streak_end([0, 1, 1, 0, 1, 1, 1], 3) = 6;
    streak_end([0, 1, 1, 0, 1, 1, 1], 4) = None; streak_end([1], 1) = 0.
    """
    if n < 1:
        raise ValueError("need n >= 1")
    cur = 0
    for i, x in enumerate(flags):
        cur = cur + 1 if bool(x) else 0
        if cur == n:
            return i
    return None


def streak_probability(p: float, n: int, N: int) -> np.ndarray:
    """The chance that a run of at least n clean results has appeared by each of the first N runs, by luck alone.

    🗣️ Plain: even an agent that is usually wrong gets a few right in a row now and then. This works out, run by run, the
    chance that such a lucky stretch of n has turned up so far, if each run is right with chance p, independently.
    💻 Developer: a Markov chain on the current streak length 0 … n, with n absorbing: from s < n, a clean run moves to
    s + 1 and a failure to 0. Returns P(absorbed by t) for t = 0 … N, an array of length N + 1. O(N·n) time; O(n) working
    memory besides the returned array.
    🔬 Technical: with Y_t i.i.d. Bernoulli(p), S(p, n, t) = P(T_n ≤ t), T_n the first time n successes in a row are
    complete. S(p, n, n) = p^n, S is non-decreasing in t and tends to 1 as t → ∞ for any p > 0. So a rule that stops at
    the first streak of n = runs_needed(q) certifies θ < q falsely with probability S(1 − q, n, N) once N runs have been
    watched, which rises from at most α at N = n towards 1 (S(p, n, n + 1) = p^n·(2 − p), so for q = 0.05 and 0.10 it
    already exceeds α = 0.05 at N = n + 1, though not for every q: q = 0.5 gives 0.047).

    Hand-derived: streak_probability(0.5, 2, 3) = [0, 0, 0.25, 0.375] (HHH, HHT and THH of 8 tosses);
    streak_probability(0.95, 59, 59)[-1] = 0.95^59 = 0.0484945; streak_probability(1, 2, 2) = [0, 0, 1].
    """
    if n < 1 or N < 0:
        raise ValueError("need n >= 1 and N >= 0")
    s = np.zeros(n + 1)
    s[0] = 1.0
    out = np.zeros(N + 1)
    for t in range(1, N + 1):
        nxt = np.zeros(n + 1)
        nxt[n] = s[n] + p * s[n - 1]
        nxt[0] = (1 - p) * s[:n].sum()
        nxt[1:n] += p * s[: n - 1]
        s = nxt
        out[t] = s[n]
    return out


def expected_wait(p: float, n: int) -> float:
    """The expected number of runs until the first run of n clean results.

    🗣️ Plain: if each run is right with chance p, this is how many runs you should expect to watch, on average, before
    n right answers in a row first turn up.
    💻 Developer: (1 − p^n) / ((1 − p)·p^n); n when p = 1; infinity when p = 0. O(1).
    🔬 Technical: E[T_n] for i.i.d. Bernoulli(p) trials, from the renewal argument E = Σ_{j=1}^{n} p^{−j}
    = (1 − p^n)/((1 − p)p^n). It grows like p^{−n}, so for small p and a long required streak the wait is astronomically
    long: the streak is not merely unlikely soon, it is practically never seen.

    Hand-derived: expected_wait(0.5, 2) = 0.75 / 0.125 = 6 (the classic wait for two heads); expected_wait(0.5, 1) = 2;
    expected_wait(1, 5) = 5; expected_wait(0, 3) = inf.
    """
    if p <= 0:
        return math.inf
    if p >= 1:
        return float(n)
    return float((1 - p ** n) / ((1 - p) * p ** n))


def stop_rule_replay(clean, n: int, fixed=None) -> dict:
    """Replay "check every output until n in a row are clean, then stop checking" on a record of check verdicts.

    🗣️ Plain: suppose a senior checks every piece of the agent's work and stops checking once n pieces in a row needed
    no correction. Run on a real record, this says when they would have stopped, how many checks they would have done,
    how many pieces would then have gone out unchecked, and how many of those the check would have faulted. A check only
    helps when the fault it finds is then put right, so it can also count, among the unchecked faulty pieces, those the
    record shows were put right after checking. It gives the break-even: stopping saves checks but lets faults out, and
    it pays only if a fault that checking would have put right costs less than this many checks.
    💻 Developer: stop = streak_end(clean, n); checked = stop + 1 (all N if None); unchecked = N − checked; missed = the
    False values after stop; removed = those of them with fixed True (= missed when fixed is None: every fault found is
    taken as put right); break_even = unchecked / removed (inf when nothing is removed, nan when nothing is unchecked).
    Returns {"stop", "checked", "unchecked", "missed", "removed", "break_even"}. O(N).
    🔬 Technical: with per-check cost c and per-fault cost m, checking everything costs N·c + m·(faults left after
    checking); the rule saves c on each unchecked output and adds m for each unchecked fault that checking would have
    removed, while a fault checking leaves in costs m under both. So the rule is cheaper exactly when
    m/c < unchecked/removed. With fixed None every fault found counts as removed and the ratio is unchecked/missed,
    which understates the break-even whenever checking leaves some faults in (removed ≤ missed). Both counts take the
    record's verdicts as the truth: faults the check itself misses are in no column, and an unchecked output is assumed
    to have fared as its check did.

    Hand-derived: stop_rule_replay([1, 0, 1, 1, 0, 1, 0], 2) = {stop 3, checked 4, unchecked 3, missed 2, removed 2,
    break_even 1.5}; with fixed = [1, 1, 1, 1, 1, 1, 0] the fault at position 4 was put right and the one at 6 was not,
    so removed 1 and break_even 3 / 1 = 3; stop_rule_replay([1, 0, 1], 2) = {stop None, checked 3, unchecked 0,
    missed 0, removed 0, break_even nan}.
    """
    flags = [bool(x) for x in clean]
    fix = flags if fixed is None else [bool(x) for x in fixed]
    if len(fix) != len(flags):
        raise ValueError("clean and fixed must have the same length")
    stop = streak_end(flags, n)
    checked = len(flags) if stop is None else stop + 1
    rest = list(zip(flags[checked:], fix[checked:]))
    missed = sum(1 for x, _ in rest if not x)
    removed = missed if fixed is None else sum(1 for x, f in rest if not x and f)
    unchecked = len(rest)
    be = math.nan if unchecked == 0 else (math.inf if removed == 0 else unchecked / removed)
    return {"stop": stop, "checked": checked, "unchecked": unchecked, "missed": missed, "removed": removed,
            "break_even": be}


def segment_probability(N: int, k: int, m: int) -> float:
    """The chance that all k failures of a record of N runs fall in one stretch of m runs named in advance.

    🗣️ Plain: if the agent's chance of failing never changed, its failures would be scattered at random along the record.
    This is the chance that all k of them still land inside one stretch chosen beforehand, say the 135 runs before a rule
    changed: a small value says the failures were not scattered as one unchanging chance would scatter them.
    💻 Developer: C(m, k) / C(N, k) with math.comb; 0 when k > m. O(k).
    🔬 Technical: under exchangeability (every arrangement of k failures among N positions equally likely, which holds
    for i.i.d. runs with one θ given the total k), the k failure positions are a uniform k-subset of {1, …, N}, and the
    chance that it lies inside a fixed set of m positions is C(m, k)/C(N, k): Fisher's exact one-sided p-value for "no
    failure outside the stretch". It conditions on k, so it does not depend on θ.

    Hand-derived: segment_probability(4, 2, 2) = C(2, 2)/C(4, 2) = 1/6; segment_probability(205, 8, 135) =
    C(135, 8)/C(205, 8) = 0.0328778; segment_probability(5, 0, 1) = 1; segment_probability(5, 3, 2) = 0.
    """
    if not 0 <= k <= N or not 0 <= m <= N:
        raise ValueError("need 0 <= k <= N and 0 <= m <= N")
    return math.comb(m, k) / math.comb(N, k)


def span_probability(N: int, k: int, w: int) -> float:
    """The chance that all k failures of a record of N runs fall within some w runs in a row, wherever they lie.

    🗣️ Plain: the same question as segment_probability when the stretch was not named in advance: if the chance of failing
    never changed, how likely is it that all k failures crowd into w neighbouring runs somewhere along the record? A burst
    of failures after a long clean streak is what this measures.
    💻 Developer: Σ over d = k − 1 … w − 1 of (N − d)·C(d − 1, k − 2), divided by C(N, k), for k ≥ 2; 1 for k ≤ 1 (and
    w ≥ 1). O(w).
    🔬 Technical: under exchangeability the k failure positions are a uniform k-subset of {1, …, N}. A k-subset with
    max − min = d has N − d choices of its minimum and C(d − 1, k − 2) choices of its inner k − 2 points, so P(max − min
    ≤ w − 1) is the sum given. Because the span is read off the record, it answers "how crowded are the failures", not
    "how many fell in a stretch picked after looking", which would need a correction for the choice.

    Hand-derived: span_probability(3, 2, 2) = 2/3 ({1,2} and {2,3} of three pairs); span_probability(10, 3, 3) =
    8·C(1, 1)/C(10, 3) = 8/120 = 0.0666667; span_probability(205, 5, 27) = 0.0009545 (the sum over d = 4 … 26);
    span_probability(7, 1, 1) = 1; span_probability(5, 5, 5) = 1.
    """
    if not 0 <= k <= N or w < 1:
        raise ValueError("need 0 <= k <= N and w >= 1")
    if k <= 1:
        return 1.0
    return sum((N - d) * math.comb(d - 1, k - 2) for d in range(k - 1, min(w, N))) / math.comb(N, k)
