"""shared.methods.bandits — rules that choose, patient by patient, which of k treatment arms to give when no arm's
response rate is known (module 21, Bandits, 21.01.01): equal allocation in permuted blocks, explore then commit,
ε-greedy, UCB and Thompson sampling, simulated over many trials at once; the tallies a trial reports, the responders
lost against giving every patient the best arm, the arm a trial names at the end, the UCB1 bound, and two tests of two
arms that allow for the allocation (within periods of time; by re-running the rule).

Conventions. Outcomes are a table Y of shape (runs, n, k): Y[r, t, a] is True when patient t of run r would respond to
arm a. Every rule reads the same table, so rules are compared on the same patients (common random numbers). Arms are
numbered 0 … k − 1 in code (1 … k in prose). A rule returns `arm`, shape (runs, n), int8: the arm each patient was
given. Patient t (counting from 0, so t is also the number of patients treated before) is chosen from the outcomes of
patients 0 … t − 1 only: every outcome is known before the next patient arrives.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

__all__ = ["ucb_index", "allocate", "tally", "regret", "named_arm", "ucb1_bound", "stratified_test",
           "rerandomisation_test"]

RULES = ("equal", "etc", "egreedy", "ucb", "thompson")


def _pick(v, rng) -> np.ndarray:
    """Row-wise argmax of v (runs, k); ties broken at random, one uniform draw per entry."""
    u = rng.random(v.shape)
    return np.where(v >= v.max(1, keepdims=True) - 1e-12, u, -1.0).argmax(1)


def _choose(rule: str, dial, wins, pulls, t: int, rng) -> np.ndarray:
    """The arm for patient t under a patient-by-patient rule, from the wins and pulls of patients 0 … t − 1."""
    runs, k = pulls.shape
    if rule == "thompson":
        return rng.beta(dial[0] + wins, dial[1] + pulls - wins).argmax(1)
    if rule not in ("egreedy", "ucb"):
        raise ValueError("a patient-by-patient rule is 'egreedy', 'ucb' or 'thompson'")
    if t < k:
        return np.full(runs, t)
    if rule == "ucb":
        return _pick(ucb_index(wins, pulls, t, dial), rng)
    greedy, u, other = _pick(wins / pulls, rng), rng.random(runs), rng.integers(k, size=runs)
    return np.where(u < dial, other, greedy)


def _z(pulls, wins) -> np.ndarray:
    """Pooled two-proportion z of arm 1 against arm 0 (statistics.two_proportion_test); 0 when it is undefined."""
    n1, n0, x1, x0 = pulls[:, 1], pulls[:, 0], wins[:, 1], wins[:, 0]
    ok = (n1 > 0) & (n0 > 0)
    s1, s0 = np.where(ok, n1, 1), np.where(ok, n0, 1)
    pbar = (x1 + x0) / (s1 + s0)
    se = np.sqrt(pbar * (1 - pbar) * (1 / s1 + 1 / s0))
    return np.divide(x1 / s1 - x0 / s0, se, out=np.zeros(len(n1)), where=ok & (se > 0))


def ucb_index(wins, pulls, t, c: float = 1.0):
    """Upper confidence bound (UCB) index of each arm: its observed response rate plus a bonus for being little tried.

    🗣️ Plain: each arm gets a score, the share of its patients who responded so far plus an allowance for doubt. The
    allowance is large for an arm few patients have had and shrinks as more have it, so no arm is written off on a
    handful of patients. The next patient gets the arm with the highest score.
    💻 Developer: wins/pulls + c·√(2·ln t / pulls), elementwise, vectorised over runs and arms; t is the number of
    patients treated so far, over all arms, and pulls ≥ 1 for every arm. O(k) a run a patient.
    🔬 Technical: c = 1 is UCB1 of Auer, Cesa-Bianchi and Fischer (2002): x̄ⱼ + √(2 ln t / nⱼ), for which Hoeffding's
    inequality puts the true rate above the index with probability at most t⁻⁴. A smaller c is a heuristic with no
    such guarantee; c = 0 is the greedy rule.

    Hand-derived: one patient on the arm, who responded, t = 5, c = 1: 1 + √(2 ln 5) = 1 + 1.79412258 = 2.79412258; who
    did not: 1.79412258. Two responses in four, t = 10, c = 0.5: 0.5 + 0.5·√(2 ln 10 / 4) = 0.5 + 0.5 × 1.07298352 =
    1.03649176.
    """
    wins, pulls = np.asarray(wins, float), np.asarray(pulls, float)
    out = wins / pulls + c * np.sqrt(2 * np.log(t) / pulls)
    return float(out) if np.ndim(out) == 0 else out


def allocate(Y, rule: str, dial=None, seed: int = 0) -> np.ndarray:
    """The arm each patient is given, patient by patient, under one allocation rule, for many trials at once.

    🗣️ Plain: a rule for a trial in which each new patient's treatment may depend on how the earlier patients did.
    Equal allocation gives every arm the same number of patients, in a fresh random order within each block of k
    patients, as most trials do now. Explore then commit does that for m patients an arm, then gives every later
    patient the arm with the best response rate so far. ε-greedy gives the best-so-far arm, except that with chance ε
    a patient gets an arm picked at random. UCB gives the arm with the highest score of rate plus doubt allowance
    (ucb_index). Thompson sampling keeps a belief about each arm's rate, draws one plausible rate for each arm from it,
    and gives the arm whose draw is highest, so an arm is chosen about as often as it is believed to be the best.
    💻 Developer: Y (runs, n, k) bool. rule and dial: "equal" (no dial); "etc", dial m, patients an arm before
    committing (m·k ≥ n never commits, so it is equal allocation); "egreedy", dial ε; "ucb", dial c; "thompson",
    dial (a, b), a Beta(a, b) prior on every arm. ε-greedy and UCB first give patients 1 … k one arm each, in order;
    Thompson has no such start. Ties go at random. Every step draws the same random numbers whatever the dial, so
    dials are compared on the same coins. A loop over the n patients, vectorised over runs: O(n·runs·k) time,
    O(runs·k) memory besides Y and the (runs, n) int8 output.
    🔬 Technical: a policy maps the history (a₁, y₁, …, aₜ₋₁, yₜ₋₁) to aₜ. Equal allocation ignores outcomes; explore
    then commit ignores them until the commit; ε-greedy plays a uniformly random arm with probability ε at every step,
    so its expected regret grows linearly in n; UCB1 (c = 1) has expected regret O(Σⱼ ln n / Δⱼ) (ucb1_bound);
    Thompson sampling draws θⱼ ~ Beta(a + sⱼ, b + fⱼ), sⱼ and fⱼ the responses and non-responses on arm j, and plays
    argmaxⱼ θⱼ, so aₜ = j with the posterior probability that j is best (Thompson 1933).

    Hand-derived: k = 2, arm 0 always responds and arm 1 never. "egreedy", ε = 0: arms 0, 1 (the start), then 0 for
    every later patient. "ucb", c = 1: the third patient's indices are 1 + √(2 ln 2) = 2.17741002 and 1.17741002, so
    arm 0. "etc", m = 2: each arm twice among the first four, then arm 0. "equal", n = 4: each arm twice. "thompson",
    Beta(1, 1): after one patient on each arm the beliefs are Beta(2, 1) and Beta(1, 2), so the third patient gets arm
    0 with probability ∫ 2(1 − y)(1 − y²) dy = 5/6.
    """
    Y = np.asarray(Y, bool)
    Y = Y[None] if Y.ndim == 2 else Y
    runs, n, k = Y.shape
    rng, rows = np.random.default_rng(seed), np.arange(runs)
    if rule in ("equal", "etc"):
        nb = -(-n // k)
        blocks = rng.permuted(np.tile(np.arange(k, dtype=np.int8), (runs, nb, 1)), axis=2).reshape(runs, nb * k)[:, :n]
        if rule == "equal" or int(dial) * k >= n:
            return np.ascontiguousarray(blocks)
        e = int(dial) * k
        arm = blocks.copy()
        arm[:, e:] = named_arm(*tally(blocks[:, :e], Y[:, :e]), rng=rng)[:, None]
        return arm
    arm = np.empty((runs, n), np.int8)
    pulls, wins = np.zeros((runs, k)), np.zeros((runs, k))
    for t in range(n):
        a = _choose(rule, dial, wins, pulls, t, rng)
        arm[:, t] = a
        pulls[rows, a] += 1
        wins[rows, a] += Y[rows, t, a]
    return arm


def tally(arm, Y, upto: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Patients given each arm, and how many of them responded, over the first `upto` patients of each run.

    🗣️ Plain: the two counts a trial reports for each arm: how many patients had it, and how many responded. Their
    ratio is the arm's observed response rate.
    💻 Developer: arm (runs, n) int, Y (runs, n, k) bool; returns (pulls, wins), each (runs, k) int, from a one-hot
    of arm; O(runs·n·k) time and memory.
    🔬 Technical: Nⱼ(t) = Σ_{s≤t} 1{aₛ = j}, Sⱼ(t) = Σ_{s≤t} 1{aₛ = j}·yₛ. The plain average Sⱼ/Nⱼ is unbiased for
    μⱼ when Nⱼ does not depend on the outcomes; when it does, as under every adaptive rule here, it need not be.

    Hand-derived: one run, arms [0, 1, 0], outcomes of the arms given 1, 0, 0: pulls [2, 1], wins [1, 0]; over the
    first two patients: pulls [1, 1], wins [1, 0].
    """
    arm, Y = np.asarray(arm, np.intp), np.asarray(Y, bool)
    if upto is not None:
        arm, Y = arm[:, :upto], Y[:, :upto]
    y = np.take_along_axis(Y, arm[..., None], 2)[..., 0]
    hot = arm[..., None] == np.arange(Y.shape[-1])
    return hot.sum(1), (hot & y[..., None]).sum(1)


def regret(arm, rates) -> np.ndarray:
    """Responders lost so far, on average, against giving every patient the truly best arm (expected regret).

    🗣️ Plain: each patient given an arm worse than the best costs, on average, the difference in their response
    rates: a tenth of a responder for an arm 0.1 worse. Adding these up over the patients gives the responders the
    trial lost by not knowing the best arm. Only a simulation can compute it: it needs the true rates.
    💻 Developer: gaps = max(rates) − rates per run; cumulative sum over patients of gaps[arm]; rates (k,) or
    (runs, k); returns (runs, n) float. O(runs·n).
    🔬 Technical: the pseudo-regret R̄ₙ = Σₜ (μ* − μ_{aₜ}) = Σⱼ Δⱼ Nⱼ(n); its mean over runs estimates the expected
    regret E[Rₙ] = Σⱼ Δⱼ E[Nⱼ(n)]. It is not the count of responders lost, Σₜ (yₜ(a*) − yₜ(aₜ)), which has the same
    expectation and more spread.

    Hand-derived: rates [0.3, 0.5], arms [0, 1, 0]: gaps [0.2, 0], cumulative [0.2, 0.2, 0.4].
    """
    arm, rates = np.asarray(arm, np.intp), np.asarray(rates, float)
    gaps = np.broadcast_to(rates.max(-1, keepdims=True) - rates, (arm.shape[0], rates.shape[-1]))
    return np.cumsum(np.take_along_axis(gaps, arm, 1), 1)


def named_arm(pulls, wins, seed: int = 0, rng=None) -> np.ndarray:
    """The arm a trial names best at the end: the highest observed response rate, among arms given to anyone.

    🗣️ Plain: at the end of the trial, the arm whose patients responded most often, as a share of its patients, is
    the one the trial reports as best. An arm no patient had cannot be named. A tie is settled by a coin.
    💻 Developer: rate = wins/pulls, −∞ where pulls = 0; argmax per run with ties at random (rng, or a generator
    seeded with seed); O(runs·k).
    🔬 Technical: argmaxⱼ Sⱼ/Nⱼ. Its loss for each later patient, μ* − μ_named, is the simple regret, the target of a
    best-arm identification design; the cumulative regret (regret) is a different target.

    Hand-derived: pulls [[2, 1, 0]], wins [[1, 1, 0]]: rates 0.5, 1.0 and none, so arm 1. pulls [[2, 2]], wins
    [[1, 1]]: a tie, settled at random.
    """
    pulls, wins = np.asarray(pulls, float), np.asarray(wins, float)
    rate = np.where(pulls > 0, wins / np.where(pulls > 0, pulls, 1), -np.inf)
    return _pick(rate, rng if rng is not None else np.random.default_rng(seed))


def ucb1_bound(rates, n: int) -> float:
    """Auer, Cesa-Bianchi and Fischer's (2002) upper bound on UCB1's expected responders lost after n patients.

    🗣️ Plain: a guarantee proved for UCB1 (c = 1): on average it never loses more than this many responders. The
    guarantee is loose: for a few thousand patients or fewer it can exceed what giving every patient the worst arm
    would lose, and then it rules nothing out.
    💻 Developer: Σ over arms with gap Δ > 0 of 8·ln n / Δ, plus (1 + π²/3)·ΣΔ; O(k).
    🔬 Technical: Theorem 1 of Auer et al. (2002): for rewards in [0, 1] and every n, E[Rₙ] ≤ 8 Σ_{j: Δⱼ>0} ln n / Δⱼ +
    (1 + π²/3) Σⱼ Δⱼ. It holds at every n, but rules something out only when it is below n·maxⱼ Δⱼ.

    Hand-derived: rates [0.5, 0.3], n = 100: 8 ln 100 / 0.2 + (1 + π²/3) × 0.2 = 184.20680744 + 0.85797363 =
    185.06478107, against 100 × 0.2 = 20 for the worse arm throughout.
    """
    r = np.asarray(rates, float)
    gap = r.max() - r
    return float(8 * math.log(n) * (1 / gap[gap > 0]).sum() + (1 + math.pi ** 2 / 3) * gap.sum())


def stratified_test(arm, y, periods: int) -> dict:
    """Two-arm test of response rates within consecutive periods of the trial, pooled (Cochran–Mantel–Haenszel).

    🗣️ Plain: if response rates drift over the months of a trial and one arm is given mostly late, it can look better
    only because it was given later. This test compares the two arms within each period of the trial (the first
    tenth of patients, the second, and so on) and adds up the comparisons, so a drift from one period to the next
    cannot pass for a difference between the arms.
    💻 Developer: arm (runs, n) in {0, 1}, y (runs, n) bool, the outcomes of the arms given. Split the n patients into
    `periods` consecutive blocks (np.array_split). In a block: N patients, m responders, n₁ on arm 1, a responders on
    arm 1; E = n₁m/N, V = n₁(N − n₁)m(N − m)/(N²(N − 1)). z = Σ(a − E)/√ΣV, p = 2Φ(−|z|); z = 0 and p = 1 when ΣV = 0.
    O(runs·n).
    🔬 Technical: the Cochran–Mantel–Haenszel statistic for K 2 × 2 tables; under H₀ (common odds ratio 1) with each
    table's margins fixed, z → N(0, 1). With one period it is the pooled two-proportion z times √((N − 1)/N). Under
    adaptive allocation the margins depend on earlier outcomes, so the null distribution is approximate: it removes
    confounding by period, not drift within a period, nor the effect of allocation on the test itself.

    Hand-derived: one run, two periods of four patients: arms [0, 0, 1, 1 | 0, 1, 1, 1], outcomes [0, 0, 1, 0 | 1, 1,
    1, 1]. Period 1: N 4, m 1, n₁ 2, a 1, E 0.5, V 2·2·1·3/(16·3) = 0.25. Period 2: m = N, so V = 0 and a − E = 3 − 3
    = 0. z = 0.5/√0.25 = 1, p = 0.31731051.
    """
    arm, y = np.asarray(arm), np.asarray(y, float)
    num, var = np.zeros(arm.shape[0]), np.zeros(arm.shape[0])
    for idx in np.array_split(np.arange(arm.shape[1]), periods):
        one, yy = arm[:, idx] == 1, y[:, idx]
        N, m, n1, a = len(idx), yy.sum(1), one.sum(1), (yy * one).sum(1)
        num += a - n1 * m / N
        if N > 1:
            var += n1 * (N - n1) * m * (N - m) / (N ** 2 * (N - 1))
    z = np.divide(num, np.sqrt(var), out=np.zeros_like(num), where=var > 0)
    out = {"z": z, "p": 2 * ndtr(-np.abs(z))}
    return {key: (float(v[0]) if v.shape == (1,) else v) for key, v in out.items()}


def rerandomisation_test(y, arm, rule: str, dial, reruns: int = 100, seed: int = 0) -> dict:
    """Two-arm test that re-runs the allocation rule on the trial's own outcomes, as if the arms were the same.

    🗣️ Plain: if the two arms are truly the same, each patient would have had the same outcome whichever arm they got.
    So keep the patients' outcomes in their order, let the rule allocate them again, many times, and see how often the
    re-run gap between the arms is at least as large as the gap the trial saw. If that is rare, the arms differ. The
    yardstick is built from the rule itself, so a drift over time or a lopsided split cannot fool it.
    💻 Developer: y (T, n) bool, the outcomes in patient order; arm (T, n) in {0, 1}, the allocation the trial used.
    Observed z: the pooled two-proportion z of arm 1 against arm 0 (statistics.two_proportion_test; 0 when an arm had no
    patients). Re-run the rule `reruns` times a trial with every arm giving patient t the outcome y[t], via the same
    patient-by-patient step as allocate ("egreedy", "ucb" or "thompson"), and take z each time. p = (1 + #{|z_rerun| ≥
    |z_obs|})/(reruns + 1). O(T·reruns·n) time, O(T·reruns) memory.
    🔬 Technical: under H₀ (no arm effect for any patient), the outcome sequence is fixed whatever the allocation, and
    the observed allocation is one draw of the rule given that sequence; so the re-runs and the observed statistic are
    exchangeable and P(p ≤ α) ≤ α exactly (up to the Monte Carlo resolution 1/(reruns + 1)), for any drift in time.
    It needs a randomised rule: UCB, nearly deterministic, gives re-runs equal to the trial and p near 1 (no power).

    Hand-derived: three patients with outcomes 1, 0, 1 and ε-greedy with ε = 1: patients 1 and 2 get arms 0 and 1 (the
    start); patient 3 gets arm 0 or 1 with chance ½ each. Arm 0 twice gives rates 1 and 0, z = −1/√(⅔·⅓·3/2) =
    −1.7320508; arm 1 twice, rates 1 and ½, z = −0.8660254. A trial that gave patient 3 arm 0 has p → ½; arm 1, p = 1.
    """
    y, arm = np.asarray(y, bool), np.asarray(arm, np.intp)
    T, n = y.shape
    hot = arm[..., None] == np.arange(2)
    obs = _z(hot.sum(1), (hot & y[..., None]).sum(1))
    rng, rows = np.random.default_rng(seed), np.arange(T * reruns)
    pulls, wins = np.zeros((T * reruns, 2)), np.zeros((T * reruns, 2))
    for t in range(n):
        a = _choose(rule, dial, wins, pulls, t, rng)
        pulls[rows, a] += 1
        wins[rows, a] += np.repeat(y[:, t], reruns)
    again = np.abs(_z(pulls, wins)).reshape(T, reruns)
    return {"z": obs, "p": (1 + (again >= np.abs(obs)[:, None] - 1e-12).sum(1)) / (reruns + 1)}
