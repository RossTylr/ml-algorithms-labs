"""shared.methods.hpo — hyperparameter optimisation: where to try settings, and how long to train each one (26.01.01).

A *setting* is one value for every hyperparameter of a model (learning rate, leaves per tree, ...). The search space is a
box: each hyperparameter has a range, read on a log scale when it spans orders of magnitude. Every proposal is a point
of the unit cube [0, 1]^d, and unit_to_settings maps it onto the box, so grid, random and model-based search (search.py's
bayes_search, or a library sampler fed the same unit coordinates) all draw from one space. Grid and random proposals
spend a budget of whole fits; successive halving and Hyperband spend a budget of training rounds, scoring many settings
briefly and training only the best for longer. Higher scores are better throughout, as in search.py.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

__all__ = ["unit_to_settings", "grid_unit", "random_unit", "axis_coverage", "incumbent", "successive_halving",
           "hyperband_brackets", "hyperband", "chance_kept"]


def _box(low, high, log, d) -> tuple:
    lo, hi = np.broadcast_to(np.asarray(low, float), (d,)), np.broadcast_to(np.asarray(high, float), (d,))
    lg = np.broadcast_to(np.asarray(log, bool), (d,))
    f = lambda v: np.where(lg, np.log(np.where(lg, v, 1.0)), v)
    return f(lo), f(hi), lg


def unit_to_settings(U, low, high, log=False, integer=False) -> np.ndarray:
    """Points of the unit cube, turned into settings inside the search box.

    🗣️ Plain: every hyperparameter gets a dial from 0 to 1. Dial 0 is the bottom of its range and 1 the top. On a log
    dial each equal turn multiplies the value by the same factor, so 0.01 to 0.1 takes as much turning as 0.1 to 1.
    Whole-number settings, like leaves per tree, are rounded to the nearest whole number.
    💻 Developer: U (n, d) in [0, 1]; low, high, log, integer broadcast to d columns. v = low + u·(high − low), or
    exp(ln low + u·(ln high − ln low)) on a log column; integer columns become floor(v + 0.5). Returns float (n, d);
    O(n·d).
    🔬 Technical: an affine map of u onto [a, b] on the linear or log scale, so a uniform u is uniform, or log-uniform,
    on the range. Rounding gives a whole number k the u-interval that maps into [k − ½, k + ½), so on a log scale the
    small integers get the larger shares.

    Hand-derived: u = 0.5 on a log range 0.01 to 1 is √(0.01·1) = 0.1; on a whole-number log range 2 to 32 it is
    √64 = 8; u = 0.25 on a linear range 0 to 10 is 2.5; u = 0 and 1 give the ends of every range.
    """
    U = np.atleast_2d(np.asarray(U, float))
    a, b, lg = _box(low, high, log, U.shape[1])
    v = a + U * (b - a)
    v = np.where(lg, np.exp(v), v)
    return np.where(np.broadcast_to(np.asarray(integer, bool), (U.shape[1],)), np.floor(v + 0.5), v)


def grid_unit(levels, d: int) -> np.ndarray:
    """A full grid in the unit cube: every combination of a few values per hyperparameter.

    🗣️ Plain: pick a few values for each dial, evenly spread, and try every combination. Two values on each of five
    dials is 2 × 2 × 2 × 2 × 2 = 32 fits, yet each dial is only ever tried at its two values.
    💻 Developer: levels is k (every axis) or a list (k_1, ..., k_d); axis j takes (i + ½)/k_j for i = 0..k_j − 1, the
    centres of k_j equal cells; rows are itertools.product order (last axis fastest). Returns (Π k_j, d); O(Π k_j · d).
    🔬 Technical: a k^d factorial design at cell centres. Its projection on any one axis has only k distinct points
    whatever d is, so a budget of B fits covers each axis at B^(1/d) values; random points give B distinct values on
    every axis (Bergstra and Bengio 2012).

    Hand-derived: grid_unit(2, 2) = [[0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]]; grid_unit(3, 1) =
    [[1/6], [1/2], [5/6]]; grid_unit([1, 2], 2) = [[0.5, 0.25], [0.5, 0.75]].
    """
    ks = [int(levels)] * d if np.isscalar(levels) else [int(k) for k in levels]
    if len(ks) != d:
        raise ValueError("levels must be one number or one per axis")
    axes = [(np.arange(k) + 0.5) / k for k in ks]
    return np.array(list(itertools.product(*axes)), float).reshape(-1, d)


def random_unit(n: int, d: int, seed: int | None = None) -> np.ndarray:
    """n points drawn uniformly at random in the unit cube.

    🗣️ Plain: set every dial at random, independently, for every fit. No two fits share a value, so each dial is
    tried at as many values as there are fits.
    💻 Developer: np.random.default_rng(seed).random((n, d)); the same seed gives the same points. O(n·d).
    🔬 Technical: i.i.d. U[0, 1]^d. Each axis gets n distinct values with probability 1, and the chance that none of
    n points falls in a region holding a share v of the cube is (1 − v)^n, whatever d is (Bergstra and Bengio 2012).

    Hand-derived: random_unit(3, 2, seed=0) equals np.random.default_rng(0).random((3, 2)); shape (3, 2), every value
    in [0, 1); with n = 32 and v = 0.05, (0.95)^32 = 0.19371 is the chance that no point lands in the top 5%.
    """
    return np.random.default_rng(seed).random((int(n), int(d)))


def axis_coverage(S, low, high, log=False) -> dict:
    """How well a set of tried settings covers each hyperparameter's range, one axis at a time.

    🗣️ Plain: for each dial, count how many different values were tried, and find the widest stretch of the dial,
    as a share of its whole turn, where nothing was tried. A grid with two values per dial leaves half of every dial
    untried between them; 32 random fits leave much smaller holes.
    💻 Developer: S (n, d) of settings; distinct = number of unique values per column; positions p = (g(S) − g(low)) /
    (g(high) − g(low)), g = ln on log columns; widest_gap = max of diff([0, sorted unique p, 1]). Returns {"distinct",
    "widest_gap"}, each (d,); O(n log n · d).
    🔬 Technical: the projection of the design on each axis. The widest gap is the largest empty interval of [0, 1],
    ends included; for n i.i.d. uniform points its expectation is H_{n+1}/(n + 1) (H the harmonic number), about
    ln n / n, against exactly 1/k for a grid of k ≥ 2 levels at cell centres, however many fits the grid holds.

    Hand-derived: one column tried at 0.25, 0.75, 0.25 on a linear range 0 to 1: 2 distinct, gaps 0.25, 0.5, 0.25,
    widest 0.5. Tried at 0.1, 0.4, 0.9: widest 0.5 (0.4 to 0.9). On a log range 1 to 100, values 1 and 10: positions 0
    and 0.5, widest gap 0.5.
    """
    S = np.atleast_2d(np.asarray(S, float))
    a, b, lg = _box(low, high, log, S.shape[1])
    G = np.where(lg, np.log(np.where(lg, S, 1.0)), S)
    P = (G - a) / (b - a)
    distinct = np.array([len(np.unique(S[:, j])) for j in range(S.shape[1])])
    gaps = np.array([np.diff(np.r_[0.0, np.unique(P[:, j]), 1.0]).max() for j in range(S.shape[1])])
    return {"distinct": distinct, "widest_gap": gaps}


def incumbent(scores) -> dict:
    """The search's best so far after each trial, and which trial holds it: the history of a search.

    🗣️ Plain: after every fit, ask which setting has the best score so far. That setting is the one the search
    would hand over if it stopped now. A later fit takes its place only by scoring strictly higher.
    💻 Developer: best = running maximum of scores; index[t] = the first trial reaching best[t]: it moves only on a
    strict improvement, so ties keep the earlier trial (as np.argmax). Returns {"best", "index"}; O(n).
    🔬 Technical: f*_t = max_{s ≤ t} f̂(x_s) for noisy scores f̂, with x̂_t the first maximiser. For candidates fixed
    in advance and scores unbiased for their true values f, E f*_t ≥ max_s f(x_s) ≥ E f(x̂_t) (Jensen's inequality):
    the best score so far overstates the incumbent's true score on average (Cawley and Talbot 2010). An adaptive
    search chooses its candidates from earlier scores, and the inequality is then not guaranteed.

    Hand-derived: scores [0.6, 0.7, 0.65, 0.7, 0.8] give best [0.6, 0.7, 0.7, 0.7, 0.8] and index [0, 1, 1, 1, 4].
    """
    s = np.asarray(scores, float)
    idx = np.zeros(len(s), int)
    cur = 0
    for t in range(len(s)):
        if s[t] > s[cur]:
            cur = t
        idx[t] = cur
    return {"best": np.maximum.accumulate(s), "index": idx}


def successive_halving(score, ids, rungs, eta: int = 3) -> dict:
    """Successive halving: train every setting briefly, keep the best third, train those longer, and repeat.

    🗣️ Plain: a heat, then a semi-final, then a final. Every setting runs a short race of a few training rounds; the
    best third (with eta = 3) go through to a longer race; the rest are dropped. Training stops early for most
    settings, so many more can be tried for the same training time — but a setting that starts slowly and would
    have finished first is dropped in the heats.
    💻 Developer: score(i, r) returns setting i's score after r rounds (higher is better). alive = ids; for each rung
    r_k: score every alive setting at r_k; unless it is the last rung, keep the floor(len/eta) best (at least 1), ties to
    the setting listed first, in their listed order. best = the top setting of the last rung. rounds = Σ_k n_k·(r_k −
    r_{k−1}) if each kept setting resumes its training; rounds_fresh = Σ_k n_k·r_k if it restarts. Returns {"rungs":
    [{"r", "ids", "scores", "kept"}], "best", "best_score", "rounds", "rounds_fresh"}; Σ_k n_k calls to score.
    🔬 Technical: the fixed-budget best-arm identification of Karnin, Koren and Somekh (2013), used for
    hyperparameters by Jamieson and Talwalkar (2016). Their guarantee is a sufficient condition: the best setting is
    returned when every rung is long enough for each setting's score to lie within half its gap to the best of its
    final value. When learning curves cross at the rungs used, an early rung can drop the eventual best, and later
    training cannot bring it back.

    Hand-derived: four settings, eta 2, rungs 1, 2, 4; scores at 1: [0.5, 0.7, 0.6, 0.4] keep 1 and 2; at 2: 0.71 and
    0.75 keep 2; at 4: 0.8, best 2. Rounds resumed 4·1 + 2·1 + 1·2 = 8; restarted 4·1 + 2·2 + 1·4 = 12.
    """
    alive, out, prev, rounds, fresh = list(ids), [], 0, 0, 0
    for k, r in enumerate(rungs):
        s = np.array([float(score(i, r)) for i in alive])
        rounds, fresh, prev = rounds + len(alive) * (r - prev), fresh + len(alive) * r, r
        last = k == len(rungs) - 1
        keep = np.sort(np.argsort(-s, kind="stable")[:len(alive) if last else max(1, len(alive) // eta)])
        out.append({"r": r, "ids": list(alive), "scores": s, "kept": [alive[j] for j in keep]})
        alive = [alive[j] for j in keep]
    top = int(np.argmax(out[-1]["scores"]))
    return {"rungs": out, "best": out[-1]["ids"][top], "best_score": float(out[-1]["scores"][top]), "rounds": rounds,
            "rounds_fresh": fresh}


def hyperband_brackets(r_max: int, eta: int = 3, r_min: int = 1) -> list[dict]:
    """Hyperband's plan: several runs of successive halving, from many settings started very short to a few trained in
    full.

    🗣️ Plain: nobody knows in advance how early a race can be judged. So run several competitions: one with many
    entrants and very short heats, one with fewer entrants and longer heats, and so on down to a few entrants who all
    run the full distance with no heats at all. Each costs about the same training time.
    💻 Developer: s_max = the largest s with r_min·eta^s ≤ r_max (whole numbers, no logarithm); for s = s_max..0:
    n = ceil((s_max + 1)·eta^s / (s + 1)); rung i = 0..s holds floor(n / eta^i) settings at floor(r_max·eta^(i − s)
    + ½) rounds. Returns [{"s", "n": [...], "r": [...]}], most aggressive bracket first; O(s_max²).
    🔬 Technical: Li, Jamieson, DeSalvo, Rostamizadeh and Talwalkar (2018), Algorithm 1, with R = r_max/r_min; when
    every rung restarts training, each bracket spends about (s_max + 1)·R units. It hedges the unknown rate at which
    early scores come to rank settings correctly: bracket s = 0 is random search with full training, of s_max + 1
    settings.

    Hand-derived: r_max 81, eta 3, r_min 1 (Li et al. 2018, Table 1): s = 4: n 81, 27, 9, 3, 1 at r 1, 3, 9, 27, 81;
    s = 3: 34, 11, 3, 1 at 3, 9, 27, 81; s = 2: 15, 5, 1 at 9, 27, 81; s = 1: 8, 2 at 27, 81; s = 0: 5 at 81.
    """
    s_max = 0
    while r_min * eta ** (s_max + 1) <= r_max:
        s_max += 1
    out = []
    for s in range(s_max, -1, -1):
        n = -(-((s_max + 1) * eta ** s) // (s + 1))
        out.append({"s": s, "n": [n // eta ** i for i in range(s + 1)],
                    "r": [int(np.floor(r_max * float(eta) ** (i - s) + 0.5)) for i in range(s + 1)]})
    return out


def hyperband(score, draw, r_max: int, eta: int = 3, r_min: int = 1) -> dict:
    """Hyperband: every bracket of hyperband_brackets run as successive halving on fresh settings; the best final
    score wins.

    🗣️ Plain: hold all the competitions in the plan, each with its own new entrants, and hand over the winner whose
    full-distance score is best. If short heats mislead, the competitions with long or no heats still have a fair
    chance of producing the winner.
    💻 Developer: for each bracket b (most aggressive first): ids = draw(b["n"][0]), new setting handles; res =
    successive_halving(score, ids, b["r"], eta). Every bracket ends at r_max, so the winner is the bracket whose
    best_score is highest (first on ties). Returns {"brackets": [b + res], "best", "best_score", "bracket" (its s),
    "rounds" (resumed, summed)}; the calls to score are those of the brackets.
    🔬 Technical: Li et al. (2018) return the best loss seen at any rung; here the pick is the best at r_max, which
    every bracket reaches, so the winner's score is a full-training score and is never below that of bracket s = 0,
    random search with full training. Settings are drawn afresh for each bracket (random proposals); model-based
    proposals in place of draw give BOHB (Falkner, Klein and Hutter 2018).

    Hand-derived: r_max 4, eta 2, r_min 1: brackets s = 2 (4 settings at 1, 2 at 2, 1 at 4), s = 1 (3 at 2, 1 at 4),
    s = 0 (3 at 4). With score(i, r) = r·i/100 for settings numbered 0–9 in draw order, the brackets' finals are 3,
    6 and 9, scored 0.12, 0.24 and 0.36: the winner is setting 9 from bracket 0; rounds 8 + 8 + 12 = 28.
    """
    runs = []
    for b in hyperband_brackets(r_max, eta, r_min):
        res = successive_halving(score, list(draw(b["n"][0])), b["r"], eta)
        runs.append({**b, **res})
    k = int(np.argmax([run["best_score"] for run in runs]))
    return {"brackets": runs, "best": runs[k]["best"], "best_score": runs[k]["best_score"], "bracket": runs[k]["s"],
            "rounds": int(sum(run["rounds"] for run in runs))}


def chance_kept(n: int, kept: int, reps: int) -> dict:
    """The yardstick for a cut's survival count: how often a cut that keeps `kept` of `n` settings at random would keep
    one given setting (say, the eventual best), over `reps` independent replicates.

    🗣️ Plain: if the first heat chose its survivors out of a hat, the eventual winner would get through kept times in n;
    over many replicates that gives the count a real cut has to beat before it can be said to know anything.
    💻 Developer: p = kept / n; the count X ~ Binomial(reps, p). Returns {"p", "expected": reps·p, "pmf": P(X = j) for
    j = 0..reps}, exact (math.comb); pmf[k:].sum() is P(X ≥ k) and pmf[:k + 1].sum() is P(X ≤ k). O(reps).
    🔬 Technical: a uniformly random subset of size kept contains a fixed setting with probability kept/n, and
    independent replicates make the count binomial. It is a yardstick for the event "the best survived" only; it says
    nothing about the order among the survivors, and a count near it is a cut no better than chance, not a reversal gone.

    Hand-derived: n 3, kept 1, reps 2: p 1/3, expected 2/3, pmf [4/9, 4/9, 1/9]. n 27, kept 9, reps 16: expected
    16/3 ≈ 5.33, P(X = 0) = (2/3)^16 ≈ 0.0015.
    """
    if not 0 <= kept <= n or n < 1 or reps < 0:
        raise ValueError("need 0 <= kept <= n, n >= 1 and reps >= 0")
    p = kept / n
    pmf = np.array([math.comb(reps, j) * p ** j * (1 - p) ** (reps - j) for j in range(reps + 1)])
    return {"p": p, "expected": reps * p, "pmf": pmf}
