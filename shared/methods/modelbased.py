"""shared.methods.modelbased — planning in a model learnt from practice runs of the evacuation simulator (module 21,
Model-Based, 21.05.01): the model (a memory of what each move did, or the simulator's own rules in the same form),
Dyna-Q (revise from the memory between real moves), Monte Carlo tree search (look ahead from one square), and an
actor–critic trained only on imagined runs.

Conventions. States, moves, ties and ε-greedy are those of shared.methods.td: s = cell + C·stabilised, moves 0–3 up,
down, left, right, ties to the first within 1e-9, no discount. An outcome of a move is (reward, next state, ended);
ended is True for a hit or arrival. A run cut by the clock is NOT stored as ended: the move did lead somewhere, only the
time ran out. A *table* maps [s][a] to a list of (probability, reward, next state, ended); an empty list means the move
has never been tried there, and no planner here may use it.
"""
from __future__ import annotations

import math
import random
from collections import deque

import numpy as np

from . import mdp
from .td import _best, _state

__all__ = ["table_from_memory", "table_from_rules", "table_arrays", "solve_table", "tied_worth", "dyna_q", "mcts",
           "search_route", "imagine"]


def table_from_memory(memory) -> list:
    """The learnt model: for each square and move, every outcome seen, with the share of times it was seen.

    🗣️ Plain: a notebook of past runs, tallied: "from here, going right: nine times out of ten we got there, once we
    were hit". Moves never tried have an empty page.
    💻 Developer: memory[s][a] is a sequence of (r, s2, ended); returns table[s][a] = [(p, r, s2, ended), …] in the order
    first seen. O(outcomes stored).
    🔬 Technical: the maximum-likelihood (empirical) model P̂(r, s' | s, a) = n(s, a, r, s') / n(s, a). A pair tried n
    times whose true risk is q shows no hit with probability (1 − q)ⁿ, and P̂ then calls it safe.

    Hand-derived: outcomes (−0.04, 1, False) three times and (−1.04, 1, True) once → [(0.75, −0.04, 1, False),
    (0.25, −1.04, 1, True)].
    """
    out = []
    for row in memory:
        cells = []
        for seen in row:
            n = {}
            for o in seen:
                n[o] = n.get(o, 0) + 1
            cells.append([(k / len(seen), *o) for o, k in n.items()])
        out.append(cells)
    return out


def table_from_rules(spec: dict) -> list:
    """The simulator's own rules written in the learnt model's form, so that a planner can be run on either.

    🗣️ Plain: the same tally book, but filled in by the people who wrote the rules rather than from experience.
    💻 Developer: from mdp.evac_model(spec); table[s][a] as table_from_memory, both outcomes listed on a threat square,
    empty lists at Role 2 (the run is over). O(S·A).
    🔬 Technical: P(r, s' | s, a) of EvacGrid.step: a hit with probability q pays c − 1 and ends; otherwise c + bonus.

    Hand-derived: the 2 × 3 grid of mdp's tests: right from the start → [(0.9, −0.04, 1, False), (0.1, −1.04, 1, True)].
    """
    m = mdp.evac_model(spec)
    out = []
    for s in range(len(m["R"])):
        row = []
        for a in range(4):
            if m["terminal"][s]:
                row.append([])
                continue
            q, s2 = float(m["hit"][s, a]), int(m["next"][s, a])
            r, c = m["cell"][s2]
            cost = spec["step_cost"] + spec["terrain_cost"] * float(np.asarray(spec["terrain"])[r, c])
            go = (float(m["R"][s, a]) - cost + q) / (1 - q) if q < 1 else 0.0            # the bonus, from R = c − q + (1 − q)·b
            row.append([o for o in ((1 - q, cost + go, s2, bool(m["terminal"][s2])), (q, cost - 1.0, s2, True)) if o[0] > 0])
        out.append(row)
    return out


def table_arrays(table) -> dict:
    """A table as arrays: average pay R, chance of going on P, and which moves are known.

    🗣️ Plain: the tally book boiled down to three numbers a move: what it pays on average, how often the run goes on,
    and whether it has ever been tried.
    💻 Developer: returns P (S, 4, S), R (S, 4), known (S, 4) bool. Unknown moves have P = 0, R = 0. O(S²).
    🔬 Technical: R̂(s, a) = Σ p·r; P̂(s, a, s') = Σ p·1[not ended, next = s'], rows summing to at most 1, as in mdp.

    Hand-derived: [(0.75, −0.04, 1, False), (0.25, −1.04, 1, True)] → R = −0.29, P to state 1 = 0.75.
    """
    S = len(table)
    P, R, known = np.zeros((S, 4, S)), np.zeros((S, 4)), np.zeros((S, 4), bool)
    for s, row in enumerate(table):
        for a, outs in enumerate(row):
            known[s, a] = bool(outs)
            for p, r, s2, ended in outs:
                R[s, a] += p * r
                if not ended:
                    P[s, a, s2] += p
    return {"P": P, "R": R, "known": known}


def solve_table(table, horizon: int) -> dict:
    """The best plan inside a model, worked out exactly, using only moves that have been tried: what any amount of
    planning in that model is heading for.

    🗣️ Plain: take the tally book as the whole truth and find the best route in it. The score it promises is the
    book's promise, not the ground's.
    💻 Developer: backward induction over `horizon` moves with unknown moves barred (value −∞); a state with no known
    move is worth 0. Returns V (S,) and Q (S, 4) with `horizon` moves left, plan (horizon, S), row t used after t
    moves (move 0 where nothing is known), and tied (horizon, S, 4), the moves within 1e-9 of the best. O(T·S²).
    🔬 Technical: V_k = max over known a of R̂ + P̂V_{k−1}: the certainty-equivalent plan. It maximises over estimates, so
    its own value is biased upward for the plan's true value where the table is short of data.

    Hand-derived: table_from_rules on the 2 × 3 grid, horizon 24: the start is worth 0.80; with "down" from the start
    removed, 0.688 (through the threat square).
    """
    m = table_arrays(table)
    S = len(table)
    V, plan, tied = np.zeros(S), np.zeros((horizon, S), int), np.zeros((horizon, S, 4), bool)
    some = m["known"].any(1)
    for t in reversed(range(horizon)):
        Q = np.where(m["known"], m["R"] + m["P"] @ V, -np.inf)
        V = np.where(some, Q.max(1), 0.0)
        tied[t] = np.where(some[:, None], mdp.best_actions(np.where(m["known"], Q, -1e9)), [True, False, False, False])
        plan[t] = tied[t].argmax(1)
    return {"V": V, "Q": Q, "plan": plan, "tied": tied}


def tied_worth(model: dict, tied) -> dict:
    """What a plan with ties is really worth from the start: the average if ties are broken by lot, and the worst and best
    any way of breaking them could give.

    🗣️ Plain: when the notes call two ways equally good, the ground may not agree. This scores all the choices the notes
    leave open, on the ground's own rules.
    💻 Developer: model from mdp.evac_model; tied (T, S, 4) bool from solve_table, row t for the move after t moves.
    Backward over t: Q = R + P V; mean over tied moves, min and max over tied moves. O(T·S²).
    🔬 Technical: finite-horizon evaluation of the policy uniform on argmax Q̂_t, and of the extreme selections from it.

    Hand-derived: the 2 × 3 grid, right and down tied at the start, the best moves elsewhere: 0.688, 0.80 and mean 0.744.
    """
    P, R = model["P"], model["R"]
    out = {}
    for name, pick in (("mean", lambda Q, k: (Q * k).sum(1) / k.sum(1)), ("worst", lambda Q, k: np.where(k, Q, np.inf).min(1)),
                       ("best", lambda Q, k: np.where(k, Q, -np.inf).max(1))):
        V = np.zeros(len(R))
        for k in np.asarray(tied)[::-1]:
            V = pick(R + P @ V, k)
        out[name] = float(V[model["start"]])
    return out


def dyna_q(spec: dict, episodes: int, planning: int, alpha: float, epsilon: float, seed: int = 0, expected: bool = False,
           memory: int | None = None, script=None, checkpoints=(), change=None, log: bool = False) -> dict:
    """Dyna-Q: Q-learning from real moves, plus `planning` extra updates after each, from moves replayed out of the model.

    🗣️ Plain: after every real step the crew stops and goes back over its notes: it picks an old square and move at
    random, looks up something that happened there, and marks the score again as if it had just been done. Nobody
    moves; the real experience is wrung out further.
    💻 Developer: Q = 0; each real move: Q-learning's update (td.q_learning, bit for bit when planning = 0); append
    (r, s2, ended) to mem[s][a]; then `planning` times: a (s, a) tried before, uniformly; one of its stored outcomes,
    uniformly; Q[s][a] += α(r + max Q[s2] − Q[s][a]), r alone if ended. expected=True: every update, the real move's
    included, instead sets Q[s][a] to the mean of those targets over all stored outcomes (α unused). memory: how many of the
    newest outcomes each pair keeps (None all; 1 the last seen, Sutton and Barto's deterministic table). script: lists of moves to follow.
    change = (k, spec2): from run k on, the simulator follows spec2. Returns Q, plans at `checkpoints`, returns, hit,
    arrived, visits (outcomes stored per state), table (the learnt model), moves (real moves by the end of each checkpoint), log of
    updates with log=True.
    O(moves·(1 + planning)) updates; with
    expected=True each reads every distinct outcome of its pair. O(moves) memory.
    🔬 Technical: random-sample one-step tabular Q-planning on P̂ (Sutton 1990; Sutton and Barto 2018, §8.2). Real
    updates fix Q towards P, planning updates towards the empirical P̂: with fixed data and decreasing steps the planning
    limit is Q* of P̂ with every untried move held at 0, not Q* of P. With a tabular sample model this is also experience replay drawn uniformly over pairs.

    Hand-derived: a 1 × 3 strip P, middle, Role 2, script right, right, α = 0.5: the real updates give Q(P, right) =
    −0.02 and Q(middle, right) = 0.48; with one replay a move, both of (P, right), it is −0.03 after the first and
    −0.03 + 0.5 × (−0.04 + 0.48 + 0.03) = 0.205 after the second. expected, 30 replays a move: 0.92 and 0.96.
    """
    from shared.rl import EvacGrid

    env, rnd, plan_rnd = EvacGrid(spec, seed=seed), random.Random(seed), random.Random(seed + 1_000_003)
    C = env.n * env.n
    Q = [[0.0] * 4 for _ in range(2 * C)]
    mem = [[[] if memory is None else deque(maxlen=memory) for _ in range(4)] for _ in range(2 * C)]
    tally = [[{} for _ in range(4)] for _ in range(2 * C)]          # outcome -> how many of it the notes hold
    pairs, marks = [], set(int(c) for c in checkpoints)
    n = len(script) if script is not None else episodes
    returns, hit, arrived, plans, moves, rec, total = np.zeros(n), np.zeros(n, bool), np.zeros(n, bool), [], [], [], 0

    def average(x, b):                                             # the mean target over every outcome in the notes
        return sum(k * (o[0] if o[2] else o[0] + max(Q[o[1]])) for o, k in tally[x][b].items()) / len(mem[x][b])

    for k in range(n):
        if change is not None and k == change[0]:
            env.s = change[1]
        env.reset()
        s, done, t, info = _state(env, C, True), False, 0, {}
        while not done and (script is None or t < len(script[k])):
            if script is not None:
                a = script[k][t]
            else:
                a = rnd.randrange(4) if rnd.random() < epsilon else _best(Q[s])
            _, r, done, info = env.step(a)
            s2, t, total = _state(env, C, True), t + 1, total + 1
            returns[k] += r
            if not mem[s][a]:
                pairs.append((s, a))
            new, notes = (r, s2, bool(info.get("hit")) or env.pos == tuple(spec["goal"])), tally[s][a]
            if memory is not None and len(mem[s][a]) == memory:
                notes[mem[s][a][0]] -= 1                           # the oldest makes room
            mem[s][a].append(new)
            notes[new] = notes.get(new, 0) + 1
            old = Q[s][a]
            Q[s][a] = average(s, a) if expected else old + alpha * ((r if done else r + max(Q[s2])) - old)
            if log:
                rec.append(("real", s, a, r, s2, old, Q[s][a]))
            for _ in range(planning):
                x, b = pairs[int(plan_rnd.random() * len(pairs))]
                old, pr, x2 = Q[x][b], None, None
                if expected:
                    Q[x][b] = average(x, b)
                else:
                    pr, x2, ended = mem[x][b][int(plan_rnd.random() * len(mem[x][b]))]
                    Q[x][b] = old + alpha * ((pr if ended else pr + max(Q[x2])) - old)
                if log:
                    rec.append(("model", x, b, pr, x2, old, Q[x][b]))
            s = s2
        hit[k] = bool(info.get("hit"))
        arrived[k] = env.pos == tuple(spec["goal"]) and not hit[k]
        if k + 1 in marks:
            plans.append(mdp.greedy(np.array(Q)))
            moves.append(total)
    return {"Q": np.array(Q), "plans": np.array(plans, int).reshape(len(plans), 2 * C), "returns": returns, "hit": hit,
            "arrived": arrived, "moves": moves, "visits": np.array([sum(map(len, row)) for row in mem]),
            "table": table_from_memory(mem), "log": rec}


def mcts(table, root: int, sims: int, depth: int, leaf=None, c: float = 0.5, seed: int = 0) -> dict:
    """Monte Carlo tree search (UCT): choose one move by trying many short imagined runs from where you stand, spending
    more of them on the moves that have looked good.

    🗣️ Plain: before moving, the crew talks through "what if" runs. Each starts at the present square, follows the ways
    that have gone well so far but keeps giving neglected ways a turn, and stops at the first square not yet
    discussed, where an outside guess says what the rest is worth. The move talked through most often is taken.
    💻 Developer: per simulation: walk down from the root, at each node the first untried known move, else argmax
    W/N + c·√(ln N_node / N); draw an outcome from table[s][a]; on reaching a new node, add it and score it with
    leaf[s] (leaf an (S,) array) or, with leaf None, one run of uniformly random known moves to the depth limit; add
    each step's pay on the way back up. Returns move (most visited; ties by mean, then order), N (4,), mean (4,)
    (nan if unvisited). O(sims·depth) time, O(sims) nodes.
    🔬 Technical: UCT (Kocsis and Szepesvári 2006). With the true model, bounded rewards and a suitable c the root's
    choice tends to the depth-limited optimum as sims → ∞; with a learnt table, to that table's optimum. MuZero
    (Schrittwieser et al. 2020) keeps the learnt model and the learnt leaf value and adds a learnt prior over moves
    (pUCT) and a neural model of hidden states, neither of which is here.

    Hand-derived: a root with two known moves, right paying 1 and ending, left paying 0 and ending, c = 0.5, 4
    simulations: left (first in order), right, then scores left 0 + 0.5√(ln 2) = 0.416, right 1.416: right; then left
    0.5√(ln 3) = 0.524, right 1 + 0.5√(ln 3 / 2) = 1.371: right. N = left 1, right 3; means 0 and 1.
    """
    rnd = random.Random(seed)

    def node(s):
        acts = [a for a in range(4) if table[s][a]]
        return [s, acts, [0] * 4, [0.0] * 4, {}, 0]

    def draw(outs):
        if len(outs) == 1:
            return outs[0]
        u = rnd.random()
        for o in outs:
            u -= o[0]
            if u < 0:
                return o
        return outs[-1]

    def guess(s, left):
        if leaf is not None:
            return float(leaf[s])
        g = 0.0
        while left > 0:
            acts = [a for a in range(4) if table[s][a]]
            if not acts:
                break
            _, r, s, ended = draw(table[s][acts[int(rnd.random() * len(acts))]])
            g, left = g + r, left - 1
            if ended:
                break
        return g

    top = node(root)
    for _ in range(sims):
        nd, path, left, g = top, [], depth, 0.0
        while left > 0 and nd[1]:
            N, W = nd[2], nd[3]
            a = next((b for b in nd[1] if N[b] == 0), None)
            if a is None:
                ln = math.log(nd[5])
                a = max(nd[1], key=lambda b: W[b] / N[b] + c * math.sqrt(ln / N[b]))
            _, r, s2, ended = draw(table[nd[0]][a])
            path.append((nd, a, r))
            left -= 1
            if ended:
                break
            if (a, s2) not in nd[4]:
                nd[4][(a, s2)] = node(s2)
                g = guess(s2, left) if left > 0 else 0.0
                break
            nd = nd[4][(a, s2)]
        for nd, a, r in reversed(path):
            g += r
            nd[2][a] += 1
            nd[3][a] += g
            nd[5] += 1
    N, W = np.array(top[2]), np.array(top[3])
    mean = np.divide(W, N, out=np.full(4, np.nan), where=N > 0)
    move = max(top[1], key=lambda a: (N[a], mean[a] if N[a] else -np.inf, -a)) if top[1] else 0
    return {"move": int(move), "N": N, "mean": mean}


def search_route(model: dict, table, sims: int, horizon: int, leaf=None, c: float = 0.5, seed: int = 0) -> list:
    """The route a crew takes when it searches afresh before every move, if no hit stops it.

    🗣️ Plain: think, move one square, think again from there, until Role 2 or the end of the clock.
    💻 Developer: model from mdp.evac_model (where each move really leads); table is what the search believes. Search t
    uses depth horizon − t and seed·1000 + t. Returns the states visited; score it with mdp.route_value, exactly, since
    a hit is the only chance event and it ends the run. O(horizon) searches.
    🔬 Technical: receding-horizon control: a time-dependent policy, evaluated on its no-hit path.

    Hand-derived: the 2 × 3 grid, its own rules, their exact values as leaf, 1,000 simulations: states 0, 3, 4, 5 (the 0.80 route below).
    """
    s, path = model["start"], [model["start"]]
    for t in range(horizon):
        if model["terminal"][s]:
            break
        s = int(model["next"][s, mcts(table, s, sims, horizon - t, leaf, c, seed * 1000 + t)["move"]])
        path.append(s)
    return path


def imagine(table, visits, horizon: int, updates: int = 1000, seed: int = 0, batch: int = 50, lr: float = 2.0,
            lr_v: float = 0.3, entropy: float = 0.01, lam: float = 0.95, checkpoints=()) -> dict:
    """An actor–critic trained only on imagined runs inside a model: the behaviour-learning half of Dreamer, with a tally
    book in place of its neural world model.

    🗣️ Plain: nobody moves. The crew rehearses: many short imagined runs, each started from a square it has really stood
    on and played out from the notes. One set of marks says what each square is worth, another how strongly each way
    out is favoured; both are changed by the rehearsals alone.
    💻 Developer: table as elsewhere; visits (S,) real visits per state, the weights the starts are drawn with. Each of
    `updates` times: `batch` starts, `horizon` moves from softmax(θ[s]) over known moves, with the table's mean pay and
    its chance of going on; λ-returns G_t = r̂ + ĉ[(1 − λ)v(s') + λG_{t+1}], G_H = v(s_H); θ += lr·(mean over the batch,
    summed over steps, of w_t[(G − v)∇log π + η∇H]), w_t the chance the imagined run is still going; v[s] moves lr_v of
    the way to its w-weighted mean G. Returns plan (S,) (likeliest known move, 0 where none), plans at `checkpoints`, v,
    pi. O(updates·batch·horizon) time, O(S·A) memory besides the rollouts.
    🔬 Technical: REINFORCE with a learnt baseline on λ-returns from model rollouts (Hafner et al. 2021, for discrete
    actions). No gradient flows through the model. It climbs the entropy-regularised value of P̂ over known moves, a
    non-concave objective, so it can stop at a local optimum; and the best it can reach is best for P̂, not for P.

    Hand-derived: table_from_rules on the 1 × 3 strip P, middle, Role 2 (no hazards): plan right, right; v within 0.05
    of 0.92 and 0.96. updates = 0: v = 0 and π uniform over known moves.
    """
    rng, m = np.random.RandomState(seed), table_arrays(table)
    S, known, on, nxt = len(table), m["known"], m["P"].sum(2), m["P"].argmax(2)
    some, start = known.any(1), np.asarray(visits, float) / np.sum(visits)
    theta, v, plans, marks = np.zeros((S, 4)), np.zeros(S), [], set(int(c) for c in checkpoints)

    def policy():
        z = np.where(known, theta, -1e9)
        z = np.exp(z - z.max(1, keepdims=True))
        z = np.where(known | ~some[:, None], z, 0.0)
        return z / z.sum(1, keepdims=True)

    def best():
        return np.where(some, np.where(known, theta, -np.inf).argmax(1), 0)

    for u in range(updates):
        pi = policy()
        cum, logp = pi.cumsum(1), np.log(np.maximum(pi, 1e-12))
        s, w, path = rng.choice(S, size=batch, p=start), np.ones(batch), []
        for _ in range(horizon):
            w = w * some[s]                                        # nothing known from here: the rehearsal stops
            a = np.minimum((rng.rand(batch)[:, None] > cum[s]).sum(1), 3)
            path.append((s, a, m["R"][s, a], on[s, a], w))
            s, w = nxt[s, a], w * on[s, a]
        G = boot = v[s]
        g, num, den = np.zeros((S, 4)), np.zeros(S), np.zeros(S)
        for s, a, r, cont, w in reversed(path):
            G = r + cont * ((1 - lam) * boot + lam * G)
            adv, p = w * (G - v[s]), pi[s]
            step = -p * adv[:, None]
            step[np.arange(batch), a] += adv
            H = -(p * logp[s]).sum(1, keepdims=True)
            np.add.at(g, s, step - entropy * w[:, None] * p * (logp[s] + H))
            np.add.at(num, s, w * G)
            np.add.at(den, s, w)
            boot = v[s]
        theta = theta + lr * g / batch
        v = np.where(den > 0, v + lr_v * (num / np.maximum(den, 1e-12) - v), v)
        if u + 1 in marks:
            plans.append(best())
    return {"plan": best(), "plans": np.array(plans, int).reshape(len(plans), S), "v": v, "pi": policy()}
