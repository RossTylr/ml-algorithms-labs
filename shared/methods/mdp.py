"""shared.methods.mdp — finite Markov decision processes solved by dynamic programming (module 21, Tabular, 21.02.01):
the model of the casualty-evacuation grid typed from shared.rl.EvacGrid, the Bellman backup, the greedy plan and its
ties, value iteration, policy evaluation (exact, or under a clock), policy iteration, backward induction for a clock in
the state, the route a plan takes, every route its ties allow and what one route is worth, a road turned into a plan,
the cheapest-road rival (and, through evac_model's threat_price, its own model), and a walk of a plan in EvacGrid
itself.

Conventions. A model has S states and A actions. P has shape (S, A, S): P[s, a, s2] is the chance that action a in
state s leads to s2 *and the run goes on*; a row may sum to less than one, and what is missing is the chance the run
ends on that step (arrival or a hit). R has shape (S, A): the expected reward of that one step, any ending's reward
included. A plan is an int array of shape (S,), one action per state, or (T, S) for a plan that also reads the clock:
row t is used after t steps. gamma is the discount, 1 for none. Ties: actions whose values are within `tol` of the best
are tied; a plan takes the first of them in the order up, down, left, right (0, 1, 2, 3).
"""
from __future__ import annotations

import numpy as np

from . import filtering

__all__ = ["evac_model", "q_values", "best_actions", "greedy", "value_iteration", "policy_evaluation",
           "policy_iteration", "backward_induction", "route", "tied_routes", "route_value", "follow", "cheapest_route",
           "walk"]

ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # up, down, left, right, as shared.rl.ACTIONS
NAMES = ("up", "down", "left", "right")
HIT = -1.0                                     # EvacGrid.step returns reward − 1.0 when a threat cell hits


def evac_model(spec: dict, stabilised: bool = True, threat_price: float | None = None) -> dict:
    """The evacuation grid written as a model a planner can solve: for every state and move, where it leads, how likely
    the run is to go on, and what the step pays on average. Typed from the code of shared.rl.EvacGrid.step.

    🗣️ Plain: a table drawn up before setting off. For each square on the map, and each way out of it, it says what the
    move costs, the chance a threat square ends the run, and what Role 1 or Role 2 pays. With `stabilised=True` every
    square appears twice, once for a casualty not yet stabilised and once after Role 1, because Role 1 pays only the
    first time; with `stabilised=False` the table forgets which, and pays Role 1 on every entry. With `threat_price`
    it is the cheapest road's table instead: a threat square never ends the run but costs that much more to enter.
    💻 Developer: spec is load_evac()'s dict (any rows × cols grid). Returns P (S, A, S), R (S, A), arrive and hit
    (S, A) chances, next (S, A) the state a move reaches if nothing ends the run (the goal state on arrival), start,
    cell (S, 2), layer (S,), terminal (S,) for the goal's states, shape. State s = layer·rows·cols + row·cols + col;
    S = 2·rows·cols (or rows·cols), A = 4. O(S·A) to fill, O(S²·A) memory. The clock is not in the state.
    threat_price (None by default): if given, hit = 0 and a threat cell's step pays threat_price less; solving that
    model and listing tied_routes gives every equally cheap road, where cheapest_route returns one.
    🔬 Technical: EvacGrid.step in its order: move (a wall leaves the casualty in place), pay step_cost + terrain_cost
    on the cell reached; if it is a threat cell, with probability threat_risk pay −1 and stop; else, if it is Role 1
    and not yet stabilised, pay role1_reward and stabilise; if it is the goal, pay goal_reward and stop. So
    R(s, a) = c + q·(−1) + (1 − q)·b and P(s, a, s') = 1 − q for the one cell reached, unless that is the goal.
    With threat_price κ: q = 0 and c − κ on a threat cell, a deterministic shortest-path problem over (cell, flag)
    whose optimal routes are exactly the cheapest roads, a detour by Role 1 included.

    Hand-derived: 2 × 3 grid, start (0, 0), threat (0, 1), terrain (1, 1), goal (1, 2), Role 1 out of reach. Right from
    the start: R = −0.04 + 0.1 × (−1) = −0.14, goes on to (0, 1) with chance 0.9, hit 0.1. Up from (0, 1), a wall:
    stays, R = −0.14 again. Down from (0, 2) into the goal: R = −0.04 + 1 = 0.96, arrives with chance 1. A 1 × 3 strip
    start, Role 1, goal: right from the start pays −0.04 + 0.3 = 0.26 and moves to the stabilised layer; left and
    right again pays −0.04 twice, where the cell-only table pays 0.26 again. The 2 × 3 grid with threat_price 0.1:
    right from the start pays −0.04 − 0.1 = −0.14 and goes on with chance 1; value iteration gives the start
    1 − 0.20 = 0.80 (the road below; along the top 1 − 0.22 = 0.78).
    """
    terrain, threat = np.asarray(spec["terrain"]), np.asarray(spec["threat"])
    rows, cols = terrain.shape
    C, L = rows * cols, 2 if stabilised else 1
    S = C * L
    P, R = np.zeros((S, 4, S)), np.zeros((S, 4))
    arrive, hit, nxt = np.zeros((S, 4)), np.zeros((S, 4)), np.full((S, 4), -1)
    goal = tuple(spec["goal"])
    role1 = tuple(spec["role1"]) if spec.get("role1") is not None else None
    for layer in range(L):
        for r in range(rows):
            for c in range(cols):
                s = layer * C + r * cols + c
                if (r, c) == goal:
                    continue                                                   # the run has ended: no move, no reward
                for a, (dr, dc) in enumerate(ACTIONS):
                    nr, nc = min(max(r + dr, 0), rows - 1), min(max(c + dc, 0), cols - 1)
                    cost = spec["step_cost"] + spec["terrain_cost"] * terrain[nr, nc]
                    q = float(spec["threat_risk"]) if threat[nr, nc] and threat_price is None else 0.0
                    if threat[nr, nc] and threat_price is not None:
                        cost -= threat_price                                   # the cheapest road's price, no hit
                    bonus, nl = 0.0, layer
                    if (nr, nc) == role1 and layer == 0:
                        bonus, nl = spec["role1_reward"], (1 if stabilised else 0)
                    s2 = nl * C + nr * cols + nc
                    if (nr, nc) == goal:
                        bonus += spec["goal_reward"]
                        arrive[s, a] = 1 - q
                    else:
                        P[s, a, s2] = 1 - q
                    R[s, a] = cost + q * HIT + (1 - q) * bonus
                    hit[s, a], nxt[s, a] = q, s2
    idx = np.arange(S)
    cell = np.stack([(idx % C) // cols, idx % cols], 1)
    terminal = (cell[:, 0] == goal[0]) & (cell[:, 1] == goal[1])
    return {"P": P, "R": R, "arrive": arrive, "hit": hit, "next": nxt, "start": int(spec["start"][0] * cols + spec["start"][1]),
            "cell": cell, "layer": idx // C, "terminal": terminal, "shape": (rows, cols)}


def q_values(P, R, V, gamma: float = 1.0) -> np.ndarray:
    """The Bellman backup: the value of each move from each state, if the values after it are V.

    🗣️ Plain: for one square and one way out of it, add what the step pays now to what the square it leads to is worth,
    weighted by the chance the run goes on that far.
    💻 Developer: R + gamma · P @ V, shape (S, A). O(S²·A) with a dense P.
    🔬 Technical: Q(s, a) = R(s, a) + γ Σ_s' P(s, a, s') V(s'); the run's ending contributes only through R.

    Hand-derived: the 2 × 3 grid with V = 0: from the start, up, down and left pay −0.04 (two of them bump a wall) and
    right −0.14. With V(1, 0) = 0.84, down from the start is −0.04 + 0.84 = 0.80.
    """
    return np.asarray(R, float) + gamma * (np.asarray(P, float) @ np.asarray(V, float))


def best_actions(Q, tol: float = 1e-9) -> np.ndarray:
    """Which moves are tied for best in each state.

    🗣️ Plain: two ways out of a square can be worth exactly the same; this marks every way that is as good as the best.
    💻 Developer: boolean (S, A), True where Q is within tol of its row's largest value. O(S·A).
    🔬 Technical: {a : Q(s, a) ≥ max_b Q(s, b) − tol}; tol absorbs rounding, so values equal in exact arithmetic tie.

    Hand-derived: Q row [−0.04, −0.04, −0.04, −0.14] → [True, True, True, False].
    """
    Q = np.asarray(Q, float)
    return Q >= Q.max(-1, keepdims=True) - tol


def greedy(Q, tol: float = 1e-9, keep=None) -> np.ndarray:
    """The plan that takes a best move in every state; among tied moves, the first in the order up, down, left, right,
    or the move a previous plan already took when it is among them.

    🗣️ Plain: in each square, take the way out worth most. When ways tie, a fixed rule chooses, so the plan is the same
    every time; given an old plan, keep its move unless another is strictly better.
    💻 Developer: argmax over best_actions(Q, tol), shape (S,), int. keep (S,): an incumbent plan kept where tied (the
    policy-iteration rule that stops it cycling between equal plans). O(S·A).
    🔬 Technical: π(s) = min{a : Q(s, a) ≥ max_b Q(s, b) − tol}; with keep, π(s) = keep(s) if keep(s) is in that set.

    Hand-derived: [−0.04, −0.04, −0.04, −0.14] → 0 (up); with keep = 1 (down), 1; with keep = 3 (right), 0.
    """
    tied = best_actions(Q, tol)
    plan = tied.argmax(-1)
    if keep is not None:
        keep = np.asarray(keep, int)
        plan = np.where(np.take_along_axis(tied, keep[..., None], -1)[..., 0], keep, plan)
    return plan


def value_iteration(P, R, gamma: float = 1.0, tol: float = 1e-10, max_sweeps: int = 10_000, V0=None) -> dict:
    """Value iteration: back up every state from the last values, again and again, until no value moves.

    🗣️ Plain: start by saying every square is worth nothing. Then, square by square, write down the best a casualty
    there could do in one move. Do it again using those numbers, so each round sees one move further ahead. Stop when a
    whole round changes nothing; the plan is the best move from each square.
    💻 Developer: V = V0 (zeros); repeat: Q = R + γ P V; V' = max_a Q; stop when max|V' − V| < tol. Returns V, plan
    (greedy on the last Q), Q, sweeps, converged, history (sweeps + 1, S), change (sweeps,), ops = sweeps·A·S²
    multiply-adds (dense P). One sweep is O(S²·A) time, O(S) extra memory.
    🔬 Technical: V_{k+1} = T V_k with (T V)(s) = max_a [R(s, a) + γ Σ_s' P(s, a, s') V(s')]. For γ < 1, T is a
    γ-contraction in the sup norm, so V_k → V* geometrically. For γ = 1 with endings (a stochastic shortest-path
    problem) V_k → V* from any V0 when some plan ends with probability 1 from every state and every plan that does not
    has value −∞ from some state (Bertsekas and Tsitsiklis 1991). From V0 = 0, V_k is the best value with k moves left.

    Hand-derived: the 2 × 3 grid, γ = 1, V0 = 0. States (0, 0), (0, 1), (0, 2), (1, 0), (1, 1): sweep 1 gives −0.04,
    −0.04, 0.96, −0.04, 0.96; sweep 2 gives −0.08, 0.92, 0.96, 0.84, 0.96; sweep 3 gives 0.80, 0.92, 0.96, 0.84, 0.96;
    sweep 4 changes nothing. Plan from the start: down (0.80 against 0.688 right, through the threat cell).
    """
    P, R = np.asarray(P, float), np.asarray(R, float)
    S, A = R.shape
    V = np.zeros(S) if V0 is None else np.asarray(V0, float).copy()
    history, change, converged = [V], [], False
    for _ in range(max_sweeps):
        Q = q_values(P, R, V, gamma)
        new = Q.max(1)
        change.append(float(np.abs(new - V).max()))
        V = new
        history.append(V)
        if change[-1] < tol:
            converged = True
            break
    sweeps = len(change)
    return {"V": V, "plan": greedy(Q), "Q": Q, "sweeps": sweeps, "converged": converged,
            "history": np.array(history), "change": np.array(change), "ops": sweeps * A * S * S}


def _ends(Pp) -> bool:
    """True when the run under a fixed plan ends with probability 1 from every state (chance still going after S steps < 1)."""
    m = np.ones(len(Pp))
    for _ in range(len(Pp)):
        m = Pp @ m
    return bool(m.max() < 1 - 1e-12)


def policy_evaluation(P, R, plan, gamma: float = 1.0, horizon: int | None = None) -> np.ndarray:
    """What a fixed plan is worth from every state: exactly, or when a clock stops the run after `horizon` steps.

    🗣️ Plain: follow one plan, never changing it, and add up on average what the run pays from each square. With a
    clock, the run stops when the time is up, wherever the casualty is.
    💻 Developer: plan (S,) or (T, S). horizon None: solve (I − γ P_π) V = R_π, O(S³); with γ = 1 it raises ValueError
    if the plan never ends from some state, for then there is no finite answer. horizon T: T backups of the plan,
    V_0 = 0, V_{k+1} = R_π + γ P_π V_k (row T − k − 1 of a (T, S) plan), O(T·S²). Returns V (S,).
    🔬 Technical: V^π = (I − γ P_π)⁻¹ R_π, which exists for γ < 1, and for γ = 1 when the spectral radius of P_π is
    below 1, that is, when the plan ends with probability 1 from every state (it is proper). With a horizon, V^π_T is
    the expected sum of the first T rewards.

    Hand-derived: the 2 × 3 grid, plan right, right, down: V(0, 2) = 0.96, V(0, 1) = −0.04 + 0.96 = 0.92,
    V(0, 0) = −0.14 + 0.9 × 0.92 = 0.688. With a clock of 2 steps: −0.14 + 0.9 × (−0.04) = −0.176. Up everywhere
    never ends: ValueError at γ = 1; at γ = 0.5 the start is worth −0.04 / (1 − 0.5) = −0.08.
    """
    P, R, plan = np.asarray(P, float), np.asarray(R, float), np.asarray(plan, int)
    idx = np.arange(R.shape[0])
    if horizon is None:
        Pp, Rp = P[idx, plan], R[idx, plan]
        if gamma >= 1 and not _ends(Pp):
            raise ValueError("the plan never ends from some state, so with gamma = 1 its value has no finite solution")
        return np.linalg.solve(np.eye(len(idx)) - gamma * Pp, Rp)
    V = np.zeros(len(idx))
    for t in reversed(range(horizon)):
        a = plan[t] if plan.ndim == 2 else plan
        V = R[idx, a] + gamma * (P[idx, a] @ V)
    return V


def policy_iteration(P, R, plan0, gamma: float = 1.0, tol: float = 1e-9, max_rounds: int = 1000) -> dict:
    """Policy iteration: value a whole plan exactly, improve it everywhere at once, and repeat until it stops changing.

    🗣️ Plain: start from a plan that gets there, however badly. Work out exactly what it is worth from every square.
    Then, in every square, switch to a better move if there is one. Value the new plan and repeat; stop when no square
    has a better move.
    💻 Developer: plan = plan0; repeat: V = policy_evaluation(plan); new = greedy(R + γ P V, keep=plan); stop when
    new == plan. Returns V, plan, rounds, plans (rounds, S), history (rounds, S) of values, ops = rounds·(S³/3 + S² +
    A·S²) multiply-adds (a dense LU solve and one backup a round; the check that each plan ends is not counted).
    plan0 must end from every state when γ = 1.
    🔬 Technical: policy improvement: V^{π'} ≥ V^π everywhere when π' is greedy on V^π (Howard 1960); with finitely many
    plans and ties kept, it stops at a plan whose values solve the Bellman optimality equation. In a stochastic
    shortest-path problem started from a proper plan, every plan it visits is proper (Bertsekas and Tsitsiklis 1991).

    Hand-derived: the 2 × 3 grid from right, right, down: round 1 values the start at 0.688; down is worth 0.80, so
    the start switches to down; round 2 values it at 0.80 and nothing switches: 2 rounds.
    """
    P, R = np.asarray(P, float), np.asarray(R, float)
    S, A = R.shape
    plan, plans, values = np.asarray(plan0, int).copy(), [], []
    for _ in range(max_rounds):
        V = policy_evaluation(P, R, plan, gamma)
        plans.append(plan)
        values.append(V)
        new = greedy(q_values(P, R, V, gamma), tol, keep=plan)
        if (new == plan).all():
            break
        plan = new
    rounds = len(plans)
    return {"V": V, "plan": plan, "rounds": rounds, "plans": np.array(plans), "history": np.array(values),
            "ops": rounds * (S ** 3 // 3 + S ** 2 + A * S ** 2)}


def backward_induction(P, R, horizon: int, gamma: float = 1.0, tol: float = 1e-9) -> dict:
    """The best plan when a clock stops the run after `horizon` steps, so time left is part of the state.

    🗣️ Plain: work backwards from the moment the clock runs out: with one move left, take the best single move; with
    two left, the best move given what one move left is worth; and so on back to the start.
    💻 Developer: V[0] = 0; for k = 1 … T: Q = R + γ P V[k − 1], V[k] = max Q, plan[T − k] = greedy(Q). Returns
    V (T + 1, S), V[k] the value with k steps left, and plan (T, S), plan[t] the move after t steps. O(T·S²·A).
    🔬 Technical: the finite-horizon Bellman recursion V_k = T V_{k−1}, V_0 = 0, whose plan depends on time left; it
    equals value iteration's k-th iterate from zero. A plan that ignores the clock is optimal only if it is greedy for
    every V_k it meets.

    Hand-derived: the 2 × 3 grid: with 2 steps left the start is worth −0.08 (Role 2 is 3 moves away), with 3 left 0.80.
    """
    P, R = np.asarray(P, float), np.asarray(R, float)
    V, plan = np.zeros((horizon + 1, R.shape[0])), np.zeros((horizon, R.shape[0]), int)
    for k in range(1, horizon + 1):
        Q = q_values(P, R, V[k - 1], gamma)
        V[k], plan[horizon - k] = Q.max(1), greedy(Q, tol)
    return {"V": V, "plan": plan}


def route(model: dict, plan, steps: int | None = None) -> list:
    """The states a plan visits from the start when nothing hits: up to arrival, or `steps` moves.

    🗣️ Plain: trace the plan on the map with a finger, square by square, from the point of injury.
    💻 Developer: plan (S,) or (T, S); returns the list of states, the start first and, on arrival, the goal state
    last. steps defaults to S, enough to show a loop. O(steps).
    🔬 Technical: the path of the deterministic successor map next(s, π(s)) conditioned on no hit.

    Hand-derived: the 2 × 3 grid, plan down, right, right: states 0, 3, 4, 5 (cells (0, 0), (1, 0), (1, 1), (1, 2)).
    """
    plan = np.asarray(plan, int)
    s, out = model["start"], [model["start"]]
    for t in range(len(model["R"]) if steps is None else steps):
        if model["terminal"][s]:
            break
        s = int(model["next"][s, plan[t, s] if plan.ndim == 2 else plan[s]])
        out.append(s)
    return out


def tied_routes(model: dict, Q, tol: float = 1e-9, limit: int = 1000) -> list:
    """Every route from the start that uses only moves tied for best, so equally good routes are all seen.

    🗣️ Plain: where two ways out of a square are worth the same, follow both; list every route the plan could
    equally have taken.
    💻 Developer: depth-first over best_actions(Q, tol); returns a list of routes (lists of states) that arrive, at most
    `limit`; a branch that revisits a state is dropped. O(routes × length).
    🔬 Technical: the optimal plans' paths conditioned on no hit; with γ = 1 and every step costly no optimal route
    revisits a state, so dropping revisits loses none.

    Hand-derived: a 2 × 2 grid with no terrain and no threat, start (0, 0), goal (1, 1): right then down and down then
    right tie, 2 routes. The 2 × 3 grid: 1 route, 0, 3, 4, 5.
    """
    tied = best_actions(Q, tol)
    out, stack = [], [[model["start"]]]
    while stack and len(out) < limit:
        path = stack.pop()
        s = path[-1]
        if model["terminal"][s]:
            out.append(path)
            continue
        for a in np.flatnonzero(tied[s])[::-1]:
            s2 = int(model["next"][s, a])
            if s2 not in path:
                stack.append(path + [s2])
    return out


def route_value(model: dict, path, horizon: int | None = None) -> tuple:
    """What following one route is worth from its first state: the average score and the chance of reaching Role 2,
    when only a hit can stop it early, or a clock after `horizon` moves.

    🗣️ Plain: walk the route on paper. Each step adds what it pays, weighted by the chance the casualty is still on
    the move; that chance shrinks at every threat square.
    💻 Developer: path is a list of states, each one move from the one before (as route and tied_routes return); the
    move is found from model["next"], so a path from another model with the same states (another risk, price or
    clock) can be scored. Returns (value, arrival). O(len(path)).
    🔬 Technical: with p_i the chance of going on after step i, V = Σ_{t < min(n, T)} (Π_{i<t} p_i)·R(s_t, a_t) and
    arrival = (Π_{i<n−1} p_i)·arrive(s_{n−1}, a_{n−1}) if the path reaches the goal within T moves, else 0: equal to
    policy_evaluation(P, R, plan, horizon=T)[path[0]] for any plan that follows the path.

    Hand-derived: the 2 × 3 grid. Down, right, right (states 0, 3, 4, 5): −0.04 − 0.12 + 0.96 = 0.80, arrival 1; with
    a 2-move clock −0.16, arrival 0. Right, right, down (0, 1, 2, 5): −0.14 + 0.9 × (−0.04) + 0.9 × 0.96 = 0.688,
    arrival 0.9.
    """
    value, alive, arrival = 0.0, 1.0, 0.0
    for t, (s, s2) in enumerate(zip(path[:-1], path[1:])):
        if horizon is not None and t >= horizon:
            break
        a = int(np.flatnonzero(model["next"][s] == s2)[0])
        value += alive * model["R"][s, a]
        if model["terminal"][s2]:
            arrival = alive * model["arrive"][s, a]
            break
        alive *= model["P"][s, a, s2]
    return float(value), float(arrival)


def follow(model: dict, cells, fill) -> np.ndarray:
    """Turn a road (a list of cells from the start) into a plan: along the road, the move to the next cell, in the state
    the casualty is in there (stabilised once Role 1 is passed); off the road, the plan `fill`.

    🗣️ Plain: a road drawn on the map becomes instructions for each square it crosses.
    💻 Developer: cells [(row, col), …] from the start, each next to the one before; fill (S,). Returns a plan (S,).
    O(len(cells)).
    🔬 Technical: π(s_i) = the a with next(s_i, a) on cell i + 1, s_0 = start; s_{i+1} = next(s_i, a), so the layer
    follows the model.

    Hand-derived: the 2 × 3 grid, cells (0, 0), (1, 0), (1, 1), (1, 2) with fill all up: down at state 0, right at 3
    and at 4, up elsewhere.
    """
    plan, cols = np.asarray(fill, int).copy(), model["shape"][1]
    s = model["start"]
    for (r, c), (r2, c2) in zip(cells[:-1], cells[1:]):
        a = ACTIONS.index((r2 - r, c2 - c))
        plan[s] = a
        s = int(model["next"][s, a])
        if (model["cell"][s] != (r2, c2)).any():
            raise ValueError(f"cells {(r, c)} and {(r2, c2)} are not next to each other")
    return plan


def cheapest_route(spec: dict, threat_price: float) -> list:
    """The rival without dynamic programming: the cheapest road when each cell's price is what entering it costs, a
    threat cell priced at `threat_price` more, and the road goes by Role 1 when that saves more than Role 1 pays.

    🗣️ Plain: price every square (the step, slow going, and a fixed charge for danger), find the cheapest road on the
    map, and check whether going by Role 1 is cheaper once its payment is counted.
    💻 Developer: price = −step_cost − terrain_cost·terrain + threat_price·threat (non-negative); compares
    filtering.cheapest_road(start → goal), with role1_reward taken off if it passes Role 1, against start → Role 1 →
    goal, role1_reward taken off; a tie keeps the direct road. Returns the cells. O(n log n) for n cells.
    🔬 Technical: Dijkstra on additive prices. A hit ends the run and forfeits what lies ahead, which no fixed price per
    cell can carry: the loss from a threat cell depends on the value of the rest of the route.

    Hand-derived: the 2 × 3 grid, threat_price 0.1: along the top costs 0.14 + 0.04 + 0.04 = 0.22, below 0.04 + 0.12 +
    0.04 = 0.20: below. With threat_price 0: 0.12 against 0.20: along the top.
    """
    terrain, threat = np.asarray(spec["terrain"]), np.asarray(spec["threat"])
    price = -spec["step_cost"] - spec["terrain_cost"] * terrain + threat_price * threat
    start, goal, role1 = tuple(spec["start"]), tuple(spec["goal"]), spec.get("role1")

    def total(cells):
        bonus = spec["role1_reward"] if role1 is not None and tuple(role1) in map(tuple, cells) else 0.0
        return sum(price[c] for c in cells[1:]) - bonus

    direct = filtering.cheapest_road(price, start, goal)
    if role1 is None:
        return direct
    via = filtering.cheapest_road(price, start, tuple(role1))
    via = via + filtering.cheapest_road(price, tuple(role1), goal)[1:]
    return via if total(via) < total(direct) - 1e-12 else direct


def walk(spec: dict, plan, runs: int = 1000, seed: int = 42, stabilised: bool = True) -> dict:
    """Play a plan in shared.rl.EvacGrid itself, many times: the check that the model typed from its code is right.

    🗣️ Plain: instead of trusting the table, send the casualty along the plan in the simulator, again and again, and
    count what happened.
    💻 Developer: one EvacGrid(spec, seed), reset before each run; the planner reads the cell from env.state() and, if
    `stabilised`, the flag env.stabilised; a (T, S) plan also reads env.t. Returns arrays over runs: reward (total),
    arrived, hit, steps, role1 (entries into Role 1). O(runs × steps) Python steps.
    🔬 Technical: Monte Carlo policy evaluation: the mean of `reward` is unbiased for the plan's value under the true
    dynamics, the clock included, with standard error sd / √runs.

    Hand-derived: load_evac() with threat_risk 0, plan down to the bottom row then right: (1, 0) and (5, 1), (5, 2)
    are slow, so 10 steps pay −0.04 × 7 − 0.12 × 3 + 1 = 0.36 every run. With threat_risk 1 the first step, into the
    threat cell (1, 0), ends every run: −0.12 − 1 = −1.12.
    """
    from shared.rl import EvacGrid

    env, plan = EvacGrid(spec, seed=seed), np.asarray(plan, int)
    C, goal, role1 = env.n * env.n, tuple(spec["goal"]), tuple(spec["role1"])
    out = {k: np.zeros(runs, t) for k, t in (("reward", float), ("arrived", bool), ("hit", bool), ("steps", int), ("role1", int))}
    for i in range(runs):
        s, done, total, info, entries = env.reset(), False, 0.0, {}, 0
        while not done:
            k = s + C * env.stabilised if stabilised else s
            before = env.pos
            s, r, done, info = env.step(int(plan[env.t, k] if plan.ndim == 2 else plan[k]))
            total += r
            entries += env.pos == role1 and before != role1
        out["reward"][i], out["hit"][i], out["steps"][i], out["role1"][i] = total, info.get("hit", False), env.t, entries
        out["arrived"][i] = env.pos == goal and not info.get("hit", False)
    return out
