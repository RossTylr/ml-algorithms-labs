"""shared.methods.learnedsim — simulators of the evacuation chain learned from its event log, held against one built by
hand from the map (module 33, Learned Simulators, 33.02.01): the hand-built simulator with its risk given or estimated,
the log tallied, a learned simulator by counting and one by a small neural network, a journey pushed through any of
them exactly, a "what if one more vehicle" relay of two legs, and the distances between two simulators one move ahead
and after k moves.

Conventions. Cells c = row·cols + col, C = rows·cols; moves 0–3 are up, down, left, right (shared.methods.mdp.ACTIONS).
A simulator is a dict with T (C, 4, C), T[s, a, s'] the chance that move a from s ends in s', each row summing to 1;
h (C, 4), the chance that the move ends in a hit, which stops the journey in the cell entered; and, for a simulator
that cannot answer everywhere, known (C, 4) bool, False where it has no answer. Within a pair the cell entered and the
hit are independent: P(s', hit | s, a) = T[s, a, s']·h[s, a]^hit·(1 − h[s, a])^(1 − hit). A journey stops on a hit, on
reaching its goal, or at its clock; mass that reaches a pair the simulator cannot answer is set aside as "unknown".
An episode is a dict of shared.methods.td.play with cell states (flag=False): "states", "actions", "end".
"""
from __future__ import annotations

import numpy as np

from . import mdp
from .autoencoders import adam_step

__all__ = ["rules", "event_counts", "count_simulator", "pooled_risk", "net_features", "net_loss_grad", "net_fit",
           "journey", "relay", "step_tv", "state_tv"]

SEED = 42


def rules(spec: dict, risk: float | None = None) -> dict:
    """The hand-built simulator: where each move leads and how likely it is to end in a hit, written from the map.

    🗣️ Plain: a planner with the map writes the rules down: a move goes one square the way it points, a wall leaves the
    vehicle where it is, and entering a square marked as under fire ends the journey with some chance, the same for
    every such square. The map gives everything but that chance; it is either given (the generator's own figure) or
    estimated from the log.
    💻 Developer: spec is load_evac()'s dict (any rows × cols). risk None uses spec["threat_risk"]. Returns T (C, 4, C)
    with a single 1 per row, h (C, 4) = risk·threat[cell entered], next (C, 4) the cell entered, threat (C, 4) bool
    (the move enters a threat square). O(C²) memory for T.
    🔬 Technical: the transition kernel of shared.rl.EvacGrid.step on cells, with its hit probability replaced by the
    parameter q: P(s' = next(s, a)) = 1 and P(hit | s, a) = q·1[threat(next(s, a))]. With q = threat_risk it is the
    generator's own kernel (as mdp.evac_model's next and hit); with q estimated it is a one-parameter model.

    Hand-derived: a 1 × 3 strip with a threat square in the middle, risk 0.1: right from cell 0 enters cell 1, h = 0.1;
    left from cell 0 hits the wall and stays, h = 0; right from cell 1 enters cell 2, h = 0. With risk 0.4, right from
    cell 0 has h = 0.4.
    """
    threat = np.asarray(spec["threat"]).astype(bool)
    rows, cols = threat.shape
    C = rows * cols
    nxt = np.array([[min(max(s // cols + dr, 0), rows - 1) * cols + min(max(s % cols + dc, 0), cols - 1)
                     for dr, dc in mdp.ACTIONS] for s in range(C)])
    q = float(spec["threat_risk"] if risk is None else risk)
    T = np.zeros((C, 4, C))
    T[np.arange(C)[:, None], np.arange(4)[None, :], nxt] = 1.0
    enters = threat.ravel()[nxt]
    return {"T": T, "h": q * enters, "next": nxt, "threat": enters}


def event_counts(episodes, n_cells: int) -> dict:
    """The event log tallied: how often each move was made from each square, where it ended and how often in a hit.

    🗣️ Plain: go through the log book line by line and keep three tallies for every square and direction: how many
    times a vehicle set off that way, where it ended up each time, and how many of those times it was hit.
    💻 Developer: episodes from td.play(..., flag=False). Returns N (C, 4, C) counts of (s, a, s'), n (C, 4) = N summed
    over s', H (C, 4) hits; a hit is the last move of an episode whose end is "hit". O(moves logged).
    🔬 Technical: the sufficient statistics of the multinomial model of (s', hit) given (s, a), logged under whatever
    rule the crews followed; pairs the rule never chose have n = 0.

    Hand-derived: on the 1 × 3 strip, one episode right, right (states 0, 1, 2, arrived) and one right (states 0, 1,
    hit): N[0, right, 1] = 2, N[1, right, 2] = 1, n[0, right] = 2, H[0, right] = 1, every other count 0.
    """
    N, H = np.zeros((n_cells, 4, n_cells)), np.zeros((n_cells, 4))
    for e in episodes:
        S, A = e["states"], e["actions"]
        for i, (s, a, s2) in enumerate(zip(S[:-1], A, S[1:])):
            N[s, a, s2] += 1
            if e["end"] == "hit" and i == len(A) - 1:
                H[s, a] += 1
    return {"N": N, "n": N.sum(2), "H": H}


def count_simulator(N, H) -> dict:
    """The learned simulator by counting: every square and direction judged by its own tally alone.

    🗣️ Plain: from this square, going this way, the log says the vehicle ended up here every time and was hit 1 time in
    10, so that is the forecast. Where the log never went, it has nothing to say.
    💻 Developer: N (C, 4, C), H (C, 4) from event_counts. Returns T = N / n and h = H / n where n > 0, zeros elsewhere,
    and known = n > 0. O(C²).
    🔬 Technical: the maximum-likelihood estimate P̂(s', hit | s, a) = n(s, a, s', hit) / n(s, a) (Kochenderfer, Wheeler
    and Wray 2022, §16.1; Sutton and Barto 2018, §8.1), here factored as T̂·ĥ, which is exact because the cell entered
    is fixed by (s, a) in the generator. Undefined where n(s, a) = 0. A pair with true risk q tried n times shows no hit
    with probability (1 − q)ⁿ, and is then called safe.

    Hand-derived: the strip's tallies above: T[0, right, 1] = 1, h[0, right] = 0.5, known[1, right] True, known[1, left]
    False, T[1, left] all 0.
    """
    N, H = np.asarray(N, float), np.asarray(H, float)
    n = N.sum(2)
    known = n > 0
    safe = np.maximum(n, 1)
    return {"T": np.where(known[..., None], N / safe[..., None], 0.0), "h": np.where(known, H / safe, 0.0), "known": known}


def pooled_risk(N, H, spec: dict) -> dict:
    """The one number the hand-built simulator takes from the log: the chance a move into a square under fire is hit.

    🗣️ Plain: count every time the log shows a vehicle entering a square the map marks as under fire, and how many of
    those times it was hit; the risk is one over the other, the same for every such square.
    💻 Developer: N, H from event_counts; entries = Σ n(s, a) over pairs whose cell entered (by the map's rules) is a
    threat square, hits = Σ H(s, a) over the same pairs. Returns q (0 when nothing entered), entries, hits. O(C).
    🔬 Technical: the maximum-likelihood estimate of one common Bernoulli risk over all threat entries,
    q̂ = hits / entries, unbiased with variance q(1 − q) / entries for a fixed number of entries.

    Hand-derived: the strip's tallies above (threat in the middle): entries 2 (both first moves), hits 1, q = 0.5.
    """
    enters = rules(spec)["threat"]
    n = np.asarray(N, float).sum(2)
    entries, hits = float((n * enters).sum()), float((np.asarray(H, float) * enters).sum())
    return {"q": hits / entries if entries else 0.0, "entries": entries, "hits": hits}


def net_features(rows: int, cols: int) -> np.ndarray:
    """What the network is told about each move: its row, its column and its direction, as three sets of switches.

    🗣️ Plain: the network is not shown the map. For each move it is told only which row and which column the vehicle is
    in and which way it set off, each as a row of on–off switches with one switch on.
    💻 Developer: returns X (C·4, rows + cols + 4), row s·4 + a: one-hot row of s, one-hot column of s, one-hot a. O(C).
    🔬 Technical: x(s, a) = [e_row(s); e_col(s); e_a], so a first layer computes W_row[row] + W_col[col] + W_a[a] + b:
    additive in the three parts before the nonlinearity.

    Hand-derived: rows = cols = 2: X has shape (16, 8); move "right" (3) from cell 1 (row 0, column 1) is row 7:
    [1, 0, 0, 1, 0, 0, 0, 1].
    """
    C = rows * cols
    X = np.zeros((C, 4, rows + cols + 4))
    for s in range(C):
        X[s, :, s // cols] = 1
        X[s, :, rows + s % cols] = 1
        X[s, np.arange(4), rows + cols + np.arange(4)] = 1
    return X.reshape(C * 4, -1)


def _net_forward(params, X):
    W1, b1, W2, b2, w3, b3 = params
    A = np.tanh(X @ W1 + b1)
    Z = A @ W2 + b2
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z)
    P /= P.sum(1, keepdims=True)
    q = 1.0 / (1.0 + np.exp(-np.clip(A @ w3 + b3, -500, 500)))
    return A, P, q


def net_loss_grad(params, X, Y, H, l2: float = 0.0) -> dict:
    """The network's loss on the tallies, and the slope of that loss for every weight.

    🗣️ Plain: score the network's forecasts against every logged move: a forecast that put little chance on where the
    vehicle really went, or on whether it was hit, scores badly. A small extra charge on large weights keeps it from
    leaning hard on a few.
    💻 Developer: params [W1 (d, k), b1 (k,), W2 (k, C), b2 (C,), w3 (k,), b3 (1,)]; X (m, d) rows of pairs; Y (m, C)
    tallies of the cell entered; H (m,) hits. Forward: A = tanh(XW1 + b1), P = softmax(AW2 + b2), q = σ(Aw3 + b3).
    Loss = −[Σ Y·log P + Σ H log q + (n − H) log(1 − q)] / Σn + l2/2·(‖W1‖² + ‖W2‖² + ‖w3‖²), n = Y summed over cells.
    Returns {"loss", "grads"} (grads in the order of params). O(m·k·(d + C)).
    🔬 Technical: the mean negative log-likelihood per logged move of the factored model P̂(s', hit | s, a) = P·q^hit·
    (1 − q)^(1 − hit), plus a ridge on the weights (not the biases). Logit gradients: nP − Y for the cells, nq − H for
    the hit, divided by Σn; back through tanh by (1 − A²).

    Hand-derived: every weight and bias 0 with C = 3 cells: P = 1/3 each, q = 0.5, so the loss is ln 3 + ln 2 =
    ln 6 = 1.791759 per move, whatever the tallies.
    """
    W1, b1, W2, b2, w3, b3 = params
    Y, H = np.asarray(Y, float), np.asarray(H, float)
    n = Y.sum(1)
    tot = n.sum()
    A, P, q = _net_forward(params, X)
    loss = -(Y * np.log(P + 1e-300)).sum() - (H * np.log(q + 1e-300) + (n - H) * np.log(1 - q + 1e-300)).sum()
    loss = loss / tot + 0.5 * l2 * ((W1 ** 2).sum() + (W2 ** 2).sum() + (w3 ** 2).sum())
    dZ, du = (n[:, None] * P - Y) / tot, (n * q - H) / tot
    dA = (dZ @ W2.T + np.outer(du, w3)) * (1 - A ** 2)
    grads = [X.T @ dA + l2 * W1, dA.sum(0), A.T @ dZ + l2 * W2, dZ.sum(0), A.T @ du + l2 * w3, np.array([du.sum()])]
    return {"loss": float(loss), "grads": grads}


def net_fit(N, H, rows: int, cols: int, hidden: int = 32, steps: int = 6000, lr: float = 0.02, l2: float = 1e-4,
            seed: int = SEED) -> dict:
    """The learned simulator by a small neural network: one set of weights for every square and direction, trained on
    the log's tallies.

    🗣️ Plain: a network takes the row, the column and the direction of a move and gives two forecasts: a chance for
    each of the 36 squares that the vehicle ends up there, and a chance that it is hit. It learns by being shown the log
    over and over and nudging its weights each time to make the logged outcomes more likely. Because every move shares
    the same weights, it gives a forecast even for a move the log never holds: a guess shaped by the moves it does hold.
    💻 Developer: X = net_features(rows, cols); weights N(0, 1/fan-in), biases 0, default_rng(seed); `steps` full-batch
    Adam steps (autoencoders.adam_step) at rate lr on net_loss_grad over all C·4 pairs, weighted by their tallies.
    Returns T (C, 4, C), h (C, 4), loss (steps + 1,) and params. Training touches C·4 rows whatever the log's length:
    O(steps·C·4·hidden·(rows + cols + 4 + C)); memory O(C·4·(hidden + C)).
    🔬 Technical: maximum penalised likelihood for a one-hidden-layer tanh network with a softmax head over cells and a
    logistic head for the hit; the objective is not convex, so the end point depends on the seed. A pair with n = 0
    adds no term to the loss, but it shares every weight with the logged pairs (the first layer sums row, column and
    move weights; both heads are common), so its forecast is set by the tallies at the other pairs through those
    weights, with the architecture, the start and the penalty; no term scores it against the true kernel.

    Hand-derived: on the 1 × 3 strip with tallies right from cell 0 to cell 1 forty times, 4 hits, the trained network
    puts over 0.95 on cell 1 for that move and a hit chance within 0.02 of 0.1, and its loss falls from the start.
    """
    X = net_features(rows, cols)
    C = rows * cols
    Y, Hv = np.asarray(N, float).reshape(C * 4, C), np.asarray(H, float).reshape(-1)
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    params = [rng.normal(0, d ** -0.5, (d, hidden)), np.zeros(hidden), rng.normal(0, hidden ** -0.5, (hidden, C)),
              np.zeros(C), rng.normal(0, hidden ** -0.5, hidden), np.zeros(1)]
    state, hist = {}, []
    for t in range(steps + 1):
        out = net_loss_grad(params, X, Y, Hv, l2)
        hist.append(out["loss"])
        if t < steps:
            adam_step(params, out["grads"], state, lr)
    _, P, q = _net_forward(params, X)
    return {"T": P.reshape(C, 4, C), "h": q.reshape(C, 4), "loss": np.array(hist), "params": params}


def journey(sim: dict, rule, start: int, goal: int, horizon: int) -> dict:
    """One journey pushed through a simulator exactly: the chance it arrives, is hit, or runs off what the simulator
    knows, move by move, and where it is while still travelling.

    🗣️ Plain: instead of sending one vehicle and seeing what happens, spread a whole journey's chances over the map:
    after each move, how much of the chance is still travelling and where, how much has arrived, how much was hit, and
    (for a simulator with gaps) how much has gone where the simulator has nothing to say.
    💻 Developer: sim with T, h and optionally known; rule (C, 4) move probabilities. Mass d starts at `start`; each
    move: w = d·rule; unknown += w on pairs not known (dropped); hit += Σ w·h; d' = Σ w(1 − h)T; mass entering `goal`
    is arrival. Returns arrive, hit, unknown (horizon,) per move; out (horizon, C), the mass still travelling after each
    move; visits (C, 4), the expected number of times each pair is used. O(horizon·C²·4).
    🔬 Technical: forward propagation of the Markov chain the rule induces on cells, with absorbing outcomes arrival,
    hit and unknown, stopped at the horizon (the clock); exact, with no sampling. Under the generator's own rules,
    visits / Σ visits is the on-policy distribution of pairs that weights the one-move error (step_tv).

    Hand-derived: the 1 × 3 strip, start 0, goal 2, always right, risk 0.1 at cell 1: hit 0.1 at move 1, arrive 0.9 at
    move 2, visits (0, right) 1 and (1, right) 0.9. With the rule right 0.7, left 0.3 and a 2-move clock: hit 0.07 at
    move 1; after it 0.63 is at cell 1 and 0.3 still at cell 0; at move 2, 0.441 arrives and 0.021 more is hit.
    """
    T, h = np.asarray(sim["T"], float), np.asarray(sim["h"], float)
    known = sim.get("known")
    rule = np.asarray(rule, float)
    C = len(h)
    d = np.zeros(C)
    d[start] = 1.0
    arrive, hit, unknown = np.zeros(horizon), np.zeros(horizon), np.zeros(horizon)
    out, visits = np.zeros((horizon, C)), np.zeros((C, 4))
    for t in range(horizon):
        w = d[:, None] * rule
        if known is not None:
            unknown[t] = w[~known].sum()
            w = np.where(known, w, 0.0)
        visits += w
        hit[t] = (w * h).sum()
        d = np.einsum("sa,sat->t", w * (1 - h), T)
        arrive[t], d[goal] = d[goal], 0.0
        out[t] = d
    return {"arrive": arrive, "hit": hit, "unknown": unknown, "out": out, "visits": visits}


def relay(sim: dict, rule_out, rule_back, base: int, site: int, goal: int, clock: int) -> dict:
    """What if one more vehicle: it drives from its base to the casualty, then carries the casualty to the goal, and
    the casualty's clock runs from the moment the vehicle sets off.

    🗣️ Plain: the extra vehicle leaves its base, drives to where the casualty waits, picks them up at once, and drives
    to the hospital. The casualty is in time if both drives together take no more than the clock's moves and the
    vehicle is not hit on either.
    💻 Developer: out = journey(sim, rule_out, base, site, clock); back = journey(sim, rule_back, site, goal, clock),
    once, since the second drive always starts at `site`. A vehicle reaching the site after t moves has clock − t left:
    in_time = Σ_t out.arrive[t]·Σ_{u ≤ clock − t} back.arrive[u]; crew_hit and unknown likewise, plus their totals on the
    way out; late is the rest. Returns in_time, crew_hit, unknown, late. O(clock·C²·4).
    🔬 Technical: the two drives are run of the same Markov chain with a stop and restart at the site, so the time to
    the goal is the sum of two independent first-passage times; P(in time) = Σ_t P(T_out = t, no hit)·P(T_back ≤ clock
    − t, no hit), a discrete convolution.

    Hand-derived: a 1 × 3 strip, base = goal = cell 2, casualty at cell 0, threat in the middle with risk 0.1, out always
    left, back always right: clock 4 gives in_time 0.9 × 0.9 = 0.81, crew_hit 0.1 + 0.9 × 0.1 = 0.19, late 0; clock 3
    gives in_time 0, crew_hit 0.19, late 0.81.
    """
    out = journey(sim, rule_out, base, site, clock)
    back = journey(sim, rule_back, site, goal, clock)
    cum = {k: np.concatenate([[0.0], np.cumsum(back[k])]) for k in ("arrive", "hit", "unknown")}
    res = {"in_time": 0.0, "crew_hit": float(out["hit"].sum()), "unknown": float(out["unknown"].sum())}
    for t in range(1, clock + 1):
        p = out["arrive"][t - 1]
        res["in_time"] += p * cum["arrive"][clock - t]
        res["crew_hit"] += p * cum["hit"][clock - t]
        res["unknown"] += p * cum["unknown"][clock - t]
    res["late"] = 1.0 - res["in_time"] - res["crew_hit"] - res["unknown"]
    return {k: float(v) for k, v in res.items()}


def step_tv(sim: dict, ref: dict) -> np.ndarray:
    """How far a simulator is from another one move ahead, for every square and direction.

    🗣️ Plain: for one move, take any outcome you like (ending up in a given square, being hit, or both); this is the
    largest gap between the chances the two simulators give it. 0 means they agree exactly, 1 that they share nothing.
    Where a simulator has nothing to say, the gap is 1.
    💻 Developer: per pair, 0.5·Σ over (s', hit) of |P_sim − P_ref| with P(s', 1) = T·h and P(s', 0) = T·(1 − h); pairs
    with known False score 1. Returns (C, 4). O(C²·4).
    🔬 Technical: the total variation distance TV(P̂(·|s, a), P(·|s, a)) = sup_E |P̂(E) − P(E)| over the outcome space
    (cell entered × hit); with both kernels putting all mass on one cell it reduces to |ĥ − h|.

    Hand-derived: both send the move to the same cell, hit chances 0.3 and 0.1: 0.2. One splits 0.5/0.5 between the
    right cell and another, both with hit 0.1: 0.5. A pair the simulator does not know: 1.
    """
    def joint(s):
        T, h = np.asarray(s["T"], float), np.asarray(s["h"], float)
        return np.concatenate([T * (1 - h)[..., None], T * h[..., None]], 2)
    tv = 0.5 * np.abs(joint(sim) - joint(ref)).sum(2)
    known = sim.get("known")
    return tv if known is None else np.where(known, tv, 1.0)


def state_tv(j: dict, ref: dict) -> np.ndarray:
    """How far apart two journeys are after each move: the largest gap in the chance of any event about where the
    journey stands then (still travelling in a given square, arrived, hit, or run off what the simulator knows).

    🗣️ Plain: after k moves the journey is somewhere: still on the road in one of the squares, at the hospital, hit, or
    (for a simulator with gaps) lost to it. This is the largest gap between two simulators' chances for any such event;
    at the last move it scores the whole journey.
    💻 Developer: j and ref from journey; per move k: 0.5·(Σ|out − out_ref| + |A − A_ref| + |H − H_ref| + |U − U_ref|),
    with A, H, U the cumulative arrive, hit and unknown. Returns (horizon,). O(horizon·C).
    🔬 Technical: TV between the laws of the absorbed chain's state X_k on cells ∪ {arrived, hit, unknown}. For a common
    rule the simulation lemma bounds it: TV(X_k) ≤ Σ_{t<k} E_ref[TV_step(s_t, a_t)], the one-move errors summed along
    the reference journey (a coupling that agrees until the first move at which the two kernels differ).

    Hand-derived: two journeys that after one move put 0.9 and 0.7 on the same square, hit 0.1 and 0.3, nothing else:
    0.2; if the second instead had 0.7 on another square: 0.5·(0.9 + 0.7 + 0.2) = 0.9.
    """
    def cum(x):
        return np.cumsum(x)
    out = 0.5 * np.abs(j["out"] - ref["out"]).sum(1)
    for k in ("arrive", "hit", "unknown"):
        out = out + 0.5 * np.abs(cum(j[k]) - cum(ref[k]))
    return out
