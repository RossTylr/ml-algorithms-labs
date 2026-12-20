"""shared.methods.sequential — hidden states that change over time, judged from readings taken along the way (module 24,
24.02.01): the hidden Markov model with bell-shaped readings. What each reading says about each state, the chance of each state
from the past only (forward), from the whole record (forward-backward), the single likeliest path (Viterbi), and learning the
model from unlabelled records (Baum-Welch).

Conventions. `start` (k,) is the chance of each state at the first hour, `trans` (k, k) has trans[i, j] = chance of moving from
state i to state j in one hour, rows adding to 1. Records are arrays (..., T, d) of d readings at T hours; NaN is a reading not taken
and says nothing. `logb` (..., T, k) is the log density of each hour's readings in each state. All recursions work in logs, so
long records do not underflow. Only the forward pass may be used at the bedside: the other two read the future. Logs are natural."""
from __future__ import annotations

import numpy as np

__all__ = ["emission_logs", "forward_filter", "forward_backward", "viterbi", "baum_welch", "fit_hmm"]

SEED = 42


def _log(p):
    with np.errstate(divide="ignore"):
        return np.log(np.asarray(p, float))


def _lse(a, axis):
    """log Σ exp(a) along an axis; a column that is all −inf stays −inf."""
    m = a.max(axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return _log(np.exp(a - m).sum(axis)) + np.squeeze(m, axis)


def emission_logs(X, means, sds) -> np.ndarray:
    """How well each hour's readings fit each hidden state, on a log scale; a reading that was not taken says nothing.

    🗣️ Plain: each state has its own usual value and usual spread for every reading. The closer the hour's readings are to a state's
    usual values, the better they fit it. A missing reading is left out, which is fair only if it is not missing because of the state.
    💻 Developer: X (..., T, d) with NaN for missing, means and sds (k, d). Returns (..., T, k). Three matrix products: O(N·d·k) time.
    🔬 Technical: log b_j(x) = Σ_{v observed} log N(x_v | μ_jv, σ²_jv): readings independent given the state. A missing one
    integrates to 1; ignoring it is valid only if, given the readings taken, missingness depends neither on the states nor on the value not seen.

    Hand-derived: x = 0 with mean 0 and 2, SD 1: −½·log 2π = −0.9189 and −2.9189. A missing x gives 0 for both.
    """
    X, mu, w = np.asarray(X, float), np.asarray(means, float), 1 / np.asarray(sds, float) ** 2
    seen = np.isfinite(X)
    x = np.where(seen, X, 0.0)
    return -0.5 * ((x * x) @ w.T - 2 * x @ (mu * w).T + seen @ (mu * mu * w - np.log(w) + np.log(2 * np.pi)).T)


def forward_filter(start, trans, logb) -> dict:
    """The chance of each hidden state at each hour, given that hour's readings and everything before it: never the future.

    🗣️ Plain: take what you believed an hour ago, allow for the state having changed since, then weigh it by how well the new readings
    fit each state. That is all anyone at the bedside can do, because the next hour has not happened yet.
    💻 Developer: logb (..., T, k) from `emission_logs`. Returns {"filtered": (..., T, k) rows adding to 1, "logs": their logs (for a
    score that does not saturate at 1), "loglik": (...,)}. O(T·k²) time for each record, O(T·k) memory; records of one length run together.
    🔬 Technical: α_1(j) ∝ π_j b_j(x_1), α_t(j) ∝ b_j(x_t) Σ_i α_{t−1}(i) a_ij, each α_t scaled to add to 1; the logs of the scale factors add
    up to log p(x_1..T). α_t(j) = p(z_t = j | x_1..t) under a first-order chain whose readings are independent given the states.

    Hand-derived: start ½, ½, stay 0.9, a reading 4 times likelier in state 1, then one that says nothing: 0.8, then 0.8·0.9 + 0.2·0.1 = 0.74.
    """
    B, la = np.asarray(logb, float), _log(trans)
    out, scale = np.empty_like(B), np.empty(B.shape[:-1])
    prior = np.broadcast_to(_log(start), B[..., 0, :].shape)
    for t in range(B.shape[-2]):
        joint = prior + B[..., t, :]
        scale[..., t] = _lse(joint, -1)
        if np.isneginf(scale[..., t]).any():
            raise ValueError("these readings are impossible under the model")
        out[..., t, :] = joint - scale[..., t, None]
        prior = _lse(out[..., t, :, None] + la, -2)
    return {"filtered": np.exp(out), "logs": out, "loglik": scale.sum(-1)}


def forward_backward(start, trans, logb) -> dict:
    """The chance of each hidden state at each hour given the whole record, before and after that hour. For finished records only.

    🗣️ Plain: go through the notes once forwards, then once backwards, letting what happened later correct what you thought at the
    time. The answer is better informed, and nobody could have had it at that hour.
    💻 Developer: as `forward_filter`, plus {"smoothed": (..., T, k), "moves": (..., k, k), the expected number of moves i → j over the
    record}. Two passes: O(T·k²) time, O(T·k) memory for each record. `moves` and `smoothed` are all Baum-Welch needs.
    🔬 Technical: β_T = 1, β_t(i) = Σ_j a_ij b_j(x_{t+1}) β_{t+1}(j); γ_t(j) ∝ α_t(j) β_t(j) = p(z_t = j | x_1..T);
    ξ_t(i, j) ∝ α_t(i) a_ij b_j(x_{t+1}) β_{t+1}(j), and moves = Σ_t ξ_t. This is sum-product on a chain, so it is exact.

    Hand-derived: start ½, ½, stay 0.9, a first reading that says nothing, then one 4 times likelier in state 1: at the first hour
    the past gives 0.5 and the whole record (0.9·4 + 0.1)/5 = 0.74. Expected moves from 1 to 1: 0.9·4/5 = 0.72.
    """
    B, la = np.asarray(logb, float), _log(trans)
    out = forward_filter(start, trans, B)
    a, T, k = out["logs"], B.shape[-2], B.shape[-1]
    smooth, moves = np.empty_like(B), np.zeros((*B.shape[:-2], k, k))
    back = np.zeros(B[..., 0, :].shape)
    smooth[..., -1, :] = np.exp(a[..., -1, :])
    for t in range(T - 2, -1, -1):
        ahead = la + (B[..., t + 1, :] + back)[..., None, :]
        pair = a[..., t, :, None] + ahead
        total = _lse(pair.reshape(*pair.shape[:-2], k * k), -1)
        pair = np.exp(pair - total[..., None, None])
        moves += pair
        smooth[..., t, :] = pair.sum(-1)
        back = _lse(ahead, -1)
        back = back - back.max(-1, keepdims=True)
    return {**out, "smoothed": smooth, "moves": moves}


def viterbi(start, trans, logb) -> tuple[np.ndarray, np.ndarray]:
    """The single likeliest path of hidden states through a whole record, and its log probability. For finished records only.

    🗣️ Plain: of all the stories that could explain the whole chart from beginning to end, tell the one most likely to be true. Each
    hour's label is chosen to fit the hours after it as well as those before.
    💻 Developer: returns (path (..., T) of state numbers, log p (...,)). Keep the best score of any path ending in each state and
    where it came from, then walk back from the best end. O(T·k²) time, O(T·k) memory for each record. Ties go to the lower number.
    🔬 Technical: δ_1(j) = log π_j b_j(x_1), δ_t(j) = max_i{δ_{t−1}(i) + log a_ij} + log b_j(x_t); the path attains max_z log p(z, x). It
    need not equal the hour-by-hour maxima of γ_t, which minimise expected wrong hours but may chain into a path of probability 0.

    Hand-derived: start ½, ½, stay 0.9, readings favouring state 1 by 4, then state 0 by 2, then state 1 by 4: staying in 1 throughout
    scores ½·0.81·(4·1·4) = 6.48 against ½·0.01·(4·2·4) = 0.16 for leaving and coming back, so the path is 1, 1, 1.
    """
    B, la = np.asarray(logb, float), _log(trans)
    T, came = B.shape[-2], np.zeros(B.shape, int)
    best = _log(start) + B[..., 0, :]
    for t in range(1, T):
        step = best[..., :, None] + la
        came[..., t, :] = step.argmax(-2)
        best = step.max(-2) + B[..., t, :]
    if np.isneginf(best.max(-1)).any():
        raise ValueError("these readings are impossible under the model")
    path = np.empty(B.shape[:-1], int)
    path[..., -1] = best.argmax(-1)
    for t in range(T - 1, 0, -1):
        path[..., t - 1] = np.take_along_axis(came[..., t, :], path[..., t, None], -1)[..., 0]
    return path, best.max(-1)


def baum_welch(X, start, trans, means, sds, max_iter: int = 500, tol: float = 1e-6, floor=0.0) -> dict:
    """Learn a hidden Markov model from unlabelled records, from one first guess, by expectation-maximisation.

    🗣️ Plain: nobody has written down the true states. So guess the model, use it to work out how likely each state was at each hour, count
    moves and average the readings as if those chances were facts, and use the counts as the next guess. Each round fits the
    records at least as well as the last. Where it ends depends on where it began.
    💻 Developer: X (n, T, d), NaN for missing; first guesses for start (k,), trans (k, k), means and sds (k, d). Stops when the
    log-likelihood per patient-hour rises by less than `tol`, or after `max_iter` rounds. Returns the model, loglik, history (per
    patient-hour, one for each model visited), trail (its transition matrices), n_iter and converged. O(rounds·n·T·(k² + k·d)).
    🔬 Technical: E: γ, ξ from `forward_backward`. M: π = mean γ_1, a_ij = Σξ(i, j)/Σ_jξ(i, j), μ_jv and σ²_jv the γ-weighted mean and
    variance over the hours when v was read. The likelihood never falls (Baum et al. 1970) and the limit is a stationary point, not
    necessarily the highest. No counts are added, so a transition started at 0 stays at 0. `floor` is a least SD per reading: without it
    a state can shrink onto identical readings, where the likelihood has no upper limit; where it binds, the step is not the exact maximiser.

    Hand-derived: one record 0, 0, 10, 10, two states with means 0 and 10 and SD 1: one round gives start (1, 0), means 0 and 10, and
    state 0 counted as staying once and leaving once (½, ½), state 1 as always staying.
    """
    X = np.asarray(X, float)
    model = [np.asarray(v, float) for v in (start, trans, means, sds)]
    seen = np.isfinite(X).reshape(-1, X.shape[-1])
    x = np.where(seen, X.reshape(seen.shape), 0.0)
    history, trail, converged = [], [], False
    for it in range(max_iter + 1):
        e = forward_backward(model[0], model[1], emission_logs(X, *model[2:]))
        history.append(float(e["loglik"].sum()) / seen.shape[0])
        trail.append(model[1])
        converged = it > 0 and history[-1] - history[-2] < tol
        if converged or it == max_iter:
            break
        g, moves = e["smoothed"], e["moves"].sum(0)
        left = moves.sum(1, keepdims=True)
        trans = np.where(left > 0, moves / np.where(left > 0, left, 1), model[1])
        g1, g = g[:, 0].mean(0), g.reshape(-1, g.shape[-1])
        n = np.maximum(g.T @ seen, 1e-300)
        mu = g.T @ x / n
        var = g.T @ (x * x) / n - mu * mu
        model = [g1, trans, mu, np.sqrt(np.maximum(var, np.maximum(np.asarray(floor, float) ** 2, 1e-12)))]
    return dict(zip(("start", "trans", "means", "sds"), model), loglik=history[-1] * seen.shape[0], history=history,
                trail=np.array(trail), n_iter=it, converged=bool(converged))


def fit_hmm(X, k: int, n_init: int = 20, seed: int = SEED, **kw) -> dict:
    """Baum-Welch from several random first guesses; the one that fits the records best is kept.

    🗣️ Plain: the learning climbs the nearest hill, not always the highest one. So drop it in many places and keep the highest finish.
    How many finished lower says how far one run can be trusted.
    💻 Developer: each start takes k random patient-hours as the means, the SDs of all hours, equal starting chances, and
    transition rows drawn at random with extra weight on staying. Returns the best `baum_welch` dict plus "fits", every run in order.
    🔬 Technical: multi-start local maximisation of a likelihood with many stationary points, k! of them copies under relabelling. The best
    of n_init finishes is a lower bound on the maximum. Row i of the first trans is (u + k·e_i)/Σ, u uniform on (0, 1)^k.

    Hand-derived: records that sit at 0 and then at 10: the best of 5 starts has means 0 and 10 and never goes back.
    """
    X = np.asarray(X, float)
    rows, r = X.reshape(-1, X.shape[-1]), np.random.default_rng(seed)
    mid, sd = np.nanmean(rows, 0), np.nanstd(rows, 0)
    fits = []
    for _ in range(n_init):
        means = rows[r.choice(len(rows), k, replace=False)]
        trans = r.random((k, k)) + k * np.eye(k)
        fits.append(baum_welch(X, np.full(k, 1 / k), trans / trans.sum(1, keepdims=True), np.where(np.isfinite(means), means, mid),
                               np.tile(sd, (k, 1)), **kw))
    return {**max(fits, key=lambda f: f["loglik"]), "fits": fits}
