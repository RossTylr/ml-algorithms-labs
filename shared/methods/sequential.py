"""shared.methods.sequential — hidden states that change over time, judged from readings taken along the way (module 24,
24.02.01): the hidden Markov model with bell-shaped readings. What each reading says about each state, the chance of each state
from the past only (forward), from the whole record (forward-backward), the single likeliest path (Viterbi), and learning the
model from unlabelled records (Baum-Welch).

Conventions. `start` (k,) is the chance of each state at the first hour, `trans` (k, k) has trans[i, j] = chance of moving from
state i to state j in one hour, rows adding to 1. Records are arrays (..., T, d) of d readings at T hours; NaN is a reading not taken
and says nothing. `logb` (..., T, k) is the log density of each hour's readings in each state. All recursions work in logs, so
long records do not underflow. Only the forward pass may be used at the bedside: the other two read the future. Logs are natural.

Also the linear-chain conditional random field (24.02.02), which scores labels for words already seen and never models the words:
`window_features` to turn words into X, `crf_objective`, `fit_crf`, `crf_label`, and `bio_spans` to read whole phrases off the labels; `backoff_labels` and
`phrase_lookup` are the simple rules to put beside it. Its notes lie end to end: X (N, F) has one
row for each word, `lengths` the number of words in each note. It runs the same recursions on scores that are not chances."""
from __future__ import annotations

import numpy as np

__all__ = ["emission_logs", "forward_filter", "forward_backward", "viterbi", "baum_welch", "fit_hmm", "crf_objective", "fit_crf", "crf_label", "bio_spans", "window_features",
           "backoff_labels", "phrase_lookup"]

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


def _padded(S, A, lengths):
    """Notes of unequal length as one batch for the recursions above: an extra last state, "ended", that is entered after a note's last word
    and never left. Returns (trans, logb, inside), where logb[inside] are the rows of S in order."""
    lengths = np.asarray(lengths, int)
    k, inside = S.shape[1], np.arange(lengths.max()) < lengths[:, None]
    if lengths.min() < 1 or lengths.sum() != len(S):
        raise ValueError("lengths must be at least 1 and add up to the number of rows")
    trans = np.zeros((k + 1, k + 1))
    trans[:k, :k], trans[:, k] = np.exp(A), 1.0
    logb = np.full((*inside.shape, k + 1), -np.inf)
    logb[inside, :k] = S
    logb[~inside, k] = 0.0
    return trans, logb, inside


def crf_objective(W, A, X, y, lengths, l2: float = 0.0) -> dict:
    """How well a set of weights explains the labels people gave, and which way each weight should move to explain them better.

    🗣️ Plain: add up the points for the labelling a person gave, and compare it with the points of every other labelling of the same note.
    A weight should rise if its clue turns up more often in the person's labels than the model expects, and fall if less often.
    💻 Developer: W (F, k) word weights, A (k, k) links, X (N, F) array or scipy sparse, y (N,) label numbers, lengths (n,). Returns
    {"loglik", "loss", "grad_W", "grad_A", "chances": (N, k)}; loss = ½·l2·(ΣW² + ΣA²) − loglik, and the gradients are of the loss.
    One call to `forward_backward`: O(N·k² + nnz(X)·k) time, O(n·T·k) memory for T the longest note.
    🔬 Technical: log p(y | x) = Σ_t W[·, y_t]ᵀx_t + Σ_t A[y_{t−1}, y_t] − log Z(x), with log Z by the forward recursion over all k^T paths.
    ∂loglik/∂A[i, j] = observed moves i → j − Σ_t p(y_{t−1} = i, y_t = j | x), and likewise for W: observed less expected counts. loglik is
    concave in (W, A) jointly, and unchanged if a constant is added to all of A or to all k weights of one feature.

    Hand-derived: two words, two labels, scores (0, 0) then (2, 0), links 1 on staying and 0 on changing. The paths score 3, 0, 2, 1, so
    Z = e³ + 1 + e² + e = 31.193. If the labels are 0, 0: loglik = 3 − log Z = −0.440, and the link 0 → 0 has observed 1, expected 0.644.
    """
    W, A, y = np.asarray(W, float), np.asarray(A, float), np.asarray(y, int)
    S, k = np.asarray(X @ W), W.shape[1]
    trans, logb, inside = _padded(S, A, lengths)
    e = forward_backward(np.ones(k + 1), trans, logb)
    chances = e["smoothed"][inside][:, :k]
    joined = np.ones(len(y), bool)
    joined[np.cumsum(np.r_[0, np.asarray(lengths, int)[:-1]])] = False     # a note's first word follows nothing
    before, after = y[np.flatnonzero(joined) - 1], y[joined]
    seen = np.zeros((k, k))
    np.add.at(seen, (before, after), 1.0)
    loglik = float(S[np.arange(len(y)), y].sum() + A[before, after].sum() - e["loglik"].sum())
    return {"loglik": loglik, "loss": 0.5 * l2 * ((W * W).sum() + (A * A).sum()) - loglik, "chances": chances,
            "grad_W": l2 * W - np.asarray(X.T @ (np.eye(k)[y] - chances)), "grad_A": l2 * A - (seen - e["moves"].sum(0)[:k, :k])}


def fit_crf(X, y, lengths, k: int, l2: float = 1.0, links: bool = True, start=None, max_iter: int = 2000, tol: float = 1e-4) -> dict:
    """Learn the weights of a linear-chain conditional random field from labelled notes, holding them down with a penalty.

    🗣️ Plain: start with no opinions, then keep nudging every weight the way that makes the given labels likelier. The penalty charges for
    large weights, so a clue seen once or twice cannot shout. With the links switched off it judges each word by itself.
    💻 Developer: as `crf_objective`; l2 > 0. links=False holds A at 0, which is penalised multinomial logistic regression word by word.
    start: an earlier fit to begin from. Returns {"W", "A", "loglik", "loss", "n_iter", "converged"}. L-BFGS (scipy); O(rounds) objective calls.
    🔬 Technical: minimises ½·l2·(‖W‖² + ‖A‖²) − Σ log p(y | x). For l2 > 0 this is strictly convex, so the minimum is unique whatever the
    start; `converged` means the largest gradient entry is below tol. Among weights that give the same chances the penalty picks the shortest: each
    feature's k weights add to 0, and so do all of A.

    Hand-derived: ten one-word notes, one feature that is always 1, seven labelled 1: with a tiny penalty the weights differ by log(7/3) = 0.847
    and add to 0.
    """
    from scipy.optimize import minimize
    if l2 <= 0:
        raise ValueError("l2 must be above 0: without a penalty the weights are not unique and may run off to infinity")
    F, y = X.shape[1], np.asarray(y, int)
    size = F * k

    def objective(v):
        o = crf_objective(v[:size].reshape(F, k), v[size:].reshape(k, k) if links else np.zeros((k, k)), X, y, lengths, l2)
        return o["loss"], np.r_[o["grad_W"].ravel(), o["grad_A"].ravel()] if links else o["grad_W"].ravel()

    first = np.zeros(size + k * k) if start is None else np.r_[np.ravel(start["W"]), np.ravel(start["A"])]
    out = minimize(objective, first if links else first[:size], jac=True, method="L-BFGS-B",
                   options={"maxiter": max_iter, "maxfun": 2 * max_iter, "gtol": tol, "ftol": 0.0, "maxcor": 20})
    W, A = out.x[:size].reshape(F, k), out.x[size:].reshape(k, k) if links else np.zeros((k, k))
    return {"W": W, "A": A, "loss": float(out.fun), "loglik": float(0.5 * l2 * ((W * W).sum() + (A * A).sum()) - out.fun),
            "n_iter": int(out.nit), "converged": bool(np.abs(out.jac).max() <= tol)}


def crf_label(fit, X, lengths, allowed=None) -> dict:
    """Label new notes: the best labelling of each whole note, how likely that whole labelling is, and the chance of each label for each word.

    🗣️ Plain: of all the ways to label the note from end to end, give the one with the most points, and say what share of the belief it holds.
    💻 Developer: fit has "W" and "A"; allowed (k, k) of True/False bans moves. Returns {"labels": (N,), "path_chance": (n,), "chances": (N, k)}.
    `viterbi` for the labels, `forward_backward` for the rest. Ties go to the lower label number.
    🔬 Technical: ŷ = argmax_y score(y, x); path_chance = exp(score(ŷ, x) − log Z(x)); chances = p(y_t | x). A ban sets A[i, j] = −∞, which
    leaves the chances of the remaining paths in proportion. The best path need not hold each word's likeliest label.

    Hand-derived: the two-word note of `crf_objective`: best path 0, 0 with chance e³/31.193 = 0.644; the first word is 0 with chance 0.676.
    """
    W, A = np.asarray(fit["W"], float), np.asarray(fit["A"], float)
    if allowed is not None:
        A = np.where(allowed, A, -np.inf)
    k = W.shape[1]
    trans, logb, inside = _padded(np.asarray(X @ W), A, lengths)
    e = forward_backward(np.ones(k + 1), trans, logb)
    path, best = viterbi(np.ones(k + 1), trans, logb)
    return {"labels": path[inside], "path_chance": np.exp(best - e["loglik"]), "chances": e["smoothed"][inside][:, :k]}


def bio_spans(labels, lengths) -> list:
    """Read whole phrases off word-by-word labels: B- begins a phrase, I- carries it on, O is outside every phrase.

    🗣️ Plain: a symptom of three words counts once, and only if all three were marked together. This turns marks on words into a list of phrases.
    💻 Developer: labels (N,) of strings such as "B-SYM", "I-SYM", "O"; returns [(note, first word, last word, kind), ...], word numbers counted
    from 0 within the note. Compare two lists as sets to get phrases missed and false finds. O(N).
    🔬 Technical: an I- that follows O, another kind, or the start of a note begins a new phrase (the lenient reading, as in conlleval), so an
    illegal sequence is read and not rejected.

    Hand-derived: B-SYM I-SYM O B-SYM, then in a second note I-DUR I-DUR: phrases (0, 0, 1, SYM), (0, 3, 3, SYM), (1, 0, 1, DUR).
    """
    out, at = [], 0
    for note, n in enumerate(np.asarray(lengths, int)):
        last = "O"
        for t, lab in enumerate(labels[at:at + n]):
            if lab != "O":
                kind = lab[2:]
                if lab[0] == "I" and last != "O" and last[2:] == kind:
                    out[-1] = (*out[-1][:2], t, kind)
                else:
                    out.append((note, t, t, kind))
            last = lab
        at += n
    return out


def window_features(words, lengths, known, reach: int = 0):
    """Turn each word into clues: which word it is, and which words stand up to `reach` places before and after it in the same note.

    🗣️ Plain: each word gets a row of tick-boxes, one box for every word on the list and every place it can stand. A word not on the list
    ticks nothing, so the model has no opinion about it and must lean on what is around it.
    💻 Developer: words (N,) strings, lengths (n,), known a list of words. Returns scipy csr (N, 1 + (2·reach + 1)·(len(known) + 1)): a constant, then a
    block for each place in the order 0, −1, 1, −2, 2, ...; inside a block the words of `known` in order, then "past the note's edge". O(N·reach).
    🔬 Technical: one-hot indicators 1{x_{t+o} = w} for |o| ≤ reach. A place's block adds to 1 whenever its word is known, so it overlaps the constant:
    adding c to a block's weights for one label and taking it off the constant changes nothing for known words.

    Hand-derived: "no pain", known = [no], reach 1: the row for "no" ticks the constant, no, and edge before it; what follows is unknown, so nothing.
    """
    from scipy.sparse import csr_matrix, hstack
    lengths = np.asarray(lengths, int)
    at, N = {w: i for i, w in enumerate(known)}, len(words)
    code = np.array([at.get(w, -1) for w in words], int)
    note, here = np.repeat(np.arange(len(lengths)), lengths), np.arange(N)
    blocks = [csr_matrix(np.ones((N, 1)))]
    for off in sorted(range(-reach, reach + 1), key=lambda o: (abs(o), o)):
        there = here + off
        same = (there >= 0) & (there < N)
        same[same] = note[there[same]] == note[same]
        c = np.full(N, len(at))
        c[same] = code[there[same]]
        rows = np.flatnonzero(c >= 0)
        blocks.append(csr_matrix((np.ones(len(rows)), (rows, c[rows])), (N, len(at) + 1)))
    return hstack(blocks).tocsr()


def backoff_labels(taught, y, asked, default: int = 0) -> np.ndarray:
    """The simplest labeller: give each word the label its clue had most often in the labelled notes, and try a vaguer clue if that one is new.

    🗣️ Plain: look the word up in a tally of what people marked. If this word between these two neighbours was never seen, try the word and one
    neighbour, then the word alone, and so on down the list.
    💻 Developer: taught and asked are lists of columns, the most exact clue first, each a list of N (or M) hashable clues, such as (before, word,
    after); y (N,) label numbers. Returns (M,) label numbers, `default` where no clue was seen. Ties go to the lower number. O(columns·(N + M)).
    🔬 Technical: back-off: ŷ = argmax_j #(clue_c = value, y = j) for the first column c whose value has a count above 0. No smoothing, no
    weights and no links between labels.

    Hand-derived: "pain" marked 1, 1, 0: label 1; "fever" never seen, but after a comma the label was 2: label 2; nothing seen: 0.
    """
    from collections import Counter, defaultdict
    out = np.full(len(asked[0]), default, int)
    for known, new in reversed(list(zip(taught, asked))):
        tally = defaultdict(Counter)
        for clue, label in zip(known, np.asarray(y, int).tolist()):
            tally[clue][label] += 1
        best = {clue: min(c, key=lambda j: (-c[j], j)) for clue, c in tally.items()}
        out = np.array([best.get(clue, old) for clue, old in zip(new, out.tolist())], int)
    return out


def phrase_lookup(known, words, lengths) -> list:
    """Mark every phrase of a list wherever it stands in the notes: no learning and no guessing.

    🗣️ Plain: run a finger along the note with a list of phrases beside you, and underline each one you meet, the longest that fits. A phrase
    that is not on the list, or is misspelt, is passed over.
    💻 Developer: known maps a tuple of words to a kind, {("chest", "pain"): "SYM"}; words (N,), lengths (n,). Returns N strings, "B-SYM",
    "I-SYM", "O", as `bio_spans` reads. Left to right, longest match first, never across two notes. O(N·longest phrase).
    🔬 Technical: greedy leftmost-longest matching; the marked phrases never overlap. Precision is that of the list, recall its coverage.

    Hand-derived: with "pain" and "chest pain" on the list, "bad chest pain" gives O, B-SYM, I-SYM; "chest" ending one note and "pain"
    opening the next give O, B-SYM.
    """
    longest = max((len(p) for p in known), default=0)
    out, at = [], 0
    for n in np.asarray(lengths, int).tolist():
        note, i = tuple(words[at:at + n]), 0
        while i < n:
            m = next((m for m in range(min(longest, n - i), 0, -1) if note[i:i + m] in known), 0)
            kind = known[note[i:i + m]] if m else None
            out += [("I-" if j else "B-") + kind for j in range(m)] if m else ["O"]
            i += m or 1
        at += n
    return out
