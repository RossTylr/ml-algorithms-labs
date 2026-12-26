"""shared.methods.preference — learning from rankings (module 21, Advanced, 21.06.03): a reward model fitted to pairs
(Bradley-Terry), the summary-writer it trains (RLHF) and the writer trained on the pairs directly (DPO).

Conventions. Each triage note has a short list of candidate summaries; the lists of all notes are stacked in one long table,
and `start[i]` is the row where note i's list begins. A writer (policy) is a probability for every row, adding to 1 within
each note, π(y|x) ∝ exp(θ·φ(x, y)). The untrained writer is uniform over the list: every piece kept or left out on a coin
toss. `win` and `lose` hold rows of the table. β is the leash: the price of moving away from the untrained writer.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

__all__ = ["summary_table", "rank_candidates", "ranking_pairs", "bradley_terry", "writer", "dpo", "rlhf", "win_rate",
           "kl_from_untrained"]


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def _log_softmax(z, start):
    """Log-probability of every row, normalised within each note."""
    size = np.diff(np.append(start, len(z)))
    top = np.maximum.reduceat(z, start)
    z = z - np.repeat(top, size)
    return z - np.repeat(np.log(np.add.reduceat(np.exp(z), start)), size)


# ── the notes ───────────────────────────────────────────────────────────────────────────────────────────────────────
def summary_table(notes, tags=None, names=None) -> dict:
    """List every summary that could be written of each triage note: any choice of its pieces, with either label.

    🗣️ Plain: cut a note into its pieces (each symptom, the age, how long, the closing remark), keep any of them, and
    write "urgent" or "routine" at the end. This lists every way of doing that.
    💻 Developer: notes: strings from datasets.load_notes; tags: optional 0/1 per note, one more piece that may be kept;
    names: the symptoms, in column order (default: those found), so that two tables share their columns.
    A note with k pieces gives 2^(k+1) rows. Returns start, note (row → note), label, length, age, duration, closing, tag
    (0/1, kept or not), kept (rows × symptoms), has (notes × symptoms), old (notes, over 70), names. Memory O(rows ×
    symptoms).
    🔬 Technical: the finite action set Y(x) = {0,1}^k × {0,1} on which the policies below are normalised exactly.

    Hand-derived: "80yo presents with cough, fever for a week. obs stable." has 5 pieces, so 64 rows; half are labelled
    urgent, each piece is kept in half of them, and the last keeps all 5.
    """
    durations = ["since this morning", "for two days", "for a week", "started suddenly", "on and off for months"]
    parsed = []
    for text in notes:
        head, rest = text.split("yo presents with ")
        body = rest.split(". ")[0]
        d = next(x for x in durations if body.endswith(x))
        parsed.append((int(head) > 70, body[: -len(d)].strip().split(", ")))
    names = sorted({s for _, sx in parsed for s in sx}) if names is None else list(names)
    col, extra = {s: j for j, s in enumerate(names)}, 3 + (tags is not None)
    has = np.zeros((len(parsed), len(names)), np.float32)
    bits = {k: ((np.arange(2 ** (k + 1))[:, None] >> np.arange(k + 1)) & 1).astype(np.float32) for k in range(3, 13)}
    parts, kept = [], []
    for i, (_, sx) in enumerate(parsed):
        b, js = bits[len(sx) + extra], [col[s] for s in sx]
        has[i, js] = 1
        K = np.zeros((len(b), len(names)), np.float32)
        K[:, js] = b[:, : len(sx)]
        kept.append(K)
        e = b[:, len(sx):]
        parts.append(np.c_[np.full(len(b), i), b[:, :-1].sum(1), e[:, 0], e[:, 1], e[:, 2],
                           e[:, 3] if tags is not None else np.zeros(len(b)), b[:, -1]])
    P = np.concatenate(parts)
    note = P[:, 0].astype(int)
    return {"start": np.flatnonzero(np.r_[True, np.diff(note) > 0]), "note": note, "length": P[:, 1], "age": P[:, 2],
            "duration": P[:, 3], "closing": P[:, 4], "tag": P[:, 5], "label": P[:, 6], "kept": np.concatenate(kept),
            "has": has, "old": np.array([o for o, _ in parsed], float), "names": names}


# ── the rankings ────────────────────────────────────────────────────────────────────────────────────────────────────
def rank_candidates(utility, start, m: int, seed: int = 0) -> np.ndarray:
    """Show a clinician m different summaries of each note, drawn at random, and record the order they are put in.

    🗣️ Plain: a clinician sorts a few summaries from best to worst. The better one usually wins, but not always.
    💻 Developer: returns (notes, m) rows of the table, best first. O(rows log rows).
    🔬 Technical: Plackett-Luce: order by u + Gumbel(0, 1) noise, so P(a above b) = σ(u_a − u_b) for any two of the m.

    Hand-derived: utilities [0, 50, 100] for one note, m = 3, come back as rows [2, 1, 0]: the gaps dwarf the noise.
    """
    r, ends, out = np.random.default_rng(seed), np.append(start, len(utility)), []
    for a, b in zip(ends[:-1], ends[1:]):
        rows = a + r.choice(b - a, m, replace=False)
        out.append(rows[np.argsort(-(utility[rows] + r.gumbel(size=m)))])
    return np.array(out)


def ranking_pairs(order) -> tuple:
    """Turn each ranking into every "this one beat that one" it contains.

    🗣️ Plain: ranking A, B, C says three things: A beat B, A beat C, B beat C.
    💻 Developer: order (notes, m), best first → (win, lose), each of length notes · m(m − 1)/2, note by note.
    🔬 Technical: full rank-breaking. Under Plackett-Luce each pair is marginally Bradley-Terry, so the pair likelihood is
    consistent; pairs from one ranking are dependent, so its curvature does not give valid standard errors.

    Hand-derived: [[7, 3, 5]] → win [7, 7, 3], lose [3, 5, 5].
    """
    order = np.asarray(order)
    i, j = np.triu_indices(order.shape[1], 1)
    return order[:, i].ravel(), order[:, j].ravel()


# ── the explicit reward ─────────────────────────────────────────────────────────────────────────────────────────────
def bradley_terry(D, ridge: float = 0.0, tol: float = 1e-10, max_iter: int = 100) -> np.ndarray:
    """Fit the reward model: points for each feature of a summary, chosen so that winners outscore losers.

    🗣️ Plain: find the marking scheme that best explains who beat whom.
    💻 Developer: D (pairs, p) = features of the winner minus the loser. Damped Newton; O(pairs · p²) a step.
    🔬 Technical: minimises Σ log(1 + exp(−w·d)) + ½ ridge‖w‖², convex; a finite minimum needs ridge > 0 or pairs that no
    w separates. No intercept: only differences are identified.

    Hand-derived: one feature, kept by the winner in 6 of 8 pairs and by the loser in 2: w = ln(6/2) = 1.0986.
    """
    D = np.asarray(D, float)
    w = np.zeros(D.shape[1])

    def loss(v):
        return np.logaddexp(0, -D @ v).sum() + 0.5 * ridge * v @ v

    now = loss(w)
    for _ in range(max_iter):
        p = _sig(D @ w)
        g = -D.T @ (1 - p) + ridge * w
        step = np.linalg.lstsq((D * (p * (1 - p))[:, None]).T @ D + ridge * np.eye(len(w)), g, rcond=None)[0]
        t = 1.0
        while loss(w - t * step) > now + 1e-12 and t > 1e-8:
            t /= 2
        w, now = w - t * step, loss(w - t * step)
        if np.abs(t * step).max() < tol:
            break
    return w


# ── the writers ─────────────────────────────────────────────────────────────────────────────────────────────────────
def writer(score, start, beta: float = 1.0) -> np.ndarray:
    """The best writer for a given marking scheme and leash: every summary's chance rises with its score.

    🗣️ Plain: the higher a summary scores, the more often it is written; a tighter leash keeps more variety.
    💻 Developer: score (rows,) → probabilities (rows,), adding to 1 within each note. O(rows).
    🔬 Technical: argmax_π E_π[r] − β KL(π‖π_0) = π_0 exp(r/β)/Z(x), with π_0 uniform on Y(x).

    Hand-derived: scores [ln 3, 0]: chances [0.75, 0.25] at β = 1 and [0.9, 0.1] at β = 0.5.
    """
    return np.exp(_log_softmax(np.asarray(score, float) / beta, np.asarray(start)))


def dpo(Phi, start, win, lose, beta: float = 1.0, ridge: float = 0.0) -> np.ndarray:
    """Direct preference optimisation: train the writer on the pairs themselves, with no reward model in between.

    🗣️ Plain: nudge the writer until the summaries clinicians preferred have become more likely than the ones they passed
    over, by as much as the wins and losses support.
    💻 Developer: Phi (rows, p) the writer's own features. Returns θ, π = writer(Phi @ θ, start). L-BFGS on the loss written
    in log-probabilities, normalised over each note's whole list; O(rows · p) a step.
    🔬 Technical: minimises −Σ log σ(β[log π(y_w)/π_0(y_w) − log π(y_l)/π_0(y_l)]) + ½ ridge‖βθ‖². For a log-linear writer
    Z(x) cancels, so βθ is the Bradley-Terry w on the same features (Rafailov et al. 2023).

    Hand-derived: two summaries, one feature, preferred in 6 of 8 pairs, β = 0.5: βθ = ln 3, so π = [0.9, 0.1].
    """
    Phi, start = np.asarray(Phi, float), np.asarray(start)
    size = np.diff(np.append(start, len(Phi)))
    base = np.repeat(-np.log(size), size)

    def f(theta):
        lift = _log_softmax(Phi @ theta, start) - base
        m = beta * (lift[win] - lift[lose])
        pull = beta * (1 - _sig(m))
        g = -(pull @ Phi[win] - pull @ Phi[lose]) + ridge * beta ** 2 * theta
        return np.logaddexp(0, -m).sum() + 0.5 * ridge * beta ** 2 * theta @ theta, g

    return minimize(f, np.zeros(Phi.shape[1]), jac=True, method="L-BFGS-B",
                    options={"maxiter": 5000, "maxfun": 10000, "ftol": 1e-15, "gtol": 1e-8}).x


def rlhf(Phi, start, reward, beta: float = 1.0, steps: int = 0, notes: int = 32, lr: float = 0.05, seed: int = 0) -> np.ndarray:
    """Train the writer against the reward model's marks, on a leash.

    🗣️ Plain: the writer drafts, the reward model marks, the writer does more of what scored well, and pays for straying
    from how it wrote before.
    💻 Developer: reward (rows,) the reward model's marks. steps = 0 uses every summary's exact chance (L-BFGS); steps > 0
    drafts two summaries for each of `notes` random notes a step, each marked against the other (Adam, rate lr), so it reads
    2 · notes · steps marks. Returns θ. O(rows · p) an exact step.
    🔬 Technical: maximises E_x E_π[r − β log π/π_0]. The gradient is E_x Cov_π(φ, r − β log π/π_0); the sampled form is
    REINFORCE with a leave-one-out baseline, unbiased. PPO, used in practice, adds a clipped ratio and a value network.

    Hand-derived: rewards [ln 3, 0] and one feature marking the first: at β = 0.5 θ = 2 ln 3 = 2.1972, π = [0.9, 0.1].
    """
    Phi, start, reward = np.asarray(Phi, float), np.asarray(start), np.asarray(reward, float)
    n, p = len(start), Phi.shape[1]
    ends = np.append(start, len(Phi))
    size = np.diff(ends)
    logn = np.log(size)
    if steps == 0:
        def f(theta):
            lp = _log_softmax(Phi @ theta, start)
            pi, gain = np.exp(lp), reward - beta * (lp + np.repeat(logn, size))
            mean = np.add.reduceat(pi * gain, start)
            return -mean.sum() / n, -((pi * (gain - np.repeat(mean, size))) @ Phi) / n
        return minimize(f, np.zeros(p), jac=True, method="L-BFGS-B",
                        options={"maxiter": 5000, "maxfun": 10000, "ftol": 1e-15, "gtol": 1e-9}).x
    r, theta, m, v = np.random.default_rng(seed), np.zeros(p), np.zeros(p), np.zeros(p)
    for t in range(1, steps + 1):
        g = np.zeros(p)
        for i in r.integers(n, size=notes):
            F = Phi[ends[i]:ends[i + 1]]
            lp = _log_softmax(F @ theta, np.array([0]))
            a, b = np.searchsorted(np.cumsum(np.exp(lp)), r.random(2) * (1 - 1e-12)).clip(max=len(F) - 1)
            gain = reward[ends[i] + np.array([a, b])] - beta * (lp[[a, b]] + logn[i])
            g += (gain[0] - gain[1]) * (F[a] - F[b]) / 2
        g /= notes
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        theta = theta + lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return theta


# ── the yardsticks ──────────────────────────────────────────────────────────────────────────────────────────────────
def win_rate(pi, utility, start) -> float:
    """How often a clinician would prefer this writer's summary to the untrained writer's, on the same note.

    🗣️ Plain: put the two summaries side by side; 50 in 100 means no better than before training.
    💻 Developer: exact, no sampling: O(Σ rows-per-note²). Feed the true utility for the truth, a reward model's marks for
    what that model claims.
    🔬 Technical: E_x Σ_y Σ_y′ π(y|x) π_0(y′|x) σ(u(y) − u(y′)).

    Hand-derived: utilities [ln 3, 0], π = [1, 0]: ½ · 0.5 + ½ · 0.75 = 0.625.
    """
    ends, out = np.append(start, len(pi)), []
    u = np.asarray(utility, float)
    for a, b in zip(ends[:-1], ends[1:]):
        out.append(pi[a:b] @ _sig(u[a:b, None] - u[None, a:b]).mean(1))
    return float(np.mean(out))


def kl_from_untrained(pi, start) -> float:
    """How far a writer has moved from the untrained one.

    🗣️ Plain: 0 means it still tosses coins; larger means it has settled on a few favourite summaries.
    💻 Developer: mean over notes, in nats. O(rows).
    🔬 Technical: E_x KL(π(·|x) ‖ uniform on Y(x)) = E_x[log|Y(x)| − H(π(·|x))].

    Hand-derived: π = [1, 0] on two summaries: ln 2 = 0.6931; π = [0.5, 0.5]: 0.
    """
    pi, size = np.asarray(pi, float), np.diff(np.append(start, len(pi)))
    lp = np.log(np.where(pi > 0, pi, 1.0))
    return float((np.add.reduceat(pi * lp, start) + np.log(size)).mean())
