"""shared.methods.tabularfm — a tabular foundation model in miniature, from scratch in NumPy (module 33, Tabular Foundation
Models, 33.03.01): made-up tables drawn from a prior, a small transformer that reads a whole table at once (the patients
whose outcome is known, then the patients to be scored) and gives each new patient a risk, pretrained on made-up tables
only and never fitted to the table it is used on (a prior-fitted network, PFN: Müller et al. 2022; TabPFN, Hollmann et al.
2023); and the two it is set against: XGBoost with its settings chosen by k-fold cross-validation, and logistic regression
with its ridge penalty chosen on the same folds.

Conventions. A table is rows × columns of numbers. The rows whose outcome is known are the context (Xc, yc); the rows to be
scored are the queries (Xq). Batched arrays carry tables on a leading axis: Xc (B, n, D), yc (B, n), Xq (B, m, D). Columns
are scaled with the context's own mean and SD (scale_columns) and padded with zero columns to the network's width D = d_max.
A network is a dict: 'heads', 'blocks', 'd_max' and 'p', the weights: W, w (a row's numbers into its state), Y (2, H) (the
known outcome, added to a context row), U (H) (added to a query row, whose outcome is unknown); block b: bQ bK bV bA bm bc
(attention and its norm), bF bf bD bg bn bk (the small layer and its norm); M, C (the last norm); O, o (the risk's log-odds).
Blocks are pre-norm, as in shared.methods.transformers: h ← h + attention(norm(h)), h ← h + small(norm(h)). Every row
reads the context rows only, so a query never reads another query and the context never reads the queries.
"""
from __future__ import annotations

import math

import numpy as np

from .autoencoders import adam_step
from .convseq import _norm, _norm_back

__all__ = ["prior_tables", "scale_columns", "pfn_init", "pfn_forward", "pfn_loss_grad", "pfn_fit", "pfn_predict", "xgb_tune",
           "logistic_tune"]

SEED = 42


def _sig(z):
    return 0.5 * (1 + np.tanh(np.asarray(z, float) / 2))


def prior_tables(n_tables: int, n_rows: int, d_max: int = 16, seed: int = SEED, kinds=(0.5, 0.25, 0.25), signal=(0.25, 4.0),
                 prevalence=(0.05, 0.5), factors: int = 3, shared: float = 0.6, binary: float = 0.2) -> dict:
    """Made-up yes/no tables from the prior: the only data a prior-fitted network ever learns from.

    🗣️ Plain: a machine that invents small clinical-looking tables. For each table it picks how many measurements there
    are, how strongly they move together, a hidden rule that turns them into each patient's chance of the outcome
    (a straight-line rule, a smooth curved one, or a few cut-offs like a decision tree), how strong the rule is and how
    common the outcome, and then rolls the dice for every patient. Nothing in it comes from real patients.
    💻 Developer: for each of n_tables tables: d ~ U{1..d_max} columns (the rest are 0); columns = factors shared
    Gaussian factors × N(0, 1) loadings scaled by U(0, 1.5) (in a share `shared` of tables; else independent) + N(0, 1)
    noise, standardised; each column is made yes/no with chance `binary` (cut at N(0, 0.7)). Log-odds f by kind (chances
    `kinds`): straight line Xβ, β_j ~ N(0, 1) kept with chance ½; smooth, tanh(XW + c)·v with 8 hidden units; steps, up to
    four jumps N(0, 1) at x_j > t (t ~ N(0, 0.8)), half of them only when also x_l > s. f is scaled to SD s, log-uniform
    on `signal`, and shifted by bisection so the mean risk equals π ~ U(prevalence). Returns {'X' (B, N, D), 'y' (B, N),
    'p' (B, N) the true risks, 'kind' (B,) 0/1/2, 'd' (B,), 'signal' (B,), 'prevalence' (B,)}. O(B·N·D).
    🔬 Technical: a hierarchical prior p(φ) over tasks φ = (d, Σ, f, s, π), with x ~ p(x | φ) and y | x ~ Bernoulli(σ(s·f̃(x)
    + b)), f̃ the log-odds standardised over the table's rows and b solving N⁻¹Σᵢσ(s·f̃(xᵢ) + b) = π. A prior-fitted network
    trained on draws from it approximates the posterior predictive under this p(φ), not under any other: every constant
    here is an assumption about which tables are plausible.

    Hand-derived: columns d + 1 … d_max are exactly 0; every table's mean risk equals its prevalence to 1e-6 (bisection,
    40 halvings of [−15, 15]); with kinds (1, 0, 0) the log-odds logit p are a straight line in the columns, so a least-
    squares fit of logit p on [1, X] leaves residuals below 1e-8.
    """
    rng = np.random.default_rng(seed)
    B, N, D = int(n_tables), int(n_rows), int(d_max)
    d = rng.integers(1, D + 1, B)
    used = np.arange(D)[None, :] < d[:, None]
    load = rng.normal(size=(B, factors, D)) * rng.uniform(0, 1.5, (B, 1, 1)) * (rng.random((B, 1, 1)) < shared)
    X = rng.normal(size=(B, N, factors)) @ load + rng.normal(size=(B, N, D))
    X = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    X = np.where(rng.random((B, 1, D)) < binary, (X > rng.normal(0, 0.7, (B, 1, D))).astype(float), X) * used[:, None, :]
    kind = rng.choice(3, B, p=np.asarray(kinds, float) / np.sum(kinds))
    beta = rng.normal(size=(B, D)) * (rng.random((B, D)) < 0.5) * used
    W1 = rng.normal(size=(B, D, 8)) * used[:, :, None] * (rng.random((B, D, 1)) < 0.6)
    smooth = np.einsum("bnh,bh->bn", np.tanh(X @ W1 + rng.normal(size=(B, 1, 8))), rng.normal(size=(B, 8)))
    step, rows = np.zeros((B, N)), np.arange(B)
    for _ in range(4):
        j, l = (rng.random(B) * d).astype(int), (rng.random(B) * d).astype(int)
        t, s, both = rng.normal(0, 0.8, B), rng.normal(0, 0.8, B), rng.random(B) < 0.5
        on = (X[rows, :, j] > t[:, None]) & np.where(both[:, None], X[rows, :, l] > s[:, None], True)
        step += (rng.random(B) < 0.75)[:, None] * rng.normal(size=(B, 1)) * on
    f = np.select([kind[:, None] == 0, kind[:, None] == 1], [np.einsum("bnd,bd->bn", X, beta), smooth], step)
    sd = f.std(1, keepdims=True)
    f = np.where(sd > 1e-9, (f - f.mean(1, keepdims=True)) / np.maximum(sd, 1e-9), 0.0)
    sig = np.exp(rng.uniform(np.log(signal[0]), np.log(signal[1]), B))
    f = f * sig[:, None]
    pi = rng.uniform(*prevalence, B)
    lo, hi = np.full(B, -15.0), np.full(B, 15.0)
    for _ in range(40):
        mid = (lo + hi) / 2
        low = _sig(f + mid[:, None]).mean(1) < pi
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    p = _sig(f + ((lo + hi) / 2)[:, None])
    return {"X": X, "y": (rng.random((B, N)) < p).astype(float), "p": p, "kind": kind, "d": d, "signal": sig, "prevalence": pi}


def scale_columns(Xc, Xq, clip: float = 4.0):
    """Every column put on the context's own scale: how many of its SDs a value sits from its mean.

    🗣️ Plain: age is in years and a biomarker in its own units; the network has never seen either. So each column is
    re-expressed against the patients whose outcome is known: 0 is their average, 1 is one spread (SD) above it. A new
    patient is measured on the same ruler, and anything more than `clip` SDs out is held at `clip`.
    💻 Developer: Xc (..., n, D), Xq (..., m, D); mean and population SD (ddof 0) over the context rows; a column with SD
    below 1e-8 in the context becomes 0 everywhere; then clip to ±clip. Returns (Zc, Zq). O((n + m)·D).
    🔬 Technical: z = (x − x̄_c)/s_c with x̄_c, s_c from the context alone, so a query's scaled values never depend on the
    other queries, and the map is invariant to any change of units (x ↦ ax + b, a > 0) in the raw table.

    Hand-derived: a context column (1, 2, 3) has mean 2 and SD √(2/3) = 0.816497, so it becomes (−1.224745, 0, 1.224745);
    a query value 5 becomes 3/0.816497 = 3.674235, and 4 with clip 4; a constant column becomes 0.
    """
    Xc, Xq = np.asarray(Xc, float), np.asarray(Xq, float)
    mu, sd = Xc.mean(-2, keepdims=True), Xc.std(-2, keepdims=True)
    ok = sd > 1e-8
    f = lambda A: np.clip(np.where(ok, (A - mu) / np.where(ok, sd, 1.0), 0.0), -clip, clip)
    return f(Xc), f(Xq)


def pfn_init(d_max: int = 16, hidden: int = 64, heads: int = 2, blocks: int = 2, seed: int = SEED, dtype=np.float32) -> dict:
    """A fresh prior-fitted network, before any pretraining.

    🗣️ Plain: random starting numbers for a reader of whole tables. It takes up to d_max columns; each patient's row
    becomes a list of `hidden` numbers, with their outcome added when it is known.
    💻 Developer: W Glorot-uniform (d_max, H), w 0, Y and U ~ N(0, 1); per block Q K V A (H, H) Glorot-uniform, A and D
    divided by √(2·blocks); small layer 4H wide; norms 1 and 0; O (H, 1) Glorot-uniform, o 0. Returns {'heads', 'blocks',
    'd_max', 'p'}. Weights: d·H + 4H + blocks·(12H² + 9H) + 3H + 1.
    🔬 Technical: the TabPFN layout (Hollmann et al. 2023) at toy size: one token per row, the row's numbers embedded by
    one linear map, the label by a learnt vector; no position code, so the network treats the rows as a set.

    Hand-derived: d_max 2, hidden 4, one head, one block: W 8, w 4, Y 8, U 4; Q K V A 64, norm 8, F 64, f 16, D 64, g 4,
    norm 8; last norm 8, O 4, o 1: 265 weights. d_max 16, hidden 64, 2 blocks: 1,024 + 256 + 2·49,728 + 193 = 100,929.
    """
    if hidden % heads:
        raise ValueError("hidden must be a multiple of heads")
    rng, H = np.random.default_rng(seed), int(hidden)
    u = lambda a, b, s=1.0: (rng.uniform(-1, 1, (a, b)) * np.sqrt(6 / (a + b)) * s).astype(dtype)
    one, zero, s = (lambda n: np.ones(n, dtype)), (lambda n: np.zeros(n, dtype)), 1 / np.sqrt(2 * blocks)
    p = {"W": u(d_max, H), "w": zero(H), "Y": rng.normal(size=(2, H)).astype(dtype), "U": rng.normal(size=H).astype(dtype)}
    for b in range(blocks):
        p |= {f"{b}{q}": u(H, H, s if q == "A" else 1.0) for q in "QKVA"}
        p |= {f"{b}m": one(H), f"{b}c": zero(H), f"{b}F": u(H, 4 * H), f"{b}f": zero(4 * H), f"{b}D": u(4 * H, H, s),
              f"{b}g": zero(H), f"{b}n": one(H), f"{b}k": zero(H)}
    p |= {"M": one(H), "C": zero(H), "O": u(H, 1), "o": zero(1)}
    return {"heads": int(heads), "blocks": int(blocks), "d_max": int(d_max), "p": p}


def _split(a, k):
    return a.reshape(*a.shape[:2], k, -1).transpose(0, 2, 1, 3)


def _join(a):
    return a.transpose(0, 2, 1, 3).reshape(a.shape[0], a.shape[2], -1)


def _flat(a):
    return a.reshape(-1, a.shape[-1])


def pfn_forward(net, Zc, yc, Zq) -> dict:
    """Read the table once: a log-odds of the outcome for every query row, given the context rows and their outcomes.

    🗣️ Plain: every patient's row becomes a short list of numbers; those whose outcome is known carry it with them. In
    each block every patient looks over the patients with known outcomes, takes a blend of what they hold (more from the
    ones it finds most relevant: its shares, which add up to 1), and passes the result through a small layer. At the end
    each new patient's list is turned into one number, the log-odds of the outcome.
    💻 Developer: Zc (B, n, D), yc (B, n) 0/1, Zq (B, m, D), already scaled (scale_columns) and padded to D = d_max.
    h = [Zc; Zq] W + w, + Y[yc] on context rows, + U on queries; per block: queries from all n + m rows, keys and values
    from the n context rows only, softmax(q kᵀ/√(H/heads)); then the small layer. Returns {'z' (B, m), 'alpha' (one
    (B, heads, n + m, n) table of shares per block), 'cache'}. O(B·blocks·((n + m)·n·H + (n + m)·H²)); memory
    O(B·heads·(n + m)·n) for the shares.
    🔬 Technical: q_θ(y = 1 | x_q, D_c) = σ(z_q). With no position code and keys from the context alone, z_q is invariant to
    the order of the context rows and depends on x_q and D_c only: queries are scored independently, so a test set can be
    cut into pieces without changing any risk.

    Hand-derived: with O = 0 every log-odds equals o; the shares of each row sum to 1 over the context rows; moving a
    query row or adding another leaves every other query's log-odds as they were.
    """
    p, k = net["p"], net["heads"]
    dt, n = p["W"].dtype, Zc.shape[1]
    Z = np.concatenate([np.asarray(Zc, dt), np.asarray(Zq, dt)], 1)
    h = Z @ p["W"] + p["w"]
    h[:, :n] += p["Y"][np.asarray(yc).astype(int)]
    h[:, n:] += p["U"]
    runs = []
    for b in range(net["blocks"]):
        w, cw = _norm(h, p[f"{b}m"], p[f"{b}c"])
        q, kk, v = _split(w @ p[f"{b}Q"], k), _split(w[:, :n] @ p[f"{b}K"], k), _split(w[:, :n] @ p[f"{b}V"], k)
        e = q @ kk.transpose(0, 1, 3, 2) / np.sqrt(q.shape[-1]).astype(dt)
        a = np.exp(e - e.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        r = _join(a @ v)
        h = h + r @ p[f"{b}A"]
        u, cu = _norm(h, p[f"{b}n"], p[f"{b}k"])
        g = np.maximum(u @ p[f"{b}F"] + p[f"{b}f"], 0)
        h = h + g @ p[f"{b}D"] + p[f"{b}g"]
        runs.append((w, cw, q, kk, v, a, r, u, cu, g))
    hq, cq = _norm(h[:, n:], p["M"], p["C"])
    z = (hq @ p["O"])[..., 0] + p["o"][0]
    return {"z": z, "alpha": [r[5] for r in runs], "cache": (Z, np.asarray(yc).astype(int), n, runs, hq, cq)}


def pfn_loss_grad(net, Zc, yc, Zq, yq) -> dict:
    """The mean log loss on the query rows, and its slope for every weight.

    🗣️ Plain: how surprised the network was by the outcomes of the patients it scored, over a handful of made-up tables,
    and which way to nudge each of its numbers to be less surprised next time.
    💻 Developer: loss = mean over B·m queries of log(1 + e^z) − y·z; reverse mode through the last norm, the blocks
    (small layer, then attention, whose keys and values sit on the context rows only) and the embedding. Returns
    {'loss', 'grads'}, grads keyed as net['p']. About three forward passes of work.
    🔬 Technical: ∂ℓ/∂z = σ(z) − y; the softmax's slope is α ⊙ (∂α − Σ α ∂α); the context rows' slopes collect from their
    own queries and from every row that read them.

    Hand-derived: with O = 0 and o = 0 every z is 0, the loss is ln 2 = 0.693147 and the slope in o is 0.5 − ȳ (the mean
    query outcome); every slope agrees with central differences (tests/test_methods.py).
    """
    p, k = net["p"], net["heads"]
    out = pfn_forward(net, Zc, yc, Zq)
    Z, yi, n, runs, hq, cq = out["cache"]
    z, yq = out["z"].astype(float), np.asarray(yq, float)
    loss = float(np.mean(np.logaddexp(0, z) - yq * z))
    dz = ((_sig(z) - yq) / yq.size).astype(p["W"].dtype)
    G = {"O": _flat(hq).T @ dz.reshape(-1, 1), "o": np.array([dz.sum()], dz.dtype)}
    dq_, G["M"], G["C"] = _norm_back(dz[..., None] * p["O"][:, 0], p["M"], cq)
    d = np.zeros((Z.shape[0], Z.shape[1], hq.shape[-1]), dz.dtype)
    d[:, n:] = dq_
    for b in range(net["blocks"] - 1, -1, -1):
        w, cw, q, kk, v, a, r, u, cu, g = runs[b]
        G[f"{b}D"], G[f"{b}g"] = _flat(g).T @ _flat(d), d.sum((0, 1))
        dg = (d @ p[f"{b}D"].T) * (g > 0)
        G[f"{b}F"], G[f"{b}f"] = _flat(u).T @ _flat(dg), dg.sum((0, 1))
        du, G[f"{b}n"], G[f"{b}k"] = _norm_back(dg @ p[f"{b}F"].T, p[f"{b}n"], cu)
        d = d + du
        G[f"{b}A"] = _flat(r).T @ _flat(d)
        dr = _split(d @ p[f"{b}A"].T, k)
        da = dr @ v.transpose(0, 1, 3, 2)
        de = a * (da - (a * da).sum(-1, keepdims=True)) / np.sqrt(q.shape[-1]).astype(a.dtype)
        dq, dk, dv = _join(de @ kk), _join(de.transpose(0, 1, 3, 2) @ q), _join(a.transpose(0, 1, 3, 2) @ dr)
        G[f"{b}Q"], G[f"{b}K"], G[f"{b}V"] = _flat(w).T @ _flat(dq), _flat(w[:, :n]).T @ _flat(dk), _flat(w[:, :n]).T @ _flat(dv)
        dw = dq @ p[f"{b}Q"].T
        dw[:, :n] += dk @ p[f"{b}K"].T + dv @ p[f"{b}V"].T
        dh, G[f"{b}m"], G[f"{b}c"] = _norm_back(dw, p[f"{b}m"], cw)
        d = d + dh
    G["W"], G["w"] = _flat(Z).T @ _flat(d), d.sum((0, 1))
    G["Y"] = np.stack([d[:, :n][yi == 0].sum(0), d[:, :n][yi == 1].sum(0)])
    G["U"] = d[:, n:].sum((0, 1))
    return {"loss": loss, "grads": G}


def pfn_fit(net, steps: int = 1000, batch: int = 16, lr: float = 1e-3, n_context=(16, 512), n_query: int = 64, clip: float = 1.0,
            seed: int = SEED, prior: dict | None = None) -> dict:
    """Pretrain: show the network fresh made-up tables, step after step, and nudge it to score their held-back rows well.

    🗣️ Plain: each step invents `batch` new tables from the prior, hides the outcomes of `n_query` patients in each, shows
    the network the rest with their outcomes, and asks it for the hidden ones. It never sees the same table twice, and it
    never sees a real one. This is the only training the network ever gets: on a real table it is used as it is.
    💻 Developer: per step: n = ⌊exp(U(ln n_context))⌋ context rows (log-uniform, one n per step), prior_tables(batch,
    n + n_query, d_max, seed from the step's generator, **prior), scale_columns on each table's own context, pfn_loss_grad;
    slopes × min(1, clip/‖g‖); Adam with a 5% linear warm-up, then a half cosine from lr to 0. Returns {'net', 'loss'
    (steps,)}; the net passed in is unchanged. Cost per step O(batch·blocks·((n + m)·n·H + (n + m)·H²)).
    🔬 Technical: stochastic minimisation of the prior-data negative log-likelihood ℓ(θ) = E_{φ∼p(φ), D∼p(D|φ)}[−log q_θ(y_q |
    x_q, D_c)] (Müller et al. 2022), whose minimiser over all functions is the posterior predictive p(y_q | x_q, D_c) under
    the prior. Not convex; no convergence guarantee; with finitely many steps and a small network the gap to that minimiser
    is measured, not assumed.

    Hand-derived: steps = 0 returns the starting weights unchanged; the same seed gives the same weights; 300 steps on
    one-column straight-line tables with a strong signal take the held-out loss well below the 0.693147 of a coin.
    """
    net = dict(net, p={k: v.copy() for k, v in net["p"].items()})
    names, state, rng = list(net["p"]), {}, np.random.default_rng(seed)
    params, warm, losses = [net["p"][k] for k in names], max(1, int(0.05 * steps)), []
    for i in range(int(steps)):
        n = int(np.exp(rng.uniform(np.log(n_context[0]), np.log(n_context[1]))))
        t = prior_tables(batch, n + n_query, net["d_max"], seed=int(rng.integers(2**31)), **(prior or {}))
        Zc, Zq = scale_columns(t["X"][:, :n], t["X"][:, n:])
        g = pfn_loss_grad(net, Zc, t["y"][:, :n], Zq, t["y"][:, n:])
        size = math.sqrt(sum(float(np.sum(np.square(a, dtype=float))) for a in g["grads"].values()))
        rate = lr * min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * i / steps))
        adam_step(params, [g["grads"][k] * min(1.0, clip / (size + 1e-12)) for k in names], state, rate)
        losses.append(g["loss"])
    return {"net": net, "loss": np.array(losses)}


def pfn_predict(net, X_train, y_train, X_test, orders: int = 1, seed: int = SEED, chunk: int = 2000) -> np.ndarray:
    """Each test patient's risk from a pretrained network, with the training table as its context: no fitting at all.

    🗣️ Plain: hand the network the table of past patients with their outcomes and the new patients' rows; it reads them
    and gives each new patient a chance of the outcome in one pass. Nothing is tuned or refitted. Because each column
    goes into its own slot, the same table with its columns in another order can give other risks, so the answer may be
    averaged over several random orders of the columns.
    💻 Developer: X_train (n, d), y_train (n,), X_test (m, d), d ≤ d_max; scale_columns on the training rows, pad to d_max
    with zero columns; for each of `orders` column orders (the first as given, the rest random from seed), one forward pass
    per `chunk` test rows; the log-odds are averaged over orders, then σ. Returns (m,) risks. O(orders·(m/chunk)·cost of
    one pass); memory O(heads·(n + chunk)·n).
    🔬 Technical: q(y = 1 | x, D) = σ(Σ_o z_o / O) for column permutations π_o, an ensemble over the network's
    non-invariance to the order of columns (TabPFN ensembles over such orders); exact in the test rows (each is read
    independently), so chunking changes nothing.

    Hand-derived: scoring rows [a, b] gives the same risks as scoring [a] and [b] separately; with orders = 1 it equals
    σ(pfn_forward(scale_columns(...))['z']); more than d_max columns raise ValueError.
    """
    Xtr, Xte, ytr = np.asarray(X_train, float), np.asarray(X_test, float), np.asarray(y_train, float)
    d, D = Xtr.shape[1], net["d_max"]
    if d > D:
        raise ValueError(f"the network takes at most {D} columns, not {d}")
    Zc, Zq = scale_columns(Xtr, Xte)
    rng, z = np.random.default_rng(seed), np.zeros(len(Xte))
    for o in range(int(orders)):
        cols = np.arange(d) if o == 0 else rng.permutation(d)
        pad = lambda A: np.concatenate([A[:, cols], np.zeros((len(A), D - d))], 1)
        C, Q = pad(Zc), pad(Zq)
        z += np.concatenate([pfn_forward(net, C[None], ytr[None], Q[None, i:i + chunk])["z"][0].astype(float)
                             for i in range(0, len(Q), chunk)]) if len(Q) else 0.0
    return _sig(z / int(orders))


def xgb_tune(X, y, settings, k: int = 5, rounds: int = 300, seed: int = SEED) -> dict:
    """Tuned boosting: try every setting on k-fold cross-validation, keep the setting and number of rounds with the lowest
    held-out log loss, and refit on every row.

    🗣️ Plain: boosting has dials (how deep each tree, how big each step, how much to hold back). To set them, the table is
    dealt into k piles with the same share of cases in each; for each setting the model is grown on all piles but one and
    marked on the one left out, round after round, k times over. The setting and the number of rounds that marked best on
    average are kept, and the model is grown once more on the whole table.
    💻 Developer: folds = evaluation.stratified_kfold_indices(y, k, seed); for each setting s (a dict of
    ensembles.xgb_fit keywords) and fold, xgb_fit(…, n_rounds=rounds, X_val, y_val, **s)['val_loss'], weighted by the
    fold's size and summed; the minimum of the (settings, rounds + 1) table picks (s*, r*) (first minimum); refit
    xgb_fit(X, y, n_rounds=r*, **s*). Returns {'model', 'setting', 'rounds', 'cv' (S, rounds + 1), 'best'}.
    O(S·k·rounds·depth·d·n log n).
    🔬 Technical: (s*, r*) = argmin_{s,r} (1/n) Σ_folds Σ_{i ∈ fold} ℓ(yᵢ, F^{(−fold)}_{s,r}(xᵢ)), the k-fold estimate of the
    log loss; the minimum is biased low as an estimate of the chosen model's own loss (it was picked as the lowest), so
    the chosen model is scored on new patients only.

    Hand-derived: with one setting the model is xgb_fit(X, y, n_rounds=r*, **setting) exactly, r* = argmin of its
    cross-validated curve, and 'best' is that curve's minimum; rounds = 0 gives the training share of cases as the risk.
    """
    from .ensembles import xgb_fit
    from .evaluation import stratified_kfold_indices
    X, y = np.asarray(X, float), np.asarray(y, float)
    folds = stratified_kfold_indices(y, k, seed=seed)
    cv = np.zeros((len(settings), int(rounds) + 1))
    for i, s in enumerate(settings):
        for tr, va in folds:
            cv[i] += xgb_fit(X[tr], y[tr], n_rounds=int(rounds), X_val=X[va], y_val=y[va], **s)["val_loss"] * len(va)
    cv /= len(y)
    i, r = np.unravel_index(int(np.argmin(cv)), cv.shape)
    return {"model": xgb_fit(X, y, n_rounds=int(r), **settings[i]), "setting": dict(settings[i]), "rounds": int(r), "cv": cv,
            "best": float(cv[i, r])}


def logistic_tune(X, y, penalties, X_test=None, k: int = 5, seed: int = SEED) -> dict:
    """Tuned logistic regression: try every ridge penalty on k-fold cross-validation, keep the one with the lowest
    held-out log loss, and refit on every row.

    🗣️ Plain: logistic regression adds up each measurement times a weight; a charge on large weights (the penalty) stops
    a few patients from pushing a weight too far. To set the charge, the table is dealt into k piles with the same share
    of cases in each, as for boosting; for each charge the weights are fitted on all piles but one and marked on the one
    left out, k times over. The charge that marked best on average is kept, and the weights are fitted once more on the
    whole table.
    💻 Developer: every fit standardises the columns on its own training rows (mean, population SD; a constant column
    keeps SD 1), then semisupervised.ridge_logistic(Z, y, λ). folds = evaluation.stratified_kfold_indices(y, k, seed), the
    folds xgb_tune uses for the same y, k and seed; cv[i] = (1/n)·Σ over rows of the log loss of each row under the fit
    made without its fold, for penalties[i]; λ* = penalties[argmin cv] (first minimum); refit on all rows. With one
    penalty no cross-validation is run ('cv' and 'best' are None). Returns {'beta' (intercept first), 'mu', 'sd',
    'penalty', 'cv', 'best'}, and 'risk' for X_test when it is given. O((S·k + 1) × Newton steps × (n·d² + d³)).
    🔬 Technical: β̂_λ = argmin Σᵢ[log(1 + e^{aᵢᵀβ}) − yᵢaᵢᵀβ] + (λ/2)‖β₁…‖², aᵢ = (1, zᵢ) on standardised rows, convex
    for each λ; λ* = argmin_λ (1/n) Σ_folds Σ_{i ∈ fold} ℓ(yᵢ, σ(aᵢᵀβ̂_λ^{(−fold)})). The minimum is biased low as an
    estimate of the chosen fit's loss (it was picked as the lowest), so the fit is scored on new patients only. With
    more than one penalty each outcome needs at least 2 rows, so that every training part holds both (ValueError).

    Hand-derived: X = (−1, 1, −1, 1), y = (0, 1, 0, 1), k = 2 unshuffled: each fold is fitted on x = (−1, 1), y = (0, 1)
    and scores the other two rows; penalty 1/(2 ln 3) gives slope ln 3 (ridge_logistic), held-out risks ¼ (well) and ¾
    (diseased) and cv ln(4/3) = 0.287682; penalty 2/(3 ln 2) gives slope ln 2, risks ⅓ and ⅔, cv ln(3/2) = 0.405465;
    the first is kept.
    """
    from .evaluation import stratified_kfold_indices
    from .semisupervised import ridge_logistic
    X, y, lams = np.asarray(X, float), np.asarray(y, float), [float(v) for v in penalties]

    def fit(A, b, lam):
        mu, sd = A.mean(0), A.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        return mu, sd, ridge_logistic((A - mu) / sd, b, lam)

    risk = lambda m, A: _sig(m[2][0] + ((A - m[0]) / m[1]) @ m[2][1:])
    cv = None
    if len(lams) > 1:
        if min(y.sum(), len(y) - y.sum()) < 2:
            raise ValueError("each outcome needs at least 2 rows to cross-validate the penalty")
        cv = np.zeros(len(lams))
        for i, lam in enumerate(lams):
            for tr, va in stratified_kfold_indices(y, k, seed=seed):
                q = np.clip(risk(fit(X[tr], y[tr], lam), X[va]), 1e-12, 1 - 1e-12)
                cv[i] -= np.sum(y[va] * np.log(q) + (1 - y[va]) * np.log(1 - q))
        cv /= len(y)
    i = 0 if cv is None else int(np.argmin(cv))
    m = fit(X, y, lams[i])
    out = {"beta": m[2], "mu": m[0], "sd": m[1], "penalty": lams[i], "cv": cv, "best": None if cv is None else float(cv[i])}
    if X_test is not None:
        out["risk"] = risk(m, np.asarray(X_test, float))
    return out
