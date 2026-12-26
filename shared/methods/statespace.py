"""shared.methods.statespace — state space models from scratch in NumPy (module 18, Transformers, 18.03.04): the fixed kind (S4, with
a diagonal state matrix), the selective kind (Mamba's S6) and, for comparison, causal attention, each inside a small forecaster.

Conventions. x is series × steps × channels (n, T, D), oldest step first, no missing values. Each channel has its own N state numbers.
The state matrix is diagonal, −alpha with alpha (D, N) > 0, and is made discrete by the zero-order hold. dt broadcasts to (n, T, D);
B and C broadcast to (n, T, D, N). When none of them has a step axis longer than 1 the model is time-invariant and equals a convolution.
A network is a dict: 'kind' ('fixed' | 'selective' | 'attention'), 'blocks', 'heads', 'position' and 'p', the weights. It gives one
output after every step, from that step and earlier ones only. The loss is a squared error averaged with weights w ≥ 0.

Not in the papers' form: S4's HiPPO matrix is replaced by its real diagonal stand-in, alpha_n = n + 1 (S4D-Real, Mamba's own default);
Mamba's short convolution before the scan is left out; the scan is a plain loop over steps, not the hardware-aware parallel one."""
from __future__ import annotations

import numpy as np

from .autoencoders import adam_step
from .convseq import _norm, _norm_back
from .selfattention import sinusoid

__all__ = ["ssm_discretise", "ssm_scan", "ssm_kernel", "seq_init", "seq_forward", "seq_steps", "seq_loss_grad", "seq_fit",
           "seq_stream", "seq_stored"]

SEED = 42
KINDS = ("fixed", "selective", "attention")


def _sig(a):
    return 1 / (1 + np.exp(-np.clip(a, -60, 60)))


def _silu(a):
    s = _sig(a)
    return a * s, s * (1 + a * (1 - s))


def _flat(a):
    return a.reshape(-1, a.shape[-1])


def _to(g, shape):
    """Add up a slope over the axes along which the array it belongs to was repeated."""
    ax = tuple(i for i, (a, b) in enumerate(zip(g.shape, shape)) if b == 1 and a != 1)
    return g.sum(ax, keepdims=True) if ax else g


def ssm_discretise(alpha, dt):
    """How much of the old state survives one step, and how much of the new reading gets in.

    🗣️ Plain: a leaking bucket. The longer the wait between two looks, the more has drained and the more of the new inflow it holds.
    💻 Developer: a = exp(−dt·alpha), b = (1 − a)/alpha; dt (...) and alpha (D, N) → two arrays (..., N), dt's last axis being D. O(size).
    🔬 Technical: the zero-order hold for h′ = −alpha·h + B·x with x held for a time dt: h ← a·h + b·B·x, exact when x is constant over
    the step. dt → 0 gives a = 1, b = 0 (reading ignored, state kept); dt → ∞ gives a = 0, b = 1/alpha (state replaced).

    Hand-derived: alpha 1, dt ln 2 → a ½, b ½; alpha 2, dt ln 2 → a ¼, b ⅜; dt 0 → 1 and 0.
    """
    gone = -np.expm1(-np.asarray(dt)[..., None] * alpha)                 # the share of the old state lost, exact for tiny dt
    return 1 - gone, gone / alpha


def _carry(a, v, start=None):
    """h_t = a_t·h_{t−1} + v_t for every step; a broadcasts to v (n, T, D, N)."""
    a, S = np.broadcast_to(a, v.shape), np.empty_like(v)
    h = np.zeros_like(v[:, 0]) if start is None else start
    for t in range(v.shape[1]):
        h = np.multiply(a[:, t], h, out=S[:, t])
        h += v[:, t]
    return S


def ssm_scan(x, alpha, B, C, dt, start=None):
    """Run the recurrence: carry a few numbers forward, update them at each step, read the output off them.

    🗣️ Plain: a nurse who keeps one small card per patient. At each new reading she fades what is on the card a little, writes some of the
    reading on, and answers from the card, never from the pages.
    💻 Developer: a, b = ssm_discretise(alpha, dt); for each t: h = a·h + b·B·x[:, t]; y[:, t] = Σ_N C·h. Returns (y (n, T, D), states
    (n, T, D, N)); start is the state before the first step (zeros). O(n·T·D·N) time; only the last state is needed to go on.
    🔬 Technical: h_t = exp(−dt_t alpha)·h_{t−1} + b_t B_t x_t, y_t = C_tᵀ h_t. Linear in x when dt, B, C do not depend on x; a selective
    model makes them functions of x_t, so the map is time-varying and no single convolution equals it.

    Hand-derived: alpha 1, B 1, C 1, dt ln 2, x = 8, 0, 4 → 4, 2, 3. With dt = ln 2, 0, ln 2 and x = 8, 99, 4 → 4, 4, 4: the 99 is ignored.
    """
    x = np.asarray(x)
    a, b = ssm_discretise(alpha, dt)
    S = _carry(a, b * (B * x[..., None]), start)
    return (S * C).sum(-1), S


def ssm_kernel(alpha, B, C, dt, length: int):
    """The fixed model as a convolution: the weight its output puts on a reading of each age.

    🗣️ Plain: how much a reading still counts one hour later, two hours later and so on, the same for every reading and every patient.
    💻 Developer: K[j] = Σ_N C·a^j·b·B for j = 0..length − 1, (length, D); alpha, B, C (D, N), dt (D,). y_t = Σ_j K[j]·x_{t−j} equals
    ssm_scan with the same constants. O(length·D·N).
    🔬 Technical: the impulse response (CB̄, CĀB̄, CĀ²B̄, …), a mixture of N decaying exponentials per channel. With C·B > 0 it falls
    with age; signs may differ, so it need not. Exists only for a time-invariant model.

    Hand-derived: alpha 1, B 1, C 1, dt ln 2 → ½, ¼, ⅛; on x = 8, 0, 4 the last output is 2 + 0 + 1 = 3.
    """
    a, b = ssm_discretise(alpha, dt)
    return (a[None] ** np.arange(length)[:, None, None] * b * B * C).sum(-1)


def _slopes(heads):
    return 2.0 ** (-8 * np.arange(1, heads + 1) / heads)


def seq_init(n_in: int, n_out: int, kind: str = "selective", hidden: int = 16, state: int = 8, rank: int = 2, blocks: int = 2, heads: int = 4,
             position: str = "recency", steps=(0.01, 1.0), seed: int = SEED, dtype=np.float32) -> dict:
    """A fresh small forecaster, before any learning; kind decides how it carries the past forward.

    🗣️ Plain: three machines built alike. One carries a card that fades at a fixed rate, one decides from each reading how much to fade and
    write, and one keeps every past reading and compares the newest with all of them.
    💻 Developer: p = E, e in; per block a norm m, c, then for the state space kinds, with D = 2·hidden: X, x and G, g (hidden, D), S (D, hidden),
    L log alpha (D, state), d (D,) and either B, C (D, state) ('fixed') or P (D, state), R (D, state), F (D, rank), J (rank, D)
    ('selective': B_t = x_t P, C_t = x_t R, dt_t = softplus(d + x_t F J)). 'attention': Q K V A (hidden, hidden), a second norm n, k, and a
    layer W, w, U of width 2·hidden. Last norm M, N; O, o out. steps: range of the first step lengths dt, log-uniform.
    🔬 Technical: alpha_n = n + 1 (S4D-Real), so first memories run from 1/(state·max dt) to 1/min dt steps. attention: position
    'recency' subtracts slope·age from each score, slopes 2^(−8i/heads) (ALiBi, Press et al. 2022); 'labels' adds sinusoids to the input.

    Hand-derived: n_in 1, n_out 1, hidden 2, state 3, rank 1, one block: in 4, block norm 4, X x G g 24, S 8, L 12, d 4, last norm 4, out 3,
    63 in all; 'fixed' adds B, C 24 → 87; 'selective' P, R, F, J 24 + 8 = 32 → 95. 'attention': 4 + 4 + 16 + 4 + 8 + 4 + 8 + 4 + 3 = 55.
    """
    if kind not in KINDS or position not in ("recency", "labels"):
        raise ValueError(f"kind must be one of {KINDS} and position 'recency' or 'labels'")
    rng, H, D = np.random.default_rng(seed), hidden, 2 * hidden

    def u(a, b, k=1.0):
        return (k * rng.uniform(-1, 1, (a, b)) * np.sqrt(6 / (a + b))).astype(dtype)
    one, zero = (lambda n: np.ones(n, dtype)), (lambda n: np.zeros(n, dtype))
    p = {"E": u(n_in, H), "e": zero(H)}
    for i in range(blocks):
        p |= {f"m{i}": one(H), f"c{i}": zero(H)}
        if kind == "attention":
            p |= {f"{q}{i}": u(H, H) for q in "QKVA"}
            p |= {f"n{i}": one(H), f"k{i}": zero(H), f"W{i}": u(H, D), f"w{i}": zero(D), f"U{i}": u(D, H)}
            continue
        first = np.exp(rng.uniform(*np.log(steps), D))
        p |= {f"X{i}": u(H, D), f"x{i}": zero(D), f"G{i}": u(H, D), f"g{i}": zero(D), f"S{i}": u(D, H),
              f"L{i}": np.log(np.tile(np.arange(1, state + 1.0), (D, 1))).astype(dtype), f"d{i}": np.log(np.expm1(first)).astype(dtype)}
        if kind == "fixed":
            p |= {f"B{i}": rng.normal(size=(D, state)).astype(dtype), f"C{i}": (rng.normal(size=(D, state)) / np.sqrt(state)).astype(dtype)}
        else:
            p |= {f"P{i}": u(D, state), f"R{i}": u(D, state), f"F{i}": u(D, rank), f"J{i}": u(rank, D)}
    p |= {"M": one(H), "N": zero(H), "O": u(H, n_out), "o": zero(n_out)}
    return {"kind": kind, "blocks": blocks, "heads": heads, "position": position, "p": p}


def _soft(a):
    return np.logaddexp(0, a).astype(a.dtype)


def _pieces(net, i, x):
    """alpha, B, C, dt of block i for inputs x (n, T, D), each ready to broadcast to (n, T, D, N)."""
    p, sel = net["p"], net["kind"] == "selective"
    raw = p[f"d{i}"] + (x @ p[f"F{i}"] @ p[f"J{i}"] if sel else 0)
    if not sel:
        return np.exp(p[f"L{i}"]), p[f"B{i}"][None, None], p[f"C{i}"][None, None], raw[None, None]
    return np.exp(p[f"L{i}"]), (x @ p[f"P{i}"])[:, :, None], (x @ p[f"R{i}"])[:, :, None], raw


def _split(a, k):
    return a.reshape(len(a), a.shape[1], k, -1).transpose(0, 2, 1, 3)


def _join(a):
    return a.transpose(0, 2, 1, 3).reshape(len(a), a.shape[2], -1)


def _shares(net, q, k, age):
    s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(q.shape[-1]).astype(q.dtype)
    if net["position"] == "recency":
        s = s - (_slopes(net["heads"])[:, None, None] * age).astype(q.dtype)
    s = np.where(age < 0, -np.inf, s).astype(q.dtype)
    s = np.exp(s - s.max(-1, keepdims=True))
    return s / s.sum(-1, keepdims=True)


def _enter(net, X, at=0):
    h = X @ net["p"]["E"] + net["p"]["e"]
    if net["kind"] == "attention" and net["position"] == "labels":
        h = h + sinusoid(at + X.shape[1], h.shape[-1])[at:].astype(h.dtype)
    return h


def seq_forward(net, X, keep: bool = False):
    """Run the forecaster over whole series: one output after every step.

    🗣️ Plain: read the chart from the first hour to the last and write down, at each hour, what to expect next. No later hour is ever used.
    💻 Developer: X (n, T, n_in) → (n, T, n_out). State space block: u = norm(h); x = silu(u X + x₀); y = ssm_scan(x, …);
    h += (y · silu(u G + g)) S. Attention block: h += softmax(q kᵀ/√d_k, earlier steps only) v A on norm(h); h += relu(norm(h) W + w) U.
    State space: O(n·T·(D·N + H·D)) time and, here, O(n·T·D·N) memory; attention O(n·(T²·H + T·H²)) and O(n·heads·T²).
    🔬 Technical: Algorithm 1 ('fixed') and Algorithm 2 ('selective') of Gu and Dao (2024) in one block, differing only in whether
    (dt, B, C) are parameters or functions of x_t. All three kinds are causal: ∂y_t/∂X_s = 0 for s > t.

    Hand-derived: with every S (or A and U) at 0 the blocks add nothing: y_t = norm(X_t E + e) O + o; for hidden 2 that norm is (±1, ∓1).
    """
    p, h, runs = net["p"], _enter(net, X), []
    for i in range(net["blocks"]):
        u, cu = _norm(h, p[f"m{i}"], p[f"c{i}"])
        if net["kind"] == "attention":
            q, k, v = (_split(u @ p[f"{c}{i}"], net["heads"]) for c in "QKV")
            t = np.arange(X.shape[1])
            a = _shares(net, q, k, t[:, None] - t)
            r = _join(a @ v)
            h = h + r @ p[f"A{i}"]
            s, cs = _norm(h, p[f"n{i}"], p[f"k{i}"])
            g = np.maximum(s @ p[f"W{i}"] + p[f"w{i}"], 0)
            h = h + g @ p[f"U{i}"]
            run = (u, cu, q, k, v, a, r, s, cs, g)
        else:
            x, dx = _silu(u @ p[f"X{i}"] + p[f"x{i}"])
            gate, dg = _silu(u @ p[f"G{i}"] + p[f"g{i}"])
            alpha, B, C, raw = _pieces(net, i, x)
            a, b = ssm_discretise(alpha, _soft(raw))
            into = B * x[..., None]
            S = _carry(a, b * into)
            y = (S * C).sum(-1)
            h = h + (y * gate) @ p[f"S{i}"]
            run = (u, cu, x, dx, gate, dg, alpha, B, C, raw, y, S, a, b, into)
        if keep:
            runs.append(run)
    last, cl = _norm(h, p["M"], p["N"])
    Y = last @ p["O"] + p["o"]
    return (Y, runs, last, cl) if keep else Y


def seq_steps(net, X) -> list:
    """The step length the state space blocks used at every reading: near 0 keeps the card, large rewrites it.

    🗣️ Plain: how firmly the machine decided to write each reading down. A step near nothing means "ignore this one".
    💻 Developer: a list with one (n, T, D) array per block, dt = softplus(raw); a 'fixed' network returns the same row at every step.
    🔬 Technical: dt_t sets the forgetting exp(−dt_t alpha): the memory of state n is 1/(dt·alpha_n) steps. A description of the
    arithmetic, not of why an output was given.

    Hand-derived: 'fixed' with d = ln(e − 1) everywhere: every dt is ln(1 + e − 1) = 1.
    """
    if net["kind"] == "attention":
        raise ValueError("attention has no step lengths")
    return [np.broadcast_to(_soft(r[9]), r[2].shape) for r in seq_forward(net, X, keep=True)[1]]


def _mix_back(net, i, dh, run, G):
    """One state space block: from the slope in its output to the slope in its input, filling G."""
    p = net["p"]
    u, cu, x, dx, gate, dg, alpha, B, C, raw, y, S, a, b, into = run
    out = y * gate
    G[f"S{i}"] = _flat(out).T @ _flat(dh)
    dout = dh @ p[f"S{i}"].T
    dgate, dy = dout * y * dg, dout * gate
    lam = dy[..., None] * C
    af = np.broadcast_to(a, S.shape)
    for t in range(S.shape[1] - 2, -1, -1):                              # the slope in each state, newest first
        lam[:, t] += af[:, t + 1] * lam[:, t + 1]
    la = np.zeros_like(S)                                                # slope in a
    np.multiply(lam[:, 1:], S[:, :-1], out=la[:, 1:])
    la *= alpha
    lb = lam * b                                                         # slope in B·x
    dts = _soft(raw)[..., None]
    both = (lam * into - la) * a                                         # d(b)/d(dt) = a, d(a)/d(dt) = −alpha·a
    ddt = both.sum(-1)
    G[f"L{i}"] = (both * dts - lb * into).sum((0, 1))                    # in log alpha: dt·(the same) − b·(slope in b)
    dB, dC = _to(lb * x[..., None], B.shape), _to(dy[..., None] * S, C.shape)
    draw = _to(ddt, raw.shape) * _sig(raw)
    dxx = (lb * B).sum(-1)
    if net["kind"] == "fixed":
        G[f"B{i}"], G[f"C{i}"], G[f"d{i}"] = dB[0, 0], dC[0, 0], draw[0, 0]
    else:
        G[f"d{i}"] = draw.sum((0, 1))
        G[f"P{i}"], G[f"R{i}"] = _flat(x).T @ _flat(dB[:, :, 0]), _flat(x).T @ _flat(dC[:, :, 0])
        low = draw @ p[f"J{i}"].T
        G[f"F{i}"], G[f"J{i}"] = _flat(x).T @ _flat(low), _flat(x @ p[f"F{i}"]).T @ _flat(draw)
        dxx = dxx + dB[:, :, 0] @ p[f"P{i}"].T + dC[:, :, 0] @ p[f"R{i}"].T + low @ p[f"F{i}"].T
    dx = dxx * dx
    G[f"X{i}"], G[f"x{i}"] = _flat(u).T @ _flat(dx), dx.sum((0, 1))
    G[f"G{i}"], G[f"g{i}"] = _flat(u).T @ _flat(dgate), dgate.sum((0, 1))
    back, G[f"m{i}"], G[f"c{i}"] = _norm_back(dx @ p[f"X{i}"].T + dgate @ p[f"G{i}"].T, p[f"m{i}"], cu)
    return dh + back


def _attend_back(net, i, dh, run, G):
    p, (u, cu, q, k, v, a, r, s, cs, g) = net["p"], run
    G[f"U{i}"] = _flat(g).T @ _flat(dh)
    d = (dh @ p[f"U{i}"].T) * (g > 0)
    G[f"W{i}"], G[f"w{i}"] = _flat(s).T @ _flat(d), d.sum((0, 1))
    back, G[f"n{i}"], G[f"k{i}"] = _norm_back(d @ p[f"W{i}"].T, p[f"n{i}"], cs)
    dh = dh + back
    G[f"A{i}"] = _flat(r).T @ _flat(dh)
    dr = _split(dh @ p[f"A{i}"].T, net["heads"])
    da = dr @ v.transpose(0, 1, 3, 2)
    ds = a * (da - (a * da).sum(-1, keepdims=True)) / np.sqrt(q.shape[-1]).astype(q.dtype)
    back = 0
    for c, d in zip("QKV", (ds @ k, ds.transpose(0, 1, 3, 2) @ q, a.transpose(0, 1, 3, 2) @ dr)):
        d = _join(d)
        G[f"{c}{i}"] = _flat(u).T @ _flat(d)
        back = back + d @ p[f"{c}{i}"].T
    back, G[f"m{i}"], G[f"c{i}"] = _norm_back(back, p[f"m{i}"], cu)
    return dh + back


def seq_loss_grad(net, X, Y, w) -> dict:
    """The forecaster's weighted squared error and its slope in every weight.

    🗣️ Plain: how wrong the forecasts are, and which way to nudge each weight to make them less wrong. Hours with no recorded answer
    count for nothing.
    💻 Developer: loss = Σ w (Ŷ − Y)² / Σ w; Y and w (n, T, n_out). Returns {'loss', 'grads' (keys of p)}. About three forward passes, and
    every state is kept: O(n·T·D·N) memory (Mamba recomputes the states instead).
    🔬 Technical: reverse-mode differentiation. The slope in the state obeys λ_t = C_t ∂L/∂y_t + a_{t+1} λ_{t+1}, 0 < a < 1, so it fades
    with distance unless dt is near 0.

    Hand-derived: with O = 0, o = 0 and target 1 everywhere, loss 1 and slope in each o_j −2/n_out.
    """
    p, G = net["p"], {}
    Yh, runs, last, cl = seq_forward(net, X, keep=True)
    e, tot = Yh - Y, w.sum()
    d = 2 * w * e / tot
    G["O"], G["o"] = _flat(last).T @ _flat(d), d.sum((0, 1))
    dh, G["M"], G["N"] = _norm_back(d @ p["O"].T, p["M"], cl)
    for i in range(net["blocks"] - 1, -1, -1):
        dh = (_attend_back if net["kind"] == "attention" else _mix_back)(net, i, dh, runs[i], G)
    G["E"], G["e"] = _flat(X).T @ _flat(dh), dh.sum((0, 1))
    return {"loss": float((w * e * e).sum() / tot), "grads": G}


def seq_fit(net, X, Y, w, X_val, Y_val, w_val, epochs: int = 30, batch: int = 16, lr: float = 0.003, clip: float = 1.0, seed: int = SEED) -> dict:
    """Train a forecaster by mini-batches with Adam, keeping the epoch that did best on held-back series.

    🗣️ Plain: show it a few patients at a time, nudge the weights to shrink the error, go through everyone again and again, and keep the
    version that did best on patients held back for checking.
    💻 Developer: per epoch a permutation from default_rng(seed); per batch slopes × min(1, clip/‖g‖), then adam_step(lr), lr falling along
    a half cosine from lr to 0. Returns {'net', 'val' (epochs + 1,), 'best'}; the net passed in is left as it was.
    🔬 Technical: not convex; no convergence guarantee. The kept epoch is chosen on the held-back loss, which is therefore optimistic.

    Hand-derived: epochs = 0 returns the starting weights, best 0 and one held-back loss. Asked for the last flagged value in noise, a
    selective network reaches a held-back error below 0.1 on standard normal values, where guessing the mean scores about 1.
    """
    net = dict(net, p={k: v.copy() for k, v in net["p"].items()})
    names, state, rng = list(net["p"]), {}, np.random.default_rng(seed)
    params, total, i = [net["p"][k] for k in names], epochs * int(np.ceil(len(X) / batch)), 0

    def held():
        s = sum(float((w_val[j:j + 100] * (seq_forward(net, X_val[j:j + 100]) - Y_val[j:j + 100]) ** 2).sum()) for j in range(0, len(X_val), 100))
        return s / float(w_val.sum())
    val, best, kept = [held()], 0, {k: v.copy() for k, v in net["p"].items()}
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X))
        for j in range(0, len(X), batch):
            idx = order[j:j + batch]
            g = seq_loss_grad(net, X[idx], Y[idx], w[idx])["grads"]
            size = np.sqrt(sum(float((a * a).sum()) for a in g.values()))
            adam_step(params, [g[k] * min(1.0, clip / (size + 1e-12)) for k in names], state, 0.5 * lr * (1 + np.cos(np.pi * i / total)))
            i += 1
        val.append(held())
        if val[-1] < val[best]:
            best, kept = epoch, {k: v.copy() for k, v in net["p"].items()}
    return {"net": dict(net, p=kept), "val": np.array(val), "best": best}


def seq_stream(net, x, state=None, window: int | None = None):
    """Take in one new step for every series and give the output, without re-running the past.

    🗣️ Plain: the live version. The state space machines update their card and throw the reading away; attention adds the reading to a pile and
    goes through the whole pile again.
    💻 Developer: x (n, n_in) → (Y (n, n_out), state); state None starts a new series. State space: one (n, D, N) array per block, O(n·(D·N +
    H·D)) per step at any length. Attention: every past key and value per block, O(n·t·H) per step and in memory; window keeps the newest
    `window` of them only.
    🔬 Technical: equal to seq_forward at every step up to rounding (attention: when window ≥ t). Passing the state of one series into
    another carries the first series' past into the second's output.

    Hand-derived: fed one step at a time, each kind gives seq_forward's outputs; a state space state has blocks·D·N numbers per series.
    """
    p = net["p"]
    state = {"t": 0, "h": [None] * net["blocks"]} if state is None else state
    t, new = state["t"], []
    h = _enter(net, x[:, None], t)
    for i in range(net["blocks"]):
        u, _ = _norm(h, p[f"m{i}"], p[f"c{i}"])
        if net["kind"] == "attention":
            q, k, v = (_split(u @ p[f"{c}{i}"], net["heads"]) for c in "QKV")
            if state["h"][i] is not None:
                k, v = (np.concatenate([old, z], 2) for old, z in zip(state["h"][i], (k, v)))
            if window:
                k, v = k[:, :, -window:], v[:, :, -window:]
            h = h + _join(_shares(net, q, k, np.arange(k.shape[2])[::-1][None]) @ v) @ p[f"A{i}"]
            s, _ = _norm(h, p[f"n{i}"], p[f"k{i}"])
            h = h + np.maximum(s @ p[f"W{i}"] + p[f"w{i}"], 0) @ p[f"U{i}"]
            new.append((k, v))
        else:
            z, _ = _silu(u @ p[f"X{i}"] + p[f"x{i}"])
            alpha, B, C, raw = _pieces(net, i, z)
            y, S = ssm_scan(z, alpha, B, C, _soft(raw), state["h"][i])
            h = h + (y * _silu(u @ p[f"G{i}"] + p[f"g{i}"])[0]) @ p[f"S{i}"]
            new.append(S[:, -1])
    last, _ = _norm(h[:, 0], p["M"], p["N"])
    return last @ p["O"] + p["o"], {"t": t + 1, "h": new}


def seq_stored(net, t: int) -> int:
    """How many numbers per series the live version must keep after t steps.

    🗣️ Plain: the size of the card, or of the pile.
    💻 Developer: state space: blocks·D·N, whatever t is; attention: 2·blocks·hidden·t (a key and a value per past step and block). O(1).
    🔬 Technical: a fixed state bounds what can be remembered; attention's store grows without limit unless a window cuts it.

    Hand-derived: hidden 2, state 3, 1 block: 4·3 = 12 at any t; attention, hidden 2, 1 block, t = 10: 2·2·10 = 40.
    """
    H = net["p"]["E"].shape[1]
    return 2 * net["blocks"] * H * t if net["kind"] == "attention" else net["blocks"] * net["p"]["L0"].size
