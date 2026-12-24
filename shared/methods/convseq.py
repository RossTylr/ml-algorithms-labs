"""shared.methods.convseq — forecasting a sequence from its past, from scratch in NumPy (module 17, RNNs & Sequences,
17.03.01): causal dilated convolutions stacked with WaveNet's gate (van den Oord et al. 2016) or a ReLU (the temporal
convolutional network, Bai et al. 2018), the same stack run one reading at a time with its past sums kept, and the two
rivals in Zeng et al. (2022): DLinear and a small transformer encoder.

Conventions. X is series × steps × channels (n, T, C), oldest step first, no missing values. A forecaster is a dict of
settings plus 'p', a dict of weight arrays. It makes direct forecasts: all horizons come out at once, as (n, T, out) from
the convolutions (one forecast after every step, each using that step and earlier ones only) and (n, out) from the
transformer, which reads one fixed window per forecast. The loss is a squared error averaged with weights w ≥ 0, so
missing targets carry w = 0.

Not in the originals' form: WaveNet's softmax over 256 sound levels is replaced by a linear read-out of the forecast, its
two 1×1 output layers by one, and the ReLU stack has one convolution per layer, no weight norm and no dropout."""
from __future__ import annotations

import numpy as np

from .autoencoders import adam_step

__all__ = ["receptive_field", "causal_conv", "tcn_init", "tcn_forward", "tcn_loss_grad", "tcn_input_slope", "tcn_last",
           "tcn_stream", "dlinear_fit", "dlinear_predict", "transformer_init", "transformer_forward", "transformer_loss_grad",
           "forecaster_fit"]

SEED = 42


def _sig(a):
    return 1 / (1 + np.exp(-np.clip(a, -60, 60)))


def receptive_field(dilations, kernel: int = 2) -> int:
    """How many steps, counting the current one, can reach the output of a stack of causal convolutions.

    🗣️ Plain: how far back the stack can see. Each layer lets it look further by its own spacing, so spacings that double
    reach a long way with few layers.
    💻 Developer: 1 + (kernel − 1)·Σ dilations. O(layers).
    🔬 Technical: with kernel k and dilations d_l the output at t depends on x_{t−R+1..t}, R = 1 + (k − 1) Σ d_l. For
    d_l = 2^l, l = 0..L−1, R = 1 + (k − 1)(2^L − 1), exponential in L; with every d_l = 1 it is 1 + (k − 1)L.

    Hand-derived: kernel 2: dilations 1, 2, 4 → 1 + 7 = 8; 1, 1, 1 → 4. Kernel 3, dilations 1, 2 → 1 + 2·3 = 7.
    """
    return 1 + (kernel - 1) * int(sum(dilations))


def causal_conv(X, W, b=0.0, dilation: int = 1) -> np.ndarray:
    """One causal dilated convolution: every output is a weighted sum of the current step and evenly spaced earlier ones.

    🗣️ Plain: at each hour, take this hour's reading and the one `dilation` hours before it, weigh them and add. The
    weights are the same at every hour, and no later hour is ever used.
    💻 Developer: Y[:, t] = Σ_j X[:, t − j·dilation] @ W[j] + b, with 0 before the start. W (kernel, C, G) → Y (n, T, G).
    O(n·T·kernel·C·G).
    🔬 Technical: y_t = Σ_{j=0}^{k−1} W_jᵀ x_{t−jd} + b; causal, since ∂y_t/∂x_s = 0 for s > t, and shift-equivariant away
    from the zero-padded start.

    Hand-derived: X = 1, 2, 3, 4, W = (1, 10): dilation 1 → 1, 12, 23, 34; dilation 2 → 1, 2, 13, 24.
    """
    Y = X @ W[0] + b
    for j in range(1, len(W)):
        s = j * dilation
        if s < X.shape[1]:
            Y[:, s:] += X[:, :-s] @ W[j]
    return Y


def _conv_back(X, W, dY, d):
    """Slopes of the loss in W, b and X, from the slope in Y."""
    dW, dX = np.zeros_like(W), dY @ W[0].T
    flat = lambda A: A.reshape(-1, A.shape[-1])
    dW[0] = flat(X).T @ flat(dY)
    for j in range(1, len(W)):
        s = j * d
        if s < X.shape[1]:
            dW[j] = flat(X[:, :-s]).T @ flat(dY[:, s:])
            dX[:, :-s] += dY[:, s:] @ W[j].T
    return dW, dY.sum((0, 1)), dX


def tcn_init(n_in: int, n_out: int, hidden: int = 16, dilations=(1, 2, 4, 8), kernel: int = 2, gate: bool = True,
             seed: int = SEED, dtype=float) -> dict:
    """A fresh stack of causal dilated convolutions, before any learning.

    🗣️ Plain: choose how many layers to stack and how far apart each looks, then fill the weights with small random numbers.
    The spacing changes what the stack can see and not how many weights it has.
    💻 Developer: p = A (n_in, H), a; per layer l: W{l} (kernel, H, 2H if gate else H), b{l}, S{l} (H, H) to the skip sum
    and, except in the last layer, R{l} (H, H) to the next layer; s (H,), O (H, n_out), o. Uniform ±√(6/(in + out)), b = 0.
    🔬 Technical: Glorot-uniform starts, fan-in counted over the kernel. The number of weights does not depend on the
    dilations, so stacks of equal depth differ only in their field.

    Hand-derived: n_in 1, n_out 1, hidden 2, two layers, kernel 2, gate: 4 for A and a; 2·(2·2·4 + 4) = 40 for W and b;
    2·4 = 8 for S; 4 for R0; 2 for s; 3 for O and o: 61 weights. Without the gate the 40 is 20, so 41.
    """
    rng, H, L = np.random.default_rng(seed), hidden, len(dilations)

    def u(fan, *shape):
        return (rng.uniform(-1, 1, shape) * np.sqrt(6 / fan)).astype(dtype)
    G = 2 * H if gate else H
    p = {"A": u(n_in + H, n_in, H), "a": np.zeros(H, dtype)}
    for i in range(L):
        p |= {f"W{i}": u(kernel * H + H, kernel, H, G), f"b{i}": np.zeros(G, dtype), f"S{i}": u(2 * H, H, H)}
        if i < L - 1:
            p[f"R{i}"] = u(2 * H, H, H)
    p |= {"s": np.zeros(H, dtype), "O": u(H + n_out, H, n_out), "o": np.zeros(n_out, dtype)}
    return {"kind": "tcn", "dilations": tuple(dilations), "kernel": kernel, "gate": gate, "p": p}


def _squash(z, gate):
    if not gate:
        return np.maximum(z, 0), None
    H = z.shape[-1] // 2
    f, g = np.tanh(z[..., :H]), _sig(z[..., H:])
    return f * g, (f, g)


def tcn_forward(net, X, keep: bool = False):
    """Run the stack over whole series: one forecast after every step.

    🗣️ Plain: each layer looks at two moments of the layer below, further and further apart, and passes on what it found.
    Every layer also hands a note straight to the end, where the notes are added up and turned into the forecast.
    💻 Developer: h = X A + a; per layer z = causal_conv(h, W, b, d), g = tanh(z₁)·σ(z₂) (gate) or relu(z);
    skip += g S; h += g R; Y = relu(skip + s) O + o, (n, T, n_out). keep=True also returns what the slopes need.
    O(n·T·L·kernel·H²) time; O(n·T·L·H) memory with keep, O(n·T·H) without.
    🔬 Technical: g_l = tanh(W_{f,l} ∗_d h_l) ⊙ σ(W_{g,l} ∗_d h_l), h_{l+1} = h_l + R_lᵀ g_l, y = Oᵀ relu(Σ_l S_lᵀ g_l + s) + o.
    y_t is a function of x_{t−R+1..t} only (receptive_field); before step R the missing past is read as h = 0.

    Hand-derived: ReLU stack, one channel, every matrix 1, biases 0, dilations 1, 2: x = 1, 0, 0, 0 gives h₀ = 1,0,0,0;
    g₀ = 1,1,0,0; h₁ = 2,1,0,0; g₁ = 2,1,2,1; y = g₀ + g₁ = 3, 2, 2, 1. A 1 four steps back still reaches y; five back cannot.
    """
    p, L = net["p"], len(net["dilations"])
    h, skip, runs = X @ p["A"] + p["a"], p["s"], []
    for i, d in enumerate(net["dilations"]):
        g, parts = _squash(causal_conv(h, p[f"W{i}"], p[f"b{i}"], d), net["gate"])
        if keep:
            runs.append((h, g, parts))
        skip = skip + g @ p[f"S{i}"]
        if i < L - 1:
            h = h + g @ p[f"R{i}"]
    Y = np.maximum(skip, 0) @ p["O"] + p["o"]
    return (Y, runs, skip) if keep else Y


def _tcn_back(net, X, runs, skip, dY):
    """From the slope of the loss in Y: the slope in every weight, and in X."""
    p, L, G = net["p"], len(net["dilations"]), {}
    flat = lambda A: A.reshape(-1, A.shape[-1])
    G["O"], G["o"] = flat(np.maximum(skip, 0)).T @ flat(dY), dY.sum((0, 1))
    ds = (dY @ p["O"].T) * (skip > 0)
    G["s"], dh = ds.sum((0, 1)), 0.0
    for i in range(L - 1, -1, -1):
        h, g, parts = runs[i]
        G[f"S{i}"], dg = flat(g).T @ flat(ds), ds @ p[f"S{i}"].T
        if i < L - 1:
            G[f"R{i}"] = flat(g).T @ flat(dh)
            dg = dg + dh @ p[f"R{i}"].T
        if parts is None:
            dz = dg * (g > 0)
        else:
            f, q = parts
            dz = np.concatenate([dg * q * (1 - f * f), dg * f * q * (1 - q)], -1)
        G[f"W{i}"], G[f"b{i}"], back = _conv_back(h, p[f"W{i}"], dz, net["dilations"][i])
        dh = dh + back
    G["A"], G["a"] = flat(X).T @ flat(dh), dh.sum((0, 1))
    return G, dh @ p["A"].T


def tcn_loss_grad(net, X, Y, w) -> dict:
    """The stack's weighted squared error and its slope in every weight.

    🗣️ Plain: how wrong the forecasts are, and which way to nudge each weight to make them less wrong. Hours with no recorded
    answer count for nothing.
    💻 Developer: loss = Σ w (Ŷ − Y)² / Σ w; w (n, T, n_out). Returns {'loss', 'grads' (keys of p)}. About three forward passes.
    🔬 Technical: reverse-mode differentiation of L = Σ w e² / Σ w. The slope reaches step t − s through at most L gated
    layers rather than s recurrent steps.

    Hand-derived: the stack in tcn_forward with x = 1, 0, 0, 0, target 0, weight on the last step only: y = 1, loss 1,
    slope in o 2·1 = 2, in O 2·relu(skip) = 2.
    """
    Yh, runs, skip = tcn_forward(net, X, keep=True)
    e, tot = Yh - Y, w.sum()
    return {"loss": float((w * e * e).sum() / tot), "grads": _tcn_back(net, X, runs, skip, 2 * w * e / tot)[0]}


def tcn_input_slope(net, X, t: int, out: int) -> np.ndarray:
    """How much one forecast would move for a small change in each earlier reading.

    🗣️ Plain: nudge one past reading and see how far the forecast shifts. Readings beyond the stack's reach shift it by
    exactly nothing.
    💻 Developer: ∂Y[i, t, out]/∂X[i, s, c], shape (n, T, C), from one backward pass.
    🔬 Technical: zero for s > t and s ≤ t − R exactly. Inside the field it is a local slope and may be tiny: the field a
    trained stack uses can be much shorter than R (Luo et al. 2016).

    Hand-derived: the stack in tcn_forward at t = 4 (index 3), all x > 0: slopes 1, 2, 2, 3 for the oldest to the newest.
    """
    Yh, runs, skip = tcn_forward(net, X, keep=True)
    dY = np.zeros_like(Yh)
    dY[:, t, out] = 1
    return _tcn_back(net, X, runs, skip, dY)[1]


def tcn_last(net, X) -> np.ndarray:
    """The newest step's forecast alone, from a window, computing only the sums it needs.

    🗣️ Plain: work backwards from the one forecast wanted, list which earlier sums feed it, and do those and no others.
    💻 Developer: X (n, T, C) → (n, n_out), equal to tcn_forward(net, X)[:, -1]. Layer l is computed at a set of steps:
    {T − 1} for the last layer, and for each layer below, that set plus its copies moved back by j·d of the layer above.
    With k = 2 and dilations 1, 2, .., 2^(L−1) that is 2^L − 1 = R − 1 layer sums of O(H²) per series; tcn_forward does L·T.
    🔬 Technical: the forward pass restricted to the ancestors of ŷ_{T−1} in the dependency graph. Steps before the window
    are read as h = 0, as in tcn_forward.

    Hand-derived: the stack in tcn_forward on x = 1, 0, 0, 0 gives 1 (the last of 3, 2, 2, 1), from 1 sum in the second
    layer and 2 in the first.
    """
    p, D, k = net["p"], net["dilations"], net["kernel"]
    at, need = {X.shape[1] - 1}, []
    for d in reversed(D):
        need.insert(0, sorted(at))
        at = at | {t - j * d for t in at for j in range(1, k) if t >= j * d}
    at = sorted(at)
    h, skip = X[:, at] @ p["A"] + p["a"], p["s"]
    for i, (d, to) in enumerate(zip(D, need)):
        pos = {t: m for m, t in enumerate(at)}
        h0 = h[:, [pos[t] for t in to]]
        z = h0 @ p[f"W{i}"][0] + p[f"b{i}"]
        for j in range(1, k):
            ok = [m for m, t in enumerate(to) if t >= j * d]
            z[:, ok] += h[:, [pos[to[m] - j * d] for m in ok]] @ p[f"W{i}"][j]
        g, _ = _squash(z, net["gate"])
        skip = skip + g[:, -1] @ p[f"S{i}"]
        if i < len(D) - 1:
            h = h0 + g @ p[f"R{i}"]
        at = to
    return np.maximum(skip, 0) @ p["O"] + p["o"]


def tcn_stream(net, x, state=None):
    """Take in one new step for every series and give the forecast, without re-reading the past.

    🗣️ Plain: keep each layer's recent results on a short list. When a new reading arrives, each layer looks up the one old
    result it needs, does one sum, and crosses the oldest result off its list.
    💻 Developer: x (n, C) → (Y (n, n_out), state); state = one ring buffer of (kernel − 1)·d past h's per layer, zeros at
    the start, updated in place. O(n·L·kernel·H²) time per step and O(n·(R − 1)·H) memory. Re-reading
    the window for the same forecast (tcn_last) takes R − 1 layer sums instead of L when k = 2 and the dilations double.
    🔬 Technical: the cached dilated queues of Paine et al. (2016). Equal to tcn_forward at every step, up to rounding.

    Hand-derived: fed 1, 0, 0, 0 one at a time, the stack in tcn_forward gives 3, 2, 2, 1; its lists hold 1 and 2 numbers.
    """
    p, L, k = net["p"], len(net["dilations"]), net["kernel"]
    h, skip = x @ p["A"] + p["a"], p["s"]
    if state is None:
        state = {"t": 0, "h": [np.zeros(((k - 1) * d, *h.shape), h.dtype) for d in net["dilations"]]}
    t = state["t"]
    for i, d in enumerate(net["dilations"]):
        ring, W = state["h"][i], p[f"W{i}"]
        z = h @ W[0] + p[f"b{i}"]
        for j in range(1, k):
            z = z + ring[(t - j * d) % len(ring)] @ W[j]
        ring[t % len(ring)] = h
        g, _ = _squash(z, net["gate"])
        skip = skip + g @ p[f"S{i}"]
        if i < L - 1:
            h = h + g @ p[f"R{i}"]
    state["t"] = t + 1
    return np.maximum(skip, 0) @ p["O"] + p["o"], state


def _trend(L, k):
    """The L × L matrix of a centred moving average over k steps, the ends repeated."""
    M, half = np.zeros((L, L)), (k - 1) // 2
    for i in range(L):
        for j in range(i - half, i - half + k):
            M[i, min(max(j, 0), L - 1)] += 1 / k
    return M


def dlinear_fit(X, Y, w=None, kernel: int = 25) -> dict:
    """DLinear: split the past into a smooth trend and the rest, and forecast with one weighted sum of each.

    🗣️ Plain: draw a smooth line through the recent readings, note how far each reading sits from it, and forecast by
    weighing the points of the line and the distances. The weights come straight from past patients, with no layers.
    💻 Developer: X (n, L), Y (n, out), rows with w = 0 left out of that column's fit. Trend = moving average of `kernel`
    steps, ends repeated; least squares on [trend, rest, 1] (smallest weights, as the columns are dependent). Returns
    {'kernel', 'W' (2L + 1, out)}. O(n·L²·out).
    🔬 Technical: Zeng et al. (2022): ŷ = W_t M x + W_s (I − M) x + b. As W_t = W_s = W gives W x, and the sum is linear in x,
    DLinear spans exactly the maps of one linear layer: the two have the same least-squares fit. The paper trained both by
    gradient steps, where the split can change the result. One set of weights serves every channel.

    Hand-derived: windows of 3 with targets y = 2x₃ − x₂ (1, 2, 3 → 4; 0, 0, 1 → 2) are fitted exactly, for any kernel.
    """
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    M = _trend(X.shape[1], kernel)
    Z = np.c_[X @ M.T, X - X @ M.T, np.ones(len(X))]
    w = np.ones_like(Y) if w is None else np.asarray(w, float)
    W = np.empty((Z.shape[1], Y.shape[1]))
    for j in range(Y.shape[1]):
        ok = w[:, j] > 0
        W[:, j] = np.linalg.pinv(Z[ok].T @ Z[ok], rcond=1e-10, hermitian=True) @ (Z[ok].T @ Y[ok, j])
    return {"kind": "dlinear", "kernel": kernel, "W": W}


def dlinear_predict(net, X) -> np.ndarray:
    """Forecasts from a fitted DLinear.

    🗣️ Plain: split the recent readings into line and distances, weigh them, add up.
    💻 Developer: X (n, L) → (n, out). O(n·L·(L + out)).
    🔬 Technical: ŷ = W_t M x + W_s (I − M) x + b.

    Hand-derived: fitted to y = 2x₃ − x₂, the series 10, 20, 30 gives 40.
    """
    X = np.asarray(X, float)
    T = X @ _trend(X.shape[1], net["kernel"]).T
    return np.c_[T, X - T, np.ones(len(X))] @ net["W"]


def transformer_init(n_in: int, n_out: int, length: int, hidden: int = 16, heads: int = 2, blocks: int = 1,
                     seed: int = SEED, dtype=float) -> dict:
    """A fresh small transformer encoder that forecasts from a fixed window.

    🗣️ Plain: a reader that looks at all the readings at once and decides for itself which to compare with which. Each place
    in the window gets its own label, since otherwise the reader could not tell old from new.
    💻 Developer: p = E (n_in, H), P (length, H) learned positions; per block norms m{b}, c{b} and n{b}, k{b}, Q/K/V/A{b} (H, H),
    F{b} (H, 2H), f{b}, D{b} (2H, H); final norm m, c; O (H, n_out), o. Glorot-uniform, norms at 1 and 0, positions N(0, 0.02²).
    🔬 Technical: pre-norm encoder block, multi-head self-attention then a ReLU layer of width 2H, each with a residual;
    the forecast is read from the newest position.

    Hand-derived: n_in 1, n_out 1, length 3, hidden 2, one block: E 2, P 6, norms 8, Q K V A 16, F f D 8 + 4 + 8 = 20,
    final norm 4, O o 3: 59 weights.
    """
    rng, H = np.random.default_rng(seed), hidden

    def u(a, b):
        return (rng.uniform(-1, 1, (a, b)) * np.sqrt(6 / (a + b))).astype(dtype)
    one, zero = (lambda n: np.ones(n, dtype)), (lambda n: np.zeros(n, dtype))
    p = {"E": u(n_in, H), "P": (0.02 * rng.normal(size=(length, H))).astype(dtype)}
    for b in range(blocks):
        p |= {f"m{b}": one(H), f"c{b}": zero(H), **{f"{q}{b}": u(H, H) for q in "QKVA"}, f"n{b}": one(H), f"k{b}": zero(H),
              f"F{b}": u(H, 2 * H), f"f{b}": zero(2 * H), f"D{b}": u(2 * H, H)}
    p |= {"m": one(H), "c": zero(H), "O": u(H, n_out), "o": zero(n_out)}
    return {"kind": "transformer", "heads": heads, "blocks": blocks, "p": p}


def _norm(h, m, c):
    mu = h.mean(-1, keepdims=True)
    sd = np.sqrt(((h - mu) ** 2).mean(-1, keepdims=True) + 1e-5)
    u = (h - mu) / sd
    return u * m + c, (u, sd)


def _norm_back(d, m, cache):
    u, sd = cache
    q = d * m
    ax = tuple(range(d.ndim - 1))
    return (q - q.mean(-1, keepdims=True) - u * (q * u).mean(-1, keepdims=True)) / sd, (d * u).sum(ax), d.sum(ax)


def transformer_forward(net, X, keep: bool = False):
    """Forecast from windows with the small transformer.

    🗣️ Plain: every reading asks every other how relevant it is, takes a blend of their contents, and passes the result on.
    The forecast is read from the newest reading's final notes.
    💻 Developer: X (n, length, C) → (n, n_out). h = X E + P; per block h += softmax(q kᵀ/√(H/heads)) v A, h += relu(h F + f) D,
    each on layer-normed h. Only the newest place is read out, so the last block computes that place alone: O(n·length·H²) time
    for it, O(n·(length²·H + length·H²)) for each block before it, whose softmax tables take O(n·heads·length²) memory.
    🔬 Technical: attention without P is permutation-equivariant, so all knowledge of order sits in P. No causal mask is
    needed, as the window holds only the past.

    Hand-derived: with A = 0 and D = 0 the blocks add nothing: ŷ = norm(x_last E + P_last) O + o; for hidden 2 the norm of
    any (a, b), a > b, is (1, −1) up to the 1e-5 in its root.
    """
    p, k = net["p"], net["heads"]
    h = X @ p["E"] + p["P"]
    n, T, H = h.shape
    split = lambda a: a.reshape(n, -1, k, H // k).transpose(0, 2, 1, 3)
    runs = []
    for b in range(net["blocks"]):
        u, cu = _norm(h, p[f"m{b}"], p[f"c{b}"])
        new = u[:, -1:] if b == net["blocks"] - 1 else u                # only the newest place is read after the last block
        q, key, v = split(new @ p[f"Q{b}"]), split(u @ p[f"K{b}"]), split(u @ p[f"V{b}"])
        a = q @ key.transpose(0, 1, 3, 2) / np.sqrt(H // k)
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        r = (a @ v).transpose(0, 2, 1, 3).reshape(n, -1, H)
        h = h[:, -r.shape[1]:] + r @ p[f"A{b}"]
        w, cw = _norm(h, p[f"n{b}"], p[f"k{b}"])
        g = np.maximum(w @ p[f"F{b}"] + p[f"f{b}"], 0)
        h = h + g @ p[f"D{b}"]
        if keep:
            runs.append((u, cu, q, key, v, a, r, w, cw, g))
    last, cl = _norm(h[:, -1], p["m"], p["c"])
    Y = last @ p["O"] + p["o"]
    return (Y, runs, last, cl, (n, T, H)) if keep else Y


def transformer_loss_grad(net, X, Y, w) -> dict:
    """The transformer's weighted squared error and its slope in every weight.

    🗣️ Plain: how wrong its forecasts are, and which way to nudge each weight.
    💻 Developer: loss = Σ w (Ŷ − Y)² / Σ w, w (n, n_out). Returns {'loss', 'grads' (keys of p)}. About three forward passes.
    🔬 Technical: reverse-mode differentiation; for the softmax, dS = A ⊙ (dA − Σ_j A_j dA_j).

    Hand-derived: with O = 0, o = 0 and target 1 everywhere, loss 1 and slope in each o_j −2/n_out.
    """
    p, G, k = net["p"], {}, net["heads"]
    Yh, runs, last, cl, (n, T, H) = transformer_forward(net, X, keep=True)
    e, tot = Yh - Y, w.sum()
    d = 2 * w * e / tot
    flat = lambda A: A.reshape(-1, A.shape[-1])
    join = lambda A: A.transpose(0, 2, 1, 3).reshape(n, -1, H)
    G["O"], G["o"] = last.T @ d, d.sum(0)
    dh = np.zeros((n, 1, H), Yh.dtype)                                  # the last block works on the newest place alone
    dh[:, -1], G["m"], G["c"] = _norm_back(d @ p["O"].T, p["m"], cl)
    for b in range(net["blocks"] - 1, -1, -1):
        u, cu, q, key, v, a, r, wn, cw, g = runs[b]
        G[f"D{b}"] = flat(g).T @ flat(dh)
        dg = (dh @ p[f"D{b}"].T) * (g > 0)
        G[f"F{b}"], G[f"f{b}"] = flat(wn).T @ flat(dg), dg.sum((0, 1))
        back, G[f"n{b}"], G[f"k{b}"] = _norm_back(dg @ p[f"F{b}"].T, p[f"n{b}"], cw)
        dh = dh + back
        G[f"A{b}"] = flat(r).T @ flat(dh)
        dr = (dh @ p[f"A{b}"].T).reshape(n, -1, k, H // k).transpose(0, 2, 1, 3)
        da = dr @ v.transpose(0, 1, 3, 2)
        ds = a * (da - (a * da).sum(-1, keepdims=True)) / np.sqrt(H // k)
        dq, dk, dv = join(ds @ key), join(ds.transpose(0, 1, 3, 2) @ q), join(a.transpose(0, 1, 3, 2) @ dr)
        m = dq.shape[1]
        for c, dc in zip("QKV", (dq, dk, dv)):
            G[f"{c}{b}"] = flat(u[:, -dc.shape[1]:]).T @ flat(dc)
        du = dk @ p[f"K{b}"].T + dv @ p[f"V{b}"].T
        du[:, -m:] += dq @ p[f"Q{b}"].T
        back, G[f"m{b}"], G[f"c{b}"] = _norm_back(du, p[f"m{b}"], cu)
        back[:, -m:] += dh
        dh = back
    G["E"], G["P"] = flat(X).T @ flat(dh), dh.sum(0)
    return {"loss": float((w * e * e).sum() / tot), "grads": G}


def forecaster_fit(net, X, Y, w, X_val, Y_val, w_val, epochs: int = 30, batch: int = 16, lr: float = 0.003,
                   clip: float = 1.0, seed: int = SEED) -> dict:
    """Train a convolutional stack or a transformer by mini-batches with Adam, keeping the epoch that did best on held-back series.

    🗣️ Plain: show it a few patients at a time, nudge the weights to shrink the error, go through everyone again and again,
    and keep the version that did best on patients held back for checking.
    💻 Developer: per epoch a permutation from default_rng(seed); per batch the slopes × min(1, clip/‖g‖), then adam_step(lr),
    lr falling along a half cosine from lr to 0. Returns {'net' (lowest held-back loss, the start included), 'val'
    (epochs + 1,), 'best'}; the net passed in is left as it was.
    🔬 Technical: not convex; no convergence guarantee. The kept epoch is chosen on the held-back loss, which is therefore
    optimistic.

    Hand-derived: epochs = 0 returns the starting weights, best 0 and one held-back loss. A ReLU stack of dilations 1, 2
    learns y_t = x_{t−3} (the oldest step in its field) to a held-back error below 0.05; dilations 1, 1 cannot see it and stay
    near the variance, 1.
    """
    fwd, slope = (tcn_forward, tcn_loss_grad) if net["kind"] == "tcn" else (transformer_forward, transformer_loss_grad)
    net = dict(net, p={k: v.copy() for k, v in net["p"].items()})
    names, state, rng = list(net["p"]), {}, np.random.default_rng(seed)
    params, steps, i = [net["p"][k] for k in names], epochs * int(np.ceil(len(X) / batch)), 0

    def held():
        s = sum(float((w_val[j:j + 1000] * (fwd(net, X_val[j:j + 1000]) - Y_val[j:j + 1000]) ** 2).sum()) for j in range(0, len(X_val), 1000))
        return s / float(w_val.sum())
    val, best, kept = [held()], 0, {k: v.copy() for k, v in net["p"].items()}
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X))
        for j in range(0, len(X), batch):
            idx = order[j:j + batch]
            g = slope(net, X[idx], Y[idx], w[idx])["grads"]
            size = np.sqrt(sum(float((a * a).sum()) for a in g.values()))
            adam_step(params, [g[k] * min(1.0, clip / (size + 1e-12)) for k in names], state, 0.5 * lr * (1 + np.cos(np.pi * i / steps)))
            i += 1
        val.append(held())
        if val[-1] < val[best]:
            best, kept = epoch, {k: v.copy() for k, v in net["p"].items()}
    return {"net": dict(net, p=kept), "val": np.array(val), "best": best}
