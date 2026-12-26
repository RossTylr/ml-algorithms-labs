"""shared.methods.deepforecast — a forecast as a fan, not a line (module 22, Deep Forecasting, 22.04.01). An LSTM that writes the
future one day at a time and is sampled many times (DeepAR, Salinas et al. 2020), stacked blocks that each explain part of the past
(N-BEATS, Oreshkin et al. 2020), a transformer that reads the past in patches (PatchTST, Nie et al. 2023), the pinball score all are
marked by, and the rule they must beat: count who is in, let each stay run on, and add arrivals.

Conventions. A series is a row, time the last axis, oldest day first. `taus` are the quantile levels. A direct model gives all days
ahead at once, as (n, days ahead, quantiles); a path model gives samples, (n, draws, days ahead). A net is a dict of settings plus
'p', a dict of weight arrays. The transformer body is shared.methods.convseq's; here only its input and its loss change.

Not in the originals' form: DeepAR's expected count is yesterday's count plus a learnt step (the paper learns the level itself) and
its inputs are centred; N-BEATS has quantile outputs and generic blocks only; PatchTST reads its forecast from the newest patch, not
from all of them laid end to end, and has layer norm before each sub-layer and no dropout."""
from __future__ import annotations

import numpy as np
from scipy.special import digamma, gammaln

from .autoencoders import adam_step
from .convseq import transformer_forward, transformer_init, transformer_loss_grad

__all__ = ["pinball", "count_loss", "deepar_init", "deepar_loss_grad", "deepar_paths", "nbeats_init", "nbeats_forward", "patches",
           "patch_init", "direct_forward", "direct_loss_grad", "fan_fit", "stay_paths"]

SEED = 42


def _sig(a):
    return 1 / (1 + np.exp(-np.clip(a, -60, 60)))


def _soft(a):
    return np.logaddexp(0, a)


def pinball(q, y, taus) -> np.ndarray:
    """The score for one line of a fan: being too low and too high cost different amounts.

    🗣️ Plain: a line meant to be passed one day in ten pays nine times as much for a bed short as for a bed spare. The line that pays
    least in the long run is the one truly passed one day in ten.
    💻 Developer: q (..., Q), y (...), taus (Q,) → (..., Q): τ·(y − q) if y ≥ q, else (1 − τ)·(q − y). O(size of q).
    🔬 Technical: E ρ_τ(Y − q) is minimised at the τ-quantile of Y. Twice its integral over τ in (0, 1) is the continuous ranked
    probability score, so an average over a few τ is a coarse version of that.

    Hand-derived: τ = 0.9, line at 40: 43 beds needed cost 0.9·3 = 2.7, 37 needed cost 0.1·3 = 0.3.
    """
    e = np.asarray(y)[..., None] - np.asarray(q)
    return np.maximum(np.asarray(taus) * e, (np.asarray(taus) - 1) * e)


def count_loss(kind: str, last, scale, o, y):
    """How surprised a one-day forecast is by the count that came, and the slope in the net's two outputs.

    🗣️ Plain: the net gives a best guess and a spread. A count far out in the spread's tails is a big surprise. Two shapes of spread are on
    offer: a bell, as narrow as it likes, and a count curve (negative binomial) whose variance can never be below its own mean.
    💻 Developer: last, scale, y (...), o (..., 2) → (loss, slope (..., 2), mean, second). 'gaussian': mean = last + √scale·o₁, second = SD
    = √scale·(softplus(o₂) + 0.001). 'negbin': mean = softplus(last + √scale·o₁) + 0.001, second = α = softplus(o₂)/√scale + 0.00001. O(size of y).
    🔬 Technical: negative log-likelihood. Negative binomial with mean μ and variance μ + αμ², so variance ≥ μ for every α > 0 and the Poisson
    is its lower limit: under-dispersed counts lie outside the family.

    Hand-derived: Gaussian, last 4, scale 1, o₁ = 0, SD 1, y = 5: loss ½ + ½ log 2π = 1.4189, slope in o₁ −1.
    """
    root, o1, o2 = np.sqrt(scale), o[..., 0], o[..., 1]
    if kind == "gaussian":
        mu, sd = last + root * o1, root * (_soft(o2) + 1e-3)
        u = (y - mu) / sd
        return 0.5 * u * u + np.log(sd) + 0.5 * np.log(2 * np.pi), np.stack([-u / sd * root, (1 - u * u) / sd * root * _sig(o2)], -1), mu, sd
    if kind != "negbin":
        raise ValueError("kind is 'gaussian' or 'negbin'")
    a = last + root * o1
    mu, al = _soft(a) + 1e-3, _soft(o2) / root + 1e-5
    r = 1 / al
    loss = -(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))
    dr = -(digamma(y + r) - digamma(r) + np.log(r / (r + mu)) + 1 - (r + y) / (r + mu))
    return loss, np.stack([(mu - y) * r / (mu * (r + mu)) * _sig(a) * root, -dr * r * r * _sig(o2) / root], -1), mu, al


def deepar_init(n_cov: int, hidden: int = 24, kind: str = "gaussian", seed: int = SEED, dtype=np.float32) -> dict:
    """A fresh DeepAR-type net: one LSTM layer and two outputs a day.

    🗣️ Plain: a clerk who reads yesterday's count and today's date, updates a page of notes, and says what to expect today and how unsure to be.
    💻 Developer: W (1 + n_cov + H, 4H), b (4H,) in the order input, forget, output, cell; O (H, 2), o (2,). Forget bias 1, O at 0. Memory
    4H(H + n_cov + 2) + 2H + 2 weights.
    🔬 Technical: one set of weights for every series (a global model); O = 0 starts each forecast at yesterday's count.

    Hand-derived: n_cov 0, hidden 1: W 2 × 4, b 4, O 2, o 2: 16 weights.
    """
    rng, H, D = np.random.default_rng(seed), hidden, 1 + n_cov + hidden
    b = np.zeros(4 * H, dtype)
    b[H:2 * H] = 1
    return {"kind": kind, "p": {"W": (rng.uniform(-1, 1, (D, 4 * H)) * np.sqrt(6 / (D + H))).astype(dtype), "b": b,
                                "O": np.zeros((H, 2), dtype), "o": np.zeros(2, dtype)}}


def _lstm_step(p, x, h, c):
    H = h.shape[1]
    z = np.concatenate([x, h], 1)
    a = z @ p["W"] + p["b"]
    g = _sig(a[:, :3 * H])
    new = np.tanh(a[:, 3 * H:])
    c1 = g[:, H:2 * H] * c + g[:, :H] * new
    t = np.tanh(c1)
    return g[:, 2 * H:] * t, c1, (z, g, new, c, t)


def _feed(last, scale, cov):
    return np.concatenate([((last - scale) / np.sqrt(scale))[:, None], cov], 1)


def deepar_loss_grad(net, Z, C, seen: int, skip: int = 7) -> dict:
    """The average surprise over a window of days, each day forecast from the true day before it, and its slope in every weight.

    🗣️ Plain: walk through a past stretch, forecast each day from the real day before, and work out which way to nudge each weight.
    💻 Developer: Z (n, T) counts, C (n, T, n_cov) what is known of each day in advance. Days 1 … T − 1 are forecast; the first `skip` are not
    scored. scale = each window's mean over its first `seen` days, the part that is past when forecasting (at least 1). Returns {'loss',
    'grads'}. O(n·T·H²), memory O(n·T·H).
    🔬 Technical: teacher forcing: Σ log p(z_t | z_{<t}, c_{≤t}), back-propagated through time. The scale enters days before `seen` too, in
    training only: a day there is forecast with a scale that has used later days.

    Hand-derived: with O = 0 and o = (0, log(e^0.999 − 1)), SD = √scale; the row 4, 4, 4, 4 with seen 2 and skip 0 costs log 2 + ½ log 2π = 1.6121 a day.
    """
    p, (n, T), H = net["p"], Z.shape, net["p"]["O"].shape[0]
    scale = np.maximum(Z[:, :seen].mean(1), 1).astype(Z.dtype)
    h = c = np.zeros((n, H), Z.dtype)
    runs, hs = [], []
    for t in range(1, T):
        h, c, run = _lstm_step(p, _feed(Z[:, t - 1], scale, C[:, t]), h, c)
        runs.append(run), hs.append(h)
    hs = np.stack(hs, 1)
    loss, d, _, _ = count_loss(net["kind"], Z[:, :-1], scale[:, None], hs @ p["O"] + p["o"], Z[:, 1:])
    N = n * (T - 1 - skip)
    d = (d / N).astype(Z.dtype)
    d[:, :skip] = 0
    G = {"O": hs.reshape(-1, H).T @ d.reshape(-1, 2), "o": d.sum((0, 1)), "W": np.zeros_like(p["W"]), "b": np.zeros_like(p["b"])}
    back, dh, dc = d @ p["O"].T, np.zeros((n, H), Z.dtype), np.zeros((n, H), Z.dtype)
    for t in range(T - 2, -1, -1):
        z, g, new, c0, th = runs[t]
        i, f, o = g[:, :H], g[:, H:2 * H], g[:, 2 * H:]
        dh = dh + back[:, t]
        dc = dc + dh * o * (1 - th * th)
        da = np.concatenate([dc * new * i * (1 - i), dc * c0 * f * (1 - f), dh * th * o * (1 - o), dc * i * (1 - new * new)], 1)
        G["W"] += z.T @ da
        G["b"] += da.sum(0)
        dh, dc = (da @ p["W"].T)[:, -H:], dc * f
    return {"loss": float(loss[:, skip:].sum() / N), "grads": G}


def deepar_paths(net, past, C, draws: int = 200, seed: int = SEED) -> np.ndarray:
    """Write many possible futures, one day at a time, each day built on the day just drawn.

    🗣️ Plain: read the past, draw tomorrow's count from the spread, pretend it happened, draw the day after, and so on. Do that 200 times: the
    bundle of futures is the fan, and each one is a whole fortnight that hangs together.
    💻 Developer: past (n, L), C (n, L + H, n_cov) → (n, draws, H), whole counts, none below 0. O(n·(L + draws·H)·hidden²).
    🔬 Technical: ancestral sampling from p(z_{L+1:L+H} | z_{1:L}) = Π p(z_t | z_{<t}), so any function of the path (its peak, its sum) has the
    model's own distribution. Gaussian draws are rounded to whole numbers. The scale is the mean of `past`.

    Hand-derived: a net with O = 0 and a spread near 0 repeats the last count: 3, 5, 6 → 6, 6.
    """
    p, rng, (n, L), H = net["p"], np.random.default_rng(seed), past.shape, net["p"]["O"].shape[0]
    past, C = past.astype(p["W"].dtype), C.astype(p["W"].dtype)
    scale = np.maximum(past.mean(1), 1)
    h = c = np.zeros((n, H), past.dtype)
    for t in range(1, L):
        h, c, _ = _lstm_step(p, _feed(past[:, t - 1], scale, C[:, t]), h, c)
    h, c, last, scale, C = (np.repeat(a, draws, 0) for a in (h, c, past[:, -1], scale, C[:, L:]))
    out = np.empty((n * draws, C.shape[1]), past.dtype)
    for j in range(C.shape[1]):
        h, c, _ = _lstm_step(p, _feed(last, scale, C[:, j]), h, c)
        _, _, mu, s = count_loss(net["kind"], last, scale, h @ p["O"] + p["o"], last)
        if net["kind"] == "gaussian":
            last = np.maximum(np.round(rng.normal(mu, s)), 0)
        else:
            last = rng.poisson(rng.gamma(1 / s.astype(float), s.astype(float) * mu))
        out[:, j] = last = last.astype(past.dtype)
    return out.reshape(n, draws, -1)


def nbeats_init(length: int, ahead: int, quantiles: int, hidden: int = 64, blocks: int = 3, seed: int = SEED, dtype=np.float32) -> dict:
    """A fresh N-BEATS-type net: a line of small blocks, each with two outputs.

    🗣️ Plain: a line of clerks. The first explains what part of the past it can and adds its share of the forecast; the next is handed only what
    was left unexplained.
    💻 Developer: per block A{b} (L, W), a{b}, B{b} (W, W), b{b}, D{b} (W, L), d{b} for the past and F{b} (W, ahead·Q), f{b} for the future.
    🔬 Technical: generic (learnt-basis) blocks, two hidden layers (the paper uses four), no weight sharing.

    Hand-derived: length 2, ahead 1, one quantile, hidden 1, one block: 3 + 2 + 4 + 2 = 11 weights.
    """
    rng = np.random.default_rng(seed)

    def u(a, b, s=1.0):
        return (s * rng.uniform(-1, 1, (a, b)) * np.sqrt(6 / (a + b))).astype(dtype)
    p = {}
    for b in range(blocks):
        for (w, v), (i, o, s) in zip(("Aa", "Bb", "Dd", "Ff"), ((length, hidden, 1), (hidden, hidden, 1), (hidden, length, 0.1), (hidden, ahead * quantiles, 0.1))):
            p |= {f"{w}{b}": u(i, o, s), f"{v}{b}": np.zeros(o, dtype)}
    return {"kind": "nbeats", "blocks": blocks, "quantiles": quantiles, "p": p}


def nbeats_forward(net, X, keep: bool = False):
    """Forecast with the line of blocks.

    🗣️ Plain: each clerk subtracts what it can explain and passes the rest on; the forecast is the sum of all their shares.
    💻 Developer: X (n, L) → (n, ahead·Q). x ← x − (back-cast); y ← y + (forecast). O(n·blocks·(L + W)·W).
    🔬 Technical: doubly residual stacking: x_{b+1} = x_b − x̂_b, ŷ = Σ_b ŷ_b.

    Hand-derived: all weights 1, all offsets 0, L = 2, one unit, two blocks: 1, 2 → 3; the rest is −2, −1, which the ReLU stops: forecast 3 + 0.
    """
    p, y, runs = net["p"], 0, []
    for b in range(net["blocks"]):
        u = np.maximum(X @ p[f"A{b}"] + p[f"a{b}"], 0)
        v = np.maximum(u @ p[f"B{b}"] + p[f"b{b}"], 0)
        runs.append((X, u, v))
        X, y = X - (v @ p[f"D{b}"] + p[f"d{b}"]), y + v @ p[f"F{b}"] + p[f"f{b}"]
    return (y, runs) if keep else y


def patches(X, length: int) -> np.ndarray:
    """Cut the past into runs of neighbouring days, so that a run and not a day is what the reader looks at.

    🗣️ Plain: read a diary a week at a time in place of a day at a time: fewer things to compare, and each one already has a shape.
    💻 Developer: X (n, L), L a multiple of `length` → (n, L/length, length), a view: nothing is copied. Attention's table shrinks from L² to (L/length)².
    🔬 Technical: PatchTST's patching with stride equal to the patch length (no overlap); length 1 is one token a day.

    Hand-derived: 1 … 6 in patches of 3 → [[1, 2, 3], [4, 5, 6]]; 36 comparisons become 4.
    """
    n, L = X.shape
    if L % length:
        raise ValueError("the window must hold a whole number of patches")
    return X.reshape(n, L // length, length)


def patch_init(length: int, patch: int, ahead: int, quantiles: int, hidden: int = 32, heads: int = 4, blocks: int = 2, seed: int = SEED,
               dtype=np.float32) -> dict:
    """A fresh transformer that reads patches and gives every line of the fan for every day ahead.

    🗣️ Plain: each patch is summed up in a few numbers, the patches are compared, and the forecast is read from the newest one.
    💻 Developer: convseq.transformer_init with n_in = patch, length = length/patch places, n_out = ahead·quantiles.
    🔬 Technical: one series at a time with shared weights (PatchTST's channel independence).

    Hand-derived: length 6, patch 3, ahead 1, one quantile, hidden 2, one head, one block: E 6, P 4, norms 8, attention 16, ReLU layer 20, final norm 4, read-out 3: 61 weights.
    """
    return transformer_init(patch, ahead * quantiles, length // patch, hidden, heads, blocks, seed, dtype) | {"patch": patch, "quantiles": quantiles}


def _window_norm(X):
    return X.mean(1, keepdims=True), np.maximum(X.std(1, keepdims=True), 1e-3)


def direct_forward(net, X) -> np.ndarray:
    """Every line of the fan for every day ahead, straight from the past window.

    🗣️ Plain: put the past on a common scale (its own average and spread), forecast there, and put the answer back into beds.
    💻 Developer: X (n, L) → (n, ahead, Q), sorted along Q so that the lines never cross. One forward pass.
    🔬 Technical: reversible instance normalisation without its learnt scale. Each (day, level) is a marginal quantile: nothing here says how the
    days hang together. Sorting never raises the summed pinball loss (Chernozhukov et al. 2010).

    Hand-derived: weights all 0 give the window's own average for every line: 2, 4 → 3.
    """
    m, s = _window_norm(X)
    f = nbeats_forward if net["kind"] == "nbeats" else lambda n, x: transformer_forward(n, patches(x, n["patch"]))
    return np.sort(m[..., None] + s[..., None] * f(net, (X - m) / s).reshape(len(X), -1, net["quantiles"]), -1)


def direct_loss_grad(net, X, Y, taus) -> dict:
    """The average pinball loss of a direct model on its common scale, and its slope in every weight.

    🗣️ Plain: how much its lines pay on average, and which way to nudge each weight.
    💻 Developer: X (n, L), Y (n, ahead). Returns {'loss', 'grads'}. The transformer's slopes come from convseq.transformer_loss_grad, handed the
    target Ŷ − g·N/2, whose squared-error slope is exactly g. Lines are not sorted here.
    🔬 Technical: slope of ρ_τ in q is 1(y < q) − τ; at y = q it takes −τ, one of the valid subgradients.

    Hand-derived: weights all 0, window 2, 4 (average 3, spread 1), target 5, τ = 0.9: loss 0.9·2 = 1.8, slope in the last offset −0.9.
    """
    taus, (m, s) = np.asarray(taus, X.dtype), _window_norm(X)
    x, y = (X - m) / s, ((Y - m) / s)[..., None]
    if net["kind"] == "nbeats":
        out, runs = nbeats_forward(net, x, keep=True)
    else:
        x = patches(x, net["patch"])
        out = transformer_forward(net, x)
    q = out.reshape(len(X), -1, len(taus))
    loss, g = float(pinball(q, y[..., 0], taus).mean()), (((y < q) - taus) / q.size).reshape(out.shape).astype(X.dtype)
    if net["kind"] != "nbeats":
        return {"loss": loss, "grads": transformer_loss_grad(net, x, out - g * out.size / 2, np.ones_like(out))["grads"]}
    p, G, dx = net["p"], {}, np.zeros_like(x)
    for b in range(net["blocks"] - 1, -1, -1):
        x0, u, v = runs[b]
        G[f"D{b}"], G[f"d{b}"], G[f"F{b}"], G[f"f{b}"] = -v.T @ dx, -dx.sum(0), v.T @ g, g.sum(0)
        dv = (g @ p[f"F{b}"].T - dx @ p[f"D{b}"].T) * (v > 0)
        du = (dv @ p[f"B{b}"].T) * (u > 0)
        G[f"B{b}"], G[f"b{b}"], G[f"A{b}"], G[f"a{b}"] = u.T @ dv, dv.sum(0), x0.T @ du, du.sum(0)
        dx = dx + du @ p[f"A{b}"].T
    return {"loss": loss, "grads": G}


def fan_fit(net, loss_grad, train, held, steps: int = 1000, batch: int = 64, lr: float = 0.003, every: int = 100, clip: float = 1.0,
            seed: int = SEED) -> dict:
    """Train any net here by mini-batches with Adam, keeping the weights that did best on days held back.

    🗣️ Plain: show it a handful of past stretches, nudge, repeat; now and then test it on days it is not learning from, and keep the best version.
    💻 Developer: loss_grad(net, *arrays) → {'loss', 'grads'}; `train` and `held` are tuples of arrays with rows first. Batches drawn with replacement.
    lr falls on a half cosine to 0. Returns {'net', 'held' (losses at step 0, every, 2·every, …), 'best' (its step)}; the net passed in is not
    changed. With steps = 0 it returns the start, which is how a pre-trained net is used without training.
    🔬 Technical: not convex, no guarantee. The kept step is chosen on the held-back loss, which is therefore optimistic.

    Hand-derived: steps = 0 returns the starting weights, best 0 and one held-back loss.
    """
    net = dict(net, p={k: v.copy() for k, v in net["p"].items()})
    names, state, rng = list(net["p"]), {}, np.random.default_rng(seed)
    params = [net["p"][k] for k in names]

    def check():
        sizes = [min(500, len(held[0]) - j) for j in range(0, len(held[0]), 500)]
        return sum(k * loss_grad(net, *(a[j:j + k] for a in held))["loss"] for j, k in zip(range(0, len(held[0]), 500), sizes)) / len(held[0])
    val, best, kept = [check()], 0, {k: v.copy() for k, v in net["p"].items()}
    for i in range(steps):
        at = rng.integers(0, len(train[0]), batch)
        g = loss_grad(net, *(a[at] for a in train))["grads"]
        size = np.sqrt(sum(float((a * a).sum()) for a in g.values()))
        adam_step(params, [g[k] * min(1.0, clip / (size + 1e-12)) for k in names], state, 0.5 * lr * (1 + np.cos(np.pi * i / steps)))
        if (i + 1) % every == 0 or i + 1 == steps:
            val.append(check())
            if val[-1] < min(val[:-1]):
                best, kept = i + 1, {k: v.copy() for k, v in net["p"].items()}
    return {"net": dict(net, p=kept), "held": np.array(val), "best": best}


def stay_paths(nights, stays, rates, draws: int = 200, seed: int = SEED) -> np.ndarray:
    """Beds in use on each coming day, by following patients: who is in now and stays, and who will arrive and stay.

    🗣️ Plain: take everyone in a bed tonight. For each, look up past patients who had already stayed as long and see how much longer they stayed.
    Add new arrivals at the usual rate, with stays drawn the same way. Count the beds. Do it 200 times for a fan.
    💻 Developer: nights (m,) whole days each current patient has already been in (0 = arrived today); stays (S,) lengths of past stays in days;
    rates (H,) expected arrivals on each coming day → (draws, H) counts. A patient is in j days after arrival if stay > j. O(draws·(m + Σ rates)·H).
    🔬 Technical: an infinite-server (M/G/∞) queue: P(in at j + h | in at j) = S(j + h)/S(j), with S the empirical survival of `stays`; arrivals
    Poisson and independent. With one past stay longer than j or none, the longest stays stand in.

    Hand-derived: every past stay 3 days, one patient in for 1 day, no arrivals: in tomorrow (2 < 3), out the day after: 1, 0.
    """
    rng, stays, nights, rates = np.random.default_rng(seed), np.sort(np.asarray(stays, float)), np.asarray(nights, int), np.asarray(rates, float)
    H, S = len(rates), len(stays)
    out, ahead = np.zeros((draws, H)), np.arange(1, H + 1)
    if len(nights):
        first = np.minimum(np.searchsorted(stays, nights, side="right"), S - 1)       # past stays from here on are longer than the nights so far
        total = stays[rng.integers(first, S, (draws, len(nights)))]
        out += (total[..., None] > nights[:, None] + ahead).sum(1)
    for j, n in enumerate(rng.poisson(rates, (draws, H)).T):
        who = np.repeat(np.arange(draws), n)
        stay = stays[rng.integers(0, S, len(who))]
        for h in range(j, H):
            out[:, h] += np.bincount(who[stay > h - j], minlength=draws)
    return out
