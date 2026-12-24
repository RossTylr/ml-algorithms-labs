"""shared.methods.continuous — neural ordinary differential equations from scratch in NumPy (module 17, RNNs &
Sequences, 17.03.02): a learned rate of change dy/dt = f_θ(y, u), integrated with Euler or classical Runge–Kutta,
fitted by back-propagating through the solver's own steps, with Chen et al.'s (2018) adjoint as the second route to
the same gradient.

Conventions. A state y is (patients, d); a patient's fixed covariates u are (patients, m) and never change along the
path. Times ts are (patients, J), increasing along each row, column 0 the start; a patient may have its own times. A
network is a dict: 'd', 'm', 'hidden' and 'blocks', a list of parameter dicts W1 (d + m, H), b1 (H,), W2 (H, d),
b2 (d,). One block is a *shared* field, used at every step of the path — the continuous-time model. L blocks are used
one after another, block s at substep s (cycling): that is a residual network of depth L, which only exists on the grid
of steps it was built for.

Cost: a path of S substeps over n patients with hidden width H costs O(n·S·H·(d + m)) per stage (4 stages for rk4, 1
for euler), the same again for the backward pass. Back-propagation stores every stage: O(n·S·H) memory. The adjoint
re-reads the path backwards and stores only the current state: O(n·(d + H·(d + m))) memory, at the cost of a second
forward integration and a discretisation that need not match the forward one."""
from __future__ import annotations

import copy

import numpy as np

from .autoencoders import adam_step

__all__ = ["solve_path", "field_init", "field_forward", "ode_solve", "ode_loss", "ode_loss_grad", "adjoint_grad",
           "ode_fit"]

SEED = 42
KEYS = ("W1", "b1", "W2", "b2")


def solve_path(f, y0, ts, steps: int = 1, method: str = "rk4") -> np.ndarray:
    """Follow a known rate of change forward in time, from a starting state to each asked time.

    🗣️ Plain: a drug's blood level falls at a rate that depends on the level itself, so you cannot jump to the answer:
    you walk forward in small time steps. *Euler* takes the current rate and holds it for the whole step. *Runge–Kutta*
    (rk4) tries the rate four times inside the step — at the start, twice in the middle and at the end — and takes a
    weighted average, so it follows a curve far better for the same step length.
    💻 Developer: f(y) → dy/dt, broadcasting over rows; y0 (n, d); ts (n, J) or (J,), increasing; each interval is cut
    into `steps` substeps of its own length. Returns Y (n, J, d), Y[:, 0] = y0. O(n·J·steps) field calls.
    🔬 Technical: Euler has local error O(h²) and global O(h); classical rk4 O(h⁵) and O(h⁴) (Hairer et al. 1993).
    For dy/dt = λy, one Euler step multiplies y by 1 + hλ and one rk4 step by Σ_{j≤4} (hλ)ʲ/j!, the exponential's
    Taylor series to fourth order; |1 + hλ| > 1 for hλ < −2, so Euler diverges on a fast decay with a long step.

    Hand-derived: dy/dt = −0.5y from y0 = 10, one step of h = 1. Euler gives 10(1 − 0.5) = 5; rk4 gives
    10(1 − 0.5 + 0.125 − 0.0208333 + 0.0026042) = 6.0677083, against the exact 10e^{−0.5} = 6.0653066.
    """
    y = np.array(y0, float, ndmin=2)
    ts = np.asarray(ts, float)
    ts = np.broadcast_to(ts, (len(y), ts.shape[-1])) if ts.ndim == 1 else ts
    out = np.empty((len(y), ts.shape[1], y.shape[1]))
    out[:, 0] = y
    for j in range(ts.shape[1] - 1):
        h = ((ts[:, j + 1] - ts[:, j]) / steps)[:, None]
        for _ in range(steps):
            if method == "euler":
                y = y + h * f(y)
            else:
                k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3)
                y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[:, j + 1] = y
    return out


def field_init(d_state: int, d_cov: int, hidden: int = 16, blocks: int = 1, seed: int = SEED) -> dict:
    """A fresh, untrained rate-of-change network: one hidden layer reading the state and the patient's covariates.

    🗣️ Plain: set up the rule that will say, for a patient with these characteristics and this blood level now, how
    fast the level is changing. It starts as a random guess. `blocks` of 1 means one rule for every moment in time;
    more blocks means a separate rule per step, which is an ordinary layered network.
    💻 Developer: W1 ~ N(0, 1/(d + m)) of shape (d + m, H), b1 = 0, W2 ~ N(0, 1/H) of (H, d), b2 = 0, from
    default_rng(seed). Returns {'d', 'm', 'hidden', 'blocks': [{'W1', 'b1', 'W2', 'b2'}] × blocks}.
    🔬 Technical: LeCun initialisation keeps the pre-activation variance near the input's for tanh units (LeCun et al.
    1998). b2 = 0 starts the field at zero, so the first integration returns y0 unchanged and the initial loss is that
    of "nothing changes"; the parameter count is blocks·((d + m + 1)H + (H + 1)d).

    Hand-derived: d = 1, m = 2, hidden = 4, one block: 3·4 + 4 + 4·1 + 1 = 21 numbers; two blocks: 42.
    """
    rng = np.random.default_rng(seed)
    bs = [{"W1": rng.normal(0, np.sqrt(1 / (d_state + d_cov)), (d_state + d_cov, hidden)),
           "b1": np.zeros(hidden), "W2": rng.normal(0, np.sqrt(1 / hidden), (hidden, d_state)),
           "b2": np.zeros(d_state)} for _ in range(blocks)]
    return {"d": d_state, "m": d_cov, "hidden": hidden, "blocks": bs}


def field_forward(net: dict, y, u, block: int = 0, keep: bool = False):
    """The rate of change the network gives for each patient at the state it is in now.

    🗣️ Plain: ask the rule how fast each patient's level is changing right now, given the level and the patient's
    characteristics (weight, kidney function). One number out per patient.
    💻 Developer: Z = [y | u]; dy = tanh(Z @ W1 + b1) @ W2 + b2. y (n, d), u (n, m) → (n, d). `block` picks the
    parameter set, cycled modulo the number of blocks. With keep=True also returns the cache the backward pass needs.
    O(n·H·(d + m)).
    🔬 Technical: f_θ is a one-hidden-layer tanh network, Lipschitz in y with constant ≤ ‖W2‖·‖W1[:d]‖, so
    Picard–Lindelöf gives a unique solution through every (t, y): paths of the same covariates never cross, and the
    map y0 ↦ y(T) is a diffeomorphism (Chen et al. 2018; Dupont et al. 2019). tanh saturates, so far outside the
    states seen in training the field tends to the constant W2ᵀ sign(·) + b2.

    Hand-derived: W1 = 0, b1 = 0 gives tanh(0) = 0, so dy = b2 for every patient whatever the state: with b2 = −1,
    every patient's level falls at 1 unit per hour.
    """
    P = net["blocks"][block % len(net["blocks"])]
    Z = np.concatenate([np.asarray(y, float), np.asarray(u, float)], axis=1)
    t = np.tanh(Z @ P["W1"] + P["b1"])
    dy = t @ P["W2"] + P["b2"]
    return (dy, (Z, t, P)) if keep else dy


def _field_back(cache, g):
    """Vector–Jacobian product: given gᵀ∂f, return gᵀ∂f/∂y and gᵀ∂f/∂θ."""
    Z, t, P = cache
    ga = (g @ P["W2"].T) * (1 - t * t)
    return ga @ P["W1"].T[:, :g.shape[1]], {"W1": Z.T @ ga, "b1": ga.sum(0), "W2": t.T @ g, "b2": g.sum(0)}


def _step(net, y, u, h, b, method):
    if method == "euler":
        k, c = field_forward(net, y, u, b, True)
        return y + h * k, [c]
    ks, cs = [], []
    for frac in (None, 0.5, 0.5, 1.0):
        k, c = field_forward(net, y if frac is None else y + h * frac * ks[-1], u, b, True)
        ks.append(k); cs.append(c)
    return y + h / 6 * (ks[0] + 2 * ks[1] + 2 * ks[2] + ks[3]), cs


def _step_back(net, cs, h, g, method, grads, b):
    G = grads[b % len(grads)]
    if method == "euler":
        gy, gp = _field_back(cs[0], h * g)
        for k in KEYS:
            G[k] += gp[k]
        return g + gy
    gk, out = [h / 6 * g, h / 3 * g, h / 3 * g, h / 6 * g], g.copy()
    for i, frac in ((3, 1.0), (2, 0.5), (1, 0.5), (0, None)):
        gy, gp = _field_back(cs[i], gk[i])
        for k in KEYS:
            G[k] += gp[k]
        out = out + gy
        if frac is not None:
            gk[i - 1] = gk[i - 1] + h * frac * gy
    return out


def ode_solve(net: dict, y0, u, ts, steps: int = 1, method: str = "rk4", keep: bool = False):
    """Integrate the network's own rate of change from each patient's start to each of their asked times.

    🗣️ Plain: with the rule in hand, walk each patient's level forward from the dose to every time a sample was taken
    — or to any other time you care to ask about, measured or not.
    💻 Developer: y0 (n, d), u (n, m), ts (n, J) increasing (column 0 the start); `steps` substeps per interval, each
    patient at its own step length. Returns Y (n, J, d); with keep=True also the tape [(stage caches, h, block)] the
    backward pass walks. O(n·(J·steps)·stages·H·(d + m)); memory O(n·J·steps·H) when keeping.
    🔬 Technical: y(t_j) = y0 + ∫ f_θ(y, u) dt, discretised. With one block the same f serves every step (a
    continuous-time model: the times may be anything); with L blocks, substep s uses block s mod L, which is a residual
    network — defined only at its own grid, so other times need interpolation.

    Hand-derived: W1 = 0, b1 = 0, b2 = −1 gives dy/dt = −1, so from y0 = 10 at t = 0 the path is 10 − t exactly, by
    euler or rk4 and at any step length: at ts = [0, 2, 5] it is [10, 8, 5].
    """
    y = np.array(y0, float, ndmin=2)
    u, ts = np.asarray(u, float), np.asarray(ts, float)
    ts = np.broadcast_to(ts, (len(y), ts.shape[-1])) if ts.ndim == 1 else ts
    out, tape, b = np.empty((len(y), ts.shape[1], y.shape[1])), [], 0
    out[:, 0] = y
    for j in range(ts.shape[1] - 1):
        h = ((ts[:, j + 1] - ts[:, j]) / steps)[:, None]
        for _ in range(steps):
            y, cs = _step(net, y, u, h, b, method)
            if keep:
                tape.append((cs, h, b))
            b += 1
        out[:, j + 1] = y
    return (out, tape) if keep else out


def ode_loss(net: dict, y0, u, ts, Y, w, steps: int = 1, method: str = "rk4") -> float:
    """The weighted mean squared gap between the integrated path and the measurements taken along it.

    🗣️ Plain: follow the predicted level through each patient's sampling times and score it by the average squared
    gap, in the measurement's own units squared, between prediction and blood sample. Times with no sample get weight 0
    and count for nothing.
    💻 Developer: Σ w (Ŷ − Y)² / Σ w with Ŷ = ode_solve(...), Y and w shaped like Ŷ (n, J, d). One forward
    integration, no tape. Returns a float.
    🔬 Technical: with Gaussian measurement noise of constant variance this is the negative log-likelihood up to an
    affine map, so minimising it is maximum likelihood for the drift given an exactly known y0; it says nothing about
    states between samples, which the solver supplies by assumption.

    Hand-derived: the constant field dy/dt = −1 (W1 = 0, b2 = −1) from y0 = 0 at ts = [0, 2] predicts −2; against a
    measurement of −3 with weight 1 the loss is (−2 − (−3))² = 1.
    """
    Yh = ode_solve(net, y0, u, ts, steps, method)
    w = np.asarray(w, float)
    return float((w * (Yh - np.asarray(Y, float)) ** 2).sum() / w.sum())


def ode_loss_grad(net: dict, y0, u, ts, Y, w, steps: int = 1, method: str = "rk4") -> dict:
    """The loss and, for every weight, the slope of that loss — by back-propagating through the solver's own steps.

    🗣️ Plain: the solver is a long chain of small additions, so the chain rule can be run backwards through it, step by
    step, to say which way to nudge each weight. The price is that every step taken forward must be remembered.
    💻 Developer: forward with keep=True, then walk the tape backwards, adding 2w(Ŷ − Y)/Σw to the carried slope at
    each sampling time. Returns {'loss', 'grads': [{'W1', 'b1', 'W2', 'b2'}] per block}. Same cost as the forward pass
    again; memory O(n·J·steps·H).
    🔬 Technical: this is "discretise then optimise" — the exact gradient of the discretised loss, not of the
    continuous one, so it matches a finite-difference check to machine precision but changes with the step length.
    Through one rk4 step the carried slope picks up h/6, h/3, h/3, h/6 of each stage's vector–Jacobian product, and
    stage i's slope feeds stage i − 1 through its own y + h·frac·k.

    Hand-derived: the constant field (W1 = 0, b1 = 0, b2 = −1) from y0 = 0 to ts = [0, 2] against a measurement of −3:
    ŷ = −2, loss 1, and dL/db2 = 2(ŷ − Y)·2 = 4, while dL/dW2 = 0 because tanh(0) = 0.
    """
    Yh, tape = ode_solve(net, y0, u, ts, steps, method, keep=True)
    Y, w, ts = np.asarray(Y, float), np.asarray(w, float), np.atleast_2d(np.asarray(ts, float))
    r, tot = (Yh - Y), w.sum()
    grads = [{k: np.zeros_like(P[k]) for k in KEYS} for P in net["blocks"]]
    g, i = np.zeros((len(Yh), Yh.shape[2])), len(tape) - 1
    for j in range(ts.shape[1] - 1, 0, -1):
        g = g + 2 * w[:, j] * r[:, j] / tot
        for _ in range(steps):
            cs, h, b = tape[i]; i -= 1
            g = _step_back(net, cs, h, g, method, grads, b)
    return {"loss": float((w * r ** 2).sum() / tot), "grads": grads}


def adjoint_grad(net: dict, y0, u, ts, Y, w, steps: int = 1, method: str = "rk4") -> dict:
    """The same loss and slopes, found by integrating a second equation backwards in time, storing no forward path.

    🗣️ Plain: instead of remembering every step forward, run the clock backwards from the end, carrying one extra
    number per patient that says how much the final level matters, and collect the weights' slopes on the way. Memory
    no longer grows with the number of steps.
    💻 Developer: forward integration for the predictions, then from the last time back to the start integrate
    dy/dt = f, da/dt = −aᵀ∂f/∂y, dθ̇ = −aᵀ∂f/∂θ with negative steps, adding 2w(Ŷ − Y)/Σw to a at each sampling time.
    Returns {'loss', 'grads'} in the same shape as ode_loss_grad. Memory O(n·d + weights), independent of the steps.
    🔬 Technical: Pontryagin's adjoint (Chen et al. 2018, §2). a(t) = ∂L/∂y(t) solves the linear adjoint equation, and
    dL/dθ = ∫ aᵀ ∂f/∂θ dt. It is "optimise then discretise": the integral is discretised afresh, so it approximates the
    gradient of the continuous loss and differs from back-propagation through the solver by a discretisation error of
    the method's order; the backward path also re-integrates y, which drifts from the stored forward path.

    Hand-derived: the constant field (W1 = 0, b1 = 0, b2 = −1) from y0 = 0 to ts = [0, 2] against a measurement of −3:
    a is 2(ŷ − Y) = 2 over the whole interval and dL/db2 = ∫ a dt = 4, exactly back-propagation's answer, because ∂f/∂y = 0.
    """
    Yh = ode_solve(net, y0, u, ts, steps, method)
    Y, w = np.asarray(Y, float), np.asarray(w, float)
    ts, u = np.asarray(ts, float), np.asarray(u, float)
    ts = np.broadcast_to(ts, (len(Yh), ts.shape[-1])) if ts.ndim == 1 else ts
    grads = [{k: np.zeros_like(P[k]) for k in KEYS} for P in net["blocks"]]
    y, a = Yh[:, -1].copy(), np.zeros((len(Yh), Yh.shape[2]))
    n_sub = (ts.shape[1] - 1) * steps

    def deriv(yy, aa, b, scale):
        """dy/dt, da/dt and the parameter increment (−h·coeff)·aᵀ∂f/∂θ, scaled per patient before summing."""
        k, (Z, t, P) = field_forward(net, yy, u, b, True)
        ga = (aa @ P["W2"].T) * (1 - t * t)
        gy, gs, a_s = ga @ P["W1"].T[:, :aa.shape[1]], ga * scale, aa * scale
        return k, -gy, {"W1": Z.T @ gs, "b1": gs.sum(0), "W2": t.T @ a_s, "b2": a_s.sum(0)}

    for j in range(ts.shape[1] - 1, 0, -1):
        a = a + 2 * w[:, j] * (Yh[:, j] - Y[:, j]) / w.sum()
        h = -((ts[:, j] - ts[:, j - 1]) / steps)[:, None]
        for s in range(steps):
            b = (j - 1) * steps + (steps - 1 - s)
            G = grads[b % len(grads)]
            if method == "euler":
                k, da, gp = deriv(y, a, b, -h)
                for key in KEYS:
                    G[key] += gp[key]
            else:
                ks = []
                for frac, c in ((None, 1 / 6), (0.5, 1 / 3), (0.5, 1 / 3), (1.0, 1 / 6)):
                    k, da, gp = deriv(y if frac is None else y + h * frac * ks[-1][0],
                                      a if frac is None else a + h * frac * ks[-1][1], b, -h * c)
                    ks.append((k, da))
                    for key in KEYS:
                        G[key] += gp[key]
                k = (ks[0][0] + 2 * ks[1][0] + 2 * ks[2][0] + ks[3][0]) / 6
                da = (ks[0][1] + 2 * ks[1][1] + 2 * ks[2][1] + ks[3][1]) / 6
            y, a = y + h * k, a + h * da
    return {"loss": float((w * (Yh - Y) ** 2).sum() / w.sum()), "grads": grads}


def _params(net):
    return [P[k] for P in net["blocks"] for k in KEYS]


def ode_fit(net: dict, data, val, epochs: int = 100, batch: int = 64, lr: float = 0.01, steps: int = 1,
            method: str = "rk4", seed: int = SEED, grad: str = "backprop") -> dict:
    """Fit the rate-of-change network by Adam, keeping the epoch whose held-back loss is lowest.

    🗣️ Plain: nudge the rule's weights a few patients at a time, over and over, and keep the version that fits
    patients held back from the fitting best — not the one that fits the patients it learned from best.
    💻 Developer: data = val = (y0, u, ts, Y, w). Per epoch a fresh permutation from default_rng(seed); per batch
    ode_loss_grad (or adjoint_grad when grad='adjoint') then adam_step with step lr falling linearly to 0 over the
    epochs. Returns {'net' (the best epoch's weights), 'val' (held-back loss per epoch, starting before training),
    'train', 'best'}. O(epochs · n · J · steps · H · (d + m)).
    🔬 Technical: the objective is not convex and Adam has no convergence guarantee here (Reddi et al. 2018); the
    epoch is chosen on the held-back patients, so their loss is optimistic for fresh patients. The solver's step length
    is part of the model: weights fitted at one step do not integrate to the same path at another.

    Hand-derived: on noiseless data from dy/dt = −0.3y the fitted field drives the held-back loss below 1% of the
    starting field's, which predicts no change at all.
    """
    y0, u, ts, Y, w = (np.asarray(a, float) for a in data)
    rng, state, best = np.random.default_rng(seed), {}, copy.deepcopy(net)
    v0 = ode_loss(net, *val, steps=steps, method=method)
    hist_v, hist_t, lo, where = [v0], [], v0, 0
    for e in range(epochs):
        order, tl = rng.permutation(len(y0)), []
        for s in range(0, len(order), batch):
            i = order[s:s + batch]
            out = (adjoint_grad if grad == "adjoint" else ode_loss_grad)(net, y0[i], u[i], ts[i], Y[i], w[i], steps, method)
            tl.append(out["loss"])
            adam_step(_params(net), [G[k] for G in out["grads"] for k in KEYS], state, lr=lr * (1 - e / epochs))
        hist_t.append(float(np.mean(tl)))
        hist_v.append(ode_loss(net, *val, steps=steps, method=method))
        if hist_v[-1] < lo:
            lo, where, best = hist_v[-1], e + 1, copy.deepcopy(net)
    return {"net": best, "val": np.array(hist_v), "train": np.array(hist_t), "best": where}
