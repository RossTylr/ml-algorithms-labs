"""shared.methods.diffusion — diffusion models and flow matching from scratch in NumPy: noise schedules, the exact score of
a finite set of cases, one small denoising network, and the reverse walk (DDPM, DDIM and everything between).

One dial runs through this module: the *angle* a, from 0 (the clean case) to pi/2 (pure noise). A noised case is
cos(a)·x0 + sin(a)·e with e ~ N(0, I). A schedule says how the angle grows with time t in [0, 1]. DDPM, DDIM, score-based
models and flow matching differ in the schedule, the loss weight and the walk, not in this picture."""
from __future__ import annotations

import numpy as np

from .adversarial import _backward, _flat, _forward, _net
from .autoencoders import adam_step

__all__ = ["noise_angle", "add_noise", "exact_denoiser", "score_from_clean", "reverse_step", "reverse_walk",
           "diffusion_loss_grad", "diffusion_fit", "diffusion_clean", "diffusion_loss", "diffusion_sample"]

SEED = 42
SCHEDULES = ("linear", "cosine", "line")


def noise_angle(t, schedule: str = "cosine") -> np.ndarray:
    """How far the dial has turned from clean (0) to pure noise (pi/2 = 1.571) at time t.

    🗣️ Plain: a schedule is a timetable for spoiling a picture: how much snow has fallen by one tenth of the way, by half
    way, and so on. Different timetables end in the same blizzard but spend their time at different depths of snow.
    💻 Developer: 'linear': arccos(exp(−½(0.1t + 9.95t²))), DDPM's rising noise rate; 'cosine': πt/2; 'line':
    arctan2(t, 1 − t), flow matching's straight line. Elementwise; O(size).
    🔬 Technical: cos²a = ᾱ(t). 'linear' is the VP SDE of Song et al. (2021) with β(t) = 0.1 + 19.9t (their Appendix C), so
    ᾱ = exp(−∫β); it ends at cos a = 0.0066, not 0. 'cosine' is Nichol and Dhariwal (2021) without their small offset.
    'line' is x_t = (1 − t)x0 + t·e (Lipman et al. 2023), rescaled by 1/√((1 − t)² + t²) to unit noise-plus-signal power.

    Hand-derived: at t = 0.5, 'cosine' and 'line' both give π/4 (equal parts); 'linear' gives arccos(e^−1.26875) = 1.2858.
    """
    t = np.asarray(t, float)
    if schedule == "linear":
        return np.arccos(np.exp(-0.5 * (0.1 * t + 9.95 * t ** 2)))
    if schedule == "cosine":
        return np.pi * t / 2
    if schedule == "line":
        return np.arctan2(t, 1 - t)
    raise ValueError(f"schedule must be one of {SCHEDULES}")


def add_noise(X, angle, e) -> np.ndarray:
    """The forward walk in one jump: mix a clean case with noise.

    🗣️ Plain: turn the picture down and the snow up, by amounts set by one dial.
    💻 Developer: cos(a)·X + sin(a)·e; angle is one number or one per row. O(size).
    🔬 Technical: the marginal kernel N(√ᾱ·x0, (1 − ᾱ)I) of the VP process (Ho et al. 2020, eq. 4).

    Hand-derived: x = 2, tan a = 3/4, e = 1: 0.8·2 + 0.6·1 = 2.2.
    """
    X = np.asarray(X)
    a = np.asarray(angle, dtype=X.dtype if X.dtype.kind == "f" else float)
    a = a.reshape(-1, *[1] * (X.ndim - 1)) if a.ndim else a
    return np.cos(a) * X + np.sin(a) * e


def exact_denoiser(X_noisy, angle: float, data) -> np.ndarray:
    """The best possible guess of the clean case, when the only cases that exist are the rows of data.

    🗣️ Plain: ask how well each known patient, once spoiled this much, would explain what we see, and average the known
    patients in proportion. In deep snow every patient explains it equally, so the guess is the average patient; in light
    snow one patient explains it far better than the rest, so the guess is that patient.
    💻 Developer: weights softmax(−‖x − cos(a)·dᵢ‖²/(2 sin²a)) over rows dᵢ, times data. O(n·m·p) time, O(n·m) memory.
    🔬 Technical: E[x0 | x_a] under the empirical distribution. It is the exact minimiser of the denoising loss over all
    functions, so a network that reached it would, walked backwards, return the training cases themselves.

    Hand-derived: patients −1 and +1, tan a = 3/4, x = 0.36: log-odds 2·0.36·0.8/0.36 = 1.6 for +1, so the guess is
    tanh(0.8) = 0.6640.
    """
    X, D = np.asarray(X_noisy, float), np.asarray(data, float)
    c, s2 = np.cos(angle), np.sin(angle) ** 2
    logw = (X @ D.T * c - 0.5 * c * c * (D ** 2).sum(1)) / s2
    w = np.exp(logw - logw.max(1, keepdims=True))
    return (w / w.sum(1, keepdims=True)) @ D


def score_from_clean(X_noisy, clean, angle) -> np.ndarray:
    """The score: the arrow at each noisy case that points uphill, towards where noised cases are more common.

    🗣️ Plain: at every spot on a foggy map, an arrow pointing the way the crowd thickens fastest. Knowing the best guess of
    the clean picture is the same as knowing the arrow.
    💻 Developer: (cos(a)·clean − x)/sin²(a). O(size).
    🔬 Technical: ∇ log p_a(x) = (cos a·E[x0 | x] − x)/sin²a, Tweedie's formula for the VP kernel; exact when clean is the
    exact conditional mean.

    Hand-derived: x = 0.36, clean = 0.6640, tan a = 3/4: (0.5312 − 0.36)/0.36 = 0.4756.
    """
    X, a = np.asarray(X_noisy, float), np.asarray(angle, float)
    a = a.reshape(-1, 1) if a.ndim else a
    return (np.cos(a) * np.asarray(clean) - X) / np.sin(a) ** 2


def reverse_step(X_noisy, clean, angle: float, angle_next: float, fresh: float = 0.0, z=None) -> np.ndarray:
    """One step back from more noise to less, given a guess of the clean case.

    🗣️ Plain: guess the clean picture and the snow on it, then rebuild the picture with a little less snow. DDIM puts back
    the same snow; DDPM swaps part of it for fresh snow at every step.
    💻 Developer: e = (x − cos(a)·clean)/sin(a); s = fresh·sin(b)/sin(a)·√(1 − cos²a/cos²b), b = angle_next; returns
    cos(b)·clean + √(sin²b − s²)·e + s·z. fresh = 0 needs no z. O(size).
    🔬 Technical: Song, Meng and Ermon (2021), eqs. 12 and 16. fresh = 1 is DDPM's ancestral step with the posterior variance; fresh =
    0 is DDIM, a first-order step of the probability-flow ODE, and equals an Euler step of flow matching when both ends
    lie on the straight line.

    Hand-derived: x = 1, clean = 0.5, from tan a = 4/3 to tan b = 3/4: e = (1 − 0.3)/0.8 = 0.875; DDIM 0.8·0.5 + 0.6·0.875 =
    0.925. DDPM's s = 0.6/0.8·√(1 − 0.36/0.64) = 0.4961, kept part √(0.36 − 0.2461) = 0.3375, so 0.4 + 0.2953 + 0.4961z.
    """
    ca, sa, cb, sb = np.cos(angle), np.sin(angle), np.cos(angle_next), np.sin(angle_next)
    e = (X_noisy - ca * clean) / sa
    s = fresh * sb / sa * np.sqrt(max(0.0, 1 - (ca / cb) ** 2))
    out = cb * clean + np.sqrt(max(0.0, sb ** 2 - s ** 2)) * e
    return out + s * z if s > 0 else out


def reverse_walk(denoiser, X_start, steps: int = 50, schedule: str = "cosine", fresh: float = 0.0, seed: int = SEED,
                 path: bool = False):
    """The whole walk from noise back to cases.

    🗣️ Plain: start from pure snow and take the step above again and again until no snow is left.
    💻 Developer: denoiser(x, angle) → guess of the clean case. Times 1, 1 − 1/steps, ..., 0 become angles by the schedule.
    Returns the last x, or every x (steps + 1 of them, start first) with path=True. One denoiser call per step.
    🔬 Technical: discretises the reverse-time SDE (fresh = 1) or its probability-flow ODE (fresh = 0); both share the
    marginals p_a only in the limit of small steps and with the exact score (Song et al. 2021, eqs. 6 and 13).

    Hand-derived: if the denoiser always answers 3, every walk ends at exactly 3, in any number of steps.
    """
    rng, x = np.random.default_rng(seed), np.asarray(X_start)
    a, seen = noise_angle(np.linspace(1, 0, steps + 1), schedule), [x]
    for here, there in zip(a[:-1], a[1:]):
        z = rng.standard_normal(x.shape).astype(x.dtype) if fresh else None
        x = reverse_step(x, denoiser(x, float(here)), float(here), float(there), fresh, z).astype(x.dtype)
        if path:
            seen.append(x)
    return seen if path else x


# ── the network ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _dial(angle, dtype) -> np.ndarray:
    """The angle as eight numbers the network can read: cos and sin of a, 2a, 4a and 8a."""
    a = np.asarray(angle, float).reshape(-1, 1) * np.array([1, 2, 4, 8])
    return np.hstack([np.cos(a), np.sin(a)]).astype(dtype)


def _straight(model, a):
    """What the straight-line (Gaussian) answer gives at angle a, one column per axis: input scale, gain, output scale."""
    if not model["linear"]:
        return 1.0, 0.0, 1.0
    c, s, w = np.cos(a), np.sin(a), model["spread"]
    v = c * c * w + s * s + 1e-6
    return 1 / np.sqrt(v), c * s * (1 - w) / v, np.sqrt(w / v)


def _turn(model, X, angle):
    """The estimate u of cos(a)·e − sin(a)·x0 (X in the model's axes), and what is needed to go backwards."""
    a = np.broadcast_to(np.asarray(angle, X.dtype), len(X)).reshape(-1, 1)
    into, gain, out = _straight(model, a)
    acts, slopes = _forward(model["net"], np.hstack([X * into, _dial(a, X.dtype)]))
    return gain * X + out * acts[-1], acts, slopes, out


def _weight(a, target):
    if target == "noise":
        return np.cos(a) ** 2
    if target == "velocity":
        return (np.cos(a) + np.sin(a)) ** 2
    raise ValueError("target must be 'noise' or 'velocity'")


def diffusion_loss_grad(model: dict, X, angle, e, target: str = "noise") -> dict:
    """The denoising loss on one batch, and its gradient for every weight.

    🗣️ Plain: spoil each patient by a known amount, ask the network what was added, and mark it on the gap.
    💻 Developer: X standardised, in the model's axes. x = cos(a)X + sin(a)e; u aims at cos(a)e − sin(a)X; loss = mean
    w(a)·(u − aim)², with w = cos²a for target='noise' and (cos a + sin a)² for 'velocity'. Returns 'loss', 'grads'.
    O(batch·weights).
    🔬 Technical: at fixed x, an error d in u is an error cos(a)·d in e, −sin(a)·d in x0 and (cos a + sin a)·d in e − x0.
    So 'noise' is DDPM's simple loss (Ho et al. 2020, eq. 14) and 'velocity' the flow-matching loss ‖v − (e − x0)‖²
    (Lipman et al. 2023), written for one network. The exact conditional mean minimises both.

    Hand-derived: a net of zeros without the straight-line part, X = 2, e = 1, tan a = 3/4: aim 0.8 − 1.2 = −0.4; 'noise'
    0.64·0.16 = 0.1024; 'velocity' 1.96·0.16 = 0.3136.
    """
    X = np.asarray(X)
    a = np.asarray(angle, dtype=X.dtype).reshape(-1, 1)
    u, acts, slopes, scale = _turn(model, add_noise(X, a.ravel(), e), a.ravel())
    gap = u - (np.cos(a) * e - np.sin(a) * X)
    w = _weight(a, target)
    grads, _, _ = _backward(model["net"], acts, slopes, (2 * w * gap * scale / gap.size).astype(X.dtype))
    return {"loss": float(np.mean(w * gap ** 2)), "grads": grads}


def diffusion_fit(X, schedule: str = "cosine", target: str = "noise", hidden: int = 512, depth: int = 3, steps: int = 6000,
                  lr: float = 1e-3, batch_size: int = 128, linear: bool = True, seed: int = SEED, every: int = 0,
                  watch=None) -> dict:
    """Train a network to take noise off, at every depth of noise at once.

    🗣️ Plain: show a trainee the same patients again and again under a different, known amount of snow each time, and have
    them say what the snow was. There is no opponent and no game: every round has a right answer.
    💻 Developer: X (n × p) is centred by column and divided by one overall SD. linear=True turns it to its principal axes
    (variances w) and lets the net correct the straight-line answer: u = g(a)·x + √(w/v)·net(x/√v, a), v = w·cos²a +
    sin²a, g = cos(a)sin(a)(1 − w)/v. Net [p + 8, hidden × depth, p], leaky ReLU. Each step: a batch drawn with
    replacement, t ~ U(0, 1), a = noise_angle(t, schedule), one Adam step on diffusion_loss_grad, lr falling in a
    straight line to 0. watch(step, model) every `every` steps and at the end. O(steps·batch·weights); float32.
    🔬 Technical: denoising score matching (Vincent 2011; Song et al. 2021, eq. 7). The schedule is an importance
    weight: training effort at angle a is w(a) times the density of a when t is uniform. The straight-line part is the
    exact answer when the data are Gaussian with this mean and covariance; the scales are the per-axis form of Karras et
    al. (2022).

    Hand-derived: X = [[0], [2]], steps = 0: mean 1, scale 1, variance along the one axis 1 (divisor n).
    """
    X = np.asarray(X, float)
    _weight(0.0, target)
    rng, p, mean = np.random.default_rng(seed), X.shape[1], X.mean(0)
    scale = float((X - mean).std()) or 1.0
    H = (X - mean) / scale
    w, V = np.linalg.eigh(H.T @ H / len(H)) if linear else (np.ones(p), np.eye(p))
    model = {"mean": mean, "scale": scale, "schedule": schedule, "target": target, "linear": linear, "axes": V,
             "spread": np.maximum(w, 0).astype(np.float32), "net": _net([p + 8] + [hidden] * depth + [p], rng), "history": []}
    model["net"][-1][0] *= 0.1
    H, params, state = (H @ V).astype(np.float32), _flat(model["net"]), {}
    for i in range(steps + 1):
        if every and watch is not None and (i % every == 0 or i == steps):
            model["history"].append(watch(i, model))
        if i == steps:
            break
        x = H[rng.integers(0, len(H), batch_size)]
        a = noise_angle(rng.random(batch_size), schedule)
        out = diffusion_loss_grad(model, x, a, rng.standard_normal(x.shape, dtype=np.float32), target)
        adam_step(params, _flat(out["grads"]), state, lr * (1 - i / steps))
    return model


def _inside(model, X):
    return (((np.asarray(X, float) - model["mean"]) / model["scale"]) @ model["axes"]).astype(np.float32)


def _outside(model, H):
    return (H.astype(float) @ model["axes"].T) * model["scale"] + model["mean"]


def diffusion_clean(model: dict, X_noisy, angle) -> np.ndarray:
    """The network's guess of the clean case, for noised cases in the model's own standardised axes.

    🗣️ Plain: hand the trainee a snowy picture and the depth of the snow; get back the picture they think is underneath.
    💻 Developer: cos(a)·x − sin(a)·u(x, a); angle one number or one per row. O(n·weights).
    🔬 Technical: estimates E[x0 | x_a]; pass it to score_from_clean for the score.

    Hand-derived: a net of zeros without the straight-line part returns cos(a)·x.
    """
    X = np.asarray(X_noisy, np.float32)
    a = np.asarray(angle, np.float32)
    u = _turn(model, X, a)[0]
    a = a.reshape(-1, 1) if a.ndim else a
    return np.cos(a) * X - np.sin(a) * u


def diffusion_loss(model: dict, X, angles=None, seed: int = SEED) -> np.ndarray:
    """How far the network's guesses miss, on any patients, at each of several depths of noise.

    🗣️ Plain: test the trainee on patients of your choice, the ones they trained on or new ones, and compare.
    💻 Developer: for each angle, mean (u − aim)² over X with one fixed draw of noise; default ten angles, evenly spaced
    from π/40 to 19π/40. Returns one number per angle. O(len(angles)·n·weights).
    🔬 Technical: an unweighted Monte Carlo estimate of the denoising loss; its floor is E Var(aim | x), not 0.

    Hand-derived: a net of zeros without the straight-line part, X equal to the mean: aim cos(a)·e, so the loss is
    cos²(a) times the mean of e².
    """
    H = _inside(model, X)
    angles = (np.arange(10) + 0.5) * np.pi / 20 if angles is None else np.atleast_1d(angles)
    e = np.random.default_rng(seed).standard_normal(H.shape, dtype=np.float32)
    return np.array([np.mean((_turn(model, add_noise(H, a, e), a)[0] - (np.cos(a) * e - np.sin(a) * H)) ** 2)
                     for a in angles])


def diffusion_sample(model: dict, n: int = 1000, steps: int = 50, fresh: float = 0.0, schedule: str | None = None,
                     seed: int = SEED, Z=None, path: bool = False):
    """Invent n cases: draw pure noise and walk it back with the trained network, in the units of the data.

    🗣️ Plain: start each invented patient as pure snow and let the trainee clear it a little at a time.
    💻 Developer: reverse_walk with diffusion_clean; schedule defaults to the one trained on but any will do, as the
    network reads the angle. fresh = 1 DDPM, 0 DDIM. Z (n × p) gives the starting noise. path=True returns every step.
    O(steps·n·weights).
    🔬 Technical: starts from N(0, I), the exact end point for 'cosine' and 'line'; for 'linear' the true end point keeps
    0.0066 of the signal, which is ignored.

    Hand-derived: a net of zeros without the straight-line part, one step from pi/2 to 0: clean = cos(pi/2)·x = 0, so
    every case is the mean.
    """
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, len(model["mean"])), dtype=np.float32) if Z is None else np.asarray(Z, np.float32)
    out = reverse_walk(lambda x, a: diffusion_clean(model, x, a), Z, steps, schedule or model["schedule"], fresh, seed + 1, path)
    return [_outside(model, x) for x in out] if path else _outside(model, out)
