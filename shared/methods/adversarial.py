"""shared.methods.adversarial — generative adversarial networks from scratch in NumPy: the two-player game, its two scores
(the log loss of Goodfellow et al. 2014 and the Wasserstein critic), a slope penalty worked by hand, and a CycleGAN.

Names used here: the *maker* is the generator, the *judge* is the discriminator (or critic). Nets are lists of [W, b],
leaky-ReLU (slope 0.2) on every layer but the last."""
from __future__ import annotations

import numpy as np

from .autoencoders import adam_step

__all__ = ["optimal_judge", "js_divergence", "wasserstein_1d", "two_number_game", "judge_loss_grad", "maker_loss_grad",
           "gan_fit", "gan_sample", "judge_score", "cycle_loss_grad", "cycle_fit", "cycle_translate"]

SEED = 42
LEAK = 0.2


# ── private: a small net, forwards and backwards ──────────────────────────────────────────────────────────────────────
def _net(sizes, rng) -> list:
    """[W, b] per layer, float32; W ~ N(0, 2/((1 + LEAK²)·fan-in)) (He), b = 0."""
    return [[rng.normal(0, np.sqrt(2 / ((1 + LEAK ** 2) * a)), (a, b)).astype(np.float32), np.zeros(b, np.float32)]
            for a, b in zip(sizes[:-1], sizes[1:])]


def _forward(net, H) -> tuple[list, list]:
    """Every layer's output, input first, and the slope (1 or LEAK) of each hidden unit."""
    acts, slopes = [H], []
    for i, (W, b) in enumerate(net):
        H = H @ W + b
        if i < len(net) - 1:
            s = np.where(H > 0, 1, LEAK).astype(H.dtype)
            slopes.append(s)
            H = H * s
        acts.append(H)
    return acts, slopes


def _backward(net, acts, slopes, d) -> tuple[list, np.ndarray, list]:
    """Gradients [dW, db] per layer, the gradient at the input, and the signal at each layer, given dLoss/dOutput."""
    grads, signal = [None] * len(net), [None] * len(net)
    for i in reversed(range(len(net))):
        if i < len(net) - 1:
            d = d * slopes[i]
        signal[i] = d
        grads[i] = [acts[i].T @ d, d.sum(0)]
        d = d @ net[i][0].T
    return grads, d, signal


def _flat(net) -> list:
    return [a for layer in net for a in layer]


def _sigmoid(u) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(u, -50, 50)))


def _copy(net) -> list:
    return [[a.copy() for a in layer] for layer in net]


def _loss_name(loss):
    if loss not in ("log", "wasserstein"):
        raise ValueError("loss must be 'log' or 'wasserstein'")


# ── the two scores, on known distributions ────────────────────────────────────────────────────────────────────────────
def optimal_judge(p_data, p_made) -> np.ndarray:
    """The best possible judge when both distributions are known: the chance that a case seen here is real.

    🗣️ Plain: if 3 real patients and 1 invented one have a value like this, the best guess is 3 in 4 that the next one
    with this value is real. Where real and invented are equally common the best judge can only toss a coin.
    💻 Developer: p_data / (p_data + p_made), elementwise; nan where both are 0. O(size).
    🔬 Technical: Goodfellow et al. (2014), Proposition 1: for fixed G, D*(x) = p_data(x) / (p_data(x) + p_g(x))
    maximises V(D, G), because a·log y + b·log(1 − y) peaks at y = a/(a + b).

    Hand-derived: p_data = [0.6, 0.4, 0], p_made = [0.2, 0.4, 0.4] → [0.75, 0.5, 0].
    """
    p, q = np.asarray(p_data, float), np.asarray(p_made, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return p / (p + q)


def js_divergence(p_data, p_made) -> float:
    """Jensen–Shannon divergence between two sets of shares, in nats: 0 when equal, log 2 when they never overlap.

    🗣️ Plain: how far the two crowds can be told apart, on a scale from 0 (not at all) to 0.693 (always). Two crowds
    that never overlap score 0.693 whether they stand a step apart or a mile apart.
    💻 Developer: shares are normalised to sum to 1; ½·KL(p‖m) + ½·KL(q‖m), m = (p + q)/2, with 0·log 0 = 0. O(size).
    🔬 Technical: with the optimal judge the maker's criterion is C(G) = −log 4 + 2·JSD(p_data‖p_g) (Goodfellow et al.
    2014, eq. 6). JSD is bounded by log 2 and constant on disjoint supports, so it then gives the maker no slope.

    Hand-derived: [1, 0] against [0, 1] → log 2 = 0.6931; [1, 0] against [0.5, 0.5] → ½·log(4/3) + ¼·log(2/3) +
    ¼·log 2 = 0.2158.
    """
    p, q = np.asarray(p_data, float).ravel(), np.asarray(p_made, float).ravel()
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(a):
        k = a > 0
        return float(np.sum(a[k] * np.log(a[k] / m[k])))
    return 0.5 * kl(p) + 0.5 * kl(q)


def wasserstein_1d(x, y) -> float:
    """Earth mover's (Wasserstein-1) distance between two samples of one number.

    🗣️ Plain: line both groups up from smallest to largest, pair them off, and average how far each pair is apart: the
    average distance each invented patient would have to be moved to match the real ones.
    💻 Developer: equal sizes: mean |sort(x) − sort(y)|; otherwise the integral of |F_x − F_y|. O(n log n).
    🔬 Technical: W1(p, q) = inf over couplings of E|x − y| = ∫|F_p − F_q| = sup over 1-Lipschitz f of E_p f − E_q f
    (Kantorovich–Rubinstein), the form a critic network approximates (Arjovsky et al. 2017).

    Hand-derived: [0, 1] against [2, 3] → 2; [0, 1] against [0, 3] → 1; [0] against [0, 1] → 0.5.
    """
    x, y = np.sort(np.ravel(x).astype(float)), np.sort(np.ravel(y).astype(float))
    if len(x) == len(y):
        return float(np.mean(np.abs(x - y)))
    v = np.sort(np.r_[x, y])
    Fx, Fy = (np.searchsorted(a, v[:-1], side="right") / len(a) for a in (x, y))
    return float(np.sum(np.abs(Fx - Fy) * np.diff(v)))


def two_number_game(maker: float = 1.0, judge: float = 0.0, rate: float = 0.5, steps: int = 10, alternate: bool = False,
                    penalty: float = 0.0) -> np.ndarray:
    """The smallest adversarial game: one number for the maker, one for the judge, real patients all at 0.

    🗣️ Plain: the maker stands `maker` steps from the right spot. The judge points a finger: which way does "invented"
    lie? Each round the maker steps the way the finger says and the judge re-aims at where the maker was. Each reacts to
    the other, so they circle the right spot and need not settle on it.
    💻 Developer: judge's score is judge·x; real x = 0, made x = maker. Simultaneous: maker += rate·judge; judge −=
    rate·(old maker + penalty·judge). alternate=True lets the maker move after the judge, on its new value. Returns
    (steps + 1) × 2, [maker, judge] per round. O(steps).
    🔬 Technical: the Dirac-GAN of Mescheder et al. (2018) with a linear (Wasserstein) loss. Simultaneous gradient steps
    multiply maker² + judge² by exactly 1 + rate² each round, so they spiral outwards at every rate; alternating steps
    stay on a bounded orbit for rate < 2; penalty > 0 damps the spiral and, for small enough rate, gives convergence.

    Hand-derived: from (1, 0) at rate 0.5: (1, −0.5), (0.75, −1), (0.25, −1.375); squared distances 1, 1.25, 1.5625,
    1.953125. Alternating: (0.75, −0.5), then (0.3125, −0.875).
    """
    out = [(float(maker), float(judge))]
    for _ in range(steps):
        m, j = out[-1]
        j2 = j - rate * (m + penalty * j)
        out.append((m + rate * (j2 if alternate else j), j2))
    return np.array(out)


# ── the game's gradients ──────────────────────────────────────────────────────────────────────────────────────────────
def judge_loss_grad(judge: list, X_real, X_made, loss: str = "log", penalty: float = 0.0, mix=None) -> dict:
    """The judge's loss on a batch of real and made cases, and its gradient, with an optional penalty on its slope.

    🗣️ Plain: the judge is marked on telling real from invented. The *slope penalty* fines it for being too sudden: a
    small change in a picture should not swing its verdict wildly.
    💻 Developer: u = judge(x). 'log': mean log(1 + e^−u_real) + mean log(1 + e^u_made). 'wasserstein': mean u_made −
    mean u_real. penalty·mean((‖∇ₓu(x̂)‖ − 1)²) is added at x̂ = mix·real + (1 − mix)·made (mix: one number per row,
    default 0.5). Returns 'loss' (without the penalty), 'penalty', 'grads'. Three passes; O(batch·weights).
    🔬 Technical: −V(D, G) with D = σ(u) (Goodfellow et al. 2014, eq. 1); the critic and gradient penalty of Gulrajani et
    al. (2017). A leaky-ReLU net is piecewise linear, so its second derivative is 0 almost everywhere and the penalty's
    gradient is one further forward pass of ∂P/∂(∇ₓu) with the slopes held fixed.

    Hand-derived: one layer, u = 2x, real 1, made 0. 'wasserstein' loss −2, dW = −1; penalty 10·(2 − 1)² = 10, dW gains
    20. 'log' loss log(1 + e^−2) + log 2 = 0.8201, dW = σ(2) − 1 = −0.1192.
    """
    _loss_name(loss)
    R, F = np.asarray(X_real), np.asarray(X_made)
    acts, slopes = _forward(judge, np.vstack([R, F]))
    r, f = acts[-1][:len(R)], acts[-1][len(R):]
    if loss == "log":
        d = np.vstack([(_sigmoid(r) - 1) / len(R), _sigmoid(f) / len(F)])
        value = float(np.mean(np.logaddexp(0, -r)) + np.mean(np.logaddexp(0, f)))
    else:
        d = np.vstack([np.full_like(r, -1 / len(R)), np.full_like(f, 1 / len(F))])
        value = float(f.mean() - r.mean())
    grads, _, _ = _backward(judge, acts, slopes, d.astype(acts[-1].dtype))
    fine = 0.0
    if penalty:
        mix = np.asarray(0.5 if mix is None else mix, dtype=R.dtype)
        x = mix * R + (1 - mix) * F
        acts, slopes = _forward(judge, x)
        _, g, signal = _backward(judge, acts, slopes, np.ones_like(acts[-1]))
        size = np.sqrt((g ** 2).sum(1, keepdims=True) + 1e-12)
        fine = float(penalty * np.mean((size - 1) ** 2))
        t = 2 * penalty * (size - 1) * g / size / len(x)
        for i, (W, _) in enumerate(judge):
            grads[i][0] = grads[i][0] + t.T @ signal[i]
            t = t @ W
            if i < len(judge) - 1:
                t = t * slopes[i]
    return {"loss": value, "penalty": fine, "grads": grads}


def _push(judge, X, loss) -> tuple[float, np.ndarray]:
    """The maker's loss on cases X, and its gradient with respect to X."""
    acts, slopes = _forward(judge, X)
    u = acts[-1]
    if loss == "log":
        value, d = float(np.mean(np.logaddexp(0, -u))), (_sigmoid(u) - 1) / len(u)
    else:
        value, d = float(-u.mean()), np.full_like(u, -1 / len(u))
    _, dX, _ = _backward(judge, acts, slopes, d.astype(u.dtype))
    return value, dX


def maker_loss_grad(maker: list, judge: list, Z, loss: str = "log", grain=None, log_sd=None) -> dict:
    """The maker's loss on noise Z, and its gradient: how to change what it draws so that the judge calls it real.

    🗣️ Plain: the maker never sees a real picture. It only learns which way to change each of its own pictures to win a
    better mark from the judge.
    💻 Developer: x = maker(Z) + grain·exp(log_sd) (grain and log_sd optional: learned pixel noise); u = judge(x).
    'log': mean log(1 + e^−u); 'wasserstein': −mean u. Returns 'loss', 'grads', 'd_log_sd', 'made'. The judge's weights
    get no gradient. O(batch·weights of both).
    🔬 Technical: the non-saturating maker loss −E log D(G(z)), which Goodfellow et al. (2014, section 3) use in place
    of E log(1 − D(G(z))) because the latter is nearly flat when D rejects with confidence. It has the same fixed point.

    Hand-derived: maker x = 1·z, judge u = 1·x, z = 1: 'log' loss log(1 + e^−1) = 0.3133, dW = σ(1) − 1 = −0.2689;
    'wasserstein' loss −1, dW = −1.
    """
    _loss_name(loss)
    acts, slopes = _forward(maker, np.asarray(Z))
    X = acts[-1]
    noise = None if grain is None else grain * np.exp(log_sd)
    X = X if noise is None else X + noise
    value, dX = _push(judge, X, loss)
    grads, _, _ = _backward(maker, acts, slopes, dX)
    return {"loss": value, "grads": grads, "d_log_sd": None if noise is None else (dX * noise).sum(0), "made": X}


def gan_fit(X, k: int = 16, hidden: int = 128, steps: int = 6000, loss: str = "log", judge_steps: int = 1,
            maker_steps: int = 1, penalty: float = 0.0, clip: float = 0.0, lr: float = 2e-4, anneal: bool = False,
            grain: bool = False, batch_size: int = 64, seed: int = SEED, every: int = 0, watch=None,
            start: dict | None = None) -> dict:
    """Train a generative adversarial network: a maker that turns noise into cases, and a judge that tries to spot them.

    🗣️ Plain: a forger and an inspector learn together. Each round the inspector studies some real and some forged
    pictures, then the forger adjusts so as to fool that inspector.
    💻 Developer: X (n × p) is centred by column and divided by one overall SD. Maker [k, hidden, hidden, p], judge [p,
    hidden, hidden, 1]. Each of `steps` rounds: judge_steps Adam steps on judge_loss_grad (then weights clipped to
    ±clip if clip > 0), then maker_steps on maker_loss_grad. Adam(lr, b1 = 0.5); anneal=True lowers lr in a straight line
    to 0. grain=True adds learned pixel noise. watch(round, made, model) is called every `every` rounds, and at the
    end, on 2,000 made cases from one fixed noise draw; its results are in history['watch']. start continues from
    another fit's weights with fresh Adam averages. O(steps·batch·weights); float32.
    🔬 Technical: Algorithm 1 of Goodfellow et al. (2014) with the non-saturating maker loss and Adam; with
    loss='wasserstein', WGAN-GP (penalty) or WGAN (clip). Convergence to p_data is proved for updates in function space
    with an optimal judge each round, not for these alternating steps on network weights.

    history['value']: on those fixed made cases and up to 2,000 real ones, 'log': E log D(x) + E log(1 − D(G(z))), which
    is −log 4 when the judge can only guess; 'wasserstein': the critic's mean score on real minus on made.

    Hand-derived: with judge_steps = maker_steps = 0 nothing moves: made cases stay maker(Z)·scale + mean.
    """
    _loss_name(loss)
    X = np.asarray(X, float)
    X = X.reshape(-1, 1) if X.ndim == 1 else X
    rng, p = np.random.default_rng(seed), X.shape[1]
    if start is None:
        mean = X.mean(0)
        model = {"mean": mean, "scale": float((X - mean).std()) or 1.0, "k": k, "maker": _net([k, hidden, hidden, p], rng),
                 "judge": _net([p, hidden, hidden, 1], rng), "log_sd": np.full(p, -1.5, np.float32) if grain else None}
    else:
        model = {**start, "maker": _copy(start["maker"]), "judge": _copy(start["judge"]),
                 "log_sd": None if start["log_sd"] is None else start["log_sd"].copy()}
    k, model["loss"], grain = model["k"], loss, model["log_sd"] is not None
    H = ((X - model["mean"]) / model["scale"]).astype(np.float32)
    maker, judge = model["maker"], model["judge"]
    pm, pj = _flat(maker) + ([model["log_sd"]] if grain else []), _flat(judge)
    sm, sj, hist = {}, {}, {"round": [], "value": [], "watch": []}

    def noise(n, r):
        z = r.standard_normal((n, k), dtype=np.float32)
        return z, r.standard_normal((n, p), dtype=np.float32) if grain else None

    def draw(z, e):
        x = _forward(maker, z)[0][-1]
        return x + e * np.exp(model["log_sd"]) if grain else x

    fixed, real = noise(2000, np.random.default_rng(seed + 1)), H[:2000]
    for t in range(steps + 1):
        if every and (t % every == 0 or t == steps):
            made = draw(*fixed)
            hist["round"].append(t)
            hist["value"].append(-judge_loss_grad(judge, real, made, loss)["loss"])
            if watch is not None:
                hist["watch"].append(watch(t, made * model["scale"] + model["mean"], model))
        if t == steps:
            break
        rate = lr * (1 - t / steps) if anneal else lr
        for _ in range(judge_steps):
            xr = H[rng.integers(0, len(H), batch_size)]
            out = judge_loss_grad(judge, xr, draw(*noise(batch_size, rng)), loss, penalty,
                                  rng.random((batch_size, 1), dtype=np.float32))
            adam_step(pj, _flat(out["grads"]), sj, rate, 0.5)
            if clip:
                for a in pj:
                    np.clip(a, -clip, clip, out=a)
        for _ in range(maker_steps):
            z, e = noise(batch_size, rng)
            out = maker_loss_grad(maker, judge, z, loss, e, model["log_sd"])
            adam_step(pm, _flat(out["grads"]) + ([out["d_log_sd"]] if grain else []), sm, rate, 0.5)
    model["history"] = {**hist, "value": np.array(hist["value"])}
    return model


def gan_sample(model: dict, n: int = 1000, seed: int = SEED, Z=None) -> np.ndarray:
    """Draw n invented cases from a fitted maker, in the units of the data.

    🗣️ Plain: hand the forger n fresh random slips and collect what it draws.
    💻 Developer: z ~ N(0, I_k) → maker(z) (+ learned grain) → ·scale + mean. n × p. Z (n × k) gives the
    slips instead of drawing them. O(n·weights).
    🔬 Technical: ancestral sampling from the implicit distribution p_g; its density is never available.

    Hand-derived: a maker whose weights are all 0 returns the mean for every case.
    """
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, model["k"]), dtype=np.float32) if Z is None else np.asarray(Z, np.float32)
    x = _forward(model["maker"], Z)[0][-1]
    if model["log_sd"] is not None:
        x = x + rng.standard_normal(x.shape, dtype=np.float32) * np.exp(model["log_sd"])
    return x.astype(float) * model["scale"] + model["mean"]


def judge_score(model: dict, X) -> np.ndarray:
    """What the judge makes of each case: its chance of being real (log loss) or the critic's raw score (Wasserstein).

    🗣️ Plain: show the inspector a picture and read off how sure it is that the picture is real.
    💻 Developer: σ(judge((X − mean)/scale)) for 'log', the raw output for 'wasserstein'; one number per row.
    🔬 Technical: estimates D*(x) = p_data/(p_data + p_g) for the log loss; a critic's score has no zero and no scale
    of its own, only differences count.

    Hand-derived: a judge whose weights are all 0 says 0.5 for every case (log), 0 (Wasserstein).
    """
    X = np.asarray(X, float)
    X = X.reshape(-1, 1) if X.ndim == 1 else X
    u = _forward(model["judge"], ((X - model["mean"]) / model["scale"]).astype(np.float32))[0][-1].ravel().astype(float)
    return _sigmoid(u) if model["loss"] == "log" else u


# ── CycleGAN ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def _shift(net, X):
    """x + net(x), a translator that starts near 'leave it as it is', and what backpropagation needs."""
    acts, slopes = _forward(net, X)
    return X + acts[-1], acts, slopes


def cycle_loss_grad(there: list, back: list, judge: list, X, weight: float = 10.0, loss: str = "wasserstein") -> dict:
    """One direction of a CycleGAN's maker loss: fool the other side's judge, and be able to translate back.

    🗣️ Plain: translate a picture into the other scanner's style; the other scanner's inspector must believe it, and
    translating it back must return the picture you started with.
    💻 Developer: y = X + there(X); x' = y + back(y); loss = maker loss of judge on y + weight·mean((x' − X)²). Returns
    'fool', 'cycle' (the unweighted mean square), 'grads_there', 'grads_back'. Call it once per direction and add.
    🔬 Technical: Zhu et al. (2017) with a squared rather than absolute cycle term. The adversarial term matches the
    *distribution* of y to the target's; neither term ties y to the right picture for this patient.

    Hand-derived: one pixel, there = 0.5x, back = 0, judge u = y, X = 2, weight 1, Wasserstein: y = 3, x' = 3; fool −3,
    cycle 1; d/dW_there = 2·(−1 + 2) = 2; d/dW_back = 3·2 = 6.
    """
    _loss_name(loss)
    X = np.asarray(X)
    y, a1, s1 = _shift(there, X)
    x2, a2, s2 = _shift(back, y)
    d = 2 * weight * (x2 - X) / X.size
    g_back, d_in, _ = _backward(back, a2, s2, d)
    fool, dy = _push(judge, y, loss)
    g_there, _, _ = _backward(there, a1, s1, d + d_in + dy)
    return {"fool": fool, "cycle": float(np.mean((x2 - X) ** 2)), "grads_there": g_there, "grads_back": g_back}


def cycle_fit(XA, XB, hidden: int = 64, judge_hidden: int = 128, steps: int = 6000, weight: float = 10.0,
              loss: str = "wasserstein", penalty: float = 10.0, judge_steps: int = 3, lr: float = 2e-4,
              batch_size: int = 64, seed: int = SEED) -> dict:
    """Train a CycleGAN: two translators between two unpaired piles of pictures, each checked by its own judge.

    🗣️ Plain: two hospitals, two scanners, no patient scanned on both. One translator turns A's pictures into B's style,
    another turns them back; an inspector at each hospital says whether the incoming pictures look like its own.
    💻 Developer: each side is standardised by its own overall mean and SD. Translators x + net(x), [p, hidden, p], last
    layer started at a tenth of its usual size; judges [p, judge_hidden, judge_hidden, 1]. Each round: judge_steps steps
    per judge, then one Adam step on both translators' summed cycle_loss_grad. lr constant for half of training, then
    falling in a straight line to 0. O(steps·batch·weights).
    🔬 Technical: Zhu et al. (2017) with fully connected nets and the WGAN-GP judge loss. Any pair of mutually inverse maps
    that carries each distribution onto the other is optimal, so the solution is not unique; if pile A holds the
    larger share of lesions, no map that keeps every lesion matches B; if the smaller, matching B means adding lesions.

    Hand-derived: with steps = 0 and the translators' weights set to 0, translation is the straight-line rule
    (x − mean_A)/sd_A·sd_B + mean_B.
    """
    _loss_name(loss)
    sides = [np.asarray(XA, float), np.asarray(XB, float)]
    rng, p = np.random.default_rng(seed), sides[0].shape[1]
    mean, sd = [float(x.mean()) for x in sides], [float(x.std()) or 1.0 for x in sides]
    H = [((x - m) / s).astype(np.float32) for x, m, s in zip(sides, mean, sd)]
    move, judges = [_net([p, hidden, p], rng) for _ in H], [_net([p, judge_hidden, judge_hidden, 1], rng) for _ in H]
    for net in move:
        net[-1][0] *= 0.1
    pm, sm, sj = _flat(move[0]) + _flat(move[1]), {}, [{}, {}]
    pick = lambda w: H[w][rng.integers(0, len(H[w]), batch_size)]  # noqa: E731
    for t in range(steps):
        rate = lr * min(1.0, 2 * (1 - t / steps))
        for _ in range(judge_steps):
            for w in (0, 1):   # judge w looks at pictures arriving from side w, against side 1 − w's own
                made = _shift(move[w], pick(w))[0]
                out = judge_loss_grad(judges[w], pick(1 - w), made, loss, penalty, rng.random((batch_size, 1), dtype=np.float32))
                adam_step(_flat(judges[w]), _flat(out["grads"]), sj[w], rate, 0.5)
        o = [cycle_loss_grad(move[w], move[1 - w], judges[w], pick(w), weight, loss) for w in (0, 1)]
        g = [a + b for a, b in zip(_flat(o[0]["grads_there"]), _flat(o[1]["grads_back"]))]
        g += [a + b for a, b in zip(_flat(o[1]["grads_there"]), _flat(o[0]["grads_back"]))]
        adam_step(pm, g, sm, rate, 0.5)
    return {"mean": mean, "sd": sd, "move": move, "judges": judges, "loss": loss}


def cycle_translate(model: dict, X, to: str = "B") -> np.ndarray:
    """Translate pictures with a fitted CycleGAN: to='B' takes side A's pictures, to='A' takes side B's.

    🗣️ Plain: redraw this patient's picture as the other scanner might have shown it.
    💻 Developer: h = (X − mean_from)/sd_from; (h + net(h))·sd_to + mean_to. n × p. O(n·weights).
    🔬 Technical: a deterministic map; it reports no uncertainty about what it added or removed.

    Hand-derived: translator weights 0, mean 0 → 10, SD 1 → 2: x = 3 becomes 3·2 + 10 = 16.
    """
    w = {"B": 0, "A": 1}[to]
    h = ((np.asarray(X, float) - model["mean"][w]) / model["sd"][w]).astype(np.float32)
    return _shift(model["move"][w], h)[0].astype(float) * model["sd"][1 - w] + model["mean"][1 - w]
