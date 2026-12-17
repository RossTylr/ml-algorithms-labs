"""shared.methods.autoencoders — autoencoders and variational autoencoders from scratch in NumPy (module 08,
Dimensionality Reduction, 04 Neural Reduction, 08.04.01): a small fully connected network that squeezes each record
through a few numbers (the code, or bottleneck) and rebuilds it; its loss and gradients by hand-written
back-propagation; the Adam optimiser; fitting by mini-batches; the variational version, whose code is a bell curve
per patient pulled towards a standard bell curve, with its Kullback–Leibler term; walking one code number at a time
and decoding (a traversal); and the share of a known added signal (a lesion) that a rebuild keeps.

Conventions. X is patients × features (here a patch's 256 brightness values). Inputs are centred on the fitting
patients' mean and divided by one number, their overall standard deviation (stored as 'mean' and 'scale'), so the
network sees values near ±1; rebuilds are returned in the original units. A layer maps h → h @ W + b with W of shape
(in, out). Hidden layers use tanh; the code layer and the output layer are linear. The rebuild loss is the mean
squared error per feature, averaged over patients, so it is comparable with PCA's rebuild error per feature. With
hidden = 0 both halves are single linear maps: a linear autoencoder (or a linear VAE).

Cost: one epoch is O(n·(p·h + h·k)) multiply-adds forwards and about twice that backwards; memory O(B·h + p·h) for a
mini-batch of B. Everything is float64."""
from __future__ import annotations

import numpy as np

__all__ = ["adam_step", "ae_init", "ae_loss_grad", "ae_fit", "ae_encode", "ae_decode", "rebuild_gaps", "kl_normal", "vae_loss_grad",
           "vae_fit", "vae_posterior", "traverse", "signal_kept"]

SEED = 42


def _X(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X.reshape(-1, 1) if X.ndim == 1 else X


def _layers(sizes, rng) -> list:
    """[W, b] per layer; W ~ N(0, 1/fan-in) (LeCun), b = 0."""
    return [[rng.normal(0, 1 / np.sqrt(a), (a, b)), np.zeros(b)] for a, b in zip(sizes[:-1], sizes[1:])]


def _forward(layers, H) -> list:
    """Every layer's output, input first; tanh on all but the last layer."""
    acts = [H]
    for i, (W, b) in enumerate(layers):
        H = H @ W + b
        if i < len(layers) - 1:
            H = np.tanh(H)
        acts.append(H)
    return acts


def _backward(layers, acts, dH) -> tuple[list, np.ndarray]:
    """Gradients [dW, db] per layer, and the gradient with respect to the input, given dLoss/dOutput."""
    grads = [None] * len(layers)
    for i in reversed(range(len(layers))):
        if i < len(layers) - 1:
            dH = dH * (1 - acts[i + 1] ** 2)
        grads[i] = [acts[i].T @ dH, dH.sum(0)]
        dH = dH @ layers[i][0].T
    return grads, dH


def _params(model) -> list:
    return [a for layer in model["enc"] + model["dec"] for a in layer]


def _flat(grads_enc, grads_dec) -> list:
    return [a for layer in grads_enc + grads_dec for a in layer]


def adam_step(params, grads, state: dict, lr: float = 1e-3, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
    """One step of Adam: each weight moves against its gradient by a step scaled to that weight's own recent gradients.

    🗣️ Plain: a walker going downhill in fog. Each step goes in the direction the ground has been sloping lately (a
    running average of the slope), and the step is shrunk where the slope has been jumping about and kept near full
    size where it has been steady. The first step is the same size for every weight, whatever its slope.
    💻 Developer: t ← t + 1; for each array: m ← b1·m + (1 − b1)·g; v ← b2·v + (1 − b2)·g²; m̂ = m/(1 − b1ᵗ);
    v̂ = v/(1 − b2ᵗ); θ ← θ − lr·m̂/(√v̂ + eps). Updates params in place; state holds 't', 'm', 'v' (start with {}).
    O(number of weights) per step; memory two extra copies of the weights.
    🔬 Technical: Kingma and Ba (2015). The bias corrections make m̂, v̂ unbiased for E g and E g² when g is
    stationary; the step is bounded by about lr in each coordinate. With constant lr Adam need not converge on convex
    problems (Reddi, Kale and Kumar 2018); a decaying lr is used in practice.

    Hand-derived: θ = 1, g = 2, lr = 0.1: m = 0.2, v = 0.004, m̂ = 2, v̂ = 4, step 0.1·2/(2 + 1e-8) → θ = 0.9; a
    second step with g = 2 gives m̂ = 2, v̂ = 4 again → θ = 0.8.
    """
    state["t"] = state.get("t", 0) + 1
    t = state["t"]
    if "m" not in state:
        state["m"] = [np.zeros_like(p) for p in params]
        state["v"] = [np.zeros_like(p) for p in params]
    for p, g, m, v in zip(params, grads, state["m"], state["v"]):
        m *= b1
        m += (1 - b1) * g
        v *= b2
        v += (1 - b2) * g * g
        p -= lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
    return params


def ae_init(X, k: int, hidden: int = 0, kind: str = "ae", seed: int = SEED) -> dict:
    """A fresh, untrained autoencoder sized for X: an encoder to k code numbers and a decoder back.

    🗣️ Plain: before any learning, set up the two halves. The *encoder* turns a patient's record into k numbers (the
    *code*); the *decoder* turns those k numbers back into a full record. Both start as random guesses.
    💻 Developer: mean = X.mean(0); scale = std of X − mean over every entry; encoder sizes [p, hidden, k] (or [p, k]
    when hidden = 0), decoder [k, hidden, p]; a VAE's encoder ends in 2k outputs (means, then log-variances). Weights
    N(0, 1/fan-in), biases 0, from default_rng(seed). Returns {'kind', 'k', 'hidden', 'mean', 'scale', 'enc', 'dec'}.
    🔬 Technical: LeCun initialisation keeps the variance of each layer's pre-activation near that of its input
    for tanh units at the start (LeCun et al. 1998); centring and one global scale leave the PCA axes unchanged.

    Hand-derived: X = [[0, 0], [2, 2]], k = 1: mean [1, 1], scale 1; encoder weights (2 × 1), decoder (1 × 2), biases
    0; a VAE's encoder weights are (2 × 2).
    """
    X = _X(X)
    rng = np.random.default_rng(seed)
    p = X.shape[1]
    mean = X.mean(0)
    scale = float((X - mean).std()) or 1.0
    mid = [hidden] if hidden else []
    out = 2 * k if kind == "vae" else k
    return {"kind": kind, "k": k, "hidden": hidden, "mean": mean, "scale": scale,
            "enc": _layers([p] + mid + [out], rng), "dec": _layers([k] + mid + [p], rng)}


def ae_loss_grad(model: dict, X, weight_decay: float = 0.0) -> dict:
    """The autoencoder's rebuild loss on a batch and the gradient of that loss for every weight (back-propagation).

    🗣️ Plain: squeeze each patient through the code and rebuild them, then score the rebuild by the average squared
    gap, pixel by pixel, between the record and its rebuild (the *mean squared error*). Back-propagation then works
    backwards through the network to say, for each weight, which way to nudge it to shrink that score.
    💻 Developer: H = (X − mean)/scale; z = enc(H); Ĥ = dec(z); loss = mean((Ĥ − H)²) (+ ½·weight_decay·Σ‖W‖²);
    dĤ = 2(Ĥ − H)/(n·p), back through dec then enc. Returns {'loss', 'mse' (original units: loss·scale², no
    penalty), 'z', 'rebuild' (original units), 'grads' ([dW, db] for enc layers then dec layers, flattened)}.
    O(n·(p·h + h·k)).
    🔬 Technical: L(θ) = (1/np) Σᵢ ‖hᵢ − g_θ(f_θ(hᵢ))‖²; the chain rule gives ∂L/∂W_l = a_{l−1}ᵀ δ_l with
    δ_l = (δ_{l+1}W_{l+1}ᵀ) ⊙ (1 − a_l²) through tanh layers (Rumelhart, Hinton and Williams 1986).

    Hand-derived: one patient x = [1, 2], mean 0, scale 1, linear, encoder W = [[1], [0]], decoder W = [[1, 0]], biases
    0: z = 1, rebuild [1, 0], loss (0 + 4)/2 = 2; dĤ = [0, −2]; decoder dW = [[0, −2]], db = [0, −2]; dz = 0, so
    the encoder's gradient is 0.
    """
    X = _X(X)
    H = (X - model["mean"]) / model["scale"]
    ea = _forward(model["enc"], H)
    da = _forward(model["dec"], ea[-1])
    n, p = H.shape
    loss = float(np.mean((da[-1] - H) ** 2))
    gd, dz = _backward(model["dec"], da, 2 * (da[-1] - H) / (n * p))
    ge, _ = _backward(model["enc"], ea, dz)
    grads = _flat(ge, gd)
    if weight_decay:
        loss += 0.5 * weight_decay * sum(float(np.sum(W ** 2)) for W, _ in model["enc"] + model["dec"])
        for g, w in zip(grads, _params(model)):
            if w.ndim == 2:
                g += weight_decay * w
    return {"loss": loss, "mse": float(np.mean((da[-1] - H) ** 2)) * model["scale"] ** 2, "z": ea[-1],
            "rebuild": model["mean"] + model["scale"] * da[-1], "grads": grads}


def _rate(lr, epoch, n_epochs, anneal):
    return lr * 0.5 * (1 + np.cos(np.pi * epoch / n_epochs)) if anneal else lr


def ae_fit(X, k: int, hidden: int = 0, n_epochs: int = 200, lr: float = 1e-3, batch_size: int = 64,
           weight_decay: float = 0.0, anneal: bool = True, seed: int = SEED, X_val=None, keep_best: bool = False) -> dict:
    """Train an autoencoder by mini-batch Adam on the rebuild loss.

    🗣️ Plain: show the network the patients a few dozen at a time, over and over (each full pass is an *epoch*), and
    after each batch nudge every weight to rebuild that batch a little better. With hidden = 0 the network can only
    stretch, turn and squash records along straight lines, the same moves PCA makes; with hidden layers it can bend.
    💻 Developer: model = ae_init(X, k, hidden, seed=seed); per epoch shuffle (default_rng(seed)), for each batch
    ae_loss_grad → adam_step at lr·½(1 + cos(π·epoch/n_epochs)) (cosine annealing, unless anneal=False). Returns the
    model with 'history': {'train': rebuild MSE per feature on X after each epoch (original units), 'val': the same
    on X_val, if given, 'best_epoch'}. keep_best=True (needs X_val) returns the weights of the epoch with the lowest
    'val' (early stopping); X_val must then be patients held out of X, not the patients to be scored.
    O(n_epochs·n·(p·h + h·k)).
    🔬 Technical: for hidden = 0, with a full-rank covariance whose k-th and (k + 1)-th eigenvalues differ, every local
    minimum of the squared rebuild error is global and at it the decoder's k rows span the top-k principal subspace;
    the other stationary points are saddles (Baldi and Hornik 1989). Any invertible map of the code gives the same
    loss, so the individual code axes need not be the principal axes. With tanh layers there is no such guarantee,
    and the result depends on the start and the order of batches.

    Hand-derived: the pca_fit example X = [[1, 1], [−1, −1], [1, 1], [−1, −1], [1, −1], [−1, 1]] has eigenvalues 4/3
    and 2/3; a linear autoencoder with k = 1 rebuilds it with mean squared error (2/3)/2 = 1/3 per feature, its
    decoder pointing along ±[1, 1]/√2, PCA's first axis.
    """
    X = _X(X)
    model = ae_init(X, k, hidden, "ae", seed)
    rng = np.random.default_rng(seed)
    state, hist, best = {}, {"train": [], "val": [], "best_epoch": n_epochs - 1}, None
    for e in range(n_epochs):
        rate = _rate(lr, e, n_epochs, anneal)
        order = rng.permutation(len(X))
        for s in range(0, len(X), batch_size):
            out = ae_loss_grad(model, X[order[s:s + batch_size]], weight_decay)
            adam_step(_params(model), out["grads"], state, rate)
        hist["train"].append(float(np.mean((ae_decode(model, ae_encode(model, X)) - X) ** 2)))
        if X_val is not None:
            hist["val"].append(float(np.mean((ae_decode(model, ae_encode(model, X_val)) - _X(X_val)) ** 2)))
            best = _keep(model, hist, e, best, keep_best)
    return _finish(model, hist, best)


def _keep(model, hist, e, best, keep_best):
    """Remember a copy of the weights when this epoch's 'val' is the lowest so far (only if keep_best)."""
    if keep_best and hist["val"][-1] <= min(hist["val"]):
        hist["best_epoch"] = e
        return [[W.copy(), b.copy()] for W, b in model["enc"] + model["dec"]]
    return best


def _finish(model, hist, best):
    if best is not None:
        ne = len(model["enc"])
        model["enc"], model["dec"] = best[:ne], best[ne:]
    model["history"] = hist
    return model


def ae_encode(model: dict, X) -> np.ndarray:
    """Each patient's code: the k numbers the encoder squeezes them into (for a VAE, the centre of their bell curve).

    🗣️ Plain: run a patient's record through the first half of the network and read off the k numbers it gives.
    💻 Developer: enc((X − mean)/scale); a VAE's first k outputs (the means). O(n·(p·h + h·k)).
    🔬 Technical: z = f_θ((x − x̄)/s); for a VAE, μ_φ(x), the mean of q_φ(z | x).

    Hand-derived: the ae_loss_grad example's encoder sends x = [1, 2] to z = 1 and x = [3, −5] to z = 3.
    """
    out = _forward(model["enc"], (_X(X) - model["mean"]) / model["scale"])[-1]
    return out[:, :model["k"]]


def ae_decode(model: dict, Z) -> np.ndarray:
    """Records rebuilt from codes: the second half of the network, back in the original units.

    🗣️ Plain: hand the decoder k numbers and it draws a full record from them.
    💻 Developer: mean + scale·dec(Z). O(n·(k·h + h·p)).
    🔬 Technical: x̂ = x̄ + s·g_θ(z); for a VAE, the mean of p_θ(x | z).

    Hand-derived: the ae_loss_grad example's decoder sends z = 1 to [1, 0] and z = −2 to [−2, 0].
    """
    Z = _X(Z)
    return model["mean"] + model["scale"] * _forward(model["dec"], Z)[-1]


def rebuild_gaps(model: dict, X) -> np.ndarray:
    """How badly each entry of a record is redrawn: its squared gap from the rebuild (averaged, the reconstruction error).

    🗣️ Plain: squeeze the record to a few numbers, redraw it from them, lay the copy over the original and measure the gap
    at every entry, squared. A record like those the network learnt from is redrawn closely; large gaps mark an odd one.
    💻 Developer: (ae_decode(model, ae_encode(model, X)) − X)², shape of X, original units squared. Average over the entries
    that matter: all of them for the textbook score, only the newest hour to ask about now. O(n·(p·h + h·k)).
    🔬 Technical: e_ij = (x_ij − x̂_ij)², x̂ = x̄ + s·g_θ(f_θ((x − x̄)/s)). For a linear model at its optimum Σ_j e_ij =
    ‖(I − P)(x_i − x̄)‖² with P the projector on the top-k principal subspace, so a shift inside that subspace adds
    nothing. With a tanh hidden layer in either half the rebuild is bounded, so the error grows without limit as x does.

    Hand-derived: the ae_loss_grad example rebuilds [1, 2] as [1, 0]: gaps [0, 4], mean 2, its loss; [5, 0] is rebuilt
    exactly: gaps [0, 0], however large the 5.
    """
    X = _X(X)
    return (ae_decode(model, ae_encode(model, X)) - X) ** 2


def kl_normal(mu, logvar) -> np.ndarray:
    """How far a bell curve N(μ, σ²) sits from the standard bell curve N(0, 1), in nats, one number per code entry.

    🗣️ Plain: a VAE describes each patient not by one point but by a small cloud (a bell curve with a centre and a
    width). This number is the price it pays for that cloud being anywhere other than the standard one centred on 0
    with width 1: zero when it is exactly the standard cloud, larger the further off-centre or the narrower it is.
    💻 Developer: ½(μ² + e^logvar − logvar − 1), elementwise; O(size).
    🔬 Technical: KL(N(μ, σ²) ‖ N(0, 1)) = ½(μ² + σ² − log σ² − 1) ≥ 0, equality iff μ = 0 and σ = 1; for a diagonal
    Gaussian the KL is the sum over dimensions.

    Hand-derived: (0, 0) → 0; (1, 0) → 0.5; (0, log 4) → ½(4 − log 4 − 1) = 0.806853.
    """
    mu, logvar = np.asarray(mu, float), np.asarray(logvar, float)
    return 0.5 * (mu ** 2 + np.exp(logvar) - logvar - 1)


def vae_loss_grad(model: dict, X, eps, beta: float = 1.0, sigma: float | None = None) -> dict:
    """The VAE's loss on a batch for given noise draws ε, and its gradient for every weight.

    🗣️ Plain: the encoder gives each patient a cloud (a centre μ and a width σ for each code number). Pick one point
    from the cloud (the centre plus σ times a random draw ε), rebuild the patient from that point, and pay twice: once
    for the rebuild's squared error, measured against how noisy rebuilds are on the whole, and once for how far the
    cloud sits from the standard one (kl_normal). Small clouds rebuild well but cost more.
    💻 Developer: H = (X − mean)/scale; [μ, logvar] = enc(H); z = μ + e^(logvar/2)·ε; Ĥ = dec(z); σ² = sigma²/scale²
    if sigma is given, else mean((Ĥ − H)²) (the calibrated decoder); per patient rebuild = ‖Ĥ − H‖²/(2σ²) +
    (p/2)·log(2πσ²) and kl = Σ kl_normal(μ, logvar); loss = mean(rebuild + β·kl). Gradients by the reparameterisation
    trick: dz flows to μ unchanged and to logvar times ½σ_z·ε. Returns {'loss', 'rebuild', 'kl', 'mu', 'logvar', 'z',
    'sigma2', 'grads'}. O(n·(p·h + h·k)).
    🔬 Technical: −ELBO(x) = E_q[−log p(x | z)] + β·KL(q(z | x) ‖ N(0, I)) with q = N(μ_φ(x), diag σ²_φ(x)) and
    p(x | z) = N(g_θ(z), σ²I) (Kingma and Welling 2014; β-VAE, Higgins et al. 2017). The one-draw estimate is unbiased
    for the expectation. With σ² set to the batch's mean squared error, the σ that minimises the loss, its derivative in
    σ is 0, so treating σ² as a constant gives the exact gradient (Rybkin, Daniilidis and Levine 2021).

    Hand-derived: linear, p = 1, k = 1, mean 0, scale 1, encoder W = [[1, 0]] (μ = x, logvar = 0), decoder W = [[1]],
    x = 1, ε = 1, sigma = 1: z = 2, rebuild error 1, rebuild nats ½ + ½·log 2π = 1.418939, kl ½ → loss 1.918939.
    """
    X, eps = _X(X), _X(eps)
    H = (X - model["mean"]) / model["scale"]
    k, n, p = model["k"], *H.shape
    ea = _forward(model["enc"], H)
    mu, logvar = ea[-1][:, :k], ea[-1][:, k:]
    sd = np.exp(0.5 * logvar)
    z = mu + sd * eps
    da = _forward(model["dec"], z)
    r2 = np.sum((da[-1] - H) ** 2, 1)
    s2 = (sigma / model["scale"]) ** 2 if sigma is not None else float(r2.mean() / p)
    rebuild = r2 / (2 * s2) + 0.5 * p * np.log(2 * np.pi * s2)
    kl = kl_normal(mu, logvar).sum(1)
    gd, dz = _backward(model["dec"], da, (da[-1] - H) / (s2 * n))
    dmu = dz + beta * mu / n
    dlv = dz * eps * 0.5 * sd + beta * 0.5 * (np.exp(logvar) - 1) / n
    ge, _ = _backward(model["enc"], ea, np.hstack([dmu, dlv]))
    return {"loss": float(np.mean(rebuild + beta * kl)), "rebuild": rebuild, "kl": kl, "mu": mu, "logvar": logvar,
            "z": z, "sigma2": s2, "grads": _flat(ge, gd)}


def vae_fit(X, k: int, hidden: int = 0, n_epochs: int = 200, lr: float = 1e-3, batch_size: int = 64,
            beta: float = 1.0, sigma: float | None = None, anneal: bool = True, seed: int = SEED, X_val=None,
            keep_best: bool = False) -> dict:
    """Train a variational autoencoder by mini-batch Adam, one fresh noise draw per patient per batch.

    🗣️ Plain: like ae_fit, but each patient's code is a small cloud rather than a point, and every cloud is pulled
    towards one shared standard cloud. Code numbers that do not help the rebuild enough to pay for themselves are
    pulled all the way back, and stop carrying anything about the patient (they collapse).
    💻 Developer: model = ae_init(X, k, hidden, 'vae', seed); per batch ε ~ N(0, I) from default_rng(seed),
    vae_loss_grad → adam_step (cosine-annealed lr). Returns the model with 'history': {'train', 'val' (rebuild MSE per
    feature from the code means, original units), 'kl' (mean total KL per patient on X), 'loss' (each epoch's last
    batch), 'best_epoch'}, 'kl_dims' (mean KL of each code number on X at the end) and 'sigma' (the decoder's noise
    SD on X, original units).
    keep_best=True (needs X_val, held out of X) keeps the epoch with the lowest 'val', as in ae_fit.
    O(n_epochs·n·(p·h + h·k)).
    🔬 Technical: stochastic gradient ascent on the ELBO (vae_loss_grad). The prior N(0, I) is unchanged by any rotation
    of z; the diagonal posterior is not, which tends to align the code axes with directions of the data (Rolinek,
    Zietlow and Martius 2019) but does not make them unique; unsupervised recovery of the true factors is impossible
    without assumptions (Locatello et al. 2019). With hidden = 0 the optimum matches probabilistic PCA's (Tipping and
    Bishop 1999; Lucas et al. 2019).

    Hand-derived: on X = t·[1, 1] + 0.01·noise (one real direction) with k = 2, one code number carries the patients
    (mean KL well above 0) and the other collapses (mean KL near 0), and the rebuild error is far below the spread.
    """
    X = _X(X)
    model = ae_init(X, k, hidden, "vae", seed)
    rng = np.random.default_rng(seed)
    state, hist, best = {}, {"train": [], "val": [], "kl": [], "loss": [], "best_epoch": n_epochs - 1}, None
    for e in range(n_epochs):
        rate = _rate(lr, e, n_epochs, anneal)
        order = rng.permutation(len(X))
        for s in range(0, len(X), batch_size):
            b = X[order[s:s + batch_size]]
            out = vae_loss_grad(model, b, rng.standard_normal((len(b), k)), beta, sigma)
            adam_step(_params(model), out["grads"], state, rate)
        mu, logvar = vae_posterior(model, X)
        hist["train"].append(float(np.mean((ae_decode(model, mu) - X) ** 2)))
        hist["kl"].append(float(kl_normal(mu, logvar).sum(1).mean()))
        hist["loss"].append(out["loss"])
        if X_val is not None:
            hist["val"].append(float(np.mean((ae_decode(model, ae_encode(model, X_val)) - _X(X_val)) ** 2)))
            best = _keep(model, hist, e, best, keep_best)
    model = _finish(model, hist, best)
    mu, logvar = vae_posterior(model, X)
    model["kl_dims"] = kl_normal(mu, logvar).mean(0)
    model["sigma"] = float(np.sqrt(np.mean((ae_decode(model, mu) - X) ** 2))) if sigma is None else float(sigma)
    return model


def vae_posterior(model: dict, X) -> tuple[np.ndarray, np.ndarray]:
    """Each patient's cloud in code space: its centre μ and its log-variance, one pair per code number.

    🗣️ Plain: where the VAE places a patient (the centre) and how unsure it is about that place (the width).
    💻 Developer: [μ, logvar] = enc((X − mean)/scale), split in two. O(n·(p·h + h·k)).
    🔬 Technical: q_φ(z | x) = N(μ_φ(x), diag exp(logvar_φ(x))).

    Hand-derived: the vae_loss_grad example's encoder gives x = 1 → (μ, logvar) = (1, 0) and x = −3 → (−3, 0).
    """
    out = _forward(model["enc"], (_X(X) - model["mean"]) / model["scale"])[-1]
    return out[:, :model["k"]], out[:, model["k"]:]


def traverse(model: dict, j: int, values, base=None) -> np.ndarray:
    """Records decoded while one code number walks through a list of values and the rest stay fixed.

    🗣️ Plain: hold every code number still except one, slide that one from low to high, and draw what the decoder
    makes at each step. What changes in the pictures is what that one number controls in the decoder.
    💻 Developer: Z = tile(base, len(values)); Z[:, j] = values; ae_decode(model, Z). base defaults to zeros (the
    prior's centre for a VAE). Returns (len(values), p). O(len(values)·(k·h + h·p)).
    🔬 Technical: x̂(v) = g_θ(z₀ + (v − z₀ⱼ)eⱼ), a one-dimensional slice of the decoder's mean; it shows the decoder's
    response along a coordinate axis, which is one basis among many the prior allows.

    Hand-derived: for a linear decoder x̂ = x̄ + s·(zW + b) the traversal is a straight line: with the ae_loss_grad
    example's decoder, values [−1, 0, 2] give [[−1, 0], [0, 0], [2, 0]].
    """
    k = model["k"]
    Z = np.tile(np.zeros(k) if base is None else np.asarray(base, float), (len(values), 1))
    Z[:, j] = values
    return ae_decode(model, Z)


def signal_kept(X, X0, R, R0) -> np.ndarray:
    """The share of a known added signal that a rebuild keeps, per patient.

    🗣️ Plain: take a patch with its lesion and the same patch with the lesion removed (possible only because the
    generator is known). Rebuild both. The lesion's own pixels are the difference between the two patches; the rebuilt
    lesion is the difference between the two rebuilds. Kept share: how much of the first the second contains, 1 when
    the rebuild carries the whole lesion, 0 when it erases it.
    💻 Developer: d = X − X0, r = R − R0 per row; ⟨r, d⟩/⟨d, d⟩; NaN where d = 0. O(n·p).
    🔬 Technical: κ = ⟨g(x) − g(x₀), x − x₀⟩ / ‖x − x₀‖², the coefficient of the least-squares projection of the
    rebuild's change onto the signal. For a linear rebuild g(x) = x̄ + P(x − x̄) with P an orthogonal projector,
    κ = ‖Pd‖²/‖d‖² ∈ [0, 1]; a non-linear g can give any real κ.

    Hand-derived: X − X0 = [1, 0], R − R0 = [0.5, 3] → 0.5; X − X0 = [2, 2], R − R0 = [2, 2] → 1.
    """
    d, r = _X(X) - _X(X0), _X(R) - _X(R0)
    dd = np.sum(d * d, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(dd > 0, np.sum(r * d, 1) / dd, np.nan)
