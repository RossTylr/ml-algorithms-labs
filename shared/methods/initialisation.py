"""shared.methods.initialisation — how a deep fully connected network's first weights are drawn, and what that start does
to the signal and the slopes as they pass through the layers (module 15, Neural Network Foundations, 15.03.04): all
zeros, a fixed random spread, Glorot and Bengio's (2010) "Xavier" spread and He et al.'s (2015) spread, for tanh or ReLU
hidden neurons, with plain mini-batch training to see which starts learn.

Conventions follow shared.methods.networks and shared.methods.regularisation: X is patients × inputs, y is 0/1, and every
function trains or scores many networks side by side, one per start, which never share anything. X may be (starts,
patients, inputs) and y (starts, patients), so that each network has its own past patients. A network is a dict with
'W' and 'b' (lists, W of shape (starts, in, out), b (starts, 1, out)) and 'activation' ('relu' or 'tanh') for the hidden
layers; the output neuron gives the chance σ(z) = 1/(1 + e^(−z)).

Cost: one step of one network on a batch of m patients is O(m·Σ in·out); memory O(m·Σ out)."""
from __future__ import annotations

import numpy as np

__all__ = ["init_sd", "variance_gain", "median_drift", "deep_init", "deep_forward", "deep_loss_grad",
           "deep_predict_proba", "layer_signal", "deep_fit"]

SEED = 42
ACTIVATIONS = ("relu", "tanh")


def _stack(X, y=None):
    X = np.asarray(X, float)
    X = X[None] if X.ndim == 2 else X
    if y is None:
        return X
    y = np.asarray(y, float)
    return X, (y[None] if y.ndim == 1 else y)


def _act(Z, activation):
    if activation == "relu":
        return np.maximum(Z, 0.0)
    if activation == "tanh":
        return np.tanh(Z)
    raise ValueError(f"activation must be one of {ACTIVATIONS}, not {activation!r}")


def _dact(Z, H, activation):
    return (Z > 0).astype(float) if activation == "relu" else 1.0 - H ** 2


def init_sd(fan_in: int, fan_out: int, scheme) -> float:
    """The spread (standard deviation) of one layer's starting weights under a named rule, or a fixed number.

    🗣️ Plain: before training, every connection gets a random first weight. The rule decides how widely those first
    weights are scattered. "Zeros" scatters them not at all; a fixed spread uses the same width for every layer; Xavier
    and He shrink the spread when a neuron listens to many inputs, so that its sum is neither tiny nor huge.
    💻 Developer: 'zeros' → 0; 'xavier' → √(2/(fan_in + fan_out)); 'he' → √(2/fan_in); a number → that number. O(1).
    🔬 Technical: Glorot and Bengio (2010) ask Var[w] to keep both the forward variance (n_in·Var[w] = 1) and the
    backward variance (n_out·Var[w] = 1) for a unit-slope activation, and compromise on 2/(n_in + n_out); He et al.
    (2015) keep the forward second moment through ReLU, which halves it, with n_in·Var[w] = 2.

    Hand-derived: fan_in 256, fan_out 64: Xavier √(2/320) = 0.0791, He √(2/256) = 0.0884; fan_in = fan_out = 64:
    Xavier 0.125, He 0.1768; 'zeros' 0; 0.01 → 0.01.
    """
    if isinstance(scheme, str):
        s = scheme.lower()
        if s == "zeros":
            return 0.0
        if s == "xavier":
            return float(np.sqrt(2.0 / (fan_in + fan_out)))
        if s == "he":
            return float(np.sqrt(2.0 / fan_in))
        raise ValueError(f"scheme must be 'zeros', 'xavier', 'he' or a number, not {scheme!r}")
    return float(scheme)


def variance_gain(fan_in: int, sd: float, activation: str = "relu") -> float:
    """How much one layer multiplies the average squared size of the signal at the start of training.

    🗣️ Plain: each neuron adds up its inputs, each multiplied by a random weight, and then answers. If the answers come
    out on average twice as large (in squared size) as the inputs, the next layer doubles them again, and after ten
    layers they are a thousand times larger; at one half they fade a thousandfold instead. Only a multiplier near 1 lets
    the signal cross many layers intact.
    💻 Developer: fan_in·sd²·g, with g = 1/2 for 'relu' (it zeroes half of a symmetric sum) and g = 1 for 'tanh' (its
    slope at 0; exact only while the sums stay small). O(1).
    🔬 Technical: for z = Σᵢ wᵢxᵢ with independent zero-mean wᵢ of variance s², independent of x, Var[z] = n·s²·E[x²];
    with x = relu(z′) and z′ symmetric about 0, E[x²] = Var[z′]/2 (He et al. 2015, eq. 7), so q_l = n·s²/2·q_{l−1}.
    For tanh, E[tanh(z)²] ≤ Var[z], with equality only as Var[z] → 0, so the gain is an upper bound.

    Hand-derived: He on ReLU (fan_in 64, sd 0.1768) → 1.0; Xavier on a square ReLU layer (64, 0.125) → 0.5; sd 0.01 at
    fan_in 64 on ReLU → 0.0032; Xavier on a square tanh layer → 1.0; sd 1 at fan_in 64 on ReLU → 32.
    """
    g = {"relu": 0.5, "tanh": 1.0}.get(activation)
    if g is None:
        raise ValueError(f"activation must be one of {ACTIVATIONS}, not {activation!r}")
    return float(fan_in * sd ** 2 * g)


def median_drift(depth: int, width: int) -> float:
    """The factor by which a typical (median) He-started ReLU network's signal size shrinks after `depth` layers of
    `width` neurons, although the average over starts does not shrink at all.

    🗣️ Plain: He's spread keeps the signal's size right on average over many random starts. Any one network, though,
    is a chain of random multipliers, each 1 on average but sometimes above and sometimes below; multiplied together,
    the shortfalls win more often than not, so the typical network's signal fades, the faster the narrower the layers.
    💻 Developer: exp(−5·depth/(4·width)), for the RMS of the answers (the square root of the mean square). O(1).
    🔬 Technical: under He a ReLU layer multiplies ‖h‖² by R = (2/n)Σⱼ relu(gⱼ)², gⱼ ~ N(0, 1), with E R = 1 and
    Var R = 5/n (E relu(g)⁴ = 3/2). To second order E log R ≈ −5/(2n), so log q_L drifts by −5L/(2n) and the median RMS
    by the factor exp(−5L/(4n)); Hanin and Rolnick (2018) show the spread grows with Σ 1/n_l. A second-order
    approximation: it degrades for small n, where whole layers can be silent (R = 0).

    Hand-derived: depth 100, width 64: exp(−500/256) = 0.1418; depth 30, width 8: exp(−150/32) = 0.0092; depth 0: 1.
    """
    return float(np.exp(-5.0 * depth / (4.0 * width)))


def deep_init(sizes, scheme="he", activation: str = "relu", starts: int = 1, seed: int = SEED) -> dict:
    """Fresh, untrained deep networks whose first weights follow one rule in every layer; every bias starts at 0.

    🗣️ Plain: build the network's layers of neurons and give every connection its first weight, drawn by the chosen rule.
    With 'zeros' every weight is 0, so every neuron in a layer starts as an exact copy of its neighbours.
    💻 Developer: sizes = [inputs, hidden…, 1]; for each layer W ~ Normal(0, init_sd(in, out, scheme)²) of shape (starts,
    in, out), b = 0 of shape (starts, 1, out). The output layer follows the same rule. default_rng(seed). O(weights).
    🔬 Technical: Gaussian draws; Glorot and Bengio's uniform U[±√(6/(n_in + n_out))] has the same variance. Biases at 0
    keep each layer's sums centred at the start.

    Hand-derived: sizes [256, 64, 64, 1], starts 3: W shapes (3, 256, 64), (3, 64, 64), (3, 64, 1), 20,673 weights and
    biases per network; 'he' first-layer SD within 0.003 of 0.0884; 'zeros' every weight 0; 0.01 SD within 0.0005 of 0.01.
    """
    if activation not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {ACTIVATIONS}, not {activation!r}")
    rng = np.random.default_rng(seed)
    net = {"W": [], "b": [], "activation": activation, "scheme": scheme}
    for a, b in zip(sizes[:-1], sizes[1:]):
        s = init_sd(a, b, scheme)
        net["W"].append(rng.normal(0.0, 1.0, (starts, a, b)) * s)
        net["b"].append(np.zeros((starts, 1, b)))
    return net


def deep_forward(net, X) -> dict:
    """The forward pass, keeping every layer: the sums before each neuron answers, the answers, and the output's sum.

    🗣️ Plain: the patch's pixels enter the first layer; each neuron adds them up with its weights and answers; the next
    layer does the same with those answers; the last neuron's sum (the *logit*) becomes the chance of a lesion.
    💻 Developer: H₀ = X; per hidden layer Z = H @ W + b, H = act(Z); logit = H @ W_out + b_out. Returns {'Z' [per hidden
    layer], 'H' [X, H₁, …], 'logit' (starts, patients)}. O(n·Σ in·out).
    🔬 Technical: f(x) = σ(w_{L+1}ᵀ φ(W_Lᵀ … φ(W_1ᵀx + b_1) … + b_L) + b_{L+1}) with φ = relu or tanh.

    Hand-derived: one input x = 1, two hidden layers of two neurons, W₁ = [[1, −1]], W₂ = [[1, 1], [1, 1]], W₃ =
    [[1], [1]], biases 0: ReLU gives Z₁ = [1, −1], H₁ = [1, 0], H₂ = [1, 1], logit 2; tanh gives H₁ = [0.7616, −0.7616],
    H₂ = [0, 0], logit 0.
    """
    X = _stack(X)
    a = net["activation"]
    H, out = X, {"Z": [], "H": [X]}
    with np.errstate(over="ignore", invalid="ignore"):
        for W, b in zip(net["W"][:-1], net["b"][:-1]):
            Z = np.matmul(H, W) + b
            H = _act(Z, a)
            out["Z"].append(Z)
            out["H"].append(H)
        out["logit"] = (np.matmul(H, net["W"][-1]) + net["b"][-1])[..., 0]
    return out


def deep_loss_grad(net, X, y) -> dict:
    """The log loss of each network on its patients and the slope of that loss for every weight (back-propagation).

    🗣️ Plain: score the chances against the true diagnoses, then pass the blame back layer by layer. Each layer's share of
    the blame is the next layer's, weighted by the connections between them and by how steeply each neuron was
    answering; that is where a slope can fade or swell on its way to the first layer.
    💻 Developer: forward; δ = (σ(logit) − y)/n; per layer, last to first: dW = Hᵀδ, db = Σδ, δ ← (δWᵀ)·act′(Z).
    Returns {'loss' (starts,), 'p' (starts, patients), 'grads' {'W', 'b'}}. About twice the forward cost.
    🔬 Technical: minimises (1/n)Σ log(1 + e^{z}) − y·z, the log loss written in the logit z for stability; act′ is
    1[z > 0] for ReLU (the kink taken as 0) and 1 − tanh² for tanh.

    Hand-derived: the network of deep_forward with ReLU and y = 1: p = σ(2) = 0.880797, loss 0.126928; the output
    weights' slopes are (p − 1)·H₂ = −0.119203 each, W₁'s are [−0.238406, 0] (the silent neuron passes no blame). Every
    weight 0: every slope is 0 except the output bias, p − y.
    """
    X, Y = _stack(X, y)
    a = net["activation"]
    f = deep_forward(net, X)
    z, n = f["logit"], X.shape[-2]
    with np.errstate(over="ignore", invalid="ignore"):
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        loss = np.mean(np.logaddexp(0.0, z) - Y * z, axis=-1)
        grads = {"W": [None] * len(net["W"]), "b": [None] * len(net["W"])}
        d = ((p - Y) / n)[..., None]
        for i in reversed(range(len(net["W"]))):
            grads["W"][i] = np.matmul(np.swapaxes(f["H"][i], -1, -2), d)
            grads["b"][i] = d.sum(axis=-2, keepdims=True)
            if i:
                d = np.matmul(d, np.swapaxes(net["W"][i], -1, -2)) * _dact(f["Z"][i - 1], f["H"][i], a)
    return {"loss": loss, "p": p, "grads": grads}


def deep_predict_proba(net, X) -> np.ndarray:
    """The chance of a lesion that each network gives each patient.

    🗣️ Plain: run each patch through the trained network and read off the last neuron's answer, between 0 and 1.
    💻 Developer: σ(deep_forward(net, X)['logit']), shape (starts, patients); NaN where the logit is not finite, because
    a network that overflowed has made no prediction. O(n·Σ in·out).
    🔬 Technical: an estimate of P(y = 1 | x) only as far as the network was trained to convergence and is calibrated.

    Hand-derived: the ReLU network of deep_forward gives x = 1 the chance σ(2) = 0.880797; the tanh one σ(0) = 0.5; with
    an output weight that has overflowed to infinity the chance is NaN, not 1 or 0.5.
    """
    z = deep_forward(net, X)["logit"]
    return np.where(np.isfinite(z), 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500))), np.nan)


def layer_signal(net, X, y) -> dict:
    """Layer by layer at the current weights: how large the signal is, how large the slopes are, and how alike patients
    have become.

    🗣️ Plain: a health check of the network before (or during) training. For each layer it asks three things: are the
    neurons' answers still of a sensible size, are the corrections reaching that layer still of a sensible size, and can
    the layer still tell one patient from another, or has it started giving everyone nearly the same answer?
    💻 Developer: per hidden layer l: 'act_rms' = √mean(H_l²) over patients and neurons; 'grad_rms' = √mean(dW_l²) for
    the weights into layer l (and into the output, last); 'cosine' = mean cosine between the H_l rows of different
    patients (0 where a row is all zero); 'dead' = share of neurons silent (exactly 0) for every patient. Each (starts,
    layers). O(n²·width) for the cosines.
    🔬 Technical: act_rms² estimates the second moment q_l of variance_gain; grad_rms tracks ‖∂L/∂W_l‖, which shrinks or
    grows geometrically with depth when the backward gain differs from 1; a cosine near 1 is the collapse of the
    input-to-input correlation map towards its fixed point (Poole et al. 2016; Schoenholz et al. 2017).

    Hand-derived: the ReLU network of deep_forward on x = 1 and x = 2 (y = 1, 1): act_rms of layer 1 is √((1 + 4)/4) =
    1.118, of layer 2 √((1 + 1 + 4 + 4)/4) = 1.5811; cosine 1 in both layers (one patient is twice the other); dead
    0.5 then 0.
    """
    X, Y = _stack(X, y)
    f, g = deep_forward(net, X), deep_loss_grad(net, X, Y)["grads"]["W"]
    out = {"act_rms": [], "grad_rms": [], "cosine": [], "dead": []}
    with np.errstate(over="ignore", invalid="ignore"):
        for H in f["H"][1:]:
            out["act_rms"].append(np.sqrt(np.mean(H ** 2, axis=(-2, -1))))
            nrm = np.linalg.norm(H, axis=-1, keepdims=True)
            U = np.where(nrm > 0, H / np.where(nrm > 0, nrm, 1), 0.0)
            C, n = np.matmul(U, np.swapaxes(U, -1, -2)), H.shape[-2]
            out["cosine"].append((C.sum(axis=(-2, -1)) - np.trace(C, axis1=-2, axis2=-1)) / max(n * (n - 1), 1))
            out["dead"].append(np.mean(np.all(H == 0, axis=-2), axis=-1))
        out["grad_rms"] = [np.sqrt(np.mean(G ** 2, axis=(-2, -1))) for G in g]
    return {k: np.stack(v, axis=-1) for k, v in out.items()}


def deep_fit(X, y, hidden=(64,) * 10, scheme="he", activation: str = "relu", starts: int = 1, lr: float = 0.01,
             momentum: float = 0.9, batch: int = 20, epochs: int = 50, X_eval=None, y_eval=None, every: int = 5,
             seed: int = SEED) -> dict:
    """Train deep networks from one starting rule by mini-batches with momentum, recording loss and error as they go.

    🗣️ Plain: start the network with the chosen first weights, then show it a handful of past patients at a time and
    nudge every weight a little against its slope; one pass through every past patient is an *epoch*. Every few epochs,
    score it on its own past patients and on later ones.
    💻 Developer: net = deep_init([d, *hidden, 1], scheme, activation, starts, seed); per epoch shuffle, per batch
    g = deep_loss_grad; v ← μv − lr·g, w ← w + v. Every `every` epochs (and at 0) records 'train_loss', 'train_error'
    and, with X_eval, 'eval_loss', 'eval_error' (each (records, starts)), 'epoch'. A network whose weights stop being
    finite stays so; once any logit is not finite its error is NaN (it made no prediction) and its loss is not finite.
    Returns {'net', 'history'}.
    O(epochs·n·Σ in·out) per network.
    🔬 Technical: stochastic gradient descent with momentum (Polyak 1964) on the log loss of deep_loss_grad. The start
    sets the first slopes: with every weight 0 only the output bias moves, for ever; nothing guarantees a minimum from
    any start, since the loss is non-convex.

    Hand-derived: from 'zeros' every weight but the output bias stays 0 and every chance equals that bias's σ, which
    moves towards the share of positives; the history has epochs/every + 1 rows. From a fixed spread of 1e200 through two
    ReLU layers the sums overflow, so every error is NaN.
    """
    X, Y = _stack(X, y)
    if X.shape[0] == 1 and starts > 1:
        X, Y = np.repeat(X, starts, 0), np.repeat(Y, starts, 0)
    starts, n = X.shape[0], X.shape[1]
    net = deep_init([X.shape[-1], *hidden, 1], scheme, activation, starts, seed)
    keys = [(k, i) for k in ("W", "b") for i in range(len(net["W"]))]
    vel = {k: np.zeros_like(net[k[0]][k[1]]) for k in keys}
    rng = np.random.default_rng(seed + 1)
    Xe, Ye = _stack(X_eval, y_eval) if X_eval is not None else (None, None)
    hist = {k: [] for k in ("epoch", "train_loss", "train_error", "eval_loss", "eval_error")}

    def record(epoch):
        hist["epoch"].append(epoch)
        for name, A, B in (("train", X, Y), ("eval", Xe, Ye)):
            if A is None:
                continue
            z = deep_forward(net, A)["logit"]
            with np.errstate(over="ignore", invalid="ignore"):
                hist[f"{name}_loss"].append(np.mean(np.logaddexp(0.0, z) - B * z, axis=-1))
                hist[f"{name}_error"].append(np.where(np.isfinite(z).all(-1), np.mean((z > 0) != (B > 0.5), axis=-1), np.nan))

    record(0)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            g = deep_loss_grad(net, X[:, idx], Y[:, idx])["grads"]
            for k in keys:
                v = vel[k]
                v *= momentum
                v -= lr * g[k[0]][k[1]]
                net[k[0]][k[1]] += v
        if epoch % every == 0:
            record(epoch)
    return {"net": net, "history": {k: np.array(v) for k, v in hist.items() if len(v)}}
