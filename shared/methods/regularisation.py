"""shared.methods.regularisation — dropout, batch normalisation and weight decay in a small fully connected network,
from scratch in NumPy (module 15, Neural Network Foundations, 15.03.03), and Monte Carlo dropout for a spread of
chances per patient (Gal and Ghahramani 2016).

Conventions follow shared.methods.networks: X is patients × inputs, y is 0/1, and every function trains or scores many
networks side by side, one per start, which never share anything. X may be (starts, patients, inputs) and y (starts,
patients), so that each network has its own past patients. Hidden neurons are ReLU, max(0, z); the output neuron gives
the chance σ(z) = 1/(1 + e^(−z)). A network is a dict: 'W' and 'b' (lists, W of shape (starts, in, out), b (starts, 1,
out)), and, for every hidden layer, 'gamma', 'beta' (the batch-norm scale and shift) and 'mean', 'var' (its running
statistics), with the settings it was trained with: 'batchnorm', 'rate' (hidden dropout) and 'input_rate'.

Cost: one step of one network on a batch of m patients is O(m·Σ in·out); memory O(m·Σ out)."""
from __future__ import annotations

import numpy as np

__all__ = ["dropout_mask", "batchnorm_forward", "batchnorm_backward", "reg_init", "reg_loss_grad", "reg_fit",
           "reg_predict_proba"]

SEED = 42
EPS = 1e-5


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def _rng(rng) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def _stack(X, y=None):
    X = np.asarray(X, float)
    X = X[None] if X.ndim == 2 else X
    if y is None:
        return X
    y = np.asarray(y, float)
    return X, (y[None] if y.ndim == 1 else y)


def dropout_mask(shape, rate: float, rng=SEED) -> np.ndarray:
    """A random mask that silences each neuron with chance `rate` and scales the survivors up to keep the average.

    🗣️ Plain: at every training step each hidden neuron is sent home with chance `rate`, and the ones who stay speak a
    little louder, so that on average the team says the same. No neuron can rely on one particular colleague being there.
    💻 Developer: keep = rng.random(shape) >= rate; return keep / (1 − rate) ("inverted" dropout: scale during training,
    so nothing changes at prediction). rate 0 returns ones. O(size).
    🔬 Technical: each entry is 0 with probability r and 1/(1 − r) otherwise, so E[m] = 1 and E[m·h] = h for any h;
    Var[m] = r/(1 − r). Srivastava et al. (2014) instead keep h and multiply the weights by 1 − r at test time; for one
    linear layer the two agree in expectation, through a non-linearity only approximately.

    Hand-derived: rate 0.5 gives entries 0 or 2 only, with mean within 0.01 of 1 over 100,000 entries; h = [1, 2, 3]
    with mask [2, 0, 2] becomes [2, 0, 6]; rate 0 gives all ones.
    """
    if rate <= 0:
        return np.ones(shape)
    if rate >= 1:
        raise ValueError("rate must be below 1")
    return (_rng(rng).random(shape) >= rate) / (1.0 - rate)


def batchnorm_forward(Z, gamma=1.0, beta=0.0, eps: float = EPS):
    """Batch normalisation in training: centre and scale each neuron over the patients in the batch, then reshift.

    🗣️ Plain: before a hidden neuron answers, its raw sums for the patients in this batch are put on a common ruler:
    the batch's average is taken away and the result divided by the batch's spread. Two learned numbers then stretch and
    shift the ruler back as far as training finds useful.
    💻 Developer: mu = Z.mean(axis=-2); var = Z.var(axis=-2); Zhat = (Z − mu)/√(var + eps); out = gamma·Zhat + beta.
    Z is (…, batch, neurons). Returns (out, cache) with cache = (Zhat, var, gamma, eps, mu). O(size).
    🔬 Technical: Ioffe and Szegedy (2015). Each neuron's output has batch mean β and batch variance γ²·var/(var + eps),
    whatever the incoming weights' scale, so the layer is invariant to rescaling those weights. Every patient's output
    depends on the others in the batch, which is why prediction uses running averages instead (reg_predict_proba).

    Hand-derived: one neuron, batch Z = [1, 2, 3, 6]: mean 3, variance 3.5, Zhat = [−1.0690, −0.5345, 0, 1.6036];
    with gamma 2 and beta 1, out = [−1.1381, −0.0690, 1, 4.2071].
    """
    Z = np.asarray(Z, float)
    mu, var = Z.mean(axis=-2, keepdims=True), Z.var(axis=-2, keepdims=True)
    Zhat = (Z - mu) / np.sqrt(var + eps)
    return gamma * Zhat + beta, (Zhat, var, gamma, eps, mu)


def batchnorm_backward(dout, cache):
    """The slopes through batch normalisation: for the raw sums, the scale gamma and the shift beta.

    🗣️ Plain: because every patient's normalised answer used the whole batch's average and spread, moving one
    patient's raw sum moves everyone's answer a little. The blame passed back to each patient accounts for that.
    💻 Developer: n = batch; dbeta = Σ dout; dgamma = Σ dout·Zhat; dZ = gamma/(n·√(var + eps))·(n·dout − Σ dout −
    Zhat·Σ(dout·Zhat)), sums over the batch axis. Returns (dZ, dgamma, dbeta). O(size).
    🔬 Technical: the Jacobian of Zhat with respect to Z is (I − 11ᵀ/n − ẐẐᵀ/n)/σ per neuron, so dZ is dZhat projected
    off the constant and Ẑ directions: dZ sums to zero over the batch and is orthogonal to Ẑ.

    Hand-derived: batch Z = [1, 2, 3, 6], gamma 1, dout = [1, 0, 0, 0]: dbeta = 1, dgamma = −1.0690,
    dZ = [0.2482, −0.2100, −0.1336, 0.0954], which sums to 0.
    """
    Zhat, var, gamma, eps, _ = cache
    dout = np.asarray(dout, float)
    n = dout.shape[-2]
    dbeta = dout.sum(axis=-2, keepdims=True)
    dgamma = (dout * Zhat).sum(axis=-2, keepdims=True)
    dZ = gamma / (n * np.sqrt(var + eps)) * (n * dout - dbeta - Zhat * dgamma)
    return dZ, dgamma, dbeta


def reg_init(sizes, starts: int = 1, batchnorm: bool = False, seed: int = SEED) -> dict:
    """Fresh, untrained networks with ReLU hidden layers, ready for dropout, batch normalisation and weight decay.

    🗣️ Plain: every connection gets a random first weight, scaled to the number of inputs so that the neurons' answers
    neither fade away nor blow up as they pass from layer to layer.
    💻 Developer: sizes = [inputs, hidden…, 1]; W ~ Normal(0, √(2/in)) of shape (starts, in, out), b = 0; per hidden
    layer gamma = 1, beta = 0, running mean 0, running var 1. default_rng(seed). O(weights).
    🔬 Technical: He et al. (2015): with ReLU, Var[w] = 2/in keeps the variance of the pre-activations about constant
    across layers at the start. Batch normalisation, when on, makes the layer's output independent of W's scale.

    Hand-derived: sizes [256, 128, 128, 1], starts 3: W shapes (3, 256, 128), (3, 128, 128), (3, 128, 1); 49,537
    weights and biases per network; two hidden layers' gamma all 1; first-layer weight SD within 0.005 of √(2/256) =
    0.0884.
    """
    rng = np.random.default_rng(seed)
    net = {"W": [], "b": [], "gamma": [], "beta": [], "mean": [], "var": [], "batchnorm": bool(batchnorm),
           "rate": 0.0, "input_rate": 0.0}
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        net["W"].append(rng.normal(0.0, np.sqrt(2.0 / a), (starts, a, b)))
        net["b"].append(np.zeros((starts, 1, b)))
        if i < len(sizes) - 2:
            for key, v in (("gamma", 1.0), ("beta", 0.0), ("mean", 0.0), ("var", 1.0)):
                net[key].append(np.full((starts, 1, b), v))
    return net


def _forward(net, X, rate, input_rate, train, rng):
    """Forward pass keeping what the backward pass needs. train: batch statistics; else running ones."""
    rng = _rng(rng)
    H = X * dropout_mask(X.shape, input_rate, rng) if input_rate else X
    cache = {"H": [H], "Z": [], "bn": [], "masks": [], "stats": []}
    for i in range(len(net["W"]) - 1):
        Z = np.matmul(H, net["W"][i]) + net["b"][i]
        if net["batchnorm"]:
            if train:
                Z, bn = batchnorm_forward(Z, net["gamma"][i], net["beta"][i])
                cache["bn"].append(bn)
                cache["stats"].append((bn[4], bn[1]))
            else:
                Z = net["gamma"][i] * (Z - net["mean"][i]) / np.sqrt(net["var"][i] + EPS) + net["beta"][i]
        cache["Z"].append(Z)
        H = np.maximum(Z, 0.0)
        if rate:
            M = dropout_mask(H.shape, rate, rng)
            cache["masks"].append(M)
            H = H * M
        cache["H"].append(H)
    cache["logit"] = (np.matmul(H, net["W"][-1]) + net["b"][-1])[..., 0]
    return cache


def reg_loss_grad(net, X, y, rate: float = 0.0, input_rate: float = 0.0, weight_decay: float = 0.0,
                  train: bool = True, rng=SEED) -> dict:
    """The loss of each network on its patients, with the weight-decay penalty, and the slope for every weight.

    🗣️ Plain: score the chances against the recorded diagnoses, add a charge for large weights, then pass the blame
    backwards through the same dropped-out neurons and the same batch ruler that the forward pass used.
    💻 Developer: forward (dropout masks and batch statistics if train, else none and running statistics); output
    δ = (p − y)/n; per layer, last to first: dW = Hᵀδ + λW, db = Σδ; δ ← δWᵀ, times the dropout mask, times 1[z > 0],
    then through batchnorm_backward. Returns {'loss' (starts,) = log loss + penalty, 'penalty', 'p' (starts, patients),
    'grads' {'W', 'b', 'gamma', 'beta'}, 'stats' [(batch mean, batch var) per hidden layer]}. About twice the forward
    cost. An integer rng gives the same masks on every call.
    🔬 Technical: minimises (1/n)Σ −[y log p + (1 − y) log(1 − p)] + (λ/2)Σ‖W‖², the penalty on weights only, not on
    biases or batch-norm parameters (Gal and Ghahramani's eq. 1 also charges biases). With plain gradient descent the
    penalty's slope λW shrinks every weight by the factor (1 − ηλ) each step: weight decay. Dropout makes the loss a
    random draw; its expectation over masks is what training reduces.

    Hand-derived: one input, one hidden ReLU neuron, W = [[1]], [[1]], b = 0, x = 1, y = 1: z = 1, p = σ(1) = 0.731059,
    loss −ln p = 0.313262; dW_out = (p − 1)·1 = −0.268941 and dW_in = −0.268941; with λ = 0.1 the loss rises by
    0.1·(1 + 1)/2 = 0.1 and each dW by 0.1.
    """
    X, Y = _stack(X, y)
    c = _forward(net, X, rate, input_rate, train, rng)
    z, n = c["logit"], X.shape[-2]
    p = _sigmoid(z)
    logloss = np.mean(np.logaddexp(0.0, z) - Y * z, axis=-1)
    penalty = 0.5 * weight_decay * sum((W ** 2).sum(axis=(-2, -1)) for W in net["W"])
    grads = {"W": [None] * len(net["W"]), "b": [None] * len(net["W"]), "gamma": [], "beta": []}
    d = ((p - Y) / n)[..., None]
    for i in reversed(range(len(net["W"]))):
        grads["W"][i] = np.matmul(np.swapaxes(c["H"][i], -1, -2), d) + weight_decay * net["W"][i]
        grads["b"][i] = d.sum(axis=-2, keepdims=True)
        if i == 0:
            break
        d = np.matmul(d, np.swapaxes(net["W"][i], -1, -2))
        if rate:
            d = d * c["masks"][i - 1]
        d = d * (c["Z"][i - 1] > 0)
        if net["batchnorm"] and train:
            d, dg, db = batchnorm_backward(d, c["bn"][i - 1])
            grads["gamma"].insert(0, dg)
            grads["beta"].insert(0, db)
        elif net["batchnorm"]:
            g = net["gamma"][i - 1] / np.sqrt(net["var"][i - 1] + EPS)
            Zhat = (c["Z"][i - 1] - net["beta"][i - 1]) / net["gamma"][i - 1]
            grads["gamma"].insert(0, (d * Zhat).sum(axis=-2, keepdims=True))
            grads["beta"].insert(0, d.sum(axis=-2, keepdims=True))
            d = d * g
    return {"loss": logloss + penalty, "penalty": penalty, "p": p, "grads": grads, "stats": c["stats"]}


def reg_predict_proba(net, X, passes: int = 0, seed: int = SEED, logit: bool = False) -> np.ndarray:
    """The chance of diagnosis 1 per network and patient: one fixed pass, or many passes with dropout left on.

    🗣️ Plain: normally the trained network answers once, with every neuron present. Monte Carlo dropout asks it many
    times, sending a different random set of neurons home each time, the same way as in training; the average is the
    answer and the scatter of the answers is a measure of how unsure the network is about that patient.
    💻 Developer: passes 0: dropout off and running batch-norm statistics, returns (starts, patients). passes T: T
    forward passes with the rates the network was trained with ('rate', 'input_rate'), running statistics, returns
    (T, starts, patients); average over axis 0 for the MC mean, SD over axis 0 for the spread. logit=True returns the
    output neuron's sum before the squeeze (Gal and Ghahramani's "softmax input") instead of the chance. O(T·n·Σ in·out).
    🔬 Technical: Gal and Ghahramani (2016), eq. 6: E[y*] ≈ (1/T)Σₜ ŷ(x*, ωₜ) with masks ωₜ ~ q(ω); their predictive
    variance adds τ⁻¹ to the passes' sample variance (eq. 7), which for a classifier's chance we leave out. With rate 0
    every pass is the same. σ is flat near 0 and 1, so the SD of the chances shrinks towards 0 once every pass is far
    out in a tail, however much the passes' logits differ; the SD of the logits has no such ceiling.

    Hand-derived: one input x = 1, two hidden neurons with weights 1 in and 1 out, biases 0: the fixed pass has hidden
    answers [1, 1], logit 2 and chance σ(2) = 0.8808. With rate 0.5 each mask is [0, 0], [0, 2], [2, 0] or [2, 2],
    chance 1/4 each, so the logit is 0, 2, 2 or 4 and the passes average (σ(0) + 2σ(2) + σ(4))/4 = 0.8109, below the
    fixed pass; 20,000 passes land within 0.01 of it. With logit=True the passes are 0, 2, 2 or 4 exactly. With rate 0
    every pass equals the fixed pass.
    """
    X, out = _stack(X), (lambda z: z) if logit else _sigmoid
    if passes <= 0:
        return out(_forward(net, X, 0.0, 0.0, False, None)["logit"])
    rng = np.random.default_rng(seed)
    return np.stack([out(_forward(net, X, net["rate"], net["input_rate"], False, rng)["logit"])
                     for _ in range(passes)])


def reg_fit(X, y, hidden=(128, 128), starts: int = 1, rate: float = 0.0, input_rate: float = 0.0,
            batchnorm: bool = False, weight_decay: float = 0.0, lr: float = 0.05, momentum: float = 0.9,
            batch: int = 20, epochs: int = 200, X_eval=None, y_eval=None, every: int = 10, seed: int = SEED) -> dict:
    """Train networks by mini-batches with any mix of dropout, batch normalisation and weight decay; record the gap.

    🗣️ Plain: show the network a handful of past patients at a time, move every weight a little, and repeat until
    every patient has been seen `epochs` times. Every few rounds, score it with all neurons present on its own past
    patients and on later ones; the difference between the two is the gap that regularisation tries to close.
    💻 Developer: net = reg_init([d, *hidden, 1], starts, batchnorm, seed); per epoch shuffle, per batch
    g = reg_loss_grad(train=True); momentum: v ← μv − lr·g, w ← w + v; batch-norm running statistics ← 0.9·old +
    0.1·batch (variance × m/(m − 1)). Every `every` epochs (and at 0) records, with dropout off: 'train_loss',
    'train_error' and, if X_eval is given, 'eval_loss', 'eval_error' (each (records, starts); loss is the log loss
    without the penalty) and 'epoch'. Returns {'net', 'history'}. O(epochs·n·Σ in·out) per network.
    🔬 Technical: stochastic gradient descent with momentum on the objective of reg_loss_grad. Dropout (Srivastava et
    al. 2014), batch normalisation (Ioffe and Szegedy 2015) and the L2 penalty all change what the walk minimises or how
    it walks; none guarantees a smaller gap, and a smaller gap can come from a worse fit to the past patients.

    Hand-derived: with weight_decay 0.1, lr 0.1, momentum 0 and no data signal (y half 0, half 1, X all zero) every
    weight, hidden and output, shrinks by the factor 0.99 each step; the history has epochs/every + 1 rows.
    """
    X, Y = _stack(X, y)
    if X.shape[0] == 1 and starts > 1:
        X, Y = np.repeat(X, starts, 0), np.repeat(Y, starts, 0)
    starts, n = X.shape[0], X.shape[1]
    net = reg_init([X.shape[-1], *hidden, 1], starts, batchnorm, seed)
    net["rate"], net["input_rate"] = float(rate), float(input_rate)
    keys = [("W", i) for i in range(len(net["W"]))] + [("b", i) for i in range(len(net["b"]))]
    if batchnorm:
        keys += [("gamma", i) for i in range(len(net["gamma"]))] + [("beta", i) for i in range(len(net["beta"]))]
    vel = {k: np.zeros_like(net[k[0]][k[1]]) for k in keys}
    rng = np.random.default_rng(seed + 1)
    Xe, Ye = _stack(X_eval, y_eval) if X_eval is not None else (None, None)
    hist = {k: [] for k in ("epoch", "train_loss", "train_error", "eval_loss", "eval_error")}

    def record(epoch):
        hist["epoch"].append(epoch)
        for name, A, B in (("train", X, Y), ("eval", Xe, Ye)):
            if A is None:
                continue
            z = _forward(net, A, 0.0, 0.0, False, None)["logit"]
            hist[f"{name}_loss"].append(np.mean(np.logaddexp(0.0, z) - B * z, axis=-1))
            hist[f"{name}_error"].append(np.mean((z > 0) != (B > 0.5), axis=-1))

    record(0)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            out = reg_loss_grad(net, X[:, idx], Y[:, idx], rate, input_rate, weight_decay, True, rng)
            for k in keys:
                v = vel[k]
                v *= momentum
                v -= lr * out["grads"][k[0]][k[1]]
                net[k[0]][k[1]] += v
            for i, (mu, var) in enumerate(out["stats"]):
                m = len(idx)
                net["mean"][i] = 0.9 * net["mean"][i] + 0.1 * mu
                net["var"][i] = 0.9 * net["var"][i] + 0.1 * var * m / max(m - 1, 1)
        if epoch % every == 0:
            record(epoch)
    return {"net": net, "history": {k: np.array(v) for k, v in hist.items() if len(v)}}
