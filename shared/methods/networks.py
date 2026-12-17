"""shared.methods.networks — small fully connected neural networks from scratch in NumPy (module 15, Neural Network
Foundations, 15.01.01): a layer of hidden neurons between the markers and the diagnosis, its random or deliberately
equal start, the forward pass, the loss and its gradient by back-propagation, and training by full sweeps.

Conventions. X is patients × markers, y is 0/1. Every neuron, the output one included, returns σ(w·input + b) with
σ(z) = 1/(1 + e^(−z)). A network is a list of layers [W, b] with W of shape (starts, in, out) and b (starts, 1, out):
every function trains or scores many networks side by side, one per start, and they never share anything. X may also be
(starts, patients, markers) and y (starts, patients), so that each network has its own past patients.

Cost: one sweep of one network with d markers, h hidden neurons and n patients is O(n·h·d); memory O(n·h)."""
from __future__ import annotations

import numpy as np

from .autoencoders import adam_step

__all__ = ["mlp_init", "mlp_forward", "mlp_predict_proba", "mlp_loss_grad", "mlp_fit"]

SEED = 42


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def _X(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X.reshape(-1, 1) if X.ndim == 1 else X


def mlp_init(sizes, starts: int = 1, spread: float | None = None, same: bool = False, seed: int = SEED) -> list:
    """Fresh, untrained networks: a random weight on every connection, or one shared weight for every hidden neuron.

    🗣️ Plain: before any learning every neuron needs a first opinion about each marker. Drawn at random, the opinions
    differ, and training can send the neurons different ways. Give two neurons the same first opinion and they receive
    the same corrections for ever after, so they stay copies of each other.
    💻 Developer: sizes = [markers, hidden…, 1]; for each layer W (starts, in, out) and b (starts, 1, out) are uniform
    on ±spread; spread None uses Glorot's ±√(6/(in + out)) and b = 0. same=True copies the first hidden neuron's
    incoming weights, bias and outgoing weights to all its neighbours in the layer. default_rng(seed). O(weights).
    🔬 Technical: permuting the neurons of a layer leaves the function unchanged; a point fixed by such a permutation
    has a gradient fixed by it too, so gradient descent never leaves the set of equal neurons (Rumelhart, Hinton and
    Williams 1986: "to break symmetry we start with small random weights"). Glorot and Bengio (2010) for the default.

    Hand-derived: sizes [2, 3, 1], starts 4: W shapes (4, 2, 3) and (4, 3, 1), 13 weights per network; spread 0.3 puts
    all of them inside ±0.3; same=True leaves 5 distinct values per network (two in, one bias, one out, one bias).
    """
    rng, layers = np.random.default_rng(seed), []
    for a, b in zip(sizes[:-1], sizes[1:]):
        s = np.sqrt(6 / (a + b)) if spread is None else spread
        W = rng.uniform(-s, s, (starts, a, b))
        layers.append([W, np.zeros((starts, 1, b)) if spread is None else rng.uniform(-s, s, (starts, 1, b))])
    if same:
        for (W, b), (V, _) in zip(layers[:-1], layers[1:]):
            W[:], b[:], V[:] = W[:, :, :1], b[:, :, :1], V[:, :1, :]
    return layers


def mlp_forward(layers, X) -> list:
    """The forward pass: every layer's outputs, the markers first and the chance of diagnosis 1 last.

    🗣️ Plain: each hidden neuron adds up the markers, weighted, and answers between 0 (no) and 1 (yes). The output
    neuron does the same with the hidden neurons' answers, and its answer is the patient's chance of the diagnosis.
    💻 Developer: H ← X; for W, b in layers: H ← σ(H @ W + b), appended. Returns [X, H₁, …, P] with H of shape (starts,
    patients, neurons) and P (starts, patients, 1). O(n·Σ in·out).
    🔬 Technical: f(x) = σ(v·σ(Wᵀx + b) + c) with one hidden layer; with no hidden layer it is logistic regression.

    Hand-derived: W = [[6, −6], [−6, 6]], b = −3, V = 8, c = −4. Markers (0, 0): hidden σ(−3) = 0.0474 twice, output
    σ(16·0.0474 − 4) = σ(−3.2412) = 0.0376. Markers (1, 0): hidden σ(3) = 0.9526 and σ(−9) = 0.0001, output
    σ(3.6216) = 0.9740.
    """
    H = _X(X)
    out = [H]
    for W, b in layers:
        H = _sigmoid(np.matmul(H, W) + b)
        out.append(H)
    return out


def mlp_predict_proba(layers, X) -> np.ndarray:
    """The chance of diagnosis 1 that each network gives each patient.

    🗣️ Plain: run each patient's markers through the trained network and read off the last neuron's answer.
    💻 Developer: mlp_forward(layers, X)[-1][..., 0], shape (starts, patients).
    🔬 Technical: trained on the log loss the output estimates P(y = 1 | x); it is calibrated only as far as the network
    is wide enough, trained enough and not overfitted.

    Hand-derived: the network of mlp_forward gives (0, 0), (0, 1), (1, 0), (1, 1) the chances 0.0376, 0.9740, 0.9740,
    0.0376: XOR with two hidden neurons.
    """
    return mlp_forward(layers, X)[-1][..., 0]


def mlp_loss_grad(layers, X, y, loss: str = "log") -> dict:
    """The loss of each network on its patients, and the slope of that loss for every weight (back-propagation).

    🗣️ Plain: score the network's chances against the recorded diagnoses, then pass the blame backwards. The output
    neuron's error is shared among the hidden neurons by how strongly each was listened to, and each weight learns
    which way to move to shrink the error.
    💻 Developer: forward; output δ = P − y ("log", divided by n) or (P − y)·P(1 − P) ("squared"); per layer, last to
    first: dW = Hᵀδ, db = Σδ, δ ← (δWᵀ)·H(1 − H). Returns {'loss' (starts,), 'p' (starts, patients), 'grads' (a list of
    [dW, db])}. About twice the cost of the forward pass.
    🔬 Technical: "log" is −(1/n)Σ[y log p + (1 − y) log(1 − p)]; "squared" is E = ½Σ(p − y)², eq. 3 of Rumelhart,
    Hinton and Williams (1986), whose eqs 4–7 are the recursion here. The loss is not convex in the weights once there is
    a hidden layer.

    Hand-derived: one hidden neuron, all weights 0, the four XOR patients: every hidden answer and chance is 0.5, the log
    loss is ln 2, the errors P − y sum to 0 and every gradient is 0. One patient x = 1, y = 1, W = 1, b = 0, V = 1, c = 0:
    h = σ(1) = 0.731059, p = σ(h) = 0.675038, dV = (p − 1)h = −0.237567, dW = (p − 1)·h(1 − h) = −0.063892.
    """
    y = np.asarray(y, float)
    H = mlp_forward(layers, X)
    P, Y = H[-1], (y if y.ndim == 2 else y[None, :])[..., None]
    if loss == "log":
        q = np.clip(P, 1e-12, 1 - 1e-12)
        value, d = -np.mean(Y * np.log(q) + (1 - Y) * np.log(1 - q), axis=(1, 2)), (P - Y) / P.shape[1]
    elif loss == "squared":
        value, d = 0.5 * np.sum((P - Y) ** 2, axis=(1, 2)), (P - Y) * P * (1 - P)
    else:
        raise ValueError(f"loss must be 'log' or 'squared', not {loss!r}")
    grads = [None] * len(layers)
    for i in reversed(range(len(layers))):
        T = np.swapaxes(H[i], -1, -2)
        grads[i] = [np.matmul(T, d), d.sum(1, keepdims=True)]
        if i:
            d = np.matmul(d, np.swapaxes(layers[i][0], -1, -2)) * H[i] * (1 - H[i])
    return {"loss": value, "p": P[..., 0], "grads": grads}


def mlp_fit(X, y, hidden=(4,), starts: int = 1, loss: str = "log", how: str = "adam", lr: float = 0.02,
            momentum: float = 0.9, n_sweeps: int = 2000, anneal: bool = False, spread: float | None = None,
            same: bool = False, seed: int = SEED) -> dict:
    """Train networks with the given hidden layers by full sweeps: look at every patient, then move every weight once.

    🗣️ Plain: show the network all the past patients, work out which way each weight should move, move it a little, and
    repeat. One pass over everyone is a *sweep*. Several starts train several separate networks from different random
    first weights.
    💻 Developer: layers = mlp_init([d, *hidden, 1], starts, spread, same, seed); per sweep g = mlp_loss_grad; "adam":
    adam_step at rate lr (cosine-annealed to 0 if anneal); "momentum": v ← momentum·v − lr·g, w ← w + v. hidden = ()
    is logistic regression. Returns {'layers', 'loss' (sweeps + 1, starts), 'right' (sweeps + 1, starts): the share of
    the training patients on their side of 0.5, before the first sweep and after each}. O(n_sweeps·starts·n·h·d).
    🔬 Technical: "momentum" with the squared loss is eq. 9 of Rumelhart, Hinton and Williams (1986). With a hidden layer
    the loss has local minima and flat stretches, so the end point depends on the start; nothing guarantees the global
    minimum. Cybenko (1989) and Hornik, Stinchcombe and White (1989) say that a wide enough layer can come as close as
    wished to any continuous function on a bounded box, not that this training finds it.

    Hand-derived: from same = True the hidden neurons are still equal after any number of sweeps. With hidden = () the fit
    on separable patients puts all of them on the right side; on the four XOR patients the best log loss of a single
    neuron is ln 2 = 0.693147, every chance 0.5.
    """
    X, y = _X(X), np.asarray(y, float)
    layers = mlp_init([X.shape[-1], *hidden, 1], starts, spread, same, seed)
    params, state = [a for layer in layers for a in layer], {}
    velocity, hist, right, side = [np.zeros_like(p) for p in params], [], [], y > 0.5
    for t in range(n_sweeps + 1):
        out = mlp_loss_grad(layers, X, y, loss)
        hist.append(out["loss"])
        right.append(((out["p"] > 0.5) == side).mean(1))
        if t == n_sweeps:
            break
        grads = [g for layer in out["grads"] for g in layer]
        if how == "adam":
            adam_step(params, grads, state, lr * (0.5 * (1 + np.cos(np.pi * t / n_sweeps)) if anneal else 1.0))
        else:
            for p, v, g in zip(params, velocity, grads):
                v *= momentum
                v -= lr * g
                p += v
    return {"layers": layers, "loss": np.array(hist), "right": np.array(right)}
