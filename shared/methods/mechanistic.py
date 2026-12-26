"""shared.methods.mechanistic — reading a small trained network from the inside (module 27, Explainability, 27.03.02):
what each hidden neuron of a one-hidden-layer network responds to (its line, the input that excites it most, the patients
that excite it most), linear probes that ask whether a concept can be read off a layer, erasing a direction from a layer,
and the on/off ("switch") reading of a network whose neurons are treated as detectors that either fire or do not.

Conventions. Networks are shared.methods.networks lists of layers [W, b], W of shape (starts, in, out), b (starts, 1, out),
every neuron σ(w·input + b). A layer's activations H are patients × neurons. Concepts are 0/1 labels, one per patient.

Cost: neuron_lines O(d·h); activation_max O(steps·Σ in·out) for one input; linear_probe O(n_iter·n·h); remove_direction,
switch_forward and switch_gap O(n·h)."""
from __future__ import annotations

import numpy as np

from . import classification as cl
from .evaluation import auc_midrank

__all__ = ["neuron_lines", "activation_max", "top_patients", "linear_probe", "remove_direction", "switch_forward",
           "switch_gap"]

SEED = 42


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def neuron_lines(layers, start: int = 0) -> dict:
    """Where each first-layer neuron of a two-marker network switches on: the direction it faces and its distance from 0.

    🗣️ Plain: a hidden neuron adds the two markers, each times its own weight, adds a constant, and squashes the total
    to between 0 and 1. It reads 0.5 exactly on one straight line across the chart of marker 1 against marker 2, and
    more than 0.5 on one side. The line's direction and its distance from the middle of the chart say what the neuron
    responds to: "both markers high", say, or "marker 1 above marker 2".
    💻 Developer: w = W[start][:, j], b = b[start][0, j]; angle = atan2(w₂, w₁) in degrees, offset = −b/‖w‖, slope = ‖w‖,
    from_diagonal = the angle to the nearest of the lines x₂ = ±x₁ (0–45°), from_axis = 45 − from_diagonal. O(h).
    🔬 Technical: h_j(x) = σ(w_jᵀx + b_j) is constant on lines perpendicular to w_j and equals ½ on
    {x : ŵ_jᵀx = −b_j/‖w_j‖}; ‖w_j‖ sets how sharply it rises: from 0.1 to 0.9 over a distance 2 ln 9/‖w_j‖ along ŵ_j.

    Hand-derived: w = (6, 6), b = −3: angle 45, offset 3/(6√2) = 0.353553, slope 8.485281, 0° from a diagonal and 45°
    from an axis. w = (0, −4), b = 2: angle −90, offset −0.5 (on where x₂ < 0.5), 45° from a diagonal, 0° from an axis.
    """
    W, b = (np.asarray(a, float) for a in layers[0])
    if W.shape[1] != 2:
        raise ValueError("neuron_lines reads two-marker networks only")
    w, c = W[start], b[start, 0]
    slope = np.linalg.norm(w, axis=0)
    angle = np.degrees(np.arctan2(w[1], w[0]))
    diag = np.abs((angle % 90) - 45)
    return {"angle": angle, "offset": -c / slope, "slope": slope, "from_diagonal": diag, "from_axis": 45 - diag}


def activation_max(layers, layer: int, unit: int, lo, hi, start: int = 0, steps: int = 200, lr: float = 0.05,
                   x0=None) -> dict:
    """Feature visualisation by activation maximisation: the input, inside the patients' range, that excites one neuron most.

    🗣️ Plain: start from a middling patient and keep nudging the markers in whichever direction raises the neuron's
    output, never leaving the range real patients span. Where the nudging stops is the neuron's ideal patient, the
    picture it "likes" best.
    💻 Developer: x ← x0 (default the box centre); repeat steps times: g = ∂h_unit/∂x by back-propagation through layers
    up to `layer` (1 = first hidden layer, len(layers) = output); x ← clip(x + lr·g/‖g‖, lo, hi). Returns {'x', 'h',
    'path' (steps + 1, d)}. O(steps·Σ in·out).
    🔬 Technical: projected normalised gradient ascent on max_{x ∈ [lo, hi]} h(x) (Erhan et al. 2009). For a first-layer
    neuron, h = σ(wᵀx + b) rises along w everywhere, so the maximiser over a box is the corner sign(w) points to (on a face
    if some w_i = 0): the method returns the extreme of the range, not the extent of the neuron's region.

    Hand-derived: the neuron w = (6, 6), b = −3 over the box [−1, 1]², from (0, 0): x = (1, 1), h = σ(9) = 0.999877.
    """
    W0 = np.asarray(layers[0][0], float)[start]
    lo, hi = np.broadcast_to(np.asarray(lo, float), W0.shape[:1]), np.broadcast_to(np.asarray(hi, float), W0.shape[:1])
    x = (lo + hi) / 2 if x0 is None else np.asarray(x0, float).copy()
    path = [x.copy()]
    for _ in range(steps):
        H = [x[None, :]]
        for W, b in layers[:layer]:
            H.append(_sigmoid(H[-1] @ np.asarray(W, float)[start] + np.asarray(b, float)[start]))
        d = np.zeros_like(H[layer])
        d[0, unit] = H[layer][0, unit] * (1 - H[layer][0, unit])
        for i in reversed(range(layer)):
            d = d @ np.asarray(layers[i][0], float)[start].T
            if i:
                d = d * H[i] * (1 - H[i])
        g = d[0]
        n = np.linalg.norm(g)
        if n == 0:
            break
        x = np.clip(x + lr * g / n, lo, hi)
        path.append(x.copy())
    h = x[None, :]
    for W, b in layers[:layer]:
        h = _sigmoid(h @ np.asarray(W, float)[start] + np.asarray(b, float)[start])
    return {"x": x, "h": float(h[0, unit]), "path": np.array(path)}


def top_patients(H, k: int) -> np.ndarray:
    """Feature visualisation by dataset examples: the k patients who excite each neuron most.

    🗣️ Plain: instead of inventing an ideal patient, list the real patients for whom the neuron's output was highest.
    💻 Developer: np.argsort(−H, axis=0, kind="stable")[:k].T — row j holds neuron j's top k patients, highest first,
    ties by patient order. O(n log n·h).
    🔬 Technical: the top-k order statistic of h_j over the sample; it shows where the sample is densest near the
    neuron's maximum, and nothing about inputs the sample lacks.

    Hand-derived: H = [[0.1, 0.9], [0.8, 0.2], [0.5, 0.5]], k = 2: neuron 0 → patients [1, 2], neuron 1 → [0, 2].
    """
    return np.argsort(-np.asarray(H, float), axis=0, kind="stable")[:k].T


def linear_probe(H_train, c_train, H_test, c_test, lr: float = 0.5, n_iter: int = 3000, l2: float = 0.0) -> dict:
    """A linear probe: can a straight-line reader tell a concept from a layer's activations, on patients it was not fitted on?

    🗣️ Plain: take what one layer of the network outputs for each patient, and fit the simplest possible reader, a
    weighted sum with a cut-off, to say yes or no to a concept such as "marker 1 is raised". If the reader is right on
    new patients, the layer holds that concept in a form a straight line can read. It does not show that the network
    itself reads it.
    💻 Developer: z-score the columns with the training mean and SD; β = classification.logistic_fit(Z_train, c_train);
    auc = evaluation.auc_midrank(c_test, σ([1 | Z_test]β)). direction = β₁…/SD scaled to length 1: the direction in the
    layer's own units along which the probe reads. Returns {'auc', 'beta', 'mu', 'sd', 'direction'}. O(n_iter·n·h).
    🔬 Technical: logistic regression on standardised activations (Alain and Bengio 2016); the AUC is the held-out
    Mann–Whitney statistic of the probe's score. A probe measures linear decodability, not use: an untrained layer, or
    the raw input, may score as high (Hewitt and Liang 2019). With separable classes and l2 = 0 the slopes keep growing
    and the direction depends on n_iter (it tends to the maximum-margin one).

    Hand-derived: H = [[0, 0], [0, 1], [1, 0], [1, 1]] with the concept equal to column 2, [0, 1, 0, 1], on train and
    test: by symmetry column 1 gets weight 0, so direction = (0, 1), and the AUC is 1.0.
    """
    Htr, Hte = np.asarray(H_train, float), np.asarray(H_test, float)
    mu, sd = Htr.mean(0), Htr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    beta = cl.logistic_fit((Htr - mu) / sd, c_train, lr=lr, n_iter=n_iter, l2=l2)
    u = beta[1:] / sd
    score = cl.logistic_predict_proba((Hte - mu) / sd, beta)
    return {"auc": float(auc_midrank(np.asarray(c_test), score)), "beta": beta, "mu": mu, "sd": sd,
            "direction": u / np.linalg.norm(u)}


def remove_direction(H, u, mu=None) -> np.ndarray:
    """Erase one direction from a layer: every patient's activations with their spread along u taken away.

    🗣️ Plain: if a probe reads a concept along one direction of the layer, flatten every patient onto the average along
    that direction, leave everything else as it was, and see whether the network's answers change. If they barely do,
    the network was not reading that direction.
    💻 Developer: û = u/‖u‖; H − ((H − mu)·û) ûᵀ, mu defaulting to the column means of H. O(n·h).
    🔬 Technical: the orthogonal projection of H − μ onto û^⊥, plus μ (one step of amnesic probing, Elazar et al. 2021).
    A linear readout v changes by −(vᵀû)((h − μ)ᵀû), so it is untouched when v ⊥ û; information about the concept that
    sits in the other directions, linearly or not, stays.

    Hand-derived: H = [[1, 2], [3, 4]], u = (1, 0), mu = (2, 3): [[2, 2], [2, 4]].
    """
    H = np.asarray(H, float)
    u = np.asarray(u, float) / np.linalg.norm(u)
    mu = H.mean(0) if mu is None else np.asarray(mu, float)
    return H - np.outer((H - mu) @ u, u)


def switch_forward(layers, X) -> np.ndarray:
    """The on/off reading of a network: each hidden neuron replaced by a switch, 1 where it reads above 0.5 and 0 below.

    🗣️ Plain: describing a neuron as "it fires for both markers high" treats it as a switch that is either on or off.
    This runs the network that description describes: every hidden neuron outputs exactly 1 or 0, and only the final
    neuron keeps its smooth squashing, so its answer can be set against the real network's.
    💻 Developer: H ← X; for every hidden layer: H ← 1[H @ W + b > 0]; the output layer as usual, σ(H @ W + b). Returns
    the chance of diagnosis 1, (starts, patients). O(n·Σ in·out).
    🔬 Technical: replaces σ by the Heaviside step in the hidden layers, the limit of σ(k·z) as k → ∞. With one hidden
    layer its call is the network's wherever Σ_j |v_j| σ(−|z_j|) < |vᵀs + c| (switch_gap); it can differ near any
    neuron's line, and also away from every line when the output weights are large or the switch logit is near 0.

    Hand-derived: the XOR network of networks.mlp_forward (W = [[6, −6], [−6, 6]], b = −3, V = 8, c = −4): at (1, 0) the
    switches read (1, 0) and the chance is σ(4) = 0.982014 (the smooth network 0.9740); at (0, 0) σ(−4) = 0.017986.
    """
    H = np.asarray(X, float)
    for i, (W, b) in enumerate(layers):
        Z = np.matmul(H, np.asarray(W, float)) + np.asarray(b, float)
        H = _sigmoid(Z) if i == len(layers) - 1 else (Z > 0).astype(float)
    return H[..., 0]


def switch_gap(layers, X) -> dict:
    """How far the on/off reading of a one-hidden-layer network can sit from the network, patient by patient.

    🗣️ Plain: a neuron read as a switch is treated as fully on or fully off, but it is never quite either: a neuron
    "off" at 0.07 still passes 0.07 of its vote on, and the final neuron multiplies that by its weight for it. This adds
    up, for each patient, the most those leftovers can move the final score; where that is smaller than the switch
    reading's own score is far from the cut-off, the switch reading must give the network's answer.
    💻 Developer: Z = X @ W + b; s = 1[Z > 0]; h = σ(Z); switch_logit = s @ v + c; net_logit = h @ v + c;
    bound = σ(−|Z|) @ |v|. Returns {'switch_logit', 'net_logit', 'bound'}, each (starts, patients). O(n·h).
    🔬 Technical: net_logit − switch_logit = Σ_j v_j (h_j − s_j) and |h_j − s_j| = σ(−|z_j|), so the difference is at
    most bound in size; bound < |switch_logit| is sufficient, not necessary, for the two calls (logit above 0) to agree.
    Each term is small when |z_j| is large compared with ln |v_j|.

    Hand-derived: the XOR network of switch_forward (W = [[6, −6], [−6, 6]], b = −3, V = 8, c = −4): at (1, 0) the
    switch logit is 4, the network's 8σ(3) + 8σ(−9) − 4 = 3.621580 and the bound 8σ(−3) + 8σ(−9) = 0.380394; at (0, 0)
    −4, 16σ(−3) − 4 = −3.241186 and 16σ(−3) = 0.758814.
    """
    if len(layers) != 2:
        raise ValueError("switch_gap needs one hidden layer")
    (W, b), (V, c) = [(np.asarray(w, float), np.asarray(a, float)) for w, a in layers]
    Z = np.matmul(np.asarray(X, float), W) + b
    v = V[..., 0][:, None, :]
    return {"switch_logit": ((Z > 0) * v).sum(-1) + c[..., 0], "net_logit": (_sigmoid(Z) * v).sum(-1) + c[..., 0],
            "bound": (_sigmoid(-np.abs(Z)) * np.abs(v)).sum(-1)}
