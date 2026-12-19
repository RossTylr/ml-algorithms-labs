"""shared.methods.pruning — cut a trained network's smallest weights, put the survivors back to their first values and train
again: the lottery-ticket experiment of Frankle and Carbin (2019), with its two controls (module 15, Neural Network
Foundations, 15.03.05).

Conventions follow shared.methods.losses: a network is the dict of initialisation.deep_init, every array carries one
network per start, and a mask is a list like net['W'] of 0/1 arrays (biases are never pruned).

Cost: one round of lottery_rounds is as many trainings as there are arms; the masks cost a sort of each layer."""
from __future__ import annotations

import numpy as np

from .initialisation import deep_init
from .losses import loss_fit

__all__ = ["magnitude_masks", "shuffle_masks", "lottery_rounds"]

SEED = 42


def magnitude_masks(net, masks=None, rate: float = 0.2, out_rate: float | None = None) -> list:
    """Cut the share `rate` of each layer's surviving weights that training left smallest.

    🗣️ Plain: after training, a connection whose weight is close to 0 hardly changes any answer. Cross out the weakest
    fifth of the connections still standing in every layer, and keep a list of which remain.
    💻 Developer: per layer and network: s = surviving weights, cut = round(rate·s); mask = 0 for the cut smallest |W|
    among them. The output layer uses out_rate (None: rate/2, as in the paper). masks None means nothing pruned yet.
    Returns a new list of 0/1 arrays. O(weights·log weights).
    🔬 Technical: unstructured, layer-wise magnitude pruning (Han et al. 2015; Frankle and Carbin 2019, section 2).
    Magnitude is a proxy for the loss a weight's removal costs: it ignores curvature (LeCun et al. 1990) and the size of
    the weight's input.

    Hand-derived: one layer W = [[3, −1, 0.5, 2]], rate 0.5 → mask [1, 0, 0, 1]; pruned again at 0.5, one of the two
    survivors goes: [1, 0, 0, 0].
    """
    masks = [np.ones_like(W) for W in net["W"]] if masks is None else masks
    out, last = [], len(net["W"]) - 1
    for i, (W, m) in enumerate(zip(net["W"], masks)):
        r = (rate / 2 if out_rate is None else out_rate) if i == last and last > 0 else rate
        flat, keep = np.abs(W).reshape(len(W), -1), m.reshape(len(m), -1) > 0
        new = keep.copy()
        for k in range(len(W)):
            alive = np.flatnonzero(keep[k])
            new[k, alive[np.argsort(flat[k, alive], kind="stable")[: int(round(r * len(alive)))]]] = False
        out.append(new.reshape(W.shape).astype(float))
    return out


def shuffle_masks(masks, seed: int = SEED) -> list:
    """The same number of connections per layer, at random places.

    🗣️ Plain: keep as many connections as the pruned network did, but choose them by lottery, to see whether it matters
    which ones were kept.
    💻 Developer: per layer and network, a random permutation of the mask's entries; default_rng(seed). O(weights).
    🔬 Technical: the random sparse network of Frankle and Carbin's Figure 1 (dashed lines), matched layer by layer, so
    that only the structure differs, not the sparsity.

    Hand-derived: a mask [1, 0, 0, 1] becomes another arrangement of two ones and two zeros; a mask of ones is unchanged.
    """
    rng = np.random.default_rng(seed)
    return [rng.permuted(m.reshape(len(m), -1), axis=1).reshape(m.shape) for m in masks]


def lottery_rounds(X, y, hidden=(64, 64), rounds: int = 10, rate: float = 0.2, seed: int = SEED, **fit) -> dict:
    """Prune and rewind, round after round, with two controls: new first weights, and connections kept at random.

    🗣️ Plain: train the network; cross out its weakest connections; put the others back to the exact weights they had
    before any training; train again. Do that round after round and the network shrinks. Beside each shrunken network
    train two others of the same size: one with the same connections but fresh first weights, one with the same first
    weights but connections kept at random. If the first beats both, its connections and their first weights belong
    together.
    💻 Developer: θ₀ = deep_init(…, seed). Each round: ticket = loss_fit(net=θ₀, masks=m), 'reinit' = loss_fit(net=θ₀′,
    masks=m) with θ₀′ from another seed each round, 'random' = loss_fit(net=θ₀, masks=shuffle_masks(m)); then m ←
    magnitude_masks(ticket, m, rate). `fit` goes to loss_fit (loss, lr, epochs, X_eval, every…). Returns {'kept'
    (rounds + 1,): share of weights left, 'ticket', 'reinit', 'random': lists of loss_fit results, 'masks'}. Cost: 3
    trainings a round (1 in round 0, where the ticket is the whole network and both controls repeat it).
    🔬 Technical: iterative magnitude pruning with resetting to θ₀ (Frankle and Carbin 2019). The hypothesis: some m with
    ‖m‖₀ ≪ |θ| trains from m ⊙ θ₀ to at least the full network's accuracy in at most its training time. Reinitialising
    tests θ₀, shuffling tests m; neither says why a ticket trains well.

    Hand-derived: rate 0.5 with no hidden layer and 4 weights keeps shares 1, 0.5, 0.25 over 2 rounds; every ticket's
    epoch-0 weights are θ₀ times its mask; pruned weights are 0 after training.
    """
    X = np.asarray(X, float)
    starts = X.shape[0] if X.ndim == 3 else 1
    sizes = [X.shape[-1], *hidden, 1]
    first = deep_init(sizes, "he", "relu", starts, seed)
    masks, out = [np.ones_like(W) for W in first["W"]], {"kept": [], "ticket": [], "reinit": [], "random": [], "masks": []}
    for r in range(rounds + 1):
        out["kept"].append(sum(m.sum() for m in masks) / sum(m.size for m in masks))
        out["masks"].append(masks)
        ticket = loss_fit(X, y, net=first, masks=masks, seed=seed, **fit)
        out["ticket"].append(ticket)
        if r == 0:
            out["reinit"].append(ticket)
            out["random"].append(ticket)
        else:
            fresh = deep_init(sizes, "he", "relu", starts, seed + 1000 + r)
            out["reinit"].append(loss_fit(X, y, net=fresh, masks=masks, seed=seed, **fit))
            out["random"].append(loss_fit(X, y, net=first, masks=shuffle_masks(masks, seed + r), seed=seed, **fit))
        masks = magnitude_masks(ticket["net"], masks, rate)
    out["kept"] = np.array(out["kept"])
    return out
