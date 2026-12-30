"""shared.methods.crossmodal — shared-space matching from scratch (28.06.01, Vision-Language, Audio & Knowledge Graph
Embeddings): two encoders trained on pairs with the CLIP loss, the spectrogram that turns a sound into a picture an
encoder can read, and knowledge-graph embeddings (TransE and DistMult).

One idea runs through all three: give every item a short list of numbers (an embedding), and train so that the true
partner outscores the other candidates. In clip_fit the partner of a scan is its report; in kge_fit the partner of
(drug, treats) is a disease.

Conventions. A batch of pairs is two arrays with one row per pair, (XA[i], XB[i]). Encoders are autoencoders' [W, b]
layers, tanh between layers and linear at the end; inputs are centred on the training rows' mean and divided by their
overall standard deviation (one number per side). A triple is a row (head, relation, tail) of integer indices.
Optimiser: autoencoders.adam_step. Every random draw comes from default_rng(seed).

Added for 32.07.01 (Vision-Language Retrieval — CLIP-Style), at the end of the file: precision_at_k, the share of a
search's first k results that fit the query, with ties counted at their chance of being returned.
"""
from __future__ import annotations

import numpy as np

from .autoencoders import _backward, _forward, _layers, adam_step
from .contrastive import _softmax, _unit, info_nce

__all__ = ["clip_loss_grad", "clip_fit", "clip_encode", "spectrogram", "kge_loss_grad", "kge_fit", "kge_scores",
           "filtered_ranks", "precision_at_k"]

SEED = 42


def clip_loss_grad(enc_a: list, enc_b: list, XA, XB, tau: float = 0.1) -> dict:
    """The CLIP loss of two encoders on one batch of pairs, with its gradient in every weight of both.

    🗣️ Plain: one trainee describes the scans and another the reports, each with a short list of numbers. The loss is
    small when a scan's description points the same way as its own report's and away from the other reports' in the
    batch. The gradient says how each trainee should adjust.
    💻 Developer: A = enc_a(XA), B = enc_b(XB); info_nce(A, B, tau, normalise=True); push dA and dB back through each
    encoder. Returns {"loss", "grads_a", "grads_b" (lists of [dW, db]), "top1"}. O(n·weights + n²·d) time.
    🔬 Technical: Radford et al. (2021): symmetric cross-entropy over cosines divided by the temperature τ, here the
    sum of the two directions (info_nce) and not their mean, with τ fixed and not learned.

    Hand-derived: both encoders the identity on 2 numbers (W = I, b = 0), XA = XB = I₂, τ = 1: info_nce's example,
    loss 0.626523, top1 = 1.
    """
    acts_a, acts_b = _forward(enc_a, np.asarray(XA, float)), _forward(enc_b, np.asarray(XB, float))
    out = info_nce(acts_a[-1], acts_b[-1], tau, normalise=True)
    return {"loss": out["loss"], "grads_a": _backward(enc_a, acts_a, out["dA"])[0],
            "grads_b": _backward(enc_b, acts_b, out["dB"])[0], "top1": out["top1"]}


def clip_fit(XA, XB, dim: int = 16, hidden: int = 64, steps: int = 1500, batch: int = 128, tau: float = 0.1,
             lr: float = 2e-3, l2: float = 0.0, seed: int = SEED) -> dict:
    """Train two encoders on pairs so that true partners land close together: CLIP in miniature.

    🗣️ Plain: hand the two trainees a shuffled handful of stapled scan–report pairs, over and over. Each time they
    nudge their descriptions so that stapled partners agree and the rest do not. Nobody tells them what a lesion is.
    💻 Developer: side a is inputs → hidden (tanh) → dim, side b (short codes such as word counts) one linear layer.
    Repeat steps times: draw batch pairs without replacement, clip_loss_grad, add l2·W to each weight's gradient, one
    adam_step. Returns {"a", "b" (layers), "mean_a", "scale_a", "mean_b", "scale_b", "tau", "loss" (per step)}.
    O(steps·batch·(weights + batch·dim)); memory O(weights + batch²).
    🔬 Technical: stochastic minimisation of the symmetric InfoNCE loss. The population minimiser over all scores is
    log P(a, b)/(P(a)P(b)) + const (contrastive.log_pmi); an encoder pair of finite width with cosines bounded by 1/τ
    only approximates it. Non-convex: a stationary point at best. Repeated texts in a batch act as wrong answers for
    one another, which lowers the best reachable top-1 but leaves that minimiser unchanged.

    Hand-derived: steps = 0 returns the starting weights: for 3 inputs, hidden 4, dim 2 and 5 inputs on side b, the
    shapes are 3 × 4, 4 × 2 and 5 × 2; XA = [[0], [2]] has mean 1 and scale 1.
    """
    XA, XB = np.asarray(XA, float), np.asarray(XB, float)
    rng = np.random.default_rng(seed)
    m = {"tau": tau, "loss": []}
    for side, X in (("a", XA), ("b", XB)):
        m[f"mean_{side}"] = X.mean(0)
        m[f"scale_{side}"] = float((X - X.mean(0)).std()) or 1.0
    m["a"] = _layers([XA.shape[1], hidden, dim], rng)
    m["b"] = _layers([XB.shape[1], dim], rng)
    ZA, ZB = (XA - m["mean_a"]) / m["scale_a"], (XB - m["mean_b"]) / m["scale_b"]
    params = [p for layer in m["a"] + m["b"] for p in layer]
    state: dict = {}
    for _ in range(steps):
        i = rng.choice(len(ZA), min(batch, len(ZA)), replace=False)
        g = clip_loss_grad(m["a"], m["b"], ZA[i], ZB[i], tau)
        grads = [q + l2 * p if p.ndim == 2 else q
                 for p, q in zip(params, [q for layer in g["grads_a"] + g["grads_b"] for q in layer])]
        adam_step(params, grads, state, lr=lr)
        m["loss"].append(g["loss"])
    return m


def clip_encode(model: dict, X, side: str = "a") -> np.ndarray:
    """The shared-space address of each row of X, scaled to length 1, from side "a" (scans, sounds) or "b" (texts).

    🗣️ Plain: where on the shared pinboard this scan, or this sentence, is pinned.
    💻 Developer: standardise with the stored mean and scale, run the side's layers, divide each row by its length.
    clip_encode(m, scans, "a") @ clip_encode(m, texts, "b").T is the table of cosines. O(n·weights).
    🔬 Technical: f(x)/‖f(x)‖ on the unit sphere of R^dim. Zero-shot classification takes the text whose embedding
    has the largest cosine with the image's (Radford et al. 2021).

    Hand-derived: side a one identity layer, mean 0, scale 1: [3, 4] → [0.6, 0.8].
    """
    Z = (np.asarray(X, float) - model[f"mean_{side}"]) / model[f"scale_{side}"]
    return _unit(_forward(model[side], Z)[-1])[0]


def spectrogram(x, window: int, hop: int | None = None, floor: float = 1e-3) -> np.ndarray:
    """Which pitches a sound holds, moment by moment: the log-magnitude short-time Fourier transform.

    🗣️ Plain: cut the recording into short overlapping slices and ask of each slice how loud every pitch is. Stacked
    side by side, the slices make a picture, much like sheet music: time runs across, pitch runs up.
    💻 Developer: slices of `window` samples every `hop` (default window // 2), only those that fit; multiply by the
    periodic Hann taper w[n] = 0.5 − 0.5·cos(2πn/window); |rfft| divided by the taper's sum; log(· + floor). x is
    (samples,) or (clips, samples); returns (…, window // 2 + 1 pitches, slices). O(samples·log window) per clip at
    the default hop.
    🔬 Technical: S[k, m] = log(|Σₙ x[mH + n] w[n] e^{−2πikn/N}|/Σw + ε). Pitch bins are rate/N apart and each slice
    lasts N/rate seconds, so the product of the two spacings is 1: finer pitch is paid for in coarser time (the
    Gabor limit). Phase is discarded.

    Hand-derived: x = [1, −1, 1, −1], window 4: taper [0, 0.5, 1, 0.5], sum 2; tapered sound [0, −0.5, 1, −0.5]; its
    transform at pitches 0, 1, 2 is 0, −1, 2, so with floor 0 the column is log[0, 0.5, 1] = [−∞, −0.693147, 0].
    """
    x = np.asarray(x, float)
    hop = hop or max(1, window // 2)
    if x.shape[-1] < window:
        raise ValueError("the sound is shorter than one window")
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(window) / window)
    slices = np.lib.stride_tricks.sliding_window_view(x, window, axis=-1)[..., ::hop, :]
    mag = np.abs(np.fft.rfft(slices * w, axis=-1)) / w.sum()
    with np.errstate(divide="ignore"):
        return np.swapaxes(np.log(mag + floor), -1, -2)


def _kge_table(Q, E, kind):
    """Scores of every query row of Q against every entity row of E."""
    if kind == "distmult":
        return Q @ E.T
    if kind == "transe":
        return 2 * Q @ E.T - (Q ** 2).sum(1)[:, None] - (E ** 2).sum(1)[None, :]
    raise ValueError("kind is 'transe' or 'distmult'")


def _kge_query(E, R, given, rel, side, kind):
    """The point a missing partner should match: tails given heads, or heads given tails."""
    if kind == "distmult":
        return E[given] * R[rel]
    return E[given] + R[rel] if side == "tail" else E[given] - R[rel]


def kge_loss_grad(E, R, triples, kind: str = "transe") -> dict:
    """The loss of knowledge-graph embeddings on a batch of true triples, with its gradient.

    🗣️ Plain: cover the disease in "drug A treats disease X" and let the model share out its belief over every item
    in the graph; the loss is how little went to X. Then cover the drug and do the same.
    💻 Developer: score(h, r, t) = −‖E[h] + R[r] − E[t]‖² ("transe") or Σ E[h]·R[r]·E[t] ("distmult"); loss = mean over
    triples of −log softmax over all tails − log softmax over all heads. Returns {"loss", "dE", "dR"}.
    O(batch·entities·d).
    🔬 Technical: TransE (Bordes et al. 2013) asks h + r ≈ t; DistMult (Yang et al. 2015) scores hᵀdiag(r)t and is
    symmetric in h and t. Both are trained here with the full softmax over entities in place of the papers' margin loss
    with sampled negatives, and TransE's distance is squared. Other true partners of (h, r) count as wrong answers in
    the softmax.

    Hand-derived: "transe", d = 1, E = [0, 1], R = [1], the triple (0, 0, 1): tails score [−1, 0], heads [0, −1], so
    each softmax gives the truth 1/(1 + e⁻¹) = 0.731059 and the loss is 0.626523.
    """
    E, R, T = np.asarray(E, float), np.asarray(R, float), np.asarray(triples, int)
    dE, dR, loss, n = np.zeros_like(E), np.zeros_like(R), 0.0, len(T)
    for side, given, truth in (("tail", T[:, 0], T[:, 2]), ("head", T[:, 2], T[:, 0])):
        Q = _kge_query(E, R, given, T[:, 1], side, kind)
        P = _softmax(_kge_table(Q, E, kind), 1)
        loss -= float(np.mean(np.log(P[np.arange(n), truth])))
        G = P
        G[np.arange(n), truth] -= 1
        G /= n
        if kind == "distmult":
            dQ, dE_c = G @ E, G.T @ Q
            np.add.at(dE, given, dQ * R[T[:, 1]])
            np.add.at(dR, T[:, 1], dQ * E[given])
        else:                                                   # rows of G sum to 0, so the ‖Q‖² term drops out of dQ
            dQ, dE_c = 2 * G @ E, 2 * G.T @ Q - 2 * G.sum(0)[:, None] * E
            np.add.at(dE, given, dQ)
            np.add.at(dR, T[:, 1], dQ if side == "tail" else -dQ)
        dE += dE_c
    return {"loss": loss, "dE": dE, "dR": dR}


def kge_fit(triples, n_entities: int, n_relations: int, dim: int = 16, kind: str = "transe", steps: int = 1000,
            batch: int = 256, lr: float = 0.01, l2: float = 0.0, seed: int = SEED) -> dict:
    """Learn an address for every item and an arrow for every relation from the recorded triples of a knowledge graph.

    🗣️ Plain: start with every drug, gene and disease pinned at random and one arrow per kind of link. Take recorded
    facts a handful at a time and shift the pins and arrows until following "treats" from a drug ends near the
    diseases it is recorded as treating.
    💻 Developer: E, R ~ N(0, 1/d); repeat steps times: draw batch triples without replacement, kge_loss_grad, add l2·E
    and l2·R, one adam_step. Returns {"E", "R", "kind", "loss" (per step)}. O(steps·batch·entities·d) time, O((entities
    + relations)·d) memory for the model.
    🔬 Technical: maximises the sum of the two conditional log-likelihoods log p(t | h, r) + log p(h | r, t) with an
    L2 penalty; non-convex, and TransE is unchanged by moving every entity by one common vector (the penalty fixes
    it).

    Hand-derived: steps = 0 returns the start: 5 entities, 2 relations, dim 3 give E 5 × 3 and R 2 × 3, loss [].
    """
    T = np.asarray(triples, int)
    rng = np.random.default_rng(seed)
    E, R = rng.normal(0, dim ** -0.5, (n_entities, dim)), rng.normal(0, dim ** -0.5, (n_relations, dim))
    state, hist = {}, []
    for _ in range(steps):
        g = kge_loss_grad(E, R, T[rng.choice(len(T), min(batch, len(T)), replace=False)], kind)
        adam_step([E, R], [g["dE"] + l2 * E, g["dR"] + l2 * R], state, lr=lr)
        hist.append(g["loss"])
    return {"E": E, "R": R, "kind": kind, "loss": hist}


def kge_scores(model: dict, given, relation: int, candidates=None, side: str = "tail") -> np.ndarray:
    """How strongly the model believes each candidate completes the triple: one row per given item.

    🗣️ Plain: from this drug, follow the "treats" arrow and see which diseases are pinned nearest.
    💻 Developer: side "tail" scores (given, relation, candidate), "head" (candidate, relation, given). Returns
    (len(given), len(candidates)); candidates default to every entity. O(given·candidates·d).
    🔬 Technical: −‖h + r − t‖² or hᵀdiag(r)t; a ranking score, not a calibrated chance.

    Hand-derived: TransE, E = [0, 1, 3], R = [1]: from item 0 the tails score [−1, 0, −4]; the heads of item 1 score
    [0, −1, −9].
    """
    g = np.atleast_1d(np.asarray(given, int))
    C = model["E"] if candidates is None else model["E"][np.asarray(candidates, int)]
    return _kge_table(_kge_query(model["E"], model["R"], g, relation, side, model["kind"]), C, model["kind"])


def filtered_ranks(scores, target, known) -> np.ndarray:
    """The place of the hidden true partner among the candidates once the partners already on record are set aside.

    🗣️ Plain: the model lists the diseases for a drug, best first. Strike out those already recorded for it: where in
    what is left does the hidden one come? First place is 1; a tie shares the places it covers.
    💻 Developer: scores (q × c), target (q,) column of the truth, known (q × c) bool, True where the partner is on
    record (the target itself is never struck out). rank = 1 + #higher + ½·#tied others. O(q·c).
    🔬 Technical: the "filtered" ranking of Bordes et al. (2013), with mid-ranks for ties, so a constant scorer gets
    the average rank and not the best. Mean reciprocal rank is the mean of 1/rank; hits@k the share with rank ≤ k.

    Hand-derived: scores [5, 4, 3, 3], target column 2, known column 0: one higher (4), one tie → rank 2.5; with
    nothing known, 3.5.
    """
    S = np.array(scores, float)
    q, t = np.arange(len(S)), np.asarray(target, int)
    s = S[q, t][:, None]
    keep = ~np.asarray(known, bool)
    keep[q, t] = False
    return 1 + ((S > s) & keep).sum(1) + 0.5 * ((S == s) & keep).sum(1)


# ── text-to-image retrieval, scored at the top of the list (32.07.01, Vision-Language Retrieval) ─────────────────────────
def precision_at_k(S, relevant, k: int) -> np.ndarray:
    """The share of the k items a search returns that fit the query, as an expected share when scores tie.

    🗣️ Plain: type a description, take the first k pictures the search hands back, and count how many truly show what
    was described; divide by k. If several pictures score exactly the same at the edge of the list, any of them could
    have come back, so each counts by its chance of being handed back. Picking k pictures at random gives, on average,
    the share of the whole collection that fits: that is the chance level.
    💻 Developer: S (q, n) scores, higher better; relevant (q, n) bool. Per row: s_k = the k-th largest score; a = items
    scoring above s_k, t = items level with it (within 1e-12); hits = relevant above s_k + (k − a)·(relevant level with
    s_k)/t; returns (q,) hits/k. O(q·n) with np.partition, no full sort, so no tie order is chosen.
    🔬 Technical: P@k = k⁻¹ E[Σ_{r≤k} 1(π(r) relevant)] with ties put in a uniformly random order. Under a random
    ranking its expectation is R/n, the share of the n items that are relevant; its maximum is min(R, k)/k. Unlike
    recall, it does not ask how many of the R relevant items were found.

    Hand-derived: scores [[3, 2, 2, 1]], relevant [[0, 1, 0, 1]]: k = 1 → 0; k = 2 → the second place is a tie between
    items 2 and 3, one relevant, so (0 + 1 × 1/2)/2 = 0.25; k = 3 → (0 + 2 × 1/2)/3 = 0.333333; k = 4 → 2/4 = 0.5.
    """
    S, R = np.asarray(S, float), np.asarray(relevant, bool)
    k = min(int(k), S.shape[1])
    sk = -np.partition(-S, k - 1, axis=1)[:, k - 1][:, None]
    above, level = S > sk + 1e-12, np.abs(S - sk) <= 1e-12
    return ((R & above).sum(1) + (k - above.sum(1)) * (R & level).sum(1) / level.sum(1)) / k
