"""shared.methods.recommenders — suggesting the next item for a patient from other patients' lists (module 28,
Recommender Systems, 28.04.01): votes from the most similar past patients (collaborative filtering), the two-tower
network that gives every patient and every medicine a vector and scores them by dot product, how often a hidden
medicine is among the first k suggestions, and the best any ranking could do under datasets.load_prescribing's own
mechanism. The factor model between the two is decomposition.truncated_svd: scores = S @ V.T @ V for parts V.

Conventions. X and S are patients × medicines, 1 = on the patient's list. A 0 means "not recorded", not "tried and did
not suit". Every score ranks medicines that are not on the list; nothing here knows whether a medicine did any good.
"""
from __future__ import annotations

import math

import numpy as np

from .association import BANDS, _poisson
from .autoencoders import adam_step

__all__ = ["hide_one", "neighbour_votes", "found_at", "two_tower_loss_grad", "two_tower_fit", "two_tower_scores", "missing_probability",
           "empty_list_probability", "condition_rule", "first_k", "completes_pair", "pair_event_share"]

SEED = 42


def hide_one(X, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Take one medicine, picked evenly at random, off every patient's list, to be guessed back.

    🗣️ Plain: to test a suggestion list fairly you need to know the right answer. Cover up one medicine on each
    patient's list, let the method guess, then lift the cover.
    💻 Developer: hidden[i] drawn uniformly from the non-zero columns of X[i]; S = X with those entries 0. Returns
    (S, hidden). O(n·d). Raises ValueError if a patient has no medicine to hide.
    🔬 Technical: leave-one-out on implicit feedback. The estimand is P(hidden ∈ top-k | the rest of the list) when the
    gap falls evenly on the items held, so patients count once each, and a long list has the same weight as a short one.
    If real gaps favour some items, weight the patients by those odds instead.

    Hand-derived: [[0, 1, 0]] can only hide column 1: S = [[0, 0, 0]], hidden = [1]. Every S row sums to one less.
    """
    X = np.asarray(X, float)
    if (X.sum(1) == 0).any():
        raise ValueError("a patient with an empty list has nothing to hide")
    r = np.random.default_rng(seed).random(X.shape)
    hidden = np.where(X > 0, r, -1.0).argmax(1)
    S = X.copy()
    S[np.arange(len(X)), hidden] = 0
    return S, hidden


def neighbour_votes(past, now, k, kind: str = "cosine", useful_only: bool = False) -> np.ndarray:
    """Collaborative filtering by similar patients: the k past patients most like this one vote for what they take.

    🗣️ Plain: find the past patients whose lists overlap most with this patient's. Each votes for everything on their
    own list, and a closer match has a heavier vote. The medicines with most votes are suggested.
    💻 Developer: overlap I = now @ past.T; similarity, for list lengths a (now) and b (past): 'cosine' I/√(ab);
    'jaccard' I/(a + b − I); 'contained' I/a, the share of this patient's list that the past patient also has. Top k by
    similarity (ties in row order), votes = Σ similarity · past row. useful_only gives similarity 0 to past patients
    with nothing this patient lacks (I = b). k may be a list: the result then has one layer per k, from one sort.
    Returns patients × items; an empty list has similarity 0 to everybody, so it gets no votes. O(n_now·n_past·(d +
    log n_past)) time, O(n_now·n_past) memory.
    🔬 Technical: user-based k-nearest-neighbour collaborative filtering, score r̂_uj = Σ_{v ∈ N_k(u)} s(u, v) x_vj.
    Cosine on 0/1 rows is |A ∩ B|/√(|A||B|). It is 1 only for an identical list, which has nothing new to suggest, so
    small k spends votes on patients who add nothing.

    Hand-derived: now [1, 1, 0, 0]; past [1, 1, 1, 0], [1, 0, 0, 1], [1, 1, 0, 0]: cosine 2/√6 = 0.8165, 1/2, 1; at
    k = 2 votes [1.8165, 1.8165, 0.8165, 0]. With useful_only the third has 0: [1.3165, 0.8165, 0.8165, 0.5].
    """
    past, now = np.asarray(past, float), np.asarray(now, float)
    I, a, b = now @ past.T, now.sum(1)[:, None], past.sum(1)[None]
    if kind == "cosine":
        sim = I / np.sqrt(np.maximum(a * b, 1))
    elif kind == "jaccard":
        sim = I / np.maximum(a + b - I, 1)
    elif kind == "contained":
        sim = I / np.maximum(a, 1)
    else:
        raise ValueError(f"kind must be 'cosine', 'jaccard' or 'contained', not {kind!r}")
    if useful_only:
        sim = np.where(I == b, 0.0, sim)
    ks = np.minimum(np.atleast_1d(k), len(past))
    top = np.argsort(-np.round(sim, 12), axis=1, kind="stable")[:, : ks.max()]
    w = np.take_along_axis(sim, top, 1)
    out = np.empty((len(ks), len(now), past.shape[1]))
    for i, (t, s) in enumerate(zip(top, w)):
        out[:, i] = np.cumsum(s[:, None] * past[t], 0)[ks - 1]
    return out[0] if np.ndim(k) == 0 else out


def found_at(score, S, hidden, ks=(1, 3, 5, 10)) -> np.ndarray:
    """For each patient, the chance that the hidden medicine is among the first k suggestions.

    🗣️ Plain: read the suggestion list from the top and stop after k. Was the covered-up medicine there? If several
    medicines tie for the last places, the places are shared out evenly, so the answer can lie between no and yes.
    💻 Developer: medicines already on the list (S > 0) are never suggested. With g scores above the hidden one's and t
    equal to it (itself included, within 1e-9): clip((k − g)/t, 0, 1). Returns patients × len(ks); the column means are
    the found rates (recall or hit rate at k). O(n·d).
    🔬 Technical: the expectation of 1[rank ≤ k] under a uniformly random order of tied scores. With one hidden item per
    patient the mean is the sensitivity of the top-k list; with m unlisted candidates its specificity is
    1 − (k − sensitivity)/(m − 1), averaged over patients.

    Hand-derived: scores [3, 2, 2, 1], nothing listed, hidden 1: one above, two tied: at k = 1, 2, 3 → 0, 0.5, 1. With
    column 0 listed: 0.5, 1, 1.
    """
    s, h = np.where(np.asarray(S) > 0, -np.inf, score), np.asarray(hidden)
    own = s[np.arange(len(h)), h][:, None]
    above, tied = (s > own + 1e-9).sum(1), (np.abs(np.where(np.isinf(s), np.inf, s) - own) <= 1e-9).sum(1)
    return np.stack([np.clip((k - above) / tied, 0, 1) for k in ks], 1)


def _patient_tower(W, F):
    """Patient vectors u and the hidden layer, from features F; W = [A, a, B, Q]."""
    h = np.tanh(F @ W[0] + W[1])
    return h @ W[2], h


def two_tower_loss_grad(W, F, D, mask, target) -> dict:
    """The two-tower network's loss and its gradients: how surprised it is by the medicine that was hidden.

    🗣️ Plain: one half of the network turns what is known about a patient into a short list of numbers; the other half
    does the same for each medicine. Multiply them position by position and add up: a large total means "goes
    together". The totals become chances that sum to 1 over the medicines not already listed. The loss is large when
    the hidden medicine was given a small chance.
    💻 Developer: W = [A (p × h), a (h,), B (h × k), Q (r × k)]; u = tanh(F A + a) B; v = D Q; logits = u vᵀ, −inf where
    mask; q = softmax; loss = −mean log q[target]. Returns {'loss', 'grads' in W's order, 'prob': q}. O(b·(p·h + h·k +
    m·k)) for b patients and m medicines.
    🔬 Technical: full-softmax cross-entropy for a bilinear score ⟨u_θ(x), v_φ(y)⟩, the objective that sampled-softmax
    training approximates when there are millions of items. ∂loss/∂logits = (q − 1[target])/b, back-propagated
    through both towers. Scores are unchanged by u → uR, v → vR⁻ᵀ, so single coordinates have no meaning.

    Hand-derived: B = 0 gives equal logits: with 4 medicines, 1 listed, every q is 1/3 and the loss ln 3 = 1.098612.
    """
    F, D, mask, target = np.asarray(F, float), np.asarray(D, float), np.asarray(mask, bool), np.asarray(target)
    b, rows = len(F), np.arange(len(F))
    u, h = _patient_tower(W, F)
    v = D @ W[3]
    z = np.where(mask, -np.inf, u @ v.T)
    z -= z.max(1, keepdims=True)
    q = np.exp(z)
    q /= q.sum(1, keepdims=True)
    g = q.copy()
    g[rows, target] -= 1
    g /= b
    du = g @ v
    dh = (du @ W[2].T) * (1 - h ** 2)
    return {"loss": float(-np.log(q[rows, target]).mean()), "grads": [F.T @ dh, dh.sum(0), h.T @ du, D.T @ (g.T @ u)], "prob": q}


def two_tower_fit(X, side, D, k: int = 16, hidden: int = 32, blank: float = 0.5, epochs: int = 40, batch: int = 256,
                  lr: float = 0.01, seed: int = SEED) -> dict:
    """Train the two towers on past lists: hide one medicine per patient at a time and learn to guess it back.

    🗣️ Plain: practise on past patients. Cover one medicine, guess, be told the answer, adjust. Some of the time cover
    the whole list, so the network also learns to guess from the other facts (conditions, age) alone.
    💻 Developer: patient features = [list with the target removed, all zeros with chance `blank`] + side; medicine
    features = D, one row each. Per epoch every patient appears once with a fresh target; two_tower_loss_grad →
    adam_step at lr·½(1 + cos(π·step/steps)). Returns {'W', 'history': mean loss per epoch}. O(epochs·n·(p·h + m·k)).
    🔬 Technical: minimises E_{patient, item}[−log P_θ(item | rest, side)] with one item drawn evenly from each list, so
    it targets the same conditional law that hide_one tests. Non-convex: the answer depends on the seed. `blank` is
    input dropout on the whole list. A medicine nobody has taken is only ever a wrong answer in training, so its own
    identity column, if D has one, learns to score it low; leave it out of X's columns and D's rows instead.

    Hand-derived: no closed form. Two kinds of patient, side = [1, 0] always on medicine 0 and [0, 1] always on
    medicine 1: the loss falls from about ln 2 towards 0 and each patient's own medicine scores higher.
    """
    X, side, D = np.asarray(X, float), np.asarray(side, float), np.asarray(D, float)
    n, m = X.shape
    r = np.random.default_rng(seed)
    p = m + side.shape[1]
    W = [r.normal(0, 1 / np.sqrt(p), (p, hidden)), np.zeros(hidden), r.normal(0, 1 / np.sqrt(hidden), (hidden, k)),
         r.normal(0, 1 / np.sqrt(k), (D.shape[1], k))]
    state, history, step, steps = {}, [], 0, epochs * math.ceil(n / batch)
    for _ in range(epochs):
        S, target = hide_one(X, int(r.integers(2 ** 31)))
        S[r.random(n) < blank] = 0
        total = 0.0
        for at in np.array_split(r.permutation(n), math.ceil(n / batch)):
            out = two_tower_loss_grad(W, np.hstack([S[at], side[at]]), D, S[at] > 0, target[at])
            adam_step(W, out["grads"], state, lr * 0.5 * (1 + np.cos(np.pi * step / steps)))
            total, step = total + out["loss"] * len(at), step + 1
        history.append(total / n)
    return {"W": W, "history": history}


def two_tower_scores(model: dict, S, side, D) -> np.ndarray:
    """Every patient's score for every medicine: the dot product of the two towers' vectors.

    🗣️ Plain: turn the patient into their numbers and each medicine into its numbers, and see which go together. A new
    medicine needs only its description; a new patient only the facts known on day one.
    💻 Developer: u vᵀ with u from [S, side] and v = D Q. D may hold medicines unseen in training. The v are
    stored once and u computed per request. O(n·(p·h + m·k)).
    🔬 Technical: maximum inner product search over the rows of v; exact here. With the softmax over unlisted medicines
    these are log-probabilities up to a constant per patient.

    Hand-derived: A = 0, a = atanh(0.5), B = [[2]], Q = [[1], [3]], D = I: u = 1, v = [1, 3] → scores [1, 3].
    """
    u, _ = _patient_tower(model["W"], np.hstack([np.asarray(S, float), np.asarray(side, float)]))
    return u @ (np.asarray(D, float) @ model["W"][3]).T


def missing_probability(S, names, conditions=None) -> np.ndarray:
    """The true chance that each medicine is the hidden one, worked out from load_prescribing's own recipe.

    🗣️ Plain: these patients are made up, so the rules that made them are known. From the rules, work out which
    medicine is most likely to be the covered one. No method that sees the same facts can, on average, do better.
    💻 Developer: names[j] is column j's drug; conditions, if given, patients × classes in DRUG_CLASSES order. For class
    c with n_c drugs, m of them listed, f_c(m) = P(class size m)/C(n_c, m): adding a drug multiplies the list's chance
    by f_c(m + 1)/f_c(m) if m > 0. If m = 0: by f_c(1), times the chance of one more class over this many (conditions
    unknown); or, when c is a recorded condition with nothing listed, the hidden drug must be there. Rows sum to 1
    over unlisted drugs. O(n·7).
    🔬 Technical: with one item hidden evenly at random, P(j hidden | S) ∝ P(S ∪ {j}), since every S ∪ {j} has the same
    size. P(S) = P(classes = cl(S)) Π_c f_c(|S_c|), mixing the class count over age bands. Ranking by this posterior
    maximises the found rate at every k at once. Given the conditions, age adds nothing.

    Hand-derived: S = {ppi}, conditions = gi only: laxative and antiemetic each 1/2. S = {} with gi and pain recorded is
    impossible after hiding one; S = {ppi} with both recorded: the four pain drugs 1/4 each, the rest 0.
    """
    from datasets import DRUG_CLASSES
    S = np.asarray(S, float)
    home = {d: c for c, ds in enumerate(DRUG_CLASSES.values()) for d in ds}
    cls = np.array([home[d] for d in names])
    n_c = np.array([len(ds) for ds in DRUG_CLASSES.values()])
    C = len(n_c)
    f = np.zeros((C, n_c.max() + 2))
    for c, n in enumerate(n_c):
        f[c, : n + 1] = [p / math.comb(n, m) for m, p in enumerate(_poisson(1.5, int(n)))]
    some = np.array([0.0] + [sum(w * _poisson(kap, C)[t] for w, kap in BANDS.values()) / math.comb(C, t) for t in range(1, C + 1)] + [0.0])
    m = np.stack([S[:, cls == c].sum(1) for c in range(C)], 1).astype(int)
    grow = f[np.arange(C), m + 1] / np.where(m > 0, f[np.arange(C), m], 1.0)
    if conditions is None:
        t = (m > 0).sum(1)
        odds = np.where(m > 0, grow, grow * (some[t + 1] / np.where(t > 0, some[t], 1.0))[:, None])
    else:
        K = np.asarray(conditions) > 0
        bare = K & (m == 0)
        odds = np.where(bare.any(1)[:, None], bare * grow, K * grow)
    p = np.where(S > 0, 0.0, odds[:, cls])
    return p / p.sum(1, keepdims=True)


def empty_list_probability(conditions, names) -> np.ndarray:
    """The true chance that a medicine drawn evenly from a patient's list is each medicine, when only their conditions
    are known.

    🗣️ Plain: nobody has asked this patient anything yet, but their conditions are on record. From the rules that made
    the patients, work out which medicines they are most likely to be taking.
    💻 Developer: conditions, patients × classes in DRUG_CLASSES order. For each distinct row, the sizes S_c of the
    recorded classes are independent with known distributions; P(j) = E[S_c/T]/n_c, T = Σ S_c, by convolving the other
    classes' sizes. O(distinct rows · 7² · 20²). Raises ValueError if a patient has no condition.
    🔬 Technical: P(hidden = j | K) = E[1(j ∈ X)/|X| | K]; within a class the drugs are exchangeable. Unlike
    missing_probability this does not condition on an empty remainder: the list is blank for want of asking.

    Hand-derived: gi only: 1/3 each. gi and anticoag, both of 3 drugs: 1/6 each. Rows sum to 1.
    """
    from datasets import DRUG_CLASSES
    K = np.asarray(conditions) > 0
    if not K.any(1).all():
        raise ValueError("a patient with no recorded condition: the recipe gives every patient at least one")
    home = {d: c for c, ds in enumerate(DRUG_CLASSES.values()) for d in ds}
    n_c = [len(ds) for ds in DRUG_CLASSES.values()]
    size = [np.array(_poisson(1.5, n)) for n in n_c]
    kinds, back = np.unique(K, axis=0, return_inverse=True)
    share = np.zeros(kinds.shape)
    for r, row in enumerate(kinds):
        for c in np.flatnonzero(row):
            rest = np.ones(1)
            for o in np.flatnonzero(row):
                if o != c:
                    rest = np.convolve(rest, size[o])
            s, t = np.arange(len(size[c]))[:, None], np.arange(len(rest))[None]
            share[r, c] = (size[c][:, None] * rest[None] * s / np.maximum(s + t, 1)).sum() / n_c[c]
    return share[back.ravel()][:, [home[d] for d in names]]


def condition_rule(past, past_conditions, S, conditions, member) -> np.ndarray:
    """The simple yardstick for every recommender here: ask first about conditions with no medicine listed for them.

    🗣️ Plain: read down the patient's conditions. If one has nothing listed against it, ask about its medicines first.
    Then ask about the other medicines for conditions that do have something listed. No network and no neighbours.
    💻 Developer: member, medicines × classes, 1 = the medicine belongs to the class. A condition counts if it is
    recorded or if a medicine of its class is listed. For each class, the average over its medicines of the share of past
    patients with the condition who take it (medicines nobody has taken are left out of the average); score = that share,
    plus 1 if nothing is listed for the condition; 0 for other classes. Medicines of one class tie. O(n·d·c).
    🔬 Technical: a lexicographic rule on (condition bare, class share). Under load_prescribing every recorded condition
    has at least one medicine, so a bare condition holds the gap with certainty; a real record gives no such guarantee.

    Hand-derived: classes {a, b} and {c}; past [1, 0, 0], [1, 1, 1] with conditions [1, 0], [1, 1]: class shares
    (1 + 1/2)/2 = 0.75 and 1. A patient with both conditions and only a listed scores [0.75, 0.75, 2].
    """
    past, S, M = np.asarray(past, float), np.asarray(S, float), np.asarray(member, float)
    Kp = np.maximum(np.asarray(past_conditions, float), past @ M > 0)
    K = np.maximum(np.asarray(conditions, float), S @ M > 0)
    share = (Kp.T @ past) * M.T / np.maximum(Kp.sum(0), 1)[:, None]
    share = share.sum(1) / np.maximum((share > 0).sum(1), 1)
    return (K * (share + (S @ M == 0))) @ M.T


def first_k(score, S, k: int, seed: int = SEED) -> np.ndarray:
    """The k medicines a patient's suggestion list would show, best first.

    🗣️ Plain: the list as a reader would see it. Medicines the patient already has are left off, and medicines with the
    same score are put in a random order.
    💻 Developer: argsort of −score with listed medicines last; ties broken by a seeded random column order per patient.
    Returns column numbers, patients × k. A patient with fewer than k unlisted medicines gets listed ones at the end.
    O(n·d·log d).
    🔬 Technical: one draw of the order whose expectation found_at gives exactly.

    Hand-derived: scores [3, 2, 1, 4] with column 3 listed, k = 2 → [0, 1].
    """
    s = np.where(np.asarray(S) > 0, -np.inf, np.asarray(score, float))
    r = np.random.default_rng(seed).random(s.shape)
    return np.lexsort((r, -np.round(s, 9)), axis=1)[:, :k]


def completes_pair(X, names, pairs) -> np.ndarray:
    """For each patient and each medicine not on their list: would starting it complete one of the given pairs?

    🗣️ Plain: a pair is complete when both medicines are on the list. If the patient has one half, the other half is
    marked.
    💻 Developer: pairs, tuples of two names; F symmetric, F[a, b] = 1 for a pair; returns (X @ F > 0) & (X == 0), a
    True/False table. O(n·d²). It knows only the pairs it is given: False means "not on this list of pairs", not safe.
    🔬 Technical: the neighbourhood, in the graph of listed pairs, of the patient's current medicines, less those medicines.

    Hand-derived: names a, b, c, pair (a, b): list [1, 0, 0] → [False, True, False]; [0, 0, 1] → none; [1, 1, 0] → none.
    """
    X, at = np.asarray(X, float), {d: j for j, d in enumerate(names)}
    F = np.zeros((len(at), len(at)))
    for a, b in pairs:
        F[at[a], at[b]] = F[at[b], at[a]] = 1
    return (X @ F > 0) & (X == 0)


def pair_event_share(past, event) -> np.ndarray:
    """For every two medicines, the share of past patients taking both who had an adverse event.

    🗣️ Plain: take everyone on both medicines and ask how many had an adverse event. Everything else they take counts
    too, so a pair can look bad for the company it keeps.
    💻 Developer: (Xᵀ diag(event) X)/(XᵀX), 0 where nobody takes both and on the diagonal. d × d. O(n·d²).
    🔬 Technical: P̂(Y = 1 | a, b ∈ X), an association: it is confounded by the patient's other medicines. A pair nobody has
    taken gets 0 here, which means "no record", not "no risk".

    Hand-derived: lists ab, ab, ac with events 1, 0, 1: ab 1/2, ac 1, bc 0 (no patient).
    """
    X, y = np.asarray(past, float), np.asarray(event, float)
    out = (X.T * y) @ X / np.maximum(X.T @ X, 1)
    np.fill_diagonal(out, 0)
    return out
