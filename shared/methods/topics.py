"""shared.methods.topics — latent Dirichlet allocation from scratch (12.01.01, topic models): the chance that one word
belongs to each topic given every other word's topic (the collapsed Gibbs step), a whole fit by collapsed Gibbs sampling,
the topic shares of notes the fit never saw (fold-in), the normalised-PMI coherence of a topic's top words, and the
pairing of topics between two fits. Latent semantic analysis (truncated SVD) and NMF are in decomposition.

Conventions. C is notes × words, non-negative whole counts (classification.word_counts makes one). A topic–word table
is k × V, one topic per row, each row a probability distribution over the V words; a note–topic table is n × k, each row
a note's topic shares, summing to 1. α (alpha) is the Dirichlet prior on a note's topic shares, a number or one value per
topic; η (eta) the symmetric Dirichlet prior on a topic's word distribution. Logs are natural.
"""
from __future__ import annotations

import math
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

__all__ = ["gibbs_conditional", "lda_gibbs", "lda_transform", "npmi_coherence", "match_topics"]


def _tokens(C) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """One entry per word occurrence: (note index, word index), notes in order, and the table's shape."""
    C = np.atleast_2d(np.asarray(C, float))
    if (C < 0).any() or not np.allclose(C, np.round(C)):
        raise ValueError("a topic model needs a table of non-negative whole counts")
    C = np.round(C).astype(np.int64)
    d, w = np.nonzero(C)
    reps = C[d, w]
    return np.repeat(d, reps).astype(np.int64), np.repeat(w, reps).astype(np.int64), C.shape


def _alpha(alpha, k: int) -> np.ndarray:
    a = np.broadcast_to(np.asarray(1.0 / k if alpha is None else alpha, float), (k,)).copy()
    if (a <= 0).any():
        raise ValueError("alpha must be positive")
    return a


def gibbs_conditional(doc_topic, word_topic, topic_total, alpha, eta: float, V: int) -> np.ndarray:
    """The chance that one word of a note belongs to each topic, given the topic of every other word in the corpus.

    🗣️ Plain: take one word out of one note and ask which topic it should go back into. A topic is favoured when this
    note already uses it a lot (the first factor) and when that topic already uses this word a lot, relative to all the
    words it holds (the second). Two small numbers, α and η, keep every topic possible. Fitting LDA by Gibbs sampling is
    this step repeated for every word, many times over.
    💻 Developer: counts exclude the word being moved. p_t ∝ (doc_topic_t + α_t)·(word_topic_t + η)/(topic_total_t + Vη),
    normalised to sum to 1. O(k). Returns (k,).
    🔬 Technical: the full conditional of collapsed Gibbs sampling for LDA (Griffiths and Steyvers 2004): with θ_d ~
    Dirichlet(α) and φ_t ~ Dirichlet(η) integrated out, p(zᵢ = t | z₋ᵢ, w) ∝ (n₋ᵢ_dt + α_t)(n₋ᵢ_tw + η)/(n₋ᵢ_t + Vη), the
    product of two Dirichlet–multinomial predictive probabilities (the note's own normaliser N_d − 1 + Σα is the same for
    every t, so it drops out).

    Hand-derived: doc_topic [2, 0], word_topic [3, 1], topic_total [5, 4], α = 0.5, η = 0.1, V = 4: unnormalised
    2.5·3.1/5.4 = 1.435185 and 0.5·1.1/4.4 = 0.125, so p = [0.919881, 0.080119].
    """
    dt, wt, tt = (np.asarray(x, float) for x in (doc_topic, word_topic, topic_total))
    a = (dt + _alpha(alpha, len(dt))) * (wt + eta) / (tt + V * eta)
    return a / a.sum()


def _gibbs(d, w, z, ndt, nwt, nt, nd, alpha, eta, n_iter, n_avg, rng, phi, theta, ll):
    """n_iter sweeps of collapsed Gibbs over every token; log p(w | z) after each; φ̂ and θ̂ summed over the last n_avg."""
    V, k = nwt.shape
    n = ndt.shape[0]
    veta, asum = V * eta, alpha.sum()
    lg_eta, lg_veta = math.lgamma(eta), math.lgamma(V * eta)
    p, inv = np.empty(k), np.empty(k)
    for s in range(k):
        inv[s] = 1.0 / (nt[s] + veta)                         # 1/(n_t + Vη), refreshed only for the topics a move changes
    for it in range(n_iter):
        for i in range(len(w)):
            di, wi, t = d[i], w[i], z[i]
            ndt[di, t] -= 1
            nwt[wi, t] -= 1
            nt[t] -= 1
            inv[t] = 1.0 / (nt[t] + veta)
            tot = 0.0
            for s in range(k):
                tot += (ndt[di, s] + alpha[s]) * (nwt[wi, s] + eta) * inv[s]
                p[s] = tot
            u = rng.random() * tot
            t = 0
            while t < k - 1 and p[t] <= u:
                t += 1
            z[i] = t
            ndt[di, t] += 1
            nwt[wi, t] += 1
            nt[t] += 1
            inv[t] = 1.0 / (nt[t] + veta)
        s_ll = k * (lg_veta - V * lg_eta)
        for t in range(k):
            s_ll -= math.lgamma(nt[t] + veta)
            for v in range(V):
                s_ll += math.lgamma(nwt[v, t] + eta)
        ll[it] = s_ll
        if it >= n_iter - n_avg:
            for t in range(k):
                for v in range(V):
                    phi[t, v] += (nwt[v, t] + eta) / (nt[t] + veta)
            for j in range(n):
                for t in range(k):
                    theta[j, t] += (ndt[j, t] + alpha[t]) / (nd[j] + asum)
    return 0


def _foldin(starts, w, phi_wt, alpha, n_iter, burn, rng, theta):
    """Each note on its own: Gibbs over its words' topics with the topic–word table fixed; θ̂ averaged after burn."""
    k = phi_wt.shape[1]
    asum = alpha.sum()
    p = np.empty(k)
    for j in range(len(starts) - 1):
        a, b = starts[j], starts[j + 1]
        L = b - a
        if L == 0:
            for s in range(k):
                theta[j, s] = alpha[s] / asum
            continue
        cnt = np.zeros(k)
        z = np.empty(L, np.int64)
        for i in range(L):                                    # start: each word's topic drawn from φ alone
            tot = 0.0
            for s in range(k):
                tot += phi_wt[w[a + i], s] * alpha[s]
                p[s] = tot
            u = rng.random() * tot
            t = 0
            while t < k - 1 and p[t] <= u:
                t += 1
            z[i] = t
            cnt[t] += 1
        for it in range(n_iter):
            for i in range(L):
                t = z[i]
                cnt[t] -= 1
                tot = 0.0
                for s in range(k):
                    tot += (cnt[s] + alpha[s]) * phi_wt[w[a + i], s]
                    p[s] = tot
                u = rng.random() * tot
                t = 0
                while t < k - 1 and p[t] <= u:
                    t += 1
                z[i] = t
                cnt[t] += 1
            if it >= burn:
                for s in range(k):
                    theta[j, s] += (cnt[s] + alpha[s]) / (L + asum)
        for s in range(k):
            theta[j, s] /= n_iter - burn
    return 0


@lru_cache(maxsize=1)
def _compiled():
    """(_gibbs, _foldin) as machine code if numba is installed; otherwise the same Python, hundreds of times slower."""
    try:
        from numba import njit
    except ImportError:
        return _gibbs, _foldin
    return njit(nogil=True)(_gibbs), njit(nogil=True)(_foldin)


def lda_gibbs(C, k: int, alpha=None, eta: float | None = None, n_iter: int = 300, n_avg: int = 50,
              seed: int = 42) -> dict:
    """Latent Dirichlet allocation fitted by collapsed Gibbs sampling: k topics, each a distribution over words, and each
    note's shares of the topics.

    🗣️ Plain: LDA imagines that each note was written by first choosing a mix of topics (say, mostly "cardiac", a little
    "duration") and then, word by word, picking a topic from that mix and a word from that topic's list. Fitting runs the
    story backwards: start by giving every word a topic at random, then keep re-dealing one word at a time with
    gibbs_conditional, so words that keep company drift into the same topic. A *topic* is the resulting list of word
    chances; a note's *topic shares* say how much of it each topic wrote. Nothing tells the method what the topics mean.
    💻 Developer: tokens from C (one per word occurrence); z ~ uniform on 0…k − 1 (numpy Generator, seeded); n_iter
    sweeps, each resampling every token from gibbs_conditional with its own counts removed; after each sweep log p(w | z);
    φ̂ = (n_tw + η)/(n_t + Vη) and θ̂ = (n_dt + α_t)/(N_d + Σα) averaged over the last n_avg sweeps. α defaults to 1/k
    and η to 1/k (scikit-learn's defaults). Returns {'topic_word' (k × V), 'doc_topic' (n × k), 'loglik' (n_iter,), 'z',
    'alpha', 'eta'}. O(n_iter·N·k) time for N tokens (compiled with numba when installed; nogil, so threads run fits side
    by side); memory O(N + (n + V)·k).
    🔬 Technical: Blei, Ng and Jordan (2003): θ_d ~ Dir(α), φ_t ~ Dir(η), z_di ~ Cat(θ_d), w_di ~ Cat(φ_zdi). With θ and
    φ integrated out (Griffiths and Steyvers 2004) the chain moves on the finite set of labellings z ∈ {0, …, k − 1}^N.
    Four conditions together guarantee convergence in distribution to p(z | w) from any start, and each holds: (1) the
    state space is finite; (2) p(z | w) is invariant, since each update draws z_i from its full conditional given the
    rest; (3) the chain is irreducible and (4) aperiodic, since for every α_t > 0 and η > 0 each full conditional is
    positive, so one sweep moves any labelling to any other, itself included, with positive probability. This fixes the
    limit but gives no usable rate: a fixed number of sweeps is a choice, not a convergence test. loglik = log p(w | z)
    = Σ_t [log Γ(Vη) − V log Γ(η) + Σ_w log Γ(n_tw + η) − log Γ(n_t + Vη)]. The posterior is invariant to relabelling
    the topics, so a chain can swap labels; averaging over the last n_avg sweeps assumes it did not swap in them, and
    two chains are compared only after matching (match_topics).

    Hand-derived: with k = 1 every token is in the one topic, so the result is exact: notes [[2, 0], [1, 1]], η = 0.5
    give topic_word [(3 + 0.5)/(4 + 1), (1 + 0.5)/(4 + 1)] = [0.7, 0.3] and doc_topic [[1], [1]]. On three tokens (note 1:
    word 0; note 2: words 0 and 1), k = 2, α = (1, 0.2), η = 0.5, summing p(w, z) over the 8 assignments gives note 2's
    E[θ̂] = [0.805921, 0.194079]; the sampler's average over 199,000 sweeps matches it to 0.003.
    """
    d, w, (n, V) = _tokens(C)
    a = _alpha(alpha, k)
    eta = float(1.0 / k if eta is None else eta)
    n_avg = int(min(max(n_avg, 1), n_iter))
    rng = np.random.default_rng(seed)
    z = rng.integers(0, k, len(w)).astype(np.int64)
    ndt, nwt = np.zeros((n, k), np.int64), np.zeros((V, k), np.int64)
    np.add.at(ndt, (d, z), 1)
    np.add.at(nwt, (w, z), 1)
    nt, nd = np.bincount(z, minlength=k).astype(np.int64), np.bincount(d, minlength=n).astype(np.int64)
    phi, theta, ll = np.zeros((k, V)), np.zeros((n, k)), np.zeros(n_iter)
    _compiled()[0](d, w, z, ndt, nwt, nt, nd, a, eta, int(n_iter), n_avg, rng, phi, theta, ll)
    return {"topic_word": phi / n_avg, "doc_topic": theta / n_avg, "loglik": ll, "z": z, "alpha": a, "eta": eta}


def lda_transform(C, topic_word, alpha=None, n_iter: int = 60, burn: int = 20, seed: int = 42) -> np.ndarray:
    """Each note's topic shares under a fitted LDA, with the topics held fixed: how a note not seen in fitting is placed.

    🗣️ Plain: once the topics are fixed, a new note's words are dealt out among them, again and again, each word going
    to a topic in proportion to how likely that topic is to use the word and how much of the note the topic already
    holds. The note's topic shares are the average deal after a warm-up. Using the same procedure for the notes the
    topics were fitted on puts old and new notes on the same footing.
    💻 Developer: for each note separately: z ~ φ (α-weighted); n_iter sweeps of p_t ∝ (n_dt + α_t)·φ_t,w with the word's
    own count removed; θ̂ = (n_dt + α_t)/(N_d + Σα) averaged over the sweeps after burn. A note with no words gets α/Σα.
    O(n_iter·N·k); returns n × k. α defaults to 1/k.
    🔬 Technical: Gibbs sampling of p(z_d | w_d, φ) with θ_d ~ Dir(α) integrated out (the "fold-in" of Griffiths and
    Steyvers 2004); given φ the notes are independent, so each is sampled alone. θ̂ estimates E[θ_d | w_d, φ] =
    E[(n_dt + α_t)/(N_d + Σα)]. Words outside the fitted vocabulary must already be dropped from C.

    Hand-derived: k = 2, topic 0 uses only word 0 and topic 1 only word 1, α = 0.5: the note [3, 0] puts all three words
    in topic 0 every sweep, so θ̂ = [3.5/4, 0.5/4] = [0.875, 0.125]; [1, 1] gives [0.5, 0.5]; [0, 0] gives [0.5, 0.5].
    """
    d, w, (n, V) = _tokens(C)
    phi = np.atleast_2d(np.asarray(topic_word, float))
    if phi.shape[1] != V:
        raise ValueError(f"C has {V} words but the topic–word table has {phi.shape[1]}")
    a = _alpha(alpha, len(phi))
    starts = np.concatenate([[0], np.cumsum(np.bincount(d, minlength=n))]).astype(np.int64)
    theta = np.zeros((n, len(phi)))
    burn = int(min(burn, n_iter - 1))
    _compiled()[1](starts, w, np.ascontiguousarray(phi.T), a, int(n_iter), burn, np.random.default_rng(seed), theta)
    return theta


def npmi_coherence(C, top) -> np.ndarray:
    """A topic's coherence: how much more often its top words turn up in the same note than chance would put them there,
    averaged over every pair, on a scale from −1 (never together) through 0 (independent) to 1 (always together).

    🗣️ Plain: if a topic's leading words really belong together, notes that use one should tend to use the others. For
    each pair of top words, compare how often they share a note with how often they would if they were sprinkled
    independently, and scale the answer to run from −1 to 1. It measures whether the words keep company, not whether
    the topic means anything or is useful.
    💻 Developer: B = (C > 0); p_i = mean(B_i); p_ij = mean(B_i·B_j) from one co-occurrence matrix BᵀB/n; per pair
    log(p_ij/(p_i p_j))/(−log p_ij), with −1 when p_ij = 0 and 0 when p_ij = 1; per topic the mean over its N(N − 1)/2
    pairs. top is k × N word indices (e.g. the N largest entries of each topic's row). O(n·V² + k·N²); returns (k,).
    🔬 Technical: normalised pointwise mutual information (Bouma 2009) with whole notes as the co-occurrence window,
    averaged over a topic's top-N pairs (Aletras and Stevenson 2013; Röder et al. 2015, C_NPMI with one-set segmentation).
    At p_ij = 0 the value is the limit −1. When both words are in every note p_i = p_j = p_ij = 1, PMI = log 1 = 0 and the
    normaliser −log p_ij = 0, so NPMI is 0/0; it is set to 0, the value of PMI there and the value under independence (a
    word in every note carries no information about any other). A word in every note paired with any other gives
    exactly 0, without the convention.

    Hand-derived: four notes, a = [1, 1, 0, 0], b = [1, 1, 0, 0], c = [0, 0, 1, 1], d = [1, 0, 1, 0]: NPMI(a, b) =
    log(0.5/0.25)/log 2 = 1; NPMI(a, c) = −1; NPMI(a, d) = log(0.25/0.25)/log 4 = 0; the topic [a, b, c] scores
    (1 − 1 − 1)/3 = −0.333333.
    """
    B = (np.atleast_2d(np.asarray(C, float)) > 0).astype(float)
    n = len(B)
    co = B.T @ B / n
    p = np.diag(co)
    top = np.atleast_2d(np.asarray(top, int))
    out = np.empty(len(top))
    for r, row in enumerate(top):
        vals = []
        for i, j in combinations(row, 2):
            pij = co[i, j]
            if pij <= 0:
                vals.append(-1.0)
            elif pij >= 1:
                vals.append(0.0)
            else:
                vals.append(math.log(pij / (p[i] * p[j])) / -math.log(pij))
        out[r] = np.mean(vals) if vals else np.nan
    return out


def match_topics(A, B) -> tuple[np.ndarray, np.ndarray]:
    """Pair every topic of one fit with a different topic of another so that the paired topics are as alike as possible
    overall → (match, cosine): match[j] is B's row paired with A's row j; cosine[j] how alike they are.

    🗣️ Plain: two fits number their topics arbitrarily, so "topic 3" in one need not be "topic 3" in the other. Compare
    every topic of the first fit with every topic of the second by how alike their word lists are (1 means the same
    proportions of the same words, 0 no word in common), then pair them off one to one so that the total likeness is as
    large as possible.
    💻 Developer: rows scaled to length 1; S = Â B̂ᵀ (cosines); rows, match = linear_sum_assignment(S, maximize=True);
    returns (match, S[rows, match]). A needs no more rows than B. O(kA·kB·V + k³).
    🔬 Technical: the linear assignment problem max over injections σ of Σⱼ cos(aⱼ, b_σ(j)), solved exactly by the
    Hungarian method (Kuhn 1955; scipy's Jonker–Volgenant implementation). Cosine ignores each row's scale, so it
    compares probability rows (LDA), parts (NMF) or signed axes (LSA) alike; for signed rows a negative cosine is possible.

    Hand-derived: A = [[1, 0, 0], [0, 1, 0]], B = [[0, 2, 0], [1, 0, 1]]: the cosines are [[0, 0.707107], [1, 0]], so A's
    row 0 pairs with B's row 1 (0.707107) and row 1 with row 0 (1).
    """
    A, B = (np.atleast_2d(np.asarray(m, float)) for m in (A, B))
    if len(A) > len(B):
        raise ValueError("A must have no more topics than B")
    S = (A / np.linalg.norm(A, axis=1, keepdims=True)) @ (B / np.linalg.norm(B, axis=1, keepdims=True)).T
    rows, match = linear_sum_assignment(S, maximize=True)
    return match, S[rows, match]
