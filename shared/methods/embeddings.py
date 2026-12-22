"""shared.methods.embeddings — word embeddings from scratch (module 12, Topic Modelling & Text, 02 Word Embeddings,
12.02.01): Word2Vec's skip-gram with negative sampling, FastText (the same skip-gram with a word built from its
character n-grams, so a word never seen in training still gets a vector), and GloVe (a weighted least-squares fit to
the log of how often two words appear near each other); with the tokeniser, the context windows and co-occurrence
counts they learn from, nearest neighbours, the vector-offset analogy, and a note's vector as the mean of its words'.

Conventions. A corpus is a list of notes, each a list of word tokens in order (tokenise makes one); encode turns it
into flat word indices `ids` with note boundaries `starts` (note j is ids[starts[j]:starts[j + 1]]), so a window never
crosses from one note into the next. V is the vocabulary size and d the vector length. An embedding E is V × d, one row
per word, in vocabulary order. Cosine similarity is the dot product of rows scaled to length 1. Logs are natural.

Randomness. Every fit takes a seed and draws from one numpy Generator (default_rng(seed)): first the starting vectors,
then, during training, each centre word's window and each negative sample, in a fixed order, so a seed fixes the run.
The training loops are compiled with numba when it is installed (nogil, so fits run side by side in threads);
otherwise the same Python runs, hundreds of times slower, with the same Generator and so the same numbers."""
from __future__ import annotations

import math
import re
from functools import lru_cache

import numpy as np

__all__ = ["tokenise", "encode", "context_pairs", "cooccurrence", "sgns_step", "word2vec", "char_ngrams", "fasttext",
           "fasttext_vector", "glove", "nearest", "analogy", "note_vectors"]


def tokenise(texts, stop=()) -> list[list[str]]:
    """Split each note into its words, in order: lower case, letters only, with any word in `stop` left out.

    🗣️ Plain: a note such as "45yo presents with chest pain, 7/10" becomes the list of its words, "presents", "with",
    "chest", "pain": capitals are lowered, and anything that is not a letter (digits, commas, the slash in 7/10) is a
    break between words, so "45yo" leaves "yo". Words on the stop list are dropped. Unlike a tally of words, the order
    is kept, because an embedding learns from which words sit next to which.
    💻 Developer: [[w for w in re.findall("[a-z]+", text.lower()) if w not in stop] for text in texts]; the same rule as
    classification.word_counts, without the counting. O(total characters).
    🔬 Technical: a deterministic map from strings to sequences over the alphabet's maximal letter runs (the token rule
    of Manning, Raghavan and Schütze 2009, ch. 2, reduced to letters); digits and punctuation never form tokens, so ages
    and scores are invisible to every model built on it.

    Hand-derived: tokenise(["45yo presents with Chest pain, 7/10."], stop=["yo"]) → [['presents', 'with', 'chest',
    'pain']].
    """
    stop = set(stop)
    return [[w for w in re.findall(r"[a-z]+", str(t).lower()) if w not in stop] for t in texts]


def encode(token_lists, vocab=None) -> dict:
    """Number the words: each distinct word gets an index, and the corpus becomes one long run of indices with the
    place where each note starts.

    🗣️ Plain: a computer handles numbers more easily than words, so every distinct word is given a number (in
    alphabetical order) and every note is rewritten as numbers. A word missing from a vocabulary you supply is dropped,
    which is how a word never seen in training disappears from Word2Vec and GloVe.
    💻 Developer: vocab = sorted distinct tokens unless given; ids = the indices of the kept tokens, all notes end to
    end (int64); starts[j] = where note j begins, len(starts) = notes + 1; counts[v] = how often word v occurs. Returns
    {'ids', 'starts', 'vocab', 'counts'}. O(total tokens).
    🔬 Technical: the corpus as a concatenated sequence w_1 … w_T over {0, …, V − 1} with document offsets, the input
    format of word2vec and fastText (Mikolov et al. 2013b; Bojanowski et al. 2017) with a hard boundary between notes.

    Hand-derived: encode([['b', 'a', 'b'], ['c']]) → vocab ['a', 'b', 'c'], ids [1, 0, 1, 2], starts [0, 3, 4],
    counts [1, 2, 1]; with vocab ['b', 'c'] the 'a' is dropped: ids [0, 0, 1], starts [0, 2, 3].
    """
    vocab = sorted({w for t in token_lists for w in t}) if vocab is None else list(vocab)
    col = {w: i for i, w in enumerate(vocab)}
    rows = [[col[w] for w in t if w in col] for t in token_lists]
    ids = np.array([i for r in rows for i in r], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int64)
    return {"ids": ids, "starts": starts, "vocab": vocab, "counts": np.bincount(ids, minlength=len(vocab))}


def context_pairs(tokens, window: int) -> list[tuple[str, str, int]]:
    """Every (word, neighbour, distance) pair one note offers when each word's neighbours are the words up to `window`
    places before or after it.

    🗣️ Plain: slide along the note one word at a time; for the word you are on, write down each word within `window`
    places of it, and how far away it is. These pairs are all an embedding ever sees: it learns a word from the company
    it keeps, and the window decides how far that company stretches.
    💻 Developer: for i, w in enumerate(tokens): for j in range(max(0, i − window), min(n, i + window + 1)), j ≠ i:
    (w, tokens[j], |i − j|). O(n·window). Word2Vec and FastText draw each word's window afresh, uniformly from 1 to
    `window` (so a neighbour at distance δ is used with chance (window − δ + 1)/window); this lists the full window.
    🔬 Technical: the symmetric context C_L(i) = {j : 1 ≤ |i − j| ≤ L} of the distributional hypothesis (Harris 1954;
    Firth 1957), within one note.

    Hand-derived: context_pairs(['a', 'b', 'c'], 1) → [('a', 'b', 1), ('b', 'a', 1), ('b', 'c', 1), ('c', 'b', 1)];
    with window 2 the pairs ('a', 'c', 2) and ('c', 'a', 2) are added.
    """
    n = len(tokens)
    return [(tokens[i], tokens[j], abs(i - j)) for i in range(n)
            for j in range(max(0, i - window), min(n, i + window + 1)) if j != i]


def cooccurrence(enc: dict, window: int, weighting: str = "harmonic") -> np.ndarray:
    """How often each pair of words appears within `window` words of each other, counted over every note: the table
    GloVe fits.

    🗣️ Plain: a table with one row and one column per word; the entry for two words grows each time they appear close
    together in a note. With the usual "harmonic" weighting, neighbours count 1, words two apart count a half, three
    apart a third, and so on, so close company counts most. Two words that never share a window keep an entry of 0.
    💻 Developer: X = zeros(V, V); for each note, for i < j ≤ i + window: X[w_i, w_j] += δ and X[w_j, w_i] += δ with
    δ = 1/(j − i) ("harmonic") or 1 ("uniform"). Symmetric; a word repeated within the window adds to its own diagonal.
    O(T·window) time, O(V²) memory.
    🔬 Technical: X_ij = Σ over token pairs (s, t) in one note with w_s = i, w_t = j, 1 ≤ |s − t| ≤ L, of 1/|s − t| —
    the decreasing weighting of Pennington, Socher and Manning (2014), with a symmetric window and hard note boundaries.

    Hand-derived: one note [0, 1, 2], V = 3, window 2: X[0, 1] = X[1, 2] = 1, X[0, 2] = 1/2 (harmonic) or 1 (uniform),
    and the table is symmetric with a zero diagonal.
    """
    if weighting not in ("harmonic", "uniform"):
        raise ValueError("weighting is 'harmonic' or 'uniform'")
    ids, starts, V = enc["ids"], enc["starts"], len(enc["vocab"])
    X = np.zeros((V, V))
    for j in range(len(starts) - 1):
        note = ids[starts[j]:starts[j + 1]]
        for gap in range(1, window + 1):
            if gap >= len(note):
                break
            w = 1.0 / gap if weighting == "harmonic" else 1.0
            np.add.at(X, (note[:-gap], note[gap:]), w)
            np.add.at(X, (note[gap:], note[:-gap]), w)
    return X


def _softplus(x: float) -> float:
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def sgns_step(w, c_pos, C_neg, lr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """One learning step of skip-gram with negative sampling, for one word, one true neighbour and k made-up ones →
    (new word vector, new neighbour vector, new made-up vectors, loss before the step).

    🗣️ Plain: each word has two lists of numbers: one used when it is the word in the middle, one used when it is a
    neighbour. The score for a pair is the two lists multiplied entry by entry and added up, turned into a chance between
    0 and 1. One step nudges the middle word's list towards its true neighbour's (so their chance rises) and away from a
    few words picked at random as fake neighbours (so theirs falls), each by an amount that shrinks as the chance gets
    right. Words that keep the same company tend to end up with similar lists.
    💻 Developer: h = w; for each target t (the neighbour, label 1, then each made-up one, label 0): p = σ(h·c_t);
    g = (label − p)·lr; grad += g·c_t (the target's vector before its update); c_t += g·h. Then w += grad. The loss is
    −log σ(h·c⁺) − Σ log σ(−h·c⁻), before the step. O(k·d).
    🔬 Technical: stochastic gradient ascent on log σ(w·c⁺) + Σ_{n=1..k} log σ(−w·c⁻_n) (Mikolov et al. 2013b), whose
    gradients are (1 − σ(w·c⁺))c⁺ − Σ σ(w·c⁻_n)c⁻_n for w, (1 − σ(w·c⁺))w for c⁺ and −σ(w·c⁻_n)w for each c⁻_n; all
    three are taken at the old values, as word2vec does. Summed over the corpus, if every w·c could be set freely, the
    optimum for a pair seen together is w·c = log[#(w, c)/(#(w)·P_n(c))] − log k, the pointwise mutual information with
    the noise distribution P_n in place of P(c), shifted by log k; for a pair never seen together it is −∞ (Levy and
    Goldberg 2014).

    Hand-derived: w = [0.5, 0], c⁺ = [1, 0], one made-up c⁻ = [0, 1], lr = 0.1: σ(0.5) = 0.622459, so g⁺ = 0.037754;
    σ(0) = 0.5, so g⁻ = −0.05; new w = [0.537754, −0.05], new c⁺ = [1.018877, 0], new c⁻ = [−0.025, 1]; loss before
    = 0.474077 + 0.693147 = 1.167224.
    """
    w, c_pos = np.asarray(w, float).copy(), np.asarray(c_pos, float).copy()
    C_neg = np.atleast_2d(np.asarray(C_neg, float)).copy()
    h, grad, loss = w.copy(), np.zeros_like(w), 0.0
    for c, lab in [(c_pos, 1.0)] + [(C_neg[n], 0.0) for n in range(len(C_neg))]:
        f = float(h @ c)
        loss += _softplus(-f) if lab == 1.0 else _softplus(f)
        g = (lab - _sigmoid(f)) * lr
        grad += g * c
        c += g * h
    return w + grad, c_pos, C_neg, loss


def _sg(ids, starts, sub_starts, sub_ids, Z, C, window, negative, epochs, lr0, cdf, rng, loss, h, grad):
    """Skip-gram with negative sampling over the corpus; a centre word's input vector is the mean of its rows."""
    V, d = C.shape
    total = max(epochs * len(ids), 1)
    step = 0
    for ep in range(epochs):
        tot, npair = 0.0, 0
        for j in range(len(starts) - 1):
            a, b = starts[j], starts[j + 1]
            for i in range(a, b):
                lr = lr0 * max(1.0 - step / total, 1e-4)
                step += 1
                w = ids[i]
                win = 1 + int(rng.random() * window)        # word2vec's shrunk window: uniform on 1..window
                if win > window:
                    win = window
                s0, s1 = sub_starts[w], sub_starts[w + 1]
                for jj in range(max(a, i - win), min(b, i + win + 1)):
                    if jj == i:
                        continue
                    for k in range(d):
                        h[k] = 0.0
                        grad[k] = 0.0
                    for g in range(s0, s1):
                        r = sub_ids[g]
                        for k in range(d):
                            h[k] += Z[r, k]
                    for k in range(d):
                        h[k] /= s1 - s0
                    for t in range(negative + 1):
                        if t == 0:
                            tgt, lab = ids[jj], 1.0
                        else:
                            tgt = np.searchsorted(cdf, rng.random(), side="right")
                            if tgt >= V:
                                tgt = V - 1
                            if tgt == ids[jj]:
                                continue                    # a draw of the true neighbour is skipped, as in word2vec
                            lab = 0.0
                        f = 0.0
                        for k in range(d):
                            f += h[k] * C[tgt, k]
                        z = -f if lab == 1.0 else f        # loss term softplus(z) = −log σ(±f)
                        tot += max(z, 0.0) + math.log1p(math.exp(-abs(z)))
                        npair += 1
                        p = 1.0 / (1.0 + math.exp(-f)) if f >= 0 else math.exp(f) / (1.0 + math.exp(f))
                        gg = (lab - p) * lr
                        for k in range(d):
                            grad[k] += gg * C[tgt, k]
                            C[tgt, k] += gg * h[k]
                    for g in range(s0, s1):
                        r = sub_ids[g]
                        for k in range(d):
                            Z[r, k] += grad[k]
        loss[ep] = tot / max(npair, 1)
    return 0


def _glove(rows, cols, logx, fx, W, Wt, b, bt, GW, GWt, Gb, Gbt, epochs, lr, rng, loss, order):
    """AdaGrad over the non-zero entries in a fresh random order each epoch; loss[e] = J after epoch e."""
    n, d = len(rows), W.shape[1]
    for ep in range(epochs):
        for i in range(n - 1, 0, -1):                       # Fisher–Yates shuffle with the run's Generator
            j = int(rng.random() * (i + 1))
            if j > i:
                j = i
            t = order[i]
            order[i] = order[j]
            order[j] = t
        for e in order:
            i, j = rows[e], cols[e]
            diff = b[i] + bt[j] - logx[e]
            for k in range(d):
                diff += W[i, k] * Wt[j, k]
            fd = fx[e] * diff                               # ½ ∂J/∂(fitted value) for this entry
            for k in range(d):
                g1 = fd * Wt[j, k]
                g2 = fd * W[i, k]
                W[i, k] -= lr * g1 / math.sqrt(GW[i, k])
                Wt[j, k] -= lr * g2 / math.sqrt(GWt[j, k])
                GW[i, k] += g1 * g1
                GWt[j, k] += g2 * g2
            b[i] -= lr * fd / math.sqrt(Gb[i])
            bt[j] -= lr * fd / math.sqrt(Gbt[j])
            Gb[i] += fd * fd
            Gbt[j] += fd * fd
        tot = 0.0
        for e in range(n):
            i, j = rows[e], cols[e]
            diff = b[i] + bt[j] - logx[e]
            for k in range(d):
                diff += W[i, k] * Wt[j, k]
            tot += fx[e] * diff * diff
        loss[ep] = tot
    return 0


@lru_cache(maxsize=1)
def _compiled():
    """(_sg, _glove) as machine code if numba is installed; otherwise the same Python."""
    try:
        from numba import njit
    except ImportError:
        return _sg, _glove
    return njit(nogil=True)(_sg), njit(nogil=True)(_glove)


def _skipgram(enc, sub_starts, sub_ids, n_rows, dim, window, negative, epochs, lr, power, seed):
    V = len(enc["vocab"])
    if window < 1 or dim < 1 or negative < 0 or epochs < 0:
        raise ValueError("window and dim must be at least 1; negative and epochs at least 0")
    p = np.asarray(enc["counts"], float) ** power
    cdf = np.cumsum(p / p.sum())
    rng = np.random.default_rng(seed)
    Z = (rng.random((n_rows, dim)) - 0.5) / dim                 # word2vec's start: uniform on ±0.5/d
    C = np.zeros((V, dim))                                      # output vectors start at zero
    loss = np.zeros(epochs)
    _compiled()[0](enc["ids"], enc["starts"], sub_starts, sub_ids, Z, C, int(window), int(negative), int(epochs),
                   float(lr), cdf, rng, loss, np.zeros(dim), np.zeros(dim))
    return Z, C, loss


def word2vec(enc: dict, dim: int = 100, window: int = 5, negative: int = 5, epochs: int = 5, lr: float = 0.025,
             power: float = 0.75, seed: int = 42) -> dict:
    """Word2Vec, skip-gram with negative sampling: one vector per word, learnt by predicting each word's neighbours.

    🗣️ Plain: read every note word by word. For each word, look at its neighbours (up to `window` places away) and play
    a guessing game: is this pair of words a real pair from the notes, or a fake one made by pairing the word with a
    word picked at random? Each guess nudges the numbers (sgns_step). After many passes, words that keep the same
    company, such as two symptoms of one complaint, tend to end up with similar lists of numbers: their vectors point
    nearly the same way. A word that never appeared in training gets no vector at all.
    💻 Developer: Z ~ uniform(±0.5/dim) (V × dim, the word vectors), C = 0 (the output vectors); for each epoch, each
    note, each centre token: window b ~ uniform{1..window}; for each neighbour within b: sgns_step with `negative`
    made-up neighbours drawn from the word counts to the power `power` (a draw of the true neighbour is skipped);
    lr falls linearly from `lr` to lr·10⁻⁴ over all tokens of all epochs. Returns {'W' (= Z), 'C', 'loss' (mean −log σ
    per scored pair, per epoch, accumulated during the epoch), 'vocab'}. epochs = 0 returns the starting vectors.
    O(epochs·T·window·(negative + 1)·dim) time, O(V·dim) memory. No down-sampling of frequent words (word2vec's
    `sample`): every token is used.
    🔬 Technical: maximises Σ_t Σ_{c ∈ C_b(t)} [log σ(w_t·c_c) + Σ_{n=1..k} log σ(−w_t·c_{n})], c_n ~ P(w) ∝ count(w)^¾
    (Mikolov et al. 2013b), by SGD with word2vec's linearly decaying step and dynamic window. Levy and Goldberg (2014):
    if every w·c could be set freely, the optimum is w·c = log[#(w, c)/(#(w)·P_n(c))] − log k for a pair seen together
    (#(w, c) its weighted count, P_n the noise distribution) and −∞ for a pair never seen together, so a d-dimensional
    fit is a low-rank approximation to a shifted PMI matrix. The objective is non-convex and SGD carries no guarantee of
    a global optimum. It depends on W and C only through WCᵀ, so any invertible A (W → WA, C → CA⁻ᵀ) gives the same
    scores; a rotation or a change of scale keeps the angles between word vectors and other A in general do not, so the
    cosines a fit returns are set by its start and its path as well as by the objective.

    Hand-derived: one note ['a', 'b'], window 1, negative 0, one epoch, lr 0.1: C starts at 0, so both scores are
    σ(0) = 0.5 and only C moves: c_b = 0.05·w_a (centre a, lr 0.1), then c_a = 0.025·w_b (centre b, lr 0.05), with W
    unchanged — the result of two sgns_step calls from the starting vectors (epochs = 0, same seed).
    """
    V = len(enc["vocab"])
    Z, C, loss = _skipgram(enc, np.arange(V + 1, dtype=np.int64), np.arange(V, dtype=np.int64), V, dim, window,
                           negative, epochs, lr, power, seed)
    return {"W": Z, "C": C, "loss": loss, "vocab": list(enc["vocab"])}


def char_ngrams(word: str, minn: int = 3, maxn: int = 6) -> list[str]:
    """The pieces of a word that FastText learns: every run of minn to maxn letters, after marking the word's start
    with '<' and its end with '>'.

    🗣️ Plain: FastText cuts each word into short overlapping pieces. With the start and end marked, "cough" becomes
    "<cough>", whose three-letter pieces are "<co", "cou", "oug", "ugh", "gh>", and so on up to six letters. A
    misspelling such as "coughh" shares most of these pieces ("<co", "cou", "oug"…) and "cuogh" shares one ("gh>"),
    which is how FastText can place a word it has never seen: by the pieces it has.
    💻 Developer: s = '<' + word + '>'; [s[i:i + n] for n in minn..maxn for i in 0..len(s) − n], leaving out s itself
    (the whole word is its own row in fasttext). minn > maxn gives no pieces. O(len·(maxn − minn + 1)).
    🔬 Technical: the subword set G_w of Bojanowski et al. (2017) with boundary symbols, n ∈ [minn, maxn] (fastText's
    defaults 3 and 6), listed by length then position; G_w ∪ {w} is the set of rows whose mean is w's vector.

    Hand-derived: char_ngrams('cough', 3, 4) → ['<co', 'cou', 'oug', 'ugh', 'gh>', '<cou', 'coug', 'ough', 'ugh>'];
    with 3 to 6 it has 5 + 4 + 3 + 2 = 14 pieces.
    """
    s = f"<{word}>"
    return [s[i:i + n] for n in range(minn, maxn + 1) for i in range(len(s) - n + 1) if s[i:i + n] != s]


def fasttext(enc: dict, dim: int = 100, window: int = 5, negative: int = 5, epochs: int = 5, lr: float = 0.025,
             minn: int = 3, maxn: int = 6, power: float = 0.75, seed: int = 42) -> dict:
    """FastText: Word2Vec's skip-gram, but each word's vector is the average of a vector for the whole word and one
    for each of its letter pieces (char_ngrams), so an unseen word can be given a vector from the pieces it shares.

    🗣️ Plain: the same guessing game as Word2Vec, with one change: a word's list of numbers is the average of lists
    kept for its pieces ("<co", "cou", "oug"…) and one for the whole word. Every pass nudges all of them. Because pieces
    are shared between words, a word never seen in training, such as a misspelling, can still be placed: average the
    lists of whichever of its pieces were seen (fasttext_vector). Shared pieces say the spellings overlap, not that the
    meanings do.
    💻 Developer: rows 0…V − 1 are the whole words; rows V… are the distinct pieces of the training words, in order of
    first appearance (an explicit table, no hashing: a piece never seen in training has no row). Training is word2vec's
    loop with h = mean of the centre word's rows; after each neighbour every one of those rows receives the whole
    gradient of h, as fastText does in its unsupervised modes. Same start (uniform ±0.5/dim), negatives, window and lr
    schedule as word2vec, so minn > maxn reproduces word2vec exactly. Returns {'W' (each training word's mean of rows),
    'Z' (all rows), 'C', 'grams' (piece → row), 'loss', 'vocab', 'minn', 'maxn'}. O(epochs·T·window·(negative + 1 +
    |G|)·dim) time for |G| pieces per word.
    🔬 Technical: Bojanowski et al. (2017): s(w, c) = (1/|G_w ∪ {w}|) Σ_{g ∈ G_w ∪ {w}} z_g · c_c inside the SGNS
    objective. Giving each row the full gradient of h, not 1/|G_w ∪ {w}| of it, scales the step on a centre word's
    rows by its number of rows; because that number differs between words that share a piece, the updates are not
    exactly the objective's gradient, and their fixed points need not be its stationary points (fastText's convention,
    kept for fidelity). Unlike fastText's hashed buckets (2·10⁶ by default), an unseen piece contributes nothing rather
    than a random or shared row.

    Hand-derived: with minn = 4 > maxn = 3 there are no pieces and the run equals word2vec with the same seed, row for
    row; on the vocabulary ['cough'] with 3 to 4 letters the table has 1 + 9 rows and W['cough'] is the mean of all 10.
    """
    vocab = list(enc["vocab"])
    V = len(vocab)
    grams, lists = {}, []
    for i, w in enumerate(vocab):
        row = [i]
        for g in char_ngrams(w, minn, maxn):
            if g not in grams:
                grams[g] = V + len(grams)
            row.append(grams[g])
        lists.append(row)
    sub_starts = np.concatenate([[0], np.cumsum([len(r) for r in lists])]).astype(np.int64)
    sub_ids = np.array([g for r in lists for g in r], dtype=np.int64)
    Z, C, loss = _skipgram(enc, sub_starts, sub_ids, V + len(grams), dim, window, negative, epochs, lr, power, seed)
    W = np.stack([Z[r].mean(0) for r in lists])
    return {"W": W, "Z": Z, "C": C, "grams": grams, "loss": loss, "vocab": vocab, "minn": minn, "maxn": maxn}


def fasttext_vector(model: dict, word: str):
    """A FastText vector for any word: its own if it was in training, otherwise the average of the rows of whichever of
    its letter pieces were seen in training, or None if none were.

    🗣️ Plain: for a word FastText has met, use the vector it learnt. For a new word, such as "cuogh", cut it into
    pieces and average the vectors of the pieces FastText has met ("<cu" has not been met, "gh>" has). If no piece is
    familiar, there is nothing to go on, and the word gets no vector, exactly as in Word2Vec.
    💻 Developer: vocabulary word → model['W'][index]; otherwise rows = [grams[g] for g in char_ngrams(word, minn,
    maxn) if g in grams]; mean of model['Z'][rows], or None when rows is empty. O(|G|·dim).
    🔬 Technical: the out-of-vocabulary rule of Bojanowski et al. (2017), v(w) = mean over g ∈ G_w ∩ G_train of z_g,
    without the whole-word row (which an unseen word does not have) and without hashed buckets for unseen pieces.

    Hand-derived: trained on the one word 'cough' with pieces of 3 to 4 letters, 'coughs' gets the mean of the rows of
    the 7 pieces it shares ('<co', 'cou', 'oug', 'ugh', '<cou', 'coug', 'ough'; not 'gh>' or 'ugh>'), and 'xyz' gets
    None.
    """
    col = {w: i for i, w in enumerate(model["vocab"])}
    if word in col:
        return model["W"][col[word]]
    rows = [model["grams"][g] for g in char_ngrams(word, model["minn"], model["maxn"]) if g in model["grams"]]
    return model["Z"][rows].mean(0) if rows else None


def glove(X, dim: int = 100, epochs: int = 50, lr: float = 0.05, x_max: float = 100.0, alpha: float = 0.75,
          seed: int = 42) -> dict:
    """GloVe: vectors whose dot products, plus a bias for each word, match the log of how often the words appear near
    each other, fitted only on pairs that do appear together.

    🗣️ Plain: start from the table of how often each pair of words appears close together (cooccurrence). Give every
    word two lists of numbers and a single number (a bias) for each list, and adjust them until, for every pair that
    appears together, the two lists multiplied and summed, plus the two biases, come close to the logarithm of the
    count. Frequent pairs count more, up to a ceiling (x_max), so that "for" and "two" do not swamp everything. Pairs
    that never appear together are left out of the sum altogether: nothing in the fit says where they should sit
    relative to each other.
    💻 Developer: entries (i, j) with X_ij > 0; f = min(1, (X/x_max)^alpha); W, W̃ ~ uniform(±0.5/dim), biases too;
    each epoch visits the entries in a fresh random order and takes an AdaGrad step on f·(w_i·w̃_j + b_i + b̃_j −
    log X_ij)² for w_i, w̃_j, b_i, b̃_j (accumulators start at 1, as in the GloVe code). Returns {'vectors' (W + W̃,
    the paper's choice), 'W', 'Wt', 'b', 'bt', 'loss' (J after each epoch)}. O(epochs·nnz·dim) time.
    🔬 Technical: Pennington, Socher and Manning (2014): minimise J = Σ_{i,j: X_ij > 0} f(X_ij)(w_iᵀw̃_j + b_i + b̃_j −
    log X_ij)², f(x) = min(1, (x/x_max)^α), x_max = 100 and α = ¾ as in the paper, which also trains for 50 iterations
    below 300 dimensions at step 0.05. J is non-convex in (W, W̃) jointly, and AdaGrad carries no guarantee of a global
    minimum. Entries with X_ij = 0 are absent from J, so nothing in J constrains the inner products of pairs that never
    co-occur. J depends on W and W̃ only through WW̃ᵀ and the biases, so any invertible A (W → WA, W̃ → W̃A⁻ᵀ) leaves J
    unchanged and, unless A is orthogonal, in general changes the cosines of W + W̃: J alone does not fix the geometry.

    Hand-derived: two words seen together 10 times each way, X = [[0, 10], [10, 0]]: f = (10/100)^0.75 = 0.177828 and
    the fit is perfect when w_0·w̃_1 + b_0 + b̃_1 = w_1·w̃_0 + b_1 + b̃_0 = log 10 = 2.302585, where J = 0; enough epochs
    reach it.
    """
    X = np.asarray(X, float)
    if X.ndim != 2 or X.shape[0] != X.shape[1] or (X < 0).any():
        raise ValueError("X must be a square table of non-negative counts")
    V = len(X)
    rows, cols = np.nonzero(X)
    x = X[rows, cols]
    fx = np.minimum(1.0, (x / x_max) ** alpha)
    rng = np.random.default_rng(seed)
    W, Wt = (rng.random((V, dim)) - 0.5) / dim, (rng.random((V, dim)) - 0.5) / dim
    b, bt = (rng.random(V) - 0.5) / dim, (rng.random(V) - 0.5) / dim
    GW, GWt, Gb, Gbt = np.ones((V, dim)), np.ones((V, dim)), np.ones(V), np.ones(V)
    loss = np.zeros(epochs)
    _compiled()[1](rows.astype(np.int64), cols.astype(np.int64), np.log(x), fx, W, Wt, b, bt, GW, GWt, Gb, Gbt,
                   int(epochs), float(lr), rng, loss, np.arange(len(rows), dtype=np.int64))
    return {"vectors": W + Wt, "W": W, "Wt": Wt, "b": b, "bt": bt, "loss": loss}


def _unit(E) -> np.ndarray:
    E = np.atleast_2d(np.asarray(E, float))
    n = np.linalg.norm(E, axis=1, keepdims=True)
    if (n == 0).any():
        raise ValueError("a zero vector has no direction")
    return E / n


def nearest(E, q, k: int = 5, exclude=()) -> tuple[np.ndarray, np.ndarray]:
    """The k words whose vectors point most nearly the same way as a given word's (or any vector's) → (indices,
    cosines), most similar first.

    🗣️ Plain: two vectors that point the same way have cosine similarity 1; at right angles, 0; opposite, −1. A word's
    nearest neighbours are the words whose vectors point most nearly its way: with a good embedding, the words that
    keep the same company in the notes.
    💻 Developer: Û = rows of E scaled to length 1; q an index (then itself is excluded) or a vector, scaled to length
    1; s = Û·q̂; s[exclude] = −∞; the k largest, descending (ties by lower index). O(V·dim).
    🔬 Technical: k-nearest neighbours under cosine similarity cos(u, v) = uᵀv/(‖u‖‖v‖), which ignores length; an
    SGNS vector's length tends to grow with its word's frequency (Schakel and Wilson 2015), and cosine compares
    direction only.

    Hand-derived: E = [[1, 0], [1, 1], [0, 1], [−1, 0]], q = 0, k = 2 → indices [1, 2], cosines [0.707107, 0].
    """
    U = _unit(E)
    if np.isscalar(q) or np.ndim(q) == 0:
        qi = int(q)
        s = U @ U[qi]
        exclude = list(exclude) + [qi]
    else:
        s = U @ _unit(q)[0]
    s = s.copy()
    s[list(exclude)] = -np.inf
    idx = np.argsort(-s, kind="stable")[:k]
    return idx, s[idx]


def analogy(E, a, b, c, how: str = "add") -> np.ndarray:
    """Answers to "a is to b as c is to ?" questions: the word whose vector is closest to b − a + c (how="add"), or,
    as a yardstick that ignores a and b, the word closest to c (how="only-c"); a, b and c themselves are never answers.

    🗣️ Plain: if "sore" is to "throat" as "runny" is to "nose", then the step from "sore" to "throat" should be the
    same as the step from "runny" to "nose". So start at "runny", take the step from "sore" to "throat", and see which
    word you land nearest. The yardstick skips the step and just takes the word nearest "runny": if that scores as
    well, the analogy has tested which words sit together, not the relation between them.
    💻 Developer: Û = unit rows; query = Û[b] − Û[a] + Û[c] ("add", 3CosAdd) or Û[c] ("only-c"); scores = query·Ûᵀ
    for each question (Q × V); the entries at a, b, c set to −∞; argmax. a, b, c are index arrays of one length.
    O(Q·V·dim).
    🔬 Technical: 3CosAdd (Mikolov, Yih and Zweig 2013): argmax_{x ∉ {a, b, c}} cos(x, b̂ − â + ĉ), equivalently
    argmax cos(x, b) − cos(x, a) + cos(x, c), which is symmetric in b and c. The only-c baseline is Linzen's (2016):
    when it scores as well as 3CosAdd, the test cannot credit the offset b − a with the answers.

    Hand-derived: E = [[1, 0], [0, 1], [1, 0.2], [0.2, 1], [−1, 0], [1, 0.3]] with a = 0, b = 1, c = 2: the query is
    [−0.019419, 1.196116]; "add" answers 3 (score 1.169080 against 0.325101 for word 5), "only-c" answers 5 (cosine
    0.995580).
    """
    if how not in ("add", "only-c"):
        raise ValueError("how is 'add' or 'only-c'")
    U = _unit(E)
    a, b, c = (np.atleast_1d(np.asarray(x, int)) for x in (a, b, c))
    q = U[c] if how == "only-c" else U[b] - U[a] + U[c]
    S = q @ U.T
    r = np.arange(len(a))
    for x in (a, b, c):
        S[r, x] = -np.inf
    return S.argmax(1)


def note_vectors(token_lists, E, vocab, oov=None) -> tuple[np.ndarray, np.ndarray]:
    """Each note as one vector: the average of its words' vectors → (n × d vectors, words used per note).

    🗣️ Plain: to hand a whole note to a classifier, average the vectors of its words. A word with no vector (one never
    seen in training) is left out, unless a rule for new words is given, such as FastText's pieces. A note left with no
    words becomes all zeros: the classifier then has nothing to go on.
    💻 Developer: for each note, rows = [E[vocab.index(w)] for w in note if w in vocab] plus [oov(w)] for the other
    words when oov is given and returns a vector; mean, or zeros(d) when there are none. O(total tokens·d).
    🔬 Technical: the continuous bag of words representation v(note) = (1/|S|) Σ_{w ∈ S} v_w over the note's words
    with a vector, S; word order inside the note is lost, so it is a bag of words in the embedding space.

    Hand-derived: E = [[1, 0], [0, 2]], vocab ['a', 'b']: ['a', 'b', 'z'] → [0.5, 1], 2 words used; ['z'] → [0, 0],
    0 used; with oov = lambda w: [4, 4], ['z'] → [4, 4], 1 used.
    """
    E = np.asarray(E, float)
    col = {w: i for i, w in enumerate(vocab)}
    F, used = np.zeros((len(token_lists), E.shape[1])), np.zeros(len(token_lists), int)
    for i, t in enumerate(token_lists):
        rows = [E[col[w]] for w in t if w in col]
        if oov is not None:
            rows += [np.asarray(v, float) for v in (oov(w) for w in t if w not in col) if v is not None]
        if rows:
            F[i], used[i] = np.mean(rows, 0), len(rows)
    return F, used
