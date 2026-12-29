"""shared.methods.retrieval — look a passage up, then read the answer out of it, from scratch in NumPy (module 28, LLM Techniques,
28.05.02): cutting a document into passages, BM25 word matching (Robertson and Zaragoza 2009), a miniature of retrieval-augmented
generation trained without being told which passage is right (Lewis et al. 2021), and the value of the next question to ask.
For module 32 (Clinical Language Models, 32.03.01): recall at k with ties, latent semantic analysis as an embedding search beside
BM25, prompts for a small decoder that reads a passage handed to it, and where each of its answers came from (faithfulness).

Conventions. A document is a list of words (`tokens`); a passage is a (start, stop) pair into it, so an answer keeps its address.
`vocab` maps a word to its row; a question is a row of word counts over the same vocab. Answers are whole numbers written in the
document. The "generator" here is a pointer: it puts a chance on each number in the passage and on "no answer here", so it can only
repeat what a passage says. For an answer of one word the paper's RAG-Sequence and RAG-Token are the same model."""
from __future__ import annotations

import re

import numpy as np

from .autoencoders import adam_step
from .decomposition import idf_weights, tfidf, truncated_svd
from .transformers import transformer_forward

__all__ = ["tokens", "chunk_words", "bm25_vectors", "build_index", "rag_init", "rag_forward", "rag_loss_grad", "rag_fit", "rag_answer",
           "question_gain", "ask_loop", "recall_at_k", "lsa_fit", "lsa_vectors", "reader_prompts", "reader_answer", "faithfulness"]

SEED = 42
FLOOR = 1e-6  # added to the chance of the right answer, so a question whose answer no passage holds has a finite loss


def tokens(text: str) -> list[str]:
    """The words and whole numbers of a text, in order, in lower case.

    🗣️ Plain: read the page aloud and write down each word and number, leaving out the punctuation.
    💻 Developer: re.findall('[a-z]+|[0-9]+', text.lower()). O(length).
    🔬 Technical: no stemming and no stop-word list; '7/10' gives '7' and '10'.

    Hand-derived: 'Chest pain: 70 per hundred.' → ['chest', 'pain', '70', 'per', 'hundred'].
    """
    return re.findall("[a-z]+|[0-9]+", text.lower())


def chunk_words(n: int, size: int, overlap: int = 0) -> list[tuple[int, int]]:
    """Cut a document of n words into passages of `size` words, each sharing `overlap` words with the one before.

    🗣️ Plain: cut a long page into cards of equal length. With an overlap, each card repeats the end of the last one, so
    that a sentence cut in two on one card may be whole on the next.
    💻 Developer: starts 0, s, 2s, … with s = size − overlap, stopping once a passage reaches the end. About n/s passages.
    🔬 Technical: every word is covered; any run of at most overlap + 1 words lies whole inside some passage.

    Hand-derived: n = 10, size 4 → (0, 4), (4, 8), (8, 10); overlap 2 → (0, 4), (2, 6), (4, 8), (6, 10).
    """
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("size ≥ 1 and 0 ≤ overlap < size")
    out, a = [], 0
    while True:
        out.append((a, min(a + size, n)))
        if a + size >= n:
            return out
        a += size - overlap


def bm25_vectors(passages, vocab: dict, k1: float = 1.2, b: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """BM25 as one row of word weights per passage, so that a passage's score is a dot product with the question's word counts.

    🗣️ Plain: a card scores for each word it shares with the question. A word found on few cards is worth more than one found
    on most; a second mention adds less than the first; a long card is marked down, since it holds more words by chance.
    💻 Developer: tf counts (m, V); idf = ln(1 + (m − df + ½)/(df + ½)); D = idf·tf(k1 + 1)/(tf + k1(1 − b + b·len/mean len)).
    Returns (D, idf); score a batch of questions with X @ D.T. Dense here, O(m·V) memory; search engines keep D sparse.
    🔬 Technical: Robertson and Zaragoza (2009), with the +1 inside the log that keeps idf positive. Because the score is
    linear in the question's counts, BM25 ranking is a maximum inner product search over the rows of D.

    Hand-derived: passages 'a b' and 'a c': idf(a) = ln(1 + ½/2½) = 0.182322, idf(b) = ln(1 + 1½/1½) = 0.693147; equal lengths
    and single mentions make tf(k1 + 1)/(tf + k1) = 1, so D = [[0.182322, 0.693147, 0], [0.182322, 0, 0.693147]].
    """
    tf = np.zeros((len(passages), len(vocab)))
    for i, words in enumerate(passages):
        for w in words:
            if w in vocab:
                tf[i, vocab[w]] += 1
    df, m = (tf > 0).sum(0), len(passages)
    idf = np.log(1 + (m - df + 0.5) / (df + 0.5))
    length = np.array([len(p) for p in passages], float)
    return idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / length.mean())[:, None]), idf


def build_index(words, spans, vocab: dict, window: int = 5, half_life: float = 40.0) -> dict:
    """Everything a question needs from the document: passage vectors, and each passage's numbers with the words around them.

    🗣️ Plain: a card index. For each card, its word weights; and for each number on it, the few words on either side and how
    recently each word was last mentioned higher up the card.
    💻 Developer: {'D' (m, V), 'num' (T,) values, 'at' (T,) word positions, 'of' (T,) passage of each number, 'C' (2V, T) counts of the
    words within `window` before it (first V rows) and after it (last V), 'M' (V, T) earlier words weighted by
    idf·2^(−distance/half_life), 'm'}. A number inside two overlapping passages is listed twice. Nothing is learnt, so a new edition of the document needs only a new index.
    🔬 Technical: the fixed document encoder d(z) of Lewis et al., here BM25 rows, plus the features the pointer reads. Context
    stops at the passage edge: words cut off by chunking are not seen.

    Hand-derived: words 'chest pain 70 per', one passage, window 1, half-life 1: one number, 70, at position 2; C counts pain
    before and per after; M gives pain idf/2 and chest idf/4, where idf = ln(1 + ½/1½) = 0.287682.
    """
    D, idf = bm25_vectors([words[a:b] for a, b in spans], vocab)
    num, at, of, C, M = [], [], [], [], []
    for i, (a, b) in enumerate(spans):
        for t in range(a, b):
            if words[t].isdigit():
                c, m = np.zeros(2 * len(vocab)), np.zeros(len(vocab))
                for j in range(max(a, t - window), min(b, t + window + 1)):
                    if j != t and words[j] in vocab:
                        c[vocab[words[j]] + (len(vocab) if j > t else 0)] += 1
                for j in range(a, t):
                    if words[j] in vocab:
                        m[vocab[words[j]]] += idf[vocab[words[j]]] * 2 ** (-(t - j) / half_life)
                num.append(int(words[t])), at.append(t), of.append(i), C.append(c), M.append(m)
    pad = lambda rows, h: np.array(rows).reshape(-1, h).T
    at, of = np.array(at, int), np.array(of, int)
    return {"D": D, "num": np.array(num, int), "at": at, "of": of, "C": pad(C, 2 * len(vocab)), "M": pad(M, len(vocab)), "m": len(spans)}


def rag_init(V: int, groups: int = 2) -> dict:
    """An untrained retriever and reader: search is plain BM25 word matching, and the reader has no preference among words.

    🗣️ Plain: a new clerk who finds cards by matching words, and does not yet know which number on a card answers the question.
    💻 Developer: {'A': I (V, V), 'u': 0 (groups, 2V), 'v': [1.], 'a': [1.]}. V² + 2·groups·V + 2 numbers.
    🔬 Technical: q(x) = a·x A with A = I, a = 1 gives BM25 scores as the logits of p(z | x), the paper's BM25 ablation; learning A is a
    linear stand-in for its fine-tuned query encoder.

    Hand-derived: V = 3, two groups → 9 + 12 + 2 = 23 numbers.
    """
    return {"A": np.eye(V), "u": np.zeros((groups, 2 * V)), "v": np.ones(1), "a": np.ones(1)}


def _softmax(S):
    E = np.exp(S - S.max(1, keepdims=True))
    return E / E.sum(1, keepdims=True)


def rag_forward(p, X, g, index, K: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The chance of each passage given the question, and of each number given the question and its passage.

    🗣️ Plain: how much to trust each card, and, card by card, how much to trust each number on it or to say 'not on this card'.
    💻 Developer: X (n, V) counts, g (n,) group. s = a·X A Dᵀ; keep the K best, softmax → r (n, m). e = v·X M + u[g] C; within a
    passage the numbers share a softmax with a 'none' option at 0 → pi (n, T). Returns (r, pi, s). O(n·V·(V + m + T)).
    🔬 Technical: p_η(z | x) ∝ exp(q(x)·d(z)) renormalised over the top K; p_θ(t | x, z) = exp e_t / (1 + Σ_{t'∈z} exp e_t').

    Hand-derived: scores (1, 0) → r = (0.731059, 0.268941); with K = 1, (1, 0). A lone number with e = 0 gets chance ½.
    """
    s = p["a"][0] * (X @ p["A"] @ index["D"].T)
    kept = s
    if K is not None and K < s.shape[1]:
        order = np.argsort(-s, 1, kind="stable")
        kept = np.full_like(s, -np.inf)
        np.put_along_axis(kept, order[:, :K], np.take_along_axis(s, order[:, :K], 1), 1)
    r = _softmax(kept)
    e = p["v"][0] * (X @ index["M"]) + (p["u"] @ index["C"])[g]
    top = np.zeros((len(X), index["m"]))
    for i in np.unique(index["of"]):
        top[:, i] = np.maximum(e[:, index["of"] == i].max(1), 0)
    ex = np.exp(e - top[:, index["of"]])
    total = np.exp(-top)
    for i in np.unique(index["of"]):
        total[:, i] += ex[:, index["of"] == i].sum(1)
    return r, ex / total[:, index["of"]], s


def rag_loss_grad(p, X, g, y, index) -> tuple[float, dict]:
    """How surprised the pair is by the right answers, and which way to change it; no one says which passage was right.

    🗣️ Plain: the clerk is told only whether the final number was right. Cards that led to the right number are trusted more next
    time, and so are the words that stood beside it.
    💻 Developer: P = Σ_z r_z g_z + floor, g_z = Σ_{t∈z, num_t = y} pi_t; loss = −mean ln P. ρ_z = r_z g_z/P. Slopes: on s,
    r·Σρ − ρ; on e_t, ρ_z(pi_t − pi_t[num_t = y]/g_z). Returns (loss, {'A', 'u', 'v', 'a'}).
    Every passage is used, not the top K.
    🔬 Technical: −Σ_j log Σ_z p_η(z | x_j) p_θ(y_j | x_j, z), the marginal likelihood of Lewis et al.; ρ is the posterior over
    passages, so the update has the form of a generalised EM step. Not convex in (A, a, u, v).

    Hand-derived: two passages at chance ½ each, one holding only the right number with pi = ½ and the other no number: P = ¼, loss
    ln 4 = 1.386294, and ρ = (1, 0).
    """
    r, pi, s = rag_forward(p, X, g, index)
    of, n = index["of"], len(X)
    right = pi * (index["num"][None] == np.asarray(y)[:, None])
    gz = np.zeros_like(r)
    np.add.at(gz.T, of, right.T)
    P = (r * gz).sum(1) + FLOOR
    rho = r * gz / P[:, None]
    dS = (r * rho.sum(1, keepdims=True) - rho) / n
    share = np.divide(right, gz[:, of], out=np.zeros_like(right), where=gz[:, of] > 0)
    dE = rho[:, of] * (pi - share) / n
    byword = np.zeros_like(p["u"])
    np.add.at(byword, g, dE @ index["C"].T)
    G = {"A": p["a"][0] * (X.T @ (dS @ index["D"])), "u": byword, "v": np.array([(dE * (X @ index["M"])).sum()])}
    return float(-np.log(P).mean()), G | {"a": np.array([(dS * s).sum() / p["a"][0]])}


def rag_fit(X, g, y, X_val, g_val, y_val, index, learn_search: bool = True, steps: int = 300, lr: float = 0.03, every: int = 20) -> dict:
    """Train the reader, and the search too if asked, from question-and-answer pairs alone; keep the best check on held-back pairs.

    🗣️ Plain: practise on past questions, checking on a separate pile now and then, and keep the version that did best there.
    💻 Developer: full-batch adam_step on u, v and a (and A when learn_search) from rag_init; loss on the held-back pairs every `every`
    steps. Returns {'p', 'val', 'best' (step kept)}. Passage vectors never change.
    🔬 Technical: as in the paper the document encoder is frozen and only the query encoder and the generator learn; with
    learn_search=False it is the BM25 ablation, except that one number, a, sets how sharply scores become chances. A local optimum at best.

    Hand-derived: steps = 0 returns rag_init unchanged.
    """
    p = rag_init(X.shape[1], int(max(np.max(g), np.max(g_val))) + 1)
    names, state, val, best = ["u", "v", "a"] + (["A"] if learn_search else []), {}, [], None
    for t in range(steps + 1):
        if t % every == 0:
            val.append(rag_loss_grad(p, X_val, g_val, y_val, index)[0])
            if best is None or val[-1] < best[0]:
                best = (val[-1], t, {k: v.copy() for k, v in p.items()})
        if t < steps:
            G = rag_loss_grad(p, X, g, y, index)[1]
            adam_step([p[k] for k in names], [G[k] for k in names], state, lr=lr)
    return {"p": best[2], "val": np.array(val), "best": best[1]}


def rag_answer(p, X, g, index, K: int = 5) -> dict:
    """Answer each question from its K best passages: the number with the largest total chance, and where it was read.

    🗣️ Plain: pull the K best cards, let each vote for the numbers on it in proportion to how well it matched, and give the winner,
    with the card it came from. If the cards mostly say 'not here', that shows too.
    💻 Developer: P(y) = Σ_{z in top K} r_z Σ_{t∈z, num_t = y} pi_t over the distinct numbers. Returns {'answer' (n,), 'chance' (n,),
    'none' (n,) chance no passage answers, 'source' (n,) passage giving the answer most, 'top' (n, K) passages, 'score' (n,) best s}.
    🔬 Technical: argmax_y of the top-K marginal; exact, since the answer is one token.

    Hand-derived: r = (0.6, 0.4), passage 1 says 70 with 0.5, passage 2 says 40 with 0.9: P(70) = 0.30, P(40) = 0.36, so 40.
    """
    r, pi, s = rag_forward(p, X, g, index, K)
    w, values = r[:, index["of"]] * pi, np.unique(index["num"])
    P = np.stack([w[:, index["num"] == v].sum(1) for v in values], 1)
    best = P.argmax(1)
    mine = w * (index["num"][None] == values[best][:, None])
    return {"answer": values[best], "chance": P.max(1), "none": 1 - P.sum(1), "source": index["of"][mine.argmax(1)],
            "top": np.argsort(-s, 1, kind="stable")[:, :K], "score": s.max(1)}


def question_gain(belief, L) -> np.ndarray:
    """How much each yes-or-no question is expected to narrow the list of possible conditions, in bits.

    🗣️ Plain: in the game of twenty questions, a good question splits what is left. One whose answer is already known, or is equally
    likely under every condition left, is worth nothing.
    💻 Developer: belief (n, c) rows summing to 1, L (c, q) chance of yes. Returns (n, q): H(belief) − E over the answer of
    H(belief after it). O(n·c·q) time and memory.
    🔬 Technical: the mutual information I(condition; answer), ≥ 0; choosing its argmax each time is greedy, not optimal over
    whole sequences of questions.

    Hand-derived: belief (½, ½), chances of yes (1, 0) → 1 bit; (½, ½) → 0; (½, 0) → 1 − ¾·0.918296 = 0.311278.
    """
    B, L = np.atleast_2d(np.asarray(belief, float)), np.asarray(L, float)
    plog = lambda q: np.where(q > 0, q * np.log2(np.where(q > 0, q, 1)), 0.0)
    out = -plog(B).sum(1)[:, None]
    for like in (L, 1 - L):
        J = B[:, :, None] * like[None]
        out = out + plog(J).sum(1) - plog(J.sum(1))
    return np.maximum(out, 0)


def ask_loop(L, yes, order=None, sure: float = 0.95, slip: float = 0.01, budget: int | None = None) -> dict:
    """Ask yes-or-no questions one at a time, updating a belief after each answer, until sure enough to name the condition.

    🗣️ Plain: think, ask, listen, think again. After each answer the clerk weighs which condition fits best, and stops asking once
    one is likely enough. Without an order to follow, the clerk picks the question expected to narrow the list most.
    💻 Developer: L (c, q) chance of yes from the document, yes (n, q) the answers held back, order None or (n, q) question numbers.
    chance = slip + (1 − 2·slip)·L; belief ∝ belief × chance of the answer heard. Returns {'belief' (n, c), 'asked' (n,) count,
    'path' (n, q) questions in order, −1 after stopping}. O(n·c·q²) when choosing by question_gain.
    🔬 Technical: the belief starts equal over conditions and treats answers as independent given the condition (naive Bayes); slip is
    the assumed chance that an answer is wrong. The stop rule is max belief ≥ sure, the questions run out, or the budget is spent.

    Hand-derived: L = [[0.6, 0], [0, 0.6]], slip 0, sure 0.9, a patient with yes to question 0: both questions gain 0.395816 bits, the
    first is asked, and belief (1, 0) after 1 question. A patient who says no to both: (0.285714, 0.714286), then (½, ½).
    """
    yes = np.asarray(yes, bool)
    (n, q), P = yes.shape, slip + (1 - 2 * slip) * np.asarray(L, float)
    B, path, budget = np.full((n, len(P)), 1 / len(P)), np.full((n, q), -1), q if budget is None else min(q, budget)
    todo = np.ones((n, q), bool)
    for t in range(budget):
        i = np.where(B.max(1) < sure)[0]
        if not len(i):
            break
        if order is None:
            a = np.where(todo[i], question_gain(B[i], P), -1).argmax(1)
        else:
            a = np.asarray(order)[i, t]
        todo[i, a], path[i, t] = False, a
        B[i] *= np.where(yes[i, a][:, None], P[:, a].T, 1 - P[:, a].T)
        B[i] /= B[i].sum(1, keepdims=True)
    return {"belief": B, "asked": (path >= 0).sum(1), "path": path}


# ── retrieval recall and answer faithfulness, measured apart (module 32, 32.03.01) ─────────────────────────────────────────────────
def recall_at_k(S, right, k: int) -> np.ndarray:
    """Whether the right passage is among the k a search returns, as a chance when scores tie.

    🗣️ Plain: did the search put the right card in its top k? If other cards score exactly the same as the right one, they could
    come back in any order, so the answer becomes a chance: the right card level with one other for the last place counts a half.
    The average over notes is the search's recall at k.
    💻 Developer: S (n, m) scores, higher better; right (n,) the right passage's column. a = passages scoring above it, t = those
    level with it (itself included, within 1e-12); returns (n,) clip((k − a)/t, 0, 1). O(n·m). No sort, so no tie order is chosen.
    🔬 Technical: if ties are put in a uniformly random order, the right passage's rank is uniform on {a + 1, …, a + t}, so
    P(rank ≤ k) = min(1, max(0, (k − a)/t)); the mean over questions is the expected recall@k with one relevant passage each.

    Hand-derived: scores [[3, 1, 1], [1, 1, 1], [0, 2, 1]], right [1, 0, 0]: k = 1 → [0, 1/3, 0]; k = 2 → [1/2, 2/3, 0];
    k = 3 → [1, 1, 1].
    """
    S = np.asarray(S, float)
    s = S[np.arange(len(S)), np.asarray(right, int)][:, None]
    above, level = (S > s + 1e-12).sum(1), (np.abs(S - s) <= 1e-12).sum(1)
    return np.clip((k - above) / level, 0.0, 1.0)


def lsa_fit(C, k: int) -> dict:
    """Latent semantic analysis: the k directions in which words that share notes rise and fall together, from a pile of notes.

    🗣️ Plain: a map drawn from many notes, on which words that turn up in the same notes sit close together. "Swelling" lands near
    "ankle pain" because the two are often written in one note, so a note saying only "swelling" can still be matched to a card
    that says only "ankle pain". No one tells the map which note is which complaint.
    💻 Developer: idf = decomposition.idf_weights(C); W = decomposition.tfidf(C, idf); the first k directions of
    decomposition.truncated_svd(W, k). C (n, V) word counts of the corpus. Returns {'idf' (V,), 'components' (k, V),
    'singular_values' (k,)}. O(n·V·min(n, V)) once, dense; place texts on the map with lsa_vectors.
    🔬 Technical: Deerwester et al. (1990): W ≈ U_k Σ_k V_kᵀ, the rank-k truncated SVD of the corpus's TF-IDF rows, not centred.
    A word absent from the corpus has a zero column in W and so zero loadings: it cannot move a text. k is chosen, not learnt.

    Hand-derived: corpus 'a b', 'b c' (C = [[1, 1, 0], [0, 1, 1]]): idf = (1.405465, 1, 1.405465), TF-IDF rows (α, β, 0) and
    (0, β, α) with α = 0.814802, β = 0.579739; the first direction is (α, 2β, α)/√(2(1 + β²)) = (0.498446, 0.709297, 0.498446),
    with σ₁ = √(1 + β²) = 1.155897.
    """
    idf = idf_weights(C)
    svd = truncated_svd(tfidf(C, idf), k)
    return {"idf": idf, "components": svd["components"], "singular_values": svd["singular_values"]}


def lsa_vectors(model, counts) -> np.ndarray:
    """Place texts on an LSA map: each row of word counts becomes a unit vector of k numbers, so a dot product is a cosine.

    🗣️ Plain: put the note, or the card, at the spot its words point to on the map, and compare spots by angle: two texts that point
    the same way match, whether or not they share a word.
    💻 Developer: decomposition.tfidf(counts, model['idf']) @ components.T, each row scaled to length 1 (a row with no corpus word
    stays 0). Search: lsa_vectors(m, Q) @ lsa_vectors(m, P).T. O(n·V·k).
    🔬 Technical: v(c) = V_kᵀw(c)/‖V_kᵀw(c)‖ for the TF-IDF row w(c): the projection truncated_svd scores with (scikit-learn's
    convention). The folding-in of Manning et al. (2009, §18.4) also divides by Σ_k, which changes the cosines.

    Hand-derived: on lsa_fit's corpus, query 'a' and card 'c' share no word (a BM25 score of 0). With k = 1 both become (1,) and
    their cosine is 1; with k = 2 the second direction, (1, 0, −1)/√2, parts them and the cosine is −β² = −0.336097.
    """
    Z = tfidf(counts, model["idf"]) @ np.asarray(model["components"]).T
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / np.where(n > 0, n, 1.0)


def reader_prompts(passages, questions, sep: int, ask: int) -> tuple[np.ndarray, np.ndarray]:
    """One prompt per row for a reader: the passage it is handed, a separator, the question, and the ask where it answers.

    🗣️ Plain: what the reader sees: the card, then the patient's note, then a blank for the answer. Each patient can be handed a
    different card, which is how the right card, an edited card or a wrong card is put in front of the same note.
    💻 Developer: passages, questions = equal-length lists of code lists (codes 1..V); returns (X (n, T) padded with 0 at the end,
    at (n,) the index of each row's ask). O(n·T).
    🔬 Technical: row i is z_i · sep · x_i · ask; read by a causal decoder at the ask, the answer depends on these codes only.

    Hand-derived: passages [[5, 6], [7]], questions [[8], [9, 10]], sep 3, ask 4 → X = [[5, 6, 3, 8, 4], [7, 3, 9, 10, 4]],
    at = [4, 4]; passages [[5], [7, 7]], questions [[8], [9]] → X = [[5, 3, 8, 4, 0], [7, 7, 3, 9, 4]], at = [3, 4].
    """
    rows = [list(z) + [sep] + list(q) + [ask] for z, q in zip(passages, questions)]
    X = np.zeros((len(rows), max(map(len, rows))), np.int64)
    for i, r in enumerate(rows):
        X[i, :len(r)] = r
    return X, np.array([len(r) - 1 for r in rows])


def reader_answer(net, X, at, batch: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """A frozen reader's answer at each row's ask: the output code it finds likeliest, and the chance it gives that code.

    🗣️ Plain: read off what the reader would write in the blank, and how sure it says it is. Nothing in the reader changes.
    💻 Developer: net a decoder from shared.methods.transformers; X, at from reader_prompts. Forward passes in batches, each cut to
    its longest row; returns (code (n,) in 1..out, chance (n,)). O(n·blocks·(T²·H + T·H²)).
    🔬 Technical: argmax_y p(y | z, x) of the softmax at the ask, and that probability: the reader's own chance, not a calibrated one.

    Hand-derived: with O = 0 and o = (0, ln 3), out = 2, every answer is code 2 with chance 0.75.
    """
    X, at, codes, chances = np.asarray(X), np.asarray(at), [], []
    for i in range(0, len(X), batch):
        x = X[i:i + batch]
        z = transformer_forward(net, x[:, :int((x > 0).sum(1).max())])["z"].astype(float)[np.arange(len(x)), at[i:i + batch]]
        P = np.exp(z - z.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        codes.append(P.argmax(1) + 1), chances.append(P.max(1))
    return (np.concatenate(codes), np.concatenate(chances)) if codes else (np.zeros(0, int), np.zeros(0))


def faithfulness(answer, supplied, remembered, own=None, none="not covered") -> np.ndarray:
    """Where each answer came from: the passage the reader was handed, its memory, the patient's own answer, a refusal, or none.

    🗣️ Plain: a faithful answer says what the card in front of the reader says. If the card was edited and the answer still gives
    the card's old figure, the reader answered from memory. If the card is the wrong one and the answer is still right for the
    patient, the reader answered from the note, not the card. If the card and memory agree, nothing can tell reading from
    remembering: an answer matching an unedited card counts as following it, so the share following is an upper limit on reading.
    💻 Developer: answer, supplied (what the handed passage now says for this question), remembered (what that passage said as
    first written), own (optional: the right answer for this patient), (n,) each. Returns (n,) labels, the first that holds:
    'follows' (answer == supplied), 'remembers' (== remembered), 'own' (== own), none (== none), else 'other'. O(n).
    🔬 Technical: faithfulness as exact agreement with the answer the supplied context entails, the one-answer case of "every
    claim is supported by the context". Only a passage whose answer differs from the remembered one (edited) or from the
    patient's (wrong) can show that an answer was read rather than recalled; where they coincide the first label takes it.

    Hand-derived: answers (70, 15, 'not covered', 40, 5), supplied 70 each, remembered (70, 15, 15, 15, 20), own (70, 30, 30,
    30, 5) → follows, remembers, not covered, other, own; without own the last is 'other'.
    """
    a, s, r = (np.asarray(v, object) for v in (answer, supplied, remembered))
    w = np.full(len(a), object()) if own is None else np.asarray(own, object)
    return np.select([a == s, a == r, a == w, a == none], ["follows", "remembers", "own", none], "other")
