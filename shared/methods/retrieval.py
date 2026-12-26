"""shared.methods.retrieval — look a passage up, then read the answer out of it, from scratch in NumPy (module 28, LLM Techniques,
28.05.02): cutting a document into passages, BM25 word matching (Robertson and Zaragoza 2009), a miniature of retrieval-augmented
generation trained without being told which passage is right (Lewis et al. 2021), and the value of the next question to ask.

Conventions. A document is a list of words (`tokens`); a passage is a (start, stop) pair into it, so an answer keeps its address.
`vocab` maps a word to its row; a question is a row of word counts over the same vocab. Answers are whole numbers written in the
document. The "generator" here is a pointer: it puts a chance on each number in the passage and on "no answer here", so it can only
repeat what a passage says. For an answer of one word the paper's RAG-Sequence and RAG-Token are the same model."""
from __future__ import annotations

import re

import numpy as np

from .autoencoders import adam_step

__all__ = ["tokens", "chunk_words", "bm25_vectors", "build_index", "rag_init", "rag_forward", "rag_loss_grad", "rag_fit", "rag_answer",
           "question_gain", "ask_loop"]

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
