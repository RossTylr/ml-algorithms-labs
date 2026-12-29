"""shared.methods.incontext — in-context learning with a small decoder, from scratch in NumPy (module 32, Clinical Language
Models, 02 In-Context Learning, 32.02.01): lay notes and their tags out as lists for pretraining, lay worked examples and a
question out as a prompt, read the frozen network's chance of each tag, and compute what an ideal reader of the same examples
would say, given the kinds of list the network learnt from.

Conventions. A note is a list of word codes (1..V), 0 = padding, always at the end, as in shared.methods.transformers. A tag is
0 or 1 and is written as tag_codes[tag]; `ask` is the code placed after every note, where the tag is asked for, so a list reads
note · ask · tag · note · ask · tag … and a prompt ends note · ask. Y holds 1 + tag at every ask of a list and 0 elsewhere, which
is the 1..out answer code transformer_fit expects (out = 2). A kind is one way of tagging (here: a department's line for
'urgent'); kinds are columns, so a chance table P (notes, K) holds the chance of tag 1 under each of K kinds."""
from __future__ import annotations

import numpy as np

from .transformers import transformer_forward

__all__ = ["shift_line", "tag_lists", "prompts", "tag_chance", "ideal_reader", "reassign_tags"]

SEED = 42


def shift_line(p, gap: float):
    """The chance of tag 1 at a department whose line sits `gap` higher on the log-odds scale than the one that gives p.

    🗣️ Plain: the same patients seen by a department that is slower to say 'urgent'. Every patient's odds of the tag are cut
    by the same factor, e^gap, so the order of patients from least to most urgent does not change; only fewer are tagged.
    💻 Developer: elementwise σ(logit(p) − gap); p strictly between 0 and 1; O(n). A negative gap gives a quicker department.
    🔬 Technical: logit P_slow(y = 1 | x) = logit P(y = 1 | x) − Δ. For fixed Δ this is strictly increasing in p, so any score
    built from such kinds by mixing them keeps the ranking of p.

    Hand-derived: p = 0.5 with gap ln 3 → odds 1/3 → 0.25; p = 0.7 with gap 2 → σ(0.847298 − 2) = 0.239996; gap 0 → p.
    """
    p = np.asarray(p, float)
    return 1.0 / (1.0 + np.exp(-(np.log(p / (1.0 - p)) - gap)))


def tag_lists(notes, tags, size: int, ask: int, tag_codes=(1, 2)):
    """Join notes into the lists a network learns from: each run of `size` notes is one list, every note followed by its tag.

    🗣️ Plain: a page of a triage book: a note, then 'urgent' or 'routine', then the next note, and so on, all from one
    department. The network is asked for the tag after every note, having seen the notes and tags above it on the page.
    💻 Developer: notes = list of code lists, tags (n,) of 0/1; returns (X, Y), both (n // size, T), padded with 0 at the end;
    Y = 1 + tag at each ask, 0 elsewhere. Notes beyond the last whole list are dropped. O(total codes).
    🔬 Technical: sequences (x_1, a, t_1, …, x_k, a, t_k) with loss only at the asks: the k-th answer is t_k given the first k − 1
    pairs and x_k, so one list trains every number of earlier examples from 0 to size − 1 at once.

    Hand-derived: notes [[5], [6, 7]], tags [1, 0], size 2, ask 3, tag codes (1, 2) → X = [[5, 3, 2, 6, 7, 3, 1]],
    Y = [[0, 2, 0, 0, 0, 1, 0]].
    """
    tags = np.asarray(tags, int)
    rows, asks = [], []
    for i in range(len(notes) // size):
        r, a = [], []
        for j in range(i * size, (i + 1) * size):
            r += list(notes[j]) + [ask]
            a.append((len(r) - 1, 1 + int(tags[j])))
            r.append(tag_codes[int(tags[j])])
        rows.append(r)
        asks.append(a)
    T = max(map(len, rows))
    X, Y = np.zeros((len(rows), T), np.int64), np.zeros((len(rows), T), np.int64)
    for i, (r, a) in enumerate(zip(rows, asks)):
        X[i, :len(r)] = r
        for t, y in a:
            Y[i, t] = y
    return X, Y


def prompts(examples, tags, queries, ask: int, tag_codes=(1, 2)):
    """One prompt per question: the worked examples, in the order given, then the question's note and the ask.

    🗣️ Plain: what the model is shown: three notes with their tags written in, then a new note with the tag left blank.
    No examples at all is a prompt too (zero-shot): just the new note.
    💻 Developer: examples = list of code lists (may be empty), tags their 0/1 tags, queries = list of code lists. Returns
    (X (len(queries), T) padded with 0 at the end, at (len(queries),) the index of each row's last ask). O(rows · T).
    🔬 Technical: the context c = (x_1, a, t_1, …, x_k, a, t_k) is shared by every row; row q is c · x_q · a, and the answer is
    read at its final a. With a causal mask nothing after that a is read, so the padding cannot change it.

    Hand-derived: examples [[5]], tags [1], queries [[6, 7], [8]], ask 3 → X = [[5, 3, 2, 6, 7, 3], [5, 3, 2, 8, 3, 0]],
    at = [5, 4]; no examples → X = [[6, 7, 3], [8, 3, 0]], at = [2, 1].
    """
    head = []
    for c, t in zip(examples, tags):
        head += list(c) + [ask, tag_codes[int(t)]]
    rows = [head + list(q) + [ask] for q in queries]
    X = np.zeros((len(rows), max(map(len, rows))), np.int64)
    for i, r in enumerate(rows):
        X[i, :len(r)] = r
    return X, np.array([len(r) - 1 for r in rows])


def tag_chance(net, X, at, batch: int = 1000):
    """The frozen network's chance of tag 1 (the second tag code) at the ask each row ends on.

    🗣️ Plain: read the model's answer: how likely it finds 'urgent' rather than 'routine' after this prompt. Nothing in the
    network changes; only the prompt does.
    💻 Developer: net from shared.methods.transformers with out = 2; X, at from `prompts`. Forward passes in batches of `batch`
    rows, each cut to its longest row; returns (n,) chances σ(z₂ − z₁) at position at. O(n · blocks · (T²·H + T·H²)).
    🔬 Technical: p(t = 1 | prefix) from the two-way softmax over the tag outputs at the ask; a decoder is causal, so the chance
    depends only on X[:, :at + 1].

    Hand-derived: with O = 0 and o = 0 every chance is 0.5; with o = (0, ln 3) every chance is 0.75.
    """
    X, at, out = np.asarray(X), np.asarray(at), []
    for i in range(0, len(X), batch):
        x = X[i:i + batch]
        z = transformer_forward(net, x[:, :int((x > 0).sum(1).max())])["z"].astype(float)
        z = z[np.arange(len(x)), at[i:i + batch]]
        out.append(1.0 / (1.0 + np.exp(z[:, 0] - z[:, 1])))
    return np.concatenate(out) if out else np.zeros(0)


def ideal_reader(p_examples, tags, prior, p_query) -> dict:
    """What an ideal reader of the examples would answer, knowing every kind of list and how often each was met.

    🗣️ Plain: an experienced locum who has worked at two kinds of department. She weighs how likely these three tagged notes
    would be at each kind, decides how likely it is that she is at each, and answers the new note with a blend of the two
    departments' answers, weighted by that.
    💻 Developer: p_examples (..., k, K) the chance of tag 1 for each example under each kind, tags (..., k) 0/1, prior (K,),
    p_query (n, K). Leading axes are prompts, so many prompts are read at once. Returns {'posterior' (..., K), 'chance' (..., n)}.
    Logs are summed, so many examples do not underflow. O(prompts · (k·K + n·K)).
    🔬 Technical: π(θ | D) ∝ π(θ) Π_j P_θ(t_j | x_j); P(t_q = 1 | x_q, D) = Σ_θ π(θ | D) P_θ(1 | x_q), the Bayes predictive
    under a mixture over kinds. It is symmetric in the examples, so their order cannot change it. When kind θ's line sits θΔ
    above the first's (shift_line), P_θ(1|x)/P_θ(0|x) = e^{−θΔ}·odds(x), so the ratio of two kinds' likelihoods depends on the
    tags only through their sum: moving tags between examples leaves the posterior exactly as it was.

    Hand-derived: one example with chances (0.8, 0.2) tagged 1 and prior (0.5, 0.5) → posterior (0.8, 0.2); a query with
    (0.5, 0.1) → 0.8 × 0.5 + 0.2 × 0.1 = 0.42; tagged 0 → posterior (0.2, 0.8), chance 0.18; no examples → the prior, 0.3.
    """
    pe, y = np.asarray(p_examples, float), np.asarray(tags, float)
    logw = np.log(np.asarray(prior, float)) + np.log(np.where(y[..., None] == 1, pe, 1.0 - pe)).sum(-2)
    w = np.exp(logw - logw.max(-1, keepdims=True))
    post = w / w.sum(-1, keepdims=True)
    return {"posterior": post, "chance": post @ np.asarray(p_query, float).T}


def reassign_tags(tags, rng):
    """Shuffle the tags among the examples so that at least one example's tag changes, whenever the tags are not all alike.

    🗣️ Plain: the same notes and the same number of 'urgent' tags, but the tags written against the wrong notes. If every tag is
    the same, no shuffle can change anything, and the tags come back as they were.
    💻 Developer: tags (k,) 0/1, rng a numpy Generator; draws permutations until one differs from tags somewhere (at most a few
    draws: for k = 3 with mixed tags a third of permutations change nothing). Returns a new array. O(k) per draw.
    🔬 Technical: a uniform draw from the permutations of the tag vector that are not equal to it; the count Σ t_j is kept, so
    under a shift_line family the ideal reader's posterior is unchanged.

    Hand-derived: (1, 0, 0) → (0, 1, 0) or (0, 0, 1), never (1, 0, 0); (1, 1, 1) → (1, 1, 1).
    """
    t = np.asarray(tags)
    if t.size == 0 or t.min() == t.max():
        return t.copy()
    while True:
        s = rng.permutation(t)
        if (s != t).any():
            return s
