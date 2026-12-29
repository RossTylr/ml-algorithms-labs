"""shared.methods.subword — byte-pair encoding (BPE) from scratch (module 32, Clinical Language Models, 01 Tokenisation,
32.01.01): split notes into words, learn merges of adjacent symbols from how often each pair occurs, cut any word, seen
or not, into the pieces those merges build, count the pieces in each note, and measure how many letters two words'
pieces have in common.

Conventions. A word is a maximal run of lower-case letters and digits (`pretokenise`); punctuation and spaces only
separate words. A word starts as its characters, with the end-of-word marker `end` (default "_") joined to its last
character (Sennrich et al. 2016), so "low" is l · o · w_ and a piece ending in "_" can only close a word. A model is
the dict `bpe_fit` returns; its `merges` are in the order learnt, and the first k of them define the tokeniser with
vocabulary size len(alphabet) + k. Ties between pairs with the same count go to the pair first in (left, right) string
order, so a corpus fixes the merges exactly."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

__all__ = ["pretokenise", "word_frequencies", "bpe_fit", "bpe_encode", "bpe_tokenise", "piece_counts", "shared_letters"]


def pretokenise(text) -> list[str]:
    """Split a note into words before any merge is learnt: lower case, runs of letters and digits, punctuation dropped.

    🗣️ Plain: a note such as "72yo presents with chest pain, 7/10" becomes its words, "72yo", "presents", "with",
    "chest", "pain", "7", "10". Capitals are lowered and commas, full stops and slashes only mark where one word ends.
    Unlike a word list that keeps letters only, digits stay, so an age stays in the note.
    💻 Developer: re.findall("[a-z0-9]+", str(text).lower()); O(characters).
    🔬 Technical: the pre-tokenisation step of BPE (Sennrich et al. 2016; Radford et al. 2019 use a regex of the same
    kind): merges are learnt and applied within these words only, never across a space or punctuation mark.

    Hand-derived: pretokenise("72yo presents with Chest pain, 7/10.") → ['72yo', 'presents', 'with', 'chest', 'pain',
    '7', '10'].
    """
    return re.findall(r"[a-z0-9]+", str(text).lower())


def word_frequencies(texts) -> dict:
    """How many times each word occurs across the notes: what BPE learns from, since a note's word order plays no part.

    🗣️ Plain: a tally of every word in every note. BPE never needs the notes again, only this tally: a word written
    5,000 times pulls its letter pairs 5,000 times harder than a word written once.
    💻 Developer: Counter over pretokenise(t) for t in texts, returned as a dict sorted by word. O(characters).
    🔬 Technical: the multiset of pre-tokenised words {(w, f_w)}; BPE's pair counts are c(a, b) = Σ_w f_w · n_ab(w),
    with n_ab(w) the number of adjacent (a, b) in w's current symbols.

    Hand-derived: word_frequencies(["chest pain", "Chest, pain; pain"]) → {'chest': 2, 'pain': 3}.
    """
    c = Counter(w for t in texts for w in pretokenise(t))
    return dict(sorted(c.items()))


def _start(word: str, end: str) -> list[str]:
    return list(word[:-1]) + [word[-1] + end] if word else []


def _merge(syms: list[str], a: str, b: str) -> list[str]:
    out, i = [], 0
    while i < len(syms):
        if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
            out.append(a + b); i += 2
        else:
            out.append(syms[i]); i += 1
    return out


def bpe_fit(freq, n_merges: int | None = None, end: str = "_", ties: str = "first") -> dict:
    """Learn BPE merges: again and again, join the pair of adjacent symbols that occurs most often across the corpus.

    🗣️ Plain: start with every word spelt out letter by letter. Count, over all the notes, how often each pair of
    neighbouring letters occurs, "e" then "s" in "chest" and "presents", and glue the commonest pair into one new piece,
    "es". Count again and glue again. Each glue is a merge, and each adds one piece to the vocabulary, the list of
    pieces the tokeniser may use. After a few merges common endings are whole pieces; after enough, every word in the
    notes is one piece. When two pairs are equally common, the one first in alphabetical order is glued (or, with
    ties="last", the one last), so the same notes always give the same merges.
    💻 Developer: segs = {w: chars(w) with end on the last}; repeat n_merges times (or until no word has two symbols):
    counts = Σ_w f_w · pairs(segs[w]); best = max count, ties to the smallest (a, b) (ties="last": the largest);
    segs[w] = merge(segs[w], best).
    Returns {'merges', 'count' (pair count when merged), 'tied' (pairs sharing that count), 'alphabet', 'vocab'
    (alphabet + merged pieces, in order), 'segments' (each training word's pieces after the last merge), 'whole_at'
    (merges after which each word was one piece; 0 for one-letter words; absent if never), 'rank', 'end'}.
    O(K · Σ_w |w|) time over distinct words for K merges, O(Σ_w |w| + K) memory.
    🔬 Technical: greedy compression (Gage 1994) on the word multiset: merge k joins argmax_(a,b) c_k(a, b), and the total
    number of symbols Σ_w f_w |seg_k(w)| falls by exactly c_k(a, b) (by less only when a = b and a run of three or more a's
    occurs), never rises, and stops when every word is a single symbol; the result is fixed by the counts and the tie rule, not by an
    objective with a known optimum.

    Hand-derived: bpe_fit({"low": 5, "lower": 2, "newest": 6, "widest": 3}, 4) → merges (e, s), (es, t_), (l, o),
    (e, w) with counts 9, 9, 7, 6 and tied 2, 1, 1, 3 (e s and s t_ both occur 9 times; e s is first alphabetically);
    with ties="last", (s, t_), (e, st_), (l, o), (w, est_).
    """
    if ties not in ("first", "last"):
        raise ValueError("ties must be 'first' or 'last'")
    freq = {w: int(f) for w, f in freq.items() if w}
    segs = {w: _start(w, end) for w in freq}
    alphabet = sorted({s for sy in segs.values() for s in sy})
    merges, count, tied = [], [], []
    whole = {w: 0 for w, sy in segs.items() if len(sy) == 1}
    while n_merges is None or len(merges) < n_merges:
        pairs = Counter()
        for w, sy in segs.items():
            for a, b in zip(sy, sy[1:]):
                pairs[(a, b)] += freq[w]
        if not pairs:
            break
        top = max(pairs.values())
        best = (min if ties == "first" else max)(p for p, c in pairs.items() if c == top)
        merges.append(best); count.append(top); tied.append(sum(c == top for c in pairs.values()))
        for w, sy in segs.items():
            if len(sy) > 1 and best[0] in sy:
                segs[w] = _merge(sy, *best)
                if len(segs[w]) == 1:
                    whole[w] = len(merges)
    return {"merges": merges, "count": count, "tied": tied, "alphabet": alphabet,
            "vocab": alphabet + [a + b for a, b in merges], "segments": segs, "whole_at": whole,
            "rank": {p: i for i, p in enumerate(merges)}, "end": end}


def bpe_encode(word: str, model: dict, k: int | None = None) -> list[str]:
    """Cut one word, seen in training or not, into pieces using the first k merges learnt (all of them if k is None).

    🗣️ Plain: spell the word out letter by letter, then glue neighbours together using only glues the training notes
    taught, earliest-learnt first, until no taught glue applies. A word the notes used often comes out as one piece; a
    drug name never seen comes out as several pieces, each one a string the notes did contain. Nothing is ever refused:
    a letter the notes never used stays a piece of its own.
    💻 Developer: syms = chars(word) with end on the last; loop: among adjacent pairs, take the one with the lowest rank
    < k; if none, stop; merge every occurrence of it left to right (the rule of Radford et al. 2019's encoder). Gives
    each training word exactly its `segments` from bpe_fit. O(|w|²) per word.
    🔬 Technical: applying merges m_0, …, m_(k−1) in order to the word's symbols; a pair can only appear after the
    merges that built its two halves, so taking the lowest-ranked pair present is the same as replaying the merges in
    training order.

    Hand-derived: with the four merges above, bpe_encode("lowest", model) → ['lo', 'w', 'est_'] (e s, then es t_, then
    l o; "lo w" was never merged); with k = 1, ['l', 'o', 'w', 'es', 't_'].
    """
    k = len(model["merges"]) if k is None else min(int(k), len(model["merges"]))
    syms, rank = _start(word, model["end"]), model["rank"]
    while len(syms) > 1:
        r = min((rank.get(p, k) for p in zip(syms, syms[1:])), default=k)
        if r >= k:
            break
        syms = _merge(syms, *model["merges"][r])
    return syms


def bpe_tokenise(texts, model: dict, k: int | None = None) -> list[list[str]]:
    """Every note as its list of pieces: pretokenise, then bpe_encode each word with the first k merges.

    🗣️ Plain: the whole note, cut word by word into the pieces the tokeniser knows; the number of pieces is the
    note's length as a language model would read it.
    💻 Developer: [[p for w in pretokenise(t) for p in bpe_encode(w, model, k)] for t in texts], each distinct word
    encoded once (cached). O(characters) after the cache fills.
    🔬 Technical: the composition of pre-tokenisation and the merge map; the sequence length L(x) = Σ_w |seg_k(w)| is what
    a transformer's attention cost grows with, as L².

    Hand-derived: with the four merges above, bpe_tokenise(["low, lowest"], model) → [['lo', 'w_', 'lo', 'w', 'est_']].
    """
    cache, out = {}, []
    for t in texts:
        row = []
        for w in pretokenise(t):
            if w not in cache:
                cache[w] = bpe_encode(w, model, k)
            row.extend(cache[w])
        out.append(row)
    return out


def piece_counts(piece_lists, vocab) -> np.ndarray:
    """Bag of pieces: how many times each vocabulary piece occurs in each note, as a matrix a classifier can read.

    🗣️ Plain: a tally sheet with one column per piece, counting how often each note uses it. Order is thrown away. A
    piece that is not on the list is not counted.
    💻 Developer: X[i, j] = number of times vocab[j] occurs in piece_lists[i]; pieces outside vocab are ignored.
    Returns an int array, n × V; O(total pieces) time, O(n·V) memory (dense).
    🔬 Technical: x_ij = Σ_t 1[p_it = v_j]; a linear model on x gives each piece one weight, so a note's score is the
    sum of its pieces' weights, and a piece absent from every training note keeps weight 0 under a ridge penalty.

    Hand-derived: piece_counts([['lo', 'w_', 'lo'], ['est_', 'zz']], ['lo', 'w_', 'est_']) → [[2, 1, 0], [0, 0, 1]].
    """
    col = {p: j for j, p in enumerate(vocab)}
    X = np.zeros((len(piece_lists), len(col)), int)
    for i, row in enumerate(piece_lists):
        for p in row:
            j = col.get(p)
            if j is not None:
                X[i, j] += 1
    return X


def shared_letters(p, q, end: str = "_", min_letters: int = 1) -> int:
    """How many letters two words have inside pieces they share: the overlap a model reading pieces can see.

    🗣️ Plain: cut both words into pieces and put the pieces they have in common side by side; count the letters in
    those shared pieces. "Perindopril" and "ramipril" sharing the piece "pril_" share 4 letters. Single letters are
    shared by almost any two words, so min_letters=2 counts only pieces a merge built, two letters or more.
    💻 Developer: Σ over the multiset intersection Counter(p) & Counter(q) of count × letters(piece), for pieces with at
    least min_letters letters, where letters leaves out a final end marker. O(|p| + |q|).
    🔬 Technical: s(p, q) = Σ_v min(n_v(p), n_v(q)) · |v| · 1[|v| ≥ m], |v| without the end marker; symmetric, at most
    min(|w_p|, |w_q|) letters, and blind to order: what a bag-of-pieces model can tell about two words. Every piece of
    two or more letters is the product of a merge; m = 1 also counts the alphabet.

    Hand-derived: shared_letters(['lo', 'w', 'est_'], ['lo', 'w_']) → 2 (only 'lo'; 'w' and 'w_' differ);
    shared_letters(['a', 'a', 'b_'], ['a', 'b_']) → 2; with min_letters=2 → 0.
    """
    c = Counter(p) & Counter(q)
    size = lambda v: len(v) - (1 if v.endswith(end) else 0)
    return int(sum(n * size(v) for v, n in c.items() if size(v) >= min_letters))
