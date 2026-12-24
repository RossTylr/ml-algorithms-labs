"""shared.methods.attention — attention over the words of a note, from scratch in NumPy (module 17, RNNs & Sequences,
17.02.01): the additive score of Bahdanau, Cho and Bengio (2015) and the dot and general scores of Luong, Pham and
Manning (2015), on top of a bidirectional GRU (shared.methods.recurrent), with one output: a chance of yes or no.

Conventions. X is notes × steps of integer codes, 0 padding (on the left), 1..V a word. The encoder gives one state per
word, h_t = [forward GRU; backward GRU], D = 2·hidden numbers; the question ("query") put to every word is s = [last forward
state; last backward state]. A network is a dict: 'score' ('additive' | 'dot' | 'general', or without attention 'mean' | 'last'),
'dirs' (the two GRUs, as in recurrent), 'att' (the score's own weights), 'w' and 'b' of the output neuron, which reads the
context c only. In the 2015 translators the query is the decoder's state and there is one context per output word; here
there is one output, so one context per note.

Cost: n notes of T words, O(n·T·H²) for the GRUs and O(n·T·D·A) (additive), O(n·T·D) (dot) or O(n·(D² + T·D)) (general) for
the scores; memory O(n·T·D)."""
from __future__ import annotations

import re

import numpy as np

from .autoencoders import adam_step
from .recurrent import _back, _read, _sig, reverse_notes, rnn_init

__all__ = ["tokenise", "encode_words", "align", "attn_init", "attn_forward", "attn_predict", "attn_loss_grad", "attn_fit"]

SEED = 42
SCORES = ("additive", "dot", "general", "mean", "last")


def tokenise(note: str) -> list:
    """Cut a note into words, with commas and full stops as words of their own.

    🗣️ Plain: split the note where a reader would, and keep the punctuation as separate pieces.
    💻 Developer: re.findall of runs of letters, digits and '/', or a single ',' or '.'. Lower case. O(characters).
    🔬 Technical: a fixed rule-based tokeniser; every other character is dropped.

    Hand-derived: "76yo has cough, fever." → ['76yo', 'has', 'cough', ',', 'fever', '.'].
    """
    return re.findall(r"[a-z0-9/]+|[.,]", note.lower())


def encode_words(notes, vocab=None):
    """Turn notes into rows of whole numbers, one per word, all rows ending at the same place.

    🗣️ Plain: each different word gets its own number; short notes are filled out with blanks at the front.
    💻 Developer: notes are strings (cut by tokenise) or lists of words; vocab = sorted distinct words unless given; code =
    1 + position; a word outside a given vocab raises. Returns (X (n, longest) int, vocab list). O(total words).
    🔬 Technical: one-hot indices into the rows of the GRU's input matrix; left padding as in recurrent.encode_chars.

    Hand-derived: ["b a", "b"] → vocab ['a', 'b'], X = [[2, 1], [0, 2]].
    """
    words = [tokenise(n) if isinstance(n, str) else list(n) for n in notes]
    vocab = sorted({w for ws in words for w in ws}) if vocab is None else list(vocab)
    code = {w: i + 1 for i, w in enumerate(vocab)}
    X = np.zeros((len(words), max(map(len, words))), dtype=np.int64)
    for i, ws in enumerate(words):
        if set(ws) - set(code):
            raise ValueError(f"words outside the vocabulary: {sorted(set(ws) - set(code))}")
        X[i, X.shape[1] - len(ws):] = [code[w] for w in ws]
    return X, vocab


def align(s, H, score: str = "dot", att: dict | None = None, mask=None) -> dict:
    """Score every word's state against one question, turn the scores into shares, and average the states by share.

    🗣️ Plain: hold the question up to each word in turn and mark how well they match. Turn the marks into shares that add
    up to 1. Mix the words' memories in those shares: that mixture, the context, is what the decision is made from.
    💻 Developer: s (n, D), H (n, T, D), mask (n, T) True on real words. e = H·s (dot); H·(s M) (general, att['M'] D × D);
    tanh(s A + H B)·v (additive, att['A'], ['B'] D × k, ['v'] k); 0 (mean). α = softmax over the masked-in words; c = Σ α_t H_t.
    Returns {'e', 'alpha' (n, T), 'c' (n, D), 'u' (additive: the tanh layer, else None)}.
    🔬 Technical: e_t = sᵀh_t, sᵀMh_t or vᵀtanh(Aᵀs + Bᵀh_t); α_t = exp e_t / Σ_j exp e_j; c = Σ_t α_t h_t, a point in the
    convex hull of the states. Luong's 'concat' vᵀtanh(W[s; h_t]) is the additive score with A and B stacked in W.

    Hand-derived: s = (1, 0), states (0, 1), (ln 3, 0): dot scores 0, ln 3 = 1.098612, so α = ¼, ¾ and c = (0.823959, 0.25).
    General with M = 2·I doubles the scores: α = 1/10, 9/10. Additive with A = B = I, v = (1, 1): tanh(1) + tanh(1) = 1.523188
    and tanh(1 + 1.098612) + 0 = 0.970374, so α = 0.634798, 0.365202.
    """
    s, H = np.asarray(s), np.asarray(H)
    u = None
    if score == "dot":
        e = np.einsum("ntd,nd->nt", H, s)
    elif score == "general":
        e = np.einsum("ntd,nd->nt", H, s @ att["M"])
    elif score == "additive":
        u = np.tanh((s @ att["A"])[:, None] + H @ att["B"])
        e = u @ att["v"]
    elif score == "mean":
        e = np.zeros(H.shape[:2], H.dtype)
    else:
        raise ValueError(f"unknown score {score!r}")
    q = e if mask is None else np.where(mask, e, -np.inf)
    a = np.exp(q - q.max(1, keepdims=True))
    a /= a.sum(1, keepdims=True)
    return {"e": e, "alpha": a, "c": np.einsum("nt,ntd->nd", a, H), "u": u}


def attn_init(vocab: int, hidden: int = 16, score: str = "additive", k: int = 16, keep_bias: float = 1.0, seed: int = SEED,
              dtype=float) -> dict:
    """A fresh reader with attention, before any learning.

    🗣️ Plain: two small readers, one for each direction, a rule for marking words against the question, and one output;
    all start from small random numbers.
    💻 Developer: the GRUs are recurrent.rnn_init(vocab, hidden, 'gru', 'both'); A, B ~ U(±√(6/(D + k))), v ~ U(±√(6/(k + 1))),
    M ~ U(±√(3/D)); D = 2·hidden. Same seed, same GRUs and output weights whatever the score.
    🔬 Technical: Glorot-uniform starts. 'dot' and 'mean' have no weights of their own.

    Hand-derived: vocab 5, hidden 2: each GRU 6·6 + 2·6 + 6 = 54 numbers, two 108, output 4 + 1 = 5; additive with k = 3 adds
    4·3 + 4·3 + 3 = 27, general 16, dot 0: totals 140, 129, 113.
    """
    if score not in SCORES:
        raise ValueError(f"unknown score {score!r}")
    net = rnn_init(vocab, hidden, "gru", "both", keep_bias=keep_bias, seed=seed, dtype=dtype)
    rng, D = np.random.default_rng(seed + 1), 2 * hidden
    u = lambda lim, *shape: rng.uniform(-lim, lim, shape).astype(dtype)
    att = {"additive": lambda: {"A": u(np.sqrt(6 / (D + k)), D, k), "B": u(np.sqrt(6 / (D + k)), D, k), "v": u(np.sqrt(6 / (k + 1)), k)},
           "general": lambda: {"M": u(np.sqrt(3 / D), D, D)}}.get(score, dict)()
    return dict(net, score=score, att=att)


def attn_forward(net, X, alpha=None) -> dict:
    """Read each note both ways, share out the attention over its words, and give the chance of yes.

    🗣️ Plain: read the note forwards and backwards, so that each word has a memory of what stands around it; mark every
    word against the question; mix the memories in proportion; decide from the mixture. Handing in shares of your own
    replaces the network's, to see whether the decision depends on them.
    💻 Developer: h_t = [forward GRU at t; backward GRU at t], s = [both last states], align(s, H, …), z = c·w + b. 'last' skips
    attention: c = s, alpha nan. alpha (n, T), 0 on padding, overrides the shares. Returns {'z', 'p', 'alpha', 'c', 's', 'H', 'e', 'u', 'cache'}.
    🔬 Technical: logit p = wᵀ Σ_t α_t h_t + b = b + Σ_t α_t (wᵀh_t): for fixed α the logit is additive over positions, but h_t
    depends on every word of the note, so a position's term is not one word's contribution.

    Hand-derived: with every GRU weight 0 every state is 0, so attention is uniform and z = b. With 'mean' and any weights, z
    equals the average of H·w plus b.
    """
    X = np.asarray(X)
    mask = X > 0
    runs = [_read("gru", P, V) for P, V in zip(net["dirs"], (X, reverse_notes(X)))]
    F, B = (np.stack([st[3] for st in r], 1) for r in runs)
    H = np.concatenate([F, _flip(X, B)], 2)
    s = np.concatenate([F[:, -1], B[:, -1]], 1)
    if net["score"] == "last":
        out = {"e": None, "alpha": np.full(X.shape, np.nan), "c": s, "u": None}
    else:
        out = align(s, H, net["score"], net["att"], mask)
        if alpha is not None:
            out["alpha"] = np.asarray(alpha, H.dtype)
            out["c"] = np.einsum("nt,ntd->nd", out["alpha"], H)
    z = out["c"] @ net["w"] + net["b"][0]
    return {"z": z, "p": _sig(z), "s": s, "H": H, "cache": runs, **out}


def _flip(X, A):
    """Put per-step arrays of the reversed reading back in the note's own order (and the other way)."""
    T, L, t = X.shape[1], (X > 0).sum(1)[:, None], np.arange(X.shape[1])[None]
    return np.take_along_axis(A, np.where(t >= T - L, 2 * T - 1 - L - t, t)[:, :, None], axis=1)


def attn_predict(net, X, batch: int = 1000):
    """The score of each note and the share of attention on each of its words.

    🗣️ Plain: read the notes in batches and hand back the scores and the attention maps.
    💻 Developer: (logits (n,), alpha (n, T)) as float64, in chunks of `batch`; alpha is 0 on padding, nan for 'last'.
    🔬 Technical: attn_forward without its cache.

    Hand-derived: equal to attn_forward's 'z' and 'alpha' whatever the batch; each row of alpha adds up to 1.
    """
    out = [attn_forward(net, X[i:i + batch]) for i in range(0, len(X), batch)]
    return np.concatenate([o["z"] for o in out]).astype(float), np.concatenate([o["alpha"] for o in out]).astype(float)


def attn_loss_grad(net, X, y) -> dict:
    """The log loss on a batch of notes and its slope for every weight.

    🗣️ Plain: compare the chances with the true answers and pass the blame back: first to the mixture, then to the shares and
    the words' memories, then through both readers. A word with a small share is told little about the mistake.
    💻 Developer: δ = (p − y)/n; dc = δw; dα_t = h_t·dc; de = α ⊙ (dα − Σα dα); dH = α dc + the score's own part; ds likewise;
    then recurrent._back per direction with dH added at every step and ds at the last. Returns {'loss', 'p', 'grads'} with grads
    in _params order. About twice the forward cost.
    🔬 Technical: ∂c/∂h_t = α_t I + Σ_j h_j (∂α_j/∂h_t)ᵀ, ∂α_j/∂e_t = α_j(1[j = t] − α_t).

    Hand-derived: with all GRU weights 0 and b = 0, p = ½ for every note: loss ln 2 = 0.693147 and db = mean(½ − y). Every slope
    agrees with numerical differentiation for every score.
    """
    X, y = np.asarray(X), np.asarray(y, float)
    f, w, att, h = attn_forward(net, X), net["w"], net["att"], net["dirs"][0]["U"].shape[0]
    H, s, a, sc = f["H"], f["s"], f["alpha"], net["score"]
    loss = float(np.mean(np.logaddexp(0, f["z"]) - y * f["z"]))
    d = ((f["p"] - y) / len(y)).astype(H.dtype)
    dc, dH, ds, g_att = d[:, None] * w, np.zeros_like(H), np.zeros_like(s), []
    if sc == "last":
        ds = dc
    else:
        dH = a[:, :, None] * dc[:, None]
        da = np.einsum("ntd,nd->nt", H, dc)
        de = a * (da - (a * da).sum(1, keepdims=True))
        eH = np.einsum("nt,ntd->nd", de, H)
        if sc == "dot":
            dH += de[:, :, None] * s[:, None]; ds = eH
        elif sc == "general":
            dH += de[:, :, None] * (s @ att["M"])[:, None]; ds = eH @ att["M"].T
            g_att = [s.T @ eH]
        elif sc == "additive":
            du = de[:, :, None] * (1 - f["u"] ** 2) * att["v"]
            dH += du @ att["B"].T; ds = du.sum(1) @ att["A"].T
            g_att = [s.T @ du.sum(1), np.einsum("ntd,ntk->dk", H, du), np.einsum("nt,ntk->k", de, f["u"])]
    grads = []
    for j, (P, V, r) in enumerate(zip(net["dirs"], (X, reverse_notes(X)), f["cache"])):
        part = dH[:, :, j * h:(j + 1) * h]
        G = _back("gru", P, V, r, ds[:, j * h:(j + 1) * h], inject=_flip(X, part) if j else part)
        grads += [G["W"], G["U"], G["b"]]
    return {"loss": loss, "p": f["p"], "grads": grads + g_att + [f["c"].T @ d, np.array([d.sum()], H.dtype)]}


def _params(net):
    return [P[k] for P in net["dirs"] for k in ("W", "U", "b")] + [net["att"][k] for k in ("M", "A", "B", "v") if k in net["att"]] + [net["w"], net["b"]]


def _copy(net):
    return dict(net, dirs=[{k: v.copy() for k, v in P.items()} for P in net["dirs"]],
                att={k: v.copy() for k, v in net["att"].items()}, w=net["w"].copy(), b=net["b"].copy())


def attn_fit(X, y, X_val, y_val, hidden: int = 16, score: str = "additive", k: int = 16, epochs: int = 15, batch: int = 64,
             lr: float = 0.003, clip: float = 1.0, keep_bias: float = 1.0, vocab: int | None = None, seed: int = SEED, dtype=np.float32) -> dict:
    """Train the reader and its attention together, keeping the epoch that did best on held-back notes.

    🗣️ Plain: show the network labelled notes a handful at a time and nudge every rule to shrink its mistakes. Nobody tells
    it which words matter: the shares are whatever helped the decisions. The version kept made the smallest mistakes on
    notes held back for checking.
    💻 Developer: attn_init(vocab or the largest code, …, seed); per epoch a permutation from default_rng(seed); per batch
    attn_loss_grad, slopes shortened to norm ≤ clip, adam_step(lr). Returns {'net' (lowest validation loss, epoch 0 included),
    'loss' (epochs,), 'val' (epochs + 1,), 'best'}. O(epochs·n·T·H²).
    🔬 Technical: minimises the mean log loss of the labels only; no term constrains α. Not convex: different seeds reach
    different networks. The kept epoch is chosen on X_val, so its loss there is optimistic.

    Hand-derived: epochs = 0 returns the start with best 0. On notes of 6 random words whose label is "word 1 appears", every
    attention score reaches validation loss below 0.1 within 40 epochs.
    """
    X, y, X_val, y_val = np.asarray(X), np.asarray(y, float), np.asarray(X_val), np.asarray(y_val, float)
    net = attn_init(vocab or int(max(X.max(), X_val.max())), hidden, score, k, keep_bias, seed, dtype)
    rng, params, state = np.random.default_rng(seed), _params(net), {}

    def held():
        z = attn_predict(net, X_val)[0]
        return float(np.mean(np.logaddexp(0, z) - y_val * z))
    val, loss, best, kept = [held()], [], 0, _copy(net)
    for epoch in range(1, epochs + 1):
        order, ls = rng.permutation(len(X)), []
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            Xb = X[idx]
            g = attn_loss_grad(net, Xb[:, (Xb > 0).any(0).argmax():], y[idx])
            size = float(np.sqrt(sum((a ** 2).sum() for a in g["grads"])))
            adam_step(params, [a * min(1.0, clip / (size + 1e-12)) for a in g["grads"]], state, lr)
            ls.append(g["loss"])
        loss.append(np.mean(ls)); val.append(held())
        if val[-1] < val[best]:
            best, kept = epoch, _copy(net)
    return {"net": kept, "loss": np.array(loss), "val": np.array(val), "best": best}
