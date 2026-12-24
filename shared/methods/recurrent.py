"""shared.methods.recurrent — recurrent networks over characters, from scratch in NumPy (module 17, RNNs & Sequences,
17.01.01): the plain recurrent network (Elman 1990), the LSTM without a forget gate (Hochreiter and Schmidhuber 1997) and
with one (Gers et al. 2000), and the GRU (Cho et al. 2014), read left to right, right to left or both ways, trained by
back-propagation through time, with the size of the slope that reaches each step.

Conventions. X is notes × steps of integer codes: 0 is padding, 1..V a character. Notes are padded on the LEFT, so every
note ends at the last step and the state stays 0 until its first character. A network is a dict: 'cell'
('rnn' | 'lstm' | 'lstm97' | 'gru'), 'read' ('forward' | 'backward' | 'both'), 'dirs' (one dict of W (V + 1, G·H),
U (H, G·H), b (G·H,) per reading direction), 'w' and 'b' of the output neuron, which reads the state after the last step.
G blocks of columns: rnn 1 (candidate); lstm 4 (forget, input, output, candidate); lstm97 3 (input, output, candidate);
gru 3 (keep, reset, candidate).

Cost: n notes of T characters take O(n·T·H·(G·H)) time forward, about three times that with the backward pass, and
O(n·T·G·H) memory, because every step's state is kept for the backward pass."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .autoencoders import adam_step

__all__ = ["encode_chars", "reverse_notes", "rnn_init", "rnn_forward", "rnn_predict_logit", "rnn_loss_grad",
           "state_slopes", "rnn_fit"]

SEED = 42
BLOCKS = {"rnn": 1, "lstm": 4, "lstm97": 3, "gru": 3}


def _sig(a):
    e = np.negative(a)                                       # 1 / (1 + exp(-a)), a held to ±60, without temporary arrays
    np.minimum(e, 60, out=e); np.maximum(e, -60, out=e)
    np.exp(e, out=e); e += 1
    return np.divide(1, e, out=e)


def encode_chars(notes, alphabet: str | None = None):
    """Turn notes into rows of whole numbers, one per character, all rows ending at the same place.

    🗣️ Plain: a network cannot read letters, so each character gets a number, like a radio call sign. Short notes are
    filled out with blanks at the front, so that every note finishes at the same moment.
    💻 Developer: alphabet = sorted set of characters unless given; code = 1 + position; unknown characters raise.
    Returns (X (n, longest) int, alphabet). O(total characters).
    🔬 Technical: left padding makes h_T the state after the last real character for every note, so one read-out
    position serves notes of all lengths; the padding steps keep h = 0.

    Hand-derived: ["ab", "b"] → alphabet "ab", X = [[1, 2], [0, 2]].
    """
    notes = list(notes)
    alphabet = "".join(sorted(set("".join(notes)))) if alphabet is None else alphabet
    code = {ch: i + 1 for i, ch in enumerate(alphabet)}
    X = np.zeros((len(notes), max(map(len, notes))), dtype=np.int64)
    for i, s in enumerate(notes):
        if set(s) - set(alphabet):
            raise ValueError(f"characters outside the alphabet: {sorted(set(s) - set(alphabet))}")
        X[i, X.shape[1] - len(s):] = [code[ch] for ch in s]
    return X, alphabet


def reverse_notes(X) -> np.ndarray:
    """Spell every note backwards, still padded at the front.

    🗣️ Plain: the same note read from its last character to its first, with the blanks left where they were.
    💻 Developer: for a note of length L in T columns, column t ≥ T − L takes column 2T − 1 − L − t. Returns a copy. O(n·T).
    🔬 Technical: a backward reader is a forward reader of the reversed string, so one recursion serves both directions.

    Hand-derived: [[0, 1, 2, 3]] → [[0, 3, 2, 1]]; applying it twice gives the original.
    """
    X = np.asarray(X)
    T, L, t = X.shape[1], (X > 0).sum(1)[:, None], np.arange(X.shape[1])[None]
    return np.take_along_axis(X, np.where(t >= X.shape[1] - L, 2 * T - 1 - L - t, t), axis=1)


def rnn_init(vocab: int, hidden: int, cell: str = "rnn", read: str = "forward", scale: float = 1.0,
             keep_bias: float = 1.0, seed: int = SEED, dtype=float) -> dict:
    """A fresh recurrent network of the chosen kind, before any learning.

    🗣️ Plain: set up the reader's memory (`hidden` numbers) and random rules for changing it. `scale` sets how strongly
    the old memory feeds the new one; `keep_bias` starts an LSTM's or GRU's keep gate more or less open, so that it
    begins by remembering.
    💻 Developer: per direction W ~ U(±√(6/(vocab + hidden))), each hidden × hidden block of U a random orthogonal matrix
    × scale, b = 0 (the keep block, lstm's f and gru's z, = keep_bias); w ~ U(±√(6/(D·hidden + 1))), b = 0, D directions. default_rng(seed).
    🔬 Technical: an orthogonal U has every singular value equal to scale, so ‖∂h_T/∂h_t‖ ≤ scale^(T − t) for the tanh RNN
    (Pascanu et al. 2013). A gate with zero input starts at σ(keep_bias): 0.50, 0.73, 0.95, 0.99 for 0, 1, 3, 5.
    Jozefowicz et al. (2015) advise 1 for the LSTM.

    Hand-derived: vocab 5, hidden 3: an RNN has 6·3 + 3·3 + 3 = 30 numbers per direction plus 4 at the output = 34; an
    LSTM 4·30 + 4 = 124, lstm97 and the GRU 94, an RNN read both ways 67. UᵀU = scale²·I for the RNN. (Row 0 of W, the
    padding's, is counted but never used.)
    """
    rng, G = np.random.default_rng(seed), BLOCKS[cell]
    dirs = []
    for _ in range(2 if read == "both" else 1):
        lim = np.sqrt(6 / (vocab + hidden))
        U = np.concatenate([np.linalg.qr(rng.normal(size=(hidden, hidden)))[0] * scale for _ in range(G)], axis=1)
        b = np.zeros(G * hidden)
        if cell in ("lstm", "gru"):
            b[:hidden] = keep_bias
        dirs.append({"W": rng.uniform(-lim, lim, (vocab + 1, G * hidden)).astype(dtype), "U": U.astype(dtype), "b": b.astype(dtype)})
    D = len(dirs) * hidden
    return {"cell": cell, "read": read, "dirs": dirs, "w": (rng.uniform(-1, 1, D) * np.sqrt(6 / (D + 1))).astype(dtype),
            "b": np.zeros(1, dtype)}


def _read(cell, P, X):
    """One direction, left to right. A step no note pads skips its mask. Lists over steps: states h and c, gate values, and what the backward pass needs."""
    W, U, b = P["W"], P["U"], P["b"]
    n, T, H = len(X), X.shape[1], U.shape[0]
    h, c = np.zeros((n, H), W.dtype), np.zeros((n, H), W.dtype)
    out, full = [], (X > 0).all(0)
    for t in range(T):
        m, h0, c0 = None if full[t] else (X[:, t] > 0)[:, None].astype(W.dtype), h, c
        if cell == "gru":
            a = W[X[:, t]] + b
            zr = _sig(a[:, :2 * H] + h0 @ U[:, :2 * H])
            z, r = zr[:, :H], zr[:, H:]
            g = np.tanh(a[:, 2 * H:] + (r * h0) @ U[:, 2 * H:])
            h = z * h0 + (1 - z) * g
            gates = (z, r, g)
        else:
            a = W[X[:, t]] + h0 @ U + b
            if cell == "rnn":
                h = np.tanh(a)
                gates = ()
            else:
                s = _sig(a[:, :-H])
                f, i, o = (s[:, :H], s[:, H:2 * H], s[:, 2 * H:]) if cell == "lstm" else (None, s[:, :H], s[:, H:])
                g = np.tanh(a[:, -H:])
                c = (c0 if f is None else f * c0) + i * g
                c = c if m is None else m * c
                th = np.tanh(c)
                h = o * th
                gates = (f, i, o, g, th)
        h = h if m is None else m * h
        out.append((m, h0, c0, h, c, gates))
    return out


def _views(net, X):
    X = np.asarray(X)
    return [reverse_notes(X) if d else X for d in {"forward": (0,), "backward": (1,), "both": (0, 1)}[net["read"]]]


def rnn_forward(net, X) -> dict:
    """Read each note one character at a time and give its score, with the memory and the gates after every character.

    🗣️ Plain: the reader keeps a small memory. At each character it makes a new memory out of the character and the old
    one. A plain network rewrites all of it every time. An LSTM or GRU has gates, numbers between 0 (shut) and 1 (open),
    that decide how much of the old memory to keep and how much of the new character to let in. The score comes from the
    memory after the last character.
    💻 Developer: per step, h₀ and c₀ the previous state, σ the sigmoid, x the character's row of W:
      rnn    h = tanh(x + h₀U + b)
      lstm   f, i, o = σ(…), g = tanh(…); c = f·c₀ + i·g; h = o·tanh(c)      (lstm97: f = 1)
      gru    z, r = σ(…), g = tanh(x_g + (r·h₀)U_g + b_g); h = z·h₀ + (1 − z)·g
    Returns {'z' (n,) logit, 'p', 'h' [(n, T, H) per direction], 'gates' [{name: (n, T, H)} per direction], 'cache'}.
    'gates' names: 'keep' (f or z), 'input', 'output', 'reset', as the cell has them. A backward reader's step t is the
    t-th column of reverse_notes(X).
    🔬 Technical: h_t = F(h_{t−1}, x_t; θ) with θ shared by every step; logit = wᵀ[h_T^→ ; h_T^←] + b. The GRU's z is Cho
    et al.'s (2014) update gate, 1 = keep.

    Hand-derived: one unit, W(a) = 1, U = 0.5, b = 0, w = 1, the note "aaa": h = tanh 1 = 0.761594, tanh 1.380797 =
    0.881130 and tanh 1.440565 = 0.893811, which is the logit. An lstm with every weight 0 but W_g(a) = 1, keep bias
    0: f = i = o = ½, g = 0.761594, so c = 0.380797 then 0.571196 and h = ½·tanh 0.571196 = 0.258118. The gru likewise:
    h = 0.380797, 0.571196.
    """
    runs = [_read(net["cell"], P, V) for P, V in zip(net["dirs"], _views(net, X))]
    z = np.concatenate([r[-1][3] for r in runs], axis=1) @ net["w"] + net["b"][0]
    names = {"rnn": (), "lstm": ("keep", "input", "output"), "lstm97": (None, "input", "output"), "gru": ("keep", "reset")}[net["cell"]]
    gates = [{nm: np.stack([s[5][j] for s in r], 1) for j, nm in enumerate(names) if nm} for r in runs]
    return {"z": z, "p": _sig(z), "h": [np.stack([s[3] for s in r], 1) for r in runs], "gates": gates, "cache": runs}


def rnn_predict_logit(net, X, batch: int = 1000, prefixes: bool = False) -> np.ndarray:
    """The network's score for each note, or its score after every character so far.

    🗣️ Plain: read each note and give the score; or, with prefixes, stop after every character and ask what the score
    would be if the note ended there.
    💻 Developer: logits (n,), in chunks of `batch`; prefixes=True → (n, T), nan on padding, for a network that reads
    forward only (one pass gives them all); otherwise raises. Memory that of one chunk.
    🔬 Technical: wᵀh_t + b. The network is trained on h_T only, so a prefix score is an extrapolation, not a trained
    risk. A bidirectional network has no prefix score from one pass: its backward half starts at the end of the note.

    Hand-derived: the RNN of rnn_forward gives "aaa" 0.893811, and prefixes [0.761594, 0.881130, 0.893811].
    """
    X = np.asarray(X)
    if prefixes and net["read"] != "forward":
        raise ValueError("a score after every character needs a network that reads forward only")
    out = []
    for i in range(0, len(X), batch):
        runs = [_read(net["cell"], P, V) for P, V in zip(net["dirs"], _views(net, X[i:i + batch]))]
        if prefixes:
            z = np.stack([s[3] @ net["w"] for s in runs[0]], 1) + net["b"][0]
            out.append(np.where(X[i:i + batch] > 0, z, np.nan))
        else:
            out.append(np.concatenate([r[-1][3] for r in runs], axis=1) @ net["w"] + net["b"][0])
    return np.concatenate(out)


def _back(cell, P, X, run, dh, slopes=False, inject=None):
    """Back-propagation through time for one direction, from dh at the last step. Returns the grads or, with slopes=True, the slope
    at each state. inject (n, T, H), for a read-out that uses every state (shared.methods.attention), is added to dh at each step."""
    W, U = P["W"], P["U"]
    H, T = U.shape[0], len(run)
    dc, das, h0s, seen = np.zeros_like(dh), [None] * T, [None] * T, np.zeros((len(dh), T)) if slopes else None
    rh0 = [None] * T
    for t in reversed(range(T)):
        m, h0, c0, h, c, gates = run[t]
        if inject is not None:
            dh = dh + inject[:, t]
        if slopes:
            seen[:, t] = np.sqrt((dh ** 2).sum(1) + (dc ** 2).sum(1))
        if m is not None:
            dh, dc = dh * m, dc * m
        if cell == "rnn":
            da = dh * (1 - h * h)
            dh = da @ U.T
        elif cell == "gru":
            z, r, g = gates
            dz, dg = dh * (h0 - g) * z * (1 - z), dh * (1 - z) * (1 - g * g)
            back = dg @ U[:, 2 * H:].T
            dr = back * h0 * r * (1 - r)
            da = np.concatenate([dz, dr, dg], 1)
            dh = dh * z + da[:, :2 * H] @ U[:, :2 * H].T + back * r
            rh0[t] = r * h0
        else:
            f, i, o, g, th = gates
            dct = dc + dh * o * (1 - th * th)
            parts = [dct * g * i * (1 - i), dh * th * o * (1 - o), dct * i * (1 - g * g)]
            if f is not None:
                parts.insert(0, dct * c0 * f * (1 - f))
            da = np.concatenate(parts, 1)
            dh, dc = da @ U.T, dct if f is None else dct * f
        das[t], h0s[t] = da, h0
    if slopes:
        return seen
    A, H0 = np.concatenate(das), np.concatenate(h0s)
    codes = np.asarray(X).T.ravel()
    onehot = sparse.csr_matrix((np.ones(len(codes), W.dtype), codes, np.arange(len(codes) + 1)), shape=(len(codes), len(W)))
    dU = H0.T @ A
    if cell == "gru":
        dU[:, 2 * H:] = np.concatenate(rh0).T @ A[:, 2 * H:]
    real = (codes > 0)[:, None]
    return {"W": onehot.T @ (A * real), "U": dU, "b": (A * real).sum(0)}


def rnn_loss_grad(net, X, y) -> dict:
    """The log loss on a batch of notes and its slope for every weight, by back-propagation through time.

    🗣️ Plain: score the chances against the true answers, then pass the blame backwards through the note, from the last
    character to the first. Each step hands on part of the blame and keeps a share for the rules it used; the rules are
    the same at every step, so the shares are added up.
    💻 Developer: δ = (p − y)/n; dw = hᵀδ, db = Σδ; then per direction from dh_T = δ·w, step by step back to the first
    character, using the states kept by rnn_forward. Returns {'loss', 'p', 'grads' [per direction {'W', 'U', 'b'}], 'dw',
    'db'}. About twice the forward cost.
    🔬 Technical: L = −(1/n) Σ [y log p + (1 − y) log(1 − p)]; ∂L/∂θ = Σ_t (∂L/∂s_t)(∂s_t/∂θ), s_t = h_t (or (h_t, c_t)),
    ∂L/∂s_t = ∂L/∂s_T ∏_{k>t} ∂s_k/∂s_{k−1} (Werbos 1990).

    Hand-derived: the RNN of rnn_forward on "aaa" with y = 1: p = σ(0.893811) = 0.709676, loss 0.342947, δ = −0.290324, db =
    δ, dw = 0.893811·δ = −0.259495. dW(a): the blame at each step's total is δ(1 − h₃²) = −0.058384, then ×0.5(1 − h₂²):
    −0.006528, then ×0.5(1 − h₁²): −0.001371; they add to −0.066283.
    """
    y = np.asarray(y, float)
    views = _views(net, X)
    runs = [_read(net["cell"], P, V) for P, V in zip(net["dirs"], views)]
    hT = np.concatenate([r[-1][3] for r in runs], axis=1)
    z = hT @ net["w"] + net["b"][0]
    p = _sig(z)
    loss = float(np.mean(np.logaddexp(0, z) - y * z))
    d = ((p - y) / len(y)).astype(hT.dtype)
    H = net["dirs"][0]["U"].shape[0]
    grads = [_back(net["cell"], P, V, r, d[:, None] * net["w"][None, k * H:(k + 1) * H])
             for k, (P, V, r) in enumerate(zip(net["dirs"], views, runs))]
    return {"loss": loss, "p": p, "grads": grads, "dw": hT.T @ d, "db": np.array([d.sum()], hT.dtype)}


def state_slopes(net, X) -> list:
    """How much a small change to the memory after each character would still change the final score.

    🗣️ Plain: nudge the reader's memory just after the first character and see how far the final score moves; do the same
    after every character. Where the answer is almost nothing, the note's outcome cannot teach the network anything about
    what it read up to there.
    💻 Developer: the backward pass of rnn_loss_grad started from dh_T = w (the logit, not the loss). Returns one (n, T)
    array per direction, nan on padding: ‖∂logit/∂s_t‖₂, s_t everything the cell hands to its next step. O(as rnn_loss_grad).
    🔬 Technical: s_t = h_t for rnn and gru, (h_t, c_t) for lstm and lstm97, with h_t and c_t varied separately. For the
    tanh RNN ∂h_T/∂h_t = ∏ diag(1 − h_k²)Uᵀ, bounded by ‖U‖^(T − t); for lstm the c → c path alone contributes ∏ f_k, and
    for lstm97 exactly 1. Divide by the last column to compare cells, whose output weights differ.

    Hand-derived: the RNN of rnn_forward on "aaa": 1 after the third character, 0.5(1 − h₃²) = 0.100551 after the second, ×
    0.5(1 − h₂²) = 0.011242 after the first.
    """
    out, H = [], net["dirs"][0]["U"].shape[0]
    for k, (P, V) in enumerate(zip(net["dirs"], _views(net, X))):
        dh = np.broadcast_to(net["w"][k * H:(k + 1) * H], (len(V), H)).copy()
        seen = _back(net["cell"], P, V, _read(net["cell"], P, V), dh, slopes=True)
        out.append(np.where(V > 0, seen, np.nan))
    return out


def _params(net):
    return [P[k] for P in net["dirs"] for k in ("W", "U", "b")] + [net["w"], net["b"]]


def _copy(net):
    return dict(net, dirs=[{k: v.copy() for k, v in P.items()} for P in net["dirs"]], w=net["w"].copy(), b=net["b"].copy())


def rnn_fit(X, y, X_val, y_val, hidden: int = 32, cell: str = "lstm", read: str = "forward", epochs: int = 20,
            batch: int = 64, lr: float = 0.003, clip: float = 1.0, scale: float = 1.0, keep_bias: float = 1.0,
            seed: int = SEED, dtype=np.float32, snapshots=()) -> dict:
    """Train a recurrent network by mini-batches with Adam, keeping the epoch that did best on held-back notes.

    🗣️ Plain: show the network a handful of labelled notes at a time, nudge every rule to shrink its mistakes, and go
    through all the notes again and again (each pass is an *epoch*). If the slope is suddenly huge, shorten the step
    (*clipping*). The network kept is the one that made the smallest mistakes on notes held back for checking.
    💻 Developer: net = rnn_init(X.max(), …, seed); per epoch a permutation from default_rng(seed); per batch, columns that
    are padding for all of it are dropped, g = rnn_loss_grad, all slopes × min(1, clip/‖g‖), adam_step(lr). Returns
    {'net' (lowest validation loss, epoch 0 included), 'last', 'loss' (epochs,) mean batch loss, 'val' (epochs + 1,),
    'best', 'norm' (epochs,) median ‖g‖ before clipping, 'at' {e: the net a run of e epochs would keep, e in snapshots}}. O(epochs·n·T·G·H²).
    🔬 Technical: norm clipping (Pascanu et al. 2013) bounds exploding slopes and leaves the direction; it does nothing for
    vanishing ones. Not convex; no convergence guarantee. The kept epoch is chosen on X_val, so its loss there is optimistic.

    Hand-derived: epochs = 0 returns the starting network with best 0 and one validation loss. On notes of 6 random
    letters whose label is "the first is an a", every cell reaches validation loss below 0.1 within 60 epochs. A run of 4
    epochs with snapshots=(2,) holds, at 2, exactly the network a run of 2 epochs returns.
    """
    X, y, X_val, y_val = np.asarray(X), np.asarray(y, float), np.asarray(X_val), np.asarray(y_val, float)
    net = rnn_init(int(max(X.max(), X_val.max())), hidden, cell, read, scale, keep_bias, seed, dtype)
    rng, params, state = np.random.default_rng(seed), _params(net), {}

    def held():
        z = rnn_predict_logit(net, X_val).astype(float)
        return float(np.mean(np.logaddexp(0, z) - y_val * z))
    val, loss, norm, best, kept, at = [held()], [], [], 0, _copy(net), {}
    for epoch in range(1, epochs + 1):
        order, ls, gs = rng.permutation(len(X)), [], []
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            Xb = X[idx]
            g = rnn_loss_grad(net, Xb[:, (Xb > 0).any(0).argmax():], y[idx])
            grads = [G[k] for G in g["grads"] for k in ("W", "U", "b")] + [g["dw"], g["db"]]
            size = float(np.sqrt(sum((a ** 2).sum() for a in grads)))
            adam_step(params, [a * min(1.0, clip / (size + 1e-12)) for a in grads], state, lr)
            ls.append(g["loss"]); gs.append(size)
        loss.append(np.mean(ls)); norm.append(np.median(gs)); val.append(held())
        if val[-1] < val[best]:
            best, kept = epoch, _copy(net)
        if epoch in snapshots:
            at[epoch] = kept
    return {"net": kept, "last": net, "loss": np.array(loss), "val": np.array(val), "best": best, "norm": np.array(norm), "at": at}
