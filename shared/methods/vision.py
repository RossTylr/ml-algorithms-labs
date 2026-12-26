"""shared.methods.vision — transformers for images from scratch in NumPy (module 18, Transformers, 18.03.01): a small vision transformer
with global, windowed or shifted-window attention (Swin), extra tokens each taught by its own answers (DeiT's distillation token), and two
such networks trained to match images with reports (CLIP).

Conventions. An image is cut into square patches; each becomes one token. The tokens lie on a grid (rows, columns), numbered row by row. A
report is a row of integer codes, 0 = padding at the end. A network is a dict: 'grid', 'window' (None = every token reads every token),
'shift' (True: every second block's windows are moved by half a window), 'heads', 'blocks', 'patch' (None for a report), 'extra' (number of
added tokens) and 'p', the weights: W, w (patch → state) or E (code → state); P learned places; X the extra tokens; the blocks of
shared.methods.transformers (stack 'd', pre-norm); the last norm M, C; O (reads, H, out), o (reads, out). With no extra tokens there is one
read, the mean of the tokens (as in Swin); with k there are k reads, one per extra token (as in DeiT).
Simpler than the papers: places are absolute for windows too (Swin adds a bias for each relative offset), no patch merging, no dropout.

Cost of attention for n images of T tokens and width H: global O(n·T²·H), windows of m × m tokens O(n·T·m²·H); the rest O(n·T·H²)."""
from __future__ import annotations

import numpy as np

from .autoencoders import adam_step
from .convseq import _norm, _norm_back
from .transformers import _attend, _attend_back, _flat, _logp, reading_mask, transformer_init

__all__ = ["patchify", "window_plan", "reach", "vit_init", "vit_forward", "vit_predict", "vit_loss_grad", "vit_fit",
           "clip_loss_grad", "clip_embed", "clip_fit"]

SEED = 42


def patchify(X, patch: int):
    """Cut every image into square patches and lay each patch out as a row of numbers.

    🗣️ Plain: cut the scan along a grid, like stamps from a sheet, and number the stamps row by row.
    💻 Developer: X (n, h, w), h and w multiples of patch → (n, (h/patch)·(w/patch), patch²). A reshape and a copy, O(n·h·w).
    🔬 Technical: x_t ∈ R^{p²}; the linear map that follows is a convolution with kernel and stride p.

    Hand-derived: the image [[1, 2, 3, 4], [5, 6, 7, 8]] with patch 2 gives (1, 2, 5, 6) and (3, 4, 7, 8).
    """
    X = np.asarray(X)
    n, h, w = X.shape
    if h % patch or w % patch:
        raise ValueError("image sides must be multiples of the patch side")
    return X.reshape(n, h // patch, patch, w // patch, patch).transpose(0, 1, 3, 2, 4).reshape(n, -1, patch * patch)


def window_plan(grid, window: int, shift: int = 0):
    """Which tokens sit in which window, and who may read whom inside it.

    🗣️ Plain: lay a window frame over the scan; tokens read only others behind the same pane. Shifted: slide the frame by half a pane
    first. Panes that hang over the edge are filled from the opposite edge to keep all panes one size, and a rule stops those strangers
    from reading each other.
    💻 Developer: grid (rows, cols), multiples of window; returns (order (windows, window²) token numbers, may (windows, window², window²)
    bool). h[:, order] is the partition; each token appears once.
    🔬 Technical: Swin's cyclic shift with masked attention: positions are rolled by −shift, and a pair in one window may attend only if
    neither, or both, wrapped round, on each axis.

    Hand-derived: a 2 × 4 grid with window 2: windows (0, 1, 4, 5) and (2, 3, 6, 7), all may read all.
    Shift 1: the first window is (5, 6, 1, 2); 5 and 6 may read each other, 5 and 1 (wrapped round the top) may not.
    """
    R, C = grid
    if R % window or C % window or not 0 <= shift < window:
        raise ValueError("grid sides must be multiples of window, and 0 <= shift < window")
    r, c = (np.arange(k) + shift for k in (R, C))
    cut = lambda a: a.reshape(R // window, window, C // window, window).transpose(0, 2, 1, 3).reshape(-1, window * window)
    order = cut((r % R)[:, None] * C + (c % C)[None, :])
    side = cut((r >= R)[:, None] * 2 + (c >= C)[None, :])
    return order, side[:, :, None] == side[:, None, :]


def _plans(net):
    """Per block None (global) or (order, may, inverse)."""
    m = net["window"]
    if m is None:
        return [None] * net["blocks"]
    out = []
    for b in range(net["blocks"]):
        order, may = window_plan(net["grid"], m, m // 2 if net["shift"] and b % 2 else 0)
        out.append((order, may, np.argsort(order.ravel())))
    return out


def reach(net) -> list:
    """After each block, which tokens could have influenced which.

    🗣️ Plain: gossip by panes. After one round you know your pane; if the frame then slides, you also hear what your new neighbours knew.
    💻 Developer: list of bool (T, T), one per block; [b][i, j] = token i after block b can depend on token j. O(blocks·T³).
    🔬 Technical: boolean product of the blocks' attention masks. An upper bound on dependence: it says nothing of how much is used.

    Hand-derived: 2 × 4 grid, window 2: unshifted, token 0 never leaves (0, 1, 4, 5), whatever the depth. Shifted, after block 2 token 1
    reads itself and 2, hence both windows of block 1: all 8 tokens. Global: all 8 after block 1.
    """
    T = net["grid"][0] * net["grid"][1]
    now, out = np.eye(T, dtype=bool), []
    for plan in _plans(net):
        A = np.ones((T, T), bool)
        if plan is not None:
            A[:] = False
            for o, m in zip(plan[0], plan[1]):
                A[np.ix_(o, o)] = m
        now = (A.astype(int) @ now.astype(int)) > 0
        out.append(now)
    return out


def vit_init(grid, out: int, patch: int | None = None, vocab: int | None = None, hidden: int = 32, heads: int = 2, blocks: int = 2,
             window: int | None = None, shift: bool = False, extra: int = 0, seed: int = SEED, dtype=np.float32) -> dict:
    """A fresh small transformer for images (give patch) or for reports (give vocab), before any learning.

    🗣️ Plain: random starting numbers. The window settings decide who may look at whom; they add no numbers to learn.
    💻 Developer: grid = (rows, cols) of tokens; a report of up to L words is grid (1, L) and must be global. W Glorot-uniform, E and X ~ N(0, 1),
    P ~ N(0, ¼); the blocks are transformer_init's. Same seed → same weights whatever window and shift, so arms are paired.
    🔬 Technical: global with extra = 1 is a ViT; extra = 2 a DeiT with class and distillation tokens; window + shift is one stage of Swin
    with absolute places. Extra tokens need global attention.

    Hand-derived: grid (1, 2), out 3, patch 2, hidden 2, one head, one block: W, w 10; P 4; block 16 + 4 + 42 + 4 = 66; norm 4; O, o 9:
    93 weights. extra = 2 adds X 4 and one more O, o 9: 106.
    """
    if (patch is None) == (vocab is None):
        raise ValueError("give patch (images) or vocab (reports), not both")
    if window is not None and (extra or vocab is not None):
        raise ValueError("extra tokens and reports need global attention")
    rng, H, T = np.random.default_rng([seed, 1]), hidden, grid[0] * grid[1]
    u = lambda a, b: (rng.uniform(-1, 1, (a, b)) * np.sqrt(6 / (a + b))).astype(dtype)
    p = {k: v for k, v in transformer_init(1, 1, "encoder", H, heads, blocks, seed=seed, dtype=dtype)["p"].items() if k not in ("E", "O", "o")}
    p |= {"M": p.pop("dM"), "C": p.pop("dC"), "P": (0.5 * rng.normal(size=(T, H))).astype(dtype)}
    if patch is not None:
        p |= {"W": u(patch * patch, H), "w": np.zeros(H, dtype)}
    else:
        p["E"] = rng.normal(size=(vocab + 1, H)).astype(dtype)
    if extra:
        p["X"] = rng.normal(size=(extra, H)).astype(dtype)
    k = max(extra, 1)
    p |= {"O": np.stack([u(H, out) for _ in range(k)]), "o": np.zeros((k, out), dtype)}
    return {"grid": tuple(grid), "window": window, "shift": bool(shift), "heads": heads, "blocks": blocks, "patch": patch, "extra": extra, "p": p}


def vit_forward(net, X, keep: bool = True) -> dict:
    """Run the network on a batch of images or reports.

    🗣️ Plain: cut the scan up, let the pieces read one another (all of them, or only those behind the same pane), then read the answer
    off the average piece, or off the extra tokens.
    💻 Developer: X (n, h, w) or codes (n, L). Returns {'z' (n, reads, out), 'H' (n, extra + T, H), 'alpha' (one per block: global
    (n, heads, T', T'); windows (n·windows, heads, m², m²)), 'cache' if keep}.
    🔬 Technical: h ← h + Attn(LN h); h ← h + ReLU(LN(h)F + f)D + g; z_r = LN(h)_r O_r + o_r. With windows and no shift, and one
    read by averaging, z is a sum of one function per window plus a constant: no term joins two windows, however many blocks.

    Hand-derived: unshifted windows: changing patch j changes z by the same amount whatever stands in the other windows.
    """
    p, X = net["p"], np.asarray(X)
    if net["patch"] is not None:
        A = patchify(X, net["patch"]).astype(p["W"].dtype)
        h, may, share = (A - 0.5) @ p["W"] + p["w"] + p["P"], None, None
    else:
        A = X
        h, may = p["E"][X] + p["P"][:X.shape[1]], reading_mask(X, X.shape[1])
        share = ((X > 0) / (X > 0).sum(1, keepdims=True)).astype(h.dtype)[..., None]
    if net["extra"]:
        h = np.concatenate([np.broadcast_to(p["X"], (len(X), *p["X"].shape)), h], 1)
        if may is not None:
            raise ValueError("extra tokens are for images")
    n, T, H = h.shape
    runs, plans = [], _plans(net)
    for b, plan in enumerate(plans):
        k = f"d{b}"
        if plan is None:
            h, r1 = _attend(p, k, "", h, None, net["heads"], may)
        else:
            order, ok, back = plan
            mask = np.broadcast_to(ok[None, :, None], (n, len(order), 1, *ok.shape[1:])).reshape(-1, 1, *ok.shape[1:])
            g, r1 = _attend(p, k, "", h[:, order].reshape(-1, order.shape[1], H), None, net["heads"], mask)
            h = g.reshape(n, T, H)[:, back]
        w, cw = _norm(h, p[k + "n"], p[k + "k"])
        g = np.maximum(w @ p[k + "F"] + p[k + "f"], 0)
        h = h + g @ p[k + "D"] + p[k + "g"]
        runs.append((r1, w, cw, g))
    S, c = _norm(h, p["M"], p["C"])
    r = S[:, :net["extra"]] if net["extra"] else (S.mean(1, keepdims=True) if share is None else (S * share).sum(1, keepdims=True))
    z = np.einsum("nrh,rho->nro", r, p["O"]) + p["o"]
    out = {"z": z, "H": S, "alpha": [q[0][6] for q in runs]}
    return out | {"cache": (A, share, runs, plans, c, r)} if keep else out


def _back(net, d, out) -> dict:
    """Slopes of every weight from d = the slope at z."""
    p, G, (A, share, runs, plans, c, r) = net["p"], {}, out["cache"]
    G["O"], G["o"] = np.einsum("nrh,nro->rho", r, d), d.sum(0)
    dr, S = np.einsum("nro,rho->nrh", d, p["O"]), out["H"]
    n, T, H = S.shape
    if net["extra"]:
        dh = np.zeros_like(S)
        dh[:, :net["extra"]] = dr
    else:
        dh = np.broadcast_to(dr / T, S.shape) if share is None else dr * share
    d, G["M"], G["C"] = _norm_back(dh, p["M"], c)
    for b in range(net["blocks"] - 1, -1, -1):
        k, (r1, w, cw, g) = f"d{b}", runs[b]
        G[k + "D"], G[k + "g"] = _flat(g).T @ _flat(d), d.sum((0, 1))
        dg = (d @ p[k + "D"].T) * (g > 0)
        G[k + "F"], G[k + "f"] = _flat(w).T @ _flat(dg), dg.sum((0, 1))
        dw, G[k + "n"], G[k + "k"] = _norm_back(dg @ p[k + "F"].T, p[k + "n"], cw)
        d = d + dw
        if plans[b] is None:
            d, _ = _attend_back(p, k, "", d, r1, net["heads"], G)
        else:
            order, _, back = plans[b]
            e, _ = _attend_back(p, k, "", d[:, order].reshape(-1, order.shape[1], H), r1, net["heads"], G)
            d = e.reshape(n, T, H)[:, back]
    if net["extra"]:
        G["X"], d = d[:, :net["extra"]].sum(0), d[:, net["extra"]:]
    G["P"] = np.zeros_like(p["P"])
    G["P"][:d.shape[1]] = d.sum(0)
    if net["patch"] is not None:
        G["W"], G["w"] = _flat(A - 0.5).T.astype(d.dtype) @ _flat(d), d.sum((0, 1))
    else:
        G["E"] = np.zeros_like(p["E"])
        np.add.at(G["E"], A, d)
    return G


def vit_predict(net, X, batch: int = 500):
    """The chance of every answer for each image; with several reads, their average.

    🗣️ Plain: ask each extra token for its chances and average them.
    💻 Developer: (n, out) float64, in batches.
    🔬 Technical: mean over reads of softmax(z_r), DeiT's late fusion of the class and distillation heads.

    Hand-derived: with O = 0 and o = 0 every chance is 1/out.
    """
    return np.concatenate([np.exp(_logp(vit_forward(net, X[i:i + batch], False)["z"].astype(float))).mean(1) for i in range(0, len(X), batch)])


def vit_loss_grad(net, X, Y) -> dict:
    """The log loss, each read against its own answers, and its slope for every weight.

    🗣️ Plain: the class token is marked against the doctor's label and the distillation token against the teacher's; the two marks are
    averaged.
    💻 Developer: Y (n, reads) class numbers, −1 = nothing asked. Returns {'loss', 'grads'}. About three forward passes.
    🔬 Technical: L = (1/R) Σ_r mean_i CE(softmax z_ir, Y_ir) over the entries asked; for R = 2 DeiT's hard distillation,
    ½CE(z_cls, y) + ½CE(z_dist, argmax teacher).

    Hand-derived: with O = 0 and o = 0 the loss is ln(out).
    """
    out, Y = vit_forward(net, X), np.asarray(Y)
    lp, on = _logp(out["z"]), Y >= 0
    w = (on / np.maximum(on.sum(0), 1) / Y.shape[1]).astype(lp.dtype)
    pick = np.maximum(Y, 0)[..., None]
    loss = float(-(np.take_along_axis(lp, pick, -1)[..., 0] * w).sum())
    d = np.exp(lp)
    np.put_along_axis(d, pick, np.take_along_axis(d, pick, -1) - 1, -1)
    return {"loss": loss, "grads": _back(net, d * w[..., None], out)}


def _copy(net):
    return dict(net, p={k: v.copy() for k, v in net["p"].items()})


def _descend(nets, slopes, n, steps, batch, lr, clip, seed, held, checks, scale=None):
    """Adam on the weights of several networks (and a number, scale) with warm-up and a cosine; keep the version with the least held()."""
    params, state, rng = [v for q in nets for v in q["p"].values()] + ([scale] if scale is not None else []), {}, np.random.default_rng(seed)
    order, warm, loss = np.empty(0, int), max(1, int(0.05 * steps)), []
    marks = {round(i * steps / checks) for i in range(1, checks + 1)} - {0}
    save = lambda: [v.copy() for v in params]
    val, best, kept = ([held()], 0, save()) if held else ([], steps, None)
    for i in range(steps):
        if len(order) < min(batch, n):
            order = np.concatenate([order, rng.permutation(n)])
        idx, order = order[:batch], order[batch:]
        l, g = slopes(idx, rng)
        size = np.sqrt(sum(float((a * a).sum()) for a in g))
        rate = lr * min(1.0, (i + 1) / warm) * 0.5 * (1 + np.cos(np.pi * i / steps))
        adam_step(params, [a * min(1.0, clip / (size + 1e-12)) for a in g], state, rate)
        loss.append(l)
        if held and i + 1 in marks:
            val.append(held())
            if val[-1] < min(val[:-1]):
                best, kept = i + 1, save()
    if kept is not None:
        for a, b in zip(params, kept):
            a[...] = b
    return {"loss": np.array(loss), "val": np.array(val), "at": [0, *sorted(marks)], "best": best}


def vit_fit(net, X, Y, X_val=None, y_val=None, steps: int = 500, batch: int = 64, lr: float = 0.003, clip: float = 1.0, checks: int = 10,
            seed: int = SEED) -> dict:
    """Train by handfuls with Adam; with held-back images, keep the version that did best on them.

    🗣️ Plain: show it a handful of scans with their answers, nudge every number to shrink the mistakes, and repeat.
    💻 Developer: X (n, h, w), or (views, n, h, w) when each patient has several versions (turned, mirrored), one drawn at random each time;
    Y (n, reads) or (views, n, reads) to match, −1 = nothing asked; a 1-D Y is used for every read. Rate: 5% linear warm-up, then a half
    cosine to 0. Returns {'net', 'loss', 'val' (log loss of vit_predict), 'at', 'best'}; the net passed in is unchanged.
    🔬 Technical: not convex, no convergence guarantee; the kept version's held-back loss is optimistic, having been chosen on it.

    Hand-derived: steps = 0 returns the start.
    """
    net, X, Y = _copy(net), np.asarray(X), np.asarray(Y)
    X = X if X.ndim == 4 else X[None]
    if Y.ndim == 1:
        Y = np.repeat(Y[:, None], max(net["extra"], 1), 1)
    Y = np.broadcast_to(Y, (len(X), *Y.shape[-2:]))
    names = list(net["p"])

    def slopes(idx, rng):
        v = rng.integers(len(X), size=len(idx)) if len(X) > 1 else np.zeros(len(idx), int)
        g = vit_loss_grad(net, X[v, idx], Y[v, idx])
        return g["loss"], [g["grads"][k] for k in names]
    held = None if X_val is None else lambda: float(-np.mean(np.log(np.maximum(vit_predict(net, X_val)[np.arange(len(y_val)), y_val], 1e-30))))
    return {"net": net} | _descend([net], slopes, X.shape[1], steps, batch, lr, clip, seed, held, checks)


def clip_loss_grad(A, B, scale: float) -> dict:
    """How well a batch of images and their reports pick each other out, and the slopes.

    🗣️ Plain: mix up a pile of scans and their reports. Each scan must find its own report in the pile, and each report its own scan.
    💻 Developer: A, B (n, d) raw outputs, row i of one belongs to row i of the other; scale = log of the multiplier. Returns {'loss', 'S'
    (n, n) cosines, 'dA', 'dB', 'dscale'}. O(n²·d).
    🔬 Technical: with a, b the rows divided by their lengths, L = ½[CE(e^s a bᵀ, I) + CE(e^s b aᵀ, I)], the symmetric InfoNCE loss.
    Two patients with the same report give a row two right answers of which only one is counted, so the loss cannot reach 0.

    Hand-derived: A = B = the 2 × 2 identity, e^s = ln 3: rows (ln 3, 0), shares ¾, ¼, loss ln(4/3) = 0.287682. All of B alike:
    S has equal columns, and the image → report half is ln 2.
    """
    A, B = np.asarray(A), np.asarray(B)
    n, k = len(A), np.exp(scale)
    la, lb = (np.maximum(np.sqrt((x * x).sum(1, keepdims=True)), 1e-12) for x in (A, B))
    a, b = A / la, B / lb
    S = a @ b.T
    r, c = _logp(k * S), _logp(k * S.T)
    loss = float(-(np.trace(r) + np.trace(c)) / (2 * n))
    D = (np.exp(r) + np.exp(c).T - 2 * np.eye(n, dtype=S.dtype)) / (2 * n)
    da, db = k * D @ b, k * D.T @ a
    return {"loss": loss, "S": S, "dA": (da - a * (a * da).sum(1, keepdims=True)) / la, "dB": (db - b * (b * db).sum(1, keepdims=True)) / lb,
            "dscale": float(k * (D * S).sum())}


def clip_embed(net, X, batch: int = 500):
    """Turn images or reports into arrows of length 1.

    🗣️ Plain: each scan and each report becomes an arrow; a scan and a report that belong together should point the same way.
    💻 Developer: (n, out) rows of unit length; similarity of images and reports = clip_embed(I, X) @ clip_embed(R, reports).T.
    🔬 Technical: x ↦ f(x)/‖f(x)‖; dot products are cosines in [−1, 1].

    Hand-derived: every row's squares add up to 1.
    """
    Z = np.concatenate([vit_forward(net, X[i:i + batch], False)["z"][:, 0] for i in range(0, len(X), batch)]).astype(float)
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


def clip_fit(image_net, report_net, X, R, X_val=None, R_val=None, steps: int = 1000, batch: int = 64, lr: float = 0.003, clip: float = 1.0,
             checks: int = 10, seed: int = SEED) -> dict:
    """Train an image network and a report network together, on pairs and nothing else.

    🗣️ Plain: no one tells it "lesion" or "clear" as an answer. It only learns which report came with which scan.
    💻 Developer: X (n, h, w), R (n, L) codes; e^scale starts at 1/0.07 and is kept at or below 100, as in CLIP. Held-back loss: clip_loss_grad on
    the held-back pairs in batches of `batch`. Returns {'image', 'report', 'scale' (the log), 'loss', 'val', 'at', 'best'}.
    🔬 Technical: at the optimum over all functions, with batches drawn at random, e^s a·b = log p(image, report)/(p(image) p(report)) + a
    constant: the score is relative to how common the report is, not the chance of the report.

    Hand-derived: steps = 0 returns the start, scale = −ln 0.07 = 2.659260.
    """
    I, Q, s = _copy(image_net), _copy(report_net), np.array([-np.log(0.07)])
    X, R = np.asarray(X), np.asarray(R)

    def slopes(idx, rng):
        s[0] = min(s[0], np.log(100))
        x, r = vit_forward(I, X[idx]), vit_forward(Q, R[idx])
        g = clip_loss_grad(x["z"][:, 0], r["z"][:, 0], s[0].astype(x["z"].dtype))
        gi, gq = _back(I, g["dA"][:, None].astype(x["z"].dtype), x), _back(Q, g["dB"][:, None].astype(x["z"].dtype), r)
        return g["loss"], [gi[k] for k in I["p"]] + [gq[k] for k in Q["p"]] + [np.array([g["dscale"]])]

    def held():
        a, b = clip_embed(I, X_val), clip_embed(Q, R_val)
        return float(np.mean([clip_loss_grad(a[i:i + batch], b[i:i + batch], s[0])["loss"] for i in range(0, len(a) - batch + 1, batch)]))
    run = _descend([I, Q], slopes, len(X), steps, batch, lr, clip, seed, None if X_val is None else held, checks, s)
    return {"image": I, "report": Q, "scale": float(min(s[0], np.log(100)))} | run
