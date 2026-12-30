"""shared.methods.distillation — knowledge distillation from scratch in NumPy (module 32, Clinical Language Models, 06
Distillation, 32.06.01): soften a large network's chances, teach a small network to give them instead of the records'
outcomes (Buciluă, Caruana and Niculescu-Mizil 2006; Hinton, Vinyals and Dean 2015), and count which of the large network's
mistakes the small one repeats.

Conventions follow shared.methods.initialisation: X is notes × inputs; a student is the dict of deep_init (ReLU hidden
layers, one output neuron whose logit z gives the chance σ(z) of class 1); every array carries one network per start, side
by side, and they never share anything. X may be (starts, notes, inputs) with targets (starts, notes), so that each network
has its own notes. A target is a chance in [0, 1]: a record's outcome (0 or 1) is a hard label, a teacher's chance a soft
label, and the same code takes both, so that the two can be compared with nothing else changed.

Cost: one step on a batch of m notes is O(m·Σ in·out) per network, as for any network of that shape; distillation adds the
teacher's chances, computed once per note before training, and nothing per step."""
from __future__ import annotations

import numpy as np

from .autoencoders import adam_step
from .initialisation import _stack, deep_forward, deep_init

__all__ = ["soften", "distil_loss_grad", "distil_fit", "distil_choose", "error_overlap", "error_split"]

SEED = 42


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def _logit(q):
    q = np.clip(np.asarray(q, float), 1e-12, 1 - 1e-12)
    return np.log(q) - np.log1p(-q)


def soften(q, T: float = 1.0) -> np.ndarray:
    """A chance flattened towards a half by the temperature T: the target a student copies at that temperature.

    🗣️ Plain: a teacher who says "nine in ten" is turned down to "three in four" at temperature 2, so that its less certain
    opinions weigh more in the lesson. At temperature 1 the chance is left as it is.
    💻 Developer: σ(logit(q)/T), elementwise; q is clipped to [1e-12, 1 − 1e-12] first, so outcomes 0 and 1 stay (almost)
    0 and 1 at any T. O(size).
    🔬 Technical: for two classes, softmax(z/T) of Hinton, Vinyals and Dean (2015) is σ(z/T) on the logit z = logit(q);
    T → ∞ sends every chance to ½, and to first order σ(z/T) ≈ ½ + z/(4T).

    Hand-derived: q = 0.9, T = 2: logit 2.197225, halved 1.098612, σ = 0.75 (three in four); q = 0.5 stays 0.5 at any T;
    T = 1 returns q.
    """
    return _sigmoid(_logit(q) / float(T))


def distil_loss_grad(net, X, soft, T: float = 1.0, hard=None, alpha: float = 0.0) -> dict:
    """The distillation loss of each student on its notes, and its slope for every weight (back-propagation).

    🗣️ Plain: mark the student against the teacher's chances instead of against what happened. A note the teacher put at
    seven in ten pulls the student towards seven in ten, whether that patient turned out urgent or not. With alpha above 0
    part of the mark comes from the records as well.
    💻 Developer: z = deep_forward(net, X)['logit']; q_T = soften(soft, T); loss = (1 − α)·T²·CE(q_T, σ(z/T)) +
    α·CE(hard, σ(z)), CE(q, p) = −mean[q log p + (1 − q) log(1 − p)], written in z for stability; the slope in z is
    (1 − α)·T·(σ(z/T) − q_T) + α·(σ(z) − hard), divided by the notes and passed back as in deep_loss_grad. Returns {'loss'
    (starts,), 'p' (starts, notes) the chance σ(z) at T = 1, 'grads' {'W', 'b'}}. About twice the forward cost.
    🔬 Technical: Hinton, Vinyals and Dean (2015), two classes: the T² keeps the soft term's slopes the same size as T
    changes. CE is a cross-entropy, not a KL divergence: they differ by the targets' entropy, which has no slope. At T = 1
    and α = 0 the loss is the log loss with soft targets, minimised over chances at p = q.

    Hand-derived: no hidden layer, one input x = 1, W = 0, b = 0, so z = 0 and p = 0.5. Soft 0.8, T = 1: loss ln 2 =
    0.693147, slopes dW = db = 0.5 − 0.8 = −0.3. Soft 0.8, T = 2: q_T = σ(1.386294/2) = 2/3, loss 4·ln 2 = 2.772589, slope
    2·(0.5 − 0.666667) = −0.333333. Hard label 0 with α = 1: slope +0.5, whatever the soft target.
    """
    X, Q = _stack(X, soft)
    a, T = net["activation"], float(T)
    f = deep_forward(net, X)
    z, n = f["logit"], X.shape[-2]
    qT, zT = soften(Q, T), z / T
    loss = (1 - alpha) * T * T * np.mean(np.logaddexp(0.0, zT) - qT * zT, axis=-1)
    d = (1 - alpha) * T * (_sigmoid(zT) - qT)
    if alpha:
        H = _stack(X, hard)[1]
        loss = loss + alpha * np.mean(np.logaddexp(0.0, z) - H * z, axis=-1)
        d = d + alpha * (_sigmoid(z) - H)
    d = (d / n)[..., None]
    grads = {"W": [None] * len(net["W"]), "b": [None] * len(net["W"])}
    for i in reversed(range(len(net["W"]))):
        grads["W"][i] = np.matmul(np.swapaxes(f["H"][i], -1, -2), d)
        grads["b"][i] = d.sum(axis=-2, keepdims=True)
        if i:
            d = np.matmul(d, np.swapaxes(net["W"][i], -1, -2)) * (f["Z"][i - 1] > 0 if a == "relu" else 1.0 - f["H"][i] ** 2)
    return {"loss": loss, "p": _sigmoid(z), "grads": grads}


def distil_fit(X, soft, hidden=(8,), T: float = 1.0, hard=None, alpha: float = 0.0, steps: int = 3000, batch: int = 32,
               lr: float = 0.01, X_val=None, y_val=None, checks: int = 30, net=None, seed: int = SEED) -> dict:
    """Teach students by handfuls with Adam to give the target chances; with held-back notes, keep each student's best version.

    🗣️ Plain: show the student a handful of notes with the teacher's chance for each, nudge its numbers so its own chances
    move towards the teacher's, and repeat. Every so often check it on notes it is not taught on, against what happened to
    those patients, and keep the version that did best. Give it the records' outcomes as `soft` and it learns from them
    instead, with everything else the same.
    💻 Developer: net = deep_init([d, *hidden, 1], 'he', 'relu', starts, seed) unless one is given (it is copied); starts =
    X.shape[0] when X is 3-D. Each step draws `batch` rows from a fresh permutation (the same rows for every start) and takes
    adam_step on distil_loss_grad, the step size falling along a half cosine from lr to 0. `checks` times, evenly, and at
    step 0, the log loss on (X_val, y_val) is recorded per start and the best version of each start kept. Returns {'net',
    'val' (checks + 1, starts), 'at' (the steps checked), 'best' (starts,) the step each start kept}.
    O(steps·batch·Σ in·out) per student; memory O(n·d).
    🔬 Technical: minimises the loss of distil_loss_grad by Adam (Kingma and Ba 2015); not convex once there is a hidden
    layer, so the end point depends on the start. Keeping the best of the checks is early stopping; the kept version's
    held-back loss is optimistic, because it was chosen on it. hidden = () is logistic regression.

    Hand-derived: steps = 0 returns the start; two notes with x = 1 and soft targets 0.2 and 0.6, no hidden layer, from
    zero weights: the chance goes to their mean, 0.4 (the log loss with soft targets is least at their average); with hard
    targets 0 and 1 it goes to 0.5.
    """
    X, Q = _stack(X, soft)
    H = None if hard is None else _stack(X, hard)[1]
    starts, n = X.shape[0], X.shape[1]
    if net is None:
        net = deep_init([X.shape[-1], *hidden, 1], "he", "relu", starts, seed)
    else:
        net = {**net, "W": [W.copy() for W in net["W"]], "b": [b.copy() for b in net["b"]]}
    params, state, rng = [*net["W"], *net["b"]], {}, np.random.default_rng(seed + 1)
    Xv, Yv = _stack(X_val, y_val) if X_val is not None else (None, None)
    marks = sorted({round(i * steps / checks) for i in range(1, checks + 1)} - {0}) if steps else []

    def held():
        z = deep_forward(net, Xv)["logit"]
        return np.mean(np.logaddexp(0.0, z) - Yv * z, axis=-1)

    val = [held()] if Xv is not None else []
    best, kept, order = np.zeros(starts, int), ([W.copy() for W in net["W"]], [b.copy() for b in net["b"]]), np.empty(0, int)
    for i in range(steps):
        if len(order) < min(batch, n):
            order = np.concatenate([order, rng.permutation(n)])
        idx, order = order[:batch], order[batch:]
        g = distil_loss_grad(net, X[:, idx], Q[:, idx], T, None if H is None else H[:, idx], alpha)["grads"]
        adam_step(params, [*g["W"], *g["b"]], state, lr * 0.5 * (1 + np.cos(np.pi * i / steps)))
        if Xv is not None and i + 1 in marks:
            val.append(held())
            better = val[-1] < np.min(val[:-1], axis=0)
            for k, arrs in zip(("W", "b"), kept):
                for j, a in enumerate(arrs):
                    a[better] = net[k][j][better]
            best[better] = i + 1
    if Xv is not None:
        net["W"], net["b"] = kept
    else:
        best[:] = steps
    return {"net": net, "val": np.array(val), "at": [0, *marks], "best": best}


def distil_choose(X, soft, X_val, y_val, rates=(0.001, 0.003, 0.01, 0.03), **fit) -> dict:
    """Teach the students at several step sizes and keep, for each student, the step size whose best version did best on its held-back notes.

    🗣️ Plain: how far to nudge the numbers at each step is a choice, and the best choice differs between lessons: noisy
    records want small nudges, smooth chances can take bigger ones. Let every student try each step size and judge them
    all by the same yardstick, its own held-back notes, so neither kind of lesson is held back by a choice made for the other.
    💻 Developer: for lr in rates: f = distil_fit(X, soft, lr=lr, X_val=X_val, y_val=y_val, **fit) (same start and batch
    order for every rate); held[r, s] = f['val'].min(0); start s keeps the rate with the lowest held[·, s] (the first of
    equals). Returns {'net' (one network per start, each from its chosen rate), 'rate' (starts,), 'best' (starts,) the step
    it kept, 'held' (rates, starts)}. Cost: len(rates) trainings.
    🔬 Technical: a grid search on the held-back log loss, per start; the chosen version's held-back loss is optimistic
    twice over (step and rate chosen on it), so judge it on other notes.

    Hand-derived: rates (0, 0.05) on two notes with x = 1 and soft targets 0.2 and 0.6, no hidden layer, zero start, the
    held-back notes the same two: rate 0 leaves the chance at 0.5 (held-back loss 0.693147), 0.05 moves it to 0.4
    (0.673012), so 0.05 is kept.
    """
    fits = [distil_fit(X, soft, lr=lr, X_val=X_val, y_val=y_val, **fit) for lr in rates]
    held = np.array([f["val"].min(axis=0) for f in fits])
    pick = held.argmin(axis=0)
    first = fits[0]["net"]
    s = np.arange(len(pick))
    net = {**first, "W": [np.stack([fits[pick[i]]["net"]["W"][j][i] for i in s]) for j in range(len(first["W"]))],
           "b": [np.stack([fits[pick[i]]["net"]["b"][j][i] for i in s]) for j in range(len(first["b"]))]}
    return {"net": net, "rate": np.asarray(rates)[pick], "best": np.array([fits[pick[i]]["best"][i] for i in s]), "held": held}


def error_overlap(truth, teacher, student, weight=None) -> dict:
    """Of the teacher's wrong calls, how many the student makes too; and how many wrong calls of its own it adds.

    🗣️ Plain: line up three verdicts on each patient: the right call, the teacher's and the student's. Count the patients
    the teacher called wrongly, then how many of those the student also called wrongly. A student that copies the teacher
    repeats most of them; one that learnt on its own repeats only those that are hard for anyone.
    💻 Developer: truth, teacher, student are 0/1 calls per patient (same shape); weight (default 1) is what a wrong call
    on that patient costs. Returns {'teacher', 'repeated', 'share' (repeated/teacher, NaN if none), 'student', 'own' (the
    student's wrong calls where the teacher was right)}, each a weighted sum except 'share'. O(n).
    🔬 Technical: for calls c_T, c_S against c*, repeated = Σ w·1[c_T ≠ c*]·1[c_S ≠ c*]; with two classes a wrong call can
    be wrong in only one way, so a repeated call is the same call. Set 'share' beside the share of the teacher's right
    calls that the student gets wrong, and beside a student taught without the teacher, to tell copying from notes that
    are hard for any model.

    Hand-derived: truth [1, 1, 0, 0, 1], teacher [0, 1, 1, 0, 0], student [0, 1, 0, 1, 1]: the teacher is wrong on
    patients 0, 2 and 4; the student repeats patient 0 only, so repeated 1, share 1/3; the student is wrong on 0 and 3,
    own 1. With weight [2, 1, 1, 1, 1] the teacher's wrong calls weigh 4, repeated 2, share 0.5.
    """
    c, t, s = (np.asarray(a).astype(bool) for a in (truth, teacher, student))
    w = np.ones(c.shape) if weight is None else np.asarray(weight, float)
    wrong_t, wrong_s = t != c, s != c
    total, rep = float((w * wrong_t).sum()), float((w * (wrong_t & wrong_s)).sum())
    return {"teacher": total, "repeated": rep, "share": rep / total if total else float("nan"),
            "student": float((w * wrong_s).sum()), "own": float((w * (wrong_s & ~wrong_t)).sum())}


def error_split(err_teacher, err_student, groups) -> dict:
    """How much of the teacher's error the student carries, split into errors shared by a whole group and errors of single notes.

    🗣️ Plain: a teacher can be wrong about a whole kind of patient (it puts every older chest-pain patient too low), or
    about single notes (one odd phrase moves one patient). For each kind of error, ask how far the student's error moves
    when the teacher's does: 1 means it copies the error in full, 0 that it does not copy it at all.
    💻 Developer: e_T, e_S (n,) errors against the truth (chance minus true chance), groups (n,) labels. Group parts are
    the group means less the overall mean, note parts the deviations from the group mean. 'between' is the least-squares
    slope of the student's group parts on the teacher's, over notes (so each group weighs by its size); 'within' the slope
    of the note parts, pooled over groups; 'r_between', 'r_within' the matching correlations. O(n).
    🔬 Technical: e − ē = (ē_g − ē) + (e − ē_g) splits the covariance exactly, Cov(e_T, e_S) = Cov_between + Cov_within;
    slope = Cov/Var(e_T) within each part. The overall means (a shift of every chance) are left out. A slope is not a cause:
    a student taught on records that shares the teacher's inputs can share its errors too, so compare it with one.

    Hand-derived: groups [0, 0, 1, 1], e_T [0.1, 0.3, −0.1, −0.3] (group means 0.2 and −0.2, note parts ∓0.1), e_S [0.2,
    0.2, −0.2, −0.2]: between slope 1 (r 1), within slope 0 (r undefined, NaN: the student's note parts are all 0).
    e_S = e_T gives 1 and 1.
    """
    eT, eS, g = np.asarray(err_teacher, float), np.asarray(err_student, float), np.asarray(groups)
    _, inv, size = np.unique(g, return_inverse=True, return_counts=True)
    mT, mS = np.bincount(inv, eT) / size, np.bincount(inv, eS) / size
    bT, bS, wT, wS = mT[inv] - eT.mean(), mS[inv] - eS.mean(), eT - mT[inv], eS - mS[inv]

    def slope(a, b):
        return float((a * b).sum() / (a * a).sum()) if (a * a).sum() > 0 else float("nan")

    def corr(a, b):
        v = (a * a).sum() * (b * b).sum()
        return float((a * b).sum() / np.sqrt(v)) if v > 0 else float("nan")

    return {"between": slope(bT, bS), "within": slope(wT, wS), "r_between": corr(bT, bS), "r_within": corr(wT, wS)}
