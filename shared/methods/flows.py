"""shared.methods.flows — a normalising flow from scratch in NumPy (module 11, Density Estimation, 02 Parametric & Flow
Methods, 11.02.01): a stack of affine coupling steps (Real NVP; Dinh, Sohl-Dickstein and Bengio 2017) that carries each
patient's readings, one invertible step at a time, to a point that should look like a draw from a standard normal; the
density by the change-of-variables rule; the inverse, for sampling; the loss and its gradient by hand-written
back-propagation; and fitting by full-batch Adam with the weights kept at the best validation score (early stopping).

Conventions. X is patients × readings (d ≥ 2). A flow first standardises each reading with the fitting patients' mean
and SD (ddof 0, stored as 'mean' and 'sd'), u = (x − mean)/sd, then applies its steps in order, data → base. Step l
keeps the readings listed in its 'keep' (the conditioning readings) and moves the others ('move'):

    y_keep = u_keep;   y_move = u_move · exp(s(u_keep)) + t(u_keep);   [s, t] = tanh(u_keep W1 + b1) W2 + b2.

The steps alternate: reading j is kept by step l when j + l is even, so for d = 2 step 0 keeps reading 0 and moves
reading 1, step 1 keeps reading 1 and moves reading 0, and so on. With z the last step's output,
log p(x) = log N(z; 0, I) + Σ_l Σ s_l(x) − Σ_j log sd_j. W2 and b2 start at 0, so a fresh flow is the identity after
standardising: the normal with the fitting patients' means and SDs. s and t pass through a tanh layer, so each is
bounded by the size of W2 and b2 however far out a patient lies.

Cost: one pass is O(n·L·H·d) multiply-adds for L steps of H hidden units; backward about twice that; memory O(n·L·H)
for the stored activations. Everything is float64."""
from __future__ import annotations

import math

import numpy as np

from .autoencoders import adam_step

__all__ = ["flow_init", "coupling_step", "coupling_inverse", "flow_forward", "flow_logpdf", "flow_inverse",
           "flow_sample", "flow_loss_grad", "flow_fit"]

SEED = 42
_LOG2PI = math.log(2 * math.pi)


def _X(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X.reshape(-1, 1) if X.ndim == 1 else X


def _net(params, A):
    """The step's small network on the kept readings A → (hidden activations, s, t)."""
    W1, b1, W2, b2 = params
    h = np.tanh(A @ W1 + b1)
    o = h @ W2 + b2
    m = o.shape[1] // 2
    return h, o[:, :m], o[:, m:]


def _copy(model) -> dict:
    return {**model, "steps": [{**st, "params": [p.copy() for p in st["params"]]} for st in model["steps"]]}


def flow_init(X, n_steps: int, hidden: int = 32, seed: int = SEED) -> dict:
    """A fresh, untrained flow sized for X: the standardisation and n_steps identity coupling steps.

    🗣️ Plain: before any learning, decide how to put the readings on a common footing (subtract each reading's
    average, divide by its spread) and set up n_steps blank warping steps. Each step will later learn to stretch and
    shift one reading by amounts that depend on the other; blank, they change nothing, so the starting density is one
    plain bell (a normal curve) centred on the average patient.
    💻 Developer: mean = X.mean(0); sd = X.std(0); for l in range(n_steps): keep = [j : (j + l) even],
    move = the rest; W1 ~ N(0, 1/len(keep)) (len(keep) × hidden), b1 ~ N(0, 1), W2 = 0 (hidden × 2·len(move)),
    b2 = 0, from default_rng(seed). Returns {'mean', 'sd', 'hidden', 'steps': [{'keep', 'move', 'params':
    [W1, b1, W2, b2]}]}. O(n·d + L·H·d).
    🔬 Technical: with W2 = b2 = 0 every step has s = t = 0, so f(x) = (x − m)/sd and
    p(x) = N(x; m, diag sd²): the identity start of Real NVP-style flows (Dinh, Sohl-Dickstein and Bengio 2017).
    The alternating masks let every reading be moved by every second step.

    Hand-derived: X = [[1, 1], [−1, −1]], 2 steps, hidden 3: mean (0, 0), sd (1, 1); step 0 keeps [0] and moves [1],
    step 1 keeps [1] and moves [0]; W1 is 1 × 3, W2 is 3 × 2 and all zero.
    """
    X = _X(X)
    d = X.shape[1]
    rng = np.random.default_rng(seed)
    steps = []
    for l in range(n_steps):
        keep = np.array([j for j in range(d) if (j + l) % 2 == 0])
        move = np.array([j for j in range(d) if (j + l) % 2 == 1])
        params = [rng.normal(0, 1 / math.sqrt(len(keep)), (len(keep), hidden)), rng.normal(0, 1, hidden),
                  np.zeros((hidden, 2 * len(move))), np.zeros(2 * len(move))]
        steps.append({"keep": keep, "move": move, "params": params})
    return {"mean": X.mean(0), "sd": X.std(0), "hidden": hidden, "steps": steps}


def coupling_step(step: dict, U) -> tuple[np.ndarray, np.ndarray]:
    """One affine coupling step, data side → base side: (Y, logdet), logdet = log |det ∂Y/∂U| per patient.

    🗣️ Plain: hold some readings still; use them to decide, patient by patient, how much to stretch (s, on a log
    scale) and how far to shift (t) the other readings. Stretching by e^s spreads patients out by that factor, so the
    density there must shrink by the same factor; logdet records that change, as a log.
    💻 Developer: A = U[:, keep]; h = tanh(A W1 + b1); [s, t] = h W2 + b2; Y = U.copy();
    Y[:, move] = U[:, move]·exp(s) + t; logdet = s.sum(1). O(n·H·d).
    🔬 Technical: the Jacobian of U ↦ Y is block-triangular, ∂Y_move/∂U_move = diag(e^s) and ∂Y_keep/∂U = [I 0],
    so log|det J| = Σ_m s_m(U_keep) with no matrix determinant to compute; the map is invertible for any network,
    because U_keep can be read off Y and then U_move = (Y_move − t)·e^(−s).

    Hand-derived: keep [0], move [1], network fixed at s = ln 2, t = 1 (W1 = 0, W2 = 0, b2 = (ln 2, 1)):
    U = (0.5, 1) → Y = (0.5, 2·1 + 1) = (0.5, 3), logdet ln 2 = 0.69314718.
    """
    U = _X(U)
    _, s, t = _net(step["params"], U[:, step["keep"]])
    Y = U.copy()
    Y[:, step["move"]] = U[:, step["move"]] * np.exp(s) + t
    return Y, s.sum(1)


def coupling_inverse(step: dict, Y) -> np.ndarray:
    """The inverse of one coupling step, base side → data side.

    🗣️ Plain: undo the step. The held readings came through unchanged, so the step can work out again exactly how
    much it stretched and shifted the others, then shift back and shrink back.
    💻 Developer: A = Y[:, keep]; [s, t] = net(A); U = Y.copy(); U[:, move] = (Y[:, move] − t)·exp(−s). O(n·H·d).
    🔬 Technical: the exact inverse of coupling_step, needing no iteration: s and t depend only on the kept readings,
    which Y carries unchanged. Its log-determinant is −Σ s.

    Hand-derived: the coupling_step example backwards: Y = (0.5, 3), s = ln 2, t = 1 → U = (0.5, (3 − 1)/2) = (0.5, 1).
    """
    Y = _X(Y)
    _, s, t = _net(step["params"], Y[:, step["keep"]])
    U = Y.copy()
    U[:, step["move"]] = (Y[:, step["move"]] - t) * np.exp(-s)
    return U


def flow_forward(model: dict, X) -> tuple[np.ndarray, np.ndarray]:
    """The whole flow, data → base: (Z, logdet), the base point of each patient and log |det ∂Z/∂X|.

    🗣️ Plain: put each patient's readings on the common footing, then pass them through every step in turn; add up
    each step's log stretch. The last step's output is where the patient lands on the plain bell.
    💻 Developer: U = (X − mean)/sd; logdet = −Σ log sd; for step in steps: U, l = coupling_step(step, U);
    logdet += l; return U, logdet. O(n·L·H·d).
    🔬 Technical: f = f_L ∘ … ∘ f_1 ∘ standardise, so by the chain rule log|det J_f(x)| = Σ_l log|det J_l| − Σ_j log sd_j:
    the standardisation is itself an affine change of variables, and its log-determinant −Σ log sd_j puts the
    density back on the original scale.

    Hand-derived: a fresh flow on X = [[1, 3], [3, 7]] (mean (2, 5), sd (1, 2)): x = (2, 5) → z = (0, 0) and
    x = (3, 9) → z = (1, 2), each with logdet −ln 2 = −0.69314718.
    """
    U = (_X(X) - model["mean"]) / model["sd"]
    ld = np.full(len(U), -np.log(model["sd"]).sum())
    for st in model["steps"]:
        U, l = coupling_step(st, U)
        ld += l
    return U, ld


def flow_logpdf(model: dict, X) -> np.ndarray:
    """Each patient's log density under the flow, in the readings' original units.

    🗣️ Plain: how typical a patient's readings are, on a log scale: find where they land on the plain bell, read the
    bell's height there, and correct for how much the steps stretched or squeezed the readings on the way.
    💻 Developer: Z, logdet = flow_forward(model, X); −½‖Z‖² − (d/2)·log 2π + logdet. O(n·L·H·d).
    🔬 Technical: the change-of-variables rule p_X(x) = p_Z(f(x))·|det J_f(x)| with p_Z = N(0, I); log p_X is exact,
    not a bound, because f is invertible with a triangular Jacobian.

    Hand-derived: a fresh flow on X = [[1, 1], [−1, −1]] (mean 0, sd 1) is the standard normal: (0, 0) →
    −log 2π = −1.83787707; (1, 2) → −1.83787707 − 2.5 = −4.33787707.
    """
    Z, ld = flow_forward(model, X)
    return -0.5 * (Z * Z).sum(1) - 0.5 * Z.shape[1] * _LOG2PI + ld


def flow_inverse(model: dict, Z) -> np.ndarray:
    """The whole flow backwards, base → data: the readings that land at each base point Z.

    🗣️ Plain: start from points on the plain bell and undo every step, last first, then undo the common footing (times
    each reading's spread, plus its average) to get readings in their own units.
    💻 Developer: U = Z; for step in reversed(steps): U = coupling_inverse(step, U); return mean + sd·U. O(n·L·H·d).
    🔬 Technical: f⁻¹ = standardise⁻¹ ∘ f_1⁻¹ ∘ … ∘ f_L⁻¹, exact to rounding; flow_inverse(flow_forward(x)) = x.

    Hand-derived: the flow_forward example backwards: z = (1, 2) → x = (2 + 1·1, 5 + 2·2) = (3, 9).
    """
    U = _X(Z)
    for st in reversed(model["steps"]):
        U = coupling_inverse(st, U)
    return model["mean"] + model["sd"] * U


def flow_sample(model: dict, n: int, seed: int = SEED) -> np.ndarray:
    """n new patients' readings drawn from the flow's density.

    🗣️ Plain: pick n points at random from the plain bell and carry each back through the flow; the readings that come
    out are spread as the flow's density says patients should be.
    💻 Developer: Z = default_rng(seed).standard_normal((n, d)); flow_inverse(model, Z). O(n·L·H·d).
    🔬 Technical: if Z ~ N(0, I) then f⁻¹(Z) has density p_X(x) = p_Z(f(x))|det J_f(x)|, exactly (the same rule as
    flow_logpdf, read the other way).

    Hand-derived: a fresh flow on X = [[1, 3], [3, 7]] (mean (2, 5), sd (1, 2)) returns 2 + Z₀ and 5 + 2·Z₁, with Z
    the generator's first n × 2 standard normal draws.
    """
    Z = np.random.default_rng(seed).standard_normal((n, len(model["mean"])))
    return flow_inverse(model, Z)


def flow_loss_grad(model: dict, X) -> dict:
    """The flow's loss on X, minus the mean log density, and the gradient of that loss for every weight.

    🗣️ Plain: score the flow by how typical it finds the patients it is learning from (the average log density, made
    negative so that smaller is better). Back-propagation then works backwards from the plain bell through every
    step to say, for each weight, which way to nudge it to raise that average.
    💻 Developer: forward, storing each step's input, kept readings, hidden activations, s and e^s; loss = −mean(logp).
    Backward from G = Z/n: for each step, last first: dt = G_move; ds = G_move·U_move·e^s − 1/n;
    do = [ds, dt]; dW2 = hᵀdo; db2 = Σdo; dpre = (do W2ᵀ)·(1 − h²); dW1 = Aᵀdpre; db1 = Σdpre;
    G_move ← G_move·e^s; G_keep ← G_keep + dpre W1ᵀ. Returns {'loss', 'logp', 'grads' ([dW1, db1, dW2, db2] per
    step)}. O(n·L·H·d) time and memory.
    🔬 Technical: L(θ) = −(1/n) Σᵢ [log N(f_θ(xᵢ); 0, I) + Σ_l Σ s_l(xᵢ)] + Σ_j log sd_j. Each step enters twice:
    through its output, which feeds the next step, and through its log-determinant, whose derivative in s is −1/n
    per patient. The chain rule through tanh uses 1 − h²; the standardisation term does not depend on θ.

    Hand-derived: a fresh flow (W2 = b2 = 0) on X = [[1, 1], [−1, −1]], 1 step, hidden 2: Z = X, loss
    log 2π + 1 = 2.83787707; db2 = (Σ ds, Σ dt) = (Σᵢ (xᵢ₁²/n − 1/n), Σᵢ xᵢ₁/n) = (0, 0), and every dW1, db1 = 0.
    """
    U = (_X(X) - model["mean"]) / model["sd"]
    n = len(U)
    caches, ld = [], np.zeros(n)
    for st in model["steps"]:
        A = U[:, st["keep"]]
        h, s, t = _net(st["params"], A)
        e = np.exp(s)
        Um = U[:, st["move"]]
        caches.append((A, h, s, e, Um))
        U = U.copy()
        U[:, st["move"]] = Um * e + t
        ld += s.sum(1)
    logp = -0.5 * (U * U).sum(1) - 0.5 * U.shape[1] * _LOG2PI + ld - np.log(model["sd"]).sum()
    G = U / n
    grads = [None] * len(model["steps"])
    for i in reversed(range(len(model["steps"]))):
        st = model["steps"][i]
        W1, _, W2, _ = st["params"]
        A, h, s, e, Um = caches[i]
        gm = G[:, st["move"]]
        do = np.hstack([gm * Um * e - 1.0 / n, gm])
        dpre = (do @ W2.T) * (1 - h * h)
        grads[i] = [A.T @ dpre, dpre.sum(0), h.T @ do, do.sum(0)]
        G = G.copy()
        G[:, st["move"]] = gm * e
        G[:, st["keep"]] += dpre @ W1.T
    return {"loss": float(-logp.mean()), "logp": logp, "grads": grads}


def flow_fit(X, n_steps: int, hidden: int = 32, lr: float = 5e-3, max_iter: int = 2000, X_val=None,
             eval_every: int = 10, patience: int | None = None, seed: int = SEED) -> dict:
    """Fit a flow by full-batch Adam on minus the mean log density; with X_val, keep the weights that scored X_val best.

    🗣️ Plain: show the flow all the fitting patients at once, over and over; after each look, nudge every weight to
    raise their average log density. Every few looks, score a separate set of patients the flow never learns from
    (the validation patients) and remember the weights that scored them best: past that point, the flow is
    learning the fitting patients' quirks rather than the shape all patients share (early stopping).
    💻 Developer: model = flow_init(X, n_steps, hidden, seed); for it in 0..max_iter: out = flow_loss_grad(model, X);
    every eval_every iterations record −out['loss'] ('train') and mean flow_logpdf(model, X_val) ('val'), copy the
    model when 'val' is the best so far, and stop if patience is set and the best is patience iterations old;
    adam_step on every weight at lr. Returns the best-'val' model (the last one without X_val) with 'history'
    {'iter', 'train', 'val'}, 'best_iter', 'n_iter' and 'final' (the model at the last iteration, without history).
    O(n_iter·n·L·H·d).
    🔬 Technical: maximum likelihood, min_θ −(1/n) Σ log p_θ(xᵢ), a non-convex problem with no guarantee of a global
    optimum; Adam (Kingma and Ba 2015) at a constant rate. Early stopping on held-out log-likelihood regularises by
    limiting how far the weights travel from the identity start; the validation patients must not be the ones the
    final score is reported on, because the choice of iteration is fitted to them.

    Hand-derived: on 600 draws from N((1, −2), diag(4, ¼)) a fresh flow is already the maximum-likelihood normal, so
    300 iterations raise the training mean log density by less than 0.05, and the weights returned are those of the
    best 'val' in 'history'; on two clusters at (±3, 0) with SD 0.3, 4 steps raise it by more than 1 over the fresh
    flow; with patience 100, a run whose validation score stops improving ends at least 100 iterations after its best.
    """
    X = _X(X)
    model = flow_init(X, n_steps, hidden, seed)
    params = [p for st in model["steps"] for p in st["params"]]
    state, hist = {}, {"iter": [], "train": [], "val": []}
    best, best_val, best_iter, it = None, -np.inf, 0, 0
    for it in range(max_iter + 1):
        out = flow_loss_grad(model, X)
        if it % eval_every == 0 or it == max_iter:
            hist["iter"].append(it)
            hist["train"].append(-out["loss"])
            if X_val is not None:
                v = float(flow_logpdf(model, X_val).mean())
                hist["val"].append(v)
                if v > best_val:
                    best, best_val, best_iter = _copy(model), v, it
                elif patience is not None and it - best_iter >= patience:
                    break
        if it == max_iter:
            break
        adam_step(params, [g for gs in out["grads"] for g in gs], state, lr)
    final = _copy(model)
    out = best if best is not None else model
    return {**out, "history": hist, "best_iter": best_iter if best is not None else it, "n_iter": it, "final": final}
