"""shared.methods.metalearn — optimisation-based meta-learning (module 25, Meta-Learning, 25.02.01): MAML with its exact
second-order meta-gradient, first-order MAML and Reptile, for a logistic model on fixed features, where the Hessian is
small enough to form, so every meta-gradient is exact rather than approximated.

A task is one site: a handful of labelled patients (the support) to adapt on, and further patients (the query) on which
the adapted model is judged. The inner loop is plain gradient descent on the support's mean log loss. The outer loop
moves the shared starting weights θ so that, after the inner loop, the query's log loss is low (MAML), or moves θ part
of the way towards the weights the inner loop reached (Reptile).

Conventions. F is patients × features, with no intercept column; θ puts the intercept first (classification.py's
convention); labels are 0/1. Gradients and Hessians are classification.log_loss_gradient and log_loss_hessian. The outer
optimiser is autoencoders.adam_step.
"""
from __future__ import annotations

import time

import numpy as np

from .autoencoders import adam_step
from .classification import log_loss_gradient, log_loss_hessian, sigmoid

__all__ = ["query_loss", "inner_loop", "maml_grad", "reptile_delta", "meta_fit"]

SEED = 42


def _F(F) -> np.ndarray:
    F = np.asarray(F, float)
    return F[:, None] if F.ndim == 1 else F


def query_loss(theta, F, y, eps: float = 1e-12) -> float:
    """Mean log loss of a logistic model with weights θ (intercept first) on patients F with labels y.

    🗣️ Plain: how badly the model's chances fit what happened: a patient with a lesion given a chance near 0, or one
    without given a chance near 1, costs a lot; a confident right answer costs almost nothing.
    💻 Developer: p = sigmoid([1 | F] @ θ), clipped to [eps, 1 − eps]; −mean(y·log p + (1 − y)·log(1 − p)). O(n·d).
    🔬 Technical: L(θ; D) = −(1/n) Σᵢ [yᵢ log σ(aᵢᵀθ) + (1 − yᵢ) log(1 − σ(aᵢᵀθ))], aᵢ = (1, fᵢ); convex in θ.

    Hand-derived: θ = [0, 0], any patients: every p = ½, loss = ln 2 = 0.693147.
    """
    F, y = _F(F), np.asarray(y, float)
    p = np.clip(sigmoid(np.column_stack([np.ones(len(F)), F]) @ np.asarray(theta, float)), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def inner_loop(theta, F, y, alpha: float, steps: int, jacobian: bool = False) -> dict:
    """The inner loop: `steps` steps of plain gradient descent on the mean log loss of a few patients, from θ.

    🗣️ Plain: start from the shared weights and nudge them a few times towards what this site's handful of labelled
    patients says; each nudge is a step of size α downhill on their fitting error.
    💻 Developer: φ₀ = θ; φ_{j+1} = φ_j − α·∇L(φ_j; F, y). Returns {"path": (steps + 1) × (d + 1) weights after 0..steps
    steps, "theta": φ_steps, "jac": dφ_steps/dθ = Π_j (I − α·H(φ_j)) (only if jacobian=True)}. O(steps·n·d) without the
    Jacobian; O(steps·(n·d² + d³)) with it; memory O(d²).
    🔬 Technical: φ_steps is a smooth function of θ; by the chain rule dφ_{j+1}/dθ = (I − α∇²L(φ_j)) dφ_j/dθ, so the
    Jacobian is the ordered product, later steps on the left. For the convex logistic loss, ∇²L ⪯ AᵀA/(4n).

    Hand-derived: F = [[1]], y = [1], θ = [0, 0], α = 1, one step: p = ½, ∇L = (½ − 1)·[1, 1] = [−½, −½], so
    φ₁ = [0.5, 0.5]; H = ¼·[[1, 1], [1, 1]], jac = I − H = [[0.75, −0.25], [−0.25, 0.75]].
    """
    F = _F(F)
    phi = np.asarray(theta, float).copy()
    path, J = [phi.copy()], np.eye(len(phi))
    for _ in range(int(steps)):
        if jacobian:
            J = (np.eye(len(phi)) - alpha * log_loss_hessian(F, phi)) @ J
        phi = phi - alpha * log_loss_gradient(F, y, phi)
        path.append(phi.copy())
    out = {"path": np.array(path), "theta": phi}
    if jacobian:
        out["jac"] = J
    return out


def maml_grad(theta, Fs, ys, Fq, yq, alpha: float, steps: int, order: int = 2) -> dict:
    """One task's MAML meta-gradient: how the query's log loss after the inner loop changes as the start θ moves.

    🗣️ Plain: try the shared start on one site: adapt it on the site's few labelled patients, then see how well the
    adapted model does on the site's other patients. The meta-gradient says which way to move the start so that the
    adapted model would do better. The full version also counts how moving the start changes the adapting itself;
    the first-order version ignores that and uses only the slope at the adapted weights.
    💻 Developer: r = inner_loop(θ, Fs, ys, α, steps, jacobian=(order == 2)); g_q = ∇L(φ; Fq, yq);
    grad = jacᵀ·g_q (order 2) or g_q (order 1). Returns {"grad", "theta_adapted", "loss_query", "grad_query"}.
    Order 2: O(steps·(n·d² + d³)); order 1: O(steps·n·d).
    🔬 Technical: Finn, Abbeel and Levine (2017): minimise L(φ(θ); D_q) with φ(θ) = steps of GD on D_s;
    ∇_θ = (Π_j (I − α∇²L(φ_j; D_s)))ᵀ ∇L(φ; D_q). First-order MAML drops the Hessians (jac = I). Exact here: the
    Hessian of a logistic model on d features is (d + 1) × (d + 1), formed directly.

    Hand-derived: Fs = [[1]], ys = [1], Fq = [[2]], yq = [0], θ = [0, 0], α = 1, one step: φ = [0.5, 0.5];
    p_q = σ(0.5 + 1.0) = 0.817574, g_q = 0.817574·[1, 2] = [0.817574, 1.635149]; jac = [[0.75, −0.25], [−0.25, 0.75]],
    so grad (order 2) = [0.75·0.817574 − 0.25·1.635149, −0.25·0.817574 + 0.75·1.635149] = [0.204394, 1.021968];
    order 1 gives g_q.
    """
    r = inner_loop(theta, Fs, ys, alpha, steps, jacobian=(order == 2))
    gq = log_loss_gradient(_F(Fq), yq, r["theta"])
    grad = r["jac"].T @ gq if order == 2 else gq.copy()
    return {"grad": grad, "theta_adapted": r["theta"], "loss_query": query_loss(r["theta"], Fq, yq), "grad_query": gq}


def reptile_delta(theta, batches, alpha: float) -> dict:
    """One task's Reptile direction: one gradient step on each batch in turn, then the gap between start and end.

    🗣️ Plain: let the shared start learn on one site for a few small steps, each on a different handful of its
    patients; then move the shared start a little towards where that learning ended. No query set, no second slope.
    💻 Developer: φ = θ; for (F, y) in batches: φ ← φ − α·∇L(φ; F, y); return {"delta": θ − φ, "phi": φ}. The outer
    loop treats delta as a gradient: θ ← θ − ε·mean(delta) (or feeds it to Adam). O(Σ n_b·d).
    🔬 Technical: Nichol, Achiam and Schulman (2018). With one batch, delta = α∇L(θ), so Reptile is gradient descent
    on the expected loss over tasks (joint training); from two steps on, its expected update gains a term that
    rewards gradients on different batches of one task pointing the same way (their inner product), as MAML's does.

    Hand-derived: batches = [([[1]], [1])], θ = [0, 0], α = 1: φ = [0.5, 0.5], delta = [−0.5, −0.5]; a second
    batch ([[2]], [0]) adds a step of −[0.817574, 1.635149], so φ = [−0.317574, −1.135149], delta = [0.317574, 1.135149].
    """
    phi = np.asarray(theta, float).copy()
    for F, y in batches:
        phi = phi - alpha * log_loss_gradient(_F(F), y, phi)
    return {"delta": np.asarray(theta, float) - phi, "phi": phi}


def meta_fit(sample_task, d: int, method: str = "maml", iters: int = 2000, meta_batch: int = 8, alpha: float = 0.5,
             steps: int = 3, n_support: int = 5, lr: float = 0.03, theta0=None, seed: int = SEED) -> dict:
    """Meta-train a shared start θ for a logistic model on d features, by MAML, first-order MAML or Reptile.

    🗣️ Plain: repeat many times: pick a few training sites, try the current start on each (adapt, then judge), and
    move the start the way that helps on average. MAML and first-order MAML judge on patients the adapting did not
    see; Reptile simply moves the start towards wherever adapting ended.
    💻 Developer: sample_task(rng) → (F, y), one site's patients for this iteration, the first n_support the support.
    Each iteration: for meta_batch sites, 'maml' / 'fomaml' → maml_grad(θ, F[:n_s], y[:n_s], F[n_s:], y[n_s:], α, steps,
    order 2 / 1); 'reptile' → reptile_delta(θ, steps consecutive batches of n_support, cycling through the site's
    patients, α); mean over sites; adam_step(θ, mean, lr). Every method also logs the query loss after `steps` steps
    on the support (for Reptile this monitoring is extra work, left out of 'seconds'). Returns {"theta", "history"
    (per iteration, mean query loss after adaptation), "seconds" (time computing meta-gradients only)}.
    🔬 Technical: stochastic optimisation of E_task[L(φ_task(θ); D_q)] (MAML) or of the Reptile surrogate; non-convex
    in θ even for a logistic model once steps ≥ 1, and Adam with a constant lr need not converge; no convergence is
    claimed.

    Hand-derived: d = 1, one fixed task F = [1, 2], y = [1, 0], n_support = 1, steps = 1, α = 1, meta_batch = 1, one
    iteration, lr = 0.1, θ0 = [0, 0]: maml_grad gives [0.204394, 1.021968]; Adam's first step moves each weight by
    −lr·sign(g), so θ = [−0.1, −0.1]; history[0] = −ln(1 − 0.817574) = 1.701413.
    """
    rng = np.random.default_rng(seed)
    theta = np.zeros(d + 1) if theta0 is None else np.asarray(theta0, float).copy()
    state, hist, secs = {}, np.zeros(iters), 0.0
    for it in range(iters):
        G = np.zeros_like(theta)
        for _ in range(meta_batch):
            F, y = sample_task(rng)
            F, y = _F(F), np.asarray(y, float)
            Fs, ys, Fq, yq = F[:n_support], y[:n_support], F[n_support:], y[n_support:]
            t0 = time.perf_counter()
            if method in ("maml", "fomaml"):
                r = maml_grad(theta, Fs, ys, Fq, yq, alpha, steps, order=2 if method == "maml" else 1)
                G += r["grad"]
                secs += time.perf_counter() - t0
                hist[it] += r["loss_query"]
            elif method == "reptile":
                idx = [np.arange(j * n_support, (j + 1) * n_support) % len(y) for j in range(steps)]
                G += reptile_delta(theta, [(F[i], y[i]) for i in idx], alpha)["delta"]
                secs += time.perf_counter() - t0
                hist[it] += query_loss(inner_loop(theta, Fs, ys, alpha, steps)["theta"], Fq, yq)
            else:
                raise ValueError(f"method must be 'maml', 'fomaml' or 'reptile', not {method!r}")
        adam_step([theta], [G / meta_batch], state, lr=lr)
        hist[it] /= meta_batch
    return {"theta": theta, "history": hist, "seconds": secs}
