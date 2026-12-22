"""shared.methods.mixtures — Gaussian mixture models from scratch (module 07, Clustering, 04): the E-step (each
patient's membership probabilities and the log-likelihood), the M-step for the four covariance types (full, tied,
diagonal, spherical), four ways to start EM, EM itself with best-of-several restarts, the parameter count with BIC and
AIC, and the gap between two sets of membership probabilities after the best matching of components.

Covariances are always returned as k full d × d matrices, whatever the type, so the E-step needs no type: a tied fit
repeats one matrix, a diagonal fit has zeros off the diagonal, a spherical fit is σ²·I. reg (default 1e-6, as
scikit-learn's reg_covar) is added to every covariance's diagonal so no component can collapse onto one patient with
an infinite likelihood. Nothing here rescales the columns. Memory is O(n·k) for the membership probabilities."""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

from . import clustering as _cu

__all__ = ["log_gaussian", "e_step", "m_step", "init_params", "em", "gmm", "n_parameters", "bic_aic",
           "posterior_gap", "sample"]

SEED = 42
COV_TYPES = ("full", "tied", "diag", "spherical")
_EPS = 10 * np.finfo(float).eps


def log_gaussian(X, means, covs) -> np.ndarray:
    """(n, k) table of log N(xᵢ | μⱼ, Σⱼ): each patient's log density under each component's bell.

    🗣️ Plain: for every patient and every subgroup's bell-shaped cloud, how typical the patient's readings are of
    that cloud, on a log scale: near the cloud's centre, along its long axis, the value is high; far out, very low.
    💻 Developer: for each j: L = cholesky(Σⱼ); z = solve_triangular(L, (X − μⱼ)ᵀ, lower=True);
    out[:, j] = −½‖z‖² − Σ log diag(L) − (d/2) log 2π. O(k·(d³ + n·d²)) time, O(n·k) memory.
    🔬 Technical: log N(x | μ, Σ) = −½ (x − μ)ᵀ Σ⁻¹ (x − μ) − ½ log det Σ − (d/2) log 2π, with Σ = LLᵀ, so
    (x − μ)ᵀ Σ⁻¹ (x − μ) = ‖L⁻¹(x − μ)‖² and ½ log det Σ = Σᵢ log Lᵢᵢ. Σ must be symmetric positive definite.

    Hand-derived: x = 0, μ = 0, Σ = 1: −½ log 2π = −0.91893853; x = 2, μ = 0, Σ = 1: −2 − 0.91893853 = −2.91893853;
    x = (1, 1), μ = 0, Σ = diag(1, 4): −½(1 + ¼) − ½ log 4 − log 2π = −3.15602425.
    """
    X = np.atleast_2d(np.asarray(X, float))
    means, covs = np.asarray(means, float), np.asarray(covs, float)
    n, d = X.shape
    out = np.empty((n, len(means)))
    for j, (mu, S) in enumerate(zip(means, covs)):
        L = np.linalg.cholesky(S)
        z = solve_triangular(L, (X - mu).T, lower=True)
        out[:, j] = -0.5 * (z * z).sum(0) - np.log(np.diag(L)).sum() - 0.5 * d * math.log(2 * math.pi)
    return out


def e_step(X, weights, means, covs) -> tuple[np.ndarray, np.ndarray]:
    """The E-step → (resp, log_density): each patient's membership probability for each component (rows sum to 1),
    and each patient's log density under the whole mixture.

    🗣️ Plain: for one patient, weigh each subgroup by how common it is and by how typical the patient's readings are
    of it; the subgroup's share of the total is the patient's *membership probability* for that subgroup. A patient
    deep inside one cloud gets nearly 1 for it; a patient where two clouds overlap gets something nearer an even split.
    💻 Developer: lw = log w + log_gaussian(X, μ, Σ) (n × k); log_density = logsumexp(lw, axis=1);
    resp = exp(lw − log_density[:, None]). Summing log_density gives the log-likelihood. O(n·k·d²) after the
    Cholesky factors; log-sum-exp keeps far-out patients from underflowing to 0/0.
    🔬 Technical: rᵢⱼ = πⱼ N(xᵢ | μⱼ, Σⱼ) / Σₗ πₗ N(xᵢ | μₗ, Σₗ) = p(zᵢ = j | xᵢ, θ), the posterior of the hidden
    component label by Bayes' rule; log p(xᵢ | θ) = log Σⱼ πⱼ N(xᵢ | μⱼ, Σⱼ). With the generating θ, rᵢⱼ is the
    generator's own probability that patient i came from group j.

    Hand-derived: x = 0 and 2, weights ½, ½, means 0 and 2, variances 1: r(0) = φ(0)/(φ(0) + φ(2)) =
    0.39894228/0.45293325 = 0.88079708 (= 1/(1 + e⁻²)); log density log(½·0.45293325) = −1.48515770 at both points.
    """
    lw = np.log(np.asarray(weights, float)) + log_gaussian(X, means, covs)
    ld = logsumexp(lw, axis=1)
    return np.exp(lw - ld[:, None]), ld


def m_step(X, resp, cov_type: str = "full", reg: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The M-step → (weights, means, covs): each component's share, centre and spread, re-estimated from the patients
    weighted by their membership probabilities; covs is (k, d, d) for every cov_type.

    🗣️ Plain: each subgroup's size is the sum of the patients' membership probabilities for it; its centre is the
    average of all patients, each counted by that probability; its spread is the same weighted average of squared
    distances from the centre. The *covariance type* says what shape the spread may take: *full*, a tilted oval of
    its own for each subgroup; *tied*, one tilted oval shared by all; *diag*, an oval of its own but lined up with
    the marker axes; *spherical*, a circle of its own.
    💻 Developer: Nⱼ = Σᵢ rᵢⱼ (+10·eps); w = N/n; μⱼ = rⱼᵀX/Nⱼ; Sⱼ = (rⱼ·(X − μⱼ))ᵀ(X − μⱼ)/Nⱼ.
    full: Sⱼ + reg·I; tied: Σⱼ NⱼSⱼ/n + reg·I, repeated; diag: diag(Sⱼ) + reg; spherical: (mean of diag(Sⱼ) + reg)·I.
    O(n·k·d²) time.
    🔬 Technical: the maximiser over θ of Q(θ) = Σᵢⱼ rᵢⱼ [log πⱼ + log N(xᵢ | μⱼ, Σⱼ)] under each constraint on Σ:
    πⱼ = Nⱼ/n, μⱼ the weighted mean, and Σ the weighted scatter projected onto the constraint set (pooled for tied,
    its diagonal for diag, tr(Sⱼ)/d for spherical). reg·I is a ridge, not part of the maximiser.

    Hand-derived: X = (0,0), (2,2), (10,0), (10,4), resp hard {1, 2} and {3, 4}, reg 0: weights ½, ½; means (1,1),
    (10,2); full S₁ = [[1,1],[1,1]], S₂ = [[0,0],[0,4]]; tied [[0.5,0.5],[0.5,2.5]]; diag diag(1,1), diag(0,4);
    spherical 1·I, 2·I.
    """
    X, resp = np.asarray(X, float), np.asarray(resp, float)
    n, d = X.shape
    Nk = resp.sum(0) + _EPS
    means = resp.T @ X / Nk[:, None]
    S = np.empty((len(Nk), d, d))
    for j in range(len(Nk)):
        D = X - means[j]
        S[j] = (resp[:, j, None] * D).T @ D / Nk[j]
    if cov_type == "full":
        covs = S + reg * np.eye(d)
    elif cov_type == "tied":
        covs = np.repeat(((Nk[:, None, None] * S).sum(0) / Nk.sum() + reg * np.eye(d))[None], len(Nk), axis=0)
    elif cov_type == "diag":
        covs = np.array([np.diag(np.diag(s) + reg) for s in S])
    elif cov_type == "spherical":
        covs = np.array([(np.trace(s) / d + reg) * np.eye(d) for s in S])
    else:
        raise ValueError(f"cov_type must be one of {COV_TYPES}")
    return Nk / Nk.sum(), means, covs


def init_params(X, k: int, method: str = "kmeans", seed: int = SEED, cov_type: str = "full",
                reg: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A starting point for EM → (weights, means, covs), by one of four methods.

    🗣️ Plain: EM needs a first guess. *random*: give every patient made-up membership probabilities and work out the
    subgroups from those (every guessed centre lands near the middle of all patients). *points*: pick k patients at
    random as the centres, each with the spread of all patients. *k-means++*: the same, but each next centre is
    picked with a chance weighted by its squared distance from the centres already picked, so they spread out.
    *kmeans*: run k-means once and start from its groups.
    💻 Developer: random: resp = U(0,1)^(n×k), rows normalised → m_step. points: means = X[choice(n, k)], covs = the
    whole-data covariance projected onto cov_type, weights 1/k. k-means++: means = clustering.kmeans_pp_init.
    kmeans: one-hot labels of clustering.kmeans(X, k, n_init=1) → m_step. O(n·k·d) (plus k-means' iterations).
    🔬 Technical: the log-likelihood has many stationary points, and EM climbs to the one whose basin holds the start.
    random starts every μⱼ near x̄ (the weighted means of nearly uniform weights), a near-symmetric point that EM
    leaves only slowly; the other three start at k data points or k-means' partition.

    Hand-derived: X = [[0], [1], [10], [11]], k = 2, kmeans: groups {0, 1} and {10, 11}, so weights ½, ½, means 0.5
    and 10.5, variances 0.25 + reg; points: two of the four rows as means, each with variance 25.25 + reg.
    """
    X = np.asarray(X, float)
    n, d = X.shape
    rng = np.random.default_rng(seed)
    if method in ("random", "kmeans"):
        if method == "random":
            resp = rng.random((n, k))
        else:
            resp = np.eye(k)[_cu.kmeans(X, k, n_init=1, seed=seed)["labels"]]
        return m_step(X, resp / resp.sum(1, keepdims=True), cov_type, reg)
    if method == "points":
        means = X[rng.choice(n, k, replace=False)]
    elif method == "k-means++":
        means = _cu.kmeans_pp_init(X, k, seed)[0]
    else:
        raise ValueError("method must be 'random', 'points', 'k-means++' or 'kmeans'")
    S = np.atleast_2d(np.cov(X.T, bias=True))
    S = {"full": S, "tied": S, "diag": np.diag(np.diag(S)), "spherical": np.trace(S) / d * np.eye(d)}[cov_type]
    return np.full(k, 1 / k), means, np.repeat((S + reg * np.eye(d))[None], k, axis=0)


def em(X, k: int, cov_type: str = "full", init: str = "kmeans", seed: int = SEED, max_iter: int = 1000,
       tol: float = 1e-6, reg: float = 1e-6, start=None) -> dict:
    """EM for a Gaussian mixture from one start → dict(weights, means, covs, resp, loglik, history, n_iter, converged).

    🗣️ Plain: guess the subgroups; then repeat two steps. E: work out each patient's membership probabilities from
    the current guess. M: re-estimate each subgroup's size, centre and spread from those probabilities. Each round
    makes the mixture fit the patients at least as well as the last (it never gets worse), so stop when it improves
    by almost nothing. Where it stops depends on the first guess.
    💻 Developer: θ ← start or init_params(...); loop: resp, ld = e_step(X, θ); history.append(mean ld); stop if the
    rise < tol; θ ← m_step(X, resp, cov_type, reg). loglik = Σ ld at the returned θ (resp matches θ). n_iter counts
    M-steps. O(n_iter·n·k·d²) time, O(n·k) memory.
    🔬 Technical: EM maximises the log-likelihood ℓ(θ) = Σᵢ log Σⱼ πⱼ N(xᵢ | μⱼ, Σⱼ) through the lower bound
    F(q, θ) = ℓ(θ) − Σᵢ KL(qᵢ ‖ p(zᵢ | xᵢ, θ)): the E-step sets q to the posterior (F = ℓ), the M-step raises F in θ,
    so ℓ never falls (Dempster, Laird and Rubin 1977). It converges to a stationary point, not necessarily the global
    maximum, at a linear rate that slows as the components overlap. With a covariance per component, ℓ is unbounded
    (a component on one patient, its variance → 0); reg keeps it finite.

    Hand-derived: X = [[0], [1], [10], [11]], k = 2, init kmeans: the start is already a fixed point, so weights ½,
    ½, means 0.5 and 10.5, variances 0.25 + reg, and mean log density −½ log(2π·0.25) − log 2 − ½ = −1.41893853
    (to 1e-6), converged after 1 M-step.
    """
    X = np.asarray(X, float)
    w, mu, S = start if start is not None else init_params(X, k, init, seed, cov_type, reg)
    history, converged, it = [], False, 0
    for it in range(max_iter + 1):
        resp, ld = e_step(X, w, mu, S)
        history.append(float(ld.mean()))
        if it and history[-1] - history[-2] < tol:
            converged = True
            break
        if it == max_iter:
            break
        w, mu, S = m_step(X, resp, cov_type, reg)
    return {"weights": w, "means": mu, "covs": S, "resp": resp, "loglik": float(ld.sum()), "history": history,
            "n_iter": it, "converged": converged, "cov_type": cov_type}


def gmm(X, k: int, cov_type: str = "full", init: str = "kmeans", n_init: int = 1, seed: int = SEED,
        **kw) -> dict:
    """A Gaussian mixture: EM from n_init starts (seeds seed, seed + 1, …), the highest log-likelihood kept → the em()
    dict of the best run plus 'logliks' (every run's final log-likelihood).

    🗣️ Plain: because where EM stops depends on the first guess, run it from several first guesses and keep the
    mixture that fits the patients best.
    💻 Developer: for r in range(n_init): fit = em(X, k, cov_type, init, seed + r, **kw); keep argmax fit['loglik'].
    O(n_init) times em's cost.
    🔬 Technical: each run ends at a stationary point of ℓ; the maximum over runs is a lower bound on sup ℓ that can
    only rise with n_init, with no certificate that the global maximum has been reached.

    Hand-derived: X = [[0], [1], [10], [11]], k = 2: every kmeans start ends at means 0.5 and 10.5, so 'logliks' is
    n_init copies of 4 × −1.41893853 = −5.67575413 (to 1e-5).
    """
    best, lls = None, []
    for r in range(n_init):
        fit = em(X, k, cov_type, init, seed + r, **kw)
        lls.append(fit["loglik"])
        if best is None or fit["loglik"] > best["loglik"]:
            best = fit
    return {**best, "logliks": lls}


def n_parameters(k: int, d: int, cov_type: str = "full") -> int:
    """The number of free parameters in a k-component, d-marker Gaussian mixture of the given covariance type.

    🗣️ Plain: how many numbers the mixture has to estimate: the subgroup sizes (the last is whatever is left), the
    centres, and the spreads, which depend on the shape allowed. More numbers fit the patients at hand more closely
    but each is estimated less surely.
    💻 Developer: (k − 1) + k·d + {full: k·d(d+1)/2, tied: d(d+1)/2, diag: k·d, spherical: k}. O(1).
    🔬 Technical: the dimension of the parameter space, the p in BIC and AIC; label switching (any permutation of
    the components gives the same density) does not change it.

    Hand-derived: k = 3, d = 2: full 2 + 6 + 9 = 17; tied 2 + 6 + 3 = 11; diag 2 + 6 + 6 = 14; spherical 2 + 6 + 3 = 11.
    """
    cov = {"full": k * d * (d + 1) // 2, "tied": d * (d + 1) // 2, "diag": k * d, "spherical": k}[cov_type]
    return (k - 1) + k * d + cov


def bic_aic(loglik: float, n: int, k: int, d: int, cov_type: str = "full") -> dict:
    """→ dict(bic, aic, p): the Bayesian and Akaike information criteria of a fitted mixture; lower is better.

    🗣️ Plain: a score that rewards fitting the patients and charges for every number estimated. Both start from how
    well the mixture fits (the log-likelihood, doubled and made negative, so smaller is better); *AIC* adds 2 per
    number, *BIC* adds the log of the number of patients per number (about 6.9 at 1,000 patients), so BIC charges
    more and picks simpler mixtures.
    💻 Developer: p = n_parameters(k, d, cov_type); bic = −2·loglik + p·ln n; aic = −2·loglik + 2p. O(1).
    🔬 Technical: AIC = −2ℓ̂ + 2p estimates −2n times the expected log density of a new patient, up to a constant
    (Akaike 1974); BIC = −2ℓ̂ + p ln n approximates −2 log of the marginal likelihood (Schwarz 1978). The regularity
    conditions behind both fail for mixtures with too many components (parameters on the boundary, not identified);
    BIC still picks the true number of components as n grows under conditions (Keribin 2000), AIC tends to pick too
    many.

    Hand-derived: loglik −100, n = 100, k = 1, d = 1, full (p = 2): bic 200 + 2 ln 100 = 209.21034037, aic 204.
    """
    p = n_parameters(k, d, cov_type)
    return {"bic": -2 * loglik + p * math.log(n), "aic": -2 * loglik + 2 * p, "p": p}


def posterior_gap(resp, ref) -> tuple[float, np.ndarray]:
    """→ (gap, match): the mean, over patients, of the total-variation distance between two sets of membership
    probabilities after matching their components one to one so as to make it smallest; match[j] is the column of
    ref paired with column j of resp.

    🗣️ Plain: compare, patient by patient, two answers to "how likely is each subgroup?", for instance the
    mixture's and the generator's. Pair the subgroups up the best way (their numbering is arbitrary), then take half
    the sum of the differences in probability: 0 means the same answer, 1 means no overlap at all. The gap is the
    average over patients.
    💻 Developer: cost[a, b] = Σᵢ |resp[i, a] − ref[i, b]|; rows, match = linear_sum_assignment(cost);
    gap = cost[rows, match].sum() / (2n). O(n·k² + k³).
    🔬 Technical: min over permutations σ of (1/n) Σᵢ ½ Σⱼ |rᵢⱼ − pᵢσ(ⱼ)|, solved exactly as a linear assignment
    because the objective is a sum over matched pairs. Both arguments must have k columns.

    Hand-derived: resp [[1, 0], [0, 1]], ref [[0, 1], [1, 0]]: gap 0 with match [1, 0]; resp [[0.8, 0.2]],
    ref [[0.6, 0.4]]: ½(0.2 + 0.2) = 0.2 with match [0, 1].
    """
    resp, ref = np.asarray(resp, float), np.asarray(ref, float)
    cost = np.abs(resp[:, :, None] - ref[:, None, :]).sum(0)
    rows, match = linear_sum_assignment(cost)
    return float(cost[rows, match].sum() / (2 * len(resp))), match


def sample(weights, means, covs, n: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """n new patients drawn from a Gaussian mixture → (X, labels): each patient's readings and the component drawn.

    🗣️ Plain: to make up a patient the way the mixture says patients arise, first pick one of its bells, each with a
    chance equal to its weight (its share of patients); then draw the readings from that bell. Repeat n times. The
    made-up patients are spread exactly as the mixture's density says they should be.
    💻 Developer: rng = default_rng(seed); labels = rng.choice(k, n, p=weights); L = cholesky(covs);
    X = means[labels] + L[labels] @ ε, ε = rng.standard_normal((n, d)). O(n·d² + k·d³) time, O(n·d) memory.
    🔬 Technical: ancestral sampling from p(x) = Σⱼ πⱼ N(x | μⱼ, Σⱼ): z ~ Categorical(π), then x = μ_z + L_z ε with
    Σ_z = L_z L_zᵀ and ε ~ N(0, I), so x | z ~ N(μ_z, Σ_z) and the marginal of x is the mixture.

    Hand-derived: weights (¼, ¾), means (−10, 0) and (10, 0), covariances I and diag(4, 1/4): over 200,000 draws
    a share ¼ (to 0.005) has label 0; those patients have mean (−10, 0) and SDs (1, 1), the rest mean (10, 0) and SDs
    (2, ½), each to 0.02.
    """
    w, means, covs = np.asarray(weights, float), np.asarray(means, float), np.asarray(covs, float)
    rng = np.random.default_rng(seed)
    labels = rng.choice(len(w), n, p=w / w.sum())
    L = np.linalg.cholesky(covs)
    eps = rng.standard_normal((n, means.shape[1]))
    return means[labels] + np.einsum("nij,nj->ni", L[labels], eps), labels
