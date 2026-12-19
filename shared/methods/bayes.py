"""shared.methods.bayes — posteriors in closed form, by walking (Metropolis, Hamiltonian Monte Carlo) and by fitting
(variational inference) (module 23, Inference, 23.01.01), with the two checks on a set of chains (split R-hat, effective
sample size) and a grid that gives the exact answer in two dimensions to check them all against. Then the same walk over
every weight of a small neural network, and a split of its doubt into two kinds (Models, 23.02.01).

Conventions. A log posterior is a function of an array of shape (C, d), one row per chain or draw, that returns
(values, gradients) of shapes (C,) and (C, d). It is log p(data, parameters), constants included, so that its integral is
the evidence p(data) and an ELBO can be compared with it. Draws have shape (chains, draws, d). Logs are natural.
See also probability.beta_interval (the conjugate interval), probability.map_bernoulli, statistics.normal_posterior and
regression.bayes_linear_fit (the other conjugate updates).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import betaincinv, betaln, expit, gammaln, log_expit, log_ndtr, psi

__all__ = ["beta_log_evidence", "beta_elbo", "beta_predictive", "beta_coverage", "probit_logpost", "latent_class_logpost",
           "grid_posterior", "weighted_quantile", "metropolis", "hmc", "split_rhat", "ess", "gaussian_vi", "bnn_logits",
           "bnn_logpost", "bnn_fit", "bnn_predict_proba", "bnn_rhat", "doubt_split"]

LOG2PI = math.log(2 * math.pi)


def _num(x):
    return float(x) if np.ndim(x) == 0 else x


# ── one rate: the conjugate case ────────────────────────────────────────────────────────────────────────────────────
def beta_log_evidence(k, n, a: float = 1.0, b: float = 1.0):
    """Log of the chance, before seeing them, of k caught among n patients in this order, under a Beta(a, b) prior.

    🗣️ Plain: how well the belief held beforehand, as a whole, foretold these patients. It is the number every
    approximate answer is judged against in variational inference.
    💻 Developer: betaln(a + k, b + n − k) − betaln(a, b); O(1), vectorised.
    🔬 Technical: log p(y₁:ₙ) = log ∫ θᵏ(1 − θ)ⁿ⁻ᵏ Beta(θ; a, b) dθ = log B(a + k, b + n − k) − log B(a, b), for one
    ordered sequence (no binomial coefficient).

    Hand-derived: k = 8, n = 10, flat prior: B(9, 3)/B(1, 1) = 8!·2!/11! = 1/495, log = −6.20455776.
    """
    return _num(betaln(np.add(a, k), np.add(b, np.subtract(n, k))) - betaln(a, b))


def beta_elbo(c, d, k, n, a: float = 1.0, b: float = 1.0):
    """Evidence lower bound (ELBO) of the guess Beta(c, d) for a rate, after k caught among n and a Beta(a, b) prior.

    🗣️ Plain: a score for a guessed answer: how well the guess explains the patients, less how far it strays from the
    prior. It can never beat the log evidence, and it falls short by exactly the distance from the guess to the right
    answer, so raising the score brings the guess closer.
    💻 Developer: E = ψ(c) − ψ(c + d), F = ψ(d) − ψ(c + d); k·E + (n − k)·F − KL(Beta(c, d) ‖ Beta(a, b)); O(1).
    🔬 Technical: ELBO(q) = E_q log p(y | θ) − KL(q ‖ prior) = log p(y) − KL(q ‖ posterior); equality iff
    (c, d) = (a + k, b + n − k).

    Hand-derived: k = 8, n = 10, flat prior. q = Beta(1, 1): E log θ = E log(1 − θ) = −1, KL = 0, so −10;
    q = Beta(9, 3), the posterior: −6.20455776, the log evidence.
    """
    E, F = psi(c) - psi(np.add(c, d)), psi(d) - psi(np.add(c, d))
    kl = betaln(a, b) - betaln(c, d) + np.subtract(c, a) * E + np.subtract(d, b) * F
    return _num(k * E + (n - k) * F - kl)


def beta_predictive(y, m: int, a: float, b: float):
    """Chance that y of the next m patients are caught, when belief about the true rate is Beta(a, b).

    🗣️ Plain: the rate is not known exactly, so the next patients are less predictable than a known rate would make
    them. This adds up every rate still believed, each weighted by how much.
    💻 Developer: exp(log C(m, y) + betaln(a + y, b + m − y) − betaln(a, b)); vectorised over y; O(1) each.
    🔬 Technical: the beta-binomial, p(ỹ | y) = ∫ Bin(ỹ; m, θ) Beta(θ; a, b) dθ; mean m·a/(a + b), variance larger than
    the binomial's at that mean by the factor (a + b + m)/(a + b + 1).

    Hand-derived: one patient, Beta(9, 3): P(caught) = 9/12 = 0.75. Two patients, flat Beta(1, 1): 1/3 for 0, 1 and 2.
    """
    y = np.asarray(y, float)
    logc = gammaln(m + 1) - gammaln(y + 1) - gammaln(m - y + 1)
    return _num(np.exp(logc + betaln(a + y, b + m - y) - betaln(a, b)))


def beta_coverage(theta: float, n: int, a: float = 1.0, b: float = 1.0, m: int | None = None, level: float = 0.95) -> dict:
    """How often, over all studies of n patients, the conjugate interval holds the true rate (and the next m, the count).

    🗣️ Plain: imagine the same study run again and again at one fixed true rate. This adds up the chance of each
    possible result whose interval holds that rate. With m it also asks how often the stated range for "how many of the
    next m" holds the number that turns up, with the uncertainty in the rate counted and with it ignored.
    💻 Developer: for k = 0..n: weight Bin(k; n, θ); interval betaincinv(a + k, b + n − k, ·); "interval" sums the
    weights of the k whose interval holds θ. With m: equal-tailed range of y from beta_predictive ("predictive") or from
    Bin(m, k/n) ("plugin"), scored by the chance that Bin(m, θ) lands in it. Exact, no simulation; O(n·m).
    🔬 Technical: frequentist coverage at a fixed θ of a Bayesian interval. It averages to `level` over θ drawn from the
    prior, not at each θ; a prior centred away from θ can take it to 0. Counts are discrete, so it moves in jumps, and
    ranges of counts hold at least their stated share under the model that made them.

    Hand-derived: θ = 0.9, n = 1, flat, level 0.9: after a catch Beta(2, 1) gives (0.2236, 0.9747), which holds 0.9; after
    a miss Beta(1, 2) gives (0.0253, 0.7764), which does not: coverage 0.9. Next m = 1: the predictive range is 0 to 1 after
    either (1.0); the plug-in predicts what it saw, right with chance 0.9² + 0.1² = 0.82.
    """
    from scipy.stats import binom
    k, t = np.arange(n + 1), (1 - level) / 2
    w = binom.pmf(k, n, theta)
    lo, hi = betaincinv(a + k, b + n - k, t), betaincinv(a + k, b + n - k, 1 - t)
    out = {"interval": float(w[(lo <= theta) & (theta <= hi)].sum())}
    if m is not None:
        y, fresh = np.arange(m + 1), binom.pmf(np.arange(m + 1), m, theta)
        def held(cdf):                                                     # chance the next count lands in [first ≥ t, first ≥ 1 − t]
            lo, hi = (cdf < t - 1e-12).sum(1), (cdf < 1 - t - 1e-12).sum(1)
            return float(w @ ((y >= lo[:, None]) & (y <= hi[:, None])) @ fresh)
        out["predictive"] = held(np.cumsum([beta_predictive(y, m, a + i, b + n - i) for i in k], axis=1))
        out["plugin"] = held(binom.cdf(y, m, (k / n)[:, None]))
    return out


# ── two log posteriors with no closed form ──────────────────────────────────────────────────────────────────────────
def probit_logpost(beta, X, y, m0, P0):
    """Log posterior and its slope for a rate that changes with the patient's facts: P(caught | x) = Φ(xᵀβ).

    🗣️ Plain: gives any proposed set of coefficients a height (how well it fits the patients and the prior) and the
    uphill direction. Samplers and fitters need nothing else about the problem.
    💻 Developer: η = β Xᵀ, s = 2y − 1; value = Σ log Φ(sη) + log N(β; m0, P0⁻¹); gradient = (s·φ(sη)/Φ(sη)) X − (β − m0)P0.
    beta is (C, d) or (d,); X (n, d) includes the column of ones; O(C·n·d). log_ndtr keeps the tails finite.
    🔬 Technical: log p(y, β) with every constant, so ∫ exp(value) dβ is the evidence. Φ is log-concave and the prior
    Normal, so the log posterior is strictly concave: one peak. No conjugate prior gives this posterior a closed form.

    Hand-derived: β = 0, X = [[1]], y = [1], prior N(0, 1): value log ½ − ½ log 2π = −1.61208571; gradient
    φ(0)/Φ(0) = √(2/π) = 0.79788456.
    """
    B = np.atleast_2d(np.asarray(beta, float))
    X, s, m0, P0 = np.asarray(X, float), 2 * np.asarray(y, float) - 1, np.asarray(m0, float), np.atleast_2d(np.asarray(P0, float))
    u = (B @ X.T) * s
    logcdf = log_ndtr(u)
    r = B - m0
    Pr = r @ P0
    val = logcdf.sum(1) - 0.5 * (r * Pr).sum(1) + 0.5 * np.linalg.slogdet(P0)[1] - 0.5 * len(m0) * LOG2PI
    grad = (s * np.exp(-0.5 * u * u - 0.5 * LOG2PI - logcdf)) @ X - Pr
    return (val, grad) if np.ndim(beta) == 2 else (float(val[0]), grad[0])


def latent_class_logpost(x, counts, cells, floor=None, a=1.0, b=1.0):
    """Log posterior and slope for several yes/no tests on patients whose disease was never confirmed.

    🗣️ Plain: nobody knows who was ill, only how often each pattern of results (+ + −, and so on) came up. The model
    supposes two hidden groups, ill and well, in which the tests err independently, and works back from the patterns to
    how common the illness is and how good each test is. If two tests make the same mistakes, that supposition is false.
    💻 Developer: x is (C, 1 + 2J) on the log-odds scale: prevalence, J sensitivities, J specificities. p = floor +
    (1 − floor)·expit(x), with a Beta(a, b) prior on expit(x) (a, b: numbers, or one per unknown; 1, 1 is flat on
    (floor, 1)). cells is the (2ᴶ, J) table of patterns, counts (2ᴶ,) or (C, 2ᴶ). Returns
    (values, gradients); O(C·2ᴶ·J). The multinomial and Beta constants are left out; the log-Jacobian is in.
    🔬 Technical: P(c) = π∏ⱼ Seⱼ^cⱼ(1 − Seⱼ)^(1 − cⱼ) + (1 − π)∏ⱼ (1 − Spⱼ)^cⱼ Spⱼ^(1 − cⱼ): conditional independence given
    disease. 2ᴶ − 1 free frequencies for 2J + 1 unknowns: J ≥ 3 is needed for one population. Swapping the groups,
    (π, Se, Sp) → (1 − π, 1 − Sp, 1 − Se), leaves P unchanged, so the posterior has two mirror peaks unless a floor
    breaks the tie.

    Hand-derived: one test, x = 0 (all three rates ½), counts [1, 1] for − and +: P = ½ each, value 2 log ½ + 3 log ¼ =
    −5.54517744; gradient 0 by symmetry.
    """
    X = np.atleast_2d(np.asarray(x, float))
    cells, N = np.asarray(cells, float), np.atleast_2d(np.asarray(counts, float))
    J = cells.shape[1]
    f = np.zeros(2 * J + 1) if floor is None else np.asarray(floor, float)
    sig = expit(X)
    p = np.clip(f + (1 - f) * sig, 1e-300, 1 - 1e-16)
    prev, se, sp = p[:, :1], p[:, None, 1:J + 1], p[:, None, J + 1:]
    A = prev * np.prod(np.where(cells == 1, se, 1 - se), -1)
    B = (1 - prev) * np.prod(np.where(cells == 1, 1 - sp, sp), -1)
    P = A + B
    g_prev = (N / P * (A / prev - B / (1 - prev))).sum(1, keepdims=True)
    g_se = ((N * A / P)[..., None] * np.where(cells == 1, 1 / se, -1 / (1 - se))).sum(1)
    g_sp = ((N * B / P)[..., None] * np.where(cells == 1, -1 / (1 - sp), 1 / sp)).sum(1)
    a, b = np.broadcast_to(a, 2 * J + 1).astype(float), np.broadcast_to(b, 2 * J + 1).astype(float)
    val = (N * np.log(P)).sum(1) + (a * log_expit(X) + b * log_expit(-X)).sum(1)      # Beta prior times Jacobian: σᵃ(1 − σ)ᵇ
    grad = np.hstack([g_prev, g_se, g_sp]) * (1 - f) * sig * (1 - sig) + a * (1 - sig) - b * sig
    return (val, grad) if np.ndim(x) == 2 else (float(val[0]), grad[0])


# ── the exact answer, where there are few enough unknowns to tabulate ───────────────────────────────────────────────
def grid_posterior(logp, start, width: float = 7.0, m: int = 141, chunk: int = 4000) -> dict:
    """The posterior tabulated on a fine grid round its peak: exact to the grid, for one or two unknowns.

    🗣️ Plain: with two unknowns there is no need to walk or to guess. Lay a fine net over every plausible pair, work
    out the height at each knot, and share the belief out in proportion. It is the answer key for the other methods.
    💻 Developer: climb to the peak (BFGS), take the curvature there for a scale, lay m points per unknown over peak ±
    width scales, weight by exp(logp − max). Returns {"points" (mᵈ, d), "weights", "log_evidence", "mean", "cov",
    "mode", "laplace_cov"}. O(mᵈ·cost of logp): use d ≤ 2.
    🔬 Technical: the trapezium rule on a smooth density that is negligible at the box's edge converges faster than any
    power of the spacing. log_evidence = log Σ exp(logp)·cell volume. Assumes one peak inside the box.

    Hand-derived: logp of N(1, 2²), normalised: mean 1, variance 4, log evidence 0.
    """
    from scipy.optimize import minimize
    x0 = np.atleast_1d(np.asarray(start, float))
    d = len(x0)
    f = lambda v: tuple(-np.asarray(q)[0] for q in logp(v[None]))
    mode = minimize(f, x0, jac=True, method="BFGS", options={"gtol": 1e-7}).x
    h = 1e-4 * np.maximum(1, np.abs(mode))
    step = np.diag(h)
    H = (logp(mode - step)[1] - logp(mode + step)[1]) / (2 * h[:, None])
    cov = np.linalg.inv((H + H.T) / 2)
    ax = [np.linspace(c - width * s, c + width * s, m) for c, s in zip(mode, np.sqrt(np.diag(cov)))]
    pts = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, d)
    v = np.concatenate([logp(pts[i:i + chunk])[0] for i in range(0, len(pts), chunk)])
    w = np.exp(v - v.max())
    cell = np.prod([a[1] - a[0] for a in ax])
    logz = v.max() + math.log(w.sum() * cell)
    w = w / w.sum()
    mean = w @ pts
    return {"points": pts, "weights": w, "log_evidence": float(logz), "mean": mean, "cov": (pts - mean).T @ ((pts - mean) * w[:, None]),
            "mode": mode, "laplace_cov": cov}


def weighted_quantile(values, weights, q):
    """The value below which a share q of the weight lies, for draws or grid points that do not count equally.

    🗣️ Plain: line the values up from small to large and walk along until the given share of the belief is behind you.
    💻 Developer: sort, cumulate the weights, put each value at the middle of its own weight, interpolate; O(n log n).
    🔬 Technical: linear interpolation of the inverse of the weighted empirical CDF at midpoints; the ends are clipped.

    Hand-derived: values 1, 2, 3 with weights ¼, ½, ¼ have midpoints 0.125, 0.5, 0.875: the median is 2 and the 0.3125
    quantile 1.5.
    """
    v, w = np.asarray(values, float), np.asarray(weights, float)
    i = np.argsort(v, kind="stable")
    c = np.cumsum(w[i])
    return _num(np.interp(q, (c - w[i] / 2) / c[-1], v[i]))


# ── walking: Metropolis and Hamiltonian Monte Carlo ─────────────────────────────────────────────────────────────────
def metropolis(logp, start, step: float, n: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Random-walk Metropolis: draws from a posterior known only up to its height at any point, several chains at once.

    🗣️ Plain: stand somewhere, look at a random spot nearby. If it is higher, go there; if lower, go with a chance equal
    to the ratio of the heights, else stay and count this spot again. Over time the share of visits to each place matches
    the belief there.
    💻 Developer: for t in range(n): prop = x + step·N(0, I); accept where log U < logp(prop) − logp(x). start is (C, d);
    returns draws (C, n, d) and each chain's acceptance rate. One logp per chain per draw; O(C·n·d) memory. Only the
    values of logp are used.
    🔬 Technical: the symmetric proposal makes min(1, π(x′)/π(x)) satisfy detailed balance, so π is invariant; with an
    irreducible chain the draws converge to π from any start. The best scale gives about 0.23 acceptance in many
    dimensions and 0.44 in one (Gelman, Roberts and Gilks 1996). On a narrow ridge, steps of the ridge's width need a
    time that grows with the square of length over width to cross it, and longer ones are mostly refused.

    Hand-derived: step 0 always proposes where it stands: acceptance 1, every draw the start. On N(0, 1) the draws have
    mean 0 and variance 1.
    """
    rng = np.random.default_rng(seed)
    x = np.array(np.atleast_2d(start), float)
    val = lambda v: (r[0] if isinstance(r := logp(v), tuple) else r)
    lp, out, acc = val(x), np.empty((len(x), n, x.shape[1])), np.zeros(len(x))
    for t in range(n):
        prop = x + step * rng.standard_normal(x.shape)
        lq = val(prop)
        go = np.log(rng.random(len(x))) < lq - lp
        x, lp = np.where(go[:, None], prop, x), np.where(go, lq, lp)
        acc += go
        out[:, t] = x
    return out, acc / n


def hmc(logp, start, step: float, leaps: int, n: int, seed: int = 42, jitter: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Hamiltonian Monte Carlo: Metropolis whose proposals roll along the posterior's slope instead of stumbling.

    🗣️ Plain: turn the posterior upside down so belief is a valley, put a marble where you stand and flick it in a random
    direction. Let it roll for a set number of short steps; where it stops is the proposal. It travels far yet lands
    somewhere likely, so few proposals are refused.
    💻 Developer: p ~ N(0, I); p += ε/2·g; repeat leaps times {x += ε·p; p += ε·g} with a half step last; accept where
    log U < H(old) − H(new), H = −logp + |p|²/2. ε is step × U(1 − jitter, 1 + jitter) per chain and draw, so no orbit
    repeats. start (C, d); returns draws (C, n, d) and acceptance rates. leaps gradient calls per chain per draw.
    🔬 Technical: leapfrog is reversible and volume-preserving, so the Metropolis correction for its energy error, O(ε²)
    over a fixed time, leaves π invariant. Unit mass: ε must stay below about twice the narrowest standard deviation, and
    crossing the widest takes leaps of that order over ε, so cost grows with length over width, not its square. NUTS
    (Hoffman and Gelman 2014) chooses leaps itself. Needs a differentiable density on unbounded parameters (Neal 2011).

    Hand-derived: start 0 on logp = 9 log σ(x) + 3 log(1 − σ(x)), no momentum, ε = 0.5: slope 9 − 12·½ = 3; p = 0.75,
    x = 0.375. On N(0, 1) the draws have mean 0 and variance 1; step 1e-6 is always accepted.
    """
    rng = np.random.default_rng(seed)
    x = np.array(np.atleast_2d(start), float)
    (lp, g), out, acc = logp(x), np.empty((len(x), n, x.shape[1])), np.zeros(len(x))
    for t in range(n):
        eps = step * rng.uniform(1 - jitter, 1 + jitter, (len(x), 1))
        p = p0 = rng.standard_normal(x.shape)
        q, gq, lq = x, g, lp
        with np.errstate(all="ignore"):                                    # a step too long flies off: not a number, so refused
            p = p + eps / 2 * gq
            for j in range(leaps):
                q = q + eps * p
                lq, gq = logp(q)
                p = p + (eps if j < leaps - 1 else eps / 2) * gq
            go = np.log(rng.random(len(x))) < lq - lp + 0.5 * ((p0 ** 2).sum(1) - (p ** 2).sum(1))
        x, g, lp = np.where(go[:, None], q, x), np.where(go[:, None], gq, g), np.where(go, lq, lp)
        acc += go
        out[:, t] = x
    return out, acc / n


def _split(draws) -> np.ndarray:
    """Each chain cut into its first and second half: (2C, n // 2); a middle draw of an odd chain is dropped."""
    d = np.atleast_2d(np.asarray(draws, float))
    h = d.shape[-1] // 2
    return np.concatenate([d[..., :h], d[..., -h:]], axis=-2)


def split_rhat(draws):
    """Split R-hat for one quantity: do the chains, each cut in half, agree with one another?

    🗣️ Plain: several walkers set off from different places. If they have all explored the same ground, the spread of all
    their visits together is no larger than the spread within each one's visits, and the ratio is about 1. Well above 1
    they have not yet met. Near 1 says only that they agree, which they also do if every one missed the same place.
    💻 Developer: split each chain into halves; W = mean of their variances, B/n = variance of their means;
    √(((n − 1)/n·W + B/n)/W). draws is (chains, n), or (…, chains, n) for many sets at once; O(chains·n).
    🔬 Technical: Gelman et al. 2013, §11.4, without the rank-normalising and folding of Vehtari et al. 2021, who advise
    R-hat < 1.01 with at least 400 effective draws. It needs overdispersed starts, compares means (and so misses equal
    means with different tails), and says nothing about whether the model is right.

    Hand-derived: [[1, 2, 1, 2], [3, 4, 3, 4]]: halves [1, 2], [1, 2], [3, 4], [3, 4]; W = 0.5, variance of means 4/3,
    √((0.25 + 4/3)/0.5) = 1.77951304.
    """
    h = _split(draws)
    n, W = h.shape[-1], h.var(axis=-1, ddof=1).mean(-1)
    return _num(np.sqrt(((n - 1) / n * W + h.mean(-1).var(axis=-1, ddof=1)) / W))


def ess(draws, tail: float | None = None) -> float:
    """Effective sample size of a set of chains: how many independent draws would pin the mean, or the limits, as well.

    🗣️ Plain: a walker's next spot is close to the last one, so 1,000 visits may tell you only as much as 50 unrelated
    ones. This is that smaller number. Middle and edges differ: a walker that swings from side to side finds the
    average fast and the edges slowly, so ask about the one you will quote.
    💻 Developer: tail None: the mean. tail = 0.95: the smaller ESS of the two 0/1 series "draw ≤ limit", at the draws'
    own equal-tailed 95% limits. autocovariance of each half-chain by FFT; ρ_t = 1 − (W − mean autocovariance_t)/var⁺; add ρ in pairs
    while the pair is positive, never letting a pair exceed the last; N/(−1 + 2·Σ pairs). draws is (chains, n); O(N log n).
    🔬 Technical: N/τ with τ = 1 + 2Σρ_t, Geyer's (1992) initial monotone sequence on split chains, as in Stan. Var of the
    mean of the draws is var/ESS; ρ_t < 0 lets ESS exceed N, capped at N·log₁₀N. Vehtari et al. (2021) report both a bulk
    and a tail ESS for the reason above.

    Hand-derived: a chain with ρ_t = φᵗ has τ = (1 + φ)/(1 − φ): φ = 0.5 gives 3, so ESS → N/3; independent draws give N.
    """
    if tail is not None:
        v = np.asarray(draws, float)
        return min(ess(v <= q) for q in np.quantile(v, [(1 - tail) / 2, (1 + tail) / 2]))
    h = _split(draws)
    m, n = h.shape
    c = h - h.mean(1, keepdims=True)
    size = 2 ** math.ceil(math.log2(2 * n))
    F = np.fft.rfft(c, size)
    acov = np.fft.irfft(F * np.conj(F), size)[:, :n].mean(0) / n            # biased autocovariance, averaged over half-chains
    W = acov[0] * n / (n - 1)
    var = W * (n - 1) / n + h.mean(1).var(ddof=1)
    if not var > 0:
        return float(m * n)
    rho = 1 - (W - acov * n / (n - 1)) / var
    rho[0] = 1.0
    pairs, last = 0.0, np.inf
    for t in range(0, n - 1, 2):
        s = rho[t] + rho[t + 1]
        if s <= 0:
            break
        last = min(last, s)
        pairs += last
    tau = max(-1 + 2 * pairs, 1 / math.log10(m * n))
    return float(m * n / tau)


# ── fitting: variational inference ──────────────────────────────────────────────────────────────────────────────────
def gaussian_vi(logp, start, full_rank: bool = False, steps: int = 2000, lr: float = 0.05, draws: int = 16, sd0: float = 0.1,
                final: int = 20000, seed: int = 42) -> dict:
    """Variational inference with a Normal guess: turn "what is the posterior?" into "which Normal scores best?".

    🗣️ Plain: instead of walking round the posterior, stretch and slide one bell-shaped guess until its score (the ELBO)
    stops rising. The quick version lets each unknown have its own spread but no link between them (mean-field); the
    full version also learns how they move together.
    💻 Developer: β = m + Lε, ε ~ N(0, I); ∇m = mean g(β), ∇L = mean g(β)εᵀ (lower triangle; diagonal only for
    mean-field), + 1 for each log diagonal from the entropy; Adam ascent whose step shrinks to lr/10 over the second half;
    the answer averages the last quarter of the steps. Returns {"mean", "L", "cov", "sd", "trace" (each step's noisy
    ELBO), "elbo", "elbo_se" (from `final` fresh draws)}. steps × draws gradients; O(steps + d²) memory.
    🔬 Technical: maximises ELBO(q) = E_q log p(y, β) + H(q) = log p(y) − KL(q ‖ posterior) by the reparameterisation
    gradient (Kingma and Welling 2014; ADVI, Kucukelbir et al. 2017). For a Normal posterior N(μ, Σ) the mean-field
    optimum is m = μ, sd²ᵢ = 1/(Σ⁻¹)ᵢᵢ ≤ Σᵢᵢ, the conditional not the marginal variance. A flat trace shows that the
    search has stopped; the gap to log p(y) is not visible from it.

    Hand-derived: target N(0, [[1, 0.9], [0.9, 1]]), normalised: mean-field sd √(1 − 0.81) = 0.43588989 each and ELBO
    ½ log(1 − 0.81) = −0.83036554; full-rank recovers the covariance with ELBO 0.
    """
    rng = np.random.default_rng(seed)
    m = np.array(start, float)
    d = len(m)
    rho, off = np.full(d, math.log(sd0)), np.zeros((d, d))
    low = np.tril(np.ones((d, d)), -1) * full_rank
    th = np.concatenate([m, rho, off.ravel()])
    mask = np.concatenate([np.ones(2 * d), low.ravel()])
    m1, m2, avg, trace, tail = np.zeros_like(th), np.zeros_like(th), np.zeros_like(th), np.empty(steps), max(1, steps // 4)
    ent = 0.5 * d * (1 + LOG2PI)
    unpack = lambda th: (th[:d], np.diag(np.exp(th[d:2 * d])) + th[2 * d:].reshape(d, d))
    for t in range(steps):
        mu, L = unpack(th)
        e = rng.standard_normal((draws, d))
        v, g = logp(mu + e @ L.T)
        trace[t] = v.mean() + th[d:2 * d].sum() + ent
        G = g.T @ e / draws
        grad = np.concatenate([g.mean(0), np.diag(G) * np.diag(L) + 1, (G * low).ravel()]) * mask
        m1, m2 = 0.9 * m1 + 0.1 * grad, 0.999 * m2 + 0.001 * grad ** 2
        rate = lr * (1 if t < steps / 2 else 10 ** (1 - 2 * t / steps))
        th = th + rate * (m1 / (1 - 0.9 ** (t + 1))) / (np.sqrt(m2 / (1 - 0.999 ** (t + 1))) + 1e-8)
        if t >= steps - tail:
            avg += th / tail
    mu, L = unpack(avg)
    v = logp(mu + rng.standard_normal((final, d)) @ L.T)[0]
    cov = L @ L.T
    return {"mean": mu, "L": L, "cov": cov, "sd": np.sqrt(np.diag(cov)), "trace": trace,
            "elbo": float(v.mean() + avg[d:2 * d].sum() + ent), "elbo_se": float(v.std(ddof=1) / math.sqrt(final))}


# ── a neural network with a posterior over every weight (23.02.01) ──────────────────────────────────────────────────
def _bnn_parts(Z, d: int, hidden: int, width: float):
    """Draws (C, D) as weights W (C, d, h), biases b (C, 1, h), output weights v (C, h, 1), bias c (C, 1), and the scales."""
    a = d * hidden
    scale = np.concatenate([np.full(a, width / math.sqrt(d)), np.full(hidden, width), np.full(hidden, width / math.sqrt(hidden)), [width]])
    T = Z * scale
    return T[:, :a].reshape(len(T), d, hidden), T[:, None, a:a + hidden], T[:, a + hidden:a + 2 * hidden, None], T[:, -1:], scale


def bnn_logits(Z, X, hidden: int = 8, width: float = 1.0) -> np.ndarray:
    """The score (log-odds of diagnosis 1) that each drawn network gives each patient.

    🗣️ Plain: a draw is one complete network, every weight filled in. This asks each of them for its opinion of each
    patient, on the log-odds scale: 0 is fifty-fifty, above 0 leans to yes, below 0 to no.
    💻 Developer: Z (C, D) holds C networks of D = d·h + 2h + 1 numbers in units of the prior's SD; X is (n, d), or (C, n, d)
    with patients of its own for each network. W = width/√d·z, b = width·z, v = width/√h·z, c = width·z;
    returns relu(XW + b)v + c, shape (C, n). O(C·n·d·h).
    🔬 Technical: f(x) = c + Σⱼ vⱼ max(0, wⱼᵀx + bⱼ) with independent Normal priors of SD width/√fan-in on weights and width
    on biases, so that Var f(x) = s² + s⁴(‖x‖²/d + 1)/2 under the prior, whatever the number of hidden neurons (Neal 1996).

    Hand-derived: one input, one hidden neuron, width 1, z = (1, 0, 1, 0): x = 1 scores 1 and x = −1 scores 0; with
    width 2 every weight doubles and x = 1 scores 4. Over prior draws at ‖x‖²/d = 1 and width 1 the variance is 2.
    """
    X = np.asarray(X, float)
    W, b, v, c, _ = _bnn_parts(np.atleast_2d(np.asarray(Z, float)), X.shape[-1], hidden, width)
    return (np.maximum(X @ W + b, 0.0) @ v)[..., 0] + c


def bnn_logpost(Z, X, y, hidden: int = 8, width: float = 1.0):
    """Log posterior and its slope over all the weights of a network with one hidden layer, for yes/no diagnoses.

    🗣️ Plain: gives any complete set of weights a height: how well that network explains the past patients, less a charge
    for weights the prior finds unlikely. It also gives the uphill direction, which is what a sampler needs to walk.
    💻 Developer: Z, X, hidden and width as in bnn_logits; y is (n,) or (C, n) of 0/1. Back-propagation by hand: e = y − σ(f);
    dv = Hᵀe, D = e·vᵀ·1[XW + b > 0], dW = XᵀD; times the scales, less Z. Returns (values (C,), gradients (C, D)), the form
    metropolis and hmc take. About twice the cost of bnn_logits.
    🔬 Technical: log p(y, z) = Σᵢ[yᵢfᵢ − log(1 + e^fᵢ)] − ½‖z‖² − (D/2) log 2π, in whitened weights z ~ N(0, I), which puts
    every direction the patients leave open on a scale of 1. Not log-concave, and unchanged when hidden neurons swap
    places: at least h! equal peaks, so judge convergence on predictions, not on weights. ReLU makes it piecewise smooth.

    Hand-derived: one input, one hidden neuron, width 1, z = (1, 0, 1, 0), x = 1, y = 1: f = 1, value log σ(1) − 1 −
    2 log 2π = −4.98901582; slope (−0.73105858, 0.26894142, −0.73105858, 0.26894142).
    """
    Z, X, y = np.asarray(Z, float), np.asarray(X, float), np.asarray(y, float)
    W, b, v, c, scale = _bnn_parts(Z, X.shape[-1], hidden, width)
    A = X @ W + b
    H = np.maximum(A, 0.0)
    f = (H @ v)[..., 0] + c
    e = y - expit(f)
    D = e[..., None] * (A > 0) * v[:, None, :, 0]
    dW = np.swapaxes(np.broadcast_to(X, A.shape[:-1] + X.shape[-1:]), -1, -2) @ D
    grad = np.concatenate([dW.reshape(len(Z), -1), D.sum(1), (e[:, None] @ H)[:, 0], e.sum(1, keepdims=True)], 1)
    val = (y * f - np.logaddexp(0.0, f)).sum(1) - 0.5 * (Z ** 2).sum(1) - 0.5 * Z.shape[1] * LOG2PI
    return val, grad * scale - Z


def bnn_fit(X, y, hidden: int = 8, width: float = 8.0, step: float = 0.015, leaps: int = 80, draws: int = 400, burn: int = 200,
            chains: int = 4, keep: int = 50, seed: int = 42) -> dict:
    """A Bayesian neural network: many networks drawn in proportion to how well each explains the past patients.

    🗣️ Plain: ordinary training ends with one network. This walks among all the networks that fit the past patients, and
    keeps a few hundred of them. Where they agree about a new patient the past settled the matter; where they differ it did not.
    💻 Developer: hmc on bnn_logpost, every chain of every data set side by side. X (K, n, d) and y (K, n) train K separate
    posteriors, (n, d) one. Starts are prior draws; the first `burn` draws go; `keep` evenly spaced draws per chain stay.
    Returns {"Z" (chains·keep, K, D) for predicting, "chains" (K, chains, draws, D) for bnn_rhat, "accept" (K, chains),
    "hidden", "width"}. O((burn + draws)·leaps·K·chains·n·d·h); the step must shrink as width grows.
    🔬 Technical: full-batch HMC (Neal 1996; Izmailov et al. 2021) targets the exact posterior of this model, up to Monte
    Carlo error and whatever modes the chains miss. Exact for the model means for its prior and its likelihood: the chances
    are right on average over truths drawn from the prior, not for any one truth.

    Hand-derived: with no patients (n = 0) the posterior is the prior, and the kept networks' scores at ‖x‖²/d = 1 and
    width 1 have mean 0 and variance 2.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    X, y = (X[None], y[None]) if X.ndim == 2 else (X, y)
    K, d = len(X), X.shape[-1]
    Xs, ys = np.repeat(X, chains, 0), np.repeat(y, chains, 0)
    start = np.random.default_rng(seed).standard_normal((K * chains, d * hidden + 2 * hidden + 1))
    Z, acc = hmc(lambda z: bnn_logpost(z, Xs, ys, hidden, width), start, step, leaps, burn + draws, seed=seed + 1)
    Z = Z[:, burn:].reshape(K, chains, draws, -1)
    pick = np.linspace(0, draws - 1, keep).round().astype(int)
    return {"Z": np.moveaxis(Z[:, :, pick].reshape(K, chains * keep, -1), 1, 0), "chains": Z, "accept": acc.reshape(K, chains),
            "hidden": hidden, "width": width}


def bnn_predict_proba(fit: dict, X, logit: bool = False) -> np.ndarray:
    """The chance of diagnosis 1 that each kept network gives each patient: average them for the prediction.

    🗣️ Plain: every kept network gives its chance for every patient. The average is the Bayesian answer; how far the
    networks differ shows how much of the doubt comes from not knowing which of them is right.
    💻 Developer: returns (networks, K, n), the shape regularisation.reg_predict_proba gives for dropout passes, so the two can
    be scored alike; average over axis 0. X is (n, d) for all K data sets or (K, n, d); logit=True returns the scores before
    the squeeze into 0 to 1. O(networks·K·n·d·h), one network at a time.
    🔬 Technical: p(y* = 1 | x*, data) = ∫ σ(f(x*; z)) p(z | data) dz ≈ the mean over draws. Averaging chances is not
    averaging scores: the mean of σ(f) is nearer ½ than σ of the mean f whenever the draws differ symmetrically.

    Hand-derived: two networks of one input and one hidden neuron, width 1, z = (0, 0, 0, 1) and (0, 0, 0, −1): chances
    0.73105858 and 0.26894142 for any patient, 0.5 on average.
    """
    out = np.stack([bnn_logits(z, X, fit["hidden"], fit["width"]) for z in fit["Z"]])
    return out if logit else expit(out)


def bnn_rhat(fit: dict, X) -> np.ndarray:
    """Split R-hat of every patient's score: do the chains of one data set agree about this patient?

    🗣️ Plain: walkers that started from different random networks should end up giving a patient the same spread of scores.
    This compares them patient by patient, as two walkers may hold different weights and still say the same.
    💻 Developer: scores of all draws in order, then split_rhat over the chains; X as in bnn_predict_proba; returns (K, n).
    O(K·chains·draws·n·d·h): give it a few hundred patients.
    🔬 Technical: weights are not identified (hidden neurons can swap places), so R-hat on weights can be large for chains
    that define the same predictive distribution; it is computed on f(x), the quantity used.

    Hand-derived: four chains of independent prior draws give values within 0.03 of 1; shift one chain's output bias by 5 and it
    passes 1.5.
    """
    K, C, n, D = fit["chains"].shape
    X = np.asarray(X, float)
    f = np.stack([[bnn_logits(fit["chains"][k, c], X if X.ndim == 2 else X[k], fit["hidden"], fit["width"]) for c in range(C)] for k in range(K)])
    return split_rhat(np.moveaxis(f, -1, 1))


def doubt_split(p, weights=None, base: float = 2) -> dict:
    """How unsure the average of several networks is about a patient, and how much of that is the networks disagreeing.

    🗣️ Plain: an average chance of one half can come about in two ways. Every network says one half: the patient is a close
    call, and more networks like these will not help. Or half of them say yes and half say no: each is sure, and they
    contradict one another. The second part is the doubt that more past patients could remove.
    💻 Developer: p (networks, …) of chances, weights (networks,) if they do not count equally. Returns {"mean", "total" =
    H(mean), "within" = mean of H(p), "between" = total − within, "sd" of the chances}; H is probability.binary_entropy, so
    1 bit is complete doubt. O(size of p).
    🔬 Technical: H[E_w p] = E_w H[p] + I(y; w | x, data): expected data ("aleatoric") entropy plus the mutual information
    between the diagnosis and the weights ("epistemic"; BALD, Houlsby et al. 2011). Both depend on the model: "between" is
    small wherever every network the prior and the past patients allow gives the same answer, right or wrong.

    Hand-derived: chances 0.5 and 0.5: total 1, within 1, between 0. Chances 0 and 1: total 1, within 0, between 1. Chances ¼
    and ¾: total 1, within 0.81127812, between 0.18872188, SD 0.25. Weights (3, 1) on 0 and 1: mean ¼, total 0.81127812.
    """
    from .probability import binary_entropy
    p = np.asarray(p, float)
    w = np.full(len(p), 1.0 / len(p)) if weights is None else np.asarray(weights, float) / np.sum(weights)
    avg = lambda a: np.tensordot(w, a, 1)
    mean = avg(p)
    total, within = np.asarray(binary_entropy(np.clip(mean, 0, 1), base)), avg(np.asarray(binary_entropy(p, base)))
    return {"mean": mean, "total": total, "within": within, "between": np.maximum(total - within, 0.0),
            "sd": np.sqrt(np.maximum(avg((p - mean) ** 2), 0.0))}
