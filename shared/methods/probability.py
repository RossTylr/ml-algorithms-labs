"""shared.methods.probability — Bayes, distributions, information and estimation from scratch (module 00 probability,
information theory)."""
from __future__ import annotations

import math

import numpy as np
from scipy.special import betaincinv, expit, ndtr, ndtri

__all__ = ["posterior_positive", "natural_frequencies", "sequential_posterior", "binomial_pmf", "poisson_pmf",
           "entropy", "kl_divergence", "mutual_information", "binary_entropy", "bernoulli_kl", "gaussian_shift_posterior",
           "gaussian_shift_mi", "binned_mutual_information", "plugin_mi_bias", "mle_bernoulli", "map_bernoulli", "wald_interval", "beta_interval",
           "fit_distribution", "dist_pdf", "dist_cdf", "dist_ppf", "dist_sample", "ks_statistic", "ks_two_sample", "ks_bootstrap",
           "dkw_bound", "total_variation", "binomial_poisson_tv", "dispersion_index", "normal_cdf", "normal_ppf",
           "fit_family", "family_logpdf", "family_sf", "information_criteria", "normal_mix_cdf", "normal_mix_ppf"]


def posterior_positive(prevalence: float, sensitivity: float, specificity: float) -> float:
    """Probability of disease after a positive test (positive predictive value), by Bayes' rule.

    🗣️ Plain: of everyone who tests positive, how many truly have the condition. When the condition is rare, the false
    alarms from the many healthy people can outnumber the true cases.
    💻 Developer: sens·prev / (sens·prev + (1 − spec)·(1 − prev)); O(1).
    🔬 Technical: P(D | +) = P(+ | D)P(D) / P(+), with P(+) = P(+ | D)P(D) + P(+ | ¬D)P(¬D).

    Hand-derived: posterior_positive(0.01, 0.9, 0.95) = 0.009 / (0.009 + 0.0495) = 0.15384615.
    """
    tp = sensitivity * prevalence
    fp = (1 - specificity) * (1 - prevalence)
    return tp / (tp + fp)


def natural_frequencies(n: int, prevalence: float, sensitivity: float, specificity: float) -> dict:
    """Expected counts in each box of the two-by-two table for n people screened.

    🗣️ Plain: the same sums as Bayes' rule, said as "out of 1,000 people, 10 have it, 9 of them test positive…" —
    counts most people follow more easily than probabilities.
    💻 Developer: returns {"tp", "fn", "fp", "tn"} as floats (expected counts, not rounded); O(1).
    🔬 Technical: E[TP] = n·prev·sens, E[FN] = n·prev·(1 − sens), E[FP] = n·(1 − prev)·(1 − spec), E[TN] = n·(1 − prev)·spec.

    Hand-derived: natural_frequencies(1000, 0.01, 0.9, 0.95) = {tp 9, fn 1, fp 49.5, tn 940.5}.
    """
    sick, well = n * prevalence, n * (1 - prevalence)
    return {"tp": sick * sensitivity, "fn": sick * (1 - sensitivity), "fp": well * (1 - specificity), "tn": well * specificity}


def sequential_posterior(prior: float, results, sensitivity: float, specificity: float) -> list[float]:
    """Probability of disease after each test result in turn, each posterior the next prior.

    🗣️ Plain: a second positive test on the same person raises the probability further, as long as the two tests do not
    make the same mistakes.
    💻 Developer: odds ← odds · LR, with LR+ = sens/(1 − spec) for a positive and LR− = (1 − sens)/spec for a negative;
    returns one probability per result; O(len(results)).
    🔬 Technical: posterior odds = prior odds · Πᵢ LRᵢ, valid when results are conditionally independent given disease
    status — repeated tests on one sample usually are not.

    Hand-derived: sequential_posterior(0.01, [1, 1], 0.9, 0.95): LR+ = 18; odds 1/99 → 18/99 → 324/99, so
    probabilities 18/117 = 0.15384615 and 324/423 = 0.76595745.
    """
    odds = prior / (1 - prior)
    out = []
    for r in results:
        odds *= sensitivity / (1 - specificity) if r else (1 - sensitivity) / specificity
        out.append(odds / (1 + odds))
    return out


def binomial_pmf(k: int, n: int, p: float) -> float:
    """Probability of exactly k positives in n independent tests, each positive with probability p.

    🗣️ Plain: how likely each possible count of positives is, when every patient has the same chance.
    💻 Developer: comb(n, k) · p^k · (1 − p)^(n − k); O(min(k, n − k)).
    🔬 Technical: X ~ Binomial(n, p); mean np, variance np(1 − p).

    Hand-derived: binomial_pmf(2, 4, 0.5) = 6 / 16 = 0.375.
    """
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def poisson_pmf(k: int, lam: float) -> float:
    """Probability of exactly k arrivals in an interval with on-average lam arrivals.

    🗣️ Plain: how likely each count of ED arrivals in an hour is, when arrivals come independently at a steady rate.
    💻 Developer: exp(−lam) · lam^k / k!; O(k).
    🔬 Technical: X ~ Poisson(λ), mean = variance = λ; the limit of Binomial(n, λ/n) as n → ∞.

    Hand-derived: poisson_pmf(0, 2) = e^−2 = 0.13533528.
    """
    return math.exp(-lam) * lam ** k / math.factorial(k)


def entropy(p, base: float = 2) -> float:
    """Uncertainty of an outcome distribution, in bits by default.

    🗣️ Plain: how many yes/no questions, on average, it takes to learn the outcome; a coin flip needs one, a certain
    outcome needs none.
    💻 Developer: −Σ p log p over p > 0; O(k); p must sum to 1.
    🔬 Technical: H(X) = −Σₓ p(x) log_b p(x), maximised by the uniform distribution at log_b k.

    Hand-derived: entropy([0.5, 0.5]) = 1; entropy([1, 0]) = 0.
    """
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(base))


def kl_divergence(p, q, base: float = 2) -> float:
    """How much information is lost using q in place of the true distribution p.

    🗣️ Plain: the extra surprise, on average, of a risk model that believes q when outcomes really follow p; zero only
    when the two agree.
    💻 Developer: Σ p log(p/q) over p > 0; infinite if q is 0 where p is not; O(k).
    🔬 Technical: D_KL(p‖q) = Σₓ p(x) log_b(p(x)/q(x)) ≥ 0 (Gibbs), not symmetric in p and q.

    Hand-derived: kl_divergence([0.5, 0.5], [0.25, 0.75]) = 0.5·log₂2 + 0.5·log₂(2/3) = 0.20751875.
    """
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    if np.any(q[m] == 0):
        return float("inf")
    return float((p[m] * np.log(p[m] / q[m])).sum() / np.log(base))


def mutual_information(joint, base: float = 2) -> float:
    """How much knowing a test result reduces uncertainty about disease, from their joint table.

    🗣️ Plain: a test that always agrees with the disease removes all doubt; a test unrelated to it removes none.
    💻 Developer: joint is a 2-D table of probabilities summing to 1; Σ p(x,y) log(p(x,y)/(p(x)p(y))); O(cells).
    🔬 Technical: I(X;Y) = H(Y) − H(Y|X) = D_KL(p(x,y) ‖ p(x)p(y)) ≥ 0, zero iff X and Y are independent.

    Hand-derived: mutual_information([[0.5, 0], [0, 0.5]]) = 1; mutual_information([[0.25, 0.25], [0.25, 0.25]]) = 0.
    """
    J = np.asarray(joint, float)
    px, py = J.sum(1, keepdims=True), J.sum(0, keepdims=True)
    m = J > 0
    return float((J[m] * np.log(J[m] / (px @ py)[m])).sum() / np.log(base))


def binary_entropy(p, base: float = 2):
    """Uncertainty of a yes/no outcome that happens with probability p, for one p or an array of them.

    🗣️ Plain: how unsure we are whether one patient has the disease, given their chance of having it. Zero at a chance
    of 0 or 1; largest, 1 bit, at a chance of one half.
    💻 Developer: −p log p − (1 − p) log(1 − p), with 0 log 0 = 0; vectorised over p; O(len(p)).
    🔬 Technical: H_b(p) = H(Bernoulli(p)); concave on [0, 1], symmetric about ½, maximum log_b 2 (Shannon 1948, Fig. 7).

    Hand-derived: binary_entropy(0.5) = 1; binary_entropy(0.25) = ¼·2 + ¾·log₂(4/3) = 0.5 + 0.31127812 = 0.81127812.
    """
    p = np.asarray(p, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = (np.where(p > 0, -p * np.log(p), 0.0) + np.where(p < 1, -(1 - p) * np.log(1 - p), 0.0)) / np.log(base) + 0.0
    return h if h.ndim else float(h)


def bernoulli_kl(p, q, base: float = 2):
    """KL divergence of a model's yes/no chance q from the true chance p, patient by patient.

    🗣️ Plain: the extra surprise, on average, for a patient whose real chance of disease is p when a model says q.
    Zero when the two agree; no upper limit when the model says 0 or 1 and is wrong.
    💻 Developer: p log(p/q) + (1 − p) log((1 − p)/(1 − q)), with 0 log 0 = 0; inf where q is 0 or 1 and p is not;
    vectorised over p and q; O(n).
    🔬 Technical: D_KL(Bern(p) ‖ Bern(q)) ≥ 0, zero iff p = q, not symmetric. Averaged over patients,
    E_X D_KL(p(·|X) ‖ q(·|X)) = E[−log q(Y|X)] − H(Y|X): the expected log loss of q minus that of the truth.

    Hand-derived: bernoulli_kl(0.5, 0.25) = 0.5·log₂2 + 0.5·log₂(2/3) = 0.20751875; bernoulli_kl(0.3, 0) = inf.
    """
    p, q = np.broadcast_arrays(np.asarray(p, float), np.asarray(q, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0, p * np.log(p / q), 0.0)
        b = np.where(p < 1, (1 - p) * np.log((1 - p) / (1 - q)), 0.0)
    d = (a + b) / np.log(base)
    return d if d.ndim else float(d)


def gaussian_shift_posterior(x, shift, prevalence: float, sd=1.0):
    """Chance of disease given test values whose average moves up by `shift` with disease, by Bayes' rule.

    🗣️ Plain: if each test reading is a bell curve that sits `shift` higher in the ill than in the well, this turns one
    patient's readings into their chance of disease. A reading halfway between the two bell curves leaves the chance where
    the prevalence put it.
    💻 Developer: logit = logit(prevalence) + Σₖ (shiftₖ·xₖ − shiftₖ²/2)/sdₖ²; sigmoid; x is (n,) for one test or (n, k)
    for k tests; O(n·k).
    🔬 Technical: Xₖ | D = d ~ N(δₖd, σₖ²), independent given D. The log-likelihood ratio is linear in x, so
    P(D = 1 | x) = σ(logit π + Σₖ (δₖxₖ − δₖ²/2)/σₖ²).

    Hand-derived: x = 0.8, shift 1.6, prevalence 0.5: logit = 0 + 1.28 − 1.28 = 0 → 0.5. x = 1.6, shift 1.6,
    prevalence 0.2: logit = ln ¼ + 2.56 − 1.28 = −0.10629436 → 0.47345163.
    """
    x = np.asarray(x, float)
    x = x[:, None] if x.ndim == 1 else x
    d, s = np.broadcast_to(np.asarray(shift, float), x.shape[1:]), np.broadcast_to(np.asarray(sd, float), x.shape[1:])
    z = math.log(prevalence / (1 - prevalence)) + ((d * x - d ** 2 / 2) / s ** 2).sum(1)
    return expit(z)


def gaussian_shift_mi(shift, prevalence: float, cov=None, base: float = 2, n_grid: int = 4001) -> float:
    """Exact mutual information between disease and tests whose average shifts with disease, by numerical integration.

    🗣️ Plain: how many bits about disease a set of tests carries on average, when every reading is a bell curve that
    moves up with disease by a known amount. Two tests that copy each other carry no more than one.
    💻 Developer: Δ = √(δᵀΣ⁻¹δ) (Σ = identity when cov is None); s on a grid over [−10, Δ + 10];
    I = H_b(π) − ∫ ((1 − π)φ(s) + πφ(s − Δ)) H_b(σ(logit π + Δs − Δ²/2)) ds by the trapezoid rule; O(n_grid + k³).
    🔬 Technical: X | D = d ~ N(μ + δd, Σ). The log-likelihood ratio δᵀΣ⁻¹(x − μ) − Δ²/2 is sufficient for D, and
    S = δᵀΣ⁻¹(X − μ)/Δ has S | D = d ~ N(dΔ, 1), so I(D; X) = I(D; S) depends only on the Mahalanobis separation Δ and
    π. For small Δ, I ≈ π(1 − π)Δ²/(2 ln b).

    Hand-derived: shift 0 → 0. Shift 40 at prevalence 0.5 → 1 bit (the two bell curves do not overlap). Shift (1.6, 1.6)
    with cov [[1, 1], [1, 1.01]] (the second test is the first plus noise): Δ² = 100·(1.01 − 2 + 1)·2.56 = 2.56, the
    same as the first test alone.
    """
    d = np.atleast_1d(np.asarray(shift, float))
    S = np.eye(len(d)) if cov is None else np.atleast_2d(np.asarray(cov, float))
    delta = math.sqrt(float(d @ np.linalg.solve(S, d)))
    s = np.linspace(-10, delta + 10, n_grid)
    phi = lambda u: np.exp(-u ** 2 / 2) / math.sqrt(2 * math.pi)  # noqa: E731
    dens = (1 - prevalence) * phi(s) + prevalence * phi(s - delta)
    post = expit(math.log(prevalence / (1 - prevalence)) + delta * s - delta ** 2 / 2)
    h_cond = np.trapezoid(dens * binary_entropy(post, base), s)
    return max(0.0, float(binary_entropy(prevalence, base) - h_cond))


def binned_mutual_information(x, y, n_bins: int = 10, base: float = 2) -> float:
    """Plug-in estimate of the mutual information between a continuous test and a 0/1 outcome, from equal-count bins.

    🗣️ Plain: sort the patients by their test value into groups of equal size, see how far the disease rate differs
    between the groups, and turn that into bits. With few patients, chance alone makes the groups differ, so a useless
    test still scores above zero.
    💻 Developer: edges = quantiles of x at k/n_bins; bin = searchsorted(edges, x); joint = counts / n
    (n_bins × outcome values); mutual_information(joint); O(n log n) time, O(n) memory.
    🔬 Technical: Î = I(p̂), the mutual information of the empirical joint of (bin(X), Y). With fixed edges its population
    value is ≤ I(X; Y) (data processing). In samples it is biased upward: under independence E[Î] ≈
    (B − 1)(C − 1)/(2n ln b) (plugin_mi_bias).

    Hand-derived: x = [1, 2, 3, 4], n_bins = 2: y = [0, 0, 1, 1] → each bin is pure → 1 bit; y = [0, 1, 0, 1] → each bin
    is half and half → 0.
    """
    x, y = np.asarray(x, float), np.asarray(y)
    edges = np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1])
    b = np.searchsorted(edges, x, side="right")
    _, yc = np.unique(y, return_inverse=True)
    joint = np.zeros((n_bins, yc.max() + 1))
    np.add.at(joint, (b, yc), 1)
    return mutual_information(joint / len(x), base)


def plugin_mi_bias(n: int, kx: int, ky: int, base: float = 2) -> float:
    """The plug-in mutual information two unrelated variables score on average, from chance alone.

    🗣️ Plain: the score a useless test gets just because the sample is finite. It shrinks as patients are added and
    grows with the number of groups the test is cut into.
    💻 Developer: (kx − 1)(ky − 1) / (2n ln b); O(1).
    🔬 Technical: under independence 2n ln(b)·Î is the G-statistic, asymptotically χ² on (kx − 1)(ky − 1) degrees of
    freedom, so E[Î] ≈ (kx − 1)(ky − 1)/(2n ln b) and SD[Î] ≈ √(2(kx − 1)(ky − 1))/(2n ln b) (Miller 1955).

    Hand-derived: plugin_mi_bias(2000, 10, 2) = 9 / (4000 ln 2) = 0.00324598.
    """
    return (kx - 1) * (ky - 1) / (2 * n * math.log(base))


def mle_bernoulli(x) -> float:
    """Maximum-likelihood estimate of a rate from 0/1 outcomes: the observed proportion.

    🗣️ Plain: the best single guess of a test's true positive rate is the share of diseased patients it caught.
    💻 Developer: mean(x); O(n).
    🔬 Technical: argmax_θ Πᵢ θ^xᵢ(1 − θ)^(1 − xᵢ) = Σxᵢ / n; unbiased, variance θ(1 − θ)/n.

    Hand-derived: mle_bernoulli([1, 0, 1, 1]) = 3/4 = 0.75.
    """
    return float(np.mean(np.asarray(x, float)))


def map_bernoulli(x, a: float, b: float) -> float:
    """Most probable rate after combining 0/1 outcomes with a Beta(a, b) prior.

    🗣️ Plain: start from what earlier studies suggest, then let the new patients pull the estimate; with few patients
    the prior matters, with many it fades.
    💻 Developer: (k + a − 1) / (n + a + b − 2), k = sum(x); O(n); a = b = 1 gives the MLE.
    🔬 Technical: the mode of the Beta(a + k, b + n − k) posterior; defined for a + k > 1 and b + n − k > 1.

    Hand-derived: map_bernoulli([1, 0, 1, 1], 2, 2) = (3 + 1) / (4 + 2) = 0.66666667.
    """
    x = np.asarray(x, float)
    return float((x.sum() + a - 1) / (len(x) + a + b - 2))


def wald_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """The usual "estimate plus or minus about two standard errors" range for a rate seen in k of n patients.

    🗣️ Plain: take the share caught, then widen it either side by how much that share would wobble between samples
    of the same size. The wobble is worked out from the share itself, so if every patient was caught (or none was) the
    range shrinks to a single point.
    💻 Developer: p = k/n; h = z·√(p(1 − p)/n); return (p − h, p + h). O(1). Not clipped to [0, 1].
    🔬 Technical: θ̂ ± z·I(θ̂)^(−1/2), with I(θ) = n/(θ(1 − θ)) the Fisher information of n Bernoulli trials; coverage
    tends to 1 − α as n → ∞ for fixed 0 < θ < 1; zero width at k ∈ {0, n}.

    Hand-derived: wald_interval(3, 4) = 0.75 ± 1.959964·√(0.1875/4) = 0.75 ± 0.42434465 = (0.32565535, 1.17434465);
    wald_interval(4, 4) = (1, 1).
    """
    p = k / n
    h = z * math.sqrt(p * (1 - p) / n)
    return p - h, p + h


def beta_interval(a: float, b: float, level: float = 0.95) -> tuple[float, float]:
    """Equal-tailed credible interval of a Beta(a, b) distribution: after a prior and some patients, the range that
    holds the true rate with probability `level`.

    🗣️ Plain: once earlier evidence and the new patients are combined into one curve of belief about the true rate,
    this is the range that holds the rate with the stated chance, cutting equal chances off each end. It stays wide
    when few patients were seen, even if every one was caught.
    💻 Developer: (betaincinv(a, b, (1 − level)/2), betaincinv(a, b, (1 + level)/2)) via scipy.special. O(1). With a
    Beta(a₀, b₀) prior and k of n caught, call beta_interval(a₀ + k, b₀ + n − k).
    🔬 Technical: (I⁻¹(α/2; a, b), I⁻¹(1 − α/2; a, b)), α = 1 − level, I the regularised incomplete beta function (the
    Beta CDF); the posterior of a Bernoulli rate under a Beta(a₀, b₀) prior is Beta(a₀ + k, b₀ + n − k).

    Hand-derived: beta_interval(1, 1, 0.9) = (0.05, 0.95); Beta(2, 1) has CDF x², so beta_interval(2, 1) =
    (√0.025, √0.975) = (0.15811388, 0.98742088).
    """
    return float(betaincinv(a, b, (1 - level) / 2)), float(betaincinv(a, b, (1 + level) / 2))


# ── distributions and sampling (00.03.02) ──────────────────────────────────────────────────────────────────────────
DISTRIBUTIONS = ("lognormal", "exponential")


def fit_distribution(x, family: str) -> tuple[float, ...]:
    """Maximum-likelihood parameters of a named distribution fitted to positive values such as lengths of stay.

    🗣️ Plain: pick, from all curves of one shape, the one under which the stays we saw were most likely. For the
    log-normal that is the average and the spread of the logged stays; for the exponential it is one over the average
    stay.
    💻 Developer: "lognormal" → (mean(log x), std(log x, ddof=0)); "exponential" → (1 / mean(x),); O(n), O(1) memory
    beyond the logs.
    🔬 Technical: log-normal MLE μ̂ = (1/n)Σ ln xᵢ, σ̂² = (1/n)Σ(ln xᵢ − μ̂)² (biased, ddof 0); exponential MLE
    λ̂ = n / Σxᵢ. Both assume the xᵢ are independent draws from one member of the family.

    Hand-derived: fit_distribution([1, e²], "lognormal") = (1, 1) (logs 0 and 2); fit_distribution([2, 4],
    "exponential") = (1/3,) = (0.33333333,).
    """
    x = np.asarray(x, float)
    if family == "lognormal":
        lx = np.log(x)
        return float(lx.mean()), float(lx.std())
    if family == "exponential":
        return (float(1 / x.mean()),)
    raise ValueError(f"family must be one of {DISTRIBUTIONS}")


def dist_pdf(x, family: str, params) -> np.ndarray:
    """Density of the fitted distribution at x: how crowded the stays are around each value.

    🗣️ Plain: the height of the fitted curve; the area under it between two days is the share of patients whose stay
    ends between them.
    💻 Developer: lognormal φ((ln x − μ)/σ) / (xσ); exponential λe^{−λx}; vectorised, O(len(x)); x ≤ 0 gives 0.
    🔬 Technical: f = F′; for LN(μ, σ²), f(x) = exp(−(ln x − μ)²/(2σ²)) / (xσ√(2π)); for Exp(λ), f(x) = λe^{−λx}.

    Hand-derived: dist_pdf(1, "lognormal", (0, 1)) = 1/√(2π) = 0.39894228; dist_pdf(0, "exponential", (2,)) = 0 (x ≤ 0)
    and dist_pdf(1, "exponential", (2,)) = 2e⁻² = 0.27067057.
    """
    x = np.asarray(x, float)
    pos = x > 0
    safe = np.where(pos, x, 1.0)
    if family == "lognormal":
        mu, sigma = params
        out = np.exp(-((np.log(safe) - mu) ** 2) / (2 * sigma ** 2)) / (safe * sigma * math.sqrt(2 * math.pi))
    elif family == "exponential":
        out = params[0] * np.exp(-params[0] * safe)
    else:
        raise ValueError(f"family must be one of {DISTRIBUTIONS}")
    return np.where(pos, out, 0.0)


def dist_cdf(x, family: str, params) -> np.ndarray:
    """Share of the fitted distribution at or below x: the cumulative distribution function (CDF).

    🗣️ Plain: under the fitted curve, the share of patients discharged by day x; one minus it is the share still in
    hospital after x days.
    💻 Developer: lognormal Φ((ln x − μ)/σ); exponential 1 − exp(−λx); vectorised, O(len(x)); x ≤ 0 gives 0.
    🔬 Technical: F(x) = Φ((ln x − μ)/σ) for LN(μ, σ²); F(x) = 1 − e^{−λx} for Exp(λ); both continuous on (0, ∞).

    Hand-derived: dist_cdf(1, "lognormal", (0, 1)) = Φ(0) = 0.5; dist_cdf(ln 2, "exponential", (1,)) = 1 − 1/2 = 0.5.
    """
    x = np.asarray(x, float)
    pos = x > 0
    safe = np.where(pos, x, 1.0)
    if family == "lognormal":
        mu, sigma = params
        out = ndtr((np.log(safe) - mu) / sigma)
    elif family == "exponential":
        out = 1 - np.exp(-params[0] * safe)
    else:
        raise ValueError(f"family must be one of {DISTRIBUTIONS}")
    return np.where(pos, out, 0.0)


def dist_ppf(q, family: str, params) -> np.ndarray:
    """The value below which a share q of the fitted distribution lies: the inverse of dist_cdf (the quantile).

    🗣️ Plain: the stay within which a share q of patients go home; q = 0.9 gives the stay that only one patient in ten
    exceeds. Fed random shares between 0 and 1, it makes up stays with the fitted shape: that is sampling.
    💻 Developer: lognormal exp(μ + σ·Φ⁻¹(q)); exponential −ln(1 − q)/λ; vectorised, O(len(q)).
    🔬 Technical: F⁻¹(q) = inf{x : F(x) ≥ q}; if U ~ Uniform(0, 1) then F⁻¹(U) ~ F (inverse-transform sampling).

    Hand-derived: dist_ppf(0.5, "lognormal", (0, 1)) = e⁰ = 1; dist_ppf(0.5, "exponential", (1,)) = ln 2 = 0.69314718.
    """
    q = np.asarray(q, float)
    if family == "lognormal":
        mu, sigma = params
        return np.exp(mu + sigma * ndtri(q))
    if family == "exponential":
        return -np.log1p(-q) / params[0]
    raise ValueError(f"family must be one of {DISTRIBUTIONS}")


def dist_sample(n: int, family: str, params, seed: int = 42, decimals: int | None = None) -> np.ndarray:
    """n made-up values from the fitted distribution by inverse-transform sampling, optionally rounded like the records.

    🗣️ Plain: draw n random shares between 0 and 1 and read off the stay each one corresponds to on the fitted curve;
    with decimals=1 the made-up stays are rounded to a tenth of a day, as the admission records are.
    💻 Developer: dist_ppf(default_rng(seed).random(n)), then np.round(·, decimals) if given; O(n) time and memory.
    🔬 Technical: Xᵢ = F⁻¹(Uᵢ) with Uᵢ i.i.d. Uniform(0, 1), so Xᵢ i.i.d. ~ F; rounding maps F to its discretisation.

    Hand-derived: dist_sample(3, "exponential", (1,), seed=0) = −ln(1 − u) for the first three u of
    np.random.default_rng(0).random(); the mean of 200,000 draws from exponential rate 2 is 0.5 to within 0.005.
    """
    u = np.random.default_rng(seed).random(n)
    x = dist_ppf(u, family, params)
    return np.round(x, decimals) if decimals is not None else x


def ks_statistic(x, cdf) -> float:
    """Largest vertical gap between a sample's empirical CDF and a model's CDF (the Kolmogorov–Smirnov distance).

    🗣️ Plain: line the patients up by length of stay. At each one, compare the share of patients seen so far with the
    share the model says should have gone home by then. Report the worst gap: 0 is a perfect match, 1 the worst.
    💻 Developer: sort x, F = cdf(x); D = max(max(i/n − Fᵢ), max(Fᵢ − (i − 1)/n)), i = 1..n; ties need no special case;
    O(n log n) time, O(n) memory.
    🔬 Technical: Dₙ = sup_x |Fₙ(x) − F(x)|; for continuous F the supremum is attained at a jump of Fₙ, from one side.

    Hand-derived: against Uniform(0, 1) (cdf t ↦ t), ks_statistic([0.5]) = max(1 − 0.5, 0.5 − 0) = 0.5 and
    ks_statistic([0.25, 0.75]) = max(0.5 − 0.25, 1 − 0.75, 0.25 − 0, 0.75 − 0.5) = 0.25.
    """
    x = np.sort(np.asarray(x, float))
    n = len(x)
    F = np.asarray(cdf(x), float)
    i = np.arange(1, n + 1)
    return float(max((i / n - F).max(), (F - (i - 1) / n).max()))


def ks_two_sample(x, y) -> float:
    """Largest gap between the empirical CDFs of two samples (two-sample Kolmogorov–Smirnov distance).

    🗣️ Plain: for every possible stay, compare the share of each group of patients who had gone home by then; report the
    worst difference. Used here to ask how far a sample of n stays is from a very large reference sample.
    💻 Developer: between two neighbouring distinct values u_j < u_{j+1} of x the curve F_x is flat, so the gap there is
    largest at F_y(u_j) or just before u_{j+1}; both come from searchsorted into sorted y. O(m log m) to sort y (skipped
    when y is already sorted) plus O(n log m); pass the small sample as x and a large reference as y.
    🔬 Technical: D = sup_t |F_x(t) − F_y(t)|; both are right-continuous step functions, so D is the larger of
    |F_x(u_j) − F_y(u_j)|, |F_x(u_j) − F_y(u_{j+1}−)|, F_y(u_1−) and 1 − F_y(u_k). Exact with ties.

    Hand-derived: ks_two_sample([1, 2], [2, 3]) = 0.5 (at 1: 0.5 against 0; at 2: 1 against 0.5; at 3: 1 against 1);
    ks_two_sample([1, 1], [1]) = 0.
    """
    x = np.sort(np.asarray(x, float))
    y = np.asarray(y, float)
    if np.any(np.diff(y) < 0):
        y = np.sort(y)
    u = np.unique(x)
    fx = np.searchsorted(x, u, side="right") / len(x)
    fy = np.searchsorted(y, u, side="right") / len(y)
    fy_left = np.searchsorted(y, u, side="left") / len(y)
    gaps = [np.abs(fx - fy).max(), np.abs(fx[:-1] - fy_left[1:]).max() if len(u) > 1 else 0.0, fy_left[0], 1 - fy[-1]]
    return float(max(gaps))


def ks_bootstrap(x, family: str, n_boot: int = 500, seed: int = 42, decimals: int | None = None):
    """Goodness of fit by parametric bootstrap: the KS distance of x from its own fitted family, and how often samples
    truly drawn from that fit, refitted the same way, land at least as far from their own fit.

    🗣️ Plain: suppose the stays really did come from the fitted curve. Make up many hospitals of the same size from it,
    fit each one the same way, and see how often a made-up hospital looks as unlike its curve as the real one does. A
    small share says the shape is wrong; a large share says this many patients cannot tell.
    💻 Developer: θ̂ = fit(x); D = ks(x, cdf(θ̂)); for b in 1..B: x_b = sample(n, θ̂, seed + b, decimals),
    D_b = ks(x_b, cdf(fit(x_b))); p = (1 + #{D_b ≥ D}) / (B + 1). Returns (D, p, D_b array). O(B·n log n) time,
    O(n + B) memory.
    🔬 Technical: with θ estimated from the same data the Kolmogorov null distribution of D is wrong (too wide:
    Lilliefors); refitting each replicate approximates the null law of D under H₀: X ~ F_θ for some θ. Rounding the
    replicates to the records' precision (decimals) keeps the null matched to discretised data.

    Hand-derived: ks_bootstrap([1, 1, 1, 1], "exponential"): fitted rate 1, F(1) = 1 − e⁻¹, the empirical CDF jumps from
    0 to 1 at 1, so D = max(1 − 0.63212056, 0.63212056 − 0) = 0.63212056; four equal stays are rare under an exponential,
    so p < 0.05.
    """
    x = np.asarray(x, float)
    theta = fit_distribution(x, family)
    d = ks_statistic(x, lambda t: dist_cdf(t, family, theta))
    null = np.empty(n_boot)
    for b in range(n_boot):
        xb = dist_sample(len(x), family, theta, seed=seed + b + 1, decimals=decimals)
        tb = fit_distribution(xb, family)
        null[b] = ks_statistic(xb, lambda t: dist_cdf(t, family, tb))
    return d, float((1 + (null >= d).sum()) / (n_boot + 1)), null


def dkw_bound(n: int, alpha: float = 0.05) -> float:
    """Distribution-free width ε such that a sample's empirical CDF stays within ε of the truth everywhere, with
    probability at least 1 − alpha (the Dvoretzky–Kiefer–Wolfowitz inequality).

    🗣️ Plain: whatever the shape of the stays, with n patients the share discharged by any day is off by at most this
    much in 95 hospitals out of 100. Four times the patients halves it.
    💻 Developer: sqrt(ln(2/alpha) / (2n)); O(1).
    🔬 Technical: P(sup_x |Fₙ(x) − F(x)| > ε) ≤ 2e^{−2nε²} (Massart's constant), so ε = √(ln(2/α)/(2n)); holds for
    every F, exact for none.

    Hand-derived: dkw_bound(1, 0.05) = √(ln 40 / 2) = √1.84443973 = 1.35810152; dkw_bound(4) = 0.67905076.
    """
    return math.sqrt(math.log(2 / alpha) / (2 * n))


def total_variation(p, q) -> float:
    """Total variation distance: the largest difference two distributions can give the probability of any one event.

    🗣️ Plain: compare two forecasts of the same count, bar by bar; half the total mismatch is the most they can
    disagree on the chance of anything, such as "a day with nine or more admissions".
    💻 Developer: 0.5 · Σ|p − q| over a shared support; both must sum to 1; O(k).
    🔬 Technical: d_TV(P, Q) = sup_A |P(A) − Q(A)| = ½ Σₖ |pₖ − qₖ| ∈ [0, 1].

    Hand-derived: total_variation([0.5, 0.5], [0.25, 0.75]) = 0.5 · (0.25 + 0.25) = 0.25.
    """
    p, q = np.asarray(p, float), np.asarray(q, float)
    return float(0.5 * np.abs(p - q).sum())


def binomial_poisson_tv(n: int, p: float) -> tuple[float, float]:
    """Total variation distance between Binomial(n, p) and Poisson(np), with Le Cam's upper bound np².

    🗣️ Plain: count events among n chances, each with the same small probability p. The Poisson forecast of that count
    needs only the average np; this says how far it can be from the exact count's forecast. The rarer each event, the
    closer.
    💻 Developer: pmfs in log space (lgamma) for k = 0..K, K = min(n, ⌈np + 20√(np) + 20⌉); TV = ½(Σ|bₖ − πₖ| + both
    tails beyond K); returns (tv, n·p²). O(K) time and memory.
    🔬 Technical: d_TV(Bin(n, p), Poi(np)) ≤ np² (Le Cam 1960); with λ = np fixed the bound is λ²/n → 0 as n → ∞, which
    is the Poisson limit of the binomial.

    Hand-derived: binomial_poisson_tv(1, 0.5): Binomial {0.5, 0.5}; Poisson(0.5) {0.60653066, 0.30326533, rest
    0.09020401}; TV = ½(0.10653066 + 0.19673467 + 0.09020401) = 0.19673467; bound 0.25.
    """
    lam = n * p
    K = int(min(n, math.ceil(lam + 20 * math.sqrt(lam) + 20)))
    k = np.arange(K + 1)
    lg = np.vectorize(math.lgamma)
    if p >= 1:
        b = (k == n).astype(float)
    else:
        b = np.exp(lg(n + 1) - lg(k + 1) - lg(n - k + 1) + k * math.log(p) + (n - k) * math.log1p(-p)) if p > 0 \
            else (k == 0).astype(float)
    pi = np.exp(-lam + k * math.log(lam) - lg(k + 1)) if lam > 0 else (k == 0).astype(float)
    tv = 0.5 * (np.abs(b - pi).sum() + max(0.0, 1 - b.sum()) + max(0.0, 1 - pi.sum()))
    return float(tv), float(n * p * p)


def dispersion_index(counts) -> float:
    """Variance of a set of counts divided by their mean: 1 for a Poisson count, above 1 when the rate itself varies.

    🗣️ Plain: if admissions arrive independently at one steady rate, the day-to-day spread in counts is fixed by the
    average; a ratio well above 1 means some days run at a higher rate than others.
    💻 Developer: var(counts, ddof=1) / mean(counts); O(n).
    🔬 Technical: D = s²/x̄; for i.i.d. Poisson counts E[s²] = E[x̄] = λ, and (n − 1)D is approximately χ²ₙ₋₁; a
    mixture of Poisson rates gives Var = E[λ] + Var(λ) > E[λ].

    Hand-derived: dispersion_index([2, 4, 6]) = 4 / 4 = 1; dispersion_index([0, 0, 6]) = 12 / 2 = 6.
    """
    c = np.asarray(counts, float)
    return float(c.var(ddof=1) / c.mean())


# ── the Normal curve (02.01.01) ─────────────────────────────────────────────────────────────────────────────────────
def normal_cdf(x, mu: float = 0.0, sd: float = 1.0):
    """Share of a Normal(mu, sd²) curve at or below x — over the whole real line, negative values included.

    🗣️ Plain: under the bell-shaped Normal curve with this average and spread, the share of patients whose value is x
    or less. Fitted to stays in hospital, it gives a share for stays below 0 days too, which no patient can have.
    💻 Developer: Φ((x − mu)/sd) via scipy.special.ndtr; vectorised, O(len(x)). Unlike dist_cdf it does not set
    x ≤ 0 to 0, so a Normal fitted to stays shows the share it puts on impossible negative stays.
    🔬 Technical: F(x) = Φ((x − μ)/σ), Φ(z) = ½[1 + erf(z/√2)]; support ℝ. 1 − F(x) is the upper-tail share.

    Hand-derived: normal_cdf(0) = 0.5; normal_cdf(7, 7, 4) = 0.5; normal_cdf(1.959964) = 0.975 (to 6 places).
    """
    return ndtr((np.asarray(x, float) - mu) / sd)


def normal_ppf(q, mu: float = 0.0, sd: float = 1.0):
    """The value below which a share q of a Normal(mu, sd²) curve lies: the inverse of normal_cdf.

    🗣️ Plain: the value that a share q of patients would fall at or below if the values followed the bell curve;
    q = 0.95 gives the value only one patient in twenty would exceed.
    💻 Developer: mu + sd · Φ⁻¹(q) via scipy.special.ndtri; vectorised, O(len(q)). Used for Normal Q-Q plots: sorted
    values against normal_ppf((i − 0.5)/n).
    🔬 Technical: F⁻¹(q) = μ + σΦ⁻¹(q); Φ⁻¹(0.975) = 1.959964, Φ⁻¹(0.95) = 1.644854.

    Hand-derived: normal_ppf(0.5) = 0; normal_ppf(0.975) = 1.959964 (to 6 places); normal_ppf(0.5, 7, 4) = 7.
    """
    return mu + sd * ndtri(np.asarray(q, float))


def normal_mix_cdf(x, weights, mu, sd):
    """Share of a weighted mix of Normal curves at or below x.

    🗣️ Plain: two forecasts of the same reading, each a bell curve, believed to different degrees. This is the chance the
    reading comes out at x or lower when both are kept and each counts by how far it is believed.
    💻 Developer: Σ_k weights[..., k]·Φ((x − mu[..., k])/sd[..., k]); the last axis runs over the curves and the rest
    broadcast against x. O(size × curves).
    🔬 Technical: F(x) = Σ_k w_k Φ((x − μ_k)/σ_k), w_k ≥ 0, Σw_k = 1: the distribution function of a finite Normal mixture,
    not of one Normal with the averaged mean and variance.

    Hand-derived: equal shares of N(−1, 1) and N(1, 1): at 0, ½(Φ(1) + Φ(−1)) = 0.5; at 1, ½(Φ(2) + Φ(0)) =
    ½(0.97724987 + 0.5) = 0.73862493.
    """
    return np.sum(np.asarray(weights, float) * ndtr((np.asarray(x, float)[..., None] - mu) / sd), axis=-1)


def normal_mix_ppf(q: float, weights, mu, sd, n_iter: int = 60):
    """The value below which a share q of a weighted mix of Normal curves lies: the inverse of normal_mix_cdf.

    🗣️ Plain: the limit a reading falls below with chance q when several forecasts are kept side by side. Taking it at
    0.025 and 0.975 gives the band that should hold 95 readings in 100, lopsided or wide if the forecasts disagree.
    💻 Developer: bisection, vectorised over every leading axis: the answer lies between the smallest and the largest of
    the curves' own quantiles, and each of n_iter halvings costs one normal_mix_cdf. NaN inputs give NaN.
    🔬 Technical: F is continuous and strictly increasing, and min_k F_k⁻¹(q) ≤ F⁻¹(q) ≤ max_k F_k⁻¹(q) because F is a
    weighted average of the F_k; the error after r halvings is at most the bracket's width over 2^r.

    Hand-derived: equal shares of N(−1, 1) and N(1, 1): the value at q = 0.5 is 0 and at q = 0.73862493 is 1. With one
    curve it is normal_ppf: q = 0.975 gives 1.959964.
    """
    w, mu, sd = np.broadcast_arrays(np.asarray(weights, float), np.asarray(mu, float), np.asarray(sd, float))
    each = mu + sd * ndtri(q)
    lo, hi = each.min(-1), each.max(-1)
    for _ in range(n_iter):
        mid = (lo + hi) / 2
        below = normal_mix_cdf(mid, w, mu, sd) < q
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return (lo + hi) / 2


# ── five families for a length of stay, compared by likelihood (02.03.01) ───────────────────────────────────────────
LOS_FAMILIES = ("exponential", "gamma", "weibull", "lognormal", "normal")
N_PARAMS = {"exponential": 1, "gamma": 2, "weibull": 2, "lognormal": 2, "normal": 2}
_LOG2PI = math.log(2 * math.pi)


def _check_family(family: str) -> None:
    if family not in LOS_FAMILIES:
        raise ValueError(f"family must be one of {LOS_FAMILIES}")


def fit_family(x, family: str) -> tuple[float, ...]:
    """Maximum-likelihood parameters of one of five families fitted to stays: exponential, gamma, Weibull, log-normal
    or Normal.

    🗣️ Plain: from every curve of one shape, pick the one under which the stays we saw were most likely. Each shape is
    a different guess about how stays are spread: the exponential says the chance of going home is the same every day;
    the gamma and the Weibull let that chance rise or fall with time in hospital; the log-normal says the logged stay is
    bell-shaped; the Normal says the stay itself is.
    💻 Developer: exponential (rate,) = (1/x̄,); gamma (shape k, rate β): Newton on ln k − ψ(k) = ln x̄ − mean(ln x) from
    Minka's start, β = k/x̄; weibull (shape k, scale λ): root of Σwᵢ ln yᵢ − 1/k = 0 by Brent's method with
    yᵢ = xᵢ/geomean(x), wᵢ ∝ yᵢᵏ (log-sum-exp, no overflow), λ = geomean(x)·mean(yᵏ)^{1/k}; lognormal (μ, σ) and normal
    (μ, σ) are the mean and ddof-0 SD of ln x and of x. O(n) per iteration, O(n) memory.
    🔬 Technical: each maximises ℓ(θ) = Σ ln f(xᵢ; θ) over the family. Gamma: ∂ℓ/∂β = 0 gives β = k/x̄, leaving the
    profile score ln k − ψ(k) = s, s = ln x̄ − (1/n)Σ ln xᵢ ≥ 0 (Jensen), whose left side falls monotonically from ∞ to 0,
    so the root is unique when s > 0. Weibull: ∂ℓ/∂λ = 0 gives λᵏ = (1/n)Σxᵢᵏ; the profile score
    Σxᵢᵏ ln xᵢ / Σxᵢᵏ − 1/k − (1/n)Σ ln xᵢ is increasing in k, so its root is unique unless all xᵢ are equal. All assume
    i.i.d. draws from one member of the family.

    Hand-derived: fit_family([1, 2, 3], "normal") = (2, √(2/3)) = (2, 0.81649658). fit_family([1, e²], "gamma"):
    s = ln((1 + e²)/2) − 1 = 0.43378083, the root of ln k − ψ(k) = s is k = 1.29393337, β = k/4.19452805 = 0.30848128.
    fit_family([1, e], "weibull"): ln yᵢ = ∓½, so the score is ½·tanh(k/2) = 1/k, k = 2.39935728, and
    λ = e^{½}·cosh(k/2)^{1/k} = 2.11134465.
    """
    _check_family(family)
    x = np.asarray(x, float)
    if family in DISTRIBUTIONS:
        return fit_distribution(x, family)
    if family == "normal":
        return float(x.mean()), float(x.std())
    lx = np.log(x)
    if family == "gamma":
        from scipy.special import digamma, polygamma
        m = float(x.mean())
        s = math.log(m) - float(lx.mean())
        k = (3 - s + math.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
        for _ in range(100):
            step = (math.log(k) - digamma(k) - s) / (1 / k - polygamma(1, k))
            k = k - step if k - step > 0 else k / 2
            if abs(step) < 1e-13 * k:
                break
        return float(k), float(k / m)
    from scipy.optimize import brentq
    from scipy.special import logsumexp
    c = float(lx.mean())
    ly = lx - c
    if np.ptp(ly) == 0:
        raise ValueError("a Weibull fit needs at least two distinct values")

    def score(k):
        a = k * ly
        w = np.exp(a - a.max())
        return float((w * ly).sum() / w.sum() - 1 / k)

    k = brentq(score, 1e-3, 1e3, xtol=1e-14, rtol=1e-14)
    return float(k), float(math.exp(c + (logsumexp(k * ly) - math.log(len(x))) / k))


def family_logpdf(x, family: str, params) -> np.ndarray:
    """Log of the fitted density at each x: how well the fitted curve expected each patient's stay.

    🗣️ Plain: the height of the fitted curve at a patient's stay, on a log scale. A stay the curve expected scores
    near the top; a stay the curve thought almost impossible scores a large negative number. Adding them over patients
    gives the log-likelihood, the fit's total score.
    💻 Developer: closed forms, vectorised, O(len(x)); positive families return −inf at x ≤ 0. exponential ln λ − λx;
    gamma k ln β − ln Γ(k) + (k − 1) ln x − βx; weibull ln k − ln λ + (k − 1)(ln x − ln λ) − (x/λ)ᵏ; lognormal
    −ln x − ln σ − ½ln 2π − (ln x − μ)²/(2σ²); normal −ln σ − ½ln 2π − (x − μ)²/(2σ²).
    🔬 Technical: ln f(x; θ) for the parameterisations of fit_family: Exp(rate λ), Gamma(shape k, rate β),
    Weibull(shape k, scale λ), LN(μ, σ²), N(μ, σ²). ℓ(θ) = Σ ln f(xᵢ; θ).

    Hand-derived: family_logpdf(1, "gamma", (2, 1)) = ln(1·e⁻¹) = −1; family_logpdf(1, "weibull", (2, 1)) = ln 2 − 1 =
    −0.30685282; family_logpdf(0, "normal", (0, 1)) = family_logpdf(1, "lognormal", (0, 1)) = −½ln 2π = −0.91893853;
    family_logpdf(1, "exponential", (2,)) = ln 2 − 2 = −1.30685282; family_logpdf(0, "gamma", (2, 1)) = −inf.
    """
    _check_family(family)
    x = np.asarray(x, float)
    if family == "normal":
        mu, sd = params
        return -math.log(sd) - 0.5 * _LOG2PI - 0.5 * ((x - mu) / sd) ** 2
    from scipy.special import gammaln
    pos = x > 0
    safe = np.where(pos, x, 1.0)
    lx = np.log(safe)
    if family == "exponential":
        out = math.log(params[0]) - params[0] * safe
    elif family == "gamma":
        k, rate = params
        out = k * math.log(rate) - gammaln(k) + (k - 1) * lx - rate * safe
    elif family == "weibull":
        k, lam = params
        z = lx - math.log(lam)
        out = math.log(k) - math.log(lam) + (k - 1) * z - np.exp(k * z)
    else:
        mu, sd = params
        out = -lx - math.log(sd) - 0.5 * _LOG2PI - 0.5 * ((lx - mu) / sd) ** 2
    return np.where(pos, out, -np.inf)


def family_sf(x, family: str, params) -> np.ndarray:
    """Share of the fitted distribution above x (the survival function): the forecast share of patients still in
    hospital after x days.

    🗣️ Plain: under the fitted curve, the share of patients whose stay is longer than x days; with x = 21 it is the
    forecast share of patients who stay three weeks or more.
    💻 Developer: exponential e^{−λx}; gamma Q(k, βx) (scipy.special.gammaincc); weibull exp(−(x/λ)ᵏ); lognormal
    1 − Φ((ln x − μ)/σ); normal 1 − Φ((x − μ)/σ); vectorised, O(len(x)); positive families give 1 at x ≤ 0.
    🔬 Technical: S(x) = 1 − F(x) = P(X > x); for a continuous family P(X > x) = P(X ≥ x).

    Hand-derived: family_sf(ln 2, "exponential", (1,)) = ½; family_sf(1, "gamma", (1, 1)) = e⁻¹ = 0.36787944 (shape 1 is
    the exponential); family_sf(√(ln 2), "weibull", (2, 1)) = ½; family_sf(1, "lognormal", (0, 1)) = ½;
    family_sf(-1, "normal", (0, 1)) = Φ(1) = 0.84134475; family_sf(0, "gamma", (2, 1)) = 1.
    """
    _check_family(family)
    x = np.asarray(x, float)
    if family == "normal":
        mu, sd = params
        return ndtr(-(x - mu) / sd)
    from scipy.special import gammaincc
    pos = x > 0
    safe = np.where(pos, x, 1.0)
    if family == "exponential":
        out = np.exp(-params[0] * safe)
    elif family == "gamma":
        out = gammaincc(params[0], params[1] * safe)
    elif family == "weibull":
        out = np.exp(-((safe / params[1]) ** params[0]))
    else:
        out = ndtr(-(np.log(safe) - params[0]) / params[1])
    return np.where(pos, out, 1.0)


def information_criteria(x, family: str, params=None) -> dict:
    """Log-likelihood, AIC and BIC of a family fitted to x: the fit's score, less a charge for each parameter.

    🗣️ Plain: the log-likelihood says how well the fitted curve expected the stays we saw. A curve with more knobs can
    always match the data a little better, so each criterion charges for knobs: AIC charges 2 points per knob, BIC
    charges ln n points (about 8 for 3,000 patients). Lower is better; the gap between two families is what matters.
    💻 Developer: θ = fit_family(x) unless given; ℓ = Σ family_logpdf(x, θ); k = number of parameters; returns
    {"loglik": ℓ, "k": k, "n": n, "aic": 2k − 2ℓ, "bic": k ln n − 2ℓ, "params": θ}. O(n).
    🔬 Technical: ℓ(θ̂) over-states the log-likelihood the same fit would earn on n new draws by k on average, to first
    order, when the family contains the truth (Akaike 1974); with a wrong family the correction is tr(J⁻¹K) (Takeuchi
    1976), close to k when the family is near the truth. So AIC = 2k − 2ℓ(θ̂) estimates −2 × that out-of-sample
    log-likelihood, and AIC/n the out-of-sample −2 × mean log-density per draw. BIC = k ln n − 2ℓ(θ̂) is −2 times a Laplace
    approximation to the log marginal likelihood, to O(1) (Schwarz 1978); it is consistent for the true family when one
    is in the set. With equal k both reduce to ranking by ℓ(θ̂), so they rank such families identically.

    Hand-derived: information_criteria([1, e²], "lognormal"): μ̂ = 1, σ̂ = 1, ℓ = −(0 + 2) − 2·½ln 2π − (½ + ½) =
    −4.83787707; AIC = 4 + 9.67575413 = 13.67575413; BIC = 2 ln 2 + 9.67575413 = 11.06204849.
    """
    _check_family(family)
    x = np.asarray(x, float)
    theta = tuple(fit_family(x, family)) if params is None else tuple(params)
    ll = float(family_logpdf(x, family, theta).sum())
    k, n = N_PARAMS[family], len(x)
    return {"loglik": ll, "k": k, "n": n, "aic": 2 * k - 2 * ll, "bic": k * math.log(n) - 2 * ll, "params": theta}
