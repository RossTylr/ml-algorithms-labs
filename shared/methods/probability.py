"""shared.methods.probability — Bayes, distributions, information and estimation from scratch (module 00 probability,
information theory)."""
from __future__ import annotations

import math

import numpy as np

__all__ = ["posterior_positive", "natural_frequencies", "sequential_posterior", "binomial_pmf", "poisson_pmf",
           "entropy", "kl_divergence", "mutual_information", "mle_bernoulli", "map_bernoulli"]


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
