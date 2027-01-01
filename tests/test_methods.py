"""shared.methods — one test per public function, each asserting the "Hand-derived:" expectation its docstring states.
test_every_public_function_is_documented_and_tested keeps it that way: a function added to a module's __all__ without
the three registers, a hand-derived line, or a test_<family>_<function> here fails the suite."""
import inspect
import itertools
import math
import os
import shutil
import sys
import zlib

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import shared.methods as M  # noqa: E402
from shared.methods import boltzmann as bz  # noqa: E402
from shared.methods import calculus as ca  # noqa: E402
from shared.methods import classification as cl  # noqa: E402
from shared.methods import continuous as co  # noqa: E402
from shared.methods import convseq as cq  # noqa: E402
from shared.methods import ensembles as en  # noqa: E402
from shared.methods import evaluation as ev  # noqa: E402
from shared.methods import filtering as fi  # noqa: E402
from shared.methods import forecasting as fc  # noqa: E402
from shared.methods import graphical as gr  # noqa: E402
from shared.methods import linalg as la  # noqa: E402
from shared.methods import nonparametric as npb  # noqa: E402
from shared.methods import numerics as nu  # noqa: E402
from shared.methods import optimisation as op  # noqa: E402
from shared.methods import probability as pr  # noqa: E402
from shared.methods import regression as rg  # noqa: E402
from shared.methods import search as se  # noqa: E402
from shared.methods import sequential as sq  # noqa: E402
from shared.methods import statistics as st  # noqa: E402

approx = pytest.approx
LN3 = math.log(3)


@pytest.mark.parametrize("family", M.FAMILIES)
def test_every_public_function_is_documented_and_tested(family):
    mod = getattr(M, family)
    tests = {n for n in globals() if n.startswith("test_")}
    for name in mod.__all__:
        doc = inspect.getdoc(getattr(mod, name)) or ""
        for marker in ("🗣️ Plain:", "💻 Developer:", "🔬 Technical:", "Hand-derived:"):
            assert marker in doc, f"{family}.{name} docstring lacks {marker!r}"
        assert f"test_{family}_{name}" in tests, f"no test_{family}_{name} in tests/test_methods.py"


# ── linalg ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_linalg_dot():
    assert la.dot([1, 2, 3], [4, 5, 6]) == 32


def test_linalg_norm():
    assert la.norm([3, 4]) == 5


def test_linalg_cosine_similarity():
    assert la.cosine_similarity([1, 0], [1, 1]) == approx(1 / math.sqrt(2))
    with pytest.raises(ValueError):
        la.cosine_similarity([0, 0], [1, 1])


def test_linalg_matmul():
    assert la.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]).tolist() == [[19, 22], [43, 50]]


def test_linalg_rank():
    assert la.rank([[1, 2], [2, 4]]) == 1 and la.rank(np.eye(3)) == 3


def test_linalg_power_iteration():
    lam, v = la.power_iteration([[2, 0], [0, 1]])
    assert lam == approx(2) and np.abs(v) == approx([1, 0], abs=1e-6)


def test_linalg_eigh_jacobi():
    vals, V = la.eigh_jacobi([[2, 1], [1, 2]])
    assert vals == approx([3, 1])
    assert np.abs(V[:, 0]) == approx([1 / math.sqrt(2)] * 2) and np.abs(V[:, 1]) == approx([1 / math.sqrt(2)] * 2)
    assert V[0, 1] * V[1, 1] < 0  # the second direction is ±[1, −1]


def test_linalg_svd_via_eigh():
    U, s, Vt = la.svd_via_eigh([[3, 0], [0, 4]])
    assert s == approx([4, 3]) and (U * s) @ Vt == approx(np.array([[3, 0], [0, 4]]))


def test_linalg_low_rank():
    assert la.low_rank([[4, 0], [0, 3]], 1) == approx(np.array([[4, 0], [0, 0]]), abs=1e-12)


def test_linalg_low_rank_stack():
    s, rec = la.low_rank_stack([[[4, 0], [0, 3]], [[1, 1], [1, 1]]], [1])
    assert s == approx(np.array([[4, 3], [2, 0]]), abs=1e-12)
    assert rec[1] == approx(np.array([[[4, 0], [0, 0]], [[1, 1], [1, 1]]]), abs=1e-12)
    A = np.random.default_rng(0).normal(size=(5, 4))  # agrees with the from-scratch route on a full-rank matrix
    _, rec = la.low_rank_stack(A, [2])
    assert rec[2][0] == approx(la.low_rank(A, 2), abs=1e-10)


# ── calculus ────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_calculus_derivative():
    sq = lambda x: x ** 2
    assert ca.derivative(sq, 3, h=0.1, scheme="forward") == approx(6.1)
    assert ca.derivative(sq, 3, h=0.1) == approx(6.0)
    assert ca.derivative(sq, [3, -1]) == approx([6, -2])
    with pytest.raises(ValueError):
        ca.derivative(sq, 3, scheme="backward")


def test_calculus_gradient():
    f = lambda v: v[0] ** 2 + 3 * v[1]
    assert ca.gradient(f, [1, 2]) == approx([2, 3])
    assert ca.gradient(f, [1, 2], scheme="forward") == approx([2, 3], abs=1e-4)


def test_calculus_jacobian():
    F = lambda v: np.array([v[0] * v[1], v[0] + v[1]])
    assert ca.jacobian(F, [2, 3]) == approx(np.array([[3, 2], [1, 1]]))


def test_calculus_hessian():
    assert ca.hessian(lambda v: v[0] ** 2 * v[1], [1, 2]) == approx(np.array([[4, 2], [2, 0]]), abs=1e-6)


def test_calculus_polynomial_derivative():
    assert ca.polynomial_derivative([1, 2, 3], 2) == approx(14)
    assert ca.polynomial_derivative([1, 2, 3], 2, order=2) == approx(6)


def test_calculus_mse_gradient():
    assert ca.mse_gradient([[1, 0], [1, 1]], [1, 3], [0, 0]) == approx([-4, -3])


def test_calculus_mse_hessian():
    assert ca.mse_hessian([[1, 0], [1, 1]]) == approx(np.array([[2, 1], [1, 1]]))


def test_calculus_gradient_ascent():
    path = ca.gradient_ascent(lambda x: -2 * (x - 2), 0.0, lr=0.25, n_steps=3)
    assert path.tolist() == [0, 1, 1.5, 1.75]


# ── optimisation ────────────────────────────────────────────────────────────────────────────────────────────────────
def test_optimisation_minibatch_descent():
    c = np.array([0.0, 2.0])
    grad = lambda idx, b: b - c[idx].mean()
    assert op.minibatch_descent(grad, 2, [4.0], lr=0.5, batch_size=2, n_epochs=2)[:, 0] == approx([4, 2.5, 1.75])
    path = op.minibatch_descent(grad, 2, [4.0], lr=1.0, batch_size=1, n_epochs=3)[:, 0]
    assert len(path) == 7 and all(sorted(path[1 + 2 * e: 3 + 2 * e]) == [0, 2] for e in range(3))


def test_optimisation_minibatch_gradient_noise():
    assert op.minibatch_gradient_noise([[0.0], [3.0], [6.0]], 2) == approx(1.5)
    assert op.minibatch_gradient_noise([[0.0], [3.0], [6.0]], 3) == approx(0.0)
    assert op.minibatch_gradient_noise([0.0, 2.0], 1) == approx(1.0)


def test_optimisation_stable_rate_limit():
    assert op.stable_rate_limit(np.diag([4.0, 1.0])) == approx(0.5)


def test_optimisation_constant_rate_floor():
    assert op.constant_rate_floor(0.1, 1.0) == approx(0.025)
    assert abs(op.constant_rate_floor(0.1, 1.0) - 0.1 / 3.8) < 0.002


def test_optimisation_one_marker_logistic():
    out = op.one_marker_logistic([0.0, 0.0], [0.0, 1.0], [0.0, 1.0])
    assert out["loss"] == approx(math.log(2)) and out["grad"] == approx([0.0, -0.25])
    x, y = np.r_[np.zeros(4), np.ones(4)], np.array([0, 0, 0, 1, 0, 1, 1, 1.0])
    assert op.one_marker_logistic([-LN3, 2 * LN3], x, y)["grad"] == approx([0.0, 0.0], abs=1e-12)
    many = op.one_marker_logistic(np.array([[0.0, 0.0], [-LN3, 2 * LN3]]), x, y)          # two pairs at once
    assert many["loss"].shape == (2,) and many["loss"][0] == approx(math.log(2)) and many["loss"][1] < math.log(2)
    assert many["grad"][1] == approx(cl.log_loss_gradient(x, y, [-LN3, 2 * LN3]), abs=1e-12)


def test_optimisation_lr_schedule():
    c = math.cos(math.pi / 4)
    assert op.lr_schedule("cosine", 1.0, 4) == approx([1, (1 + c) / 2, 0.5, (1 - c) / 2])
    assert op.lr_schedule("cosine", 1.0, 4) == approx([1, 0.853553, 0.5, 0.146447], abs=1e-6)
    assert op.lr_schedule("step", 1.0, 4) == approx([1, 1, 0.1, 0.01])
    assert op.lr_schedule("constant", 1.0, 4, warmup=2) == approx([0.5, 1, 1, 1])
    assert len(op.lr_schedule("cosine", 2.0, 10, warmup=3)) == 10
    with pytest.raises(ValueError):
        op.lr_schedule("linear", 1.0, 4)


def test_optimisation_descend():
    quad = lambda th, t: {"loss": th ** 2 / 2, "grad": th}
    assert op.descend(quad, [1.0], 0.5, 2)["path"][:, 0] == approx([1, 0.5, 0.25])
    assert op.descend(quad, [1.0], 0.5, 2, how="momentum", momentum=0.5)["path"][:, 0] == approx([1, 0.5, 0.0])
    adam = op.descend(quad, [1.0], 0.1, 2, how="adam")["path"][:, 0]
    m, v = 0.18 / 0.19, 0.001809 / 0.001999
    assert adam == approx([1, 0.9, 0.9 - 0.1 * m / math.sqrt(v)]) and adam[2] == approx(0.800412, abs=1e-6)
    out = op.descend(quad, np.ones((3, 1)), np.array([[0.5], [1.0], [1.5]]), 1)            # three step sizes side by side
    assert out["path"][1, :, 0] == approx([0.5, 0.0, -0.5]) and out["loss"].shape == (1, 3, 1)
    sched = op.descend(quad, [1.0], 1.0, 2, schedule=[0.5, 0.5])["path"][:, 0]
    assert sched == approx([1, 0.5, 0.25])


def test_optimisation_fractional_knapsack():
    x, lam = op.fractional_knapsack([1, 1, 1], [2, 3, 4], 6)
    assert x == approx([1, 1, 0.25]) and lam == approx(0.25)
    x, lam = op.fractional_knapsack([1, 1, 1], [2, 3, 4], 10)
    assert x == approx([1, 1, 1]) and lam == 0.0
    x, lam = op.fractional_knapsack([1, 1, 1], [2, 3, 4], 5)   # 2 + 3 fills it exactly: the right derivative, 1/4
    assert x == approx([1, 1, 0]) and lam == approx(0.25)


def test_optimisation_lagrangian_dual():
    g, x, sub = op.lagrangian_dual([1, 1, 1], [[2, 3, 4]], [6], [0.25])
    assert g == approx(2.25) and x.tolist() == [1, 1, 0] and sub == approx([1])
    g, x, sub = op.lagrangian_dual([1, 1, 1], [[2, 3, 4]], [6], [0.0])
    assert g == approx(3) and x.tolist() == [1, 1, 1] and sub == approx([-3])


def test_optimisation_dual_subgradient():
    lams, gs = op.dual_subgradient([1, 1, 1], [[2, 3, 4]], [6], [0.0], 0.1, 2000)
    assert lams[:3, 0] == approx([0, 0.1, 0.1 + 0.1 / np.sqrt(2)])
    assert abs(lams[-1, 0] - 0.25) < 0.01 and gs.min() == approx(2.25, abs=1e-3) and len(gs) == 2001


def test_optimisation_box_lp():
    x, lam, opt = op.box_lp([1, 1], [[1, 2], [2, 1]], [2, 2])
    assert x == approx([2 / 3, 2 / 3]) and lam == approx([1 / 3, 1 / 3]) and opt == approx(4 / 3)
    x, lam, opt = op.box_lp([1, 1, 1], [[2, 3, 4]], [6])
    assert x == approx([1, 1, 0.25]) and lam == approx([0.25]) and opt == approx(2.25)


def test_optimisation_box_ip():
    x, opt = op.box_ip([1, 1], [[1, 2], [2, 1]], [2, 2])
    assert opt == approx(1) and x.sum() == 1
    x, opt = op.box_ip([1, 1, 1], [[2, 3, 4]], [6])
    assert opt == approx(2) and x.sum() == 2 and np.array([2, 3, 4]) @ x <= 6   # {2, 3} and {2, 4} both fit


def test_optimisation_box_ip_ties():
    X, opt = op.box_ip_ties([1, 1, 1], [[2, 3, 4]], [6])
    assert opt == approx(2) and X.tolist() == [[1, 1, 0], [1, 0, 1]]              # Hand-derived
    X, opt = op.box_ip_ties([1, 1], [[1, 2], [2, 1]], [2, 2])                     # either patient alone, never both
    assert opt == approx(1) and X.tolist() == [[1, 0], [0, 1]]
    rng = np.random.default_rng(0)                                                # against every subset of small problems
    for n in range(3, 11):
        A, v = rng.integers(0, 9, (2, n)), rng.integers(1, 4, n)
        C = A.sum(1) // 2
        Z = np.array(list(itertools.product((0, 1), repeat=n)))
        Z = Z[(Z @ A.T <= C).all(1)]
        worth = Z @ v
        X, opt = op.box_ip_ties(v, A, C)
        assert opt == approx(worth.max()) and sorted(X.tolist()) == sorted(Z[worth == worth.max()].tolist())
        assert (X == op.box_ip(v, A, C)[0]).all(1).sum() == 1                     # box_ip returns exactly one of them


def test_optimisation_kkt_residuals():
    r = op.kkt_residuals([1, 1, 1], [[2, 3, 4]], [6], [1, 1, 0.25], [0.25])
    assert all(v == approx(0) for v in r.values())
    r = op.kkt_residuals([1, 1, 1], [[2, 3, 4]], [6], [1, 1, 1], [0.0])
    assert r["fits"] == approx(3) and r["price ≥ 0"] == 0 and r["slackness"] == 0 and r["patients"] == 0


# ── probability ─────────────────────────────────────────────────────────────────────────────────────────────────────
def test_probability_posterior_positive():
    assert pr.posterior_positive(0.01, 0.9, 0.95) == approx(0.009 / 0.0585)


def test_probability_natural_frequencies():
    assert pr.natural_frequencies(1000, 0.01, 0.9, 0.95) == approx({"tp": 9, "fn": 1, "fp": 49.5, "tn": 940.5})


def test_probability_sequential_posterior():
    assert pr.sequential_posterior(0.01, [1, 1], 0.9, 0.95) == approx([18 / 117, 324 / 423])


def test_probability_binomial_pmf():
    assert pr.binomial_pmf(2, 4, 0.5) == approx(0.375)


def test_probability_poisson_pmf():
    assert pr.poisson_pmf(0, 2) == approx(math.exp(-2))


def test_probability_entropy():
    assert pr.entropy([0.5, 0.5]) == approx(1) and pr.entropy([1, 0]) == 0


def test_probability_kl_divergence():
    assert pr.kl_divergence([0.5, 0.5], [0.25, 0.75]) == approx(0.5 + 0.5 * math.log2(2 / 3))


def test_probability_mutual_information():
    assert pr.mutual_information([[0.5, 0], [0, 0.5]]) == approx(1)
    assert pr.mutual_information([[0.25, 0.25], [0.25, 0.25]]) == approx(0, abs=1e-12)


def test_probability_binary_entropy():
    assert pr.binary_entropy(0.5) == approx(1) and pr.binary_entropy(0.25) == approx(0.81127812)
    assert pr.binary_entropy([0, 1]).tolist() == [0, 0]
    assert pr.binary_entropy(0.3) == approx(pr.entropy([0.3, 0.7]))


def test_probability_bernoulli_kl():
    assert pr.bernoulli_kl(0.5, 0.25) == approx(0.20751875)
    assert pr.bernoulli_kl(0.3, 0) == math.inf and pr.bernoulli_kl(0, 0) == 0
    assert pr.bernoulli_kl([0.2, 0.9], [0.4, 0.5]) == approx([pr.kl_divergence([0.2, 0.8], [0.4, 0.6]),
                                                             pr.kl_divergence([0.9, 0.1], [0.5, 0.5])])


def test_probability_gaussian_shift_posterior():
    assert pr.gaussian_shift_posterior([0.8], 1.6, 0.5) == approx([0.5])
    assert pr.gaussian_shift_posterior([1.6], 1.6, 0.2) == approx([0.47345163])
    # two independent tests: the posterior after both equals updating on one, then the other
    p1 = pr.gaussian_shift_posterior([1.0], 1.6, 0.15)[0]
    assert pr.gaussian_shift_posterior([[1.0, 0.5]], [1.6, 1.2], 0.15) == approx(pr.gaussian_shift_posterior([0.5], 1.2, p1))


def test_probability_gaussian_shift_mi():
    assert pr.gaussian_shift_mi(0, 0.3) == approx(0, abs=1e-9)
    assert pr.gaussian_shift_mi(40, 0.5) == approx(1, abs=1e-6)
    assert pr.gaussian_shift_mi([1.6, 1.6], 0.15, cov=[[1, 1], [1, 1.01]]) == approx(pr.gaussian_shift_mi(1.6, 0.15))
    assert pr.gaussian_shift_mi(0.05, 0.15) == approx(0.15 * 0.85 * 0.05 ** 2 / (2 * math.log(2)), rel=0.01)
    # a test cut at any threshold keeps no more than the whole reading carries (data processing)
    from scipy.special import ndtr
    f = pr.natural_frequencies(1, 0.15, ndtr(0.6), ndtr(1.0))  # cut at 1: sensitivity Φ(0.6), specificity Φ(1)
    assert pr.mutual_information([[f["tn"], f["fn"]], [f["fp"], f["tp"]]]) < pr.gaussian_shift_mi(1.6, 0.15)


def test_probability_binned_mutual_information():
    assert pr.binned_mutual_information([1, 2, 3, 4], [0, 0, 1, 1], n_bins=2) == approx(1)
    assert pr.binned_mutual_information([1, 2, 3, 4], [0, 1, 0, 1], n_bins=2) == approx(0, abs=1e-12)


def test_probability_plugin_mi_bias():
    assert pr.plugin_mi_bias(2000, 10, 2) == approx(9 / (4000 * math.log(2)))
    rng = np.random.default_rng(0)  # the bias is what unrelated variables score on average
    sims = [pr.binned_mutual_information(rng.normal(size=2000), rng.integers(0, 2, 2000)) for _ in range(300)]
    assert np.mean(sims) == approx(pr.plugin_mi_bias(2000, 10, 2), rel=0.1)


def test_probability_mle_bernoulli():
    assert pr.mle_bernoulli([1, 0, 1, 1]) == 0.75


def test_probability_map_bernoulli():
    assert pr.map_bernoulli([1, 0, 1, 1], 2, 2) == approx(4 / 6)


def test_probability_wald_interval():
    assert pr.wald_interval(3, 4) == approx((0.32565535, 1.17434465))
    assert pr.wald_interval(4, 4) == approx((1, 1))


def test_probability_beta_interval():
    assert pr.beta_interval(1, 1, 0.9) == approx((0.05, 0.95))
    assert pr.beta_interval(2, 1) == approx((math.sqrt(0.025), math.sqrt(0.975)))


def test_probability_fit_distribution():
    assert pr.fit_distribution([1, math.e ** 2], "lognormal") == approx((1, 1))
    assert pr.fit_distribution([2, 4], "exponential") == approx((1 / 3,))
    with pytest.raises(ValueError):
        pr.fit_distribution([1, 2], "gamma")


def test_probability_dist_pdf():
    assert pr.dist_pdf(1, "lognormal", (0, 1)) == approx(1 / math.sqrt(2 * math.pi))
    assert pr.dist_pdf(0, "exponential", (2,)) == 0 and pr.dist_pdf(1, "exponential", (2,)) == approx(2 * math.exp(-2))
    x = np.linspace(0.01, 60, 200_001)  # the density integrates to the CDF
    assert np.trapezoid(pr.dist_pdf(x, "lognormal", (1.8, 0.6)), x) == approx(pr.dist_cdf(60, "lognormal", (1.8, 0.6)), abs=1e-4)


def test_probability_dist_cdf():
    assert pr.dist_cdf(1, "lognormal", (0, 1)) == approx(0.5)
    assert pr.dist_cdf(math.log(2), "exponential", (1,)) == approx(0.5)
    assert pr.dist_cdf([0, -1], "lognormal", (0, 1)).tolist() == [0, 0]


def test_probability_dist_ppf():
    assert pr.dist_ppf(0.5, "lognormal", (0, 1)) == approx(1)
    assert pr.dist_ppf(0.5, "exponential", (1,)) == approx(math.log(2))
    q = np.array([0.1, 0.9])
    assert pr.dist_cdf(pr.dist_ppf(q, "lognormal", (1.8, 0.6)), "lognormal", (1.8, 0.6)) == approx(q)


def test_probability_dist_sample():
    u = np.random.default_rng(0).random(3)
    assert pr.dist_sample(3, "exponential", (1,), seed=0) == approx(-np.log(1 - u))
    assert pr.dist_sample(200_000, "exponential", (2,)).mean() == approx(0.5, abs=0.005)
    assert np.all(pr.dist_sample(50, "lognormal", (1.8, 0.6), decimals=1) * 10 % 1 == approx(0, abs=1e-9))


def test_probability_ks_statistic():
    assert pr.ks_statistic([0.5], lambda t: t) == approx(0.5)
    assert pr.ks_statistic([0.25, 0.75], lambda t: t) == approx(0.25)


def test_probability_ks_two_sample():
    assert pr.ks_two_sample([1, 2], [2, 3]) == approx(0.5)
    assert pr.ks_two_sample([1, 2, 3], [1, 2, 3]) == 0 and pr.ks_two_sample([1, 1], [1]) == 0
    x, y = np.random.default_rng(1).normal(size=40).round(1), np.random.default_rng(2).normal(size=300).round(1)
    t = np.concatenate([x, y])  # brute force over every jump point of either curve
    brute = np.abs((x[:, None] <= t).mean(0) - (y[:, None] <= t).mean(0)).max()
    assert pr.ks_two_sample(x, y) == approx(brute) == approx(pr.ks_two_sample(y, x))


def test_probability_ks_bootstrap():
    d, p, null = pr.ks_bootstrap([1, 1, 1, 1], "exponential")
    assert d == approx(1 - math.exp(-1)) and p < 0.05 and len(null) == 500
    x = pr.dist_sample(300, "lognormal", (1.8, 0.6), seed=7)
    assert pr.ks_bootstrap(x, "lognormal", n_boot=200)[1] > 0.05


def test_probability_dkw_bound():
    assert pr.dkw_bound(1, 0.05) == approx(math.sqrt(math.log(40) / 2))
    assert pr.dkw_bound(4) == approx(0.67905076)


def test_probability_total_variation():
    assert pr.total_variation([0.5, 0.5], [0.25, 0.75]) == approx(0.25)


def test_probability_binomial_poisson_tv():
    tv, bound = pr.binomial_poisson_tv(1, 0.5)
    assert tv == approx(0.19673467) and bound == approx(0.25)
    tvs = [pr.binomial_poisson_tv(n, 4 / n)[0] for n in (10, 100, 1000)]
    assert tvs[0] > tvs[1] > tvs[2] and all(t <= 16 / n for t, n in zip(tvs, (10, 100, 1000)))


def test_probability_dispersion_index():
    assert pr.dispersion_index([2, 4, 6]) == approx(1)
    assert pr.dispersion_index([0, 0, 6]) == approx(6)


def test_probability_fit_family():
    assert pr.fit_family([1, 2, 3], "normal") == approx((2, math.sqrt(2 / 3)))
    assert pr.fit_family([1, math.e ** 2], "gamma") == approx((1.29393337, 0.30848128))
    assert pr.fit_family([1, math.e], "weibull") == approx((2.39935728, 2.11134465))
    assert pr.fit_family([1, math.e ** 2], "lognormal") == approx((1, 1))
    from scipy.special import digamma
    x = pr.dist_sample(400, "lognormal", (1.8, 0.6), seed=3)
    k, rate = pr.fit_family(x, "gamma")  # the two score equations hold at the fit
    assert rate == approx(k / x.mean()) and math.log(k) - digamma(k) == approx(math.log(x.mean()) - np.log(x).mean())
    k, lam = pr.fit_family(x, "weibull")
    assert lam ** k == approx(np.mean(x ** k)) and (x ** k * np.log(x)).sum() / (x ** k).sum() - 1 / k == approx(np.log(x).mean())
    with pytest.raises(ValueError):
        pr.fit_family([1, 2], "beta")


def test_probability_family_logpdf():
    assert pr.family_logpdf(1, "gamma", (2, 1)) == approx(-1)
    assert pr.family_logpdf(1, "weibull", (2, 1)) == approx(math.log(2) - 1)
    assert pr.family_logpdf(0, "normal", (0, 1)) == approx(-0.91893853) == approx(pr.family_logpdf(1, "lognormal", (0, 1)))
    assert pr.family_logpdf(1, "exponential", (2,)) == approx(math.log(2) - 2)
    assert pr.family_logpdf(0, "gamma", (2, 1)) == -np.inf
    x = np.linspace(0.01, 80, 400_001)  # each density integrates to its CDF, 1 − survival
    for fam, th in (("gamma", (2.5, 0.3)), ("weibull", (1.7, 8.0)), ("lognormal", (1.8, 0.6))):
        assert np.trapezoid(np.exp(pr.family_logpdf(x, fam, th)), x) == approx(1 - pr.family_sf(80, fam, th) - (1 - pr.family_sf(0.01, fam, th)), abs=1e-4)


def test_probability_family_sf():
    assert pr.family_sf(math.log(2), "exponential", (1,)) == approx(0.5)
    assert pr.family_sf(1, "gamma", (1, 1)) == approx(math.exp(-1))
    assert pr.family_sf(math.sqrt(math.log(2)), "weibull", (2, 1)) == approx(0.5)
    assert pr.family_sf(1, "lognormal", (0, 1)) == approx(0.5)
    assert pr.family_sf(-1, "normal", (0, 1)) == approx(0.84134475)
    assert pr.family_sf(0, "gamma", (2, 1)) == 1


def test_probability_information_criteria():
    ic = pr.information_criteria([1, math.e ** 2], "lognormal")
    assert ic["loglik"] == approx(-4.83787707) and ic["aic"] == approx(13.67575413) and ic["bic"] == approx(11.06204849)
    assert ic["k"] == 2 and ic["n"] == 2 and ic["params"] == approx((1, 1))
    e = pr.information_criteria([2, 4], "exponential")  # ℓ = 2 ln(1/3) − 2
    assert e["loglik"] == approx(2 * math.log(1 / 3) - 2) and e["aic"] == approx(2 - 2 * e["loglik"])


def test_probability_normal_cdf():
    assert pr.normal_cdf(0) == approx(0.5) and pr.normal_cdf(7, 7, 4) == approx(0.5)
    assert pr.normal_cdf(1.959964) == approx(0.975, abs=1e-6)


def test_probability_normal_ppf():
    assert pr.normal_ppf(0.5) == approx(0) and pr.normal_ppf(0.5, 7, 4) == approx(7)
    assert pr.normal_ppf(0.975) == approx(1.959964, abs=1e-6)


def test_probability_normal_mix_cdf():
    assert pr.normal_mix_cdf([0, 1], [0.5, 0.5], [-1, 1], [1, 1]) == approx([0.5, 0.73862493])
    assert pr.normal_mix_cdf(7.0, [1.0], [7.0], [4.0]) == approx(0.5)


def test_probability_normal_mix_ppf():
    assert pr.normal_mix_ppf(0.5, [0.5, 0.5], [-1, 1], [1, 1]) == approx(0, abs=1e-12)
    assert pr.normal_mix_ppf(0.73862493, [0.5, 0.5], [-1, 1], [1, 1]) == approx(1, abs=1e-7)
    assert pr.normal_mix_ppf(0.975, [1.0], [0.0], [1.0]) == approx(1.959964, abs=1e-6)
    rng = np.random.default_rng(0)                                        # many at once; undoes the cdf; NaN stays NaN
    w = rng.dirichlet([1, 1, 1], (4, 5)); mu, sd = rng.normal(0, 5, (4, 5, 3)), rng.uniform(0.5, 4, (4, 5, 3))
    assert pr.normal_mix_cdf(pr.normal_mix_ppf(0.2, w, mu, sd), w, mu, sd) == approx(np.full((4, 5), 0.2), abs=1e-9)
    assert np.isnan(pr.normal_mix_ppf(0.5, [0.5, 0.5], [np.nan, 1], [1, 1]))


# ── statistics ──────────────────────────────────────────────────────────────────────────────────────────────────────
def test_statistics_mean():
    assert st.mean([1, 2, 3, 4]) == 2.5


def test_statistics_variance():
    assert st.variance([1, 2, 3, 4]) == approx(5 / 3) and st.variance([1, 2, 3, 4], ddof=0) == 1.25


def test_statistics_standardise():
    assert st.standardise([[1], [3]]).tolist() == [[-1], [1]]


def test_statistics_welch_t():
    t, df = st.welch_t([1, 2, 3], [4, 5, 6])
    assert t == approx(-3 / math.sqrt(2 / 3)) and df == approx(4)


def test_statistics_permutation_test():
    assert st.permutation_test([1, 2], [3, 4]) == approx(1 / 3)


def test_statistics_bootstrap_ci():
    assert st.bootstrap_ci([5, 5, 5, 5]) == (5, 5)


def test_statistics_cohens_d():
    assert st.cohens_d([1, 2, 3], [3, 4, 5]) == approx(-2)


def test_statistics_pearson_r():
    assert st.pearson_r([1, 2, 3], [2, 4, 6]) == approx(1) and st.pearson_r([1, 2, 3], [3, 2, 1]) == approx(-1)


def test_statistics_spearman_rho():
    assert st.spearman_rho([1, 2, 3, 4], [1, 4, 9, 16]) == approx(1)
    assert st.spearman_rho([3, 1, 2, 2], [30, 10, 20, 20]) == approx(1)  # ties share their average rank


def test_statistics_partial_corr():
    assert st.pearson_r([1, 2, 3, 4], [1, 3, 2, 4]) == approx(0.8)
    assert st.partial_corr([1, 2, 3, 4], [1, 3, 2, 4], [1, 1, 2, 2]) == approx(1)
    assert st.pearson_r([1, 2, 3, 4], [2, 1, 4, 3]) == approx(0.6)
    assert st.partial_corr([1, 2, 3, 4], [2, 1, 4, 3], [1, 1, 2, 2]) == approx(-1)
    r_xy, r_xz, r_yz = 0.8, 2 / math.sqrt(5), 1 / math.sqrt(5)   # the one-z formula agrees
    assert (r_xy - r_xz * r_yz) / math.sqrt((1 - r_xz ** 2) * (1 - r_yz ** 2)) == approx(1)


def test_statistics_correlation_interval():
    lo, hi = st.correlation_interval(0, 103)
    assert lo == approx(-0.19352466) and hi == approx(0.19352466)
    lo, hi = st.correlation_interval(0, 104, k=1)   # one variable held fixed: same width as n = 103
    assert hi == approx(0.19352466)


def test_statistics_compare_correlations():
    r = st.compare_correlations(math.tanh(1), 103, 0, 103)
    assert r["diff_z"] == approx(1) and r["se"] == approx(0.14142136) and r["z"] == approx(7.07106781)
    assert r["p"] == approx(1.5374598e-12, rel=1e-6)
    r = st.compare_correlations(0.5, 103, 0.5, 53)
    assert r["z"] == approx(0) and r["p"] == approx(1)


def test_statistics_median():
    assert st.median([3, 1, 2]) == 2 and st.median([4, 1, 3, 2]) == 2.5


def test_statistics_quantile():
    assert st.quantile([1, 2, 3, 4], 0.25) == approx(1.75) and st.quantile([1, 2, 3, 4], 0.5) == approx(2.5)
    x = np.random.default_rng(0).lognormal(size=101)
    assert [st.quantile(x, q) for q in (0, 0.1, 0.25, 0.9, 1)] == approx(np.quantile(x, [0, 0.1, 0.25, 0.9, 1]))


def test_statistics_iqr():
    assert st.iqr([1, 2, 3, 4]) == approx(1.5)


def test_statistics_mad():
    assert st.mad([1, 2, 3, 4, 100]) == 1 and st.mad([1, 2, 3, 4, 100], scale=1.4826) == approx(1.4826)


def test_statistics_trimmed_mean():
    assert st.trimmed_mean([1, 2, 3, 4, 100], 0.2) == approx(3) and st.trimmed_mean([1, 2, 3, 4, 100], 0.1) == approx(22)


def test_statistics_skewness():
    assert st.skewness([0, 0, 3]) == approx(1 / math.sqrt(2)) and st.skewness([1, 2, 3]) == approx(0)


def test_statistics_excess_kurtosis():
    assert st.excess_kurtosis([0, 0, 3]) == approx(-1.5) and st.excess_kurtosis([-1, 1]) == approx(-2)


def test_statistics_describe():
    d = st.describe([1, 2, 3, 4, 100])
    assert (d["n"], d["mean"], d["median"], d["iqr"], d["mad"]) == (5, approx(22), 3, approx(2), 1)
    assert d["sd"] == approx(math.sqrt(1902.5))


def test_statistics_total_limit():
    assert st.total_limit([1, 2, 3, 4], 4) == approx(16.00615624) and st.total_limit([1, 2, 3, 4], 4, risk=0.5) == approx(10)
    assert st.total_limit([5, 5, 5], 10) == approx(50)
    assert st.total_limit([1, 2, 3, 4], 4, risk=np.array([0.5, 0.05])) == approx([10, 16.00615624])
    rng = np.random.default_rng(0)                                  # the next 80 Normal values pass it about 1 time in 20
    over = [rng.normal(10, 3, 80).sum() > st.total_limit(rng.normal(10, 3, 100), 80) for _ in range(5000)]
    assert np.mean(over) == approx(0.05, abs=0.012)


def test_statistics_welch_test():
    r = st.welch_test([1, 2, 3], [4, 5, 6])
    assert (r["diff"], r["se"], r["t"], r["df"]) == (approx(-3), approx(math.sqrt(2 / 3)), approx(-3.67423461), approx(4))
    assert r["p"] == approx(0.02131164, abs=1e-8)
    assert (r["lo"], r["hi"]) == (approx(-5.26695794), approx(-0.73304206))
    from scipy import stats
    x, y = np.random.default_rng(1).lognormal(size=(2, 25))
    assert r["p"] == approx(stats.ttest_ind([1, 2, 3], [4, 5, 6], equal_var=False).pvalue)
    assert st.welch_test(x, y)["p"] == approx(stats.ttest_ind(x, y, equal_var=False).pvalue)


def test_statistics_mann_whitney():
    r = st.mann_whitney([1, 2, 3], [4, 5, 6])
    assert (r["U"], r["auc"], r["p"], r["method"]) == (0, 0, approx(0.1), "exact")
    assert st.mann_whitney([1, 2], [3, 4])["p"] == approx(1 / 3)
    r = st.mann_whitney([1, 1, 2, 3], [2, 4, 5, 5], exact=False)
    assert (r["U"], r["p"], r["method"]) == (1.5, approx(0.07775990, abs=1e-8), "normal")
    from scipy import stats
    x, y = np.random.default_rng(2).lognormal(size=(2, 6))
    assert st.mann_whitney(x, y)["p"] == approx(stats.mannwhitneyu(x, y, method="exact").pvalue)
    x, y = np.random.default_rng(3).lognormal(size=(2, 40)).round(1)
    assert st.mann_whitney(x, y)["p"] == approx(stats.mannwhitneyu(x, y, method="asymptotic").pvalue)


# ── regression ──────────────────────────────────────────────────────────────────────────────────────────────────────
def test_regression_add_intercept():
    assert rg.add_intercept([[2], [3]]).tolist() == [[1, 2], [1, 3]]


def test_regression_ols_fit():
    assert rg.ols_fit([0, 1, 2], [1, 3, 5]) == approx([1, 2])


def test_regression_ols_gd():
    assert rg.ols_gd([0, 1, 2], [1, 3, 5]) == approx([1, 2], abs=1e-6)


def test_regression_predict():
    assert rg.predict([3], [1, 2]).tolist() == [7]


def test_regression_r_squared():
    assert rg.r_squared([1, 2, 3], [1, 2, 3]) == 1 and rg.r_squared([1, 2, 3], [2, 2, 2]) == 0


def test_regression_leverage():
    h = rg.leverage([0, 1, 2, 3])
    assert h == approx([0.7, 0.3, 0.3, 0.7]) and h.sum() == approx(2)


def test_regression_ols_intervals():
    r = rg.ols_intervals([0, 1, 2, 3], [1, 3, 2, 4], [1.5])
    assert (r["sigma"] ** 2, r["df"], r["t"]) == (approx(0.9), 2, approx(4.30265273))
    assert (r["fit"][0], r["se_mean"][0], r["se_pred"][0]) == (approx(2.5), approx(0.47434165), approx(1.06066017))
    assert [r["ci_lo"][0], r["ci_hi"][0]] == approx([0.45907, 4.54093], abs=1e-5)
    assert [r["pi_lo"][0], r["pi_hi"][0]] == approx([-2.06365, 7.06365], abs=1e-5)


def test_regression_cooks_distance():
    assert rg.cooks_distance([0, 1, 2, 3], [1, 3, 2, 4]) == approx([0.38888889, 0.27551020, 0.27551020, 0.38888889])


def test_regression_ridge_fit():
    assert rg.ridge_fit([-1, 1], [-1, 1], alpha=2) == approx([0, 0.5])


def test_regression_soft_threshold():
    assert (rg.soft_threshold(3, 1), rg.soft_threshold(-3, 1), rg.soft_threshold(0.5, 1)) == (2, -2, 0)


def test_regression_lasso_cd():
    assert rg.lasso_cd([-1, 1], [-2, 2], alpha=0.5) == approx([0, 1.5])
    assert rg.lasso_cd([-1, 1], [-2, 2], alpha=3) == approx([0, 0])


def test_regression_vif():
    assert rg.vif(np.column_stack([[1, 2, 3, 4], [1, -1, -1, 1]])) == approx([1, 1])


def test_regression_ols_coef():
    r = rg.ols_coef([0, 1, 2, 3], [1, 3, 2, 4])
    assert r["beta"] == approx([1.3, 0.8]) and (r["sigma"] ** 2, r["df"], r["t"]) == (approx(0.9), 2, approx(4.30265273))
    assert r["se"] == approx([0.79372539, 0.42426407]) and r["cov"] == approx(0.9 * np.array([[0.7, -0.3], [-0.3, 0.2]]))
    assert [r["ci_lo"][1], r["ci_hi"][1]] == approx([-1.02546, 2.62546], abs=1e-5)
    X = np.random.default_rng(0).normal(size=(50, 3)) @ np.array([[1, 0.9, 0], [0, 0.4, 0], [0, 0, 1]])
    y = X @ [1, -1, 0.5] + np.random.default_rng(1).normal(size=50)
    r = rg.ols_coef(X, y)   # se_j = sigma * sqrt(VIF_j / S_jj)
    assert r["se"][1:] == approx(r["sigma"] * np.sqrt(rg.vif(X) / ((X - X.mean(0)) ** 2).sum(0)))


def test_regression_ols_bootstrap():
    x = np.arange(10.0)
    B = rg.ols_bootstrap(x, 1 + 2 * x, n_boot=200, seed=42)
    assert B.shape == (200, 2) and np.abs(B - [1, 2]).max() < 1e-9


def test_regression_poly_design():
    assert rg.poly_design([0, 5, 10], 2) == approx(np.array([[1, -1, 1], [1, 0, -0.5], [1, 1, 1]]))


def test_regression_poly_fit():
    b = rg.poly_fit([0, 5, 10], [0, 25, 100], 2)
    assert b == approx([100 / 3, 50, 50 / 3]) and rg.poly_predict(b, [2]) == approx([4])
    with pytest.raises(ValueError):
        rg.poly_fit([0, 5], [0, 25], 2)
    x = np.linspace(0, 10, 12)   # same fitted values as raw powers
    y = np.sin(x)
    assert rg.poly_predict(rg.poly_fit(x, y, 4), x) == approx(np.polyval(np.polyfit(x, y, 4), x))


def test_regression_poly_predict():
    assert rg.poly_predict([100 / 3, 50, 50 / 3], [2]) == approx([4])


def test_regression_poly_weights():
    W = rg.poly_weights([0, 1, 2], 1, [1, 2])
    assert W[0] == approx([1 / 3, 1 / 3, 1 / 3]) and W[1] == approx([-1 / 6, 1 / 3, 5 / 6])
    x, y = np.array([0.5, 2, 3.5, 6, 8, 9.5]), np.array([0.3, 1.0, 2.2, 3.1, 2.6, 1.4])
    assert rg.poly_weights(x, 3, [6.0]) @ y == approx(rg.poly_predict(rg.poly_fit(x, y, 3), [6.0]))


def test_regression_poly_cv_mse():
    assert rg.poly_cv_mse([0, 1, 2, 3], [1, 1, 1, 5], [0], k=4) == approx([16 / 3])
    assert rg.poly_cv_mse([0, 1, 2, 3], [1, 3, 5, 7], [1], k=4) == approx([0], abs=1e-12)


def test_regression_bias_variance():
    r = rg.bias_variance([[1, 3], [3, 5]], [1, 3], noise_var=0.5)
    assert (r["bias2_plugin"], r["bias2"], r["variance"], r["noise"]) == (approx(1), approx(0), approx(2), 0.5)
    assert r["total"] == approx(2.5) and r["mse"] == approx(2.5)


def _en_data(n=60, d=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    X[:, 1] = X[:, 0] + 0.1 * rng.normal(size=n)   # a near-twin pair, where coordinate descent crawls
    return X, X[:, 0] + 0.5 * X[:, 2] + rng.normal(size=n)


def test_regression_elastic_net_cd():
    assert rg.elastic_net_cd([-1, 1], [-2, 2], alpha=1, l1_ratio=0.5) == approx([0, 1])
    X, y = _en_data()
    Z = (X - X.mean(0)) / X.std(0)
    assert rg.elastic_net_cd(Z, y, 0.05, 1.0) == approx(rg.lasso_cd(Z, y, 0.05), abs=1e-8)        # l1_ratio 1: lasso
    assert rg.elastic_net_cd(Z, y, 0.05, 0.0) == approx(rg.ridge_fit(Z, y, 0.05 * 60), abs=1e-8)  # 0: ridge, alpha·n


def test_regression_elastic_net_path():
    al, P = rg.elastic_net_path([-1, 1], [-2, 2], l1_ratio=1, alphas=[2, 1, 0.5])
    assert P[:, 1] == approx([0, 1, 1.5]) and P[:, 0] == approx([0, 0, 0])
    assert rg.elastic_net_path([-1, 1], [-2, 2], l1_ratio=0.5)[0][0] == approx(4)
    assert rg.elastic_net_path([-1, 1], [-2, 2], l1_ratio=0.5, alphas=[1])[1][0] == approx([0, 1])
    X, y = _en_data()   # the exact path solver agrees with coordinate descent on standardised columns
    Z = (X - X.mean(0)) / X.std(0)
    al, P = rg.elastic_net_path(Z, y, l1_ratio=0.5)
    assert np.all(P[0, 1:] == 0) and P[-1, 1:] == approx(rg.elastic_net_cd(Z, y, al[-1], 0.5)[1:], abs=1e-7)
    rng = np.random.default_rng(1)   # fewer patients than inputs: the lasso's active block goes singular; KKT still hold
    X, y = rng.normal(size=(15, 30)), rng.normal(size=15)
    al, P = rg.elastic_net_path(X, y, l1_ratio=1, eps=1e-3)
    Z, yc = (X - X.mean(0)) / X.std(0), y - y.mean()
    g = Z.T @ (yc - Z @ (P[-1, 1:] * X.std(0))) / 15
    assert np.abs(g).max() <= al[-1] * (1 + 1e-3) and np.sum(P[-1, 1:] != 0) <= 14


def test_regression_elastic_net_cv():
    r = rg.elastic_net_cv([0, 1, 2, 3], [0, 0, 0, 4], l1_ratio=1, alphas=[1e6], k=4)
    assert r["mean"] == approx([16 / 3]) and r["best"] == 0 and r["coef"] == approx([1, 0])
    X, y = _en_data()
    r = rg.elastic_net_cv(X, y, l1_ratio=1, k=5, seed=0)
    assert r["cv"].shape == (5, 50) and r["mean"][r["best"]] == r["mean"].min() and r["coef"][1] != 0


def test_regression_relative_risk():
    assert rg.relative_risk([0, 0], [-1, 1]) == approx(1) and rg.relative_risk([-0.5, 0.5], [-1, 1]) == approx(0.25)


def test_regression_bayes_linear_fit():
    x, y = [0, 1, 2, 3], [1, 3, 2, 4]
    f = rg.bayes_linear_fit(x, y)                                          # flat prior: the OLS t interval
    o = rg.ols_coef(x, y)
    assert f["mean"] == approx([1.3, 0.8]) and (f["df"], f["s2"]) == (approx(2), approx(0.9))
    assert f["scale"] == approx(o["se"]) and f["lo"] == approx(o["ci_lo"]) and f["hi"] == approx(o["ci_hi"])
    assert np.isinf(f["sd"]).all()                                         # ν = 2: a t with no finite variance
    assert f["p_below"][1] == approx(0.1)
    b = rg.bayes_linear_fit(x, y, [0, 0], np.diag([0, 5.0]))               # a prior on the slope only
    assert b["mean"] == approx([1.9, 0.4]) and (b["df"], b["s2"]) == (approx(3), approx(3.4 / 3))
    assert b["cov"] == approx(np.array([[0.475, -0.15], [-0.15, 0.1]])) and b["scale"][1] == approx(0.33665016)
    assert b["sd"][1] == approx(0.58309519)                                # scale·√(ν/(ν − 2)), ν = 3
    assert (b["t"], b["lo"][1], b["hi"][1], b["p_below"][1]) == approx((3.18244631, -0.67137107, 1.47137107, 0.16012768))
    rng = np.random.default_rng(0)                                         # yesterday's posterior as today's prior = batch
    X, Y = rng.normal(size=(30, 2)), rng.normal(size=30)
    L0, m0 = np.diag([0, 0, 4.0]), np.array([0, 0, -0.5])
    one = rg.bayes_linear_fit(X, Y, m0, L0)
    a = rg.bayes_linear_fit(X[:10], Y[:10], m0, L0)
    two = rg.bayes_linear_fit(X[10:], Y[10:], a["mean"], a["prec"], a["df"], np.sqrt(a["s2"]))
    assert two["mean"] == approx(one["mean"]) and (two["df"], two["s2"]) == (approx(one["df"]), approx(one["s2"]))
    Xb, Yb = rng.normal(size=(5, 12, 2)), rng.normal(size=(5, 12))      # batched = one at a time
    bb = rg.bayes_linear_fit(Xb, Yb, m0, L0)
    for i in range(5):
        r = rg.bayes_linear_fit(Xb[i], Yb[i], m0, L0)
        assert bb["mean"][i] == approx(r["mean"]) and bb["lo"][i] == approx(r["lo"]) and bb["s2"][i] == approx(r["s2"])


def test_regression_bayes_linear_predict():
    x, y = [0, 1, 2, 3], [1, 3, 2, 4]
    p = rg.bayes_linear_predict(rg.bayes_linear_fit(x, y), [1.5, 3.0])
    o = rg.ols_intervals(x, y, [1.5, 3.0])
    assert p["fit"][0] == approx(2.5) and (p["scale_mean"][0], p["scale_pred"][0]) == approx((0.47434165, 1.06066017))
    for k, j in [("lo", "ci_lo"), ("hi", "ci_hi"), ("pred_lo", "pi_lo"), ("pred_hi", "pi_hi")]:
        assert p[k] == approx(o[j])
    b = rg.bayes_linear_predict(rg.bayes_linear_fit(x, y, [0, 0], np.diag([0, 5.0])), [1.5, 3.0])
    assert b["fit"] == approx([2.5, 3.1]) and b["scale_mean"] == approx([0.53229065, 0.73371202])
    Xb, Yb = np.random.default_rng(1).normal(size=(4, 9, 1)), np.random.default_rng(2).normal(size=(4, 9))
    pb = rg.bayes_linear_predict(rg.bayes_linear_fit(Xb, Yb), [0.0, 2.0])
    assert pb["hi"].shape == (4, 2) and pb["hi"][2] == approx(rg.bayes_linear_predict(rg.bayes_linear_fit(Xb[2], Yb[2]), [0.0, 2.0])["hi"])
    own = rg.bayes_linear_predict(rg.bayes_linear_fit(Xb, Yb), np.array([[[0.0]], [[1.0]], [[2.0]], [[3.0]]]))  # a row per posterior
    assert own["hi"].shape == (4, 1) and own["hi"][2, 0] == approx(pb["hi"][2, 1])


def test_regression_bayes_linear_sample():
    post = rg.bayes_linear_fit([0, 1, 2, 3], [1, 3, 2, 4], [0, 0], np.diag([0, 5.0]))
    B = rg.bayes_linear_sample(post, 200_000, seed=0)
    assert B.shape == (200_000, 2) and B.mean(0) == approx([1.9, 0.4], abs=0.01)
    assert np.var(B[:, 1]) == approx(0.34, rel=0.1)                           # ν/(ν − 2)·s²·Λ⁻¹ = 3 · 3.4/3 · 0.1
    big = rg.bayes_linear_fit(np.arange(12.0), np.arange(12.0) % 3, [0, 0], np.diag([0, 5.0]))   # ν = 11: draws' SD = fit's sd
    assert np.std(rg.bayes_linear_sample(big, 200_000, seed=1)[:, 1]) == approx(big["sd"][1], rel=0.01)
    assert np.mean(B[:, 1] < 0) == approx(0.16012768, abs=0.005)


def test_regression_prior_coverage():
    assert rg.prior_coverage(1, 0, 1) == approx(0.95) and rg.prior_coverage(0.5, 0, 1) == approx(0.99442540)
    assert rg.prior_coverage(0.5, 1, 1) == approx(0.96170572) and rg.prior_coverage(1, 0, 1, df=5) == approx(0.95, abs=1e-3)
    assert rg.prior_coverage([1, 0.5], 0, 1, df=np.array([5, 1e6])) == approx([0.95, 0.99442540], abs=1e-3)
    rng = np.random.default_rng(0)                                         # the formula matches a simulation
    est = rng.normal(-0.35, 0.3, 200_000)
    w, m0 = 0.6, 0.0
    m, sd = w * est + (1 - w) * m0, np.sqrt(w) * 0.3
    assert np.mean(np.abs(m + 0.35) <= 1.959964 * sd) == approx(rg.prior_coverage(w, m0 + 0.35, 0.3), abs=0.003)


def test_regression_pinball_loss():
    assert rg.pinball_loss([1, 2, 3, 4], 2.5, 0.9) == approx(0.5) and rg.pinball_loss([1, 2, 3, 4], 2.5, 0.5) == approx(0.5)
    assert rg.pinball_loss([1, 2, 3, 4], [1, 2, 3, 4], 0.9) == 0
    y = np.arange(1.0, 11.0)                                               # a constant plan: minimised between the 9th and 10th
    loss = [rg.pinball_loss(y, c, 0.9) for c in np.linspace(0, 11, 1101)]
    best = np.linspace(0, 11, 1101)[np.isclose(loss, min(loss))]
    assert best.min() == approx(9) and best.max() == approx(10)


def test_regression_quantile_fit():
    x, y = [0, 1, 2, 3], [1, 3, 2, 4]
    assert rg.quantile_fit(x, y, 0.5) == approx([1, 1], abs=1e-8)
    assert rg.quantile_fit(x, y, 0.9) == approx([2.5, 0.5], abs=1e-8)
    rng = np.random.default_rng(0)                                         # N⁻ ≤ nτ ≤ N⁻ + N⁰, and ≥ p patients on the plane
    X = rng.normal(size=(200, 3))
    Y = X @ [1.0, -0.5, 0.2] + rng.standard_exponential(200)
    for tau in (0.1, 0.5, 0.9):
        r = Y - rg.predict(X, rg.quantile_fit(X, Y, tau))
        below, on = np.sum(r < -1e-7), np.sum(np.abs(r) <= 1e-7)
        assert below <= 200 * tau + 1e-9 <= below + on + 2e-9 and on >= 4


def test_regression_huber_fit():
    h = rg.huber_fit([0, 0, 0, 1, 1, 1], [0, 1, 10, 2, 3, 4], epsilon=1, scale=1)
    assert h["beta"] == approx([1, 2], abs=1e-8) and h["weights"] == approx([1, 1, 1 / 9, 1, 1, 1], abs=1e-8)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    Y = 1 + X @ [2.0, -1.0] + rng.normal(0, 0.5, 300)
    assert rg.huber_fit(X, Y, epsilon=np.inf)["beta"] == approx(rg.ols_fit(X, Y))      # ε = ∞ is least squares
    f = rg.huber_fit(X, Y)                                                            # estimating equation Σψ(r/s)a = 0
    u = (Y - rg.predict(X, f["beta"])) / f["scale"]
    assert rg.add_intercept(X).T @ np.clip(u, -1.345, 1.345) == approx(np.zeros(3), abs=1e-6)
    assert f["scale"] == approx(np.median(np.abs(u * f["scale"])) / 0.6744897501960817)
    Yc = Y.copy(); Yc[:30] += 20                                                       # 10% wild stays: bounded pull
    assert abs(rg.huber_fit(X, Yc)["beta"][0] - 1) < 0.3 < abs(rg.ols_fit(X, Yc)[0] - 1)


def test_regression_ransac_trials():
    assert rg.ransac_trials(0.9, 6) == 7 and rg.ransac_trials(0.5, 6) == 293 and rg.ransac_trials(0.5, 2) == 17
    assert list(rg.ransac_trials([1.0, 0.9], 6)) == [1, 7]


def test_regression_ransac_fit():
    r = rg.ransac_fit([0, 1, 2, 3, 4, 5], [1, 3, 5, 7, 9, 30], 0.5, n_trials=200)
    assert r["beta"] == approx([1, 2]) and list(r["inliers"]) == [True] * 5 + [False] and r["n_inliers"] == 5
    assert rg.ols_fit([0, 1, 2, 3, 4, 5], [1, 3, 5, 7, 9, 30]) == approx([-2.6190476, 4.7142857])
    rng = np.random.default_rng(1)                                                     # 30% wild stays: removed
    X = rng.normal(size=(400, 2))
    Y = 1 + X @ [2.0, -1.0] + rng.normal(0, 0.2, 400)
    Y[:120] += rng.uniform(3, 10, 120)
    r = rg.ransac_fit(X, Y, 0.6, n_trials=300, seed=0)
    assert not r["inliers"][:120].any() and r["inliers"][120:].mean() > 0.98
    assert r["beta"] == approx([1, 2, -1], abs=0.05)
    collinear = rg.ransac_fit([[0, 0], [1, 1], [2, 2], [3, 0]], [0, 1, 2, 3], 0.1, n_trials=20)   # rows 1-3 lie on a line
    assert collinear["n_degenerate"] > 0



def test_regression_isotonic_fit():
    m = rg.isotonic_fit([1, 2, 3, 4, 5], [1, 3, 2, 4, 3.5])
    assert m["fitted"] == approx([1, 2.5, 2.5, 3.75, 3.75]) and m["levels"] == approx([1, 2.5, 3.75])
    b = rg.isotonic_fit(range(1, 7), [0, 1, 0, 0, 1, 1])
    assert b["fitted"] == approx([0, 1 / 3, 1 / 3, 1 / 3, 1, 1]) and b["levels"] == approx([0, 1 / 3, 1]) and list(b["weights"]) == [1, 3, 2]
    t = rg.isotonic_fit([1, 1, 2], [0, 1, 0])
    assert t["fitted"] == approx([1 / 3] * 3) and list(t["knots"]) == [1, 2]
    from sklearn.isotonic import IsotonicRegression  # weighted, tied, 0/1: as sklearn
    rng = np.random.default_rng(0)
    x = rng.integers(0, 40, 500).astype(float)
    y = rng.binomial(1, 1 / (1 + np.exp(-(x - 20) / 5)))
    w = rng.uniform(0.5, 2, 500)
    f = rg.isotonic_fit(x, y, w)
    assert f["fitted"] == approx(IsotonicRegression().fit(x, y, sample_weight=w).predict(x), abs=1e-12)
    assert np.all(np.diff(f["levels"]) > 0) and f["weights"].sum() == approx(w.sum())


def test_regression_isotonic_predict():
    m = rg.isotonic_fit([1, 2, 3, 4, 5], [1, 3, 2, 4, 3.5])
    assert rg.isotonic_predict(m, [0, 1.5, 2.5, 3.5, 9]) == approx([1, 1.75, 2.5, 3.125, 3.75])
    from sklearn.isotonic import IsotonicRegression
    rng = np.random.default_rng(1)
    x, xn = rng.normal(size=300), np.linspace(-4, 4, 101)
    y = rng.binomial(1, 1 / (1 + np.exp(-2 * x)))
    ir = IsotonicRegression(out_of_bounds="clip").fit(x, y)
    assert rg.isotonic_predict(rg.isotonic_fit(x, y), xn) == approx(ir.predict(xn), abs=1e-12)


GP_TH = {"rbf": {"sd": 2.0, "ell": 3.0}, "per": {"sd": 1.5, "ell_p": 0.8, "period": 24.0},
         "rbf+per": {"sd": 2.0, "ell": 3.0, "sd_p": 1.5, "ell_p": 0.8, "period": 24.0},
         "rbf*per": {"sd": 2.0, "ell": 30.0, "ell_p": 0.8, "period": 24.0}}


def test_regression_gp_kernel():
    assert rg.gp_kernel([0], [1], "rbf", {"sd": 2, "ell": 1})[0, 0] == approx(2.42612264)
    assert rg.gp_kernel([0], [1, 2, 4], "per", {"sd": 1, "ell_p": 1, "period": 4})[0] == approx([0.36787944, 0.13533528, 1])
    th = {"sd": 2, "ell": 1, "sd_p": 1, "ell_p": 1, "period": 4}
    assert rg.gp_kernel([0], [1], "rbf+per", th)[0, 0] == approx(2.79400208)
    assert rg.gp_kernel([0], [1], "rbf*per", {"sd": 2, "ell": 1, "ell_p": 1, "period": 4})[0, 0] == approx(0.89252064)
    x = np.linspace(0, 72, 40)
    for kind, t in GP_TH.items():                                         # symmetric, positive semi-definite
        K = rg.gp_kernel(x, x, kind, t)
        assert K == approx(K.T) and np.linalg.eigvalsh(K).min() > -1e-8 * K.max()
    from sklearn.gaussian_process.kernels import RBF, ExpSineSquared
    from sklearn.gaussian_process.kernels import ConstantKernel as C
    sk = C(4.0) * RBF(3.0) + C(2.25) * ExpSineSquared(0.8, 24.0)
    assert rg.gp_kernel(x, x, "rbf+per", GP_TH["rbf+per"]) == approx(sk(x[:, None]), abs=1e-12)
    with pytest.raises(ValueError):
        rg.gp_kernel([0], [1], "matern", {})


def test_regression_gp_condition():
    m = rg.gp_condition([0], [2], "rbf", {"sd": 1, "ell": 1}, 1.0)
    assert m["lml"] == approx(-2.26551212) and m["alpha"] == approx([1.0])
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ExpSineSquared, WhiteKernel
    from sklearn.gaussian_process.kernels import ConstantKernel as C
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0, 72, 30)); y = 3 * np.sin(2 * np.pi * x / 24) + rng.normal(0, 1, 30)
    sk = GaussianProcessRegressor(C(4.0) * RBF(3.0) + C(2.25) * ExpSineSquared(0.8, 24.0) + WhiteKernel(0.49), optimizer=None)
    sk.fit(x[:, None], y)
    assert rg.gp_condition(x, y, "rbf+per", GP_TH["rbf+per"], 0.7)["lml"] == approx(sk.log_marginal_likelihood_value_, rel=1e-10)


def test_regression_gp_fit():
    f = rg.gp_fit([0, 100, 200, 300], [1, -1, 1, -1], "rbf", bounds={"ell": (0.5, 1)}, mean=0.0)
    assert f["lml"] == approx(-5.67575413) and f["theta"]["sd"] ** 2 + f["noise_sd"] ** 2 == approx(1, abs=1e-6)
    rng = np.random.default_rng(5)
    x = np.sort(rng.uniform(0, 72, 25)); y = 3 * np.sin(2 * np.pi * x / 24) + rng.normal(0, 1, 25)
    for kind, t in GP_TH.items():                                         # analytic gradient = finite differences
        lp = np.log([t[k] for k in rg.GP_PARAMS[kind]] + [0.7])
        f0, g = rg._gp_nlml(lp, x, y - y.mean(), kind)
        num = [(rg._gp_nlml(lp + h, x, y - y.mean(), kind)[0] - rg._gp_nlml(lp - h, x, y - y.mean(), kind)[0]) / 2e-6
               for h in np.eye(len(lp)) * 1e-6]
        assert g == approx(num, rel=1e-4, abs=1e-6)
    fit = rg.gp_fit(x, y, "per")
    assert fit["lml"] >= fit["starts"].max() - 1e-9 and 22 < fit["theta"]["period"] < 26   # recovers the 24 h cycle
    start = rg.gp_fit(x, y, "per", init={"sd": 2, "ell_p": 1, "period": 20}, noise_init=1.0, n_starts=0)
    assert len(start["starts"]) == 1 and start["lml"] <= fit["lml"] + 1e-6


def test_regression_gp_sparse():
    s = rg.gp_sparse([0], [2], [0], "rbf", {"sd": 1, "ell": 1}, 1.0)
    assert s["bound"] == approx(-2.26551212, abs=1e-7) and s["trace"] == approx(0, abs=1e-7)
    s = rg.gp_sparse([0, 1], [2, 0], [0], "rbf", {"sd": 1, "ell": 1}, 1.0)
    assert s["trace"] == approx(0.63212056) and s["bound"] == approx(-3.74029715, abs=1e-7)
    rng = np.random.default_rng(7)
    x = np.sort(rng.uniform(0, 72, 40)); y = 70 + 3 * np.sin(2 * np.pi * x / 24) + rng.normal(0, 1, 40)
    ex = rg.gp_condition(x, y, "rbf+per", GP_TH["rbf+per"], 1.0, mean=70)
    full = rg.gp_sparse(x, y, x, "rbf+per", GP_TH["rbf+per"], 1.0, mean=70, jitter=0)   # z = x: the exact GP
    assert full["bound"] == approx(ex["lml"], abs=1e-6)
    few = rg.gp_sparse(x, y, np.linspace(0, 72, 6), "rbf+per", GP_TH["rbf+per"], 1.0, mean=70)
    assert few["bound"] < ex["lml"] and few["trace"] > 0


def test_regression_gp_predict():
    m = rg.gp_condition([0], [2], "rbf", {"sd": 1, "ell": 1}, 1.0)
    p = rg.gp_predict(m, [1, 0])
    assert p["mean"] == approx([0.60653066, 1]) and p["sd_f"] == approx([0.90336055, 0.70710678])
    assert p["sd_y"][0] == approx(1.34761281)
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ExpSineSquared
    from sklearn.gaussian_process.kernels import ConstantKernel as C
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0, 72, 30)); y = 3 * np.sin(2 * np.pi * x / 24) + rng.normal(0, 1, 30); xs = np.linspace(-5, 100, 50)
    sk = GaussianProcessRegressor(C(4.0) * RBF(30.0) * ExpSineSquared(0.8, 24.0), alpha=0.49, optimizer=None).fit(x[:, None], y)
    mu, sd = sk.predict(xs[:, None], return_std=True)
    p = rg.gp_predict(rg.gp_condition(x, y, "rbf*per", GP_TH["rbf*per"], 0.7), xs)
    assert p["mean"] == approx(mu, abs=1e-8) and p["sd_f"] == approx(sd, abs=1e-6)
    ex = rg.gp_condition(x, y, "rbf*per", GP_TH["rbf*per"], 0.7)
    sp = rg.gp_predict(rg.gp_sparse(x, y, x, "rbf*per", GP_TH["rbf*per"], 0.7, jitter=0), xs)   # sparse with z = x
    assert sp["mean"] == approx(rg.gp_predict(ex, xs)["mean"], abs=1e-6) and sp["sd_f"] == approx(rg.gp_predict(ex, xs)["sd_f"], abs=1e-5)


def test_regression_gp_fit_shared():
    f = rg.gp_fit_shared([[1, -1], [3, -3]], "rbf", x=[0, 100], mean=0.0, bounds={"ell": (0.5, 1)})
    assert f["lml"] == approx(-8.89462996) and f["theta"]["sd"] ** 2 + f["noise_sd"] ** 2 == approx(5, abs=1e-4)
    rng = np.random.default_rng(8)
    x = np.arange(48.0); L = np.linalg.cholesky(rg.gp_kernel(x, x, "rbf+per", GP_TH["rbf+per"]) + 0.49 * np.eye(48))
    Y = 70 + rng.normal(size=(60, 48)) @ L.T
    f = rg.gp_fit_shared(Y, "rbf+per", mean=70.0, bounds={"period": (23.99, 24.01)})
    assert f["lml"] == approx(sum(rg.gp_condition(x, y, "rbf+per", f["theta"], f["noise_sd"], 70.0)["lml"] for y in Y))
    assert f["lml"] >= sum(rg.gp_condition(x, y, "rbf+per", GP_TH["rbf+per"], 0.7, 70.0)["lml"] for y in Y)   # beats the truth's
    assert f["noise_sd"] == approx(0.7, rel=0.05) and f["theta"]["ell"] == approx(3, rel=0.15)                # and is near it
    one = rg.gp_fit(x, Y[0], "rbf", mean=70.0)                             # one patient: gp_fit
    assert rg.gp_fit_shared(Y[:1], "rbf", mean=70.0)["lml"] == approx(one["lml"], abs=1e-3)


def test_regression_gp_rolling():
    A = {"kind": "rbf", "theta": {"sd": 1, "ell": 1}, "noise_sd": 1.0, "mean": 0.0}; B = {**A, "mean": 2.0}
    r = rg.gp_rolling([2, 0], [A, B], leads=(1, 2))
    assert r["mean"][0, 1, 0, 0] == approx(0.60653066) and r["sd"][1, 0, 0] == approx(1.34761281)
    assert r["log_evidence"][0, 1, 0] == approx(-2.26551212) and r["share"][0, 1] == approx([0.26894142, 0.73105858])
    assert r["share"][0, 0] == approx([0.5, 0.5]) and r["mean"][0, 0, 1] == approx([0, 2]) and np.isnan(r["mean"][0, 1, 1]).all()
    rng = np.random.default_rng(2)                                        # the same answer as refitting after every reading
    x = np.sort(rng.uniform(0, 72, 30)); Y = rng.normal(70, 3, (3, 30)); th = GP_TH["rbf+per"]
    r = rg.gp_rolling(Y, [{"kind": "rbf+per", "theta": th, "noise_sd": 0.7, "mean": 70.0}], leads=(1, 5), x=x)
    for t in (1, 12, 25):
        for p in range(3):
            m = rg.gp_condition(x[:t], Y[p, :t], "rbf+per", th, 0.7, 70.0); q = rg.gp_predict(m, x[[t, t + 4]])
            assert r["mean"][p, t, :, 0] == approx(q["mean"], abs=1e-8) and r["sd"][t, :, 0] == approx(q["sd_y"], abs=1e-8)
            assert r["log_evidence"][p, t, 0] == approx(m["lml"], abs=1e-8)

# ── classification ──────────────────────────────────────────────────────────────────────────────────────────────────
def test_classification_sigmoid():
    assert cl.sigmoid(0) == 0.5 and cl.sigmoid(LN3) == approx(0.75)


def test_classification_log_loss():
    assert cl.log_loss([1, 0], [0.5, 0.5]) == approx(math.log(2))


def test_classification_log_loss_gradient():
    assert cl.log_loss_gradient([0, 1], [0, 1], [0, 0]) == approx([0, -0.25])
    assert cl.log_loss_gradient([0, 1], [0, 1], [0, 0], per_patient=True) == approx(np.array([[0.5, 0], [-0.5, -0.5]]))


def test_classification_log_loss_hessian():
    assert cl.log_loss_hessian([0, 1], [0, 0]) == approx(np.array([[0.25, 0.125], [0.125, 0.125]]))


def test_classification_logistic_fit():
    beta = cl.logistic_fit([0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 0, 1, 1, 1])
    assert beta == approx([-LN3, 2 * LN3], abs=1e-4)


def test_classification_logistic_predict_proba():
    assert cl.logistic_predict_proba([1], [0, LN3]) == approx([0.75])


def test_classification_logistic_lambda_max():
    assert cl.logistic_lambda_max([0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 0, 1, 1, 1]) == approx(0.125)


def test_classification_logistic_path():
    x, y = [0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 0, 1, 1, 1]
    l1 = cl.logistic_path(x, y, [0.125, 1 / 16, 0.0], penalty="l1")
    assert l1[0] == approx([0, 0], abs=1e-8)
    assert l1[1] == approx([-math.log(5 / 3), 2 * math.log(5 / 3)], abs=1e-7)
    assert l1[2] == approx([-LN3, 2 * LN3], abs=1e-7)                           # λ = 0: the unpenalised fit
    lam = 1 / (48 * math.log(2))
    l2 = cl.logistic_path(x, y, [lam], penalty="l2")[0]
    assert l2 == approx([-math.log(2), 2 * math.log(2)], abs=1e-7)
    assert cl.logistic_fit(x, y, l2=lam) == approx(l2, abs=1e-4)                 # the same objective as logistic_fit
    with pytest.raises(ValueError):
        cl.logistic_path(x, y, [0.1], penalty="l3")


def test_classification_linearly_separable():
    assert cl.linearly_separable([0, 1, 2, 3], [0, 0, 1, 1]) and not cl.linearly_separable([0, 2, 1, 3], [0, 0, 1, 1])
    sq = [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert cl.linearly_separable(sq, [0, 0, 0, 1]) and not cl.linearly_separable(sq, [0, 1, 1, 0])
    assert cl.linearly_separable([0.3, 1.2, 2.5], [0, 0, 0])


def test_classification_logistic_separated():
    y = [0, 0, 1, 1]
    assert cl.logistic_separated([0, 1, 1, 2], y).tolist() == [True, False, False, True]      # the two at 1 on the line
    assert not cl.linearly_separable([0, 1, 1, 2], y)                                          # which is not complete
    assert not cl.logistic_separated([0, 2, 1, 3], y).any() and cl.logistic_separated([0, 1, 2, 3], y).all()
    practice = np.array([[0, 0], [0, 0], [1, 0], [1, 0], [0, 1], [0, 1]])                      # a (reference), b, c
    assert cl.logistic_separated(practice, [1, 1, 0, 1, 0, 1]).tolist() == [True, True, False, False, False, False]
    assert not cl.logistic_separated(practice, [0, 1, 0, 1, 0, 1]).any()


def test_classification_knn_predict():
    X, y = [0, 1, 10], [0, 0, 1]
    assert cl.knn_predict(X, y, [2, 8], k=1).tolist() == [0, 1] and cl.knn_predict(X, y, [8], k=3).tolist() == [0]


def test_classification_knn_neighbours():
    idx, dist = cl.knn_neighbours([0, 1, 10], [2], k=2)
    assert idx.tolist() == [[1, 0]] and dist == approx(np.array([[1, 2]]))
    idx, dist = cl.knn_neighbours([0, 1, 10], [0, 1, 10], k=1, loo=True)
    assert idx.tolist() == [[1], [0], [1]] and dist == approx(np.array([[1], [1], [9]]))
    with pytest.raises(ValueError):
        cl.knn_neighbours([0, 1, 10], [2], k=1, loo=True)


def test_classification_knn_proba():
    X, y = [0, 1, 10], [0, 0, 1]
    assert cl.knn_proba(X, y, [8], k=1).tolist() == [1] and cl.knn_proba(X, y, [8], k=3) == approx([1 / 3])
    assert cl.knn_proba(X, y, [2], k=[1, 2, 3]) == approx(np.array([[0, 0, 1 / 3]]))
    rng = np.random.default_rng(0)                                   # an odd-k share above 1/2 is knn_predict's vote
    Xr, yr, Q = rng.normal(size=(60, 2)), rng.integers(0, 2, 60), rng.normal(size=(40, 2))
    assert ((cl.knn_proba(Xr, yr, Q, k=5) > 0.5).astype(int) == cl.knn_predict(Xr, yr, Q, k=5)).all()


def test_classification_gini():
    assert cl.gini([0, 0, 1, 1]) == 0.5 and cl.gini([1, 1]) == 0


def test_classification_best_split():
    assert cl.best_split([1, 2, 3, 4], [0, 0, 1, 1]) == (2.5, 0.0)


def test_classification_split_scores():
    s = cl.split_scores([0, 0, 1, 1], [0, 0, 1, 1])
    assert (s["gini"], s["gini_after"], s["info_gain"], s["split_info"], s["gain_ratio"]) == approx((0.5, 0, 1, 1, 1))
    s = cl.split_scores([0, 0, 1, 1], [0, 1, 2, 3])
    assert (s["info_gain"], s["split_info"], s["gain_ratio"]) == approx((1, 2, 0.5))
    s = cl.split_scores([0, 0, 1, 1], [0, 1, 0, 1])
    assert (s["gini_gain"], s["info_gain"], s["split_info"], s["gain_ratio"]) == approx((0, 0, 1, 0), abs=1e-12)
    assert math.isnan(cl.split_scores([0, 1], [5, 5])["gain_ratio"])


def _tree4():
    return cl.tree_fit([[1], [2], [3], [4]], [0, 0, 1, 1])


def test_classification_tree_fit():
    t = _tree4()
    assert t["feature"].tolist() == [0, -1, -1] and t["threshold"][0] == 2.5
    assert t["left"].tolist() == [1, -1, -1] and t["right"].tolist() == [2, -1, -1]
    assert t["n"].tolist() == [4, 2, 2] and t["n1"].tolist() == [2, 0, 2] and t["depth"].tolist() == [0, 1, 1]
    assert t["impurity"].tolist() == approx([0.5, 0, 0])
    assert cl.tree_fit([[1], [2], [3], [4]], [0, 0, 1, 1], max_depth=0)["n"].tolist() == [4]
    assert cl.tree_fit([[1], [2], [3], [4]], [0, 1, 0, 1], min_leaf=2)["feature"].tolist() == [-1]   # 2|2 split: no gain


def test_classification_tree_apply():
    t = _tree4()
    assert cl.tree_apply(t, [[0], [2.5], [3]]).tolist() == [1, 1, 2]
    assert cl.tree_apply(t, [[0], [2.5], [3]], max_depth=0).tolist() == [0, 0, 0]


def test_classification_tree_predict_proba():
    t = _tree4()
    assert cl.tree_predict_proba(t, [[0], [3]]).tolist() == [0, 1]
    assert cl.tree_predict_proba(t, [[0], [3]], max_depth=0).tolist() == [0.5, 0.5]


def test_classification_ccp_path():
    t = cl.tree_fit([[1], [2], [3], [4]], [0, 1, 1, 1])
    assert t["threshold"][0] == 1.5
    p = cl.ccp_path(t)
    assert p["alpha"].tolist() == approx([0, 0.375]) and p["impurity"].tolist() == approx([0, 0.375])
    assert p["leaves"].tolist() == [2, 1] and p["node"].tolist() == [-1, 0]


def test_classification_tree_prune():
    t = cl.tree_fit([[1], [2], [3], [4]], [0, 1, 1, 1])
    assert (cl.tree_prune(t, 0.3)["feature"] < 0).sum() == 2
    r = cl.tree_prune(t, 0.375)
    assert r["feature"].tolist() == [-1] and r["n"].tolist() == [4] and r["n1"].tolist() == [3]


def test_classification_tree_rules():
    assert cl.tree_rules(_tree4(), ["x"]) == ["x ≤ 2.50", "    → 0 of 2 with the disease (0.00)", "x > 2.50",
                                             "    → 2 of 2 with the disease (1.00)"]


def test_classification_gaussian_nb_fit():
    m = cl.gaussian_nb_fit([0, 2, 4, 6], [0, 0, 1, 1])
    assert m["means"] == approx(np.array([[1], [5]])) and m["vars"] == approx(np.array([[1], [1]])) and m["priors"] == approx([0.5, 0.5])


def test_classification_gaussian_nb_predict_proba():
    m = cl.gaussian_nb_fit([0, 2, 4, 6], [0, 0, 1, 1])
    assert cl.gaussian_nb_predict_proba(m, [3]) == approx(np.array([[0.5, 0.5]]))


def test_classification_word_counts():
    X, vocab = cl.word_counts(["Chest pain, chest", "pain 7/10"])
    assert vocab == ["chest", "pain"] and X.tolist() == [[2, 1], [0, 1]]
    assert cl.word_counts(["pain cough"], vocab=["chest", "pain"])[0].tolist() == [[0, 1]]


def test_classification_multinomial_nb_fit():
    m = cl.multinomial_nb_fit([[3, 1], [1, 3]], [0, 1])
    assert np.exp(m["log_theta"]) == approx(np.array([[2 / 3, 1 / 3], [1 / 3, 2 / 3]])) and m["priors"] == approx([0.5, 0.5])


def test_classification_bernoulli_nb_fit():
    m = cl.bernoulli_nb_fit([[1, 0], [1, 1], [0, 1], [1, 1]], [0, 0, 1, 1])
    assert m["p"] == approx(np.array([[3 / 4, 1 / 2], [1 / 2, 3 / 4]]))


def test_classification_complement_nb_fit():
    m = cl.complement_nb_fit([[3, 1], [1, 3]], [0, 1])
    assert m["w"] == approx(np.log(np.array([[1 / 3, 2 / 3], [2 / 3, 1 / 3]])))
    mn = cl.complement_nb_fit([[3, 1], [1, 3]], [0, 1], norm=True)
    assert mn["w"] == approx(np.array([[-0.7304, -0.2696], [-0.2696, -0.7304]]), abs=1e-4)


def test_classification_nb_log_joint():
    L = cl.nb_log_joint(cl.multinomial_nb_fit([[3, 1], [1, 3]], [0, 1]), [[1, 0]])
    assert L[0, 1] - L[0, 0] == approx(-math.log(2))
    G = cl.nb_log_joint(cl.gaussian_nb_fit([0, 2, 4, 6], [0, 0, 1, 1]), [5])
    assert G[0, 1] - G[0, 0] == approx(8.0)
    C = cl.nb_log_joint(cl.complement_nb_fit([[3, 1], [1, 3]], [0, 1]), [[1, 0]])
    assert C[0] == approx([math.log(3), math.log(1.5)])


def test_classification_nb_predict_proba():
    m = cl.multinomial_nb_fit([[3, 1], [1, 3]], [0, 1])
    assert cl.nb_predict_proba(m, [[1, 0], [2, 0]])[:, 1] == approx([1 / 3, 1 / 5])
    assert cl.nb_predict_proba(m, [[1, 0]], priors=[0.2, 0.8])[0, 1] == approx(2 / 3)
    b = cl.bernoulli_nb_fit([[1, 0], [1, 1], [0, 1], [1, 1]], [0, 0, 1, 1])
    assert cl.nb_predict_proba(b, [[1, 0]])[0, 1] == approx(1 / 4)


def test_classification_perceptron():
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    beta, mistakes = cl.perceptron(X, [0, 0, 0, 1])
    assert mistakes[-1] == 0 and ((rg.add_intercept(X) @ beta) > 0).astype(int).tolist() == [0, 0, 0, 1]


def test_classification_online_fit():
    X, y = [[1, 0], [0, 1]], [1, 0]
    p = cl.online_fit(X, y, "perceptron")
    assert p["path"].tolist() == [[0, 0, 0], [1, 1, 0], [0, 1, -1]] and p["mistake"].tolist() == [True, True]
    pa = cl.online_fit(X, y, "pa")
    assert pa["step"] == approx([0.5, 0.75]) and pa["beta"] == approx([-0.25, 0.5, -0.75])
    assert -(np.array([1, 0, 1]) @ pa["beta"]) == approx(1)                      # patient 2's margin after the step
    assert cl.online_fit(X, y, "pa", C=0.5)["beta"] == approx([0, 0.5, -0.5])
    s5 = 1 / (1 + math.exp(-0.5))
    assert s5 == approx(0.62245933)
    assert cl.online_fit(X, y, "sgd")["beta"] == approx([0.5 - s5, 0.5, -s5])
    assert cl.online_fit(X, y, "sgd", schedule="invsqrt")["step"] == approx([0.5, s5 / math.sqrt(2)])
    AND = [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert cl.online_fit(AND, [0, 0, 0, 1])["beta"] == approx(cl.perceptron(AND, [0, 0, 0, 1], n_epochs=1)[0])
    with pytest.raises(ValueError):
        cl.online_fit(X, y, "adam")


def test_classification_svm_kernel():
    u, v = [[1, 2]], [[3, 4]]
    assert cl.svm_kernel(u, v)[0, 0] == approx(11) and cl.svm_kernel(u, v, "poly")[0, 0] == approx(144)
    phi = lambda a: np.array([1, math.sqrt(2) * a[0], math.sqrt(2) * a[1], a[0] ** 2, a[1] ** 2, math.sqrt(2) * a[0] * a[1]])
    assert phi(u[0]) @ phi(v[0]) == approx(144)
    assert cl.svm_kernel(u, v, "rbf", gamma=0.5)[0, 0] == approx(math.exp(-4))


SVM_HARD_X = [[0, 0], [1, 0], [0, 1], [-1, -1], [0, -1], [2, 2], [3, 2], [2, 3], [3, 3], [4, 1]]
SVM_HARD_Y = [0] * 5 + [1] * 5


def test_classification_svm_fit():
    m = cl.svm_fit(SVM_HARD_X, SVM_HARD_Y, C=1000, tol=1e-10)
    assert m["converged"] and m["sv"].tolist() == [1, 2, 5]
    assert m["alpha"][[1, 2, 5]] == approx([2 / 9, 2 / 9, 4 / 9], abs=1e-8) and m["w"] == approx([2 / 3, 2 / 3], abs=1e-8)
    assert m["b"] == approx(-5 / 3, abs=1e-8) and 2 / m["norm_w"] == approx(3 / math.sqrt(2)) and m["dual"] == approx(4 / 9)
    m = cl.svm_fit([-1, 1], [0, 1], C=0.1, tol=1e-10)                  # soft margin: both α capped at C
    assert m["alpha"] == approx([0.1, 0.1]) and m["w"] == approx([0.2]) and m["b"] == approx(0, abs=1e-12)
    assert m["dual"] == approx(0.5 * 0.2 ** 2 + 0.1 * (0.8 + 0.8))       # primal = dual = 0.18
    m = cl.svm_fit([[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0], C=100, kernel="poly", tol=1e-10)
    assert m["alpha"] == approx([10 / 3, 8 / 3, 8 / 3, 2], abs=1e-8) and m["b"] == approx(-1, abs=1e-8)


def test_classification_svm_decision():
    m = cl.svm_fit(SVM_HARD_X, SVM_HARD_Y, C=1000, tol=1e-10)
    assert cl.svm_decision(m, [[1, 1], [2, 2], [0, 0]]) == approx([-1 / 3, 1, -5 / 3], abs=1e-8)


DA_SQUARE_X = [[0, 0], [2, 0], [0, 2], [2, 2], [4, 4], [6, 4], [4, 6], [6, 6]]


def test_classification_lda_fit():
    m = cl.lda_fit([0, 2, 4, 6], [0, 0, 1, 1])
    assert m["means"] == approx(np.array([[1], [5]])) and m["pooled"] == approx(np.array([[2]]))
    assert m["w"] == approx([2]) and m["b"] == approx(-6)
    m2 = cl.lda_fit(DA_SQUARE_X, [0] * 4 + [1] * 4)
    assert m2["pooled"] == approx(np.eye(2) * 4 / 3) and m2["w"] == approx([3, 3]) and m2["b"] == approx(-18)
    with pytest.raises(ValueError):
        cl.lda_fit([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]], [0, 0, 1, 1])        # n − K = 2 < d = 3


def test_classification_qda_fit():
    m = cl.qda_fit([0, 2, 3, 5, 7], [0, 0, 1, 1, 1])
    assert m["means"] == approx(np.array([[1], [5]])) and m["covs"][:, 0, 0] == approx([2, 4]) and m["priors"] == approx([0.4, 0.6])
    with pytest.raises(ValueError):
        cl.qda_fit([[0, 0], [1, 1], [5, 5], [6, 7], [7, 5]], [0, 0, 1, 1, 1])          # class 0: 2 patients, 2 features


def test_classification_da_log_joint():
    L = cl.da_log_joint(cl.lda_fit([0, 2, 4, 6], [0, 0, 1, 1]), [4])
    assert L[0] == approx([-4.20865930, -2.20865930]) and L[0, 1] - L[0, 0] == approx(2.0)
    L2 = cl.da_log_joint(cl.lda_fit(DA_SQUARE_X, [0] * 4 + [1] * 4), [[3, 3], [4, 4]])
    assert L2[:, 1] - L2[:, 0] == approx([0, 6])                                          # b + w·x = −18 + 3·(x₁ + x₂)


def test_classification_da_predict_proba():
    assert cl.da_predict_proba(cl.lda_fit([0, 2, 4, 6], [0, 0, 1, 1]), [3, 4])[:, 1] == approx([0.5, 0.88079708])
    assert cl.da_predict_proba(cl.qda_fit([0, 2, 3, 5, 7], [0, 0, 1, 1, 1]), [3])[0, 1] == approx(0.63619602)


CENT_X, CENT_Y = [0, 2, 4, 6, 8], [0, 0, 0, 1, 1]


def test_classification_centroid_fit():
    m = cl.centroid_fit(CENT_X, CENT_Y)
    assert m["centroids"][:, 0] == approx([2, 7]) and m["overall"] == approx([4]) and m["s"] ** 2 == approx([10 / 3])
    assert m["t"][:, 0] == approx([-3, 3]) and m["active"].tolist() == [True]
    m1 = cl.centroid_fit(CENT_X, CENT_Y, shrink=1)
    assert m1["t_shrunk"][:, 0] == approx([-2, 2]) and m1["centroids"][:, 0] == approx([2.66666667, 6])
    m3 = cl.centroid_fit(CENT_X, CENT_Y, shrink=3)
    assert m3["centroids"][:, 0] == approx([4, 4]) and m3["active"].tolist() == [False]
    two = cl.centroid_fit([[0, 0], [2, 1], [4, 0], [6, 1]], [0, 0, 1, 1])            # marker 2: equal means
    assert two["active"].tolist() == [True, False]
    assert cl.centroid_fit(CENT_X, CENT_Y, s0=None)["s0"] == approx(np.sqrt(10 / 3))  # median of one s_j
    with pytest.raises(ValueError):
        cl.centroid_fit([[0, 1], [2, 1], [4, 1], [6, 1]], [0, 0, 1, 1])                # marker 2 has no spread


def test_classification_centroid_scores():
    m = cl.centroid_fit([0, 2, 4, 6], [0, 0, 1, 1])
    assert cl.centroid_scores(m, [4], prior=False)[0] == approx([4.5, 0.5])
    assert cl.centroid_scores(m, [4])[0] == approx([5.88629436, 1.88629436])


def test_classification_centroid_predict_proba():
    assert cl.centroid_predict_proba(cl.centroid_fit([0, 2, 4, 6], [0, 0, 1, 1]), [4])[0, 1] == approx(0.88079708)
    m = cl.centroid_fit(CENT_X, CENT_Y)
    assert cl.centroid_predict_proba(m, [5])[0, 1] == approx(0.58529168)
    assert cl.centroid_predict_proba(m, [5], prior=False)[0, 1] == approx(0.67917870)
    flat = cl.centroid_fit([[0, 1], [2, 9], [4, 0], [6, 7], [8, 3]], CENT_Y, shrink=50)  # every marker shrunk away
    assert np.unique(cl.centroid_predict_proba(flat, np.random.default_rng(0).normal(0, 9, (500, 2)))[:, 1]).tolist() == approx([0.4])
    lda = cl.lda_fit(CENT_X, CENT_Y)                                                    # one marker: diagonal = full LDA
    assert cl.centroid_predict_proba(m, [1, 5, 9])[:, 1] == approx(cl.da_predict_proba(lda, [1, 5, 9])[:, 1])


def test_classification_centroid_rates():
    r = cl.centroid_rates(2.0)
    assert (r["sensitivity"], r["specificity"], r["auc"]) == approx((0.84134475, 0.84134475, 0.92135040))
    r = cl.centroid_rates([2.0, 0.0], prevalence=0.2)
    assert r["sensitivity"] == approx([0.62052230, 0]) and r["specificity"] == approx([0.95478627, 1])
    r0 = cl.centroid_rates(0.0)
    assert (float(r0["sensitivity"]), float(r0["auc"])) == approx((0.5, 0.5))



def test_classification_sigmoid_normal_mean():
    assert cl.sigmoid_normal_mean(0, [0.1, 9, 159]) == approx([0.5, 0.5, 0.5])
    assert cl.sigmoid_normal_mean(LN3, 0) == approx(0.75)
    assert cl.sigmoid_normal_mean([0.40105814, -0.40105814], 0.80631473) == approx([0.58468155, 0.41531845])
    from scipy.integrate import quad  # a wide bell, against quadrature
    ex = quad(lambda f: cl.sigmoid(f) * np.exp(-(f - 5) ** 2 / 318) / np.sqrt(318 * np.pi), -200, 200, points=[0], limit=800)[0]
    assert cl.sigmoid_normal_mean(5, 159) == approx(ex, abs=1e-10)


def test_classification_gpc_laplace():
    m = cl.gpc_laplace([0], [1], sd=1, ell=1)                                       # one patient: f = 1 − σ(f)
    assert m["f"] == approx([0.40105814]) and m["pi"] == approx([0.59894186]) and m["converged"]
    assert m["sW"] ** 2 == approx([0.24021051]) and m["lml"] == approx(-0.70065512)
    two = cl.gpc_laplace([0, 100], [0, 1], sd=1, ell=1)                             # far apart: K diagonal
    assert two["f"] == approx([-0.40105814, 0.40105814]) and two["lml"] == approx(-1.40131025)
    X, y = [[0, 0], [1, 0], [0, 1], [2, 2], [3, 2]], [0, 0, 1, 1, 1]
    for sd, ell, mean in ((1.0, 1.0, 0.0), (3.0, 0.7, -1.0)):                       # the mode: f − m = K(y − σ(f))
        m = cl.gpc_laplace(X, y, sd, ell, mean)
        K = sd ** 2 * cl.svm_kernel(X, X, "rbf", gamma=1 / (2 * ell ** 2))
        assert m["f"] - mean == approx(K @ (np.array(y) - cl.sigmoid(m["f"])), abs=1e-8)


def test_classification_gpc_predict():
    m = cl.gpc_laplace([0], [1], sd=1, ell=1)
    p = cl.gpc_predict(m, [0, 100])
    assert p["mean"] == approx([0.40105814, 0]) and p["var"] == approx([0.80631473, 1])
    assert p["p_map"] == approx([0.59894186, 0.5]) and p["p"] == approx([0.58650155, 0.5])
    assert p["p_bell"] == approx([0.58468155, 0.5])
    assert cl.gpc_predict(cl.gpc_laplace([0], [1], sd=1, ell=1, mean=-2), [100])["p"][0] == approx(cl.sigmoid(-2 / np.sqrt(1 + np.pi / 8)))
    sym = cl.gpc_predict(cl.gpc_laplace([-1, 1], [0, 1], sd=2, ell=1), [0])         # mirror image: even odds
    assert sym["mean"][0] == approx(0, abs=1e-12) and sym["p"][0] == approx(0.5)


def test_classification_gpc_fit():
    g = cl.gpc_fit([0], [1], [0.5, 1, 2], [1])
    assert g["grid"].ravel() == approx([-0.69394517, -0.70065512, -0.72358722]) and g["sd"] == 0.5
    assert g["f"] == approx([0.11765503])



def test_classification_gpc_sample():
    m = cl.gpc_sample([0], [1], sd=1, ell=1, n_samples=20000, burn=1000, thin=5)    # exact moments by quadrature
    f = m["samples"][:, 0]
    assert m["samples"].shape == (20000, 1) and cl.sigmoid(f).mean() == approx(0.58675807, abs=0.01)
    assert f.mean() == approx(0.41324193, abs=0.02) and (f ** 2).mean() == approx(1.0, abs=0.03)
    again = cl.gpc_sample([0], [1], sd=1, ell=1, n_samples=50, burn=10, thin=2)
    assert np.array_equal(again["samples"], cl.gpc_sample([0], [1], sd=1, ell=1, n_samples=50, burn=10, thin=2)["samples"])


def test_classification_gpc_sample_predict():
    m = cl.gpc_sample([0], [1], sd=1, ell=1, n_samples=20000, burn=1000, thin=5)
    p = cl.gpc_sample_predict(m, [0, 100])
    assert p["p"][0] == approx(0.58675807, abs=0.01) and p["p"][1] == 0.5 and p["mean"][1] == 0 and p["sd"][1] == approx(1)
    assert p["v"][0] == approx(0, abs=1e-6) and p["v"][1] == approx(1)
    assert p["p"][0] == approx(cl.sigmoid(m["samples"][:, 0]).mean(), abs=1e-6)       # at a past patient v = 0
    d = cl.gpc_sample_predict(m, [0, 100], draws=True)["p_draws"]
    assert d.shape == (20000, 2) and d[:, 0] == approx(cl.sigmoid(m["samples"][:, 0]), abs=1e-6) and (d[:, 1] == 0.5).all()
    far = cl.gpc_sample_predict(m, [0, 100], score_seed=1)                            # with the score's own spread: σ(N(0, 1)) far away
    assert "p_draws" not in far and far["p"] == approx(p["p"]) and "p_star" not in p
    assert far["p_star"][:, 0] == approx(d[:, 0], abs=1e-3)                           # at a past patient v = 0, so nothing is added
    assert np.quantile(far["p_star"][:, 1], [0.05, 0.95]) == approx([0.16181, 0.83819], abs=0.01)


# ── ensembles ───────────────────────────────────────────────────────────────────────────────────────────────────────
def test_ensembles_bootstrap_sample():
    idx = en.bootstrap_sample(10_000)
    assert len(idx) == 10_000 and abs(len(np.unique(idx)) / 10_000 - (1 - math.exp(-1))) < 0.01


def test_ensembles_regression_tree_fit():
    t = en.regression_tree_fit([[1], [2], [3], [4]], [1, 1, 3, 5])
    assert t["feature"].tolist() == [0, -1, 0, -1, -1] and t["threshold"][[0, 2]] == approx([2.5, 3.5])
    assert t["value"] == approx([2.5, 1, 4, 3, 5]) and t["n"].tolist() == [4, 2, 2, 1, 1]
    t1 = en.regression_tree_fit([[1], [2], [3], [4]], [1, 1, 3, 5], max_depth=1)
    assert t1["feature"].tolist() == [0, -1, -1] and t1["value"] == approx([2.5, 1, 4]) and t1["impurity"][0] == approx(11 / 4)
    sk = pytest.importorskip("sklearn.tree")                     # same splits as sklearn's CART when no ties
    rng = np.random.default_rng(0)
    X, Xt = rng.normal(size=(300, 5)), rng.normal(size=(500, 5))
    y = X[:, 0] + np.sin(X[:, 1]) + rng.normal(size=300)
    ref = sk.DecisionTreeRegressor(min_samples_leaf=5, random_state=0).fit(X, y)
    assert en.regression_tree_predict(en.regression_tree_fit(X, y, min_leaf=5), Xt) == approx(ref.predict(Xt))


def test_ensembles_regression_tree_predict():
    t = en.regression_tree_fit([[1], [2], [3], [4]], [1, 1, 3, 5])
    assert en.regression_tree_predict(t, [[1], [2], [3], [4]]) == approx([1, 1, 3, 5])
    assert en.regression_tree_predict(t, [[0], [9]], max_depth=1) == approx([1, 4])
    assert en.regression_tree_predict(t, [[0]], max_depth=0) == approx([2.5])


def _bag():
    return en.bagging_fit([[1], [2], [3], [4]], [1, 1, 3, 5], idx=[[0, 0, 1, 2], [1, 2, 3, 3]], max_depth=0)


def test_ensembles_bagging_fit():
    m = _bag()
    assert [float(t["value"][0]) for t in m["trees"]] == approx([1.5, 3.5]) and m["n"] == 4
    r = en.bagging_fit(np.arange(20.0), np.arange(20.0), n_trees=3, seed=7)
    assert r["idx"].shape == (3, 20) and (r["idx"] == en.bagging_fit(np.arange(20.0), np.arange(20.0), n_trees=3, seed=7)["idx"]).all()


def test_ensembles_bagging_predict():
    m = _bag()
    assert en.bagging_predict(m, [[1], [5]]) == approx([2.5, 2.5])
    assert en.bagging_predict(m, [[1]], sizes=[1, 2]) == approx(np.array([[1.5], [2.5]]))


def test_ensembles_oob_predict():
    o = en.oob_predict(_bag(), [[1], [2], [3], [4]])
    assert o["n_trees"].tolist() == [1, 0, 0, 1] and o["pred"][[0, 3]] == approx([3.5, 1.5]) and np.isnan(o["pred"][[1, 2]]).all()
    assert en.oob_predict(_bag(), [[1], [2], [3], [4]], n_trees=1)["n_trees"].tolist() == [0, 0, 0, 1]


def test_ensembles_majority_vote():
    assert en.majority_vote([[1, 0, 1], [1, 1, 0], [0, 1, 1]]).tolist() == [1, 1, 1]


def test_ensembles_soft_vote():
    assert en.soft_vote([[0.9], [0.2], [0.4]]) == approx([0.5])


def test_ensembles_fit_stump():
    assert en.fit_stump([1, 2, 3, 4], [-1, -1, 1, 1]) == (0, 2.5, -1, 1)


def test_ensembles_stump_predict():
    assert en.stump_predict((0, 2.5, -1, 1), [1, 3]).tolist() == [-1, 1]


def test_ensembles_adaboost_step():
    alpha, w = en.adaboost_step([0.25] * 4, [1, 1, 1, -1], [1, 1, 1, 1])
    assert alpha == approx(0.5 * LN3) and w == approx([1 / 6, 1 / 6, 1 / 6, 0.5])


def test_ensembles_adaboost():
    model = en.adaboost([1, 2, 3, 4], [0, 0, 1, 1])
    assert en.adaboost_predict(model, [1, 2, 3, 4]).tolist() == [0, 0, 1, 1]


def test_ensembles_adaboost_predict():
    model = en.adaboost([1, 2, 3, 4], [0, 0, 1, 1])
    assert en.adaboost_predict(model, [1.5, 3.5]).tolist() == [0, 1]


def test_ensembles_gradient_boost():
    model = en.gradient_boost([1, 2], [0, 2], n_rounds=1, lr=1)
    assert model[0] == 1 and en.gradient_boost_predict(model, [1, 2]) == approx([0, 2])


def test_ensembles_gradient_boost_predict():
    assert en.gradient_boost_predict((1.0, []), [5]).tolist() == [1.0]


_FX, _FY = [[1, 0], [2, 1], [3, 0], [4, 1]], [0, 0, 1, 1]


def _forest(**kw):
    return en.forest_fit(_FX, _FY, idx=[[0, 1, 2, 3], [0, 1, 1, 2]], max_features=2, **kw)


def test_ensembles_forest_tree_fit():
    t = en.forest_tree_fit(_FX, _FY, max_features=2)
    assert t["feature"].tolist() == [0, -1, -1] and t["threshold"][0] == approx(2.5) and t["n"].tolist() == [4, 2, 2]
    assert t["n1"].tolist() == [2, 0, 2] and t["impurity"] == approx([0.5, 0, 0]) and set(t["drawn"][0]) == {0, 1}
    t1 = en.forest_tree_fit(_FX, _FY, max_features=1, seed=3)                    # one item offered per node
    assert all(len(dr) <= 1 for dr in t1["drawn"]) and (cl.tree_predict_proba(t1, _FX) == np.array(_FY)).all()
    rng = np.random.default_rng(0)                                               # all items offered = classification.tree_fit
    X, Xt = rng.normal(size=(400, 5)), rng.normal(size=(500, 5))
    y = (X[:, 0] + X[:, 1] ** 2 + rng.normal(size=400) > 1).astype(int)
    for leaf in (1, 5):
        assert cl.tree_predict_proba(en.forest_tree_fit(X, y, min_leaf=leaf), Xt) == approx(cl.tree_predict_proba(cl.tree_fit(X, y, min_leaf=leaf), Xt))
    sk = pytest.importorskip("sklearn.tree")                                     # and sklearn's CART where no two items tie
    t = en.forest_tree_fit(X, y, min_leaf=20)
    ref = sk.DecisionTreeClassifier(min_samples_leaf=20, random_state=0).fit(X, y)
    assert cl.tree_predict_proba(t, Xt) == approx(ref.predict_proba(Xt)[:, 1])
    assert en.mdi_importance({"trees": [t]}, 5) == approx(ref.feature_importances_)


def test_ensembles_forest_fit():
    m = _forest()
    a, b = m["trees"]
    assert a["feature"].tolist() == [0, -1, -1] and b["feature"].tolist() == [0, -1, -1] and b["threshold"][0] == approx(2.5)
    assert b["n"].tolist() == [4, 3, 1] and b["n1"].tolist() == [1, 0, 1] and m["n"] == 4
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(60, 4)), rng.integers(0, 2, 60)
    big, small = en.forest_fit(X, y, n_trees=5, max_features=2, seed=9), en.forest_fit(X, y, n_trees=3, max_features=2, seed=9)
    assert (big["idx"][:3] == small["idx"]).all() and all((u["feature"] == v["feature"]).all() for u, v in zip(big["trees"], small["trees"]))
    assert (en.forest_fit(X, y, n_trees=3, max_features=4, seed=9)["idx"] == small["idx"]).all()    # shared resamples across F


def test_ensembles_forest_votes():
    m = _forest()
    assert en.forest_votes(m, [[1.5, 0], [3, 0]]).tolist() == [[0, 1], [0, 1]]
    m0 = _forest(max_depth=0)
    assert en.forest_votes(m0, [[1, 0]], soft=True)[:, 0] == approx([0.5, 0.25]) and en.forest_votes(m0, [[1, 0]])[:, 0].tolist() == [0, 0]


def test_ensembles_forest_predict_proba():
    assert en.forest_predict_proba(_forest(max_depth=0), [[1, 0], [9, 9]]) == approx([0.375, 0.375])
    assert en.forest_predict_proba(_forest(max_depth=0), [[1, 0]], n_trees=1) == approx([0.5])


def test_ensembles_oob_mask():
    assert en.oob_mask(_forest()).tolist() == [[False] * 4, [False, False, False, True]]


def test_ensembles_forest_oob_proba():
    o = en.forest_oob_proba(_forest(), _FX)
    assert o["n_trees"].tolist() == [0, 0, 0, 1] and o["pred"][3] == approx(1) and np.isnan(o["pred"][:3]).all()


def test_ensembles_strength_correlation():
    r = en.strength_correlation([[1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 0, 1]], [1, 1, 0, 0])
    assert r["strength"] == approx(0.5) and r["correlation"] == approx(1 / 9) and r["c_s2"] == approx(4 / 9)
    assert r["bound"] == approx(1 / 3) and r["error"] == 0 and r["margin"] == approx([1, 1 / 3, 1 / 3, 1 / 3])
    M = np.ones((3, 4), bool); M[2, 0] = False                                   # tree 3 not counted for patient 0
    q = en.strength_correlation([[1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 0, 1]], [1, 1, 0, 0], M)
    sd = np.array([math.sqrt(0.75), math.sqrt(0.75), math.sqrt(1 - (2 * 2 / 3 - 1) ** 2)])
    assert q["strength"] == approx(0.5) and q["correlation"] == approx((1 / 3 - 1 / 4) / sd.mean() ** 2)


def test_ensembles_mdi_importance():
    assert en.mdi_importance(_forest(), 2) == approx([1, 0])


def test_ensembles_permutation_importance():
    first = lambda X: X[:, 0]
    neg_mse = lambda y, p: -np.mean((y - p) ** 2)
    r = en.permutation_importance(first, [[0, 5], [1, 7]], [0, 1], neg_mse, n_repeats=40, seed=3)
    rng = np.random.default_rng(3)
    swaps = [(rng.permutation(2)[0] == 1, rng.permutation(2))[0] for _ in range(40)]
    assert r["base"] == 0 and r["importance"][1] == 0 and r["drops"][:, 0].tolist() == [float(s) for s in swaps]


def test_ensembles_forest_oob_permutation():
    P = en.forest_oob_permutation(_forest(), _FX)
    assert P.shape == (2, 4) and (P[:, 3] == 1).all() and np.isnan(P[:, :3]).all()
    m0 = _forest(max_depth=0)                                                    # a tree with no questions ignores every item
    assert en.forest_oob_permutation(m0, _FX)[:, 3] == approx(en.forest_oob_proba(m0, _FX)["pred"][3])


def test_ensembles_extra_tree_fit():
    for s in range(20):                                                          # one split on [0, 1]: the cut is the seed's uniform draw
        t = en.extra_tree_fit([[0], [1]], [0, 1], max_depth=1, seed=s)
        rng = np.random.default_rng(s); rng.permutation([0])
        assert t["feature"].tolist() == [0, -1, -1] and t["threshold"][0] == approx(rng.random()) and 0 <= t["threshold"][0] < 1
    t = en.extra_tree_fit([[1, 7], [2, 7], [3, 7], [4, 7]], [0, 0, 1, 1], seed=5)  # item 1 never varies; grown to purity
    assert set(t["feature"][t["feature"] >= 0].tolist()) == {0} and (cl.tree_predict_proba(t, [[1, 7], [2, 7], [3, 7], [4, 7]]) == [0, 0, 1, 1]).all()
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(300, 4)), rng.integers(0, 2, 300)
    t = en.extra_tree_fit(X, y, max_features=2, min_leaf=10, seed=1)             # every leaf holds at least min_leaf; ≤ 2 items offered
    leaf = t["feature"] < 0
    assert t["n"][leaf].min() >= 10 and all(len(d) <= 2 for d in t["drawn"])
    inner = np.flatnonzero(~leaf)
    assert (t["n"][inner] == t["n"][t["left"][inner]] + t["n"][t["right"][inner]]).all()


def test_ensembles_extra_trees_fit():
    m = en.extra_trees_fit([[0], [1]], [0, 1], n_trees=4000, max_depth=1, seed=3)   # the mean of steps at uniform cuts is a ramp
    p = en.forest_predict_proba(m, [[0.1], [0.3], [0.7]])
    assert p == approx([0.1, 0.3, 0.7], abs=0.03) and en.oob_mask(m).sum() == 0
    assert en.forest_predict_proba(en.forest_fit([[0], [1]], [0, 1], n_trees=50, max_depth=1, idx=[[0, 1]] * 50), [[0.3]]) == approx([0])
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(60, 4)), rng.integers(0, 2, 60)
    a, b = en.extra_trees_fit(X, y, n_trees=3, seed=9, bootstrap=True), en.forest_fit(X, y, n_trees=3, seed=9)
    assert (a["idx"] == b["idx"]).all() and (en.extra_trees_fit(X, y, n_trees=2, seed=9)["idx"] == np.arange(60)).all()


def test_ensembles_weighted_tree_fit():
    t = en.weighted_tree_fit([1, 2, 3, 4], [0, 1, 0, 1])                          # equal weights: 1.5 and 3.5 tie; lower kept
    assert t["threshold"][0] == 1.5 and t["impurity"][0] == approx(0.5)
    t = en.weighted_tree_fit([1, 2, 3, 4], [0, 1, 0, 1], [0.1, 0.1, 0.1, 0.7])
    assert t["threshold"][0] == 3.5 and t["vote"].tolist() == [1, -1, 1]
    assert t["w"].tolist() == approx([1.0, 0.3, 0.7]) and t["impurity"][1] == approx(4 / 9)
    rng = np.random.default_rng(0)
    X, y, w = rng.normal(size=(80, 3)), rng.integers(0, 2, 80), rng.random(80)
    t = en.weighted_tree_fit(X, y, w / w.sum(), max_depth=2)                      # weighted-majority leaves: error at most ½
    sh = t["vote"][cl.tree_apply(t, X)]
    assert (w * (sh != np.where(y > 0, 1, -1))).sum() / w.sum() <= 0.5 and t["depth"].max() <= 2


def test_ensembles_adaboost_fit():
    m = en.adaboost_fit([1, 2, 3, 4], [0, 1, 0, 1], n_rounds=2, keep_weights=True)
    assert m["alpha"] == approx([0.5 * LN3, 0.5 * math.log(5)]) and m["error"] == approx([0.25, 1 / 6])
    assert m["Z"][0] == approx(2 * math.sqrt(3 / 16)) and m["weights"][1] == approx([1 / 6, 1 / 6, 0.5, 1 / 6])
    assert [t["threshold"][0] for t in m["trees"]] == [1.5, 3.5]
    assert len(en.adaboost_fit([1, 2, 3, 4], [0, 0, 1, 1], n_rounds=5)["alpha"]) == 1   # one stump separates: stop


def test_ensembles_adaboost_score():
    m = en.adaboost_fit([1, 2, 3, 4], [0, 1, 0, 1], n_rounds=2)
    a1, a2 = 0.5 * LN3, 0.5 * math.log(5)
    assert en.adaboost_score(m, [1, 2, 3, 4]) == approx([-a1 - a2, a1 - a2, a1 - a2, a1 + a2])
    assert en.adaboost_score(m, [1, 2, 3, 4], rounds=[1, 2])[0] == approx([-a1, a1, a1, a1])
    assert en.adaboost_score(m, [4], proba=True) == approx([15 / 16])



def test_ensembles_gradient_boosting_fit():
    m = en.gradient_boosting_fit([1, 2, 3, 4], [1, 1, 3, 5], n_rounds=2, lr=0.5)
    assert m["f0"] == 2.5 and m["train_loss"] == approx([2.75, 1.0625, 0.296875])
    assert [t["threshold"][0] for t in m["trees"]] == [2.5, 3.5] and m["trees"][1]["value"][1:] == approx([-7 / 12, 1.75])
    assert m["best_round"] == 2 and m["rounds"] == 2 and len(m["val_loss"]) == 0
    v = en.gradient_boosting_fit([1, 2, 3, 4], [1, 1, 3, 5], n_rounds=10, lr=0.5, X_val=[4], y_val=[3], patience=1)
    assert v["val_loss"] == approx([0.25, 0.0625, 1.265625]) and v["best_round"] == 1 and v["rounds"] == 2
    rng = np.random.default_rng(0)                                  # lr 1 with a depth-1 tree on one item: residuals fall
    x = rng.uniform(0, 10, 200)
    yy = np.sin(x) + rng.normal(0, 0.1, 200)
    tl = en.gradient_boosting_fit(x, yy, n_rounds=30, lr=1.0)["train_loss"]
    assert (np.diff(tl) <= 1e-12).all()


def test_ensembles_gradient_boosting_predict():
    m = en.gradient_boosting_fit([1, 2, 3, 4], [1, 1, 3, 5], n_rounds=2, lr=0.5)
    assert en.gradient_boosting_predict(m, [4], rounds=[0, 1, 2])[:, 0] == approx([2.5, 3.25, 4.125])
    assert en.gradient_boosting_predict(m, [1, 2, 3, 4]) == approx([1.75 - 7 / 24, 1.75 - 7 / 24, 3.25 - 7 / 24, 4.125])
    assert en.gradient_boosting_predict(m, [4], rounds=[2, 0, 9])[:, 0] == approx([4.125, 2.5, 4.125])


def test_ensembles_gradient_boosting_path():
    m = en.gradient_boosting_fit([1, 2, 3, 4], [1, 1, 3, 5], n_rounds=2, lr=0.5)
    assert en.gradient_boosting_path(m, [1, 2, 3, 4], [1, 1, 3, 5]) == approx(m["train_loss"])
    assert en.gradient_boosting_path(m, [4], [3]) == approx([0.25, 0.0625, 1.265625])
    assert en.gradient_boosting_path(m, [1, 2, 3, 4], [[1, 1, 3, 5], [1, 1, 3, 5]]).shape == (2, 3)

def test_ensembles_xgb_tree_fit():
    x, g, h = [1, 2, 3, 4, np.nan], [0.5, 0.5, -0.5, -0.5, -0.5], [0.25] * 5
    t = en.xgb_tree_fit(x, g, h, max_depth=1, lam=1, min_child_weight=0)
    assert t["feature"].tolist() == [0, -1, -1] and t["threshold"][0] == 2.5 and not t["default_left"][0]
    assert t["gain"][0] == approx(0.5 * (1 / 1.5 + 2.25 / 1.75 - 0.25 / 2.25))
    assert t["weight"] == approx([0.5 / 2.25, -1 / 1.5, 1.5 / 1.75]) and t["cover"] == approx([1.25, 0.5, 0.75])
    one = en.xgb_tree_fit(x, g, h, max_depth=1, lam=1, min_child_weight=0, gamma=1.0)   # the fee forbids every split
    assert one["feature"].tolist() == [-1] and one["weight"] == approx([0.5 / 2.25])
    neg = en.xgb_tree_fit(x, g, h, max_depth=1, lam=1, min_child_weight=0, monotone=[-1])
    assert neg["feature"].tolist() == [0, -1, -1] and neg["threshold"][0] == -np.inf and neg["default_left"][0]
    assert neg["gain"][0] == approx(0.5 * (0.25 / 1.25 - 0.25 / 2.25)) and neg["weight"] == approx([0.5 / 2.25, 0.4, 0])
    two = en.xgb_tree_fit([1, 2, 3, 4, 5, 6, np.nan], [.5, .5, -.5, -.5, .5, .5, .5], [.25] * 7, max_depth=2, lam=1,
                          min_child_weight=0)                        # node 1 holds no blanks; x is blank elsewhere
    assert two["threshold"][:2].tolist() == [4.5, 2.5] and two["default_left"][:2].tolist() == [False, False]
    assert two["gain"][:2] == approx([0.5 * (2.25 / 1.75 - 2.25 / 2.75), 0.5 * (2 / 1.5)])
    rng = np.random.default_rng(0)                                   # a +1 constraint holds across a deep tree
    X = rng.normal(size=(300, 2))
    yy = (rng.uniform(size=300) < 1 / (1 + np.exp(-np.sin(3 * X[:, 0]) - X[:, 1]))).astype(float)
    m = en.xgb_fit(X, yy, n_rounds=20, lr=0.3, max_depth=4, monotone=[1, 0])
    grid = np.c_[np.linspace(-3, 3, 200), np.full(200, 0.3)]
    assert (np.diff(en.xgb_predict(m, grid)) >= -1e-12).all()


def test_ensembles_xgb_tree_apply():
    t = en.xgb_tree_fit([1, 2, 3, 4, np.nan], [0.5, 0.5, -0.5, -0.5, -0.5], [0.25] * 5, max_depth=1, lam=1,
                        min_child_weight=0)
    assert en.xgb_tree_apply(t, [[0], [3], [np.nan]]).tolist() == [1, 2, 2]


def test_ensembles_xgb_fit():
    m = en.xgb_fit([1, 2, 3, 4], [0, 0, 1, 1], n_rounds=2, lr=1, max_depth=1, lam=1, min_child_weight=0)
    assert m["f0"] == 0 and m["rounds"] == 2 and [t["threshold"][0] for t in m["trees"]] == [2.5, 2.5]
    assert m["trees"][0]["weight"][1:] == approx([-2 / 3, 2 / 3])
    p = 1 / (1 + math.exp(2 / 3))
    w2 = 2 * p / (2 * p * (1 - p) + 1)
    assert m["trees"][1]["weight"][1:] == approx([-w2, w2]) and w2 == approx(0.468467, abs=1e-6)
    assert (np.diff(m["train_loss"]) < 0).all()
    v = en.xgb_fit([1, 2, 3, 4], [0, 0, 1, 1], n_rounds=10, lr=1, max_depth=1, lam=1, min_child_weight=0,
                   X_val=[1, 4], y_val=[1, 0], patience=1)              # held-out patients the other way round
    assert v["best_round"] == 0 and v["rounds"] == 1 and len(v["val_loss"]) == 2


def test_ensembles_xgb_predict():
    m = en.xgb_fit([1, 2, 3, 4], [0, 0, 1, 1], n_rounds=2, lr=1, max_depth=1, lam=1, min_child_weight=0)
    P = en.xgb_predict(m, [1, 4], rounds=[0, 1, 2])
    assert P[:, 0] == approx([0.5, 0.339244, 0.243215], abs=1e-6) and P[:, 1] == approx([0.5, 0.660756, 0.756785], abs=1e-6)
    assert en.xgb_predict(m, [1, 4], proba=False) == approx([-1.135133, 1.135133], abs=1e-6)
    assert en.xgb_predict(m, [4], rounds=[9])[0, 0] == approx(0.756785, abs=1e-6)


def test_ensembles_histogram_bins():
    b, e = en.histogram_bins([3, 1, 2, 2, 5])
    assert b.tolist() == [2, 0, 1, 1, 3] and e.tolist() == [1.5, 2.5, 4, np.inf]
    b, e = en.histogram_bins(np.arange(1, 9), max_bin=4)
    assert b.tolist() == [0, 0, 1, 1, 2, 2, 3, 3] and e[:3] == approx([2.75, 4.5, 6.25])
    b, e = en.histogram_bins(np.random.default_rng(0).normal(size=10_000), max_bin=255)
    assert len(e) <= 255 and b.max() == len(e) - 1


def test_ensembles_histogram_split():
    s = en.histogram_split([0, 0, 1, 2], [1, 1, -1, -1], [1, 1, 1, 1])
    assert s["G"].tolist() == [2, -1, -1] and s["H"].tolist() == [2, 1, 1] and s["count"].tolist() == [2, 1, 1]
    assert s["gains"] == approx([4, 4 / 3]) and s["best"] == 0 and s["gain"] == 4 and s["weights"] == approx((-1, 1))
    s = en.histogram_split([0, 0, 1, 2], [1, 1, -1, -1], [1, 1, 1, 1], lam=1)
    assert s["gains"] == approx([8 / 3, 0.75]) and s["weights"] == approx((-2 / 3, 2 / 3))
    s = en.histogram_split([0, 0, 1, 2], [1, 1, -1, -1], [1, 1, 1, 1], min_hessian=2.5)   # no side may hold < 2.5
    assert s["best"] == -1 and np.isnan(s["gains"]).all()
    r = np.random.default_rng(0)                                     # one bin per value: the exact greedy cut
    x = r.integers(0, 30, 400).astype(float); g = r.normal(size=400) + (x > 17); h = r.uniform(0.1, 0.25, 400)
    b, e = en.histogram_bins(x)
    s = en.histogram_split(b, g, h, lam=1)
    t = en.xgb_tree_fit(x, g, h, max_depth=1, lam=1, min_child_weight=0)
    assert e[s["best"]] == approx(t["threshold"][0]) and s["gain"] == approx(2 * t["gain"][0], rel=1e-5)


def test_ensembles_histogram_bins_sklearn():
    b, t = en.histogram_bins_sklearn([3, 1, 2, 2, 5, np.nan])
    assert b.tolist() == [2, 0, 1, 1, 3, 255] and t.tolist() == [1.5, 2.5, 4]
    b, t = en.histogram_bins_sklearn(np.arange(1, 9), max_bins=4)
    assert b.tolist() == [0, 0, 1, 1, 2, 2, 3, 3] and t.tolist() == approx([2.5, 4.5, 6.5])
    b, t = en.histogram_bins_sklearn([0, 0, 0, 0, 1, 2], max_bins=2)
    assert b.tolist() == [0, 0, 0, 0, 1, 1] and t.tolist() == [0]
    from sklearn.ensemble import HistGradientBoostingClassifier  # scikit-learn's own bins, blanks and few bins
    r = np.random.default_rng(1); x = np.round(r.normal(size=300), 1); x[r.uniform(size=300) < 0.2] = np.nan
    m = HistGradientBoostingClassifier(max_iter=1, max_bins=8).fit(x[:, None], r.integers(0, 2, 300))
    b, t = en.histogram_bins_sklearn(x, max_bins=8)
    assert b.tolist() == m._bin_mapper.transform(x[:, None])[:, 0].tolist() and t == approx(m._bin_mapper.bin_thresholds_[0])


def test_ensembles_histogram_split_blanks():
    s = en.histogram_split_blanks([0, 0, 1, 2, 0], [1, 1, -1, -1, 1], [1] * 5, blank=[0, 0, 0, 0, 1], min_hessian=0)
    assert s["gains_right"] == approx([32 / 15, 2 / 15, 0.8]) and s["gains_left"] == approx([4.8, 1.8])
    assert s["best"] == 0 and s["blanks_left"] and s["gain"] == approx(4.8) and s["weights"] == approx((-1, 1))
    s = en.histogram_split_blanks([0, 0, 1, 2, 0], [1, 1, -1, -1, -1], [1] * 5, blank=[0, 0, 0, 0, 1], min_hessian=0)
    assert s["best"] == 0 and not s["blanks_left"] and s["gain"] == approx(4.8) and s["weights"] == approx((-1, 1))
    s = en.histogram_split_blanks([0, 0, 0, 1, 2], [1, 1, 1, -1, -1], [1] * 5, min_hessian=0)   # never blank
    assert s["best"] == 0 and s["blanks_left"] and (s["n_left"], s["n_right"]) == (3, 2) and np.isnan(s["gains_left"]).all()
    from sklearn.ensemble import HistGradientBoostingClassifier  # scikit-learn's first question, blanks seen and not
    for seed, frac in ((3, 0.25), (4, 0.0)):
        r = np.random.default_rng(seed); x = np.round(r.normal(size=60), 1); y = (r.uniform(size=60) < 1 / (1 + np.exp(-2 * x))).astype(int)
        x[r.uniform(size=60) < frac] = np.nan; p0 = y.mean()
        m = HistGradientBoostingClassifier(max_iter=1, learning_rate=1, max_depth=1, max_leaf_nodes=None, min_samples_leaf=1,
                                           l2_regularization=1.0, max_bins=4, early_stopping=False).fit(x[:, None], y)
        b, t = en.histogram_bins_sklearn(x, max_bins=4); nd = m._predictors[0][0].nodes
        s = en.histogram_split_blanks(b, p0 - y, np.full(60, p0 * (1 - p0)), np.isnan(x), n_bins=len(t) + 1, lam=1.0)
        assert s["best"] == nd[0]["bin_threshold"] and s["blanks_left"] == bool(nd[0]["missing_go_to_left"])
        assert s["gain"] == approx(nd[0]["gain"]) and s["weights"] == approx((nd[nd[0]["left"]]["value"], nd[nd[0]["right"]]["value"]))

def _side_fit(X, y):   # each side of x = 4.5 gets its fitted rate (n₁ + 1)/(n + 2)
    x, y = np.asarray(X, float).ravel(), np.asarray(y, float); left = x <= 4.5
    return ((y[left].sum() + 1) / (left.sum() + 2), (y[~left].sum() + 1) / ((~left).sum() + 2))


SIDE = {"side": (_side_fit, lambda m, X: np.where(np.asarray(X, float).ravel() <= 4.5, m[0], m[1]))}
X8, Y8 = np.arange(1, 9, dtype=float)[:, None], np.array([0, 1, 0, 0, 1, 1, 0, 1])


def test_ensembles_out_of_fold():
    assert en.out_of_fold(X8, Y8, SIDE, k=4, seed=None)[:, 0] == approx([0.25, 0.25, 0.5, 0.5, 0.5, 0.5, 0.75, 0.75])


def test_ensembles_stacking_fit():
    s = en.stacking_fit(X8, Y8, SIDE, k=4, seed=None)
    assert s["converged"] and s["beta"] == approx([0, 0], abs=1e-9)
    s = en.stacking_fit(X8, Y8, SIDE, k=4, seed=None, level_one="in-sample")
    assert s["converged"] and s["beta"] == approx([0, math.log(3) / math.log(2)]) and s["models"]["side"] == approx((1 / 3, 2 / 3))


def test_ensembles_blending_fit():
    b = en.blending_fit(X8, Y8, SIDE, idx=([2, 4], [0, 1, 3, 5, 6, 7]))
    assert b["converged"] and b["models"]["side"] == approx((1 / 3, 2 / 3)) and b["beta"] == approx([0, 1], abs=1e-9)


def test_ensembles_stacking_predict():
    new = [[2.0], [7.0]]
    assert en.stacking_predict(en.stacking_fit(X8, Y8, SIDE, k=4, seed=None), new)["risk"] == approx([0.5, 0.5])
    p = en.stacking_predict(en.stacking_fit(X8, Y8, SIDE, k=4, seed=None, level_one="in-sample"), new)
    assert p["risk"] == approx([0.25, 0.75]) and p["members"][0] == approx([1 / 3, 2 / 3])
    assert en.stacking_predict(en.blending_fit(X8, Y8, SIDE, idx=([2, 4], [0, 1, 3, 5, 6, 7])), new)["risk"][0] == approx(1 / 3)


def test_ensembles_isolation_c():
    assert en.isolation_c(1) == 0 and en.isolation_c(2) == 1
    assert en.isolation_c([3, 4, 256]) == approx([2 * (math.log(2) + 0.5772156649) - 4 / 3, 1.8517, 10.2448], abs=1e-4)


def test_ensembles_isolation_tree_fit():
    t = en.isolation_tree_fit([[1], [2]])
    assert t["feature"].tolist() == [0, -1, -1] and t["n"].tolist() == [2, 1, 1] and t["depth"].tolist() == [0, 1, 1]
    assert 1 <= t["threshold"][0] < 2
    for s in range(5):
        assert en.isolation_tree_fit([[5, 1], [5, 3]], seed=s)["feature"][0] == 1
    assert en.isolation_tree_fit([[3], [3], [3]])["n"].tolist() == [3]


def test_ensembles_isolation_forest_fit():
    f = en.isolation_forest_fit(np.arange(8)[:, None], n_trees=3, sample_size=4)
    assert f["idx"].shape == (3, 4) and all(len(set(r)) == 4 for r in f["idx"])
    assert all(t["n"][0] == 4 and t["depth"].max() <= 2 for t in f["trees"]) and f["max_depth"] == 2 and f["c"] == approx(1.8517, abs=1e-4)


def test_ensembles_isolation_path_length():
    f = en.isolation_forest_fit([[1], [2]], n_trees=5)
    assert en.isolation_path_length(f, [[0], [1.5], [3]]) == approx(np.ones((5, 3)))
    g = en.isolation_forest_fit([[0], [1], [10]], n_trees=4, max_depth=0)
    assert en.isolation_path_length(g, [[0], [5], [99]]) == approx(np.full((4, 3), en.isolation_c(3)))


def test_ensembles_isolation_score():
    assert en.isolation_score(en.isolation_forest_fit([[1], [2]], n_trees=5), [[0], [3]]) == approx([0.5, 0.5])
    assert en.isolation_score(en.isolation_forest_fit([[0], [1], [10]], n_trees=4, max_depth=0), [[7]]) == approx([0.5])
    f = en.isolation_forest_fit(np.random.default_rng(0).normal(size=(64, 2)), n_trees=20)
    X = [[0, 0], [8, 8]]
    assert en.isolation_score(f, X) == approx(2 ** (-en.isolation_path_length(f, X).mean(0) / f["c"]))


def test_ensembles_rotation_matrix():
    X = np.c_[np.arange(8), np.arange(8)].astype(float)
    R = en.rotation_matrix(X, np.zeros(8), subset_size=2)
    assert np.abs(R) == approx(np.full((2, 2), 1 / math.sqrt(2))) and R.T @ R == approx(np.eye(2), abs=1e-12)
    R1 = en.rotation_matrix(np.random.default_rng(0).normal(size=(20, 3)), np.r_[np.zeros(10), np.ones(10)], subset_size=1)
    assert np.abs(R1) == approx(np.eye(3))


def test_ensembles_rotation_forest_fit():
    m = en.rotation_forest_fit([[0, 0], [1, 1], [2, 2], [3, 3]], [0, 0, 1, 1], n_trees=1, subset_size=2)
    assert m["trees"][0]["n"].tolist() == [4, 2, 2] and len(m["rotations"]) == 1


def test_ensembles_rotation_forest_predict_proba():
    m = en.rotation_forest_fit([[0, 0], [1, 1], [2, 2], [3, 3]], [0, 0, 1, 1], n_trees=1, subset_size=2)
    assert en.rotation_forest_predict_proba(m, [[0, 0], [1, 1], [2, 2], [3, 3]]) == approx([0, 0, 1, 1])
    assert en.rotation_forest_predict_proba(m, [[0.5, 0.5], [2.5, 2.5]]) == approx([0, 1])


# ── evaluation ──────────────────────────────────────────────────────────────────────────────────────────────────────
def test_evaluation_confusion():
    assert ev.confusion([0, 0, 1, 1], [0, 1, 1, 0]) == (1, 1, 1, 1)


def test_evaluation_diagnostic_metrics():
    m = ev.diagnostic_metrics([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
    assert m == approx({"sensitivity": 0.75, "specificity": 5 / 6, "ppv": 0.75, "npv": 5 / 6})


def test_evaluation_predictive_values():
    assert ev.predictive_values(0.9, 0.95, 0.01) == approx((0.009 / 0.0585, 0.9405 / 0.9415))


def test_evaluation_roc_points():
    fpr, tpr, _ = ev.roc_points([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert fpr.tolist() == [0, 0, 0.5, 0.5, 1] and tpr.tolist() == [0, 0.5, 0.5, 1, 1]


def test_evaluation_sensitivity_at_specificity():
    y, s = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]
    assert ev.sensitivity_at_specificity(y, s, 0.9) == 0.5 and ev.sensitivity_at_specificity(y, s, 0.5) == 1
    assert ev.sensitivity_at_specificity(y, np.exp(s), 0.9) == 0.5


def test_evaluation_auc_trapezoid():
    assert ev.auc_trapezoid(*ev.roc_points([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])[:2]) == approx(0.75)


def test_evaluation_auc_rank():
    assert ev.auc_rank([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == approx(0.75)


def test_evaluation_auc_midrank():
    assert ev.auc_midrank([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == approx(0.75)
    assert ev.auc_midrank([0, 0, 1, 1], [0, 1, 1, 1]) == approx(0.75) == ev.auc_rank([0, 0, 1, 1], [0, 1, 1, 1])
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 500), rng.integers(0, 20, 500)                    # heavy ties
    assert ev.auc_midrank(y, s) == approx(ev.auc_rank(y, s))


def test_evaluation_auc_at_risk():
    assert ev.auc_at_risk([1, 0, 1, 0], [0.9, 0.1, 0.4, 0.5]) == approx(0.75) == ev.auc_midrank([1, 0, 1, 0], [0.9, 0.1, 0.4, 0.5])
    assert ev.auc_at_risk([0.8, 0.2], [2, 1]) == approx(0.64 / 0.68) and ev.auc_at_risk([0.8, 0.2], [1, 1]) == approx(0.5)
    rng = np.random.default_rng(0)
    p, s = rng.uniform(size=40), rng.integers(0, 5, 40)                         # brute force over i ≠ j, ties half
    w = np.outer(p, 1 - p); np.fill_diagonal(w, 0)
    k = (s[:, None] > s[None, :]) + 0.5 * (s[:, None] == s[None, :])
    assert ev.auc_at_risk(p, s) == approx((w * k).sum() / w.sum())


def test_evaluation_mcc():
    assert ev.mcc(1, 1, 1, 1) == 0 and ev.mcc(5, 0, 0, 5) == 1


def test_evaluation_cohens_kappa():
    assert ev.cohens_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == approx(0.5)


def test_evaluation_brier_score():
    assert ev.brier_score([1, 0], [0.8, 0.3]) == approx(0.065)


def test_evaluation_kfold_indices():
    folds = ev.kfold_indices(10, 5)
    tests = [t for _, t in folds]
    assert len(folds) == 5 and all(len(t) == 2 for t in tests) and sorted(np.concatenate(tests).tolist()) == list(range(10))
    assert all(set(tr).isdisjoint(te) for tr, te in folds)



def test_evaluation_calibration_bins():
    c = ev.calibration_bins([0, 0, 1, 1], [0.1, 0.3, 0.6, 0.8], n_bins=2)
    assert c["pred"] == approx([0.2, 0.7]) and c["obs"] == approx([0, 1]) and list(c["n"]) == [2, 2] and c["ece"] == approx(0.25)
    assert ev.calibration_bins([0, 1, 0, 1], [0.5] * 4, n_bins=2)["ece"] == approx(0)   # flat risk at the prevalence

def test_evaluation_regression_metrics():
    m = ev.regression_metrics([1, 2, 4], [2, 2, 2])
    assert m["MSE"] == approx(5 / 3) and m["RMSE"] == approx(1.29099445) and m["MAE"] == approx(1)
    assert m["MAPE"] == approx(50) and m["R2"] == approx(-1 / 14)
    assert m["R2"] == approx(rg.r_squared([1, 2, 4], [2, 2, 2]))
    rows = ev.regression_metrics(np.array([[1, 2, 4], [2, 2, 2]]), [2, 2, 2])     # one set per row
    assert rows["MSE"] == approx([5 / 3, 0]) and rows["MAPE"] == approx([50, 0])


def test_evaluation_lognormal_best_point():
    assert ev.lognormal_best_point(0, 1, "squared") == approx(1.64872127)
    assert ev.lognormal_best_point(0, 1, "absolute") == approx(1)
    assert ev.lognormal_best_point(0, 1, "percentage") == approx(0.36787944)
    assert ev.lognormal_best_point(0, 1, "quantile", tau=0.5) == approx(1)
    assert ev.lognormal_best_point(0, 1, "quantile", tau=0.84134475) == approx(2.71828183)
    with pytest.raises(ValueError):
        ev.lognormal_best_point(0, 1, "huber")
    rng = np.random.default_rng(0)                       # the percentage minimiser, checked on a sample
    y, c = np.exp(rng.normal(0, 1, 200_000)), np.linspace(0.2, 0.6, 401)
    assert c[np.argmin([np.mean(np.abs(y - k) / y) for k in c])] == approx(0.36787944, abs=0.01)



# ── evaluation: clustering and ranking (29.03.01) ───────────────────────────────────────────────────────────────────
def test_evaluation_silhouette_values():
    from sklearn.metrics import silhouette_samples
    assert ev.silhouette_values([[0], [1], [10], [11]], [0, 0, 1, 1]) == approx([0.9047619, 0.8947368, 0.8947368, 0.9047619])
    rng = np.random.default_rng(0)
    X, lab = rng.normal(size=(700, 4)) + 50, rng.integers(0, 4, 700)     # far from the origin, several blocks
    assert ev.silhouette_values(X, lab, chunk=256) == approx(silhouette_samples(X, lab), abs=1e-9)
    assert ev.silhouette_values([[0], [1], [5]], ["a", "a", "b"])[2] == 0    # alone in its group
    with pytest.raises(ValueError):
        ev.silhouette_values([[0], [1]], [0, 0])


def test_evaluation_adjusted_rand_index():
    from sklearn.metrics import adjusted_rand_score
    assert ev.adjusted_rand_index([0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 2, 2]) == approx(0.24242424)
    assert ev.adjusted_rand_index([0, 0, 1, 1], ["b", "b", "a", "a"]) == 1.0 and ev.adjusted_rand_index([0, 0], [1, 1]) == 1.0
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 5, 3000), rng.integers(0, 9, 3000)
    assert ev.adjusted_rand_index(a, b) == approx(adjusted_rand_score(a, b)) and abs(ev.adjusted_rand_index(a, b)) < 0.01


def test_evaluation_normalised_mutual_information():
    from sklearn.metrics import normalized_mutual_info_score
    assert ev.normalised_mutual_information([0, 0, 1, 1], [0, 0, 0, 1]) == approx(0.3437110)
    assert ev.normalised_mutual_information([0, 0, 1, 1], [1, 1, 0, 0]) == approx(1) and ev.normalised_mutual_information([0, 0], [1, 1]) == 1.0
    rng = np.random.default_rng(2)
    a, b = rng.integers(0, 5, 3000), rng.integers(0, 60, 3000)          # unrelated, many groups: above 0
    assert ev.normalised_mutual_information(a, b) == approx(normalized_mutual_info_score(a, b)) and ev.normalised_mutual_information(a, b) > 0.01


def test_evaluation_ndcg():
    from sklearn.metrics import ndcg_score
    assert ev.ndcg([2, 0, 1], [3, 2, 1], gain="linear") == approx(0.9502344)
    assert ev.ndcg([2, 0, 1], [3, 2, 1]) == approx(0.9639404) and ev.ndcg([2, 0, 1], [3, 2, 1], k=1) == 1
    assert math.isnan(ev.ndcg([0, 0], [1, 2]))
    rng = np.random.default_rng(3)
    rel, s = rng.integers(0, 5, 300), rng.normal(size=300)
    for k in (None, 10):
        assert ev.ndcg(rel, s, k, "linear") == approx(ndcg_score([rel], [s], k=k))
        assert ev.ndcg(rel, s, k) == approx(ndcg_score([2.0 ** rel - 1], [s], k=k))
    assert ev.ndcg([0, 2], [1, 1], k=1) == 0 and ev.ndcg([2, 0], [1, 1], k=1) == 1    # a tie keeps the order given
    with pytest.raises(ValueError):
        ev.ndcg([1], [1], gain="square")


def test_evaluation_ranked_average_precision():
    from sklearn.metrics import average_precision_score
    assert ev.ranked_average_precision([1, 0, 1, 0, 1], [5, 4, 3, 2, 1]) == approx(0.7555556)
    assert ev.ranked_average_precision([1, 0, 1, 0, 1], [5, 4, 3, 2, 1], k=3) == approx(0.5555556)
    assert math.isnan(ev.ranked_average_precision([0, 0], [1, 2]))
    rng = np.random.default_rng(4)
    y, s = rng.random(500) < 0.2, rng.normal(size=500)
    assert ev.ranked_average_precision(y, s + y) == approx(average_precision_score(y, s + y)) == approx(ev.average_precision(y, s + y))


def test_evaluation_mean_average_precision():
    y, s, g = [1, 0, 1, 0, 1, 0, 1, 0, 0], [5, 4, 3, 2, 1, 2, 1, 2, 1], list("AAAAABBCC")
    assert ev.mean_average_precision(y, s, g) == approx(0.6277778)


# ── evaluation: cross-validation schemes, nested selection, paired tests (29.04.01) ──────────────────────────────────
def _covers(folds, n):
    tests = np.concatenate([te for _, te in folds])
    return sorted(tests.tolist()) == list(range(n)) and all(set(tr).isdisjoint(te) for tr, te in folds)


def test_evaluation_stratified_kfold_indices():
    y = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    folds = ev.stratified_kfold_indices(y, 3)
    assert [te.tolist() for _, te in folds] == [[2, 3, 6, 9], [0, 4, 7], [1, 5, 8]]
    assert all(np.asarray(y)[te].sum() == 1 for _, te in folds) and _covers(folds, 10)
    yr = np.random.default_rng(0).binomial(1, 0.2, 503)
    sh = ev.stratified_kfold_indices(yr, 5, seed=1)
    assert _covers(sh, 503) and np.ptp([yr[te].sum() for _, te in sh]) <= 1 and np.ptp([len(te) for _, te in sh]) <= 1


def test_evaluation_group_kfold_indices():
    g = list("aabbbcddef")
    folds = ev.group_kfold_indices(g, 3)
    assert [te.tolist() for _, te in folds] == [[0, 1, 8, 9], [2, 3, 4], [5, 6, 7]] and _covers(folds, 10)
    gr = np.random.default_rng(0).integers(0, 200, 1000)
    sh = ev.group_kfold_indices(gr, 5, seed=3)
    assert _covers(sh, 1000) and all(set(gr[tr]).isdisjoint(gr[te]) for tr, te in sh)


def test_evaluation_temporal_kfold_indices():
    folds = ev.temporal_kfold_indices([1, 2, 2, 3, 4, 5, 6, 7, 8, 9], 4)
    assert [te.tolist() for _, te in folds] == [[3], [4, 5], [6, 7], [8, 9]]
    assert [tr.tolist() for tr, _ in folds] == [[0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 3, 4, 5], list(range(8))]
    t = [5, 1, 9, 3, 7, 2, 8, 4, 6, 0]
    assert all(max(np.take(t, tr)) < min(np.take(t, te)) for tr, te in ev.temporal_kfold_indices(t, 4))


def test_evaluation_cv_select():
    y = np.array([0, 0, 0, 1, 1, 1])
    sel = ev.cv_select(lambda c, tr, te: np.abs(y[te] - c).mean(), [0, 1], ev.kfold_indices(6, 3))
    assert sel["table"].tolist() == [[0, 0.5, 1], [1, 0.5, 0]] and sel["means"].tolist() == [0.5, 0.5]
    assert sel["best"] == 0 and sel["best_score"] == 0.5


def test_evaluation_nested_cv():
    y = np.array([0, 0, 0, 1, 1, 1])
    nest = ev.nested_cv(lambda c, tr, te: np.abs(y[te] - c).mean(), [0, 1], ev.kfold_indices(6, 3),
                        lambda tr: [(tr[a], tr[b]) for a, b in ev.kfold_indices(len(tr), 2)])
    assert nest["chosen"].tolist() == [1, 0, 0] and nest["scores"].tolist() == [1, 0.5, 1]
    assert nest["estimate"] == approx(0.8333333) and nest["inner_best"].tolist() == [0.25, 0.5, 0.25]


def test_evaluation_paired_cv_t():
    r = ev.paired_cv_t([1, 2, 3, 4, 5])
    assert r["mean"] == 3 and r["se"] == approx(0.7071068) and r["t"] == approx(4.2426407) and r["df"] == 4
    c = ev.paired_cv_t([1, 2, 3, 4, 5], test_train_ratio=0.25)
    assert c["se"] == approx(1.0606602) and c["t"] == approx(2.8284271) and c["p"] > r["p"]
    assert c["lo"] < r["lo"] < 3 < r["hi"] < c["hi"]


def test_evaluation_five_by_two_t():
    r = ev.five_by_two_t([[1, 3], [2, 2], [0, 4], [1, 1], [3, 1]])
    assert r["mean"] == 1 and r["se"] == approx(1.5491933) and r["t"] == approx(0.6454972) and r["df"] == 5
    assert r["lo"] < 1 < r["hi"] and 0.5 < r["p"] < 0.6


def test_evaluation_calibration_measures():
    p = np.r_[[0.5] * 4, [1 / (1 + math.exp(-1))] * 4]
    m = ev.calibration_measures([0, 0, 0, 1, 0, 1, 1, 1], p)
    assert m["mean_risk"] == approx(0.61552929) and m["observed"] == 0.5 and m["oe"] == approx(0.81230903)
    assert m["citl"] == approx(-0.5) and m["slope"] == approx(2 * LN3) and m["slope_intercept"] == approx(-LN3)
    assert math.isnan(ev.calibration_measures([0, 1], [0.0, 0.7])["slope"])          # a risk of exactly 0: no logit
    rng = np.random.default_rng(0); eta = rng.normal(0, 1.5, 4000)                     # calibrated risks: a ≈ 0, b ≈ 1
    c = ev.calibration_measures(rng.random(4000) < 1 / (1 + np.exp(-eta)), 1 / (1 + np.exp(-eta)))
    assert abs(c["citl"]) < 0.1 and abs(c["slope"] - 1) < 0.1


def test_evaluation_platt_fit():
    s, y = [0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 0, 1, 1, 1]
    h = ev.platt_fit(s, y, soft_targets=False)
    assert h["a"] == approx(-LN3) and h["b"] == approx(2 * LN3) and h["targets"] == (0.0, 1.0)
    f = ev.platt_fit(s, y)
    assert f["targets"] == approx((1 / 6, 5 / 6)) and f["a"] == approx(-math.log(2)) and f["b"] == approx(2 * math.log(2))
    sep = ev.platt_fit([0, 1], [0, 1])                                                 # separated: still finite
    assert sep["converged"] and sep["a"] == approx(-math.log(2)) and sep["b"] == approx(2 * math.log(2))
    from sklearn.calibration import _sigmoid_calibration  # as sklearn, A = -b, B = -a
    rng = np.random.default_rng(1); sc = rng.normal(0, 2, 500); yy = (rng.random(500) < 1 / (1 + np.exp(-0.5 * sc + 1))).astype(int)
    A, B = _sigmoid_calibration(sc, yy); f = ev.platt_fit(sc, yy)
    assert f["b"] == approx(-A, rel=1e-4) and f["a"] == approx(-B, rel=1e-4)


def test_evaluation_platt_predict():
    m = {"a": -math.log(2), "b": 2 * math.log(2)}
    assert ev.platt_predict(m, [1, 0.5, 0]) == approx([2 / 3, 0.5, 1 / 3])

# ── numerics ────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_numerics_machine_epsilon():
    assert nu.machine_epsilon(np.float16) == 2 ** -10 == 0.0009765625
    assert nu.machine_epsilon(np.float32) == 2 ** -23 and nu.machine_epsilon(np.float64) == 2 ** -52


def test_numerics_running_total():
    doses = [2048, 1, 1, 1, 1]
    assert nu.running_total(doses, np.float16).tolist() == [2048] * 5
    assert nu.running_total(doses, np.float16, compensated=True).tolist() == [2048, 2048, 2050, 2052, 2052]
    assert nu.running_total([0.5, 0.25], np.float64).tolist() == [0.5, 0.75]
    assert nu.running_total(doses, np.float16).dtype == np.float16


def test_numerics_cancellation_factor():
    assert nu.cancellation_factor(1000.5, 1000) == approx(4001)
    assert nu.cancellation_factor(3, 1) == approx(2) and nu.cancellation_factor(2, 2) == float("inf")


def test_numerics_condition_number():
    assert nu.condition_number(np.diag([1, 0.001])) == approx(1000)
    assert nu.condition_number(np.eye(3)) == approx(1)


def test_numerics_least_squares():
    for method in ("normal", "qr"):
        for dt, tol in ((np.float64, 1e-12), (np.float32, 1e-6)):
            assert nu.least_squares([0, 1, 2], [1, 3, 5], method, dt) == approx([1, 2], abs=tol)
            assert nu.least_squares([-1, 1], [-1, 1], method, dt, alpha=2) == approx([0, 0.5], abs=tol)
    with pytest.raises(ValueError):
        nu.least_squares([0, 1], [0, 1], method="lu")


def test_numerics_least_squares_exact():
    assert nu.least_squares_exact([0, 1, 2], [1, 3, 5]).tolist() == [1, 2]
    assert nu.least_squares_exact([-1, 1], [-1, 1], alpha=2).tolist() == [0, 0.5]


# ── streams ─────────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import streams as sm  # noqa: E402

OBX_HR131 = "OBX|NM|8867-4^HR|P1|202403010000|131|/min"
OBX_SPO2_BLANK = "OBX|NM|59408-5^SPO2|P1|202403010000||%"
OBX_SBP90 = "OBX|NM|8480-6^SBP|P2|202403010000|90|mm[Hg]"
MONO_OUT = {"readings": [1, 0, 1, 1, 0], "dropouts": [0, 0, 1, 0, 0], "red_flags": [1, 0, 0, 1, 0],
            "score_total": [3, 0, 0, 3, 0], "red_by_patient": {"P1": 1, "P2": 1}}
FLAG_CASE = ([0, 1, 2, 3], [131, 16, 91, 120])


def test_streams_feed_arrays():
    a = sm.feed_arrays(7, beds=1)
    assert a["round"].tolist() == [0, 0, 0, 0, 0, 1, 1] and a["code"].tolist() == [0, 1, 2, 3, 4, 0, 1]
    assert a["patient"][:5].tolist() == [0] * 5 and len(a["value"]) == 7


def test_streams_vitals_feed():
    lines = list(sm.vitals_feed(12, beds=2))
    assert len(lines) == 12 and all(len(line.split("|")) == 7 for line in lines)
    assert lines[0].startswith("OBX|NM|8867-4^HR|P0000000|202403010000|") and lines[0].endswith("|/min")
    assert {line.split("|")[3] for line in lines[:5]} == {"P0000000"}
    assert {line.split("|")[3] for line in lines[5:10]} == {"P0000001"} and lines[10].split("|")[4] == "202403010400"
    a = sm.feed_arrays(5000)
    got = [sm.parse_obx(line)[2] for line in sm.vitals_feed(5000)]
    assert all((g is None and np.isnan(x)) or g == x for g, x in zip(got, a["value"]))


def test_streams_feed_truth():
    t, s = sm.feed_truth(20_000), sm.summarise(sm.vitals_feed(20_000))
    assert {k: t[k] for k in s} == s and sum(t["readings"]) == 20_000


def test_streams_parse_obx():
    assert sm.parse_obx("OBX|NM|8867-4^HR|P0000001|202403010000|84|/min") == ("P0000001", 0, 84.0)
    assert sm.parse_obx(OBX_SPO2_BLANK) == ("P1", 2, None)


def test_streams_read_columns():
    lines = [OBX_HR131, OBX_SPO2_BLANK]
    assert sm.read_columns(lines, drop_missing=False) == ([0, 2], [131.0, None])
    assert sm.read_columns(lines) == ([0], [131.0])
    c, v = sm.read_columns(lines, "pandas", drop_missing=False)
    assert c.tolist() == [0, 2] and v[0] == 131.0 and np.isnan(v[1])
    c, v = sm.read_columns(list(sm.vitals_feed(5000)), "pandas")
    assert (c.tolist(), v.tolist()) == sm.read_columns(list(sm.vitals_feed(5000)))
    with pytest.raises(ValueError):
        sm.read_columns(lines, "csv")


def test_streams_news2_subscore():
    f = sm.news2_subscore
    assert [f(0, v) for v in (40, 41, 130, 131)] == [3, 1, 2, 3]
    assert [f(2, 91), f(2, 96), f(4, 35.0), f(4, 39.1), f(1, 25), f(3, 220)] == [3, 0, 3, 2, 3, 3]
    assert f(2, math.nan) == 3  # every comparison with NaN is false: band 0


def test_streams_news2_subscores():
    assert sm.news2_subscores([0, 2, 4], [131, 92, 38.1]).tolist() == [3, 2, 1]
    assert sm.news2_subscores([0, 2], [math.nan, math.nan]).tolist() == [3, 0]  # NaN sorts last: the last band
    codes = [k for k in range(5) for _ in range(301)]
    values = [v if k < 4 else 30 + v / 20 for k in range(5) for v in range(301)]
    assert sm.news2_subscores(codes, values).tolist() == [sm.news2_subscore(c, v) for c, v in zip(codes, values)]


def test_streams_summarise():
    lines = [OBX_HR131, OBX_SPO2_BLANK]
    assert sm.summarise(lines) == {"readings": [1, 0, 1, 0, 0], "dropouts": [0, 0, 1, 0, 0],
                                   "red_flags": [1, 0, 0, 0, 0], "score_total": [3, 0, 0, 0, 0]}
    assert sm.summarise(iter(lines)) == sm.summarise(lines)


def test_streams_red_flags_loop():
    assert sm.red_flags_loop(*FLAG_CASE) == (2, 6)


def test_streams_red_flags_comprehension():
    assert sm.red_flags_comprehension(*FLAG_CASE) == (2, 6)


def test_streams_red_flags_numpy():
    assert sm.red_flags_numpy(*FLAG_CASE) == (2, 6)
    assert sm.red_flags_numpy(np.array(FLAG_CASE[0]), np.array(FLAG_CASE[1], float)) == (2, 6)


def test_streams_summarise_monolith():
    assert sm.summarise_monolith([OBX_HR131, OBX_SPO2_BLANK, OBX_SBP90]) == MONO_OUT
    # the inline limits are NEWS2_EDGES written out: every whole value 0–300 (temperature 30.0–45.0) scores alike
    for k, (lo, name) in enumerate(zip(sm.LOINC, sm.CODES)):
        vals = [f"{30 + v / 10:.1f}" for v in range(151)] if k == 4 else [str(v) for v in range(301)]
        lines = [f"OBX|NM|{lo}^{name}|P1|t|{v}|u" for v in vals]
        expect = sum(sm.news2_subscore(k, float(v)) for v in vals)
        assert sm.summarise_monolith(lines)["score_total"][k] == expect


def test_streams_Observation():
    o = sm.Observation.from_hl7("OBX|NM|8867-4^HR|P0000001|202403010000|131|/min")
    assert (o.patient, o.time, o.code, o.value, o.subscore) == ("P0000001", "202403010000", 0, 131.0, 3)
    e = sm.Observation.from_hl7(OBX_SPO2_BLANK)
    assert e.value is None and e.subscore is None
    with pytest.raises(ValueError):
        sm.Observation("P1", "t", 0, float("nan"))
    with pytest.raises(ValueError):
        sm.Observation("P1", "t", 5, 80.0)


def test_streams_summarise_records():
    lines = [OBX_HR131, OBX_SPO2_BLANK, OBX_SBP90]
    assert sm.summarise_records(sm.Observation.from_hl7(x) for x in lines) == MONO_OUT
    feed = list(sm.vitals_feed(20_000))
    got = sm.summarise_records(sm.Observation.from_hl7(x) for x in feed)
    t = sm.feed_truth(20_000)
    assert got == sm.summarise_monolith(feed) and got["red_by_patient"] == t["red_by_patient"]


def test_streams_peak_bytes():
    out, peak = sm.peak_bytes(bytearray, 10 ** 6)
    assert len(out) == 10 ** 6 and 10 ** 6 <= peak < 1.1e6


def test_streams_time_call():
    out, times = sm.time_call(sum, [1, 2, 3], repeat=2)
    assert out == 6 and len(times) == 2 and all(t >= 0 for t in times)


# ── arrays ──────────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import arrays as am  # noqa: E402

PATCH4 = np.full((4, 4), 0.5)
PATCH4[1:3, 1:3] = 0.8


def test_arrays_window():
    assert am.window([0.3, 0.6, 0.9, 1.0], 0.6, 0.6).tolist() == approx([0, 0.5, 1, 1])
    lv = np.array([0.4, 0.6]).reshape(2, 1, 1)                     # a per-patch level broadcasts per patch
    assert am.window(np.full((2, 2, 2), 0.6), lv, 0.4)[:, 0, 0].tolist() == approx([1.0, 0.5])


def test_arrays_box_matrix():
    assert am.box_matrix(4, 3) == approx(np.array([[1, 1, 1, 0], [0, 1, 1, 1]]) / 3)


def test_arrays_local_mean():
    P = np.arange(16.0).reshape(4, 4)
    assert np.allclose(am.local_mean(P), [[5, 6], [9, 10]])
    assert np.allclose(am.local_mean(P, optimize=False), [[5, 6], [9, 10]])
    S = np.random.default_rng(0).random((3, 16, 16))
    assert np.abs(am.local_mean(S) - am.local_mean_view(S)).max() < 1e-14


def test_arrays_local_mean_view():
    P = np.arange(16.0).reshape(4, 4)
    assert np.allclose(am.local_mean_view(P), [[5, 6], [9, 10]])


def test_arrays_background():
    b = am.background([[[0, 1], [2, 3]]])
    assert b.shape == (1, 1, 1) and b[0, 0, 0] == 1.5


def test_arrays_peak():
    s, rc = am.peak([[[1, 3], [2, 0]]])
    assert s.tolist() == [3] and rc.tolist() == [[0, 1]]


def test_arrays_contrast_scores():
    s, rc = am.contrast_scores(PATCH4[None], 0.6, 0.6)
    assert s.tolist() == approx([2 / 9]) and rc.tolist() == [[0, 0]]


def test_arrays_contrast_scores_loop():
    s, rc = am.contrast_scores_loop([PATCH4.tolist()], 0.6, 0.6)
    assert s == approx([2 / 9]) and rc == [(0, 0)]
    S = np.random.default_rng(1).random((5, 16, 16))
    sv, rv = am.contrast_scores(S, 0.6, 0.6)
    sl, rl = am.contrast_scores_loop(S.tolist(), 0.6, 0.6)
    assert np.abs(sv - np.array(sl)).max() < 1e-12 and rv.tolist() == [list(r) for r in rl]


def test_arrays_youden_cut():
    assert am.youden_cut([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == 0.3


def test_arrays_true_contrast():
    assert am.true_contrast([[[1, 0], [0, 0]]], [[[1, 0], [0, 0]]]).tolist() == [1.0]
    assert np.isnan(am.true_contrast([[[1, 0], [0, 0]]], [[[0, 0], [0, 0]]])[0])


# ── frames ──────────────────────────────────────────────────────────────────────────────────────────────────────────
import io  # noqa: E402

import pandas as pd  # noqa: E402

from shared.methods import frames as fr  # noqa: E402

ZERO = {"blank_comorbidity": {"emergency": 0, "urgent": 0, "elective": 0}, "age_999": 0, "type_variant": 0,
        "dept_variant": 0, "prior_none": 0, "los_unit": 0, "duplicate": 0}
ROW = pd.DataFrame({"admit_date": pd.to_datetime(["2022-01-03"]), "age": [70], "department": ["general_medicine"],
                    "admission_type": ["emergency"], "comorbidity_count": [2], "prior_admissions": [3], "los_days": [4.5]})


def test_frames_messy_extract():
    text, t = fr.messy_extract(ROW, rates=ZERO)
    lines = text.strip().splitlines()
    assert len(lines) == 2 and lines[1].split(",")[0] == "E00000" and t["prior_3plus"] == ["E00000"]
    back = pd.read_csv(io.StringIO(text))
    assert back.loc[0, "prior_admissions"] == "3+" and back.loc[0, "comorbidity_count"] == 2 and back.loc[0, "los_days"] == 4.5
    every = {**ZERO, "blank_comorbidity": {"emergency": 1}, "age_999": 1, "duplicate": 1, "los_unit": 1}
    back = pd.read_csv(io.StringIO(fr.messy_extract(ROW, rates=every)[0]))
    assert len(back) == 2 and back["comorbidity_count"].isna().all() and (back["age"] == 999).all()
    assert (back["los_days"] == "4.5 days").all() and back.duplicated().sum() == 1


def test_frames_practice_teams():
    lk, t = fr.practice_teams(["P001"], rates={"lower": 1, "missing": 0, "duplicate": 0, "blank": 0})
    assert lk["practice_code"].tolist() == ["p001"] and t["lower"] == ["P001"] and t["team"]["P001"] in fr.TEAMS
    lk, t = fr.practice_teams(["P001"], rates={"lower": 0, "missing": 0, "duplicate": 1, "blank": 0})
    assert lk["practice_code"].tolist() == ["P001", "P001"] and lk["team"].nunique() == 2 and lk["team"].iloc[0] == t["team"]["P001"]
    lk, _ = fr.practice_teams(["P001", "P002"], rates={"lower": 0, "missing": 1, "duplicate": 0, "blank": 0})
    assert len(lk) == 0


def test_frames_group_agg():
    g = fr.group_agg(["a", "a", "b", None], [1, float("nan"), 4, 2])
    assert list(g) == ["a", "b", None]
    assert g["a"] == {"size": 2, "count": 1, "sum": 1.0, "mean": 1.0} and g["b"]["mean"] == 4.0 and g[None]["size"] == 1
    p = pd.DataFrame({"k": ["a", "a", "b"], "v": [1, None, 4]}).groupby("k")["v"].agg(["size", "count", "sum", "mean"])
    assert p.loc["a"].tolist() == [2, 1, 1.0, 1.0]


def test_frames_left_join():
    out = fr.left_join([{"k": 1}, {"k": 2}, {"k": 3}], [{"k": 1, "t": "A"}, {"k": 1, "t": "B"}, {"k": 2, "t": None}], "k")
    assert [(r["k"], r["t"], r["_merge"]) for r in out] == [(1, "A", "both"), (1, "B", "both"), (2, None, "both"), (3, None, "left_only")]
    p = pd.DataFrame({"k": [1, 2, 3]}).merge(pd.DataFrame({"k": [1, 1, 2], "t": ["A", "B", None]}), how="left", on="k", indicator=True)
    assert p["_merge"].astype(str).tolist() == [r["_merge"] for r in out]


# ── charts ──────────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import charts as ch  # noqa: E402


def test_charts_ward_matrix():
    df = pd.DataFrame({"patient_id": [1, 0, 0, 1], "hour": [0, 1, 0, 1], "hr": [90, 72, 70, 95]})
    assert ch.ward_matrix(df, "hr").to_numpy().tolist() == [[70, 72], [90, 95]]


def test_charts_readings():
    r = ch.readings(np.array([[1, 2, 3, 4], [4, 4, 4, 4]], float), day=2)
    assert r["mean"].tolist() == [2.5, 4] and r["median"].tolist() == [2.5, 4] and r["max"].tolist() == [4, 4]
    assert r["last"].tolist() == [3.5, 4] and r["rise"].tolist() == [2, 0]


def test_charts_linear_scale():
    assert ch.linear_scale(110, (60, 140), (0, 400)) == approx(250)
    assert ch.linear_scale([60, 140], (60, 140), (10, 20)).tolist() == [10, 20]


def test_charts_colour_index():
    assert ch.colour_index([110, 140, 30], 60, 140).tolist() == [160, 255, 0]
    import matplotlib as mpl
    lut = mpl.colormaps["viridis"]
    assert np.allclose(lut(mpl.colors.Normalize(60, 140)(110)), lut.colors[160] + [1])


def test_charts_decode_colormap():
    lut = [[0, 0, 0], [128, 128, 128], [255, 255, 255]]
    assert ch.decode_colormap([[120, 130, 125], [250, 250, 250]], lut, 0, 30, chunk=1).tolist() == [15, 25]


def test_charts_srgb_to_lab():
    assert ch.srgb_to_lab([1, 1, 1]) == approx([100, 0, 0], abs=1e-3)
    assert ch.srgb_to_lab([1, 0, 0]) == approx([53.24, 80.09, 67.20], abs=0.01)


def test_charts_delta_e():
    assert ch.delta_e([1, 1, 1], [0, 0, 0]) == approx(100, abs=1e-3)
    assert ch.delta_e([0.2, 0.5, 0.7], [0.2, 0.5, 0.7]) == 0


def test_charts_simulate_cvd():
    assert ch.simulate_cvd([0.5, 0.5, 0.5], "deuteranopia") == approx([0.5, 0.5, 0.5], abs=1e-6)
    assert ch.simulate_cvd([1, 0, 0], "deuteranopia") == approx([0.640, 0.566, 0], abs=1e-3)


def test_charts_closest_pair():
    assert ch.closest_pair([[0, 0, 0], [1, 1, 1], [0, 0, 0]]) == (0.0, 0, 2)
    d, i, j = ch.closest_pair([[0, 0, 0], [1, 1, 1]])
    assert d == approx(100, abs=1e-3) and (i, j) == (0, 1)


def test_charts_ink_share():
    W, K = [255, 255, 255], [0, 0, 0]
    full = np.array([[K, K], [K, W]], dtype=np.uint8)
    without = np.array([[K, W], [W, W]], dtype=np.uint8)
    assert ch.ink_share(full, without) == approx(2 / 3)
    assert ch.ink_share(full, without, counts=True) == (approx(2 / 3), 2, 3)
    G = [128, 128, 128]
    assert ch.ink_share(np.array([[K, K]], dtype=np.uint8), np.array([[G, W]], dtype=np.uint8)) == 1.0


def test_charts_misranked():
    lo, hi = ch.misranked([1, 1, 0, 0], [5, 2, 3, 1])
    assert lo.tolist() == [1] and hi.tolist() == [2]
    lo, hi = ch.misranked([1, 0], [2, 1])
    assert lo.tolist() == [] and hi.tolist() == []


def test_charts_steps_to_see_all():
    assert ch.steps_to_see_all([3, 1, 0, 2], {1, 2}) == 4
    assert ch.steps_to_see_all([3, 1], set()) == 0


# ── wrangling ───────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import wrangling as wr  # noqa: E402


def test_wrangling_admission_crp():
    row = pd.DataFrame({"severity": [5.0], "admission_type": ["emergency"], "age": [62]})
    assert wr.admission_crp(row, coef={"sd": 0})[0] == approx(16.4)
    assert wr.admission_crp(row.assign(admission_type="elective"), coef={"sd": 0})[0] == approx(round(math.exp(2.3), 1))


def test_wrangling_missing_mask():
    x = [1, 2, 3, 4]
    assert not wr.missing_mask(x, "MCAR", 0).any() and wr.missing_mask(x, "MCAR", 1).all()
    assert wr.missing_mask(x, "MNAR", 0.5, strength=50).tolist() == [False, False, True, True]
    assert wr.missing_mask(x, "MAR", 0.5, driver=[4, 3, 2, 1], strength=50).tolist() == [True, True, False, False]
    big = wr.missing_mask(np.arange(20000), "MNAR", 0.3)
    assert big.mean() == approx(0.3, abs=0.01) and big[10000:].mean() > big[:10000].mean()
    with pytest.raises(ValueError):
        wr.missing_mask(x, "MAR", 0.5)


def test_wrangling_impute_mean():
    nan = float("nan")
    assert wr.impute_mean([[1, 2], [nan, 4], [3, nan]]).tolist() == [[1, 2], [2, 4], [3, 3]]
    assert wr.impute_mean([[nan, 1]], ref=[[10, 0], [20, 0]]).tolist() == [[15, 1]]


def test_wrangling_impute_knn():
    nan = float("nan")
    X = np.array([[0, 5], [1, 7], [10, 100], [0.9, nan]])
    assert wr.impute_knn(X, k=2)[3, 1] == approx(6)
    assert wr.impute_knn([[0.9, nan]], k=1, ref=X[:3])[0, 1] == approx(7)


def test_wrangling_impute_chained():
    nan = float("nan")
    copies = wr.impute_chained([[0, 1], [1, 3], [2, 5], [3, nan]], m=3)
    assert len(copies) == 3 and all(c[3, 1] == approx(7, abs=1e-3) for c in copies)
    new = wr.impute_chained([[4, nan]], m=2, ref=[[0, 1], [1, 3], [2, 5]])
    assert all(c[0, 1] == approx(9, abs=1e-3) for c in new)


def test_wrangling_impute_regression():
    nan = float("nan")
    assert wr.impute_regression([[0, 1], [1, 2], [2, 6], [3, nan]])[3, 1] == approx(8)
    assert wr.impute_regression([[4, nan]], ref=[[0, 1], [1, 2], [2, 6]])[0, 1] == approx(10.5)
    assert wr.impute_regression([[0, 1], [1, 2]]).tolist() == [[0, 1], [1, 2]]


def test_wrangling_rubin_pool():
    from scipy.stats import t as student_t
    out = wr.rubin_pool([1, 2, 3], [0.5, 0.5, 0.5])
    assert out["estimate"] == approx(2) and out["within"] == approx(0.5) and out["between"] == approx(1)
    assert out["se"] == approx(1.35401, abs=1e-5) and out["df"] == approx(3.78125) and out["lam"] == approx(0.72727, abs=1e-5)
    assert out["hi"] - 2 == approx(student_t.ppf(0.975, 3.78125) * math.sqrt(11 / 6))
    same = wr.rubin_pool([[1.0, 5.0], [1.0, 5.0]], [[0.04, 1.0], [0.04, 1.0]])
    assert np.isinf(same["df"]).all() and same["se"].tolist() == approx([0.2, 1.0])
    with pytest.raises(ValueError):
        wr.rubin_pool([1.0], [0.1])


def test_wrangling_los_faults():
    zero = {"reversed": 0, "hours": 0, "code_999": 0}
    rec, key = wr.los_faults([2, 3, 4], rates={**zero, "reversed": 1})
    assert rec.tolist() == [-2, -3, -4] and key["reversed"].all() and not key["hours"].any()
    assert wr.los_faults([2, 3, 4], rates={**zero, "code_999": 1})[0].tolist() == [999, 999, 999]
    assert wr.los_faults([2, 3, 4], rates={**zero, "hours": 1})[0].tolist() == [48, 72, 96]
    assert wr.los_faults([2, 3, 4], rates=zero)[0].tolist() == [2, 3, 4]


def test_wrangling_tukey_fence():
    assert wr.tukey_fence([*range(1, 10), 100]) == approx((-3.5, 14.5))


def test_wrangling_cap():
    assert wr.cap([-5, 3, 100], -3.5, 14.5).tolist() == [-3.5, 3, 14.5]


# ── queries ─────────────────────────────────────────────────────────────────────────────────────────────────────────
import sqlite3  # noqa: E402

from shared.methods import queries as qy  # noqa: E402

EIGHT = {  # patient: (split, adverse event, drugs) — the by-hand eight of 01.06.01
    1: ("derivation", 1, ["nsaid", "warfarin"]), 2: ("derivation", 1, ["doac", "nsaid", "opioid"]),
    3: ("derivation", 0, ["nsaid", "opioid"]), 4: ("derivation", 0, ["nsaid", "opioid", "paracetamol"]),
    5: ("derivation", 0, ["paracetamol", "warfarin"]), 6: ("held_out", 1, ["doac", "nsaid", "opioid"]),
    7: ("held_out", 0, ["nsaid", "opioid"]), 8: ("held_out", 0, ["doac", "warfarin"])}


def _eight():
    pt = pd.DataFrame([(k, "40-64", y, s) for k, (s, y, _) in EIGHT.items()], columns=["patient_id", "age_band", "adverse_event", "split"])
    rx = pd.DataFrame([(k, d) for k, (_, _, ds) in EIGHT.items() for d in ds], columns=["patient_id", "drug"])
    return {"patients": pt, "prescriptions": rx}


def test_queries_prescribing_tables():
    long = pd.DataFrame([(0, "18-39", "nsaid", "drug", 0), (0, "18-39", "cond:pain", "condition", 0),
                         (1, "80+", "doac", "drug", 1), (1, "80+", "nsaid", "drug", 1)],
                        columns=["patient_id", "age_band", "item", "kind", "adverse_event"])
    t = qy.prescribing_tables(long)
    assert len(t["patients"]) == 2 and len(t["prescriptions"]) == 3 and t["conditions"]["condition"].tolist() == ["pain"]
    assert t["patients"]["adverse_event"].tolist() == [0, 1] and set(t["patients"]["split"]) <= {"derivation", "held_out"}


def test_queries_connect():
    con = qy.connect({"t": pd.DataFrame({"a": [1, 2]})})
    assert con.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 2
    twice = {"prescriptions": pd.DataFrame({"patient_id": [1, 1], "drug": ["nsaid", "nsaid"]})}
    assert len(qy.run_query(qy.connect(twice), "SELECT * FROM prescriptions")) == 2
    with pytest.raises(sqlite3.IntegrityError):
        qy.connect(twice, keys=True)
    with pytest.raises(ValueError):
        qy.connect(twice, engine="postgres")


@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
def test_queries_run_query(engine):
    if engine == "duckdb":
        pytest.importorskip("duckdb")
    con = qy.connect({"t": pd.DataFrame({"a": [1, 2]})}, engine=engine)
    r = qy.run_query(con, "SELECT COUNT(*) AS n, SUM(a) AS s, AVG(a) AS m, NULL AS z FROM t")
    assert (r.n[0], r.s[0], r.m[0]) == (2, 3, 1.5) and pd.isna(r.z[0])


@pytest.mark.parametrize("threads", [1, None])
def test_queries_duckdb_pipeline(threads):
    """The by-hand eight on DuckDB: the rows, rates, scores and named pairs worked out by hand, as on SQLite."""
    duckdb = pytest.importorskip("duckdb")
    con = qy.connect(_eight(), engine="duckdb", threads=threads, keys=True)
    if threads:
        assert con.execute("SELECT current_setting('threads')").fetchall() == [(threads,)]
    c = qy.stage_counts(con, min_n=1).set_index("stage")
    assert c.rows.tolist() == [12, 9, 7, 5, 4, 3] and c.patients.drop("rates").tolist() == [5, 5, 3, 2, 3]
    r = qy.run_query(con, qy.pipeline_sql("rates", min_n=1)).set_index(["drug_a", "drug_b"])
    assert len(r) == 7 and (r.loc[("nsaid", "opioid"), "n"], r.loc[("nsaid", "opioid"), "n_ae"]) == (3, 1)
    named = {"asc": [("doac", "nsaid")], "desc": [("doac", "opioid")], "none": [("doac", "nsaid"), ("doac", "opioid")]}
    for tie, allowed in named.items():
        s = qy.run_query(con, qy.pipeline_sql(min_n=1, tiebreak=tie)).set_index("patient_id").sort_index()
        assert s.score.tolist() == approx([1.0, 1 / 3, 0.0]) and (s.loc[6, "drug_a"], s.loc[6, "drug_b"]) in allowed
        assert pd.isna(s.loc[8, "drug_a"])
    with pytest.raises(duckdb.ConstraintException):
        qy.connect({"patients": pd.DataFrame({"patient_id": [1, 1]})}, engine="duckdb", keys=True)


def test_queries_pipeline_sql():
    con = qy.connect(_eight())
    r = pd.read_sql_query(qy.pipeline_sql("rates", min_n=1), con).set_index(["drug_a", "drug_b"])
    assert len(r) == 7 and r.loc[("nsaid", "opioid"), "n"] == 3 and r.loc[("nsaid", "opioid"), "ae_rate"] == approx(1 / 3)
    s = pd.read_sql_query(qy.pipeline_sql(min_n=1), con).set_index("patient_id")
    assert s.score.tolist() == approx([1.0, 1 / 3, 0.0]) and (s.loc[6, "drug_a"], s.loc[6, "drug_b"]) == ("doac", "nsaid")
    assert pd.isna(s.loc[8, "drug_a"])
    d = pd.read_sql_query(qy.pipeline_sql(min_n=1, tiebreak="desc"), con).set_index("patient_id")
    assert (d.loc[6, "drug_a"], d.loc[6, "drug_b"]) == ("doac", "opioid") and d.score.tolist() == s.score.tolist()


@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
def test_queries_pipeline_sql_stored_rates(engine):
    """Scoring alone, from a stored rates table: the by-hand eight's scores and pairs, with no learning stage in the query."""
    if engine == "duckdb":
        pytest.importorskip("duckdb")
    con, sql = qy.connect(_eight(), engine=engine), qy.pipeline_sql(min_n=1, stored_rates=True)
    con.execute("CREATE TABLE rates AS " + qy.pipeline_sql("rates", min_n=1))
    assert sql.startswith("WITH held AS") and "derivation" not in sql and "GROUP BY" not in sql
    s = qy.run_query(con, sql).set_index("patient_id").sort_index()
    assert s.score.tolist() == approx([1.0, 1 / 3, 0.0]) and (s.loc[6, "drug_a"], s.loc[6, "drug_b"]) == ("doac", "nsaid")
    assert pd.isna(s.loc[8, "drug_a"])
    con.execute("DELETE FROM rates WHERE drug_a = 'doac' AND drug_b = 'nsaid'")  # the query reads the table, not the patients
    s = qy.run_query(con, sql).set_index("patient_id").sort_index()
    assert s.score.tolist() == approx([1.0, 1 / 3, 0.0]) and (s.loc[6, "drug_a"], s.loc[6, "drug_b"]) == ("doac", "opioid")
    with pytest.raises(ValueError):
        qy.pipeline_sql("rates", stored_rates=True)


def test_queries_stage_counts():
    c = qy.stage_counts(qy.connect(_eight()), min_n=1).set_index("stage")
    assert c.rows.tolist() == [12, 9, 7, 5, 4, 3]
    assert c.patients.drop("rates").tolist() == [5, 5, 3, 2, 3] and np.isnan(c.loc["rates", "patients"])


def test_queries_pipeline_pandas():
    p = qy.pipeline_pandas(_eight(), min_n=1)
    r = p["rates"].set_index(["drug_a", "drug_b"])
    assert len(r) == 7 and r.loc[("nsaid", "opioid"), "n_ae"] == 1 and r.loc[("nsaid", "opioid"), "ae_rate"] == approx(1 / 3)
    s = p["scores"].set_index("patient_id")
    assert s.score.tolist() == approx([1.0, 1 / 3, 0.0]) and s.loc[6, "drug_b"] == "nsaid"
    assert qy.pipeline_pandas(_eight(), min_n=1, tiebreak="desc")["scores"].set_index("patient_id").loc[6, "drug_b"] == "opioid"


def test_queries_pair_rates_python():
    t = _eight()
    r = qy.pair_rates_python(t["patients"].itertuples(index=False), t["prescriptions"].itertuples(index=False), min_n=1)
    assert len(r) == 7 and r[("nsaid", "opioid")] == (3, 1) and r[("doac", "nsaid")] == (1, 1)
    assert qy.pair_rates_python(t["patients"].itertuples(index=False), t["prescriptions"].itertuples(index=False), min_n=2) == {("nsaid", "opioid"): (3, 1)}


def test_queries_pair_rates_without():
    r = qy.pair_rates_without(_eight()).set_index(["drug_a", "drug_b"])
    assert (r.loc[("nsaid", "opioid"), "n"], r.loc[("nsaid", "opioid"), "n_ae"]) == (2, 0)
    assert ("doac", "opioid") not in r.index and len(r) == 4
    assert len(qy.pair_rates_without(_eight(), exclude=())) == 7


def test_queries_generator_risk():
    assert qy.generator_risk({"nsaid", "warfarin"}) == 1.0 and qy.generator_risk(["ssri", "mirtazapine"]) == 0.6
    assert qy.generator_risk({"ssri", "mirtazapine", "opioid", "benzodiazepine"}) == 1.0 and qy.generator_risk({"nsaid", "paracetamol"}) == 0.0
    from datasets import load_prescribing
    t = qy.prescribing_tables(load_prescribing(n_patients=2000, as_frame=True))
    risk = t["prescriptions"].groupby("patient_id").drug.agg(qy.generator_risk)
    ae = t["patients"].set_index("patient_id").adverse_event.loc[risk.index]
    assert (ae[risk == 1.0] == 1).all() and (ae[risk == 0.0] == 0).all() and 0.4 < ae[risk == 0.6].mean() < 0.8


# ── versioning ──────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import versioning as vc  # noqa: E402


def test_versioning_nhs_check_digit():
    assert vc.nhs_check_digit("943476591") == 9 and vc.nhs_check_digit("100000000") == 1
    assert vc.nhs_check_digit("000000006") is None


def test_versioning_find_nhs_numbers():
    assert vc.find_nhs_numbers(b"id 9434765919, 943 476 5919; 9434765918; 19434765919") == {"9434765919"}
    ids = vc._nhs_numbers(1000, 42)
    assert len(set(ids)) == 1000 and all(str(i).startswith("999") for i in ids)
    assert vc.find_nhs_numbers(",".join(map(str, ids)).encode()) == set(map(str, ids))


def test_versioning_admissions_extract():
    c = vc.RISK["centre"]
    assert vc._risk(pd.DataFrame({k: [v] for k, v in c.items()}))[0] == approx(0.0691384, abs=1e-6)
    two, one = vc.admissions_extract(2, 3), vc.admissions_extract(1, 3)
    assert len(two) == 6 and two.week.tolist() == [1, 1, 1, 2, 2, 2] and two.head(3).equals(one)
    ex, p = vc.admissions_extract(1, 5, return_truth=True)
    assert len(p) == 5 and ((0 < p) & (p < 1)).all()


def test_versioning_extract_csv():
    df = pd.DataFrame({"a": [1, 2]})
    assert vc.extract_csv(df) == b"a\n1\n2\n"
    assert vc.extract_csv(df, "2025-01-06") == b"a,extract_date\n1,2025-01-06\n2,2025-01-06\n"


def test_versioning_object_id():
    assert vc.object_id("blob", b"hello world\n") == "3b18e512dba79e4c8300dd08aeb37f8e728b8dad"
    assert vc.object_id("tree", b"") == "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def test_versioning_Repo():
    r = vc.Repo()
    c0 = r.commit("main", {}, "empty")
    assert r.read(c0)[1].startswith(b"tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\n")
    c1 = r.commit("main", {"a.txt": b"hello world\n", "b.txt": b"x\n"}, "one")
    assert "3b18e512dba79e4c8300dd08aeb37f8e728b8dad" in r.objects and r.parents(c1) == [c0]
    r.branch("x", "main"); r.branch("y", "main")
    cx = r.commit("x", {"a.txt": b"hello world\n", "b.txt": b"x\ny\n"}, "x")
    assert r.merge("main", "x", "ff") == (cx, {}) and r.refs["main"] == cx           # fast-forward
    cy = r.commit("y", {"a.txt": b"hello\n", "b.txt": b"x\n"}, "y")
    cm, conf = r.merge("main", "y", "merge")
    assert conf == {} and r.parents(cm) == [cx, cy] and r.files(cm) == {"a.txt": b"hello\n", "b.txt": b"x\ny\n"}
    assert r.merge_base(cx, cy) == c1 and r.log("main")[0] == cm
    r.branch("z", c1); r.commit("z", {"a.txt": b"bye\n", "b.txt": b"x\n"}, "z")
    none, conf = r.merge("main", "z", "clash")
    assert none is None and "<<<<<<< main" in conf["a.txt"] and r.refs["main"] == cm
    assert {b"hello world\n", b"x\n"} <= set(r.history_blobs())
    new, idmap = r.rewrite_without("a.txt")
    assert idmap[c0] == c0 and idmap[c1] != c1 and all("a.txt" not in new.files(c) for c in idmap.values())
    assert b"hello world\n" not in set(new.history_blobs()) and b"hello world\n" in set(r.clone().history_blobs())
    assert r.packed_bytes() < r.loose_bytes()


def test_versioning_merge3():
    base = list("abcde")
    assert vc.merge3(base, list("aBcde"), list("abcDe")) == (list("aBcDe"), 0)
    out, n = vc.merge3([s + "\n" for s in base], [s + "\n" for s in "aBcde"], [s + "\n" for s in "abCde"])
    assert n == 1 and out == ["a\n", "<<<<<<< ours\n", "B\n", "c\n", "=======\n", "b\n", "C\n", ">>>>>>> theirs\n", "d\n", "e\n"]
    assert vc.merge3(base, list("aBcde"), list("aBcde")) == (list("aBcde"), 0)


def test_versioning_line_delta():
    d = vc.line_delta(b"a\nb\nc\n", b"a\nb\nc\nd\n")
    assert d == b"C\x00\x03" + b"I\x02d\n" and len(d) == 7 and vc._apply_delta(b"a\nb\nc\n", d) == b"a\nb\nc\nd\n"
    base, tgt = b"".join(b"row %d\n" % i for i in range(300)), b"".join(b"row %d\n" % i for i in range(0, 400, 2))
    assert vc._apply_delta(base, vc.line_delta(base, tgt)) == tgt


def test_versioning_delta_inserts():
    assert vc.delta_inserts(b"a\nb\nc\n", b"x\na\nb\ny\nc\n") == [(0, 2), (6, 8)]                                 # Hand-derived
    assert vc.delta_inserts(b"a\nb\nc\n", b"a\nb\nc\n") == [] and vc.delta_inserts(b"", b"a\nb\n") == [(0, 4)]
    base, tgt = b"".join(b"row %d\n" % i for i in range(300)), b"".join(b"row %d\n" % i for i in range(0, 400, 2))
    runs = vc.delta_inserts(base, tgt)                                       # rows 300 to 398 are new, in one run at the end
    assert runs == [(tgt.index(b"row 300\n"), len(tgt))]
    known = set(base.splitlines(keepends=True))
    assert sum(b - a for a, b in runs) == sum(len(x) for x in tgt.splitlines(keepends=True) if x not in known)


def test_versioning_git_pack_bytes(monkeypatch, tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    r = vc.Repo()
    text = r.read(r.commit("main", {}, "empty"))[1]
    assert abs(vc.git_pack_bytes(r) - (43 + len(zlib.compress(text, 6)))) <= 4              # Hand-derived, to a few bytes between zlib builds
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))                              # as inside a git hook: must be ignored
    rows = [b"%d,%d\n" % (i, i * i % 977) for i in range(3000)]
    for w in range(1, 7):
        r.commit("main", {"extract.csv": b"".join(rows[:500 * w]), "report.md": b"week %d\n" % w}, f"week {w}")
    size = vc.git_pack_bytes(r)
    assert size == vc.git_pack_bytes(r) and not (tmp_path / "elsewhere").exists()
    assert 0.8 < size / r.packed_bytes() < 1.25 and size < r.loose_bytes() / 2              # near the model; deltas found
    bad = r.clone()
    oid = next(o for o, (kind, _) in bad.objects.items() if kind == "blob")
    bad.objects[oid] = ("blob", zlib.compress(b"blob 1\0x", 1))                             # contents that do not match the id
    with pytest.raises(ValueError):
        vc.git_pack_bytes(bad)


def test_versioning_dvc_add():
    cache = {}
    p = vc.dvc_add(cache, b"hello world\n", "x.csv")
    assert b"md5: 6f5902ac237024bdd0c176cb93063dc4\n  size: 12\n" in p
    vc.dvc_add(cache, b"hello world\n", "x.csv")
    assert list(cache) == ["6f5902ac237024bdd0c176cb93063dc4"] and sum(map(len, cache.values())) == 12
    d = {}
    vc.dvc_add(d, {"w1.csv": b"a\n", "w2.csv": b"b\n"}, "parts"); vc.dvc_add(d, {"w1.csv": b"a\n", "w2.csv": b"b\n", "w3.csv": b"c\n"}, "parts")
    assert sum(not k.endswith(".dir") for k in d) == 3


def test_versioning_dvc_checkout():
    cache = {}
    p = vc.dvc_add(cache, b"hello world\n", "x.csv")
    assert vc.dvc_checkout(cache, p) == b"hello world\n"
    q = vc.dvc_add(cache, {"w1.csv": b"a\n"}, "parts")
    assert vc.dvc_checkout(cache, q) == {"w1.csv": b"a\n"}
    cache["6f5902ac237024bdd0c176cb93063dc4"] = b"hello world!\n"
    with pytest.raises(ValueError):
        vc.dvc_checkout(cache, p)


def test_versioning_run_config():
    g = np.random.default_rng(0)
    lac = np.round(g.uniform(0.5, 4, 400), 1)
    df = pd.DataFrame({"week": np.repeat(np.arange(1, 5), 100), "lactate": lac, "deteriorated": (lac > 2).astype(int)})
    r = vc.run_config(b"features: lactate\nweight_positive: 1\nthreshold: 0.5\n", vc.extract_csv(df), test_weeks=1)
    assert r["auc"] == 1.0 and len(r["rows"]) == 100 and r["sensitivity"] == 1.0


def _small_extract():
    g = np.random.default_rng(1)
    lac = np.round(g.uniform(0.5, 4, 400), 1)
    y = (g.random(400) < 1 / (1 + np.exp(-(lac - 2) * 2))).astype(int)
    return vc.extract_csv(pd.DataFrame({"week": np.repeat(np.arange(1, 21), 20), "lactate": lac, "deteriorated": y}))   # 8 weeks to fit, 12 to score


def test_versioning_run_script():
    assert vc.run_script(b"def train(c, d):\n    return {'auc': len(c) + len(d)}\n", b"ab", b"cde") == {"auc": 5}
    cfg, data = b"features: lactate\nweight_positive: 2\nthreshold: 0.5\n", _small_extract()
    a, b = vc.run_script(vc.TRAIN_PY, cfg, data), vc.run_config(cfg, data)
    assert np.array_equal(a["p"], b["p"]) and a["auc"] == b["auc"] and a["sensitivity"] == b["sensitivity"]
    assert a["specificity"] == b["specificity"] and a["alerts_per_week"] == b["alerts_per_week"]


def test_versioning_run_isolated():
    src = b"def train(c, d):\n    return {'auc': 1, 'sensitivity': 1, 'specificity': 1, 'alerts_per_week': 0, 'p': [0.25, 0.5]}\n"
    assert vc.run_isolated(src, b"", b"")["p"].tolist() == [0.25, 0.5]
    assert vc.run_isolated(b"from shared.methods.versioning import run_config as train\n", b"", b"") == {
        "error": "ModuleNotFoundError: No module named 'shared'"}
    cfg, data = b"features: lactate\nweight_positive: 1\nthreshold: 0.5\n", _small_extract()
    assert np.array_equal(vc.run_isolated(vc.TRAIN_PY, cfg, data)["p"], vc.run_config(cfg, data)["p"])


# ── reproducibility ─────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import reproducibility as rp  # noqa: E402

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_reproducibility_monte_carlo_se():
    assert rp.monte_carlo_se(0.05, 2000) == approx(0.0048734, abs=1e-7)
    assert rp.monte_carlo_se(0.5, 100) == approx(0.05) and rp.monte_carlo_se(0, 100) == 0
    assert rp.monte_carlo_se([0.5, 0.05], 100) == approx([0.05, math.sqrt(0.0475 / 100)])


def test_reproducibility_generator_effect():
    assert rp.generator_effect(0, 1) == approx(-0.35) and rp.generator_effect(1, 0.5) == approx(-0.245)
    assert rp.generator_effect(-2.5, 1) == approx(0.0, abs=1e-12)
    assert rp.generator_effect([0, 1], [1, 0.5], true_effect=-1, slope=1) == approx([-1, -1])


def _four_patients() -> bytes:
    return (b"arm,baseline_score,site,outcome_12w\ntreatment,-1,A,1\ntreatment,1,A,2\n"
            b"control,-1,A,3\ncontrol,1,A,4\n")


def test_reproducibility_trial_script():
    src = rp.trial_script("rng = 42", "sorted(set(df.site))")
    assert "rng = 42" in src and "for site in sorted(set(df.site)):" in src and ", 2000, seed=rng)" in src
    out = rp.run_fresh(src, _four_patients(), cwd=REPO_ROOT)
    assert out == {"all patients": approx(1 / 3), "milder": 1.0, "more severe": 1.0, "A": approx(1 / 3)}


def test_reproducibility_run_fresh():
    assert rp.run_fresh("import json, sys; print(json.dumps(len(sys.stdin.buffer.read())))", b"abc") == 3
    src = "import json; print(json.dumps(list({'a', 'b', 'c', 'd', 'e'})))"
    orders = [tuple(rp.run_fresh(src, hash_seed=k)) for k in range(8)]
    assert orders[3] == tuple(rp.run_fresh(src, hash_seed=3)) and len(set(orders)) > 1
    assert "error" in rp.run_fresh("raise ValueError('x')")


def test_reproducibility_run_cells():
    r = rp.run_cells(["x = 1", "x = x + 1", "print(x)"], [0, 1, 1, 2], probe="x")
    assert r["counts"] == [1, 3, 4] and r["outputs"] == ["", "", "3"] and r["probe"] == ["1", "2", "3", "3"]
    r = rp.run_cells(["x = 1", "x = x + 1", "print(x)"], [0, 1, 2])
    assert r["counts"] == [1, 2, 3] and r["outputs"] == ["", "", "2"] and r["probe"] is None


def test_reproducibility_in_order():
    assert rp.in_order([1, 2, 3]) and not rp.in_order([1, 4, 3, 5]) and not rp.in_order([1, None])


# ── engineering ─────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import engineering as eg  # noqa: E402


def _row(age=70.0, hr=80.0, albumin=35.0, unit="g/L"):
    return pd.DataFrame({"age": [age], "hr": [hr], "albumin": [albumin], "albumin_unit": [unit]})


def _five():
    raw = pd.DataFrame({"age": [55.0, 65, 75, 60, 70], "hr": [90.0, 80, 100, 95, 85],
                        "albumin": [35.0, 30, 40, 38, 33], "albumin_unit": ["g/L"] * 5})
    y = 5 + 0.25 * (raw.age - 65) + 0.1 * (raw.hr - 90) - 0.4 * (raw.albumin - 35)
    return raw, y.to_numpy()


def test_engineering_raw_extract():
    raw, truth = eg.raw_extract([[0, 0, 0]], gdl=0, missing_hr=0, age_999=0)
    assert raw.iloc[0].tolist() == [65, 90, 35.0, "g/L"] and truth.tolist() == [[65, 90, 35]]
    assert eg.raw_extract([[0, 0, 0]], gdl=1, missing_hr=0, age_999=0)[0].iloc[0].tolist() == [65, 90, 3.5, "g/dL"]
    assert eg.raw_extract([[1, -1, 0.5]], gdl=0, missing_hr=0, age_999=0)[0].iloc[0].tolist() == [77, 75, 37.5, "g/L"]
    raw, _ = eg.raw_extract(np.zeros((4000, 3)), seed=1)
    assert raw.hr.isna().mean() == approx(0.1, abs=0.02) and (raw.age == 999).mean() == approx(0.03, abs=0.01)


def test_engineering_clean():
    out = eg.clean(pd.concat([_row(999, 80, 3.5, "g/dL"), _row(70, np.nan, 35), _row(18, 250, 61)]))
    assert np.array_equal(out, [[np.nan, 80, 35], [70, np.nan, 35], [18, 250, np.nan]], equal_nan=True)


def test_engineering_fit_scaler():
    m, s = eg.fit_scaler(np.array([[1.0], [2.0], [3.0]]))
    assert m.tolist() == [2] and s.tolist() == [1]
    m, s = eg.fit_scaler(np.array([[5.0, 1.0], [5.0, 3.0]]))
    assert m.tolist() == [5, 2] and s == approx([1, math.sqrt(2)])
    assert eg.fit_scaler(np.array([[4.0, 2.0]]))[1].tolist() == [1, 1]
    X = np.full((3, 1), 0.1)
    assert eg.fit_scaler(X)[1].tolist() == [1] and abs(eg.scale(X, *eg.fit_scaler(X))).max() < 1e-16


def test_engineering_fit_scaler_draft():
    X = np.full((3, 1), 0.1)
    m, s = eg.fit_scaler_draft(X)
    assert 0 < s[0] < 1e-16 and eg.scale(X, m, s).ravel() == approx([-1 / math.sqrt(1.5)] * 3, abs=1e-4)
    assert eg.fit_scaler_draft(np.array([[5.0], [5.0]]))[1].tolist() == [1]


def test_engineering_scale():
    assert eg.scale(np.array([[1.0], [3.0]]), np.array([2.0]), np.array([1.0])).tolist() == [[-1], [1]]
    assert eg.scale(np.array([[4.0]]), np.array([2.0]), np.array([2.0])).tolist() == [[1]]


def test_engineering_Model():
    m = eg.Model(np.zeros(3), np.zeros(3), np.ones(3), np.array([7.0, 1, 0, 0]))
    assert m.beta[0] == 7 and m._fields == ("median", "mean", "sd", "beta")


def test_engineering_fit():
    raw, y = _five()
    m = eg.fit(raw, y)
    assert (m.beta[1:] / m.sd) == approx([0.25, 0.1, -0.4]) and m.median.tolist() == [65, 90, 35]


def test_engineering_score():
    raw, y = _five()
    assert eg.score(raw, eg.fit(raw, y)) == approx(y)
    assert eg.score(raw.iloc[[2]], eg.fit(raw, y)) == approx(y[[2]])


def test_engineering_ship():
    raw, y = _five()
    assert eg.ship(raw, y, raw) == approx(y)


def test_engineering_legacy_risk_script():
    raw, y = _five()
    assert eg.legacy_risk_script(raw, y, raw) == approx(y)
    assert np.isnan(eg.legacy_risk_script(raw, y, raw.iloc[[2]])).all()


def test_engineering_validate():
    good = _row()
    assert eg.validate(good) is good
    with pytest.raises(ValueError, match=r"albumin_unit: 1 row\(s\) not in \('g/L', 'g/dL'\): \['g/dl'\]"):
        eg.validate(pd.concat([good, _row(unit="g/dl")]))
    with pytest.raises(TypeError):
        eg.validate(_row(hr="88"))


def test_engineering_average_alarms():
    ref, days = [1, 2, 3], [[2, 2, 2, 2], [4, 4, 4, 4]]
    assert eg.average_alarms(days, ref).tolist() == [False, True]                                                          # Hand-derived
    assert eg.average_alarms(days, ref, k=5).tolist() == [False, False]                                                    # Hand-derived
    gaps = [[4, np.nan, np.nan, np.nan], [np.nan] * 4]                       # one reading: limits 2 ± 3; none: cannot ring
    assert eg.average_alarms(gaps, ref).tolist() == [False, False] and eg.average_alarms(gaps, ref, k=1.9).tolist() == [True, False]
    two = eg.average_alarms([days, days], [ref, [3, 4, 5]])                  # a leading axis: each run has its own reference
    assert two.tolist() == [[False, True], [True, False]]
    g = np.random.default_rng(0)                                             # normal readings, a long reference: about 2Φ(−2) of days ring
    assert eg.average_alarms(g.normal(0, 1, (20000, 4)), g.normal(0, 1, 400000), k=2).mean() == approx(0.0455, abs=0.005)


def test_engineering_function_source():
    assert eg.function_source(eg.scale) == "def scale(X, mean, sd):\n    return (X - mean) / sd"


def test_engineering_mutants():
    ms = eg.mutants("def f(x):\n    return x + 1")
    assert [m["source"].splitlines()[1].strip() for m in ms] == ["return x - 1", "return x + 2", "return x + 0"]
    assert [m["fn"](1) for m in ms] == [0, 3, 1] and ms[0]["change"] == "x + 1 → x - 1" and ms[0]["line"] == 1


def test_engineering_run_pytest():
    files = {"m.py": "def f(x):\n    return x + 1\n",
             "test_m.py": "from m import f\ndef test_one():\n    assert f(1) == 2\ndef test_two():\n    assert f(2) == 4\n"}
    assert eg.run_pytest(files) == {"test_one": "passed", "test_two": "failed"}


def test_engineering_hunt():
    from hypothesis import strategies as hs

    def below_100(x):
        assert x < 100
    for s in range(3):
        r = eg.hunt(below_100, hs.integers(0, 1000), seed=s)
        assert r["failed"] and r["shrunk"] == 100 and r["first"] >= 1
    ok = eg.hunt(lambda x: None, hs.integers(0, 10), max_examples=20)
    assert not ok["failed"] and ok["first"] is None and ok["shrunk"] is None and 1 <= ok["calls"] <= 20


def test_engineering_batches():
    def shape_ok(X):
        assert X.ndim == 2 and 1 <= X.shape[0] <= 30 and X.shape[1] == 3
        assert np.allclose(X * 10, np.round(X * 10), atol=1e-9) and np.abs(X).max() <= 100
    assert not eg.hunt(shape_ok, eg.batches(), max_examples=100)["failed"]


def test_engineering_scaler_promises():
    eg.scaler_promises(eg.fit_scaler, eg.scale)(np.array([[1.0, 2, 3], [4, 5, 6]]))
    with pytest.raises(AssertionError, match="identical values: z ≠ 0"):
        eg.scaler_promises(eg.fit_scaler_draft, eg.scale)(np.full((3, 3), 0.1))
    assert not eg.hunt(eg.scaler_promises(eg.fit_scaler, eg.scale), eg.batches(), max_examples=100)["failed"]


# ── statistics: the central limit theorem (02.04.01) ────────────────────────────────────────────────────────────────
def test_statistics_sample_means():
    assert list(st.sample_means([5, 5, 5], 4, 3)) == [5, 5, 5]
    m = st.sample_means([0, 1], 2, 40_000, seed=3, chunk=1000)
    assert set(np.unique(m)) <= {0.0, 0.5, 1.0}
    assert m.mean() == approx(0.5, abs=0.01) and m.var() == approx(0.125, abs=0.01)


def test_statistics_clt_moments():
    r = st.clt_moments([0, 0, 3], 2)
    assert (r["mean"], r["se"], r["skewness"], r["excess_kurtosis"]) == (approx(1), approx(1), approx(0.5), approx(-0.75))
    pairs = np.array([(a + b) / 2 for a in (0, 0, 3) for b in (0, 0, 3)])          # enumerate the 9 pairs
    assert st.skewness(pairs) == approx(0.5) and st.excess_kurtosis(pairs) == approx(-0.75)


def test_statistics_berry_esseen():
    assert st.berry_esseen([-1, 1], 4) == approx(0.2374)
    assert st.berry_esseen([0, 0, 3], 1) == approx(0.55955716)


def test_statistics_clt_interval():
    r = st.clt_interval([1, 2, 3, 4])
    assert (r["est"], r["se"], r["lo"], r["hi"]) == (approx(2.5), approx(0.64549722), approx(1.23484869), approx(3.76515131))
    r = st.clt_interval([1, 2, 3], [4, 5, 6])
    assert (r["est"], r["se"], r["lo"], r["hi"]) == (approx(-3), approx(0.81649658), approx(-4.60030389), approx(-1.39969611))
    assert st.clt_interval([0, 0, 0])["hi"] == 0


def test_statistics_median_se():
    assert st.median_se(1 / math.pi, 100) == approx(0.15707963)
    assert st.median_se(1 / math.sqrt(2 * math.pi), 100) == approx(0.12533141)


def test_statistics_two_proportion_test():
    r = st.two_proportion_test(1, 5, 0, 5)
    assert (r["diff"], r["se0"], r["z"], r["p"]) == approx((0.2, 0.18973666, 1.05409255, 0.29184055))
    assert (r["se"], r["lo"], r["hi"]) == approx((0.17888544, -0.15060902, 0.55060902))
    r = st.two_proportion_test(30, 100, 20, 100)
    assert (r["se0"], r["z"], r["p"]) == approx((0.06123724, 1.63299316, 0.10247043))
    assert st.two_proportion_test(0, 5, 0, 5)["p"] == 1.0
    assert st.two_proportion_test(np.array([1, 30]), np.array([5, 100]), np.array([0, 20]), np.array([5, 100]))["p"] == approx([0.29184055, 0.10247043])


def test_statistics_power_two_proportions():
    assert st.power_two_proportions(0.5, 0.3, 100) == approx(0.82810977)
    assert st.power_two_proportions(0.1, 0.1, 100) == approx(0.05)


def test_statistics_n_two_proportions():
    assert st.n_two_proportions(0.5, 0.3) == 93 and st.n_two_proportions(0.1, 0.082) == 4007
    with pytest.raises(ValueError):
        st.n_two_proportions(0.1, 0.1)


def test_statistics_design_effect():
    assert st.design_effect([1, 1, 4], 0.2) == approx(1.4) and st.design_effect([1, 1, 1], 0.5) == 1


# ── statistics: resampling — bootstrap, permutation, jackknife (02.07.01) ───────────────────────────────────────────
def test_statistics_bootstrap_distribution():
    r = st.bootstrap_distribution([5, 5, 5, 5])
    assert (r["est"], r["se"], r["lo"], r["hi"]) == (5, 0, 5, 5)
    r = st.bootstrap_distribution([0, 1], n_boot=40_000, seed=3)
    assert set(np.unique(r["reps"])) == {0.0, 0.5, 1.0}
    assert r["reps"].mean() == approx(0.5, abs=0.01) and r["se"] == approx(0.35355339, abs=0.01)
    assert (r["lo"], r["hi"]) == (0, 1)
    r = st.bootstrap_distribution([3, 3], [1, 1])
    assert r["est"] == 2 and r["se"] == 0 and set(r["reps"]) == {2.0}
    big = st.bootstrap_distribution(np.arange(50.0), n_boot=3000, chunk=1000)   # blocks give the same law as one draw
    assert big["reps"].mean() == approx(24.5, abs=0.5)


def test_statistics_permutation_distribution():
    r = st.permutation_distribution([1, 2], [3, 4], stat=np.mean)
    assert r["exact"] and r["obs"] == -2 and r["p"] == approx(1 / 3)
    assert sorted(r["null"]) == approx([-2, -1, 0, 0, 1, 2])
    assert st.permutation_distribution([1, 2], [3, 4], stat=np.mean)["p"] == approx(st.permutation_test([1, 2], [3, 4]))
    r = st.permutation_distribution(range(10), range(10, 20), n_perm=99)
    assert not r["exact"] and r["obs"] == -10 and r["p"] == approx(0.01)


def test_statistics_jackknife():
    r = st.jackknife([1, 2, 3, 4], np.mean)
    assert r["loo"] == approx([3, 8 / 3, 7 / 3, 2]) and r["se"] == approx(0.64549722) and r["bias"] == approx(0)
    assert r["se"] == approx(math.sqrt(st.variance([1, 2, 3, 4]) / 4))
    r = st.jackknife([1, 2, 3, 4])
    assert list(r["loo"]) == [3, 3, 2, 2] and r["se"] == approx(0.8660254) and r["bias"] == approx(0)
    assert st.jackknife([1, 2, 2, 4])["se"] == 0
    assert st.jackknife([5.3] * 9 + [1.0, 9.0])["se"] == 0          # identical loo values: exactly 0, not 1e-15


def test_statistics_lognormal_median_interval():
    e = math.e
    r = st.lognormal_median_interval([1, e ** 2, e ** 4])
    assert (r["est"], r["se"], r["lo"], r["hi"]) == approx((7.3890561, 8.53214706, -9.33364484, 24.11175704))
    r = st.lognormal_median_interval([e, e], [1, 1])
    assert r["est"] == approx(1.71828183) and r["se"] == approx(0) and r["lo"] == approx(r["hi"])


# ── statistics: maximum likelihood in practice (02.08.01) ───────────────────────────────────────────────────────────
def test_statistics_poisson_loglik():
    assert st.poisson_loglik(2, [1, 3]) == approx(-3.01917075)
    assert np.isnan(st.poisson_loglik(-1, [1, 3])) and st.poisson_loglik(0, [1, 3]) == -np.inf
    assert st.poisson_loglik(0, [0, 0]) == 0
    grid = st.poisson_loglik(np.array([1.0, 2.0, 3.0]), [1, 3])
    assert grid[1] == approx(-3.01917075) and grid.argmax() == 1          # peaks at the mean, 2


def test_statistics_mle_poisson():
    assert st.mle_poisson([1, 3]) == {"lam": 2, "se": 1, "m": 2}
    r = st.mle_poisson([2, 4, 6])
    assert r["lam"] == 4 and r["se"] == approx(1.15470054)


def test_statistics_newton_mle():
    r = st.newton_mle(lambda t: -(t - 3) ** 2, 0.0)
    assert r["converged"] and r["path"][:2] == approx([0, 3]) and r["theta"] == approx(3) and r["se"] == approx(0.70710678)
    k = [1, 3]                                                             # Poisson: the formula's answer and se
    r = st.newton_mle(lambda lam: st.poisson_loglik(lam, k), 1.0)
    assert r["converged"] and r["theta"] == approx(2, abs=1e-8) and r["se"] == approx(1, rel=1e-5)
    r = st.newton_mle(lambda lam: st.poisson_loglik(lam, k), 5.0)          # start beyond 2λ̂: the step leaves λ > 0
    assert not r["converged"] and r["path"][1] < 0


def test_statistics_logistic_overlap():
    assert st.logistic_overlap([0, 1, 2, 3], [0, 0, 1, 1]) is False
    assert st.logistic_overlap([0, 2, 1, 3], [0, 0, 1, 1]) is True
    assert st.logistic_overlap([0, 1], [0, 0]) is False
    assert st.logistic_overlap([3, 2, 1, 0], [0, 0, 1, 1]) is False        # separated the other way


def test_statistics_logistic_newton():
    x, y = [0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 0, 1, 1, 1]
    r = st.logistic_newton(x, y)
    assert r["converged"] and r["beta"] == approx([-LN3, 2 * LN3])
    assert r["cov"] == approx(np.array([[4 / 3, -4 / 3], [-4 / 3, 8 / 3]])) and r["se"] == approx([1.15470054, 1.63299316])
    assert r["beta"] == approx(cl.logistic_fit(x, y), abs=1e-6)           # the gradient-descent fit agrees
    assert not st.logistic_newton([0, 1, 2, 3], [0, 0, 1, 1])["converged"]  # separated: no finite maximum


def test_statistics_logistic_risk_interval():
    p, lo, hi = st.logistic_risk_interval(1, [-LN3, 2 * LN3], [[4 / 3, -4 / 3], [-4 / 3, 8 / 3]])
    assert (p, lo, hi) == approx((0.75, 0.23783984, 0.9664886))
    p, lo, hi = st.logistic_risk_interval(np.array([0.0, 1.0]), [-LN3, 2 * LN3], np.zeros((2, 2)))
    assert p == approx([0.25, 0.75]) and lo == approx(p) and hi == approx(p)


def test_statistics_best_gaussian():
    assert st.best_gaussian([0.5, 0.5], [0, 2], [1, 1]) == approx((1, 1.41421356))
    assert st.best_gaussian([0.85, 0.15], [0, 1.6], [1, 1]) == approx((0.24, 1.1516944))
    rng = np.random.default_rng(0)                                         # the Normal MLE on mixture draws lands there
    z = rng.normal(0, 1, 400_000) + 1.6 * (rng.random(400_000) < 0.15)
    assert (z.mean(), z.std()) == approx((0.24, 1.1516944), abs=0.01)


def test_statistics_gaussian_mixture():
    pdf, sf = st.gaussian_mixture(0, [0.5, 0.5], [0, 2], [1, 1])
    assert sf == approx(0.73862493) and pdf == approx(0.22646663)
    pdf, sf = st.gaussian_mixture(np.array([-50.0, 50.0]), [1.0], [0], [1])
    assert sf == approx([1, 0]) and pdf == approx([0, 0])


def test_statistics_normal_posterior():
    r = st.normal_posterior(-0.5, 0.5, 0, 0.5)
    assert (r["weight"], r["mean"], r["sd"]) == approx((0.5, -0.25, 0.35355339))
    assert (r["lo"], r["hi"], r["p_below"]) == approx((-0.94295191, 0.44295191, 0.76024994))
    f = st.normal_posterior(-0.5, 0.5)                                     # flat prior: the Wald interval
    assert (f["mean"], f["sd"], f["lo"], f["hi"], f["p_below"], f["weight"]) == approx((-0.5, 0.5, -1.47998199, 0.47998199, 0.84134475, 1))
    r = st.normal_posterior(0.1, 0.4, -0.3, 0.2)
    assert (r["weight"], r["mean"], r["sd"], r["p_below"]) == approx((0.2, -0.22, 0.17888544, 0.89062100))
    v = st.normal_posterior(np.array([-0.5, 0.1]), np.array([0.5, 0.4]), np.array([0, -0.3]), np.array([0.5, 0.2]))
    assert v["mean"] == approx([-0.25, -0.22]) and v["weight"] == approx([0.5, 0.2])
    c = st.clt_interval([1, 2, 3], [4, 5, 6])                              # flat prior = the z interval on the same data
    f = st.normal_posterior(c["est"], c["se"])
    assert (f["lo"], f["hi"]) == approx((c["lo"], c["hi"]))


def test_statistics_prior_patients():
    assert st.prior_patients(0.5, 1.0) == approx(16) and st.prior_patients(1.0, 1.0) == approx(4)
    n0 = st.prior_patients(0.3, 0.9)                                       # weight on n patients is n/(n + n0)
    se = np.sqrt(4 * 0.9 ** 2 / 50)
    assert st.normal_posterior(0, se, 0, 0.3)["weight"] == approx(50 / (50 + n0))


def test_statistics_d_interval():
    r = st.d_interval(0.5, 50, 50)
    assert (r["d"], r["se"], r["lo"], r["hi"]) == approx((0.5, 0.20310096, 0.10192943, 0.89807057))
    v = st.d_interval(np.array([0.0, 0.5]), 50, 50)                         # at d = 0 only the first term is left
    assert v["se"] == approx([0.2, 0.20310096])
    rng = np.random.default_rng(0)                                         # the formula matches d's spread over many trials
    ds = [st.cohens_d(rng.normal(0.5, 1, 50), rng.normal(0, 1, 50)) for _ in range(4000)]
    assert np.std(ds) == approx(0.2031, abs=0.01)


def test_statistics_nnt():
    r = st.nnt(3, 5, 2, 5)
    assert (r["arr"], r["nnt"], r["lo"], r["hi"]) == approx((0.2, 5, -0.40727263, 0.80727263))
    assert (r["nnt_lo"], r["nnt_hi"]) == approx((1.23873889, -2.45535773)) and r["crosses"]
    r = st.nnt(60, 100, 40, 100)
    assert (r["nnt"], r["nnt_lo"], r["nnt_hi"]) == approx((5, 2.97804920, 15.57396802)) and not r["crosses"]
    v = st.nnt(np.array([60, 3]), np.array([100, 5]), np.array([40, 2]), np.array([100, 5]))
    assert v["nnt_hi"] == approx([15.57396802, -2.45535773]) and v["crosses"].tolist() == [False, True]


def test_statistics_nnt_from_d():
    assert st.nnt_from_d(0.5, 0.5) == approx(5.22295594) and st.nnt_from_d(0.2, 0.5) == approx(12.61675077)
    assert st.nnt_from_d(0.5, 0.2) == approx(6.01257912)
    assert st.nnt_from_d(np.array([0.5, 0.2]), 0.5) == approx([5.22295594, 12.61675077])
    rng = np.random.default_rng(0)                                         # counted on Normal patients, cut at 0
    c, t = rng.normal(0, 1, 400_000), rng.normal(0.5, 1, 400_000)
    assert 1 / ((t > 0).mean() - (c > 0).mean()) == approx(5.22295594, rel=0.02)


def test_statistics_n_two_means():
    assert st.n_two_means(0.5) == 63 and st.n_two_means(0.2) == 393
    assert st.n_two_means(np.array([0.5, 0.2])).tolist() == [63, 393]
    n = st.n_two_means(0.3)                                                # power at that size is just above 0.8
    from scipy.special import ndtr
    assert ndtr(0.3 * math.sqrt(n / 2) - 1.95996398) == approx(0.8, abs=0.003)


def test_statistics_significance_filter():
    r = st.significance_filter(0.5, 0.25)
    assert (r["power"], r["mean_published"], r["exaggeration"]) == approx((0.51596779, 0.69314320, 1.38628640))
    r0 = st.significance_filter(0, 1)
    assert (r0["power"], r0["mean_published"]) == approx((0.025, 2.33780279))
    rng = np.random.default_rng(0)                                         # Monte Carlo: truncate N(0.5, 0.25²) at 1.96 × 0.25
    x = rng.normal(0.5, 0.25, 400_000)
    kept = x[x / 0.25 > 1.95996398]
    assert (len(kept) / len(x), kept.mean()) == approx((0.51596779, 0.69314320), abs=0.003)


def test_statistics_inverse_variance_pool():
    r = st.inverse_variance_pool([1, 3], [1, 1])
    assert (r["est"], r["se"]) == approx((2, 0.70710678))
    r = st.inverse_variance_pool([0, 3], [1, 2])
    assert (r["est"], r["se"], r["lo"], r["hi"]) == approx((0.6, 0.89442719, -1.15304508, 2.35304508))


def test_statistics_box_m():
    r = st.box_m([0, 2, 3, 5, 7], [0, 0, 1, 1, 1])
    assert (r["M"], r["c"], r["chi2"], r["df"], r["p"]) == approx((0.14618251, 0.38888889, 0.08933376, 1, 0.76502586))


def test_statistics_inverse_cov_inflation():
    assert st.inverse_cov_inflation(305, 13) == approx(1.04827586) and st.inverse_cov_inflation(1695, 13) == approx(1.00833333)
    assert st.inverse_cov_inflation(10, 2) == approx(1.5) and st.inverse_cov_inflation(15, 13) == math.inf
    S = np.array([[2.0, 0.5], [0.5, 1.0]]); rng = np.random.default_rng(0)                # the mean of S⁻¹ over many samples of 10
    M = np.mean([np.linalg.inv(np.cov(rng.multivariate_normal([0, 0], S, 10).T)) for _ in range(40_000)], 0)
    assert M == approx(1.5 * np.linalg.inv(S), rel=0.03)


# ── pipelines ───────────────────────────────────────────────────────────────────────────────────────────────────────
import pandas as pd  # noqa: E402

from shared.methods import pipelines as pl  # noqa: E402


def _pl_vitals(n_hours=24, **vals):
    """A one-patient vitals table in load_vitals' columns, every vital constant unless given as a list."""
    base = {"hr": 80.0, "rr": 16.0, "spo2": 96.5, "sbp": 120.0, "temp": 37.0}
    base.update(vals)
    return pd.DataFrame({"patient_id": 0, "hour": np.arange(n_hours),
                         **{k: (v if isinstance(v, list) else [v] * n_hours) for k, v in base.items()}})


def _pl_line(raw, code):
    return raw[raw["code"] == code].iloc[0]


def test_pipelines_raw_feed():
    raw, truth = pl.raw_feed(_pl_vitals(), 0, lost=0, code_127=0, monitors={"B": 1})
    t = _pl_line(raw, "TEMP")
    assert (t["value"], t["unit"], t["taken"], t["patient_id"]) == ("98.60", "[degF]", "2024-03-01 00:00", "P0000")
    assert len(raw) == 24 * 5 and len(truth) == 24 and truth["temp"].iloc[0] == 37.0 and (truth["monitor"] == "B").all()
    raw, _ = pl.raw_feed(_pl_vitals(), 0, lost=0, code_127=0, monitors={"C": 1})
    assert (_pl_line(raw, "SPO2")["value"], _pl_line(raw, "SPO2")["unit"]) == ("0.965", "ratio")
    raw, _ = pl.raw_feed(_pl_vitals(), 0, lost=0, code_127=0, monitors={"C": 1}, mislabel_from=0)
    assert (_pl_line(raw, "SPO2")["value"], _pl_line(raw, "SPO2")["unit"]) == ("0.965", "%")
    raw, _ = pl.raw_feed(_pl_vitals(), 0, lost=0, code_127=1, monitors={"C": 1})
    s = raw[raw["code"] == "SPO2"]
    assert (s["value"] == "127").all() and (s["unit"] == "%").all()
    assert len(pl.raw_feed(_pl_vitals(), 0, lost=1)[0]) == 0
    raw, _ = pl.raw_feed(_pl_vitals(spo2=[np.nan] + [96.5] * 23), 0, lost=0, code_127=0, monitors={"A": 1})
    assert _pl_line(raw, "SPO2")["value"] == ""                                 # a dropout arrives blank
    assert pl.raw_feed(_pl_vitals(48), 1, lost=0)[0]["taken"].iloc[0] == "2024-03-02 00:00"


def test_pipelines_extract():
    raw = pd.DataFrame({"patient_id": ["P0003", "P0003"], "taken": ["2024-03-02 05:00"] * 2, "code": ["TEMP", "SPO2"],
                        "value": ["98.60", ""], "unit": ["[degF]", "%"]})
    t = pl.extract(raw)
    assert len(t) == 1 and (t["patient_id"].iloc[0], t["hour"].iloc[0]) == (3, 29)
    assert t["temp"].iloc[0] == 98.6 and t["temp_unit"].iloc[0] == "[degF]" and np.isnan(t["spo2"].iloc[0])
    assert t[["hr", "rr", "sbp"]].isna().all(axis=None)
    with pytest.raises(ValueError):                                         # two lines for one patient, hour, vital
        pl.extract(pd.concat([raw, raw]))


def _pl_units(temp, tu, spo2, su):
    return pd.DataFrame({"patient_id": range(len(temp)), "hour": 0, "hr": 80.0, "rr": 16.0, "spo2": spo2, "sbp": 120.0,
                         "temp": temp, "temp_unit": tu, "spo2_unit": su})


def test_pipelines_convert_units():
    T = _pl_units([98.6, 98.24, 37.0], ["[degF]", "[degF]", "Cel"], [0.965, 0.95, 96.0], ["ratio", "%", "%"])
    c = pl.convert_units(T)
    assert c["temp"].tolist() == approx([37.0, 36.8, 37.0]) and (c["temp_unit"] == "Cel").all()
    assert c["spo2"].tolist() == approx([96.5, 0.95, 96.0]) and (c["spo2_unit"] == "%").all()
    assert c.equals(pl.convert_units(c))                                    # idempotent
    assert T["temp"].iloc[0] == 98.6                                       # the input is not changed
    with pytest.raises(ValueError):
        pl.convert_units(_pl_units([310.0], ["K"], [96.0], ["%"]))


def test_pipelines_gap_fill():
    T = pd.DataFrame({"patient_id": 0, "hour": [0, 1, 2, 3, 4], "hr": [80.0, np.nan, np.nan, np.nan, 90.0], "rr": 16.0,
                      "spo2": 96.0, "sbp": 120.0, "temp": 37.0, "temp_unit": "Cel", "spo2_unit": "%"})
    out, filled = pl.gap_fill(T, 0, limit=2)
    hr = out["hr"].to_numpy()
    assert len(out) == 24 and hr[:5] == approx([80, 80, 80, np.nan, 90], nan_ok=True)
    assert hr[5:7] == approx([90, 90]) and np.isnan(hr[7:]).all()
    assert filled[:, 0].nonzero()[0].tolist() == [1, 2, 5, 6] and "temp_unit" not in out
    with pytest.raises(ValueError):
        pl.gap_fill(T.assign(temp_unit="[degF]"), 0)


def _pl_table(spo2, pid=None, hour=None):
    n = len(spo2)
    return pd.DataFrame({"patient_id": pid if pid is not None else [0] * n, "hour": hour if hour is not None else range(n),
                         "hr": 80.0, "rr": 16.0, "spo2": spo2, "sbp": 120.0, "temp": 37.0})


def test_pipelines_contract():
    import pandera.pandas as pa
    s = pl.contract()
    s.validate(_pl_table([96.5, np.nan]))
    for bad in (127.0, 0.95):
        with pytest.raises(pa.errors.SchemaError):
            s.validate(_pl_table([96.5, bad]))
    with pytest.raises(pa.errors.SchemaErrors) as e:
        s.validate(_pl_table([96.0, 96.0], hour=[0, 0]), lazy=True)
    assert sorted(e.value.failure_cases["index"].unique().tolist()) == [0, 1]


def test_pipelines_validate():
    T = _pl_table([96.0, 127.0])
    out, log = pl.validate(T, policy="off")
    assert out["spo2"].tolist() == [96.0, 127.0] and len(log) == 1
    assert (log["column"].iloc[0], log["value"].iloc[0], log["hour"].iloc[0]) == ("spo2", 127.0, 1)
    out, _ = pl.validate(T, policy="quarantine")
    assert out["spo2"].tolist() == approx([96.0, np.nan], nan_ok=True) and len(out) == 2
    assert len(pl.validate(T, policy="reject")[0]) == 0
    out, log = pl.validate(_pl_table([96.0, 96.0], hour=[0, 0]), policy="quarantine")   # a key failure refuses the table
    assert len(out) == 0 and len(log) == 4
    out, log = pl.validate(_pl_table([96.0, 97.0]), policy="reject")
    assert len(out) == 2 and log.empty
    wide = T.assign(hour=T["hour"].astype(float))                          # a table-wide failure: hour stored as float
    for pol in ("quarantine", "reject"):
        out, log = pl.validate(wide, policy=pol)
        assert len(out) == 0 and (log["column"] == "hour").any()
    assert log.loc[log["column"] == "hour", ["patient_id", "hour"]].isna().all(axis=None)
    assert len(pl.validate(wide, policy="off")[0]) == 2
    for bad in (_pl_table([96.0, 97.0]).assign(extra=1.0), _pl_table([96.0, 97.0]).assign(hr="80")):
        for pol in ("quarantine", "reject"):
            out, log = pl.validate(bad, policy=pol)
            assert len(out) == 0 and len(log) >= 1


def test_pipelines_etl():
    raw = pd.DataFrame({"patient_id": ["P0003", "P0003"], "taken": ["2024-03-02 05:00"] * 2, "code": ["TEMP", "SPO2"],
                        "value": ["98.60", ""], "unit": ["[degF]", "%"]})
    T, log = pl.etl(raw, 1, steps=2)
    assert T["temp"].iloc[0] == approx(37.0) and T["temp_unit"].iloc[0] == "Cel" and log.empty
    T, _ = pl.etl(raw, 1, steps=3)
    t = T.set_index("hour")["temp"]
    assert len(T) == 24 and t.loc[29:31].tolist() == approx([37.0] * 3) and t.loc[32:].isna().all() and t.loc[:28].isna().all()
    T, log = pl.etl(raw, 1, steps=4)
    assert len(T) == 24 and log.empty


def test_pipelines_etl_days():
    V = _pl_vitals(48)
    T, log, truth = pl.etl_days([pl.raw_feed(V, d, lost=0, code_127=0) for d in range(2)])
    assert len(T) == 48 and T["hour"].tolist() == list(range(48)) and log.empty and len(truth) == 48
    assert T["temp"].to_numpy() == approx(V["temp"].to_numpy())


def test_pipelines_load():
    S = pd.DataFrame({"patient_id": [0], "hour": [0], "hr": [80.0]})
    B = pd.DataFrame({"patient_id": [0, 0], "hour": [0, 1], "hr": [82.0, 85.0]})
    assert pl.load(S, B, "append")["hr"].tolist() == [80, 82, 85]
    assert pl.load(S, B, "insert")["hr"].tolist() == [80, 85]
    assert pl.load(S, B, "upsert")["hr"].tolist() == [82, 85]
    assert len(pl.load(pl.load(S, B, "append"), B, "append")) == 5
    for m in ("insert", "upsert"):
        once = pl.load(S, B, m)
        assert pl.load(once, B, m).equals(once)
    assert pl.load(None, B)["hr"].tolist() == [82, 85]
    with pytest.raises(ValueError):
        pl.load(S, B, "merge")


def test_pipelines_load_corrected_batch():
    first = pd.DataFrame({"patient_id": [0, 1], "hour": [0, 0], "hr": [80.0, 70.0]})
    fewer = pd.DataFrame({"patient_id": [0], "hour": [0], "hr": [82.0]})                 # the correction leaves patient 1 out
    assert pl.load(pl.load(None, first), fewer)["hr"].tolist() == [82, 70]               # upsert: patient 1's row stays
    assert pl.load(None, fewer)["hr"].tolist() == [82]
    S = pd.DataFrame({"patient_id": [0, 2], "hour": [0, 0], "hr": [90.0, 60.0]})
    full = first.assign(hr=[82.0, 71.0])                                                 # the correction keeps every key
    assert pl.load(pl.load(S, first), full).equals(pl.load(S, full))
    for m in ("append", "insert"):
        assert not pl.load(pl.load(S, first, m), full, m).equals(pl.load(S, full, m))


def test_pipelines_digest():
    S = pd.DataFrame({"patient_id": [0, 0, 1], "hour": [0, 1, 0], "hr": [80.0, 81.0, 70.0]})
    d = pl.digest(S)
    assert len(d) == 12 and pl.digest(S.iloc[::-1]) == d
    assert pl.digest(S.assign(hr=[81.0, 81.0, 70.0])) != d
    assert pl.digest(pd.concat([S, S.iloc[:1]])) != d


def test_pipelines_news2():
    T = pd.DataFrame({"patient_id": [0, 1, 2, 3], "hour": 0, "hr": [131, 112, np.nan, 80], "rr": [16, 21, np.nan, 16],
                      "spo2": [96, 94, np.nan, 0.95], "sbp": [120, 105, np.nan, 120], "temp": [37.0, 38.5, np.nan, 37.0]})
    r = pl.news2(T)
    assert r["score"].tolist() == [3, 7, 0, 3] and r["red"].tolist() == [True, False, False, True]
    assert r["flag"].tolist() == [True, True, False, True]


def test_pipelines_agreement():
    truth = pd.DataFrame({"patient_id": [0, 0, 0], "hour": [0, 1, 2], "hr": [80.0, 90.0, 135.0], "rr": 16.0,
                          "spo2": 97.0, "sbp": 120.0, "temp": 37.0})
    a = pl.agreement(truth.assign(hr=[80.0, np.nan, 70.0]), truth)
    assert a["hr"] == approx((1 / 3, 1 / 3, 1 / 3, 65)) and a["rr"] == approx((1, 0, 0, np.nan), nan_ok=True)
    assert (a["sensitivity"], a["specificity"], a["n_flag"]) == (0, 1, 1)
    a = pl.agreement(truth.iloc[:0], truth)                                  # nothing delivered: all blank
    assert a["hr"] == approx((0, 0, 1, np.nan), nan_ok=True) and a["sensitivity"] == 0


# ── features ────────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import features as fe  # noqa: E402

E = math.e


def test_features_box_cox():
    assert fe.box_cox(4, 0.5) == approx(2) and fe.box_cox(3, 1) == approx(2) and fe.box_cox(E, 0) == approx(1)
    assert fe.box_cox(5.0, 1e-7) == approx(math.log(5), abs=1e-6)            # continuous at λ = 0
    with pytest.raises(ValueError):
        fe.box_cox([1, 0], 0.5)


def test_features_box_cox_inverse():
    assert fe.box_cox_inverse(2, 0.5) == approx(4) and fe.box_cox_inverse(1, 0) == approx(E)
    y = np.array([0.5, 7.0, 40.0])
    for lam in (-0.5, 0, 0.5, 1):
        assert fe.box_cox_inverse(fe.box_cox(y, lam), lam) == approx(y)


def test_features_box_cox_profile():
    r = fe.box_cox_profile([1, E, E ** 2], lams=[0, 1])
    assert r["loglik"] == approx([-1.5 * math.log(2 / 3) - 3, -1.5 * math.log(21.86290 / 3)], abs=1e-5)
    assert r["loglik"] == approx([-2.39180, -2.97927], abs=1e-5) and r["lam"] == 0
    rng = np.random.default_rng(0)                                             # log-normal outcome with a slope: λ̂ near 0
    x = rng.normal(size=4000)
    p = fe.box_cox_profile(np.exp(1 + 0.5 * x + rng.normal(0, 0.4, 4000)), x[:, None], lams=np.linspace(-1, 1, 201))
    assert abs(p["lam"]) < 0.05 and p["lo"] <= 0 <= p["hi"] and p["lo"] < p["lam"] < p["hi"]


def test_features_fit_scale():
    m = fe.fit_scale([1, 3, 5], [0, 1, 2], 1)
    assert m["beta"] == approx([0, 2]) and m["resid"] == approx([0, 0, 0], abs=1e-12) and m["sigma"] == approx(0, abs=1e-12)
    assert fe.fit_scale([1, E, E ** 2], [0, 1, 2], 0)["beta"] == approx([0, 1])
    m = fe.fit_scale([1, 2, 2, 5], [0, 0, 1, 1], 1)                            # z = [0, 1, 1, 4]: beta [0.5, 2], RSS 5, n − p = 2
    assert m["beta"] == approx([0.5, 2]) and m["sigma"] == approx(math.sqrt(2.5)) and m["se"] == approx([math.sqrt(1.25), math.sqrt(2.5)])


def test_features_exceedance():
    m = {"beta": np.array([0.0, 1.0]), "sigma": 1.0, "lam": 0}
    p = fe.exceedance(m, [[math.log(21)], [math.log(21) - 1.2815516]], 21)
    assert p == approx([0.5, 0.1], abs=1e-6)


def test_features_interaction():
    assert fe.interaction([1, 3], [2, 6], centre=False) == approx([2, 18])
    assert fe.interaction([1, 3], [2, 6]) == approx([2, 2])
    assert fe.interaction([1, 3], [2, 6], centre=(0, 0)) == approx([2, 18])


def test_features_polynomial():
    assert fe.polynomial([0, 2], 2) == approx(np.array([[-1, 1], [1, 1]]))
    assert fe.polynomial([3], 3, centre=1, scale=2) == approx(np.array([[1, 1, 1]]))
    assert fe.polynomial(np.arange(10.0), 10).shape == (10, 10)


def test_features_refer_threshold():
    assert fe.refer_threshold(9, 1) == approx(0.1) and fe.refer_threshold(1, 1) == approx(0.5)


def test_features_expected_cost():
    assert fe.expected_cost([0.05, 0.5], [0, 1], 9, 1) == approx(0.475)
    p = np.linspace(0, 1, 101)                                                 # the threshold rule is never beaten
    best = fe.expected_cost(p, p >= fe.refer_threshold(9, 1), 9, 1)
    for c in (0.05, 0.2, 0.5):
        assert fe.expected_cost(p, p >= c, 9, 1) >= best


def test_features_smearing_factor():
    assert fe.smearing_factor([0, math.log(3)]) == approx(2)
    e = np.random.default_rng(1).normal(0, 0.45, 200000)
    assert fe.smearing_factor(e) == approx(math.exp(0.45 ** 2 / 2), rel=2e-3)


# ── scaling ─────────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import scaling as sg  # noqa: E402


class _FirstColumn:
    """A stand-in model whose score for a patient is its first (scaled) column."""
    def fit(self, X, y):
        return self

    def decision_function(self, X):
        return np.asarray(X, float)[:, 0]


def test_scaling_fit_scaler():
    X = [1.0, 2.0, 3.0, 10.0]
    c, s = sg.fit_scaler(X, "standard")
    assert c.tolist() == [4] and s == approx([math.sqrt(12.5)])
    assert [v.tolist() for v in sg.fit_scaler(X, "minmax")] == [[1], [9]]
    c, s = sg.fit_scaler(X, "robust")
    assert c == approx([2.5]) and s == approx([3.0])
    assert sg.fit_scaler([[5.0], [5.0]], "standard")[1].tolist() == [1]
    with pytest.raises(ValueError):
        sg.fit_scaler(X, "zscore")
    Z = np.random.default_rng(0).normal(size=(50, 3))                          # location-scale equivariance
    for kind in sg.KINDS:
        assert sg.transform(Z * 7 + 3, *sg.fit_scaler(Z * 7 + 3, kind)) == approx(sg.transform(Z, *sg.fit_scaler(Z, kind)))


def test_scaling_transform():
    assert sg.transform([[10.0]], [4.0], [3.0]).tolist() == [[2]]
    assert sg.transform([[1.0, 10.0]], [1.0, 0.0], [1.0, 5.0]).tolist() == [[0, 2]]


def test_scaling_neighbour_share():
    A, q = [[0.0, 0.0], [3.0, 0.0], [0.0, 1.0]], [[1.0, 0.0]]
    assert sg.neighbour_share(A, q, 1) == approx([1, 0])
    assert sg.neighbour_share(A, q, 2) == approx([2 / 3, 1 / 3])
    R = np.random.default_rng(1).normal(size=(300, 2)) * [10, 1]               # all neighbours: the variance share
    assert sg.neighbour_share(R, R, 300, chunk=64) == approx(R.var(0) / R.var(0).sum(), rel=1e-9)


def test_scaling_fit_and_score():
    assert sg.fit_and_score(_FirstColumn, [[0.0], [2.0]], [0, 1], [[4.0]]) == approx([3])
    assert sg.fit_and_score(_FirstColumn, [[0.0], [2.0]], [0, 1], [[4.0]], "minmax") == approx([2])
    assert sg.fit_and_score(_FirstColumn, [[0.0], [2.0]], [0, 1], [[4.0]], None) == approx([4])


def test_scaling_oof_scores():
    X, y = [0.0, 2.0, 4.0, 10.0], [0, 0, 1, 1]
    folds = [(np.array([0, 1]), np.array([2, 3])), (np.array([2, 3]), np.array([0, 1]))]
    assert sg.oof_scores(_FirstColumn, X, y, folds) == approx([-7 / 3, -5 / 3, 3, 9])
    assert sg.oof_scores(_FirstColumn, X, y, folds, leaky=True) == approx(np.array([-4, -2, 0, 6]) / math.sqrt(14))
    with pytest.raises(ValueError):
        sg.oof_scores(_FirstColumn, X, y, folds[:1])
    assert sg.oof_scores(_FirstColumn, X, y, folds, leaky="centre") == approx([-4 / 3, -2 / 3, 0, 6])
    assert sg.oof_scores(_FirstColumn, X, y, folds, leaky="spread") == approx(np.array([-7, -5, 3, 9]) / math.sqrt(14))
    with pytest.raises(ValueError):
        sg.oof_scores(_FirstColumn, X, y, folds, leaky="both")


def test_scaling_oof_scores_leaked_centre_is_invisible_to_distances():
    """Nearest neighbours and a fixed-width RBF kernel read only x − x': a leaked centre changes no score, and the
    leaked spread alone is the whole leak."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    rng = np.random.default_rng(0)
    y = np.arange(60) % 3 == 0
    X = rng.normal(size=(60, 4)) * [1, 10, 0.1, 3] + y[:, None]
    folds = [(np.flatnonzero(np.arange(60) % 5 != j), np.flatnonzero(np.arange(60) % 5 == j)) for j in range(5)]
    for make in (lambda: KNeighborsClassifier(5), lambda: SVC(gamma=0.25)):
        s = {leaky: sg.oof_scores(make, X, y.astype(int), folds, leaky=leaky) for leaky in (False, "centre", "spread", True)}
        assert s["centre"] == approx(s[False], abs=1e-9) and s["spread"] == approx(s[True], abs=1e-9)
        assert np.abs(s[True] - s[False]).max() > 1e-3


# ── encoding ────────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import encoding as enc  # noqa: E402


def test_encoding_levels():
    assert enc.levels(["b", "a", "c", "a"]) == ["a", "b", "c"]
    assert enc.levels([3, 1, 3]) == ["1", "3"]


def test_encoding_one_hot():
    assert enc.one_hot(["a", "b", "a", "c"]).tolist() == [[0, 0], [1, 0], [0, 0], [0, 1]]
    assert enc.one_hot(["a", "b", "a", "c"], drop_first=False).tolist() == [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]
    assert enc.one_hot(["z"], ["a", "b"]).tolist() == [[0]]


def test_encoding_ordinal_codes():
    assert enc.ordinal_codes(["b", "a", "c"]).tolist() == [1, 0, 2]
    assert enc.ordinal_codes(["c", "q"], ["a", "b", "c"]).tolist() == [2, -1]


def test_encoding_frequency_encode():
    assert enc.frequency_encode(["a", "b", "a", "c"]) == approx([0.5, 0.25, 0.5, 0.25])
    assert enc.frequency_encode(["a", "b", "a", "c"], ["c", "z"]) == approx([0.25, 0])


def test_encoding_target_map():
    x, y = ["a", "a", "b", "b", "b", "c"], [1, 0, 1, 1, 0, 1]
    mp, p = enc.target_map(x, y)
    assert p == approx(4 / 6) and mp == approx({"a": 0.5, "b": 4 / 6, "c": 1.0})
    mp, _ = enc.target_map(x, y, m=2)
    assert mp == approx({"a": 0.5833333, "b": 0.6666667, "c": 0.7777778}, rel=1e-6)


def test_encoding_target_encode():
    x, y = ["a", "a", "b", "b", "b", "c"], [1, 0, 1, 1, 0, 1]
    assert enc.target_encode(x, y) == approx([0.5, 0.5, 4 / 6, 4 / 6, 4 / 6, 1])
    assert enc.target_encode(x, y, ["c", "z"]) == approx([1, 4 / 6])
    r = np.random.default_rng(0)                                                    # a level with no effect, in-sample
    X, Y = r.integers(0, 400, 5000), r.binomial(1, 0.45, 5000)
    assert np.corrcoef(enc.target_encode(X, Y), Y)[0, 1] > 0.2                       # ≈ √(399/5000) = 0.28: the leak
    assert abs(np.corrcoef(enc.oof_target_encode(X, Y, ev.kfold_indices(5000, 5, seed=0)), Y)[0, 1]) < 0.05


def test_encoding_loo_target_encode():
    assert enc.loo_target_encode(["a", "a", "b", "b", "b", "c"], [1, 0, 1, 1, 0, 1]) == approx([0, 1, 0.5, 0.5, 1, 0.6])


def test_encoding_oof_target_encode():
    folds = [(np.array([0, 2]), np.array([1, 3])), (np.array([1, 3]), np.array([0, 2]))]
    assert enc.oof_target_encode(["a", "a", "b", "b"], [1, 0, 1, 1], folds) == approx([0, 1, 1, 1])
    with pytest.raises(ValueError):
        enc.oof_target_encode(["a", "a", "b", "b"], [1, 0, 1, 1], folds[:1])


def test_encoding_ordered_target_encode():
    x, y = ["a", "b", "a", "a", "b"], [1, 0, 0, 1, 1]
    assert enc.ordered_target_encode(x, y, order=np.arange(5), m=1) == approx([0.6, 0.6, 0.8, 1.6 / 3, 0.3])
    assert enc.ordered_target_encode(x, y, order=[4, 3, 2, 1, 0], m=1) == approx([1.6 / 3, 0.8, 0.8, 0.6, 0.6])
    assert enc.ordered_target_encode(x, y, order=np.arange(5), m=0) == approx([0.6, 0.6, 1, 0.5, 0])   # first in level → p̄
    r = np.random.default_rng(0)                                                    # a level with no effect: no leak
    X, Y = r.integers(0, 400, 5000), r.binomial(1, 0.45, 5000)
    assert abs(np.corrcoef(enc.ordered_target_encode(X, Y, seed=1), Y)[0, 1]) < 0.05

def test_encoding_encode_table():
    fit = {"d": np.array(["a", "a", "b", "b"]), "g": np.array(["x", "y", "x", "y"])}
    folds = [(np.array([0, 2]), np.array([1, 3])), (np.array([1, 3]), np.array([0, 2]))]
    A = enc.encode_table({"d": "onehot", "g": "target"}, fit, [1, 0, 1, 1], folds=folds)
    assert A.tolist() == [[0, 0.5], [0, 1], [1, 0.5], [1, 1]]
    B = enc.encode_table({"d": "onehot", "g": "target"}, fit, [1, 0, 1, 1], {"d": np.array(["b", "c"]), "g": np.array(["x", "z"])})
    assert B == approx(np.array([[1, 1], [0, 0.75]]))
    assert enc.encode_table({"d": "target-insample"}, fit, [1, 0, 1, 1])[:, 0] == approx([0.5, 0.5, 1, 1])
    assert enc.encode_table({"d": "code", "g": "frequency"}, fit, [1, 0, 1, 1]).tolist() == [[0, 0.5], [0, 0.5], [1, 0.5], [1, 0.5]]
    with pytest.raises(ValueError):
        enc.encode_table({"d": "target"}, fit, [1, 0, 1, 1])
    with pytest.raises(ValueError):
        enc.encode_table({"d": "hash"}, fit, [1, 0, 1, 1])


def test_encoding_level_uplift():
    import pandas as pd
    T = pd.DataFrame({"d": ["a", "b", "c"], "z": [1.0, 2.0, 3.0]})
    risk = lambda t: 0.2 + 0.1 * (t["d"] == "b").to_numpy()                       # noqa: E731
    assert enc.level_uplift(risk, T, "d", "b") == approx(0.1)
    assert enc.level_uplift(risk, T, "d", "a") == approx(-0.05)


# ── splitting ───────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import splitting as spl  # noqa: E402


class _ByFirst:
    """A stand-in classifier whose probability for a row is its first column."""
    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        x = np.asarray(X, float)[:, 0]
        return np.column_stack([1 - x, x])


def _partition(tr, te, n):
    return len(np.intersect1d(tr, te)) == 0 and sorted(np.concatenate([tr, te]).tolist()) == list(range(n))


def test_splitting_random_split():
    tr, te = spl.random_split(10, 0.3, seed=0)
    assert len(tr) == 7 and len(te) == 3 and _partition(tr, te, 10)
    assert len(spl.random_split(5, 0.5)[1]) == 3                                   # ⌊2.5 + ½⌋ = 3
    assert spl.random_split(10, 0.3, seed=0)[1].tolist() == te.tolist()            # same seed, same split


def test_splitting_stratified_split():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    tr, te = spl.stratified_split(y, 0.3, seed=0)
    assert _partition(tr, te, 10) and y[te].sum() == 1 and len(te) == 3
    y = np.random.default_rng(1).binomial(1, 0.2, 5000)                            # every split has the same count
    assert len({int(y[spl.stratified_split(y, 0.05, seed=s)[1]].sum()) for s in range(20)}) == 1


def test_splitting_temporal_split():
    tr, te = spl.temporal_split([1, 2, 2, 3, 4, 5, 6, 7, 8, 9], 0.3)
    assert tr.tolist() == list(range(7)) and te.tolist() == [7, 8, 9]
    tr, te = spl.temporal_split([1, 2, 3, 4, 5, 6, 7, 7, 8, 9], 0.3)                # the tie at 7 stays in training
    assert te.tolist() == [8, 9] and _partition(tr, te, 10)
    d = np.array(["2024-01-03", "2024-01-01", "2024-01-02"], dtype="datetime64[D]")
    assert spl.temporal_split(d, 0.34)[1].tolist() == [0]


def test_splitting_group_split():
    g = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    for s in range(10):
        tr, te = spl.group_split(g, 0.4, seed=s)
        assert len(te) == 4 and _partition(tr, te, 10) and not set(g[tr]) & set(g[te])
    g = np.random.default_rng(2).integers(0, 300, 1000)
    tr, te = spl.group_split(g, 0.2, seed=0)
    assert 200 <= len(te) < 200 + np.bincount(g).max() and spl.shared_groups(g, tr, te) == 0


def test_splitting_shared_groups():
    assert spl.shared_groups(["a", "a", "b", "c"], [0, 2], [1, 3]) == 0.5
    assert spl.shared_groups(["a", "a", "b", "b"], [0, 1], [2, 3]) == 0.0


def test_splitting_level_screen():
    t = spl.level_screen(["m", "m", "m", "h", "h", "h", "h", "h", "h"], [0, 0, 0, 1, 1, 1, 1, 1, 1])
    assert t.loc["m", "n"] == 3 and t.loc["m", "events"] == 0 and t.loc["m", "rate"] == 0
    assert t.loc["m", "chance"] == approx((1 / 3) ** 3) and t.loc["h", "chance"] == approx((2 / 3) ** 6)
    assert t.index.tolist() == ["m", "h"]                                           # sorted by chance
    assert spl.level_screen(["a", "a", "b", "b"], [1, 0, 1, 0]).chance.tolist() == [1.0, 1.0]


def test_splitting_adversarial_auc():
    assert spl.adversarial_auc(_ByFirst, [[0], [1], [0], [1]], [0, 1, 0, 1], k=2) == 1.0
    assert spl.adversarial_auc(_ByFirst, [[0], [0], [0], [0]], [0, 1, 0, 1], k=2) == 0.5


# ── evaluation: precision–recall (03.06.01) ─────────────────────────────────────────────────────────────────────────
def test_evaluation_pr_points():
    r, p, t = ev.pr_points([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert t.tolist() == [0.8, 0.4, 0.35, 0.1]
    assert r.tolist() == [0.5, 0.5, 1, 1] and p == approx([1, 0.5, 2 / 3, 0.5])
    r, p, t = ev.pr_points([1, 0, 1], [0.5, 0.5, 0.2])               # a tie counts once, both rows together
    assert t.tolist() == [0.5, 0.2] and r.tolist() == [0.5, 1] and p == approx([0.5, 2 / 3])


def test_evaluation_average_precision():
    from sklearn.metrics import average_precision_score
    assert ev.average_precision([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == approx(0.8333333)
    rng = np.random.default_rng(0)
    y, s = rng.random(2000) < 0.05, np.round(rng.normal(size=2000), 1)   # rare positives and heavy ties
    assert ev.average_precision(y, s + y) == approx(average_precision_score(y, s + y))


# ── imbalance (03.06.01) ────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import imbalance as imb  # noqa: E402


def test_imbalance_class_weights():
    w = imb.class_weights([1, 0, 0, 0])
    assert w == approx([2, 2 / 3, 2 / 3, 2 / 3]) and w[:1].sum() == approx(w[1:].sum())
    with pytest.raises(ValueError):
        imb.class_weights([0, 0])


def test_imbalance_undersample():
    i = imb.undersample([1, 0, 0, 1, 0], seed=0)
    assert len(i) == 4 and {0, 3} <= set(i.tolist()) and set(i.tolist()) <= {0, 1, 2, 3, 4} and list(i) == sorted(i)
    assert np.asarray([1, 0, 0, 1, 0])[i].sum() == 2


def test_imbalance_smote():
    X = np.array([[0, 0], [2, 0], [10, 0]], float)                     # the docstring's three rare patients, k = 1
    S, pairs, u = imb.smote(X, [1, 1, 1], k=1, n_new=300, seed=0)
    assert S.shape == (300, 2) and ((u >= 0) & (u < 1)).all()
    assert {tuple(p) for p in pairs.tolist()} == {(0, 1), (1, 0), (2, 1)}
    assert S == approx(X[pairs[:, 0]] + u[:, None] * (X[pairs[:, 1]] - X[pairs[:, 0]]))
    X2, y2 = np.vstack([X[:1], [[5, 5]], X[1:], [[6, 6]], [[7, 7]], [[8, 8]]]), np.array([1, 0, 1, 1, 0, 0, 0])
    S2, pairs2, _ = imb.smote(X2, y2, k=1, seed=0)                     # pairs index X2's rows; default n₀ − n₁ = 1
    assert S2.shape == (1, 2) and set(pairs2.ravel().tolist()) <= {0, 2, 3}
    assert imb.smote(X, [1, 1, 1], k=1)[0].shape == (0, 2)            # no common patients: nothing to balance


def test_imbalance_prior_shift():
    assert imb.prior_shift(0.5, 0.5, 0.02) == approx(0.02)
    assert imb.prior_shift(0.8, 0.5, 0.1) == approx(0.30769, abs=1e-5)
    p = np.array([0.1, 0.5, 0.9])
    assert imb.prior_shift(imb.prior_shift(p, 0.5, 0.02), 0.02, 0.5) == approx(p)


# ── eda (03.07.01) ──────────────────────────────────────────────────────────────────────────────────────────────────
import pandas as pd  # noqa: E402

from shared.methods import eda  # noqa: E402


def test_eda_deidentify():
    df = pd.DataFrame({"a": [1], "b": [2], "y": [0]})
    X, key = eda.deidentify(df, hide=("y",))
    assert list(X.columns) == ["c01", "c02"] and "y" not in key.values() and set(key.values()) == {"a", "b"}
    assert all(X[c].tolist() == df[key[c]].tolist() for c in X)
    assert eda.deidentify(df, hide=("y",))[1] == key                                 # same seed, same key


def test_eda_column_kinds():
    k = eda.column_kinds(pd.DataFrame({"s": ["F", "M", "F"], "b": [0, 1, 1], "w": [1.0, 3.0, 7.0], "d": [0.5, 2.0, 3.0]}))
    assert k.kind.tolist() == ["text", "binary", "whole", "decimal"]
    assert k.loc["w", "min"] == 1 and k.loc["w", "max"] == 7 and k.loc["w", "distinct"] == 3 and k.blanks.sum() == 0


def test_eda_oddities():
    x = pd.DataFrame({"a": [1.0] * 98 + [0.0, -30.0], "b": [0.0, 1.0] * 50})
    o = eda.oddities(x, z=4)
    assert list(o["negative"].columns) == ["a"]                                        # b has 2 values: skipped
    assert o["negative"].a.tolist() == [False] * 99 + [True] and o["far"].a.tolist() == [False] * 99 + [True]
    assert 30.68 / math.sqrt(9.5176) == approx(9.94, abs=0.005) and 0.68 / math.sqrt(9.5176) == approx(0.22, abs=0.005)
    assert not eda.oddities(pd.DataFrame({"a": [1.0] * 97 + [0.0, -1.0, -1.0]}), z=4)["negative"].a.any()   # 0.98 < 0.99


def test_eda_humps():
    h = eda.humps([0] * 10 + [1] * 50 + [2] * 20 + [3] * 40 + [4] * 10)
    assert h["peaks"] == [1, 3] and h["dips"] == [2] and h["depth"] == approx([0.5])
    assert eda.humps([0] * 10 + [1] * 50 + [2] * 45 + [3] * 48 + [4] * 10)["peaks"] == [1]
    assert eda.humps(list(range(0, 120)) * 3)["counts"].sum() == 360                 # wide whole column: 3 values a pile


def test_eda_within_group_corr():
    a = np.array([[0, 1], [1, 0], [0, 0], [1, 1]], float)
    X, g = np.vstack([a, a + 10]), [1] * 4 + [2] * 4
    assert eda.within_group_corr(X, g).iloc[0, 1] == approx(0, abs=1e-12)
    assert np.corrcoef(X.T)[0, 1] == approx(200 / 202)


def test_eda_k_criteria():
    t, m = eda.k_criteria([[0], [1], [10], [11]], [2])
    assert t.loc[2, "silhouette"] == approx(0.899749, abs=1e-6) and sorted(np.bincount(m[2].labels_)) == [2, 2]
    rng = np.random.default_rng(0)
    Z = np.vstack([rng.normal(0, 1, (100, 2)), rng.normal(8, 1, (100, 2))])
    t, _ = eda.k_criteria(Z, [2, 3, 4])
    assert t.silhouette.idxmax() == 2 and t.bic.idxmin() == 2


def test_eda_profile():
    ov, al = eda.profile(pd.DataFrame({"a": [0, 0, 0, 0, 1, 2], "b": [1, 2, 3, 4, 5, 6], "c": ["x"] * 6}))
    assert ov == {"rows": 6, "columns": 3, "blank cells": 0, "repeated rows": 0}
    assert sorted(zip(al.column, al.alert)) == [("a", "ZEROS"), ("a ~ b", "HIGH_CORRELATION"), ("b", "UNIQUE"), ("c", "CONSTANT")]
    assert al.set_index("alert").value["HIGH_CORRELATION"] == approx(6.5 / math.sqrt(3.5 * 17.5)) == approx(0.830540, abs=1e-6)
    _, al2 = eda.profile(pd.DataFrame({"u": [1, 2, 3] * 4, "s": ["F"] * 11 + ["M"]}))
    assert sorted(al2.alert) == ["DUPLICATES", "IMBALANCE", "UNIFORM"]                 # 1 − H/ln 2 = 0.5862 > 0.5


# ── clustering (07.01.01) ───────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import clustering as cu  # noqa: E402

_X4 = [[0], [1], [10], [11]]


def test_clustering_dsquared_probs():
    assert cu.dsquared_probs([[0], [1], [10]], [[0]]) == approx([0, 1 / 101, 100 / 101])
    assert cu.dsquared_probs([[0], [1], [10]], [[0]])[1] == approx(0.009901, abs=1e-6)
    with pytest.raises(ValueError):
        cu.dsquared_probs([[0], [0]], [[0]])


def test_clustering_random_init():
    C, idx = cu.random_init([[0], [1], [10]], 3)
    assert sorted(C.ravel().tolist()) == [0, 1, 10] and len(set(idx.tolist())) == 3
    assert cu.random_init([[0], [1], [10]], 3)[1].tolist() == idx.tolist()


def test_clustering_kmeans_pp_init():
    for s in range(20):
        C, _ = cu.kmeans_pp_init([[0], [10]], 2, seed=s)
        assert sorted(C.ravel().tolist()) == [0, 10]
    picks = [cu.kmeans_pp_init([[0], [1], [10]], 2, seed=s)[0].ravel() for s in range(300)]   # D² prefers far rows
    after0 = [p[1] for p in picks if p[0] == 0]
    assert len(after0) > 50 and np.mean(np.array(after0) == 10) > 0.95


def test_clustering_lloyd():
    f = cu.lloyd(_X4, [[0], [1]])
    assert f["labels"].tolist() == [0, 0, 1, 1] and f["n_iter"] == 2 and f["converged"]
    assert f["history"] == approx([181, 21.5556, 1.0], abs=1e-4) and f["inertia"] == approx(1.0)
    assert f["centres"].ravel() == approx([0.5, 10.5])
    from sklearn.cluster import KMeans  # same start, same answer as sklearn
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(m, 1, (60, 3)) for m in (0, 4, 8)])
    C0 = X[[0, 1, 2]]
    sk = KMeans(3, init=C0, n_init=1, algorithm="lloyd", tol=0, max_iter=300).fit(X)
    f = cu.lloyd(X, C0)
    assert f["inertia"] == approx(sk.inertia_, rel=1e-9) and cu.adjusted_rand_index(f["labels"], sk.labels_) == approx(1)
    assert all(a >= b - 1e-9 for a, b in zip(f["history"], f["history"][1:]))           # J never rises


def test_clustering_kmeans():
    f = cu.kmeans(_X4, 2, n_init=4)
    assert f["inertias"] == approx([1.0] * 4) and f["inertia"] == approx(1.0)
    assert sorted(np.bincount(f["labels"]).tolist()) == [2, 2]
    r = cu.kmeans(_X4, 2, init="random", n_init=3)
    assert len(r["inertias"]) == 3 and r["inertia"] == min(r["inertias"])


def test_clustering_silhouette_samples():
    s = cu.silhouette_samples(_X4, [0, 0, 1, 1])
    assert s == approx([0.904762, 0.894737, 0.894737, 0.904762], abs=1e-6) and s.mean() == approx(0.899749, abs=1e-6)
    from sklearn.metrics import silhouette_samples as sks
    rng = np.random.default_rng(2)
    X, lab = rng.normal(size=(250, 4)), rng.integers(0, 3, 250)
    assert cu.silhouette_samples(X, lab, chunk=64) == approx(sks(X, lab), abs=1e-10)
    assert cu.silhouette_samples([[0], [5], [6]], [0, 1, 1])[0] == 0                 # a group of one scores 0


def test_clustering_calinski_harabasz():
    assert cu.calinski_harabasz(_X4, [0, 0, 1, 1]) == approx(200)
    from sklearn.metrics import calinski_harabasz_score
    rng = np.random.default_rng(3)
    X, lab = rng.normal(size=(200, 3)), rng.integers(0, 4, 200)
    assert cu.calinski_harabasz(X, lab) == approx(calinski_harabasz_score(X, lab))


def test_clustering_elbow_k():
    assert cu.elbow_k([1, 2, 3, 4], [100, 20, 10, 5]) == 2


def test_clustering_gap_choose():
    assert cu.gap_choose([1, 2, 3, 4], [0.1, 0.5, 0.45, 0.6], [0.1] * 4) == 2
    assert cu.gap_choose([1, 2, 3], [0.1, 0.5, 0.9], [0.01] * 3) == 3                 # none qualifies: the largest


def test_clustering_gap_statistic():
    X = [[0, 0], [0, 1], [10, 10], [10, 11]]
    t, k = cu.gap_statistic(X, [1, 2, 3], B=20, n_init=3)
    assert t.log_w.tolist() == approx([math.log(201), 0.0, math.log(0.5)]) and t.log_w[1] == approx(5.3033, abs=1e-4)
    assert k == 2


def test_clustering_adjusted_rand_index():
    assert cu.adjusted_rand_index([0, 0, 1, 1], [0, 1, 0, 1]) == approx(-0.5)
    assert cu.adjusted_rand_index([0, 0, 1, 1], ["b", "b", "a", "a"]) == approx(1)
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(4)
    a, b = rng.integers(0, 4, 500), rng.integers(0, 5, 500)
    assert cu.adjusted_rand_index(a, b) == approx(adjusted_rand_score(a, b))


def test_clustering_split_gain():
    assert cu.split_gain(_X4, [True, True, False, False]) == approx(100)
    X = np.asarray(_X4, float)
    assert ((X - X.mean()) ** 2).sum() - cu.lloyd(X, [[0], [10]])["inertia"] == approx(100)


def test_clustering_within_ss():
    assert cu.within_ss(_X4, [0, 0, 1, 1]) == approx(1.0) and cu.within_ss(_X4, [0, 0, 0, 0]) == approx(101)
    f = cu.lloyd(_X4, [[0], [10]])
    assert cu.within_ss(_X4, f["labels"]) == approx(f["inertia"])


# ── hierarchical (07.02.01) ─────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import hierarchical as hc  # noqa: E402

_X4H = [[0], [1], [3], [7]]


def _scipy_check(method, n=120, seed=5):
    from scipy.cluster.hierarchy import linkage
    X = np.random.default_rng(seed).normal(size=(n, 3))
    return X, hc.agglomerate(X, method), linkage(X, method)


def test_hierarchical_lance_williams():
    got = [float(hc.lance_williams(3, 2, 1, 1, 1, 1, m)) for m in hc.METHODS]
    assert got == approx([2, 3, 2.5, math.sqrt(25 / 3)]) and got[3] == approx(2.886751, abs=1e-6)


def test_hierarchical_agglomerate():
    want = {"single": [1, 2, 4], "complete": [1, 3, 7], "average": [1, 2.5, 5.666667], "ward": [1, 2.886751, 6.940221]}
    for m, h in want.items():
        assert hc.agglomerate(_X4H, m)[:, 2] == approx(h, abs=1e-6)
    for m in hc.METHODS:                                                               # the same tree as SciPy's
        _, Z, Zs = _scipy_check(m)
        assert np.allclose(Z, Zs)
    assert hc.agglomerate([[0], [4]], "ward", sizes=[2, 1])[0, 2] == approx(hc.agglomerate([[0], [0], [4]], "ward")[1, 2])
    with pytest.raises(ValueError):
        hc.agglomerate(_X4H, "average", sizes=[1, 1, 1, 1])


def test_hierarchical_cophenetic_matrix():
    C = hc.cophenetic_matrix(hc.agglomerate(_X4H, "single"))
    assert C[0, 1] == 1 and C[0, 2] == C[1, 2] == 2 and (C[3, :3] == 4).all() and (C == C.T).all()
    from scipy.cluster.hierarchy import cophenet
    from scipy.spatial.distance import squareform
    for m in hc.METHODS:
        _, Z, Zs = _scipy_check(m)
        assert squareform(hc.cophenetic_matrix(Z), checks=False) == approx(cophenet(Zs))


def test_hierarchical_cophenetic_correlation():
    assert hc.cophenetic_correlation(_X4H, hc.agglomerate(_X4H, "single")) == approx(0.898519, abs=1e-6)
    from scipy.cluster.hierarchy import cophenet
    from scipy.spatial.distance import pdist
    X, Z, Zs = _scipy_check("average")
    assert hc.cophenetic_correlation(X, Z) == approx(cophenet(Zs, pdist(X))[0])


def test_hierarchical_cut_k():
    Z = hc.agglomerate(_X4H, "single")
    assert hc.cut_k(Z, 2).tolist() == [0, 0, 0, 1] and hc.cut_k(Z, 3).tolist() == [0, 0, 1, 2]
    from scipy.cluster.hierarchy import fcluster
    _, Z, Zs = _scipy_check("ward")
    assert cu.adjusted_rand_index(hc.cut_k(Z, 6), fcluster(Zs, 6, "maxclust")) == approx(1)


def test_hierarchical_cut_height():
    Z = hc.agglomerate(_X4H, "single")
    assert hc.cut_height(Z, 1.5).tolist() == [0, 0, 1, 2] and hc.cut_height(Z, 3).tolist() == [0, 0, 0, 1]


def test_hierarchical_jump_cut():
    k, h, jumps = hc.jump_cut(hc.agglomerate(_X4H, "single"), 3)
    assert (k, h) == (2, 3.0) and jumps.tolist() == [2, 1]


def test_hierarchical_inconsistency():
    R = hc.inconsistency(hc.agglomerate(_X4H, "single"), 2)
    assert R[2] == approx([3, 1.414214, 2, 0.707107], abs=1e-6) and R[0] == approx([1, 0, 1, 0])
    from scipy.cluster.hierarchy import inconsistent
    _, Z, Zs = _scipy_check("complete")
    assert np.allclose(hc.inconsistency(Z, 3), inconsistent(Zs, 3), atol=1e-7)


def test_hierarchical_cut_inconsistent():
    Z = hc.agglomerate(_X4H, "single")
    assert hc.cut_inconsistent(Z, 0.8).tolist() == [0, 0, 0, 0] and hc.cut_inconsistent(Z, 0.5).tolist() == [0, 0, 1, 2]
    from scipy.cluster.hierarchy import fcluster
    _, Z, Zs = _scipy_check("average")
    assert cu.adjusted_rand_index(hc.cut_inconsistent(Z, 1.0), fcluster(Zs, 1.0, "inconsistent")) == approx(1)


def test_hierarchical_assign_linkage():
    for m in hc.METHODS:
        assert hc.assign_linkage([[6]], [[0], [1], [10]], [0, 0, 1], m).tolist() == [1]
    got = [int(hc.assign_linkage([[5.2]], [[0], [1], [10]], [0, 0, 1], m)[0]) for m in hc.METHODS]
    assert got == [0, 1, 0, 1]   # 4.2 < 4.8; 5.2 > 4.8; 4.7 < 4.8; ⅔·4.7² = 14.73 > ½·4.8² = 11.52


def test_hierarchical_cf_summary():
    N, LS, SS, c, r = hc.cf_summary([[0], [0.2]])
    assert (N, float(LS[0]), SS, float(c[0]), r) == approx((2, 0.2, 0.04, 0.1, 0.1))


def test_hierarchical_birch():
    m = hc.birch([[0], [0.2], [5], [5.2]], 0.5, n_clusters=2)
    assert m["n_sub"] == 2 and m["N"].tolist() == [2, 2] and m["centroids"].ravel() == approx([0.1, 5.1])
    assert m["radius"] == approx([0.1, 0.1]) and m["sub"].tolist() == [0, 0, 1, 1] and m["labels"].tolist() == [0, 0, 1, 1]
    from sklearn.cluster import Birch  # same subclusters as scikit-learn
    X = np.random.default_rng(6).normal(size=(3000, 2)) * 3
    for T in (0.5, 1.5):
        assert hc.birch(X, T)["n_sub"] == len(Birch(threshold=T, n_clusters=None).fit(X).subcluster_centers_)


def test_hierarchical_birch_predict():
    m = hc.birch([[0], [0.2], [5], [5.2]], 0.5, n_clusters=2)
    assert hc.birch_predict(m, [[1], [4]]).tolist() == [0, 1]


# ── density (07.03.01) ──────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import density as dn  # noqa: E402

_X4D, _X7D = [[0], [1], [3], [7]], [[0], [1], [2], [10], [11], [12], [30]]


def _blobs_noise(seed):
    rng = np.random.default_rng(seed)
    parts = [rng.normal(c, s, (150, 2)) for c, s in [((0, 0), 0.5), ((4, 0), 1.0), ((0, 5), 0.8)]]
    return np.vstack(parts + [rng.uniform(-4, 9, (40, 2))])


def test_density_k_distance():
    assert dn.k_distance(_X4D, 1).tolist() == [1, 1, 2, 4] and dn.k_distance(_X4D, 2).tolist() == [3, 2, 3, 6]


def test_density_core_points():
    core, counts = dn.core_points([[0], [1], [2], [10]], 1, 3)
    assert counts.tolist() == [2, 3, 2, 1] and core.tolist() == [False, True, False, False]


def test_density_dbscan():
    assert dn.dbscan([[0], [1], [2], [10]], 1, 3)["labels"].tolist() == [0, 0, 0, -1]
    assert dn.dbscan([[0], [0.5], [1], [5], [5.5], [6], [20]], 0.6, 3)["labels"].tolist() == [0, 0, 0, 1, 1, 1, -1]
    from sklearn.cluster import DBSCAN  # label for label, border points included
    for seed in (1, 2):
        X = _blobs_noise(seed)
        for eps in (0.3, 0.5, 0.8):
            assert (dn.dbscan(X, eps, 5)["labels"] == DBSCAN(eps=eps, min_samples=5).fit_predict(X)).all()


def test_density_dbscan_predict():
    f = dn.dbscan([[0], [1], [2], [10]], 1, 3)
    assert dn.dbscan_predict([[1.5], [2.5], [10]], [[0], [1], [2], [10]], f["labels"], f["core"], 1).tolist() == [0, -1, -1]


def test_density_knee():
    i, v = dn.knee([1, 1, 1, 2, 10])
    assert (i, v) == (3, 2.0)


def test_density_optics():
    o = dn.optics(_X4D, 2)
    assert o["order"].tolist() == [0, 1, 2, 3] and o["core_distance"].tolist() == [1, 1, 2, 4]
    assert o["reachability"].tolist() == [np.inf, 1, 2, 4] and o["predecessor"].tolist() == [-1, 0, 1, 2]
    from sklearn.cluster import OPTICS  # the same walk and reachability as scikit-learn
    for seed in (1, 2):
        X = _blobs_noise(seed)
        o, sk = dn.optics(X, 5), OPTICS(min_samples=5, max_eps=np.inf).fit(X)
        assert (o["order"] == sk.ordering_).all() and np.allclose(o["reachability"], sk.reachability_)
        assert np.allclose(o["core_distance"], sk.core_distances_)


def test_density_optics_cut():
    o = dn.optics(_X4D, 2)
    cut = lambda e: dn.optics_cut(o["order"], o["reachability"], o["core_distance"], e).tolist()  # noqa: E731
    assert cut(2.5) == [0, 0, 0, -1] and cut(1.5) == [0, 0, -1, -1] == dn.dbscan(_X4D, 1.5, 2)["labels"].tolist()
    from sklearn.cluster import OPTICS, cluster_optics_dbscan
    X = _blobs_noise(3)
    o, sk = dn.optics(X, 5), OPTICS(min_samples=5, max_eps=np.inf).fit(X)
    for e in (0.4, 0.7):
        ref = cluster_optics_dbscan(reachability=sk.reachability_, core_distances=sk.core_distances_, ordering=sk.ordering_, eps=e)
        assert (dn.optics_cut(o["order"], o["reachability"], o["core_distance"], e) == ref).all()


def test_density_hdbscan():
    h = dn.hdbscan(_X7D, 3, 2)
    assert h["labels"].tolist() == [0, 0, 0, 1, 1, 1, -1] and h["core_distance"].tolist() == [1, 1, 1, 1, 1, 1, 18]
    assert sorted(h["stability"].values()) == approx([1 / 18 + 6 * 0.125, 2.625, 2.625]) and h["birth"] == {0: 0.125, 1: 0.125}
    from sklearn.cluster import HDBSCAN  # exact where mutual-reachability distances cannot tie (min_samples 1)
    for seed in (1, 2):
        X = _blobs_noise(seed)
        for mcs in (5, 25):
            ref = HDBSCAN(min_cluster_size=mcs, min_samples=1, copy=True).fit_predict(X)
            assert cu.adjusted_rand_index(dn.hdbscan(X, mcs, 1)["labels"], ref) == approx(1)
        ref = HDBSCAN(min_cluster_size=10, min_samples=5, copy=True).fit_predict(X)  # ties: equal-height merges may reorder
        assert cu.adjusted_rand_index(dn.hdbscan(X, 10, 5)["labels"], ref) > 0.98


def test_density_hdbscan_predict():
    h = dn.hdbscan(_X7D, 3, 2)
    assert dn.hdbscan_predict([[1.5], [19], [20]], _X7D, h).tolist() == [0, 1, -1]


def test_density_mean_shift():
    m = dn.mean_shift([[0], [1], [2], [10], [11]], 1.5)
    assert m["labels"].tolist() == [0, 0, 0, 1, 1] and m["modes"].ravel().tolist() == [1, 10.5] and m["intensity"].tolist() == [3, 2]
    from sklearn.cluster import MeanShift  # label for label
    X = _blobs_noise(1)
    for bw in (0.8, 1.5):
        assert (dn.mean_shift(X, bw, cluster_all=False)["labels"] == MeanShift(bandwidth=bw, cluster_all=False).fit_predict(X)).all()


def test_density_mean_shift_predict():
    X5 = [[0], [1], [2], [10], [11]]
    assert dn.mean_shift_predict([[4], [7]], dn.mean_shift(X5, 1.5)).tolist() == [0, 1]
    assert dn.mean_shift_predict([[4], [7]], dn.mean_shift(X5, 1.5, cluster_all=False)).tolist() == [-1, -1]


# ── mixtures (07.04.01) ─────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import mixtures as mx  # noqa: E402

_XM = [[0, 0], [2, 2], [10, 0], [10, 4]]


def _skewed_blobs():
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(400, centers=3, random_state=1)
    return X @ np.array([[1, 0.5], [0, 1]])


def test_mixtures_log_gaussian():
    assert mx.log_gaussian([[0], [2]], [[0]], [[[1]]]).ravel() == approx([-0.91893853, -2.91893853])
    assert mx.log_gaussian([[1, 1]], [[0, 0]], [np.diag([1, 4])])[0, 0] == approx(-3.15602425)
    from scipy.stats import multivariate_normal
    S = np.array([[2.0, 0.6], [0.6, 1.0]])
    assert mx.log_gaussian([[0.3, -1.2]], [[1, 1]], [S])[0, 0] == approx(multivariate_normal([1, 1], S).logpdf([0.3, -1.2]))


def test_mixtures_e_step():
    r, ld = mx.e_step([[0], [2]], [0.5, 0.5], [[0], [2]], [[[1]], [[1]]])
    assert r[0] == approx([0.88079708, 0.11920292]) and r[1] == approx([0.11920292, 0.88079708])
    assert ld == approx([-1.48515770, -1.48515770])
    r, ld = mx.e_step([[60]], [0.5, 0.5], [[0], [2]], [[[1]], [[1]]])  # far out: no 0/0
    assert r[0] == approx([0, 1]) and np.isfinite(ld).all()


def test_mixtures_m_step():
    R = np.eye(2)[[0, 0, 1, 1]]
    out = {t: mx.m_step(_XM, R, t, reg=0) for t in mx.COV_TYPES}
    w, mu, S = out["full"]
    assert w == approx([0.5, 0.5]) and mu == approx(np.array([[1, 1], [10, 2]]))
    assert S[0] == approx(np.array([[1, 1], [1, 1]])) and S[1] == approx(np.array([[0, 0], [0, 4]]), abs=1e-12)
    assert out["tied"][2][0] == approx(np.array([[0.5, 0.5], [0.5, 2.5]])) and out["tied"][2][1] == approx(out["tied"][2][0])
    assert out["diag"][2][0] == approx(np.eye(2)) and out["diag"][2][1] == approx(np.diag([0, 4]), abs=1e-12)
    assert out["spherical"][2][0] == approx(np.eye(2)) and out["spherical"][2][1] == approx(2 * np.eye(2))
    assert mx.m_step(_XM, R, "full", reg=0.5)[2][0] == approx(np.array([[1.5, 1], [1, 1.5]]))
    with pytest.raises(ValueError):
        mx.m_step(_XM, R, "banded")


def test_mixtures_init_params():
    w, mu, S = mx.init_params(_X4, 2, "kmeans")
    assert w == approx([0.5, 0.5]) and sorted(mu.ravel()) == approx([0.5, 10.5]) and S.ravel() == approx([0.25 + 1e-6] * 2)
    w, mu, S = mx.init_params(_X4, 2, "points", seed=3)
    assert set(mu.ravel()) <= {0, 1, 10, 11} and len(set(mu.ravel())) == 2 and S.ravel() == approx([25.25 + 1e-6] * 2)
    assert set(mx.init_params(_X4, 2, "k-means++", seed=3)[1].ravel()) <= {0, 1, 10, 11}
    w, mu, S = mx.init_params(_X4, 2, "random", seed=3)  # nearly even shares put both centres near the middle
    assert w.sum() == approx(1) and np.abs(mu.ravel() - 5.5).max() < 3
    assert mx.init_params(_XM, 2, "points", cov_type="spherical")[2][0] == approx((np.trace(np.cov(np.array(_XM, float).T, bias=True)) / 2 + 1e-6) * np.eye(2))
    with pytest.raises(ValueError):
        mx.init_params(_X4, 2, "farthest")


def test_mixtures_em():
    f = mx.em(_X4, 2)
    assert sorted(f["means"].ravel()) == approx([0.5, 10.5]) and f["covs"].ravel() == approx([0.250001] * 2)
    assert f["history"][-1] == approx(-1.41893853, abs=1e-6) and f["n_iter"] == 1 and f["converged"]
    from sklearn.mixture import GaussianMixture  # the same fixed point as scikit-learn from the same start
    X = _skewed_blobs()
    for t in mx.COV_TYPES:
        w, mu, S = mx.init_params(X, 3, "points", seed=3, cov_type=t)
        f = mx.em(X, 3, t, start=(w, mu, S), tol=1e-10)
        prec = {"full": np.linalg.inv(S), "tied": np.linalg.inv(S[0]), "diag": 1 / np.array([np.diag(s) for s in S]),
                "spherical": 1 / S[:, 0, 0]}[t]
        sk = GaussianMixture(3, covariance_type=t, weights_init=w, means_init=mu, precisions_init=prec, tol=1e-10,
                             max_iter=1000).fit(X)
        assert np.abs(sk.means_ - f["means"]).max() < 1e-4 and f["loglik"] / len(X) == approx(sk.score(X), abs=1e-8)
        assert np.all(np.diff(f["history"]) >= -1e-9)  # EM never lowers the log-likelihood


def test_mixtures_gmm():
    g = mx.gmm(_X4, 2, n_init=3)
    assert g["logliks"] == approx([-5.67575413] * 3, abs=1e-5)
    X = _skewed_blobs()
    g = mx.gmm(X, 3, "full", "random", n_init=4, seed=0)
    assert g["loglik"] == max(g["logliks"]) and len(g["logliks"]) == 4


def test_mixtures_n_parameters():
    assert [mx.n_parameters(3, 2, t) for t in mx.COV_TYPES] == [17, 11, 14, 11]


def test_mixtures_bic_aic():
    r = mx.bic_aic(-100, 100, 1, 1)
    assert r["bic"] == approx(209.21034037) and r["aic"] == 204 and r["p"] == 2
    from sklearn.mixture import GaussianMixture
    X = _skewed_blobs()
    for t in mx.COV_TYPES:
        sk = GaussianMixture(3, covariance_type=t, random_state=0).fit(X)
        ll = sk.score(X) * len(X)
        assert mx.bic_aic(ll, len(X), 3, 2, t)["bic"] == approx(sk.bic(X)) and mx.bic_aic(ll, len(X), 3, 2, t)["aic"] == approx(sk.aic(X))


def test_mixtures_posterior_gap():
    g, m = mx.posterior_gap([[1, 0], [0, 1]], [[0, 1], [1, 0]])
    assert g == approx(0) and m.tolist() == [1, 0]
    g, m = mx.posterior_gap([[0.8, 0.2]], [[0.6, 0.4]])
    assert g == approx(0.2) and m.tolist() == [0, 1]


# ── spectral (07.05.01) ─────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import spectral as sp  # noqa: E402

_X4S = [[0], [1], [3], [7]]
_PATH = np.array([[0, 1, 0, 0], [1, 0, 0.1, 0], [0, 0.1, 0, 1], [0, 0, 1, 0]], float)


def _moons(seed=0):
    from sklearn.datasets import make_moons
    return make_moons(300, noise=0.05, random_state=seed)


def test_spectral_gaussian_affinity():
    W = sp.gaussian_affinity([[0], [1], [3]], 1.0)
    assert W[0, 1] == approx(0.606531, abs=1e-6) and W[0, 2] == approx(0.011109, abs=1e-6)
    assert W[1, 2] == approx(0.135335, abs=1e-6) and np.diag(W).tolist() == [0, 0, 0] and (W == W.T).all()
    assert sp.gaussian_affinity([[0], [1], [3]], 1.0, Y=[[1]])[0] == approx([0.606531, 1.0, 0.135335], abs=1e-6)


def test_spectral_local_scaling_affinity():
    W = sp.local_scaling_affinity([[0], [1], [3]], k=1)
    assert W[0, 1] == approx(0.367879, abs=1e-6) and W[0, 2] == approx(0.011109, abs=1e-6)
    assert W[1, 2] == approx(0.135335, abs=1e-6) and (W == W.T).all()
    assert sp.local_scaling_affinity([[0], [1], [3]], k=1, Y=[[2.5]])[0] == approx(np.exp([-12.5, -4.5, -0.25]))  # σ_y 0.5


def test_spectral_knn_graph():
    A, M = sp.knn_graph(_X4S, 1), sp.knn_graph(_X4S, 1, mutual=True)
    assert A.tolist() == [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]]
    assert M.tolist() == [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    assert sp.knn_graph(_X4S, 1, Y=[[2.4]]).tolist() == [[0, 0, 1, 0]] == sp.knn_graph(_X4S, 1, True, Y=[[2.4]]).tolist()
    assert sp.knn_graph(_X4S, 1, True, Y=[[5.5]]).tolist() == [[0, 0, 0, 1]]   # 1.5 < row 3's own 4


def test_spectral_epsilon_graph():
    A = sp.epsilon_graph(_X4S, 2)
    assert A.tolist() == [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    assert sp.epsilon_graph(_X4S, 2, Y=[[6]]).tolist() == [[0, 0, 0, 1]]


def test_spectral_mst_epsilon():
    assert sp.mst_epsilon(_X4S) == 4.0
    assert sp.graph_summary(sp.epsilon_graph(_X4S, sp.mst_epsilon(_X4S)))["components"] == 1
    assert sp.graph_summary(sp.epsilon_graph(_X4S, 3.99))["components"] == 2


def test_spectral_laplacian():
    L = sp.laplacian(_PATH, "unnormalised")
    assert L.tolist() == [[1, -1, 0, 0], [-1, 1.1, -0.1, 0], [0, -0.1, 1.1, -1], [0, 0, -1, 1]]
    assert np.linalg.eigvalsh(L) == approx([0, 0.095012, 2, 2.104988], abs=1e-6)
    from scipy.sparse.csgraph import laplacian as sl
    W = sp.knn_graph(_X4S, 1, mutual=True)            # two isolated rows
    assert sp.laplacian(W, "symmetric") == approx(sl(W, normed=True))
    S, R = sp.laplacian(_PATH, "symmetric"), sp.laplacian(_PATH, "random_walk")
    assert np.sort(np.linalg.eigvals(R).real) == approx(np.linalg.eigvalsh(S), abs=1e-10)


def test_spectral_spectral_embedding():
    E = sp.spectral_embedding(_PATH, 2, "unnormalised")
    assert E["values"] == approx([0, 0.095012], abs=1e-6)
    u = E["U"][:, 1] / E["U"][0, 1]
    assert u == approx([1, 0.904988, -0.904988, -1], abs=1e-6)
    assert np.linalg.norm(sp.spectral_embedding(_PATH, 2, "symmetric")["U"], axis=1) == approx(np.ones(4))
    E = sp.spectral_embedding(sp.knn_graph(_X4S, 1, mutual=True), 1)
    assert E["isolated"].tolist() == [False, False, True, True] and np.isnan(E["U"][2:]).all()


def test_spectral_spectral_clustering():
    for kind in sp.KINDS:
        lab = sp.spectral_clustering(_PATH, 2, kind)["labels"]
        assert lab[0] == lab[1] != lab[2] == lab[3]
    from sklearn.cluster import SpectralClustering  # scikit-learn's embedding is the random-walk one
    X, y = _moons()
    W = sp.knn_graph(X, 10)
    sk = SpectralClustering(2, affinity="precomputed", random_state=0).fit_predict(W)
    for kind in sp.KINDS:
        f = sp.spectral_clustering(W, 2, kind)
        assert cu.adjusted_rand_index(f["labels"], y) == approx(1) and cu.adjusted_rand_index(f["labels"], sk) == approx(1)


def test_spectral_spectral_predict():
    for kind in sp.KINDS:
        f = sp.spectral_clustering(_PATH, 2, kind)
        assert (sp.spectral_predict(_PATH, f) == f["labels"]).all()
        assert sp.spectral_predict([[1, 0, 0, 0], [0, 0, 0, 0]], f).tolist() == [f["labels"][0], -1]
    X, y = _moons()
    Xn, yn = _moons(1)
    f = sp.spectral_clustering(sp.gaussian_affinity(X, 0.1), 2)
    assert cu.adjusted_rand_index(sp.spectral_predict(sp.gaussian_affinity(X, 0.1, Y=Xn), f), yn) == approx(1)


def test_spectral_cut_scores():
    c = sp.cut_scores(_PATH, [0, 0, 1, 1])
    assert c["cut"] == approx(0.1) and c["share"] == approx(0.047619, abs=1e-6)
    assert c["ncut"] == approx(0.095238, abs=1e-6) and c["ratio_cut"] == approx(0.1)


def test_spectral_graph_summary():
    g = sp.graph_summary(sp.knn_graph(_X4S, 1, mutual=True))
    assert g == {"components": 3, "isolated": 2, "largest": 2, "degree_min": 0.0, "degree_median": 0.5}


# ── exemplars (07.05.02) ────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import exemplars as xp  # noqa: E402

_X3P, _X4P = [[0], [1], [3]], [[0], [1], [10], [11]]


def test_exemplars_similarity():
    S = xp.similarity(_X3P)
    assert S.tolist() == [[0, -1, -9], [-1, 0, -4], [-9, -4, 0]] and (S == S.T).all()
    assert xp.similarity(_X3P, Y=[[2]]).tolist() == [[-4, -1, -1]]


def test_exemplars_preference_value():
    S = xp.similarity(_X3P)
    assert xp.preference_value(S) == -4 and xp.preference_value(S, "min") == -9 and xp.preference_value(S, 0.5) == -4


def test_exemplars_responsibility():
    S = xp.similarity(_X3P)
    np.fill_diagonal(S, -4.0)
    assert xp.responsibility(S, np.zeros((3, 3))).tolist() == [[-3, 3, -8], [3, -3, -3], [-5, 0, 0]]


def test_exemplars_availability():
    R = np.array([[-3, 3, -8], [3, -3, -3], [-5, 0, 0]], float)
    assert xp.availability(R).tolist() == [[3, -3, 0], [-3, 3, 0], [0, 0, 0]]


def test_exemplars_affinity_propagation():
    S = xp.similarity(_X4P)
    p = xp.preference_value(S)
    f = xp.affinity_propagation(S, p)
    assert p == -90.5 and f["converged"] and len(f["exemplars"]) == 2
    assert f["labels"][0] == f["labels"][1] != f["labels"][2] == f["labels"][3] and f["net"] == approx(-183)
    from sklearn.cluster import AffinityPropagation  # same noise, same messages, same refinement: same labels
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(c, 0.6, (40, 2)) for c in ((0, 0), (4, 0), (0, 4))])
    S = xp.similarity(X)
    for pref, lam in ((xp.preference_value(S), 0.5), (xp.preference_value(S, "min"), 0.9)):
        f = xp.affinity_propagation(S, pref, damping=lam)
        sk = AffinityPropagation(affinity="precomputed", preference=pref, damping=lam, random_state=42).fit(S)
        assert np.array_equal(f["exemplars"], sk.cluster_centers_indices_) and np.array_equal(f["labels"], sk.labels_)
        assert f["n_iter"] == sk.n_iter_


def test_exemplars_assign():
    assert xp.assign(xp.similarity(_X4P, Y=[[4], [6]]), [0, 2]).tolist() == [0, 1]


def test_exemplars_net_similarity():
    assert xp.net_similarity(xp.similarity(_X4P), [0, 2], [0, 0, 1, 1], -90.5) == -183


def test_exemplars_exemplar_gain():
    S = xp.similarity(_X4P)
    assert xp.net_similarity(S, [0], [0, 0, 0, 0], -50) == -272
    g = xp.exemplar_gain(S, [0], -50)
    assert np.isnan(g[0]) and g[1:].tolist() == [-9, 170, 170]
    assert xp.exemplar_gain(S, [0], -50, [2, 1]).tolist() == [170, -9]
    for c in (1, 2):
        E = [0, c]
        assert g[c] == approx(xp.net_similarity(S, E, xp.assign(S, E), -50) + 272)


# ── som (07.06.01) ──────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import som  # noqa: E402

_L13 = som.lattice(1, 3, "rect")


def test_som_lattice():
    assert som.lattice(2, 2, "rect").tolist() == [[0, 0], [1, 0], [0, 1], [1, 1]]
    assert som.lattice(2, 2, "hex") == approx(np.array([[0, 0], [1, 0], [0.5, 3 ** 0.5 / 2], [1.5, 3 ** 0.5 / 2]]))


def test_som_adjacency():
    assert np.flatnonzero(som.adjacency(som.lattice(3, 3, "rect"))[4]).tolist() == [1, 3, 5, 7]
    assert som.adjacency(som.lattice(3, 3, "rect"), 2 ** 0.5)[4].sum() == 8
    A = som.adjacency(som.lattice(3, 3, "hex"))
    assert np.flatnonzero(A[4]).tolist() == [1, 2, 3, 5, 7, 8] and (A == A.T).all() and not A.diagonal().any()


def test_som_neighbourhood():
    H = som.neighbourhood(_L13, 1.0)
    assert H.diagonal().tolist() == [1, 1, 1] and H[0, 1] == approx(0.6065, abs=1e-4) and H[0, 2] == approx(0.1353, abs=1e-4)


def test_som_best_matching():
    i, d = som.best_matching([[0.4], [2.6]], [[0], [1], [3]], k=2)
    assert i.tolist() == [[0, 1], [2, 1]] and d == approx(np.array([[0.4, 0.6], [0.4, 1.6]]))


def test_som_online_step():
    W, c = som.online_step([[0], [1], [3]], [2.6], _L13, 0.5, 1.0)
    assert c == 2 and W.ravel() == approx([0.176, 1.485, 2.8], abs=1e-3)


def test_som_batch_step():
    W, c = som.batch_step([[0], [1], [3], [4]], [[0], [1], [3]], _L13, 1.0)
    assert c.tolist() == [0, 1, 2, 2] and W.ravel() == approx([0.828, 1.860, 2.774], abs=1e-3)
    e = np.exp([-0.5, -2.0])
    assert W[0, 0] == approx((e[0] + 7 * e[1]) / (1 + e[0] + 2 * e[1]))
    W0, _ = som.batch_step([[0], [1], [3], [4]], [[0], [1], [3]], _L13, 1e-3)   # σ → 0: one Lloyd step
    assert W0.ravel() == approx([0, 1, 3.5])


def test_som_linear_init():
    W = som.linear_init([[-1, 0], [1, 0], [0, 0.5], [0, -0.5]], _L13)
    assert W == approx(np.array([[-0.5 ** 0.5, 0], [0, 0], [0.5 ** 0.5, 0]]))


def test_som_random_init():
    W = som.random_init([[0], [1], [2]], 3, seed=7)
    assert sorted(W.ravel().tolist()) == [0, 1, 2]


def test_som_train():
    f = som.train([[0], [1], [3], [4]], _L13, epochs=1, init=np.array([[0.0], [1.0], [3.0]]))
    assert f["W"].ravel() == approx([0.828, 1.860, 2.774], abs=1e-3) and f["sigma"].tolist() == [1.0]
    rng = np.random.default_rng(0)                                   # two blobs on a 1 × 4 map: the line stays in order
    X = np.r_[rng.normal(0, 0.3, (50, 2)), rng.normal(5, 0.3, (50, 2))]
    g = som.train(X, som.lattice(1, 4, "rect"), epochs=10, sigma1=0.5)
    assert (np.diff(g["W"][:, 0]) > 0).all() and g["sigma"][0] == 0.75 and len(g["qe"]) == 10
    assert som.topographic_error(X, g["W"], som.adjacency(som.lattice(1, 4, "rect"))) == 0


def test_som_u_matrix():
    assert som.u_matrix([[0], [1], [3]], som.adjacency(_L13)).tolist() == [1, 1.5, 2]


def test_som_edges():
    p, d = som.edges([[0], [1], [3]], som.adjacency(_L13))
    assert p.tolist() == [[0, 1], [1, 2]] and d.tolist() == [1, 2]


def test_som_quantisation_error():
    assert som.quantisation_error([[0.4], [2.6]], [[0], [1], [3]]) == approx(0.4)


def test_som_topographic_error():
    A = som.adjacency(_L13)
    assert som.topographic_error([[0.4], [2.6]], [[0], [1], [3]], A) == 0
    assert som.topographic_error([[0.4], [2.6]], [[0], [3], [1]], A) == 0.5


def test_som_label_nodes():
    r = som.label_nodes([[0], [1], [3]], [[0.1], [0.2], [0.9], [1.2]], [0, 1, 1, 1])
    assert r["labels"].tolist() == [0, 1, 1] and r["n"].tolist() == [2, 2, 0]
    assert r["purity"][:2].tolist() == [0.5, 1.0] and np.isnan(r["purity"][2])


def test_som_map_regions():
    assert som.map_regions([[0], [1], [3], [3.5]], som.adjacency(som.lattice(1, 4, "rect")), 2).tolist() == [0, 0, 1, 1]
    assert som.map_regions([[5], [0], [0.2]], som.adjacency(_L13), 2).tolist() == [0, 1, 1]


# ── scalable (07.06.02) ─────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import scalable as sc  # noqa: E402

_X5S = [[0], [1], [3], [10], [12]]


def test_scalable_scattered_points():
    reps, rows = sc.scattered_points([[0], [2], [4], [10]], c=2, alpha=0.5)
    assert reps.ravel().tolist() == [7, 2] and rows.tolist() == [3, 0]
    assert sc.scattered_points([[0], [2], [4], [10]], c=9, alpha=1.0)[0].ravel().tolist() == [4, 4, 4, 4]


def test_scalable_cure():
    m = sc.cure(_X5S, 2, c=2, alpha=0.5)
    assert m["labels"].tolist() == [0, 0, 0, 1, 1] and m["heights"] == approx([1, 2, 2.25])
    assert sorted(m["reps"].ravel()) == approx([2 / 3, 13 / 6, 10.5, 11.5]) and m["n_outliers"] == 0
    X9 = [[0], [0.5], [1], [1.5], [10], [10.5], [11], [11.5], [30]]
    assert sc.cure(X9, 2, c=2, alpha=0.5)["labels"].tolist() == [0] * 8 + [1]
    t = sc.cure(X9, 2, c=2, alpha=0.5, trim_at=1 / 3)
    assert t["labels"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, -1] and t["n_outliers"] == 1
    from scipy.cluster.hierarchy import fcluster, linkage  # the two ends: single linkage and centroid linkage
    X = np.random.default_rng(0).normal(size=(200, 2))
    for alpha, method, c in ((0.0, "single", 500), (1.0, "centroid", 5)):
        m = sc.cure(X, 4, c=c, alpha=alpha)
        assert sc_ari(m["labels"], fcluster(linkage(X, method), 4, "maxclust")) == approx(1.0)
        assert np.sort(m["heights"]) == approx(np.sort(linkage(X, method)[:-3, 2]))


def sc_ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    return adjusted_rand_score(a, b)


def test_scalable_cure_assign():
    m = sc.cure(_X5S, 2, c=2, alpha=0.5)
    assert sc.cure_assign(m, [[2.5], [7]]).tolist() == [0, 1]


def test_scalable_medoid_cost():
    cost, labels = sc.medoid_cost(_X5S, [1, 3])
    assert cost == 5 and labels.tolist() == [0, 0, 0, 1, 1]


def test_scalable_swap_cost():
    assert sc.swap_cost(_X5S, [0, 3], 0, 1) == -1 and sc.swap_cost(_X5S, [0, 3], 1, 4) == 0
    X = np.random.default_rng(1).normal(size=(40, 2))         # the O(n) formula equals the brute-force difference
    for m, o in ((0, 7), (2, 30), (1, 11)):
        M = [3, 15, 22]
        N = list(M)
        N[m] = o
        assert sc.swap_cost(X, M, m, o) == approx(sc.medoid_cost(X, N)[0] - sc.medoid_cost(X, M)[0])


def test_scalable_pam():
    p = sc.pam(_X5S, 2)
    assert p["build_medoids"].tolist() == [2, 3] and p["build_cost"] == 7
    assert p["medoids"].tolist() == [1, 3] and p["cost"] == 5 and p["labels"].tolist() == [0, 0, 0, 1, 1]
    assert p["n_iter"] == 2 and p["n_evals"] == 12
    from itertools import combinations  # on a small set, the exhaustive optimum
    X = np.random.default_rng(2).normal(size=(14, 2))
    best = min(sc.medoid_cost(X, list(M))[0] for M in combinations(range(14), 3))
    assert sc.pam(X, 3)["cost"] == approx(best)


def test_scalable_clarans():
    f = sc.clarans(_X5S, 2, numlocal=2, maxneighbor=50)
    assert f["cost"] == 5 and sorted(np.asarray(_X5S).ravel()[f["medoids"]].tolist()) in ([1, 10], [1, 12])
    X = np.random.default_rng(3).normal(size=(30, 2))          # many misses allowed: no single swap then helps
    g = sc.clarans(X, 3, numlocal=1, maxneighbor=2000, start=[0, 1, 2], log=True)
    M = g["medoids"].tolist()
    assert all(sc.swap_cost(X, M, m, o) >= -1e-9 for m in range(3) for o in range(30) if o not in M)
    assert g["n_evals"] == len(g["log"]) and g["n_moves"] == sum(t for *_, t in g["log"])


def test_scalable_medoid_assign():
    assert sc.medoid_assign([[4], [6]], _X5S, [1, 3]).tolist() == [0, 1]


# ── decomposition (08.01.01) ────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import decomposition as dc  # noqa: E402

_X6 = [[1, 1], [-1, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]]


def _with_corr(S, n=400, seed=0):
    """n rows whose covariance (divisor n) is exactly S: whitened noise times the Cholesky factor."""
    E = np.random.default_rng(seed).normal(size=(n, len(S)))
    E -= E.mean(0)
    E = E @ np.linalg.inv(np.linalg.cholesky(E.T @ E / n)).T
    return E @ np.linalg.cholesky(np.asarray(S, float)).T


def test_decomposition_pca_fit():
    m = dc.pca_fit(_X6)
    assert m["mean"] == approx([0, 0], abs=1e-12)
    assert m["variances"] == approx([4 / 3, 2 / 3]) and m["share"] == approx([2 / 3, 1 / 3])
    assert m["components"][0] == approx(np.array([1, 1]) / math.sqrt(2))
    from sklearn.decomposition import PCA  # the same axes and shares as scikit-learn
    X = np.random.default_rng(4).normal(size=(300, 5)) @ np.random.default_rng(5).normal(size=(5, 5))
    m, sk = dc.pca_fit(X), PCA().fit(X)
    assert m["share"] == approx(sk.explained_variance_ratio_)
    assert m["variances"] == approx(sk.explained_variance_ * 299 / 300)
    assert np.abs(np.sum(m["components"] * sk.components_, axis=1)) == approx(np.ones(5))


def test_decomposition_pca_scores():
    m = dc.pca_fit(_X6)
    assert dc.pca_scores(m, [[1, 1]]) == approx(np.array([[math.sqrt(2), 0]]), abs=1e-12)
    assert dc.pca_scores(m, [[1, 1]], k=1).shape == (1, 1)


def test_decomposition_reconstruct():
    V = np.array([[1, 1]]) / math.sqrt(2)
    assert dc.reconstruct([[1, -1], [2, 0]], V, np.zeros(2)) == approx(np.array([[0, 0], [1, 1]]), abs=1e-12)
    assert dc.reconstruct([[2, 0]], [[2, 2]], np.zeros(2)) == approx(np.array([[1, 1]]))
    X = np.random.default_rng(6).normal(size=(200, 4)) @ np.diag([3, 2, 1, 0.5])   # Eckart–Young: error = dropped λ
    m = dc.pca_fit(X)
    err = ((X - dc.reconstruct(X, m["components"][:2], m["mean"])) ** 2).sum(1).mean()
    assert err == approx(m["variances"][2:].sum())


def test_decomposition_between_within():
    d = dc.between_within([0, 2, 10, 12], ["a", "a", "b", "b"])
    assert d["T"][0, 0] == approx(26) and d["W"][0, 0] == approx(1) and d["B"][0, 0] == approx(25)
    X, g = np.random.default_rng(7).normal(size=(90, 3)), np.repeat([0, 1, 2], 30)
    d = dc.between_within(X, g)
    assert d["T"] == approx(d["W"] + d["B"]) and np.linalg.matrix_rank(d["B"]) == 2


def test_decomposition_captured_share():
    S = np.diag([3.0, 1.0])
    assert dc.captured_share(S, [[1, 0]]) == approx(0.75)
    assert dc.captured_share(S, np.array([[1, 1]]) / math.sqrt(2)) == approx(0.5)
    assert dc.captured_share(S, [[2, 0]]) == approx(0.75)
    m = dc.pca_fit(np.random.default_rng(8).normal(size=(100, 4)))
    S = np.cov(np.random.default_rng(8).normal(size=(100, 4)).T, bias=True)
    assert dc.captured_share(S, m["components"][:2]) == approx(m["share"][:2].sum())


def test_decomposition_parallel_analysis():
    assert dc.parallel_analysis([[0, 0], [1, 1]], n_perm=5) == approx(np.tile([2.0, 0.0], (5, 1)), abs=1e-12)
    E = dc.parallel_analysis(np.random.default_rng(9).normal(size=(50, 4)), n_perm=20)
    assert E.shape == (20, 4) and E.sum(1) == approx(np.full(20, 4.0)) and (np.diff(E, axis=1) <= 1e-12).all()


def test_decomposition_sparse_pca():
    S = [[1, 0.8, 0.2], [0.8, 1, 0.2], [0.2, 0.2, 1]]
    f = dc.sparse_pca(_with_corr(S), k=1, alpha=0.5)
    assert f["components"][0] == approx(np.array([1, 1, 0]) / math.sqrt(2)) and f["n_nonzero"].tolist() == [2]
    X = _with_corr(S)                                          # α = 0: the principal axes
    m, f0 = dc.pca_fit(X), dc.sparse_pca(X, k=2, alpha=0.0)
    assert np.abs(np.sum(m["components"][:2] * f0["components"], axis=1)) == approx(np.ones(2))
    assert dc.sparse_pca(X, k=2, alpha=0.99)["components"] == approx(np.zeros((2, 3)))   # every corr(zⱼ, t) < 0.99


def test_decomposition_subspace_overlap():
    assert dc.subspace_overlap([[1, 0]], np.array([[1, 1]]) / math.sqrt(2)) == approx(0.5)
    assert dc.subspace_overlap([[1, 0]], [[0, 1]]) == approx(0.0, abs=1e-12)
    c, s = math.cos(0.3), math.sin(0.3)
    assert dc.subspace_overlap([[1, 0, 0], [0, 1, 0]], [[c, s, 0], [-s, c, 0]]) == approx(1.0)


# ── decomposition: other linear methods (08.02.01) ──────────────────────────────────────────────────────────────────
def test_decomposition_idf_weights():
    assert dc.idf_weights([[2, 1], [0, 1]]) == approx([math.log(1.5) + 1, 1.0])


def test_decomposition_tfidf():
    W = dc.tfidf([[2, 1], [0, 1], [0, 0]], dc.idf_weights([[2, 1], [0, 1]]))
    assert W[0] == approx([0.942156, 0.335176], abs=1e-6) and W[1] == approx([0, 1]) and W[2] == approx([0, 0])
    from sklearn.feature_extraction.text import TfidfTransformer  # scikit-learn's defaults: smooth idf, l2 rows
    C = np.random.default_rng(10).poisson(0.5, size=(50, 8))
    assert dc.tfidf(C, dc.idf_weights(C)) == approx(TfidfTransformer().fit_transform(C).toarray(), abs=1e-12)


def test_decomposition_truncated_svd():
    m = dc.truncated_svd([[1, 1], [1, 1], [1, -1]], 2)
    assert m["singular_values"] == approx([2, math.sqrt(2)]) and m["share"] == approx([2 / 3, 1 / 3])
    assert m["components"][0] == approx(np.array([1, 1]) / math.sqrt(2))
    from sklearn.decomposition import TruncatedSVD
    X = np.random.default_rng(11).random((100, 12))
    t, sk = dc.truncated_svd(X, 4), TruncatedSVD(4, algorithm="arpack").fit(X)
    assert t["singular_values"] == approx(sk.singular_values_)
    assert np.abs(np.sum(t["components"] * sk.components_, axis=1)) == approx(np.ones(4))


def test_decomposition_factor_analysis():
    S = [[1, 0.72, 0.63], [0.72, 1, 0.56], [0.63, 0.56, 1]]
    m = dc.factor_analysis(_with_corr(S), 1, tol=1e-14, max_iter=100000)
    assert m["loadings"].ravel() == approx([0.9, 0.8, 0.7], abs=1e-4) and m["uniquenesses"] == approx([0.19, 0.36, 0.51], abs=1e-4)
    from sklearn.decomposition import FactorAnalysis  # the same likelihood and model covariance
    g = np.random.default_rng(12)
    X = g.normal(size=(2000, 3)) @ g.normal(size=(10, 3)).T + g.normal(size=(2000, 10)) * g.uniform(0.3, 1, 10)
    m, sk = dc.factor_analysis(X, 3), FactorAnalysis(3, tol=1e-8, max_iter=10000).fit(X)
    assert m["loglik"] == approx(sk.score(X), abs=1e-4)
    Sig = m["loadings"] @ m["loadings"].T + np.diag(m["uniquenesses"])
    assert Sig == approx(sk.get_covariance(), abs=1e-3)
    Xd = np.column_stack([X, X[:, 0]])                                 # an exact copy of a column: a Heywood case
    assert dc.factor_analysis(Xd, 3)["uniquenesses"][[0, 10]] == approx([1e-12, 1e-12], abs=1e-9)


def test_decomposition_fa_scores():
    m = {"mean": np.zeros(3), "loadings": np.array([[0.9], [0.8], [0.7]]), "uniquenesses": np.array([0.19, 0.36, 0.51])}
    assert dc.fa_scores(m, [[1, 0, 0]])[0, 0] == approx((0.9 / 0.19) / (1 + 0.81 / 0.19 + 0.64 / 0.36 + 0.49 / 0.51))
    assert dc.fa_scores(m, [[1, 0, 0]])[0, 0] == approx(0.5920, abs=1e-4)
    g = np.random.default_rng(13)                                      # rotated loadings: scores turn by the same R
    X = g.normal(size=(500, 2)) @ g.normal(size=(6, 2)).T + g.normal(size=(500, 6))
    f = dc.factor_analysis(X, 2)
    c, s = math.cos(0.4), math.sin(0.4)
    R = np.array([[c, -s], [s, c]])
    assert dc.fa_scores(f, X, f["loadings"] @ R) == approx(dc.fa_scores(f, X) @ R)


def test_decomposition_varimax():
    c, s = math.cos(math.pi / 6), math.sin(math.pi / 6)
    L = np.array([[c, s], [-s, c], [0.5 * c, 0.5 * s]])                # simple structure turned by 30°
    Lr, R = dc.varimax(L)
    assert np.abs(Lr) == approx(np.array([[1, 0], [0, 1], [0.5, 0]]), abs=1e-5)
    assert R @ R.T == approx(np.eye(2)) and Lr @ Lr.T == approx(L @ L.T)
    from sklearn.decomposition._factor_analysis import _ortho_rotation
    L = np.random.default_rng(14).normal(size=(10, 3))
    assert dc.varimax(L)[0] == approx(_ortho_rotation(L, tol=1e-10, max_iter=1000).T, abs=1e-8)


def test_decomposition_fastica():
    c, s = math.cos(math.pi / 6), math.sin(math.pi / 6)
    S = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], float)
    X = S @ np.array([[c, -s], [s, c]]).T                              # two ±1 coin flips turned by 30°
    f = dc.fastica(X, 2)
    assert f["converged"] and np.abs(dc.ica_sources(f, X)) == approx(np.ones((4, 2)), abs=1e-6)
    g = np.random.default_rng(15)
    S = np.column_stack([g.uniform(-1, 1, 3000), g.laplace(size=3000), g.exponential(size=3000)])
    X = S @ g.normal(size=(3, 5))
    f = dc.fastica(X, 3)
    Y = dc.ica_sources(f, X)
    assert np.abs(np.corrcoef(Y.T, S.T)[:3, 3:]).max(1) == approx(np.ones(3), abs=1e-3)
    assert Y.mean(0) == approx(np.zeros(3), abs=1e-9) and Y.var(0) == approx(np.ones(3))
    from sklearn.decomposition import FastICA
    Z = FastICA(3, whiten="unit-variance", random_state=0, tol=1e-6, max_iter=2000).fit_transform(X)
    assert np.abs(np.corrcoef(Y.T, Z.T)[:3, 3:]).max(1) == approx(np.ones(3), abs=1e-6)


def test_decomposition_ica_sources():
    assert dc.ica_sources({"mean": np.array([1, 1]), "components": np.array([[1, 0], [0, 2]])}, [[3, 2]]) == approx(np.array([[2, 2]]))


def test_decomposition_nmf():
    m = dc.nmf([[3, 4], [6, 8]], 1, init=([[1], [1]], [[1, 1]]), max_iter=1)
    assert m["weights"].ravel() == approx([3.5, 7]) and m["components"].ravel() == approx([6 / 7, 8 / 7])
    assert m["weights"] @ m["components"] == approx(np.array([[3, 4], [6, 8]])) and m["loss"] == approx(0, abs=1e-12)
    g = np.random.default_rng(16)
    X = g.random((60, 10))
    f = dc.nmf(X, 3, max_iter=200, tol=0)
    assert f["n_iter"] == 200 and (f["weights"] >= 0).all() and (f["components"] >= 0).all()
    assert f["loss"] >= (np.linalg.svd(X, compute_uv=False)[3:] ** 2).sum()    # never below the rank-3 SVD (Eckart–Young)
    from sklearn.decomposition import NMF  # the same multiplicative rules from the same start
    gg, a = np.random.default_rng(42), math.sqrt(X.mean() / 3)
    H0, W0 = a * np.abs(gg.normal(size=(60, 3))), a * np.abs(gg.normal(size=(3, 10)))
    sk = NMF(3, solver="mu", init="custom", max_iter=200, tol=0)
    Hs = sk.fit_transform(X, W=H0.copy(), H=W0.copy())
    assert f["weights"] == approx(Hs) and f["components"] == approx(sk.components_)
    with pytest.raises(ValueError):
        dc.nmf([[1, -1]], 1)


def test_decomposition_nmf_weights():
    assert dc.nmf_weights([[3, -2]], [[1, 0], [0, 1]]) == approx(np.array([[3, 0]]))
    assert dc.nmf_weights([[1, 3]], [[1, 1]]) == approx(np.array([[2]]))
    g = np.random.default_rng(17)                                      # an exact non-negative mix is recovered
    W, H = g.random((3, 12)), g.random((5, 3))
    assert dc.nmf_weights(H @ W, W) == approx(H, abs=1e-9)


def test_decomposition_lda_directions():
    X = [[0, 0], [2, 0], [0, 2], [2, 2], [4, 4], [6, 4], [4, 6], [6, 6]]
    m = dc.lda_directions(X, [0] * 4 + [1] * 4)
    assert m["components"][0] == approx(np.array([1, 1]) / math.sqrt(2)) and m["ratios"] == approx([8])
    g = np.random.default_rng(18)                                      # two groups: the LDA classifier's direction
    X = g.normal(size=(300, 4)) @ g.normal(size=(4, 4))
    y = (X @ [1, -1, 0.5, 0] + g.normal(size=300) > 0).astype(int)
    v, w = dc.lda_directions(X, y)["components"][0], cl.lda_fit(X, y)["w"]
    assert v == approx(w / np.linalg.norm(w))
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # three groups: the same two-direction span
    y3 = np.digitize(X @ [1, -1, 0.5, 0] + g.normal(size=300), [-1, 1])
    m3 = dc.lda_directions(X, y3)
    sk = LinearDiscriminantAnalysis(solver="eigen").fit(X, y3)
    assert m3["components"].shape == (2, 4) and dc.subspace_overlap(m3["components"], sk.scalings_[:, :2].T) == approx(1)
    assert dc.fisher_ratio(X, y3, m3["components"]) == approx(m3["ratios"])
    with pytest.raises(ValueError):
        dc.lda_directions([[0, 0], [1, 1], [2, 2], [3, 3]], [0, 0, 1, 1])


def test_decomposition_fisher_ratio():
    X = [[0, 0], [2, 0], [0, 2], [2, 2], [4, 4], [6, 4], [4, 6], [6, 6]]
    assert dc.fisher_ratio(X, [0] * 4 + [1] * 4, [[1, 1], [1, -1], [1, 0], [-2, 0]]) == approx([8, 0, 4, 4], abs=1e-12)


# ── manifold ────────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import manifold as mf  # noqa: E402

_PAIRS = [[0, 0], [0, 0.1], [10, 0], [10, 0.1]]


def _pairs_kept(Y):
    D = np.linalg.norm(np.asarray(Y)[:, None] - np.asarray(Y)[None], axis=2)
    return max(D[0, 1], D[2, 3]) < min(D[0, 2], D[0, 3], D[1, 2], D[1, 3])


def test_manifold_perplexity_search():
    perp = math.exp(-(2 * 0.4 * math.log(0.4) + 0.2 * math.log(0.2)))
    assert perp == approx(2.871746, abs=1e-6)
    r = mf.perplexity_search([[0, 0, 1]], perp, tol=1e-12)
    assert r["P"][0] == approx([0.4, 0.4, 0.2]) and r["beta"][0] == approx(math.log(2))
    assert r["sigma"][0] == approx(0.849322, abs=1e-6) and r["perplexity"][0] == approx(perp)
    g = np.random.default_rng(0)                                   # every row reaches its perplexity; an inf column gets 0
    D2 = g.uniform(0, 5, (20, 30)); D2[:, 0] = np.inf
    r = mf.perplexity_search(D2, 7.0)
    assert r["P"].sum(1) == approx(np.ones(20)) and np.all(r["P"][:, 0] == 0) and r["perplexity"] == approx(np.full(20, 7.0), rel=1e-4)


def test_manifold_tsne_affinities():
    a = mf.tsne_affinities([0, 1, 3], 1.5)
    P = a["P"]
    assert P[0, 1] > P[1, 2] > P[0, 2] and P.sum() == approx(1) and np.allclose(P, P.T)
    assert a["P_cond"].sum(1) == approx(np.ones(3)) and np.all(np.diag(P) == 0)
    from scipy.spatial.distance import pdist, squareform
    from sklearn.manifold._t_sne import _joint_probabilities  # the same P as scikit-learn
    X = np.random.default_rng(1).normal(size=(60, 5))
    sk = squareform(_joint_probabilities(squareform(pdist(X, "sqeuclidean")), 10.0, 0))
    assert np.abs(mf.tsne_affinities(X, 10.0)["P"] - sk).max() < 1e-8


def test_manifold_tsne_kl():
    assert mf.tsne_kl([[0, 0.5], [0.5, 0]], [0, 7]) == approx(0, abs=1e-12)
    P = (np.ones((3, 3)) - np.eye(3)) / 6
    assert mf.tsne_kl(P, [0, 1, 2]) == approx((2 * math.log(4 / 5) + math.log(2)) / 3) == approx(0.082287, abs=1e-6)
    from scipy.spatial.distance import pdist, squareform
    from sklearn.manifold._t_sne import _joint_probabilities, _kl_divergence
    X, Y = np.random.default_rng(1).normal(size=(60, 5)), np.random.default_rng(2).normal(size=(60, 2))
    kl, _ = _kl_divergence(Y.ravel(), _joint_probabilities(squareform(pdist(X, "sqeuclidean")), 10.0, 0), 1, 60, 2)
    assert mf.tsne_kl(mf.tsne_affinities(X, 10.0)["P"], Y) == approx(kl, rel=1e-6)


def test_manifold_tsne_gradient():
    P = [[0, 0.5], [0.5, 0]]
    assert mf.tsne_gradient(P, [0, 1]) == approx(np.zeros((2, 1)), abs=1e-12)
    assert mf.tsne_gradient(P, [0, 1], exaggeration=2).ravel() == approx([-1, 1])
    from scipy.spatial.distance import pdist, squareform
    from sklearn.manifold._t_sne import _joint_probabilities, _kl_divergence
    X, Y = np.random.default_rng(1).normal(size=(60, 5)), np.random.default_rng(2).normal(size=(60, 2))
    _, g = _kl_divergence(Y.ravel(), _joint_probabilities(squareform(pdist(X, "sqeuclidean")), 10.0, 0), 1, 60, 2)
    assert np.abs(mf.tsne_gradient(mf.tsne_affinities(X, 10.0)["P"], Y) - g.reshape(60, 2)).max() < 1e-8


def test_manifold_tsne():
    assert mf.tsne([0, 1], perplexity=1.0, n_iter=100)["kl"] == approx(0, abs=1e-9)
    t = mf.tsne(_PAIRS, perplexity=1.5, n_iter=500, learning_rate=0.3)     # at 1, rounding alone decides whether the pairs hold
    assert _pairs_kept(t["Y"]) and t["kl"] < 0.01
    from sklearn.manifold import TSNE  # final KL within 5% of scikit-learn's exact t-SNE
    X = np.random.default_rng(1).normal(size=(300, 10))
    sk = TSNE(perplexity=30, method="exact", init="pca", random_state=0, learning_rate="auto").fit(X)
    assert mf.tsne(X, 30)["kl"] == approx(sk.kl_divergence_, rel=0.05)


def test_manifold_tsne_place():
    assert mf.tsne_place([0, 2], [[-1], [1]], [1]).ravel() == approx([0], abs=1e-12)
    X = np.random.default_rng(3).normal(size=(200, 5)); X[100:] += 6     # two far groups: a new member lands with its own
    t = mf.tsne(X, 20)
    Y = mf.tsne_place(X, t["Y"], X[[0, 150]] + 0.01, 20)
    c0, c1 = t["Y"][:100].mean(0), t["Y"][100:].mean(0)
    assert np.linalg.norm(Y[0] - c0) < np.linalg.norm(Y[0] - c1) and np.linalg.norm(Y[1] - c1) < np.linalg.norm(Y[1] - c0)


def test_manifold_umap_widths():
    rho, sig = mf.umap_widths([[1, 2, 3]], tol=1e-12)
    assert rho[0] == 1 and math.exp(-1 / sig[0]) == approx((math.sqrt(5) - 1) / 2) and sig[0] == approx(2.078087, abs=1e-6)


def test_manifold_umap_graph():
    g = mf.umap_graph([0, 1, 3, 6], 3)
    assert g["rho"][0] == 1 and g["sigma"][0] == approx(3.729899, abs=1e-4)
    W = g["W"]
    assert W[0, 1] == approx(1) and np.allclose(W, W.T) and np.all(np.diag(W) == 0) and W.max() <= 1
    A02 = math.exp(-2 / g["sigma"][0])
    assert A02 == approx(0.584963, abs=1e-4)


def test_manifold_umap_ab():
    a, b = mf.umap_ab(0.1, 1.0)
    assert a == approx(1.576943, abs=1e-4) and b == approx(0.895061, abs=1e-4)


def test_manifold_umap():
    u = mf.umap(_PAIRS, n_neighbors=2)
    assert _pairs_kept(u["Y"]) and u["components"] == 2 and u["init"] == "pca"
    G = mf.umap_graph(_PAIRS, 2)["W"]
    assert G[0, 1] == 1 and G[2, 3] == 1 and G[0, 2] == 0


def test_manifold_umap_place():
    assert mf.umap_place([0, 2], [[0], [10]], [1], n_neighbors=2, n_epochs=0).ravel() == approx([5])
    X = np.random.default_rng(3).normal(size=(200, 5)); X[100:] += 6
    u = mf.umap(X, 15)
    Y = mf.umap_place(X, u["Y"], X[[0, 150]] + 0.01, 15)
    c0, c1 = u["Y"][:100].mean(0), u["Y"][100:].mean(0)
    assert np.linalg.norm(Y[0] - c0) < np.linalg.norm(Y[0] - c1) and np.linalg.norm(Y[1] - c1) < np.linalg.norm(Y[1] - c0)


def test_manifold_neighbour_preservation():
    assert mf.neighbour_preservation([0, 1, 2, 10], [0, 1, 10, 2], 1).tolist() == [1, 1, 0, 0]
    X = np.random.default_rng(0).normal(size=(50, 3))
    assert mf.neighbour_preservation(X, X * 3, 5) == approx(np.ones(50))


def test_manifold_group_spread():
    s = mf.group_spread([[0, 0], [2, 0], [0, 0], [0, 4]], ["a", "a", "b", "b"])
    assert s == {"a": approx(1), "b": approx(2)}


_L5 = [[0, 2], [0, 1], [0, 0], [1, 0], [2, 0]]                       # an L of five points, 1 apart along the L


def _tab(v):                                                          # three patients' distances (d01, d02, d12) → table
    T = np.zeros((3, 3))
    T[0, 1], T[0, 2], T[1, 2] = v
    return T + T.T


def _absr(A, B):                                                      # |correlation| column by column (maps agree up to sign)
    A, B = np.asarray(A).reshape(len(A), -1), np.asarray(B).reshape(len(B), -1)
    return np.array([abs(np.corrcoef(A[:, j], B[:, j])[0, 1]) for j in range(A.shape[1])])


def test_manifold_geodesic_distances():
    g = mf.geodesic_distances(_L5, 2)
    assert g["G"][0, 4] == approx(4) and g["components"] == 1 and (g["W"] > 0).sum() // 2 == 6
    assert sorted(set(g["W"][g["W"] > 0].round(12))) == [1, 2] and np.allclose(g["G"], g["G"].T)
    assert math.dist(_L5[0], _L5[4]) == approx(2.828427, abs=1e-6)
    assert mf.geodesic_distances([[0], [1], [10], [11]], 1)["components"] == 2


def test_manifold_classical_mds():
    f = mf.classical_mds([[0, 1, 3], [1, 0, 2], [3, 2, 0]], 1)
    assert f["values"][0] == approx(42 / 9) and f["values"][1:] == approx([0, 0], abs=1e-12)
    assert np.abs(f["Y"].ravel()) == approx([4 / 3, 1 / 3, 5 / 3]) and _absr(f["Y"], [0, 1, 3])[0] == approx(1)
    from sklearn import manifold  # the same map as scikit-learn's, up to sign
    if not hasattr(manifold, "ClassicalMDS"):
        pytest.skip("this scikit-learn has no ClassicalMDS")
    X = np.random.default_rng(0).normal(size=(80, 4))
    f = mf.classical_mds(np.linalg.norm(X[:, None] - X[None], axis=2), 2)
    assert np.abs(np.abs(f["Y"]) - np.abs(manifold.ClassicalMDS(2).fit_transform(X))).max() < 1e-8


def test_manifold_mds_place():
    p = np.arange(5.0)
    f = mf.classical_mds(np.abs(p[:, None] - p[None]), 1)
    assert f["values"][0] == approx(10) and np.abs(f["Y"].ravel()) == approx([2, 1, 0, 1, 2], abs=1e-12)
    y = mf.mds_place(f, [[5, 4, 3, 2, 1]]).ravel()[0]
    assert abs(y) == approx(3) and np.sign(y) == np.sign(f["Y"][4, 0])
    assert mf.mds_place(f, np.abs(p[:, None] - p[None])) == approx(f["Y"])          # a fitted patient lands on itself


def test_manifold_isomap():
    f = mf.isomap(_L5, 2, 1)
    assert f["values"][0] == approx(10) and np.abs(f["Y"].ravel()) == approx([2, 1, 0, 1, 2], abs=1e-12)
    with pytest.raises(ValueError):
        mf.isomap([[0], [1], [10], [11]], 1)
    from sklearn.datasets import make_swiss_roll  # the same map as scikit-learn's Isomap
    from sklearn.manifold import Isomap
    X = make_swiss_roll(300, noise=0.2, random_state=0)[0]
    sk = Isomap(n_neighbors=8, n_components=2, path_method="D", eigen_solver="dense").fit(X)
    assert np.abs(np.abs(mf.isomap(X, 8)["Y"]) - np.abs(sk.embedding_)).max() < 1e-8


def test_manifold_isomap_place():
    f = mf.isomap(_L5, 2, 1)
    y = mf.isomap_place(_L5, f, [[3, 0]], 1).ravel()[0]
    assert abs(y) == approx(3) and np.sign(y) == np.sign(f["Y"][4, 0])
    from sklearn.datasets import make_swiss_roll
    from sklearn.manifold import Isomap
    X = make_swiss_roll(300, noise=0.2, random_state=0)[0]
    sk = Isomap(n_neighbors=8, n_components=2, path_method="D", eigen_solver="dense").fit(X)
    new = X[:20] + 0.05
    assert np.abs(np.abs(mf.isomap_place(X, mf.isomap(X, 8), new, 8)) - np.abs(sk.transform(new))).max() < 1e-8


def test_manifold_lle_weights():
    assert mf.lle_weights([[0], [3]], [[1]], 2, reg=1e-12)[1][0] == approx([2 / 3, 1 / 3])
    for reg in (1e-6, 0.3, 100):
        assert mf.lle_weights([[-1], [1]], [[0]], 2, reg=reg)[1][0] == approx([0.5, 0.5])
    X = np.random.default_rng(0).normal(size=(40, 3))                     # rows sum to 1; reg → ∞ gives 1/k
    idx, w = mf.lle_weights(X, X, 6, reg=1e-3, loo=True)
    assert w.sum(1) == approx(np.ones(40)) and np.all(idx != np.arange(40)[:, None])
    assert mf.lle_weights(X, X, 6, reg=1e9, loo=True)[1] == approx(np.full((40, 6), 1 / 6), abs=1e-6)


def test_manifold_lle():
    f = mf.lle(np.arange(5.0), 2, 1, reg=1e-9)
    assert f["W"][0, 1:3] == approx([2, -1], abs=1e-6) and f["W"][2, [1, 3]] == approx([0.5, 0.5], abs=1e-6)
    assert f["values"][0] == approx(0, abs=1e-9) and _absr(f["Y"], np.arange(5.0))[0] == approx(1)
    from sklearn.datasets import make_swiss_roll  # the same map as scikit-learn's LLE
    from sklearn.manifold import LocallyLinearEmbedding
    X = make_swiss_roll(300, noise=0.2, random_state=0)[0]
    sk = LocallyLinearEmbedding(n_neighbors=10, n_components=2, reg=1e-3, eigen_solver="dense").fit(X)
    assert np.abs(np.abs(mf.lle(X, 10)["Y"]) - np.abs(sk.embedding_)).max() < 1e-6


def test_manifold_lle_place():
    assert mf.lle_place([0, 3], [[0], [10]], [1], 2, reg=1e-12).ravel() == approx([10 / 3])
    from sklearn.datasets import make_swiss_roll
    from sklearn.manifold import LocallyLinearEmbedding
    X = make_swiss_roll(300, noise=0.2, random_state=0)[0]
    sk = LocallyLinearEmbedding(n_neighbors=10, n_components=2, reg=1e-3, eigen_solver="dense").fit(X)
    new = X[:20] + 0.05
    assert np.abs(np.abs(mf.lle_place(X, mf.lle(X, 10)["Y"], new, 10)) - np.abs(sk.transform(new))).max() < 1e-6


def test_manifold_laplacian_eigenmaps():
    e = mf.laplacian_eigenmaps([0, 1, 3, 6], 1, None, 1)
    assert e["values"] == approx([0.5]) and e["degree"] == approx([1, 2, 2, 1])
    assert (e["Y"].ravel() / e["Y"][0, 0]) == approx([1, 0.5, -0.5, -1])
    from sklearn.datasets import make_swiss_roll  # scikit-learn's spectral_embedding on the same W
    from sklearn.manifold import spectral_embedding
    X = make_swiss_roll(300, noise=0.2, random_state=0)[0]
    e = mf.laplacian_eigenmaps(X, 10, 1.5)
    sk = spectral_embedding(e["W"], n_components=2, eigen_solver="lobpcg", random_state=0, drop_first=True)
    assert _absr(e["Y"], sk) == approx([1, 1], abs=1e-6)


def test_manifold_eigenmaps_place():
    e = mf.laplacian_eigenmaps([0, 1, 3, 6], 1, None, 1)
    assert mf.eigenmaps_place([0, 1, 3, 6], e, [-1]).ravel() == approx(e["Y"][0] / 0.5)
    X = np.random.default_rng(3).normal(size=(200, 3)); X[100:] += 8     # two far groups: a new member lands with its own
    e = mf.laplacian_eigenmaps(X, 8, 2.0)
    Y = mf.eigenmaps_place(X, e, X[[0, 150]] + 0.01)
    c0, c1 = e["Y"][:100].mean(0), e["Y"][100:].mean(0)
    assert np.linalg.norm(Y[0] - c0) < np.linalg.norm(Y[0] - c1) and np.linalg.norm(Y[1] - c1) < np.linalg.norm(Y[1] - c0)


def test_manifold_shepard():
    s = mf.shepard(_tab([1, 2, 3]), _tab([2, 4, 6]))
    assert s["stress"] == approx(0, abs=1e-9) and s["scale"] == approx(0.5) and s["rank"] == approx(1)
    s = mf.shepard(_tab([1, 2, 3]), _tab([1, 3, 2]))
    assert s["stress"] == approx(math.sqrt(1 - 169 / 196)) == approx(0.371154, abs=1e-6)
    assert s["scale"] == approx(13 / 14) and s["rank"] == approx(0.5)


def test_manifold_alignment_matrix():
    A = mf.alignment_matrix([np.array([0, 1, 2, 10.]), np.array([0, 1, 10, 2.])], 1)
    assert A == approx(np.array([[1, 0.5], [0.5, 1]]))
    X = np.random.default_rng(0).normal(size=(60, 3))
    B = mf.alignment_matrix([X, X * 3 + 1, X[:, ::-1]], 5)
    assert B == approx(np.ones((3, 3)))                                    # rescaled, shifted, reordered columns: same neighbours
    assert mf.alignment_matrix([X, X[:, :2]], 5)[0, 1] == approx(mf.neighbour_preservation(X, X[:, :2], 5).mean())


def test_manifold_rp_matrix():
    assert mf.rp_matrix(4, 1, seed=0).ravel() == approx([1.764052, 0.400157, 0.978738, 2.240893], abs=1e-6)
    from sklearn.random_projection import GaussianRandomProjection  # entry for entry scikit-learn's matrix
    X = np.random.default_rng(0).normal(size=(10, 15))
    assert mf.rp_matrix(15, 5, seed=7) == approx(GaussianRandomProjection(5, random_state=7).fit(X).components_)
    S = mf.rp_matrix(200, 2, "sparse", s=3, seed=1)
    assert set(np.round(np.unique(S), 6)) <= {0.0, 1.224745, -1.224745}
    assert np.mean(S == 0) == approx(2 / 3, abs=0.05)                     # two thirds zero at s = 3
    G = np.mean([R.T @ R for R in (mf.rp_matrix(3, 4, seed=s) for s in range(4000))], 0)
    assert G == approx(np.eye(3), abs=0.05)                                 # E RᵀR = I
    with pytest.raises(ValueError):
        mf.rp_matrix(3, 2, kind="dense")


def test_manifold_rp_transform():
    assert mf.rp_transform([[1, 2, 3]], [[1, 0, -1], [0, 1, 0]]).tolist() == [[-2, 2]]


def test_manifold_jl_min_dim():
    assert mf.jl_min_dim(4, 0.5) == 67 and mf.jl_min_dim(1000, 0.5) == 332
    assert 48 * math.log(4) == approx(66.54, abs=0.01) and 48 * math.log(1000) == approx(331.57, abs=0.01)
    from sklearn.random_projection import johnson_lindenstrauss_min_dim  # scikit-learn truncates: one lower here
    assert johnson_lindenstrauss_min_dim(1000, eps=0.5) + 1 == mf.jl_min_dim(1000, 0.5)
    assert mf.jl_min_dim([4, 1000], [0.5, 0.5]).tolist() == [67, 332]
    with pytest.raises(ValueError):
        mf.jl_min_dim(10, 1.0)


def test_manifold_rp_ratio_law():
    assert mf.rp_ratio_law(1).cdf(4) == approx(0.954500, abs=1e-6)
    assert mf.rp_ratio_law(2).median() == approx(math.log(2)) == approx(0.693147, abs=1e-6)
    assert mf.rp_ratio_law(5).mean() == approx(1) and mf.rp_ratio_law(5).var() == approx(2 / 5)
    x = np.array([3.0, -1.0, 0.5, 2.0])                                     # one pair, 20,000 Gaussian matrices, k = 3
    r = np.array([np.sum((mf.rp_matrix(4, 3, seed=s) @ x) ** 2) for s in range(20000)]) / (x @ x)
    assert np.mean(r <= mf.rp_ratio_law(3).median()) == approx(0.5, abs=0.015) and r.var() == approx(2 / 3, rel=0.08)


def test_manifold_rp_within():
    assert mf.rp_within(1, 1) == approx(math.erf(1)) == approx(0.842701, abs=1e-6)
    w = mf.rp_within([1, 15, 332], 0.5)
    assert np.all(np.diff(w) > 0) and w[2] > 1 - 2 * math.exp(-332 * (1 / 12) / 2)   # Chernoff floor


def test_manifold_squared_distance_ratios():
    assert mf.squared_distance_ratios([[0, 0], [3, 4], [6, 8]], [[0], [3], [6]]) == approx([0.36, 0.36, 0.36])
    r = mf.squared_distance_ratios([[0, 0], [0, 0], [1, 0]], [[0], [1], [2]])
    assert np.isnan(r[0]) and r[1:] == approx([4, 1])


def test_manifold_neighbour_overlap():
    assert mf.neighbour_overlap([[1, 2], [3, 4]], [[2, 5], [6, 7]]).tolist() == [0.5, 0.0]
    assert mf.neighbour_overlap([[1, 2, 3]], [[3, 1, 2]]).tolist() == [1.0]


def test_manifold_spread_gain():
    S = np.diag([3.0, 1.0])
    assert mf.spread_gain(S, [[1, 0]]) == approx(0.75) and mf.spread_gain(S, [[2, 0]]) == approx(3)
    assert mf.spread_gain(S, [[0, 1], [1, 0]]) == approx(1)
    C = np.array([[2.0, 0.5, 0], [0.5, 1, 0], [0, 0, 3]])                     # E over Gaussian R is 1 for any S
    assert np.mean([mf.spread_gain(C, mf.rp_matrix(3, 2, seed=s)) for s in range(4000)]) == approx(1, abs=0.03)


# ── autoencoders (08.04.01) ─────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import autoencoders as aen  # noqa: E402


def _hand_ae(kind="ae"):
    """The hand-derived linear model of the docstrings: mean 0, scale 1, encoder [[1], [0]], decoder [[1, 0]]."""
    m = aen.ae_init([[0.0, 0.0], [2.0, 2.0]], 1, kind=kind)
    m["mean"], m["scale"] = np.zeros(2), 1.0
    m["enc"] = [[np.array([[1.0], [0.0]]), np.zeros(1)]]
    m["dec"] = [[np.array([[1.0, 0.0]]), np.zeros(2)]]
    return m


def _numeric_grad(f, params, h=1e-6):
    out = []
    for p in params:
        g = np.zeros_like(p)
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + h
            up = f()
            p[idx] = old - h
            g[idx] = (up - f()) / (2 * h)
            p[idx] = old
        out.append(g)
    return out


def test_autoencoders_adam_step():
    theta, state = [np.array([1.0])], {}
    aen.adam_step(theta, [np.array([2.0])], state, lr=0.1)
    assert theta[0][0] == approx(0.9, abs=1e-8) and state["t"] == 1
    aen.adam_step(theta, [np.array([2.0])], state, lr=0.1)
    assert theta[0][0] == approx(0.8, abs=1e-8)
    w = [np.array([1.0, 1.0])]                                     # the first step is lr·sign(g), whatever |g|
    aen.adam_step(w, [np.array([1e-3, -50.0])], {}, lr=0.01)
    assert w[0] == approx([0.99, 1.01], abs=1e-6)


def test_autoencoders_ae_init():
    m = aen.ae_init([[0, 0], [2, 2]], 1)
    assert m["mean"].tolist() == [1, 1] and m["scale"] == approx(1)
    assert m["enc"][0][0].shape == (2, 1) and m["dec"][0][0].shape == (1, 2)
    assert not m["enc"][0][1].any() and not m["dec"][0][1].any()
    assert aen.ae_init([[0, 0], [2, 2]], 1, kind="vae")["enc"][0][0].shape == (2, 2)
    deep = aen.ae_init(np.zeros((3, 5)) + np.arange(5), 2, hidden=4)
    assert [W.shape for W, _ in deep["enc"] + deep["dec"]] == [(5, 4), (4, 2), (2, 4), (4, 5)]


def test_autoencoders_ae_loss_grad():
    out = aen.ae_loss_grad(_hand_ae(), [[1.0, 2.0]])
    assert out["loss"] == approx(2) and out["z"].ravel().tolist() == [1] and out["rebuild"].tolist() == [[1, 0]]
    dWe, dbe, dWd, dbd = out["grads"]
    assert dWd.tolist() == [[0, -2]] and dbd.tolist() == [0, -2] and not dWe.any() and not dbe.any()
    rng = np.random.default_rng(0)                                 # back-propagation equals finite differences
    X = rng.normal(size=(7, 5))
    m = aen.ae_init(X, 2, hidden=4, seed=1)
    for layer in m["enc"] + m["dec"]:
        layer[1][:] = rng.normal(size=layer[1].shape) * 0.1
    P = [a for layer in m["enc"] + m["dec"] for a in layer]
    num = _numeric_grad(lambda: aen.ae_loss_grad(m, X, weight_decay=0.01)["loss"], P)
    for g, n in zip(aen.ae_loss_grad(m, X, weight_decay=0.01)["grads"], num):
        assert g == approx(n, abs=1e-7)


def test_autoencoders_ae_fit():
    X = np.array([[1, 1], [-1, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]], float)
    f = aen.ae_fit(X, 1, n_epochs=2000, lr=0.01, batch_size=6)
    assert f["history"]["train"][-1] == approx(1 / 3, abs=1e-6)
    d = f["dec"][0][0][0] / np.linalg.norm(f["dec"][0][0][0])
    assert abs(d @ np.array([1, 1]) / np.sqrt(2)) == approx(1, abs=1e-6)
    from sklearn.decomposition import PCA  # on random data: PCA's rebuild error and subspace

    from shared.methods import decomposition as dc
    Z = np.random.default_rng(3).normal(size=(300, 6)) @ np.diag([3, 2, 1.5, 0.5, 0.3, 0.1])
    g = aen.ae_fit(Z, 2, n_epochs=400, lr=0.01, batch_size=50)
    p = PCA(2).fit(Z)
    assert g["history"]["train"][-1] == approx(np.mean((p.inverse_transform(p.transform(Z)) - Z) ** 2), rel=1e-3)
    assert dc.subspace_overlap(g["dec"][0][0], p.components_) == approx(1, abs=1e-4)
    h = aen.ae_fit(Z[:200], 2, hidden=8, n_epochs=30, X_val=Z[200:], keep_best=True)
    assert h["history"]["val"][h["history"]["best_epoch"]] == min(h["history"]["val"])
    assert np.mean((aen.ae_decode(h, aen.ae_encode(h, Z[200:])) - Z[200:]) ** 2) == approx(min(h["history"]["val"]))


def test_autoencoders_ae_encode():
    m = _hand_ae()
    assert aen.ae_encode(m, [[1, 2], [3, -5]]).ravel().tolist() == [1, 3]


def test_autoencoders_ae_decode():
    m = _hand_ae()
    assert aen.ae_decode(m, [[1], [-2]]).tolist() == [[1, 0], [-2, 0]]


def test_autoencoders_rebuild_gaps():
    m = _hand_ae()
    g = aen.rebuild_gaps(m, [[1, 2], [5, 0]])
    assert g.tolist() == [[0, 4], [0, 0]] and g[0].mean() == approx(aen.ae_loss_grad(m, [[1, 2]])["loss"])
    X = np.random.default_rng(0).normal(size=(40, 3))              # a tanh network's rebuild is bounded: the gap keeps growing
    net = aen.ae_fit(X, 2, hidden=4, n_epochs=5)
    far = [aen.rebuild_gaps(net, t * np.ones((1, 3))).mean() for t in (10, 100, 1000)]
    assert far[0] < far[1] < far[2] and far[2] / 1000 ** 2 == approx(1, abs=0.05)


def _copy_first(book=None):
    m = {"kind": "ae", "k": 1, "hidden": 0, "mean": np.zeros(2), "scale": 1.0,
         "enc": [[np.array([[1.0], [0.0]]), np.zeros(1)]], "dec": [[np.array([[1.0, 0.0]]), np.zeros(2)]]}
    if book is not None:
        m.update(kind="vq", slots=1, dim=1, book=np.array(book, float))
    return m


def test_autoencoders_dae_loss_grad():
    m = _copy_first()
    o = aen.dae_loss_grad(m, [[2.0, 2.0]], [[1.0, 2.0]])
    assert o["loss"] == pytest.approx(2.5)
    for g, want in zip(o["grads"], ([[2], [2]], [1], [[2, -4]], [1, -2])):
        np.testing.assert_allclose(g, want)
    X = np.random.default_rng(0).normal(size=(6, 5))
    f = aen.ae_init(X, 2, 4)
    a, b = aen.dae_loss_grad(f, X, X), aen.ae_loss_grad(f, X)
    assert a["loss"] == pytest.approx(b["loss"])
    np.testing.assert_allclose(a["grads"][0], b["grads"][0])


def test_autoencoders_dae_fit():
    r = np.random.default_rng(0)
    x = r.normal(size=(4000, 1))
    m = aen.dae_fit(x, 1.0, 1, n_epochs=40, lr=0.01, X_val=r.normal(size=(500, 1)), keep_best=True)
    slope = (aen.ae_decode(m, aen.ae_encode(m, [[1.0]])) - aen.ae_decode(m, aen.ae_encode(m, [[-1.0]])))[0, 0] / 2
    assert slope == pytest.approx(0.5, abs=0.05)
    t, g = r.normal(size=(20000, 1)), r.normal(size=(20000, 1))
    assert np.mean((aen.ae_decode(m, aen.ae_encode(m, t + g)) - t) ** 2) == pytest.approx(0.5, abs=0.03)


def test_autoencoders_vae_bounds():
    m = {"kind": "vae", "k": 1, "hidden": 0, "mean": np.zeros(1), "scale": 1.0,
         "enc": [[np.array([[0.5, 0.0]]), np.array([0.0, np.log(0.5)])]], "dec": [[np.array([[1.0]]), np.zeros(1)]]}
    o = aen.vae_bounds(m, [[1.0]], 1.0, n_draws=20000)
    assert o["kl"][0] == pytest.approx(0.221574, abs=1e-6)
    assert o["fit"][0] == pytest.approx(-1.293939, abs=0.02)
    assert o["iw"][0] == pytest.approx(-1.515512, abs=1e-6)          # exact posterior: every weight equals p(x)
    m["enc"][0][1][1] = 0.0                                          # too wide a cloud: the ELBO drops, 'iw' does not
    o = aen.vae_bounds(m, [[1.0]], 1.0, n_draws=20000)
    assert o["elbo"][0] < -1.6 and o["iw"][0] == pytest.approx(-1.515512, abs=0.02)


def test_autoencoders_vq_nearest():
    book = [[0, 0], [2, 0]]
    assert aen.vq_nearest([[0.9, 0], [1.2, 5], [1, 0]], book).tolist() == [0, 1, 0]
    r = np.random.default_rng(0)
    Z, B = r.normal(size=(7, 3, 2)), r.normal(size=(5, 2))
    assert (aen.vq_nearest(Z, B) == np.argmin(((Z[:, :, None] - B) ** 2).sum(-1), -1)).all()


def test_autoencoders_vq_init():
    X = np.random.default_rng(0).normal(size=(30, 5))
    m = aen.vq_init(X, 3, 16, dim=2)
    assert m["enc"][-1][0].shape == (5, 6) and m["book"].shape == (16, 2)
    Z = aen.ae_encode(m, X).reshape(-1, 2)
    assert all(np.any(np.all(np.isclose(Z, b), 1)) for b in m["book"])


def test_autoencoders_vq_loss_grad():
    m = _copy_first([[0], [2]])
    o = aen.vq_loss_grad(m, [[1.5, 0.0]])
    assert o["idx"].tolist() == [[1]] and o["loss"] == pytest.approx(0.28125) and o["mse"] == pytest.approx(0.125)
    np.testing.assert_allclose(o["grads"][0], [[0.5625], [0]])
    np.testing.assert_allclose(o["grads"][2], [[1, 0]])
    np.testing.assert_allclose(o["book_grad"], [[0], [0.5]])
    # decoder and codebook gradients against finite differences (the encoder's is a surrogate, so not checked this way)
    X = np.random.default_rng(1).normal(size=(8, 5))
    m = aen.vq_init(X, 2, 4, dim=2, hidden=3)
    o = aen.vq_loss_grad(m, X)
    W, h = m["dec"][0][0], 1e-6
    base = lambda: aen.vq_loss_grad(m, X)["mse"] / m["scale"] ** 2
    W[1, 2] += h; up = base(); W[1, 2] -= 2 * h; dn = base(); W[1, 2] += h
    assert o["grads"][4][1, 2] == pytest.approx((up - dn) / (2 * h), rel=1e-4)


def test_autoencoders_vq_encode():
    assert aen.vq_encode(_copy_first([[0], [2]]), [[1.5, 0], [0.4, 7]]).tolist() == [[1], [0]]


def test_autoencoders_vq_decode():
    m = _copy_first([[0], [2]])
    np.testing.assert_allclose(aen.vq_decode(m, [[0], [1]]), [[0, 0], [2, 0]])


def test_autoencoders_vq_fit():
    X = np.array([[0.0, 0], [2, 2], [0, 0], [2, 2]])
    m = aen.vq_fit(X, 1, 2, dim=1, n_epochs=800, lr=0.02, batch_size=4)
    idx = aen.vq_encode(m, X).ravel()
    assert idx[0] == idx[2] != idx[1] == idx[3]
    assert np.mean((aen.vq_decode(m, idx) - X) ** 2) < 1e-3 and m["history"]["used"][-1] == 2


def test_autoencoders_kl_normal():
    assert aen.kl_normal([0, 1, 0], [0, 0, math.log(4)]) == approx([0, 0.5, 0.806853], abs=1e-6)
    rng = np.random.default_rng(0)                                 # Monte Carlo: E_q[log q − log p]
    z = 0.7 + 0.5 * rng.standard_normal(400000)
    mc = np.mean(-0.5 * ((z - 0.7) / 0.5) ** 2 - math.log(0.5) + 0.5 * z ** 2)
    assert aen.kl_normal(0.7, math.log(0.25)) == approx(mc, abs=5e-3)


def test_autoencoders_vae_loss_grad():
    m = aen.ae_init([[0.0], [2.0]], 1, kind="vae")
    m["mean"], m["scale"] = np.zeros(1), 1.0
    m["enc"], m["dec"] = [[np.array([[1.0, 0.0]]), np.zeros(2)]], [[np.array([[1.0]]), np.zeros(1)]]
    out = aen.vae_loss_grad(m, [[1.0]], [[1.0]], sigma=1.0)
    assert out["z"].item() == 2 and out["kl"].item() == approx(0.5)
    assert out["rebuild"].item() == approx(0.5 + 0.5 * math.log(2 * math.pi)) and out["loss"] == approx(1.918939, abs=1e-6)
    rng = np.random.default_rng(0)                                 # fixed σ and calibrated σ both match finite differences
    X, eps = rng.normal(size=(7, 5)), rng.normal(size=(7, 2))
    v = aen.ae_init(X, 2, hidden=4, kind="vae", seed=2)
    P = [a for layer in v["enc"] + v["dec"] for a in layer]
    for sig in (0.7, None):
        num = _numeric_grad(lambda: aen.vae_loss_grad(v, X, eps, 1.3, sig)["loss"], P)
        for g, n in zip(aen.vae_loss_grad(v, X, eps, 1.3, sig)["grads"], num):
            assert g == approx(n, abs=1e-6)


def test_autoencoders_vae_fit():
    rng = np.random.default_rng(0)
    t = rng.normal(size=500)
    X = np.c_[t, t] + 0.01 * rng.normal(size=(500, 2))
    f = aen.vae_fit(X, 2, n_epochs=300, lr=0.01, batch_size=50)
    kl = np.sort(f["kl_dims"])
    assert kl[1] > 1 and kl[0] < 0.01                              # one code number carries the patients, one collapses
    assert f["history"]["train"][-1] < 0.01 * X.var(0).mean() and f["sigma"] > 0


def test_autoencoders_vae_posterior():
    m = aen.ae_init([[0.0], [2.0]], 1, kind="vae")
    m["mean"], m["scale"] = np.zeros(1), 1.0
    m["enc"] = [[np.array([[1.0, 0.0]]), np.zeros(2)]]
    mu, lv = aen.vae_posterior(m, [[1.0], [-3.0]])
    assert mu.ravel().tolist() == [1, -3] and lv.ravel().tolist() == [0, 0]


def test_autoencoders_traverse():
    assert aen.traverse(_hand_ae(), 0, [-1, 0, 2]).tolist() == [[-1, 0], [0, 0], [2, 0]]
    m = aen.ae_init(np.random.default_rng(0).normal(size=(5, 3)), 2, hidden=3)
    T = aen.traverse(m, 1, [0.5], base=[0.2, 9.0])
    assert T == approx(aen.ae_decode(m, [[0.2, 0.5]]))


def test_autoencoders_signal_kept():
    assert aen.signal_kept([[1, 0], [2, 2]], [[0, 0], [0, 0]], [[0.5, 3], [2, 2]], [[0, 0], [0, 0]]) == approx([0.5, 1])
    assert np.isnan(aen.signal_kept([[1, 1]], [[1, 1]], [[0, 0]], [[0, 0]])[0])


# ── selection ───────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import selection as sel  # noqa: E402

_SX, _SY = np.array([0, 1, 2, 3, 2, 3, 4, 5], float), np.array([0, 0, 0, 0, 1, 1, 1, 1])


def test_selection_filter_scores():
    u = np.array([2, 2, 3, 3, 0, 1, 4, 5], float)                  # both ends ill: no correlation, one full bit
    X = np.c_[_SX, u, np.ones(8)]
    assert sel.filter_scores(X, _SY) == approx([2 / 3, 0, 0], abs=1e-12)
    assert sel.filter_scores(X, _SY, "mi", n_bins=4) == approx([0.5, 1, 0], abs=1e-12)
    with pytest.raises(ValueError):
        sel.filter_scores(X, _SY, "chi2")


def test_selection_shift_correlation():
    assert sel.shift_correlation(2, 0.5) == approx(math.sqrt(0.5)) and sel.shift_correlation(0, 0.15) == 0
    rng = np.random.default_rng(0)                                 # a large sample's correlation agrees
    y = rng.binomial(1, 0.15, 400000)
    assert sel.shift_correlation(0.5, 0.15, 2.0) == approx(np.corrcoef(0.5 * y + 2 * rng.normal(size=400000), y)[0, 1], abs=5e-3)
    assert sel.shift_correlation([2, 0], 0.5) == approx([math.sqrt(0.5), 0])


def test_selection_cv_logistic_auc():
    every = np.arange(8)
    assert sel.cv_logistic_auc(_SX[:, None], _SY, [0], [(every, every)] * 2) == 0.875
    assert sel.cv_logistic_auc(_SX[:, None], _SY, [], [(every, every)]) == 0.5
    from sklearn.linear_model import LogisticRegression  # the same folds scored with scikit-learn's unpenalised fit
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.3, 300)
    X = rng.normal(size=(300, 4)) + y[:, None] * [1, 0.5, 0, 0]
    folds = ev.stratified_kfold_indices(y, 5, seed=0)
    want = np.mean([roc_auc_score(y[te], LogisticRegression(C=1e10, tol=1e-10, max_iter=1000).fit(X[tr][:, [0, 1]], y[tr]).decision_function(X[te][:, [0, 1]]))
                    for tr, te in folds])
    assert sel.cv_logistic_auc(X, y, [0, 1], folds) == approx(want, abs=1e-3)


def test_selection_forward_selection():
    V = {(0,): 3, (1,): 3, (2,): 0, (0, 1): 3, (0, 2): 5, (1, 2): 4, (0, 1, 2): 5}
    out = sel.forward_selection(lambda c: V[tuple(sorted(c))], 3)
    assert out == {"order": [0, 2, 1], "scores": [3, 5, 5]}
    assert sel.forward_selection(lambda c: V[tuple(sorted(c))], 3, 1) == {"order": [0], "scores": [3]}


def test_selection_l1_entry_order():
    out = sel.l1_entry_order(_SX[:, None], _SY, n_lams=5)
    assert out["lam_max"] == approx(1 / 3) and out["order"] == [0] and out["entry"][0] < 1 / 3
    rng = np.random.default_rng(2)                                 # the copy of a test already in waits behind a new test
    y = rng.binomial(1, 0.3, 2000)
    a, b = rng.normal(size=2000) + 1.6 * y, rng.normal(size=2000) + 1.2 * y
    X = np.c_[a + 0.5 * rng.normal(size=2000), rng.normal(size=2000), b, a]
    out = sel.l1_entry_order(X, y)
    assert out["order"][:2] == [3, 2] and np.argsort(-sel.filter_scores(X, y))[1] == 0
    assert out["order"][0] == int(np.argmax(sel.filter_scores(X, y))) and out["path"].shape == (60, 4)


def test_selection_shadow_columns():
    X = np.c_[_SX, np.ones(8), np.arange(8)]
    S = sel.shadow_columns(X, seed=3)
    assert np.sort(S, 0) == approx(np.sort(X, 0)) and (S[:, 1] == 1).all() and not (S == X).all()


def test_selection_binomial_tail():
    assert sel.binomial_tail(2, 2) == 0.25 and sel.binomial_tail([0, 1, 2], 2) == approx([1, 0.75, 0.25])
    from scipy.stats import binom
    assert sel.binomial_tail(np.arange(21), 20) == approx(binom.sf(np.arange(21) - 1, 20, 0.5))


def test_selection_shadow_select():
    out = sel.shadow_select(np.c_[_SX, _SX], _SY, lambda X, y: np.array([3, 0, 1, 1]), n_rounds=8)
    assert out["hits"].tolist() == [8, 0] and out["keep"].tolist() == [True, False] and out["drop"].tolist() == [False, True]
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.5, 400)
    X = np.c_[rng.normal(size=400) + y, rng.normal(size=(400, 3))]
    out = sel.shadow_select(X, y, sel.filter_scores)
    assert out["keep"].tolist() == [True, False, False, False] and out["real"].shape == (20, 4) and out["bar"].shape == (20,)


# ── association ─────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import association as asn  # noqa: E402

_FIVE = [{"a", "b", "c"}, {"a", "b"}, {"a", "c"}, {"b", "c"}, {"a", "b", "c"}]


def test_association_basket_matrix():
    X, names = asn.basket_matrix([{"a", "b"}, {"b"}, set()])
    assert names == ["a", "b"] and X.astype(int).tolist() == [[1, 1], [0, 1], [0, 0]]
    X, names = asn.basket_matrix([["a", "z"], ["b"]], ["b", "a"])        # the given order, and z is dropped
    assert names == ["b", "a"] and X.astype(int).tolist() == [[0, 1], [1, 0]]


def test_association_rule_measures():
    assert asn.rule_measures(10, 4, 5, 3) == approx({"support": 0.3, "confidence": 0.75, "lift": 1.5})
    assert asn.rule_measures(10, 4, 8, 3)["lift"] == approx(0.9375)
    out = asn.rule_measures(10, np.array([4, 5]), np.array([5, 4]), 3)   # lift is symmetric, confidence is not
    assert out["lift"] == approx([1.5, 1.5]) and out["confidence"] == approx([0.75, 0.6])


def test_association_interest_measures():
    out = asn.interest_measures(10, 4, 5, np.array([3, 4, 1, 2]))
    assert out["leverage"] == approx([0.1, 0.2, -0.1, 0]) and out["conviction"] == approx([2, np.inf, 2 / 3, 1])
    assert out["zhang"] == approx([1 - (2 / 6) / (3 / 4), 0.2 / 0.24, (1 / 4) / (4 / 6) - 1, 0])
    assert asn.interest_measures(10, 4, 4, 4)["zhang"] == 1 and asn.interest_measures(10, 4, 5, 0)["zhang"] == -1    # never without A; never with A
    assert asn.interest_measures(10, 10, 5, 5) == approx({"leverage": 0, "conviction": 1, "zhang": 0})                # A is everybody
    assert math.isnan(asn.interest_measures(10, 4, 10, 4)["conviction"])                                             # everybody has C
    rng = np.random.default_rng(0)
    n_a = rng.integers(1, 200, 500)
    n_ac = rng.binomial(n_a, rng.random(500))
    n, n_c = 400, n_ac + rng.binomial(400 - n_a, rng.random(500))
    out, rest = asn.interest_measures(n, n_a, n_c, n_ac), asn.rule_measures(n, n_a, n_c, n_ac)
    c, q, p, a = n_ac / n_a, (n_c - n_ac) / (n - n_a), n_c / n, n_a / n
    k = np.maximum(c, q) > 0
    assert out["leverage"] == approx(a * (c - p)) and out["zhang"][k] == approx(((c - q) / np.maximum(np.maximum(c, q), 1e-9))[k])
    up = k & (c > p)
    assert out["zhang"][up] == approx(((1 - 1 / np.maximum(rest["lift"], 1e-9)) / (1 - a))[up])
    prob = asn.interest_measures(1, a, p, a * c)                                                                     # probabilities, n = 1
    assert all(prob[m] == approx(out[m], nan_ok=True) for m in out)
    n_ac = np.minimum(n_a, 150)                                                                                       # one fixed C: one ranking
    out, rest = asn.interest_measures(n, n_a, 150, n_ac), asn.rule_measures(n, n_a, 150, n_ac)
    assert np.array_equal(np.argsort(-out["conviction"], kind="stable"), np.argsort(-rest["lift"], kind="stable"))
    assert np.array_equal(np.argsort(-rest["confidence"], kind="stable"), np.argsort(-rest["lift"], kind="stable"))


def test_association_apriori():
    X, names = asn.basket_matrix(_FIVE)
    out = asn.apriori(X, names, 0.6)
    assert out["count"] == {("a",): 4, ("b",): 4, ("c",): 4, ("a", "b"): 3, ("a", "c"): 3, ("b", "c"): 3}
    assert out["levels"][2] == dict(k=3, joined=1, pruned=0, counted=1, frequent=0) and out["min_count"] == 3
    out = asn.apriori(X, names, 0.8)
    assert set(out["count"]) == {("a",), ("b",), ("c",)} and [l["counted"] for l in out["levels"]] == [3, 3]
    from itertools import combinations  # every subset counted the slow way agrees
    rng = np.random.default_rng(0)
    X = rng.random((300, 8)) < rng.uniform(0.3, 0.8, 8)
    names = list("abcdefgh")
    slow = {tuple(names[j] for j in s): int(X[:, list(s)].all(1).sum()) for k in range(1, 9) for s in combinations(range(8), k)}
    out = asn.apriori(X, names, 0.1)
    assert out["count"] == {s: c for s, c in slow.items() if c >= 30}
    assert all(l["joined"] == l["pruned"] + l["counted"] for l in out["levels"]) and sum(l["pruned"] for l in out["levels"]) > 0
    assert asn.apriori(X, names, 0.1, max_len=2)["count"] == {s: c for s, c in slow.items() if c >= 30 and len(s) <= 2}


def test_association_association_rules():
    X, names = asn.basket_matrix(_FIVE)
    R = asn.association_rules(asn.apriori(X, names, 0.6))
    assert len(R) == 6 and R.confidence.tolist() == approx([0.75] * 6) and R.lift.tolist() == approx([0.9375] * 6)
    assert len(asn.association_rules(asn.apriori(X, names, 0.6), min_confidence=0.8)) == 0
    R = asn.association_rules(asn.apriori(X, names, 0.4), consequents=["c"])
    r = R[R.antecedent == ("a", "b")].iloc[0]                             # 2 of the 3 with a and b also have c; base 4 of 5
    assert set(R.consequent) == {"c"} and (r.n_a, r.n_c, r.n_ac) == (3, 4, 2) and r.lift == approx((2 / 3) / 0.8)


def test_association_lift_interval():
    assert asn.lift_interval(100, 50, 50, 25) == approx((0.8220, 1.2165), abs=1e-4)
    rng = np.random.default_rng(1)                                        # holds a known lift in about 95% of samples
    a, u = rng.random((4000, 1500)) < 0.3, rng.random((4000, 1500))
    c = u < np.where(a, 0.3, 0.15)                                        # P(c) = 0.195, true lift 0.3/0.195
    lo, hi = asn.lift_interval(1500, a.sum(1), c.sum(1), (a & c).sum(1))
    assert np.mean((lo <= 0.3 / 0.195) & (0.3 / 0.195 <= hi)) == approx(0.95, abs=0.015)


def test_association_prescribing_probability():
    P = asn.prescribing_probability
    assert P(("cond:gi",), "18-39") == approx(2 / 7, abs=1e-4) and P(("ppi",)) / P(("cond:gi",)) == approx(0.7397, abs=1e-4)
    assert P(("nsaid", "warfarin"), "18-39") / P(("nsaid",), "18-39") / P(("warfarin",), "18-39") == approx(0.875, abs=1e-3)
    assert P(("nsaid", "cond:pain")) == approx(P(("nsaid",))) and P(("nsaid", "warfarin"), event=True) == approx(P(("nsaid", "warfarin")))
    from datasets import load_prescribing  # the generator's own patients agree, to sampling error
    f = load_prescribing(n_patients=40000, seed=7, as_frame=True)
    by = f.groupby("patient_id")
    X, names = asn.basket_matrix(list(by.item.agg(list)), ["statin", "ssri", "mirtazapine", "nsaid", "cond:gi", "lmwh"])
    band, ae = by.age_band.first().to_numpy(), by.adverse_event.first().to_numpy() == 1
    for items, b, event in [(("statin",), None, False), (("ssri", "mirtazapine"), None, True), (("nsaid", "lmwh"), "80+", True),
                            (("nsaid", "cond:gi"), "40-64", False), (("nsaid", "lmwh", "statin"), None, False), ((), "65-79", True)]:
        k = band == b if b else np.ones(len(X), bool)
        got = (X[:, [names.index(i) for i in items]].all(1) & (ae if event else True))[k].mean()
        p = P(items, b, event)
        assert got == approx(p, abs=4 * math.sqrt(p * (1 - p) / k.sum()))


def test_association_fp_tree():
    t = asn.fp_tree([sorted(b) for b in _FIVE], 3)
    path = lambda v: "" if v == 0 else path(t["parent"][v]) + t["item"][v]
    assert {path(v): t["count"][v] for v in range(1, 7)} == {"a": 4, "ab": 3, "abc": 2, "ac": 1, "b": 1, "bc": 1} and len(t["item"]) == 7
    assert t["support"] == {"a": 4, "b": 4, "c": 4} and t["count"][0] == 5 and sum(t["count"][v] for v in t["links"]["c"]) == 4
    rng = np.random.default_rng(0)                                         # non-root nodes = distinct non-empty prefixes; any order, same counts
    rows = [np.flatnonzero(x).tolist() for x in rng.random((400, 6)) < 0.5]
    for order in (None, [5, 3, 1, 0, 2, 4]):
        t = asn.fp_tree(rows, 1, order=order)
        at = {i: r for r, i in enumerate(t["links"])}
        paths = {tuple(sorted(b, key=at.get))[:m] for b in rows for m in range(1, len(b) + 1)}
        assert len(t["item"]) - 1 == len(paths) <= 2 ** 6 - 1
        assert {i: sum(t["count"][v] for v in vs) for i, vs in t["links"].items()} == t["support"]
    assert list(asn.fp_tree(rows, 1, order=[5, 3, 1, 0, 2, 4])["links"]) == [5, 3, 1, 0, 2, 4]
    assert asn.fp_tree([["x"], ["x", "y"]], 3, weights=[2, 1])["support"] == {"x": 3}      # y has weight 1 and is dropped


def test_association_fp_growth():
    X, names = asn.basket_matrix(_FIVE)
    out = asn.fp_growth(X, names, 0.6)
    assert out["count"] == {("a",): 4, ("b",): 4, ("c",): 4, ("a", "b"): 3, ("a", "c"): 3, ("b", "c"): 3}
    assert {k: out[k] for k in ("first", "trees", "nodes", "steps", "counted")} == dict(first=6, trees=3, nodes=10, steps=6, counted=7)


def test_association_eclat():
    X, names = asn.basket_matrix(_FIVE)
    out = asn.eclat(X, names, 0.6)
    assert out["count"] == {("a",): 4, ("b",): 4, ("c",): 4, ("a", "b"): 3, ("a", "c"): 3, ("b", "c"): 3}
    assert out["levels"] == [dict(k=1, joined=3, frequent=3, reads=0, stored=12), dict(k=2, joined=3, frequent=3, reads=24, stored=9),
                             dict(k=3, joined=1, frequent=0, reads=6, stored=0)]
    d = asn.eclat(X, names, 0.6, "diffs")
    assert d["count"] == out["count"] and [l["stored"] for l in d["levels"]] == [12, 3, 0]     # {2}, {1}, {1}
    assert [l["stored"] for l in asn.eclat(X, names, 0.6, "bits")["levels"]] == [3, 3, 0]


def test_association_apriori_scan():
    X, names = asn.basket_matrix(_FIVE)
    out = asn.apriori_scan(X, names, 0.6)
    assert out["looks"] == 23 and out["counted"] == 7 and out["count"] == asn.apriori(X, names, 0.6)["count"]


def test_association_every_search_agrees():
    rng = np.random.default_rng(3)
    X, names = rng.random((300, 9)) < rng.uniform(0.2, 0.8, 9), list("abcdefghi")
    for ms in (0.4, 0.1, 0.02):
        want = asn.apriori(X, names, ms)
        counted = sum(l["counted"] for l in want["levels"])
        scan, fp = asn.apriori_scan(X, names, ms), asn.fp_growth(X, names, ms)
        assert scan["count"] == fp["count"] == want["count"] and scan["counted"] == counted
        for form in ("ids", "diffs", "bits"):
            e = asn.eclat(X, names, ms, form)
            assert e["count"] == want["count"] and sum(l["frequent"] for l in e["levels"]) == len(want["count"])
    assert asn.eclat(X, names, 0.95)["count"] == asn.fp_growth(X, names, 0.95)["count"] == {}   # nothing common enough


_FOUR = [[("a",), ("b",), ("c",)], [("a",), ("b", "c")], [("b",), ("a",)], [("a",), ("c",)]]


def test_association_project():
    assert asn.project(_FOUR, (("a",),)) == {0: 0, 1: 0, 2: 1, 3: 0} and asn.project(_FOUR, (("a",), ("b",))) == {0: 1, 1: 1}
    assert asn.project(_FOUR, (("b", "c"),)) == {1: 1} and asn.project(_FOUR, (("b",), ("c",))) == {0: 2}
    assert asn.project([[("a",), ("b",), ("a", "b")]], (("a", "b"),)) == {0: 2}                # one visit must hold both


def test_association_gsp():
    out = asn.gsp(_FOUR, 0.5)
    assert out["count"] == {(("a",),): 4, (("b",),): 3, (("c",),): 3, (("a",), ("b",)): 2, (("a",), ("c",)): 3}
    assert out["levels"] == [dict(k=1, joined=3, counted=3, frequent=3, looks=10), dict(k=2, joined=12, counted=12, frequent=2, looks=8)]


def test_association_prefixspan():
    out = asn.prefixspan(_FOUR, 0.5)
    assert out["count"] == asn.gsp(_FOUR, 0.5)["count"]
    assert out["levels"] == [dict(k=0, projections=1, pointers=4, reads=10, counted=3, frequent=3),
                             dict(k=1, projections=3, pointers=10, reads=8, counted=5, frequent=2),
                             dict(k=2, projections=2, pointers=5, reads=2, counted=2, frequent=0)]
    late = [[("a",), ("a", "b")]]                                          # ⟨(a b)⟩ lies past the earliest match of ⟨a⟩
    assert asn.project(late, (("a",),)) == {0: 0} and asn.prefixspan(late, 1.0)["count"][(("a", "b"),)] == 1


def test_association_sequences_agree():
    rng = np.random.default_rng(5)                                         # repeats, shared visits, long patterns
    seqs = [[tuple(rng.choice(list("abcd"), rng.integers(1, 4), replace=False)) for _ in range(rng.integers(1, 5))] for _ in range(120)]
    for ms in (0.5, 0.2, 0.08):
        g, p = asn.gsp(seqs, ms), asn.prefixspan(seqs, ms)
        assert g["count"] == p["count"]
        assert all(c == len(asn.project(seqs, s)) for s, c in g["count"].items())
        assert asn.gsp(seqs, ms, max_len=2)["count"] == asn.prefixspan(seqs, ms, max_len=2)["count"] == {
            s: c for s, c in g["count"].items() if sum(map(len, s)) <= 2}
    assert max(map(len, g["count"])) > 2 and any(len(e) > 1 for s in g["count"] for e in s)
    from itertools import combinations  # every pattern anybody shows, counted the slow way
    want: dict = {}
    for q in seqs:
        e = [(v, i) for v, visit in enumerate(q) for i in sorted(visit)]
        for s in {tuple(tuple(i for v, i in c if v == w) for w in sorted({v for v, _ in c})) for k in range(1, len(e) + 1) for c in combinations(e, k)}:
            want[s] = want.get(s, 0) + 1
    assert asn.prefixspan(seqs, 0.2)["count"] == {s: c for s, c in want.items() if c >= 24}


def test_association_start_order():
    lad = [("a", "b")]
    assert asn.start_order([["b", "x", "a"]] * 50, lad, 1.0) != asn.start_order([["b", "x", "a"]] * 50, lad, 1.0, seed=1)
    assert len(asn.project(asn.start_order([["b", "a"]] * 50, lad, 1.0), (("a",), ("b",)))) == 50
    assert len(asn.project(asn.start_order([["b", "a"]] * 4000, lad, 0.0), (("a",), ("b",)))) / 4000 == approx(0.5, abs=0.03)
    assert all(sorted(d for v in s for d in v) == ["a", "b", "x"] for s in asn.start_order([["b", "x", "a"]] * 5, lad, 0.5))


def test_association_start_order_probability():
    P, T = asn.prescribing_probability, asn.start_order_probability
    lads = [("paracetamol", "nsaid", "opioid"), ("metformin", "sulfonylurea", "insulin")]
    assert T(("paracetamol", "opioid"), lads, 0.7) == approx(0.85 * P(("paracetamol", "opioid")))
    assert T(lads[0], lads, 0.7) == approx(0.75 * P(lads[0])) and T(("statin", "ppi"), lads, 0.7) == approx(P(("statin", "ppi")) / 2)
    from datasets import load_prescribing  # the assumed order's own patients agree, to sampling error
    baskets = [[i for i in b if not i.startswith("cond:")] for b in load_prescribing(n_patients=30000, seed=7)]
    seqs = asn.start_order(baskets, lads, 0.7, seed=1)
    for order in [("paracetamol", "statin"), ("statin", "opioid"), ("paracetamol", "insulin"), ("metformin", "ppi", "insulin"), ("nsaid", "gabapentinoid")]:
        p = T(order, lads, 0.7)
        assert len(asn.project(seqs, tuple((d,) for d in order))) / 30000 == approx(p, abs=4 * math.sqrt(p * (1 - p) / 30000))


# ── anomaly ─────────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import anomaly as an  # noqa: E402


def _ward(n, H, seed=0):
    import pandas as pd
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(dict(patient_id=np.repeat(np.arange(n), H), hour=np.tile(np.arange(H), n)))
    for v, m, s in (("hr", 78, 8), ("rr", 16, 2), ("spo2", 96, 1), ("sbp", 125, 9), ("temp", 36.8, 0.2)):
        d[v] = rng.normal(m, s, n * H).round(1)
    return d


def test_anomaly_inject_monitor_faults():
    d = _ward(10, 60)
    f = an.inject_monitor_faults(d, 0.2, seed=1)
    assert f.fault.value_counts().to_dict() == {"none": 528, "spike": 24, "stuck": 24, "drift": 24} and (f.fault[f.hour < 24] == "none").all()
    assert (f.fault_hour == 1).sum() == 24 + 4 + 2 and f.fault_hour.max() == 12
    ok = (f.fault == "none").to_numpy()
    assert (f.loc[ok, list(an.VITALS)] == d.loc[ok, list(an.VITALS)]).all().all()                       # every other reading untouched
    sp, dr, st_ = f.fault == "spike", f.fault == "drift", f.fault == "stuck"
    assert np.abs((f.hr - d.hr)[sp]).to_numpy() == approx(60) and np.abs((f.sbp - d.sbp)[dr]).to_numpy() == approx(3 * f.fault_hour[dr].to_numpy())
    for v in ("hr", "spo2"):
        x = f[v][st_].to_numpy().reshape(4, 6)
        assert (x == x[:, :1]).all() and (x[:, 0] == d[v][st_].to_numpy().reshape(4, 6)[:, 0]).all()      # the first frozen hour is true
    with pytest.raises(ValueError):
        an.inject_monitor_faults(d, 3.0)


def test_anomaly_history_items():
    d = _ward(2, 5)
    d["hr"] = [70, 72, 72, 72, 130] * 2
    h = an.history_items(d, names=("hr",))
    assert list(h) == ["hr from usual", "hr unchanged"] and math.isnan(h.iloc[0, 0])
    assert h["hr from usual"][1:5].tolist() == [2, 1, 0, 58] and h["hr unchanged"].tolist() == [0, 0, 1, 2, 0] * 2
    assert an.history_items(d, window=1, names=("hr",))["hr from usual"][1:5].tolist() == [2, 0, 0, 58]   # one hour back
    with pytest.raises(ValueError):
        an.history_items(d.iloc[1:])


def test_anomaly_last_hours():
    from datasets import load_vitals
    d = pd.DataFrame(dict(patient_id=[0] * 3 + [1] * 3, hour=[0, 1, 2] * 2, hr=[1, 2, 3, 4, 5, 6], rr=[7, 8, 9, 10, 11, 12]))
    assert an.last_hours(d, 2, ("hr", "rr")).tolist() == [[1, 2, 7, 8], [2, 3, 8, 9], [4, 5, 10, 11], [5, 6, 11, 12]]
    assert an.last_hours(d, 1, ("hr", "rr"))[:3].tolist() == [[1, 7], [2, 8], [3, 9]]
    v = load_vitals(3, hours=30)                                    # rows line up with hour >= hours - 1; the newest hour is the last column
    now = an.last_hours(v, 12).reshape(-1, 5, 12)[:, :, -1]
    np.testing.assert_array_equal(now, v.loc[v.hour >= 11, list(an.VITALS)].to_numpy(float))
    with pytest.raises(ValueError):
        an.last_hours(d, 4, ("hr",))


def test_anomaly_nearest():
    D, I = an.nearest([[0], [1], [2], [10]], k=2)
    assert D.tolist() == [[1, 2], [1, 1], [1, 2], [8, 9]] and I[3].tolist() == [2, 1] and sorted(I[1]) == [0, 2]
    D, I = an.nearest([[0], [1], [2], [10]], [[4]], k=2)
    assert D.tolist() == [[2, 3]] and I.tolist() == [[2, 1]] and an.nearest([[0], [1]], [[4], [5]], k=1)[0].shape == (2, 1)
    D, I = an.nearest(np.zeros((6, 2)), k=2)                                                        # exact twins: still never itself
    assert (D == 0).all() and not (I == np.arange(6)[:, None]).any()
    with pytest.raises(ValueError):
        an.nearest([[0], [1]], k=2)


def test_anomaly_lof_fit():
    m = an.lof_fit([[0], [1], [2], [10]], k=2)
    assert m["k_distance"].tolist() == [2, 1, 2, 9] and m["lrd"] == approx([2 / 3, 1 / 2, 2 / 3, 2 / 17])
    assert m["lof"] == approx([7 / 8, 4 / 3, 7 / 8, 119 / 24])
    assert an.lof_fit(np.zeros((6, 2)), k=2)["lof"] == approx(np.ones(6))                               # exact twins


def test_anomaly_lof_score():
    assert an.lof_score(an.lof_fit([[0], [1], [2], [10]], k=2), [[4]]) == approx([35 / 24])
    from sklearn.neighbors import LocalOutlierFactor
    rng = np.random.default_rng(0)
    X, new = np.r_[rng.normal(0, 1, (300, 3)), rng.normal(8, 3, (100, 3))], rng.normal(4, 4, (50, 3))
    K, Kn = an.nearest(X, k=40), an.nearest(X, new, 40)
    for k in (5, 40):
        m, sk = an.lof_fit(X, k), LocalOutlierFactor(n_neighbors=k, novelty=True).fit(X)
        assert m["lof"] == approx(-sk.negative_outlier_factor_) and an.lof_score(m, new) == approx(-sk.score_samples(new))
        assert an.lof_fit(X, k, K)["lof"] == approx(m["lof"]) and an.lof_score(m, new, Kn) == approx(an.lof_score(m, new))   # sliced


def test_anomaly_hide_illness():
    import pandas as pd
    d = pd.DataFrame(dict(age=[30.0, 80.0], sbp=[110.0, 150.0], hba1c=[5.0, 7.0], egfr=[99.0, 40.0], ldl=[3.0, 2.0], segment=["healthy", "frail"]))
    h = an.hide_illness(d, 1)
    assert h.iloc[0].tolist() == [30, 150, 7, 40, 2, "healthy", "frail"] and h.iloc[1].tolist() == [80, 150, 7, 40, 2, "frail", "none"] and d.sbp[0] == 110
    from datasets import load_cohort
    c = load_cohort(2000)
    h = an.hide_illness(c, 50, seed=3)
    at, res = (h.hidden_from != "none").to_numpy(), ["sbp", "hba1c", "egfr", "ldl"]
    assert at.sum() == 50 and (h.segment[at] == "healthy").all() and h.drop(columns="hidden_from")[~at].equals(c[~at])
    ill = set(map(tuple, c.loc[c.segment.isin(["chronic_stable", "complex", "frail"]), res].to_numpy()))
    assert set(map(tuple, h.loc[at, res].to_numpy())) <= ill and h[at].drop(columns=res + ["hidden_from"]).equals(c[at].drop(columns=res))
    assert an.hide_illness(c, 0).drop(columns="hidden_from").equals(c)
    with pytest.raises(ValueError):
        an.hide_illness(d, 2)


def test_anomaly_cohort_surprise():
    import pandas as pd
    d = pd.DataFrame(dict(segment=["healthy"] * 2, ed_visits=[0.0, 1.0], egfr=[95.0, 95 + 17.1]))
    assert an.cohort_surprise(d, ("ed_visits", "egfr")) == approx(np.array([[0.191, 7.516], [4.789, 8.516]]), abs=1e-3)
    far = pd.DataFrame(dict(segment=["healthy"], ed_visits=[30.0]))
    assert np.isfinite(an.cohort_surprise(far, ("ed_visits",))).all()                                  # far tail: no log of 0
    from datasets import load_cohort  # the generator's own patients agree
    c = load_cohort(60000, seed=5)
    S = an.cohort_surprise(c)
    for s, g in c.groupby("segment"):
        i = (c.segment == s).to_numpy()
        for j, v in enumerate(("age", "gp_visits", "ed_visits", "meds", "sbp", "hba1c", "egfr", "ldl")):
            if j < 4:
                x = g[v].mode()[0]
                p = float(np.exp(-S[i & (c[v] == x).to_numpy(), j][0] / 2))
                assert (g[v] == x).mean() == approx(p, abs=4.5 * math.sqrt(p * (1 - p) / len(g)))
            else:
                mu = {"healthy": (118, 5.3, 95, 2.8), "rising_risk": (134, 5.9, 85, 3.4), "chronic_stable": (138, 7.1, 70, 2.5), "complex": (142, 7.8, 52, 2.3), "frail": (130, 6.4, 40, 2.0)}[s][j - 4]
                assert S[i, j].mean() == approx(1 + math.log(2 * math.pi * max(0.18 * mu, 0.3) ** 2), abs=4.5 * math.sqrt(2 / len(g)))


def test_anomaly_one_class_svm_fit():
    X, g = [[0], [1], [2]], math.log(2)
    m = an.one_class_svm_fit(X, nu=2 / 3, gamma=g, tol=1e-12)
    assert m["alpha"] == approx([8 / 17, 1 / 17, 8 / 17]) and m["rho"] == approx(9 / 17) and m["converged"]
    m = an.one_class_svm_fit(X, nu=0.8, gamma=g, tol=1e-12)                                             # 1/(nu n) = 5/12 binds at both ends
    assert m["alpha"] == approx([5 / 12, 1 / 6, 5 / 12]) and m["rho"] == approx(7 / 12)
    assert an.one_class_svm_score(m, X) == approx([7 / 12 - 101 / 192, 0, 7 / 12 - 101 / 192])
    with pytest.raises(ValueError):
        an.one_class_svm_fit(X, nu=0)


def test_anomaly_one_class_svm_score():
    from sklearn.svm import OneClassSVM
    assert an.one_class_svm_score(an.one_class_svm_fit([[0]], nu=1, gamma=math.log(2)), [[1]]) == approx([0.5])
    rng = np.random.default_rng(0)
    X, new = rng.normal(size=(403, 3)), rng.normal(size=(60, 3)) * 2
    for nu, g in ((0.02, 0.05), (0.1, 0.3), (0.5, 1.0)):
        m = an.one_class_svm_fit(X, nu, g, tol=1e-8)
        sk = OneClassSVM(nu=nu, gamma=g, tol=1e-8).fit(X)
        assert an.one_class_svm_score(m, new) * nu * len(X) == approx(-sk.decision_function(new), abs=1e-6)
        assert (an.one_class_svm_score(m, X) > m["slack"]).mean() <= nu <= len(m["sv"]) / len(X) and m["alpha"].sum() == approx(1)


def test_anomaly_mahalanobis_sq():
    assert an.mahalanobis_sq([[1, 1], [1, -1]], [0, 0], [[2, 1], [1, 2]]) == approx([2 / 3, 2])


def test_anomaly_envelope_fit():
    from scipy.stats import chi2
    X = np.array([[0], [1], [2], [3], [100.0]])
    plain, robust = an.envelope_fit(X), an.envelope_fit(X, robust=True, keep=0.6)
    assert plain["mean"] == approx([21.2]) and plain["cov"] == approx(np.array([[np.var(X, ddof=1)]]))
    assert np.sort(X[robust["core"], 0]).tolist() in ([0, 1, 2], [1, 2, 3]) and robust["kept"].tolist() == [True] * 4 + [False]
    assert 0.5 / chi2.cdf(chi2.ppf(0.5, 2), 4) == approx(1 / (1 - math.log(2))) and 1 / (1 - math.log(2)) == approx(3.2589, abs=1e-4)
    rng = np.random.default_rng(1)
    Y = rng.normal(size=(4000, 3)) @ np.array([[2, 0, 0], [1, 1, 0], [0, 0, 0.1]])
    true = np.array([[5, 1, 0], [1, 1, 0], [0, 0, 0.01]])
    Y[:1200] = [30, -20, 4] + 0.1 * Y[:1200]                                                           # 30% of rows in a tight, far clump
    r = an.envelope_fit(Y, robust=True)
    scale = np.sqrt(np.outer(np.diag(true), np.diag(true)))
    assert np.abs((r["cov"] - true) / scale).max() < 0.1 and np.abs(r["mean"] / np.sqrt(np.diag(true))).max() < 0.1 and not r["kept"][:1200].any()
    assert np.abs(an.envelope_fit(Y)["mean"]).max() > 5
    with pytest.raises(ValueError):
        an.envelope_fit(X, robust=True, keep=0.2)


def test_anomaly_vitals_law():
    from datasets import load_vitals
    mean, cov = an.vitals_law()
    assert cov[0, 0] == approx(77.583, abs=1e-3) and cov[0, 3] == approx(7.5)
    d = load_vitals(3000, hours=24, deterioration_rate=0, seed=3)                                       # a whole day; the generator's own patients agree
    d = d[d.fault_type == "none"]
    x = d[list(an.VITALS)]
    sd = np.sqrt(np.diag(cov))
    assert np.abs((x.mean().to_numpy() - mean) / sd).max() < 4.5 / math.sqrt(3000)
    assert np.abs((x.cov().to_numpy() - cov) / np.outer(sd, sd)).max() < 4.5 * math.sqrt(2 / 3000)


def test_anomaly_grubbs_critical():
    t = math.tan(math.pi * (0.5 - 0.05 / 6))
    assert t == approx(38.188, abs=1e-3) and an.grubbs_critical(3) == approx(2 / math.sqrt(3) * t / math.sqrt(1 + t * t)) == approx(1.1543, abs=1e-4)
    assert an.grubbs_critical([10, 20, 100]) == approx([2.290, 2.708, 3.384], abs=1e-3)                  # printed tables, two-sided 0.05
    Z = np.random.default_rng(0).normal(size=(20000, 10))
    G = (np.abs(Z - Z.mean(1, keepdims=True)) / Z.std(1, ddof=1, keepdims=True)).max(1)
    assert 0.043 < (G > an.grubbs_critical(10)).mean() < 0.056


def test_anomaly_grubbs():
    g = an.grubbs([0] * 9 + [10])
    assert g["G"] == approx(9 / math.sqrt(10)) and g["index"] == 9 and g["outlier"] and g["line"] == approx(2.290, abs=1e-3)
    assert an.grubbs([0] * 9 + [1e6])["G"] == approx(9 / math.sqrt(10))                                 # no value can pass (n - 1)/sqrt(n)
    g = an.grubbs([0] * 8 + [10, 10])
    assert g["G"] == approx(8 / math.sqrt(160 / 9)) and not g["outlier"]                                # two hide each other
    assert an.grubbs([5, 5, 5, 5])["G"] == 0


def test_anomaly_hbos_fit():
    m = an.hbos_fit([[0], [1], [2], [10]], bins=2)
    assert m["counts"].ravel().tolist() == [3, 1] and m["width"].tolist() == [5]


def test_anomaly_hbos_score():
    m = an.hbos_fit([[0], [1], [2], [10]], bins=2)
    assert an.hbos_score(m, [[1], [10], [20], [2000], [-1]]) == approx([0, math.log(3.5 / 1.5)] + [math.log(7)] * 3)
    two = an.hbos_fit([[0, 7], [1, 7], [2, 7], [10, 7]], bins=2)                                        # a constant column: 7 scores 0, anything else not
    assert an.hbos_score(two, [[10, 7], [1, 8]]) == approx([math.log(3.5 / 1.5), math.log(4.5 / 0.5)])


def test_anomaly_tails_fit():
    m = an.tails_fit([[3, 5], [0, 5], [0, 5]])
    assert m["skew"] == approx([2 / 2 ** 1.5, 0]) and m["sorted"][:, 0].tolist() == [0, 0, 3] and m["n"] == 3


def test_anomaly_tail_surprise():
    L, R = an.tail_surprise(an.tails_fit([[1], [2], [3], [4]]), [[4], [9], [900]])
    assert L.ravel() == approx([0, 0, 0]) and R.ravel() == approx([math.log(5 / 2), math.log(5), math.log(5)])
    x = np.random.default_rng(1).integers(0, 9, (30, 1)).astype(float)                                  # ranked with the past = its rank inside the batch of n + 1
    L, R = an.tail_surprise(an.tails_fit(x[:-1]), x[-1:])
    assert L[0, 0] == approx(-math.log((x <= x[-1]).mean())) and R[0, 0] == approx(-math.log((x >= x[-1]).mean()))


def test_anomaly_copod_score():
    X = np.array([[1, 1], [2, 2], [3, 3], [4, 4]])
    assert an.copod_score(an.tails_fit(X), [[0, 9], [9, 9]]) == approx([math.log(5), 2 * math.log(5)])
    X = np.array([[0, 0], [0, 0], [3, -3]])                                                             # skewed right and left: the mixed total wins
    assert an.copod_score(an.tails_fit(X), [[9, -9]]) == approx([2 * math.log(4)])


def test_anomaly_ecod_score():
    m = an.tails_fit(np.array([[1, 1], [2, 2], [3, 3], [4, 4]]))
    assert an.ecod_score(m, [[0, 9], [9, 9]]) == approx([2 * math.log(5)] * 2)
    rng = np.random.default_rng(2)
    X, new = np.exp(rng.normal(size=(300, 4))), np.exp(rng.normal(size=(50, 4)))
    e = an.ecod_score(an.tails_fit(X), new)
    assert (an.copod_score(an.tails_fit(X), new) <= e + 1e-12).all()
    for f in (np.log, lambda a: 1 / a):                                                                 # other units, same score
        assert an.ecod_score(an.tails_fit(f(X)), f(new)) == approx(e)


class _Tree:                                                                                            # a stand-in with scikit-learn's two methods
    def fit(self, X, y):
        from shared.methods import ensembles as en
        self.tree = en.regression_tree_fit(X, y)

    def predict(self, X):
        from shared.methods import ensembles as en
        return en.regression_tree_predict(self.tree, X)


_TWO = {"size": lambda Z, seed: lambda A: np.abs(A).max(1), "square": lambda Z, seed: lambda A: 10 * (A ** 2).sum(1)}


def test_anomaly_team_fit():
    m = an.team_fit([[-1], [0], [1]], _TWO)
    assert [(v["centre"], v["spread"]) for v in m.values()] == [approx((2 / 3, 2 ** 0.5 / 3)), approx((20 / 3, 10 * 2 ** 0.5 / 3))]
    Z = np.random.default_rng(3).normal(size=(50, 6))                                                   # one member sees a projection, the other the rows
    m = an.team_fit(Z, _TWO, project=("square",), k=2, seed=5)
    assert m["size"]["R"] is None and m["square"]["R"].shape == (2, 6)
    past = 10 * ((Z @ m["square"]["R"].T) ** 2).sum(1)
    assert (m["square"]["centre"], m["square"]["spread"]) == approx((past.mean(), past.std()))
    assert an.team_fit([[1], [1]], _TWO)["size"]["spread"] == 1                                         # a member with nothing to say: no division by 0


def test_anomaly_team_score():
    past = [[-1], [0], [1]]
    t = an.team_score(an.team_fit(past, _TWO), [[2]])
    assert t == approx(np.array([[2.828, 7.071]]), abs=1e-3) and t.mean() == approx(4.950, abs=1e-3)
    t = an.team_score(an.team_fit(past, _TWO, stand_in={"square": lambda seed: _Tree()}), [[2], [200]])
    assert t[0] == approx([2.828, 0.707], abs=1e-3) and t[0].mean() == approx(1.768, abs=1e-3) and t[1, 1] == t[0, 1]   # the tree's ceiling
    Z = np.random.default_rng(4).normal(size=(40, 3))
    m = an.team_fit(Z, _TWO, project=("size",), k=2)
    assert an.team_score(m, Z).mean(0) == approx([0, 0]) and an.team_score(m, Z).std(0) == approx([1, 1])
    assert an.team_score(m, Z)[7] == approx(an.team_score(m, Z[7:8])[0])                                # alone or in a round: the same


def test_anomaly_share_jobs():
    jobs, total = an.share_jobs([7, 5, 4, 3, 3])
    assert jobs == [[0, 3], [1, 2, 4]] and total.tolist() == [10, 12]
    assert an.share_jobs([9, 1, 1], 2)[1].tolist() == [9, 2] and an.share_jobs([1, 1], 3)[1].tolist() == [1, 1, 0]


# ── fairness (29.07.01) ─────────────────────────────────────────────────────────────────────────────────────────────
_FAIR = ([0, 0, 0, 0, 1, 0, 1, 0, 1, 1], [0.04, 0.06, 0.1, 0.3, 0.5, 0.1, 0.5, 0.6, 0.85, 0.95], list("aaaaabbbbb"))


def test_evaluation_group_audit():
    y, r, g = _FAIR
    a = ev.group_audit(y, r, np.array(r) >= 0.2, g, n_bins=1)
    assert a["group"].tolist() == ["a", "b"] and a["n"].tolist() == [5, 5]
    for k, v in {"with_condition": [0.2, 0.6], "flagged": [0.4, 0.8], "sensitivity": [1, 1], "specificity": [0.75, 0.5], "ppv": [0.5, 0.75],
                 "mean_risk": [0.2, 0.6], "ece": [0, 0]}.items():
        assert a[k] == approx(v)
    p, s, v = a["with_condition"], a["sensitivity"], a["ppv"]                                           # Chouldechova's identity, group by group
    assert 1 - a["specificity"] == approx(p / (1 - p) * (1 - v) / v * s)
    d = ev.diagnostic_metrics(y[5:], np.array(r[5:]) >= 0.2)
    assert (a["sensitivity"][1], a["specificity"][1], a["ppv"][1]) == approx((d["sensitivity"], d["specificity"], d["ppv"]))


def test_evaluation_fairness_gaps():
    y, r, g = _FAIR
    f = ev.fairness_gaps(ev.group_audit(y, r, np.array(r) >= 0.2, g, n_bins=1))
    assert (f["flagged"], f["sensitivity"], f["specificity"], f["calibration"]) == approx((0.4, 0, 0.25, 0))


def test_evaluation_group_cutoffs():
    y, r, g = _FAIR
    c = ev.group_cutoffs(r, g, 0.6)
    assert (c["cutoffs"]["a"], c["cutoffs"]["b"], c["flagged"]) == approx((0.1, 0.6, 0.6))
    c = ev.group_cutoffs(r, g, 0.6, among=np.array(y) == 1)
    assert (c["cutoffs"]["a"], c["cutoffs"]["b"], c["flagged"]) == approx((0.5, 0.5, 0.5)) and c["share"] == approx(1)
    rng = np.random.default_rng(0)
    G, R = rng.integers(0, 3, 6000), rng.random(6000)
    R, Y = R ** (1 + G), rng.random(6000) < R ** (1 + G)
    for among in (None, Y):                                                                             # equal shares, equal sensitivity, on budget
        c = ev.group_cutoffs(R, G, 0.3, among)
        q = R >= np.array([c["cutoffs"][k] for k in G])
        s = [q[(G == k) & (np.ones(6000, bool) if among is None else among)].mean() for k in range(3)]
        assert q.mean() == approx(0.3, abs=2e-3) and max(s) - min(s) < 3e-3


def test_evaluation_equalised_odds_fit():
    y, r, g = _FAIR
    m = ev.equalised_odds_fit(y, r, g, 0.7)
    assert (m["fpr"], m["sensitivity"]) == approx((0.5, 1))
    m = ev.equalised_odds_fit(y, r, g, 0.6)
    assert (m["fpr"], m["sensitivity"], m["specificity"]) == approx((5 / 13, 12 / 13, 8 / 13))
    assert (m["rule"]["a"]["use_risk"], m["rule"]["b"]["use_risk"]) == approx((7 / 8, 1))


def test_evaluation_equalised_odds_flag():
    y, r, g = _FAIR
    q = ev.equalised_odds_flag(ev.equalised_odds_fit(y, r, g, 0.7), r, g)
    assert q == approx([0.5, 0.5, 0.5, 0.5, 1, 0, 1, 1, 1, 1])
    rng = np.random.default_rng(1)
    G = rng.integers(0, 3, 6000)
    Y = rng.random(6000) < np.array([0.1, 0.4, 0.7])[G]
    R = rng.normal(Y * np.array([0.8, 1.5, 2.5])[G], 1)
    q = ev.equalised_odds_flag(ev.equalised_odds_fit(Y, R, G, 0.35), R, G)
    a = ev.group_audit(Y, R, q, G)
    assert q.mean() == approx(0.35) and np.ptp(a["sensitivity"]) < 1e-9 and np.ptp(a["specificity"]) < 1e-9     # exactly equal where it was fitted
    assert q.min() >= 0 and q.max() <= 1


# ── networks (15.01.01) ─────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import networks as nn  # noqa: E402

_XOR = (np.array([[0, 0], [0, 1], [1, 0], [1, 1.0]]), np.array([0, 1, 1, 0]))


def _hand_net():
    """The hand-built XOR network of the docstrings: two hidden neurons with opposite weights, both off when the markers agree."""
    return [[np.array([[[6.0, -6.0], [-6.0, 6.0]]]), np.full((1, 1, 2), -3.0)], [np.array([[[8.0], [8.0]]]), np.full((1, 1, 1), -4.0)]]


def test_networks_mlp_init():
    net = nn.mlp_init([2, 3, 1], starts=4, spread=0.3)
    assert [W.shape for W, _ in net] == [(4, 2, 3), (4, 3, 1)] and [b.shape for _, b in net] == [(4, 1, 3), (4, 1, 1)]
    assert sum(a[0].size for layer in net for a in layer) == 13 and max(abs(a).max() for layer in net for a in layer) <= 0.3
    same = nn.mlp_init([2, 3, 1], starts=4, spread=0.3, same=True)
    assert len(np.unique(np.concatenate([a[0].ravel() for layer in same for a in layer]))) == 5
    default = nn.mlp_init([2, 4, 1], starts=50)
    assert np.abs(default[0][0]).max() <= 1.0 and not default[0][1].any()                      # Glorot: √(6/(2 + 4)) = 1, biases 0


def test_networks_mlp_forward():
    _, H, P = nn.mlp_forward(_hand_net(), _XOR[0])
    assert H[0, 0] == approx([0.0474, 0.0474], abs=5e-5) and H[0, 2] == approx([0.9526, 0.0001], abs=5e-5)
    assert P[0, [0, 2], 0] == approx([0.0376, 0.9740], abs=5e-5)


def test_networks_mlp_predict_proba():
    p = nn.mlp_predict_proba(_hand_net(), _XOR[0])
    assert p.shape == (1, 4) and p[0] == approx([0.0376, 0.9740, 0.9740, 0.0376], abs=5e-5)


def test_networks_mlp_loss_grad():
    zero = [[np.zeros((1, 2, 1)), np.zeros((1, 1, 1))], [np.zeros((1, 1, 1)), np.zeros((1, 1, 1))]]
    out = nn.mlp_loss_grad(zero, *_XOR)
    assert out["loss"][0] == approx(math.log(2)) and all(not g.any() for layer in out["grads"] for g in layer)
    one = [[np.ones((1, 1, 1)), np.zeros((1, 1, 1))], [np.ones((1, 1, 1)), np.zeros((1, 1, 1))]]
    out = nn.mlp_loss_grad(one, [[1.0]], [1])
    assert out["p"][0, 0] == approx(0.675038, abs=1e-6)
    assert (out["grads"][1][0].item(), out["grads"][0][0].item()) == approx((-0.237567, -0.063892), abs=1e-6)
    for loss in ("log", "squared"):                                                            # against numerical slopes, two networks at once
        net = nn.mlp_init([2, 3, 1], starts=2, seed=1)
        num = _numeric_grad(lambda: nn.mlp_loss_grad(net, *_XOR, loss)["loss"].sum(), [a for layer in net for a in layer])
        ana = [g for layer in nn.mlp_loss_grad(net, *_XOR, loss)["grads"] for g in layer]
        assert all(np.allclose(a, b, atol=1e-7) for a, b in zip(ana, num))
    with pytest.raises(ValueError):
        nn.mlp_loss_grad(one, [[1.0]], [1], "hinge")


def test_networks_mlp_fit():
    X, y = _XOR
    paper = dict(loss="squared", how="momentum", lr=0.1, spread=0.3)
    same = nn.mlp_fit(X, y, (3,), starts=5, n_sweeps=300, same=True, **paper)
    assert np.ptp(same["layers"][0][0], axis=2).max() == 0 and same["loss"].shape == (301, 5)   # equal start, equal for ever
    one = nn.mlp_fit(X, y, (), n_sweeps=3000, lr=0.05)
    assert one["loss"][-1, 0] == approx(math.log(2), abs=1e-6) and nn.mlp_predict_proba(one["layers"], X)[0] == approx([0.5] * 4, abs=1e-3)
    assert nn.mlp_fit(X, [0, 0, 0, 1], (), n_sweeps=3000, lr=0.05)["right"][-1, 0] == 1
    two = nn.mlp_fit(X, y, (2,), starts=20, n_sweeps=2000, lr=0.05)
    assert (two["right"][-1] == 1).mean() > 0.5
    pair = nn.mlp_fit(np.stack([X, X]), np.stack([y, 1 - y]), (2,), starts=2, n_sweeps=5)         # own patients per network
    assert pair["right"].shape == (6, 2)


# ── autodiff (15.02.01) ─────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import autodiff as ad  # noqa: E402


def test_autodiff_Node():
    a, b = ad.Node(2.0), ad.Node(3.0)
    c = a * b + a
    ad.backward(c)
    assert c.value == 8 and (a.grad, b.grad) == (4.0, 2.0)                                       # two routes to a, added
    s, lg = ad.Node(0.0).sigmoid(), ad.Node(0.5).log()
    assert s.value == 0.5 and s.parents[0][1] == 0.25
    assert lg.value == approx(-0.693147, abs=1e-6) and lg.parents[0][1] == 2.0
    four = ad.Node(4.0)
    d = 1 - four                                                                               # numbers on the left are wrapped too
    ad.backward(d)
    assert d.value == -3 and four.grad == -1


def test_autodiff_backward():
    x = ad.Node(0.5)
    y = x * x + x
    assert len(ad.backward(y)) == 3 and x.grad == 2.0
    ad.backward(y)
    assert x.grad == 2.0                                                                       # grads are reset, not added to
    ad.backward(y, accumulate=False)
    assert x.grad == 0.5                                                                       # the bug keeps one route
    w = ad.Node(40.0)
    loss = -(1 - w.sigmoid()).log()                                                            # σ(40) rounds to 1: log 0, then inf·0
    ad.backward(loss)
    assert loss.value == np.inf and np.isnan(w.grad)


def test_autodiff_graph_loss():
    zero = [[np.zeros((1, 2, 1)), np.zeros((1, 1, 1))], [np.zeros((1, 1, 1)), np.zeros((1, 1, 1))]]
    g = ad.graph_loss(zero, *_XOR)
    assert g["loss"].value == approx(math.log(2)) and g["p"] == approx([0.5] * 4)
    assert [w.shape for w, _ in g["weights"]] == [(2, 1), (1, 1)]
    with pytest.raises(ValueError):
        ad.graph_loss(zero, *_XOR, loss="hinge")


def test_autodiff_graph_grad():
    one = [[np.ones((1, 1, 1)), np.zeros((1, 1, 1))], [np.ones((1, 1, 1)), np.zeros((1, 1, 1))]]
    g = ad.graph_grad(one, [[1.0]], [1])
    assert g["p"][0] == approx(0.675038, abs=1e-6)
    assert (g["grads"][1][0].item(), g["grads"][0][0].item()) == approx((-0.237567, -0.063892), abs=1e-6)
    for loss in ("log", "squared"):                                                            # the graph agrees with the hand formulas
        net = nn.mlp_init([2, 3, 2, 1], seed=3)
        A, M = ad.graph_grad(net, *_XOR, loss), nn.mlp_loss_grad(net, *_XOR, loss)
        assert A["loss"] == approx(M["loss"][0], abs=1e-12)
        assert all(a.shape == m.shape and np.allclose(a, m, atol=1e-12) for la, lm in zip(A["grads"], M["grads"]) for a, m in zip(la, lm))
    bug = ad.graph_grad(net, *_XOR, accumulate=False)
    assert not all(np.allclose(a, m) for la, lm in zip(bug["grads"], nn.mlp_loss_grad(net, *_XOR)["grads"]) for a, m in zip(la, lm))
    assert g["nodes"] > 0 and g["edges"] >= g["nodes"] - 1


def test_autodiff_graph_fit():
    X, y = _XOR
    g = ad.graph_fit(X, y, (2,), lr=0.5, n_sweeps=50)
    m = nn.mlp_fit(X, y, (2,), how="momentum", lr=0.5, n_sweeps=50)
    assert g["loss"].shape == (51,) and g["loss"] == approx(m["loss"][:, 0], abs=1e-12)
    assert all(np.allclose(a, b, atol=1e-12) for la, lb in zip(g["layers"], m["layers"]) for a, b in zip(la, lb))
    bug = ad.graph_fit(X, y, (2,), lr=0.5, n_sweeps=50, accumulate=False)
    assert not np.allclose(bug["loss"], g["loss"])


# ── regularisation (15.03.03) ───────────────────────────────────────────────────────────────────────────────────────
from shared.methods import regularisation as rz  # noqa: E402


def _tiny_net(w_in, w_out, batchnorm=False):
    """A hand-set network with one input, one hidden layer and the output neuron, for the hand-derived values."""
    net = rz.reg_init([1, len(w_in), 1], batchnorm=batchnorm)
    net["W"][0][:] = np.array(w_in, float).reshape(1, 1, -1)
    net["W"][1][:] = np.array(w_out, float).reshape(1, -1, 1)
    return net


def test_regularisation_dropout_mask():
    m = rz.dropout_mask(100_000, 0.5, 0)
    assert set(np.unique(m)) == {0.0, 2.0} and abs(m.mean() - 1) < 0.01
    assert (np.array([1, 2, 3]) * np.array([2, 0, 2])).tolist() == [2, 0, 6]
    assert rz.dropout_mask((3, 4), 0.0).tolist() == np.ones((3, 4)).tolist()
    with pytest.raises(ValueError):
        rz.dropout_mask(3, 1.0)


def test_regularisation_batchnorm_forward():
    out, cache = rz.batchnorm_forward(np.array([[1.0], [2.0], [3.0], [6.0]]), 2.0, 1.0)
    assert cache[4].item() == 3 and cache[1].item() == approx(3.5)
    assert cache[0].ravel() == approx([-1.0690, -0.5345, 0, 1.6036], abs=5e-5)
    assert out.ravel() == approx([-1.1381, -0.0690, 1, 4.2071], abs=5e-5)


def test_regularisation_batchnorm_backward():
    Z = np.array([[1.0], [2.0], [3.0], [6.0]])
    dZ, dg, db = rz.batchnorm_backward(np.array([[1.0], [0], [0], [0]]), rz.batchnorm_forward(Z)[1])
    assert db.item() == 1 and dg.item() == approx(-1.0690, abs=5e-5)
    assert dZ.ravel() == approx([0.2482, -0.2100, -0.1336, 0.0954], abs=5e-5) and abs(dZ.sum()) < 1e-9
    rng = np.random.default_rng(3)                                                             # against numerical slopes
    Z, G = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    num = _numeric_grad(lambda: (rz.batchnorm_forward(Z, 1.5, 0.2)[0] * G).sum(), [Z])[0]
    assert rz.batchnorm_backward(G, rz.batchnorm_forward(Z, 1.5, 0.2)[1])[0] == approx(num, abs=1e-6)


def test_regularisation_reg_init():
    net = rz.reg_init([256, 128, 128, 1], starts=3)
    assert [W.shape for W in net["W"]] == [(3, 256, 128), (3, 128, 128), (3, 128, 1)]
    assert sum(W[0].size + b[0].size for W, b in zip(net["W"], net["b"])) == 49_537
    assert len(net["gamma"]) == 2 and all((g == 1).all() for g in net["gamma"])
    assert abs(net["W"][0].std() - math.sqrt(2 / 256)) < 0.005


def test_regularisation_reg_loss_grad():
    out = rz.reg_loss_grad(_tiny_net([1], [1]), [[1.0]], [1])
    assert out["p"].item() == approx(0.731059, abs=1e-6) and out["loss"].item() == approx(0.313262, abs=1e-6)
    assert (out["grads"]["W"][1].item(), out["grads"]["W"][0].item()) == approx((-0.268941, -0.268941), abs=1e-6)
    dec = rz.reg_loss_grad(_tiny_net([1], [1]), [[1.0]], [1], weight_decay=0.1)
    assert dec["loss"].item() - out["loss"].item() == approx(0.1) and dec["grads"]["W"][1].item() == approx(-0.168941, abs=1e-6)
    rng = np.random.default_rng(5)
    X, y = rng.normal(size=(6, 3)), np.array([0, 1, 1, 0, 1, 0])
    for kw in (dict(), dict(rate=0.3, input_rate=0.2, weight_decay=0.05), dict(rate=0.3)):  # against numerical slopes
        for bn in (False, True):
            net = rz.reg_init([3, 4, 3, 1], starts=2, batchnorm=bn, seed=7)
            for b in net["b"]:                                                                 # off the ReLU kink at 0
                b += rng.normal(0, 0.1, b.shape)
            keys = [("W", i) for i in range(3)] + [("b", i) for i in range(3)] + ([("gamma", 0), ("beta", 1)] if bn else [])
            f = lambda: rz.reg_loss_grad(net, X, y, rng=11, **kw)["loss"].sum()
            num = _numeric_grad(f, [net[k][i] for k, i in keys])
            g = rz.reg_loss_grad(net, X, y, rng=11, **kw)["grads"]
            assert all(np.allclose(g[k][i], n, atol=1e-6) for (k, i), n in zip(keys, num))


def test_regularisation_reg_predict_proba():
    net = _tiny_net([1, 1], [1, 1])
    assert rz.reg_predict_proba(net, [[1.0]]).item() == approx(0.880797, abs=1e-6)
    assert (rz.reg_predict_proba(net, [[1.0]], passes=5) == approx(0.880797, abs=1e-6))             # rate 0: all passes equal
    net["rate"] = 0.5
    P = rz.reg_predict_proba(net, [[1.0]], passes=20_000)
    assert P.shape == (20_000, 1, 1) and set(np.round(np.unique(P), 4)) == {0.5, 0.8808, 0.982}
    assert abs(P.mean() - 0.810902) < 0.01
    L = rz.reg_predict_proba(net, [[1.0]], passes=200, logit=True)
    assert set(np.unique(L)) == {0.0, 2.0, 4.0} and rz.reg_predict_proba(net, [[1.0]], logit=True).item() == 2.0


def test_regularisation_reg_fit():
    X, y = np.zeros((20, 3)), np.array([0, 1] * 10)
    f = rz.reg_fit(X, y, hidden=(4,), weight_decay=0.1, lr=0.1, momentum=0.0, batch=20, epochs=3, every=1)
    W0 = rz.reg_init([3, 4, 1])["W"]
    assert all(np.allclose(W, 0.99 ** 3 * w) for W, w in zip(f["net"]["W"], W0))
    assert f["history"]["train_loss"].shape == (4, 1) and "eval_loss" not in f["history"]
    rng = np.random.default_rng(0)                                                             # separable patients are learned
    Xs = rng.normal(size=(2, 40, 2)); ys = (Xs[..., 0] > 0).astype(int)
    for kw in (dict(), dict(rate=0.2, weight_decay=1e-3), dict(batchnorm=True)):
        g = rz.reg_fit(Xs, ys, hidden=(8,), lr=0.05, epochs=200, batch=10, X_eval=Xs, y_eval=ys, every=100, **kw)
        assert g["history"]["eval_error"][-1].max() <= 0.05 and g["net"]["W"][0].shape == (2, 2, 8)


# ── initialisation (15.03.04) ───────────────────────────────────────────────────────────────────────────────────────
from shared.methods import initialisation as wi  # noqa: E402


def _hand_deep(activation="relu"):
    """The hand-set network of the docstrings: one input, two hidden layers of two neurons, biases 0."""
    net = wi.deep_init([1, 2, 2, 1], "zeros", activation)
    net["W"][0][:] = np.array([[1.0, -1.0]])
    net["W"][1][:] = np.ones((2, 2))
    net["W"][2][:] = np.ones((2, 1))
    return net


def test_initialisation_init_sd():
    assert wi.init_sd(256, 64, "xavier") == approx(0.0791, abs=5e-5) and wi.init_sd(256, 64, "he") == approx(0.0884, abs=5e-5)
    assert wi.init_sd(64, 64, "xavier") == approx(0.125) and wi.init_sd(64, 64, "he") == approx(0.1768, abs=5e-5)
    assert wi.init_sd(64, 64, "zeros") == 0 and wi.init_sd(64, 64, 0.01) == 0.01
    with pytest.raises(ValueError):
        wi.init_sd(4, 4, "lecun")


def test_initialisation_variance_gain():
    assert wi.variance_gain(64, wi.init_sd(64, 64, "he"), "relu") == approx(1.0)
    assert wi.variance_gain(64, 0.125, "relu") == approx(0.5) and wi.variance_gain(64, 0.01, "relu") == approx(0.0032)
    assert wi.variance_gain(64, 0.125, "tanh") == approx(1.0) and wi.variance_gain(64, 1.0, "relu") == approx(32.0)
    rng = np.random.default_rng(0)                                                             # the gain, measured
    X = rng.normal(size=(4000, 64))
    for act, f in (("relu", lambda z: np.maximum(z, 0)), ("tanh", np.tanh)):
        W = rng.normal(0, 0.02, (64, 64))
        assert np.mean(f(X @ W) ** 2) / np.mean(X ** 2) == approx(wi.variance_gain(64, 0.02, act), rel=0.1)


def test_initialisation_median_drift():
    assert wi.median_drift(100, 64) == approx(0.1418, abs=5e-5) and wi.median_drift(30, 8) == approx(0.0092, abs=5e-5)
    assert wi.median_drift(0, 8) == 1.0
    rng = np.random.default_rng(1)                                                             # simulated He layers, width 64
    R = 2 / 64 * (np.maximum(rng.normal(size=(4000, 30, 64)), 0) ** 2).sum(-1)
    assert np.median(np.sqrt(R.prod(1))) == approx(wi.median_drift(30, 64), rel=0.05)


def test_initialisation_deep_init():
    net = wi.deep_init([256, 64, 64, 1], "he", starts=3)
    assert [W.shape for W in net["W"]] == [(3, 256, 64), (3, 64, 64), (3, 64, 1)]
    assert sum(W[0].size + b[0].size for W, b in zip(net["W"], net["b"])) == 20_673
    assert abs(net["W"][0].std() - 0.0884) < 0.003 and all((b == 0).all() for b in net["b"])
    assert all((W == 0).all() for W in wi.deep_init([256, 64, 64, 1], "zeros")["W"])
    assert abs(wi.deep_init([256, 64, 64, 1], 0.01)["W"][0].std() - 0.01) < 0.0005


def test_initialisation_deep_forward():
    f = wi.deep_forward(_hand_deep("relu"), [[1.0]])
    assert f["Z"][0].ravel().tolist() == [1, -1] and f["H"][1].ravel().tolist() == [1, 0]
    assert f["H"][2].ravel().tolist() == [1, 1] and f["logit"].item() == 2
    t = wi.deep_forward(_hand_deep("tanh"), [[1.0]])
    assert t["H"][1].ravel() == approx([0.7616, -0.7616], abs=5e-5) and t["H"][2].ravel() == approx([0, 0]) and t["logit"].item() == approx(0)


def test_initialisation_deep_loss_grad():
    out = wi.deep_loss_grad(_hand_deep("relu"), [[1.0]], [1])
    assert out["p"].item() == approx(0.880797, abs=1e-6) and out["loss"].item() == approx(0.126928, abs=1e-6)
    assert out["grads"]["W"][2].ravel() == approx([-0.119203] * 2, abs=1e-6)
    assert out["grads"]["W"][0].ravel() == approx([-0.238406, 0], abs=1e-6)
    z = wi.deep_loss_grad(wi.deep_init([3, 4, 4, 1], "zeros"), np.ones((4, 3)), [1, 1, 1, 0])
    assert all((g == 0).all() for g in z["grads"]["W"]) and z["grads"]["b"][-1].item() == approx(0.5 - 0.75)
    rng = np.random.default_rng(5)
    X, y = rng.normal(size=(6, 3)), np.array([0, 1, 1, 0, 1, 0])
    for act in ("relu", "tanh"):                                                               # against numerical slopes
        net = wi.deep_init([3, 4, 3, 1], "he", act, starts=2, seed=7)
        for b in net["b"]:
            b += rng.normal(0, 0.1, b.shape)
        P = net["W"] + net["b"]
        num = _numeric_grad(lambda: wi.deep_loss_grad(net, X, y)["loss"].sum(), P)
        g = wi.deep_loss_grad(net, X, y)["grads"]
        assert all(np.allclose(a, n, atol=1e-6) for a, n in zip(g["W"] + g["b"], num))


def test_initialisation_deep_predict_proba():
    assert wi.deep_predict_proba(_hand_deep("relu"), [[1.0]]).item() == approx(0.880797, abs=1e-6)
    assert wi.deep_predict_proba(_hand_deep("tanh"), [[1.0]]).item() == approx(0.5)
    blown = _hand_deep("relu")
    blown["W"][2][:] = np.inf                                                                  # overflowed: no prediction
    assert np.isnan(wi.deep_predict_proba(blown, [[1.0]]).item())


def test_initialisation_layer_signal():
    s = wi.layer_signal(_hand_deep("relu"), [[1.0], [2.0]], [1, 1])
    assert s["act_rms"].ravel() == approx([1.118, 1.5811], abs=5e-4) and s["cosine"].ravel() == approx([1, 1])
    assert s["dead"].ravel().tolist() == [0.5, 0.0] and s["grad_rms"].shape == (1, 3)


def test_initialisation_deep_fit():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3)); y = (X[:, 0] > 0).astype(int)
    f = wi.deep_fit(X, y, hidden=(4, 4), scheme="zeros", lr=0.1, epochs=20, batch=10, every=5)
    assert all((W == 0).all() for W in f["net"]["W"]) and all((b == 0).all() for b in f["net"]["b"][:-1])
    p = wi.deep_predict_proba(f["net"], X)
    assert np.ptp(p) == 0 and abs(p[0, 0] - y.mean()) < 0.05 and f["history"]["train_loss"].shape == (5, 1)
    o = wi.deep_fit(X, y, hidden=(4, 4), scheme=1e200, epochs=1, batch=40, every=1, X_eval=X, y_eval=y)["history"]
    assert np.isnan(o["train_error"]).all() and np.isnan(o["eval_error"]).all()                # overflowed, not a coin toss
    Xs = rng.normal(size=(2, 40, 2)); ys = (Xs[..., 0] > 0).astype(int)                       # separable patients are learned
    for act in ("relu", "tanh"):
        g = wi.deep_fit(Xs, ys, hidden=(8, 8), scheme="he", activation=act, lr=0.05, epochs=100, batch=10, X_eval=Xs, y_eval=ys, every=50)
        assert g["history"]["eval_error"][-1].max() <= 0.05 and g["net"]["W"][0].shape == (2, 2, 8)


# ── evaluation, added for 15.03.05 ──────────────────────────────────────────────────────────────────────────────────
def test_evaluation_cut_at_specificity():
    y, s = [0, 0, 0, 0, 0, 1], np.array([1.0, 2, 3, 4, 5, 4.5])
    assert ev.cut_at_specificity(y, s, 0.8) == 4 and ev.cut_at_specificity(y, s, 0.5) == 3
    assert ev.cut_at_specificity(y, np.stack([s, -s]), [0.5, 0.5]).tolist() == [3, -3]
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 2001); s = rng.normal(size=2001) + y
    c = ev.cut_at_specificity(y, s, 0.9)
    assert np.mean(s[y == 0] > c) <= 0.1 and np.mean(s[y == 1] > c) == approx(ev.sensitivity_at_specificity(y, s, 0.9))


def test_evaluation_chance_bins():
    b = ev.chance_bins([0, 1, 1, 1], [0.1, 0.2, 0.8, 0.9], [0, 0.5, 1])
    assert b["said"] == approx([0.15, 0.85]) and b["real"] == approx([0.5, 1]) and b["share"] == approx([0.5, 0.5])
    b = ev.chance_bins([0, 1, 1, 1], [0.1, 0.2, 0.8, 0.9], [0, 0.5, 1], weights=[3, 1, 1, 1])
    assert b["said"][0] == approx(0.125) and b["real"][0] == approx(0.25)


# ── losses (15.03.05) ───────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import losses as lo  # noqa: E402


def _one_weight(w, b=0.0):
    """No hidden layer, one input: weights w (a list, one per output) and bias b."""
    net = wi.deep_init([1, len(w)], "zeros")
    net["W"][0][:] = np.array([w], float)
    net["b"][0][:] = b
    return net


def test_losses_point_loss():
    assert [float(v) for v in lo.point_loss(0.0, 1, "ce")] == approx([0.693147, -0.5], abs=1e-6)
    assert [float(v) for v in lo.point_loss(0.0, 1, "focal")] == approx([0.173287, -0.298287], abs=1e-6)
    assert [float(v) for v in lo.point_loss(0.0, 1, "hinge")] == [1, -1]
    assert [float(v) for v in lo.point_loss(2.0, 0, "hinge")] == [3, 1] and [float(v) for v in lo.point_loss(2.0, 1, "hinge")] == [0, 0]
    z, y = np.linspace(-6, 6, 41) + 0.01, np.tile([0, 1], 21)[:41]
    assert np.allclose(lo.point_loss(z, y, "focal", gamma=0.0), lo.point_loss(z, y, "ce"))
    for loss in ("ce", "focal", "hinge"):                                                      # against numerical slopes
        up, down = (lo.point_loss(z + h, y, loss, weights=(1, 3))[0] for h in (1e-6, -1e-6))
        c, p = lo.point_loss(z, y, loss, weights=(1, 3))
        assert np.allclose(p, (up - down) / 2e-6, atol=1e-5)
        assert np.allclose(c, lo.point_loss(z, y, loss)[0] * np.where(y == 1, 3, 1))
    steep = np.abs(lo.point_loss(np.linspace(-12, 12, 2001), 1, "focal")[1])
    assert steep.max() == approx(1.13, abs=0.005) and steep[0] == approx(1, abs=0.01)         # not convex: steepest inside
    with pytest.raises(ValueError):
        lo.point_loss(0.0, 1, "dice")


def test_losses_focal_true_chance():
    assert lo.focal_true_chance([0.3, 0.5, 0.7]) == approx([0.093562, 0.5, 0.906438], abs=1e-5)
    assert lo.focal_true_chance([0.1, 0.8], gamma=0.0) == approx([0.1, 0.8]) and lo.focal_true_chance(0.5, 0.0, (1, 4)) == approx(0.2)
    for eta, g, w in ((0.02, 2.0, (1, 1)), (0.3, 2.0, (1, 1)), (0.3, 5.0, (0.5, 2.0))):        # the cheapest stated chance, by search
        z = np.linspace(-9, 9, 180_001)
        cost = eta * lo.point_loss(z, 1, "focal", g, w)[0] + (1 - eta) * lo.point_loss(z, 0, "focal", g, w)[0]
        best = z[cost.argmin()]
        assert float(lo.focal_true_chance(1 / (1 + np.exp(-best)), g, w)) == approx(eta, abs=1e-3)


def test_losses_triplet_loss():
    far = lo.triplet_loss(np.array([[0.0], [1.0], [3.0]]), [1, 1, 0])
    assert far["loss"][0] == 0 and far["active"][0] == 0 and (far["grad"] == 0).all()
    near = lo.triplet_loss(np.array([[0.0], [1.0], [1.5]]), [1, 1, 0])
    assert near["loss"][0] == approx(0.95) and near["active"][0] == 0.5 and near["grad"].ravel() == approx([-2, 3, -1])
    same = lo.triplet_loss(np.ones((3, 2)), [1, 1, 0])
    assert same["loss"][0] == approx(0.2) and same["active"][0] == 1 and np.allclose(same["grad"], 0)
    E, y = np.random.default_rng(3).normal(size=(2, 7, 3)), np.array([0, 1, 1, 0, 1, 0, 0])    # against numerical slopes
    num = _numeric_grad(lambda: lo.triplet_loss(E, y, 0.5)["loss"].sum(), [E])[0]
    assert np.allclose(lo.triplet_loss(E, y, 0.5)["grad"], num, atol=1e-6)


def test_losses_loss_grad():
    for loss, value, slope in (("ce", 0.693147, -0.5), ("focal", 0.173287, -0.298287), ("hinge", 1, -1)):
        g = lo.loss_grad(_one_weight([0.0]), [[1.0]], [1], loss)
        assert g["loss"].item() == approx(value, abs=1e-6) and g["grads"]["W"][0].item() == approx(slope, abs=1e-6)
        assert g["grads"]["b"][0].item() == approx(slope, abs=1e-6)
    rng = np.random.default_rng(5)
    X, y = rng.normal(size=(8, 3)), np.array([0, 1, 1, 0, 1, 0, 0, 1])
    for loss in ("ce", "focal", "hinge", "triplet"):                                           # against numerical slopes
        net = wi.deep_init([3, 5, 4, 3 if loss == "triplet" else 1], "he", "relu", 2, seed=7)
        for b in net["b"]:
            b += rng.normal(0, 0.1, b.shape)
        num = _numeric_grad(lambda: lo.loss_grad(net, X, y, loss, weights=(1, 2), margin=0.5)["loss"].sum(), net["W"] + net["b"])
        g = lo.loss_grad(net, X, y, loss, weights=(1, 2), margin=0.5)["grads"]
        assert all(np.allclose(a, n, atol=1e-6) for a, n in zip(g["W"] + g["b"], num))


def test_losses_loss_score():
    assert lo.loss_score(_one_weight([2.0], 1.0), [[3.0]]).item() == 7
    net, centres = _one_weight([1.0, 0.0]), (np.array([[[1.0, 0.0]]]), np.array([[[0.0, 1.0]]]))
    assert lo.loss_score(net, [[3.0]], centres).item() == approx(-2)                           # the place (1, 0): 0 − 2


def test_losses_loss_fit():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2, 60, 2)); y = (X[..., 0] > 0).astype(int)
    start = wi.deep_init([2, 8, 1], "he", "relu", 2, seed=3)
    assert all((a == b).all() for a, b in zip(lo.loss_fit(X, y, hidden=(8,), epochs=0, seed=3)["net"]["W"], start["W"]))
    a, b = (lo.loss_fit(X, y, hidden=(8,), loss=k, gamma=0.0, epochs=5)["net"]["W"] for k in ("ce", "focal"))
    assert all(np.allclose(p, q) for p, q in zip(a, b))
    m = [np.ones_like(W) for W in start["W"]]; m[0][:, 0, :3] = 0
    f = lo.loss_fit(X, y, net=start, masks=m, epochs=5)["net"]["W"][0]
    assert (f[:, 0, :3] == 0).all() and (start["W"][0][:, 0, :3] != 0).all()                   # pruned, and the start is not touched
    for loss in ("ce", "focal", "hinge", "triplet"):                                           # separable patients are separated
        f = lo.loss_fit(X, y, hidden=(8,), loss=loss, lr=0.05, epochs=100, batch=10, X_eval=X, every=50)
        s = f["history"]["score"]
        assert s.shape == (3, 2, 60) and ((s[-1] > 0) == (y == 1)).mean() >= 0.95
        assert np.allclose(s[-1], lo.loss_score(f["net"], X, f["centres"]))
        g = lo.loss_fit(X, y, hidden=(8,), loss=loss, starts=2, epochs=5)                      # two starts per group, scored group by group
        assert np.allclose(lo.loss_score(g["net"], X, g["centres"]), lo.loss_score(g["net"], np.repeat(X, 2, 0), g["centres"]))


def test_losses_choose_step():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2, 60, 2)); y = (X[..., 0] > 0).astype(int)
    with np.errstate(all="ignore"):
        c = lo.choose_step(X, y, X, y, (0.0, 0.05, 1e200), starts=3, hidden=(8,), epochs=50, batch=10)
    assert c["step"] == 0.05 and c["held"][0.05].shape == (6,) and c["failed"][1e200] == 6 and c["failed"][0.05] == 0
    assert np.allclose(c["held"][0.05], [ev.auc_midrank(y[i // 3], s) for i, s in enumerate(lo.loss_score(c["fit"]["net"], X))])


def test_losses_mix_nets():
    a, b = _one_weight([2.0]), _one_weight([6.0], 4.0)
    m = lo.mix_nets([a, b], (0.25, 0.75))
    assert m["W"][0].item() == 5 and m["b"][0].item() == 3 and lo.mix_nets([a, b], (1, 0))["W"][0].item() == 2


def test_losses_net_distance():
    a, b = _one_weight([3.0, 0.0]), _one_weight([0.0, 4.0])
    assert lo.net_distance(a, b).tolist() == [5.0] and lo.net_distance(a, a).tolist() == [0.0]


def test_losses_loss_plane():
    o, p, q = _one_weight([0.0]), _one_weight([3.0]), _one_weight([1.0], 2.0)
    M = lo.loss_plane(o, p, q, [[1.0]], [1], xs=[0.0, 1.0, 3.0], ys=[0.0, 2.0])
    assert M["along"] == approx(3) and M["aside"] == approx((1, 2))
    assert M["height"][0] == approx([0.693147, np.log1p(np.exp(-1)), 0.048587], abs=1e-6)
    assert M["height"][1, 1] == approx(np.log1p(np.exp(-3.0)))                                 # the third network itself


# ── pruning (15.03.05) ──────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import pruning as pn  # noqa: E402


def test_pruning_magnitude_masks():
    net = {"W": [np.array([[[3.0, -1.0, 0.5, 2.0]]])]}
    m = pn.magnitude_masks(net, rate=0.5)
    assert m[0].ravel().tolist() == [1, 0, 0, 1] and pn.magnitude_masks(net, m, rate=0.5)[0].ravel().tolist() == [1, 0, 0, 0]
    two = pn.magnitude_masks({"W": [np.arange(1.0, 11)[None, None], np.arange(1.0, 11)[None, None]]}, rate=0.4)
    assert [int(k.sum()) for k in two] == [6, 8]                                               # the output layer at half the rate


def test_pruning_shuffle_masks():
    m = pn.shuffle_masks([np.array([[[1.0, 0, 0, 1]]] * 50)])[0]
    assert (m.sum(axis=(1, 2)) == 2).all() and len({tuple(r.ravel()) for r in m}) > 1
    assert (pn.shuffle_masks([np.ones((1, 2, 3))])[0] == 1).all()


def test_pruning_lottery_rounds():
    X = np.random.default_rng(1).normal(size=(2, 40, 4)); y = (X[..., 0] > 0).astype(int)
    r = pn.lottery_rounds(X, y, hidden=(), rounds=2, rate=0.5, epochs=3, lr=0.05, every=3)
    assert r["kept"].tolist() == [1, 0.5, 0.25] and [len(r[k]) for k in ("ticket", "reinit", "random")] == [3, 3, 3]
    for k in ("ticket", "reinit"):
        assert all((f["net"]["W"][0][m[0] == 0] == 0).all() for f, m in zip(r[k], r["masks"]))
    kept = np.flatnonzero(r["masks"][1][0][0, :, 0])
    assert set(kept) == set(np.argsort(-np.abs(r["ticket"][0]["net"]["W"][0][0, :, 0]))[:2])   # the two largest after training
    s = lo.loss_fit(X, y, net=wi.deep_init([4, 1], "he", "relu", 2), masks=r["masks"][1], epochs=0)["net"]["W"][0]
    assert np.allclose(s, wi.deep_init([4, 1], "he", "relu", 2)["W"][0] * r["masks"][1][0])    # rewound to the first weights


# ── survival (28.01.01) ─────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import survival as su  # noqa: E402

FIVE, FIVE_E = [1, 2, 2, 3, 4], [1, 1, 0, 1, 0]                                                # the Kaplan-Meier example
FOUR, FOUR_X = [1, 2, 3, 4], [1, 0, 1, 0]                                                      # the Cox example: everybody has the event
THETA = (1 + math.sqrt(17)) / 2


def _trial_like(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = np.c_[rng.integers(0, 2, n), rng.normal(size=n)]
    t = np.ceil(rng.exponential(60 * np.exp(0.5 * X[:, 0] - 0.4 * X[:, 1])))                    # whole days, so there are ties
    c = np.ceil(rng.exponential(120, n))
    return X, np.minimum(t, c), (t <= c).astype(int)


def test_survival_km_curve():
    c = su.km_curve(FIVE, FIVE_E)
    assert c["time"].tolist() == [1, 2, 3] and c["at_risk"].tolist() == [5, 4, 2] and c["events"].tolist() == [1, 1, 1]
    assert c["surv"] == approx([0.8, 0.6, 0.3]) and c["se"][1] ** 2 == approx(0.048) and c["median"] == 3
    assert (c["lo"] < c["surv"]).all() and (c["surv"] < c["hi"]).all() and (c["hi"] < 1).all()
    assert su.km_curve([1, 2, 3], [1, 0, 0])["median"] == np.inf
    with pytest.raises(ValueError):
        su.km_curve([1, 2], [1])
    lifelines = pytest.importorskip("lifelines")
    X, t, e = _trial_like()
    k = lifelines.KaplanMeierFitter().fit(t, e)
    c = su.km_curve(t, e)
    assert np.allclose(c["surv"], k.predict(c["time"])) and np.allclose(np.c_[c["lo"], c["hi"]], k.confidence_interval_.loc[c["time"]].to_numpy())


def test_survival_km_at():
    c = su.km_curve(FIVE, FIVE_E)
    assert su.km_at(c, [0.5, 2, 2.9]) == approx([1, 0.6, 0.6]) and su.km_at(c, 0.5, "se") == 0


def test_survival_restricted_mean():
    area, se = su.restricted_mean(su.km_curve(FIVE, FIVE_E), 4)
    assert area == approx(2.7) and se**2 == approx(1.7**2 / 20 + 0.9**2 / 12 + 0.3**2 / 2)
    assert su.restricted_mean(su.km_curve(FIVE, FIVE_E), 1.5)[0] == approx(1 + 0.5 * 0.8)


def test_survival_logrank():
    r = su.logrank(FOUR, [1, 1, 1, 1], FOUR_X)
    assert r["observed"] == 2 and r["expected"] == approx(4 / 3) and r["stat"] == approx(8 / 13)
    X, t, e = _trial_like()
    from lifelines.statistics import logrank_test
    g = X[:, 0] == 1
    assert su.logrank(t, e, g)["stat"] == approx(logrank_test(t[g], t[~g], e[g], e[~g]).test_statistic)


def test_survival_cox_fit():
    f = su.cox_fit(FOUR_X, FOUR, [1, 1, 1, 1])
    assert f["hr"][0] == approx(THETA) and f["score_stat"] == approx(8 / 13)                    # the score test is the log-rank test
    X, t, e = _trial_like()
    import pandas as pd
    from lifelines import CoxPHFitter
    k = CoxPHFitter().fit(pd.DataFrame(X).assign(t=t, e=e), "t", "e")
    f = su.cox_fit(X, t, e)
    assert np.allclose(f["beta"], k.params_, atol=1e-5) and np.allclose(f["se"], k.standard_errors_, atol=1e-5)
    assert f["loglik"] == approx(k.log_likelihood_, abs=1e-6)


def test_survival_ph_test():
    f = su.cox_fit(FOUR_X, FOUR, [1, 1, 1, 1])
    r = su.ph_test(f, FOUR_X, FOUR, [1, 1, 1, 1])
    resid = (r["scaled"][:, 0] - f["beta"][0]) / (4 * f["cov"][0, 0])
    assert resid == approx([1 - THETA / (1 + THETA), -THETA / (2 + THETA), 1 - THETA / (1 + THETA), 0], abs=1e-7)
    assert r["stat"][0] == approx(0, abs=1e-9) and r["p"][0] == approx(1, abs=1e-4)
    X, t, e = _trial_like()
    import pandas as pd
    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test
    d = pd.DataFrame(X).assign(t=t, e=e)
    k = CoxPHFitter().fit(d, "t", "e")
    f4, f2 = f, su.cox_fit(X, t, e)
    for how in ("identity", "rank"):
        assert np.allclose(su.ph_test(f2, X, t, e, how)["stat"], proportional_hazard_test(k, d, time_transform=how).test_statistic, rtol=1e-4), how
    km = proportional_hazard_test(k, d, time_transform=lambda T, c, w: 1 - np.r_[1.0, su.km_curve(T, c)["surv"]][np.searchsorted(su.km_curve(T, c)["time"], T)] + 0 * T)
    assert np.allclose(su.ph_test(f2, X, t, e, "km")["stat"], km.test_statistic, rtol=1e-4)       # KM read just before each event, as in R
    with pytest.raises(ValueError):
        su.ph_test(f4, FOUR_X, FOUR, [1, 1, 1, 1], "log")


def test_survival_breslow_hazard():
    assert su.breslow_hazard(FIVE, FIVE_E, np.zeros(5), [0, 1, 4]) == approx([0, 0.2, 0.95])
    assert su.breslow_hazard([1, 2], [1, 1], [math.log(3), 0], [1, 2]) == approx([0.25, 1.25])


def test_survival_concordance():
    assert su.concordance([1, 2, 3], [1, 1, 1], [3, 1, 2]) == approx(2 / 3)
    assert su.concordance([1, 2, 3], [0, 1, 1], [3, 1, 2]) == 0 and su.concordance([1, 2], [1, 1], [1, 1]) == 0.5


def test_survival_rsf_fit():
    f = su.rsf_fit([0, 0, 1, 1], FOUR, [1, 1, 1, 1], trees=1, min_leaf=2, bootstrap=False)
    feature, cut, left, right, hazard = f["trees"][0]
    assert feature.tolist() == [0, -1, -1] and cut[0] == 0.5 and hazard[left[0]][-1] == hazard[right[0]][-1] == approx(1.5)
    G = np.array([[1.0], [0], [1], [0]])
    assert su._split_stats(G, np.arange(1.0, 5), np.ones(4)) ** 2 == approx(8 / 13)             # the split is scored by the log-rank test


def test_survival_rsf_hazard():
    f = su.rsf_fit([0, 0, 1, 1], FOUR, [1, 1, 1, 1], trees=1, min_leaf=2, bootstrap=False)
    assert np.allclose(su.rsf_hazard(f, [0, 1], [2, 4]), [[1.5, 1.5], [0, 1.5]])
    X, t, e = _trial_like(600)
    g = su.rsf_fit(X, t, e, trees=30)
    assert su.concordance(t, e, su.rsf_hazard(g, X, 60)[:, 0]) > 0.6
    assert np.allclose(su.rsf_hazard(g, X, 60), su.rsf_hazard(su.rsf_fit(X, t, e, trees=30), X, 60))


def test_survival_cox_loss_grad():
    loss, g = su.cox_loss_grad(np.zeros(3), [1, 2, 3], [1, 1, 1])
    assert loss == approx((math.log(3) + math.log(2)) / 3) and g == approx([-2 / 9, -1 / 18, 5 / 18])
    X, t, e = _trial_like(40)
    s = X @ [0.3, -0.2]
    num = [(su.cox_loss_grad(s + h, t, e)[0] - su.cox_loss_grad(s - h, t, e)[0]) / 2e-5 for h in 1e-5 * np.eye(40)]
    assert np.allclose(num, su.cox_loss_grad(s, t, e)[1], atol=1e-8)


def test_survival_neural_cox_fit():
    f = su.neural_cox_fit(FOUR_X, FOUR, [1, 1, 1, 1], hidden=(), lr=0.02, epochs=1500, weight_decay=0)
    assert f["W"][0].item() == approx(math.log(THETA), abs=1e-4)
    X, t, e = _trial_like(400)
    g = su.neural_cox_fit(X[:300], t[:300], e[:300], hidden=(8,), epochs=200, X_held=X[300:], time_held=t[300:], event_held=e[300:])
    assert g["best"] == g["held"].argmin() + 1 and g["loss"][-1] < g["loss"][0]
    assert su.cox_loss_grad(su.neural_cox_score(g, X[300:]), t[300:], e[300:])[0] == approx(g["held"].min())


def test_survival_neural_cox_score():
    assert su.neural_cox_score({"W": [np.array([[2.0]])], "b": [np.zeros(1)]}, [3.0]).tolist() == [6]
    two = {"W": [np.array([[1.0]]), np.array([[2.0]])], "b": [np.zeros(1), np.zeros(1)]}
    assert su.neural_cox_score(two, [0.0, 50.0]) == approx([0, 2])


# ── causal (28.02.01) ───────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import causal as cs  # noqa: E402

SEVERE, TREAT8 = np.repeat([0, 1], 4), np.array([1, 0, 0, 0, 1, 1, 1, 0])                      # 1 of 4 mild and 3 of 4 severe treated
STAY8 = np.where(SEVERE == 1, 10, 4) - 2.0 * TREAT8


def _confounded(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    z = rng.integers(0, 2, n)
    t = (rng.uniform(size=n) < cl.sigmoid(X @ [0.8, -0.4] + 1.2 * z - 0.6)).astype(int)
    return X, z, t, X @ [1.0, 1.0] - 2 * t + rng.normal(size=n)


def test_causal_propensity_scores():
    assert cs.propensity_scores(SEVERE[:, None], TREAT8) == approx(np.where(SEVERE == 1, 0.75, 0.25))
    with pytest.raises(ValueError):
        cs.propensity_scores([[0], [0], [1], [1]], [0, 0, 1, 1])                                # the fact decides treatment
    X, _, t, _ = _confounded()
    e = cs.propensity_scores(X, t)
    assert np.allclose((t - e) @ np.c_[np.ones(len(t)), X], 0, atol=1e-6)


def test_causal_propensity_weights():
    two = lambda target: cs.propensity_weights([1, 0], [0.25, 0.25], target)                    # noqa: E731
    assert two("all") == approx([4, 4 / 3]) and two("treated") == approx([1, 1 / 3]) and two("overlap") == approx([0.75, 0.25])
    with pytest.raises(ValueError):
        cs.propensity_weights([1, 0], [1.0, 0.5])


def test_causal_weighted_effect():
    e = cs.propensity_scores(SEVERE[:, None], TREAT8)
    r = cs.weighted_effect(STAY8, TREAT8, e, X=SEVERE[:, None])
    assert STAY8[TREAT8 == 1].mean() - STAY8[TREAT8 == 0].mean() == approx(1)
    assert (r["treated"], r["untreated"], r["effect"]) == approx((5, 7, -2)) and r["se"] == approx(0, abs=1e-8)
    from statsmodels.discrete.discrete_model import Logit
    from statsmodels.regression.linear_model import OLS
    from statsmodels.treatment.treatment_effects import TreatmentEffect
    X, _, t, y = _confounded()
    A = np.c_[np.ones(len(t)), X]
    sm = TreatmentEffect(OLS(y, A), t, results_select=Logit(t, A).fit(disp=0)).ipw(return_results=True)
    ours = cs.weighted_effect(y, t, cs.propensity_scores(X, t), X=X)
    assert ours["effect"] == approx(float(np.ravel(sm.effect)[0]), rel=1e-5)
    assert ours["se"] == approx(float(np.ravel(sm.results_gmm.bse)[0]), rel=1e-2)
    for target in ("treated", "overlap"):                                                       # the interval covers about as often as it says
        hit = 0
        for s in range(300):
            X, _, t, y = _confounded(600, s)
            f = cs.weighted_effect(y, t, cs.propensity_scores(X, t), target, X)
            hit += f["lo"] <= -2 <= f["hi"]
        assert 0.91 < hit / 300 < 0.985, target


def test_causal_standardised_difference():
    assert cs.standardised_difference([1, 3, 0, 2], [1, 1, 0, 0]) == approx([1 / math.sqrt(2)])
    assert cs.standardised_difference([1, 3, 0, 2], [1, 1, 0, 0], [3, 1, 1, 1]) == approx([0.5 / math.sqrt(2)])


def test_causal_effective_n():
    assert cs.effective_n([1, 1, 2]) == approx(16 / 6) and cs.effective_n(np.full(7, 3.0)) == approx(7)


def test_causal_iv_estimate():
    z, t = np.repeat([0, 1], 4), np.array([1, 0, 0, 0, 0, 1, 1, 1])
    r = cs.iv_estimate(8 - 2.0 * t, t, z)
    assert (r["effect"], r["first_stage"], r["reduced_form"]) == approx((-2, 0.5, -1)) and r["se"] == approx(0, abs=1e-8)
    from statsmodels.api import OLS
    from statsmodels.sandbox.regression.gmm import IV2SLS
    X, z, t, y = _confounded()
    A, B = np.c_[np.ones(len(t)), X, t], np.c_[np.ones(len(t)), X, z]
    assert cs.iv_estimate(y, t, z, X)["effect"] == approx(IV2SLS(y, A, B).fit().params[-1])
    ols, ours = OLS(y, A).fit(cov_type="HC0"), cs.iv_estimate(y, t, t, X)                       # the treatment as its own instrument: ordinary regression
    assert (ours["effect"], ours["se"]) == approx((ols.params[-1], ols.bse[-1]))
    assert cs.iv_estimate(y, t, z, X)["F"] == approx(OLS(t, B).fit(cov_type="HC0").tvalues[-1] ** 2)
    hit = 0
    for s in range(300):
        X, z, t, y = _confounded(600, s)
        f = cs.iv_estimate(y, t, z)
        hit += f["lo"] <= -2 <= f["hi"]
    assert 0.91 < hit / 300 < 0.985


def test_causal_instrument_check():
    z = np.repeat([1, 0], 10)
    t = np.r_[np.zeros(4), np.ones(6), np.zeros(9), 1]
    y = np.r_[np.ones(4), np.full(6, 5.0), 1, np.full(8, 5.0), 5]                                # untreated and home by day 2: 4 of 10, 1 of 10
    one = cs.instrument_check(y, t, z, [2], ["untreated short"])
    assert (one["gap"][0, 0], one["se"][0, 0], one["stat"], one["critical"]) == approx((0.3, math.sqrt(0.033), 0.3 / math.sqrt(0.033), 1.6448536))
    four = cs.instrument_check(y, t, z, [2])
    assert one["flag"] and not four["flag"] and four["critical"] == approx(2.2414027) and four["worst"] == ("untreated short", 2)
    with pytest.raises(ValueError):
        cs.instrument_check(y, t, z, [2], ["short"])
    fired = lambda direct: np.mean([cs.instrument_check(y + direct * (1 - z), t, z, [-2, 0, 2])["flag"]                         # noqa: E731
                                    for _, z, t, y in (_confounded(2000, s) for s in range(200))])
    assert fired(0.0) <= 0.05 and fired(1.5) > 0.9                                              # a fair instrument, then one that moves the outcome itself


# ── causal: a policy change across units, graphs, refutation, double ML (28.02.02) ─────────────────────────────────────
def _policy(seed, true=-1.0, slope=0.0, units=12, per=60):
    """Units with their own levels and a shared trend; half adopt at time 6 of 12; stays fall by `true` there afterwards."""
    rng = np.random.default_rng(seed)
    unit, time = np.repeat(np.arange(units), per), np.tile(np.arange(12), units * per // 12)
    adopt, post = (unit < units // 2) * 1, (time >= 6) * 1
    x = rng.normal(size=len(unit))
    y = (rng.normal(size=units) + 2 * (np.arange(units) < units // 2))[unit] + 0.1 * time + slope * adopt * time
    return y + 1.5 * x + true * adopt * post + rng.normal(size=len(unit)), unit, adopt, post, time, x


def test_causal_diff_in_diff():
    unit, post = np.repeat([0, 1, 2, 3], 2), np.tile([0, 1], 4)
    r = cs.diff_in_diff([10, 9, 8, 6, 6, 8, 7, 8], unit, (unit < 2) * 1, post)
    assert r["changes"].tolist() == [-1, -2, 2, 1] and (r["effect"], r["se"], r["df"]) == approx((-3, math.sqrt(0.5), 2))
    from statsmodels.api import OLS
    y, unit, adopt, post, _, x = _policy(0)
    W = np.c_[np.eye(12)[unit], np.eye(12)[unit] * post[:, None], x]                             # one mean per unit before and one change per unit, plus x
    fit, ours = OLS(y, W).fit(), cs.diff_in_diff(y, unit, adopt, post, x)
    assert ours["changes"] == approx(fit.params[12:24])
    flat = OLS(ours["changes"], np.c_[np.ones(12), np.arange(12) < 6]).fit()
    assert (ours["effect"], ours["se"], ours["lo"]) == approx((flat.params[1], flat.bse[1], flat.conf_int()[1][0]))
    assert cs.diff_in_diff(y, unit, adopt, post, x)["se"] < cs.diff_in_diff(y, unit, adopt, post)["se"]
    hit = np.mean([(f := cs.diff_in_diff(*_policy(s)[:4]))["lo"] <= -1 <= f["hi"] for s in range(400)])
    assert 0.92 < hit < 0.98
    with pytest.raises(ValueError):
        cs.diff_in_diff(y, unit, (np.arange(len(y)) % 2), post)                                  # units part treated


def test_causal_event_study():
    y, unit, period = [5, 5, 4, 7, 7, 6, 4, 5, 5, 5, 6, 6], np.repeat([0, 1, 2, 3], 3), np.tile([0, 1, 2], 4)
    r = cs.event_study(y, unit, (unit < 2) * 1, period, base=1)
    assert r["effect"] == approx([1, 0, -1]) and r["period"].tolist() == [0, 1, 2]
    y, unit, adopt, _, time, _ = _policy(1)
    r, two = cs.event_study(y, unit, adopt, time, base=5), np.isin(time, (5, 9))
    assert r["effect"][9] == approx(cs.diff_in_diff(y[two], unit[two], adopt[two], (time[two] == 9) * 1)["effect"])


def test_causal_trend_gap():
    y, unit, time = [6, 5, 4, 9, 8, 7, 4, 4, 4, 5, 6, 7], np.repeat([0, 1, 2, 3], 3), np.tile([0, 1, 2], 4)
    r = cs.trend_gap(y, unit, (unit < 2) * 1, time)
    assert r["slopes"] == approx([-1, -1, 0, 1]) and (r["effect"], r["se"]) == approx((-1.5, 0.5))
    from statsmodels.api import OLS
    y, unit, adopt, post, time, x = _policy(2)
    b = post == 0
    D = np.eye(12)[unit[b]]
    assert cs.trend_gap(y[b], unit[b], adopt[b], time[b], x[b])["slopes"] == approx(OLS(y[b], np.c_[D, D * time[b][:, None], x[b]]).fit().params[12:24])
    off = np.mean([cs.diff_in_diff(*_policy(s, 0.0, -0.2)[:4])["effect"] for s in range(200)])   # an unchanged drift of −0.2 a step over 6 steps
    assert off == approx(-1.2, abs=0.05)


def test_causal_d_separated():
    fork, meet = [("illness", "treatment"), ("illness", "stay")], [("treatment", "bed"), ("stay", "bed"), ("bed", "bill")]
    assert not cs.d_separated(fork, "treatment", "stay") and cs.d_separated(fork, "treatment", "stay", ["illness"])
    assert cs.d_separated(meet, "treatment", "stay")
    assert not cs.d_separated(meet, "treatment", "stay", ["bed"]) and not cs.d_separated(meet, "treatment", "stay", ["bill"])
    import networkx as nx
    rng = np.random.default_rng(0)
    for _ in range(200):
        edges = [(i, j) for i in range(6) for j in range(i + 1, 6) if rng.uniform() < 0.35]
        g = nx.DiGraph(edges)
        g.add_nodes_from(range(6))
        given = {k for k in range(1, 5) if rng.uniform() < 0.4}
        assert cs.d_separated(edges, 0, 5, given) == nx.is_d_separator(g, {0}, {5}, given)


def test_causal_backdoor_sets():
    edges = [("illness", "treatment"), ("illness", "stay"), ("treatment", "stay")]
    assert cs.backdoor_sets(edges, "treatment", "stay", ["illness"]) == [("illness",)] and cs.backdoor_sets(edges, "treatment", "stay", []) == []
    edges += [("treatment", "complication"), ("complication", "stay"), ("ward", "treatment")]
    assert cs.backdoor_sets(edges, "treatment", "stay", ["illness", "complication", "ward"]) == [("illness",)]


def test_causal_refute():
    unit, post = np.repeat([0, 1, 2, 3], 2), np.tile([0, 1], 4)
    data = dict(y=[10, 9, 8, 6, 6, 8, 7, 8], unit=unit, treated=(unit < 2) * 1, post=post)
    r = cs.refute(cs.diff_in_diff, data, "placebo treatment", draws=600)
    assert sorted(set(np.round(r["runs"], 6))) == [-3, -1, 0, 1, 3] and r["effect"] == -3 and abs(r["mean"]) < 0.3 and not r["flag"]
    fake = iter([7.0, -1.0, 1.0, 2.0])
    r = cs.refute(lambda **d: {"effect": next(fake)}, data, "random outcome", draws=3)
    assert r["p"] == approx(2 / 3) and r["effect"] == 7 and r["expected"] == 0
    y, unit, adopt, post, _, x = _policy(3)
    data = dict(y=y, unit=unit, treated=adopt, post=post)
    for how in ("random common cause", "data subset"):
        r = cs.refute(cs.diff_in_diff, data, how)
        assert r["expected"] == r["effect"] and r["lo"] < r["effect"] < r["hi"] and not r["flag"], how
    broken = lambda y, **d: {"effect": float(np.mean(y))}                                        # noqa: E731
    assert cs.refute(broken, data, "random outcome")["flag"]                                     # an "effect" that ignores the treatment is caught
    with pytest.raises(ValueError):
        cs.refute(cs.diff_in_diff, data, "placebo")


def test_causal_cross_fit():
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    x, y, t = np.r_[1, 2, 3, 4, 2.5, 3.5], np.r_[2, 4, 6, 8, 0, 0], np.r_[0, 0, 0, 0, 1, 1]
    copy = (KNeighborsRegressor(1), KNeighborsClassifier(1))
    assert cs.cross_fit(x, y, t, *copy, folds=None)[0][:4] == approx([2, 4, 6, 8])
    assert abs(cs.cross_fit(x, y, t, *copy, folds=6)[0][:4] - y[:4]) == approx([2, 2, 2, 2])
    X, _, t, y = _confounded(500)
    guess, score = cs.cross_fit(X, y, t, LinearRegression(), LogisticRegression(), seed=1)
    fold = np.random.default_rng(1).permutation(np.arange(500) % 5) == 2
    byhand = LinearRegression().fit(X[~fold & (t == 0)], y[~fold & (t == 0)]).predict(X[fold])
    assert guess[fold] == approx(byhand) and 0.01 <= score.min() and score.max() <= 0.99


def test_causal_effect_on_treated():
    r = cs.effect_on_treated([4, 6, 8, 5], [1, 1, 0, 0], [7, 7, 7, 7], [0.5, 0.5, 0.5, 0.75])
    assert (r["plug_in"], r["correction"], r["effect"]) == approx((-2, -1.25, -0.75))
    from sklearn.linear_model import LinearRegression, LogisticRegression
    X, _, t, y = _confounded()
    e = cs.propensity_scores(X, t)
    nothing = cs.effect_on_treated(y, t, np.zeros(len(y)), e)                                    # no outcome model: propensity weighting
    assert nothing["effect"] == approx(cs.weighted_effect(y, t, e, "treated")["effect"])
    guess = X @ [1.0, 1.0]
    assert cs.effect_on_treated(y, t, guess, np.full(len(y), 0.5))["effect"] == approx(-2, abs=0.1)   # right outcome model, useless scores
    hit = 0
    for s in range(300):
        X, _, t, y = _confounded(600, s)
        f = cs.effect_on_treated(y, t, *cs.cross_fit(X, y, t, LinearRegression(), LogisticRegression(C=1e6), seed=s))
        hit += f["lo"] <= -2 <= f["hi"]
    assert 0.91 < hit / 300 < 0.985


# ── spatial (28.03.01) ──────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import spatial as area  # noqa: E402


def _grid7():
    return np.divmod(np.arange(49), 7)


def test_spatial_travel_minutes():
    t = area.travel_minutes([0, 0, 0], [0, 1, 2])
    assert t[0] == approx([2, 9, 18])                                                            # own area is the floor, not 0
    assert area.travel_minutes([0, 0, 0], [0, 1, 2], slow=[1, 2, 1])[0, 2] == approx(27)
    r, c = _grid7()
    t = area.travel_minutes(r, c)
    assert t[0, 8] == approx(9 * math.sqrt(2)) and (t == t.T).all()
    assert area.travel_minutes(r, c, slow=np.ones(49)) == approx(t)                                # open ground: no detour beats the straight line
    mud = area.travel_minutes(r, c, slow=np.where(r == 3, 3, 1))
    assert mud == approx(mud.T) and (mud >= t - 1e-9).all() and mud[0, 1] == approx(9)
    r, c = np.divmod(np.arange(6), 3)                                                            # two rows of three; a very slow middle square is driven round
    assert area.travel_minutes(r, c, slow=[1, 20, 1, 1, 1, 1])[0, 2] == approx(18 * math.sqrt(2))
    with pytest.raises(ValueError):
        area.travel_minutes([0, 0], [0, 1], slow=[1, 0])


def test_spatial_evacuation_minutes():
    assert area.evacuation_minutes(15) == 50 and area.evacuation_minutes(15, earlier=(5,)) == 70
    assert area.evacuation_minutes(4, 3, 2, earlier=(1, 6)) == 3 + (2 + 2) + (12 + 2) + (8 + 2)
    t = area.travel_minutes(*_grid7())
    for earlier, reach in (((), 20), ((2,), 13), ((5,), 10), ((7.5,), 7.5)):                     # two drives must total 15 minutes on a 60-minute clock
        assert ((area.evacuation_minutes(t, earlier=earlier) <= 60) == (t <= reach)).all()
    assert (area.evacuation_minutes(t, earlier=(15,)) > 60).all()                                # a long first run uses up the second casualty's clock
    with pytest.raises(ValueError):
        area.evacuation_minutes(15, earlier=(-1,))


def test_spatial_floating_catchment():
    t = np.full((15, 2), 99.0)                                                                   # Luo and Wang (2003), Figure 3: tracts 1–15, physicians a and b
    t[[0, 1, 2, 3, 5, 6, 8, 9], 0] = 10
    t[[3, 4, 7, 10], 1] = 10
    f = area.floating_catchment(t, [1, 1], np.ones(15), 30)
    assert f["ratio"] == approx([1 / 8, 1 / 4]) and f["access"][[0, 3, 4, 14]] == approx([1 / 8, 3 / 8, 1 / 4, 0])
    assert f["access"].sum() == approx(2) and f["left_out"] == 4
    rng = np.random.default_rng(0)
    t, people, supply = area.travel_minutes(*_grid7()), rng.integers(1, 9000, 49), np.where(np.arange(49) % 16 == 5, 20, 0)
    for reach in (10, 30, 50):
        f = area.floating_catchment(t, supply, people, reach)
        assert (people * f["access"]).sum() == approx(supply.sum())                              # the weighted mean never moves
        assert f["left_out"] == people[f["access"] == 0].sum()
    f = area.floating_catchment([[10.0, 99.0]], [1, 1], [5], 10)                                   # a time equal to the reach counts; a site nobody reaches gets 0
    assert f["access"] == approx([0.2]) and f["ratio"][1] == 0


def test_spatial_place_site():
    t = area.travel_minutes([0, 0, 0], [0, 1, 2], per_cell=10, floor=0)
    p = area.place_site(t, [1, 0, 0], [10, 10, 10], 10, 1)
    assert list(p["sites"]) == [1, 2] and list(p["in_reach"]) == [30, 20]
    assert p["access"][:, 0] == approx([1 / 20 + 1 / 30, 1 / 20 + 1 / 30, 1 / 30]) and p["access"][:, 1] == approx([1 / 20, 1 / 10, 1 / 20])
    rng = np.random.default_rng(1)
    t, people, supply = area.travel_minutes(*_grid7()), rng.integers(1, 9000, 49), np.where(np.arange(49) % 16 == 5, 20, 0)
    p = area.place_site(t, supply, people, 25, 12)
    for k in (0, 17, 40):                                                                        # the shortcut equals scoring the whole map again
        more = supply.astype(float)
        more[p["sites"][k]] = 12
        f = area.floating_catchment(t, more, people, 25)
        assert p["access"][:, k] == approx(f["access"]) and p["left_out"][k] == f["left_out"] and p["lowest"][k] == approx(f["access"].min())
    for i in range(49):                                                                          # best site for one area = the emptiest catchment that reaches it
        near = t[i, p["sites"]] <= 25
        assert p["in_reach"][p["access"][i].argmax()] == p["in_reach"][near].min() if near.any() else True


def test_spatial_expected_left_out():
    t = np.array([[30.0, 30.0], [99.0, 99.0]])
    assert area.expected_left_out(t, [1, 0], [100, 0], 30, 2) == approx([25]) and area.place_site(t, [1, 0], [100, 0], 30, 1)["left_out"] == [0]
    rng = np.random.default_rng(2)
    t, people, supply = area.travel_minutes(*_grid7()), rng.integers(1, 9000, 49), np.where(np.arange(49) % 16 == 5, 20, 0)
    exact = area.expected_left_out(t, supply, people, 30, 2)
    draws = np.mean([area.place_site(t + rng.normal(0, 2, t.shape), supply, people, 30, 1)["left_out"] for _ in range(3000)], 0)
    assert draws == approx(exact, rel=0.05, abs=150)                                             # the formula is the average over redrawn times
    assert area.expected_left_out(t, supply, people, 30, 1e-6) == approx(area.place_site(t, supply, people, 30, 1)["left_out"])
    with pytest.raises(ValueError):
        area.expected_left_out(t, supply, people, 30, 0)


# ── recommenders ────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import recommenders as rc  # noqa: E402


def test_recommenders_hide_one():
    S, h = rc.hide_one([[0, 1, 0]])
    assert S.tolist() == [[0, 0, 0]] and h.tolist() == [1]
    X = np.tile([1, 0, 1, 1], (30000, 1))
    S, h = rc.hide_one(X, 3)
    assert (S.sum(1) == 2).all() and (S[np.arange(len(X)), h] == 0).all()
    assert np.bincount(h, minlength=4) / len(X) == approx([1 / 3, 0, 1 / 3, 1 / 3], abs=0.01)     # each held item equally often
    with pytest.raises(ValueError):
        rc.hide_one([[0, 0]])


def test_recommenders_neighbour_votes():
    past, now = [[1, 1, 1, 0], [1, 0, 0, 1], [1, 1, 0, 0]], [[1, 1, 0, 0]]
    c = 2 / math.sqrt(6)
    assert rc.neighbour_votes(past, now, 2)[0] == approx([1 + c, 1 + c, c, 0])
    assert rc.neighbour_votes(past, now, 2, useful_only=True)[0] == approx([c + 0.5, c, c, 0.5])
    assert rc.neighbour_votes(past, now, 3, "contained")[0] == approx([2.5, 2, 1, 0.5])
    assert rc.neighbour_votes(past, now, 3, "jaccard")[0] == approx([2 / 3 + 1 / 3 + 1, 2 / 3 + 1, 2 / 3, 1 / 3])
    many = rc.neighbour_votes(past, now, [1, 2, 99])                                             # one sort, several k; k is capped at the past patients
    assert many.shape == (3, 1, 4) and many[1] == approx(rc.neighbour_votes(past, now, 2)) and many[2] == approx(rc.neighbour_votes(past, now, 3))
    assert (rc.neighbour_votes(past, [[0, 0, 0, 0]], 2) == 0).all()                              # an empty list gets no votes
    with pytest.raises(ValueError):
        rc.neighbour_votes(past, now, 1, "euclid")


def test_recommenders_found_at():
    s, none = [[3, 2, 2, 1]], [[0, 0, 0, 0]]
    assert rc.found_at(s, none, [1], (1, 2, 3)).tolist() == [[0, 0.5, 1]]
    assert rc.found_at(s, [[1, 0, 0, 0]], [1], (1, 2, 3)).tolist() == [[0.5, 1, 1]]
    assert rc.found_at(np.zeros((1, 4)), [[1, 0, 0, 0]], [2], (1, 3)) == approx(np.array([[1 / 3, 1]]))   # no scores at all: a random guess


def test_recommenders_two_tower_loss_grad():
    rng = np.random.default_rng(0)
    W = [rng.normal(size=(3, 5)), rng.normal(size=5), rng.normal(size=(5, 2)), rng.normal(size=(4, 2))]
    F, D, mask, y = rng.normal(size=(6, 3)), np.eye(4), np.zeros((6, 4), bool), np.array([0, 1, 2, 3, 0, 1])
    mask[:, 3] = y != 3
    flat = [W[0], W[1], np.zeros((5, 2)), W[3]]
    out = rc.two_tower_loss_grad(flat, F[y != 3], D, mask[y != 3], y[y != 3])
    assert out["loss"] == approx(LN3) and out["prob"][0] == approx([1 / 3, 1 / 3, 1 / 3, 0])
    g = rc.two_tower_loss_grad(W, F, D, mask, y)["grads"]
    for w, dw in zip(W, g):                                                                      # every gradient against central differences
        for i in np.ndindex(w.shape):
            w[i] += 1e-6
            up = rc.two_tower_loss_grad(W, F, D, mask, y)["loss"]
            w[i] -= 2e-6
            down = rc.two_tower_loss_grad(W, F, D, mask, y)["loss"]
            w[i] += 1e-6
            assert dw[i] == approx((up - down) / 2e-6, abs=1e-7)


def test_recommenders_two_tower_fit():
    side = np.repeat(np.eye(2), 50, 0)
    fit = rc.two_tower_fit(side, side, np.eye(2), k=2, hidden=4, blank=1.0, epochs=200, batch=25)
    assert fit["history"][0] > 0.3 and fit["history"][-1] < 0.05
    s = rc.two_tower_scores(fit, np.zeros((2, 2)), np.eye(2), np.eye(2))
    assert s[0, 0] > s[0, 1] and s[1, 1] > s[1, 0]


def test_recommenders_two_tower_scores():
    W = [np.zeros((3, 1)), np.array([math.atanh(0.5)]), np.array([[2.0]]), np.array([[1.0], [3.0]])]
    assert rc.two_tower_scores({"W": W}, [[0, 0]], [[1]], np.eye(2))[0] == approx([1, 3])
    assert rc.two_tower_scores({"W": W}, [[0, 0]], [[1]], [[1, 1]])[0] == approx([4])              # a medicine unseen in training needs only its features


def _classes():
    from datasets import DRUG_CLASSES
    names = [d for ds in DRUG_CLASSES.values() for d in ds]
    return names, np.array([c for c, ds in enumerate(DRUG_CLASSES.values()) for _ in ds]), list(DRUG_CLASSES)


def test_recommenders_missing_probability():
    names, cls, classes = _classes()
    at, gi, pain = names.index, classes.index("gi"), classes.index("pain")
    S, K = np.zeros((1, 28)), np.zeros((1, 7))
    S[0, at("ppi")], K[0, gi] = 1, 1
    p = rc.missing_probability(S, names, K)[0]
    assert p[at("laxative")] == approx(0.5) and p[at("antiemetic")] == approx(0.5)
    K[0, pain] = 1                                                                               # pain recorded, nothing listed for it: the gap is there
    assert rc.missing_probability(S, names, K)[0][cls == pain] == approx([0.25] * 4)
    from datasets import load_prescribing
    df = load_prescribing(40000, seed=7, as_frame=True)                                          # against 40,000 generated patients
    df = df[df.kind == "drug"]
    X = np.zeros((40000, 28))
    X[df.patient_id, df.item.map({d: j for j, d in enumerate(names)})] = 1
    S, h = rc.hide_one(X, 7)
    p = rc.missing_probability(S, names)
    assert p.sum(1) == approx(1) and (p[S > 0] == 0).all()
    own = p[np.arange(len(h)), h]
    for low, high in ((0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)):                             # a stated chance comes true that often
        pick = (p > low) & (p <= high)
        assert (np.eye(28)[h][pick]).mean() == approx(p[pick].mean(), abs=0.01)
    assert own.mean() > 0.15


def test_recommenders_empty_list_probability():
    names, cls, classes = _classes()
    K = np.zeros((2, 7))
    K[0, classes.index("gi")] = K[1, classes.index("gi")] = K[1, classes.index("anticoag")] = 1
    p = rc.empty_list_probability(K, names)
    assert p[0][cls == classes.index("gi")] == approx([1 / 3] * 3) and p[1][p[1] > 0] == approx([1 / 6] * 6) and p.sum(1) == approx([1, 1])
    n_c = np.bincount(cls)
    every = np.array([[c >> j & 1 for j in range(7)] for c in range(1, 128)])
    p = rc.empty_list_probability(every, names)
    for k, q in zip(every, p):                                                                   # smaller classes first, whatever the conditions
        top = [q[cls == c][0] for c in sorted(np.flatnonzero(k), key=lambda c: n_c[c])]
        assert all(a >= b - 1e-12 for a, b in zip(top, top[1:]))
    with pytest.raises(ValueError):
        rc.empty_list_probability(np.zeros((1, 7)), names)


def test_recommenders_condition_rule():
    M = [[1, 0], [1, 0], [0, 1]]
    past, Kp = [[1, 0, 0], [1, 1, 1]], [[1, 0], [1, 1]]
    assert rc.condition_rule(past, Kp, [[1, 0, 0]], [[1, 1]], M)[0] == approx([0.75, 0.75, 2])
    assert rc.condition_rule(past, Kp, [[1, 0, 0]], [[0, 0]], M)[0] == approx([0.75, 0.75, 0])   # a listed medicine implies its condition
    assert rc.condition_rule([[1, 0, 0]], [[1, 0]], [[0, 0, 0]], [[1, 0]], M)[0] == approx([2, 2, 0])  # b, never taken, gets its class's share


def test_recommenders_first_k():
    assert rc.first_k([[3, 2, 1, 4]], [[0, 0, 0, 1]], 2).tolist() == [[0, 1]]
    tied = rc.first_k(np.zeros((30000, 4)), np.tile([1, 0, 0, 0], (30000, 1)), 1)
    assert np.bincount(tied[:, 0], minlength=4) / 30000 == approx([0, 1 / 3, 1 / 3, 1 / 3], abs=0.01)
    rng = np.random.default_rng(0)                                                               # on average the list shown finds what found_at says
    s, S, h = rng.integers(0, 3, (20000, 5)), np.zeros((20000, 5)), rng.integers(0, 5, 20000)
    assert (rc.first_k(s, S, 2) == h[:, None]).any(1).mean() == approx(rc.found_at(s, S, h, (2,)).mean(), abs=0.01)


def test_recommenders_completes_pair():
    out = rc.completes_pair([[1, 0, 0], [0, 0, 1], [1, 1, 0]], ["a", "b", "c"], [("a", "b")])
    assert out.tolist() == [[False, True, False], [False] * 3, [False] * 3]


def test_recommenders_pair_event_share():
    E = rc.pair_event_share([[1, 1, 0], [1, 1, 0], [1, 0, 1]], [1, 0, 1])
    assert E == approx(np.array([[0, 0.5, 1], [0.5, 0, 0], [1, 0, 0]]))


# ── bayes (23.01.01) ────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import bayes as by  # noqa: E402


def _normal_logpost(mean, cov):
    """A normalised Normal target in the (values, gradients) form the samplers take: its log evidence is 0."""
    mean, P = np.asarray(mean, float), np.linalg.inv(np.atleast_2d(cov))
    const = 0.5 * np.linalg.slogdet(P)[1] - 0.5 * len(mean) * math.log(2 * math.pi)

    def f(x):
        r = np.asarray(x, float) - mean
        return const - 0.5 * ((r @ P) * r).sum(-1), -r @ P
    return f


def _slope(f, x, h=1e-5):
    """Numerical gradient of a log posterior at one point."""
    return np.array([(f(x + h * e)[0] - f(x - h * e)[0]) / (2 * h) for e in np.eye(len(x))])


def test_bayes_beta_log_evidence():
    assert by.beta_log_evidence(8, 10) == approx(math.log(1 / 495)) == approx(-6.20455776)
    from scipy.integrate import quad
    from scipy.stats import beta
    assert math.exp(by.beta_log_evidence(3, 7, 4, 2)) == approx(quad(lambda t: t ** 3 * (1 - t) ** 4 * beta.pdf(t, 4, 2), 0, 1)[0])


def test_bayes_beta_elbo():
    assert by.beta_elbo(1, 1, 8, 10) == approx(-10)
    assert by.beta_elbo(9, 3, 8, 10) == approx(by.beta_log_evidence(8, 10))
    c, d = np.meshgrid(np.linspace(1, 20, 39), np.linspace(1, 20, 39))
    assert (by.beta_elbo(c, d, 8, 10) <= by.beta_log_evidence(8, 10) + 1e-12).all()             # a lower bound, met only at the posterior


def test_bayes_beta_predictive():
    assert by.beta_predictive(1, 1, 9, 3) == approx(0.75)
    assert by.beta_predictive([0, 1, 2], 2, 1, 1) == approx([1 / 3] * 3)
    from scipy.stats import betabinom
    assert by.beta_predictive(np.arange(101), 100, 9, 3) == approx(betabinom.pmf(np.arange(101), 100, 9, 3))


def test_bayes_beta_coverage():
    c = by.beta_coverage(0.9, 1, m=1, level=0.9)
    assert (c["interval"], c["predictive"], c["plugin"]) == (approx(0.9), approx(1.0), approx(0.82))
    rng = np.random.default_rng(0)                                                               # averaged over the prior it is the stated level
    assert np.mean([by.beta_coverage(t, 12, 4, 2)["interval"] for t in rng.beta(4, 2, 4000)]) == approx(0.95, abs=0.005)
    assert by.beta_coverage(0.5, 10, 450, 50)["interval"] == approx(0)                           # a strong prior in the wrong place


def test_bayes_probit_logpost():
    v, g = by.probit_logpost([0.0], [[1.0]], [1], [0.0], [[1.0]])
    assert v == approx(-1.61208571) and g == approx([math.sqrt(2 / math.pi)])
    rng = np.random.default_rng(1)
    X, y = np.column_stack([np.ones(30), rng.normal(size=30)]), rng.integers(0, 2, 30)
    f = lambda b: by.probit_logpost(b, X, y, [0.2, -0.1], [[2.0, 0.5], [0.5, 3.0]])
    b = np.array([0.4, -0.7])
    assert f(b)[1] == approx(_slope(f, b), rel=1e-5)
    v, g = f(np.array([b, 2 * b]))
    assert v == approx([f(b)[0], f(2 * b)[0]]) and g[1] == approx(f(2 * b)[1])
    from scipy.stats import multivariate_normal, norm
    assert f(b)[0] == approx(norm.logcdf((2 * y - 1) * (X @ b)).sum() + multivariate_normal.logpdf(b, [0.2, -0.1], np.linalg.inv([[2.0, 0.5], [0.5, 3.0]])))


def test_bayes_latent_class_logpost():
    v, g = by.latent_class_logpost(np.zeros(3), [1, 1], [[0], [1]])
    assert v == approx(2 * math.log(0.5) + 3 * math.log(0.25)) == approx(-5.54517744) and g == approx([0, 0, 0], abs=1e-12)
    cells = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    n = np.array([5, 9, 2, 6, 5, 3, 5, 8])
    x = np.array([-0.3, 0.5, 1.0, -0.2, 0.7, 0.1, 1.5])
    floor = [0, 0.5, 0, 0, 0.5, 0, 0]
    for prior in ((1, 1), ([1, 75, 1, 1, 1, 1, 1], [1, 25, 1, 1, 1, 1, 1])):
        f = lambda q: by.latent_class_logpost(q, n, cells, floor, *prior)
        assert f(x)[1] == approx(_slope(f, x), rel=1e-5)
    g = lambda q: by.latent_class_logpost(q, n, cells)[0]
    assert g(x) == approx(g(np.r_[-x[0], -x[4:], -x[1:4]]))                                      # ill and well swapped: the mirror answer, as high


def test_bayes_grid_posterior():
    G = by.grid_posterior(_normal_logpost([1.0], [[4.0]]), [0.0])
    assert G["mean"] == approx([1.0], abs=1e-6) and G["cov"][0, 0] == approx(4.0, rel=1e-6) and G["log_evidence"] == approx(0, abs=1e-8)
    S = np.array([[1.0, 0.9], [0.9, 2.0]])
    G = by.grid_posterior(_normal_logpost([1.0, -2.0], S), [0.0, 0.0])
    assert G["cov"] == approx(S, rel=1e-5) and G["log_evidence"] == approx(0, abs=1e-6) and G["laplace_cov"] == approx(S, rel=1e-4)


def test_bayes_weighted_quantile():
    assert by.weighted_quantile([3, 1, 2], [0.25, 0.25, 0.5], 0.5) == approx(2)
    assert by.weighted_quantile([1, 2, 3], [0.25, 0.5, 0.25], 0.3125) == approx(1.5)


def test_bayes_metropolis():
    f = _normal_logpost([0.0], [[1.0]])
    d, a = by.metropolis(f, [[0.5], [-2.0]], 0.0, 10)
    assert (a == 1).all() and (d[0] == 0.5).all() and (d[1] == -2.0).all()
    d, a = by.metropolis(f, np.zeros((200, 1)), 2.4, 2000, seed=1)
    assert d[:, 200:].mean() == approx(0, abs=0.02) and d[:, 200:].var() == approx(1, abs=0.03) and a.mean() == approx(0.44, abs=0.02)


def test_bayes_hmc():
    from scipy.special import expit, log_expit
    seen = []

    def f(x):
        seen.append(x.copy())
        return 9 * log_expit(x[:, 0]) + 3 * log_expit(-x[:, 0]), 9 - 12 * expit(x)
    assert f(np.zeros((1, 1)))[1] == approx(3)
    seen.clear()
    by.hmc(f, [[0.0]], 0.5, 1, 1, seed=3, jitter=0.0)
    p = np.random.default_rng(3)
    p.uniform(1, 1, (1, 1))
    assert seen[1][0, 0] == approx(0.5 * (p.standard_normal() + 0.25 * 3))                       # x = eps·(p + eps/2·slope): 0.375 if p were 0
    g = _normal_logpost([0.0], [[1.0]])
    assert (by.hmc(g, np.zeros((4, 1)), 1e-6, 1, 20)[1] == 1).all()
    d, a = by.hmc(_normal_logpost([1.0, -1.0], [[1.0, 0.9], [0.9, 1.0]]), np.zeros((100, 2)), 0.25, 12, 1000, seed=2)
    d = d[:, 100:].reshape(-1, 2)
    assert d.mean(0) == approx([1, -1], abs=0.03) and np.cov(d.T) == approx(np.array([[1, 0.9], [0.9, 1]]), abs=0.03) and a.mean() > 0.9


def test_bayes_split_rhat():
    assert by.split_rhat([[1, 2, 1, 2], [3, 4, 3, 4]]) == approx(1.77951304)
    import arviz as az
    x = np.random.default_rng(0).normal(size=(4, 500)) + np.arange(4)[:, None] / 5
    assert by.split_rhat(x) == approx(float(az.rhat(x, method="split")))
    assert by.split_rhat(np.stack([x, x + 1])) == approx([by.split_rhat(x)] * 2)


def test_bayes_ess():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 20000))
    assert by.ess(x) / 80000 == approx(1, abs=0.05)
    y = x.copy()
    for t in range(1, 20000):
        y[:, t] = 0.5 * y[:, t - 1] + x[:, t]
    assert by.ess(y) / 80000 == approx(1 / 3, abs=0.02)
    import arviz as az
    assert by.ess(y[:, :1000]) == approx(float(az.ess(y[:, :1000], method="mean")), rel=0.01)
    assert by.ess(x, tail=0.95) / 80000 == approx(1, abs=0.05) and by.ess(y, tail=0.95) > by.ess(y)  # in an AR(1) chain the tails forget sooner
    z = x[:, :10000].copy()
    for t in range(1, 10000):
        z[:, t] = -0.5 * z[:, t - 1] + x[:, t]                                                   # swings from side to side: the mean is easy, the limits are not
    assert by.ess(z) > 40000 > by.ess(z, tail=0.95)


def test_bayes_gaussian_vi():
    f = _normal_logpost([1.0, -1.0], [[1.0, 0.9], [0.9, 1.0]])
    mf, fr = by.gaussian_vi(f, [0.0, 0.0]), by.gaussian_vi(f, [0.0, 0.0], full_rank=True)
    assert mf["sd"] == approx([math.sqrt(0.19)] * 2, rel=0.03) and mf["mean"] == approx([1, -1], abs=0.05)
    assert mf["elbo"] == approx(0.5 * math.log(0.19), abs=0.03) and mf["cov"][0, 1] == 0
    assert fr["cov"] == approx(np.array([[1, 0.9], [0.9, 1]]), abs=0.05) and fr["elbo"] == approx(0, abs=0.02)
    assert len(mf["trace"]) == 2000 and mf["trace"][0] < mf["trace"][-500:].mean()


# ── a network's posterior and its doubt (23.02.01) ──────────────────────────────────────────────────────────────────
def test_bayes_bnn_logits():
    z = np.array([[1.0, 0, 1, 0]])
    assert by.bnn_logits(z, [[1.0], [-1.0]], 1) == approx(np.array([[1.0, 0.0]]))
    assert by.bnn_logits(z, [[1.0]], 1, width=2.0) == approx(np.array([[4.0]]))
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1, 3))
    x *= math.sqrt(3) / np.linalg.norm(x)                                    # ‖x‖²/d = 1: variance s² + s⁴
    for h, s in ((2, 1.0), (16, 1.5)):
        f = by.bnn_logits(rng.standard_normal((200_000, 3 * h + 2 * h + 1)), x, h, s)
        assert f.mean() == approx(0, abs=0.03) and f.var() == approx(s ** 2 + s ** 4, rel=0.03)
    Z, X = rng.standard_normal((4, 11)), rng.normal(size=(4, 5, 3))          # a set of patients for each network
    assert by.bnn_logits(Z, X, 2)[2] == approx(by.bnn_logits(Z[2:3], X[2], 2)[0])


def test_bayes_bnn_logpost():
    v, g = by.bnn_logpost(np.array([[1.0, 0, 1, 0]]), [[1.0]], [1], 1)
    assert v[0] == approx(-4.98901582) and g[0] == approx([-0.73105858, 0.26894142, -0.73105858, 0.26894142])
    rng = np.random.default_rng(1)
    X, y, Z = rng.normal(size=(7, 3)), rng.integers(0, 2, 7), rng.standard_normal((2, 11))
    v, g = by.bnn_logpost(Z, X, y, 2, 1.7)
    one = lambda z: tuple(np.asarray(a)[0] for a in by.bnn_logpost(z[None], X, y, 2, 1.7))
    assert g[1] == approx(_slope(one, Z[1]), abs=1e-6)
    own = by.bnn_logpost(Z, np.stack([X, 2 * X]), np.stack([y, 1 - y]), 2, 1.7)   # each network its own patients
    other = by.bnn_logpost(Z[1:], 2 * X, 1 - y, 2, 1.7)
    assert own[0][0] == approx(v[0]) and own[0][1] == approx(other[0][0]) and own[1][1] == approx(other[1][0])


def test_bayes_bnn_fit():
    prior = by.bnn_fit(np.zeros((6, 0, 1)), np.zeros((6, 0)), hidden=4, width=1.0, step=0.3, leaps=5, draws=1500, burn=50, keep=300)
    f = by.bnn_predict_proba(prior, [[1.0]], logit=True)                     # no patients: the prior
    assert f.shape == (1200, 6, 1) and f.mean() == approx(0, abs=0.08) and f.var() == approx(2, rel=0.1)
    X, y, new = np.array([[-1.0], [-0.5], [0.5], [1.5]]), np.array([0, 0, 1, 1]), np.array([[-2.0], [0.0], [1.0]])
    fit = by.bnn_fit(X, y, hidden=2, width=2.0, step=0.15, leaps=15, draws=4000, burn=300, chains=8, keep=1000)
    Z = np.random.default_rng(0).standard_normal((400_000, 7))               # the same posterior by weighting prior draws
    F = by.bnn_logits(Z, np.concatenate([X, new]), 2, 2.0)
    w = np.exp((y * F[:, :4] - np.logaddexp(0, F[:, :4])).sum(1))
    exact = (w[:, None] / (1 + np.exp(-F[:, 4:]))).sum(0) / w.sum()
    assert by.bnn_predict_proba(fit, new).mean(0)[0] == approx(exact, abs=0.015)
    assert fit["accept"].min() > 0.6 and (by.bnn_rhat(fit, new) < 1.02).all()


def test_bayes_bnn_predict_proba():
    fit = {"Z": np.array([[[0.0, 0, 0, 1]], [[0, 0, 0, -1]]]), "hidden": 1, "width": 1.0}
    p = by.bnn_predict_proba(fit, [[3.0], [-3.0]])
    assert p.shape == (2, 1, 2) and p[:, 0, 0] == approx([0.73105858, 0.26894142]) and p.mean(0) == approx(0.5)
    assert by.bnn_predict_proba(fit, [[3.0]], logit=True).ravel() == approx([1, -1])


def test_bayes_bnn_rhat():
    Z = np.random.default_rng(0).standard_normal((1, 4, 2000, 4))
    fit = {"chains": Z, "hidden": 1, "width": 1.0}
    r = by.bnn_rhat(fit, [[1.0], [0.5]])
    assert r.shape == (1, 2) and r == approx(1, abs=0.03)
    Z[0, 0, :, 3] += 5
    assert (by.bnn_rhat(fit, [[1.0], [0.5]]) > 1.5).all()


def test_bayes_doubt_split():
    d = by.doubt_split(np.array([[0.5, 0.0, 0.25], [0.5, 1.0, 0.75]]))
    assert d["mean"] == approx(0.5) and d["total"] == approx([1, 1, 1]) and d["sd"] == approx([0, 0.5, 0.25])
    assert d["within"] == approx([1, 0, 0.81127812]) and d["between"] == approx([0, 1, 0.18872188])
    w = by.doubt_split(np.array([0.0, 1.0]), weights=[3, 1])
    assert w["mean"] == approx(0.25) and w["total"] == approx(0.81127812) and w["between"] == approx(0.81127812)


def test_evaluation_referral():
    w, d = [1, 0, 0, 1, 0], [0.9, 0.8, 0.1, 0.2, 0.3]
    r = ev.referral(w, d, [0, 0.2, 0.6, 0.8])
    assert r["left"] == approx([0.4, 0.2, 0.2, 0]) and r["caught"] == approx([0, 0.5, 0.5, 1])
    two = ev.referral([w, [0] * 5], [d, d], [0.2])
    assert two["left"][0] == approx([0.2, 0]) and np.isnan(two["caught"][0, 1])
    assert ev.referral(w, np.exp(d), [0.6])["left"] == approx(ev.referral(w, d, [0.6])["left"])


def test_evaluation_interval_score():
    assert ev.interval_score([12, 15, 9.5], 10, 14) == approx([4, 44, 24])
    y = np.random.default_rng(0).normal(size=400)                         # 40 x the two pinball losses
    pin = rg.pinball_loss(y, np.full(400, -1.5), 0.025) + rg.pinball_loss(y, np.full(400, 2.0), 0.975)
    assert ev.interval_score(y, -1.5, 2.0).mean() == approx(40 * pin)


def test_evaluation_onset_alarms():
    s, o = [[0, 2, 0, 1, 3], [0, 3, 1, 0, 3]], [1, np.nan]
    assert ev.onset_alarms(s, o, 2)["delay"] == approx([3]) and ev.onset_alarms(s, o, 0.5)["delay"] == approx([2])
    r = ev.onset_alarms(s, o, 2)
    assert r["false"] == approx(0.4) and r["ever"] == 1 and ev.onset_alarms(s, o, 5)["delay"][0] == np.inf
    late = ev.onset_alarms(s, o, 2, first=2)                              # the ring at index 1 is ignored
    assert late["false"] == approx(1 / 3) and late["delay"] == approx([3])


# ── search (23.02.03) ───────────────────────────────────────────────────────────────────────────────────────────────
def test_search_expected_improvement():
    assert se.expected_improvement([0, 1, 3, 0], [1, 2, 0, 0], 0) == approx([0.39894228, 1.39559312, 3, 0])
    assert se.expected_improvement(3, 0, 1) == approx(2)
    z = np.random.default_rng(0).standard_normal(400_000)                 # the average gain, by drawing
    assert se.expected_improvement(0.4, 0.7, 1.0) == approx(np.maximum(0.4 + 0.7 * z - 1.0, 0).mean(), abs=2e-3)


def test_search_surrogate_condition():
    one = se.surrogate_condition([0.0], [2.0], 1, 1, 1, 0)
    assert one["alpha"] == approx([1]) and one["lml"] == approx(-2.26551212)
    two = se.surrogate_condition([[0, 0], [1, 2]], [0, 0], 2, (1, 2), 1)
    assert (two["L"] @ two["L"].T)[0, 1] == approx(1.47151776) and (two["L"] @ two["L"].T)[0, 0] == approx(5)
    x, y = [0.0, 1.5, 4.0], [1.0, 3.0, 2.0]
    assert se.surrogate_condition(x, y, 1.3, 2, 0.4, 1)["lml"] == approx(rg.gp_condition(x, y, "rbf", {"sd": 1.3, "ell": 2}, 0.4, 1)["lml"])


def test_search_surrogate_fit():
    four = se.surrogate_fit([0, 100, 200, 300], [1, -1, 1, -1], ell=(0.5, 1))
    assert four["lml"] == approx(-5.67575413) and four["sd"] ** 2 + four["noise_sd"] ** 2 == approx(1, rel=1e-3)
    r = np.random.default_rng(0)                                          # one setting: the same peak as regression.gp_fit
    x = np.sort(r.uniform(0, 1, 25))
    y = np.sin(6 * x) + r.normal(0, 0.1, 25)
    s = float(np.std(y))
    old = rg.gp_fit(x, y, "rbf", bounds={"sd": (0.1 * s, 10 * s), "ell": (0.05, 2), "noise_sd": (1e-3 * s, s)})
    assert se.surrogate_fit(x, y, n_starts=8)["lml"] == approx(old["lml"], abs=1e-4)
    X = r.uniform(0, 1, (80, 2))                                          # the second setting does nothing: a long length scale
    f = se.surrogate_fit(X, np.sin(6 * X[:, 0]) + r.normal(0, 0.05, 80))
    assert f["ell"][1] > 3 * f["ell"][0] and f["noise_sd"] == approx(0.05, rel=0.3)


def test_search_surrogate_predict():
    p = se.surrogate_predict(se.surrogate_condition([0.0], [2.0], 1, 1, 1, 0), [1.0])
    assert (p["mean"][0], p["sd_f"][0], p["sd_y"][0]) == approx((0.60653066, 0.90336055, 1.34761281))
    x, y, new = [0.0, 1.5, 4.0], [1.0, 3.0, 2.0], [0.7, 9.0]
    a = se.surrogate_predict(se.surrogate_condition(x, y, 1.3, 2, 0.4, 1), new)
    b = rg.gp_predict(rg.gp_condition(x, y, "rbf", {"sd": 1.3, "ell": 2}, 0.4, 1), new)
    assert all(a[k] == approx(b[k]) for k in ("mean", "sd_f", "sd_y"))


def test_search_bayes_search():
    S = {"sd": 1, "ell": 0.5, "noise_sd": 0.1}
    for rule in ("ei", "mean", "sd"):
        assert se.bayes_search([0, 5, 0].__getitem__, [0, 0.5, 1], [0, 2], 3, rule, settings=S)["tried"].tolist() == [0, 2, 1]
    near = {r: se.bayes_search([1, 1, 1].__getitem__, [0, 0.1, 1], [0], 2, r, settings={**S, "mean": 0})["tried"][1] for r in ("sd", "mean")}
    assert near == {"sd": 2, "mean": 1}
    x = np.linspace(0, 1, 101)                                            # a smooth hill: 10 tries land on its top
    hill = -(x - 0.62) ** 2
    r = se.bayes_search(hill.__getitem__, x, [5, 50, 95], 10)
    assert len(set(r["tried"])) == 10 and abs(x[r["tried"][r["scores"].argmax()]] - 0.62) <= 0.011
    again = se.bayes_search(lambda i: 0.0, [0, 1], [0], 5, "sd", repeat=True, settings=S)
    assert len(again["tried"]) == 5 and set(again["tried"]) == {0, 1}     # options may be tried twice


# ── nonparametric (23.03.02) ────────────────────────────────────────────────────────────────────────────────────────
UNIT = {"m0": 0, "k0": 1, "a0": 1, "b0": 1}
TOGETHER = 0.59517618                                                     # two patients at 0: 0.36755260/(0.36755260 + 0.25)


def test_nonparametric_crp_log_prior():
    assert [math.exp(npb.crp_log_prior(s, 1)) for s in ([2, 1], [3])] == approx([1 / 6, 1 / 3])
    assert math.exp(npb.crp_log_prior([1, 1], 2)) == approx(2 / 3)


def test_nonparametric_crp_groups():
    assert npb.crp_groups(3, 1) == approx([1 / 3, 1 / 2, 1 / 6])
    p = npb.crp_groups(500, 2.5)
    assert p.sum() == approx(1) and p @ np.arange(1, 501) == approx((2.5 / (2.5 + np.arange(500))).sum())


def test_nonparametric_group_log_evidence():
    assert npb.group_log_evidence([0], UNIT) == approx(-1.38629436)
    assert math.exp(npb.group_log_evidence([0, 0], UNIT)) == approx(0.36755260 / 4)
    base = {"m0": [0.3, -1], "k0": 0.4, "a0": 2, "b0": [0.5, 1.5]}        # against a brute-force average over centre and spread
    x, (c, v) = np.array([[0.2, 1.0], [1.1, -0.4], [-0.3, 0.1]]), np.meshgrid(np.linspace(-30, 30, 6001), np.exp(np.linspace(-6, 9, 1501)))
    whole = 0.0
    for j in range(2):
        m, b = base["m0"][j], base["b0"][j]
        f = b ** 2 * v ** -3 * np.exp(-b / v) * np.sqrt(0.4 / (2 * np.pi * v)) * np.exp(-0.4 * (c - m) ** 2 / (2 * v))
        for xi in x[:, j]:
            f = f * np.exp(-(xi - c) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)
        whole += math.log((f * v).sum() * 0.01 * 0.01)
    assert npb.group_log_evidence(x, base) == approx(whole, abs=2e-3)


def test_nonparametric_dp_exact():
    two = npb.dp_exact([0, 0], 1, UNIT)
    assert two["together"][0, 1] == approx(TOGETHER) and two["groups"] == approx([TOGETHER, 1 - TOGETHER])
    r = npb.dp_exact([0, 0.1, 4, 4.2, 9], 1, UNIT)
    assert len(r["prob"]) == 52 and r["prob"].sum() == approx(1) and r["together"][0, 1] > r["together"][0, 4]
    with pytest.raises(ValueError):
        npb.dp_exact(np.zeros(11), 1, UNIT)


def test_nonparametric_dp_sample():
    x = np.array([[0.0, 0.2], [0.3, -0.1], [2.5, 2.0], [2.2, 2.4], [5.0, -1.0], [0.1, 2.2]])
    base = {"m0": 0, "k0": 0.2, "a0": 2, "b0": [0.3, 0.6]}
    truth = npb.dp_exact(x, 0.7, base)
    for jumps in (0, 5):                                                  # one patient at a time, then with merge–split moves
        z = npb.dp_sample(x, 0.7, base, chains=4, draws=10_000, burn=100, thin=1, jumps=jumps)["labels"].reshape(-1, 6)
        assert np.bincount(z.max(1), minlength=6) / len(z) == approx(truth["groups"], abs=0.02)
        assert (z[:, :, None] == z[:, None, :]).mean(0) == approx(truth["together"], abs=0.02)
    two = npb.dp_sample([0, 0], 1, UNIT, draws=10_000, burn=10, thin=1)["labels"]
    assert (two[..., 0] == two[..., 1]).mean() == approx(TOGETHER, abs=0.02)
    assert npb.dp_sample([1.0], 1, UNIT, draws=10)["labels"].max() == 0
    a = npb.dp_sample(np.zeros((1, 1)), (3, 2), UNIT, draws=10_000)["alpha"]   # one patient says nothing: the prior, mean 1.5
    assert a.mean() == approx(1.5, abs=0.05)
    same = [npb.dp_sample(x, 1, base, draws=50, seed=3)["labels"] for _ in range(2)]
    assert (same[0] == same[1]).all()


def test_nonparametric_dp_assign():
    p, ld = npb.dp_assign([0], [0], [0], 1, UNIT)
    assert p[0] == approx([TOGETHER, 1 - TOGETHER]) and math.exp(ld[0]) == approx(0.30877630)
    x, base = np.array([0.0, 0.4, 3.0, 3.1]), {"m0": 1, "k0": 0.3, "a0": 2, "b0": 0.5}
    truth, last = npb.dp_exact(x, 1.3, base), npb.dp_exact(x[:3], 1.3, base)   # placing the fourth patient = listing all four
    by_hand = sum(w * npb.dp_assign(x[:3], z, x[3:], 1.3, base)[0][0, z[2]] * math.exp(npb.dp_assign(x[:3], z, x[3:], 1.3, base)[1][0])
                  for z, w in zip(last["labels"], last["prob"]))
    total = sum(w * math.exp(npb.dp_assign(x[:3], z, x[3:], 1.3, base)[1][0]) for z, w in zip(last["labels"], last["prob"]))
    assert by_hand / total == approx(truth["together"][2, 3])


# ── spatial, disease mapping (23.03.03) ─────────────────────────────────────────────────────────────────────────────
PAIR = [[0, 1], [1, 0]]
ONE_SETTING = {"sigma": np.array([1.0]), "phi": np.array([0.5]), "weight": np.array([1.0])}


def test_spatial_icar_network():
    net = area.icar_network(PAIR)
    assert net["scale"] == approx(0.25) and net["variance"] == approx([0, 2]) and net["per_area"] == approx([1, 1])
    row = area.icar_network([[0, 1, 0], [1, 0, 1], [0, 1, 0]])            # three in a row: variances 5/9, 2/9, 5/9 before scaling
    assert row["scale"] == approx((50 / 729) ** (1 / 3)) and row["per_area"] * row["scale"] == approx([5 / 9, 2 / 9, 5 / 9])
    for bad in ([[0, 1], [0, 0]], [[1, 1], [1, 0]], np.zeros((2, 2))):     # one-way, its own neighbour, two islands
        with pytest.raises(ValueError):
            area.icar_network(bad)


def test_spatial_bym2_grid():
    g = area.bym2_grid(0.5, (1, 1), sigmas=3, shares=2)
    assert g["phi"] == approx([0.25, 0.75] * 3) and g["weight"].sum() == approx(1) and g["sigma"][[0, -1]] == approx([0.02, 2])
    assert set(area.bym2_grid(share=0.0)["phi"]) == {0.0}
    fine = area.bym2_grid(0.5, (2, 3), sigmas=400, shares=400)            # prior means: a half-normal above 0.02, and 2/5
    tail = math.erfc(0.02 / 0.5 / math.sqrt(2))
    assert fine["weight"] @ fine["sigma"] == approx(0.5 * math.sqrt(2 / math.pi) * math.exp(-0.04 ** 2 / 2) / tail, abs=2e-3)
    assert fine["weight"] @ fine["phi"] == approx(0.4, abs=1e-3)


def test_spatial_bym2_fit():
    f = area.bym2_fit([4, 4], [4, 4], area.icar_network(PAIR), ONE_SETTING)
    assert f["mode"][0] == approx([0, 0], abs=1e-9) and f["sd"][0] ** 2 == approx([17 / 77] * 2)
    assert f["mean"][0] == approx([-0.10035419] * 2) and f["rr"] == approx([1.01008594] * 2)
    x = np.linspace(-6, 4, 1001)                                          # against brute force over both log risks
    a, b = np.meshgrid(x, x, indexing="ij")
    lp = 11 * a - 7 * np.exp(a) + 20 * b - 20 * np.exp(b) - 0.5 * (2 * a * a - a * b + 2 * b * b) / 3.75
    p = np.exp(lp - lp.max())
    f = area.bym2_fit([11, 20], [7, 20], area.icar_network(PAIR), ONE_SETTING)
    assert f["rr"] == approx([(p * np.exp(a)).sum() / p.sum(), (p * np.exp(b)).sum() / p.sum()], abs=2e-3)
    whole = p.sum() * 0.01 ** 2 * math.exp(lp.max()) / (2 * math.pi * math.sqrt(3.75))
    whole *= math.exp(11 * math.log(7) + 20 * math.log(20) - math.lgamma(12) - math.lgamma(21))
    assert math.exp(f["evidence"][0]) == approx(whole, rel=0.02)
    with pytest.raises(ValueError):
        area.bym2_fit([1, 1], [0, 1], area.icar_network(PAIR), ONE_SETTING)


def test_spatial_bym2_above():
    f = {"weight": np.array([0.25, 0.75]), "mean": np.zeros((2, 1)), "sd": np.array([[1.0], [9.0]])}
    assert area.bym2_above(f, 1.0) == approx([0.5])
    assert area.bym2_above(f, math.e) == approx([0.25 * 0.15865525 + 0.75 * 0.45576412])


def test_spatial_bym2_draws():
    net = area.icar_network([[0, 1, 1, 0], [1, 0, 1, 1], [1, 1, 0, 1], [0, 1, 1, 0]])
    O, E = [9, 14, 12, 30], [10, 10, 10, 20]
    for share, answer in ((1.0, 1.0), (0.0, 0.0)):
        assert area.bym2_draws(area.bym2_fit(O, E, net, area.bym2_grid(share=share)), 50)["share"] == approx([answer] * 50, abs=1e-9)
    f = area.bym2_fit(O, E, net, area.bym2_grid())
    d = area.bym2_draws(f, 40_000)
    assert np.exp(d["log_rr"]).mean(0) == approx(f["rr"], abs=0.01)
    assert (d["log_rr"] > math.log(1.2)).mean(0) == approx(area.bym2_above(f, 1.2), abs=0.01)
    assert d["log_rr"] == approx(d["level"][:, None] + d["spatial"] + d["unstructured"])
    prior = area.bym2_draws(area.bym2_fit(np.zeros(4), np.full(4, 1e-9), net, area.bym2_grid(share=0.5)), 40_000)
    u = prior["spatial"] / (prior["sigma"] * math.sqrt(0.5))[:, None]     # no data: the spatial half is its prior
    assert u.var(0) == approx(net["per_area"], rel=0.03)


# ── graphical (24.01.01) ────────────────────────────────────────────────────────────────────────────────────────────
VEE = {"age": (), "disease": (), "test": ("age", "disease")}
PAIR34 = [(("a",), [1, 3]), (("a", "b"), [[3, 1], [1, 3]])]                # log-odds ln 3 for a, 0 for b, agreement worth 3


def _grid_factors(h, J):
    """A small grid written out as tables, for checking the fast versions."""
    R, C = h.shape
    one = [(((r, c),), np.exp([0, h[r, c]])) for r in range(R) for c in range(C)]
    two = [((v, w), np.exp(J * np.eye(2))) for (v,), _ in one for w in ((v[0] + 1, v[1]), (v[0], v[1] + 1)) if w[0] < R and w[1] < C]
    return one + two


def test_graphical_d_separated():
    import networkx as nx
    assert gr.d_separated(VEE, "age", "disease") and not gr.d_separated(VEE, "age", "disease", ("test",))
    chain = {"a": (), "b": ("a",), "c": ("b",), "copy of b": ("b",)}
    assert not gr.d_separated(chain, "a", "c") and gr.d_separated(chain, "a", "c", ("b",))
    assert not gr.d_separated(chain, "a", "c", ("copy of b",))             # knowing a child of the middle one does not shut the pipe
    r = np.random.default_rng(0)
    for _ in range(200):                                                   # against networkx on random drawings
        up = {i: tuple(j for j in range(i) if r.random() < 0.3) for i in range(7)}
        g = nx.DiGraph([(j, i) for i in up for j in up[i]])
        g.add_nodes_from(range(7))
        a, b, *z = r.permutation(7)[: r.integers(2, 6)].tolist()
        assert gr.d_separated(up, a, b, tuple(z)) == nx.is_d_separator(g, {a}, {b}, set(z))
    with pytest.raises(ValueError):
        gr.d_separated(VEE, "age", "test", ("test",))


def test_graphical_cliques():
    import networkx as nx
    ring = gr.cliques([("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")])
    assert len(ring) == 2 and all(len(c) == 3 for c in ring)
    assert sorted(gr.cliques([(*VEE[v], v) for v in VEE])) == [("age", "disease", "test")]
    assert sorted(gr.cliques([("a",), ("a", "b"), ("b", "c")])) == [("a", "b"), ("b", "c")]
    L = 4
    pairs = [s for s, _ in _grid_factors(np.zeros((L, L)), 1.0)]
    by_row = gr.cliques(pairs, order=[(r, c) for r in range(L) for c in range(L)])
    assert max(map(len, by_row)) == L + 1                                  # an L × L grid: treewidth L
    g = nx.Graph([p for c in by_row for p in itertools.combinations(c, 2)])
    assert nx.is_chordal(g) and {frozenset(c) for c in nx.find_cliques(g)} == {frozenset(c) for c in by_row}
    with pytest.raises(ValueError):
        gr.cliques([("a", "b")], order=["a"])


def test_graphical_fit_tables():
    data = {"ill": [1] * 4 + [0] * 8, "high": [1, 1, 1, 0] + [1] + [0] * 7}
    (_, ill), (scope, high) = gr.fit_tables(data, {"ill": (), "high": ("ill",)})
    assert scope == ("ill", "high") and high[:, 1] == approx([2 / 10, 4 / 6]) and ill == approx([9 / 14, 5 / 14])
    three = gr.fit_tables({"x": [0, 2, 2]}, {"x": ()}, levels={"x": 3}, pseudo=0)[0][1]
    assert three == approx([1 / 3, 0, 2 / 3])


def test_graphical_joint_table():
    assert gr.joint_table([(("a", "b"), [[3, 1], [1, 3]])], "ab") == approx(np.array([[3, 1], [1, 3]]) / 8)
    skew = [(("b", "a"), [[1, 2, 3], [4, 5, 6]])]                          # axes follow names, not the order in the scope
    assert gr.joint_table(skew, "ab") == approx(np.array([[1, 4], [2, 5], [3, 6]]) / 21)


def test_graphical_sum_product():
    net = [(("ill",), [0.9, 0.1]), (("ill", "high"), [[0.8, 0.2], [0.2, 0.8]])]
    out = gr.sum_product(net, {"high": 1})
    assert out["marginals"]["ill"][1] == approx(4 / 13) and out["settled"]
    r = np.random.default_rng(1)
    for _ in range(30):                                                    # tree-shaped drawings, some tables with two parents
        k = r.integers(2, 4, 6)
        up = {0: (), 1: (), 2: (0, 1), 3: (2,), 4: (2,), 5: (4,)}
        tree = [((*up[v], v), r.random([k[u] for u in (*up[v], v)]) + 0.05) for v in up]
        seen = {int(v): int(r.integers(k[v])) for v in r.permutation(6)[: r.integers(0, 4)]}
        joint = gr.joint_table(tree, range(6))
        cut = joint[tuple(slice(seen[v], seen[v] + 1) if v in seen else slice(None) for v in range(6))]
        out = gr.sum_product(tree, seen)
        assert out["settled"] and out["sweeps"] <= 6
        for v in set(range(6)) - set(seen):
            assert out["marginals"][v] == approx(cut.sum(tuple(i for i in range(6) if i != v)) / cut.sum())
    with pytest.raises(ValueError):
        gr.sum_product([(("a", "b"), np.eye(2)), (("a",), [1, 0])], {"b": 1})


def test_graphical_gaussian_log_odds():
    past = {"ill": [0, 0, 1, 1], "test": [-1, 1, 1, 3]}
    out = gr.gaussian_log_odds(past, {"test": [2, 1]}, {"test": ("ill",)}, "ill")
    assert out["test"] == approx([2, 0]) and out["prior"] == approx([0, 0])
    r = np.random.default_rng(2)                                           # a bell-shaped network with known numbers, and a copy
    n, d = 200_000, r.random(200_000) < 0.3
    age = r.normal(0, 1, n)
    a = 1.5 * d + 0.5 * age + r.normal(0, 1, n)
    data = {"ill": d.astype(int), "age": age, "a": a, "copy": a + r.normal(0, 0.1, n)}
    drawn = gr.gaussian_log_odds(data, data, {"a": ("ill", "age"), "copy": ("a",)}, "ill")
    assert set(drawn) == {"prior", "a"}                                    # the copy says nothing once the reading is known
    assert drawn["a"] == approx(1.5 * (a - 0.5 * age - 0.75), abs=0.15)
    assert np.mean(1 / (1 + np.exp(-drawn["a"] - drawn["prior"]))) == approx(0.3, abs=0.005)


def test_graphical_grid_sum_product():
    pair = gr.grid_sum_product(np.array([[LN3, 0.0]]), LN3)
    assert pair["p"] == approx(np.array([[3 / 4, 5 / 8]])) and pair["settled"].all()
    assert gr.sum_product(PAIR34)["marginals"]["b"][1] == approx(5 / 8)
    h = np.random.default_rng(3).normal(0, 1, (2, 3, 3))                   # loops: the same fixed point as the general version
    fast = gr.grid_sum_product(h, 0.8, tol=1e-12)["p"]
    slow = gr.sum_product(_grid_factors(h[1], 0.8), sweeps=500, tol=1e-13)["marginals"]
    assert fast[1] == approx(np.array([[slow[r, c][1] for c in range(3)] for r in range(3)]))
    assert gr.grid_sum_product(h, 0.0)["p"] == approx(1 / (1 + np.exp(-h)))
    assert not gr.grid_sum_product(h, 0.8, sweeps=2)["settled"].any()


def test_graphical_grid_exact():
    assert gr.grid_exact(np.array([[LN3, 0.0]]), LN3) == approx(np.array([[3 / 4, 5 / 8]]))
    assert gr.grid_exact(np.array([[LN3], [0.0]]), LN3) == approx(np.array([[3 / 4], [5 / 8]]))
    h = np.random.default_rng(4).normal(0, 1, (3, 4))                      # against every one of the 4,096 labellings
    joint = gr.joint_table(_grid_factors(h, 0.8), [(r, c) for r in range(3) for c in range(4)])
    truth = [joint.take(1, axis=i).sum() for i in range(12)]
    assert gr.grid_exact(h, 0.8).ravel() == approx(truth)
    tree = np.random.default_rng(5).normal(0, 1, (1, 9))                   # one row is a chain, where messages are exact
    assert gr.grid_exact(tree, 1.5) == approx(gr.grid_sum_product(tree, 1.5, tol=1e-12)["p"])


# ── sequential ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _chain(seed, T=6, k=3, d=2):
    """A random hidden Markov model, one short record from anywhere, its log densities, and every one of its k^T paths added up."""
    r = np.random.default_rng(seed)
    trans = r.dirichlet(np.ones(k), k)
    start, means, sds = r.dirichlet(np.ones(k)), r.normal(0, 2, (k, d)), r.uniform(0.5, 2, (k, d))
    X = r.normal(0, 2, (T, d))
    X[2, 0] = np.nan
    B = sq.emission_logs(X, means, sds)
    net = [((0,), start), *[((t, t + 1), trans) for t in range(T - 1)], *[((t,), np.exp(B[t])) for t in range(T)]]
    return start, trans, means, sds, X, B, net


def test_sequential_emission_logs():
    c = -0.5 * math.log(2 * math.pi)
    assert sq.emission_logs([[0.0]], [[0], [2]], [[1], [1]])[0] == approx([c, c - 2])
    assert sq.emission_logs([[np.nan]], [[0], [2]], [[1], [1]])[0] == approx([0, 0])
    X, mu, sd = np.random.default_rng(1).normal(80, 5, (4, 3)), np.array([[80, 81, 79.0], [70, 90, 85]]), np.array([[1, 2, 3.0], [4, 5, 6]])
    full = M.mixtures.log_gaussian(X, mu, np.array([np.diag(s ** 2) for s in sd]))
    assert sq.emission_logs(X, mu, sd) == approx(full)
    X[1, 2] = np.nan                                                       # a missing reading leaves the others' evidence as it was
    two = M.mixtures.log_gaussian(X[:, :2], mu[:, :2], np.array([np.diag(s[:2] ** 2) for s in sd]))
    assert sq.emission_logs(X, mu, sd)[1] == approx(two[1])


def test_sequential_forward_filter():
    A = [[0.9, 0.1], [0.1, 0.9]]
    out = sq.forward_filter([0.5, 0.5], A, np.log([[1, 4], [1, 1]]))
    assert out["filtered"][:, 1] == approx([0.8, 0.74])
    assert out["loglik"] == approx(math.log(2.5))
    start, trans, _, _, _, B, net = _chain(2)
    joint = gr.joint_table(net, range(6))
    total = np.log(sum(math.exp(sum([math.log(start[z[0]]), *[math.log(trans[a, b]) for a, b in zip(z, z[1:])], *[B[t, s] for t, s in enumerate(z)]]))
                       for z in itertools.product(range(3), repeat=6)))
    got = sq.forward_filter(start, trans, B)
    assert got["loglik"] == approx(total) and got["filtered"][-1] == approx(joint.sum(tuple(range(5))))
    for t in range(1, 7):                                                  # the future never enters: cutting the record changes nothing before the cut
        assert sq.forward_filter(start, trans, B[:t])["filtered"] == approx(got["filtered"][:t])
    far = sq.forward_filter([0.5, 0.5], A, np.tile([-1e5, -1e5 - 1.0], (5000, 1)))
    assert np.isfinite(far["loglik"]) and far["filtered"].sum(1) == approx(np.ones(5000))      # a long record does not underflow
    with pytest.raises(ValueError):
        sq.forward_filter([1, 0], np.eye(2), [[-np.inf, 0.0]])


def test_sequential_forward_backward():
    out = sq.forward_backward([0.5, 0.5], [[0.9, 0.1], [0.1, 0.9]], np.log([[1, 1], [1, 4]]))
    assert out["filtered"][0, 1] == approx(0.5) and out["smoothed"][0, 1] == approx(0.74) and out["moves"][1, 1] == approx(0.72)
    for seed in range(5):                                                  # against every path, and against messages on the chain
        start, trans, _, _, _, B, net = _chain(seed)
        joint, msg = gr.joint_table(net, range(6)), gr.sum_product(net)["marginals"]
        out = sq.forward_backward(start, trans, B)
        for t in range(6):
            assert out["smoothed"][t] == approx(joint.sum(tuple(i for i in range(6) if i != t)))
            assert out["smoothed"][t] == approx(msg[t])
        assert out["moves"] == approx(sum(joint.sum(tuple(i for i in range(6) if i not in (t, t + 1))) for t in range(5)))
    both = np.stack([_chain(0)[5], _chain(1)[5]])                          # several records at once give the same as one at a time
    assert sq.forward_backward(start, trans, both)["smoothed"][1] == approx(sq.forward_backward(start, trans, both[1])["smoothed"])


def test_sequential_viterbi():
    path, logp = sq.viterbi([0.5, 0.5], [[0.9, 0.1], [0.1, 0.9]], np.log([[1, 4], [2, 1], [1, 4]]))
    assert path.tolist() == [1, 1, 1] and logp == approx(math.log(6.48))
    for seed in range(5):
        start, trans, _, _, _, B, net = _chain(seed)
        joint = gr.joint_table(net, range(6))
        path, logp = sq.viterbi(start, trans, B)
        assert tuple(path) == np.unravel_index(joint.argmax(), joint.shape)
        assert logp == approx(math.log(joint.max()) + sq.forward_filter(start, trans, B)["loglik"])
    one_way = [[0.5, 0.5], [0, 1]]                                         # a forbidden move is never taken, however good the fit
    assert (np.diff(sq.viterbi([0.5, 0.5], one_way, np.log([[1, 9], [9, 1], [1, 9], [9, 1]]))[0]) >= 0).all()


def test_sequential_baum_welch():
    X = np.array([[[0.0], [0], [10], [10]]])
    one = sq.baum_welch(X, [0.5, 0.5], [[0.5, 0.5], [0.5, 0.5]], [[0], [10]], [[1], [1]], max_iter=1)
    assert one["start"] == approx([1, 0]) and one["means"].ravel() == approx([0, 10])
    assert one["trans"] == approx(np.array([[0.5, 0.5], [0, 1]]), abs=1e-12)
    r = np.random.default_rng(3)                                           # records drawn from a known model, a tenth of readings missing
    start, A, mu, sd = np.array([0.8, 0.2, 0]), np.array([[0.95, 0.05, 0], [0.1, 0.8, 0.1], [0, 0.05, 0.95]]), np.array([[0, 0], [2, -1], [5, -4.0]]), np.ones((3, 2))
    z = np.empty((300, 80), int)
    z[:, 0] = (r.random(300)[:, None] > start.cumsum()).sum(1)
    for t in range(1, 80):
        z[:, t] = (r.random(300)[:, None] > A[z[:, t - 1]].cumsum(1)).sum(1)
    X = mu[z] + r.normal(0, 1, (300, 80, 2))
    X[r.random(X.shape) < 0.1] = np.nan
    fit = sq.baum_welch(X, np.full(3, 1 / 3), np.full((3, 3), 1 / 3), [[-1, 0], [2, 0], [4, -3]], np.full((3, 2), 2.0))
    assert fit["converged"] and fit["trans"] == approx(A, abs=0.015) and fit["means"] == approx(mu, abs=0.06) and fit["sds"] == approx(sd, abs=0.04)
    assert (np.diff(fit["history"]) > -1e-12).all() and len(fit["trail"]) == len(fit["history"]) == fit["n_iter"] + 1
    e = sq.forward_backward(fit["start"], fit["trans"], sq.emission_logs(X, fit["means"], fit["sds"]))
    assert fit["loglik"] == approx(e["loglik"].sum())
    stuck = sq.baum_welch(X, start, [[0.9, 0.1, 0], [0, 0.9, 0.1], [0, 0, 1]], mu, sd, max_iter=20)
    assert stuck["trans"][1, 0] == 0 and stuck["trans"][2, 1] == 0         # a move started at 0 is never learnt
    flat = sq.baum_welch(np.zeros((2, 5, 1)), [1.0], [[1.0]], [[0]], [[1]], max_iter=5, floor=0.5)
    assert flat["sds"].item() == approx(0.5)


def test_sequential_fit_hmm():
    X = np.tile(np.array([0.0] * 5 + [10.0] * 5), (4, 1))[..., None] + np.random.default_rng(4).normal(0, 0.1, (4, 10, 1))
    fit = sq.fit_hmm(X, 2, n_init=5)
    lo, hi = np.argsort(fit["means"].ravel())
    assert fit["means"].ravel()[[lo, hi]] == approx([0, 10], abs=0.1)
    assert fit["trans"][hi, hi] == approx(1) and fit["trans"][lo, hi] == approx(1 / 5)
    assert len(fit["fits"]) == 5 and fit["loglik"] == max(f["loglik"] for f in fit["fits"])
    again = sq.fit_hmm(X, 2, n_init=5)
    assert again["loglik"] == fit["loglik"] and sq.fit_hmm(X, 2, n_init=1)["loglik"] == fit["fits"][0]["loglik"]


def _brute_crf(W, A, X, y, lengths, l2):
    """The same quantities with every labelling of every note written out and added up, one note at a time."""
    k, at, loglik, best, chances = W.shape[1], 0, 0.0, [], []
    for n in lengths:
        S = X[at:at + n] @ W
        score = {p: S[range(n), p].sum() + sum(A[a, b] for a, b in zip(p, p[1:])) for p in itertools.product(range(k), repeat=int(n))}
        Z = sum(math.exp(v) for v in score.values())
        loglik += score[tuple(y[at:at + n])] - math.log(Z)
        top = max(score, key=score.get)
        best.append((top, math.exp(score[top]) / Z))
        chances += [[sum(math.exp(v) for p, v in score.items() if p[t] == j) / Z for j in range(k)] for t in range(n)]
        at += n
    return 0.5 * l2 * ((W ** 2).sum() + (A ** 2).sum()) - loglik, best, np.array(chances)


def _crf_case(seed, lengths=(5, 1, 3, 4), k=3, F=4):
    r = np.random.default_rng(seed)
    N = sum(lengths)
    return r.normal(0, 1, (F, k)), r.normal(0, 1, (k, k)), r.normal(0, 1, (N, F)), r.integers(0, k, N), np.array(lengths)


TWO_WORDS = np.array([[0.0, 0], [2, 0]]), np.eye(2), np.eye(2), [2]         # W, A, X, lengths of the two-word note in the docstrings


def test_sequential_crf_objective():
    W, A, X, n = TWO_WORDS
    o = sq.crf_objective(W, A, X, [0, 0], n)
    assert math.exp(3 - o["loglik"]) == approx(31.193, abs=5e-4) and o["loglik"] == approx(-0.440, abs=5e-4)
    assert -o["grad_A"][0, 0] == approx(1 - 0.644, abs=5e-4)
    from scipy.sparse import csr_matrix
    for seed in range(4):
        W, A, X, y, n = _crf_case(seed)
        o = sq.crf_objective(W, A, X, y, n, 0.7)
        loss, _, chances = _brute_crf(W, A, X, y, n, 0.7)
        assert o["loss"] == approx(loss) and o["chances"] == approx(chances)
        for M_, g in ((W, o["grad_W"]), (A, o["grad_A"])):                 # against a numerical gradient, every weight
            for i in np.ndindex(M_.shape):
                old, h = M_[i], 1e-5
                M_[i] = old + h
                up = sq.crf_objective(W, A, X, y, n, 0.7)["loss"]
                M_[i] = old - h
                down = sq.crf_objective(W, A, X, y, n, 0.7)["loss"]
                M_[i] = old
                assert g[i] == approx((up - down) / (2 * h), abs=1e-6)
        assert sq.crf_objective(W, A, csr_matrix(X), y, n, 0.7)["loss"] == approx(loss)
        moved = sq.crf_objective(W + np.arange(4)[:, None], A + 3, X, y, n)                  # constants that change nothing
        assert moved["loglik"] == approx(o["loglik"]) and moved["chances"] == approx(o["chances"])
    with pytest.raises(ValueError):
        sq.crf_objective(W, A, X, y, n[:-1])


def test_sequential_fit_crf():
    one = sq.fit_crf(np.ones((10, 1)), [1] * 7 + [0] * 3, np.ones(10, int), 2, l2=1e-6)
    assert one["W"][0, 1] - one["W"][0, 0] == approx(math.log(7 / 3), abs=1e-3) and one["W"].sum() == approx(0, abs=1e-6)
    _, _, X, y, n = _crf_case(5, (6, 4, 1, 7, 5, 5))
    fit = sq.fit_crf(X, y, n, 3, l2=0.5, tol=1e-6)
    o = sq.crf_objective(fit["W"], fit["A"], X, y, n, 0.5)
    assert fit["converged"] and np.abs(o["grad_W"]).max() < 1e-5 and np.abs(o["grad_A"]).max() < 1e-5
    assert fit["loglik"] == approx(o["loglik"]) and fit["loss"] == approx(o["loss"])
    assert fit["W"].sum(1) == approx(np.zeros(4), abs=1e-5) and fit["A"].sum() == approx(0, abs=1e-5)
    r = np.random.default_rng(0)                                           # one minimum, wherever it begins
    far = sq.fit_crf(X, y, n, 3, l2=0.5, tol=1e-6, start={"W": r.normal(0, 3, (4, 3)), "A": r.normal(0, 3, (3, 3))})
    assert far["W"] == approx(fit["W"], abs=1e-4) and far["A"] == approx(fit["A"], abs=1e-4)
    from sklearn.linear_model import LogisticRegression  # links off: logistic regression, word by word
    off = sq.fit_crf(X, y, n, 3, l2=0.5, links=False, tol=1e-6)
    skl = LogisticRegression(C=2.0, fit_intercept=False, tol=1e-10, max_iter=5000).fit(X, y)
    assert off["W"].T == approx(skl.coef_, abs=1e-4) and (off["A"] == 0).all()
    with pytest.raises(ValueError):
        sq.fit_crf(X, y, n, 3, l2=0)


def test_sequential_crf_label():
    W, A, X, n = TWO_WORDS
    o = sq.crf_label({"W": W, "A": A}, X, n)
    assert o["labels"].tolist() == [0, 0] and o["path_chance"][0] == approx(0.644, abs=5e-4) and o["chances"][0, 0] == approx(0.676, abs=5e-4)
    for seed in range(4):
        W, A, X, y, n = _crf_case(seed)
        o = sq.crf_label({"W": W, "A": A}, X, n)
        _, best, chances = _brute_crf(W, A, X, y, n, 0)
        assert o["labels"].tolist() == [t for p, _ in best for t in p] and o["path_chance"] == approx([c for _, c in best])
        assert o["chances"] == approx(chances)
        banned = np.ones((3, 3), bool)
        banned[0, 1] = False                                               # a banned move is never made, and the rest keep their proportions
        B = sq.crf_label({"W": W, "A": A}, X, n, allowed=banned)
        low = np.where(banned, A, -50.0)
        assert B["chances"] == approx(_brute_crf(W, low, X, y, n, 0)[2], abs=1e-8)
        at = np.r_[0, n.cumsum()]
        assert not any((a, b) == (0, 1) for i in range(len(n)) for a, b in itertools.pairwise(B["labels"][at[i]:at[i + 1]]))


def test_sequential_bio_spans():
    labels = ["B-SYM", "I-SYM", "O", "B-SYM", "I-DUR", "I-DUR"]
    assert sq.bio_spans(labels, [4, 2]) == [(0, 0, 1, "SYM"), (0, 3, 3, "SYM"), (1, 0, 1, "DUR")]
    assert sq.bio_spans(["B-SYM", "B-SYM", "I-DUR", "I-SYM"], [4]) == [(0, 0, 0, "SYM"), (0, 1, 1, "SYM"), (0, 2, 2, "DUR"), (0, 3, 3, "SYM")]
    assert sq.bio_spans(["O", "O"], [2]) == []


def test_sequential_window_features():
    X = sq.window_features(["no", "pain"], [2], ["no"], reach=1).toarray()          # constant; here: no, edge; before: no, edge; after: no, edge
    assert X.tolist() == [[1, 1, 0, 0, 1, 0, 0], [1, 0, 0, 1, 0, 0, 1]]
    words, known = list("abcaba"), ["a", "b"]
    X = sq.window_features(words, [4, 2], known, reach=2).toarray()
    assert X.shape == (6, 1 + 5 * 3)
    for t, (lo, hi) in enumerate([(0, 4)] * 4 + [(4, 6)] * 2):                       # every box against its definition, never crossing into another note
        for b, off in enumerate([0, -1, 1, -2, 2]):
            inside = lo <= t + off < hi
            assert X[t, 1 + 3 * b:4 + 3 * b].tolist() == [inside and words[t + off] == "a", inside and words[t + off] == "b", not inside]


def test_sequential_backoff_labels():
    taught = [["pain", "pain", "pain", "cough"], ["a", "a", "a", ","]]
    assert sq.backoff_labels(taught, [1, 1, 0, 2], [["pain", "fever", "fever"], ["b", ",", "b"]]).tolist() == [1, 2, 0]
    assert sq.backoff_labels(taught, [1, 1, 0, 2], [["pain"], [","]]).tolist() == [1]             # the more exact clue decides
    assert sq.backoff_labels([["x", "x"]], [3, 1], [["x", "z"]], default=4).tolist() == [1, 4]    # a tie goes to the lower number


def test_sequential_phrase_lookup():
    known = {("pain",): "SYM", ("chest", "pain"): "SYM", ("for", "a", "week"): "DUR"}
    assert sq.phrase_lookup(known, "bad chest pain".split(), [3]) == ["O", "B-SYM", "I-SYM"]
    assert sq.phrase_lookup(known, ["chest", "pain"], [1, 1]) == ["O", "B-SYM"]
    words = "chest pain pain for a week for a".split()
    got = sq.phrase_lookup(known, words, [8])
    assert got == ["B-SYM", "I-SYM", "B-SYM", "B-DUR", "I-DUR", "I-DUR", "O", "O"]
    assert sq.bio_spans(got, [8]) == [(0, 0, 1, "SYM"), (0, 2, 2, "SYM"), (0, 3, 5, "DUR")]
    assert sq.phrase_lookup({}, words, [8]) == ["O"] * 8


# ── filtering ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _track(seed, T=6, tracks=()):
    """A two-number state (place, speed) with two correlated reports of it a step, some lost, and every setting drawn at random."""
    r = np.random.default_rng(seed)
    spd = lambda n: (lambda a: a @ a.T + 0.3 * np.eye(n))(r.normal(size=(n, n)))
    F, H = np.array([[1, 1], [0, 1.0]]) + 0.1 * r.normal(size=(2, 2)), r.normal(size=(2, 2))
    z = r.normal(size=(*tracks, T, 2)) * 2
    z[..., 1, :], z[..., 4, 0] = np.nan, np.nan                                     # one row lost whole, one half lost: both are skipped
    return {"z": z, "F": F, "Q": spd(2), "H": H, "R": spd(2), "mean": r.normal(size=2), "cov": spd(2)}


def _condition(c, upto):
    """The belief about the state at step `upto` by writing out the joint Gaussian of every state and report and conditioning once."""
    T, n = upto + 1, 2
    A = np.zeros((T * n, T * n))                                                    # states = A (start, noises)
    for t in range(T):
        for s in range(t + 1):
            A[t * n:(t + 1) * n, s * n:(s + 1) * n] = np.linalg.matrix_power(c["F"], t - s)
    S = A @ np.kron(np.diag([1.0] + [0.0] * (T - 1)), c["cov"]) @ A.T + A @ np.kron(np.diag([0.0] + [1.0] * (T - 1)), c["Q"]) @ A.T
    mu = np.concatenate([np.linalg.matrix_power(c["F"], t) @ c["mean"] for t in range(T)])
    rows = [t for t in range(T) if np.isfinite(c["z"][t]).all()]
    G = np.zeros((len(rows) * 2, T * n))
    for i, t in enumerate(rows):
        G[2 * i:2 * i + 2, t * n:(t + 1) * n] = c["H"]
    V = G @ S @ G.T + np.kron(np.eye(len(rows)), c["R"])
    e = np.concatenate([c["z"][t] for t in rows]) - G @ mu
    K = S @ G.T @ np.linalg.inv(V)
    m, P = mu + K @ e, S - K @ G @ S
    ll = -0.5 * (e @ np.linalg.solve(V, e) + np.linalg.slogdet(V)[1] + len(e) * math.log(2 * math.pi))
    return m[-n:], P[-n:, -n:], ll


def test_filtering_kalman_predict():
    F, Q = [[1, 1], [0, 1]], [[0.09, 0], [0, 0]]
    m, P = fi.kalman_predict([4, 1], [[0.27, 0], [0, 0]], F, Q)
    assert m.tolist() == [5, 1] and P == approx(np.array([[0.36, 0], [0, 0]]))
    m, P = fi.kalman_predict([0, 1], np.diag([0, 0.04]), F, np.diag([0, 0.01]), steps=3)      # spread of a place from an unsure, wandering speed
    assert m.tolist() == [3, 1] and P[0, 0] == approx(0.04 * 9 + 0.01 * (4 + 1)) and P[1, 1] == approx(0.07)


def test_filtering_kalman_correct():
    o = fi.kalman_correct([5], [[0.36]], [6], [[1]], [[0.64]])
    assert o["gain"] == approx(0.36) and o["mean"] == approx(5.36) and o["cov"] == approx(0.2304)
    assert o["loglik"] == approx(-0.5 * (1 + math.log(2 * math.pi)))


def test_filtering_kalman_filter():
    o = fi.kalman_filter([[np.nan], [5.0]], [[1]], [[0.09]], [[1]], [[0.64]], [4], [[0.27]])
    assert o["mean"][1] == approx(4.36) and o["cov"][1] == approx(0.2304) and o["cov_before"][1] == approx(0.36)
    lost = fi.kalman_filter([[np.nan], [np.nan]], [[1]], [[0.09]], [[1]], [[0.64]], [4], [[0.27]])
    assert lost["mean"][1] == 4 and lost["cov"][1] == approx(0.36) and lost["loglik"] == 0
    for seed in range(6):                                                           # against conditioning one big Gaussian, at every step
        c = _track(seed)
        o = fi.kalman_filter(**c)
        for t in range(6):
            m, P, ll = _condition(c, t)
            assert o["mean"][t] == approx(m) and o["cov"][t] == approx(P) and o["loglik_steps"][:t + 1].sum() == approx(ll)
    c = _track(9, tracks=(3, 2))                                                    # a batch is the tracks run one by one, with noise that changes by row
    R = np.broadcast_to(c.pop("R"), (3, 2, 6, 2, 2)) * np.arange(1, 7)[:, None, None]
    both = fi.kalman_filter(R=R, **c)
    one = fi.kalman_filter(R=R[2, 1], **{**c, "z": c["z"][2, 1]})
    assert both["mean"][2, 1] == approx(one["mean"]) and both["cov"][2, 1] == approx(one["cov"]) and both["loglik"][2, 1] == approx(one["loglik"])


def test_filtering_extended_kalman_filter():
    sq1 = {"f": lambda x: x, "Q": [[0]], "h": lambda x: x ** 2, "R": [[2]], "mean": [1], "cov": [[1]]}
    o = fi.extended_kalman_filter([[2.0]], jac_f=lambda x: np.eye(1), jac_h=lambda x: 2 * x[..., None], **sq1)
    assert o["mean"][0] == approx(4 / 3) and o["cov"][0] == approx(1 / 3)
    for seed in range(4):
        c = _track(seed, tracks=(3,))
        want = fi.kalman_filter(**c)
        F, H = c.pop("F"), c.pop("H")
        got = fi.extended_kalman_filter(f=lambda x: x @ F.T, jac_f=lambda x: F, h=lambda x: x @ H.T, jac_h=lambda x: H, **c)
        assert all(got[k] == approx(want[k]) for k in ("mean", "cov", "loglik"))


def test_filtering_sigma_points():
    X, w = fi.sigma_points([1], [[1]])
    assert X[:, 0] == approx([1, 1 + math.sqrt(3), 1 - math.sqrt(3)]) and w == approx([2 / 3, 1 / 6, 1 / 6]) and w @ X[:, 0] ** 2 == approx(2)
    c = _track(3)
    X, w = fi.sigma_points(np.stack([c["mean"], c["mean"] + 1]), c["cov"], spread=2.5)
    D = X - (w[:, None] * X).sum(1, keepdims=True)
    assert X.shape == (2, 5, 2) and w.sum() == approx(1) and (w[:, None] * X).sum(1)[1] == approx(c["mean"] + 1) and D[0].T @ (w[:, None] * D[0]) == approx(c["cov"])


def test_filtering_unscented_kalman_filter():
    o = fi.unscented_kalman_filter([[2.0]], lambda x: x, [[0]], lambda x: x ** 2, [[2]], [1], [[1]])
    assert o["mean"][0] == approx(1) and o["cov"][0] == approx(0.5)
    for seed in range(4):
        c = _track(seed, tracks=(3,))
        want = fi.kalman_filter(**c)
        F, H = c.pop("F"), c.pop("H")
        got = fi.unscented_kalman_filter(f=lambda x: x @ F.T, h=lambda x: x @ H.T, **c)
        assert all(got[k] == approx(want[k]) for k in ("mean", "cov", "loglik"))
    wrap = lambda a, b: (a - b + math.pi) % (2 * math.pi) - math.pi                    # a bearing just past due south, belief just short of it
    for z in (math.pi - 0.1, -math.pi - 0.1):
        o = fi.unscented_kalman_filter([[z]], lambda x: x, [[0]], lambda x: wrap(x, 0), [[0.01]], [math.pi + 0.1], [[0.01]], residual=wrap)
        assert o["mean"][0] == approx(math.pi)


def test_filtering_systematic_resample():
    assert fi.systematic_resample([0.5, 0.1, 0.1, 0.3], 0.5).tolist() == [0, 0, 2, 3]
    w = np.random.default_rng(1).dirichlet(np.ones(7), size=(2, 3))
    u = np.linspace(0, 1, 2000, endpoint=False)
    n = np.stack([(fi.systematic_resample(w, np.full((2, 3), v))[..., None] == np.arange(7)).sum(-2) for v in u])
    assert (n >= np.floor(7 * w)).all() and (n <= np.ceil(7 * w)).all() and n.mean(0) == approx(7 * w, abs=5e-3)


def test_filtering_particle_filter():
    near = lambda row, x: -0.5 * (x[..., 0] - row[..., None, 0]) ** 2
    o = fi.particle_filter([[0.0]], None, near, [[0], [1], [2]], resample_below=0)
    assert o["weights"] == approx([0.5741, 0.3482, 0.0777], abs=5e-5) and o["mean"][0] == approx(0.5036, abs=5e-5)
    c, gap = _track(2), {}
    want, L, W, iR = fi.kalman_filter(**c), np.linalg.cholesky(c["Q"]), np.linalg.cholesky(c["cov"]), np.linalg.inv(c["R"])
    move = lambda x, rng: x @ c["F"].T + rng.normal(size=x.shape) @ L.T

    def fits(row, x):
        e = row[..., None, :] - x @ c["H"].T
        return -0.5 * ((e @ iR) * e).sum(-1) - 0.5 * np.linalg.slogdet(c["R"])[1] - math.log(2 * math.pi)
    for N in (100, 10000):                                                          # 100 times the particles: about a tenth of the error
        start = c["mean"] + np.random.default_rng(5).normal(size=(40, N, 2)) @ W.T
        o = fi.particle_filter(np.broadcast_to(c["z"], (40, 6, 2)), move, fits, start, look=lambda t, x, w: t)
        gap[N] = np.sqrt(((o["mean"] - want["mean"]) ** 2).mean())
    assert 5 < gap[100] / gap[10000] < 20 and gap[10000] < 0.03 and o["cov"].mean(0) == approx(want["cov"], abs=0.06)
    assert o["loglik"].mean() == approx(want["loglik"], abs=0.02) and o["seen"] == list(range(6))
    again = fi.particle_filter(np.broadcast_to(c["z"], (40, 6, 2)), move, fits, start)
    assert (again["mean"] == o["mean"]).all()
    start = 2 * np.random.default_rng(7).normal(size=(50000, 1))                     # a start drawn with the filter's own seed must not move with its first step
    o = fi.particle_filter([[np.nan], [np.nan]], lambda x, rng: x + rng.normal(size=x.shape), None, start, seed=7)
    assert o["cov"][1, 0, 0] == approx(5, abs=0.15)
    with pytest.raises(ValueError):
        fi.particle_filter([[0.0]], None, lambda row, x: np.full(x.shape[:-1], -np.inf), [[0], [1]])


ROAD = np.array([[[0, 0], [2, 0], [2, 1.0]]])                                                    # east at 0.5 a minute, then north at 0.25


def test_filtering_road_place():
    assert fi.road_place(ROAD, np.array([[6, 10, 0, 4]]), 4).tolist() == [[[2, 0.5], [2, 1.5], [0, 0], [2, 0]]]
    two = np.concatenate([ROAD, ROAD + 1])                                                       # each track reads its own road, whatever the shape of u
    assert fi.road_place(two, np.full((2, 3, 5), 2.0), 4)[:, 1, 1].tolist() == [[1, 0], [2, 1]]


def test_filtering_road_slope():
    assert fi.road_slope(ROAD, np.array([[2, 6]]), 4).tolist() == [[[0.5, 0], [0, 0.25]]]
    u = np.array([[1.0, 3, 5, 9]])
    step = (fi.road_place(ROAD, u + 1e-6, 4) - fi.road_place(ROAD, u - 1e-6, 4)) / 2e-6
    assert fi.road_slope(ROAD, u, 4) == approx(step, abs=1e-6)


def test_filtering_road_nearest():
    u, per = fi.road_nearest(ROAD, [[[1, 0.3], [2.5, 0.75], [np.nan, np.nan]]], 4)
    assert u[0, :2] == approx([2, 7]) and per[0, :2].tolist() == [2, 4] and np.isnan(u[0, 2])
    r = np.random.default_rng(0)
    way, xy, fine = r.normal(size=(3, 6, 2)).cumsum(1), r.normal(size=(3, 50, 2)) * 2, np.linspace(-200, 250, 450001)
    u, _ = fi.road_nearest(way, xy, 4)
    on = fi.road_place(way, np.broadcast_to(fine, (3, 450001)), 4)                                # against trying every point of the road
    best = np.array([[np.linalg.norm(on[k] - q, axis=1).min() for q in xy[k]] for k in range(3)])
    assert np.linalg.norm(fi.road_place(way, u, 4) - xy, axis=-1) == approx(best, abs=1e-3)


def test_filtering_cheapest_road():
    price = [[0, 5, 1], [1, 1, 1]]
    assert fi.cheapest_road(price, (0, 0), (0, 2)) == [(0, 0), (1, 0), (1, 1), (1, 2), (0, 2)]
    assert fi.cheapest_road(price, (0, 0), (0, 2), shut=[(1, 1)]) == [(0, 0), (0, 1), (0, 2)]
    assert fi.cheapest_road(price, (0, 0), (0, 2), shut=[(1, 1), (0, 1)]) == []
    with pytest.raises(ValueError):
        fi.cheapest_road([[0, -1]], (0, 0), (0, 1))
    P = np.random.default_rng(0).integers(1, 9, (4, 4))                                          # against every road that never visits a cell twice

    def every(cell, seen, paid):
        if cell == (3, 3):
            yield paid
        for i, j in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            c = (cell[0] + i, cell[1] + j)
            if cell != (3, 3) and c not in seen and 0 <= c[0] < 4 and 0 <= c[1] < 4:
                yield from every(c, seen | {c}, paid + P[c])
    assert sum(P[c] for c in fi.cheapest_road(P, (0, 0), (3, 3))[1:]) == min(every((0, 0), {(0, 0)}, 0))


def test_filtering_timed_road():
    way, end = fi.timed_road([(0, 0), (2, 0), (2, 1)], [4, 8], 4, 4)
    assert way.tolist() == [[0, 0], [2, 0], [2, 0.5], [2, 1], [2, 1.5]] and end == 12
    assert fi.road_place(way[None], np.array([[2, 10]]), 4).tolist() == [[[1, 0], [2, 0.75]]]


# ── forecasting (22.01.01) ─────────────────────────────────────────────────────────────────────────────────────────
def test_forecasting_smoothing_weights():
    assert fc.smoothing_weights("simple", 4).tolist() == [0.25] * 4
    assert fc.smoothing_weights("weighted", 4) == approx([0.4, 0.3, 0.2, 0.1])
    assert fc.smoothing_weights("exponential", 0.5)[:3] == approx([0.5, 0.25, 0.125])
    assert fc.smoothing_weights("exponential", 0.5, n=2) == approx([2 / 3, 1 / 3])
    assert fc.smoothing_weights("exponential", 1).tolist() == [1]
    for bad in (("median", 3), ("simple", 0), ("simple", 2.5), ("exponential", 0), ("exponential", 1.2)):
        with pytest.raises(ValueError):
            fc.smoothing_weights(*bad)


def test_forecasting_lag_and_noise():
    assert fc.lag_and_noise([0.25] * 4) == approx((1.5, 0.5))
    assert fc.lag_and_noise([0.4, 0.3, 0.2, 0.1]) == approx((1.0, 0.5477), abs=1e-4)
    ramp, x = np.arange(400.0), np.random.default_rng(0).normal(size=(400, 400))                   # the two claims, on a ramp and on pure chance
    for kind, k in (("simple", 7), ("weighted", 10)):
        w = fc.smoothing_weights(kind, k)
        age, left = fc.lag_and_noise(w)
        run = {"simple": fc.moving_average, "weighted": fc.weighted_moving_average}[kind]
        assert run(ramp, k)[k:] == approx(ramp[k:] - age) and np.nanstd(run(x, k)) == approx(left, abs=0.01)
    with pytest.raises(ValueError):
        fc.lag_and_noise([1, 1])


def test_forecasting_setting_for_age():
    assert (fc.setting_for_age("simple", 3), fc.setting_for_age("weighted", 3), fc.setting_for_age("exponential", 3)) == (7, 10, 0.25)
    for a in (1, 2, 5, 40):
        age, left = zip(*(fc.lag_and_noise(fc.smoothing_weights(k, fc.setting_for_age(k, a))) for k in fc.KINDS))
        assert age == approx([a] * 3, abs=1e-6) and left[0] == approx(left[2], abs=1e-6) == approx(1 / np.sqrt(2 * a + 1), abs=1e-6)
        assert left[1] == approx(np.sqrt(2 * (6 * a + 3) / (3 * (3 * a + 1) * (3 * a + 2)))) and left[1] < left[0]
    for bad in (("simple", -1), ("simple", 0.3), ("weighted", 0.5)):
        with pytest.raises(ValueError):
            fc.setting_for_age(*bad)


def test_forecasting_moving_average():
    assert np.isnan(fc.moving_average([1, 2, 3, 4], 3)[:2]).all() and fc.moving_average([1, 2, 3, 4], 3)[2:] == approx([2, 3])
    x = np.random.default_rng(1).normal(size=(2, 3, 40))
    assert fc.moving_average(x, 5)[1, 2, 20] == approx(x[1, 2, 16:21].mean())
    week = np.tile([1.0, 2, 3, 4, 5, 6, 7], 5)
    assert fc.moving_average(week, 14)[13:] == approx(np.full(22, 4)) and np.isnan(fc.moving_average([1, 2], 3)).all()


def test_forecasting_weighted_moving_average():
    assert fc.weighted_moving_average([1, 1, 1, 2], 4)[3] == approx(1.4)
    x = np.random.default_rng(1).normal(size=30)
    assert fc.weighted_moving_average(x, 6)[12] == approx(np.average(x[7:13], weights=range(1, 7)))


def test_forecasting_exponential_smoothing():
    assert fc.exponential_smoothing([1, 2, 2], 0.5, start=1).tolist() == [1, 1.5, 1.75]
    assert fc.exponential_smoothing([1, 2, 2], 0.5).tolist() == [1, 1.5, 1.75]
    x = np.random.default_rng(2).normal(size=(3, 300))
    both = fc.exponential_smoothing(x[:, None], [0.1, 0.4], start=0)                               # a grid of alphas in one call; against the weights
    w = fc.smoothing_weights("exponential", 0.4, n=300)
    assert both.shape == (3, 2, 300) and both[1, 1, -1] == approx(w @ x[1, ::-1])
    with pytest.raises(ValueError):
        fc.exponential_smoothing(x, 1.5)


def test_forecasting_seasonal_mean():
    assert fc.seasonal_mean([2, 6, 4, 8], 2).tolist() == [2, 6, 3, 7]
    x = np.random.default_rng(6).normal(size=(3, 30))
    assert fc.seasonal_mean(x, 7)[2, 24] == approx(x[2, [3, 10, 17, 24]].mean()) and fc.seasonal_mean(x, 1)[1, -1] == approx(x[1].mean())


def test_forecasting_holt_winters_start():
    level, trend, season = fc.holt_winters_start([2, 6, 4, 8, 99], 2)
    assert (level, trend) == (5, 0) and season == approx([0.6, 1.4])
    assert fc.holt_winters_start([[2, 6, 4, 8]], 2, multiplicative=False)[2].tolist() == [[-2, 2]]
    with pytest.raises(ValueError):
        fc.holt_winters_start([1, 2, 3], 2)


def test_forecasting_holt_winters():
    o = fc.holt_winters([6], 0.5, 0.5, 0.5, level=4, season=[1.25])
    assert o["forecast"].tolist() == [5] and o["level"] == approx(4.4) and o["trend"] == approx(0.2) and o["season"] == approx([1.375])
    r = np.random.default_rng(3)
    x = r.poisson(40, (2, 120)) + 1.0
    assert fc.holt_winters(x, 0.3, level=x[:, 0])["forecast"][:, 1:] == approx(fc.exponential_smoothing(x, 0.3)[:, :-1])     # no slope, no season: the EMA
    ramp = fc.holt_winters(np.arange(50.0), 0.3, 0.2, level=-1, trend=1, horizon=4)["forecast"]                              # a ramp it already knows is forecast exactly
    assert np.isnan(ramp[:3]).all() and ramp[3:] == approx(np.arange(3.0, 50))
    grid = fc.holt_winters(x[:, None], [0.1, 0.5], 0.1, [0.0, 0.2], 7, 40, 0, np.ones(7), horizon=3)["forecast"]
    assert grid.shape == (2, 2, 120) and grid[1, 1, 60] == approx(
        fc.holt_winters(np.r_[x[1, :58], [np.nan] * 3], 0.5, 0.1, 0.2, 7, 40, 0, np.ones(7), horizon=3)["forecast"][60])                          # day 60 from days 0 to 57 alone
    with pytest.raises(ValueError):
        fc.holt_winters(x, 0.1, period=7, season=[1, 1])


@pytest.mark.parametrize("multiplicative", [True, False])
@pytest.mark.parametrize("damping", [1.0, 0.9])
def test_forecasting_holt_winters_matches_statsmodels(multiplicative, damping):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    x = np.random.default_rng(4).poisson(45, 200) + 1.0
    l0, b0, s0 = fc.holt_winters_start(x, 7, 4, multiplicative)
    fit = ExponentialSmoothing(x, trend="add", damped_trend=damping < 1, seasonal="mul" if multiplicative else "add", seasonal_periods=7, initialization_method="known",
                               initial_level=l0, initial_trend=b0 + 0.1, initial_seasonal=s0).fit(smoothing_level=0.2, smoothing_trend=0.1, smoothing_seasonal=0.15,
                                                                                                 damping_trend=damping if damping < 1 else None, optimized=False)
    o = fc.holt_winters(x, 0.2, 0.1, 0.15, 7, l0, b0 + 0.1, s0, multiplicative, damping)
    assert o["forecast"] == approx(np.asarray(fit.fittedvalues), abs=1e-9)
    ahead = np.array([fc.holt_winters(np.r_[x, np.full(h, np.nan)], 0.2, 0.1, 0.15, 7, l0, b0 + 0.1, s0, multiplicative, damping, h)["forecast"][199 + h] for h in range(1, 29)])
    whole = np.arange(1, 29) % 7 == 0                                                              # statsmodels 0.15.0 repeats the season value from before the last update there
    assert ahead[~whole] == approx(np.asarray(fit.forecast(28))[~whole], abs=1e-9)
    still = np.ravel(fit.simulate(28, repetitions=1, error="add", random_errors=np.zeros((28, 1))))    # its simulation with no error uses the updated one
    assert ahead == approx(still, abs=1e-9)


def test_forecasting_rolling_origin():
    o = fc.rolling_origin([1, 2, 4, 8], lambda past, h: past[-1:], first=2)
    assert o["forecast"].tolist() == [[2], [4]] and o["actual"].tolist() == [[4], [8]] and o["origin"].tolist() == [2, 3]
    x = np.random.default_rng(5).poisson(40, (2, 60)) + 1.0
    fast = fc.holt_winters(x, 0.2, 0.1, 0.1, 7, 40, 0, np.ones(7), horizon=5)["forecast"]             # the one-pass forecasts never look ahead

    def slow(past, h):
        return fc.holt_winters(np.concatenate([past, np.full((2, h), np.nan)], 1), 0.2, 0.1, 0.1, 7, 40, 0, np.ones(7), horizon=h)["forecast"][:, -h:]
    o = fc.rolling_origin(x, slow, first=20, horizon=5, step=3)
    assert o["forecast"].shape == (2, len(o["origin"]), 5) and o["forecast"][..., 4] == approx(fast[:, o["target"][:, 4]]) and (o["actual"] == x[:, o["target"]]).all()
    with pytest.raises(ValueError):
        fc.rolling_origin([1, 2], lambda past, h: past[-1:], first=2)


# ── the ARIMA family (22.02.01) ────────────────────────────────────────────────────────────────────────────────────
def test_forecasting_acf():
    assert fc.acf([2, 1, 3, 1, 3], 2) == approx([1, -0.75, 0.5])
    from statsmodels.tsa.stattools import acf
    x = np.random.default_rng(7).poisson(5, (2, 90)).astype(float)
    assert fc.acf(x, 14)[1] == approx(acf(x[1], nlags=14))
    with pytest.raises(ValueError):
        fc.acf([1, 2], 2)


def test_forecasting_ar_from_pacf():
    assert fc.ar_from_pacf([0.5, 0.2]) == approx([0.4, 0.2])
    r = np.random.default_rng(8).uniform(-0.99, 0.99, (50, 4))
    phi = fc.ar_from_pacf(r)
    assert all(np.abs(np.roots(np.r_[1, -f])).max() < 1 for f in phi) and fc.ar_from_pacf(r[3]) == approx(phi[3])          # always stationary


def test_forecasting_pacf():
    assert fc.pacf([2, 1, 3, 1, 3], 2) == approx([1, -0.75, -1 / 7])
    from statsmodels.tsa.stattools import pacf
    x = np.random.default_rng(9).normal(size=(2, 90)).cumsum(-1)
    assert fc.pacf(x, 14)[0] == approx(pacf(x[0], nlags=14, method="ldb"))


def test_forecasting_ljung_box():
    from statsmodels.stats.diagnostic import acorr_ljungbox
    q, p = fc.ljung_box([2, 1, 3, 1, 3], 2)
    assert q == approx(35 * (0.5625 / 4 + 0.25 / 3)) and 0 < p < 0.05
    x = np.random.default_rng(10).normal(size=(3, 80))
    want = acorr_ljungbox(x[2], lags=[10], model_df=2)
    assert [v[2] for v in fc.ljung_box(x, 10, 2)] == approx([want.lb_stat.iloc[0], want.lb_pvalue.iloc[0]])
    with pytest.raises(ValueError):
        fc.ljung_box(x, 2, 2)


def test_forecasting_arima_polynomials():
    a, m, c = fc.arima_polynomials(ma=[-0.5], sma=[-0.8], d=1, D=1, period=3)
    assert a.tolist() == [1] and m == approx([1, -0.5, 0, -0.8, 0.4]) and c.tolist() == [1, -1, 0, -1, 1]
    assert fc.arima_polynomials(ar=[0.5], sar=[0.2], period=2)[0] == approx([1, -0.5, -0.2, 0.1])


def test_forecasting_arma_sample():
    e = np.random.default_rng(11).normal(size=(2, 30))
    assert (fc.arma_sample((), (), (2, 10), np.random.default_rng(11), burn=20) == e[:, 20:]).all()
    x = fc.arma_sample([0.5], [], (1, 200_000), np.random.default_rng(12))
    assert x.var() == approx(4 / 3, rel=0.03) and fc.acf(x, 2)[0, 1:] == approx([0.5, 0.25], abs=0.02)


def test_forecasting_arima_fit():
    f = fc.arima_fit([1, 2, 3], (0, 0, 0))
    assert f["beta"] == approx([2]) and f["sigma2"] == approx(2 / 3) and f["aic"] == approx(3 * (np.log(2 * np.pi * 2 / 3) + 1) + 4) and f["converged"]
    z = np.arange(40.0) % 2
    f = fc.arima_fit(3 + 2 * z + np.tile([0.1, 0.1, -0.1, -0.1], 10), (0, 0, 0), regressors=z)                                                    # a mean and one column, least squares
    assert f["beta"] == approx([3, 2])
    for bad in (lambda: fc.arima_fit([1, 2], (0, 1, 1)), lambda: fc.arima_fit([1, np.nan, 2, 3, 4], (0, 0, 0)), lambda: fc.arima_fit(z, (0, 0, 0), regressors=z[:9])):
        with pytest.raises(ValueError):
            bad()


@pytest.mark.parametrize("order, seasonal", [((1, 0, 0), (0, 0, 0)), ((2, 0, 1), (0, 0, 0)), ((0, 1, 1), (0, 0, 0)), ((1, 1, 1), (1, 0, 0)), ((0, 1, 1), (0, 1, 1)), ((1, 0, 1), (0, 1, 1))])
def test_forecasting_arima_matches_statsmodels(order, seasonal):
    """The same likelihood as statsmodels at our weights, no better weights in its own search, and the same forecasts 1 and 9 days ahead."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    r = np.random.default_rng(13)
    x = 20 + 3 * np.tile([1, 0, 0, -1, 0, 0, 0], 60)[:300] + fc.arma_sample([0.6], [0.3], (300,), r) + 0.02 * np.arange(300)
    z, steady = r.normal(size=300), order[1] + seasonal[1] == 0
    x = x + 1.5 * z
    f = fc.arima_fit(x[:250], order, seasonal, 7, z[:250])
    Z = np.c_[np.ones(300), z] if steady else z[:, None]
    w = np.r_[f["beta"], f["ar"], f["ma"], f["sar"], f["sma"], f["sigma2"]]
    m = SARIMAX(x[:250], exog=Z[:250], order=order, seasonal_order=(*seasonal, 7) if any(seasonal) else (0, 0, 0, 0), simple_differencing=True)
    assert m.loglike(w) == approx(-f["aic"] / 2 + len(w), abs=1e-5)                                                                              # our AIC is −2 log L + 2 for each weight
    assert m.fit(disp=0, maxiter=200).llf < m.loglike(w) + 1e-3 and f["converged"]
    cut = SARIMAX(x[:250], exog=Z[:250], order=order, seasonal_order=(*seasonal, 7) if any(seasonal) else (0, 0, 0, 0)).filter(w).forecast(9, exog=Z[250:259])
    ahead = np.r_[x[:250], np.full(50, np.nan)]
    assert [fc.arima_forecast(ahead, f, z, horizon=h)[249 + h] for h in range(1, 10)] == approx(cut, abs=2e-3)
    assert (fc.arima_forecast(x, f, z)[250] == fc.arima_forecast(ahead, f, z)[250]).all()                                                          # nothing later is used


def test_forecasting_arima_fit_many_at_once():
    x = fc.arma_sample([0.6], [], (4, 400), np.random.default_rng(14))
    f = fc.arima_fit(x.reshape(2, 2, 400), (1, 0, 0))
    assert f["ar"].shape == (2, 2, 1) and f["aic"].shape == (2, 2) and f["ar"].mean() == approx(0.6, abs=0.06)
    one = fc.arima_fit(x[3], (1, 0, 0))
    assert f["ar"][1, 1] == approx(one["ar"]) and fc.arima_forecast(x.reshape(2, 2, 400), f)[1, 1, 9:] == approx(fc.arima_forecast(x[3], one)[9:])


def test_forecasting_arima_fit_starts():
    x = fc.arma_sample([1.9, -0.95], [-1.7, 0.8], (300,), np.random.default_rng(21))                    # a slow cycle: the AR lags have opposite signs
    few, more = (fc.arima_fit(x, (2, 0, 2), starts=s)["aic"] for s in (((0.1, 0.1),), ((0.1, 0.1), ((2.5, -1.5), (2.5, -1.5)))))
    assert more <= few + 1e-9 and fc.arima_fit(x, (2, 0, 2))["aic"] <= more + 1e-6                      # the best of the starts is kept, so more can only help


def test_forecasting_arima_forecast():
    still = {"sar": np.zeros(0), "sma": np.zeros(0), "seasonal": (0, 0, 0), "period": 1}
    ses = still | {"order": (0, 1, 1), "ar": np.zeros(0), "ma": np.array([-0.5]), "beta": np.zeros(0), "state": np.zeros(1)}
    x = np.random.default_rng(15).poisson(5, 200).astype(float)
    assert fc.arima_forecast([2, 3, np.nan], ses | {"state": np.array([0.0])})[-1] == approx(2.5)                        # 2 was expected for day two and 3 came
    assert fc.arima_forecast(x, ses)[60:] == approx(fc.exponential_smoothing(x, 0.5)[59:-1])                             # the fading average, alpha = 1 + theta
    assert fc.arima_forecast(x, ses, horizon=5)[60:] == approx(fc.exponential_smoothing(x, 0.5)[55:-5])                  # and level beyond one day
    ar = still | {"order": (1, 0, 0), "ar": np.array([-0.75]), "ma": np.zeros(0), "beta": np.array([2.0]), "state": np.zeros(1)}
    y = [2, 1, 3, 1, 3, np.nan, np.nan]
    assert fc.arima_forecast(y, ar)[5] == approx(1.25) and fc.arima_forecast(y, ar, horizon=2)[6] == approx(2.5625)
    assert np.isnan(fc.arima_forecast(y, ar)[0]) and np.isnan(fc.arima_forecast(y, ar, horizon=2)[:2]).all()


def test_forecasting_arima_forecast_far_ahead():
    none = np.zeros(0)
    plain = {"ar": none, "ma": none, "sar": none, "sma": none, "beta": none, "state": none, "period": 2}
    far = lambda x, fit, n: [float(fc.arima_forecast(np.r_[x, np.full(n, np.nan)], fit, horizon=h)[len(x) - 1 + h]) for h in range(1, n + 1)]    # noqa: E731
    assert far([1.0, 4, 3], plain | {"order": (0, 1, 0), "seasonal": (0, 0, 0)}, 4) == approx([3, 3, 3, 3])          # d = 1 alone: a level
    assert far([1.0, 4, 3], plain | {"order": (0, 0, 0), "seasonal": (0, 1, 0)}, 4) == approx([4, 3, 4, 3])          # D = 1 alone: the last season again
    assert far([1.0, 4, 3], plain | {"order": (0, 1, 0), "seasonal": (0, 1, 0)}, 4) == approx([6, 5, 8, 7])          # both: that shape on a straight line, up 2 a season
    x = np.random.default_rng(22).poisson(40, 200).astype(float)
    f = np.array(far(x, fc.arima_fit(x, (0, 1, 1), (0, 1, 1), 7), 35))                                               # fitted, with MA terms: constant once they run out
    step = f[7:] - f[:-7]
    assert step[2:] == approx(np.full(26, step[-1]), abs=1e-8) and abs(step[-1]) > 1e-4


def test_forecasting_var_fit():
    f = fc.var_fit([[1, 2, 4, 8, 16]], 1)
    assert f["coef"] == approx(np.array([[0, 2]]), abs=1e-9) and fc.var_forecast([[1, 2, 4, 8, 16]], f)[0, 1:] == approx([2, 4, 8, 16])
    from statsmodels.tsa.api import VAR
    x = np.random.default_rng(16).normal(size=(3, 2, 150))
    x[:, 1, 1:] += 0.5 * x[:, 0, :-1]
    z = np.random.default_rng(17).normal(size=150)
    f, sm = fc.var_fit(x, 3, z), VAR(x[2].T, exog=z[:, None]).fit(3)
    assert f["coef"][2] == approx(np.asarray(sm.params).T) and fc.var_forecast(x, f, z)[2, :, 3:] == approx(np.asarray(sm.fittedvalues).T)
    assert f["sse"][2] == approx((np.asarray(sm.resid) ** 2).sum(0))
    with pytest.raises(ValueError):
        fc.var_fit([[1, 2, 3]], 2)


def test_forecasting_var_forecast():
    x, z = np.random.default_rng(20).normal(size=(2, 60)).cumsum(-1), np.arange(60.0) % 7
    f = fc.var_fit(x, 2, z)
    g = fc.var_forecast(x, f, z)
    by_hand = f["coef"] @ np.r_[1, z[40], x[:, 39], x[:, 38]]                                           # constant, column, both series at lag 1, both at lag 2
    assert g[:, 40] == approx(by_hand) and np.isnan(g[:, :2]).all()
    assert fc.var_forecast(np.c_[x[:, :40], [[9], [9]]], f, z[:41])[:, 40] == approx(by_hand)          # day 40 from the days before it alone


def test_forecasting_granger():
    from statsmodels.tsa.stattools import grangercausalitytests
    x = np.random.default_rng(18).normal(size=(2, 2, 200))
    x[0, 1, 1:] += 0.6 * x[0, 0, :-1]
    stat, p = fc.granger(x, 0, 1, 4)
    want = grangercausalitytests(x[0, ::-1].T, [4])[4][0]["ssr_ftest"]                                # statsmodels asks whether column two helps column one
    assert (stat[0], p[0]) == approx(want[:2]) and p[0] < 1e-6
    noise = np.random.default_rng(19).normal(size=(2000, 2, 120))
    assert (fc.granger(noise, 0, 1, 3)[1] < 0.05).mean() == approx(0.05, abs=0.015)                    # honest when nothing links them
    swing = 3 * np.sin(2 * np.pi * np.arange(120) / 30)                                               # one calendar behind both: a false link, gone once it is taken out
    assert (fc.granger(noise + swing, 0, 1, 3)[1] < 0.05).mean() > 0.5
    wave = np.array([swing, 3 * np.cos(2 * np.pi * np.arange(120) / 30)])
    assert (fc.granger(noise + swing, 0, 1, 3, wave)[1] < 0.05).mean() == approx(0.05, abs=0.015)


# ── decomposition models (22.03.01) ────────────────────────────────────────────────────────────────────────────────
def test_forecasting_waves():
    assert fc.waves(4, 4, 1) == approx(np.array([[0, 1, 0, -1], [1, 0, -1, 0]]), abs=1e-12)
    week = np.random.default_rng(21).normal(size=7)
    X = np.r_[np.ones((1, 21)), fc.waves(21, 7, 3)]                                                     # three waves and a mean give any weekly pattern exactly
    assert np.linalg.lstsq(X.T, np.tile(week, 3), rcond=None)[0] @ X == approx(np.tile(week, 3))
    assert fc.waves(10, 7, 0).shape == (0, 10)


def test_forecasting_bend_places():
    assert list(fc.bend_places(11, 2, 1.0)) == [5, 10]
    at = fc.bend_places(730)
    assert (len(at), at[0], at[-1]) == (25, 23, 583) and len(fc.bend_places(730, 0)) == 0
    with pytest.raises(ValueError):
        fc.bend_places(20)


def test_forecasting_one_bend():
    h = [0, 0, 0, 1, 2]
    assert [fc.one_bend(h, h, tau) for tau in (1, 0.5, 0.2, 0.1)] == approx([0.8, 0.6, 0, 0])
    assert fc.one_bend([0, 0, 0, -1, -2], h, 1) == approx(-0.8)
    d, r = np.linspace(-2, 2, 40001), np.array([0.3, -0.2, 0.1, 1.4, 1.9])                              # the lowest point of the function it claims to minimise
    cost = ((r - d[:, None] * np.array(h)) ** 2).sum(1) / (2 * 0.7 ** 2) + np.abs(d) / 0.5
    assert fc.one_bend(r, h, 0.5, 0.7) == approx(d[cost.argmin()], abs=1e-4)


def _prophet_data(step=0.0):
    t = np.arange(400)
    rate = 20 + 4 * np.sin(2 * np.pi * t / 7) + 6 * np.cos(2 * np.pi * t / 180) + step * np.maximum(0, t - 200)
    return np.random.default_rng(22).poisson(rate, (3, 400)).astype(float), np.r_[fc.waves(460, 7, 3), fc.waves(460, 180, 2)]


def test_forecasting_prophet_fit():
    y = np.array([[1, 2, 3, 4.0]])
    f = fc.prophet_fit(y, [], np.zeros((0, 4)), slope_scale=0)
    assert f["line"][0, 1] * 4 == approx(10 / (4 + f["sigma"][0] ** 2 / 25)) and f["line"][0, 0] == 0
    x, Z = _prophet_data(0.05)
    at = fc.bend_places(400, 10)
    f = fc.prophet_fit(x, at, Z, 0.05, tol=1e-10)
    assert f["converged"] and f["line"].shape == (3, 12) and f["beta"].shape == (3, 10)
    best = fc.prophet_objective(x[1], f["line"][1], f["beta"][1], f["sigma"][1], at, Z, 0.05)
    assert best == approx(f["objective"][1])
    rng = np.random.default_rng(23)
    for size in (1e-4, 1e-3, 1e-2):                                                                     # nothing near it scores lower
        for _ in range(50):
            near = fc.prophet_objective(x[1], f["line"][1] + size * rng.normal(size=12), f["beta"][1] + size * rng.normal(size=10), f["sigma"][1], at, Z, 0.05)
            assert near >= best - 1e-6
    stiff = fc.prophet_fit(x, at, Z, 1e-4)
    assert np.abs(stiff["line"][:, 2:]).max() < 1e-6                                                    # a very small tau is one straight line
    assert fc.prophet_path(stiff, 460, Z) == approx(fc.prophet_path(fc.prophet_fit(x, [], Z), 460, Z), abs=1e-3)


@pytest.mark.parametrize("multiplicative", [False, True])
def test_forecasting_prophet_fit_against_prophet(multiplicative):
    import logging

    import pandas as pd
    prophet = pytest.importorskip("prophet")
    logging.getLogger("cmdstanpy").setLevel(logging.CRITICAL)
    logging.getLogger("prophet").setLevel(logging.CRITICAL)
    x, _ = _prophet_data(0.05)
    ds = pd.date_range("2022-01-01", periods=460)
    Z = np.r_[fc.waves(460, 180, 2), fc.waves(460, 7, 3)]
    m = prophet.Prophet(changepoint_prior_scale=0.05, n_changepoints=10, weekly_seasonality=3, yearly_seasonality=False, daily_seasonality=False, uncertainty_samples=0,
                        seasonality_mode="multiplicative" if multiplicative else "additive").add_seasonality("half", 180, 2)
    m.fit(pd.DataFrame({"ds": ds[:400], "y": x[0, :400]}))
    f = fc.prophet_fit(x[:1], fc.bend_places(400, 10), Z, 0.05, multiplicative)
    assert list(m.history["ds"].searchsorted(m.changepoints)) == list(fc.bend_places(400, 10))
    theirs = m.predict(pd.DataFrame({"ds": ds}))["yhat"].to_numpy()
    assert fc.prophet_path(f, 460, Z)[0] == approx(theirs, abs=0.35)                                    # two searches for one answer, on counts near 25
    assert -fc.prophet_objective(x[0], f["line"][0], f["beta"][0], f["sigma"][0], fc.bend_places(400, 10), Z, 0.05, multiplicative) > 0
    names = list(m.train_component_cols.index)
    assert len(names) == 10 and f["objective"][0] <= _their_objective(m, x[0], ds, multiplicative) + 1e-2


def _their_objective(m, x, ds, multiplicative):
    import pandas as pd
    X = m.make_all_seasonality_features(m.setup_dataframe(pd.DataFrame({"ds": ds[:400]})))[0].to_numpy().T
    p = {k: np.ravel(v) for k, v in m.params.items()}
    return fc.prophet_objective(x, np.r_[p["k"], p["m"], p["delta"]], p["beta"], p["sigma_obs"][0], fc.bend_places(400, 10), X, 0.05, multiplicative)


def test_forecasting_prophet_path():
    f = {"line": np.array([[0, 1 / 3, 4 / 3]]), "beta": np.zeros((1, 0)), "top": np.array([[3.0]]), "n": 5, "places": np.array([2]), "multiplicative": False}
    assert fc.prophet_path(f, 7, np.zeros((0, 7)))[0] == approx([1, 1, 1, 2, 3, 4, 5])                  # slope 4/3 of the record in units of 3 patients: one more a day
    wave = np.array([[1, -1, 1, -1, 1, -1, 1.0]])
    f |= {"beta": np.array([[0.5]])}
    assert fc.prophet_path(f | {"multiplicative": True}, 7, wave)[0] == approx([1.5, 0.5, 1.5, 1, 4.5, 2, 7.5])
    assert fc.prophet_path(f, 7, wave)[0] == approx([2.5, -0.5, 2.5, 0.5, 4.5, 2.5, 6.5]) and fc.prophet_path(f, 7, wave, line_only=True)[0, -1] == approx(5)


def test_forecasting_prophet_objective():
    assert fc.prophet_objective([1, 1], [0, 1], [], 1.0, [], np.zeros((0, 2)), 0.05) == approx(2.02)


def test_forecasting_theta_path():
    from statsmodels.tsa.forecasting.theta import ThetaModel
    assert fc.theta_path([1, 1, 1, 2, 3], 0.5, 3) == approx([2.734375, 2.984375, 3.234375])
    assert fc.theta_path([1, 1, 1, 2, 3], 0.5, 2, slope_share=0) == approx([2.25, 2.25])
    x = np.random.default_rng(24).poisson(20, 200) + np.arange(200) * 0.05
    r = ThetaModel(x, period=1, deseasonalize=False).fit()
    a = r.params["alpha"]
    theirs = r.forecast(30).to_numpy()
    assert fc.theta_path(x, a, 30, start=x[0]) == approx(theirs, abs=0.05 + 5 * (1 - a) ** 200)
    many = fc.theta_path(np.stack([x, x[::-1]]), np.array([a, 0.3]), 4)
    assert many[0] == approx(fc.theta_path(x, a, 4)) and many[1] == approx(fc.theta_path(x[::-1], 0.3, 4))


def test_forecasting_trig_season_path():
    o = fc.trig_season_path(np.tile([3, 2, 1, 2.0], 5)[None], [[0.5, 0, 0.2], [0.1, 0, 0]], [(4, 1)], [16, 20], 4)
    assert o["path"][:, 0] == approx(np.array([[3, 2, 1, 2]] * 2), abs=1e-5)
    x, per = np.random.default_rng(25).poisson(20 + 5 * np.sin(2 * np.pi * np.arange(90) / 7), (2, 90)).astype(float), [(7, 2), (30, 1)]
    a, b, g7, g30, phi = 0.2, 0.05, 0.1, 0.03, 0.98
    for slope in (False, True):
        o = fc.trig_season_path(x, [[a, b * slope, g7, g30]], per, [80], 10, slope, phi)
        turn, gain = 2 * np.pi * np.array([1 / 7, 2 / 7, 1 / 30]), np.array([g7, g7, g30])

        def run(start, y, far=0):                                                                       # the model written out day by day: misses, then the days ahead
            lev, tre, s, c, e, out = start[0], start[1] * slope, start[2:5].copy(), start[5:].copy(), [], []
            for day in range(len(y) + far):
                s, c = s * np.cos(turn) + c * np.sin(turn), c * np.cos(turn) - s * np.sin(turn)
                f = lev + phi * tre + s.sum()
                d = y[day] - f if day < len(y) else 0.0
                lev, tre, s = lev + phi * tre + a * d, phi * tre + b * slope * d, s + gain * d
                (e if day < len(y) else out).append(d if day < len(y) else f)
            return np.array(out) if far else np.array(e)
        use = [i for i in range(8) if slope or i != 1]
        E = np.array([run(np.eye(8)[i], np.zeros(80)) for i in use])                                   # misses are linear in the start, so the best start is least squares
        z0 = np.zeros(8)
        z0[use] = np.linalg.lstsq(-E.T, run(np.zeros(8), x[1, :80]), rcond=None)[0]
        assert o["path"][0, 1] == approx(run(z0, x[1, :80], 10), abs=1e-4)
        sse = (run(z0, x[1, :80]) ** 2).sum()
        assert o["aic"][0, 1] == approx(80 * np.log(sse / 80) + 2 * (len(use) + (4 if slope else 3) + 1), abs=1e-4)
    later = x.copy()
    later[:, 80:] = 0
    assert (fc.trig_season_path(later, [[a, 0, g7, g30]], per, [80], 10)["path"] == fc.trig_season_path(x, [[a, 0, g7, g30]], per, [80], 10)["path"]).all()      # nothing later is used


# ── patterns (22.05.01) ─────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import patterns as pt  # noqa: E402


def test_patterns_dtw():
    a, b = [0, 0, 1, 3], [0, 1, 3, 3]
    assert pt.dtw(a, b, 0) == approx(math.sqrt(5)) and pt.dtw(a, b, 1) == approx(0) and pt.dtw(a, b) == approx(0)
    rng = np.random.default_rng(31)
    A, B = rng.normal(size=(5, 9)), rng.normal(size=(4, 9))
    D = pt.dtw(A[:, None], B[None], 2)
    assert D.shape == (5, 4) and D[2, 3] == approx(pt.dtw(A[2], B[3], 2))
    assert pt.dtw(A[:, None], B[None], 0) == approx(np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)))   # band 0 is Euclidean
    assert (pt.dtw(A[:, None], B[None], 8) <= pt.dtw(A[:, None], B[None], 2) + 1e-12).all()            # a wider band can only help
    assert pt.dtw([0, 1], [0, 1, 1]) == approx(0)                                                        # two different records, 0 apart: not a metric
    with pytest.raises(ValueError):
        pt.dtw([0, 1], [0, 1, 1, 1], 1)


def test_patterns_dtw_path():
    d, path = pt.dtw_path([0, 0, 1, 3], [0, 1, 3, 3], 1)
    assert d == approx(0) and path == [(0, 0), (1, 0), (2, 1), (3, 2), (3, 3)]
    rng = np.random.default_rng(32)
    a, b = rng.normal(size=7), rng.normal(size=6)
    d, path = pt.dtw_path(a, b, 3)
    assert d == approx(float(pt.dtw(a, b, 3)))
    assert math.sqrt(sum((a[i] - b[j]) ** 2 for i, j in path)) == approx(d)                              # the path's own cost is the distance
    steps = np.diff(np.array(path), axis=0)
    assert path[0] == (0, 0) and path[-1] == (6, 5) and ((steps >= 0) & (steps <= 1)).all() and (steps.sum(1) >= 1).all()
    assert max(abs(i - j) for i, j in path) <= 3


def test_patterns_znorm_distance():
    assert pt.znorm_distance([1, 2, 1], [1, 9, 1]) == approx(0, abs=1e-12)
    assert pt.znorm_distance([1, 2, 3], [3, 2, 1]) == approx(2 * math.sqrt(3))
    assert pt.znorm_distance([5, 5, 5], [1, 2, 3]) == approx(math.sqrt(3)) and pt.znorm_distance([5, 5, 5], [7, 7, 7]) == approx(0)
    rng = np.random.default_rng(33)
    a, b = rng.normal(size=8), rng.normal(size=8)
    assert pt.znorm_distance(a, b) == approx(math.sqrt(2 * 8 * (1 - np.corrcoef(a, b)[0, 1])))
    assert pt.znorm_distance(3 * a + 7, b) == approx(pt.znorm_distance(a, b))                             # level and size do not matter


def test_patterns_matrix_profile():
    P, idx = pt.matrix_profile([1, 2, 1, 2, 1, 9, 1, 2], 3, 1)
    assert P[[0, 2, 4]] == approx([0, 0, 0], abs=1e-7) and idx[4] == 0
    P, idx = pt.matrix_profile([5, 5, 5, 1, 2, 3, 7, 7, 7], 3, 1)                                           # two flat windows: 0 apart
    assert P[[0, 6]] == approx([0, 0], abs=1e-7) and idx[0] == 6 and idx[6] == 0
    assert pt.matrix_profile([5, 5, 5, 1, 2, 3, 4, 1], 3, 1)[0][0] == approx(math.sqrt(3))               # one flat window: √m from the rest
    rng = np.random.default_rng(34)
    x = rng.normal(size=(2, 30))
    P, idx = pt.matrix_profile(x, 5, 2)
    for r in range(2):
        for i in range(26):
            d = [pt.znorm_distance(x[r, i:i + 5], x[r, j:j + 5]) if abs(i - j) > 2 else np.inf for j in range(26)]
            assert P[r, i] == approx(min(d), abs=1e-7) and idx[r, i] == int(np.argmin(d))
    assert pt.matrix_profile(x[0], 6)[0].shape == (25,)
    with pytest.raises(ValueError):
        pt.matrix_profile(x[0], 1)


def test_patterns_discords():
    assert pt.discords([0.1, 2.0, 1.9, 0.2, 1.5, 0.3], 2, 1.0) == [(0, 1), (0, 4)]
    assert pt.discords([[0.1, 2.0, 1.9, 0.2, 1.5, 0.3], [0, 0, 0, 0, 0, 0]], 2, 1.0) == [(0, 1), (0, 4)]
    assert pt.discords([5.0, 5.0, 5.0], 1, 1.0) == [(0, 0), (0, 1), (0, 2)] and pt.discords([5.0, 5.0, 5.0], 3, 6.0) == []
    rng = np.random.default_rng(39)
    P = rng.random((3, 40))
    for r, s in pt.discords(P, 5, 0.6):
        assert P[r, s] > 0.6 and all(abs(s - t) >= 5 for q, t in pt.discords(P, 5, 0.6) if q == r and t != s)


def test_patterns_segment_cost():
    assert pt.segment_cost([0, 0, 1], 0, 3) == approx(2 / 3) and pt.segment_cost([2, 3, 3], 0, 3) == approx(2 / 3)
    assert pt.segment_cost([1, 2, 3, 3], 0, 4, "linear") == approx(0.3) and pt.segment_cost([1, 2, 3, 3], 0, 4) == approx(2.75)
    assert pt.segment_cost([0, 2, 4], 0, 3, sigma=2) == approx(8 / 4) and pt.segment_cost([0, 2, 4], 0, 3, "linear") == approx(0, abs=1e-12)
    x = np.random.default_rng(35).normal(size=12)
    for kind in ("mean", "linear"):                                                                      # the condition PELT's pruning needs
        assert pt.segment_cost(x, 0, 12, kind) >= pt.segment_cost(x, 0, 5, kind) + pt.segment_cost(x, 5, 12, kind) - 1e-12


def test_patterns_pelt():
    assert list(pt.pelt([0, 0, 0, 3, 3, 3], 2)) == [3] and list(pt.pelt([0, 0, 1, 2, 3, 3], 2)) == [3]
    assert list(pt.pelt([0, 0, 0, 3, 3, 3], 20)) == []                                                    # a dear enough cut is not made
    rng = np.random.default_rng(36)

    def best(x, pen, kind, k):                                                                           # every partition, tried one by one
        T, out = len(x), (np.inf, None)
        for n in range(T):
            for cps in itertools.combinations(range(1, T), n):
                b = [0, *cps, T]
                if min(np.diff(b)) >= k:
                    c = sum(pt.segment_cost(x, b[i], b[i + 1], kind) for i in range(len(b) - 1)) + pen * n
                    out = min(out, (c, cps), key=lambda o: o[0])
        return out[0]
    for _ in range(40):
        x = np.round(rng.normal(size=9) + np.repeat(rng.normal(0, 2, 3), 3), 1)
        for kind, k in (("mean", 1), ("mean", 2), ("linear", 3)):
            pen = float(rng.choice([0.5, 2, 4]))
            cps = list(pt.pelt(x, pen, kind, 1.0, k))
            b = [0, *cps, 9]
            got = sum(pt.segment_cost(x, b[i], b[i + 1], kind) for i in range(len(b) - 1)) + pen * len(cps)
            assert got == approx(best(x, pen, kind, k)) and (np.diff(b) >= k).all()
    X = rng.normal(size=(3, 20))
    assert all((a == b).all() for a, b in zip(pt.pelt(X, 3), [pt.pelt(r, 3) for r in X]))


def test_patterns_bocpd():
    R = pt.bocpd([0, 3], 0.1, 1.0, 0.0, 1.0)
    new, old = 0.1 * math.exp(-9 / 4) / math.sqrt(4 * math.pi), 0.9 * math.exp(-3) / math.sqrt(3 * math.pi)   # N(3 | 0, 2) and N(3 | 0, 1.5)
    assert R[0, :2] == approx([0.1, 0.9]) and R[1] == approx([0.1, 0.9 * new / (new + old), 0.9 * old / (new + old)])
    assert R[1, 1] == approx(0.152, abs=5e-4) and R[1, 2] == approx(0.748, abs=5e-4)
    x = np.r_[np.zeros(15), np.full(5, 4.0)] + np.random.default_rng(37).normal(0, 0.5, 20)
    R = pt.bocpd(x, 0.02, 0.5, 0.0, 5.0)
    assert R.sum(-1) == approx(np.ones(20)) and R[:, 0] == approx(np.full(20, 0.02))
    assert R[-1].argmax() == 5 and R[14, :3].sum() < 0.05                                                 # five readings into the new level, it knows
    cut = pt.bocpd(x[:12], 0.02, 0.5, 0.0, 5.0)
    assert cut == approx(R[:12, :13])                                                                    # nothing later is used
    both = pt.bocpd(np.stack([x, x[::-1]]), 0.02, 0.5, 0.0, 5.0)
    assert both[0] == approx(R)


def test_patterns_cusum():
    up, lo = pt.cusum([0, 1, 2, -3], 0.5)
    assert up == approx([0, 0.5, 2.0, 0]) and lo == approx([0, 0, 0, 2.5])
    z = np.random.default_rng(38).normal(size=(2, 10))
    u2, l2 = pt.cusum(z, 0.3)
    assert u2[1] == approx(pt.cusum(z[1], 0.3)[0]) and (u2 >= 0).all() and (l2 >= 0).all()
    assert pt.cusum(z[0, :6], 0.3)[0] == approx(u2[0, :6])


# ── importance (module 27) ──────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import importance as imp  # noqa: E402

_NEG_MSE = lambda y, p: -np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)  # noqa: E731


def test_importance_forest_from_sklearn():
    tree = pytest.importorskip("sklearn.tree")
    ens = pytest.importorskip("sklearn.ensemble")
    t = tree.DecisionTreeClassifier(max_depth=1).fit([[0], [1], [2], [3]], [0, 0, 1, 1])
    m = imp.forest_from_sklearn(t)
    a = m["trees"][0]
    assert a["feature"].tolist() == [0, -1, -1] and a["n"].tolist() == [4, 2, 2] and a["impurity"] == approx([0.5, 0, 0])
    assert a["threshold"][0] == approx(1.5) and en.mdi_importance(m, 1) == approx([1])
    rng = np.random.default_rng(11)                                              # a bootstrapped forest: sklearn's own MDI
    X = np.c_[rng.normal(size=(300, 3)), rng.integers(0, 40, 300)]
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=300) > 0).astype(int)
    rf = ens.RandomForestClassifier(n_estimators=25, min_samples_leaf=3, random_state=0).fit(X, y)
    assert en.mdi_importance(imp.forest_from_sklearn(rf), 4) == approx(rf.feature_importances_)


def test_importance_permutation_importance_groups():
    first = lambda X: X[:, 0]                                                    # noqa: E731
    r = imp.permutation_importance_groups(first, [[0, 0, 5], [1, 1, 7]], [0, 1], _NEG_MSE, [[0, 1], [1], [2]],
                                          n_repeats=30, seed=4)
    assert r["base"] == 0 and set(r["drops"][:, 0].tolist()) <= {0.0, 1.0} and 0 < r["importance"][0] < 1
    assert (r["drops"][:, 1:] == 0).all()
    rng = np.random.default_rng(5)                                               # singleton groups = ensembles' version
    X, y = rng.normal(size=(40, 3)), rng.normal(size=40)
    lin = lambda Z: Z @ [1.0, -0.5, 0.0]                                         # noqa: E731
    a = imp.permutation_importance_groups(lin, X, y, _NEG_MSE, [[0], [1], [2]], n_repeats=4, seed=9)
    b = en.permutation_importance(lin, X, y, _NEG_MSE, n_repeats=4, seed=9)
    c = imp.permutation_importance_groups(lin, X, y, _NEG_MSE, [[0], [1], [2]], n_repeats=4, seed=9, batch=True)
    assert a["drops"] == approx(b["drops"]) and c["drops"] == approx(b["drops"]) and a["importance"][2] == 0


def test_importance_drop_column_importance():
    fit = lambda X, y: np.linalg.lstsq(np.c_[np.ones(len(X)), X], y, rcond=None)[0]   # noqa: E731
    pred = lambda b, X: np.c_[np.ones(len(X)), X] @ b                                # noqa: E731
    X, y = np.array([[0, 0, 1], [1, 1, 0], [2, 2, 0], [3, 3, 1]], float), np.array([0, 1, 2, 3], float)
    r = imp.drop_column_importance(fit, pred, X, y, X, y, _NEG_MSE, groups=[[0], [1], [2], [0, 1]])
    assert r["base"] == approx(0, abs=1e-12) and r["importance"] == approx([0, 0, 0, 1.25], abs=1e-12)
    assert [k.tolist() for k in r["keep"]] == [[1, 2], [0, 2], [0, 1], [2]] and len(r["models"]) == 4
    d = imp.drop_column_importance(fit, pred, X, y, X, y, _NEG_MSE)                  # default: each column alone
    assert d["importance"] == approx([0, 0, 0], abs=1e-12) and len(d["keep"]) == 3


def test_importance_risk_without_item():
    risk = lambda v: np.full(2, 0.6 if v else 0.2)                               # noqa: E731
    assert imp.risk_without_item([0, 1], [3, 1], risk) == approx([0.3, 0.3])
    assert imp.risk_without_item([0, 1], [3, 1], risk, lambda v: np.log([1, 3 if v else 1])) == approx([0.3, 0.4])
    rng = np.random.default_rng(6)                                               # equals the share readmitted in each cell of what is left
    v, z = rng.integers(0, 3, 400_000), rng.normal(size=400_000)
    s = (v + z > 1).astype(int)                                                  # a stand-in that depends on v alone
    y = rng.random(400_000) < 0.1 + 0.3 * v
    p1 = np.array([0.5 * math.erfc((1 - k) / math.sqrt(2)) for k in range(3)])
    got = imp.risk_without_item([0, 1, 2], [1, 1, 1], lambda k: np.full(2, 0.1 + 0.3 * k), lambda k: np.log([1 - p1[k], p1[k]]))
    assert got == approx([y[s == 0].mean(), y[s == 1].mean()], abs=5e-3)


def test_importance_order_stability():
    r = imp.order_stability([[3, 2, 1], [3, 1, 2]])
    assert r["ranks"].tolist() == [[1, 2, 3], [1, 3, 2]]
    assert r["above"][0, 1] == 1 and r["above"][1, 2] == 0.5 and r["above"][2, 1] == 0.5 and r["above"][1, 0] == 0
    t = imp.order_stability([[1, 1]])
    assert t["ranks"].tolist() == [[1, 1]] and (t["above"] == 0).all()


# ── dependence (module 27) ──────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import dependence as dp  # noqa: E402

_TIMES = lambda Z: Z[:, 0] * Z[:, 1]                                             # noqa: E731  the docstrings' model


def test_dependence_log_odds():
    assert dp.log_odds(0.5) == 0 and dp.log_odds(0.75) == approx(LN3) and dp.log_odds([0.25, 0.75]) == approx([-LN3, LN3])
    z = np.linspace(-6, 6, 25)
    assert dp.log_odds(cl.sigmoid(z)) == approx(z) and np.isfinite(dp.log_odds([0.0, 1.0])).all()    # clipped, never infinite


def test_dependence_ice_curves():
    X = np.array([[1, 1], [2, 3]], float)
    assert dp.ice_curves(_TIMES, X, 0, [0, 2]).tolist() == [[0, 2], [0, 6]] and X[:, 0].tolist() == [1, 2]
    rng = np.random.default_rng(1)                                               # the same as asking one patient and one value at a time
    X, w = rng.normal(size=(7, 3)), rng.normal(size=3)
    f = lambda Z: np.sin(Z @ w) + Z[:, 1] * Z[:, 2]                              # noqa: E731
    got, grid = dp.ice_curves(f, X, 2, [-1, 0.5, 2]), [-1, 0.5, 2]
    assert got.shape == (7, 3)
    for i in range(7):
        for k, v in enumerate(grid):
            assert got[i, k] == approx(f(np.r_[X[i, :2], v][None])[0])
    own = dp.ice_curves(f, X, 2, X[:, 2])
    assert np.diag(own) == approx(f(X))                                          # at their own value every patient keeps the model's own answer


def test_dependence_partial_dependence():
    assert dp.partial_dependence([[0, 2], [0, 6]]).tolist() == [0, 4]
    tree = pytest.importorskip("sklearn.tree")                                   # scikit-learn's brute-force average, on a fitted tree
    insp = pytest.importorskip("sklearn.inspection")
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 3))
    m = tree.DecisionTreeRegressor(max_depth=4, random_state=0).fit(X, X[:, 0] * X[:, 1] + X[:, 2])
    ref = insp.partial_dependence(m, X, [0], kind="both", method="brute", custom_values={0: np.array([-1.0, 0.0, 1.0])})
    ice = dp.ice_curves(m.predict, X, 0, [-1, 0, 1])
    assert ice == approx(ref["individual"][0]) and dp.partial_dependence(ice) == approx(ref["average"][0])


def test_dependence_centre_curves():
    assert dp.centre_curves([[0, 2], [0, 6]], 1).tolist() == [[-2, 0], [-6, 0]]
    assert dp.centre_curves([[0, 2], [0, 6]]).tolist() == [[0, 2], [0, 6]]
    X = np.random.default_rng(3).normal(size=(6, 2))                             # an additive recipe: one centred curve on its own scale, a fan in risk
    risk = lambda Z: cl.sigmoid(0.7 * Z[:, 0] - 0.4 * Z[:, 1])                   # noqa: E731
    ice = dp.ice_curves(risk, X, 0, [0, 1, 3])
    assert dp.centre_curves(dp.log_odds(ice)) == approx(np.tile([0, 0.7, 2.1], (6, 1))) and dp.centre_curves(ice)[:, 2].std() > 0.01


def test_dependence_ale_curve():
    X = np.array([[0.5, 1], [1.5, 3]])
    assert dp.ale_curve(_TIMES, X, 0, [0, 1, 2]).tolist() == [0, 1, 4]
    assert dp.partial_dependence(dp.ice_curves(_TIMES, X, 0, [0, 1, 2])).tolist() == [0, 2, 4]
    assert dp.ale_curve(_TIMES, X, 0, [0, 1, 1.2, 2]).tolist() == approx([0, 1, 1, 3.4])                  # nobody in (1, 1.2]: no step
    assert dp.ale_curve(_TIMES, [[0, 2], [1, 4]], 0, [0, 1]).tolist() == [0, 3]                          # the lowest edge belongs to the first slice
    X = np.random.default_rng(4).normal(size=(500, 2))                           # additive model: ALE and partial dependence climb alike
    add = lambda Z: Z[:, 0] ** 2 + 3 * Z[:, 1]                                   # noqa: E731
    e = np.linspace(-2, 2, 9)
    assert dp.ale_curve(add, X, 0, e) == approx(dp.centre_curves(dp.ice_curves(add, X, 0, e)).mean(0))


def test_dependence_null_refits():
    fit, stat = (lambda X, y: y.mean()), (lambda m: m)
    X = np.zeros((8, 1))
    assert dp.null_refits(fit, stat, X, np.zeros(8)).tolist() == [0.0] * 19 and dp.null_refits(fit, stat, X, np.ones(8), stop_at=0.5).tolist() == [1.0]
    rng = np.random.default_rng(5)
    fires = []
    for s in range(400):                                                         # stopping early never changes the verdict; the alarm rings about 1 time in 20
        y = (rng.random(40) < 0.3).mean() + rng.random() * 1e-9
        jitter = lambda m, r=np.random.default_rng(s): m + r.random() * 1e-9     # noqa: E731  breaks ties, so ranks are uniform
        full = dp.null_refits(fit, jitter, np.zeros((40, 1)), np.full(40, 0.3), seed=s)
        jitter = lambda m, r=np.random.default_rng(s): m + r.random() * 1e-9     # noqa: E731
        early = dp.null_refits(fit, jitter, np.zeros((40, 1)), np.full(40, 0.3), seed=s, stop_at=y)
        assert (y > full.max()) == (y > early.max()) and early == approx(full[:len(early)])
        fires.append(y > full.max())
    assert 0.02 < np.mean(fires) < 0.085


def test_dependence_product_term_tests():
    cell = [(0, 0, 1), (1, 0, 3), (0, 1, 3), (1, 1, 1)]                          # (x, g, how many of the four have the outcome)
    X = np.array([[x, g] for x, g, k in cell for _ in range(4)], float)
    y = np.array([int(i < k) for _, _, k in cell for i in range(4)])
    r = dp.product_term_tests(X, y, 0, [[1]])
    s = 2 * (4 * (math.log(1 / 4) + 3 * math.log(3 / 4)) + 16 * math.log(2))
    assert s == approx(4.18599, abs=1e-5) and r["stat"] == approx([s]) and r["df"].tolist() == [1] and r["converged"]
    assert r["p"] == approx([math.erfc(math.sqrt(s / 2))]) and r["p"][0] == approx(0.04076, abs=1e-5)
    rng = np.random.default_rng(6)
    X = np.c_[rng.normal(size=4000), rng.normal(size=4000), rng.integers(0, 2, 4000), rng.integers(0, 2, 4000)]
    X[:, 1] = 0.8 * X[:, 0] + 0.6 * X[:, 1]                                      # item 1 goes with item 0
    y = (rng.random(4000) < cl.sigmoid(-1 + 0.5 * X[:, 0] ** 2)).astype(int)     # item 0 bends, the same for everyone
    g = [[1], [2, 3]]
    assert dp.product_term_tests(X, y, 0, g)["p"][0] < 1e-6                      # a straight line mistakes the bend for a difference
    sq = dp.product_term_tests(X, y, 0, g, squares=[0])
    assert (sq["p"] > 0.01).all() and sq["df"].tolist() == [1, 2]                # allowed to bend, it does not
    y = (rng.random(4000) < cl.sigmoid(-1 + np.where(X[:, 2] == 1, 0.8, 0.0) * X[:, 0])).astype(int)
    p = dp.product_term_tests(X, y, 0, g, squares=[0])["p"]
    assert p[1] < 1e-6 and p[0] > 0.01                                           # a real difference, and where it is


# ── shapley (module 27) ─────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import shapley as shp  # noqa: E402


def test_shapley_coalition_values():
    v = shp.coalition_values(_TIMES, [1, 1], [[0, 0], [0, 1]])
    assert v.tolist() == [0, 0.5, 0, 1] and v.ndim == 1
    assert shp.coalition_values(_TIMES, [1, 1], [[0, 0], [0, 1]], groups=[[0]]).tolist() == [0, 0.5]   # column 1 in no group: always the background's
    assert shp.coalition_values(_TIMES, [1, 1], [[0, 0], [0, 1]], groups=[[0, 1]]).tolist() == [0, 1]
    rng = np.random.default_rng(7)                                                    # every value is the average over the background of one mixed record
    X, B = rng.normal(size=(3, 3)), rng.normal(size=(5, 3))
    f = lambda Z: np.sin(Z[:, 0]) * Z[:, 1] + Z[:, 2] ** 2                            # noqa: E731
    T = shp.coalition_values(f, X, B)
    for i in range(3):
        for s in range(8):
            known = [(s >> j) & 1 for j in range(3)]
            mixed = np.where(np.array(known, bool), X[i], B)
            assert T[i, s] == approx(f(mixed).mean())
    assert shp.coalition_values(f, X, B, chunk_rows=7) == approx(T) and shp.coalition_values(f, X, B, masks=[6, 1]) == approx(T[:, [6, 1]])


def test_shapley_conditional_coalition_values():
    pool = [[0, 0], [0, 1], [1, 0], [1, 1]]
    same = lambda H, known: np.where(H[:, 0] == H[:, 1], 0.0, -np.inf)              # noqa: E731  log p: the two items always equal
    r = shp.conditional_coalition_values(lambda H: H[:, 1], [1, 1], pool, same)
    assert r["values"].tolist() == [0.5, 1, 1, 1] and r["ess"].tolist() == [2, 2, 2, 4]
    assert shp.shapley_from_values(r["values"]) == approx([0.25, 0.25])               # item 0 is never read, yet gets 0.25
    rng = np.random.default_rng(8)                                                    # equal weights: the marginal values with the pool as background
    X, P = rng.normal(size=(2, 3)), rng.normal(size=(40, 3))
    f = lambda Z: Z[:, 0] * Z[:, 1] - Z[:, 2]                                         # noqa: E731
    flat = shp.conditional_coalition_values(f, X, P, lambda H, known: 0.0)
    assert flat["values"] == approx(shp.coalition_values(f, X, P)) and (flat["ess"] == approx(40.0))
    rho, P = 0.6, rng.normal(size=(200_000, 2))                                       # a bivariate normal law from independent draws: E[x1 | x0 = 1.5] = 0.9
    def law(H, known):
        lp = -(H[:, 0] ** 2 - 2 * rho * H[:, 0] * H[:, 1] + H[:, 1] ** 2) / (2 * (1 - rho ** 2))
        return lp + (~known * H ** 2 / 2).sum(1)                                      # less the proposal's log density of the unknown columns
    g = shp.conditional_coalition_values(lambda H: H[:, 1], [1.5, -0.2], P, law)
    assert g["values"][1] == approx(0.9, abs=0.02) and g["values"][0] == approx(0.0, abs=0.02) and g["values"][3] == approx(-0.2)


def test_shapley_shapley_from_values():
    assert shp.shapley_from_values([0, 0.5, 0, 1]) == approx([0.75, 0.25])
    u = [1.0 if (s & 3) == 3 else 0.0 for s in range(8)]
    assert shp.shapley_from_values(u) == approx([0.5, 0.5, 0])                       # an interaction of two items is split equally; the third is a dummy
    with pytest.raises(ValueError):
        shp.shapley_from_values([0, 1, 2])
    rng = np.random.default_rng(9)                                                    # the four properties on a random game, and the average over all 24 orders
    v = rng.normal(size=16)
    v[[s | 8 for s in range(8)]] = v[:8]                                              # item 3 adds nothing to any coalition
    phi = shp.shapley_from_values(v)
    assert phi.sum() == approx(v[15] - v[0]) and phi[3] == approx(0, abs=1e-12)
    w = rng.normal(size=16)
    assert shp.shapley_from_values(v + w) == approx(phi + shp.shapley_from_values(w))
    s = np.array([v[sum(1 << ([1, 0, 2, 3][j]) for j in range(4) if (m >> j) & 1)] for m in range(16)])   # items 0 and 1 swapped
    assert shp.shapley_from_values(s) == approx(phi[[1, 0, 2, 3]])
    walks = []
    for order in itertools.permutations(range(4)):
        m, out = 0, np.zeros(4)
        for j in order:
            out[j] = v[m | (1 << j)] - v[m]
            m |= 1 << j
        walks.append(out)
    assert phi == approx(np.mean(walks, 0)) and shp.shapley_from_values(np.stack([v, w])) == approx(np.stack([phi, shp.shapley_from_values(w)]))


def test_shapley_shapley_orderings():
    v = np.array([0, 0.5, 0, 1.0])
    r = shp.shapley_orderings(lambda m: v[..., m], 2)
    assert r["orders"].tolist() == [[0, 1], [1, 0]] and r["contributions"].tolist() == [[0.5, 0.5], [1, 0]] and r["phi"] == approx([0.75, 0.25])
    rng = np.random.default_rng(10)
    T = rng.normal(size=(3, 16))                                                      # three patients' tables
    exact = shp.shapley_from_values(T)
    assert shp.shapley_orderings(lambda m: T[..., m], 4)["phi"] == approx(exact)
    est = shp.shapley_orderings(lambda m: T[..., m], 4, n_orderings=20_000, seed=3)
    assert est["contributions"].shape == (20_000, 3, 4) and np.abs(est["phi"] - exact).max() < 0.05
    assert est["contributions"].sum(-1) == approx(np.broadcast_to(T[:, 15] - T[:, 0], (20_000, 3)))   # every single order adds up


def test_shapley_linear_shap():
    assert shp.linear_shap([2, 0], [[3, 5]], [[1, 1], [3, 9]]).tolist() == [[2, 0]]
    assert shp.linear_shap([2, 0], [[3, 5]], [[1, 1], [3, 9]], groups=[[0, 1]]).tolist() == [[2]]
    rng = np.random.default_rng(11)                                                   # equals the enumerated marginal values, even with linked items
    B = rng.normal(size=(30, 3)) @ [[1, 0.8, 0], [0, 0.6, 0], [0, 0, 1]]
    X, beta = rng.normal(size=(4, 3)), np.array([0.5, -1.0, 2.0])
    exact = shp.shapley_from_values(shp.coalition_values(lambda Z: 0.3 + Z @ beta, X, B))
    assert shp.linear_shap(beta, X, B) == approx(exact)


def test_shapley_main_reason():
    assert shp.main_reason([[0.2, 0.5, -0.1], [-0.3, 0, -0.2]]).tolist() == [1, -1]
    assert shp.main_reason([[0.4, 0.4, 0.1]]).tolist() == [0]                         # ties go to the first column
    shap_ = pytest.importorskip("shap")                                               # and shap's tree explainer agrees with enumeration on whole numbers
    ens = pytest.importorskip("sklearn.ensemble")
    rng = np.random.default_rng(12)
    X = rng.integers(0, 20, size=(400, 4)).astype(float)
    y = (rng.random(400) < cl.sigmoid(0.2 * X[:, 0] - 0.1 * X[:, 1] * (X[:, 2] > 9) - 2)).astype(int)
    m = ens.GradientBoostingClassifier(n_estimators=30, max_depth=2, random_state=0).fit(X, y)
    got = shap_.TreeExplainer(m, data=X[:20], feature_perturbation="interventional").shap_values(X[100:110])
    exact = shp.shapley_from_values(shp.coalition_values(m.decision_function, X[100:110], X[:20]))
    assert np.abs(got - exact).max() < 1e-6 and (shp.main_reason(got) == shp.main_reason(exact)).all()


# ── local (27.02) ───────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import local as lc  # noqa: E402


def test_local_kernel_weights():
    assert lc.kernel_weights([0, 1, 2], 1) == approx([1, math.exp(-0.5), math.exp(-2)])
    assert lc.kernel_weights([0, 1, 2], 1) == approx([1, 0.6065, 0.1353], abs=1e-4)
    assert lc.kernel_weights(2, 2) == approx(0.6065, abs=1e-4)


def test_local_effective_sample_size():
    assert lc.effective_sample_size([1, 1, 1, 1]) == approx(4)
    assert lc.effective_sample_size([1, 0.5]) == approx(1.8)
    assert lc.effective_sample_size([1, 0, 0]) == approx(1)
    assert lc.effective_sample_size([[1, 1], [1, 0]]) == approx([2, 1])                # one value per row


def test_local_independent_draws():
    Z = lc.independent_draws([[0, 0], [1, 1]], 10_000, seed=1)
    assert Z.shape == (10_000, 2) and set(np.unique(Z)) <= {0.0, 1.0}
    assert abs(Z[:, 0].mean() - 0.5) < 0.02 and abs(Z[:, 1].mean() - 0.5) < 0.02
    assert abs((Z == [0, 1]).all(1).mean() - 0.25) < 0.02 and abs((Z == [1, 0]).all(1).mean() - 0.25) < 0.02
    assert lc.independent_draws([[0, 0], [1, 1]], (3, 4), seed=1).shape == (3, 4, 2)
    assert (lc.independent_draws([[0, 0], [1, 1]], 50, seed=2) == lc.independent_draws([[0, 0], [1, 1]], 50, seed=2)).all()


def test_local_weighted_line():
    x = np.array([[0.0], [1.0], [2.0]])
    f = lc.weighted_line(x, [0, 1, 4], [1, 1, 1])
    assert f["coef"] == approx([2]) and f["intercept"] == approx(-1 / 3) and f["r2"] == approx(12 / 13)
    f = lc.weighted_line(x, [0, 1, 4], [1, 1, 0])
    assert f["coef"] == approx([1]) and f["intercept"] == approx(0, abs=1e-12) and f["r2"] == approx(1)
    f = lc.weighted_line(x, [0, 1, 4], [1, 1, 1], ridge=2)                              # the slope shrinks, the intercept is free
    assert f["coef"] == approx([1]) and f["intercept"] == approx(2 / 3)
    rng = np.random.default_rng(5)                                                    # batched, and exact for any linear y
    X, w = rng.normal(size=(4, 30, 3)), rng.random((4, 30))
    f = lc.weighted_line(X, 1.5 + X @ [1.0, -2.0, 0.5], w)
    assert f["coef"] == approx(np.tile([1.0, -2.0, 0.5], (4, 1))) and f["intercept"] == approx([1.5] * 4)
    assert f["r2"] == approx([1] * 4)


def test_local_lime_weights():
    rng = np.random.default_rng(6)
    x = np.array([[1.0, 2.0], [0.0, -1.0]])
    Z = x[:, None, :] + rng.normal(size=(2, 200, 2))
    f = lambda Z: 3 + 2 * Z[..., 0] - Z[..., 1]                                       # noqa: E731
    o = lc.lime_weights(x, Z, f(Z), [2, 1], [0.5, 1, 5])
    assert o["coef"].shape == (2, 3, 2) and o["coef"] == approx(np.tile([4.0, -1.0], (2, 3, 1)))
    assert o["intercept"] == approx(np.repeat(f(x)[:, None], 3, 1)) and o["r2"] == approx(np.ones((2, 3)))
    assert (o["ess"][:, 0] < o["ess"][:, 2]).all() and o["ess"].max() <= 200 + 1e-9 and o["distance"].shape == (2, 200)
    g = lambda Z: (Z[..., 0] > 1).astype(float)                                       # noqa: E731  a step: the line depends on the width
    o = lc.lime_weights(x[:1], Z[:1], g(Z[:1]), [2, 1], [0.5, 5])
    assert o["r2"].max() < 1 and abs(o["coef"][0, 0, 0] - o["coef"][0, 1, 0]) > 1e-3


def test_local_item_bins():
    assert lc.item_bins([[1.0], [3.2], [7.49], [7.5], [10]], [[3.2, 5.3, 7.5]])[:, 0].tolist() == [0, 1, 2, 3, 3]
    assert lc.item_bins([[5.0, 0.0]], [[3.2, 5.3, 7.5], []]).tolist() == [[1, 0]]          # no cuts: one bin


def test_local_rule_masks():
    assert lc.rule_masks(3, 2).tolist() == [1, 2, 4, 3, 5, 6]
    m = lc.rule_masks(9, 4)
    assert len(m) == 9 + 36 + 84 + 126 == 255 and len(set(m.tolist())) == 255
    assert max(bin(int(v)).count("1") for v in m) == 4


def test_local_rule_counts():
    rc = lc.rule_counts([0, 1], [[0, 0], [0, 1], [1, 1]], [1, 2, 3])
    assert rc["n"].tolist() == [3, 2, 2, 1] and rc["sums"][:, 0].tolist() == [6, 3, 5, 2]
    rng = np.random.default_rng(8)                                                    # agrees with counting each rule directly
    B, x, v = rng.integers(0, 3, (500, 4)), np.array([1, 0, 2, 1]), rng.random((500, 2))
    rc = lc.rule_counts(x, B, v)
    for S in range(16):
        hit = np.ones(500, bool)
        for j in range(4):
            if (S >> j) & 1:
                hit &= B[:, j] == x[j]
        assert rc["n"][S] == hit.sum() and rc["sums"][S] == approx(v[hit].sum(0))
    assert lc.rule_counts([0], [[0], [1]])["sums"].shape == (2, 0)


def test_local_anchor_precision():
    pool = np.array([[0, 0], [1, 0], [1, 1], [0, 1]] * 5, float)
    flag = lambda Z: Z[:, 0] == 1                                                     # noqa: E731
    p = lc.anchor_precision(flag, [1, 1], pool, pool.astype(int), [1, 2, 3], n_samples=20_000, seed=1)
    assert p[0] == 1 and p[2] == 1 and abs(p[1] - 0.5) < 0.02
    q = lc.anchor_precision(flag, [1, 1], pool, pool.astype(int), [1, 2, 3], n_samples=20_000, seed=1)
    assert (p == q).all()


def test_local_choose_anchor():
    m, p, c = [1, 2, 3], [0.90, 0.96, 1.00], [0.5, 0.3, 0.1]
    assert lc.choose_anchor(m, p, c, 0.95) == 1 and lc.choose_anchor(m, p, c, 0.99) == 2
    assert lc.choose_anchor(m, p, c, 1.01) == -1
    assert lc.choose_anchor([3, 1], [0.97, 0.96], [0.2, 0.2], 0.95) == 1                # equal coverage: fewer items first


def test_local_nearest_change():
    f = lambda Z: Z[:, 0] + 2 * Z[:, 1]                                               # noqa: E731
    g = [[0, 0.5, 1, 1.5], [0, 0.5, 1]]
    c = lc.nearest_change(f, [[1, 1]], g, [1, 1], 2)
    assert c["item"].tolist() == [1] and c["value"] == approx([0]) and c["distance"] == approx([1])
    assert c["answer"] == approx([1]) and np.isinf(c["item_distance"][0, 0])            # z₀ = 0 gives exactly 2: not under
    c = lc.nearest_change(f, [[1, 1]], [[-0.5] + g[0], g[1]], [2, 1], 2)
    assert c["item"].tolist() == [0] and c["value"] == approx([-0.5]) and c["distance"] == approx([0.75])
    c = lc.nearest_change(f, [[1, 1]], [[-0.5] + g[0], g[1]], [1, 1], 2, floor=[False, True])
    assert c["item"].tolist() == [0] and c["distance"] == approx([1.5])
    c = lc.nearest_change(f, [[1, 1]], [g[0], []], [1, 1], 2)                          # z₁ may not change: nothing works
    assert c["item"].tolist() == [-1] and np.isinf(c["distance"]).all() and np.isnan(c["value"]).all()
    c = lc.nearest_change(lambda Z: 3 - np.abs(Z[:, 0] - 1), [[1, 1]], [[0, 0.4, 1.6, 2], []], [1, 1], 2.5)
    assert c["value"] == approx([0.4]) and c["distance"] == approx([0.6])               # a tie goes to the smaller value
    c = lc.nearest_change(lambda Z: Z[:, 0] + Z[:, 1], [[1, 1]], [[0.5], [0.5]], [1, 1], 2)
    assert c["item"].tolist() == [0]                                                  # and across items to the lower index


# ── bandits (21.01.01) ──────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import bandits as bd  # noqa: E402


def test_bandits_ucb_index():
    assert bd.ucb_index(1, 1, 5, 1) == approx(2.79412258)
    assert bd.ucb_index(0, 1, 5, 1) == approx(1.79412258)
    assert bd.ucb_index(2, 4, 10, 0.5) == approx(1.03649176)
    assert bd.ucb_index([1, 0], [1, 1], 5) == approx([2.79412258, 1.79412258])
    assert bd.ucb_index(3, 4, 7, 0) == approx(0.75)                                    # c = 0: the observed rate, the greedy rule


def test_bandits_allocate():
    Y = np.zeros((1, 12, 2), bool)
    Y[..., 0] = True                                                                  # arm 0 always responds, arm 1 never
    assert bd.allocate(Y, "egreedy", 0.0)[0].tolist() == [0, 1] + [0] * 10
    assert bd.allocate(Y, "ucb", 1.0)[0, :3].tolist() == [0, 1, 0]
    e = bd.allocate(Y, "etc", 2, seed=3)[0]
    assert sorted(e[:4].tolist()) == [0, 0, 1, 1] and (e[4:] == 0).all()
    assert sorted(bd.allocate(Y[:, :4], "equal", seed=4)[0].tolist()) == [0, 0, 1, 1]
    assert (bd.allocate(Y, "etc", 6) == bd.allocate(Y, "equal")).all()                 # m·k ≥ n never commits: equal allocation
    T = bd.allocate(np.repeat(Y[:, :3], 40000, 0), "thompson", (1, 1), seed=5)        # Beta(2, 1) against Beta(1, 2): 5/6
    split = T[:, 0] != T[:, 1]
    assert abs((T[split, 2] == 0).mean() - 5 / 6) < 0.015
    rng = np.random.default_rng(6)                                                    # every UCB choice is a largest index
    Z, rows = rng.random((50, 30, 4)) < [0.2, 0.4, 0.5, 0.6], np.arange(50)
    A, P, W = bd.allocate(Z, "ucb", 0.5, seed=7), np.zeros((50, 4)), np.zeros((50, 4))
    for t in range(30):
        if t < 4:
            assert (A[:, t] == t).all()
        else:
            v = bd.ucb_index(W, P, t, 0.5)
            assert (v[rows, A[:, t]] >= v.max(1) - 1e-12).all()
        P[rows, A[:, t]] += 1
        W[rows, A[:, t]] += Z[rows, t, A[:, t]]
    with pytest.raises(ValueError):
        bd.allocate(Y, "softmax", 1.0)


def test_bandits_tally():
    Y = np.zeros((1, 3, 2), bool)
    Y[0, 0, 0] = True                                                                 # the arms given gave 1, 0, 0
    P, W = bd.tally([[0, 1, 0]], Y)
    assert P.tolist() == [[2, 1]] and W.tolist() == [[1, 0]]
    P, W = bd.tally([[0, 1, 0]], Y, upto=2)
    assert P.tolist() == [[1, 1]] and W.tolist() == [[1, 0]]


def test_bandits_regret():
    assert bd.regret([[0, 1, 0]], [0.3, 0.5])[0] == approx([0.2, 0.2, 0.4])
    assert bd.regret([[0, 1], [1, 1]], [[0.3, 0.5], [0.6, 0.1]]) == approx(np.array([[0.2, 0.2], [0.5, 1.0]]))
    rng = np.random.default_rng(8)                                                    # same mean as the responders counted
    p = np.array([0.3, 0.5, 0.4])
    Y = rng.random((4000, 200, 3)) < p
    arm = bd.allocate(Y, "egreedy", 0.2, seed=9)
    counted = Y[:, :, 1].sum(1) - np.take_along_axis(Y, arm[..., None].astype(int), 2)[..., 0].sum(1)
    assert abs(bd.regret(arm, p)[:, -1].mean() - counted.mean()) < 0.5


def test_bandits_named_arm():
    assert bd.named_arm([[2, 1, 0]], [[1, 1, 0]]).tolist() == [1]
    assert {int(bd.named_arm([[2, 2]], [[1, 1]], seed=s)[0]) for s in range(20)} == {0, 1}
    assert bd.named_arm([[0, 3]], [[0, 0]]).tolist() == [1]                            # an arm nobody had is never named


def test_bandits_ucb1_bound():
    assert bd.ucb1_bound([0.5, 0.3], 100) == approx(185.06478107)
    assert bd.ucb1_bound([0.5, 0.3], 100) > 100 * 0.2                                  # above the worst possible: rules nothing out


def test_bandits_stratified_test():
    r = bd.stratified_test([[0, 0, 1, 1, 0, 1, 1, 1]], [[0, 0, 1, 0, 1, 1, 1, 1]], 2)
    assert r["z"] == approx(1.0) and r["p"] == approx(0.31731051)
    a, y = np.array([0, 0, 0, 1, 1, 1, 1, 0, 1, 0]), np.array([1, 0, 0, 1, 1, 0, 1, 0, 1, 1])
    z = st.two_proportion_test(y[a == 1].sum(), (a == 1).sum(), y[a == 0].sum(), (a == 0).sum())["z"]
    assert bd.stratified_test([a], [y], 1)["z"] == approx(z * math.sqrt(9 / 10))       # one period: pooled z × √((N − 1)/N)


def test_bandits_rerandomisation_test():
    y, arm = np.array([[1, 0, 1]] * 2, bool), np.array([[0, 1, 0], [0, 1, 1]])
    r = bd.rerandomisation_test(y, arm, "egreedy", 1.0, reruns=4000, seed=1)
    assert r["z"] == approx([-1.7320508, -0.8660254])
    assert abs(r["p"][0] - 0.5) < 0.03 and r["p"][1] == 1
    rng = np.random.default_rng(2)                                                    # two equal arms whose rate rises 0.3 to 0.7
    Y = np.repeat(rng.random((400, 300, 1)) < np.linspace(0.3, 0.7, 300)[None, :, None], 2, 2)
    A = bd.allocate(Y, "thompson", (1, 1), seed=3)
    yy = Y[:, :, 0]
    r = bd.rerandomisation_test(yy, A, "thompson", (1, 1), reruns=50, seed=4)
    P, W = bd.tally(A, Y)
    plain = st.two_proportion_test(W[:, 1], P[:, 1], W[:, 0], P[:, 0])
    assert r["z"] == approx(plain["z"])
    assert (plain["p"] < 0.05).mean() > 0.15 and (r["p"] <= 0.05).mean() < 0.09


# ── mdp (21.02.01) ──────────────────────────────────────────────────────────────────────────────────────────────────
from datasets import load_evac  # noqa: E402
from shared.methods import mdp  # noqa: E402

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3


def _grid(terrain, threat, goal, role1=None, start=(0, 0)):
    return {"start": start, "goal": goal, "role1": role1, "terrain": np.array(terrain), "threat": np.array(threat),
            "step_cost": -0.04, "terrain_cost": -0.08, "threat_risk": 0.1, "role1_reward": 0.3, "goal_reward": 1.0,
            "clock_limit": 24}


G23 = _grid([[0, 0, 0], [0, 1, 0]], [[0, 1, 0], [0, 0, 0]], (1, 2))   # states 0–2 the top row, 3–5 the bottom; 5 the goal


def test_mdp_evac_model():
    m = mdp.evac_model(G23, stabilised=False)
    assert m["P"].shape == (6, 4, 6) and m["start"] == 0 and m["terminal"].tolist() == [False] * 5 + [True]
    assert m["R"][0, RIGHT] == approx(-0.14) and m["P"][0, RIGHT, 1] == approx(0.9) and m["hit"][0, RIGHT] == approx(0.1)
    assert m["R"][1, UP] == approx(-0.14) and m["P"][1, UP, 1] == approx(0.9)            # a wall: stays in the threat cell
    assert m["R"][2, DOWN] == approx(0.96) and m["arrive"][2, DOWN] == 1 and m["P"][2, DOWN].sum() == 0
    assert m["R"][0, UP] == approx(-0.04) and m["P"][0, UP, 0] == 1                     # a wall: stays, pays the step
    assert m["R"][3, RIGHT] == approx(-0.12) and (m["R"][5] == 0).all() and (m["P"][5] == 0).all()
    strip = _grid([[0, 0, 0]], [[0, 0, 0]], (0, 2), role1=(0, 1))
    s2 = mdp.evac_model(strip)                                                          # layer 0: states 0–2, stabilised: 3–5
    assert s2["R"][0, RIGHT] == approx(0.26) and s2["P"][0, RIGHT, 4] == 1 and s2["layer"].tolist() == [0, 0, 0, 1, 1, 1]
    assert s2["R"][4, LEFT] == approx(-0.04) and s2["P"][4, LEFT, 3] == 1 and s2["R"][3, RIGHT] == approx(-0.04)
    s1 = mdp.evac_model(strip, stabilised=False)                                        # the cell alone: paid on every entry
    assert s1["R"][0, RIGHT] == approx(0.26) and s1["P"][0, RIGHT, 1] == 1 and s1["R"][1, LEFT] == approx(-0.04)
    m42 = mdp.evac_model(load_evac())
    assert m42["P"].shape == (72, 4, 72) and (m42["P"].sum(2) + m42["arrive"] + m42["hit"] <= 1 + 1e-12).all()
    assert (m42["P"].sum(2) + m42["arrive"] + m42["hit"])[~m42["terminal"]] == approx(1)
    pm = mdp.evac_model(G23, stabilised=False, threat_price=0.1)                         # the cheapest road's own model
    assert pm["R"][0, RIGHT] == approx(-0.14) and pm["P"][0, RIGHT, 1] == 1 and pm["hit"][0, RIGHT] == 0
    pv = mdp.value_iteration(pm["P"], pm["R"])
    assert pv["V"][0] == approx(0.80) and pv["Q"][0, RIGHT] == approx(0.78) and mdp.tied_routes(pm, pv["Q"]) == [[0, 3, 4, 5]]
    p0 = mdp.evac_model(G23, stabilised=False, threat_price=0.0)
    assert mdp.tied_routes(p0, mdp.value_iteration(p0["P"], p0["R"])["Q"]) == [[0, 1, 2, 5]]  # as cheapest_route at 0


def test_mdp_q_values():
    m = mdp.evac_model(G23, stabilised=False)
    assert mdp.q_values(m["P"], m["R"], np.zeros(6))[0] == approx([-0.04, -0.04, -0.04, -0.14])
    assert mdp.q_values(m["P"], m["R"], [-0.08, 0.92, 0.96, 0.84, 0.96, 0])[0, DOWN] == approx(0.80)
    assert mdp.q_values(m["P"], m["R"], np.ones(6), gamma=0.5)[0, RIGHT] == approx(-0.14 + 0.5 * 0.9)


def test_mdp_best_actions():
    assert mdp.best_actions([[-0.04, -0.04, -0.04, -0.14]]).tolist() == [[True, True, True, False]]
    assert mdp.best_actions([[0.1, 0.1 + 1e-12, 0.0, 0.2]]).tolist() == [[False, False, False, True]]
    assert mdp.best_actions([[0.3, 0.1 + 0.2, 0.0, 0.0]]).tolist() == [[True, True, False, False]]   # rounding still ties


def test_mdp_greedy():
    q = [[-0.04, -0.04, -0.04, -0.14]]
    assert mdp.greedy(q).tolist() == [0] and mdp.greedy(q, keep=[1]).tolist() == [1] and mdp.greedy(q, keep=[3]).tolist() == [0]


def test_mdp_value_iteration():
    m = mdp.evac_model(G23, stabilised=False)
    v = mdp.value_iteration(m["P"], m["R"])
    assert v["sweeps"] == 4 and v["converged"] and v["ops"] == 4 * 4 * 36
    assert v["history"][1] == approx([-0.04, -0.04, 0.96, -0.04, 0.96, 0])
    assert v["history"][2] == approx([-0.08, 0.92, 0.96, 0.84, 0.96, 0])
    assert v["history"][3] == approx([0.80, 0.92, 0.96, 0.84, 0.96, 0]) and v["history"][4] == approx(v["history"][3])
    assert v["plan"][0] == DOWN and v["Q"][0, RIGHT] == approx(0.688)
    loop = mdp.evac_model(_grid([[0, 0, 0]], [[0, 0, 0]], (0, 2), role1=(0, 1)), stabilised=False)
    d = mdp.value_iteration(loop["P"], loop["R"], max_sweeps=50)                       # Role 1 paid on every entry: no limit
    assert not d["converged"] and d["history"][-1, 0] > d["history"][-11, 0] + 0.5
    assert mdp.value_iteration(loop["P"], loop["R"], gamma=0.9)["converged"]


def test_mdp_policy_evaluation():
    m = mdp.evac_model(G23, stabilised=False)
    plan = [RIGHT, RIGHT, DOWN, RIGHT, RIGHT, UP]
    assert mdp.policy_evaluation(m["P"], m["R"], plan) == approx([0.688, 0.92, 0.96, 0.84, 0.96, 0])
    assert mdp.policy_evaluation(m["P"], m["R"], plan, horizon=2)[0] == approx(-0.176)
    assert mdp.policy_evaluation(m["P"], m["R"], np.tile(plan, (2, 1)), horizon=2)[0] == approx(-0.176)
    with pytest.raises(ValueError):
        mdp.policy_evaluation(m["P"], m["R"], [UP] * 6)
    assert mdp.policy_evaluation(m["P"], m["R"], [UP] * 6, gamma=0.5)[0] == approx(-0.08)
    assert mdp.policy_evaluation(m["P"], m["R"], [UP] * 6, horizon=3)[0] == approx(-0.12)   # a clock makes it finite


def test_mdp_policy_iteration():
    m = mdp.evac_model(G23, stabilised=False)
    p = mdp.policy_iteration(m["P"], m["R"], [RIGHT, RIGHT, DOWN, RIGHT, RIGHT, UP])
    assert p["rounds"] == 2 and p["history"][:, 0] == approx([0.688, 0.80]) and p["plan"][0] == DOWN
    assert p["plans"][0][0] == RIGHT and p["ops"] == 2 * (6 ** 3 // 3 + 36 + 4 * 36)
    m42, spec = mdp.evac_model(load_evac()), load_evac()
    rows = m42["cell"][:, 0]
    p42 = mdp.policy_iteration(m42["P"], m42["R"], np.where(rows < 5, DOWN, RIGHT))
    v42 = mdp.value_iteration(m42["P"], m42["R"])
    assert np.abs(p42["V"] - v42["V"]).max() < 1e-9 and (np.diff(p42["history"], axis=0) >= -1e-12).all()
    assert spec["size"] == 6


def test_mdp_backward_induction():
    m = mdp.evac_model(G23, stabilised=False)
    b = mdp.backward_induction(m["P"], m["R"], 3)
    assert b["V"][2, 0] == approx(-0.08) and b["V"][3, 0] == approx(0.80) and b["plan"][0, 0] == DOWN
    assert b["V"] == approx(mdp.value_iteration(m["P"], m["R"], max_sweeps=3)["history"])


def test_mdp_route():
    m = mdp.evac_model(G23, stabilised=False)
    assert mdp.route(m, [DOWN, UP, UP, RIGHT, RIGHT, UP]) == [0, 3, 4, 5]
    assert mdp.route(m, [UP] * 6, steps=3) == [0, 0, 0, 0]
    timed = np.array([[UP] * 6, [DOWN, UP, UP, RIGHT, RIGHT, UP], [DOWN, UP, UP, RIGHT, RIGHT, UP]])
    assert mdp.route(m, timed, steps=3) == [0, 0, 3, 4]                                # a clock-reading plan: row t at step t


def test_mdp_tied_routes():
    m = mdp.evac_model(G23, stabilised=False)
    assert mdp.tied_routes(m, mdp.value_iteration(m["P"], m["R"])["Q"]) == [[0, 3, 4, 5]]
    sq = mdp.evac_model(_grid([[0, 0], [0, 0]], [[0, 0], [0, 0]], (1, 1)), stabilised=False)
    r = mdp.tied_routes(sq, mdp.value_iteration(sq["P"], sq["R"])["Q"])
    assert sorted(r) == [[0, 1, 3], [0, 2, 3]]


def test_mdp_route_value():
    m = mdp.evac_model(G23, stabilised=False)
    assert mdp.route_value(m, [0, 3, 4, 5]) == approx((0.80, 1.0))
    assert mdp.route_value(m, [0, 3, 4, 5], horizon=2) == approx((-0.16, 0.0))
    assert mdp.route_value(m, [0, 1, 2, 5]) == approx((0.688, 0.9))
    spec = load_evac()
    m42 = mdp.evac_model(spec)
    rows = m42["cell"][:, 0]
    for plan in (mdp.value_iteration(m42["P"], m42["R"])["plan"], np.where(rows < 5, DOWN, RIGHT)):
        for T in (None, 24, 9):
            path = mdp.route(m42, plan, steps=T)
            pe = (mdp.policy_evaluation(m42["P"], x, plan, horizon=T)[m42["start"]] for x in (m42["R"], m42["arrive"]))
            assert mdp.route_value(m42, path, T) == approx(tuple(pe))
    other = mdp.evac_model({**spec, "threat_risk": 0.3})                                # the same states under another risk
    path = mdp.route(m42, np.where(rows < 5, DOWN, RIGHT))
    assert mdp.route_value(other, path)[1] == approx(0.7 ** 3)                          # down-then-right meets 3 threat cells


def test_mdp_follow():
    m = mdp.evac_model(G23, stabilised=False)
    assert mdp.follow(m, [(0, 0), (1, 0), (1, 1), (1, 2)], [UP] * 6).tolist() == [DOWN, UP, UP, RIGHT, RIGHT, UP]
    s = mdp.evac_model(_grid([[0, 0, 0]], [[0, 0, 0]], (0, 2), role1=(0, 1)))
    assert mdp.follow(s, [(0, 0), (0, 1), (0, 2)], [UP] * 6).tolist() == [RIGHT, UP, UP, UP, RIGHT, UP]   # after Role 1: layer 1
    with pytest.raises(ValueError):
        mdp.follow(m, [(0, 0), (1, 1)], [UP] * 6)


def test_mdp_cheapest_route():
    assert mdp.cheapest_route(G23, 0.1) == [(0, 0), (1, 0), (1, 1), (1, 2)]
    assert mdp.cheapest_route(G23, 0.0) == [(0, 0), (0, 1), (0, 2), (1, 2)]
    z = [[0, 0, 0]] * 3
    far = _grid(z, z, (0, 2), role1=(2, 0))                                             # direct 0.08; by Role 1 0.24 − 0.3
    r = mdp.cheapest_route(far, 0.1)
    assert r[:3] == [(0, 0), (1, 0), (2, 0)] and r[-1] == (0, 2) and len(r) == 7
    assert mdp.cheapest_route({**far, "role1_reward": 0.1}, 0.1) == [(0, 0), (0, 1), (0, 2)]


def test_mdp_walk():
    spec = load_evac()
    rows = mdp.evac_model(spec)["cell"][:, 0]
    plan = np.where(rows < 5, DOWN, RIGHT)
    w = mdp.walk({**spec, "threat_risk": 0.0}, plan, runs=5)
    assert w["reward"] == approx([0.36] * 5) and (w["steps"] == 10).all() and w["arrived"].all() and not w["hit"].any()
    w = mdp.walk({**spec, "threat_risk": 1.0}, plan, runs=3)
    assert w["reward"] == approx([-1.12] * 3) and (w["steps"] == 1).all() and w["hit"].all() and not w["arrived"].any()
    w = mdp.walk({**spec, "threat_risk": 0.0, "clock_limit": 4}, plan, runs=2)          # the clock stops it after 4 steps
    assert w["reward"] == approx([-0.24] * 2) and not w["arrived"].any() and (w["steps"] == 4).all()
    m = mdp.evac_model(spec)
    v = mdp.value_iteration(m["P"], m["R"])
    w = mdp.walk(spec, v["plan"], runs=4000)                                           # the model typed from the code agrees
    assert abs(w["reward"].mean() - v["V"][m["start"]]) < 4 * w["reward"].std() / 4000 ** 0.5


# ── td (21.02.02) ───────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import td  # noqa: E402

TOY3 = {**_grid([[0, 0, 0], [0, 1, 0], [0, 0, 0]], [[0, 1, 0], [0, 0, 0], [0, 0, 0]], (2, 2)), "size": 3, "threat_risk": 0.0}
SCRIPT = [RIGHT, LEFT, RIGHT, RIGHT, DOWN, DOWN]                     # P → T → P → T → (0, 2) → (1, 2) → Role 2
EP3 = [{"states": [0, 1, 0, 1, 2, 5, 8], "actions": SCRIPT, "rewards": [-0.04] * 5 + [0.96], "end": "arrived"}]
STRIP = _grid([[0, 0]], [[0, 0]], (0, 1))                             # start, then Role 2 to the right


def test_td_soft_rule():
    assert td.soft_rule([1, 3], 0.2) == approx(np.array([[0.05, 0.85, 0.05, 0.05], [0.05, 0.05, 0.05, 0.85]]))
    assert td.soft_rule([2], 0.0).tolist() == [[0, 0, 1, 0]] and td.soft_rule([0, 1], 1.0) == approx(np.full((2, 4), 0.25))


def test_td_slip_model():
    m = mdp.evac_model(STRIP, stabilised=False)
    P, R = td.slip_model(m["P"], m["R"], 0.4)
    assert R[0, RIGHT] == approx(0.66) and P[0, RIGHT, 0] == approx(0.3) and P[0, UP, 0] == approx(0.9)
    assert mdp.value_iteration(P, R)["V"][0] == approx(0.66 / 0.7)
    P0, R0 = td.slip_model(m["P"], m["R"], 0.0)
    assert (P0 == m["P"]).all() and (R0 == m["R"]).all()


def test_td_rule_values():
    m = mdp.evac_model(STRIP, stabilised=False)
    rule = td.soft_rule([RIGHT, UP], 0.4)                             # right w.p. 0.7, a bump w.p. 0.3
    k = td.rule_values(m["P"], m["R"], rule, 0)
    assert k["V"][0] == approx(0.942857, abs=1e-6) and k["visits"][0] == approx(1.428571, abs=1e-6)
    k2 = td.rule_values(m["P"], m["R"], rule, 0, horizon=2)
    assert k2["V"][0] == approx(0.858) and k2["visits"][0] == approx(1.3)
    with pytest.raises(ValueError):
        td.rule_values(m["P"], m["R"], td.soft_rule([UP, UP], 0.0), 0)    # bumps the wall for ever
    half = td.rule_values(m["P"], m["R"], td.soft_rule([UP, UP], 0.0), 0, gamma=0.5)          # discounted, it is finite
    assert half["V"][0] == approx(-0.08) and half["visits"][0] == approx(2.0)


def test_td_plan_values():
    m = mdp.evac_model(G23, stabilised=False)
    plans = [[RIGHT, RIGHT, DOWN, UP, UP, UP], [DOWN, UP, UP, RIGHT, RIGHT, UP]]
    out = td.plan_values(m, plans, 24)
    assert out["V"][:, 0] == approx([0.688, 0.80]) and out["arrive"][:, 0] == approx([0.9, 1.0])
    short = td.plan_values(m, plans, 2)
    assert short["V"][:, 0] == approx([-0.176, -0.16]) and short["arrive"][:, 0] == approx([0, 0])
    m42 = mdp.evac_model(load_evac())
    pl = np.random.default_rng(0).integers(0, 4, (3, 72))
    pe = [mdp.policy_evaluation(m42["P"], m42["R"], p, horizon=24) for p in pl]
    assert np.abs(td.plan_values(m42, pl, 24)["V"] - pe).max() < 1e-12 and td.plan_values(m42, pl[0], 24)["V"].shape == (72,)
    with pytest.raises(ValueError):
        td.plan_values({**m, "P": td.slip_model(m["P"], m["R"], 0.2)[0]}, plans, 24)


def test_td_play():
    spec = load_evac()
    ep = td.play({**spec, "threat_risk": 0.0}, [[DOWN] * 5 + [RIGHT] * 5], 99)[0]
    assert sum(ep["rewards"]) == approx(0.36) and ep["end"] == "arrived" and ep["states"] == [0, 6, 12, 18, 24, 30, 31, 32, 33, 34, 35]
    assert td.play(TOY3, [SCRIPT], 1, flag=False)[0]["states"] == EP3[0]["states"]
    assert td.play(TOY3, [SCRIPT[:2]], 1)[0]["end"] == "script"
    m = mdp.evac_model(spec)
    rule = td.soft_rule(mdp.value_iteration(m["P"], m["R"])["plan"], 0.1)
    g = np.array([sum(e["rewards"]) for e in td.play(spec, rule, 4000, seed=1)])   # the played runs agree with the model
    assert abs(g.mean() - td.rule_values(m["P"], m["R"], rule, m["start"], horizon=24)["V"][m["start"]]) < 4 * g.std() / 4000 ** 0.5


def test_td_mc():
    h = td.mc(EP3, 9, [0.5, 0.1])
    assert h.shape == (2, 2, 9) and h[-1, 0, [0, 1, 2, 5]] == approx([0.80, 0.84, 0.46, 0.48])
    assert h[-1, 1, [0, 1, 2, 5]] == approx([0.16, 0.168, 0.092, 0.096]) and (h[0] == 0).all()
    _, log = td.mc(EP3, 9, [0.5], log=True)
    assert [d["G"] for d in log] == approx([0.76, 0.80, 0.84, 0.88, 0.92, 0.96])


def test_td_td0():
    h, log = td.td0(EP3, 9, [0.5], log=True)
    assert h[-1, 0, [0, 1, 2, 5]] == approx([-0.045, -0.035, -0.02, 0.48])
    assert [d["target"] for d in log] == approx([-0.04, -0.06, -0.07, -0.04, -0.04, 0.96])


def test_td_td_lambda():
    assert td.td_lambda(EP3, 9, [0.5, 0.2], 0) == approx(td.td0(EP3, 9, [0.5, 0.2]))
    assert td.td_lambda(EP3, 9, [0.5], 1, online=False) == approx(td.mc(EP3, 9, [0.5]))
    assert td.td_lambda(EP3, 9, [0.5], 0.5, online=False)[-1, 0, 0] == approx(0.00125)
    first = td.td_lambda(EP3, 9, [0.5], 1, online=False, trace="replacing")[-1, 0]     # first-visit Monte Carlo
    assert first[[0, 1, 2, 5]] == approx([0.38, 0.40, 0.46, 0.48])
    with pytest.raises(ValueError):
        td.td_lambda(EP3, 9, [0.5], 0.5, trace="dutch")


def test_td_sarsa():
    log = td.sarsa(TOY3, 0, 0.5, 0.0, flag=False, script=[SCRIPT], log=True)["log"]
    assert [d["target"] for d in log] == approx([-0.04, -0.06, -0.04, -0.04, -0.04, 0.96])
    assert [d["new"] for d in log] == approx([-0.02, -0.03, -0.03, -0.02, -0.02, 0.48]) and log[1]["next"] == RIGHT
    with pytest.raises(ValueError):
        td.sarsa(TOY3, 0, 0.5, 0.0, flag=False, script=[SCRIPT[:3]])
    m = mdp.evac_model(TOY3, stabilised=False)
    out = td.sarsa(TOY3, 2000, 0.2, 0.1, seed=3, flag=False, checkpoints=(2000,))
    assert td.plan_values(m, out["plans"][-1], 24)["V"][0] == approx(mdp.value_iteration(m["P"], m["R"])["V"][0])
    assert out["returns"].shape == (2000,) and out["arrived"].mean() > 0.9 and not out["hit"].any()


def test_td_q_learning():
    log = td.q_learning(TOY3, 0, 0.5, 0.0, flag=False, script=[SCRIPT], log=True)["log"]
    assert [d["target"] for d in log] == approx([-0.04, -0.04, -0.04, -0.04, -0.04, 0.96])
    assert [d["new"] for d in log] == approx([-0.02, -0.02, -0.03, -0.02, -0.02, 0.48])
    m = mdp.evac_model(TOY3, stabilised=False)
    q = td.q_learning(TOY3, 2000, 0.5, 0.3, seed=3, flag=False)["Q"]   # moves are certain here, so Q settles on Q*
    assert np.abs(q - mdp.value_iteration(m["P"], m["R"])["Q"])[~m["terminal"]].max() < 1e-5


def test_td_value_error():
    assert td.value_error([1, 2], [0, 0], [1, 3]) == approx(1.8027756)
    assert td.value_error([[5, 1], [0, 3]], [0, 1], [0, 1]) == approx([0, 2])                # no weight, no error


# ── hpo (26.01.01) ──────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import hpo  # noqa: E402


def test_hpo_unit_to_settings():
    S = hpo.unit_to_settings([[0.5, 0.5, 0.25], [0, 0, 0], [1, 1, 1]], [0.01, 2, 0], [1, 32, 10], log=[True, True, False],
                             integer=[False, True, False])
    assert S[0] == approx([0.1, 8, 2.5]) and S[1] == approx([0.01, 2, 0]) and S[2] == approx([1, 32, 10])
    whole = hpo.unit_to_settings(np.linspace(0, 1, 201)[:, None], 2, 32, log=True, integer=True)[:, 0]
    assert set(whole) <= set(range(2, 33)) and (np.diff(whole) >= 0).all()       # whole numbers, in order, ends kept
    assert hpo.unit_to_settings([[0.5]], 1, 3).shape == (1, 1)


def test_hpo_grid_unit():
    assert hpo.grid_unit(2, 2) == approx(np.array([[0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]]))
    assert hpo.grid_unit(3, 1)[:, 0] == approx([1 / 6, 1 / 2, 5 / 6])
    assert hpo.grid_unit([1, 2], 2) == approx(np.array([[0.5, 0.25], [0.5, 0.75]]))
    assert hpo.grid_unit(2, 5).shape == (32, 5) and all(len(np.unique(c)) == 2 for c in hpo.grid_unit(2, 5).T)
    with pytest.raises(ValueError):
        hpo.grid_unit([2, 2], 3)


def test_hpo_random_unit():
    U = hpo.random_unit(3, 2, seed=0)
    assert U == approx(np.random.default_rng(0).random((3, 2))) and U.shape == (3, 2) and ((U >= 0) & (U < 1)).all()
    assert 0.95 ** 32 == approx(0.19371, abs=1e-5)
    miss = (hpo.random_unit(20_000 * 32, 1, seed=1).reshape(20_000, 32) < 0.95).all(1).mean()   # no draw in the top 5%
    assert miss == approx(0.95 ** 32, abs=0.01)


def test_hpo_axis_coverage():
    c = hpo.axis_coverage([[0.25, 0.1], [0.75, 0.4], [0.25, 0.9]], 0, 1)
    assert c["distinct"].tolist() == [2, 3] and c["widest_gap"] == approx([0.5, 0.5])
    assert hpo.axis_coverage([[1], [10]], 1, 100, log=True)["widest_gap"] == approx([0.5])
    g = hpo.axis_coverage(hpo.unit_to_settings(hpo.grid_unit(4, 2), 0, 1), 0, 1)
    assert g["widest_gap"] == approx([0.25, 0.25]) and g["distinct"].tolist() == [4, 4]   # 1/k for k levels
    n = 32                                                                                  # E widest gap = H_{n+1}/(n + 1)
    w = [hpo.axis_coverage(hpo.random_unit(n, 1, seed=s), 0, 1)["widest_gap"][0] for s in range(4000)]
    assert np.mean(w) == approx(sum(1 / k for k in range(1, n + 2)) / (n + 1), abs=0.003)


def test_hpo_incumbent():
    h = hpo.incumbent([0.6, 0.7, 0.65, 0.7, 0.8])
    assert h["best"] == approx([0.6, 0.7, 0.7, 0.7, 0.8]) and h["index"].tolist() == [0, 1, 1, 1, 4]
    assert hpo.incumbent([0.5, 0.5])["index"].tolist() == [0, 0]                   # a tie keeps the earlier trial


def test_hpo_successive_halving():
    table = {1: [0.5, 0.7, 0.6, 0.4], 2: [0.0, 0.71, 0.75, 0.0], 4: [0.0, 0.0, 0.8, 0.0]}
    calls = []
    res = hpo.successive_halving(lambda i, r: calls.append((i, r)) or table[r][i], range(4), [1, 2, 4], eta=2)
    assert [g["kept"] for g in res["rungs"]] == [[1, 2], [2], [2]] and res["best"] == 2 and res["best_score"] == approx(0.8)
    assert res["rounds"] == 8 and res["rounds_fresh"] == 12 and len(calls) == 7
    tie = hpo.successive_halving(lambda i, r: 1.0, ["a", "b", "c"], [1, 3], eta=3)   # ties go to the setting listed first
    assert tie["rungs"][0]["kept"] == ["a"] and tie["best"] == "a"
    slow = hpo.successive_halving(lambda i, r: [0.6, 0.5][i] if r == 1 else [0.6, 0.9][i], [0, 1], [1, 2], eta=2)
    assert slow["best"] == 0                                                         # crossing curves: the late best is dropped


def test_hpo_hyperband_brackets():
    b = hpo.hyperband_brackets(81, 3, 1)                                              # Li et al. (2018), Table 1
    assert [x["s"] for x in b] == [4, 3, 2, 1, 0]
    assert [x["n"] for x in b] == [[81, 27, 9, 3, 1], [34, 11, 3, 1], [15, 5, 1], [8, 2], [5]]
    assert [x["r"] for x in b] == [[1, 3, 9, 27, 81], [3, 9, 27, 81], [9, 27, 81], [27, 81], [81]]
    b = hpo.hyperband_brackets(333, 3, 12)
    assert [x["n"] for x in b] == [[27, 9, 3, 1], [12, 4, 1], [6, 2], [4]] and b[0]["r"] == [12, 37, 111, 333]
    assert hpo.hyperband_brackets(4, 2, 1)[1] == {"s": 1, "n": [3, 1], "r": [2, 4]}


def test_hpo_hyperband():
    it = iter(range(100))
    res = hpo.hyperband(lambda i, r: r * i / 100, lambda n: [next(it) for _ in range(n)], 4, 2, 1)
    assert [x["best"] for x in res["brackets"]] == [3, 6, 9] and [x["best_score"] for x in res["brackets"]] == approx([0.12, 0.24, 0.36])
    assert res["best"] == 9 and res["bracket"] == 0 and res["rounds"] == 28
    assert [x["rounds"] for x in res["brackets"]] == [8, 8, 12]
    for x in res["brackets"]:                                                          # each bracket ran its plan
        assert [len(g["ids"]) for g in x["rungs"]] == x["n"] and [g["r"] for g in x["rungs"]] == x["r"]


def test_hpo_chance_kept():
    c = hpo.chance_kept(3, 1, 2)                                                       # hand-derived: one kept of three, twice
    assert c["p"] == approx(1 / 3) and c["expected"] == approx(2 / 3) and c["pmf"] == approx([4 / 9, 4 / 9, 1 / 9])
    c = hpo.chance_kept(27, 9, 16)                                                     # the notebook's cut: 9 of 27, 16 replicates
    assert c["expected"] == approx(16 / 3) and c["pmf"][0] == approx((2 / 3) ** 16) and c["pmf"].sum() == approx(1.0)
    assert (np.arange(17) * c["pmf"]).sum() == approx(16 / 3)                          # the mean of the law is reps · p
    rng = np.random.default_rng(0)                                                     # a random cut, simulated
    hits = (rng.random((20000, 16)) < 9 / 27).sum(1)
    assert (hits >= 8).mean() == approx(c["pmf"][8:].sum(), abs=0.01)
    assert hpo.chance_kept(4, 4, 3)["pmf"] == approx([0, 0, 0, 1])                     # keeping everything keeps it every time
    with pytest.raises(ValueError):
        hpo.chance_kept(3, 4, 2)


# ── kde (11.01.01) ──────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import kde  # noqa: E402

PHI = [0.3989422804014327, 0.24197072451914337, 0.05399096651318806, 0.0044318484119380075]   # φ(0), φ(1), φ(2), φ(3)


def test_kde_kernel_pdf():
    assert kde.kernel_pdf(0) == approx(0.39894228) and kde.kernel_pdf(1) == approx(0.24197072)
    assert kde.kernel_pdf(0, "epanechnikov") == approx(0.33541020) and kde.kernel_pdf(0, "box") == approx(0.28867513)
    assert kde.kernel_pdf(math.sqrt(5), "epanechnikov") == approx(0.0, abs=1e-12) and kde.kernel_pdf(2, "box") == 0.0
    u = np.linspace(-8, 8, 160001)
    for k in kde.KERNELS:                                                              # area 1, mean 0, variance 1
        f = kde.kernel_pdf(u, k)
        assert np.trapezoid(f, u) == approx(1, abs=1e-4) and np.trapezoid(u * u * f, u) == approx(1, abs=1e-3)
    with pytest.raises(ValueError):
        kde.kernel_pdf(0, "triangle")


def test_kde_kernel_cdf():
    u = np.linspace(-4, 4, 4001)
    for k in kde.KERNELS:
        assert kde.kernel_cdf(0, k) == approx(0.5)
        keep = np.abs(np.abs(u) - math.sqrt(3)) > 0.01                                  # away from the box's jumps
        assert np.allclose(np.gradient(kde.kernel_cdf(u, k), u)[keep], kde.kernel_pdf(u, k)[keep], atol=2e-3)   # the cdf integrates the pdf
    assert kde.kernel_cdf(math.sqrt(5) / 2, "epanechnikov") == approx(0.84375)
    assert kde.kernel_cdf(math.sqrt(3) / 2, "box") == approx(0.75) and kde.kernel_cdf(1.959964) == approx(0.975, abs=1e-6)
    assert kde.kernel_cdf(10, "box") == 1.0 and kde.kernel_cdf(-10, "epanechnikov") == 0.0


def test_kde_kde_pdf():
    assert kde.kde_pdf(1, [0, 1, 3], 1) == approx((PHI[1] + PHI[0] + PHI[2]) / 3) == approx(0.23163466)
    assert kde.kde_pdf(0, [0], 2) == approx(0.19947114)
    assert kde.kde_pdf([1, 1], [0, 1, 3], 1, weights=[2, 2, 2]) == approx([0.23163466] * 2)   # weights rescale to 1
    assert kde.kde_pdf(1, [0, 3], 1, weights=[1, 0]) == approx(PHI[1])
    x = np.linspace(-10, 14, 24001)
    for k in kde.KERNELS:                                                              # every estimate has area 1
        assert np.trapezoid(kde.kde_pdf(x, [0, 1, 3, 3.5], 0.7, k), x) == approx(1, abs=1e-4)
    big = kde.kde_pdf(np.linspace(-3, 3, 3000), np.linspace(-1, 1, 2000), 0.3)        # chunked path = one pass
    assert big[1500] == approx(float(np.mean(kde.kernel_pdf((np.linspace(-3, 3, 3000)[1500] - np.linspace(-1, 1, 2000)) / 0.3) / 0.3)))
    with pytest.raises(ValueError):
        kde.kde_pdf(0, [0, 1], 0)


def test_kde_kde_cdf():
    assert kde.kde_cdf(1, [0, 1, 3], 1) == approx(0.45469829)
    x = np.linspace(-6, 9, 3001)
    for k in ("gaussian", "epanechnikov"):                                             # its slope is kde_pdf
        F, f = kde.kde_cdf(x, [0, 1, 3], 0.8, k), kde.kde_pdf(x, [0, 1, 3], 0.8, k)
        assert np.allclose(np.gradient(F, x)[5:-5], f[5:-5], atol=5e-3) and F[0] == approx(0, abs=1e-6) and F[-1] == approx(1)
    assert kde.kde_cdf([0, 1.5], [0, 3], 1, "box") == approx([0.25, 0.5])              # half of the first brick; all of it


def test_kde_kde_quantile():
    assert kde.kde_quantile([0], 0.975, 2) == approx(3.91992797, abs=1e-8)
    assert kde.kde_quantile([0], 0.75, 1, "box") == approx(0.86602540, abs=1e-8)
    assert kde.kde_quantile([0, 10], 0.25, 1, "box") == approx(0.0, abs=1e-8)
    assert kde.kde_quantile([0, 10], 0.5, 1, "box") == approx(math.sqrt(3), abs=1e-8)   # flat stretch: the left end
    d = [-1.2, 0.3, 0.4, 2.5]
    for k in kde.KERNELS:                                                              # quantile inverts the cdf
        Q = kde.kde_quantile(d, [0.025, 0.5, 0.975], 0.6, k)
        assert kde.kde_cdf(Q, d, 0.6, k) == approx([0.025, 0.5, 0.975], abs=1e-8)
    assert kde.kde_quantile([1, 2], 0.5, 1, weights=[3, 0]) == approx(1.0, abs=1e-8)


def test_kde_silverman_bandwidth():
    assert kde.silverman_bandwidth([1, 2, 3, 4, 5]) == approx(0.97358462)
    assert kde.silverman_bandwidth([0, 0, 0, 0, 1, 2]) == approx(0.9 * (0.75 / 1.34) * 6 ** -0.2)   # IQR 0.75: IQR/1.34 < s = √0.7
    assert kde.silverman_bandwidth([0, 0, 0, 0, 0, 9]) == approx(0.9 * np.std([0, 0, 0, 0, 0, 9], ddof=1) * 6 ** -0.2)   # IQR 0: falls back to s
    z = np.random.default_rng(0).normal(size=200_000)                                 # Normal data: 0.9 σ n^(−1/5)
    assert kde.silverman_bandwidth(z) == approx(0.9 * 200_000 ** -0.2, rel=0.01)
    with pytest.raises(ValueError):
        kde.silverman_bandwidth([3, 3, 3])


def test_kde_scott_bandwidth():
    assert kde.scott_bandwidth([[0, 0], [2, 0], [0, 2], [2, 2]]) == approx(0.83994737 * np.eye(2))
    assert kde.scott_bandwidth([1, 2, 3, 4, 5]) == approx(np.array([[1.31326390]])) and math.sqrt(kde.scott_bandwidth([1, 2, 3, 4, 5])[0, 0]) == approx(1.14597727)
    X = np.random.default_rng(1).multivariate_normal([0, 0], [[2, 1], [1, 3]], 500)
    from scipy.stats import gaussian_kde
    assert kde.scott_bandwidth(X) == approx(gaussian_kde(X.T).covariance)              # scipy's 'scott' covariance
    D = kde.scott_bandwidth(X, diagonal=True)
    assert D[0, 1] == 0 and D[1, 0] == 0 and np.diag(D) == approx(np.diag(kde.scott_bandwidth(X)))


def test_kde_likelihood_cv():
    r = kde.likelihood_cv([0, 1, 3], [1, 2])
    assert r["score"] == approx([-2.51260140, -2.13353768]) and r["h"] == 2 and r["index"] == 1
    f = [(PHI[1] + PHI[3]) / 2, (PHI[1] + PHI[2]) / 2, (PHI[3] + PHI[2]) / 2]
    assert r["score"][0] == approx(np.mean(np.log(f)))
    assert kde.likelihood_cv([0, 1, 3], [1, 1])["index"] == 0                          # a tie keeps the first
    assert kde.likelihood_cv([0, 1, 3], [0.5], "box")["score"][0] == -np.inf          # no neighbour within √3·0.5
    assert kde.likelihood_cv([0, 0, 1, 1], [0.01, 0.1, 1])["h"] == 0.01                 # every reading tied: smallest h wins
    assert kde.likelihood_cv([0, 0, 1], [0.01, 0.1, 1])["score"][0] == -np.inf          # one untied reading scores log 0
    z = np.random.default_rng(2).normal(size=400)                                     # Normal data: CV near the AMISE optimum
    best = kde.likelihood_cv(z, np.linspace(0.1, 1.0, 46))["h"]
    assert 0.2 < best < 0.65


def test_kde_ise():
    assert kde.ise([0, 1, 2], [0, 1, 0], [0, 0, 0]) == approx(1.0)
    x = np.linspace(-8, 8, 4001)
    phi = np.exp(-x * x / 2) / math.sqrt(2 * math.pi)                                  # ∫ φ² = 1/(2√π)
    assert kde.ise(x, phi, 0 * x) == approx(1 / (2 * math.sqrt(math.pi)), abs=1e-6) and kde.ise(x, phi, phi) == 0


def test_kde_kde_nd_pdf():
    assert kde.kde_nd_pdf([[0, 0], [1, 0]], [[0, 0]], np.eye(2)) == approx([0.15915494, 0.09653235])
    assert kde.kde_nd_pdf([[1, 0]], [[0, 0], [2, 0]], np.eye(2)) == approx([0.09653235])
    X = np.random.default_rng(3).multivariate_normal([0, 0], [[2, 1], [1, 3]], 300)
    from scipy.stats import gaussian_kde
    P = np.random.default_rng(4).normal(size=(50, 2))
    assert kde.kde_nd_pdf(P, X, kde.scott_bandwidth(X)) == approx(gaussian_kde(X.T)(P.T))   # scipy agrees
    assert kde.kde_nd_pdf([[0.3]], [[0.0], [1.0]], [[0.49]]) == approx([kde.kde_pdf(0.3, [0, 1], 0.7)])   # d = 1 is kde_pdf


def test_kde_conditional_mixture():
    m = kde.conditional_mixture([[0, 0], [2, 2]], 1, [[1, 0.5], [0.5, 1]])
    assert m["weights"][0] == approx([0.5, 0.5]) and m["means"][0] == approx([0.5, 1.5])
    assert m["sd"] == approx(0.86602540) and m["n_eff"] == approx([2.0])
    X = np.random.default_rng(5).multivariate_normal([0, 0], [[2, 1], [1, 3]], 200)
    H = kde.scott_bandwidth(X)
    a, y = 0.7, np.linspace(-9, 9, 1801)                                               # the slice is the joint, rescaled
    joint = kde.kde_nd_pdf(np.c_[np.full_like(y, a), y], X, H)
    mm = kde.conditional_mixture(X, a, H)
    cond = (mm["weights"][0] * np.exp(-0.5 * ((y[:, None] - mm["means"][0]) / mm["sd"]) ** 2)).sum(1) / (mm["sd"] * math.sqrt(2 * math.pi))
    assert cond == approx(joint / np.trapezoid(joint, y), rel=1e-6, abs=1e-12)
    assert mm["means"][0] == approx(X[:, 1] + H[0, 1] / H[0, 0] * (a - X[:, 0]))


def test_kde_conditional_quantile():
    assert kde.conditional_quantile([[0, 0]], 2, 0.975, [[1, 0.5], [0.5, 1]]) == approx(np.array([[2.69737860]]), abs=1e-8)
    assert kde.conditional_quantile([[0, 0], [2, 2]], 1, [0.5], [[1, 0.5], [0.5, 1]]) == approx(np.array([[1.0]]), abs=1e-8)
    X = np.random.default_rng(6).multivariate_normal([0, 0], [[2, 1], [1, 3]], 150)
    H, a = kde.scott_bandwidth(X), [-1.0, 0.5]
    Q = kde.conditional_quantile(X, a, [0.025, 0.975], H)
    y = np.linspace(-15, 15, 30001)                                                    # check against the joint, integrated
    for k, ak in enumerate(a):
        j = kde.kde_nd_pdf(np.c_[np.full_like(y, ak), y], X, H)
        F = np.cumsum(j) / j.sum()
        assert np.interp([0.025, 0.975], F, y) == approx(Q[k], abs=2e-3)


# ── flows, and drawing new patients from a mixture (11.02.01) ───────────────────────────────────────────────────────
from shared.methods import flows as fw  # noqa: E402


def _fixed_step(s=math.log(2), t=1.0):
    """A coupling step that keeps reading 0 and whose network gives s and t whatever its input (W1 = W2 = 0, b2 = (s, t))."""
    return {"keep": np.array([0]), "move": np.array([1]),
            "params": [np.zeros((1, 1)), np.zeros(1), np.zeros((1, 2)), np.array([s, t])]}


def _random_flow(n_steps=3, hidden=5, seed=1):
    """A flow with non-zero output weights, so every term of the forward pass and the gradient is exercised."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(40, 2)) * [2, 0.5] + [1, -2]
    m = fw.flow_init(X, n_steps, hidden, seed)
    for stp in m["steps"]:
        stp["params"][2][:] = rng.normal(0, 0.4, stp["params"][2].shape)
        stp["params"][3][:] = rng.normal(0, 0.4, stp["params"][3].shape)
    return m, X


def _fd_jacobian(fun, x, h=1e-6):
    x = np.asarray(x, float)
    J = np.zeros((len(x), len(x)))
    for j in range(len(x)):
        e = np.zeros(len(x))
        e[j] = h
        J[:, j] = (fun(x + e) - fun(x - e)) / (2 * h)
    return J


def test_mixtures_sample():
    args = ([0.25, 0.75], [[-10, 0], [10, 0]], [np.eye(2), np.diag([4, 0.25])])
    X, z = mx.sample(*args, 200_000, seed=0)
    assert (z == 0).mean() == approx(0.25, abs=0.005)
    assert X[z == 0].mean(0) == approx([-10, 0], abs=0.02) and X[z == 0].std(0) == approx([1, 1], abs=0.02)
    assert X[z == 1].mean(0) == approx([10, 0], abs=0.02) and X[z == 1].std(0) == approx([2, 0.5], abs=0.02)
    assert np.array_equal(mx.sample(*args, 10, seed=3)[0], mx.sample(*args, 10, seed=3)[0])   # the seed fixes the draw


def test_flows_flow_init():
    m = fw.flow_init([[1, 1], [-1, -1]], 2, hidden=3)
    assert m["mean"] == approx([0, 0]) and m["sd"] == approx([1, 1])
    assert m["steps"][0]["keep"].tolist() == [0] and m["steps"][0]["move"].tolist() == [1]
    assert m["steps"][1]["keep"].tolist() == [1] and m["steps"][1]["move"].tolist() == [0]
    W1, b1, W2, b2 = m["steps"][0]["params"]
    assert W1.shape == (1, 3) and b1.shape == (3,) and W2.shape == (3, 2) and not W2.any() and not b2.any()


def test_flows_coupling_step():
    Y, ld = fw.coupling_step(_fixed_step(), [[0.5, 1]])
    assert Y[0] == approx([0.5, 3]) and ld[0] == approx(0.69314718)
    m, X = _random_flow()
    stp = m["steps"][1]
    U = (X[:5] - m["mean"]) / m["sd"]
    Y, ld = fw.coupling_step(stp, U)
    assert Y[:, 1] == approx(U[:, 1])                                                     # step 1 keeps reading 1
    for u, l in zip(U, ld):                                                               # logdet = log|det J|, J by differences
        J = _fd_jacobian(lambda v: fw.coupling_step(stp, v[None])[0][0], u)
        assert l == approx(math.log(abs(np.linalg.det(J))), abs=1e-7)


def test_flows_coupling_inverse():
    assert fw.coupling_inverse(_fixed_step(), [[0.5, 3]])[0] == approx([0.5, 1])
    m, X = _random_flow()
    U = (X - m["mean"]) / m["sd"]
    for stp in m["steps"]:
        assert fw.coupling_inverse(stp, fw.coupling_step(stp, U)[0]) == approx(U, abs=1e-12)


def test_flows_flow_forward():
    m = fw.flow_init([[1, 3], [3, 7]], 2, hidden=3)
    Z, ld = fw.flow_forward(m, [[2, 5], [3, 9]])
    assert Z == approx(np.array([[0, 0], [1, 2]])) and ld == approx([-0.69314718] * 2)
    m, X = _random_flow()
    Z, ld = fw.flow_forward(m, X[:5])
    for x, l in zip(X[:5], ld):                                     # the chain rule, against the whole flow's Jacobian
        J = _fd_jacobian(lambda v: fw.flow_forward(m, v[None])[0][0], x)
        assert l == approx(math.log(abs(np.linalg.det(J))), abs=1e-7)


def test_flows_flow_logpdf():
    m = fw.flow_init([[1, 1], [-1, -1]], 1, hidden=2)                                   # a fresh flow: the standard normal
    assert fw.flow_logpdf(m, [[0, 0], [1, 2]]) == approx([-1.83787707, -4.33787707])
    m, X = _random_flow()                                                                 # a density: area 1
    g0 = m["mean"][0] + m["sd"][0] * np.linspace(-20, 20, 1601)
    g1 = m["mean"][1] + m["sd"][1] * np.linspace(-20, 20, 1601)
    G0, G1 = np.meshgrid(g0, g1)
    p = np.exp(fw.flow_logpdf(m, np.c_[G0.ravel(), G1.ravel()])).reshape(G0.shape)
    assert np.trapezoid(np.trapezoid(p, g0, axis=1), g1) == approx(1, abs=1e-4)


def test_flows_flow_inverse():
    m = fw.flow_init([[1, 3], [3, 7]], 2, hidden=3)
    assert fw.flow_inverse(m, [[1, 2]])[0] == approx([3, 9])
    m, X = _random_flow()
    assert fw.flow_inverse(m, fw.flow_forward(m, X)[0]) == approx(X, abs=1e-10)


def test_flows_flow_sample():
    m = fw.flow_init([[1, 3], [3, 7]], 2, hidden=3)
    Z = np.random.default_rng(7).standard_normal((4, 2))
    assert fw.flow_sample(m, 4, seed=7) == approx(np.c_[2 + Z[:, 0], 5 + 2 * Z[:, 1]])
    m, X = _random_flow()
    S = fw.flow_sample(m, 1000, seed=3)
    assert fw.flow_forward(m, S)[0] == approx(np.random.default_rng(3).standard_normal((1000, 2)), abs=1e-9)


def test_flows_flow_loss_grad():
    m = fw.flow_init([[1, 1], [-1, -1]], 1, hidden=2)
    out = fw.flow_loss_grad(m, [[1, 1], [-1, -1]])
    dW1, db1, dW2, db2 = out["grads"][0]
    assert out["loss"] == approx(2.83787707) and db2 == approx([0, 0], abs=1e-12) and not dW1.any() and not db1.any()
    m, X = _random_flow()                                                                 # every weight, by differences
    out = fw.flow_loss_grad(m, X)
    assert out["loss"] == approx(-fw.flow_logpdf(m, X).mean()) and out["logp"] == approx(fw.flow_logpdf(m, X))
    for stp, gs in zip(m["steps"], out["grads"]):
        for p, g in zip(stp["params"], gs):
            num = np.zeros_like(p)
            for idx in np.ndindex(p.shape):
                old = p[idx]
                p[idx] = old + 1e-6
                up = -fw.flow_logpdf(m, X).mean()
                p[idx] = old - 1e-6
                down = -fw.flow_logpdf(m, X).mean()
                p[idx] = old
                num[idx] = (up - down) / 2e-6
            assert g == approx(num, abs=1e-7)


def test_flows_flow_fit():
    rng = np.random.default_rng(0)
    X, Xv = (rng.normal(size=(n, 2)) * [2, 0.5] + [1, -2] for n in (600, 300))
    f = fw.flow_fit(X, 2, hidden=8, max_iter=300, X_val=Xv)
    assert f["best_iter"] == f["history"]["iter"][int(np.argmax(f["history"]["val"]))]   # the best validation weights
    assert fw.flow_logpdf(f, Xv).mean() == approx(max(f["history"]["val"]))
    gain = -fw.flow_loss_grad(f["final"], X)["loss"] - fw.flow_logpdf(fw.flow_init(X, 2, 8), X).mean()
    assert 0 <= gain < 0.05                                       # a fresh flow is already the ML normal: little to gain
    c = rng.choice([-3.0, 3.0], 600)
    X2 = np.c_[c + 0.3 * rng.normal(size=600), 0.3 * rng.normal(size=600)]
    f2 = fw.flow_fit(X2, 4, hidden=16, lr=1e-2, max_iter=400)
    assert f2["n_iter"] == 400 and f2["best_iter"] == 400                                 # no X_val: the last weights
    assert fw.flow_logpdf(f2, X2).mean() - fw.flow_logpdf(fw.flow_init(X2, 4, 16), X2).mean() > 1
    g = fw.flow_fit(X2, 2, hidden=4, max_iter=2000, X_val=X2[:100] + [0, 3], patience=100)
    assert g["n_iter"] < 2000 and g["n_iter"] - g["best_iter"] >= 100                     # patience stops the run


# ── topics: LDA by collapsed Gibbs, fold-in, NPMI coherence, topic matching (12.01.01) ──────────────────────────────
from shared.methods import topics as tp  # noqa: E402


def test_topics_gibbs_conditional():
    p = tp.gibbs_conditional([2, 0], [3, 1], [5, 4], 0.5, 0.1, 4)
    assert p == approx([1.435185 / 1.560185, 0.125 / 1.560185], abs=1e-6) and p == approx([0.919881, 0.080119], abs=1e-6)
    assert tp.gibbs_conditional([0, 0], [0, 0], [0, 0], [3, 1], 1.0, 2) == approx([0.75, 0.25])   # nothing seen: the prior


def test_topics_lda_gibbs():
    m = tp.lda_gibbs([[2, 0], [1, 1]], 1, eta=0.5, n_iter=5, n_avg=5)
    assert m["topic_word"][0] == approx([0.7, 0.3]) and m["doc_topic"] == approx(np.ones((2, 1)))
    assert m["loglik"] == approx([math.lgamma(1) - 2 * math.lgamma(0.5) + math.lgamma(3.5) + math.lgamma(1.5) - math.lgamma(5)] * 5)
    alpha, eta = np.array([1.0, 0.2]), 0.5                         # exact posterior by enumerating all 2³ assignments
    toks, num, Z = [(0, 0), (1, 0), (1, 1)], np.zeros((2, 2)), 0.0
    for z in itertools.product(range(2), repeat=3):
        ndt, nwt = np.zeros((2, 2)), np.zeros((2, 2))
        for (d, w), t in zip(toks, z):
            ndt[d, t] += 1
            nwt[t, w] += 1
        lp = sum(math.lgamma(ndt[d, t] + alpha[t]) for d in range(2) for t in range(2))
        lp += sum(math.lgamma(nwt[t, w] + eta) for t in range(2) for w in range(2)) - sum(math.lgamma(nwt[t].sum() + 1) for t in range(2))
        Z += math.exp(lp)
        num += math.exp(lp) * (ndt + alpha) / (ndt.sum(1, keepdims=True) + alpha.sum())
    assert (num / Z)[1] == approx([0.805921, 0.194079], abs=1e-6)
    s = tp.lda_gibbs([[1, 0], [1, 1]], 2, alpha=alpha, eta=eta, n_iter=200_000, n_avg=199_000, seed=0)
    assert s["doc_topic"] == approx(num / Z, abs=0.003)
    g = np.random.default_rng(30)                                  # two topics on disjoint words are found again
    C = np.zeros((60, 6), int)
    C[:30, :3], C[30:, 3:] = g.poisson(3, (30, 3)), g.poisson(3, (30, 3))
    f = tp.lda_gibbs(C, 2, n_iter=200, seed=1)
    assert np.sort(f["topic_word"][:, :3].sum(1)) == approx([0, 1], abs=0.02)
    top = f["doc_topic"].argmax(1)                                  # each half of the notes in its own topic
    assert len(set(top[:30])) == 1 and len(set(top[30:])) == 1 and top[0] != top[-1]
    assert f["topic_word"].sum(1) == approx([1, 1]) and f["doc_topic"].sum(1) == approx(np.ones(60))
    assert np.array_equal(f["z"], tp.lda_gibbs(C, 2, n_iter=200, seed=1)["z"])                       # the seed fixes the run
    with pytest.raises(ValueError):
        tp.lda_gibbs([[1, -1]], 2)


def test_topics_lda_transform():
    phi = [[1, 0], [0, 1]]
    th = tp.lda_transform([[3, 0], [1, 1], [0, 0]], phi, alpha=0.5)
    assert th[0] == approx([0.875, 0.125]) and th[2] == approx([0.5, 0.5]) and th.sum(1) == approx(np.ones(3))
    assert th[1] == approx([0.5, 0.5])
    assert tp.lda_transform([[2, 5]], [[0.3, 0.7]]) == approx(np.ones((1, 1)))                         # k = 1: all in the one topic
    phi2 = np.array([[0.9, 0.1], [0.2, 0.8]])                      # one word: the exact posterior mean, by hand
    p = 0.5 * phi2[:, 0] / (0.5 * phi2[:, 0]).sum()
    assert tp.lda_transform([[1, 0]], phi2, alpha=0.5, n_iter=40_000, burn=0)[0] == approx((p + 0.5) / 2, abs=0.005)
    with pytest.raises(ValueError):
        tp.lda_transform([[1, 0, 0]], phi)


def test_topics_npmi_coherence():
    a, b, c, d, e = [1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [1, 1, 1, 1]
    B = np.array([a, b, c, d, e, e]).T                             # notes × words
    assert tp.npmi_coherence(B, [[0, 1], [0, 2], [0, 3]]) == approx([1, -1, 0])
    assert tp.npmi_coherence(B, [[0, 1, 2]]) == approx([-1 / 3])
    assert tp.npmi_coherence(B, [[0, 4], [4, 5]]) == approx([0, 0])       # a word in every note: exactly 0; two: set to 0
    assert tp.npmi_coherence(2 * B, [[0, 1, 2]]) == approx([-1 / 3])       # counts or presence alike
    g = np.random.default_rng(31)
    X = (g.random((400, 3)) < [0.3, 0.6, 0.5]).astype(int)
    p, pij = X.mean(0), (X[:, 0] * X[:, 1]).mean()
    assert tp.npmi_coherence(X, [[0, 1]])[0] == approx(math.log(pij / (p[0] * p[1])) / -math.log(pij))


def test_topics_match_topics():
    match, cos = tp.match_topics([[1, 0, 0], [0, 1, 0]], [[0, 2, 0], [1, 0, 1]])
    assert match.tolist() == [1, 0] and cos == approx([1 / math.sqrt(2), 1])
    g = np.random.default_rng(32)
    A = g.random((5, 9))
    perm = g.permutation(5)
    match, cos = tp.match_topics(A, 3 * A[perm])                    # a relabelled, rescaled copy is paired back exactly
    assert (perm[match] == np.arange(5)).all() and cos == approx(np.ones(5))
    with pytest.raises(ValueError):
        tp.match_topics(A, A[:2])


# ── embeddings: Word2Vec (SGNS), FastText, GloVe, neighbours, analogies, note vectors (12.02.01) ──────────────────────
from shared.methods import embeddings as em  # noqa: E402


def test_embeddings_tokenise():
    assert em.tokenise(["45yo presents with Chest pain, 7/10."], stop=["yo"]) == [["presents", "with", "chest", "pain"]]
    assert em.tokenise(["", "A-b"]) == [[], ["a", "b"]]


def test_embeddings_encode():
    e = em.encode([["b", "a", "b"], ["c"]])
    assert e["vocab"] == ["a", "b", "c"] and e["ids"].tolist() == [1, 0, 1, 2]
    assert e["starts"].tolist() == [0, 3, 4] and e["counts"].tolist() == [1, 2, 1]
    f = em.encode([["b", "a", "b"], ["c"]], vocab=["b", "c"])
    assert f["ids"].tolist() == [0, 0, 1] and f["starts"].tolist() == [0, 2, 3]


def test_embeddings_context_pairs():
    assert em.context_pairs(["a", "b", "c"], 1) == [("a", "b", 1), ("b", "a", 1), ("b", "c", 1), ("c", "b", 1)]
    two = em.context_pairs(["a", "b", "c"], 2)
    assert ("a", "c", 2) in two and ("c", "a", 2) in two and len(two) == 6


def test_embeddings_cooccurrence():
    enc = {"ids": np.array([0, 1, 2]), "starts": np.array([0, 3]), "vocab": ["a", "b", "c"]}
    X = em.cooccurrence(enc, 2)
    assert X.tolist() == [[0, 1, 0.5], [1, 0, 1], [0.5, 1, 0]]
    assert em.cooccurrence(enc, 2, "uniform")[0, 2] == 1
    two = {"ids": np.array([0, 1, 2]), "starts": np.array([0, 2, 3]), "vocab": ["a", "b", "c"]}   # no pair across notes
    assert em.cooccurrence(two, 5)[1, 2] == 0 and em.cooccurrence(two, 5)[0, 1] == 1
    rep = {"ids": np.array([0, 0]), "starts": np.array([0, 2]), "vocab": ["a"]}
    assert em.cooccurrence(rep, 1)[0, 0] == 2                     # a word repeated within the window: its own diagonal
    with pytest.raises(ValueError):
        em.cooccurrence(enc, 2, "flat")


def test_embeddings_sgns_step():
    w, cp, cn, loss = em.sgns_step([0.5, 0], [1, 0], [[0, 1]], 0.1)
    assert w == approx([0.537754, -0.05], abs=1e-6) and cp == approx([1.018877, 0], abs=1e-6)
    assert cn[0] == approx([-0.025, 1]) and loss == approx(1.167224, abs=1e-6)
    g = np.random.default_rng(40)                                  # the step is −lr × the loss gradient (central differences)
    w0, c0, N0 = g.normal(size=4), g.normal(size=4), g.normal(size=(3, 4))
    L = lambda w, c, N: -math.log(1 / (1 + math.exp(-w @ c))) - sum(math.log(1 / (1 + math.exp(n @ w))) for n in N)
    w1, c1, N1, l0 = em.sgns_step(w0, c0, N0, 1e-3)
    assert l0 == approx(L(w0, c0, N0))
    eps, e = 1e-6, np.eye(4)
    gw = np.array([(L(w0 + eps * e[k], c0, N0) - L(w0 - eps * e[k], c0, N0)) / (2 * eps) for k in range(4)])
    gc = np.array([(L(w0, c0 + eps * e[k], N0) - L(w0, c0 - eps * e[k], N0)) / (2 * eps) for k in range(4)])
    assert (w1 - w0) / 1e-3 == approx(-gw, abs=1e-6) and (c1 - c0) / 1e-3 == approx(-gc, abs=1e-6)


def test_embeddings_word2vec():
    enc = em.encode([["a", "b"]])
    m0 = em.word2vec(enc, dim=3, window=1, negative=0, epochs=0, seed=7)
    m1 = em.word2vec(enc, dim=3, window=1, negative=0, epochs=1, lr=0.1, seed=7)
    W0 = m0["W"]
    assert np.allclose(m0["C"], 0) and np.allclose(m1["W"], W0)    # C starts at 0, so the first epoch moves only C
    assert m1["C"][1] == approx(0.05 * W0[0]) and m1["C"][0] == approx(0.025 * W0[1])
    _, c_b, _, _ = em.sgns_step(W0[0], np.zeros(3), np.zeros((0, 3)), 0.1)            # the same two sgns_step calls
    _, c_a, _, _ = em.sgns_step(W0[1], np.zeros(3), np.zeros((0, 3)), 0.05)
    assert m1["C"][1] == approx(c_b) and m1["C"][0] == approx(c_a)
    g = np.random.default_rng(41)                                  # two groups of words that never share a note
    notes = [list(g.choice(list("abcd"), 6)) for _ in range(150)] + [list(g.choice(list("wxyz"), 6)) for _ in range(150)]
    enc2 = em.encode(notes)
    m = em.word2vec(enc2, dim=8, window=3, negative=3, epochs=5, seed=3)
    U = m["W"] / np.linalg.norm(m["W"], axis=1, keepdims=True)
    S = U @ U.T
    assert S[:4, :4][np.triu_indices(4, 1)].min() > S[:4, 4:].max() and S[4:, 4:][np.triu_indices(4, 1)].min() > S[:4, 4:].max()
    assert m["loss"][-1] < m["loss"][0] and m["vocab"] == list("abcdwxyz")
    again = em.word2vec(enc2, dim=8, window=3, negative=3, epochs=5, seed=3)
    assert np.array_equal(m["W"], again["W"])                      # the seed fixes the run
    small = em.encode(notes[:3] + notes[-3:])                      # compiled loop and plain Python agree exactly
    rng_a, rng_b = np.random.default_rng(5), np.random.default_rng(5)
    args = lambda r: (small["ids"], small["starts"], np.arange(9, dtype=np.int64), np.arange(8, dtype=np.int64),
                      (r.random((8, 4)) - 0.5) / 4, np.zeros((8, 4)), 2, 2, 2, 0.05,
                      np.cumsum(small["counts"] ** 0.75 / (small["counts"] ** 0.75).sum()), r, np.zeros(2), np.zeros(4), np.zeros(4))
    A, B = args(rng_a), args(rng_b)
    em._compiled()[0](*A)
    em._sg(*B)
    assert np.allclose(A[4], B[4], atol=1e-12) and np.allclose(A[5], B[5], atol=1e-12) and np.allclose(A[12], B[12])
    with pytest.raises(ValueError):
        em.word2vec(enc, window=0)


def test_embeddings_char_ngrams():
    assert em.char_ngrams("cough", 3, 4) == ["<co", "cou", "oug", "ugh", "gh>", "<cou", "coug", "ough", "ugh>"]
    assert len(em.char_ngrams("cough")) == 5 + 4 + 3 + 2
    assert em.char_ngrams("ab", 3, 6) == ["<ab", "ab>"] and em.char_ngrams("cough", 4, 3) == []


def test_embeddings_fasttext():
    g = np.random.default_rng(42)
    notes = [list(g.choice(["cough", "wheeze", "fever", "ankle", "fell"], 4)) for _ in range(40)]
    enc = em.encode(notes)
    w2v = em.word2vec(enc, dim=5, window=2, negative=2, epochs=2, seed=9)
    ft0 = em.fasttext(enc, dim=5, window=2, negative=2, epochs=2, seed=9, minn=4, maxn=3)
    assert np.array_equal(ft0["W"], w2v["W"]) and np.array_equal(ft0["C"], w2v["C"]) and ft0["grams"] == {}
    one = em.fasttext(em.encode([["cough", "cough"]]), dim=4, window=1, negative=0, epochs=1, minn=3, maxn=4)
    assert len(one["Z"]) == 1 + 9 and one["W"][0] == approx(one["Z"].mean(0))
    ft = em.fasttext(enc, dim=5, window=2, negative=2, epochs=2, seed=9)
    rows = [0] + [ft["grams"][q] for q in em.char_ngrams(ft["vocab"][0])]
    assert ft["W"][0] == approx(ft["Z"][rows].mean(0)) and ft["loss"].shape == (2,)


def test_embeddings_fasttext_vector():
    m = em.fasttext(em.encode([["cough", "cough"]]), dim=4, window=1, negative=0, epochs=1, minn=3, maxn=4)
    shared = ["<co", "cou", "oug", "ugh", "<cou", "coug", "ough"]
    assert em.fasttext_vector(m, "coughs") == approx(m["Z"][[m["grams"][q] for q in shared]].mean(0))
    assert em.fasttext_vector(m, "xyz") is None and em.fasttext_vector(m, "cough") == approx(m["W"][0])


def test_embeddings_glove():
    assert (10 / 100) ** 0.75 == approx(0.177828, abs=1e-6)
    m = em.glove([[0, 10], [10, 0]], dim=2, epochs=3000, lr=0.05, seed=1)
    fit = [m["W"][0] @ m["Wt"][1] + m["b"][0] + m["bt"][1], m["W"][1] @ m["Wt"][0] + m["b"][1] + m["bt"][0]]
    assert fit == approx([math.log(10)] * 2, abs=1e-3) and m["loss"][-1] < 1e-6 < m["loss"][0]
    assert m["vectors"] == approx(m["W"] + m["Wt"])
    X = np.array([[0, 3, 1, 0], [3, 0, 2, 0], [1, 2, 0, 5], [0, 0, 5, 1]], float)       # compiled and plain Python agree
    outs = []
    for fn in (em._compiled()[1], em._glove):
        r = np.random.default_rng(2)
        rows, cols = np.nonzero(X)
        W, Wt, b, bt = r.random((4, 3)), r.random((4, 3)), r.random(4), r.random(4)
        loss = np.zeros(4)
        fn(rows.astype(np.int64), cols.astype(np.int64), np.log(X[rows, cols]), np.minimum(1, (X[rows, cols] / 100) ** 0.75),
           W, Wt, b, bt, np.ones((4, 3)), np.ones((4, 3)), np.ones(4), np.ones(4), 4, 0.05, r, loss, np.arange(len(rows), dtype=np.int64))
        outs.append((W, loss))
    assert np.allclose(outs[0][0], outs[1][0], atol=1e-12) and np.allclose(outs[0][1], outs[1][1])
    with pytest.raises(ValueError):
        em.glove([[0, -1], [1, 0]])


def test_embeddings_nearest():
    idx, cos = em.nearest([[1, 0], [1, 1], [0, 1], [-1, 0]], 0, k=2)
    assert idx.tolist() == [1, 2] and cos == approx([1 / math.sqrt(2), 0], abs=1e-12)
    idx, cos = em.nearest([[1, 0], [1, 1], [0, 1], [-1, 0]], [0, 2], k=1, exclude=[2])
    assert idx.tolist() == [1] and cos == approx([1 / math.sqrt(2)])


def test_embeddings_analogy():
    E = [[1, 0], [0, 1], [1, 0.2], [0.2, 1], [-1, 0], [1, 0.3]]
    assert em.analogy(E, 0, 1, 2).tolist() == [3] and em.analogy(E, 0, 1, 2, how="only-c").tolist() == [5]
    U = np.array(E) / np.linalg.norm(E, axis=1, keepdims=True)
    q = U[1] - U[0] + U[2]
    assert q == approx([-0.019419, 1.196116], abs=1e-6) and U[3] @ q == approx(1.169080, abs=1e-6)
    assert U[5] @ q == approx(0.325101, abs=1e-6) and U[5] @ U[2] == approx(0.995580, abs=1e-6)
    assert em.analogy(E, [0, 0], [1, 2], [2, 1]).tolist() == [3, 3]                   # 3CosAdd is symmetric in b and c
    with pytest.raises(ValueError):
        em.analogy(E, 0, 1, 2, how="mul")


def test_embeddings_note_vectors():
    F, used = em.note_vectors([["a", "b", "z"], ["z"]], [[1, 0], [0, 2]], ["a", "b"])
    assert F.tolist() == [[0.5, 1], [0, 0]] and used.tolist() == [2, 0]
    F, used = em.note_vectors([["z"]], [[1, 0], [0, 2]], ["a", "b"], oov=lambda w: [4, 4])
    assert F.tolist() == [[4, 4]] and used.tolist() == [1]


# ── ranking: referral matrix, walk matrix, PageRank, HITS (13.01.01) ──────────────────────────────────────────────────
from shared.methods import ranking as rk  # noqa: E402

FIG3 = ([0, 0, 1, 2], [1, 2, 2, 0], 3)                                       # Page et al.'s Figure 3: A → B, A → C, B → C, C → A


def test_ranking_adjacency():
    A = rk.adjacency(*FIG3)
    assert A.tolist() == [[0, 1, 1], [0, 0, 1], [1, 0, 0]]
    assert A.sum(0).tolist() == [1, 1, 2] and A.sum(1).tolist() == [2, 1, 1]
    assert rk.adjacency([0, 0], [1, 1], 2, weight=[2, 3]).tolist() == [[0, 5], [0, 0]]       # repeated edges add
    with pytest.raises(ValueError):
        rk.adjacency([0], [3], 3)


def test_ranking_walk_matrix():
    assert rk.walk_matrix(rk.adjacency(*FIG3)).tolist() == [[0, 0.5, 0.5], [0, 0, 1], [1, 0, 0]]
    S = rk.walk_matrix(rk.adjacency([0, 0, 1, 1, 2], [1, 2, 2, 3, 0], 4))
    assert S[1].tolist() == [0, 0, 0.5, 0.5] and S[3].tolist() == [0.25] * 4 and S.sum(1) == approx(np.ones(4))
    assert rk.walk_matrix(np.zeros((2, 2)), teleport=[3, 1]).tolist() == [[0.75, 0.25], [0.75, 0.25]]
    with pytest.raises(ValueError):
        rk.walk_matrix([[0, -1], [1, 0]])


def test_ranking_pagerank():
    A = rk.adjacency(*FIG3)
    one = rk.pagerank(A, d=1.0, max_iter=1)
    assert one["scores"] == approx([1 / 3, 1 / 6, 1 / 2]) and one["iterations"] == 1 and not one["converged"]
    assert rk.pagerank(A, d=1.0, tol=1e-12)["scores"] == approx([0.4, 0.2, 0.4], abs=1e-10)
    r = rk.pagerank(A, d=0.85, tol=1e-13)
    assert np.round(r["scores"], 4).tolist() == [0.3878, 0.2148, 0.3974] and r["converged"]
    rA, rB, rC = r["scores"]
    assert [rA, rB, rC] == approx([0.05 + 0.85 * rC, 0.05 + 0.425 * rA, 0.05 + 0.85 * (0.5 * rA + rB)])
    exact = 0.15 * np.linalg.solve(np.eye(3) - 0.85 * rk.walk_matrix(A).T, np.full(3, 1 / 3))
    assert r["scores"] == approx(exact, abs=1e-12)
    dl = r["deltas"]
    assert (dl[1:] <= 0.85 * dl[:-1] + 1e-15).all()                          # δ_{k+1} ≤ d·δ_k
    A4 = rk.adjacency([0, 0, 1, 1, 2], [1, 2, 2, 3, 0], 4)                    # a dangling unit: mass is kept
    assert rk.pagerank(A4, d=0.85)["scores"].sum() == approx(1.0)
    assert rk.pagerank(A, d=0.0)["scores"] == approx([1 / 3] * 3)
    assert rk.pagerank(A, d=0.5, teleport=[1, 0, 0])["scores"].sum() == approx(1.0)
    with pytest.raises(ValueError):
        rk.pagerank(A, d=1.5)


def test_ranking_hits():
    A = rk.adjacency(*FIG3)
    one = rk.hits(A, max_iter=1)
    assert one["hub"] == approx([0.5, 1 / 3, 1 / 6]) and one["authority"] == approx([1 / 9, 1 / 3, 5 / 9])
    h = rk.hits(A, tol=1e-12)
    phi = (1 + math.sqrt(5)) / 2
    assert h["authority"] == approx([0, 1 / (1 + phi), phi / (1 + phi)], abs=1e-9)
    assert h["hub"] == approx([phi / (1 + phi), 1 / (1 + phi), 0], abs=1e-9) and h["converged"]
    assert np.linalg.eigvalsh(A.T @ A) == approx([(3 - math.sqrt(5)) / 2, 1, (3 + math.sqrt(5)) / 2])
    B = rk.adjacency([0, 0, 1, 1], [2, 3, 2, 3], 4)                           # two referrers, two receivers: a = h = equal shares
    hb = rk.hits(B)
    assert hb["authority"] == approx([0, 0, 0.5, 0.5]) and hb["hub"] == approx([0.5, 0.5, 0, 0])
    with pytest.raises(ValueError):
        rk.hits(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        rk.hits(rk.adjacency([0], [1], 2), start=[0, 1])                      # the start sits only on a unit that refers no one


# ── communities: modularity, Louvain, label propagation, edge betweenness, Girvan–Newman, rewiring (13.02.01) ─────────
from shared.methods import communities as cm  # noqa: E402


def _graph(edges, n):
    A = np.zeros((n, n))
    for a, b in edges:
        A[a, b] = A[b, a] = 1.0
    return A


TRIANGLES = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]                  # two triangles, no link between them
BRIDGED = _graph(TRIANGLES + [(2, 3)], 6)                                      # the same, joined by the bridge 2–3


def test_communities_modularity():
    assert cm.modularity(BRIDGED, [0, 0, 0, 1, 1, 1]) == approx(6 / 7 - 1 / 2)
    assert cm.modularity(BRIDGED, [0, 0, 0, 1, 1, 1]) == approx(0.357143, abs=1e-6)
    assert cm.modularity(BRIDGED, [7] * 6) == approx(0.0)
    assert cm.modularity(BRIDGED, range(6)) == approx(-34 / 196)
    assert cm.modularity(BRIDGED, ["a", "a", "a", "b", "b", "b"], resolution=2) == approx(6 / 7 - 1)
    assert cm.modularity(_graph(TRIANGLES, 6), [0, 0, 0, 1, 1, 1]) == approx(0.5)
    W = BRIDGED.copy()
    W[2, 3] = W[3, 2] = 3.0                                                    # weights count: the bridge weighs 3
    assert cm.modularity(W, [0, 0, 0, 1, 1, 1]) == approx(6 / 9 - 2 * (9 / 18) ** 2)
    with pytest.raises(ValueError):
        cm.modularity(np.triu(BRIDGED), [0, 0, 0, 1, 1, 1])                    # not symmetric
    with pytest.raises(ValueError):
        cm.modularity(np.zeros((3, 3)), [0, 1, 2])


def test_communities_louvain():
    for seed in range(5):
        r = cm.louvain(BRIDGED, seed=seed)
        assert r["labels"].tolist() == [0, 0, 0, 1, 1, 1] and r["q"] == approx(0.357143, abs=1e-6)
        assert r["modularity"][-1] == approx(r["q"])
    k0, two_m = 2.0, 14.0
    assert 1 - k0 * 2 / two_m == approx(0.714286, abs=1e-6) and (1 - k0 * 2 / two_m) / 7 == approx(0.102041, abs=1e-6)
    assert cm.louvain(_graph(TRIANGLES, 6))["q"] == approx(0.5)
    assert cm.modularity(BRIDGED, [0, 0, 0, 0, 1, 1]) == approx(0.122449, abs=1e-6)
    for seed in range(5):
        s = cm.louvain(BRIDGED, seed=seed, start=[0, 0, 0, 0, 1, 1])
        assert s["labels"].tolist() == [0, 0, 0, 1, 1, 1] and s["q"] == approx(0.357143, abs=1e-6)
        assert cm.louvain(BRIDGED, seed=seed, start=[0] * 6)["q"] == approx(0.0)      # Louvain never splits a group
    with pytest.raises(ValueError):
        cm.louvain(BRIDGED, start=[0, 1])


def test_communities_label_propagation():
    for seed in range(8):
        r = cm.label_propagation(_graph(TRIANGLES, 6), seed=seed, history=True)
        assert r["labels"].tolist() == [0, 0, 0, 1, 1, 1] and r["sweeps"] == 2 and r["changes"].tolist() == [4, 0]
        assert r["converged"] and r["history"].shape == (3, 6) and r["history"][0].tolist() == list(range(6))
        assert len(set(r["history"][-1][:3])) == 1 and r["history"][-1][0] in (0, 1, 2)   # a raw label names its unit
        p = cm.label_propagation(_graph([(0, 1)], 2), seed=seed)
        assert p["labels"].tolist() == [0, 0] and p["changes"].tolist() == [1, 0]
    iso = cm.label_propagation(_graph([(0, 1)], 3))
    assert iso["labels"][2] != iso["labels"][0]                                # an isolated unit keeps its own label
    assert "history" not in iso


def test_communities_edge_betweenness():
    B = cm.edge_betweenness(_graph([(0, 1), (1, 2)], 3))
    assert B.tolist() == [[0, 2, 0], [2, 0, 2], [0, 2, 0]]
    B = cm.edge_betweenness(BRIDGED)
    assert B[2, 3] == approx(9) and B[0, 2] == approx(4) and B[1, 2] == approx(4) and B[0, 1] == approx(1)
    assert B[3, 4] == approx(4) and B[4, 5] == approx(1) and np.triu(B).sum() == approx(27)
    assert (B == B.T).all() and (B[BRIDGED == 0] == 0).all()
    sq = cm.edge_betweenness(_graph([(0, 1), (1, 2), (2, 3), (3, 0)], 4))     # a square: each pair of opposite units
    assert sq[0, 1] == approx(2)                                               # has two shortest paths, ½ each: 1 + ½ + ½
    W = BRIDGED.copy()
    W[2, 3] = W[3, 2] = 5.0
    assert cm.edge_betweenness(W) == approx(B)                                 # weights are ignored: links count as 1


def test_communities_girvan_newman():
    g = cm.girvan_newman(BRIDGED)
    assert g["order"][0] == (2, 3) and g["cut_betweenness"][0] == approx(9) and g["ties"][0] == 1
    assert g["labels"].tolist() == [0, 0, 0, 1, 1, 1] and g["q"] == approx(0.357143, abs=1e-6)
    assert g["splits"]["removed"][:2].tolist() == [0, 1] and g["splits"]["pieces"][:2].tolist() == [1, 2]
    assert g["order"][1] == (0, 1) and g["cut_betweenness"][1] == approx(1) and g["ties"][1] == 6
    assert g["order"][2] == (0, 2) and g["cut_betweenness"][2] == approx(2) and g["ties"][2] == 2
    assert g["splits"]["removed"][2] == 3 and g["splits"]["pieces"][2] == 3
    assert len(g["order"]) == 7 and g["splits"]["pieces"][-1] == 6 and len(g["partitions"]) == len(g["splits"]["q"])
    short = cm.girvan_newman(BRIDGED, max_removals=1)
    assert len(short["order"]) == 1 and short["q"] == approx(0.357143, abs=1e-6)
    for seed in range(4):                                                      # a random tie rule: the bridge is not tied
        r = cm.girvan_newman(BRIDGED, seed=seed)
        assert r["order"][0] == (2, 3) and r["labels"].tolist() == [0, 0, 0, 1, 1, 1] and r["ties"][1] == 6


def test_communities_rewire():
    square = _graph([(0, 1), (1, 2), (2, 3), (3, 0)], 4)
    cycles = [_graph(e, 4).tolist() for e in ([(0, 1), (1, 2), (2, 3), (3, 0)], [(0, 2), (2, 1), (1, 3), (3, 0)],
                                              [(0, 1), (1, 3), (3, 2), (2, 0)])]
    for seed in range(6):
        R = cm.rewire(square, seed=seed)
        assert R.sum(0).tolist() == [2, 2, 2, 2] and R.sum() == 8 and R.tolist() in cycles
    A = _graph([(i, j) for i in range(12) for j in range(i + 1, 12) if (i * 7 + j * 3) % 5 == 0], 12)
    R = cm.rewire(A, seed=1)
    assert (R.sum(0) == A.sum(0)).all() and (np.diag(R) == 0).all() and (R == R.T).all() and set(np.unique(R)) <= {0, 1}


# ── graphembed: node2vec / DeepWalk walks, the walk corpus, held-out links, graph autoencoder, Procrustes (13.03.01) ──
from shared.methods import graphembed as gx  # noqa: E402

FIG2 = _graph([(0, 1), (0, 2), (1, 2), (1, 3), (1, 4)], 5)                 # node2vec's Figure 2: t=0, v=1, x1..x3 = 2..4
PATH3 = _graph([(0, 1), (1, 2)], 3)


def test_graphembed_step_probabilities():
    x, pr = gx.step_probabilities(FIG2, 1, 0, p=2, q=0.5)
    assert x.tolist() == [0, 2, 3, 4] and pr == approx([0.090909, 0.181818, 0.363636, 0.363636], abs=1e-6)
    assert gx.step_probabilities(FIG2, 1, 0)[1] == approx([0.25] * 4) and gx.step_probabilities(FIG2, 1)[1] == approx([0.25] * 4)
    W = FIG2.copy()
    W[1, 3] = W[3, 1] = 3.0                                                    # weights multiply the bias
    assert gx.step_probabilities(W, 1)[1] == approx([1 / 6, 1 / 6, 1 / 2, 1 / 6])
    with pytest.raises(ValueError):
        gx.step_probabilities(FIG2, 3, 4)                                      # 4 is not a neighbour of 3
    with pytest.raises(ValueError):
        gx.step_probabilities(_graph([(0, 1)], 3), 2)                          # no links


def test_graphembed_random_walks():
    W = gx.random_walks(PATH3, n_walks=4000, length=3, p=4, q=1, seed=1)
    assert W.shape == (12000, 3) and np.bincount(W[:, 0]).tolist() == [4000] * 3
    w0 = W[W[:, 0] == 0]
    assert (w0[:, 1] == 1).all() and set(w0[:, 2]) <= {0, 2} and abs((w0[:, 2] == 0).mean() - 0.2) < 0.03
    u = gx.random_walks(PATH3, n_walks=4000, length=3, seed=2)
    assert abs((u[u[:, 0] == 0][:, 2] == 0).mean() - 0.5) < 0.03
    F = gx.random_walks(FIG2, n_walks=3000, length=6, p=2, q=0.5, seed=3)   # empirical step after (t=0, v=1) matches
    nxt = [F[k, s + 1] for k in range(len(F)) for s in range(1, 5) if F[k, s - 1] == 0 and F[k, s] == 1]
    freq = np.bincount(nxt, minlength=5)[[0, 2, 3, 4]] / len(nxt)
    assert freq == approx([0.090909, 0.181818, 0.363636, 0.363636], abs=0.02)
    assert all(FIG2[a, b] > 0 for row in F for a, b in zip(row[:-1], row[1:]))  # every step follows a link
    iso = gx.random_walks(_graph([(0, 1)], 3), n_walks=1, length=3, seed=0)
    assert iso[iso[:, 0] == 2].tolist() == [[2, -1, -1]]
    assert np.array_equal(gx.random_walks(FIG2, 3, 8, 0.5, 2, seed=9), gx.random_walks(FIG2, 3, 8, 0.5, 2, seed=9, compiled=False))
    with pytest.raises(ValueError):
        gx.random_walks(PATH3, q=0)


def test_graphembed_walk_corpus():
    c = gx.walk_corpus([[0, 1, 2], [3, -1, -1]], 5)
    assert c["ids"].tolist() == [0, 1, 2, 3] and c["starts"].tolist() == [0, 3, 4]
    assert c["vocab"] == [0, 1, 2, 3, 4] and c["counts"].tolist() == [1, 1, 1, 1, 0]


def test_graphembed_node2vec():
    A = _graph(TRIANGLES, 6)
    m = gx.node2vec(A, dim=8, n_walks=20, length=10, window=3, seed=5)
    U = m["W"] / np.linalg.norm(m["W"], axis=1, keepdims=True)
    S = U @ U.T
    inside = [S[i, j] for i in range(6) for j in range(i + 1, 6) if (i < 3) == (j < 3)]
    across = [S[i, j] for i in range(3) for j in range(3, 6)]
    assert min(inside) > max(across) and m["walks"].shape == (120, 10) and set(m["seconds"]) == {"walks", "training"}
    ref = em.word2vec(gx.walk_corpus(gx.random_walks(A, 20, 10, seed=5), 6), dim=8, window=3, epochs=1, seed=5)
    assert np.array_equal(m["W"], ref["W"]) and np.array_equal(m["C"], ref["C"])


def test_graphembed_split_links():
    P = _graph([(0, 1), (1, 2), (2, 3)], 4)
    s = gx.split_links(P, test=1 / 3, val=0, negatives=1, seed=0)
    assert s["test"].tolist() == [[1, 2]] and len(s["val"]) == 0 and s["skipped"] >= 0
    assert s["train"].tolist() == _graph([(0, 1), (2, 3)], 4).tolist()
    assert s["test_neg"].tolist()[0] in ([0, 2], [0, 3], [1, 3])
    g = np.random.default_rng(4)
    B = np.triu((g.random((60, 60)) < 0.15).astype(float), 1)
    B = B + B.T
    r = gx.split_links(B, test=0.1, val=0.05, negatives=3, seed=7)
    m = int(np.triu(B).sum())
    held = np.r_[r["test"], r["val"]]
    assert len(r["test"]) == round(0.1 * m) and len(held) == round(0.15 * m)
    assert (B[held[:, 0], held[:, 1]] == 1).all() and (r["train"][held[:, 0], held[:, 1]] == 0).all()
    assert r["train"].sum() / 2 == m - len(held) and (r["train"].sum(1) >= (B.sum(1) > 0)).all()
    neg = np.r_[r["test_neg"], r["val_neg"]]
    assert len(neg) == 3 * len(held) and (B[neg[:, 0], neg[:, 1]] == 0).all() and (neg[:, 0] < neg[:, 1]).all()
    assert len({tuple(x) for x in neg}) == len(neg) and len(r["train_neg"]) == 0
    t = gx.split_links(B, test=0.1, val=0.05, negatives=3, seed=7, train_decoys=True)
    assert np.array_equal(t["test_neg"], r["test_neg"]) and np.array_equal(t["val_neg"], r["val_neg"])
    assert len(t["train_neg"]) == 3 * (m - len(held)) and (B[t["train_neg"][:, 0], t["train_neg"][:, 1]] == 0).all()
    every = np.r_[t["test_neg"], t["val_neg"], t["train_neg"]]
    assert len({tuple(x) for x in every}) == len(every)


def test_graphembed_pair_scores():
    Z = [[1, 0], [1, 1], [0, 2]]
    assert gx.pair_scores(Z, [[0, 1], [1, 2]], "dot").tolist() == [1, 2]
    assert gx.pair_scores(Z, [[0, 1], [1, 2]]) == approx([0.707107, 0.707107], abs=1e-6)
    with pytest.raises(ValueError):
        gx.pair_scores(Z, [[0, 1]], "l2")


def test_graphembed_gcn_norm():
    N = gx.gcn_norm(PATH3)
    assert N[0, 0] == approx(0.5) and N[0, 1] == approx(0.408248, abs=1e-6) and N[1, 1] == approx(1 / 3) and N[0, 2] == 0
    assert (N == N.T).all() and np.linalg.eigvalsh(N).max() == approx(1.0)


def test_graphembed_gae_loss_grad():
    one = gx.gae_loss_grad([[1.0]], [[1.0]], [[1.0]], np.array([[1.0]]), np.array([[1.0]]), 1.0, 1.0)
    assert one["loss"] == approx(0.313262, abs=1e-6) and one["dW1"][0, 0] == approx(-0.537883, abs=1e-6)
    assert one["dW0"][0, 0] == approx(-0.537883, abs=1e-6)
    g = np.random.default_rng(11)                                              # gradients against central differences
    Ah, X = gx.gcn_norm(BRIDGED), np.eye(6)
    Y = BRIDGED + np.eye(6)
    W0, W1 = g.normal(size=(6, 4)), g.normal(size=(4, 3)) * 0.5
    r = gx.gae_loss_grad(Ah, X, Y, W0, W1, 2.5, 0.7)
    eps = 1e-6
    for W, dW, name in ((W0, r["dW0"], 0), (W1, r["dW1"], 1)):
        num = np.zeros_like(W)
        for idx in np.ndindex(W.shape):
            Wp, Wm = W.copy(), W.copy()
            Wp[idx] += eps
            Wm[idx] -= eps
            args = lambda V: (V, W1) if name == 0 else (W0, V)
            num[idx] = (gx.gae_loss_grad(Ah, X, Y, *args(Wp), 2.5, 0.7)["loss"] - gx.gae_loss_grad(Ah, X, Y, *args(Wm), 2.5, 0.7)["loss"]) / (2 * eps)
        assert dW == approx(num, abs=1e-6)


def test_graphembed_gae_fit():
    z0 = gx.gae_fit(BRIDGED, dim=2, hidden=4, epochs=0, seed=3)
    Ah = gx.gcn_norm(BRIDGED)
    assert z0["Z"] == approx(Ah @ np.maximum(Ah @ z0["W0"], 0) @ z0["W1"]) and len(z0["loss"]) == 0
    f = gx.gae_fit(BRIDGED, dim=4, hidden=8, epochs=200, seed=3, keep=(50, 200))
    S = f["Z"] @ f["Z"].T
    linked = [S[i, j] for i in range(6) for j in range(i + 1, 6) if BRIDGED[i, j]]
    empty = [S[i, j] for i in range(6) for j in range(i + 1, 6) if not BRIDGED[i, j]]
    assert min(linked) > max(empty) and f["loss"][-1] < f["loss"][0] and set(f["keep"]) == {50, 200}
    assert f["keep"][200] == approx(f["Z"])


def test_graphembed_procrustes():
    Z = np.array([[1.0, 0.0], [0.0, 2.0]])
    r = gx.procrustes([[0.0, 1.0], [-2.0, 0.0]], Z)
    assert r["R"] == approx(np.array([[0, -1], [1, 0]])) and r["aligned"] == approx(Z) and r["residual"] == approx(0, abs=1e-12)
    g = np.random.default_rng(2)
    Q, _ = np.linalg.qr(g.normal(size=(3, 3)))
    X = g.normal(size=(20, 3))
    assert gx.procrustes(X @ Q, X)["residual"] == approx(0, abs=1e-10)


def test_graphembed_link_heuristics():
    h = gx.link_heuristics(_graph([(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)], 5), [[0, 3], [1, 2], [0, 4]])
    assert h["common"].tolist() == [2, 2, 0] and h["jaccard"] == approx([2 / 3, 1, 0])
    assert h["adamic_adar"] == approx([2.885390, 2.352934, 0], abs=1e-6) and h["preferential"].tolist() == [6, 4, 2]


# ── semisupervised ──────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import semisupervised as ssl  # noqa: E402

L2_LN3 = 1 / (2 * LN3)   # the penalty at which two patients at x = ±1 give the slope ln 3


def test_semisupervised_ridge_logistic():
    assert ssl.ridge_logistic([-1, 1], [0, 1], L2_LN3) == approx([0, LN3], abs=1e-9)
    assert ssl.ridge_logistic([0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 0, 1, 1, 1], 0) == approx([-LN3, 2 * LN3], abs=1e-9)
    b = ssl.ridge_logistic([-2, -1, 1, 2], [0, 0, 1, 1], 0.5)          # separated: finite, and the gradient is zero
    p = 1 / (1 + np.exp(-(b[0] + b[1] * np.array([-2, -1, 1, 2]))))
    assert np.isfinite(b).all() and ((p - [0, 0, 1, 1]) @ [-2, -1, 1, 2] + 0.5 * b[1]) == approx(0, abs=1e-9)
    with pytest.raises(ValueError):
        ssl.ridge_logistic([1, 2], [0, 0])


def test_semisupervised_self_training():
    x, y = [-1, 1, -3, 0.5, 3], [0, 1, -1, -1, -1]
    r = ssl.self_training(x, y, 0.9, l2=L2_LN3)
    assert r["label"].tolist() == [0, 1, 0, -1, 1] and r["round"].tolist() == [0, 0, 1, -1, 1] and r["n_rounds"] == 1
    assert r["betas"][0] == approx([0, LN3], abs=1e-9) and r["beta"][1] == approx(1.262, abs=1e-3)
    q = ssl.self_training(x, y, per_round=2, l2=L2_LN3)
    assert q["quota"] == (1, 1) and q["label"].tolist() == [0, 1, 0, 1, 1] and q["round"].tolist() == [0, 0, 1, 2, 1]
    o = ssl.self_training(x, y, per_round=2, l2=L2_LN3, oracle=[0, 1, 0, 0, 1])   # the check: true labels in, guesses kept
    assert o["guess"].tolist() == [-1, -1, 0, 1, 1] and o["label"].tolist() == [0, 1, 0, 0, 1]


def test_semisupervised_co_training():
    X = np.array([[-1, -1], [1, 1], [3, 0], [0, -3], [0.5, 0.5]])
    r = ssl.co_training(X, [0, 1, -1, -1, -1], ([0], [1]), 0.9, l2=L2_LN3)
    assert r["betas"][0][0] == approx([0, LN3], abs=1e-9) and r["betas"][0][1] == approx([0, LN3], abs=1e-9)
    assert r["label"].tolist() == [0, 1, 1, 0, -1] and r["by"].tolist() == [-1, -1, 0, 1, -1] and r["n_rounds"] == 1


def test_semisupervised_co_training_score():
    s = ssl.co_training_score([[1, 5]], (np.array([0, LN3]), np.array([1, 0])), ([0], [1]))
    assert s == approx([LN3 + 1])


def test_semisupervised_tsvm_fit():
    x, y = [-1, 3, -2, 0, 2.2, 4], [0, 1, -1, -1, -1, -1]
    r = ssl.tsvm_fit(x, y, C=1000, C_star=1000)
    assert r["svm0"]["w"] == approx([0.5], abs=1e-6) and r["svm0"]["b"] == approx(-0.5, abs=1e-6)
    f0 = cl.svm_decision(r["svm0"], np.array([[0], [2.2]]))
    assert (np.abs(f0) < 1).all()                                          # the labelled SVM's corridor holds 0 and 2.2
    assert r["svm"]["w"] == approx([2 / 2.2], abs=1e-6) and r["svm"]["b"] == approx(-1, abs=1e-6)
    assert r["label"].tolist() == [0, 0, 1, 1] and r["unlabelled"].tolist() == [2, 3, 4, 5] and r["n_switched"] == 0
    assert (np.abs(cl.svm_decision(r["svm"], np.array([[-2], [0], [2.2], [4]]))) >= 1 - 1e-6).all()


def test_semisupervised_augment_patches():
    X = np.arange(16, dtype=float).reshape(1, 4, 4) / 16
    assert np.array_equal(ssl.augment_patches(X, np.random.default_rng(0))["X"], X)
    M = np.zeros((1, 4, 4)); M[0, 1, 1] = 1                                  # a one-pixel lesion at (1, 1)
    for s in range(10):
        a = ssl.augment_patches(X, np.random.default_rng(s), cutout=4, masks=M)
        assert a["hidden"][0] == 1 and (a["X"][0] == np.median(X)).sum() >= 4   # every 4 × 4 square covers (1, 1) and a 2 × 2 corner
        assert ssl.augment_patches(X, np.random.default_rng(s), cutout=2, masks=M, spare=0.0)["hidden"][0] == 0
    k = np.random.default_rng(7).integers(0, 8, 1)[0]
    assert np.array_equal(ssl.augment_patches(X, np.random.default_rng(7), turns=True)["X"], cv.dihedral(X, k))
    sh = ssl.augment_patches(X, np.random.default_rng(3), shift=2)["X"]
    assert set(sh.ravel()) <= set(X.ravel())                                  # edge pixels repeated, nothing new


def test_semisupervised_sharpen():
    assert ssl.sharpen(0.7, 0.5) == approx(0.49 / 0.58) and ssl.sharpen(0.7, 0.5) == approx(0.844828, abs=1e-6)
    assert ssl.sharpen(0.5, 0.5) == approx(0.5) and ssl.sharpen([0.2, 0.9], 1.0) == approx([0.2, 0.9])


def test_semisupervised_mixup():
    Xm, Ym = ssl.mixup([[1.0]], [1.0], [[0.0]], [0.5], [0.3])
    assert np.allclose(Xm, [[0.7]]) and np.allclose(Ym, [0.85])


def _ssl_toy():
    g = np.random.default_rng(0)
    X = g.uniform(0, 0.2, (24, 4, 4)); y = np.r_[np.ones(12), np.zeros(12)]; X[:12, 1:3, 1:3] += 0.7   # a bright centre is a lesion
    lab = np.r_[0, 1, 12, 13]
    return X[lab], y[lab], np.delete(X, lab, 0)


def test_semisupervised_fixmatch_fit():
    Xl, yl, Xu = _ssl_toy()
    blocks = ((2, 4, 1),)
    r0 = ssl.fixmatch_fit(Xl, yl, Xu, blocks=blocks, steps=0, seed=3)
    init = cv.cnn_init(blocks, 4, seed=3)
    assert np.array_equal(r0["net"]["K"][0], init["K"][0]) and np.array_equal(r0["net"]["w"], init["w"])
    a = ssl.fixmatch_fit(Xl, yl, Xu, blocks=blocks, steps=20, tau=1.01, seed=3)
    b = ssl.fixmatch_fit(Xl, yl, Xu, blocks=blocks, steps=20, lambda_u=0, seed=3)
    assert np.array_equal(a["net"]["K"][0], b["net"]["K"][0]) and np.array_equal(a["net"]["w"], b["net"]["w"])
    assert len(a["mask"]) == 20 and (a["mask"] == 0).all() and len(b["mask"]) == 0


def test_semisupervised_mixmatch_fit():
    Xl, yl, Xu = _ssl_toy()
    blocks = ((2, 4, 1),)
    r0 = ssl.mixmatch_fit(Xl, yl, Xu, blocks=blocks, steps=0, seed=3)
    assert np.array_equal(r0["net"]["K"][0], cv.cnn_init(blocks, 4, seed=3)["K"][0])
    a = ssl.mixmatch_fit(Xl, yl, Xu, blocks=blocks, steps=15, seed=3)
    b = ssl.mixmatch_fit(Xl, yl, Xu, blocks=blocks, steps=15, seed=3)
    assert np.array_equal(a["net"]["K"][0], b["net"]["K"][0]) and np.array_equal(a["guess"], b["guess"])
    assert len(a["guess"]) == 15 and ((a["guess"] >= 0) & (a["guess"] <= 1)).all()
    c = ssl.mixmatch_fit(Xl, yl, Xu, blocks=blocks, steps=15, K=0, lambda_u=0, seed=3)        # mixup among the labelled only
    d = ssl.mixmatch_fit(Xl, yl, 1 - Xu, blocks=blocks, steps=15, K=0, lambda_u=0, seed=3)    # other unlabelled patches
    assert np.array_equal(c["net"]["K"][0], d["net"]["K"][0]) and np.array_equal(c["net"]["w"], d["net"]["w"])
    assert np.isnan(c["guess"]).all() and not np.array_equal(c["net"]["K"][0], r0["net"]["K"][0])


def test_semisupervised_auc_gap_bootstrap():
    r = ssl.auc_gap_bootstrap([0, 1], [[0, 1]], [[1, 0]], n_boot=50)
    assert r["est"] == approx(1) and r["se"] == approx(0) and (r["reps"] == 1).all()
    assert ssl.auc_gap_bootstrap([0, 0, 1, 1], [[0.1, 0.4, 0.35, 0.8]], [[0.1, 0.2, 0.3, 0.4]], n_boot=20)["est"] == approx(-0.25)


# ── propagation ─────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import propagation as lp  # noqa: E402

PATH4 = np.array([[0, 2, 0, 0], [2, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], float)   # path 0–1–2–3, weights 2, 1, 1
PATH3 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)


def test_propagation_harmonic():
    assert lp.harmonic(PATH4, [1, -1, -1, 0]) == approx([1, 0.8, 0.4, 0])
    T = np.array([[0, 1, 3], [1, 0, 1], [3, 1, 0]], float)
    assert lp.harmonic(T, [1, 0, -1])[2] == approx(0.75) and lp.harmonic(T, [1, 0, -1], epsilon=0.3)[2] == approx(0.694444, abs=1e-6)
    W = np.zeros((5, 5)); W[:4, :4] = PATH4                                 # patient 4 is linked to no one
    f = lp.harmonic(W, [1, -1, -1, 0, -1])
    assert f[:4] == approx([1, 0.8, 0.4, 0]) and np.isnan(f[4])


def test_propagation_propagate():
    r = lp.propagate(PATH4, [1, -1, -1, 0], max_iter=2)
    assert r["f"] == approx([1, 2 / 3, 1 / 3, 0]) and r["iterations"] == 2 and r["changes"][0] == approx(2 / 3)
    assert lp.propagate(PATH4, [1, -1, -1, 0])["f"] == approx([1, 0.8, 0.4, 0], abs=1e-9)


def test_propagation_spread():
    r = lp.spread(PATH3, [1, -1, 0], 0.5)
    assert r["F"][:, 1] == approx([0.583333, 0.235702, 0.083333], abs=1e-6) and r["score"] == approx([0.875, 0.5, 0.125])
    assert lp.spread(PATH3, [1, -1, 0], 0.5, kind="random_walk")["F"][1, 1] == approx(1 / 6)
    with pytest.raises(ValueError):
        lp.spread(PATH3, [1, -1, 0], 0.5, kind="other")


def test_propagation_labelled_vote():
    v = lp.labelled_vote(PATH4, [1, -1, -1, 0])
    assert v[1:3] == approx([1, 0]) and np.isnan(v[[0, 3]]).all()
    assert np.isnan(lp.labelled_vote(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], float), [1, -1, -1])[2])


def test_propagation_class_mass_normalise():
    r = lp.class_mass_normalise([0.1, 0.2, 0.3, 0.6], 0.4)
    assert r["cut"] == approx(0.391304, abs=1e-6) and r["label"].tolist() == [0, 0, 0, 1]
    assert lp.class_mass_normalise([0.1, 0.2, 0.3, 0.6], 0.3)["cut"] == approx(0.5)


def test_propagation_label_entropy():
    assert lp.label_entropy([0.5, 0.5]) == approx(1) and lp.label_entropy([0, 1, 0.5]) == approx(1 / 3)
    assert lp.label_entropy([0.25]) == approx(0.811278, abs=1e-6)


def test_propagation_label_doubt():
    assert lp.label_doubt([0.9, 0.2, 0.6, 0.1, 0.4], [1, 1, 1, 0, 0]) == approx([0, 1, 0.5, 0, 1])
    assert lp.label_doubt([1, 1, 0, 0], [1, 1, 0, 0]) == approx([0.5] * 4)      # hard clamping: every patient ½


# ── convolution (16.01.01) ──────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import convolution as cv  # noqa: E402


def _cv_hand_net():
    """The docstrings' network: one 1 × 1 stencil K = 1, c = −0.5, no pooling, output w = 4, b = −1."""
    return {"K": [np.ones((1, 1, 1, 1))], "c": [np.array([-0.5])], "pool": [1], "train": [True], "w": np.array([4.0]),
            "b": np.array([-1.0])}


def test_convolution_conv2d():
    X = np.arange(1, 10, dtype=float).reshape(1, 3, 3)
    assert cv.conv2d(X, [[[1, 0], [0, -1]]])[0, 0] == approx(np.full((2, 2), -4.0))
    step = np.array([[[0, 0, 0, 1]] * 3], float)
    sobel = np.array([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]], float)
    assert cv.conv2d(step, sobel)[0, 0] == approx(np.array([[0.0, 4.0]]))
    assert cv.conv2d(X, [[[1.0]]], c=[2.0], pad=1).shape == (1, 1, 5, 5) and cv.conv2d(X, [[[1.0]]], c=[2.0], pad=1)[0, 0, 0, 0] == 2
    rng = np.random.default_rng(0)
    Y, K = rng.normal(size=(2, 2, 5, 6)), rng.normal(size=(3, 2, 3, 2))                     # against a plain loop, two channels
    loop = np.array([[[[np.sum(Y[i, :, r:r + 3, s:s + 2] * K[f]) for s in range(5)] for r in range(3)] for f in range(3)] for i in range(2)])
    assert cv.conv2d(Y, K) == approx(loop)
    with pytest.raises(ValueError):
        cv.conv2d(Y, K[:, :1])


def test_convolution_max_pool():
    A = np.array([[[[1, 2, 0, 0], [3, 4, 0, 5], [0, 0, 1, 1], [6, 0, 1, 1]]]], float)
    assert cv.max_pool(A)[0, 0] == approx(np.array([[4.0, 5.0], [6.0, 1.0]]))
    assert cv.max_pool(A[0])[0, 0].shape == (2, 2) and cv.max_pool(np.ones((1, 1, 5, 5)), 2).shape == (1, 1, 2, 2)


def test_convolution_dihedral():
    X = np.array([[[1, 2], [3, 4]]] * 3)
    out = cv.dihedral(X, [1, 4, 2])
    assert out[0].tolist() == [[2, 4], [1, 3]] and out[1].tolist() == [[2, 1], [4, 3]] and out[2].tolist() == [[4, 3], [2, 1]]
    assert cv.dihedral(X, 0).tolist() == X.tolist() and len({cv.dihedral(X[:1], k).tobytes() for k in range(8)}) == 8


def test_convolution_cnn_init():
    net = cv.cnn_init(((8, 3, 2),))
    assert sum(a.size for a in net["K"] + net["c"] + [net["w"], net["b"]]) == 89 and np.abs(net["K"][0]).max() <= math.sqrt(6 / 9)
    assert cv.cnn_forward(net, np.zeros((1, 16, 16)))["maps"].shape == (1, 8, 7, 7)
    dense = cv.cnn_init(((8, 16, 1),))
    assert sum(a.size for a in dense["K"] + dense["c"] + [dense["w"], dense["b"]]) == 2065
    fixed = cv.cnn_init(((4, 3, 2),), fixed=np.ones((2, 3, 3)))
    assert fixed["K"][0].shape == (2, 1, 3, 3) and fixed["train"] == [False] and fixed["w"].shape == (2,)
    with pytest.raises(ValueError):
        cv.cnn_init(((4, 3, 2), (4, 3, 8)))


def test_convolution_cnn_forward():
    f = cv.cnn_forward(_cv_hand_net(), [[[0, 1], [1, 1]]])
    assert f["maps"][0, 0] == approx(np.array([[0, 0.5], [0.5, 0.5]])) and f["g"][0, 0] == approx(0.375)
    assert f["z"][0] == approx(0.5) and f["p"][0] == approx(0.622459, abs=1e-6)


def test_convolution_cnn_predict_proba():
    p = cv.cnn_predict_proba(_cv_hand_net(), [[[0, 1], [1, 1]], [[0, 0], [0, 0]]], batch=1)
    assert p == approx([0.622459, 0.268941], abs=1e-6)
    assert cv.cnn_predict_proba(_cv_hand_net(), [[[0, 1], [1, 1]], [[0, 0], [0, 0]]], logit=True) == approx([0.5, -1])


def test_convolution_cnn_loss_grad():
    out = cv.cnn_loss_grad(_cv_hand_net(), [[[0, 1], [1, 1]]], [1])
    g = out["grads"]
    assert out["loss"] == approx(0.474077, abs=1e-6) and g["w"][0] == approx(-0.141578, abs=1e-6) and g["b"][0] == approx(-0.377541, abs=1e-6)
    assert g["c"][0][0] == approx(-1.132623, abs=1e-6) and g["K"][0].item() == approx(-1.132623, abs=1e-6)
    rng = np.random.default_rng(1)                                                       # two blocks with pooling, against numerical slopes
    X, y = rng.uniform(size=(5, 10, 10)), np.array([1, 0, 1, 1, 0])
    net = cv.cnn_init(((3, 3, 2), (2, 2, 1)), size=10, seed=3)
    for c in net["c"]:
        c += 0.05
    params = net["K"] + net["c"] + [net["w"], net["b"]]
    num = _numeric_grad(lambda: cv.cnn_loss_grad(net, X, y)["loss"], params)
    g = cv.cnn_loss_grad(net, X, y)["grads"]
    assert all(np.allclose(a, b, atol=1e-7) for a, b in zip(g["K"] + g["c"] + [g["w"], g["b"]], num))


def test_convolution_cnn_fit():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 20)
    X = rng.uniform(0, 0.2, (40, 5, 5))
    X[y == 1, 2, 2] += 1                                                                 # a lesion is a bright centre pixel
    zero = cv.cnn_fit(X, y, ((1, 1, 1),), epochs=0)
    assert len(zero["loss"]) == 1 and zero["best"] == 0
    fit = cv.cnn_fit(X, y, ((1, 1, 1),), epochs=60, lr=0.05)
    assert ((cv.cnn_predict_proba(fit["net"], X) > 0.5) == y).all() and fit["loss"][-1] < fit["loss"][0]
    K0 = np.full((1, 3, 3), 1 / 9)
    held = cv.cnn_fit(X, y, ((1, 3, 1),), fixed=K0, epochs=5, augment="dihedral", X_val=X[:10], y_val=y[:10])
    assert held["net"]["K"][0] == approx(K0[:, None]) and held["val"].shape == (6,) and 0 <= held["best"] <= 5


def test_convolution_class_activation_map():
    net = _cv_hand_net()
    M = cv.class_activation_map(net, [[[0, 1], [1, 1]]])
    assert M[0] == approx(np.array([[0, 2.0], [2, 2]])) and M[0].mean() + net["b"][0] == approx(cv.cnn_forward(net, [[[0, 1], [1, 1]]])["z"][0])
    pooled = dict(net, pool=[2], c=[np.array([0.0])], w=np.array([1.0]))
    X = np.zeros((1, 4, 4)); X[0, :2, :2], X[0, :2, 2:] = 1, 3                            # cells 1 and 3 on the top row
    M = cv.class_activation_map(pooled, X)
    assert M[0, 0, :] == approx([1, 1.5, 2.5, 3]) and M.shape == (1, 4, 4)


def test_convolution_cnn_fit_snapshots_and_pairing():
    rng = np.random.default_rng(2)
    y = np.tile([0, 1], 10)
    X = rng.uniform(0, 0.2, (20, 6, 6))
    X[y == 1, 2:4, 2:4] += 0.5
    long = cv.cnn_fit(X, y, ((2, 3, 2),), epochs=12, batch=5, X_val=X[:8], y_val=y[:8], snapshots=(5,))
    short = cv.cnn_fit(X, y, ((2, 3, 2),), epochs=5, batch=5, X_val=X[:8], y_val=y[:8])
    assert long["snap"][5][1] == short["best"] and all(np.array_equal(a, b) for a, b in zip(long["snap"][5][0]["K"], short["net"]["K"]))
    plain = cv.cnn_fit(X, y, ((2, 3, 2),), epochs=3, batch=20)                           # one batch of everyone: order cannot matter
    turned = cv.cnn_fit(X, y, ((2, 3, 2),), epochs=3, batch=20, augment="dihedral")    # (Adam's first step is ±lr whatever the slope)
    assert plain["loss"][0] == approx(turned["loss"][0]) and not np.allclose(plain["net"]["w"], turned["net"]["w"])


# ── architectures (16.02.01) ────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import architectures as ar  # noqa: E402


def _ar_hand_net(skip=True, k2=2.0):
    """The docstrings' stack: width 1, identity stem and K₁, c₁ = −0.5, K₂ = k2 at the centre, w = 1, b = −1."""
    eye = np.zeros((1, 1, 3, 3)); eye[0, 0, 1, 1] = 1
    return {"K": [eye.copy(), eye.copy(), eye * k2], "c": [np.zeros(1), np.array([-0.5]), np.zeros(1)], "w": np.array([1.0]),
            "b": np.array([-1.0]), "skip": skip}


def test_architectures_receptive_field():
    assert ar.receptive_field([(3, 1)] * 3) == [(3, 1), (5, 1), (7, 1)]
    assert ar.receptive_field([(3, 1), (2, 2), (3, 1)]) == [(3, 1), (4, 2), (8, 2)]
    assert ar.receptive_field([(11, 4)]) == [(11, 4)]


def test_architectures_conv_same():
    out = ar.conv_same(np.ones((1, 3, 3)), np.full((1, 3, 3), 1 / 9))[0, 0]
    assert out == approx(np.array([[4, 6, 4], [6, 9, 6], [4, 6, 4]]) / 9)
    rng = np.random.default_rng(0)
    X, K = rng.normal(size=(2, 2, 5, 6)), rng.normal(size=(3, 2, 3, 3))
    assert ar.conv_same(X, K, c=[1, 2, 3]) == approx(cv.conv2d(X, K, c=[1, 2, 3], pad=1))
    with pytest.raises(ValueError):
        ar.conv_same(X, K[:, :, :2, :2])


def test_architectures_stack_init():
    net = ar.stack_init(1, 4)
    assert len(net["K"]) == 3 and sum(a.size for a in net["K"]) == 324 and sum(a.size for a in net["c"]) == 12
    assert len(ar.stack_init(8, 4)["K"]) == 17
    a, b = ar.stack_init(4, 4, skip=True, seed=5), ar.stack_init(4, 4, skip=False, seed=5)
    assert all(np.array_equal(x, z) for x, z in zip(a["K"], b["K"])) and a["skip"] and not b["skip"]


def test_architectures_stack_forward():
    X = [[[0, 1], [1, 1]]]
    f = ar.stack_forward(_ar_hand_net(True), X)
    assert f["maps"][0, 0] == approx(np.array([[0, 2.0], [2, 2]])) and f["g"][0, 0] == approx(1.5) and f["p"][0] == approx(0.622459, abs=1e-6)
    f = ar.stack_forward(_ar_hand_net(False), X)
    assert f["g"][0, 0] == approx(0.75) and f["z"][0] == approx(-0.25) and f["p"][0] == approx(0.437823, abs=1e-6)
    assert ar.stack_forward(_ar_hand_net(False, 0.0), X)["g"][0, 0] == 0 and ar.stack_forward(_ar_hand_net(True, 0.0), X)["g"][0, 0] == approx(0.75)


def test_architectures_stack_predict_proba():
    p = ar.stack_predict_proba(_ar_hand_net(True), [[[0, 1], [1, 1]], [[0, 1], [1, 1]]], batch=1)
    assert p == approx([0.622459] * 2, abs=1e-6) and ar.stack_predict_proba(_ar_hand_net(True), [[[0, 1], [1, 1]]], logit=True) == approx([0.5])


def test_architectures_stack_loss_grad():
    out = ar.stack_loss_grad(_ar_hand_net(True), [[[0, 1], [1, 1]]], [1])
    assert out["loss"] == approx(0.474077, abs=1e-6) and out["grads"]["w"][0] == approx(-0.566312, abs=1e-6) and out["grads"]["b"][0] == approx(-0.377541, abs=1e-6)
    rng = np.random.default_rng(1)                                                        # two blocks, both kinds, against numerical slopes
    X, y = rng.uniform(size=(4, 6, 6)), np.array([1, 0, 1, 0])
    for skip in (True, False):
        net = ar.stack_init(2, 3, skip=skip, seed=3)
        for c in net["c"]:
            c += 0.05
        params = net["K"] + net["c"] + [net["w"], net["b"]]
        num = _numeric_grad(lambda: ar.stack_loss_grad(net, X, y)["loss"], params)
        g = ar.stack_loss_grad(net, X, y)["grads"]
        assert all(np.allclose(a, b, atol=1e-7) for a, b in zip(g["K"] + g["c"] + [g["w"], g["b"]], num))


def test_architectures_stack_fit():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 20)
    X = rng.uniform(0, 0.2, (40, 5, 5))
    X[y == 1, 2, 2] += 1                                                                  # a lesion is a bright centre pixel
    zero = ar.stack_fit(X, y, epochs=0)
    assert len(zero["loss"]) == 1 and zero["best"] == 0
    fit = ar.stack_fit(X, y, epochs=40, lr=0.02)
    assert ((ar.stack_predict_proba(fit["net"], X) > 0.5) == y).all() and fit["loss"][-1] < fit["loss"][0]
    moved = ar.stack_fit(X, y, epochs=0, start=fit["net"], seed=9)
    assert all(np.array_equal(a, b) for a, b in zip(moved["net"]["K"], fit["net"]["K"])) and moved["net"]["w"] == approx(ar.stack_init(seed=9)["w"])
    held = ar.stack_fit(X, y, epochs=3, X_val=X[:10], y_val=y[:10])
    assert held["val"].shape == (4,) and 0 <= held["best"] <= 3


# ── segmentation (16.03.01) ─────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import segmentation as sgm  # noqa: E402


def _sg_hand_net(skips=True):
    """The docstrings' net: widths (1, 1), every 3 × 3 bank the identity stencil, biases 0, U = 1, w = 1, b = 0."""
    eye = np.zeros((1, 1, 3, 3)); eye[0, 0, 1, 1] = 1
    eye2 = np.zeros((1, 2, 3, 3)); eye2[0, :, 1, 1] = 1
    lv = lambda K: [K.copy(), np.zeros(1), eye.copy(), np.zeros(1)]  # noqa: E731
    return {"enc": [lv(eye), lv(eye)], "up": [[np.ones((1, 2, 2, 1)), np.zeros(1)]], "dec": [lv(eye2)], "w": np.ones(1),
            "b": np.zeros(1), "skips": skips}


def test_segmentation_dice():
    T, D = np.zeros((3, 10)), np.zeros((3, 10))
    T[0, :4], D[0, 1:7] = 1, 1                                                      # truth 4, drawing 6, 3 in common
    D[2, 0] = 1                                                                     # patch 2 both empty; patch 3 truth empty, 1 drawn
    d = sgm.dice(T.reshape(3, 2, 5), D.reshape(3, 2, 5))
    assert d[0] == approx(0.6) and np.isnan(d[1]) and d[2] == 0
    assert sgm.dice(T[0].reshape(2, 5), D[0].reshape(2, 5)) == approx(0.6) and sgm.dice(T, D) == approx(2 * 3 / 11)


def test_segmentation_boundary_band():
    M = np.zeros((5, 5)); M[1:4, 1:4] = 1
    b = sgm.boundary_band(M)
    assert b.sum() == 20 and not b[2, 2] and (b & (M > 0)).sum() == 8 and not b[0, 0] and b[0, 2]
    assert sgm.boundary_band(np.stack([M, np.zeros((5, 5))])).sum() == 20


def test_segmentation_pixel_loss():
    L, g = sgm.pixel_loss(np.zeros(2), [1, 0])
    assert L == approx(0.693147, abs=1e-6) and g == approx([-0.25, 0.25])
    L, g = sgm.pixel_loss(np.zeros(2), [1, 0], pos_weight=3)
    assert L == approx(1.386294, abs=1e-6) and g == approx([-0.75, 0.25])
    L, g = sgm.pixel_loss(np.zeros(2), [1, 0], "dice")
    assert L == approx(1 / 3) and g == approx([-0.111111, 0.055556], abs=1e-6)
    z = np.random.default_rng(0).normal(size=6); y = np.array([1, 0, 0, 1, 0, 0])
    for kw in (dict(loss="bce", pos_weight=4.0), dict(loss="dice")):
        num = [(sgm.pixel_loss(z + 1e-6 * e, y, **kw)[0] - sgm.pixel_loss(z - 1e-6 * e, y, **kw)[0]) / 2e-6 for e in np.eye(6)]
        assert sgm.pixel_loss(z, y, **kw)[1] == approx(num, abs=1e-7)
    with pytest.raises(ValueError):
        sgm.pixel_loss(z, y, "hinge")


def test_segmentation_unet_init():
    net = sgm.unet_init((4, 8, 16))
    assert [sum(a.size for a in lv) for lv in net["enc"]] == [188, 880, 3488]
    assert [sum(a.size for a in lv) for lv in net["up"]] == [132, 520] and [sum(a.size for a in lv) for lv in net["dec"]] == [440, 1744]
    assert sum(a.size for a in sgm._flat(net)) == 7397
    a, b = sgm.unet_init((2, 3), skips=True, seed=5), sgm.unet_init((2, 3), skips=False, seed=5)
    assert all(np.array_equal(x, y) for x, y in zip(sgm._flat(a), sgm._flat(b))) and a["skips"] and not b["skips"]


def test_segmentation_unet_forward():
    X = [[[0, 1], [2, 3]]]
    assert sgm.unet_forward(_sg_hand_net(True), X)["z"][0] == approx(np.array([[3, 4], [5, 6.0]]))
    assert sgm.unet_forward(_sg_hand_net(False), X)["z"][0] == approx(np.full((2, 2), 3.0))
    assert sgm.unet_forward(sgm.unet_init((2, 3, 4)), np.zeros((3, 8, 8)))["p"].shape == (3, 8, 8)


def test_segmentation_unet_predict_proba():
    X = [[[0, 1], [2, 3]]] * 2
    p = sgm.unet_predict_proba(_sg_hand_net(True), X, batch=1)
    assert p.shape == (2, 2, 2) and p[0].ravel() == approx([0.952574, 0.982014, 0.993307, 0.997527], abs=1e-6)
    assert sgm.unet_predict_proba(_sg_hand_net(True), X, logit=True)[1] == approx(np.array([[3, 4], [5, 6.0]]))


def test_segmentation_unet_loss_grad():
    out = sgm.unet_loss_grad(_sg_hand_net(True), [[[0, 1], [2, 3]]], np.ones((1, 2, 2)))
    assert out["loss"] == approx(0.018982, abs=1e-6) and out["grads"]["b"][0] == approx(-0.018644, abs=1e-6)
    rng = np.random.default_rng(1)                                                  # both kinds, three losses, against numerical slopes
    X, M = rng.uniform(size=(3, 4, 4)), rng.uniform(size=(3, 4, 4)) > 0.6
    for skips, kw in itertools.product((True, False), (dict(loss="bce"), dict(loss="bce", pos_weight=5.0), dict(loss="dice"))):
        net = sgm.unet_init((2, 3), skips=skips, seed=3)
        for a in sgm._flat(net)[:-2]:
            if a.ndim == 1:
                a += 0.05
        params = sgm._flat(net)
        num = _numeric_grad(lambda: sgm.unet_loss_grad(net, X, M, **kw)["loss"], params)
        g = sgm._flat(sgm.unet_loss_grad(net, X, M, **kw)["grads"])
        assert all(np.allclose(a, b, atol=1e-7) for a, b in zip(g, num))


def test_segmentation_unet_fit():
    rng = np.random.default_rng(0)
    M = rng.uniform(size=(24, 4, 4)) < 0.3
    X = np.where(M, 0.7 + 0.3 * rng.uniform(size=M.shape), 0.3 * rng.uniform(size=M.shape))
    zero = sgm.unet_fit(X, M, widths=(2, 4), epochs=0)
    assert len(zero["loss"]) == 1 and zero["best"] == 0
    fit = sgm.unet_fit(X, M, widths=(2, 4), epochs=40, lr=0.02, batch=8)
    assert ((sgm.unet_predict_proba(fit["net"], X) > 0.5) == M).all() and fit["loss"][-1] < fit["loss"][0]
    held = sgm.unet_fit(X, M, widths=(2, 4), epochs=3, lr=0.02, batch=8, X_val=X[:6], M_val=M[:6])
    assert held["val"].shape == (4,) and 0 <= held["best"] <= 3


# ── simulation ──────────────────────────────────────────────────────────────────────────────────────────────────────
def test_simulation_queue_streams():
    base, busier = M.simulation.queue_streams(50, 0.5, 2.0, seed=7), M.simulation.queue_streams(50, 1.0, 2.0, seed=7)
    slower = M.simulation.queue_streams(50, 0.5, 4.0, seed=7)
    assert np.allclose(busier["arrival"], base["arrival"] / 2) and np.array_equal(busier["service"], base["service"])
    assert np.allclose(slower["service"], base["service"] * 2) and np.array_equal(slower["arrival"], base["arrival"])
    assert not np.allclose(M.simulation.queue_streams(50, 0.5, 2.0, seed=8)["service"], base["service"])
    big = M.simulation.queue_streams(100_000, 0.5, 2.0)
    assert np.diff(big["arrival"]).mean() == approx(2, rel=0.02) and big["service"].mean() == approx(2, rel=0.02)
    assert abs(np.corrcoef(np.diff(big["arrival"]), big["service"][1:])[0, 1]) < 0.02
    with pytest.raises(ValueError):
        M.simulation.queue_streams(5, 0, 1)


def test_simulation_queue_run():
    one, two = (M.simulation.queue_run([0, 1, 2], [3, 3, 3], c) for c in (1, 2))
    assert one["start"].tolist() == [0, 3, 6] and one["wait"].tolist() == [0, 2, 4]
    assert two["start"].tolist() == [0, 1, 3] and two["wait"].tolist() == [0, 0, 1] and two["server"].tolist() == [0, 1, 0]
    x = M.simulation.queue_streams(500, 0.9, 1.0)                                   # one clinician against Lindley's recursion
    w = [0.0]
    for gap, need in zip(np.diff(x["arrival"]), x["service"]):
        w.append(max(0.0, w[-1] + need - gap))
    assert np.allclose(M.simulation.queue_run(**x)["wait"], w)
    for bad in (([1, 0], [1, 1], 1), ([0, 1], [1], 1), ([0], [1], 0), ([0], [-1], 1)):
        with pytest.raises(ValueError):
            M.simulation.queue_run(*bad)


@pytest.mark.parametrize("rate, servers", [(0.5, 1), (0.7, 1), (1.4, 2), (2.1, 3)])
def test_simulation_queue_run_against_theory(rate, servers):
    waits = [M.simulation.queue_run(**M.simulation.queue_streams(22_000, rate, 1.0, seed=s), servers=servers)["wait"][2_000:] for s in range(12)]
    means = np.array([w.mean() for w in waits])
    theory = M.simulation.queue_theory(rate, 1.0, servers)
    assert abs(means.mean() - theory["mean_wait"]) < 4 * means.std(ddof=1) / math.sqrt(len(means))
    assert means.mean() == approx(theory["mean_wait"], rel=0.06)
    assert np.mean([(w > 0).mean() for w in waits]) == approx(theory["p_wait"], abs=0.02)


def test_simulation_queue_theory():
    one, two = M.simulation.queue_theory(0.5, 1), M.simulation.queue_theory(1, 1, 2)
    assert (one["utilisation"], one["p_wait"], one["mean_wait"], one["mean_time"], one["mean_queue"]) == approx((0.5, 0.5, 1, 2, 0.5))
    assert (two["utilisation"], two["p_wait"], two["mean_wait"]) == approx((0.5, 1 / 3, 1 / 3))
    with pytest.raises(ValueError):
        M.simulation.queue_theory(1, 1, 1)


def test_simulation_queue_balance():
    run = M.simulation.queue_run([0, 1, 2], [3, 3, 3])
    now = {k: int(v[0]) for k, v in M.simulation.queue_balance([0, 1, 2], run, 2.5).items()}
    assert now == {"arrived": 3, "waiting": 2, "in_treatment": 1, "departed": 0, "lost": 0}
    short = {k: v[:2] for k, v in run.items()}
    gone = M.simulation.queue_balance([0, 1, 2], short, 2.5)
    assert gone["waiting"][0] == 1 and gone["lost"][0] == 1
    blank = {k: np.where(np.arange(3) == 2, np.nan, v) for k, v in run.items()}
    assert M.simulation.queue_balance([0, 1, 2], blank, 2.5)["lost"][0] == 1
    twice = {k: np.append(v, v[2]) for k, v in run.items()}
    assert M.simulation.queue_balance([0, 1, 2], twice, 2.5)["lost"][0] == -1
    x = M.simulation.queue_streams(2_000, 2.5, 1.0)
    run = M.simulation.queue_run(**x, servers=3)
    all_day = M.simulation.queue_balance(x["arrival"], run, np.linspace(0, run["departure"].max(), 300))
    assert (all_day["lost"] == 0).all() and all_day["in_treatment"].max() == 3 and all_day["departed"][-1] == 2_000



def test_simulation_queue_rota():
    two = M.simulation.queue_rota([0, 1, 2], [3, 3, 3], [1, 1, 2], slot=1)
    assert two["start"].tolist() == [0, 2, 3] and two["wait"].tolist() == [0, 1, 1] and two["server"].tolist() == [0, 1, 0]
    assert two["departure"][1] == 5                                                 # finishes past the end of its shift
    assert M.simulation.queue_rota([0, 1, 2], [3, 3, 3], [1, 1, 1], slot=1)["start"].tolist() == [0, 3, 6]
    x = M.simulation.queue_streams(3_000, 2.5, 1.0, seed=3)                         # a constant rota is queue_run
    for c in (1, 3):
        a, b = M.simulation.queue_rota(x["arrival"], x["service"], [c] * 24, slot=0.5), M.simulation.queue_run(**x, servers=c)
        assert np.array_equal(a["start"], b["start"]) and np.array_equal(a["server"], b["server"])
    rota = [3] * 12 + [4] * 12                                                      # an extra clinician for half of each day
    more = M.simulation.queue_rota(x["arrival"], x["service"], rota, slot=0.25)
    assert (more["wait"] <= M.simulation.queue_run(**x, servers=3)["wait"] + 1e-9).all()
    hour = (more["start"] // 0.25).astype(int) % 24
    assert (hour[more["server"] == 3] >= 12).all() and (np.diff(more["start"]) >= 0).all()
    for bad in (([1, 0], [1, 1], [1]), ([0], [1], [0, 1]), ([-1], [1], [1]), ([0], [1], [])):
        with pytest.raises(ValueError):
            M.simulation.queue_rota(*bad)


def test_simulation_queue_forward():
    tiny = M.simulation.queue_forward([1.0], 1.0, 1, slot=1, days=1, cap=1)
    assert tiny["wait"][0, 0] == approx(0.5 - (1 - math.exp(-2)) / 4, abs=1e-4)
    for rate, c, wq in ((0.5, 1, 1.0), (1.0, 2, 1 / 3), (2.1, 3, M.simulation.queue_theory(2.1, 1.0, 3)["mean_wait"])):
        out = M.simulation.queue_forward([rate] * 4, 1.0, c, slot=1, days=60, cap=150)
        assert out["day_mean"][-1] == approx(wq, rel=1e-6) and out["tail"] < 1e-10
    rates = 4.5 * (1 + 0.4 * np.cos(2 * np.pi * (np.arange(24) - 16) / 24))       # load_ed_queue's clock
    out = M.simulation.queue_forward(rates, 30.0, 3, days=4)
    assert out["wait"][0, 0] < out["wait"][1, 0] and abs(out["day_mean"][3] - out["day_mean"][2]) < 0.01
    sw, cnt = np.zeros(24), np.zeros(24)                                            # day 0 against simulation from empty
    from datasets import load_ed_queue
    for s in range(400):
        log = load_ed_queue(n=200, seed=s)
        day0 = log[log.arrival_min < 1440]
        np.add.at(sw, day0.arrival_hour.values, day0.wait_min.values); np.add.at(cnt, day0.arrival_hour.values, 1)
    assert (sw.sum() / cnt.sum()) == approx(out["day_mean"][0], rel=0.08)
    with pytest.raises(ValueError):
        M.simulation.queue_forward([1.0], 1.0, 1, steps=3)


def test_simulation_replication_interval():
    one = M.simulation.replication_interval([1, 2, 3])
    assert (one["est"], one["se"], one["df"], one["half"]) == approx((2, 1 / math.sqrt(3), 2, 2.48413771))
    pair = M.simulation.replication_interval([3, 5, 4], [1, 2, 3], paired=True)
    assert (pair["est"], pair["half"], pair["lo"]) == approx((2, 2.48413771, 2 - 2.48413771))
    ind = M.simulation.replication_interval([3, 5, 4], [1, 2, 3])
    assert (ind["est"], ind["se"], ind["df"], ind["half"]) == approx((2, 0.81649658, 4, 2.26695794))
    w = M.statistics.welch_test([3, 5, 4.5, 7], [1, 2, 3])
    other = M.simulation.replication_interval([3, 5, 4.5, 7], [1, 2, 3])
    assert (other["lo"], other["hi"], other["df"]) == approx((w["lo"], w["hi"], w["df"]))
    with pytest.raises(ValueError):
        M.simulation.replication_interval([1])


def test_simulation_replications_needed():
    assert M.simulation.replications_needed(1, 1) == 7
    r = M.simulation.replications_needed(17.0, 2.5)
    from scipy.special import stdtrit
    assert stdtrit(r - 1, 0.975) * 17 / math.sqrt(r) <= 2.5 < stdtrit(r - 2, 0.975) * 17 / math.sqrt(r - 1)
    assert M.simulation.replications_needed(0, 1) == 2
    with pytest.raises(ValueError):
        M.simulation.replications_needed(1, 0)


def test_simulation_rate_posterior():
    p = M.simulation.rate_posterior(7, 2)
    assert (p["shape"], p["rate"], p["mean"], p["sd"]) == approx((7.5, 2, 3.75, 1.36930639))
    q = M.simulation.rate_posterior(0, 1, shape0=1)
    assert (q["lo"], q["hi"]) == approx((0.02531781, 3.68887945))
    draws = np.random.default_rng(0).gamma(p["shape"], 1 / p["rate"], 200_000)       # the interval holds 95% of draws
    assert ((draws >= p["lo"]) & (draws <= p["hi"])).mean() == approx(0.95, abs=0.003)
    with pytest.raises(ValueError):
        M.simulation.rate_posterior(3, 0)


def test_simulation_rate_predictive():
    assert M.simulation.rate_predictive([0, 1, 2], 1, 1, 1).tolist() == approx([0.5, 0.25, 0.125])
    assert float(M.simulation.rate_predictive(0, 1, 7.5, 2)) == approx(0.04778764)
    k = np.arange(2000)
    p = M.simulation.rate_predictive(k, 24, 8.5, 2.17)
    mean = 8.5 * 24 / 2.17
    assert p.sum() == approx(1, abs=1e-9) and (p * k).sum() == approx(mean)
    assert (p * (k - mean) ** 2).sum() == approx(mean + 8.5 * 24 ** 2 / 2.17 ** 2)       # chance plus rate uncertainty
    rng = np.random.default_rng(1)                                                     # draws pushed through Poisson counts
    sim_k = rng.poisson(rng.gamma(8.5, 1 / 2.17, 200_000) * 24)
    assert np.abs(np.bincount(sim_k, minlength=2000)[:2000] / 200_000 - p).max() < 0.002
    with pytest.raises(ValueError):
        M.simulation.rate_predictive(-1, 1, 1, 1)


def test_simulation_profile_arrivals():
    t = M.simulation.profile_arrivals([0.5, 1.5, 3, 4], [1, 2], slot=1)
    assert t.tolist() == approx([0.5, 1.25, 2, 3])
    assert M.simulation.profile_arrivals([0.5, 1.5, 3, 4], [1, 2], slot=1, until=2.5)[-1] == np.inf
    w = np.cumsum(np.random.default_rng(2).standard_exponential((3, 50)), 1)
    assert np.allclose(M.simulation.profile_arrivals(w, [2.0] * 5), w / 2 * 60)          # a constant rate is a rescaling
    from datasets import load_ed_queue  # the generator's own arrivals
    log, truth = load_ed_queue(n=300, seed=5, return_truth=True)
    door = np.random.default_rng(np.random.SeedSequence(5).spawn(2)[0])
    mine = M.simulation.profile_arrivals(np.cumsum(door.standard_exponential(300)), truth["arrivals_per_hour"])
    assert np.allclose(mine, log.arrival_min.values)
    with pytest.raises(ValueError):
        M.simulation.profile_arrivals([1.0], [1, 0])


def test_simulation_queue_run_many():
    r = M.simulation.queue_run_many([[0, 1, 2], [0, 1, np.inf]], [[3, 3, 3], [3, 3, 3]], 1)
    assert r["start"].tolist() == [[0, 3, 6], [0, 3, np.inf]] and r["wait"][0].tolist() == [0, 2, 4]
    assert np.isnan(r["wait"][1, 2]) and r["server"][1, 2] == -1
    two = M.simulation.queue_run_many([[0, 1, 2]], [[3, 3, 3]], 2)
    assert two["start"].tolist() == [[0, 1, 3]] and two["server"].tolist() == [[0, 1, 0]]
    rng = np.random.default_rng(3)                                                     # every row is queue_run on that row
    a = np.cumsum(rng.standard_exponential((6, 80)), 1) * 0.4
    a[2, 50:], a[5, 10:] = np.inf, np.inf
    s = rng.standard_exponential((6, 80))
    many = M.simulation.queue_run_many(a, s, 3)
    for row in range(6):
        k = np.isfinite(a[row])
        one = M.simulation.queue_run(a[row, k], s[row, k], 3)
        assert np.array_equal(one["start"], many["start"][row, k]) and np.array_equal(one["server"], many["server"][row, k])
    for bad in (([[1, 0]], [[1, 1]]), ([[0, np.inf, 1]], [[1, 1, 1]]), ([0, 1], [1, 1]), ([[0, 1]], [[1, -1]])):
        with pytest.raises(ValueError):
            M.simulation.queue_run_many(*bad)


def test_simulation_present_on_arrival():
    assert M.simulation.present_on_arrival([0, 1, 2], [3, 5, 7]).tolist() == [1, 2, 3]
    assert M.simulation.present_on_arrival([0, 1, 2], [1.5, 5, 7]).tolist() == [1, 2, 2]
    x = M.simulation.queue_streams(400, 2.5, 1.0, seed=4)                              # against queue_balance's head count
    run = M.simulation.queue_run(**x, servers=3)
    b = M.simulation.queue_balance(x["arrival"], run, x["arrival"])
    assert np.array_equal(M.simulation.present_on_arrival(x["arrival"], run["departure"]), b["waiting"] + b["in_treatment"])
    pad = M.simulation.present_on_arrival([[0, 1, np.inf]], [[3, 5, np.inf]])
    assert pad.tolist() == [[1, 2, 0]]
    with pytest.raises(ValueError):
        M.simulation.present_on_arrival([0, 1], [1])

# ── detection ───────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import detection as dtc  # noqa: E402


def _dt_zero_net():
    net = dtc.yolo_init((1,), [[2, 2]])
    for a in dtc._flat(net):
        a[...] = 0
    return net


def _dt_toy(n, seed):
    r = np.random.default_rng(seed)
    X, T = np.zeros((n, 16, 16)), []
    for s in range(n):
        x, y = r.integers(0, 13, 2)
        X[s, y:y + 4, x:x + 4] = 1
        T.append(np.array([[x, y, x + 4, y + 4]], float))
    return X, T


def test_detection_box_iou():
    J = dtc.box_iou([[0, 0, 2, 2]], [[1, 1, 3, 3], [0, 0, 2, 2], [5, 5, 6, 6]])
    assert J.shape == (1, 3) and J[0] == approx([1 / 7, 1, 0])


def test_detection_shape_iou():
    assert dtc.shape_iou([[2, 2]], [[4, 1], [2, 2]])[0] == approx([1 / 3, 1])
    assert dtc.shape_iou([[4, 8]], [[4, 4]])[0, 0] == approx(0.5)


def test_detection_kmeans_anchors():
    wh = [[1, 1], [1, 1], [4, 4], [4, 4]]
    assert dtc.kmeans_anchors(wh, 2).tolist() == [[1, 1], [4, 4]]
    assert dtc.kmeans_anchors(wh, 1).tolist() == [[2.5, 2.5]]


def test_detection_nms():
    B, S = [[0, 0, 4, 4], [1, 0, 5, 4], [10, 10, 12, 12]], [0.9, 0.8, 0.7]
    assert dtc.box_iou([B[0]], [B[1]])[0, 0] == approx(0.6)
    assert dtc.nms(B, S, 0.5).tolist() == [0, 2] and dtc.nms(B, S, 0.7).tolist() == [0, 1, 2]
    assert dtc.nms(B, [0.5, 0.5, 0.5], 0.5).tolist() == [0, 2]                      # a tie keeps the earlier box


def test_detection_assign():
    a = dtc.assign([np.array([[2, 2, 6, 10]])], [[4, 4], [4, 8]], 8, 2)
    assert np.argwhere(a["obj"]).tolist() == [[0, 0, 0, 1]] and a["g"][a["obj"]][0] == approx([0.5, 0.75, 0, 0])
    two = dtc.assign([np.array([[0, 0, 4, 4], [1, 1, 5, 5]]), np.zeros((0, 4))], [[4, 4]], 8, 2)
    assert two["lost"].tolist() == [False, True] and two["obj"].sum() == 1          # same cell, same prior: the second is lost


def test_detection_yolo_init():
    net = dtc.yolo_init((2,), [[8, 8]])
    assert sum(a.size for a in dtc._flat(net)) == 35 and net["stride"] == 2 and net["head"][1][0] == approx(-4.5951, abs=1e-4)
    assert sum(a.size for a in dtc._flat(dtc.yolo_init((8, 16, 32), [[1, 1], [2, 2], [3, 3]]))) == 6383
    one, three = dtc.yolo_init((4, 8), [[4, 4]]), dtc.yolo_init((4, 8), [[2, 2], [4, 4], [8, 8]])
    assert all(np.array_equal(a, b) for a, b in zip(dtc._flat(one)[:4], dtc._flat(three)[:4]))
    assert dtc.yolo_init((8, 16, 32), pools=2)["stride"] == 4


def test_detection_yolo_forward():
    f = dtc.yolo_forward(_dt_zero_net(), np.zeros((1, 4, 4)))
    assert f["t"].shape == (1, 2, 2, 1, 5) and f["scores"].ravel() == approx([0.5] * 4)
    assert f["boxes"][0, 0, 0, 0] == approx([0, 0, 2, 2]) and f["boxes"][0, 1, 1, 0] == approx([2, 2, 4, 4])
    assert dtc.yolo_forward(dtc.yolo_init((2, 3, 4), [[1, 1]] * 3, pools=2), np.zeros((2, 8, 8)))["t"].shape == (2, 2, 2, 3, 5)


def test_detection_yolo_loss_grad():
    out = dtc.yolo_loss_grad(_dt_zero_net(), np.zeros((1, 4, 4)), [np.array([[0, 0, 2, 2]])])
    assert out["loss"] == approx(4 * math.log(2)) and out["grads"][-1][0] == approx(1.0)
    rng = np.random.default_rng(0)                                                  # against numerical slopes, pooled and unpooled blocks
    X = rng.uniform(size=(3, 8, 8))
    T = [np.array([[1, 1, 4, 5], [4, 4, 7, 6]], float), np.zeros((0, 4)), np.array([[0, 2, 3, 4]], float)]
    for pools in (2, 1):
        net = dtc.yolo_init((2, 3), [[3, 3], [5, 2]], pools=pools, seed=1)
        for a in dtc._flat(net):
            a += rng.normal(0, 0.3, a.shape)
        params = dtc._flat(net)
        num = _numeric_grad(lambda: dtc.yolo_loss_grad(net, X, T, ignore=1.1, lam=2.0, grad=False)["loss"], params)
        g = dtc.yolo_loss_grad(net, X, T, ignore=1.1, lam=2.0)["grads"]
        assert all(np.allclose(a, b, atol=1e-6) for a, b in zip(g, num))


def test_detection_yolo_fit():
    X, T = _dt_toy(48, 0)
    Xn, Tn = _dt_toy(24, 1)
    zero = dtc.yolo_fit(X, T, (4, 8), [[4, 4]], epochs=0)
    assert len(zero["loss"]) == 1 and zero["best"] == 0
    fit = dtc.yolo_fit(X, T, (4, 8), [[4, 4]], epochs=40, batch=8, lr=0.01)
    assert dtc.average_precision(dtc.yolo_detect(fit["net"], Xn), Tn) > 0.9 and fit["loss"][-1] < fit["loss"][0]
    held = dtc.yolo_fit(X, T, (4, 8), [[4, 4]], epochs=3, batch=8, lr=0.01, X_val=Xn, truth_val=Tn)
    assert held["val"].shape == (4,) and 0 <= held["best"] <= 3


def test_detection_yolo_detect():
    d = dtc.yolo_detect(_dt_zero_net(), np.zeros((1, 4, 4)), 0.5)
    assert len(d) == 1 and d[0][0].shape == (4, 4) and d[0][1] == approx([0.5] * 4)
    assert dtc.yolo_detect(_dt_zero_net(), np.zeros((1, 4, 4)), 0.5, min_score=0.6)[0][0].shape == (0, 4)


def test_detection_match():
    dets = [(np.array([[0, 0, 2, 2], [0, 0, 2, 2], [5, 5, 6, 6]]), np.array([0.9, 0.8, 0.7]))]
    r = dtc.match(dets, [np.array([[0, 0, 2, 2]])])
    assert r["hit"].tolist() == [True, False, False] and r["truth"].tolist() == [0, -1, -1]
    assert r["tscore"].tolist() == [0.9] and r["iou"] == approx([1, 1, 0])


def test_detection_average_precision():
    T = [np.array([[0, 0, 2, 2]])]
    assert dtc.average_precision([(np.array([[0, 0, 2, 2], [0, 0, 2, 2], [5, 5, 6, 6]]), np.array([0.9, 0.8, 0.7]))], T) == approx(1.0)
    assert dtc.average_precision([(np.array([[5, 5, 6, 6], [0, 0, 2, 2]]), np.array([0.9, 0.8]))], T) == approx(0.5)
    d = [(np.array([[0, 0, 2, 2], [5, 5, 6, 6]]), np.array([0.9, 0.8])), (np.array([[0, 0, 2, 2]]), np.array([0.7]))]
    T2 = T * 2
    assert dtc.average_precision(d, T2) == approx(0.5 + 0.5 * 2 / 3)
    assert dtc.average_precision(d, T2, weights=[0, 1]) == approx(1.0)
    assert dtc.average_precision(d, T2, matched=dtc.match(d, T2)) == approx(0.5 + 0.5 * 2 / 3)


def test_detection_operating_point():
    d = [(np.array([[0, 0, 2, 2]]), np.array([0.8])), (np.array([[3, 3, 4, 4]]), np.array([0.6]))]
    T = [np.array([[0, 0, 2, 2]]), np.zeros((0, 4))]
    hi, lo = dtc.operating_point(d, T, 0.7), dtc.operating_point(d, T, 0.5)
    assert (hi["sens"], hi["fa_per_scan"], hi["scan_sens"], hi["scan_spec"]) == (1.0, 0.0, 1.0, 1.0)
    assert (lo["fa_per_scan"], lo["scan_spec"]) == (0.5, 0.0)
    unclaimed = dtc.operating_point([(np.array([[5, 5, 6, 6]]), np.array([0.9]))], [np.array([[0, 0, 2, 2]])], -np.inf)
    assert unclaimed["sens"] == 0.0 and unclaimed["found"] == 0


def test_detection_blob_boxes():
    X = np.zeros((1, 7, 7))
    X[0, 2:4, 3:5] = 1
    b, s = dtc.blob_boxes(X, 0.5, size=1)[0]
    assert b.tolist() == [[3, 2, 5, 4]] and s.tolist() == [1.0]


# ── recurrent (17.01.01) ────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import recurrent as rn  # noqa: E402


def _rn_hand(cell="rnn"):
    """The docstrings' one-unit networks over the alphabet "a": rnn W(a) = 1, U = 0.5; gated cells only W_g(a) = 1."""
    G = rn.BLOCKS[cell]
    W, U = np.zeros((2, G)), np.zeros((1, G))
    W[1, -1] = 1
    if cell == "rnn":
        U[0, 0] = 0.5
    return {"cell": cell, "read": "forward", "dirs": [{"W": W, "U": U, "b": np.zeros(G)}], "w": np.ones(1), "b": np.zeros(1)}


def test_recurrent_encode_chars():
    X, alphabet = rn.encode_chars(["ab", "b"])
    assert alphabet == "ab" and X.tolist() == [[1, 2], [0, 2]]
    with pytest.raises(ValueError):
        rn.encode_chars(["c"], alphabet)


def test_recurrent_reverse_notes():
    X = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [0, 0, 0, 9]])
    assert rn.reverse_notes(X).tolist() == [[0, 3, 2, 1], [7, 6, 5, 4], [0, 0, 0, 9]]
    assert (rn.reverse_notes(rn.reverse_notes(X)) == X).all()


def test_recurrent_rnn_init():
    size = lambda net: sum(a.size for a in rn._params(net))
    assert [size(rn.rnn_init(5, 3, c)) for c in ("rnn", "lstm", "lstm97", "gru")] == [34, 124, 94, 94]
    assert size(rn.rnn_init(5, 3, "rnn", "both")) == 67
    U = rn.rnn_init(5, 3, "rnn", scale=1.5)["dirs"][0]["U"]
    assert U.T @ U == approx(2.25 * np.eye(3)) and rn.rnn_init(5, 3, "lstm", keep_bias=2)["dirs"][0]["b"][:4].tolist() == [2, 2, 2, 0]


def test_recurrent_rnn_forward():
    f = rn.rnn_forward(_rn_hand(), [[1, 1, 1]])
    assert f["h"][0][0, :, 0] == approx([0.761594, 0.881130, 0.893811], abs=1e-6) and f["z"][0] == approx(0.893811, abs=1e-6)
    f = rn.rnn_forward(_rn_hand("lstm"), [[0, 1, 1]])                                     # padding first: the state waits at 0
    assert f["z"][0] == approx(0.258118, abs=1e-6) and f["gates"][0]["keep"][0, 1, 0] == approx(0.5)
    assert f["cache"][0][1][4][0, 0] == approx(0.380797, abs=1e-6) and f["cache"][0][2][4][0, 0] == approx(0.571196, abs=1e-6)
    assert rn.rnn_forward(_rn_hand("gru"), [[1, 1]])["h"][0][0, :, 0] == approx([0.380797, 0.571196], abs=1e-6)


def test_recurrent_rnn_predict_logit():
    assert rn.rnn_predict_logit(_rn_hand(), [[1, 1, 1]])[0] == approx(0.893811, abs=1e-6)
    assert rn.rnn_predict_logit(_rn_hand(), [[1, 1, 1]], prefixes=True)[0] == approx([0.761594, 0.881130, 0.893811], abs=1e-6)
    net, X = rn.rnn_init(4, 3, "gru", "both"), np.random.default_rng(0).integers(1, 5, (7, 6))
    assert rn.rnn_predict_logit(net, X, batch=3) == approx(rn.rnn_forward(net, X)["z"])
    with pytest.raises(ValueError):
        rn.rnn_predict_logit(net, X, prefixes=True)


def test_recurrent_rnn_loss_grad():
    out = rn.rnn_loss_grad(_rn_hand(), [[1, 1, 1]], [1])
    assert out["loss"] == approx(0.342947, abs=1e-5) and out["dw"][0] == approx(-0.259495, abs=1e-5)
    assert out["db"][0] == approx(-0.290324, abs=1e-5) and out["grads"][0]["W"][1, 0] == approx(-0.066283, abs=1e-5)
    rng = np.random.default_rng(1)
    X, y = rng.integers(1, 5, (4, 6)), np.array([1, 0, 1, 1])
    X[0, :2] = 0; X[1, :4] = 0                                                           # notes of different lengths
    for cell in rn.BLOCKS:                                                               # every cell, both ways, against numerical slopes
        net = rn.rnn_init(4, 3, cell, "both", seed=2)
        num = _numeric_grad(lambda: rn.rnn_loss_grad(net, X, y)["loss"], rn._params(net))
        g = rn.rnn_loss_grad(net, X, y)
        got = [G[k] for G in g["grads"] for k in ("W", "U", "b")] + [g["dw"], g["db"]]
        assert all(np.allclose(a, b, atol=1e-7) for a, b in zip(got, num)), cell


def test_recurrent_state_slopes():
    assert rn.state_slopes(_rn_hand(), [[1, 1, 1]])[0][0] == approx([0.011242, 0.100551, 1], abs=1e-5)
    s = rn.state_slopes(_rn_hand("lstm97"), [[0, 1, 1]])[0][0]                           # w = 1 on h; the c → c path is exactly 1
    assert np.isnan(s[0]) and s[2] == approx(1) and s[1] == approx(0.5 * (1 - np.tanh(0.761594) ** 2), abs=1e-6)


def test_recurrent_rnn_fit():
    rng = np.random.default_rng(0)
    X = rng.integers(1, 4, (600, 6))
    y = (X[:, 0] == 1).astype(int)
    zero = rn.rnn_fit(X[:400], y[:400], X[400:], y[400:], hidden=8, epochs=0)
    assert zero["best"] == 0 and len(zero["val"]) == 1
    for cell in rn.BLOCKS:
        fit = rn.rnn_fit(X[:400], y[:400], X[400:], y[400:], hidden=8, cell=cell, epochs=60, lr=0.01)
        assert fit["val"][fit["best"]] < 0.1, cell


def test_recurrent_snapshots():
    X = np.random.default_rng(0).integers(1, 4, (120, 6))
    y = (X[:, 0] == 1).astype(int)
    short, long = (rn.rnn_fit(X[:80], y[:80], X[80:], y[80:], hidden=4, epochs=e, lr=0.01, snapshots=(2,)) for e in (2, 4))
    assert all((a == b).all() for a, b in zip(rn._params(short["net"]), rn._params(long["at"][2])))
    assert (short["val"] == long["val"][:3]).all()


def test_recurrent_against_torch():
    torch = pytest.importorskip("torch")                                                 # the library's LSTM and RNN with our weights
    X = np.random.default_rng(3).integers(1, 5, (3, 7))
    for cell, order in (("rnn", [0]), ("lstm", [1, 0, 3, 2])):                           # torch stacks input, forget, candidate, output
        net = rn.rnn_init(4, 3, cell, seed=5)
        P, H = net["dirs"][0], 3
        lib = (torch.nn.RNN if cell == "rnn" else torch.nn.LSTM)(5, H, batch_first=True).double()
        cols = np.concatenate([np.arange(j * H, (j + 1) * H) for j in order])
        with torch.no_grad():
            lib.weight_ih_l0.copy_(torch.tensor(P["W"].T[cols])); lib.weight_hh_l0.copy_(torch.tensor(P["U"].T[cols]))
            lib.bias_ih_l0.copy_(torch.tensor(P["b"][cols])); lib.bias_hh_l0.zero_()
            h = lib(torch.eye(5, dtype=torch.float64)[torch.tensor(X)])[0].numpy()
        assert rn.rnn_forward(net, X)["h"][0] == approx(h, abs=1e-10)


# ── attention (17.02.01) ────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import attention as at  # noqa: E402


def _at_zero(score="additive"):
    net = at.attn_init(3, 2, score, k=3, seed=1)
    for P in net["dirs"]:
        for v in P.values():
            v[:] = 0
    return net


def test_attention_tokenise():
    assert at.tokenise("76yo has cough, fever.") == ["76yo", "has", "cough", ",", "fever", "."]


def test_attention_encode_words():
    X, vocab = at.encode_words(["b a", "b"])
    assert vocab == ["a", "b"] and X.tolist() == [[2, 1], [0, 2]]
    assert at.encode_words([["b"]], vocab)[0].tolist() == [[2]]
    with pytest.raises(ValueError):
        at.encode_words(["c"], vocab)


def test_attention_align():
    s, H, I = np.array([[1.0, 0.0]]), np.array([[[0.0, 1.0], [np.log(3), 0.0]]]), np.eye(2)
    out = at.align(s, H, "dot")
    assert out["e"][0] == approx([0, 1.098612], abs=1e-6) and out["alpha"][0] == approx([0.25, 0.75]) and out["c"][0] == approx([0.823959, 0.25], abs=1e-6)
    assert at.align(s, H, "general", {"M": 2 * I})["alpha"][0] == approx([0.1, 0.9])
    add = at.align(s, H, "additive", {"A": I, "B": I, "v": np.ones(2)})
    assert add["e"][0] == approx([1.523188, 0.970374], abs=1e-5) and add["alpha"][0] == approx([0.634798, 0.365202], abs=1e-5)
    assert at.align(s, H, "dot", mask=np.array([[True, False]]))["alpha"][0] == approx([1, 0])
    with pytest.raises(ValueError):
        at.align(s, H, "cosine")


def test_attention_attn_init():
    size = lambda net: sum(p.size for p in at._params(net))
    assert [size(at.attn_init(5, 2, sc, k=3)) for sc in ("additive", "general", "dot")] == [140, 129, 113]
    assert (at.attn_init(5, 2, "dot")["w"] == at.attn_init(5, 2, "additive")["w"]).all()


def test_attention_attn_forward():
    X = np.array([[0, 1, 2, 3], [2, 2, 1, 3]])
    out = at.attn_forward(_at_zero(), X)
    assert out["alpha"][0] == approx([0, 1 / 3, 1 / 3, 1 / 3]) and out["z"] == approx(0)
    net = at.attn_init(3, 2, "mean", seed=3)
    out = at.attn_forward(net, X)
    assert out["z"][0] == approx((out["H"][0, 1:] @ net["w"]).mean() + net["b"][0])
    alone = at.attn_forward(net, X[:1, 1:])                                              # padding changes nothing
    assert alone["z"][0] == approx(out["z"][0]) and alone["H"][0] == approx(out["H"][0, 1:])
    one = np.array([[0, 0, 1, 0], [1, 0, 0, 0]])                                         # shares handed in are the ones used
    assert at.attn_forward(net, X, one)["z"][0] == approx(out["H"][0, 2] @ net["w"] + net["b"][0])
    back = at.attn_forward(net, X[1:, ::-1])["H"][0]                                     # the backward half reads the reversed note
    swap = dict(net, dirs=net["dirs"][::-1])
    assert at.attn_forward(swap, X[1:])["H"][0][:, 2:] == approx(back[::-1, :2])


def test_attention_attn_predict():
    net, X = at.attn_init(4, 3, "general"), np.random.default_rng(0).integers(1, 5, (7, 6))
    z, a = at.attn_predict(net, X, batch=3)
    assert z == approx(at.attn_forward(net, X)["z"]) and a.sum(1) == approx(1)


def test_attention_attn_loss_grad():
    X, y = np.random.default_rng(1).integers(1, 5, (4, 6)), np.array([1, 0, 1, 1])
    X[0, :2] = 0; X[1, :4] = 0
    g = at.attn_loss_grad(_at_zero(), np.minimum(X, 3), y)
    assert g["loss"] == approx(np.log(2)) and g["grads"][-1][0] == approx(-0.25)
    for score in at.SCORES:                                                              # every slope against numerical slopes
        net = at.attn_init(4, 3, score, k=2, seed=2)
        num = _numeric_grad(lambda: at.attn_loss_grad(net, X, y)["loss"], at._params(net))
        got = at.attn_loss_grad(net, X, y)["grads"]
        assert len(got) == len(num) and all(np.allclose(a, b, atol=1e-7) for a, b in zip(got, num)), score


def test_attention_attn_fit():
    X = np.random.default_rng(0).integers(1, 8, (600, 6))
    y = (X == 1).any(1).astype(int)
    assert at.attn_fit(X[:400], y[:400], X[400:], y[400:], hidden=4, epochs=0)["best"] == 0
    for score in ("additive", "dot", "general"):
        fit = at.attn_fit(X[:400], y[:400], X[400:], y[400:], hidden=8, score=score, epochs=40, lr=0.01)
        assert fit["val"][fit["best"]] < 0.1, score


# ── selfattention (18.01.01) ────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import selfattention as sa  # noqa: E402


def _cue_notes(n, seed=0):
    """Six words from 1..8, one of them the cue 9; the label is the word after the cue; read out at a closing word, 10."""
    rng = np.random.default_rng(seed)
    X, c = rng.integers(1, 9, (n, 7)), rng.integers(0, 5, n)
    X[np.arange(n), c], X[:, 6] = 9, 10
    return X, np.full(n, 6), X[np.arange(n), c + 1] - 1


def test_selfattention_scaled_attention():
    q, K, V = 2 * np.array([[np.log(3), 0, 0, 0]]), np.eye(4)[:1].repeat(2, 0) * [[1], [0]], np.array([[10.0], [2.0]])
    out = sa.scaled_attention(q, K, V)
    assert out["alpha"][0] == approx([0.75, 0.25]) and out["out"][0, 0] == approx(8)
    raw = sa.scaled_attention(q, K, V, scale=False)
    assert raw["alpha"][0] == approx([0.9, 0.1]) and raw["out"][0, 0] == approx(9.2)
    assert sa.scaled_attention(q, K, V, mask=np.array([[False, True]]))["alpha"][0] == approx([0, 1])


def test_selfattention_sinusoid():
    P = sa.sinusoid(12, 4)
    assert P[0] == approx([0, 1, 0, 1]) and P[1] == approx([0.841471, 0.540302, 0.0099998, 0.99995], abs=1e-6)
    M = np.linalg.lstsq(P[:-3], P[3:], rcond=None)[0]                                     # an offset of 3 is one linear map
    assert P[:-3] @ M == approx(P[3:], abs=1e-9)
    with pytest.raises(ValueError):
        sa.sinusoid(3, 5)


def test_selfattention_encoder_init():
    size = lambda net: sum(v.size for v in net["p"].values())
    small = dict(hidden=2, heads=1, blocks=1, ffn=4, length=7)
    assert size(sa.encoder_init(5, 3, **small)) == 67 and size(sa.encoder_init(5, 3, position="learned", **small)) == 81
    a, b = sa.encoder_init(5, 3, position="none"), sa.encoder_init(5, 3, position="learned", scale=False)
    assert all((a["p"][k] == b["p"][k]).all() for k in a["p"])
    for bad in (dict(position="rotary"), dict(hidden=6, heads=4)):
        with pytest.raises(ValueError):
            sa.encoder_init(5, 3, **bad)


def test_selfattention_encoder_forward():
    X, read = np.array([[1, 2, 3, 4], [3, 1, 2, 4]]), np.array([3, 3])
    net = sa.encoder_init(5, 3, hidden=4, position="none")
    assert np.ptp(sa.encoder_forward(net, X, read)["z"], axis=0) == approx(0, abs=1e-12)   # same words, another order
    net = sa.encoder_init(5, 3, hidden=4)
    out = sa.encoder_forward(net, X, read)
    assert np.abs(np.diff(out["z"], axis=0)).max() > 1e-3 and out["alpha"][1].sum(-1) == approx(1)
    for pad in ([[0, 0, 1, 2, 3, 4]], [[1, 2, 3, 4, 0, 0]]):                               # padding at either end changes nothing
        r = np.array([int(np.argmax(np.array(pad[0]) == 4))])
        assert sa.encoder_forward(net, pad, r)["z"][0] == approx(out["z"][0])
    cut = np.zeros((2, 4, 4), bool); cut[:, 3, 1] = True
    assert all((a[:, :, 3, 1] == 0).all() for a in sa.encoder_forward(net, X, read, block=cut)["alpha"])
    for b in range(2):
        net["p"][f"A{b}"][:] = 0; net["p"][f"D{b}"][:] = 0
    net["position"] = "none"
    assert sa.encoder_forward(net, [[1, 4], [2, 4]], [1, 1])["z"][0] == approx(sa.encoder_forward(net, [[5, 4]], [1])["z"][0])


def test_selfattention_encoder_predict():
    net, (X, read, _) = sa.encoder_init(10, 8, hidden=4), _cue_notes(7)
    p = sa.encoder_predict(net, X, read, start=2, batch=3)
    assert p == approx(sa.encoder_forward(net, X, read, 2)["p"]) and p.sum(1) == approx(1)


def test_selfattention_encoder_loss_grad():
    X, read, y = np.array([[0, 1, 2, 5], [3, 2, 5, 0], [4, 4, 1, 5]]), np.array([3, 2, 3]), np.array([0, 2, 2])
    net = sa.encoder_init(5, 3, hidden=4)
    net["p"]["O"][:] = 0
    g = sa.encoder_loss_grad(net, X, read, y)
    assert g["loss"] == approx(np.log(3)) and g["grads"]["o"] == approx([0, 1 / 3, -1 / 3])
    for position, scale in (("sinusoidal", True), ("learned", False), ("none", True)):     # every slope against numerical slopes
        net = sa.encoder_init(5, 3, hidden=4, position=position, scale=scale, length=6, seed=2)
        names = list(net["p"])
        num = _numeric_grad(lambda: sa.encoder_loss_grad(net, X, read, y, 1)["loss"], [net["p"][k] for k in names])
        got = sa.encoder_loss_grad(net, X, read, y, 1)["grads"]
        assert all(np.allclose(got[k], b, atol=1e-6) for k, b in zip(names, num)), position


def test_selfattention_encoder_fit():
    (X, read, y), (Xv, rv, yv) = _cue_notes(4000), _cue_notes(400, 1)
    net = sa.encoder_init(10, 8, hidden=16, dtype=np.float32)
    assert sa.encoder_fit(net, X, read, y, Xv, rv, yv, epochs=0)["best"] == 0
    fit = sa.encoder_fit(net, X, read, y, Xv, rv, yv, epochs=20, lr=0.005)
    assert fit["val"][fit["best"]] < 0.1


# ── convseq ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _ones_tcn():
    net = cq.tcn_init(1, 1, 1, (1, 2), gate=False)
    net["p"] = {k: np.zeros_like(v) if k in ("a", "b0", "b1", "s", "o") else np.ones_like(v) for k, v in net["p"].items()}
    return net


PULSE = np.array([1.0, 0, 0, 0])[None, :, None]


def test_convseq_receptive_field():
    assert [cq.receptive_field(d) for d in ((1, 2, 4), (1, 1, 1))] == [8, 4] and cq.receptive_field((1, 2), 3) == 7


def test_convseq_causal_conv():
    X, W = np.array([1.0, 2, 3, 4])[None, :, None], np.array([1.0, 10])[:, None, None]
    assert cq.causal_conv(X, W)[0, :, 0] == approx([1, 12, 23, 34])
    assert cq.causal_conv(X, W, 0.0, 2)[0, :, 0] == approx([1, 2, 13, 24])


def test_convseq_tcn_init():
    count = lambda net: sum(v.size for v in net["p"].values())
    assert count(cq.tcn_init(1, 1, 2, (1, 2))) == 61 and count(cq.tcn_init(1, 1, 2, (1, 2), gate=False)) == 41
    assert count(cq.tcn_init(1, 1, 2, (1, 1))) == 61


def test_convseq_tcn_forward():
    assert cq.tcn_forward(_ones_tcn(), PULSE)[0, :, 0] == approx([3, 2, 2, 1])
    net, X = cq.tcn_init(2, 3, 4, (1, 2, 4), seed=1), np.random.default_rng(0).normal(size=(1, 20, 2))
    Z = X.copy(); Z[0, 9] += 1                                                           # moves steps 9 to 9 + R - 1 = 16, no others
    moved = np.abs(cq.tcn_forward(net, Z) - cq.tcn_forward(net, X)).max((0, 2)) > 0
    assert np.flatnonzero(moved).tolist() == list(range(9, 17))


def test_convseq_tcn_loss_grad():
    w = np.zeros((1, 4, 1)); w[0, -1] = 1
    g = cq.tcn_loss_grad(_ones_tcn(), PULSE, np.zeros((1, 4, 1)), w)
    assert g["loss"] == approx(1) and g["grads"]["o"][0] == approx(2) and g["grads"]["O"][0, 0] == approx(2)
    rng = np.random.default_rng(2)
    X, Y, w = rng.normal(size=(2, 9, 2)), rng.normal(size=(2, 9, 3)), rng.integers(0, 2, (2, 9, 3)).astype(float)
    for gate, k in ((True, 2), (False, 3)):                                              # against numerical slopes
        net = cq.tcn_init(2, 3, 3, (1, 2, 1), k, gate, seed=3); net["p"]["s"] += 0.3
        num = _numeric_grad(lambda: cq.tcn_loss_grad(net, X, Y, w)["loss"], list(net["p"].values()))
        got = cq.tcn_loss_grad(net, X, Y, w)["grads"]
        assert all(np.allclose(got[n], q, atol=1e-6) for n, q in zip(net["p"], num))


def test_convseq_tcn_input_slope():
    assert cq.tcn_input_slope(_ones_tcn(), PULSE + 1, 3, 0)[0, :, 0] == approx([1, 2, 2, 3])
    S = cq.tcn_input_slope(cq.tcn_init(2, 3, 4, (1, 2, 4), seed=1), np.random.default_rng(0).normal(size=(1, 20, 2)), 15, 1)
    assert np.flatnonzero(np.abs(S).max((0, 2))).tolist() == list(range(8, 16))


def test_convseq_tcn_last():
    assert cq.tcn_last(_ones_tcn(), PULSE)[0, 0] == approx(1)
    X = np.random.default_rng(0).normal(size=(5, 20, 2))
    for dil, k, gate in (((1, 2, 4), 2, True), ((1, 1, 1), 3, False), ((4, 1, 2), 2, True)):
        net = cq.tcn_init(2, 3, 4, dil, k, gate, seed=1)
        for T in (3, 8, 20):                                                             # windows shorter than, equal to and past the field
            assert np.allclose(cq.tcn_last(net, X[:, :T]), cq.tcn_forward(net, X[:, :T])[:, -1])


def test_convseq_tcn_stream():
    state, out = None, []
    for v in PULSE[0]:
        y, state = cq.tcn_stream(_ones_tcn(), v[None], state)
        out.append(y[0, 0])
    assert out == approx([3, 2, 2, 1]) and [len(r) for r in state["h"]] == [1, 2]
    net, X, state = cq.tcn_init(2, 3, 4, (1, 2, 4), 3, seed=1), np.random.default_rng(0).normal(size=(5, 40, 2)), None
    Y = cq.tcn_forward(net, X)
    for t in range(40):
        y, state = cq.tcn_stream(net, X[:, t], state)
        assert np.allclose(y, Y[:, t])


def test_convseq_dlinear_fit():
    X = np.random.default_rng(0).normal(size=(50, 6)); Y = np.c_[2 * X[:, -1] - X[:, -2], X.mean(1) + 1]
    for k in (3, 25):
        assert np.allclose(cq.dlinear_predict(cq.dlinear_fit(X, Y, kernel=k), X), Y)
    Yn = Y + np.random.default_rng(1).normal(size=Y.shape)                                 # same fit as one linear layer
    Z = np.c_[X, np.ones(50)]
    assert np.allclose(cq.dlinear_predict(cq.dlinear_fit(X, Yn), X), Z @ np.linalg.lstsq(Z, Yn, rcond=None)[0])
    bad, w = Y.copy(), np.ones_like(Y); bad[3, 0], w[3, 0] = 1e6, 0                         # weight 0 leaves a row out
    assert np.allclose(cq.dlinear_predict(cq.dlinear_fit(X, bad, w), X), Y)


def test_convseq_dlinear_predict():
    X = np.random.default_rng(0).normal(size=(20, 3))
    net = cq.dlinear_fit(X, (2 * X[:, 2] - X[:, 1])[:, None], kernel=3)
    assert cq.dlinear_predict(net, [[10, 20, 30]])[0, 0] == approx(40)


def test_convseq_transformer_init():
    assert sum(v.size for v in cq.transformer_init(1, 1, 3, 2)["p"].values()) == 59


def test_convseq_transformer_forward():
    net, X = cq.transformer_init(1, 2, 3, 2, 1), np.random.default_rng(0).normal(size=(4, 3, 1))
    net["p"]["A0"][:] = 0; net["p"]["D0"][:] = 0
    h = X[:, -1] @ net["p"]["E"] + net["p"]["P"][-1]
    s = np.sign(h[:, :1] - h[:, 1:]); u = (h - h.mean(1, keepdims=True)) / np.sqrt(h.var(1, keepdims=True) + 1e-5)
    assert np.allclose(cq.transformer_forward(net, X), u @ net["p"]["O"]) and np.allclose(u, np.c_[s, -s], atol=0.05)


def test_convseq_transformer_loss_grad():
    rng = np.random.default_rng(1)
    X, w = rng.normal(size=(3, 5, 2)), np.ones((3, 3))
    net = cq.transformer_init(2, 3, 5, 4, 2, 2, seed=2)
    zero = dict(net, p=dict(net["p"], O=net["p"]["O"] * 0))
    g = cq.transformer_loss_grad(zero, X, np.ones((3, 3)), w)
    assert g["loss"] == approx(1) and g["grads"]["o"] == approx([-2 / 3] * 3)
    Y, w = rng.normal(size=(3, 3)), np.array([[1.0, 0, 1], [1, 1, 1], [0, 1, 1]])
    num = _numeric_grad(lambda: cq.transformer_loss_grad(net, X, Y, w)["loss"], list(net["p"].values()))
    got = cq.transformer_loss_grad(net, X, Y, w)["grads"]
    assert all(np.allclose(got[n], q, atol=1e-6) for n, q in zip(net["p"], num))


def test_convseq_forecaster_fit():
    X = np.random.default_rng(0).normal(size=(120, 30, 1))
    Y, w = np.zeros_like(X), np.zeros_like(X); Y[:, 3:] = X[:, :-3]; w[:, 3:] = 1
    run = lambda dil, e: cq.forecaster_fit(cq.tcn_init(1, 1, 8, dil, gate=False), X[:100], Y[:100], w[:100], X[100:], Y[100:], w[100:], e, lr=0.01)
    none = run((1, 2), 0)
    assert none["best"] == 0 and len(none["val"]) == 1
    assert run((1, 2), 30)["val"].min() < 0.05 and run((1, 1), 30)["val"].min() > 0.8
    tf = cq.forecaster_fit(cq.transformer_init(1, 1, 4, 8), X[:100, :4], X[:100, 0], w[:100, 5], X[100:, :4], X[100:, 0], w[100:, 5], 60, lr=0.01)
    assert tf["val"].min() < 0.5 * tf["val"][0]


# ── continuous ──────────────────────────────────────────────────────────────────────────────────────────────────────
def test_continuous_solve_path():
    f = lambda y: -0.5 * y
    assert co.solve_path(f, [[10.0]], [0, 1], method="euler")[0, 1, 0] == approx(5.0)
    assert co.solve_path(f, [[10.0]], [0, 1])[0, 1, 0] == approx(6.0677083333, abs=1e-9)
    fine = co.solve_path(f, [[10.0]], [0, 1], steps=200)[0, 1, 0]
    assert fine == approx(10 * np.exp(-0.5), abs=1e-9)
    many = co.solve_path(lambda y: -np.array([[0.1], [0.2]]) * y, [[10.0], [10.0]], [[0, 1, 3], [0, 2, 3]], steps=50)
    assert many[:, 2, 0] == approx(10 * np.exp(-np.array([0.3, 0.6])), abs=1e-6)


def test_continuous_field_init():
    net = co.field_init(1, 2, 4)
    assert sum(v.size for v in net["blocks"][0].values()) == 21
    assert sum(v.size for P in co.field_init(1, 2, 4, blocks=2)["blocks"] for v in P.values()) == 42


def test_continuous_field_forward():
    net = co.field_init(1, 2, 4)
    net["blocks"][0]["W1"][:] = 0; net["blocks"][0]["b2"][:] = -1
    assert co.field_forward(net, [[3.0], [7.0]], [[1.0, 2], [3, 4]]).ravel() == approx([-1.0, -1.0])


def test_continuous_ode_solve():
    net = co.field_init(1, 1, 4)
    net["blocks"][0]["W1"][:] = 0; net["blocks"][0]["b2"][:] = -1
    for m in ("euler", "rk4"):
        assert co.ode_solve(net, [[10.0]], [[0.0]], [0, 2, 5], method=m)[0, :, 0] == approx([10, 8, 5])
    net2 = co.field_init(1, 1, 3, blocks=2, seed=3)                                        # block s at substep s
    y = co.ode_solve(net2, [[0.5]], [[1.0]], [0, 1, 2], method="euler")[0, :, 0]
    f = lambda v, b: co.field_forward(net2, [[v]], [[1.0]], b)[0, 0]
    assert y == approx([0.5, 0.5 + f(0.5, 0), 0.5 + f(0.5, 0) + f(0.5 + f(0.5, 0), 1)])


def test_continuous_ode_loss():
    net = co.field_init(1, 1, 4)
    net["blocks"][0]["W1"][:] = 0; net["blocks"][0]["b2"][:] = -1
    Y = np.array([[[0.0], [-3.0]]]); w = np.array([[[0.0], [1.0]]])
    assert co.ode_loss(net, [[0.0]], [[0.0]], [0, 2], Y, w) == approx(1.0)


def test_continuous_ode_loss_grad():
    net = co.field_init(1, 1, 4)
    net["blocks"][0]["W1"][:] = 0; net["blocks"][0]["b2"][:] = -1
    Y, w = np.array([[[0.0], [-3.0]]]), np.array([[[0.0], [1.0]]])
    g = co.ode_loss_grad(net, [[0.0]], [[0.0]], [0, 2], Y, w)
    assert g["loss"] == approx(1.0) and g["grads"][0]["b2"] == approx([4.0]) and g["grads"][0]["W2"].ravel() == approx([0.0] * 4)
    rng = np.random.default_rng(0)                                                          # against finite differences
    net = co.field_init(1, 2, 5, blocks=2, seed=1)
    y0, u = rng.normal(size=(4, 1)), rng.normal(size=(4, 2))
    ts = np.cumsum(rng.uniform(0.5, 2, (4, 4)), 1) - 1.0
    Y, w = rng.normal(size=(4, 4, 1)), np.array([[[0.0], [1], [1], [1]]] * 4)
    for m, st in (("euler", 2), ("rk4", 2)):
        num = _numeric_grad(lambda: co.ode_loss(net, y0, u, ts, Y, w, st, m), co._params(net))
        got = [G[k] for G in co.ode_loss_grad(net, y0, u, ts, Y, w, st, m)["grads"] for k in co.KEYS]
        assert all(a == approx(b, abs=1e-6) for a, b in zip(got, num))


def test_continuous_adjoint_grad():
    net = co.field_init(1, 1, 4)
    net["blocks"][0]["W1"][:] = 0; net["blocks"][0]["b2"][:] = -1
    Y, w = np.array([[[0.0], [-3.0]]]), np.array([[[0.0], [1.0]]])
    a = co.adjoint_grad(net, [[0.0]], [[0.0]], [0, 2], Y, w)
    assert a["loss"] == approx(1.0) and a["grads"][0]["b2"] == approx([4.0])
    rng = np.random.default_rng(0)                                                          # near back-propagation's answer
    net = co.field_init(1, 2, 5, seed=1)
    y0, u = rng.normal(size=(6, 1)), rng.normal(size=(6, 2))
    ts = np.cumsum(rng.uniform(0.3, 1.0, (6, 3)), 1) - 0.3
    Y, w = rng.normal(size=(6, 3, 1)), np.array([[[0.0], [1], [1]]] * 6)
    exact = co.ode_loss_grad(net, y0, u, ts, Y, w, 40, "rk4")["grads"][0]
    close = co.adjoint_grad(net, y0, u, ts, Y, w, 40, "rk4")["grads"][0]
    coarse = co.adjoint_grad(net, y0, u, ts, Y, w, 2, "rk4")["grads"][0]
    scale = max(abs(exact[k]).max() for k in co.KEYS)
    assert max(abs(close[k] - exact[k]).max() for k in co.KEYS) < 1e-6 * scale
    assert max(abs(coarse[k] - exact[k]).max() for k in co.KEYS) < 1e-3 * scale


def test_continuous_ode_fit():
    rng = np.random.default_rng(0)
    u = rng.uniform(0.5, 1.5, (60, 1))
    y0 = rng.uniform(5, 15, (60, 1))
    ts = np.broadcast_to(np.array([0.0, 1, 2, 4, 8]), (60, 5))
    Y = (y0 * np.exp(-0.3 * u * ts))[:, :, None]
    w = np.ones_like(Y); w[:, 0] = 0
    net = co.field_init(1, 1, 8, seed=2)
    fit = co.ode_fit(net, (y0[:40], u[:40], ts[:40], Y[:40], w[:40]), (y0[40:], u[40:], ts[40:], Y[40:], w[40:]),
                     epochs=60, batch=20, lr=0.05, steps=2)
    assert fit["val"][-1] < 0.01 * fit["val"][0] and 0 < fit["best"] <= 60


# ── convnext (16.03.03) ─────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import convnext as cx  # noqa: E402


def _cx_hand_net():
    """The docstrings' net: width 1, stem ('conv', 1) K = 1, c = 0; block dw3 (centre 1, c = −0.5) · relu; w = 1, b = −1."""
    net = cx.cnx_init(("conv", 1), (("dw", 3), ("relu",)), blocks=1, width=1)
    net["S"]["K"][:] = 1.0
    net["P"][0][0]["K"][:] = 0.0
    net["P"][0][0]["K"][0, 1, 1] = 1.0
    net["P"][0][0]["c"][:] = -0.5
    net["w"][:], net["b"][:] = 1.0, -1.0
    return net


def test_convnext_gelu():
    assert cx.gelu([0, 1, -1, 3]) == approx([0, 0.841345, -0.158655, 2.995950], abs=1e-6)
    x = np.linspace(-3, 3, 13)
    assert cx._gelu_slope(x) == approx((cx.gelu(x + 1e-6) - cx.gelu(x - 1e-6)) / 2e-6, abs=1e-6)


def test_convnext_layer_norm():
    assert cx.layer_norm([1.0, 2, 3]) == approx([-1.224744, 0, 1.224744], abs=1e-5)
    assert cx.layer_norm([1.0, 2, 3], g=2, b=1) == approx([-1.449489, 1, 3.449489], abs=1e-5)
    assert cx.layer_norm([10.0, 20, 30]) == approx(cx.layer_norm([1.0, 2, 3]), abs=1e-6)


def test_convnext_depthwise_same():
    out = cx.depthwise_same(np.ones((1, 3, 3)), np.full((1, 3, 3), 1 / 9))[0, 0]
    assert out == approx(np.array([[4, 6, 4], [6, 9, 6], [4, 6, 4]]) / 9)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2, 2, 5, 6))
    K = np.zeros((2, 3, 3)); K[0, 1, 1], K[1, 1, 1] = 1, 2
    out = cx.depthwise_same(X, K)
    assert out[:, 0] == approx(X[:, 0]) and out[:, 1] == approx(2 * X[:, 1])
    K, c = rng.normal(size=(2, 5, 5)), np.array([0.5, -1.0])
    full = np.zeros((2, 2, 5, 5)); full[0, 0], full[1, 1] = K[0], K[1]                      # a full bank, zero off the diagonal
    assert cx.depthwise_same(X, K, c) == approx(ar.conv_same(X, full, c))
    with pytest.raises(ValueError):
        cx.depthwise_same(X, K[:, :4, :4])


def test_convnext_patchify():
    out = cx.patchify(np.arange(16.0).reshape(1, 4, 4), np.ones((1, 2, 2)))[0, 0]
    assert out == approx(np.array([[10, 18], [42, 50]]))
    with pytest.raises(ValueError):
        cx.patchify(np.zeros((1, 5, 4)), np.ones((1, 2, 2)))


def test_convnext_cnx_init():
    net = cx.cnx_init(("patch", 2), cx.CONVNEXT_BLOCK, blocks=1, width=8)
    assert sum(a.size for a in cx._flat(net)) == 1017
    res = cx.cnx_init(("conv", 3), cx.RESNET_BLOCK, blocks=1, width=4)
    assert sum(a.size for a in cx._flat(res)) == 341
    with pytest.raises(ValueError):
        cx.cnx_init(("conv", 3), (("pw", 2),), blocks=1, width=4)


def test_convnext_cnx_forward():
    f = cx.cnx_forward(_cx_hand_net(), [[[0, 1], [1, 1]]])
    assert f["h"][0, :, :, 0] == approx(np.array([[0, 1.5], [1.5, 1.5]])) and f["g"][0, 0] == approx(1.125)
    assert f["z"][0] == approx(0.125) and f["p"][0] == approx(0.531209, abs=1e-6)


def test_convnext_cnx_predict_proba():
    p = cx.cnx_predict_proba(_cx_hand_net(), [[[0, 1], [1, 1]]] * 3, batch=2)
    assert p == approx([0.531209] * 3, abs=1e-6) and cx.cnx_predict_proba(_cx_hand_net(), [[[0, 1], [1, 1]]], logit=True) == approx([0.125])


def test_convnext_cnx_loss_grad():
    out = cx.cnx_loss_grad(_cx_hand_net(), [[[0, 1], [1, 1]]], [1])
    assert out["loss"] == approx(0.632599, abs=1e-6) and out["grads"]["w"][0] == approx(-0.527389, abs=1e-6)
    assert out["grads"]["b"][0] == approx(-0.468791, abs=1e-6)
    rng = np.random.default_rng(1)                                                        # every layer kind, against numerical slopes
    X, y = rng.uniform(size=(3, 4, 4)), np.array([1, 0, 1])
    for stem, block in ((("conv", 3), cx.RESNET_BLOCK), (("patch", 2), cx.CONVNEXT_BLOCK), (("patch", 2), (("dw", 3), ("pw", 2), ("relu",), ("pw", 1))),
                        (("conv", 3), (("ln",), ("conv", 3), ("gelu",)))):
        net = cx.cnx_init(stem, block, blocks=2, width=3, seed=3)
        for d in [net["S"]] + [L for layers in net["P"] for L in layers]:
            for key in d:
                d[key] += rng.normal(0, 0.05, d[key].shape)
        num = _numeric_grad(lambda: cx.cnx_loss_grad(net, X, y)["loss"], cx._flat(net))
        got = cx._flat(cx.cnx_loss_grad(net, X, y)["grads"])
        assert all(np.allclose(a, b, atol=1e-6) for a, b in zip(got, num)), (stem, block)


def test_convnext_cnx_fit():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 20)
    X = rng.uniform(0, 0.2, (40, 6, 6))
    X[y == 1, 2, 2] += 1                                                                  # a lesion is a bright pixel
    zero = cx.cnx_fit(X, y, epochs=0)
    assert len(zero["loss"]) == 1 and zero["best"] == 0
    fit = cx.cnx_fit(X, y, stem=("patch", 2), block=cx.CONVNEXT_BLOCK, blocks=1, width=4, epochs=40, lr=0.02)
    assert ((cx.cnx_predict_proba(fit["net"], X) > 0.5) == y).all() and fit["loss"][-1] < fit["loss"][0]
    held = cx.cnx_fit(X, y, epochs=3, X_val=X[:10], y_val=y[:10])
    assert held["val"].shape == (4,) and 0 <= held["best"] <= 3
    quiet = cx.cnx_fit(X, y, epochs=3, X_val=X[:10], y_val=y[:10], train_loss=False)
    assert np.isnan(quiet["loss"][1:3]).all() and quiet["loss"][[0, 3]] == approx(held["loss"][[0, 3]]) and quiet["best"] == held["best"]
    assert all(np.array_equal(a, b) for a, b in zip(cx._flat(quiet["net"]), cx._flat(held["net"])))


def test_convnext_cnx_cost():
    c = cx.cnx_cost(cx.cnx_init(("patch", 2), cx.CONVNEXT_BLOCK, blocks=1, width=8), 16)
    assert c["weights"] == 1017 and c["madds"] == 59912 and [m for _, m in c["layers"]] == [2048, 25088, 16384, 16384, 8]
    c = cx.cnx_cost(cx.cnx_init(("conv", 3), cx.RESNET_BLOCK, blocks=1, width=4), 16)
    assert c["weights"] == 341 and c["madds"] == 82948


# ── evolution (28.07.01) ───────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import evolution as evo  # noqa: E402


def test_evolution_tournament():
    assert evo.tournament([-4, -2, -8, -6], [[0, 1], [2, 3]]).tolist() == [1, 3]


def test_evolution_crossover():
    assert evo.crossover([1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]).tolist() == [1, 1, 1, 0]


def test_evolution_flip():
    assert evo.flip([1, 1, 1, 0], [0, 0, 0, 1]).tolist() == [1, 1, 1, 1]


def test_evolution_diversity():
    assert evo.diversity([[1, 1], [1, 0], [0, 0]]) == approx(2 / 3) and evo.diversity([[1, 0]] * 4) == 0


def test_evolution_genetic_algorithm():
    ones = lambda P: P.sum((1, 2))
    still = evo.genetic_algorithm(ones, [[[0, 0]], [[1, 1]]], 5, 0.0, cross=False)
    assert still["best_fitness"] == 2 and still["evals"] == 7
    init = np.random.default_rng(0).integers(0, 2, (30, 4, 5))
    seen = []
    r = evo.genetic_algorithm(lambda P: (seen.append(len(P)), ones(P))[1], init, 60, 1 / 20, seed=1)
    assert sum(seen) == r["evals"] and (np.diff(r["best_h"]) >= 0).all() and r["best_fitness"] == 20 == r["best"].sum()


def test_evolution_hill_climb():
    r = evo.hill_climb(lambda P: P.sum(1), [[0]], 3, 1.0)
    assert r["best_h"][:, 0].tolist() == [0, 1, 1, 1] and r["evals"] == 4
    r = evo.hill_climb(lambda P: P.sum(1), np.zeros((3, 8), int), 400, 1 / 8)
    assert r["best_fitness"].tolist() == [8, 8, 8]


def test_evolution_cma_settings():
    s = evo.cma_settings(2)
    assert (s["lam"], s["mu"]) == (6, 3) and s["w"] == approx([0.637043, 0.284570, 0.078387], abs=1e-6)
    assert s["mueff"] == approx(2.028611, abs=1e-6) and 0 < s["c1"] + s["cmu"] < 1


def test_evolution_cma_es():
    f = lambda X: (X ** 2 * [1, 100]).sum(1)
    Z = np.random.default_rng(5).normal(size=(6, 2)) * 0.5
    order = np.argsort(f(Z))[:3]
    one = evo.cma_es(f, [0, 0], 0.5, 6, seed=5)
    assert one["evals"] == 6 and one["mean"] == approx(evo.cma_settings(2)["w"] @ Z[order])
    r = evo.cma_es(f, [1, 1], 0.5, 5000, 1e-12, seed=0)
    assert r["hit"] and f(r["x"][None])[0] == approx(r["fun"]) and r["evals"] < 1500
    flat = evo.cma_es(f, [1, 1], 0.5, 600, seed=0, adapt=False)
    assert (flat["C"] == np.eye(2)).all() and r["C"][0, 0] > 10 * r["C"][1, 1]


def test_evolution_neat_genome():
    assert len(evo.neat_genome(2)["conns"]) == 3 and len(evo.neat_genome(2, 1)["conns"]) == 7


def test_evolution_neat_forward():
    g = evo.neat_genome(2, 0, [1, -1, 0])
    assert evo.neat_forward(g, [[0.2, 0.2], [1, 0]]) == approx([0.5, 0.992608], abs=1e-6)


def test_evolution_neat_add_node():
    g = evo.neat_genome(2, 0, [0.7, 0, 0])
    book = dict(wires={(0, 3): 0, (1, 3): 1, (2, 3): 2}, splits={}, given=0)
    s = evo.neat_add_node(g, 0, book)
    assert s["conns"][0] == [0, 3, 0.7, False] and s["conns"][3] == [0, 4, 1.0, True] and s["conns"][4] == [4, 3, 0.7, True]
    inner = 1 / (1 + math.exp(-4.9 * 0.3))
    assert evo.neat_forward(s, [[0.3, 9]])[0] == approx(1 / (1 + math.exp(-4.9 * 0.7 * inner)))
    assert g["conns"][0][3] and evo.neat_add_node(g, 0, book)["conns"].keys() == s["conns"].keys()


def test_evolution_neat_add_connection():
    book = dict(wires={(0, 3): 0, (1, 3): 1, (2, 3): 2}, splits={}, given=0)
    s = evo.neat_add_node(evo.neat_genome(2, 0, [0.7, 0, 0]), 0, book)
    a = evo.neat_add_connection(s, 1, 4, 0.5, book)
    assert a["conns"][5] == [1, 4, 0.5, True]
    assert evo.neat_add_connection(s, 4, 0, 1, book) is s and evo.neat_add_connection(s, 1, 3, 1, book) is s
    t = evo.neat_add_node(a, 5, book)                                          # 1→5→4
    assert evo.neat_add_connection(t, 4, 5, 1, book) is t


GENOME_A = dict(n_in=2, conns={0: [0, 3, 1.0, True], 1: [1, 3, 1.0, True], 2: [2, 3, 1.0, True], 5: [0, 4, 1.0, True]})
GENOME_B = dict(n_in=2, conns={0: [0, 3, 1.0, True], 1: [1, 3, 2.0, True], 2: [2, 3, 3.0, True], 7: [1, 5, 1.0, True]})


def test_evolution_neat_distance():
    assert evo.neat_distance(GENOME_A, GENOME_B) == approx(2.4) and evo.neat_distance(GENOME_A, GENOME_A) == 0


def test_evolution_neat_crossover():
    c = evo.neat_crossover(GENOME_A, GENOME_B, np.random.default_rng(0))
    assert sorted(c["conns"]) == [0, 1, 2, 5] and c["conns"][1][2] in (1.0, 2.0) and c["conns"][5][2] == 1.0


def test_evolution_neat_evolve():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1.0]])
    y = np.array([0, 1, 1, 0])
    fit = lambda q: 1 - np.mean((evo.neat_forward(q, X) - y) ** 2)
    r0 = evo.neat_evolve(fit, 2, pop=20, generations=0)
    assert r0["evals"] == 20 and fit(r0["best"]) == approx(r0["best_fitness"])
    flat = evo.neat_evolve(fit, 2, pop=40, generations=20, grow=False)
    assert flat["hidden_h"].max() == 0 and flat["best_fitness"] <= 0.76
    r = evo.neat_evolve(fit, 2, pop=100, generations=100, p_node=0.1, p_wire=0.2, seed=1)
    assert ((evo.neat_forward(r["best"], X) > 0.5) == y).all() and r["hidden_h"][-1] >= 1
    assert (np.diff(r["best_h"]) >= 0).all() and r["evals"] == 10100


# ── gnn ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import gnn  # noqa: E402


def _links(n, pairs):
    A = np.zeros((n, n))
    for i, j in pairs:
        A[i, j] = A[j, i] = 1
    return A


GNN_PATH = _links(3, [(0, 1), (1, 2)])
GNN_PAIR = _links(6, [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)])


def test_gnn_mixing():
    P = gnn.mixing(GNN_PATH, "gcn").toarray()
    assert P[0, 1] == approx(1 / math.sqrt(6)) and P[1, 1] == approx(1 / 3)
    assert gnn.mixing(GNN_PATH, "sage").toarray()[1] == approx([0.5, 0, 0.5])
    assert gnn.mixing(GNN_PATH, "gin").toarray()[1] == approx([1, 0, 1]) and gnn.mixing(GNN_PATH, "gat").toarray()[1] == approx([1, 1, 1])


def test_gnn_gnn_init():
    count = lambda kind, h=1: sum(a.size for p in gnn.gnn_init([3, 4, 2], kind, h) for a in p.values())
    assert [count("gcn"), count("sage"), count("gin"), count("gat", 2)] == [26, 46, 52, 38]


def test_gnn_gnn_forward():
    x, one, no = np.array([[1.0], [0], [0]]), np.ones((1, 1)), np.zeros(1)
    run = lambda kind, **k: gnn.gnn_forward(GNN_PATH, x, [dict(W=one, b=no, **k)], kind)["out"].ravel()
    assert run("gcn") == approx([0.5, 1 / math.sqrt(6), 0]) and run("sage", V=one) == approx([1, 0.5, 0])
    assert run("gat", l=np.zeros((1, 1)), r=np.zeros((1, 1))) == approx([0.5, 1 / 3, 0])
    assert run("gin", V=one, c=no) == approx([1, 1, 0])
    order = np.array([3, 0, 5, 1, 4, 2])                                         # renumbering the units renumbers the rows
    X = np.random.default_rng(0).normal(size=(6, 3))
    for kind in gnn.KINDS:
        p = gnn.gnn_init([3, 4, 2], kind)
        assert gnn.gnn_forward(GNN_PAIR[np.ix_(order, order)], X[order], p, kind)["out"] == approx(gnn.gnn_forward(GNN_PAIR, X, p, kind)["out"][order])


def test_gnn_gnn_loss_grad():
    r = gnn.gnn_loss_grad(np.zeros((1, 1)), [[1.0]], [0], [0], [dict(W=np.zeros((1, 2)), b=np.zeros(2))])
    assert r["loss"] == approx(math.log(2)) and r["grads"][0]["W"] == approx(np.array([[-0.5, 0.5]]))
    rng = np.random.default_rng(1)
    y, train = np.array([0, 0, 0, 1, 1, 1]), np.array([0, 2, 4])
    for kind, X, extra in [(k, X, {}) for k in gnn.KINDS for X in (None, rng.normal(size=(6, 3)))] + [
            ("gcn", rng.normal(size=(6, 3)), dict(residual=True, mix=[True, False, True]))]:
        params = gnn.gnn_init([6 if X is None else 3, 4, 4, 2], kind, 2 if kind == "gat" else 1, seed=3)
        for p in params:
            for a in p.values():
                a += rng.normal(0, 0.2, a.shape)
        f = lambda: gnn.gnn_loss_grad(GNN_PAIR, X, y, train, params, kind, l2=0.1, **extra)
        g = f()["grads"]
        for p, q in zip(params, g):
            assert p.keys() == q.keys()
            for name, a in p.items():
                i = tuple(rng.integers(s) for s in a.shape)
                old = a[i]
                a[i] = old + 1e-5
                up = f()["loss"]
                a[i] = old - 1e-5
                down = f()["loss"]
                a[i] = old
                assert q[name][i] == approx((up - down) / 2e-5, abs=1e-6), (kind, name)


def test_gnn_gnn_fit():
    y = np.array([0, 0, 0, 1, 1, 1])
    for kind in gnn.KINDS:
        right = gnn.gnn_fit(GNN_PAIR, y, [0, 1, 4, 5], kind=kind, starts=5)["pred"] == y
        assert right[[0, 1, 4, 5]].all() and (right.all() or kind in ("gat", "gin")), kind
    r = gnn.gnn_fit(GNN_PAIR, y, [0, 5], epochs=0)
    assert r["epoch"] == 0 and (r["params"][0]["W"] == gnn.gnn_init([6, 16, 2])[0]["W"]).all()
    v = gnn.gnn_fit(GNN_PAIR, y, [0, 5], [1, 4])
    assert v["epoch"] == v["val_loss"].argmin() and v["val_loss"].min() < v["val_loss"][0]
    assert (gnn.gnn_fit(GNN_PAIR, y, [0, 5], kind="gat", attention=False)["params"][0]["l"] == 0).all()


def test_gnn_wl_colours():
    c = gnn.wl_colours(_links(4, [(0, 1), (1, 2), (2, 3)]))
    assert c.tolist() == [[0, 0, 0, 0], [0, 1, 1, 0]]
    tri_ring = _links(12, [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)] + [(6 + i, 6 + (i + 1) % 6) for i in range(6)])
    assert (gnn.wl_colours(tri_ring, rounds=5) == 0).all() and gnn.wl_colours(tri_ring).shape == (1, 12)


def test_gnn_spread():
    A, H = _links(2, [(0, 1)]), np.array([1.0, 0])
    assert gnn.spread(A, H) == approx(1 / math.sqrt(2)) and gnn.spread(A, gnn.mixing(A) @ H) == approx(0, abs=1e-12)


def test_gnn_spread_labels():
    F = gnn.spread_labels(_links(4, [(0, 1), (1, 2), (2, 3)]), [0, 0, 1, 1], [0, 3])
    assert F[1] == approx([2 / 3, 1 / 3]) and F[2] == approx([1 / 3, 2 / 3])


# ── dqn ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import dqn  # noqa: E402

DQN_UNIT = dqn.bed_model()
DQN_ONE = dqn.bed_model(high=1, ward=0, stay=(1.0, 1.0), swing=0.0)      # one bed, always empty again within the hour
DQN_AWAY = np.full(3240, 2)


def test_dqn_bed_model():
    m = DQN_UNIT
    urgent = np.flatnonzero((m["request"] == 2) & (m["ward"] == 0) & (m["high"] == 0))[0]
    assert len(m["request"]) == 3240 and m["R"][urgent] == approx([1, 5, -10])
    assert m["p"].sum(1) == approx(1) and m["leave"][1].sum(1) == approx(1)
    assert dqn.bed_model(high=2, ward=1, stay=(2.0, 2.0))["leave"][0][2] == approx([0.25, 0.5, 0.25])
    with pytest.raises(ValueError):
        dqn.bed_model(surge=2.0)


def test_dqn_bed_rule():
    m = DQN_UNIT
    i = np.flatnonzero((m["request"] == 1) & (m["ward"] == 7))
    assert (dqn.bed_rule(m)[i] == 0).all() and (dqn.bed_rule(m, keep=1)[i] == 2).all()
    for keep in (0, 1, 3):
        assert m["legal"][np.arange(3240), dqn.bed_rule(m, keep)].all()


def test_dqn_plan_value():
    v = dqn.plan_value(DQN_UNIT, DQN_AWAY)
    assert v["W"] == approx(-60, abs=1e-5)
    both = dqn.plan_value(DQN_UNIT, np.stack([DQN_AWAY, dqn.bed_rule(DQN_UNIT)]))
    assert both["V"][0] == approx(v["V"]) and both["V"][1] == approx(dqn.plan_value(DQN_UNIT, dqn.bed_rule(DQN_UNIT))["V"])


def test_dqn_greedy_plan():
    m = DQN_UNIT
    Q = np.tile([3.0, 5.0, 4.0], (3240, 1))
    i = np.flatnonzero((m["high"] == 4) & (m["ward"] < 8) & (m["request"] > 0))
    assert (dqn.greedy_plan(m, Q)[i] == 2).all()
    j = np.flatnonzero((m["high"] < 4) & (m["request"] > 0))
    assert (dqn.greedy_plan(m, Q)[j] == 1).all() and (dqn.greedy_plan(m, Q * 0)[i] == 0).all()


def test_dqn_best_plan():
    b = dqn.best_plan(DQN_ONE)
    assert b["W"][:, 0, 0] == approx(50, abs=1e-5)                        # from an hour that opens with the bed free
    full = dqn.best_plan(DQN_UNIT)
    assert dqn.plan_value(DQN_UNIT, full["plan"])["V"] == approx(full["V"], abs=1e-6)
    assert (full["V"] >= dqn.plan_value(DQN_UNIT, dqn.bed_rule(DQN_UNIT, 1))["V"] - 1e-6).all()


def test_dqn_plan_rates():
    r = dqn.plan_rates(DQN_ONE, dqn.best_plan(DQN_ONE)["plan"])
    assert r["points_per_day"] == approx(24) and r["placed"] == approx(np.array([[0, 1, 0], [0, 1, 0]]))
    assert r["per_day"][1] == approx([0, 2.88, 0]) and r["share"].sum() == approx(1)


def test_dqn_bed_play():
    m, rule = DQN_UNIT, dqn.bed_rule(DQN_UNIT)
    away = dqn.bed_play(m, DQN_AWAY, 50)["states"]
    assert (m["high"][away] == 0).all() and (m["ward"][away] == 0).all()
    g = dqn.bed_play(m, rule, 24 * 200, runs=40)
    assert 24 * g["points"][240:].mean() == approx(dqn.plan_rates(m, rule)["points_per_day"], abs=0.4)
    assert (m["hour"][g["states"][:, 0]] == np.arange(4800) % 24).all()


def test_dqn_q_target():
    assert dqn.q_target(1.0, [2.0, 4.0], gamma=0.5) == approx(3)
    assert dqn.q_target(1.0, [2.0, 4.0], [3.0, 1.0], gamma=0.5) == approx(2)
    assert dqn.q_target(1.0, [2.0, 4.0], legal=np.array([True, False]), gamma=0.5) == approx(2)


def test_dqn_dueling_q():
    assert dqn.dueling_q(2.0, [3.0, 0, 0]) == approx([4, 1, 1])


def test_dqn_categorical_projection():
    assert dqn.categorical_projection([0.5], [[0, 0, 1.0]], np.arange(3.0), 0.5)[0] == approx([0, 0.5, 0.5])
    p = np.random.default_rng(0).dirichlet(np.ones(5), 4)
    q = dqn.categorical_projection(np.zeros(4), p, np.arange(5.0) - 2, 0.9)
    assert q.sum(1) == approx(1) and q @ (np.arange(5.0) - 2) == approx(0.9 * (p @ (np.arange(5.0) - 2)))


def test_dqn_replay_weights():
    P, w = dqn.replay_weights([1.0, 3.0], alpha=1.0, beta=1.0)
    assert P == approx([0.25, 0.75]) and w == approx([1, 1 / 3])
    tree = dqn._Tree(1, 4)
    tree.set(np.array([[0, 2]]), np.array([[1.0, 3.0]]))
    i, chance = tree.draw((np.arange(1000)[None] + 0.5) / 1000)
    assert (i == 2).mean() == approx(0.75) and set(i.ravel()) == {0, 2} and chance.max() == approx(0.75)


def test_dqn_QNet():
    net = dqn.QNet(2, 7, 8, 3, 1, True, False, np.random.default_rng(0))
    for p in net.P[:5]:
        p[...] = 0
    net.P[5][...] = [2, 3, 0, 0]                                         # the bias of V, then of the three advantages
    assert net.forward(np.ones((2, 1, 7), np.float32))[0][0, 0, :, 0] == approx([4, 1, 1])


def test_dqn_dqn_loss_grad():
    rng = np.random.default_rng(1)
    net = dqn.QNet(1, 7, 8, 3, 1, False, False, rng)
    x, a = rng.random((1, 2, 7)).astype(np.float32), np.array([[0, 2]])
    q = np.take_along_axis(net.forward(x)[0][..., 0], a[..., None], -1)[..., 0]
    assert dqn.dqn_loss_grad(net, x, a, q - [[0.5, 3.0]])["loss"] == approx((0.125 + 2.5) / 2)
    for kw in ({}, {"dueling": True}, {"noisy": True}, {"atoms": 5}, {"atoms": 5, "dueling": True, "noisy": True}):
        net = dqn.QNet(2, 7, 8, 3, kw.get("atoms", 1), kw.get("dueling", False), kw.get("noisy", False), rng)
        net.P = [p.astype(float) for p in net.P]
        x, a, w = rng.random((2, 6, 7)), rng.integers(0, 3, (2, 6)), rng.random((2, 6))
        y = rng.dirichlet(np.ones(5), (2, 6)) if "atoms" in kw else rng.normal(0, 2, (2, 6))
        eps = net.noise(rng)
        g = dqn.dqn_loss_grad(net, x, a, y, w, eps)["grads"]
        assert len(g) == len(net.P)
        for p, q in zip(net.P, g):
            i = tuple(rng.integers(n) for n in p.shape)
            old, side = p[i], []
            for step in (1e-6, -1e-6):
                p[i] = old + step
                side.append(dqn.dqn_loss_grad(net, x, a, y, w, eps)["loss"][i[0]])
            p[i] = old
            assert q[i] == approx((side[0] - side[1]) / 2e-6, abs=1e-6), kw


def test_dqn_dqn_fit():
    m, small = DQN_ONE, dict(seeds=[0, 1], hours=3000, sync=50, warm=200, every=1000)
    best = dqn.best_plan(m)["plan"]
    for kw in ({}, dict(double=True, dueling=True, priority=True, n_step=3, atoms=51, noisy=True)):
        f = dqn.dqn_fit(m, **small, **kw)
        assert f["Q"].shape == (4, 2, len(best), 3) and f["hours"].tolist() == [0, 1000, 2000, 3000]
        s = f["states"][-1000:, 0]                                       # the hours it met last
        assert (dqn.greedy_plan(m, f["Q"][-1])[:, s] == best[s]).mean() > 0.9, kw
    f, g = dqn.dqn_fit(m, **small), dqn.dqn_fit(m, **small, double=True)
    assert (f["Q"] == dqn.dqn_fit(m, **small)["Q"]).all() and (f["points"][:200] == g["points"][:200]).all()


# ── policy-gradient methods (21.04.01) ────────────────────────────────────────────────────────────────────────────────
from shared.methods import policygrad as pg  # noqa: E402

PG = pg.titration_model()
PG_FREE = np.full((1610, 3), 1 / 3)


def _pg_state(visit, pressure, dose):
    return int(np.flatnonzero((PG["visit"] == visit) & (PG["pressure"] == pressure) & (PG["dose"] == dose))[0])


def test_policygrad_titration_model():
    assert len(PG["visit"]) == 1610 and PG["K"].sum(-1) == approx(1) and PG["first"].sum() == approx(1)
    i = int(np.flatnonzero(PG["x"] == 165)[0])
    assert PG["K"][1, i] @ PG["x"] == approx(161.5, abs=0.01)                                # 165 + 0.5 x (158 - 165)
    r = dict(zip(PG["x"], PG["r"]))
    assert [r[v] for v in (100, 105, 115, 120, 135, 140, 155, 160)] == [-6, 0, 0, 1, 1, 0, 0, -1]


def test_policygrad_titration_rule():
    p = pg.titration_rule(PG)
    assert [p[_pg_state(3, x, 2)].argmax() for x in (145, 140, 135, 120, 115)] == [2, 2, 1, 1, 0]


def test_policygrad_softmax():
    assert pg.softmax([0, np.log(2), 0]) == approx([0.25, 0.5, 0.25])


def test_policygrad_entropy():
    assert pg.entropy([0.5, 0.5, 0]) == approx(np.log(2)) and pg.entropy([1 / 3] * 3) == approx(np.log(3))


def test_policygrad_greedy():
    assert pg.greedy([0.2, 0.5, 0.3]).tolist() == [0, 1, 0]


def test_policygrad_policy_value():
    one = pg.titration_model(visits=1)
    hold = pg.policy_value(one, np.tile([0.0, 1, 0], (161, 1)))
    s = int(np.flatnonzero((one["pressure"] == 165) & (one["dose"] == 0))[0])
    assert hold["Q"][s, 1] == approx(-0.9332, abs=1e-4)                                       # Phi(1.5)
    v = pg.policy_value(PG, PG_FREE)
    play = pg.titration_play(PG, PG_FREE[None], np.random.default_rng(0).random((1, 40_000, 21)))
    total = play["r"].sum(-1)
    assert abs(total.mean() - v["worth"]) < 4 * total.std() / 200                             # simulation agrees


def test_policygrad_best_policy():
    best = pg.best_policy(PG)
    assert pg.policy_value(PG, best["pi"])["worth"] == approx(best["worth"])
    assert best["worth"] > pg.policy_value(PG, pg.titration_rule(PG))["worth"]
    soft = pg.best_policy(PG, 0.3)
    assert pg.policy_value(PG, soft["pi"], 0.3)["worth"] == approx(soft["worth"])              # Bellman's equation holds
    assert soft["worth"] > pg.policy_value(PG, best["pi"], 0.3)["worth"]
    assert 1.0 * np.log(np.exp([0, np.log(2), 0]).sum()) == approx(np.log(4))


def test_policygrad_occupancy():
    mu = pg.occupancy(PG, PG_FREE).reshape(10, -1)
    assert mu.sum(1) == approx(1) and np.sort(mu[0])[-5:] == approx(0.2)
    now = pg._look_ahead(PG, np.zeros((23, 7))).mean(-1).ravel()                              # mean points of the next reading
    assert (mu @ now).sum() == approx(pg.policy_value(PG, PG_FREE)["worth"])


def test_policygrad_course_rates():
    play = pg.titration_play(PG, PG_FREE[None], np.random.default_rng(1).random((1, 40_000, 21)))
    c = pg.course_rates(PG, PG_FREE)
    assert (play["r"] == 1).sum(-1).mean() == approx(c["in_range"], abs=0.05)
    assert (play["r"] == -6).any(-1).mean() == approx(c["ever_low"], abs=0.01)
    assert pg.course_rates({**PG, "low": 0}, PG_FREE)["ever_low"] == approx(0)
    assert pg.course_rates({**PG, "low": 999}, PG_FREE)["ever_low"] == approx(1)


def test_policygrad_titration_play():
    run = pg.titration_play(PG, PG_FREE[None], np.zeros((1, 1, 21)))
    assert (run["a"] == 0).all() and PG["pressure"][run["s"][0, 0, 0]] == 155


def test_policygrad_credit():
    r, v = [0, 1, 1], [1, 1.5, 0.5]
    assert pg.credit(r, "whole").tolist() == [2, 2, 2] and pg.credit(r, "to go").tolist() == [2, 2, 1]
    assert pg.credit(r, "baseline", v) == approx([1, 0.5, 0.5]) and pg.credit(r, "gae", v, 0) == approx([0.5, 0, 0.5])
    assert pg.credit(r, "gae", v, 1) == approx([1, 0.5, 0.5])
    with pytest.raises(ValueError):
        pg.credit(r, "nonsense")


def test_policygrad_clipped_objective():
    f, slope = pg.clipped_objective([1.5, 1.5, 0.5, 1.0], [2, -2, -2, 2])
    assert f == approx([2.4, -3, -1.6, 2]) and slope == approx([0, -2, 0, 2])
    assert pg.clipped_objective(1.5, 2, None) == (3, 2)


def test_policygrad_logit_grad():
    assert pg.logit_grad([0.25, 0.5, 0.25], 2, 2) == approx([-0.5, -1, 1.5])
    z, f = np.array([0.3, -0.2, 0.1]), lambda z: 2 * np.log(pg.softmax(z)[1]) + 0.7 * pg.entropy(pg.softmax(z))
    num = [(f(z + e) - f(z - e)) / 2e-6 for e in np.eye(3) * 1e-6]
    assert pg.logit_grad(pg.softmax(z), 1, 2, 0.7) == approx(num, abs=1e-6)


def test_policygrad_PolicyNet():
    net = pg.PolicyNet([0, 1], 3, 8)
    net.P[2][:] = 0; net.P[3][:] = [0, np.log(2), 0]
    assert pg.softmax(net.forward(PG["z"][:4]))[1, 2] == approx([0.25, 0.5, 0.25])


def test_policygrad_true_gradient():
    net = pg.PolicyNet([0, 1], 3, 8, small=1.0)
    g, at = pg.true_gradient(PG, net), 0
    worth = lambda: pg.policy_value(PG, pg.softmax(net.forward(PG["z"])))["worth"]
    for p in net.P:                                                                           # one weight from each block
        old = p[1].flat[0]
        side = []
        for h in (1e-5, -1e-5):
            p[1].flat[0] = old + h; side.append(worth()[1])
        p[1].flat[0] = old
        assert g[1, at] == approx((side[0] - side[1]) / 2e-5, abs=1e-5)
        at += p[1].size


def test_policygrad_pg_fit():
    assert np.abs(pg.pg_fit(PG, [0], rounds=0)["pi"] - 1 / 3).max() < 0.02
    a = pg.pg_fit(PG, [0, 1], rounds=40, how="gae", epochs=10, clip=0.2, every=40)
    assert (pg.policy_value(PG, a["pi"][-1])["worth"] > pg.policy_value(PG, PG_FREE)["worth"] + 8).all()
    one, two = (pg.pg_fit(PG, [0], rounds=3, epochs=1, clip=c, every=3)["pi"] for c in (None, 0.2))
    assert (one == two).all()                                                                 # one pass: the clip has nothing to do
    alone = pg.pg_fit(PG, [1], rounds=40, how="gae", epochs=10, clip=0.2, every=40)["pi"][-1, 0]
    assert alone == approx(a["pi"][-1, 1], abs=1e-6)                                          # seeds do not share luck
    types = pg.pg_fit([PG, pg.titration_model(effect=12, flag=1)], [0], rounds=2, share=[0.8, 0.2], every=1)
    assert types["tables"].shape == (2, 3, 1, 1610, 3)


def test_policygrad_sac_fit():
    assert np.abs(pg.sac_fit(PG, [0], rounds=0)["pi"] - 1 / 3).max() < 0.02
    b = pg.sac_fit(PG, [0, 1], rounds=10, every=10)
    assert (pg.policy_value(PG, b["pi"][-1])["worth"] > pg.policy_value(PG, PG_FREE)["worth"] + 8).all()


# ───────────────────────── modelbased (21.05.01) ─────────────────────────
from shared.methods import modelbased as mb  # noqa: E402

MB_COST = {"step_cost": -0.04, "terrain_cost": -0.08, "threat_risk": 0.1, "role1_reward": 0.3, "goal_reward": 1.0, "role1": None, "clock_limit": 24}
MB_23 = {**MB_COST, "terrain": np.array([[0, 0, 0], [0, 1, 0]]), "threat": np.array([[0, 1, 0], [0, 0, 0]]), "start": (0, 0), "goal": (1, 2)}
MB_STRIP = {**MB_COST, "terrain": np.zeros((1, 3)), "threat": np.zeros((1, 3)), "start": (0, 0), "goal": (0, 2)}
MB_33 = {**MB_COST, "size": 3, "terrain": np.zeros((3, 3)), "threat": np.zeros((3, 3)), "start": (0, 0), "goal": (0, 2)}   # its top row is the strip


def test_modelbased_table_from_memory():
    t = mb.table_from_memory([[[(-0.04, 1, False)] * 3 + [(-1.04, 1, True)], [], [], []]])
    assert t[0][0] == [(0.75, -0.04, 1, False), (0.25, -1.04, 1, True)] and t[0][1] == []


def test_modelbased_table_arrays():
    a = mb.table_arrays([[[(0.75, -0.04, 1, False), (0.25, -1.04, 1, True)], [], [], []], [[], [], [], []]])
    assert a["R"][0, 0] == approx(-0.29) and a["P"][0, 0, 1] == 0.75 and a["known"].sum() == 1


def test_modelbased_table_from_rules():
    rules = mb.table_from_rules(MB_23)
    assert [o[2:] for o in rules[0][3]] == [(1, False), (1, True)]
    assert [o[:2] for o in rules[0][3]] == [approx((0.9, -0.04)), approx((0.1, -1.04))]
    spec = load_evac()                                                                        # the same model as mdp's
    m, b = mdp.evac_model(spec), mb.table_arrays(mb.table_from_rules(spec))
    assert b["P"] == approx(m["P"]) and b["R"] == approx(m["R"])


def test_modelbased_solve_table():
    t = mb.table_from_rules(MB_23)
    s = mb.solve_table(t, 24)
    assert s["V"][0] == approx(0.80) and s["plan"][0, 0] == 1
    t[0][1] = []
    assert mb.solve_table(t, 24)["V"][0] == approx(0.688)
    spec = load_evac()
    m42 = mdp.evac_model(spec)
    assert mb.solve_table(mb.table_from_rules(spec), 24)["V"][m42["start"]] == approx(mdp.backward_induction(m42["P"], m42["R"], 24)["V"][-1, 0])


def test_modelbased_tied_worth():
    tied = mb.solve_table(mb.table_from_rules(MB_23), 24)["tied"].copy()
    tied[:, 0] = [False, True, False, True]
    assert mb.tied_worth(mdp.evac_model(MB_23), tied) == approx({"mean": 0.744, "worst": 0.688, "best": 0.80})


def test_modelbased_dyna_q():
    spec = load_evac()
    a, b = td.q_learning(spec, 40, 0.1, 0.1, seed=3), mb.dyna_q(spec, 40, 0, 0.1, 0.1, seed=3)
    assert (a["Q"] == b["Q"]).all() and (a["returns"] == b["returns"]).all()                  # no planning: Q-learning itself
    o = mb.dyna_q(MB_33, 1, 1, 0.5, 0.0, script=[[3, 3]], log=True)
    q = {}
    for kind, s, act, r, s2, old, new in o["log"]:                                            # every update, real or replayed, recomputed
        tail = 0.0 if s2 == 2 else max(q.get((s2, x), 0.0) for x in range(4))
        assert old == q.get((s, act), 0.0) and new == approx(old + 0.5 * (r + tail - old))
        q[s, act] = new
    real = [x for x in o["log"] if x[0] == "real"]
    assert len(o["log"]) == 4 and real[0][-1] == approx(-0.02) and real[1][-1] == approx(0.48)
    hand = next(mb.dyna_q(MB_33, 1, 1, 0.5, 0.0, seed=s, script=[[3, 3]], log=True) for s in range(50)
                if [x[1] for x in mb.dyna_q(MB_33, 1, 1, 0.5, 0.0, seed=s, script=[[3, 3]], log=True)["log"]] == [0, 0, 1, 0])
    assert hand["Q"][0, 3] == approx(0.5 * -0.03 + 0.5 * (-0.04 + 0.48))                      # (P, right) replayed first and last
    e = mb.dyna_q(MB_33, 1, 30, 0.5, 0.0, script=[[3, 3]], expected=True)
    assert e["Q"][0, 3] == approx(0.92) and e["Q"][1, 3] == approx(0.96)
    last = mb.dyna_q(MB_33, 3, 0, 0.5, 0.0, script=[[3, 3]] * 3, memory=1)
    assert last["visits"][:2].tolist() == [1, 1] and last["moves"] == []
    c = mb.dyna_q(MB_33, 4, 0, 0.5, 0.0, script=[[3, 3]] * 4, change=(2, {**MB_33, "step_cost": -0.5}))
    assert c["returns"] == approx([0.92, 0.92, 0.0, 0.0])


def test_modelbased_mcts():
    t = [[[], [], [(1.0, 0.0, 1, True)], [(1.0, 1.0, 1, True)]], [[], [], [], []]]
    o = mb.mcts(t, 0, 4, 5)
    assert o["N"].tolist() == [0, 0, 1, 3] and o["move"] == 3 and o["mean"][2:].tolist() == [0, 1] and np.isnan(o["mean"][0])
    rules = mb.table_from_rules(MB_23)
    v = mb.solve_table(rules, 24)["V"]
    assert mb.mcts(rules, 0, 4000, 24, leaf=v, c=0.1)["mean"][1] == approx(0.80, abs=0.01)


def test_modelbased_search_route():
    rules = mb.table_from_rules(MB_23)
    assert mb.search_route(mdp.evac_model(MB_23), rules, 1000, 24, leaf=mb.solve_table(rules, 24)["V"]) == [0, 3, 4, 5]


def test_modelbased_imagine():
    t, w = mb.table_from_rules(MB_STRIP), [1, 1, 0, 0, 0, 0]
    o = mb.imagine(t, w, 5, updates=500, checkpoints=[1, 500])
    assert o["plan"][:2].tolist() == [3, 3] and o["v"][:2] == approx([0.92, 0.96], abs=0.05) and (o["plans"][-1] == o["plan"]).all()
    z = mb.imagine(t, w, 5, updates=0)
    assert (z["v"] == 0).all() and z["pi"][0] == approx([0.25] * 4)


# ── advancedrl (21.06.01) ───────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import advancedrl as arl  # noqa: E402

AR_STRIP = {**MB_COST, "size": 3, "terrain": np.zeros((3, 3)), "threat": np.zeros((3, 3)), "start": (0, 0), "goal": (0, 2), "role1": (0, 1)}
AR_TEAM = {**MB_COST, "terrain": np.zeros((1, 3)), "threat": np.zeros((1, 3))}


def _ar_team(clock=24):
    return arl.two_team_model({**AR_TEAM, "clock_limit": clock}, [(0, 1), (0, 1)], [(0, 0), (0, 2)])


def test_advancedrl_options_q():
    for chain in (True, False):
        o = arl.options_q(AR_STRIP, [(0, 1), (0, 2)], 300, 1.0, 0.2, chain=chain, checkpoints=[300])
        assert o["q"][0][0, 3] == approx(0.96) and o["q"][1][1, 3] == approx(0.96)
        assert o["routes"] == [[0, 10, 11]]                                               # 3 × 3 grid: the stabilised layer starts at 9
    short = {**AR_STRIP, "clock_limit": 3}                                               # three moves, up then down then up: Role 1 not reached
    own, both = (arl.options_q(short, [(0, 1), (0, 2)], 1, 1.0, 0.0, share=x) for x in (False, True))
    assert (own["q"][1] == 0).all() and (own["q"][0] != 0).any() and (both["q"][1] != 0).any()


def test_advancedrl_exact_leg():
    assert arl.exact_leg(MB_23, (1, 2), 1.0)[0] == 1


def test_advancedrl_legs_route():
    m = mdp.evac_model({**MB_STRIP, "role1": (0, 1)})
    right = np.full(3, 3)
    assert arl.legs_route(m, [right, right], [1, 2], 24) == [0, 4, 5]
    assert arl.legs_route(m, [right, right], [1, 2], 1) == [0, 4]


def test_advancedrl_evac_features():
    m = arl.evac_features(MB_23)
    assert m["phi"][0, 3].tolist() == [1, 0, 1, 0, 0] and m["phi"][2, 1].tolist() == [1, 0, 0, 0, 1]
    m42 = arl.evac_features(load_evac())
    assert m42["phi"] @ np.array([-0.04, -0.08, -0.1, 0.3, 1]) == approx(m42["R"])


def test_advancedrl_soft_plan():
    m = arl.evac_features(MB_23)
    o = arl.soft_plan(m, np.zeros(5), 1, tau=0.5)
    assert o["pi"][0, 0] == approx([0.25] * 4) and o["V"][0] == approx(0.5 * math.log(4))
    assert arl.soft_plan(m, [0, 0, 0, 0, 1], 1, tau=1 / LN3)["pi"][0, 2] == approx([1 / 6, 0.5, 1 / 6, 1 / 6])
    sure = arl.soft_plan(m, [-0.04, -0.08, -0.1, 0.3, 1], 24, tau=1e-4)                     # hardly any wobble: the best plan
    assert sure["V"][0] == approx(0.80, abs=1e-3) and sure["pi"][0, 0, 1] == approx(1)


def test_advancedrl_demonstrate():
    m = arl.evac_features(MB_STRIP)
    pi = np.zeros((4, 6, 4))
    pi[..., 3] = 1
    d = arl.demonstrate(m, pi, 2)
    assert d["moves"][0, 0, 3] == 2 and d["moves"][1, 1, 3] == 2 and d["moves"].sum() == 4 and d["routes"] == [[0, 1, 2]] * 2


def test_advancedrl_feature_totals():
    m = arl.evac_features(MB_23)
    plan = mdp.value_iteration(m["P"], m["R"])["plan"]
    assert arl.feature_totals(m, np.broadcast_to(np.eye(4)[plan], (24, 12, 4))) == approx([3, 1, 0, 0, 1])


def test_advancedrl_maxent_irl():
    m = {**arl.evac_features(MB_23), "start": 2}
    moves = np.zeros((1, 12, 4))
    moves[0, 2] = [1, 3, 1, 1]
    o = arl.maxent_irl([(m, moves)], 1, ridge=0, signs=False, w0=np.zeros(5))
    q = m["phi"][2] @ o["w"]
    assert q[1] - q[0] == approx(LN3, abs=1e-4)
    big = arl.evac_features(load_evac())
    his = np.array([-0.04, -0.08, -0.1, 0.05, 1])
    d = arl.demonstrate(big, arl.soft_plan(big, his, 24, 0.03)["pi"], 300, seed=1)["moves"]
    f = arl.maxent_irl([(big, d)], 24)
    x = lambda w: np.einsum("tsa,saf->f", d, big["phi"]) / 300 @ w - arl.soft_plan(big, w, 24)["V"][0]
    assert f["converged"] and x(f["w"]) >= x(his / 0.03) - 0.01                              # at least as likely as the truth, up to the ridge
    assert f["w"][1] / f["w"][0] == approx(2, abs=0.3) and np.abs(f["gap"][:2]).max() < 0.01


def test_advancedrl_points_lost():
    m, his = arl.evac_features(MB_23), [-0.04, -0.08, -0.1, 0.3, 1]
    assert arl.points_lost(m, his, his, 24) == approx(0)
    assert arl.points_lost(m, [-0.04, -0.5, -0.1, 0.3, 1], his, 24) == approx(0.112)


def test_advancedrl_clone_moves():
    moves = np.zeros((2, 4, 4))                                                           # two cells, two layers
    moves[0, 0, 3] = moves[1, 2, 3] = moves[1, 0, 1] = 1
    c = arl.clone_moves(moves)
    assert c.shape == (2, 4, 4) and c[0, 0].tolist() == c[1, 2].tolist() == [0, 0, 0, 1] and c[0, 1].tolist() == [0.25] * 4


def test_advancedrl_two_team_model():
    m = _ar_team()
    assert m["cost"][1, 3] == approx(-0.04) and m["to"][1, 3] == 2 and m["collect"][2] == 2 and m["start"] == (1, 1, 3)


def test_advancedrl_team_step():
    m = _ar_team()
    assert arl.team_step(m, (1, 1, 3), (2, 3)) == [(1.0, approx(1.92), (0, 2, 0), True)]
    assert arl.team_step(m, (1, 1, 3), (3, 3)) == [(1.0, approx(0.92), (2, 2, 1), False)]
    hot = arl.two_team_model({**AR_TEAM, "threat": np.array([[1, 0, 0]]), "clock_limit": 24}, [(0, 1), (0, 1)], [(0, 0), (0, 2)])
    out = arl.team_step(hot, (1, 1, 3), (2, 3))
    assert [x[0] for x in out] == approx([0.9, 0.1]) and out[1][1] == approx(-0.08 - 1 + 1) and out[1][2] == (3, 2, 1)


def test_advancedrl_team_best():
    m = _ar_team()
    assert arl.team_best(m)["value"] == approx(1.92) and arl.team_best(m, teams=1)["value"] == approx(1.88)
    assert divmod(int(arl.team_best(m)["plan"][0, 1, 1, 3]), 4) in ((2, 3), (3, 2))


def test_advancedrl_team_learn():
    m = _ar_team(clock=1)
    assert arl.team_learn(m, "own", 1, 1.0, 0.0)["tables"][0][1 * 4 + 3, 0] == approx(-0.08)
    assert arl.team_learn(m, "sum", 1, 0.5, 0.0)["tables"][1][1 * 4 + 3, 0] == approx(-0.04)
    assert arl.team_learn(m, "joint", 1, 1.0, 0.0)["tables"][1, 1, 3][0] == approx(-0.08)
    for how, roles in (("own", None), ("sum", None), ("joint", None), ("own", (1, 0))):
        o = arl.team_learn(_ar_team(), how, 2000, 0.1, 0.2, seed=1, roles=roles, checkpoints=[2000])
        assert arl.team_value(_ar_team(), o["plans"][0])["value"] == approx(1.92)
    assert o["plans"][0][0][7] == 3 and o["plans"][0][1][7] == 2                            # roles (1, 0): crew 1 goes right, crew 2 left
    with pytest.raises(ValueError):
        arl.team_learn(m, "none", 1, 0.1, 0.1)


def test_advancedrl_team_value():
    m, left, right = _ar_team(), np.full(16, 2), np.full(16, 3)
    v = arl.team_value(m, (left, right))
    assert v["value"] == approx(1.92) and v["both"] == approx(1) and v["time"] == approx(1)
    w = arl.team_value(m, (right, right))
    assert w["value"] == approx(0.92 - 23 * 0.08) and w["reached"] == approx(1) and w["both"] == 0


# ── offlinerl (21.06.02) ────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import offlinerl as orl  # noqa: E402


def _orl_people(n=4000, seed=1):
    from datasets import load_admissions
    return load_admissions(n, seed=seed)


ORL_N = np.array([[0, 0, 6, 3, 1.0]])
ORL_Y = np.array([[np.nan, np.nan, 500 / 6, 200 / 3, 100]])
ORL_M = orl.support_model(_orl_people(), sign=1.0, share=0.5)
ORL_LOG = orl.registry_play(ORL_M, _orl_people(), 3)
ORL_D = orl.tally(ORL_LOG)


def _orl_day(scores_from):
    """A tally in which ten patients at severity 8 fill every day; the last day has the by-hand outcomes."""
    n, go, alive = np.zeros((5, 16, 5)), np.zeros((5, 16, 5, 16)), np.zeros((16, 5))
    n[:, 8] = ORL_N
    go[:, 8, :, 8] = ORL_N
    alive[8] = [0, 0, 5, 2, 1]
    return scores_from({"n": n, "go": go, "alive": alive, "first": np.eye(16)[8], "average": 80.0})


def test_offlinerl_death_chance():
    assert orl.death_chance(62, 0, 10) == approx(0.0759, abs=1e-4)


def test_offlinerl_support_model():
    m = ORL_M
    assert m["K"].shape == (2, 5, 16, 16) and m["K"].sum(-1) == approx(1) and m["treat"].sum(-1) == approx(1)
    assert m["mean"][0, 2, 6] == approx(5) and m["mean"][0, 0, 6] == approx(7) and m["mean"][1, 2, 6] == approx(6)


def test_offlinerl_registry_play():
    people = _orl_people()
    assert (ORL_LOG["s"][:, 0] == np.floor(people["severity"].values + 0.5)).all()
    truth = orl.plan_worth(ORL_M, ORL_M["treat"])["survival"]
    assert abs(100 * ORL_LOG["alive"].mean() - truth) < 4 * 100 * ORL_LOG["alive"].std() / np.sqrt(4000)


def test_offlinerl_tally():
    assert ORL_D["n"].sum() == 4000 * 5 and ORL_D["go"].sum(-1) == approx(ORL_D["n"]) and ORL_D["alive"].sum() == ORL_LOG["alive"].sum()
    assert orl.tally(ORL_LOG, recorded=True)["n"].reshape(5, 2, 16, 5).sum(1) == approx(ORL_D["n"])


def test_offlinerl_offline_q():
    out = _orl_day(orl.offline_q)
    assert out["Q"][4, 8, 2:] == approx([83.3333, 66.6667, 100], abs=1e-3) and out["plan"][4, 8] == 4 and out["believes"] == approx(100)
    assert _orl_day(lambda d: orl.offline_q(d, least=3))["plan"][4, 8] == 2
    assert _orl_day(lambda d: orl.offline_q(d, untried=101.0))["plan"][4, 8] == 0


def test_offlinerl_cql_scores():
    assert orl.cql_scores([[70.0, 70.0]], [[5, 5]], 3.0) == approx(np.array([[70.0, 70.0]]))
    p = ORL_N[0, 2:] / 10
    for alpha in (0.1, 2.0, 5.0):
        q = orl.cql_scores(ORL_Y, ORL_N, alpha)[0, 2:]
        mu = np.exp(q - q.max()) / np.exp(q - q.max()).sum()
        assert q == approx(ORL_Y[0, 2:] - alpha * (mu / p - 1), abs=1e-5) and (p * (q - ORL_Y[0, 2:])).sum() == approx(0, abs=1e-6)


def test_offlinerl_cql():
    a, b = orl.cql(ORL_D, 0.0), orl.offline_q(ORL_D)
    assert (a["plan"] == b["plan"]).all() and a["believes"] == approx(b["believes"])
    many = ORL_D["n"].sum(-1) > 200
    assert (orl.cql(ORL_D, 1e4)["plan"] == orl.commonest(ORL_D))[many].all()


def test_offlinerl_expectile():
    assert orl.expectile(ORL_Y, ORL_N, 0.7) == approx([480 / 5.8]) and orl.expectile(ORL_Y, ORL_N, 0.5) == approx([80.0])


def test_offlinerl_iql():
    out = _orl_day(lambda d: orl.iql(d, 0.7, 0.1))
    assert out["plan"][4, 8] == 2 and _orl_day(lambda d: orl.iql(d, 0.7, 0.2))["plan"][4, 8] == 4
    assert out["believes"] == approx(500 / 6) and out["bar"] == approx(480 / 5.8)
    assert (orl.iql(ORL_D, 0.7, 0.0)["plan"] == orl.commonest(ORL_D)).all()


def test_offlinerl_commonest():
    assert _orl_day(orl.commonest)[4, 8] == 2


def test_offlinerl_on_record():
    assert _orl_day(lambda d: orl.on_record(d, np.full((5, 16), 2))) == approx(500 / 6)
    out = orl.offline_q(ORL_D)
    assert orl.on_record(ORL_D, out["plan"]) == approx(out["believes"])
    with pytest.raises(ValueError):
        _orl_day(lambda d: orl.on_record(d, np.zeros((5, 16), int)))


def test_offlinerl_plan_worth():
    for plan in (ORL_M["treat"], orl.commonest(ORL_D), orl.best_support(ORL_M)):
        w = orl.plan_worth(ORL_M, plan)
        assert w["survival"] == approx(100 * (w["end"] @ (1 - ORL_M["death"])).sum()) and w["visits"].sum((1, 2)) == approx(1)


def test_offlinerl_best_support():
    best = orl.best_support(ORL_M)
    assert best[4, 6] == 2
    top = orl.plan_worth(ORL_M, best)["survival"]
    r = np.random.default_rng(0)
    assert all(orl.plan_worth(ORL_M, np.where(r.random(best.shape) < 0.05, r.integers(0, 5, best.shape), best))["survival"] <= top + 1e-9 for _ in range(50))


def test_offlinerl_wis():
    # one state throughout; four patients, levels chosen so that the matched weights are equal
    log = {"s": np.full((4, 6), 6), "a": np.array([[1] * 5, [1] * 5, [2] * 5, [2] * 5]), "u": np.zeros(4, int), "alive": np.array([1, 0, 1, 1])}
    w = orl.wis(log, np.ones((5, 16), int))
    assert w["estimate"] == approx(50) and w["matched"] == 2 and w["effective"] == approx(2)
    assert orl.wis(log, np.full((5, 16), 3))["matched"] == 0
    # weights 1, 1, 2: half the patients at severity 7 on day one were given level 1, all of those at severity 6
    log = {"s": np.array([[6] * 6, [6] * 6, [7] + [6] * 5, [7] + [6] * 5]), "a": np.array([[1] * 5, [1] * 5, [1] * 5, [2] + [1] * 4]),
           "u": np.zeros(4, int), "alive": np.array([1, 1, 0, 1])}
    w = orl.wis(log, np.ones((5, 16), int))
    assert w["estimate"] == approx(50) and w["matched"] == 3 and w["effective"] == approx(16 / 6)


# ── preference (21.06.03) ───────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import preference as prf  # noqa: E402

PRF_PHI, PRF_START = np.array([[1.0], [0.0]]), np.array([0])
PRF_WIN, PRF_LOSE = np.array([0] * 6 + [1] * 2), np.array([1] * 6 + [0] * 2)


def _prf_random():
    r = np.random.default_rng(0)
    start = np.array([0, 5, 12, 20])
    Phi, u = r.normal(size=(30, 3)), r.normal(size=30)
    win, lose = prf.ranking_pairs(prf.rank_candidates(u, start, 4, 1))
    return Phi, u, start, win, lose


def test_preference_summary_table():
    t = prf.summary_table(["80yo presents with cough, fever for a week. obs stable."], tags=None)
    assert len(t["note"]) == 64 and t["label"].sum() == 32 and (t["kept"].sum(0) == 32).all()
    assert all(t[k].sum() == 32 for k in ("age", "duration", "closing")) and t["length"][-1] == 5 and t["old"][0] == 1
    assert (t["length"] == t["kept"].sum(1) + t["age"] + t["duration"] + t["closing"]).all() and t["names"] == ["cough", "fever"]
    two = prf.summary_table(["80yo presents with cough, fever for a week. obs stable.", "30yo presents with cough since this morning. x."],
                            tags=[1, 0], names=["cough", "fever", "tired"])
    assert two["start"].tolist() == [0, 128] and len(two["note"]) == 128 + 64 and two["tag"].sum() == 64 + 32
    assert two["has"].tolist() == [[1, 1, 0], [1, 0, 0]] and two["old"].tolist() == [1, 0]


def test_preference_rank_candidates():
    assert prf.rank_candidates(np.array([0, 50, 100.0]), [0], 3).tolist() == [[2, 1, 0]]
    u, start = np.tile([np.log(3), 0.0], 20000), np.arange(0, 40000, 2)
    first = prf.rank_candidates(u, start, 2, 5)[:, 0] == start
    assert first.mean() == approx(0.75, abs=0.015)


def test_preference_ranking_pairs():
    win, lose = prf.ranking_pairs([[7, 3, 5]])
    assert win.tolist() == [7, 7, 3] and lose.tolist() == [3, 5, 5]


def test_preference_bradley_terry():
    D = PRF_PHI[PRF_WIN] - PRF_PHI[PRF_LOSE]
    assert prf.bradley_terry(D) == approx([np.log(3)])
    w = prf.bradley_terry(D, ridge=1.0)
    assert 0 < w[0] < np.log(3) and w[0] == approx((D[:, 0] / (1 + np.exp(D[:, 0] * w[0]))).sum())


def test_preference_writer():
    assert prf.writer([np.log(3), 0], [0]) == approx([0.75, 0.25]) and prf.writer([np.log(3), 0], [0], 0.5) == approx([0.9, 0.1])
    assert prf.writer([np.log(3), 0, 1, 1], [0, 2]) == approx([0.75, 0.25, 0.5, 0.5])


def test_preference_dpo():
    th = prf.dpo(PRF_PHI, PRF_START, PRF_WIN, PRF_LOSE, 0.5)
    assert 0.5 * th == approx([np.log(3)], abs=1e-5) and prf.writer(PRF_PHI @ th, PRF_START) == approx([0.9, 0.1], abs=1e-5)
    Phi, _, start, win, lose = _prf_random()
    for beta in (1.0, 0.25):
        assert beta * prf.dpo(Phi, start, win, lose, beta, 1.0) == approx(prf.bradley_terry(Phi[win] - Phi[lose], 1.0), abs=1e-5)


def test_preference_rlhf():
    r = np.array([np.log(3), 0])
    assert prf.rlhf(PRF_PHI, PRF_START, r, 0.5) == approx([2 * np.log(3)], abs=1e-4)
    th = prf.rlhf(PRF_PHI, PRF_START, r, 0.5, steps=1500, notes=16, lr=0.02)
    assert prf.writer(PRF_PHI @ th, PRF_START)[0] == approx(0.9, abs=0.03)
    # a writer that cannot express the reward still does at least as well on the leashed objective as its neighbours
    Phi, u, start, _, _ = _prf_random()

    def J(t):
        pi = prf.writer(Phi @ t, start)
        return (pi @ u) / 4 - 0.5 * prf.kl_from_untrained(pi, start)
    best, g = prf.rlhf(Phi, start, u, 0.5), np.random.default_rng(1)
    assert all(J(best + g.normal(0, 0.1, 3)) <= J(best) + 1e-9 for _ in range(50))


def test_preference_win_rate():
    u = np.array([np.log(3), 0])
    assert prf.win_rate(np.array([1.0, 0]), u, [0]) == approx(0.625) and prf.win_rate(np.array([0.5, 0.5]), u, [0]) == approx(0.5)


def test_preference_kl_from_untrained():
    assert prf.kl_from_untrained([1.0, 0], [0]) == approx(np.log(2)) and prf.kl_from_untrained([0.5, 0.5], [0]) == approx(0)


# ── contrastive ─────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import contrastive as ctr  # noqa: E402

CTR_P = np.array([[0.4, 0.1], [0.1, 0.4]])


def _ctr_numgrad(f, X, eps=1e-6):
    G = np.zeros_like(X)
    for idx in np.ndindex(X.shape):
        Xp, Xm = X.copy(), X.copy()
        Xp[idx] += eps
        Xm[idx] -= eps
        G[idx] = (f(Xp) - f(Xm)) / (2 * eps)
    return G


def test_contrastive_info_nce():
    r = ctr.info_nce(np.eye(2), np.eye(2))
    g = 1 / (1 + np.e)
    assert r["loss"] == approx(0.626523, abs=1e-6) and r["top1"] == 1 and r["dA"] == approx(np.array([[-g, g], [g, -g]]))
    A, B = np.random.default_rng(0).normal(size=(2, 5, 3))
    for norm in (False, True):
        r = ctr.info_nce(A, B, 0.7, norm)
        assert r["dA"] == approx(_ctr_numgrad(lambda a: ctr.info_nce(a, B, 0.7, norm)["loss"], A), abs=1e-7)
        assert r["dB"] == approx(_ctr_numgrad(lambda b: ctr.info_nce(A, b, 0.7, norm)["loss"], B), abs=1e-7)


def test_contrastive_nt_xent():
    r = ctr.nt_xent(np.eye(2), np.eye(2), 1.0)
    assert r["loss"] == approx(0.551445, abs=1e-6) and r["top1"] == 1
    A, B = np.random.default_rng(1).normal(size=(2, 4, 3))
    r = ctr.nt_xent(A, B, 0.5)
    assert r["dZ1"] == approx(_ctr_numgrad(lambda a: ctr.nt_xent(a, B, 0.5)["loss"], A), abs=1e-7)
    assert r["dZ2"] == approx(_ctr_numgrad(lambda b: ctr.nt_xent(A, b, 0.5)["loss"], B), abs=1e-7)


def test_contrastive_moco_loss():
    r = ctr.moco_loss([[1.0, 0]], [[1.0, 0]], [[0, 1.0], [-1.0, 0]], 1.0)
    assert r["loss"] == approx(0.407606, abs=1e-6) and r["top1"] == 1
    g = np.random.default_rng(2)
    q, k, Q = g.normal(size=(3, 4)), g.normal(size=(3, 4)), g.normal(size=(5, 4))
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    assert ctr.moco_loss(q, k, Q)["dq"] == approx(_ctr_numgrad(lambda a: ctr.moco_loss(a, k, Q)["loss"], q), abs=1e-7)


def test_contrastive_byol_loss():
    assert ctr.byol_loss([[1.0, 0]], [[0, 2.0]])["loss"] == approx(2)
    assert ctr.byol_loss([[1.0, 1]], [[1.0, 0]])["loss"] == approx(0.585786, abs=1e-6)
    p, z = np.random.default_rng(3).normal(size=(2, 3, 4))
    assert ctr.byol_loss(p, z)["dp"] == approx(_ctr_numgrad(lambda a: ctr.byol_loss(a, z)["loss"], p), abs=1e-7)


def test_contrastive_log_pmi():
    L = ctr.log_pmi(CTR_P)
    assert L == approx(np.array([[0.470004, -0.916291], [-0.916291, 0.470004]]), abs=1e-6)
    assert (L - L.mean()) == approx(np.log(2) * np.array([[1, -1], [-1, 1]]))


def test_contrastive_sufficiency():
    assert ctr.sufficiency(CTR_P, ctr.log_pmi(CTR_P)) == approx(0, abs=1e-12)
    assert ctr.sufficiency(CTR_P, ctr.log_pmi(CTR_P) + 3.0) == approx(0, abs=1e-12)
    assert ctr.sufficiency(CTR_P, np.zeros((2, 2))) == approx(0.385490, abs=1e-6)


def test_contrastive_pmi_fit():
    r = ctr.pmi_fit(CTR_P, 1, steps=1500, batch=128)
    assert (r["S"] - r["S"].mean()) == approx(np.log(2) * np.array([[1, -1], [-1, 1]]), abs=0.05)
    assert ctr.sufficiency(CTR_P, r["S"]) < 0.005 and len(r["loss"]) == 1500


def test_contrastive_contrastive_init():
    m = ctr.contrastive_init(4, 3, 2, 2, "byol", seed=0)
    assert [W.shape for W, _ in m["enc"]] == [(4, 3), (3, 2)] and [W.shape for W, _ in m["head"]] == [(2, 3), (3, 2)]
    assert [W.shape for W, _ in m["pred"]] == [(2, 3), (3, 2)] and "pred" not in ctr.contrastive_init(4, 3, 2, 2, seed=0)
    assert np.array_equal(ctr.contrastive_init(seed=5)["enc"][0][0], ctr.contrastive_init(seed=5)["enc"][0][0])


def _ctr_patches():
    g = np.random.default_rng(0)
    X = g.uniform(0, 0.2, (40, 4, 4))
    y = np.r_[np.ones(20), np.zeros(20)]
    X[:20, 1:3, 1:3] += 0.7
    return X, y


def test_contrastive_contrastive_fit():
    X, _ = _ctr_patches()
    m0 = ctr.contrastive_fit(X, steps=0, hidden=3, dim=2, proj=2, seed=0)
    assert np.array_equal(m0["enc"][0][0], ctr.contrastive_init(16, 3, 2, 2, seed=0)["enc"][0][0])
    assert m0["mean"] == approx(X.reshape(40, -1).mean(0)) and m0["scale"] == approx(X.std()) and len(m0["hist"]["loss"]) == 0
    for method in ("simclr", "moco", "byol"):
        a, b = (ctr.contrastive_fit(X, method, steps=5, batch=8, hidden=3, dim=2, proj=2, queue=16, seed=1) for _ in range(2))
        assert np.array_equal(a["enc"][0][0], b["enc"][0][0]) and len(a["hist"]["spread"]) == 5


def test_contrastive_contrastive_encode():
    X, _ = _ctr_patches()
    m = ctr.contrastive_fit(X, steps=0, hidden=3, dim=2, proj=2, seed=0)
    (W1, b1), (W2, b2) = m["enc"]
    Xs = (X.reshape(40, -1) - m["mean"]) / m["scale"]
    assert ctr.contrastive_encode(m, X) == approx(np.tanh(Xs @ W1 + b1) @ W2 + b2)


def test_contrastive_cosine_matrix():
    assert ctr.cosine_matrix([[1, 0]], [[1, 1], [0, 2]]) == approx(np.array([[1 / math.sqrt(2), 0]]))


def test_contrastive_finetune_fit():
    X, y = _ctr_patches()
    m = ctr.contrastive_fit(X, steps=0, hidden=3, dim=2, proj=2, seed=0)
    beta = ssl.ridge_logistic(ctr.contrastive_encode(m, X), y, 1.0)
    net = ctr.finetune_fit(m, X, y, steps=0)
    assert net["out"][0][0][:, 0] == approx(beta[1:]) and net["out"][0][1] == approx(beta[:1])
    fr = ctr.finetune_fit(m, X, y, steps=20, freeze=True)
    tu = ctr.finetune_fit(m, X, y, steps=20)
    assert np.array_equal(fr["enc"][0][0], m["enc"][0][0]) and not np.array_equal(tu["enc"][0][0], m["enc"][0][0])


def test_contrastive_finetune_predict():
    X, y = _ctr_patches()
    m = ctr.contrastive_fit(X, steps=0, hidden=3, dim=2, proj=2, seed=0)
    beta = ssl.ridge_logistic(ctr.contrastive_encode(m, X), y, 1.0)
    z = beta[0] + ctr.contrastive_encode(m, X) @ beta[1:]
    assert ctr.finetune_predict(ctr.finetune_fit(m, X, y, steps=0), X) == approx(1 / (1 + np.exp(-z)))


# ── fewshot ─────────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import fewshot as fs  # noqa: E402


def _fs_numgrad(f, X, eps=1e-6):
    G = np.zeros_like(X)
    for idx in np.ndindex(X.shape):
        Xp, Xm = X.copy(), X.copy()
        Xp[idx] += eps
        Xm[idx] -= eps
        G[idx] = (f(Xp) - f(Xm)) / (2 * eps)
    return G


def test_fewshot_shape_measures():
    B = np.zeros((2, 5, 5))
    B[0, 2, 1:4] = 1
    r = fs.shape_measures(B)
    assert r[0] == approx([3, 0.5 * math.log(9), 2, 2])
    assert r[1, 0] == 0 and np.isnan(r[1, 1:]).all()


def test_fewshot_sample_episode():
    s, ys, q, yq, t = fs.sample_episode([0, 0, 1, 1, 2, 2], [0, 1, 2], 3, 1, 1, np.random.default_rng(0))
    lab = np.array([0, 0, 1, 1, 2, 2])
    assert sorted(np.r_[s, q]) == list(range(6)) and list(ys) == [0, 1, 2] and list(yq) == [0, 1, 2]
    assert np.array_equal(lab[s], lab[q]) and np.array_equal(lab[s], t)
    sup = np.array([1, 0, 1, 0, 1, 0], bool)
    s, ys, q, yq, t = fs.sample_episode(lab, [0, 1, 2], 3, 1, 1, np.random.default_rng(0), sup, ~sup)
    assert list(s) == [2 * int(x) for x in t] and list(q) == [2 * int(x) + 1 for x in t]


def test_fewshot_make_episodes():
    lab = np.repeat(np.arange(6), 5)
    a, b = fs.make_episodes(lab, range(6), 3, 1, 2, 4, seed=3), fs.make_episodes(lab, range(6), 3, 1, 2, 4, seed=3)
    assert len(a) == 4 and all(np.array_equal(x[0], y[0]) and np.array_equal(x[2], y[2]) for x, y in zip(a, b))


def test_fewshot_distance_matrix():
    assert fs.distance_matrix([[0, 0]], [[3, 4], [1, 0]], "euclidean") == approx(np.array([[5, 1]]))
    assert fs.distance_matrix([[0, 0]], [[3, 4], [1, 0]], "sqeuclidean") == approx(np.array([[25, 1]]))
    assert fs.distance_matrix([[0, 0]], [[3, 4], [1, 0]], "manhattan") == approx(np.array([[7, 1]]))
    assert fs.distance_matrix([[1, 0]], [[3, 4], [0, 2]], "cosine") == approx(np.array([[0.4, 1]]))


def test_fewshot_class_prototypes():
    Z, y = [[0, 0], [2, 2], [5, 1]], [0, 0, 1]
    assert fs.class_prototypes(Z, y, 2) == approx(np.array([[1, 1], [5, 1]]))
    assert fs.class_prototypes(Z, y, 2, "sum") == approx(np.array([[2, 2], [5, 1]]))


def test_fewshot_prototype_loss():
    r = fs.prototype_loss([[0, 0]], [0], [[0, 0], [1, 0]], [0, 1], 2)
    assert r["loss"] == approx(0.313262, abs=1e-6) and r["P"][0] == approx([0.731059, 0.268941], abs=1e-6)
    g = np.random.default_rng(4)
    Zq, Zs, yq, ys = g.normal(size=(5, 3)), g.normal(size=(4, 3)), np.array([0, 1, 1, 0, 1]), np.array([0, 1, 0, 1])
    r = fs.prototype_loss(Zq, yq, Zs, ys, 2)
    assert r["dZq"] == approx(_fs_numgrad(lambda a: fs.prototype_loss(a, yq, Zs, ys, 2)["loss"], Zq), abs=1e-7)
    assert r["dZs"] == approx(_fs_numgrad(lambda a: fs.prototype_loss(Zq, yq, a, ys, 2)["loss"], Zs), abs=1e-7)


def test_fewshot_matching_loss():
    r = fs.matching_loss([[1, 0]], [0], [[1, 0], [0, 1]], [0, 1], 2)
    assert r["loss"] == approx(0.313262, abs=1e-6)
    g = np.random.default_rng(5)
    Zq, Zs, yq, ys = g.normal(size=(5, 3)), g.normal(size=(4, 3)), np.array([0, 1, 1, 0, 1]), np.array([0, 1, 0, 1])
    r = fs.matching_loss(Zq, yq, Zs, ys, 2, 0.5)
    assert r["dZq"] == approx(_fs_numgrad(lambda a: fs.matching_loss(a, yq, Zs, ys, 2, 0.5)["loss"], Zq), abs=1e-7)
    assert r["dZs"] == approx(_fs_numgrad(lambda a: fs.matching_loss(Zq, yq, a, ys, 2, 0.5)["loss"], Zs), abs=1e-7)


def test_fewshot_contrastive_pair_loss():
    r = fs.contrastive_pair_loss([[0, 0], [0, 0]], [[3, 4], [0, 0.5]], [1, 0], 1.0)
    assert r["loss"] == approx(6.3125) and r["d"] == approx([5, 0.5])
    g = np.random.default_rng(6)
    A, B, same = g.normal(size=(6, 3)) * 0.3, g.normal(size=(6, 3)) * 0.3, np.array([1, 0, 1, 0, 0, 1])
    r = fs.contrastive_pair_loss(A, B, same, 1.0)
    assert r["dZa"] == approx(_fs_numgrad(lambda a: fs.contrastive_pair_loss(a, B, same)["loss"], A), abs=1e-7)
    assert r["dZb"] == approx(_fs_numgrad(lambda b: fs.contrastive_pair_loss(A, b, same)["loss"], B), abs=1e-7)


def test_fewshot_relation_loss():
    zero = [[np.zeros((4, 3)), np.zeros(3)], [np.zeros((3, 1)), np.zeros(1)]]
    r = fs.relation_loss(zero, [[1.0, 2]], [0], [[0.5, 0], [1, 1]], [0, 1], 2)
    assert r["loss"] == approx(0.25) and np.allclose(r["dZq"], 0) and np.allclose(r["dZs"], 0)
    g = np.random.default_rng(7)
    rel = [[g.normal(size=(6, 4)), g.normal(size=4)], [g.normal(size=(4, 1)), g.normal(size=1)]]
    Zq, Zs, yq, ys = g.normal(size=(3, 3)), g.normal(size=(4, 3)), np.array([0, 1, 1]), np.array([0, 1, 0, 1])
    r = fs.relation_loss(rel, Zq, yq, Zs, ys, 2)
    assert r["dZq"] == approx(_fs_numgrad(lambda a: fs.relation_loss(rel, a, yq, Zs, ys, 2)["loss"], Zq), abs=1e-7)
    assert r["dZs"] == approx(_fs_numgrad(lambda a: fs.relation_loss(rel, Zq, yq, a, ys, 2)["loss"], Zs), abs=1e-7)
    W0 = rel[0][0]
    num = _fs_numgrad(lambda w: fs.relation_loss([[w, rel[0][1]], rel[1]], Zq, yq, Zs, ys, 2)["loss"], W0)
    assert r["grads"][0] == approx(num, abs=1e-7)


def _fs_data():
    g = np.random.default_rng(0)
    X = g.uniform(0, 0.2, (60, 4, 4))
    lab = np.repeat(np.arange(6), 10)
    for c in range(6):
        X[lab == c, c // 2, c % 4] += 0.8
    return X, lab


def test_fewshot_fewshot_fit():
    X, lab = _fs_data()
    a, b = (fs.fewshot_fit(X, lab, [0, 1, 2, 3], episodes=0, hidden=3, dim=2, seed=1) for _ in range(2))
    assert np.array_equal(a["enc"][0][0], b["enc"][0][0]) and len(a["hist"]["loss"]) == 0
    assert a["mean"] == approx(X[lab < 4].reshape(40, -1).mean(0)) and a["scale"] == approx(X[lab < 4].std())
    for method in ("siamese", "proto", "matching", "relation"):
        m = fs.fewshot_fit(X, lab, [0, 1, 2, 3], method, episodes=5, n_way=3, n_query=2, pairs=8, hidden=3, dim=2,
                           seed=1)
        assert len(m["hist"]["loss"]) == 5 and not np.array_equal(m["enc"][0][0], a["enc"][0][0])
    fr = fs.fewshot_fit(X, lab, [0, 1, 2, 3], "relation", episodes=5, n_way=3, n_query=2, encoder=a, freeze=True)
    assert np.array_equal(fr["enc"][0][0], a["enc"][0][0]) and "rel" in fr


def test_fewshot_fewshot_encode():
    X, lab = _fs_data()
    m = fs.fewshot_fit(X, lab, [0, 1, 2, 3], episodes=0, hidden=3, dim=2, seed=0)
    (W1, b1), (W2, b2) = m["enc"]
    Xs = (X.reshape(60, -1) - m["mean"]) / m["scale"]
    assert fs.fewshot_encode(m, X) == approx(np.tanh(Xs @ W1 + b1) @ W2 + b2)


def test_fewshot_fewshot_scores():
    Xq, Xs, ys = [[0.0, 0]], [[1.0, 0], [3, 0], [2, 0]], [0, 0, 1]
    assert fs.fewshot_scores(None, Xq, Xs, ys, 2, "prototype", "euclidean") == approx(np.array([[-2, -2]]))
    assert fs.fewshot_scores(None, Xq, Xs, ys, 2, "nearest", "euclidean") == approx(np.array([[-1, -2]]))
    assert fs.fewshot_scores(None, [[1.0, 0]], [[1.0, 0], [0, 1]], [0, 1], 2, "matching")[0] == approx(
        [0.731059, 0.268941], abs=1e-6)
    m = {"enc": [[np.eye(1), np.zeros(1)]], "mean": np.zeros(1), "scale": 1.0,
         "rel": [[np.array([[1.0], [0.0]]), np.zeros(1)], [np.array([[1.0]]), np.zeros(1)]]}   # r = σ(tanh(C))
    s4 = 1 / (1 + math.exp(-math.tanh(4)))
    s2 = 1 / (1 + math.exp(-math.tanh(2)))
    assert fs.fewshot_scores(m, [[0.0]], [[1.0], [3.0]], [0, 0], 1, "relation")[0, 0] == approx(s4)
    assert fs.fewshot_scores(m, [[0.0]], [[1.0], [3.0]], [0, 0], 1, "relation", reduce="mean")[0, 0] == approx(s2)


def test_fewshot_episode_accuracy():
    X = np.array([[0.0], [1], [10], [11]])
    ep = [(np.array([0, 2]), np.array([0, 1]), np.array([1, 3]), np.array([0, 1]), np.array([0, 1]))]
    assert fs.episode_accuracy(None, X, ep, "prototype", "euclidean")["acc"] == approx([1.0])


# ── metalearn ───────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import metalearn as ml  # noqa: E402


def test_metalearn_query_loss():
    assert ml.query_loss([0, 0], [[1.0], [3.0]], [1, 0]) == approx(math.log(2))
    assert ml.query_loss([0, math.log(3)], [[1.0]], [1]) == approx(-math.log(0.75))


def test_metalearn_inner_loop():
    r = ml.inner_loop([0, 0], [[1.0]], [1], 1.0, 1, jacobian=True)
    assert r["theta"] == approx([0.5, 0.5])
    assert r["path"] == approx(np.array([[0, 0], [0.5, 0.5]]))
    assert r["jac"] == approx(np.array([[0.75, -0.25], [-0.25, 0.75]]))
    assert ml.inner_loop([0, 0], [[1.0]], [1], 1.0, 0)["theta"] == approx([0, 0])


def test_metalearn_maml_grad():
    r = ml.maml_grad([0, 0], [[1.0]], [1], [[2.0]], [0], 1.0, 1)
    assert r["theta_adapted"] == approx([0.5, 0.5])
    assert r["grad_query"] == approx([0.817574, 1.635149], abs=1e-6)
    assert r["grad"] == approx([0.204394, 1.021968], abs=1e-6)
    assert ml.maml_grad([0, 0], [[1.0]], [1], [[2.0]], [0], 1.0, 1, order=1)["grad"] == approx([0.817574, 1.635149], abs=1e-6)
    rng = np.random.default_rng(0)                                   # several steps: exact against central differences
    Fs, ys, Fq, yq, th = rng.normal(size=(5, 3)), np.array([1, 0, 1, 0, 0]), rng.normal(size=(7, 3)), rng.integers(0, 2, 7), rng.normal(size=4)
    f = lambda t: ml.query_loss(ml.inner_loop(t, Fs, ys, 0.7, 4)["theta"], Fq, yq)
    num = np.array([(f(th + 1e-6 * e) - f(th - 1e-6 * e)) / 2e-6 for e in np.eye(4)])
    assert ml.maml_grad(th, Fs, ys, Fq, yq, 0.7, 4)["grad"] == approx(num, abs=1e-6)


def test_metalearn_reptile_delta():
    r = ml.reptile_delta([0, 0], [([[1.0]], [1])], 1.0)
    assert r["phi"] == approx([0.5, 0.5]) and r["delta"] == approx([-0.5, -0.5])
    r2 = ml.reptile_delta([0, 0], [([[1.0]], [1]), ([[2.0]], [0])], 1.0)
    assert r2["phi"] == approx([-0.317574, -1.135149], abs=1e-6) and r2["delta"] == approx([0.317574, 1.135149], abs=1e-6)


def test_metalearn_meta_fit():
    task = lambda rng: (np.array([[1.0], [2.0]]), np.array([1, 0]))
    r = ml.meta_fit(task, 1, "maml", iters=1, meta_batch=1, alpha=1.0, steps=1, n_support=1, lr=0.1)
    assert r["theta"] == approx([-0.1, -0.1], abs=1e-6)
    assert r["history"][0] == approx(math.log(1 + math.exp(1.5)), abs=1e-6)   # −ln(1 − σ(1.5)) = 1.701413
    for m in ("fomaml", "reptile"):
        assert ml.meta_fit(task, 1, m, iters=1, meta_batch=1, alpha=1.0, steps=1, n_support=1, lr=0.1)["theta"] == approx(
            [-0.1, -0.1] if m == "fomaml" else [0.1, 0.1], abs=1e-6)


# ── adversarial (19.02.01) ──────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import adversarial as adv  # noqa: E402


def _dense(sizes, seed):
    """A float64 net with non-zero biases, for finite differences."""
    r = np.random.default_rng(seed)
    return [[r.normal(size=(a, b)), r.normal(size=b)] for a, b in zip(sizes[:-1], sizes[1:])]


def _one(*w):
    return [[np.array([[float(v)]]), np.zeros(1)] for v in w]


def test_adversarial_optimal_judge():
    assert adv.optimal_judge([0.6, 0.4, 0], [0.2, 0.4, 0.4]) == approx([0.75, 0.5, 0])
    assert np.isnan(adv.optimal_judge([0.0], [0.0])[0])


def test_adversarial_js_divergence():
    assert adv.js_divergence([1, 0], [0, 1]) == approx(np.log(2)) and adv.js_divergence([3, 1], [3, 1]) == approx(0)
    assert adv.js_divergence([1, 0], [0.5, 0.5]) == approx(0.2158, abs=1e-4)
    p, q = np.array([0.6, 0.4, 0]), np.array([0.2, 0.4, 0.4])      # Goodfellow et al. (2014), eq. 6
    D = adv.optimal_judge(p, q)
    V = np.sum(p[:2] * np.log(D[:2])) + np.sum(q * np.log(1 - D))
    assert V == approx(-np.log(4) + 2 * adv.js_divergence(p, q))


def test_adversarial_wasserstein_1d():
    assert adv.wasserstein_1d([0, 1], [2, 3]) == approx(2) and adv.wasserstein_1d([0, 1], [3, 0]) == approx(1)
    assert adv.wasserstein_1d([0], [0, 1]) == approx(0.5)
    from scipy.stats import wasserstein_distance
    r = np.random.default_rng(0)
    a, b = r.normal(size=50), r.normal(1, 2, size=70)
    assert adv.wasserstein_1d(a, b) == approx(wasserstein_distance(a, b))


def test_adversarial_two_number_game():
    g = adv.two_number_game(1, 0, 0.5, 3)
    assert g.tolist() == [[1, 0], [1, -0.5], [0.75, -1], [0.25, -1.375]]
    assert (adv.two_number_game(1, 0, 0.3, 20) ** 2).sum(1) == approx(1.09 ** np.arange(21))
    alt = adv.two_number_game(1, 0, 0.5, 2000, alternate=True)
    assert alt[1:3].tolist() == [[0.75, -0.5], [0.3125, -0.875]] and np.abs(alt).max() < 1.5
    assert np.abs(adv.two_number_game(1, 0, 0.5, 200, penalty=1.0)[-1]).max() < 1e-6


def test_adversarial_judge_loss_grad():
    w = adv.judge_loss_grad(_one(2), [[1.0]], [[0.0]], "wasserstein", 10)
    assert w["loss"] == approx(-2) and w["penalty"] == approx(10) and w["grads"][0][0][0, 0] == approx(-1 + 20)
    lg = adv.judge_loss_grad(_one(2), [[1.0]], [[0.0]])
    assert lg["loss"] == approx(0.8201, abs=1e-4) and lg["grads"][0][0][0, 0] == approx(-0.1192, abs=1e-4)
    r = np.random.default_rng(0)
    R, F, mix, net = r.normal(size=(6, 4)), r.normal(size=(6, 4)), r.random((6, 1)), _dense([4, 5, 3, 1], 1)
    for loss in ("log", "wasserstein"):
        def f():
            o = adv.judge_loss_grad(net, R, F, loss, 3.0, mix)
            return o["loss"] + o["penalty"]
        num = _numeric_grad(f, [a for layer in net for a in layer])
        for g, n in zip([a for layer in adv.judge_loss_grad(net, R, F, loss, 3.0, mix)["grads"] for a in layer], num):
            assert g == approx(n, abs=1e-6)
    with pytest.raises(ValueError):
        adv.judge_loss_grad(net, R, F, "hinge")


def test_adversarial_maker_loss_grad():
    o = adv.maker_loss_grad(_one(1), _one(1), np.array([[1.0]]))
    assert o["loss"] == approx(0.3133, abs=1e-4) and o["grads"][0][0][0, 0] == approx(-0.2689, abs=1e-4)
    o = adv.maker_loss_grad(_one(1), _one(1), np.array([[1.0]]), "wasserstein")
    assert o["loss"] == approx(-1) and o["grads"][0][0][0, 0] == approx(-1)
    r = np.random.default_rng(2)
    Z, E, s, mk, jd = r.normal(size=(6, 2)), r.normal(size=(6, 4)), r.normal(size=4), _dense([2, 5, 4], 3), _dense([4, 5, 1], 4)
    for loss in ("log", "wasserstein"):
        num = _numeric_grad(lambda: adv.maker_loss_grad(mk, jd, Z, loss, E, s)["loss"], [a for layer in mk for a in layer] + [s])
        o = adv.maker_loss_grad(mk, jd, Z, loss, E, s)
        for g, n in zip([a for layer in o["grads"] for a in layer] + [o["d_log_sd"]], num):
            assert g == approx(n, abs=1e-6)


def test_adversarial_gan_fit():
    x = np.random.default_rng(0).normal(3, 2, size=2000)
    still = adv.gan_fit(x, k=2, hidden=8, steps=5, judge_steps=0, maker_steps=0, every=5)
    zero = adv.gan_fit(x, k=2, hidden=8, steps=0)
    assert np.array_equal(adv.gan_sample(still, 50), adv.gan_sample(zero, 50)) and still["history"]["round"] == [0, 5]
    m = adv.gan_fit(x, k=2, hidden=32, steps=4000, lr=1e-3, anneal=True, every=1000, watch=lambda t, made, _: made.mean())
    assert adv.wasserstein_1d(adv.gan_sample(m, 2000), x) < 0.35 < adv.wasserstein_1d(adv.gan_sample(zero, 2000), x)
    assert m["history"]["value"][-1] == approx(-np.log(4), abs=0.05) and len(m["history"]["watch"]) == 5
    on = adv.gan_fit(x, start=m, steps=20, maker_steps=0)          # only the judge moves, and the first fit is untouched
    assert np.array_equal(on["maker"][0][0], m["maker"][0][0]) and not np.array_equal(on["judge"][0][0], m["judge"][0][0])
    c = adv.gan_fit(x, k=2, hidden=8, steps=5, loss="wasserstein", clip=0.01)
    assert max(np.abs(a).max() for layer in c["judge"] for a in layer) <= 0.01 + 1e-9


def test_adversarial_gan_sample():
    m = adv.gan_fit(np.array([[1.0, 5.0], [3.0, 7.0]]), k=2, hidden=4, steps=0)
    for layer in m["maker"]:
        layer[0][:] = 0
    assert adv.gan_sample(m, 3) == approx(np.tile([2, 6], (3, 1)))
    assert adv.gan_sample(m, Z=np.ones((4, 2))) == approx(np.tile([2, 6], (4, 1)))
    g = adv.gan_fit(np.array([[1.0, 5.0], [3.0, 7.0]]), k=2, hidden=4, steps=0, grain=True)
    for layer in g["maker"]:
        layer[0][:] = 0
    assert adv.gan_sample(g, 20000).std(0) == approx(np.full(2, np.exp(-1.5)), abs=0.01)


def test_adversarial_judge_score():
    m = adv.gan_fit(np.arange(5.0), k=1, hidden=4, steps=0)
    for layer in m["judge"]:
        layer[0][:] = 0
    assert adv.judge_score(m, [1, 2]).tolist() == [0.5, 0.5]
    m["loss"] = "wasserstein"
    assert adv.judge_score(m, [1, 2]).tolist() == [0, 0]


def test_adversarial_cycle_loss_grad():
    o = adv.cycle_loss_grad(_one(0.5), _one(0), _one(1), np.array([[2.0]]), 1.0)
    assert o["fool"] == approx(-3) and o["cycle"] == approx(1)
    assert o["grads_there"][0][0][0, 0] == approx(2) and o["grads_back"][0][0][0, 0] == approx(6)
    X, a, b, j = np.random.default_rng(0).normal(size=(5, 3)), _dense([3, 4, 3], 1), _dense([3, 4, 3], 2), _dense([3, 4, 1], 3)
    for loss in ("log", "wasserstein"):
        def f():
            o = adv.cycle_loss_grad(a, b, j, X, 2.0, loss)
            return o["fool"] + 2 * o["cycle"]
        o = adv.cycle_loss_grad(a, b, j, X, 2.0, loss)
        for net, key in ((a, "grads_there"), (b, "grads_back")):
            for g, n in zip([v for layer in o[key] for v in layer], _numeric_grad(f, [v for layer in net for v in layer])):
                assert g == approx(n, rel=1e-4, abs=1e-5)


def test_adversarial_cycle_fit():
    r = np.random.default_rng(0)                                   # two unpaired piles, the second twice as wide and shifted
    A, B = r.normal(size=(400, 3)), 10 + 2 * r.normal(size=(400, 3))
    m = adv.cycle_fit(A, B, hidden=8, judge_hidden=8, steps=300, judge_steps=1)
    there = adv.cycle_translate(m, A)
    assert there.mean() == approx(10, abs=0.6) and there.std() == approx(2, abs=0.5)
    assert np.mean((adv.cycle_translate(m, there, "A") - A) ** 2) < 0.1


def test_adversarial_cycle_translate():
    m = {"mean": [0.0, 10.0], "sd": [1.0, 2.0], "move": [_one(0), _one(0)]}
    assert adv.cycle_translate(m, [[3.0]]) == approx(np.array([[16.0]]))
    assert adv.cycle_translate(m, [[16.0]], "A") == approx(np.array([[3.0]]))


# ── diffusion (19.03.01) ────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import diffusion as dfn  # noqa: E402

A34, A43 = np.arctan(0.75), np.arctan(4 / 3)                       # cos, sin = 0.8, 0.6 and 0.6, 0.8


def _plain_model(p, seed=None, linear=False, spread=None):
    """A float64 model for finite differences; seed None gives a net of zeros."""
    net = [[np.zeros((p + 8, p)), np.zeros(p)]] if seed is None else _dense([p + 8, 6, p], seed)
    return {"mean": np.zeros(p), "scale": 1.0, "schedule": "cosine", "target": "noise", "linear": linear, "axes": np.eye(p),
            "spread": np.ones(p) if spread is None else np.asarray(spread, float), "net": net, "history": []}


def test_diffusion_noise_angle():
    for s in ("cosine", "line"):
        assert dfn.noise_angle([0, 0.5, 1], s) == approx(np.array([0, np.pi / 4, np.pi / 2]))
    assert dfn.noise_angle(0.5, "linear") == approx(1.2858, abs=1e-4)
    assert np.cos(dfn.noise_angle(1, "linear")) == approx(0.0066, abs=1e-4)
    with pytest.raises(ValueError):
        dfn.noise_angle(0.5, "square")


def test_diffusion_add_noise():
    assert dfn.add_noise(np.array([[2.0]]), A34, 1.0) == approx(np.array([[2.2]]))
    assert dfn.add_noise(np.array([[2.0], [5.0]]), np.array([A34, 0]), 1.0).ravel() == approx([2.2, 5])


def test_diffusion_exact_denoiser():
    assert dfn.exact_denoiser([[0.36]], A34, [[-1.0], [1.0]])[0, 0] == approx(np.tanh(0.8))
    assert dfn.exact_denoiser([[0.3, 9.0]], np.pi / 2, [[1.0, 2], [3, 6]]) == approx(np.array([[2.0, 4.0]]))


def test_diffusion_score_from_clean():
    x, D = 0.36, np.array([[-1.0], [1.0]])
    assert dfn.score_from_clean([[x]], [[0.6640]], A34)[0, 0] == approx(0.4756, abs=1e-4)
    logp = lambda v: np.log(np.exp(-(v - 0.8 * D) ** 2 / 0.72).sum())  # the score is the slope of the log density
    assert dfn.score_from_clean([[x]], dfn.exact_denoiser([[x]], A34, D), A34)[0, 0] == approx((logp(x + 1e-5) - logp(x - 1e-5)) / 2e-5)


def test_diffusion_reverse_step():
    x, c = np.array([[1.0]]), np.array([[0.5]])
    assert dfn.reverse_step(x, c, A43, A34)[0, 0] == approx(0.925)
    assert dfn.reverse_step(x, c, A43, A34, 1.0, np.array([[2.0]]))[0, 0] == approx(0.4 + 0.2953 + 2 * 0.4961, abs=1e-3)
    t, s = 0.7, 0.4                                                 # an Euler step of flow matching, on the unscaled line
    a, b, r = np.arctan2(t, 1 - t), np.arctan2(s, 1 - s), lambda q: np.hypot(1 - q, q)
    y = x * r(t); e = (y - (1 - t) * c) / t
    assert dfn.reverse_step(x, c, a, b) * r(s) == approx(y + (s - t) * (e - c))
    ab, ab2 = np.cos(A43) ** 2, np.cos(A34) ** 2                    # DDPM's posterior mean and variance (Ho et al. 2020, eq. 7)
    al = ab / ab2
    mean = np.sqrt(ab2) * (1 - al) / (1 - ab) * 0.5 + np.sqrt(al) * (1 - ab2) / (1 - ab) * 1.0
    at0, at1 = (dfn.reverse_step(x, c, A43, A34, 1.0, np.array([[z]]))[0, 0] for z in (0.0, 1.0))
    assert at0 == approx(mean) and (at1 - at0) ** 2 == approx((1 - ab2) / (1 - ab) * (1 - al))


def test_diffusion_reverse_walk():
    z = np.random.default_rng(0).normal(size=(4000, 1))
    for s in ("linear", "cosine", "line"):
        for fresh in (0, 1):
            assert dfn.reverse_walk(lambda x, a: np.full_like(x, 3.0), z, 4, s, fresh) == approx(np.full_like(z, 3.0))
    gauss = lambda x, a: 0.25 * np.cos(a) * x / (0.25 * np.cos(a) ** 2 + np.sin(a) ** 2)   # data N(0, 0.5²): exact answer
    for fresh in (0, 1):
        assert dfn.reverse_walk(gauss, z, 400, "cosine", fresh).std() == approx(0.5, abs=0.02)
    assert len(dfn.reverse_walk(gauss, z, 5, path=True)) == 6


def test_diffusion_diffusion_loss_grad():
    m, X, e = _plain_model(1), np.array([[2.0]]), np.array([[1.0]])
    assert dfn.diffusion_loss_grad(m, X, [A34], e)["loss"] == approx(0.1024)
    assert dfn.diffusion_loss_grad(m, X, [A34], e, "velocity")["loss"] == approx(0.3136)
    r = np.random.default_rng(1)
    X, e, a = r.normal(size=(7, 3)), r.normal(size=(7, 3)), r.uniform(0, np.pi / 2, 7)
    for target in ("noise", "velocity"):
        for m in (_plain_model(3, 2), _plain_model(3, 2, True, [0.2, 1.0, 1.8])):
            num = _numeric_grad(lambda: dfn.diffusion_loss_grad(m, X, a, e, target)["loss"], [v for layer in m["net"] for v in layer])
            for g, n in zip([v for layer in dfn.diffusion_loss_grad(m, X, a, e, target)["grads"] for v in layer], num):
                assert g == approx(n, abs=1e-6)
    with pytest.raises(ValueError):
        dfn.diffusion_loss_grad(m, X, a, e, "score")


def test_diffusion_diffusion_fit():
    m = dfn.diffusion_fit([[0.0], [2.0]], steps=0)
    assert m["mean"][0] == 1 and m["scale"] == 1 and m["spread"][0] == approx(1)
    r = np.random.default_rng(0)
    X = np.where(r.random((4000, 1)) < 0.5, -1.0, 1.0) + 0.1 * r.normal(size=(4000, 1))    # two groups
    m = dfn.diffusion_fit(X, hidden=64, depth=2, steps=3000, every=1500, watch=lambda i, _: i)
    x = np.array([[0.36]])
    assert dfn.diffusion_clean(m, (x - m["mean"]) / m["scale"], A34)[0, 0] * m["scale"] > 0.4 and m["history"] == [0, 1500, 3000]
    F = dfn.diffusion_sample(m, 2000, 50)
    assert np.mean(np.abs(np.abs(F) - 1) < 0.4) > 0.9 and np.mean(F > 0) == approx(0.5, abs=0.06)


def test_diffusion_diffusion_clean():
    assert dfn.diffusion_clean(_plain_model(2), [[1.0, 2.0]], A34) == approx(np.array([[0.8, 1.6]]))
    m = _plain_model(1, None, True, [0.25])                        # the straight-line part alone is the exact Gaussian answer
    assert dfn.diffusion_clean(m, [[1.0]], A34)[0, 0] == approx(0.25 * 0.8 / (0.25 * 0.64 + 0.36), abs=1e-5)


def test_diffusion_diffusion_loss():
    m = _plain_model(2)
    e2 = np.mean(np.random.default_rng(42).standard_normal((50, 2), dtype=np.float32) ** 2)
    assert dfn.diffusion_loss(m, np.zeros((50, 2)), [A34, 0]) == approx([0.64 * e2, e2], rel=1e-5)


def test_diffusion_diffusion_sample():
    m = {**_plain_model(2), "mean": np.array([5.0, 7.0]), "scale": 2.0}
    assert dfn.diffusion_sample(m, 3, 1) == approx(np.tile([5.0, 7.0], (3, 1)), abs=1e-5)
    assert len(dfn.diffusion_sample(m, 3, 4, path=True)) == 5


# ── boltzmann (19.04.02) ───────────────────────────────────────────────────────────────────────────────────────────
def _rbm3():
    return {"W": np.array([[LN3]]), "b": np.zeros(1), "c": np.zeros(1)}


def _rbm_random(v=4, h=3, seed=0):
    r = np.random.default_rng(seed)
    return {"W": r.normal(size=(v, h)), "b": r.normal(size=v), "c": r.normal(size=h)}


def test_boltzmann_binary_states():
    assert bz.binary_states(2).tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
    with pytest.raises(ValueError):
        bz.binary_states(21)


def test_boltzmann_rbm_init():
    m = bz.rbm_init(np.ones((3, 1)), 2)
    assert m["b"][0] == approx(math.log(7)) and m["W"].shape == (1, 2) and m["c"].tolist() == [0, 0]


def test_boltzmann_rbm_energy():
    assert bz.rbm_energy(_rbm3(), [[1], [1], [0], [0]], [[1], [0], [1], [0]]) == approx([-LN3, 0, 0, 0])


def test_boltzmann_rbm_free_energy():
    assert bz.rbm_free_energy(_rbm3(), [[0], [1]]) == approx([-math.log(2), -math.log(4)])
    m, S, G = _rbm_random(), bz.binary_states(4), bz.binary_states(3)
    brute = [-math.log(sum(math.exp(-bz.rbm_energy(m, [v], [h])[0]) for h in G)) for v in S]
    assert bz.rbm_free_energy(m, S) == approx(brute)


def test_boltzmann_rbm_hidden():
    assert bz.rbm_hidden(_rbm3(), [[1], [0]]).ravel() == approx([0.75, 0.5])


def test_boltzmann_rbm_visible():
    assert bz.rbm_visible(_rbm3(), [[1], [0]]).ravel() == approx([0.75, 0.5])


def test_boltzmann_rbm_log_z():
    assert bz.rbm_log_z(_rbm3()) == approx(math.log(6))
    for v, h in ((4, 3), (3, 5)):                                     # whichever side is listed
        m = _rbm_random(v, h)
        assert bz.rbm_log_z(m) == approx(math.log(np.exp(-bz.rbm_free_energy(m, bz.binary_states(v))).sum()))


def test_boltzmann_rbm_loglik():
    assert bz.rbm_loglik(_rbm3(), [[1], [0]]) == approx([math.log(4 / 6), math.log(2 / 6)])


def test_boltzmann_rbm_moments():
    vh, v, h = bz.rbm_moments(_rbm3())
    assert (vh[0, 0], v[0], h[0]) == approx((0.5, 2 / 3, 2 / 3))
    a, b = bz.rbm_moments(_rbm_random(4, 3)), bz.rbm_moments(bz._flip(_rbm_random(4, 3)))
    assert a[0] == approx(b[0].T) and a[1] == approx(b[2]) and a[2] == approx(b[1])


def test_boltzmann_rbm_gibbs():
    m = {"W": np.zeros((2, 1)), "b": np.full(2, 50.0), "c": np.zeros(1)}
    assert bz.rbm_gibbs(m, np.zeros((5, 2)), 1, np.random.default_rng(0)).tolist() == [[1, 1]] * 5
    V = bz.rbm_gibbs(_rbm3(), np.zeros((40000, 1)), 1, np.random.default_rng(0))
    assert V.mean() == approx(0.625, abs=0.01)


def test_boltzmann_rbm_kernel():
    assert bz.rbm_kernel(_rbm3())[:, 1] == approx([0.625, 0.6875])
    m = _rbm_random()
    T, p = bz.rbm_kernel(m), np.exp(bz.rbm_loglik(m, bz.binary_states(4)))
    assert T.sum(1) == approx(np.ones(16)) and p @ T == approx(p)


def test_boltzmann_rbm_cd_grad():
    g = bz.rbm_cd_grad(_rbm3(), [[1]])
    assert (g["W"][0, 0], g["b"][0], g["c"][0]) == approx((0.25, 1 / 3, 1 / 12))
    assert all(np.all(v == 0) for v in bz.rbm_cd_grad(_rbm3(), [[1]], [[1]]).values())
    m, V = _rbm_random(), bz.binary_states(4)[[1, 6, 6, 15]]
    num = _numeric_grad(lambda: bz.rbm_loglik(m, V).mean(), [m["W"], m["b"], m["c"]])
    for q, n in zip("Wbc", num):
        assert bz.rbm_cd_grad(m, V)[q] == approx(n, abs=1e-6)


def test_boltzmann_rbm_fit():
    V = np.array([[1.0], [1], [1], [0]])
    still = bz.rbm_fit(V, 1, lr=0.0, n_epochs=2)
    assert still["b"][0] == bz.rbm_init(V, 1)["b"][0]
    m = bz.rbm_fit(V, 1, "exact", lr=1.0, n_epochs=300, batch_size=4, anneal=False,
                   start={"W": np.zeros((1, 1)), "b": np.array([-2.0]), "c": np.zeros(1)})
    assert np.exp(bz.rbm_loglik(m, [[1]]))[0] == approx(0.75, abs=1e-3)
    r = np.random.default_rng(0)
    z = (r.random((600, 1)) < 0.5) * 1.0
    P = np.abs(z - (r.random((600, 4)) < 0.1))                         # four tiles that light together
    for how in ("cd", "pcd", "exact"):
        h = bz.rbm_fit(P, 2, how, k=1, lr=0.5, n_epochs=60, V_val=P, every=30)["history"]
        assert h.shape == (3, 4) and h[-1, 1] > h[0, 1] + 0.5 and h[-1, 1] == approx(h[-1, 2])
    with pytest.raises(ValueError):
        bz.rbm_fit(V, 1, "guess")


def test_boltzmann_rbm_label_prob():
    m = {"W": np.full((2, 1), LN3), "b": np.zeros(2), "c": np.zeros(1)}
    assert bz.rbm_label_prob(m, [[1], [0]]) == approx([10 / 14, 4 / 6])


def test_boltzmann_rbm_sample():
    m = {"W": np.zeros((2, 1)), "b": np.array([50.0, -50.0]), "c": np.zeros(1)}
    assert bz.rbm_sample(m, 4).tolist() == [[1, 0]] * 4
    for v, h in ((3, 2), (2, 3)):
        m = _rbm_random(v, h)
        assert bz.rbm_sample(m, 40000).mean(0) == approx(bz.rbm_moments(m)[1], abs=0.01)


def test_boltzmann_rbm_aggregate():
    assert bz.rbm_aggregate(_rbm3(), [[1], [0]]) == approx([0.375, 0.625])
    m, V = _rbm_random(), bz.binary_states(4)
    q = bz.rbm_aggregate(m, V)
    assert q.sum() == approx(1) and q @ bz.binary_states(3) == approx(bz.rbm_hidden(m, V).mean(0))


def test_boltzmann_dbn_fit():
    V = (np.random.default_rng(0).random((60, 4)) < 0.5) * 1.0
    a = bz.dbn_fit(V, [3, 2], n_epochs=3)
    assert [m["W"].shape for m in a] == [(4, 3), (3, 2)]
    assert bz.dbn_fit(V, [3], n_epochs=3)[0]["W"] == approx(bz.rbm_fit(V, 3, n_epochs=3)["W"])


def test_boltzmann_dbn_loglik():
    assert bz.dbn_loglik([_rbm3(), bz._flip(_rbm3())], [[1]])[0] == approx(math.log(4 / 6))
    a, b, S = _rbm_random(4, 3), _rbm_random(3, 2, 1), bz.binary_states(4)
    assert np.exp(bz.dbn_loglik([a, b], S)).sum() == approx(1)
    G = bz.binary_states(3)
    pv = [sum(np.exp(bz.rbm_loglik(b, [h])[0]) * np.prod(np.where(v == 1, q, 1 - q)) for h, q in zip(G, bz.rbm_visible(a, G))) for v in S]
    assert np.exp(bz.dbn_loglik([a, b], S)) == approx(np.array(pv))
    assert bz.dbn_loglik([a], S, prior=bz.rbm_loglik(b, G)) == approx(bz.dbn_loglik([a, b], S))


def test_boltzmann_dbn_label_prob():
    m = {"W": np.full((2, 1), LN3), "b": np.zeros(2), "c": np.zeros(1)}
    assert bz.dbn_label_prob([m], [[1]])[0] == approx(10 / 14)
    assert bz.dbn_label_prob([m, bz._flip(m)], [[1], [0]]) == approx([10 / 14, 4 / 6])


def test_boltzmann_dbn_network():
    from shared.methods.networks import mlp_predict_proba
    L = bz.dbn_network([_rbm3()])
    assert L[0][0].tolist() == [[[LN3]]] and mlp_predict_proba(L, [[1.0], [0.0]])[0] == approx([0.5, 0.5])
    with pytest.raises(ValueError):
        bz.dbn_network([])


def test_boltzmann_network_tune():
    X, y = np.array([[0.0], [1], [0], [1]]), np.array([0, 1, 0, 1])
    L = bz.dbn_network([_rbm3()])
    f = bz.network_tune(L, X, y, lr=0.0, n_sweeps=3)
    assert f["loss"] == approx(np.full(4, math.log(2)))
    f = bz.network_tune(L, X, y, lr=0.05, n_sweeps=300, X_val=X, y_val=y)
    assert f["loss"][-1] < 0.1 and f["best"] == 300 and np.all(L[1][0] == 0)
    top = bz.network_tune(L, X, y, lr=0.05, n_sweeps=50, top_only=True)["layers"]
    assert top[0][0] == approx(L[0][0]) and top[1][0].any()


# ─────────────────────────── dyngraph (20.02.01) ───────────────────────────
from shared.methods import dyngraph as dyg  # noqa: E402


def _dyn_case(S=2, n=5, T=7, C=3, K=2, H=4):
    r = np.random.default_rng(0)
    stream = np.array([[r.choice(n, 2, replace=False) for _ in range(T)] for _ in range(S)])
    y = r.integers(C, size=(S, n))
    known = np.eye(C)[y] * (np.arange(n) < 2)[None, :, None]
    target = np.where(stream < 2, -1, np.take_along_axis(y[:, None, :], stream.reshape(S, 1, -1), 2).reshape(S, T, 2))
    return stream, known, np.eye(K)[r.integers(K, size=(S, n))], target, dyg.tgn_init(K, C, H, seed=1)


def _dyn_numeric(f, p, grads):
    for k, a in p.items():
        for ix in list(np.ndindex(a.shape))[::max(a.size // 12, 1)]:
            keep = a[ix]
            a[ix] = keep + 1e-5; hi = f()
            a[ix] = keep - 1e-5; lo = f()
            a[ix] = keep
            assert grads[k][ix] == approx((hi - lo) / 2e-5, abs=1e-6)


def test_dyngraph_tgn_init():
    p = dyg.tgn_init(2, 3, 4)
    assert p["W"].shape == (9, 12) and sum(v.size for v in p.values()) == 183


def test_dyngraph_tgn_run():
    p = {"W": np.zeros((5, 6)), "U": np.zeros((2, 6)), "b": np.zeros(6), "V": np.eye(2), "c": np.zeros(2)}
    p["W"][:2, 4:], p["W"][2:4, 4:] = np.eye(2), np.eye(2)
    stream, known, types = np.array([[1, 0], [2, 1]]), np.array([[1.0, 0], [0, 0], [0, 0]]), np.ones((3, 1))
    o = dyg.tgn_run(stream, known, types, p)
    m1 = math.tanh(1) / 2
    assert o["logits"][0, 0] == approx([m1, 0]) and m1 == approx(0.380797, abs=1e-6)
    assert o["M"][2] == approx([math.tanh(m1) / 2, 0]) and o["M"][2, 0] == approx(0.181700, abs=1e-6)
    assert dyg.tgn_run(stream, known, types, p, relay=False)["M"][2] == approx([0, 0])
    assert dyg.tgn_run(stream, known, types, p, memory=False)["M"][1] == approx([0, 0])   # its last partner, unit 2, has no known class
    s, k, ty, _, q = _dyn_case()
    both = dyg.tgn_run(s, k, ty, q)["logits"]
    assert both[1] == approx(dyg.tgn_run(s[1], k[1], ty[1], q)["logits"])


@pytest.mark.parametrize("memory,relay", [(True, True), (True, False), (False, True)])
def test_dyngraph_tgn_loss_grad(memory, relay):
    s, k, ty, y, p = _dyn_case()
    f = lambda: dyg.tgn_loss_grad(s, k, ty, y, p, memory, relay)["loss"]
    _dyn_numeric(f, p, dyg.tgn_loss_grad(s, k, ty, y, p, memory, relay)["grads"])
    zero = {q: 0 * v for q, v in dyg.tgn_init(2, 5, 4).items()}
    known5 = np.concatenate([k, np.zeros(k.shape[:2] + (2,))], 2)
    assert dyg.tgn_loss_grad(s, known5, ty, y, zero)["loss"] == approx(math.log(5))


def test_dyngraph_tgn_fit():
    s, k, ty, y, _ = _dyn_case(S=8)
    f = dyg.tgn_fit(s, k, ty, y, hidden=4, epochs=0, seed=1)
    assert all(f["params"][q] == approx(v) for q, v in dyg.tgn_init(2, 3, 4, 1).items())
    f = dyg.tgn_fit(s, k, ty, y, hidden=4, epochs=80, lr=0.05)
    assert f["loss"][-1] < math.log(3) and len(f["loss"]) == 80


def test_dyngraph_stream_filter():
    known = np.zeros((3, 5)); known[0, 2] = 1
    o = dyg.stream_filter([[1, 0], [2, 1]], known)
    assert o["proba"][0, 0] == approx([.05, .05, .8, .05, .05]) and o["proba"][1, 0, 2] == approx(0.65)
    assert o["final"][0] == approx(known[0])
    assert dyg.stream_filter([[1, 0], [2, 1]], known, relay=False)["final"][2] == approx(np.full(5, 0.2))
    assert dyg.stream_filter([[1, 0], [1, 2]], known, move=1.0)["final"][1] == approx(np.full(5, 0.2))


def test_dyngraph_path_tables():
    links, types = [(0, 2), (1, 2), (1, 3)], [0, 0, 1, 0]
    a, b = (P.toarray() for P in dyg.path_tables(links, types, 2))
    want = np.zeros((4, 4)); want[0, 1] = want[1, 0] = 1
    assert b == approx(want)
    want = np.zeros((4, 4)); want[2, 3] = want[3, 2] = 1
    assert a == approx(want)
    assert dyg.path_tables(links, types, 2, typed=False)[0].toarray() == approx(a + b)
    one = dyg.path_tables(links, types, 2, steps=1)
    assert one[1].toarray()[:, 2] == approx([1, 1, 0, 0]) and one[1].toarray().sum() == 2


def test_dyngraph_rgcn_init():
    assert dyg.rgcn_init(6, 5, 5, 16)["W"].size == 480
    p = dyg.rgcn_init(6, 5, 5, 16, bases=1)
    assert p["B"].size + p["a"].size == 86 and np.all(p["a"] == 1)


def test_dyngraph_rgcn_forward():
    p = {"B": np.ones((1, 2, 1)), "a": np.array([[1.0], [3]]), "b": np.zeros(1), "V": np.array([[1.0, -1]]), "c": np.zeros(2)}
    o = dyg.rgcn_forward([[[1, 0]], [[0, 1]]], p)
    assert o["H"] == approx(np.array([[4.0]])) and o["out"] == approx(np.array([[4.0, -4]]))


@pytest.mark.parametrize("bases", [None, 1, 2])
def test_dyngraph_rgcn_loss_grad(bases):
    r = np.random.default_rng(0)
    F, y, p = r.normal(size=(3, 8, 4)), r.integers(3, size=8), dyg.rgcn_init(3, 4, 3, 5, bases)
    _dyn_numeric(lambda: dyg.rgcn_loss_grad(F, y, p, 0.1)["loss"], p, dyg.rgcn_loss_grad(F, y, p, 0.1)["grads"])
    p["V"][:] = 0
    assert dyg.rgcn_loss_grad(F, y, p)["loss"] == approx(math.log(3))


def test_dyngraph_rgcn_fit():
    r = np.random.default_rng(0)
    y = r.integers(3, size=90)
    F = np.stack([np.eye(3)[y], np.eye(3)[r.integers(3, size=90)]])
    f = dyg.rgcn_fit(F, y, bases=1, epochs=300)
    a = np.abs(f["params"]["a"]).ravel()
    assert a[0] > a[1] and f["loss"][-1] < 0.2
    assert dyg.rgcn_fit(F, y, epochs=0)["params"]["W"] == approx(dyg.rgcn_init(2, 3, 3)["W"])


# ── transformers (18.02.01) ─────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import transformers as tfm  # noqa: E402


def _plus_one(n=600, T=6, top=9, seed=0):
    """Notes that count up by one from a random start; 0 at the end where the count would pass top."""
    first = np.random.default_rng(seed).integers(1, top, n)[:, None]
    W = first + np.arange(T)
    return np.where(W <= top, W, 0)


def test_transformers_reading_mask():
    keys = [[5, 6, 0]]
    assert tfm.reading_mask(keys, 3, True)[0, 0].astype(int).tolist() == [[1, 0, 0], [1, 1, 0], [1, 1, 0]]
    assert tfm.reading_mask(keys, 3)[0, 0].astype(int).tolist() == [[1, 1, 0]] * 3


def test_transformers_shift_right():
    X, Y = tfm.shift_right([[7, 8, 0]], 9)
    assert X.tolist() == [[9, 7, 0]] and Y.tolist() == [[7, 8, 0]]


def test_transformers_transformer_init():
    size = lambda net: sum(v.size for v in net["p"].values())
    dec, enc = (tfm.transformer_init(5, 5, k, hidden=2, heads=1, blocks=1) for k in ("decoder", "encoder"))
    assert size(dec) == size(enc) == 97 and dec["causal"] and not enc["causal"]
    with pytest.raises(ValueError):
        tfm.transformer_init(5, 5, "encdec", hidden=2, heads=1)
    with pytest.raises(ValueError):
        tfm.transformer_init(5, 5, hidden=3, heads=1)


def test_transformers_body_weights():
    assert tfm.body_weights(tfm.transformer_init(5, 5, hidden=2, heads=1, blocks=1)) == 70


def test_transformers_transformer_forward():
    a, b = np.array([[1, 2, 3, 4]]), np.array([[1, 2, 3, 5]])
    for kind, still in (("decoder", True), ("encoder", False)):
        net = tfm.transformer_init(5, 5, kind, hidden=4, dtype=float)
        za, zb = (tfm.transformer_forward(net, x)["z"][0, :3] for x in (a, b))
        assert np.array_equal(za, zb) == still
        blank = tfm.transformer_forward(net, np.c_[a, [[0]]])["z"][0, :4]                 # a blank at the end changes nothing
        assert blank == approx(tfm.transformer_forward(net, a)["z"][0])
    net = tfm.transformer_init(5, 5, "encdec", hidden=4, source=3, dtype=float)
    out = tfm.transformer_forward(net, a, np.array([[2, 3, 0]]))
    assert out["cross"][0].shape == (1, 2, 4, 3) and out["cross"][0][..., 2] == approx(0)
    with pytest.raises(ValueError):
        tfm.transformer_forward(net, a)


def test_transformers_transformer_word_loss():
    net = tfm.transformer_init(5, 5, hidden=4)
    net["p"]["O"][:] = 0
    loss = tfm.transformer_word_loss(net, [[1, 2, 0]], [[2, 3, 0]])
    assert loss[0, :2] == approx(np.log(5)) and np.isnan(loss[0, 2])


def test_transformers_transformer_loss_grad():
    X, Y, S = np.array([[1, 2, 5, 3], [3, 2, 4, 0]]), np.array([[2, 0, 1, 3], [2, 1, 0, 0]]), np.array([[1, 2, 3], [3, 1, 0]])
    net = tfm.transformer_init(5, 3, hidden=4)
    net["p"]["O"][:] = 0
    g = tfm.transformer_loss_grad(net, X, Y)
    assert g["loss"] == approx(np.log(3)) and g["grads"]["o"] == approx([1 / 3 - 0.4, 1 / 3 - 0.4, 1 / 3 - 0.2], abs=1e-6)
    for kind in ("encoder", "decoder", "encdec"):                                          # every slope against numerical slopes
        s = S if kind == "encdec" else None
        net = tfm.transformer_init(5, 3, kind, hidden=4, source=3 * (kind == "encdec"), seed=1, dtype=float)
        got, names = tfm.transformer_loss_grad(net, X, Y, s)["grads"], list(net["p"])
        num = _numeric_grad(lambda: tfm.transformer_loss_grad(net, X, Y, s)["loss"], [net["p"][k] for k in names])
        assert set(got) == set(names) and all(np.allclose(got[k], b, atol=1e-6) for k, b in zip(names, num)), kind
        assert set(tfm.transformer_loss_grad(net, X, Y, s, ("O", "o"))["grads"]) == {"O", "o"}


def test_transformers_transformer_fit():
    (X, Y), (Xv, Yv) = (tfm.shift_right(_plus_one(seed=s), 10) for s in (0, 1))
    Y, Yv = np.where(np.arange(6) > 0, Y, 0), np.where(np.arange(6) > 0, Yv, 0)            # the first number cannot be foretold
    net = tfm.transformer_init(10, 9, hidden=16)
    same = tfm.transformer_fit(net, X, Y, Xv, Yv, steps=0)
    assert same["best"] == 0 and all(np.array_equal(same["net"]["p"][k], v) for k, v in net["p"].items())
    head = tfm.transformer_fit(net, X, Y, steps=5, train=("O", "o"))["net"]["p"]
    assert all(np.array_equal(head[k], v) != (k in ("O", "o")) for k, v in net["p"].items())
    fit = tfm.transformer_fit(net, X, Y, Xv, Yv, steps=300, lr=0.01)
    assert fit["val"].min() < 0.05 and fit["best"] in fit["at"]


def test_transformers_transformer_write():
    X, Y = tfm.shift_right(np.array([[1, 2, 3, 4, 5]] * 8), 6)
    net = tfm.transformer_fit(tfm.transformer_init(6, 5, hidden=16), X, Y, steps=200, lr=0.01)["net"]
    words, chance = tfm.transformer_write(net, 6, 5, n=2)
    assert words.tolist() == [[1, 2, 3, 4, 5]] * 2 and chance.min() > 0.9
    assert tfm.transformer_write(net, 6, 5, prefix=[[1, 2]])[0].tolist() == [[3, 4, 5]]
    assert tfm.transformer_write(net, 6, 5, n=3, seed=0)[0].shape[0] == 3


# ── vision (18.03.01) ───────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import vision as vi  # noqa: E402

_VI_X = np.random.default_rng(0).random((3, 4, 8))
_VI_KINDS = ({}, {"extra": 2}, {"window": 2}, {"window": 2, "shift": True})


def _vit(**kw):
    return vi.vit_init(**{"grid": (2, 4), "out": 3, "patch": 2, "hidden": 4, "seed": 1, "dtype": float} | kw)


def test_vision_patchify():
    assert vi.patchify([[[1, 2, 3, 4], [5, 6, 7, 8]]], 2).tolist() == [[[1, 2, 5, 6], [3, 4, 7, 8]]]
    with pytest.raises(ValueError):
        vi.patchify(np.zeros((1, 3, 4)), 2)


def test_vision_window_plan():
    order, may = vi.window_plan((2, 4), 2)
    assert order.tolist() == [[0, 1, 4, 5], [2, 3, 6, 7]] and may.all()
    order, may = vi.window_plan((2, 4), 2, 1)
    assert order[0].tolist() == [5, 6, 1, 2] and may[0].tolist() == [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]]
    assert sorted(order.ravel()) == list(range(8))
    with pytest.raises(ValueError):
        vi.window_plan((3, 4), 2)


def test_vision_reach():
    still, moved, whole = (vi.reach(_vit(**kw)) for kw in ({"window": 2, "blocks": 4}, {"window": 2, "shift": True}, {}))
    assert np.flatnonzero(still[-1][0]).tolist() == [0, 1, 4, 5]
    assert moved[0][1].sum() == 4 and moved[1][1].all() and whole[0].all()


def test_vision_vit_init():
    size = lambda **kw: sum(v.size for v in vi.vit_init((1, 2), 3, patch=2, hidden=2, heads=1, blocks=1, **kw)["p"].values())
    assert (size(), size(extra=2)) == (93, 106)
    with pytest.raises(ValueError):
        _vit(window=2, extra=1)
    with pytest.raises(ValueError):
        _vit(vocab=5)


def test_vision_vit_forward():
    r = np.random.default_rng(1)
    base, left, right = _VI_X[:1], _VI_X[:1].copy(), _VI_X[:1].copy()
    left[:, :, :4], right[:, :, 4:] = r.random((2, 1, 4, 4))
    both = np.concatenate([left[:, :, :4], right[:, :, 4:]], 2)
    for kw, sums in (({"window": 2, "blocks": 3}, True), ({"window": 2, "shift": True}, False), ({}, False)):
        a, b, c, d = (vi.vit_forward(_vit(**kw), x)["z"] for x in (base, left, right, both))
        assert np.allclose(d + a, b + c, atol=1e-10) == sums                              # one function per window, added up
    net = _vit(patch=None, vocab=5, grid=(1, 4))                                           # blanks at the end of a report change nothing
    assert vi.vit_forward(net, [[1, 2, 0, 0]])["z"] == approx(vi.vit_forward(net, [[1, 2]])["z"])


def test_vision_vit_predict():
    net = _vit(extra=2)
    P = vi.vit_predict(net, _VI_X, batch=2)
    z = vi.vit_forward(net, _VI_X)["z"]
    assert P == approx((np.exp(z) / np.exp(z).sum(-1, keepdims=True)).mean(1))
    net["p"]["O"][:] = 0
    assert vi.vit_predict(net, _VI_X) == approx(1 / 3)


def test_vision_vit_loss_grad():
    Y = np.array([[0, 1], [2, -1], [1, 1]])
    for X, kw in [(_VI_X, k) for k in _VI_KINDS] + [(np.array([[1, 2, 3, 0], [4, 5, 0, 0], [1, 1, 2, 3]]), {"patch": None, "vocab": 5, "grid": (1, 4)})]:
        net = _vit(**kw)
        y, names = Y[:, :max(net["extra"], 1)], list(net["p"])
        got = vi.vit_loss_grad(net, X, y)["grads"]
        num = _numeric_grad(lambda: vi.vit_loss_grad(net, X, y)["loss"], [net["p"][k] for k in names])
        assert set(got) == set(names) and all(np.allclose(got[k], b, atol=1e-6) for k, b in zip(names, num)), kw
        net["p"]["O"][:] = 0
        assert vi.vit_loss_grad(net, X, y)["loss"] == approx(np.log(3))


def test_vision_vit_fit():
    X = np.random.default_rng(2).random((60, 4, 8))
    y = (X[:, :, :4].mean((1, 2)) > X[:, :, 4:].mean((1, 2))).astype(int)
    net = _vit(out=2, hidden=8)
    same = vi.vit_fit(net, X, y, steps=0)["net"]["p"]
    assert all(np.array_equal(same[k], v) for k, v in net["p"].items())
    f = vi.vit_fit(net, X, y, X, y, steps=200, lr=0.01)
    assert (vi.vit_predict(f["net"], X).argmax(1) == y).mean() > 0.9 and f["best"] in f["at"]
    two = vi.vit_fit(_vit(out=2, extra=2), np.stack([X, X[:, ::-1]]), np.stack([np.c_[y, y]] * 2), steps=2)
    assert len(two["loss"]) == 2


def test_vision_clip_loss_grad():
    assert vi.clip_loss_grad(np.eye(2), np.eye(2), np.log(LN3))["loss"] == approx(math.log(4 / 3))
    alike = vi.clip_loss_grad(np.eye(2), np.ones((2, 2)), 0.0)
    assert alike["loss"] == approx(math.log(2)) and alike["S"][:, 0] == approx(alike["S"][:, 1])
    r = np.random.default_rng(0)
    A, B, s = r.normal(size=(4, 3)), r.normal(size=(4, 3)), np.array([0.7])
    g = vi.clip_loss_grad(A, B, 0.7)
    num = _numeric_grad(lambda: vi.clip_loss_grad(A, B, s[0])["loss"], [A, B, s])
    assert np.allclose(g["dA"], num[0], atol=1e-6) and np.allclose(g["dB"], num[1], atol=1e-6) and g["dscale"] == approx(num[2][0], abs=1e-6)


def test_vision_clip_embed():
    assert (vi.clip_embed(_vit(), _VI_X, batch=2) ** 2).sum(1) == approx(1)


def test_vision_clip_fit():
    r = np.random.default_rng(3)
    kind = r.integers(0, 2, 80)
    X = 0.1 * r.random((80, 4, 8))
    X[kind == 0, :, :4] += 0.8
    X[kind == 1, :, 4:] += 0.8
    R = np.where(kind[:, None] == 0, [[1, 3]], [[2, 3]])                                  # "left lesion", "right lesion"
    nets = _vit(out=4, hidden=8), _vit(out=4, hidden=8, patch=None, vocab=3, grid=(1, 2))
    start = vi.clip_fit(*nets, X, R, steps=0)
    assert start["scale"] == approx(-math.log(0.07)) and np.array_equal(start["image"]["p"]["W"], nets[0]["p"]["W"])
    f = vi.clip_fit(*nets, X, R, X, R, steps=100, batch=16, lr=0.01)
    S = vi.clip_embed(f["image"], X) @ vi.clip_embed(f["report"], [[1, 3], [2, 3]]).T
    assert (S.argmax(1) == kind).mean() > 0.95


# ── mixture of experts (18.03.02) ──────────────────────────────────────────────────────────────────────────────────
from shared.methods import experts as moe  # noqa: E402


def _three_experts():
    """The desk of moe_layer's docstring: scores (ln 6, ln 3, 0) for any x; experts x, 10x and −x on x > 0."""
    return dict(G=np.zeros((1, 3)), r=np.log([6.0, 3, 1]), F=np.ones((3, 1, 1)), f=np.zeros((3, 1)), D=np.array([1.0, 10, -1]).reshape(3, 1, 1), g=np.zeros((3, 1)))


def test_experts_gate_shares():
    z = np.log([[6.0, 3, 1]])
    assert moe.gate_shares(z)["share"][0] == approx([.6, .3, .1])
    assert moe.gate_shares(z)["chosen"].tolist() == [[True, False, False]] and moe.gate_shares(z, 2)["chosen"].tolist() == [[True, True, False]]


def test_experts_balance_loss():
    top = np.array([[True, False], [True, False]])
    loss, slope = moe.balance_loss(np.array([[.8, .2], [.6, .4]]), top)
    assert loss == approx(1.4) and slope.tolist() == [[1, 0], [1, 0]]
    assert moe.balance_loss(np.array([[.8, .2], [.2, .8]]), np.eye(2, dtype=bool))[0] == approx(1)


def test_experts_moe_layer():
    p, x = _three_experts(), np.array([[2.0]])
    assert [moe.moe_layer(p, x, k)["out"][0, 0] for k in (1, 2, 3)] == approx([1.2, 7.2, 7.0])
    assert moe.moe_layer(p, x, given=np.array([1]))["out"][0, 0] == approx(20)
    q = dict(p, G=np.array([[1.0, -1, 0]]), r=np.zeros(3))                                              # one parcel of two rows is routed by its mean
    out = moe.moe_layer(q, np.array([[3.0], [-1.0]]), 1, parcel=np.array([0, 0]))
    assert out["chosen"].tolist() == [[True, False, False]] and out["out"][:, 0] == approx([3 * np.e / (np.e + 1 / np.e + 1), 0])


def test_experts_moe_init():
    net = moe.moe_init(5, 2, hidden=2, width=3, heads=1)
    assert sum(v.size for v in net["p"].values()) == 83
    for bad in (dict(k=3), dict(unit="page"), dict(hidden=3)):
        with pytest.raises(ValueError):
            moe.moe_init(5, 2, **bad)


def test_experts_moe_forward():
    X = np.array([[1, 2, 3], [4, 5, 0]])
    for unit in ("word", "note"):
        net = moe.moe_init(5, 3, unit=unit, hidden=4, width=3, dtype=float)
        a, b = moe.moe_forward(net, X), moe.moe_forward(net, np.c_[X, [[0], [0]]])
        assert a["z"] == approx(b["z"]) and a["chosen"].sum() == (5 if unit == "word" else 2)
        net["p"]["D"][:] = 0
        assert moe.moe_forward(net, X)["z"] == approx(moe.moe_forward(net, X, given=np.array([2, 0]))["z"])


def test_experts_moe_chance():
    net = moe.moe_init(5, 3, hidden=4, width=3, dtype=float)
    net["p"]["O"][:], net["p"]["o"][:] = 0, np.log(3)
    assert moe.moe_chance(net, np.array([[1, 2], [3, 0], [4, 5]]), batch=2) == approx([.75] * 3)


@pytest.mark.parametrize("k,unit,fixed", [(1, "word", False), (2, "word", False), (1, "note", False), (3, "note", False), (1, "note", True)])
def test_experts_moe_loss_grad(k, unit, fixed):
    rng = np.random.default_rng(0)
    X, y, given = rng.integers(1, 6, (7, 5)), rng.integers(0, 2, 7), rng.integers(0, 3, 7) if fixed else None
    X[2, 3:] = X[5, 2:] = 0
    net = moe.moe_init(5, 3, k, unit, 4, 3, 2, dtype=float)
    run = lambda: moe.moe_loss_grad(net, X, y, .3, given)
    total, grads = (lambda g: g["loss"] + .3 * g["balance"]), run()["grads"]
    for name, a in net["p"].items():
        for i in list(np.ndindex(a.shape))[::3]:
            old = a[i]
            a[i] = old + 1e-6; up = total(run())
            a[i] = old - 1e-6; down = total(run())
            a[i] = old
            assert grads[name][i] == approx((up - down) / 2e-6, abs=1e-7), (name, i)
    net["p"]["O"][:] = net["p"]["o"][:] = 0
    g = run()
    assert g["loss"] == approx(np.log(2)) and g["grads"]["o"][0] == approx(.5 - y.mean())


def test_experts_moe_fit():
    X = np.random.default_rng(0).integers(1, 9, (600, 5))
    y = (X == 1).any(1).astype(int)
    net = moe.moe_init(8, 3, hidden=8, width=8)
    same = moe.moe_fit(net, X[:500], y[:500], X[500:], y[500:], steps=0)["net"]
    assert all(np.array_equal(same["p"][k], v) for k, v in net["p"].items())
    f = moe.moe_fit(net, X[:500], y[:500], X[500:], y[500:], balance=.01, steps=400, lr=.01)
    assert f["val"].min() < .05 and f["load"].shape == (400, 3) and f["load"].sum(1) == approx(1)


# ── efficient (18.03.03) ───────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import efficient as ef  # noqa: E402
from shared.methods.selfattention import scaled_attention as _whole_table  # noqa: E402


def _record(n=37, d=6, v=3):
    rng = np.random.default_rng(0)
    return rng.normal(size=(n, d)) * 3, rng.normal(size=(n, d)) * 3, rng.normal(size=(n, v))


def test_efficient_flash_attention():
    q, k, v = np.array([[1.0]]), np.log([[2.0], [1], [4], [1]]), np.array([[1.0], [2], [3], [4]])
    assert ef.flash_attention(q, k, v, block=2)[0, 0] == approx(2.5)
    Q, K, V = _record()
    tri = np.tril(np.ones((37, 37), bool))
    for block in (1, 5, 16, 64):
        assert ef.flash_attention(Q, K, V, block) == approx(_whole_table(Q, K, V)["out"])
        assert ef.flash_attention(Q, K, V, block, causal=True) == approx(_whole_table(Q, K, V, mask=tri)["out"])


def test_efficient_window_attention():
    z, v = np.zeros((4, 1)), np.array([[1.0], [2], [3], [6]])
    assert ef.window_attention(z, z, v, 2)[:, 0] == approx([1, 1.5, 2.5, 4.5])
    Q, K, V = _record()
    age = np.arange(37)[:, None] - np.arange(37)
    for block in (1, 5, 64):
        for w in (1, 7, 50):
            assert ef.window_attention(Q, K, V, w, block) == approx(_whole_table(Q, K, V, mask=(age >= 0) & (age < w))["out"])


def test_efficient_probsparse_attention():
    z, v = np.zeros((4, 1)), np.array([[1.0], [2], [3], [6]])
    assert ef.probsparse_attention(z, z, v)[0][:, 0] == approx([3] * 4)
    assert ef.probsparse_attention(z, z, v, causal=True)[0][:, 0] == approx([1, 1.5, 2, 3])
    Q, K, V = _record()
    out, chosen = ef.probsparse_attention(Q, K, V, factor=2)
    assert len(chosen) == 8 and out[chosen] == approx(_whole_table(Q, K, V)["out"][chosen])
    assert np.delete(out, chosen, 0) == approx(np.repeat(V.mean(0)[None], 29, 0))
    assert ef.probsparse_attention(Q, K, V, factor=99, causal=True)[0] == approx(ef.flash_attention(Q, K, V, causal=True))


def test_efficient_linear_attention():
    k, v = np.array([[0.0], [2]]), np.array([[4.0], [8]])
    assert ef.linear_attention(np.zeros((2, 1)), k, v)[:, 0] == approx([7, 7])
    Q, K, V = _record()
    whole = np.concatenate([ef.linear_attention(Q[:i + 1], K[:i + 1], V[:i + 1])[-1:] for i in range(37)])
    for block in (1, 5, 64):
        assert ef.linear_attention(Q, K, V, causal=True, block=block) == approx(whole)


def test_efficient_prompt_join():
    net = tfm.transformer_init(3, 3, hidden=2, heads=1, blocks=1)
    new, X, Y = ef.prompt_join(net, np.ones((2, 2)), [[1, 3]], [[0, 2]])
    assert X.tolist() == [[4, 5, 1, 3]] and Y.tolist() == [[0, 0, 0, 2]]
    assert new["p"]["E"].shape == (6, 2) and net["p"]["E"].shape == (4, 2) and new["p"]["O"] is net["p"]["O"]


def test_efficient_prompt_fit():
    rng = np.random.default_rng(0)
    X = np.repeat(rng.integers(1, 5, (600, 1)), 6, 1)
    net = tfm.transformer_fit(tfm.transformer_init(4, 4, hidden=16), X, X, steps=200, lr=.01)["net"]          # it copies
    before = {k: v.copy() for k, v in net["p"].items()}
    Y = np.zeros_like(X)
    Y[:, -1] = 2
    start = ef.prompt_fit(net, X, Y, X[:50], Y[:50], length=2, steps=0)
    assert all(any(np.array_equal(r, e) for e in net["p"]["E"][1:]) for r in start["prompt"])
    out = ef.prompt_fit(net, X, Y, X[:50], Y[:50], length=2, steps=300, lr=.1)
    assert out["val"].min() < .5 * out["val"][0] and out["prompt"].shape == (2, 16)
    assert all(np.array_equal(net["p"][k], v) for k, v in before.items())


# ── statespace (18.03.04) ───────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import statespace as ssm  # noqa: E402

_SS_KINDS = ({"kind": "fixed"}, {"kind": "selective"}, {"kind": "attention"}, {"kind": "attention", "position": "labels"})
_SS_X, _SS_Y, _SS_W = (np.random.default_rng(s).random((2, 5, c)) for s, c in ((0, 3), (1, 2), (2, 2)))


def _seqnet(**kw):
    return ssm.seq_init(3, 2, **{"hidden": 4, "state": 3, "heads": 2, "seed": 1, "dtype": float} | kw)


def test_statespace_ssm_discretise():
    a, b = ssm.ssm_discretise(np.array([[1.0, 2.0]]), np.log([2.0]))
    assert a == approx(np.array([[1 / 2, 1 / 4]])) and b == approx(np.array([[1 / 2, 3 / 8]]))
    a, b = ssm.ssm_discretise(np.array([[1.0]]), np.zeros(1))
    assert (a.item(), b.item()) == (1, 0)


def test_statespace_ssm_scan():
    one = np.ones((1, 1))
    y, S = ssm.ssm_scan(np.array([8.0, 0, 4])[None, :, None], one, one, one, np.log([2.0]))
    assert y[0, :, 0] == approx([4, 2, 3]) and S[0, -1, 0, 0] == approx(3)
    dt = np.array([np.log(2), 0, np.log(2)])[None, :, None]
    assert ssm.ssm_scan(np.array([8.0, 99, 4])[None, :, None], one, one, one, dt)[0][0, :, 0] == approx([4, 4, 4])
    on = ssm.ssm_scan(np.array([[[4.0]]]), one, one, one, np.log([2.0]), start=np.full((1, 1, 1), 2.0))[0]
    assert on.item() == approx(3)                                                          # going on from the state after 8, 0


def test_statespace_ssm_kernel():
    one = np.ones((1, 1))
    assert ssm.ssm_kernel(one, one, one, np.log([2.0]), 3)[:, 0] == approx([1 / 2, 1 / 4, 1 / 8])
    r = np.random.default_rng(0)
    x, al, B, C, dt = r.normal(size=(1, 9, 2)), 0.1 + r.random((2, 3)), r.normal(size=(2, 3)), r.normal(size=(2, 3)), r.random(2)
    K = ssm.ssm_kernel(al, B, C, dt, 9)
    want = [np.convolve(x[0, :, d], K[:, d])[:9] for d in range(2)]
    assert ssm.ssm_scan(x, al, B, C, dt)[0][0].T == approx(np.array(want))


def test_statespace_seq_init():
    size = lambda kind: sum(v.size for v in ssm.seq_init(1, 1, kind, hidden=2, state=3, rank=1, blocks=1, heads=1)["p"].values())
    assert [size(k) for k in ssm.KINDS] == [87, 95, 55]
    with pytest.raises(ValueError):
        ssm.seq_init(1, 1, "hippo")


def test_statespace_seq_forward():
    X = _SS_X.copy()
    X[:, 3:] += 1
    for kw in _SS_KINDS:
        assert ssm.seq_forward(_seqnet(**kw), X)[:, :3] == approx(ssm.seq_forward(_seqnet(**kw), _SS_X)[:, :3])    # causal
    net = _seqnet(hidden=2, heads=1)
    for k in ("S0", "S1"):
        net["p"][k][:] = 0
    h = _SS_X @ net["p"]["E"]
    sign = np.sign(h[..., :1] - h[..., 1:]) * [1, -1]
    assert np.allclose(ssm.seq_forward(net, _SS_X), sign @ net["p"]["O"], atol=0.02)


def test_statespace_seq_steps():
    net = _seqnet(kind="fixed")
    for k in ("d0", "d1"):
        net["p"][k][:] = np.log(np.e - 1)
    assert all(s.shape == (2, 5, 8) and s == approx(1) for s in ssm.seq_steps(net, _SS_X))
    assert ssm.seq_steps(_seqnet(), _SS_X)[0].std(1).max() > 0
    with pytest.raises(ValueError):
        ssm.seq_steps(_seqnet(kind="attention"), _SS_X)


def test_statespace_seq_loss_grad():
    for kw in _SS_KINDS:                                                                   # every slope against numerical slopes
        net = _seqnet(**kw)
        got, names = ssm.seq_loss_grad(net, _SS_X, _SS_Y, _SS_W)["grads"], list(net["p"])
        num = _numeric_grad(lambda: ssm.seq_loss_grad(net, _SS_X, _SS_Y, _SS_W)["loss"], [net["p"][k] for k in names])
        assert set(got) == set(names) and all(np.allclose(got[k], b, atol=1e-6) for k, b in zip(names, num)), kw
    net["p"]["O"][:] = 0
    g = ssm.seq_loss_grad(net, _SS_X, np.ones((2, 5, 2)), np.ones((2, 5, 2)))
    assert g["loss"] == approx(1) and g["grads"]["o"] == approx([-1, -1])


def test_statespace_seq_fit():
    def flagged(n, seed):
        r = np.random.default_rng(seed)
        v, at, w = r.normal(size=(n, 12)), r.integers(0, 11, n), np.zeros((n, 12, 1))
        w[:, -1] = 1
        X = np.stack([v, np.arange(12) == at[:, None]], 2).astype(np.float32)
        return X, np.repeat(v[np.arange(n), at][:, None, None], 12, 1).astype(np.float32), w.astype(np.float32)
    A, B, net = flagged(500, 0), flagged(200, 1), ssm.seq_init(2, 1, hidden=8, state=2)
    same = ssm.seq_fit(net, *A, *B, epochs=0)
    assert same["best"] == 0 and len(same["val"]) == 1 and all(np.array_equal(same["net"]["p"][k], v) for k, v in net["p"].items())
    fit = ssm.seq_fit(net, *A, *B, epochs=30, lr=0.02)
    assert fit["val"].min() < 0.1 < 0.7 < B[1][:, -1].var()


def test_statespace_seq_stream():
    for kw in _SS_KINDS:
        net, state, out = _seqnet(**kw), None, []
        for t in range(5):
            y, state = ssm.seq_stream(net, _SS_X[:, t], state)
            out.append(y)
        assert np.stack(out, 1) == approx(ssm.seq_forward(net, _SS_X))
    net, state = _seqnet(kind="attention"), None
    for t in range(5):
        _, state = ssm.seq_stream(net, _SS_X[:, t], state, window=3)
    assert state["h"][0][0].shape[2] == 3


def test_statespace_seq_stored():
    one = ssm.seq_init(1, 1, hidden=2, state=3, blocks=1)
    assert ssm.seq_stored(one, 5) == ssm.seq_stored(one, 500) == 12
    assert ssm.seq_stored(ssm.seq_init(1, 1, "attention", hidden=2, blocks=1, heads=1), 10) == 40
    _, state = ssm.seq_stream(one, np.ones((1, 1), np.float32))
    assert state["h"][0].size == 12


# ── automl ──────────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import automl as aml  # noqa: E402


def _am_hand_net():
    """The docstrings' network: width 1, one edge, identity stem and K3, c3 = −0.25, K5 zero, w = 2, b = −1."""
    net = aml.cell_init(1, 1, seed=0)
    eye = np.zeros((1, 1, 3, 3)); eye[0, 0, 1, 1] = 1
    net["K0"], net["c0"], net["K3"], net["c3"] = eye.copy(), np.zeros(1), [eye.copy()], [np.array([-0.25])]
    net["K5"], net["c5"], net["w"], net["b"] = [np.zeros((1, 1, 5, 5))], [np.zeros(1)], np.array([2.0]), np.array([-1.0])
    return net


def test_automl_arch_space():
    assert aml.arch_space(2, 2) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    S = aml.arch_space(3, 4)
    assert len(S) == 64 and S[27] == (1, 2, 3)
    J = aml.arch_space(n_ops=(4, 4, 4, 2))
    assert len(J) == 128 and J[55] == (1, 2, 3, 1)


def test_automl_softmax_rows():
    assert aml.softmax_rows([0, 0, 0, 0]) == approx(np.full((1, 4), 0.25))
    assert aml.softmax_rows([[LN3, 0]]) == approx(np.array([[0.75, 0.25]]))


def test_automl_cell_init():
    net = aml.cell_init(3, 4)
    sizes = [net["K0"].size, net["c0"].size, net["w"].size, net["b"].size] + [a.size for k in ("K3", "c3", "K5", "c5") for a in net[k]]
    assert sum(sizes) == 1701
    used = aml._params(net, (0, 3, 3))
    assert sum(a.size for a in aml._get(net, used)) == 193


def test_automl_cell_forward():
    f = aml.cell_forward(_am_hand_net(), np.array([[[0.0, 1.0], [1.0, 1.0]]]), np.full((1, 4), 0.25))
    assert f["h"][0, :, :, 0] == approx(np.array([[0.1875, 0.6875], [0.6875, 0.6875]]))
    assert f["g"][0, 0] == approx(0.5625) and f["z"][0] == approx(0.125) and f["p"][0] == approx(0.531209, abs=1e-6)


def test_automl_cell_predict_proba():
    assert aml.cell_predict_proba(_am_hand_net(), np.array([[[0.0, 1.0], [1.0, 1.0]]]), np.full((1, 4), 0.25)) == approx([0.531209], abs=1e-6)


def test_automl_cell_loss_grad():
    r = aml.cell_loss_grad(_am_hand_net(), np.array([[[0.0, 1.0], [1.0, 1.0]]]), [1], np.full((1, 4), 0.25), need_mix=True)
    assert r["loss"] == approx(0.632599, abs=1e-6) and r["grads"]["w"] == approx([-0.263695], abs=1e-6)
    assert r["dmix"][0] == approx([-0.468791, 0, -0.937582, -0.703186], abs=1e-6)
    rng = np.random.default_rng(0)                                   # against central differences, every operation in use
    X, y, net, m = rng.random((5, 6, 6)), np.array([1, 0, 1, 0, 1]), aml.cell_init(2, 3, seed=1), aml.softmax_rows(rng.normal(size=(2, 4)))
    g = aml.cell_loss_grad(net, X, y, m, need_mix=True)
    A = net["K5"][0]; num = np.zeros_like(A)
    for i in itertools.product(*map(range, A.shape)):
        old = A[i]; A[i] = old + 1e-6; a = aml.cell_loss_grad(net, X, y, m)["loss"]; A[i] = old - 1e-6; b = aml.cell_loss_grad(net, X, y, m)["loss"]; A[i] = old
        num[i] = (a - b) / 2e-6
    assert g["grads"]["K5"][0] == approx(num, abs=1e-7)
    dm = np.zeros_like(m)
    for i in itertools.product(range(2), range(4)):
        mm = m.copy(); mm[i] += 1e-6; a = aml.cell_loss_grad(net, X, y, mm)["loss"]; mm[i] -= 2e-6; dm[i] = (a - aml.cell_loss_grad(net, X, y, mm)["loss"]) / 2e-6
    assert g["dmix"] == approx(dm, abs=1e-7)


def test_automl_arch_fit():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 20)
    X = rng.uniform(0, 0.2, (40, 5, 5))
    X[y == 1, 2, 2] += 1                                                                  # a lesion is a bright centre pixel
    zero = aml.arch_fit(X, y, (2, 3, 3), epochs=0)
    assert len(zero["loss"]) == 1 and zero["best"] == 0
    fit = aml.arch_fit(X, y, (2, 3, 3), epochs=40)
    assert ((aml.cell_predict_proba(fit["net"], X, fit["mix"]) > 0.5) == y).all()
    start = aml.cell_init(3, 4)
    assert all(np.array_equal(a, b) for a, b in zip(fit["net"]["K3"], start["K3"]))        # unchosen filters never move
    held = aml.arch_fit(X, y, (0, 3, 3), epochs=3, X_val=X[:10], y_val=y[:10])
    assert held["val"].shape == (4,) and 0 <= held["best"] <= 3


def test_automl_darts_step():
    net = _am_hand_net()
    alpha, X = np.zeros((1, 4)), np.array([[[0.0, 1.0], [1.0, 1.0]]])
    sw = {}
    r = aml.darts_step(net, alpha, X, [1], X, [1], sw, {}, lr_w=0.0, lr_a=0.003)                 # lr_w 0: the weights stay
    assert r["dalpha"][0] == approx([0.014650, 0.131847, -0.102548, -0.043949], abs=1e-6)
    assert alpha[0] == approx([-0.003, -0.003, 0.003, 0.003], abs=1e-8)


def test_automl_darts_fit():
    rng = np.random.default_rng(0)
    X, y = rng.random((8, 5, 5)), np.tile([0, 1], 4)
    r = aml.darts_fit(X, y, X, y, epochs=0)
    assert r["mix"] == approx(np.full((3, 4), 0.25)) and r["arch"] == (0, 0, 0) and r["history"].shape == (1, 3, 4)
    r2 = aml.darts_fit(X, y, X, y, epochs=2, batch=4)
    assert r2["history"].shape == (3, 3, 4) and r2["mix"].sum(1) == approx(np.ones(3))


def test_automl_mutate():
    rng = np.random.default_rng(0)
    for _ in range(20):
        c = aml.mutate((0, 0, 0), 4, rng)
        assert sum(a != 0 for a in c) == 1
        d = aml.mutate((3, 3, 3, 1), (4, 4, 4, 2), rng)
        assert sum(a != b for a, b in zip(d, (3, 3, 3, 1))) == 1 and d[3] in (0, 1) and (d[3] == 0 or d[:3] != (3, 3, 3))


def test_automl_evolution_search():
    score = lambda a, rng: sum(o != 3 for o in a)
    r = aml.evolution_search(score, (3, 3, 3), 4, 1)
    assert r["archs"] == [(3, 3, 3)] and r["scores"][0] == 0 and r["pick"] == 0
    f = aml.evolution_search(score, (3, 3, 3), 4, 30, mode="fixed")
    assert all(sum(o != 3 for o in a) <= 1 for a in f["archs"])
    e = aml.evolution_search(score, (3, 3, 3), 4, 30, mode="evolution")
    assert e["scores"][e["pick"]] == 3 and (np.diff(e["scores"][e["best_so_far"]]) >= 0).all()
    rs = aml.evolution_search(score, (3, 3, 3), 4, 5, mode="random", space=aml.arch_space())
    assert len(rs["archs"]) == 5


def test_automl_ensemble_selection():
    r = aml.ensemble_selection(np.array([[0.9, 0.6], [0.2, 0.4]]), [1, 0], size=2)
    assert r["order"] == [0, 0] and r["loss"] == approx([0.164252, 0.164252], abs=1e-6) and r["weights"] == approx([1.0, 0.0])
    assert aml._logloss(np.array([1, 0]), np.array([0.75, 0.30])) == approx(0.322179, abs=1e-6)


# ── jepa (19.05.01) ─────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import jepa as jp  # noqa: E402


def test_jepa_block_masks():
    ctx, tgt = jp.block_masks(1, grid=3, block=2, corner=[(1, 0)])
    assert tgt[0].tolist() == [0, 0, 0, 1, 1, 0, 1, 1, 0] and ctx[0].tolist() == [1, 1, 1, 0, 0, 1, 0, 0, 1]
    c, t = jp.block_masks(50, rng=np.random.default_rng(0))
    assert (t.sum(1) == 4).all() and ((c + t) == 1).all()


def test_jepa_pixel_mask():
    assert jp.pixel_mask([[1, 0, 0, 0]], tok=2)[0].tolist() == [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]


def test_jepa_to_tokens():
    T = jp.to_tokens(np.arange(16.0)[None], tok=2)[0]
    assert T.tolist() == [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]
    m = np.array([[0, 1, 0, 0]])
    assert (jp.to_tokens(jp.pixel_mask(m, tok=2), tok=2)[0] == m[0][:, None]).all()


def test_jepa_layer_norm():
    assert jp.layer_norm([[1.0, 3.0]])[0] == approx([-1, 1], abs=1e-5)
    assert jp.layer_norm([[2.0, 2.0]])[0] == approx([0, 0])


def test_jepa_jepa_loss():
    r = jp.jepa_loss([[[1.0], [3.0]]], [[[0.0], [0.0]]], [[0, 1]])
    assert r["loss"] == approx(9) and r["dP"][0].ravel().tolist() == approx([0, 6]) and r["per_patch"] == approx([9])


def test_jepa_ema_update():
    t, o = [np.array([1.0])], [np.array([3.0])]
    jp.ema_update(t, o, 0.75)
    assert t[0][0] == approx(1.5)
    jp.ema_update(t, o, 0.75)
    assert t[0][0] == approx(1.875)


def test_jepa_jepa_fit():
    X = np.random.default_rng(0).random((20, 8, 8))
    m = jp.jepa_fit(X, steps=0, hidden=5, dim=3, batch=4)
    assert [W.shape for W, _ in m["enc"]] == [(128, 5), (5, 12)] and [W.shape for W, _ in m["pred"]] == [(16, 5), (5, 12)]
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(m["tgt"], m["enc"]))
    assert m["mean"] == approx(X.reshape(20, -1).mean(0)) and m["scale"] == approx(X.std())
    m2 = jp.jepa_fit(X, steps=0, hidden=5, dim=3, batch=4)
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(m["enc"], m2["enc"]))
    f = jp.jepa_fit(X, steps=5, hidden=5, dim=3, batch=4, block=1, snapshots=(0, 5))
    p = jp.jepa_fit(X, "pixels", steps=5, hidden=5, dim=3, batch=4, block=1, snapshots=(0,))
    assert len(f["hist"]["loss"]) == 5 and sorted(f["snap"]) == [0, 5] and "tgt" not in p
    assert np.array_equal(f["snap"][0]["enc"][0][0], p["snap"][0]["enc"][0][0])                  # both arms start alike
    assert not np.array_equal(f["snap"][5]["enc"][0][0], f["snap"][0]["enc"][0][0])


def test_jepa_jepa_encode():
    X = np.random.default_rng(1).random((6, 8, 8))
    m = jp.jepa_fit(X, steps=0, hidden=5, dim=3)
    full = jp.jepa_encode(m, X, pool=None)
    assert full.shape == (6, 12) and jp.jepa_encode(m, X, which="enc", pool=None) == approx(full)
    assert jp.jepa_encode(m, X) == approx(full.reshape(6, 4, 3).mean(1))


def test_jepa_jepa_predict():
    X = np.random.default_rng(2).random((6, 8, 8))
    m = jp.jepa_fit(X, steps=0, hidden=5, dim=3)
    ctx, tgt = jp.block_masks(6, grid=2, block=1, rng=np.random.default_rng(0))
    r = jp.jepa_predict(m, X, ctx, tgt)
    assert r["key"] == approx(jp.layer_norm(jp.jepa_encode(m, X, pool=None).reshape(6, 4, 3)))
    assert r["loss"] == approx(jp.jepa_loss(r["pred"], r["key"], tgt)["per_patch"])
    p = jp.jepa_fit(X, "pixels", steps=0, hidden=5, dim=3)
    assert jp.jepa_predict(p, X, ctx, tgt)["key"] == approx(jp.to_tokens((X.reshape(6, -1) - p["mean"]) / p["scale"]))


# ── attribution (27.03.01) ──────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import attribution as atb  # noqa: E402


def test_attribution_cnn_backprop():
    r = atb.cnn_backprop(_cv_hand_net(), [[[0, 1], [1, 1]]])
    assert r["z"][0] == approx(0.5) and r["maps"][0][0, 0] == approx(np.array([[0, 0.5], [0.5, 0.5]]))
    assert r["dmaps"][0][0, 0] == approx(np.ones((2, 2))) and r["dX"][0] == approx(np.array([[0, 1.0], [1, 1]]))
    rng = np.random.default_rng(4)                                                       # two blocks with pooling, against numerical slopes
    net = cv.cnn_init(((3, 3, 2), (2, 2, 1)), size=10, seed=5)
    for c in net["c"]:
        c += 0.05
    X = rng.uniform(size=(3, 10, 10))
    num = _numeric_grad(lambda: cv.cnn_forward(net, X)["z"].sum(), [X])[0]
    assert np.allclose(atb.cnn_backprop(net, X)["dX"], num, atol=1e-6)


def test_attribution_grad_cam():
    net = _cv_hand_net()
    assert atb.grad_cam(net, [[[0, 1], [1, 1]]])[0] == approx(np.array([[0, 0.5], [0.5, 0.5]]))
    neg = dict(net, w=np.array([-4.0]))
    assert atb.grad_cam(neg, [[[0, 1], [1, 1]]])[0] == approx(np.zeros((2, 2)))
    assert atb.grad_cam(neg, [[[0, 1], [1, 1]]], relu=False)[0] == approx(np.array([[0, -0.5], [-0.5, -0.5]]))
    two = cv.cnn_init(((3, 3, 2), (2, 2, 1)), size=10, seed=6)                           # last block: CAM / positions
    X = np.random.default_rng(6).uniform(size=(2, 10, 10))
    assert atb.grad_cam(two, X, relu=False) * 9 == approx(cv.class_activation_map(two, X))
    assert atb.grad_cam(two, X, block=0).shape == (2, 10, 10) and (atb.grad_cam(two, X, block=0) >= 0).all()


def test_attribution_integrated_gradients():
    net = _cv_hand_net()
    fn = lambda A: (lambda r: (r["z"], r["dX"]))(atb.cnn_backprop(net, A))
    r4 = atb.integrated_gradients(fn, [[[0, 1], [1, 1]]], 0.0, steps=4)
    assert r4["attr"][0] == approx(np.array([[0, 0.5], [0.5, 0.5]])) and r4["gap"][0] == approx(0) and r4["z0"][0] == approx(-1)
    r3 = atb.integrated_gradients(fn, [[[0, 1], [1, 1]]], 0.0, steps=3)
    assert r3["attr"][0, 0, 1] == approx(1 / 3) and r3["gap"][0] == approx(-0.5)


def test_attribution_attention_map():
    a = np.array([[[[0.5, 0.2, 0.3], [0, 1, 0], [0, 0, 1]]]])                             # (n, heads, T', T')
    assert atb.attention_map([a], (1, 2))[0] == approx(np.array([[0.2, 0.3]]))
    A1 = np.array([[[[0.5, 0.25, 0.25], [0, 1, 0], [0, 0, 1]]]])
    A2 = np.array([[[[0, 1, 0], [0, 1, 0], [0, 0, 1]]]])
    assert atb.attention_map([A1, A2], (1, 2), rollout=True)[0] == approx(np.array([[0.5625, 0.0625]]))
    b = np.array([[[[0.5, 0.0, 0.5], [0, 1, 0], [0, 0, 1]]]])
    assert atb.attention_map([np.concatenate([a, b], 1)], (1, 2))[0] == approx(np.array([[0.1, 0.4]]))   # heads averaged
    assert atb.attention_map([a], (1, 3), extra=0)[0] == approx(np.array([[0.5 / 3, 1.2 / 3, 1.3 / 3]]))


def test_attribution_upsample_tokens():
    assert atb.upsample_tokens([[[1, 2]]], 2)[0].tolist() == [[1, 1, 2, 2], [1, 1, 2, 2]]


def test_attribution_pixel_auc():
    assert atb.pixel_auc([[[3, 1], [2, 2]]], [[[1, 0], [0, 1]]])[0] == approx(0.875)
    out = atb.pixel_auc([[[1, 1], [1, 1]], [[1, 2], [3, 4]]], [[[1, 0], [0, 0]], [[0, 0], [0, 0]]])
    assert out[0] == approx(0.5) and np.isnan(out[1])
    rng = np.random.default_rng(7)                                                       # against evaluation.auc_midrank
    M, Y = rng.integers(0, 4, (1, 5, 5)).astype(float), (rng.random((1, 5, 5)) < 0.3)
    assert atb.pixel_auc(M, Y)[0] == approx(ev.auc_midrank(Y.ravel().astype(int), M.ravel()))


def test_attribution_peak_in_mask():
    assert atb.peak_in_mask([[[3, 1], [3, 2]]], [[[1, 0], [0, 0]]])[0] == approx(0.5)
    assert atb.peak_in_mask([[[1, 1], [1, 1]]], [[[1, 0], [0, 0]]])[0] == approx(0.25)
    assert atb.peak_in_mask([[[0, 5], [1, 2]]], [[[0, 1], [0, 0]]])[0] == approx(1)


def test_attribution_top_pixels():
    assert atb.top_pixels([[[3, 1], [2, 0]]], 2)[0].tolist() == [[True, False], [True, False]]
    assert not atb.top_pixels([[[3, 1], [2, 0]]], 0).any()
    T = atb.top_pixels(np.zeros((50, 2, 2)), 1)                                           # ties: one pixel each, chosen at random
    assert (T.reshape(50, -1).sum(1) == 1).all() and len({tuple(t.ravel()) for t in T}) > 1
    assert atb.top_pixels([[[1, 1], [0, 0]], [[0, 0], [5, 4]]], [1, 2]).reshape(2, -1).sum(1).tolist() == [1, 2]


# ── mechanistic (27.03.02) ──────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import mechanistic as mi  # noqa: E402


def test_mechanistic_neuron_lines():
    W = np.array([[[6.0, 0.0], [6.0, -4.0]]])                                              # (starts, in, out): w = (6, 6) and (0, -4)
    r = mi.neuron_lines([[W, np.array([[[-3.0, 2.0]]])]])
    assert r["angle"] == approx([45, -90]) and r["offset"] == approx([3 / (6 * math.sqrt(2)), -0.5])
    assert r["slope"] == approx([math.sqrt(72), 4]) and r["from_diagonal"] == approx([0, 45]) and r["from_axis"] == approx([45, 0])
    with pytest.raises(ValueError):
        mi.neuron_lines([[np.ones((1, 3, 2)), np.zeros((1, 1, 2))]])


def test_mechanistic_activation_max():
    net = [[np.array([[[6.0], [6.0]]]), np.array([[[-3.0]]])], [np.array([[[1.0]]]), np.array([[[0.0]]])]]
    r = mi.activation_max(net, 1, 0, -1, 1)
    assert r["x"] == approx([1, 1]) and r["h"] == approx(1 / (1 + math.exp(-9))) and r["path"][0] == approx([0, 0])
    xor = [[np.array([[[6.0, -6.0], [-6.0, 6.0]]]), np.full((1, 1, 2), -3.0)], [np.array([[[8.0], [8.0]]]), np.array([[[-4.0]]])]]
    out = mi.activation_max(xor, 2, 0, 0, 1, x0=[0.6, 0.4])                                   # the output neuron: towards (1, 0)
    assert out["x"] == approx([1, 0]) and out["h"] == approx(nn.mlp_predict_proba(xor, [[1, 0]])[0, 0])


def test_mechanistic_top_patients():
    assert mi.top_patients([[0.1, 0.9], [0.8, 0.2], [0.5, 0.5]], 2).tolist() == [[1, 2], [0, 2]]
    assert mi.top_patients([[1, 0], [1, 0]], 1).tolist() == [[0], [0]]                       # ties by patient order


def test_mechanistic_linear_probe():
    H, c = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float), np.array([0, 1, 0, 1])
    r = mi.linear_probe(H, c, H, c)
    assert r["direction"] == approx([0, 1], abs=1e-9) and r["auc"] == approx(1.0)
    assert mi.linear_probe(H, 1 - c, H, 1 - c)["direction"] == approx([0, -1], abs=1e-9)
    rng = np.random.default_rng(3)                                                          # a concept the layer does not hold: AUC near 0.5
    Z = rng.normal(size=(400, 2))
    assert abs(mi.linear_probe(Z[:200], rng.integers(0, 2, 200), Z[200:], rng.integers(0, 2, 200))["auc"] - 0.5) < 0.1


def test_mechanistic_remove_direction():
    assert mi.remove_direction([[1, 2], [3, 4]], [1, 0], [2, 3]).tolist() == [[2, 2], [2, 4]]
    H, u, v = np.random.default_rng(4).normal(size=(5, 3)), np.array([1.0, -1, 0]), np.array([1.0, 1, 2])   # v ⊥ u: readout unchanged
    assert mi.remove_direction(H, u) @ v == approx(H @ v)
    assert mi.remove_direction(H, 3 * u) @ u == approx(np.full(5, (H.mean(0) @ u)))            # flat along u; u's length does not matter


def test_mechanistic_switch_forward():
    xor = [[np.array([[[6.0, -6.0], [-6.0, 6.0]]]), np.full((1, 1, 2), -3.0)], [np.array([[[8.0], [8.0]]]), np.array([[[-4.0]]])]]
    p = mi.switch_forward(xor, [[1, 0], [0, 0]])
    assert p[0] == approx([1 / (1 + math.exp(-4)), 1 / (1 + math.exp(4))])
    sharp = [[xor[0][0] * 100, xor[0][1] * 100], xor[1]]                                     # very sharp neurons: switches = network
    assert mi.switch_forward(sharp, [[1, 0], [0, 1], [0.2, 0.9]]) == approx(nn.mlp_predict_proba(sharp, [[1, 0], [0, 1], [0.2, 0.9]]))


def test_mechanistic_switch_gap():
    xor = [[np.array([[[6.0, -6.0], [-6.0, 6.0]]]), np.full((1, 1, 2), -3.0)], [np.array([[[8.0], [8.0]]]), np.array([[[-4.0]]])]]
    g = mi.switch_gap(xor, [[1, 0], [0, 0]])
    assert g["switch_logit"][0] == approx([4, -4]) and g["net_logit"][0] == approx([3.621580, -3.241186], abs=1e-6)
    assert g["bound"][0] == approx([0.380394, 0.758814], abs=1e-6)
    sig = lambda z: 1 / (1 + np.exp(-z))                                                   # agrees with switch_forward and the network
    assert sig(g["switch_logit"]) == approx(mi.switch_forward(xor, [[1, 0], [0, 0]])) and sig(g["net_logit"]) == approx(nn.mlp_predict_proba(xor, [[1, 0], [0, 0]]))
    net, X = nn.mlp_init([2, 4, 1], 3, spread=8.0, seed=5), np.random.default_rng(6).uniform(-1, 1, (200, 2))   # the bound always holds
    r = mi.switch_gap(net, X)
    assert (np.abs(r["net_logit"] - r["switch_logit"]) <= r["bound"] + 1e-12).all()
    safe = r["bound"] < np.abs(r["switch_logit"])
    assert ((r["net_logit"] > 0) == (r["switch_logit"] > 0))[safe].all()
    with pytest.raises(ValueError):
        mi.switch_gap(nn.mlp_init([2, 3, 3, 1], 1, seed=1), X)


# ── deepforecast (22.04.01) ─────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import deepforecast as dfc  # noqa: E402


def test_deepforecast_pinball():
    assert dfc.pinball([40, 40], 43, [0.9, 0.1]) == approx([2.7, 0.3]) and dfc.pinball([40], 37, [0.9]) == approx([0.3])


def test_deepforecast_count_loss():
    one = np.log(np.expm1(0.999))                                       # softplus of this is 0.999, so the SD is 1
    loss, d, mu, sd = dfc.count_loss("gaussian", np.array(4.0), np.array(1.0), np.array([0, one]), np.array(5.0))
    assert (loss, mu, sd) == approx((0.5 + 0.5 * np.log(2 * np.pi), 4, 1)) and d[0] == approx(-1) and d[1] == approx(0, abs=1e-9)
    from scipy.stats import nbinom
    loss, _, mu, al = dfc.count_loss("negbin", np.array(9.0), np.array(4.0), np.array([0.3, -0.2]), np.array(7.0))
    assert loss == approx(-nbinom.logpmf(7, 1 / al, 1 / (1 + al * mu)))
    with pytest.raises(ValueError):
        dfc.count_loss("bell", 1.0, 1.0, np.zeros(2), 1.0)


def test_deepforecast_deepar_init():
    net = dfc.deepar_init(0, 1, dtype=float)
    assert sum(v.size for v in net["p"].values()) == 16 and (net["p"]["O"] == 0).all()


def test_deepforecast_deepar_paths():
    net = dfc.deepar_init(0, 1, dtype=float)
    net["p"]["o"][1] = -30
    assert np.array_equal(dfc.deepar_paths(net, np.array([[3.0, 5, 6]]), np.zeros((1, 5, 0)), draws=4), np.full((1, 4, 2), 6))


def test_deepforecast_deepar_loss_grad():
    net = dfc.deepar_init(0, 1, dtype=float)
    net["p"]["o"][1] = np.log(np.expm1(0.999))
    four = dfc.deepar_loss_grad(net, np.full((1, 4), 4.0), np.zeros((1, 4, 0)), seen=2, skip=0)
    assert four["loss"] == approx(np.log(2) + 0.5 * np.log(2 * np.pi))
    r = np.random.default_rng(0)
    Z, C = r.poisson(9, (2, 9)).astype(float), r.normal(size=(2, 9, 2))
    for kind in ("gaussian", "negbin"):
        net = dfc.deepar_init(2, 3, kind, dtype=float)
        net["p"]["O"] = r.normal(size=(3, 2))
        names, got = list(net["p"]), dfc.deepar_loss_grad(net, Z, C, 6, 2)["grads"]
        num = _numeric_grad(lambda: dfc.deepar_loss_grad(net, Z, C, 6, 2)["loss"], [net["p"][k] for k in names])
        assert all(np.allclose(got[k], b, atol=1e-6) for k, b in zip(names, num)), kind


def test_deepforecast_nbeats_init():
    net = dfc.nbeats_init(2, 1, 1, hidden=1, blocks=1, dtype=float)
    assert sum(v.size for v in net["p"].values()) == 11


def test_deepforecast_nbeats_forward():
    two = dfc.nbeats_init(2, 1, 1, hidden=1, blocks=2, dtype=float)
    two["p"] = {k: np.full_like(v, 1.0 if k[0].isupper() else 0.0) for k, v in two["p"].items()}
    assert dfc.nbeats_forward(two, np.array([[1.0, 2]])) == approx(np.array([[3.0]]))


def test_deepforecast_patches():
    assert dfc.patches(np.arange(1, 7)[None], 3).tolist() == [[[1, 2, 3], [4, 5, 6]]]
    with pytest.raises(ValueError):
        dfc.patches(np.zeros((1, 7)), 3)


def test_deepforecast_patch_init():
    assert sum(v.size for v in dfc.patch_init(6, 3, 1, 1, hidden=2, heads=1, blocks=1)["p"].values()) == 61


def _all_zero():
    net = dfc.nbeats_init(2, 1, 1, hidden=1, blocks=1, dtype=float)
    return dict(net, p={k: np.zeros_like(v) for k, v in net["p"].items()}), np.array([[2.0, 4]])


def test_deepforecast_direct_forward():
    net, X = _all_zero()
    assert dfc.direct_forward(net, X) == approx(np.array([[[3.0]]]))


def test_deepforecast_direct_loss_grad():
    net, X = _all_zero()
    out = dfc.direct_loss_grad(net, X, np.array([[5.0]]), [0.9])
    assert out["loss"] == approx(1.8) and out["grads"]["f0"] == approx([-0.9])
    r = np.random.default_rng(1)
    X, Y, taus = r.normal(size=(5, 6)), r.normal(size=(5, 2)), (0.1, 0.5, 0.9)
    for net in (dfc.nbeats_init(6, 2, 3, 4, 2, dtype=float), dfc.patch_init(6, 3, 2, 3, 4, 2, 2, dtype=float)):
        net["p"] = {k: v + 0.1 * r.normal(size=v.shape) for k, v in net["p"].items()}        # off the kink of a ReLU at 0
        names, got = list(net["p"]), dfc.direct_loss_grad(net, X, Y, taus)["grads"]
        num = _numeric_grad(lambda: dfc.direct_loss_grad(net, X, Y, taus)["loss"], [net["p"][k] for k in names])
        assert all(np.allclose(got[k], b, atol=1e-6) for k, b in zip(names, num)), net["kind"]
        assert (np.diff(dfc.direct_forward(net, X), axis=-1) >= 0).all()


def test_deepforecast_fan_fit():
    r = np.random.default_rng(2)
    X = r.normal(size=(400, 4))
    Y, taus = 2 * X[:, 3:] - X[:, 2:3], (0.1, 0.5, 0.9)
    step = lambda n, a, b: dfc.direct_loss_grad(n, a, b, taus)
    net = dfc.nbeats_init(4, 1, 3, hidden=16, blocks=1)
    same = dfc.fan_fit(net, step, (X[:300], Y[:300]), (X[300:], Y[300:]), steps=0)
    assert same["best"] == 0 and len(same["held"]) == 1 and all(np.array_equal(same["net"]["p"][k], v) for k, v in net["p"].items())
    fit = dfc.fan_fit(net, step, (X[:300], Y[:300]), (X[300:], Y[300:]), steps=400, lr=0.01)
    assert fit["held"].min() < 0.3 * fit["held"][0] and step(fit["net"], X[300:], Y[300:])["loss"] == approx(fit["held"].min(), rel=1e-5)


def test_deepforecast_stay_paths():
    assert np.array_equal(dfc.stay_paths([1], [3, 3, 3], [0, 0], draws=5), np.tile([1, 0], (5, 1)))
    P = dfc.stay_paths([], [1.0, 3.0], [2.0, 2.0, 2.0], draws=20000)      # stays over 0, 1 and 2 days: all, half, half
    assert P.mean(0) == approx([2, 3, 4], rel=0.02) and P.var(0) == approx([2, 3, 4], rel=0.05)


# ── lora ────────────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import lora  # noqa: E402


def _lora_plus_one(n=300, seed=0):
    X = np.random.default_rng(seed).integers(1, 6, (n, 4))
    return X, X % 5 + 1


def test_lora_lora_init():
    net = {"p": {"W": np.zeros((64, 64), np.float32)}}
    a = lora.lora_init(net, ["W"], 2)
    assert sum(v.size for v in a.values()) == 256 and not a["W.up"].any() and a["W.down"].any()
    assert lora.lora_init(net, ["W"], 0) == {}


def test_lora_lora_merge():
    net = {"p": {"W": np.eye(2), "O": np.zeros(2)}}
    out = lora.lora_merge(net, {"W.down": np.array([[1.0], [2]]), "W.up": np.array([[3.0, 0]]), "O": np.ones(2)})
    assert out["p"]["W"].tolist() == [[4, 0], [6, 1]] and out["p"]["O"].tolist() == [1, 1] and net["p"]["W"].tolist() == [[1, 0], [0, 1]]


def test_lora_lora_fit():
    from shared.methods import transformers as tf
    X, Y = _lora_plus_one()
    net, names = tf.transformer_init(5, 5, hidden=8, heads=2, blocks=1, seed=1), ["d0Q", "d0V", "d0F", "d0D"]
    before = {k: v.copy() for k, v in net["p"].items()}
    same = lora.lora_fit(net, X, Y, X, Y, names, 2, steps=0)
    assert same["best"] == 0 and all(np.array_equal(same["net"]["p"][k], before[k]) for k in before)
    head = lora.lora_fit(net, X, Y, X, Y, names, 0, steps=20, lr=0.05)
    assert {k for k in before if not np.array_equal(head["net"]["p"][k], before[k])} == {"O", "o"}
    fit = lora.lora_fit(net, X, Y, X, Y, names, 2, steps=150, lr=0.03)
    assert fit["val"].min() < 0.3 * fit["val"][0] and all(np.array_equal(net["p"][k], before[k]) for k in before)
    assert all(np.linalg.matrix_rank(fit["net"]["p"][n].astype(float) - before[n], tol=1e-4) <= 2 for n in names)
    assert all(np.array_equal(fit["net"]["p"][k], before[k]) for k in before if k not in (*names, "O", "o"))


def test_lora_lora_fit_slopes():
    """The chain rule used inside lora_fit, G upᵀ and downᵀ G, against finite differences."""
    from shared.methods import transformers as tf
    X, Y = _lora_plus_one(6)
    net = tf.transformer_init(5, 5, hidden=4, heads=2, blocks=1, seed=1, dtype=float)
    a = lora.lora_init(net, ["d0Q"], 2)
    a["d0Q.up"] = np.random.default_rng(2).normal(size=(2, 4))
    f = lambda: tf.transformer_loss_grad(lora.lora_merge(net, a), X, Y)
    G = f()["grads"]["d0Q"]
    num = _numeric_grad(lambda: f()["loss"], [a["d0Q.down"], a["d0Q.up"]])
    assert np.allclose(G @ a["d0Q.up"].T, num[0], atol=1e-6) and np.allclose(a["d0Q.down"].T @ G, num[1], atol=1e-6)


def test_lora_grid_levels():
    assert lora.grid_levels(3, "even") == approx(np.arange(-3, 4) / 3)
    nf4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
           -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
           0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0]
    assert lora.grid_levels(4) == approx(nf4, abs=1e-6)
    assert [len(lora.grid_levels(b)) for b in (2, 3, 8)] == [4, 8, 256]
    with pytest.raises(ValueError):
        lora.grid_levels(1)


def test_lora_quantise():
    q = lora.quantise([0.9, -0.3, 0.1, 0], 3, "even")
    assert q["bytes"] == 6 and q["packed"].nbytes == 2 and q["scale"] == approx([0.9])
    assert lora.quantise(np.ones((64, 64)), 4)["bytes"] == 2304


def test_lora_dequantise():
    assert lora.dequantise(lora.quantise([0.9, -0.3, 0.1, 0], 3, "even")) == approx([0.9, -0.3, 0, 0])
    W = np.random.default_rng(0).normal(size=(7, 9))
    for bits, kind, block in itertools.product((2, 3, 4, 8), ("nf", "even"), (5, 64)):
        back = lora.dequantise(lora.quantise(W, bits, kind, block))
        gap = np.diff(lora.grid_levels(bits, kind)).max() / 2
        assert (np.abs(back - W) <= gap * np.abs(W).max() + 1e-6).all()
        assert lora.dequantise(lora.quantise(back, bits, kind, block)) == approx(back)


def test_lora_quantise_net():
    net = {"p": {"W": np.ones((64, 64), np.float32), "O": np.ones((64, 2), np.float32), "c": np.ones(3, np.float32)}}
    assert lora.quantise_net(net, 32)["bytes"] == 16384 + 512 + 12
    assert lora.quantise_net(net, 4)["bytes"] == 2304 + 512 + 12 and lora.quantise_net(net, 4)["net"]["p"]["W"] == approx(net["p"]["W"])


# ── retrieval ───────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import retrieval as rt  # noqa: E402

_RT_WORDS = "chest pain 70 per fell ankle pain 15 per 9 forms".split()
_RT_VOCAB = {w: i for i, w in enumerate(sorted({w for w in _RT_WORDS if not w.isdigit()}))}


def test_retrieval_tokens():
    assert rt.tokens("Chest pain: 70 per hundred.") == ["chest", "pain", "70", "per", "hundred"] and rt.tokens("7/10") == ["7", "10"]


def test_retrieval_chunk_words():
    assert rt.chunk_words(10, 4) == [(0, 4), (4, 8), (8, 10)]
    assert rt.chunk_words(10, 4, 2) == [(0, 4), (2, 6), (4, 8), (6, 10)]
    assert rt.chunk_words(3, 9) == [(0, 3)]
    for a in range(31 - 5):  # overlap 4: any run of 5 words is whole somewhere
        assert any(s <= a and a + 5 <= e for s, e in rt.chunk_words(31, 9, 4))
    with pytest.raises(ValueError):
        rt.chunk_words(10, 4, 4)


def test_retrieval_bm25_vectors():
    D, idf = rt.bm25_vectors([["a", "b"], ["a", "c"]], {"a": 0, "b": 1, "c": 2})
    lo_, hi = np.log(1.2), np.log(2)
    assert idf == approx([lo_, hi, hi]) and D == approx(np.array([[lo_, hi, 0], [lo_, 0, hi]]))
    long = rt.bm25_vectors([["b"], ["b"] + ["z"] * 9, ["c"]], {"b": 0, "c": 1})[0]
    assert long[0, 0] > long[1, 0] > 0


def test_retrieval_build_index():
    ix = rt.build_index("chest pain 70 per".split(), [(0, 4)], {"chest": 0, "pain": 1, "per": 2}, window=1, half_life=1)
    idf = np.log(1 + 0.5 / 1.5)
    assert ix["num"].tolist() == [70] and ix["at"].tolist() == [2] and ix["C"][:, 0].tolist() == [0, 1, 0, 0, 0, 1]
    assert ix["M"][:, 0] == approx([idf / 4, idf / 2, 0])
    assert rt.build_index(_RT_WORDS, [(0, 2), (4, 7)], _RT_VOCAB)["C"].shape == (2 * len(_RT_VOCAB), 0)


def test_retrieval_rag_init():
    assert sum(v.size for v in rt.rag_init(3).values()) == 23 and rt.rag_init(3)["A"].tolist() == np.eye(3).tolist()


def _rt_two(num=(70,), of=(0,)):
    T = len(num)
    return {"D": np.eye(2), "num": np.array(num), "at": np.arange(T), "of": np.array(of), "C": np.zeros((4, T)), "M": np.zeros((2, T)), "m": 2}


def test_retrieval_rag_forward():
    p, X, g = rt.rag_init(2), np.array([[1.0, 0]]), np.array([0])
    r, pi, s = rt.rag_forward(p, X, g, _rt_two())
    assert r == approx(np.array([[0.731059, 0.268941]]), abs=1e-6) and pi == approx(np.array([[0.5]])) and s.tolist() == [[1, 0]]
    assert rt.rag_forward(p, X, g, _rt_two(), K=1)[0].tolist() == [[1, 0]]
    ix = rt.build_index(_RT_WORDS, [(0, 4), (4, 11)], _RT_VOCAB)
    X = np.random.default_rng(0).integers(0, 2, (5, len(_RT_VOCAB))).astype(float)
    pi = rt.rag_forward(rt.rag_init(len(_RT_VOCAB)), X, np.zeros(5, int), ix)[1]
    assert (pi[:, ix["of"] == 1].sum(1) < 1).all() and pi.min() > 0


def test_retrieval_rag_loss_grad():
    loss, G = rt.rag_loss_grad(rt.rag_init(2), np.zeros((1, 2)), np.array([0]), np.array([70]), _rt_two())
    assert loss == approx(np.log(4), abs=1e-5)
    r = np.random.default_rng(1)
    ix = rt.build_index(_RT_WORDS, rt.chunk_words(len(_RT_WORDS), 5, 2), _RT_VOCAB)
    V = len(_RT_VOCAB)
    X, g, y = r.integers(0, 3, (7, V)).astype(float), r.integers(0, 2, 7), r.choice([70, 15, 9], 7)
    p = {k: v + 0.3 * r.normal(size=v.shape) for k, v in rt.rag_init(V).items()}
    G = rt.rag_loss_grad(p, X, g, y, ix)[1]
    num = _numeric_grad(lambda: rt.rag_loss_grad(p, X, g, y, ix)[0], [p["A"], p["u"], p["v"], p["a"]])
    assert all(np.allclose(G[k], n, atol=1e-6) for k, n in zip(("A", "u", "v", "a"), num))


def _rt_task():
    """Two passages per topic: the signs and the number are on different ones, joined only by the topic's name."""
    words = rt.tokens("heart signs chest arm. leg signs fell ankle. heart figure 70 forms 9. leg figure 15 forms 9.")
    spans, vocab = [(0, 4), (4, 8), (8, 13), (13, 18)], {w: i for i, w in enumerate(sorted({w for w in words if not w.isdigit()}))}
    X = np.zeros((4, len(vocab)))
    for i, w in enumerate(("chest", "arm", "fell", "ankle")):
        X[i, vocab[w]] = 1
    return X, np.zeros(4, int), np.array([70, 70, 15, 15]), rt.build_index(words, spans, vocab)


def test_retrieval_rag_fit():
    X, g, y, ix = _rt_task()
    same = rt.rag_fit(X, g, y, X, g, y, ix, steps=0)
    assert same["best"] == 0 and same["p"]["A"].tolist() == np.eye(X.shape[1]).tolist()
    fixed, both = (rt.rag_fit(X, g, y, X, g, y, ix, learn_search=s, steps=200, lr=0.1) for s in (False, True))
    assert fixed["p"]["A"].tolist() == np.eye(X.shape[1]).tolist()
    assert (rt.rag_answer(both["p"], X, g, ix, K=1)["answer"] == y).all()
    assert not (rt.rag_answer(fixed["p"], X, g, ix, K=1)["answer"] == y).all()


def test_retrieval_rag_answer():
    ix = _rt_two((70, 40), (0, 1))
    p = {"A": np.eye(2), "u": np.zeros((1, 4)), "v": np.ones(1), "a": np.ones(1)}
    ix["M"] = np.array([[0.0, np.log(9) / np.log(1.5)], [0, 0]])  # a question (ln 1.5, 0): r = (0.6, 0.4), pi = (0.5, 0.9)
    out = rt.rag_answer(p, np.array([[np.log(1.5), 0]]), np.array([0]), ix, K=2)
    assert out["answer"].tolist() == [40] and out["chance"] == approx([0.36]) and out["none"] == approx([0.34]) and out["source"].tolist() == [1]
    assert rt.rag_answer(p, np.array([[np.log(1.5), 0]]), np.array([0]), ix, K=1)["answer"].tolist() == [70]


def test_retrieval_question_gain():
    assert rt.question_gain([0.5, 0.5], [[1, 0.5, 0.5], [0, 0.5, 0]]) == approx(np.array([[1, 0, 0.311278]]), abs=1e-6)
    B = np.random.default_rng(0).dirichlet(np.ones(4), 6)
    assert (rt.question_gain(B, np.random.default_rng(1).random((4, 5))) >= 0).all()


def test_retrieval_ask_loop():
    L = np.array([[0.6, 0], [0, 0.6]])
    assert rt.question_gain([0.5, 0.5], L)[0] == approx([0.395816, 0.395816], abs=1e-6)
    out = rt.ask_loop(L, [[1, 0], [0, 0]], sure=0.9, slip=0)
    assert out["asked"].tolist() == [1, 2] and out["path"].tolist() == [[0, -1], [0, 1]]
    assert out["belief"] == approx(np.array([[1, 0], [0.5, 0.5]]))
    one = rt.ask_loop(L, [[0, 0]], sure=0.9, slip=0, budget=1)
    assert one["belief"] == approx(np.array([[0.285714, 0.714286]]), abs=1e-6)
    assert rt.ask_loop(L, [[1, 0]], order=[[1, 0]], sure=0.9, slip=0)["path"].tolist() == [[1, 0]]
    assert rt.ask_loop(L, [[1, 0]], sure=0.4)["asked"].tolist() == [0]


def test_retrieval_recall_at_k():
    S, right = [[3, 1, 1], [1, 1, 1], [0, 2, 1]], [1, 0, 0]
    assert rt.recall_at_k(S, right, 1) == approx([0, 1 / 3, 0]) and rt.recall_at_k(S, right, 2) == approx([0.5, 2 / 3, 0])  # Hand-derived
    assert rt.recall_at_k(S, right, 3).tolist() == [1, 1, 1]
    S = np.random.default_rng(0).integers(0, 3, (200, 5)).astype(float)  # the mean over random tie orders, counted
    r, hit = np.random.default_rng(1), np.zeros(200)
    for _ in range(2000):
        order = np.lexsort((r.random(S.shape), -S), axis=1)
        hit += (order[:, :2] == 0).any(1)
    assert hit / 2000 == approx(rt.recall_at_k(S, np.zeros(200, int), 2), abs=0.05)


def test_retrieval_lsa_fit():
    m = rt.lsa_fit(np.array([[1, 1, 0], [0, 1, 1]]), 1)
    assert m["idf"] == approx([1.405465, 1, 1.405465], abs=1e-6)                                                         # Hand-derived
    assert m["components"][0] == approx([0.498446, 0.709297, 0.498446], abs=1e-6) and m["singular_values"] == approx([1.155897], abs=1e-6)
    assert rt.lsa_fit(np.array([[1, 1, 0, 0], [0, 1, 1, 0]]), 1)["components"][0, 3] == 0                                 # unseen word


def test_retrieval_lsa_vectors():
    C, a, c = np.array([[1, 1, 0], [0, 1, 1]]), np.array([[1.0, 0, 0]]), np.array([[0.0, 0, 1]])
    one, two = rt.lsa_fit(C, 1), rt.lsa_fit(C, 2)
    assert (a @ rt.bm25_vectors([["c"]], {"a": 0, "b": 1, "c": 2})[0].T).item() == 0                                    # Hand-derived
    assert (rt.lsa_vectors(one, a) @ rt.lsa_vectors(one, c).T).item() == approx(1)
    assert (rt.lsa_vectors(two, a) @ rt.lsa_vectors(two, c).T).item() == approx(-0.336097, abs=1e-6)
    assert rt.lsa_vectors(one, np.zeros((1, 3))).tolist() == [[0.0]]
    assert np.linalg.norm(rt.lsa_vectors(two, np.array([[2.0, 1, 3]]))) == approx(1)


def test_retrieval_reader_prompts():
    X, at = rt.reader_prompts([[5, 6], [7]], [[8], [9, 10]], 3, 4)
    assert X.tolist() == [[5, 6, 3, 8, 4], [7, 3, 9, 10, 4]] and at.tolist() == [4, 4]                                   # Hand-derived
    X, at = rt.reader_prompts([[5], [7, 7]], [[8], [9]], 3, 4)
    assert X.tolist() == [[5, 3, 8, 4, 0], [7, 7, 3, 9, 4]] and at.tolist() == [3, 4]


def test_retrieval_reader_answer():
    from shared.methods import transformers as tf
    net = tf.transformer_init(12, 2, hidden=4, heads=2, blocks=1, seed=1)
    tilted = dict(net, p={**net["p"], "O": np.zeros((4, 2), np.float32), "o": np.array([0.0, math.log(3)], np.float32)})
    X, at = rt.reader_prompts([[5, 6], [7]], [[8], [9, 10]], 3, 4)
    code, chance = rt.reader_answer(tilted, X, at)
    assert code.tolist() == [2, 2] and chance == approx([0.75, 0.75], abs=1e-6)                                            # Hand-derived
    z = tf.transformer_forward(net, X)["z"].astype(float)[np.arange(2), at]
    code, chance = rt.reader_answer(net, X, at, batch=1)
    assert code.tolist() == (z.argmax(1) + 1).tolist() and chance == approx(np.exp(z.max(1)) / np.exp(z).sum(1), abs=1e-6)


def test_retrieval_faithfulness():
    a, sup, rem, own = [70, 15, "not covered", 40, 5], [70] * 5, [70, 15, 15, 15, 20], [70, 30, 30, 30, 5]
    assert rt.faithfulness(a, sup, rem, own).tolist() == ["follows", "remembers", "not covered", "other", "own"]         # Hand-derived
    assert rt.faithfulness(a, sup, rem).tolist() == ["follows", "remembers", "not covered", "other", "other"]
    assert rt.faithfulness([70], [70], [70], [70]).tolist() == ["follows"] and rt.faithfulness(["none"], [5], [7], none="none").tolist() == ["none"]


# ── crossmodal ──────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import crossmodal as xmod  # noqa: E402


def _cx_slope(f, P, i, h=1e-6):
    """Central difference of f() in entry i of the array P, which f reads."""
    old = P[i]
    P[i] = old + h
    up = f()
    P[i] = old - h
    down = f()
    P[i] = old
    return (up - down) / (2 * h)


def test_crossmodal_clip_loss_grad():
    eye = lambda: [[np.eye(2), np.zeros(2)]]
    out = xmod.clip_loss_grad(eye(), eye(), np.eye(2), np.eye(2), tau=1.0)
    assert out["loss"] == approx(0.626523, abs=1e-6) and out["top1"] == 1
    r = np.random.default_rng(0)
    XA, XB = r.normal(size=(6, 3)), r.normal(size=(6, 5))
    a = [[r.normal(size=(3, 4)), r.normal(size=4)], [r.normal(size=(4, 2)), r.normal(size=2)]]
    b = [[r.normal(size=(5, 2)), r.normal(size=2)]]
    g = xmod.clip_loss_grad(a, b, XA, XB, 0.5)
    f = lambda: xmod.clip_loss_grad(a, b, XA, XB, 0.5)["loss"]
    for enc, grads in ((a, g["grads_a"]), (b, g["grads_b"])):
        for (W, c), (dW, dc) in zip(enc, grads):
            assert _cx_slope(f, W, (1, 1)) == approx(dW[1, 1], abs=1e-6)
            assert _cx_slope(f, c, (0,)) == approx(dc[0], abs=1e-6)


def test_crossmodal_clip_fit():
    r = np.random.default_rng(0)
    m = xmod.clip_fit(r.normal(size=(8, 3)), r.normal(size=(8, 5)), dim=2, hidden=4, steps=0)
    assert [W.shape for W, _ in m["a"] + m["b"]] == [(3, 4), (4, 2), (5, 2)] and m["loss"] == []
    s = xmod.clip_fit([[0], [2]], [[0], [2]], steps=0)
    assert s["mean_a"] == approx([1]) and s["scale_a"] == approx(1)
    k = r.integers(0, 4, 400)
    X, T = np.eye(4)[k] @ r.normal(size=(4, 6)) * 3 + r.normal(0, 0.1, (400, 6)), np.eye(4)[k]
    m = xmod.clip_fit(X[:300], T[:300], dim=4, hidden=16, steps=300, batch=64, lr=0.01)
    S = xmod.clip_encode(m, X[300:]) @ xmod.clip_encode(m, np.eye(4), "b").T
    assert (S.argmax(1) == k[300:]).all()


def test_crossmodal_clip_encode():
    m = {"a": [[np.eye(2), np.zeros(2)]], "mean_a": np.zeros(2), "scale_a": 1.0}
    assert xmod.clip_encode(m, [[3, 4]]) == approx(np.array([[0.6, 0.8]]))


def test_crossmodal_spectrogram():
    out = xmod.spectrogram([1, -1, 1, -1], 4, floor=0)
    assert out.shape == (3, 1) and out[0, 0] < -30 and out[1:, 0] == approx([-0.693147, 0], abs=1e-6)
    t = np.arange(800) / 800
    S = xmod.spectrogram(np.array([np.sin(2 * np.pi * 100 * t), np.sin(2 * np.pi * 200 * t)]), 80)
    assert S.shape == (2, 41, 19) and (S.argmax(1) == [[10], [20]]).all()  # pitch bins 10 Hz apart
    with pytest.raises(ValueError):
        xmod.spectrogram(np.zeros(3), 4)


def test_crossmodal_kge_loss_grad():
    out = xmod.kge_loss_grad([[0.0], [1.0]], [[1.0]], [[0, 0, 1]])
    assert out["loss"] == approx(0.626523, abs=1e-6)
    r = np.random.default_rng(0)
    T = np.array([[0, 0, 1], [2, 1, 3], [0, 1, 3], [4, 0, 1]])
    for kind in ("transe", "distmult"):
        E, R = r.normal(size=(5, 3)), r.normal(size=(2, 3))
        g = xmod.kge_loss_grad(E, R, T, kind)
        f = lambda: xmod.kge_loss_grad(E, R, T, kind)["loss"]
        for P, dP in ((E, g["dE"]), (R, g["dR"])):
            for i in np.ndindex(P.shape):
                assert _cx_slope(f, P, i) == approx(dP[i], abs=1e-6)


def test_crossmodal_kge_fit():
    m = xmod.kge_fit([[0, 0, 1]], 5, 2, dim=3, steps=0)
    assert m["E"].shape == (5, 3) and m["R"].shape == (2, 3) and m["loss"] == []
    T = [[i, 0, i + 5] for i in range(5)]
    for kind in ("transe", "distmult"):
        m = xmod.kge_fit(T, 10, 1, dim=8, kind=kind, steps=400, lr=0.05)
        assert (xmod.kge_scores(m, range(5), 0, range(5, 10)).argmax(1) == np.arange(5)).all()


def test_crossmodal_kge_scores():
    m = {"E": np.array([[0.0], [1.0], [3.0]]), "R": np.array([[1.0]]), "kind": "transe"}
    assert xmod.kge_scores(m, 0, 0) == approx(np.array([[-1, 0, -4]]))
    assert xmod.kge_scores(m, 1, 0, side="head") == approx(np.array([[0, -1, -9]]))
    with pytest.raises(ValueError):
        xmod.kge_scores({**m, "kind": "other"}, 0, 0)


def test_crossmodal_filtered_ranks():
    S = [[5, 4, 3, 3]]
    assert xmod.filtered_ranks(S, [2], [[True, False, False, False]]) == approx([2.5])
    assert xmod.filtered_ranks(S, [2], np.zeros((1, 4), bool)) == approx([3.5])


def test_crossmodal_precision_at_k():
    S, rel = [[3, 2, 2, 1]], [[0, 1, 0, 1]]
    assert [xmod.precision_at_k(S, rel, k)[0] for k in (1, 2, 3, 4)] == approx([0, 0.25, 1 / 3, 0.5])  # Hand-derived
    assert xmod.precision_at_k(S, rel, 9) == approx([0.5])  # k beyond the list: every item returned
    S = np.random.default_rng(0).integers(0, 3, (200, 6)).astype(float)  # the mean over random tie orders, counted
    R, r, hit = np.random.default_rng(2).random((200, 6)) < 0.4, np.random.default_rng(1), np.zeros(200)
    for _ in range(2000):
        order = np.lexsort((r.random(S.shape), -S), axis=1)
        hit += np.take_along_axis(R, order[:, :3], 1).mean(1)
    assert hit / 2000 == approx(xmod.precision_at_k(S, R, 3), abs=0.05)


# ── metascience ─────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import metascience as msc  # noqa: E402


def test_metascience_check_name():
    assert msc.check_name("TECHNICAL (false mathematical claim)") == "🔬"
    assert msc.check_name("Registers/Plain (a nurse would not follow it)") == "🗣️"
    assert msc.check_name("DOMINGOS / FIGURES") == "DOMINGOS"
    assert msc.check_name("🗣️/🔬") == "🗣️"
    assert msc.check_name("REGISTERS (Technical)") == "🔬"
    assert msc.check_name("GOAL (explain: a claim outside it)") == "GOAL"
    assert msc.check_name("G-gate") == "G-gate"
    assert msc.check_name("whole notebook") is None


def test_metascience_cells_cited():
    assert msc.cells_cited("cells 11–12 and cell 16 (Clinical Reading, bullet 2)") == [11, 12, 16]
    assert msc.cells_cited("cell 9, first figure, panels 1 and 6") == [9]
    assert msc.cells_cited("cells [7], [13], [16] (Results)") == [7, 13, 16]
    assert msc.cells_cited("explainer cell (index 2; cells counted from 0)") == [2]
    assert msc.cells_cited("whole notebook") == []


def test_metascience_parse_digest():
    text = ("# Skeptic Digest\n\n## 01.02.03\n\nsummary: F1 and F2 stand\n\nRound 2:\nVERDICT: REVISE\nF1: 🔬 — cell 2 — x — y\n"
            "U1: TRUTH — Unknown — z\n\nRound 1:\nF1: DOMINGOS — cells 7 and 16 — x — y\nF2: Technical register — cell 2 — x — y\n\n"
            "## 01.02.03\n\nRound 1:\nF1: GOAL — cell 5 — x — y\n")
    rows = msc.parse_digest(text)
    assert [(r["round"], r["n"], r["check"], r["cells"]) for r in rows] == [(2, 1, "🔬", [2]), (1, 1, "DOMINGOS", [7, 16]),
                                                                          (1, 2, "🔬", [2])]
    assert msc.parse_digest("## 00_a/01_b/02_c.ipynb — 2026-11-30\n\n- F1 GOAL text here\n")[0]["id"] == "00.01.02"


def test_metascience_last_round():
    text = ("## 01.02.03\nRound 2:\nVERDICT: PASS\nRound 1:\nF1: GOAL — cell 5 — x — y\n## 04.05.06\nF1: BOX — cell 3 — x — y\n"
            "## 07.08.09\nBUILT\n## 01.02.03\nRound 3:\n")
    assert msc.last_round(text) == {"01.02.03": 2, "04.05.06": 1, "07.08.09": 0}


def test_metascience_notebook_facts():
    img = {"output_type": "display_data", "data": {"image/png": "x"}}
    nb = {"metadata": {"ml_mastery": {"id": "01.02.03", "status": "built", "experiments": ["a"]}},
          "cells": [{"cell_type": "markdown", "metadata": {"tags": ["hook"]}, "source": "# t"},
                    {"cell_type": "code", "metadata": {"tags": ["experiment"]}, "source": "", "outputs": [img, img]},
                    {"cell_type": "markdown", "metadata": {"tags": ["experiment"]},
                     "source": ["⛔ Abstention — arm B — the generator has no arm B"]},
                    {"cell_type": "markdown", "metadata": {"tags": ["review"]}, "source": "F1: X — cell 1 — y\nF2: Z — cell 2 — w"}]}
    f = msc.notebook_facts(nb)
    assert f["parts"] == ["hook", "experiment", "experiment", "review"] and f["figures"] == {"experiment": 2}
    assert f["abstentions"] == 1 and f["review"] == 2 and f["visuals_min"] == 5 and f["id"] == "01.02.03"
    assert f["figure_cells"] == {1: 2} and f["abstention_cells"] == {2: 1}


def test_metascience_clopper_pearson():
    assert msc.clopper_pearson(0, 36) == approx((0, 1 - 0.025 ** (1 / 36)))
    assert msc.clopper_pearson(1, 2) == approx((1 - math.sqrt(0.975), math.sqrt(0.975)))
    assert msc.clopper_pearson(5, 5) == approx((0.025 ** 0.2, 1))
    lo, hi = msc.clopper_pearson([0, 3], [10, 10])
    assert lo[0] == 0 and 0 < lo[1] < 0.3 < hi[1] < 1


def test_metascience_chance_in_order():
    r = msc.chance_in_order([[1, 2], [3, 1, 2]], 1)
    assert r["p"] == approx([1 / 2, 1 / 6]) and r["expected"] == approx(2 / 3)
    assert r["dist"] == approx([5 / 12, 1 / 2, 1 / 12]) and r["p_ge"] == approx(7 / 12) and r["p_le"] == approx(11 / 12)
    assert msc.chance_in_order([[4, 4, 7]])["p"] == approx([1 / 3])
    assert msc.chance_in_order([[0, 1, 2, 3]])["p"] == approx([1 / 24]) and "p_ge" not in msc.chance_in_order([[0, 1]])


# ── sensitivity ─────────────────────────────────────────────────────────────────────────────────────────────────────
def test_sensitivity_one_at_a_time():
    r = M.sensitivity.one_at_a_time(lambda x: x[0] + 2 * x[1] ** 2, [0, 0], [-1, -1], [1, 1], n=3)
    assert r["base"] == 0 and r["out"][0].tolist() == [-1, 0, 1] and r["out"][1].tolist() == [2, 0, 2]
    assert r["swing"].tolist() == [2, 2] and r["grid"][1].tolist() == [-1, 0, 1]
    with pytest.raises(ValueError):
        M.sensitivity.one_at_a_time(lambda x: 0, [0], [0, 0], [1, 1])
    with pytest.raises(ValueError):
        M.sensitivity.one_at_a_time(lambda x: 0, [0], [1], [0])


def test_sensitivity_oat_additive():
    f = lambda x: x[0] + x[1] + x[0] * x[1]
    oat = M.sensitivity.one_at_a_time(f, [0, 0], [0, 0], [1, 1])
    assert M.sensitivity.oat_additive(oat, [[1, 1], [0.5, 0]]).tolist() == [2, 0.5] and f([1, 1]) == 3
    with pytest.raises(ValueError):
        M.sensitivity.oat_additive(oat, [[1, 1, 1]])


def test_sensitivity_pick_freeze():
    AB = M.sensitivity.pick_freeze([[1, 2], [3, 4]], [[5, 6], [7, 8]])
    assert AB.shape == (2, 2, 2) and AB[0].tolist() == [[5, 2], [7, 4]] and AB[1].tolist() == [[1, 6], [3, 8]]
    with pytest.raises(ValueError):
        M.sensitivity.pick_freeze([[1, 2]], [[1, 2, 3]])


def test_sensitivity_sobol_indices():
    r = M.sensitivity.sobol_indices([1, 3], [2, 4], [[1, 4]], n_boot=10)
    assert r["var"] == approx(1.25) and r["first"] == approx([0.6]) and r["total"] == approx([0.2])
    rng = np.random.default_rng(0)
    for f, lo, first, total in ((lambda X: X[..., 0] + 2 * X[..., 1], 0, [0.2, 0.8], [0.2, 0.8]),
                                (lambda X: X[..., 0] * X[..., 1], -1, [0, 0], [1, 1])):
        A, B = lo + (1 - lo) * rng.random((20_000, 2)), lo + (1 - lo) * rng.random((20_000, 2))
        r = M.sensitivity.sobol_indices(f(A), f(B), f(M.sensitivity.pick_freeze(A, B)), n_boot=200)
        assert r["first"] == approx(first, abs=0.03) and r["total"] == approx(total, abs=0.03)
        assert (r["first_lo"] <= r["first"]).all() and (r["first"] <= r["first_hi"]).all() and r["boot_first"].shape == (200, 2)
    with pytest.raises(ValueError):
        M.sensitivity.sobol_indices([1, 2], [1, 2, 3], [[1, 2]])


def test_sensitivity_sobol_exact():
    r = M.sensitivity.sobol_exact([[0, 1], [1, 3]])
    assert r["mean"] == approx(5 / 4) and r["var"] == approx(19 / 16)
    assert r["first"] == approx([9 / 19, 9 / 19]) and r["total"] == approx([10 / 19, 10 / 19])
    g = np.linspace(0, 1, 201)                                      # Y = X1 + 2 X2 on a fine grid: 0.2 and 0.8
    r = M.sensitivity.sobol_exact(g[:, None] + 2 * g[None, :])
    assert r["first"] == approx([0.2, 0.8], abs=1e-3) and r["total"] == approx(r["first"])
    with pytest.raises(ValueError):
        M.sensitivity.sobol_exact([[1, 1], [1, 1]])


def test_sensitivity_flip_point():
    assert M.sensitivity.flip_point([0, 1, 2], [0, 10, 20], 15) == approx(1.5)
    assert np.isnan(M.sensitivity.flip_point([0, 1, 2], [0, 10, 20], 25))
    assert M.sensitivity.flip_point([0, 1, 2], [20, 10, 0], 15) == approx(0.5)
    assert M.sensitivity.flip_point([0, 1, 2], [0, 15, 30], 15) == 1
    with pytest.raises(ValueError):
        M.sensitivity.flip_point([0, 0, 1], [0, 1, 2], 1)


def test_conformal_lac_scores():
    assert M.conformal.lac_scores([0.9, 0.2, 0.6], [1, 0, 0]) == approx([0.1, 0.2, 0.6])
    assert M.conformal.lac_scores([[0.1, 0.9], [0.8, 0.2]], [1, 1]) == approx([0.1, 0.8])
    with pytest.raises(ValueError):
        M.conformal.lac_scores([0.5, 0.5], [1, 2])


def test_conformal_conformal_quantile():
    s = np.arange(1, 10) / 10
    assert M.conformal.conformal_quantile(s, 0.2) == approx(0.8)
    assert M.conformal.conformal_quantile(s, 0.05) == np.inf
    q = M.conformal.conformal_quantile(np.vstack([s, s[::-1] + 1]), np.array([0.2, 0.05]))
    assert q.shape == (2, 2) and q[0] == approx([0.8, np.inf]) and q[1] == approx([1.8, np.inf])
    rng = np.random.default_rng(0)                                  # marginal coverage k/(n + 1) over many draws
    cal, new = rng.random((20_000, 19)), rng.random(20_000)
    hit = new <= M.conformal.conformal_quantile(cal, 0.1)
    assert hit.mean() == approx(18 / 20, abs=0.01)
    with pytest.raises(ValueError):
        M.conformal.conformal_quantile(s, 1.0)


def test_conformal_prediction_sets():
    S = M.conformal.prediction_sets([0.05, 0.5, 0.95], 0.6)
    assert S.tolist() == [[True, False], [True, True], [False, True]]
    assert M.conformal.prediction_sets([0.05, 0.5, 0.95], 0.3).tolist() == [[True, False], [False, False], [False, True]]
    assert M.conformal.prediction_sets([0.5], (0.4, 0.6)).tolist() == [[False, True]]


def test_conformal_split_conformal():
    r = M.conformal.split_conformal([0.1, 0.2, 0.3, 0.8, 0.6], [0, 0, 0, 1, 1], [0.25, 0.75], 0.4)
    assert r["scores"] == approx([0.1, 0.2, 0.3, 0.2, 0.4]) and r["qhat"] == approx(0.3)
    assert r["sets"].tolist() == [[True, False], [False, True]]
    r = M.conformal.split_conformal([0.1, 0.2, 0.3, 0.8, 0.6], [0, 0, 0, 1, 1], [0.25, 0.75], 0.4, by_class=True)
    assert r["qhat"] == approx((0.3, 0.4))
    with pytest.raises(ValueError):
        M.conformal.split_conformal([0.1, 0.2], [0, 0], [0.5], 0.4, by_class=True)


def test_conformal_plugin_quantile():
    assert M.conformal.plugin_quantile([0.1, 0.5, 0.8], 0.2) == approx(0.5)
    assert M.conformal.plugin_quantile([0.1, 0.5, 0.8], 0.05) == approx(0.8)
    assert M.conformal.plugin_quantile([[0.1, 0.5, 0.8], [0.1, 0.5, 0.8]], 0.2) == approx([0.5, 0.5])
    rng = np.random.default_rng(2)                                  # honest chances: the plug-in cut misses about alpha
    p = rng.beta(0.5, 2, 100_000); y = (rng.random(100_000) < p).astype(int)
    miss = M.conformal.exceed_rate(M.conformal.lac_scores(p, y), M.conformal.plugin_quantile(p, 0.05))
    assert miss == approx(0.05, abs=0.003)
    with pytest.raises(ValueError):
        M.conformal.plugin_quantile([0.5, 1.2], 0.1)


def test_conformal_set_shares():
    r = M.conformal.set_shares([0.05, 0.5, 0.95, 0.6], 0.6)
    assert (r["clear"], r["refer"], r["unsure"], r["empty"]) == approx((0.25, 0.25, 0.5, 0))
    r = M.conformal.set_shares([0.05, 0.5, 0.95, 0.6], np.array([0.6, 0.3]))
    assert r["empty"] == approx([0, 0.5]) and r["refer"] == approx([0.25, 0.25])
    r = M.conformal.set_shares([0.5], (0.4, 0.6))                    # by-class cuts: label 1 only
    assert r["refer"] == 1 and r["unsure"] == 0
    p = np.random.default_rng(3).random(500)                         # agrees with set_summary's counts
    s = M.conformal.set_summary(M.conformal.prediction_sets(p, 0.7), np.zeros(500, int))
    r = M.conformal.set_shares(p, 0.7)
    assert all(r[k] == approx(s[k]) for k in ("clear", "refer", "unsure", "empty"))


def test_conformal_set_summary():
    S = np.array([[1, 0], [1, 1], [0, 1], [0, 0]], bool)
    r = M.conformal.set_summary(S, [0, 1, 0, 1])
    assert (r["coverage"], r["coverage_0"], r["coverage_1"]) == approx((0.5, 0.5, 0.5))
    assert (r["clear"], r["refer"], r["unsure"], r["empty"]) == approx((0.25, 0.25, 0.25, 0.25))
    assert (r["sensitivity"], r["specificity"], r["n"], r["n_1"]) == approx((1.0, 0.5, 4, 2))


def test_conformal_coverage_distribution():
    r = M.conformal.coverage_distribution(9, 0.2)
    assert (r["k"], r["a"], r["b"], r["mean"]) == approx((8, 8, 2, 0.8)) and r["sd"] == approx(0.12060454)
    assert r["dist"].mean() == approx(0.8) and M.conformal.coverage_distribution(9, 0.05)["dist"] is None


def test_conformal_exceed_rate():
    assert M.conformal.exceed_rate([0.1, 0.2, 0.3, 0.4], 0.25) == approx(0.5)
    assert M.conformal.exceed_rate([0.1, 0.2, 0.3, 0.4], [0.1, 0.4, np.inf]) == approx([0.75, 0, 0])
    rng = np.random.default_rng(1)                                  # one set's coverage follows Beta(k, n + 1 - k)
    cov = 1 - M.conformal.exceed_rate(rng.random(200_000), M.conformal.conformal_quantile(rng.random((4000, 49)), 0.1))
    d = M.conformal.coverage_distribution(49, 0.1)
    assert cov.mean() == approx(d["mean"], abs=0.003) and cov.std() == approx(d["sd"], abs=0.003)


# ── monitoring (31.02.01) ───────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import monitoring as mo  # noqa: E402


def test_monitoring_patient_table():
    T = mo.patient_table([0, 0, 1], [[1], [np.nan], [5]], [1, 0, 0], [1, 1, 0])
    assert T.tolist() == [[1, 1, 1, 1, 1, 1], [5, 1, 0, 0, 1, 0]]
    with pytest.raises(ValueError):
        mo.patient_table([0, 1], [[1], [2], [3]], [0, 0, 0], [0, 0, 0])


def test_monitoring_day_stats():
    assert mo.day_stats(np.array([6, 2, 1, 1, 2, 1.])) == approx([3, 0, 0.5])
    r = mo.day_stats(np.array([[6, 2, 0, 0, 2, 1.]]))
    assert r[0, 0] == 3 and np.isnan(r[0, 1]) and r[0, 2] == 0.5
    T = mo.patient_table([0, 0, 1], [[1], [np.nan], [5]], [1, 0, 0], [1, 1, 0])   # agrees with the table's own sums
    assert mo.day_stats(T.sum(0)) == approx([3, 0, 0.5])


def test_monitoring_ward_days():
    idx = mo.ward_days(np.random.default_rng(0), [7], [3], [0, 1], 2, 1)
    assert idx.tolist() == [[[3, 3], [7, 7]]]
    idx = mo.ward_days(np.random.default_rng(1), np.arange(10), np.arange(10, 20), np.full(200, 0.25), 30, 20)
    assert idx.shape == (20, 200, 30) and (idx < 10).mean() == approx(0.25, abs=0.01)


def test_monitoring_day_sums():
    assert mo.day_sums([[1, 0], [0, 1], [2, 2]], [[0, 2], [1, 1]]).tolist() == [[3, 2], [0, 2]]
    rng = np.random.default_rng(2)
    T, idx = rng.random((50, 3)), rng.integers(0, 50, (4, 7, 5))
    assert mo.day_sums(T, idx, chunk=3) == approx(T[idx].sum(-2))


def test_monitoring_reference_z():
    assert mo.reference_z([1, 3, 5, 7], 2) == approx([3 / math.sqrt(2), 5 / math.sqrt(2)])
    z = mo.reference_z(np.array([[[1, 0], [3, 2], [5, 4]]], float), 2)       # one stream, two statistics
    assert z.shape == (1, 1, 2) and z[0, 0] == approx([3 / math.sqrt(2)] * 2)
    with pytest.raises(ValueError):
        mo.reference_z([1, 2, 3], 3)


def test_monitoring_cusum_alarms():
    assert mo.cusum_alarms([3, 3, 0], 0.5, 2, "up")["alarm"].tolist() == [True, True, False]
    assert mo.cusum_alarms([3, 3, 0], 0.5, 2, "up", restart=False)["alarm"].tolist() == [True, True, True]
    assert mo.cusum_alarms([0, 1, 2, -3], 0.5, 2)["alarm"].tolist() == [False, False, True, True]
    assert mo.cusum_alarms([0, 1, 2, -3], 0.5, 2, "up")["alarm"].tolist() == [False, False, True, False]
    assert mo.cusum_alarms([3, np.nan, 3], 0.5, 5, "up")["alarm"].tolist() == [False, False, True]   # a missing day adds nothing
    up, lo = pt.cusum(np.array([0, 1, 2, -3.]), 0.5)                        # matches the plain CUSUM without restart
    r = mo.cusum_alarms(np.array([0, 1, 2, -3.]), 0.5, 2, restart=False)
    assert r["alarm"].tolist() == ((up >= 2) | (lo >= 2)).tolist()
    r = mo.cusum_alarms(np.array([[0, 3], [0, 3]], float), 0.5, 2, ["both", "down"])
    assert r["over"].tolist() == [[False, False], [False, False]]
    r = mo.cusum_alarms([0, 1, 2, -3], 0.5, 2)                              # which sum rang: S+ on day 3, S- on day 4
    assert r["rise"][:, 0].tolist() == [False, False, True, False]
    assert r["fall"][:, 0].tolist() == [False, False, False, True]
    assert (r["over"] == (r["rise"] | r["fall"])).all()


def test_monitoring_first_alarm():
    assert mo.first_alarm([False, False, True, True]) == 3
    assert mo.first_alarm([False, False, True, True], 2) == 5
    assert mo.first_alarm([False, False]) == np.inf
    assert mo.first_alarm([[True, False], [False, False]]).tolist() == [1, np.inf]


def test_monitoring_alarm_rate():
    assert mo.alarm_rate(np.r_[np.ones(2, bool), np.zeros(728, bool)]) == approx(1.0)
    assert mo.alarm_rate(np.zeros((3, 10), bool)).tolist() == [0, 0, 0]


# ── federated (31.05.01) ────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import federated as fdl  # noqa: E402


def test_federated_clip_rows():
    assert fdl.clip_rows([[3, 4], [0.3, 0.4]], 1) == approx(np.array([[0.6, 0.8], [0.3, 0.4]]))
    assert fdl.clip_rows([[0, 0]], 1).tolist() == [[0, 0]]                       # a zero push is left alone
    assert np.linalg.norm(fdl.clip_rows(np.random.default_rng(0).normal(0, 5, (50, 4)), 2), axis=1).max() <= 2 + 1e-12
    with pytest.raises(ValueError):
        fdl.clip_rows([[1, 1]], 0)


def test_federated_site_gradient():
    assert fdl.site_gradient([0, 0], [0, 1], [0, 1]) == approx([0, -0.25])
    assert fdl.site_gradient([0, 0], [0, 1], [0, 1], clip=0.5) == approx([0.0732233, -0.1767767])
    assert (fdl.site_gradient([0, 2], [0, 1], [0, 1], l2=1) - fdl.site_gradient([0, 2], [0, 1], [0, 1])) == approx([0, 2])
    assert fdl.site_gradient([0.3, -0.2], [0.5, 1], [0, 1]) == approx(cl.log_loss_gradient([0.5, 1], [0, 1], [0.3, -0.2]))
    g = np.array([fdl.site_gradient([0, 0], [0, 1], [0, 1], clip=0.5, sigma=2.0, rng=np.random.default_rng(s)) for s in range(4000)])
    assert g.mean(0) == approx([0.0732233, -0.1767767], abs=0.03) and g.std(0) == approx([0.5, 0.5], rel=0.05)   # noise SD σC/n = 2·0.5/2
    with pytest.raises(ValueError):
        fdl.site_gradient([0, 0], [0, 1], [0, 1], sigma=1.0)


def test_federated_local_train():
    assert fdl.local_train([0, 0], [0, 1], [0, 1], 1, 1.0) == approx([0, 0.25])
    assert fdl.local_train([0, 0], [0, 1], [0, 1], 2, 1.0) == approx([-0.0310883, 0.4689117], abs=1e-6)


def test_federated_fedavg():
    sites = [([0], [0]), ([1], [1])]
    assert fdl.fedavg(sites, 1, 1, 1.0) == approx(fdl.local_train([0, 0], [0, 1], [0, 1], 1, 1.0))   # one step a round = pooled step
    assert fdl.fedavg(sites, 1, 2, 1.0) == approx([-0.0542996, 0.3844707], abs=1e-6)
    w, path = fdl.fedavg(sites, 3, 1, 1.0, history=True)
    assert path.shape == (4, 2) and path[0].tolist() == [0, 0] and path[-1] == approx(w)
    rng = np.random.default_rng(0); X = rng.normal(size=(60, 2)); y = (X[:, 0] + rng.normal(size=60) > 0).astype(float)
    split = [(X[:20], y[:20]), (X[20:], y[20:])]
    assert fdl.fedavg(split, 400, 1, 1.0, l2=0.1) == approx(fdl.ridge_logistic(X, y, 0.1), abs=1e-4)   # E = 1 reaches the pooled optimum


def test_federated_ridge_logistic():
    x, y = [0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 0, 1, 1, 1]
    assert fdl.ridge_logistic(x, y) == approx([-math.log(3), 2 * math.log(3)])
    w = fdl.ridge_logistic(x, y, 0.1)
    assert 0 < w[1] < 2 * math.log(3)
    assert fdl.site_gradient(w, x, y, l2=0.1) == approx([0, 0], abs=1e-9)                 # the gradient vanishes there


def test_federated_zcdp_epsilon():
    assert fdl.zcdp_epsilon(10, 50, 1e-5) == approx(0.25 + 2 * math.sqrt(0.25 * math.log(1e5)))
    assert fdl.zcdp_epsilon(10, 50, 1e-5) == approx(3.6431, abs=1e-4)
    assert fdl.zcdp_epsilon(0, 50, 1e-5) == math.inf
    assert fdl.zcdp_epsilon(5, 50, 1e-5) > fdl.zcdp_epsilon(10, 50, 1e-5)                # less noise spends more


def test_federated_noise_multiplier():
    assert fdl.noise_multiplier(fdl.zcdp_epsilon(10, 50, 1e-5), 50, 1e-5) == approx(10)
    assert fdl.noise_multiplier(math.inf, 50, 1e-5) == 0
    assert fdl.zcdp_epsilon(fdl.noise_multiplier(1.0, 100, 1e-5), 100, 1e-5) == approx(1.0)


def test_federated_sensitivity():
    assert fdl.zcdp_epsilon(20, 50, 1e-5, sensitivity=2) == approx(3.6431, abs=1e-4)           # Δ = 2 at σ = 20 is Δ = 1 at σ = 10
    assert fdl.noise_multiplier(3.6431, 50, 1e-5, sensitivity=2) == approx(20, abs=1e-3)
    assert fdl.noise_multiplier(1.0, 100, 1e-5, 2) == approx(2 * fdl.noise_multiplier(1.0, 100, 1e-5))
    assert fdl.zcdp_epsilon(10, 50, 1e-5, sensitivity=2) > fdl.zcdp_epsilon(10, 50, 1e-5)      # replace-one spends more at the same σ


# ── active (31.06.01) ───────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import active as act  # noqa: E402


def test_active_uncertainty():
    assert act.uncertainty([0.1, 0.5, 0.8]) == approx([0.1, 0.5, 0.2])
    p = np.linspace(0.01, 0.99, 50)
    ent = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    assert (np.argsort(-act.uncertainty(p), kind="stable") == np.argsort(-ent, kind="stable")).all()   # entropy ranks alike


def test_active_pick_uncertain():
    assert act.pick_uncertain([0.1, 0.5, 0.8, 0.45], 2).tolist() == [1, 3]
    assert act.pick_uncertain([0.1, 0.5, 0.8, 0.45], 1, available=[0, 2]).tolist() == [2]
    assert act.pick_uncertain([0.1, 0.5, 0.8, 0.45], 1, available=np.array([True, False, True, False])).tolist() == [2]
    assert act.pick_uncertain([0.1, 0.5, 0.8, 0.45], 2, line=0.2).tolist() == [0, 3]
    assert act.pick_uncertain([0.4, 0.6], 1).tolist() == [0]                                   # a tie goes to the lower index


def test_active_pick_diverse():
    X, p = [[0], [0.1], [5], [0.2]], [0.5, 0.49, 0.3, 0.48]
    assert act.pick_diverse(X, p, 2, shortlist=2).tolist() == [0, 2]
    assert act.pick_diverse(X, p, 2, shortlist=1).tolist() == act.pick_uncertain(p, 2).tolist()   # shortlist 1 = top-k
    assert act.pick_diverse(X, p, 1).tolist() == [0]
    assert act.pick_diverse(X, p, 2, available=[1, 2, 3], shortlist=2).tolist() == [1, 2]


def test_active_active_loop():
    out = act.active_loop([0, 1, 2, 3], [0, 1, 0, 1], [0, 1], 3, 1, "uncertainty", 1.0)
    assert out["order"].tolist() == [0, 1, 2] and out["n"].tolist() == [2, 3] and out["weights"].shape == (2, 2)
    w0 = out["weights"][0]
    assert w0[0] == approx(-0.5 * w0[1]) and w0[1] > 0                                          # p̂ = ½ at x = ½, rising
    assert w0 == approx(fdl.ridge_logistic([0, 1], [0, 1], 0.5))                                # λ/|L| = 1/2
    r = act.active_loop(np.arange(20.0), np.arange(20) % 2, [0, 1], 12, 5, "random", rng=np.random.default_rng(0))
    assert r["n"].tolist() == [2, 7, 12] and len(set(r["order"].tolist())) == 12
    d = act.active_loop(np.arange(20.0), (np.arange(20) > 9) * 1.0, [0, 19], 6, 4, "diverse", shortlist=2)
    assert d["n"].tolist() == [2, 6] and len(set(d["order"].tolist())) == 6
    with pytest.raises(ValueError):
        act.active_loop([0, 1], [0, 1], [0], 2, 1, "greedy")


# ── robustness (31.07.01) ───────────────────────────────────────────────────────────────────────────────────────────
from datasets import load_imaging as _load_imaging  # noqa: E402
from shared.methods import robustness as rob  # noqa: E402

_RW, _RX = [[1.0, -2.0], [0.5, 0.0]], np.array([[[0.6, 0.2], [0.4, 0.5]]])


def test_robustness_linear_score():
    z, g = rob.linear_score(_RW, -0.25)(_RX)
    assert z == approx([0.15]) and g[0] == approx(np.array(_RW))
    assert rob.linear_score(_RW, -0.25)(_RX, grad=False) == approx([0.15])


def test_robustness_fgsm():
    f = rob.linear_score(_RW, -0.25)
    A = rob.fgsm(f, _RX, [1], 0.02)
    assert A[0] == approx(np.array([[0.58, 0.22], [0.38, 0.5]]))
    assert f(A, grad=False) == approx([0.15 - 0.02 * 3.5])
    assert rob.fgsm(f, [[[0.0, 0.2], [0.4, 0.5]]], [1], 0.1)[0] == approx(np.array([[0.0, 0.3], [0.3, 0.5]]))   # held at 0
    assert rob.fgsm(f, _RX, [0], 0.02)[0] == approx(np.array([[0.62, 0.18], [0.42, 0.5]]))                      # other way


def test_robustness_pgd():
    f = rob.linear_score(_RW, -0.25)
    for K in (1, 5, 20):
        A, m = rob.pgd(f, _RX, [1], 0.02, steps=K)
        assert A[0] == approx(np.array([[0.58, 0.22], [0.38, 0.5]])) and m == approx([0.08])
    net = cv.cnn_init(((4, 3, 2),), size=8, seed=1)
    X = np.random.default_rng(0).uniform(0, 1, (6, 8, 8))
    y = (rob.cnn_score(net)(X, grad=False) > 0).astype(int)
    A, m = rob.pgd(rob.cnn_score(net), X, y, 0.05, steps=10)
    assert np.abs(A - X).max() <= 0.05 + 1e-12 and A.min() >= 0 and A.max() <= 1
    assert (m <= (2 * y - 1) * rob.cnn_score(net)(X, grad=False) + 1e-12).all()        # never worse than the start


def test_robustness_line_flip():
    f = rob.linear_score(_RW, -0.25)
    tol = 0.5 / 100 / 2 ** 12
    assert rob.line_flip(f, _RX, -np.sign(np.array(_RW))[None], [1])[0] == approx(0.15 / 3.5, abs=tol)
    assert rob.line_flip(f, _RX, np.ones((1, 2, 2)), [1])[0] == approx(0.3, abs=tol)
    assert rob.line_flip(f, _RX, np.ones((1, 2, 2)), [0])[0] == 0.0                     # already on the other side
    assert np.isinf(rob.line_flip(f, _RX, np.ones((1, 2, 2)), [1], top=0.2)[0])


def test_robustness_pgd_flip():
    f = rob.linear_score(_RW, -0.25)
    assert rob.pgd_flip(f, _RX, [1], steps=5)[0] == approx(0.15 / 3.5, abs=0.5 / 2 ** 12)
    assert np.isinf(rob.pgd_flip(f, _RX, [1], top=0.04, steps=5)[0])


def test_robustness_cnn_score():
    net = cv.cnn_init(((4, 3, 2),), size=8, seed=1)
    X = np.random.default_rng(0).uniform(0, 1, (3, 8, 8))
    z, g = rob.cnn_score(net)(X)
    assert z == approx(cv.cnn_predict_proba(net, X, logit=True))
    h = 1e-6; E = np.zeros_like(X); E[:, 2, 3] = h
    assert g[:, 2, 3] == approx((rob.cnn_score(net)(X + E, grad=False) - z) / h, abs=1e-4)
    zc, gc = rob.cnn_score(net, cut=0.2)(X)
    assert zc == approx(z - 0.2) and np.allclose(gc, g)                                   # a moved cut-off shifts z only
    assert rob.cnn_score(net, cut=0.2)(X, grad=False) == approx(z - 0.2)
    zh, gh = rob.cnn_score(_cv_hand_net(), cut=0.2)([[[0, 1], [1, 1]]])                  # Hand-derived: 0.5 - 0.2 = 0.3
    assert zh == approx([0.3]) and np.allclose(gh, [[[0, 1], [1, 1]]])


def test_robustness_adversarial_fit():
    X, y = _load_imaging(64, size=8, seed=3)
    a = rob.adversarial_fit(X, y, 0.0, blocks=((4, 3, 2),), epochs=2, batch=16, seed=5)
    b = cv.cnn_fit(X, y, blocks=((4, 3, 2),), epochs=2, batch=16, seed=5)["last"]
    assert all(np.allclose(p, q) for p, q in zip(cv._params(a["net"]), cv._params(b)))
    c = rob.adversarial_fit(X, y, 0.04, blocks=((4, 3, 2),), epochs=3, batch=16, warmup=2, clean=0.5, steps=3, seed=5)
    assert c["eps"] == approx([0.02, 0.04, 0.04]) and c["loss"].shape == (3,)


# ── serving (31.08.01) ──────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import serving as sv  # noqa: E402


def test_serving_fit_scaler():
    s = sv.fit_scaler([[1, 5], [3, 5]])
    assert s["mean"] == approx([2, 5]) and s["sd"] == approx([1, 1])
    assert sv.fit_scaler([[7, -2]])["sd"] == approx([1, 1])                              # one row: no spread, divided by 1
    c = sv.fit_scaler([[0.1], [0.1], [0.1]])
    assert c["sd"][0] == 1 and (sv.scale([[0.1], [0.1], [0.1]], c) == 0).all()          # constant column: exactly 0, not rounding noise


def test_serving_scale():
    assert sv.scale([[4, 5]], {"mean": [2, 5], "sd": [1, 1]}) == approx(np.array([[2, 0]]))
    X = np.random.default_rng(0).normal(3, 2, (50, 2)); s = sv.fit_scaler(X)
    assert sv.scale(X[:5], s) == approx(sv.scale(X, s)[:5])                               # a row's value ignores its neighbours


def test_serving_refit_scale():
    assert sv.refit_scale([[1], [3], [10]], [0, 0, 1]) == approx(np.array([[-1], [1], [0]]))
    X = np.random.default_rng(1).normal(0, 1, (6, 3))
    assert sv.refit_scale(X, np.arange(6)) == approx(np.zeros((6, 3)))                  # scored one at a time: all 0
    assert sv.refit_scale(X, np.zeros(6)) == approx(sv.scale(X, sv.fit_scaler(X)))      # one batch: that batch's own z
    b = np.array([2, 0, 2, 1, 0, 2]); R = sv.refit_scale(X, b)
    assert all(np.allclose(R[b == g], sv.scale(X[b == g], sv.fit_scaler(X[b == g]))) for g in (0, 1, 2))


def test_serving_parity_check():
    r = sv.parity_check([[0, 1], [2, 3]], [[0, 1], [2, 3.5]], weights=[1, 2])
    assert r["mismatch"].tolist() == [False, True] and r["share"] == approx(0.5) and r["first"] == 1
    assert r["by_feature"] == approx([0, 0.5]) and r["max_abs"] == approx([0, 0.5]) and r["gap"] == approx([0, -1])
    same = sv.parity_check([[0, 1]], [[0, 1 + 1e-12]])
    assert same["share"] == 0 and same["first"] == -1 and same["gap"] is None


def test_serving_ks_check():
    r = sv.ks_check([[1], [2]], [[2], [3]])
    assert r["D"] == approx([0.5]) and r["crit"] == approx(1.6276236, abs=1e-6) and not r["alarm"]
    ref = np.arange(1000.0)[:, None]
    assert sv.ks_check(ref, ref + 2000)["alarm"] and sv.ks_check(ref, ref)["D"] == approx([0])


# ── synthesis (31.09.01) ────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import synthesis as sy  # noqa: E402


def test_synthesis_smoothed_bootstrap():
    r = sy.smoothed_bootstrap([[0], [10]], 200_000, 0.2, seed=1)                         # Hand-derived: H = 0.04 x 50 = 2
    assert r["X"].mean() == approx(5, rel=0.01) and r["X"].var() == approx(27, rel=0.01) and r["y"] is None
    X = np.arange(12.0).reshape(6, 2); y = np.arange(6)
    c = sy.smoothed_bootstrap(X, 50, 0.0, y=y, seed=2)
    assert np.array_equal(c["X"], X[c["source"]]) and np.array_equal(c["y"], y[c["source"]])  # h = 0: copies
    n = sy.smoothed_bootstrap(X, 50, 0.3, y=y, seed=2)
    assert np.array_equal(n["source"], c["source"]) and np.array_equal(n["y"], c["y"]) and not np.allclose(n["X"], c["X"])
    big = sy.smoothed_bootstrap(np.random.default_rng(3).normal(0, 1, (2000, 1)), 200_000, 0.0, seed=4)
    assert np.unique(big["source"]).size / 2000 == approx(1 - math.exp(-100), abs=0.01)  # 100 draws per record: all used
    once = sy.smoothed_bootstrap(np.zeros((5000, 1)), 5000, 0.0, seed=5)
    assert np.unique(once["source"]).size / 5000 == approx(1 - (1 - 1 / 5000) ** 5000, abs=0.01)   # 0.632


def test_synthesis_gaussian_synthesiser():
    sq0 = np.array([[0, 0], [2, 0], [0, 2], [2, 2]], float)
    X, y = np.vstack([sq0, sq0 + [10, 0]]), np.array([0] * 4 + [1] * 4)
    r = sy.gaussian_synthesiser(X, y, 200_000, seed=6)
    assert (r["y"] == 1).mean() == approx(0.5, abs=0.005)
    for c, mu in ((0, [1, 1]), (1, [11, 1])):
        Z = r["X"][r["y"] == c]
        assert Z.mean(0) == approx(mu, abs=0.02) and Z.var(0) == approx([4 / 3, 4 / 3], abs=0.02)
    assert not (np.isin(r["X"], X).all(1)).any()                                            # no real record carried over


def test_synthesis_membership_scores():
    assert sy.membership_scores([0, 3], [1]) == approx([-1, -2])                          # Hand-derived
    assert sy.membership_scores([0, 3], [1], [4]) == approx([math.log(4), -math.log(2)])
    s = sy.membership_scores([[0, 0]], [[0, 0]], [[3, 4]])
    assert s[0] == approx(math.log(5) - math.log(1e-12))                                  # an exact copy stays finite


# ── uplift (31.10.01) ───────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import uplift as up  # noqa: E402


def _cell_means(X, y):
    keys = np.unique(X[:, 0])
    return dict(zip(keys, [y[X[:, 0] == k].mean() for k in keys]))


def test_uplift_t_learner():
    X = np.array([0, 0, 1, 1, 0, 0, 1, 1.0])[:, None]; t = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y = np.array([1, 3, 4, 6, 2, 2, 2, 4.0])                                                # Hand-derived
    r = up.t_learner(X, y, t, _cell_means, lambda m, Z: np.array([m[z] for z in Z[:, 0]]), X_new=[[0], [1]])
    assert r["mu1"] == approx([2, 5]) and r["mu0"] == approx([2, 3]) and r["tau"] == approx([0, 2])
    with pytest.raises(ValueError):
        up.t_learner(X, y, np.ones(8), _cell_means, None)


def test_uplift_effect_split():
    x, y, t = [1, 2, 3, 4, 5, 6], [0, 2, 1, 1, 3, 1], [1, 0, 1, 0, 1, 0]
    r = up.effect_split(x, y, t)                                                            # Hand-derived
    assert r["cut"] == approx([2.5, 3.5, 4.5]) and r["tau_left"] == approx([-2, -1.5, -1])
    assert r["tau_right"] == approx([1, 2, 2]) and r["score"] == approx([12, 18.75, 12]) and r["best"] == 1
    none = up.effect_split(x, y, t, min_leaf=2)                                             # 5 and 6 hold one of each arm
    assert len(none["cut"]) == 0 and none["best"] == -1


def test_uplift_causal_forest_fit():
    x, y, t = np.arange(1, 7.0), np.array([0, 2, 1, 1, 3, 1.0]), np.array([1, 0, 1, 0, 1, 0])
    cf = up.causal_forest_fit(x, y, t, n_trees=1, min_leaf=1, max_depth=1, sample_share=1, honest=False)   # Hand-derived
    assert cf["trees"][0]["threshold"][0] == approx(3.5) and cf["trees"][0]["value"][1:] == approx([-1.5, 2])
    rng = np.random.default_rng(0); n = 4000                                               # a step effect, randomised
    X = rng.normal(0, 1, (n, 2)); T = rng.integers(0, 2, n); tau = np.where(X[:, 0] > 0, 1.0, 0.0)
    Y = X[:, 1] + T * tau + rng.normal(0, 0.5, n)
    f = up.causal_forest_fit(X, Y, T, n_trees=50, min_leaf=20, seed=1)
    assert up.forest_predict(f, [[-1.5, 0], [1.5, 0]]) == approx([0, 1], abs=0.15)
    for tr in f["trees"]:                                                                   # honest leaves: 20 of each arm
        assert (tr["n"][tr["feature"] < 0] >= 40).all()


def test_uplift_regression_forest_fit():
    rf = up.regression_forest_fit([1, 2, 3, 4], [1, 1, 3, 5], n_trees=1, min_leaf=1, max_depth=1, sample_share=1,
                                  honest=False)                                             # Hand-derived
    assert rf["trees"][0]["threshold"][0] == approx(2.5) and rf["trees"][0]["value"][1:] == approx([1, 4])
    rng = np.random.default_rng(2); X = rng.uniform(0, 1, (3000, 1)); Y = 2 * X[:, 0] + rng.normal(0, 0.1, 3000)
    f = up.regression_forest_fit(X, Y, n_trees=50, min_leaf=10, seed=3)
    assert up.forest_predict(f, [[0.5]]) == approx([1.0], abs=0.05)
    assert up.forest_predict(f, [[5.0]])[0] < 2.05                                          # no reach beyond the data


def test_uplift_forest_predict():
    x, y, t = np.arange(1, 7.0), np.array([0, 2, 1, 1, 3, 1.0]), np.array([1, 0, 1, 0, 1, 0])
    cf = up.causal_forest_fit(x, y, t, n_trees=1, min_leaf=1, max_depth=1, sample_share=1, honest=False)
    assert up.forest_predict(cf, [[2], [5]]) == approx([-1.5, 2])                          # Hand-derived
    rf = up.regression_forest_fit([1, 2, 3, 4], [1, 1, 3, 5], n_trees=1, min_leaf=1, max_depth=1, sample_share=1,
                                  honest=False)
    assert up.forest_predict(rf, [[0], [9]]) == approx([1, 4])


def test_uplift_top_share():
    assert up.top_share([0.1, 0.4, 0.3, 0.4], 0.5).tolist() == [False, True, False, True]  # Hand-derived
    assert up.top_share([0.1, 0.4, 0.3, 0.4], 0.25).tolist() == [False, True, False, False]
    assert up.top_share([0.1, 0.4], 0).sum() == 0 and up.top_share([0.1, 0.4], 1).all()


def test_uplift_policy_summary():
    r = up.policy_summary([0.5, 0.1, 0.3, -0.1], [1, 1, 0, 0], cost=0.2)                   # Hand-derived
    assert r["gain"] == approx(0.15) and r["net"] == approx(0.05) and r["share"] == approx(0.5)
    assert r["sensitivity"] == approx(0.5) and r["specificity"] == approx(0.5) and r["worth"] == approx(0.5)
    assert math.isnan(up.policy_summary([1, 2], [1, 0])["specificity"])                   # nobody not worth treating


# ── targettrial (31.11.01) ──────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import targettrial as tt  # noqa: E402

INF, NAN = math.inf, math.nan


def test_targettrial_align():
    zero, start, event = [2, 2, 1, 0, 0, NAN], [2, INF, 0, 4, INF, INF], [5, 1, 9, INF, 3, INF]       # Hand-derived
    r = tt.align(zero, start, event)
    assert r["eligible"].tolist() == [True, False, False, True, True, False]
    assert r["arm"].tolist() == [1, 0, 0, 0, 0, 0] and r["outcome"].tolist() == [1, 0, 0, 0, 1, 0]
    assert r["time"][[0, 4]].tolist() == [3, 3] and np.isinf(r["time"][[1, 2, 3, 5]]).all()
    assert tt.align(zero, start, event, window=12)["arm"].tolist() == [1, 0, 0, 1, 0, 0]
    assert tt.align([0], [INF], [12], horizon=12)["outcome"].tolist() == [0]                         # month 12 is outside
    with pytest.raises(ValueError):
        tt.align([0, 1], [0], [0])


def test_targettrial_cumulative_risk():
    r = tt.cumulative_risk([0, 2, INF, 1, INF], [1, 1, 1, 0, 0], horizon=3)                          # Hand-derived
    assert r["treated"] == approx([1 / 3, 1 / 3, 2 / 3]) and r["untreated"] == approx([0, 0.5, 0.5])
    assert r["difference"] == approx([1 / 3, -1 / 6, 1 / 6]) and r["month"].tolist() == [0, 1, 2]
    assert tt.cumulative_risk([0, 2, INF, 1, INF], [1, 1, 1, 0, 0], w=[2, 1, 1, 1, 1], horizon=1)["treated"] == approx([0.5])
    with pytest.raises(ValueError):
        tt.cumulative_risk([0, 1], [1, 1])


def _basket(pid, *items, age="65-79"):
    return [(pid, age, i, "condition" if i.startswith("cond:") else "drug", 0) for i in items]


def test_targettrial_prescribing_world():
    import pandas as pd
    rows = _basket(0, "cond:pain", "cond:anticoag", "cond:mental_health", "warfarin", "opioid", "benzodiazepine")
    rows += _basket(1, "cond:pain", "cond:anticoag", "lmwh", "nsaid")
    f = pd.DataFrame(rows, columns=["patient_id", "age_band", "item", "kind", "adverse_event"])
    w = tt.prescribing_world(f, gap=0, hazard=0.5, horizon=1, lean=50)                                 # Hand-derived
    assert w.meds.tolist() == [3, 1] and w.k0.tolist() == [1, 0] and w.adds.tolist() == [1, 0]
    assert w.risk_if_not.tolist() == approx([0.5, 0]) and w.risk_if_nsaid.tolist() == approx([0.75, 0])
    assert w.anticoag.tolist() == ["warfarin/doac", "lmwh only"] and w.visit.tolist() == [0, 0] and w.start.tolist() == [0, 0]
    assert np.isinf(w.event[1]) and w.mh_meds.tolist() == [1, 0]
    many = pd.DataFrame([r for p in range(20000) for r in _basket(p, "cond:pain", "warfarin", "opioid", "benzodiazepine")],
                        columns=f.columns)
    W = tt.prescribing_world(many, gap=0, hazard=0.1, lean=50, seed=1)
    assert (W.event_if_not == 0).mean() == approx(0.1, abs=0.01) and (W.event_if_nsaid == 0).mean() == approx(0.19, abs=0.01)
    assert (W.event_if_nsaid <= W.event_if_not).all() and (W.event == W.event_if_nsaid).all()
    late = tt.prescribing_world(many, gap=11, hazard=0.1, lean=-50, seed=2)                         # nobody given an NSAID
    assert np.isinf(late.start).all() and (late.event == late.event_if_not).all()
    before = late.event_if_not < late.visit                                                          # same month either way
    assert (late.event_if_nsaid[before] == late.event_if_not[before]).all()


# ── subword (32.01.01) ──────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import subword as sw  # noqa: E402

_TOY = {"low": 5, "lower": 2, "newest": 6, "widest": 3}                                    # Sennrich et al. (2016)'s corpus


def test_subword_pretokenise():
    assert sw.pretokenise("72yo presents with Chest pain, 7/10.") == ["72yo", "presents", "with", "chest", "pain", "7", "10"]
    assert sw.pretokenise("") == [] and sw.pretokenise("h/a, n&v") == ["h", "a", "n", "v"]


def test_subword_word_frequencies():
    assert sw.word_frequencies(["chest pain", "Chest, pain; pain"]) == {"chest": 2, "pain": 3}


def test_subword_bpe_fit():
    m = sw.bpe_fit(_TOY, 4)                                                                     # Hand-derived
    assert m["merges"] == [("e", "s"), ("es", "t_"), ("l", "o"), ("e", "w")]
    assert m["count"] == [9, 9, 7, 6] and m["tied"] == [2, 1, 1, 3]
    assert m["alphabet"] == sorted(set("lownerstid") - {"r", "t", "w"} | {"r_", "t_", "w_", "w"})
    assert m["vocab"][-4:] == ["es", "est_", "lo", "ew"] and len(m["vocab"]) == len(m["alphabet"]) + 4
    assert m["segments"]["newest"] == ["n", "ew", "est_"] and m["segments"]["low"] == ["lo", "w_"]
    full = sw.bpe_fit(_TOY)                                                                     # until no pair is left
    assert all(len(s) == 1 for s in full["segments"].values()) and set(full["whole_at"]) == set(_TOY)
    assert full["whole_at"]["low"] < full["whole_at"]["lower"] and max(full["whole_at"].values()) == len(full["merges"])
    tot = lambda mm: sum(f * len(mm["segments"][w]) for w, f in _TOY.items())
    assert tot(sw.bpe_fit(_TOY, 0)) - tot(m) == 9 + 9 + 7 + 6                                   # each merge removes its count
    assert sw.bpe_fit({"a": 3}, None)["merges"] == [] and sw.bpe_fit({"a": 3})["whole_at"] == {"a": 0}
    last = sw.bpe_fit(_TOY, 4, ties="last")                                                     # the other tie rule
    assert last["merges"] == [("s", "t_"), ("e", "st_"), ("l", "o"), ("w", "est_")] and last["count"] == [9, 9, 7, 6]
    with pytest.raises(ValueError):
        sw.bpe_fit(_TOY, 1, ties="random")


def test_subword_bpe_encode():
    m = sw.bpe_fit(_TOY, 4)
    assert sw.bpe_encode("lowest", m) == ["lo", "w", "est_"] and sw.bpe_encode("lowest", m, k=1) == ["l", "o", "w", "es", "t_"]
    assert sw.bpe_encode("lowest", m, k=0) == list("lowes") + ["t_"] and sw.bpe_encode("", m) == []
    assert sw.bpe_encode("zq", m) == ["z", "q_"]                                               # unseen letters stay pieces
    rng = np.random.default_rng(0)
    words = {"".join(rng.choice(list("abcde"), rng.integers(1, 8))): int(rng.integers(1, 20)) for _ in range(60)}
    big = sw.bpe_fit(words)
    for k in (0, 3, 10, 25, len(big["merges"])):                                              # replay = training segments
        mk = sw.bpe_fit(words, k)
        assert all(sw.bpe_encode(w, big, k) == mk["segments"][w] for w in words)


def test_subword_bpe_tokenise():
    m = sw.bpe_fit(_TOY, 4)
    assert sw.bpe_tokenise(["low, lowest"], m) == [["lo", "w_", "lo", "w", "est_"]]
    assert sw.bpe_tokenise(["Low", ""], m, k=0) == [["l", "o", "w_"], []]


def test_subword_piece_counts():
    X = sw.piece_counts([["lo", "w_", "lo"], ["est_", "zz"]], ["lo", "w_", "est_"])
    assert X.tolist() == [[2, 1, 0], [0, 0, 1]] and X.dtype.kind == "i"


def test_subword_shared_letters():
    assert sw.shared_letters(["lo", "w", "est_"], ["lo", "w_"]) == 2
    assert sw.shared_letters(["a", "a", "b_"], ["a", "b_"]) == 2 and sw.shared_letters(["x_"], ["y_"]) == 0
    assert sw.shared_letters(["per", "pril_"], ["ram", "i", "pril_"]) == 4
    assert sw.shared_letters(["a", "a", "b_"], ["a", "b_"], min_letters=2) == 0
    assert sw.shared_letters(["az", "e", "pam_"], ["t", "e", "m", "az", "e", "p", "a", "m_"], min_letters=2) == 2


# ── incontext (32.02.01) ────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import incontext as icl  # noqa: E402


def test_incontext_shift_line():
    assert icl.shift_line(0.5, math.log(3)) == approx(0.25) and icl.shift_line(0.7, 2.0) == approx(0.239996, abs=1e-6)   # Hand-derived
    p = np.array([0.05, 0.35, 0.7, 0.975])
    assert icl.shift_line(p, 0.0) == approx(p) and (np.diff(icl.shift_line(p, 2.0)) > 0).all()                            # order kept
    odds = lambda q: q / (1 - q)
    assert odds(icl.shift_line(p, 2.0)) == approx(odds(p) * math.exp(-2.0))                                                # odds × e^−gap
    assert icl.shift_line(icl.shift_line(p, 1.5), -1.5) == approx(p)


def test_incontext_tag_lists():
    X, Y = icl.tag_lists([[5], [6, 7]], [1, 0], 2, 3)                                                                      # Hand-derived
    assert X.tolist() == [[5, 3, 2, 6, 7, 3, 1]] and Y.tolist() == [[0, 2, 0, 0, 0, 1, 0]]
    X, Y = icl.tag_lists([[5], [6, 7], [8], [9]], [0, 1, 1, 0], 2, 3, tag_codes=(10, 11))
    assert X.tolist() == [[5, 3, 10, 6, 7, 3, 11], [8, 3, 11, 9, 3, 10, 0]] and Y.tolist() == [[0, 1, 0, 0, 0, 2, 0], [0, 2, 0, 0, 1, 0, 0]]
    assert icl.tag_lists([[5], [6], [7]], [1, 0, 1], 2, 3)[0].shape == (1, 6)                                              # a part list is dropped


def test_incontext_prompts():
    X, at = icl.prompts([[5]], [1], [[6, 7], [8]], 3)                                                                      # Hand-derived
    assert X.tolist() == [[5, 3, 2, 6, 7, 3], [5, 3, 2, 8, 3, 0]] and at.tolist() == [5, 4]
    X, at = icl.prompts([], [], [[6, 7], [8]], 3)
    assert X.tolist() == [[6, 7, 3], [8, 3, 0]] and at.tolist() == [2, 1]
    X, at = icl.prompts([[5], [9, 9]], [0, 1], [[4]], 3, tag_codes=(10, 11))
    assert X.tolist() == [[5, 3, 10, 9, 9, 3, 11, 4, 3]] and X[0, at[0]] == 3


def test_incontext_tag_chance():
    from shared.methods import transformers as tf
    net = tf.transformer_init(12, 2, hidden=4, heads=2, blocks=1, seed=1)
    X, at = icl.prompts([[5], [6, 7]], [1, 0], [[8], [9, 10], [11]], 3)
    blank = dict(net, p={**net["p"], "O": np.zeros((4, 2), np.float32), "o": np.zeros(2, np.float32)})
    assert icl.tag_chance(blank, X, at) == approx(0.5)                                                                     # Hand-derived
    tilted = dict(blank, p={**blank["p"], "o": np.array([0.0, math.log(3)], np.float32)})
    assert icl.tag_chance(tilted, X, at) == approx(0.75, abs=1e-6)
    z = tf.transformer_forward(net, X)["z"].astype(float)[np.arange(3), at]
    assert icl.tag_chance(net, X, at, batch=2) == approx(1 / (1 + np.exp(z[:, 0] - z[:, 1])), abs=1e-6)                   # batches agree
    later = X.copy()
    later[0, at[0] + 1:] = 0
    assert icl.tag_chance(net, later, at)[0] == approx(icl.tag_chance(net, X, at)[0], abs=1e-6)                          # causal


def test_incontext_ideal_reader():
    r = icl.ideal_reader([[0.8, 0.2]], [1], [0.5, 0.5], [[0.5, 0.1]])                                                     # Hand-derived
    assert r["posterior"] == approx([0.8, 0.2]) and r["chance"] == approx([0.42])
    r = icl.ideal_reader([[0.8, 0.2]], [0], [0.5, 0.5], [[0.5, 0.1]])
    assert r["posterior"] == approx([0.2, 0.8]) and r["chance"] == approx([0.18])
    assert icl.ideal_reader(np.zeros((0, 2)), np.zeros(0), [0.5, 0.5], [[0.5, 0.1]])["chance"] == approx([0.3])
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 6)
    P = np.c_[p, icl.shift_line(p, 2.0)]
    t = np.array([1, 0, 0, 1, 0, 1])
    base = icl.ideal_reader(P, t, [0.5, 0.5], P)
    for perm in itertools.permutations(range(6)):
        perm = list(perm)
        assert icl.ideal_reader(P[perm], t[perm], [0.5, 0.5], P)["chance"] == approx(base["chance"])                      # order
        assert icl.ideal_reader(P, t[perm], [0.5, 0.5], P)["posterior"] == approx(base["posterior"])                      # count only
    other = np.c_[p, p ** 2]                                                                                               # not a shift
    assert icl.ideal_reader(other, t, [0.5, 0.5], P)["posterior"] != approx(icl.ideal_reader(other, t[::-1], [0.5, 0.5], P)["posterior"])
    many = icl.ideal_reader(np.stack([P[:3], P[3:]]), np.stack([t[:3], t[3:]]), [0.3, 0.7], P)
    assert many["posterior"].shape == (2, 2) and many["chance"].shape == (2, 6)
    assert many["chance"][1] == approx(icl.ideal_reader(P[3:], t[3:], [0.3, 0.7], P)["chance"])
    tiny = icl.ideal_reader(np.full((400, 2), [0.9, 0.1]), np.ones(400), [0.5, 0.5], [[1.0, 0.0]])                       # no underflow
    assert tiny["posterior"] == approx([1.0, 0.0])


def test_incontext_reassign_tags():
    rng = np.random.default_rng(1)
    seen = {tuple(icl.reassign_tags(np.array([1, 0, 0]), rng)) for _ in range(200)}                                         # Hand-derived
    assert seen == {(0, 1, 0), (0, 0, 1)}
    assert icl.reassign_tags(np.array([1, 1, 1]), rng).tolist() == [1, 1, 1] and icl.reassign_tags(np.array([], int), rng).size == 0
    t = np.array([1, 1, 0, 0, 1])
    s = icl.reassign_tags(t, rng)
    assert s.sum() == t.sum() and (s != t).any()


# ── vectorsearch (32.04.01) ─────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import vectorsearch as vsr  # noqa: E402

VS_CHAIN = np.array([[0.0], [1.0], [3.0], [6.0]])                                                                             # rows 0–3 hold the points 0, 1, 3, 6


def _vs_chain(compiled=True):
    return vsr.hnsw_build(VS_CHAIN, M=2, ef_construction=4, levels=[0, 0, 0, 0], compiled=compiled)


def _vs_cloud(n=500, d=6, seed=0):
    rng = np.random.default_rng(seed)
    cent = rng.normal(size=(4, d)) * 3
    return cent[rng.integers(4, size=n)] + rng.normal(size=(n, d)), rng.normal(size=(30, d)) * 2


def test_vectorsearch_exact_search():
    r = vsr.exact_search([[0, 0], [1, 0], [0, 2]], [[0.9, 0.1]], k=2)                                                     # Hand-derived
    assert r["I"].tolist() == [[1, 0]] and r["D"][0] == approx([0.02, 0.82]) and r["computed"].tolist() == [3]
    rng = np.random.default_rng(0)
    X, Q = rng.normal(size=(300, 5)), rng.normal(size=(40, 5))
    full = ((Q[:, None] - X[None]) ** 2).sum(-1)
    r = vsr.exact_search(X, Q, k=7, batch=16)
    assert np.array_equal(r["I"], np.argsort(full, 1, kind="stable")[:, :7]) and r["D"] == approx(np.sort(full, 1)[:, :7])
    assert vsr.exact_search([[1.0], [1.0], [0.0]], [[1.0]], k=2)["I"].tolist() == [[0, 1]]                                # ties by row
    assert vsr.exact_search(X[:3], Q[:2], k=10)["I"].shape == (2, 3)                                                       # k capped at N


def test_vectorsearch_knn_recall():
    assert vsr.knn_recall([[0.1, 0.3], [0.2, 0.2], [0.1, np.inf]], [[0.1, 0.2]] * 3) == approx([0.5, 1.0, 0.5])          # Hand-derived
    assert vsr.knn_recall([[0.0, 0.0]], [[0.0, 0.0]]) == approx([1.0])                                                     # ties count
    assert vsr.knn_recall([[0.2 + 5e-10, 0.3]], [[0.1, 0.2]]) == approx([0.5])                                             # within tol


def test_vectorsearch_hnsw_levels():
    assert vsr.hnsw_levels(3, 16, u=[0.5, 0.95, 0.999]).tolist() == [0, 1, 2]                                              # Hand-derived
    lv = vsr.hnsw_levels(200000, 4, seed=1)
    assert (lv >= 1).mean() == approx(0.25, abs=0.004) and (lv >= 2).mean() == approx(0.0625, abs=0.002)                   # P(ℓ ≥ l) = M^−l
    assert np.array_equal(vsr.hnsw_levels(50, 8, seed=3), vsr.hnsw_levels(50, 8, seed=3))
    with pytest.raises(ValueError):
        vsr.hnsw_levels(5, 1)


def test_vectorsearch_hnsw_build():
    for compiled in (False, True):
        ix = _vs_chain(compiled)                                                                                              # Hand-derived
        assert [ix["links0"][i, :ix["deg0"][i]].tolist() for i in range(4)] == [[1], [0, 2], [1, 3], [2]]
        assert ix["computed"] == 9 and ix["per_insert"].tolist() == [0, 1, 3, 5] and ix["entry"] == 0 and ix["top"] == 0
    X, _ = _vs_cloud()
    a, b = vsr.hnsw_build(X, M=5, ef_construction=20, compiled=False), vsr.hnsw_build(X, M=5, ef_construction=20)
    assert np.array_equal(a["links0"], b["links0"]) and np.array_equal(a["linksU"], b["linksU"]) and a["computed"] == b["computed"]
    assert a["entry"] == int(np.argmax(a["levels"])) and a["top"] == a["levels"].max()                                     # first on the top layer
    assert a["deg0"].max() <= 10 and a["degU"].max() <= 5 and (a["deg0"][1:] >= 1).all()
    for i in range(len(X)):                                                                                                # no self-links, no repeats
        row = a["links0"][i, :a["deg0"][i]]
        assert i not in row and len(set(row.tolist())) == len(row)
    with pytest.raises(ValueError):
        vsr.hnsw_build(X, levels=[0, 1])


def test_vectorsearch_hnsw_search():
    for compiled in (False, True):
        r = vsr.hnsw_search(_vs_chain(compiled), [[5.2]], k=1, ef=1, trace=True, compiled=compiled)                           # Hand-derived
        assert r["I"].tolist() == [[3]] and r["D"][0] == approx([0.64]) and r["computed"].tolist() == [4]
        assert r["trace"][0][:, 2].tolist() == [0, 1, 2, 3] and r["trace"][0][:, 3] == approx([27.04, 17.64, 4.84, 0.64])
    X, Q = _vs_cloud()
    ix = vsr.hnsw_build(X, M=5, ef_construction=20)
    ex = vsr.exact_search(X, Q, k=5)
    full = vsr.hnsw_search(ix, Q, k=5, ef=len(X))
    assert vsr.knn_recall(full["D"], ex["D"]) == approx(np.ones(len(Q))) and (full["computed"] >= len(X)).all()           # ef ≥ N: exact
    a, b = vsr.hnsw_search(ix, Q, k=5, ef=6, compiled=False), vsr.hnsw_search(ix, Q, k=5, ef=6)
    assert np.array_equal(a["I"], b["I"]) and np.array_equal(a["computed"], b["computed"])
    assert (np.diff(b["D"], axis=1) >= 0).all() and (b["computed"] < len(X)).all()
    tr = vsr.hnsw_search(ix, Q[:2], k=5, ef=6, trace=True)
    assert [len(t) for t in tr["trace"]] == b["computed"][:2].tolist()                                                     # one row per computation
    assert vsr.hnsw_search(_vs_chain(), [[5.2]], k=6, ef=1)["I"][0].tolist()[4:] == [-1, -1]                                 # fewer than k found


def test_vectorsearch_hnsw_edges():
    assert vsr.hnsw_edges(_vs_chain()).tolist() == [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]]                          # Hand-derived
    X, _ = _vs_cloud()
    ix = vsr.hnsw_build(X, M=5, ef_construction=20)
    assert len(vsr.hnsw_edges(ix, 0)) == ix["deg0"].sum() and len(vsr.hnsw_edges(ix, 1)) == ix["degU"][:, 0].sum()
    assert np.isin(vsr.hnsw_edges(ix, 1), np.where(ix["levels"] >= 1)[0]).all()                                            # layer 1 holds only its own


def test_vectorsearch_hnsw_reachable():
    ix = _vs_chain()
    assert vsr.hnsw_reachable(ix).tolist() == [True, True, True, True]                                                    # Hand-derived
    ix["links0"][1] = [0, -1, -1, -1]
    ix["deg0"][1] = 1
    assert vsr.hnsw_reachable(ix).tolist() == [True, True, False, False]
    X, _ = _vs_cloud()
    assert vsr.hnsw_reachable(vsr.hnsw_build(X, M=5, ef_construction=20)).all()


# ── extraction (32.05.01) ───────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import extraction as ext  # noqa: E402


def test_extraction_read_record():
    r = ext.read_record(['54', 'for a week', 'cough', 'fever', '<end>', 'obs stable'], ('age', 'onset'), '<end>', ('finding',))
    assert r == {'age': '54', 'onset': 'for a week', 'list': ['cough', 'fever'], 'finding': 'obs stable'}                 # Hand-derived
    assert ext.read_record(['54'], ('age', 'onset'), '<end>', ('finding',)) == {'age': '54', 'onset': '-', 'list': [], 'finding': '-'}
    assert ext.read_record(['54', 'x', 'cough'], ('age', 'onset'), '<end>', ('finding',))['list'] == ['cough']          # no end: list runs on
    assert ext.read_record(['54', 'x', '<end>'], ('age', 'onset'), '<end>', ('finding',), blank=None)['finding'] is None
    assert ext.read_record(['<end>', 'x', '<end>', 'f'], ('age', 'onset'), '<end>', ('finding',))['list'] == []        # end looked for after the singles


def test_extraction_field_outcomes():
    o = ext.field_outcomes([54, 'not stated', 32, 'not stated', 'unsure', 61], [54, 70, 'not stated', 'not stated', 61, 62])
    assert o.tolist() == ['right', 'missed', 'invented', 'abstained', 'unsure', 'wrong']                                  # Hand-derived
    assert ext.field_outcomes(['unsure'], ['not stated']).tolist() == ['unsure']
    s = ext.field_outcomes([frozenset({'a', 'b'}), frozenset({'a'})], [frozenset({'b', 'a'}), frozenset({'a', 'c'})])
    assert s.tolist() == ['right', 'wrong']                                                                                 # list fields as sets
    assert ext.field_outcomes(['-', 'x'], ['n', 'n'], none='n', unsure='?').tolist() == ['invented', 'invented']


def test_extraction_list_agreement():
    a = ext.list_agreement([['a', 'b'], ['a', 'a', 'c'], ['d']], [['b', 'a'], ['a', 'b', 'c'], ['e']])
    assert a['exact'].tolist() == [True, False, False] and a['omitted'].tolist() == [0, 1, 1]                           # Hand-derived
    assert a['extra'].tolist() == [0, 0, 1] and a['sensitivity'] == approx(4 / 6) and a['precision'] == approx(0.8)
    e = ext.list_agreement([[]], [['a']])
    assert e['omitted'].tolist() == [1] and e['sensitivity'] == 0.0 and np.isnan(e['precision'])


def test_extraction_withhold():
    assert ext.withhold(['54', 'for a week', '32'], [0.999, 0.909, 0.958], 0.95).tolist() == ['54', 'unsure', '32']       # Hand-derived
    assert ext.withhold(['a', 'b'], [0.2, 1.0], 0.0).tolist() == ['a', 'b']
    assert ext.withhold(['a', 'b'], [0.2, 1.0], 1.01, unsure='?').tolist() == ['?', '?']
    assert ext.withhold([frozenset({'a'})], [0.5], 0.4).tolist() == [frozenset({'a'})]


def test_extraction_confidence_score():
    assert ext.confidence_score(['right', 'invented', 'unsure', 'abstained'], 0.75) == approx(-0.25)                     # Hand-derived
    assert ext.confidence_score(['right', 'invented', 'unsure', 'abstained'], 0.0) == approx(0.5)
    assert ext.confidence_score(['wrong', 'missed'], 0.9) == approx(-9.0)
    q, t = 0.8, 0.75                                                                                                       # expected score q − (1 − q)·t/(1 − t)
    assert ext.confidence_score(['right'] * 8 + ['wrong'] * 2, t) == approx(q - (1 - q) * t / (1 - t))


# ── distillation (32.06.01) ─────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import distillation as dst  # noqa: E402


def _dst_zero(d):
    return {"W": [np.zeros((1, d, 1))], "b": [np.zeros((1, 1, 1))], "activation": "relu", "scheme": "zeros"}


def test_distillation_soften():
    assert dst.soften(0.9, 2) == approx(0.75)                                                                              # Hand-derived
    assert dst.soften(0.5, 7) == approx(0.5) and dst.soften([0.3, 0.8], 1) == approx([0.3, 0.8])
    assert dst.soften(0.0, 3) < 1e-3 and dst.soften(1.0, 3) > 1 - 1e-3


def test_distillation_distil_loss_grad():
    net, x = _dst_zero(1), np.ones((1, 1))
    g = dst.distil_loss_grad(net, x, [0.8])
    assert g["loss"] == approx([math.log(2)]) and g["grads"]["W"][0].ravel() == approx([-0.3]) and g["grads"]["b"][0].ravel() == approx([-0.3])
    g2 = dst.distil_loss_grad(net, x, [0.8], T=2)                                                                          # Hand-derived
    assert g2["loss"] == approx([4 * math.log(2)]) and g2["grads"]["W"][0].ravel() == approx([-1 / 3])
    assert dst.distil_loss_grad(net, x, [0.8], hard=[0.0], alpha=1)["grads"]["W"][0].ravel() == approx([0.5])
    rng = np.random.default_rng(3)                                                                                         # slopes against finite differences
    from shared.methods import initialisation as ini
    deep = ini.deep_init([3, 4, 1], "he", "relu", 2, seed=5)
    X, q, y = rng.normal(size=(2, 6, 3)), rng.uniform(size=(2, 6)), (rng.uniform(size=(2, 6)) > 0.5).astype(float)
    G = dst.distil_loss_grad(deep, X, q, T=2.5, hard=y, alpha=0.3)["grads"]
    num = _numeric_grad(lambda: dst.distil_loss_grad(deep, X, q, T=2.5, hard=y, alpha=0.3)["loss"].sum(), [*deep["W"], *deep["b"]])
    assert all(np.allclose(a, b, atol=1e-6) for a, b in zip([*G["W"], *G["b"]], num))


def test_distillation_distil_fit():
    X = np.ones((2, 1))
    start = dst.distil_fit(X, [0.2, 0.6], hidden=(4,), steps=0, seed=1)
    from shared.methods import initialisation as ini
    assert all(np.array_equal(a, b) for a, b in zip(start["net"]["W"], ini.deep_init([1, 4, 1], "he", "relu", 1, 1)["W"]))
    p = lambda f: dst._sigmoid(dst.deep_forward(f["net"], X)["logit"]).ravel()
    assert p(dst.distil_fit(X, [0.2, 0.6], hidden=(), net=_dst_zero(1), lr=0.05)) == approx([0.4, 0.4], abs=1e-4)          # Hand-derived
    assert p(dst.distil_fit(X, [0.0, 1.0], hidden=(), net=_dst_zero(1), lr=0.05)) == approx([0.5, 0.5], abs=1e-4)
    f = dst.distil_fit(np.stack([X, X]), [[0.2, 0.6], [0.9, 0.9]], hidden=(), net={**_dst_zero(1), "W": [np.zeros((2, 1, 1))], "b": [np.zeros((2, 1, 1))]},
                       lr=0.05, X_val=np.stack([X, X]), y_val=[[0.2, 0.6], [0.9, 0.9]], checks=10)
    assert f["val"].shape == (11, 2) and (f["best"] > 0).all() and f["val"][0] == approx([math.log(2)] * 2)


def test_distillation_distil_choose():
    X, q = np.ones((2, 1)), [0.2, 0.6]
    c = dst.distil_choose(X, q, X, q, rates=(0, 0.05), hidden=(), net=_dst_zero(1))
    assert c["rate"].tolist() == [0.05] and c["held"][:, 0] == approx([math.log(2), 0.673012], abs=1e-6)                  # Hand-derived
    two = np.stack([X, X])
    c2 = dst.distil_choose(two, [q, q], two, [[0.5, 0.5], [0.2, 0.6]], rates=(0, 0.05), hidden=(),
                           net={**_dst_zero(1), "W": [np.zeros((2, 1, 1))], "b": [np.zeros((2, 1, 1))]})
    assert c2["rate"].tolist()[1] == 0.05 and c2["net"]["W"][0].shape == (2, 1, 1)


def test_distillation_error_overlap():
    o = dst.error_overlap([1, 1, 0, 0, 1], [0, 1, 1, 0, 0], [0, 1, 0, 1, 1])
    assert (o["teacher"], o["repeated"], o["student"], o["own"]) == (3, 1, 2, 1) and o["share"] == approx(1 / 3)          # Hand-derived
    w = dst.error_overlap([1, 1, 0, 0, 1], [0, 1, 1, 0, 0], [0, 1, 0, 1, 1], [2, 1, 1, 1, 1])
    assert (w["teacher"], w["repeated"], w["share"]) == (4, 2, 0.5)
    assert math.isnan(dst.error_overlap([1, 0], [1, 0], [0, 0])["share"])


def test_distillation_error_split():
    s = dst.error_split([0.1, 0.3, -0.1, -0.3], [0.2, 0.2, -0.2, -0.2], [0, 0, 1, 1])
    assert s["between"] == approx(1) and s["within"] == approx(0) and s["r_between"] == approx(1) and math.isnan(s["r_within"])  # Hand-derived
    e = dst.error_split([0.1, 0.3, -0.1, -0.3], [0.1, 0.3, -0.1, -0.3], [0, 0, 1, 1])
    assert (e["between"], e["within"]) == (approx(1), approx(1))
    shift = dst.error_split([0.1, 0.3, -0.1, -0.3], [1.1, 1.3, 0.9, 0.7], [0, 0, 1, 1])                                   # an overall shift is left out
    assert (shift["between"], shift["within"]) == (approx(1), approx(1))


# ── agenteval ───────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import agenteval as aev  # noqa: E402


def test_agenteval_failure_bound():
    assert aev.failure_bound(0, 3) == approx(1 - 0.05 ** (1 / 3)) and aev.failure_bound(0, 3) == approx(0.6315968, abs=1e-7)  # Hand-derived
    assert aev.failure_bound(0, 59) == approx(0.0495076, abs=1e-7)
    t = aev.failure_bound(1, 5)
    assert t == approx(0.6574083, abs=1e-7) and (1 - t) ** 5 + 5 * t * (1 - t) ** 4 == approx(0.05)
    assert aev.failure_bound(0, 0) == 1 and aev.failure_bound(5, 5) == 1
    assert aev.failure_bound(0, 10, level=0.5) == approx(1 - 0.5 ** 0.1)
    with pytest.raises(ValueError):
        aev.failure_bound(3, 2)


def test_agenteval_runs_needed():
    assert [aev.runs_needed(q) for q in (0.05, 0.10, 0.01, 0.5)] == [59, 29, 299, 5]                                     # Hand-derived
    assert aev.runs_needed(0.5, level=0.75) == 2
    for q in (0.2, 0.05, 0.01):                                     # the bound at runs_needed is at most q, one run fewer is above it
        n = aev.runs_needed(q)
        assert aev.failure_bound(0, n) <= q < aev.failure_bound(0, n - 1)
    with pytest.raises(ValueError):
        aev.runs_needed(0)


def test_agenteval_pass_at_k():
    assert aev.pass_at_k(0.5, 2) == approx(0.75) and aev.pass_at_k(0.039, 2) == approx(0.076479)                          # Hand-derived
    assert aev.pass_at_k(0, 3) == 0 and aev.pass_at_k(1, 1) == 1
    assert aev.pass_at_k([0.2, 0.6], 2) == approx([0.36, 0.84])
    assert np.mean(aev.pass_at_k([0.2, 0.6], 3)) <= aev.pass_at_k(0.4, 3)            # Jensen: varying p lowers the average


def test_agenteval_pass_hat_k():
    assert aev.pass_hat_k(0.5, 2) == approx(0.25) and aev.pass_hat_k(0.9, 10) == approx(0.3486784, abs=1e-7)              # Hand-derived
    assert aev.pass_hat_k(0.19, 3) == approx(0.006859) and aev.pass_hat_k(1, 7) == 1
    assert np.mean(aev.pass_hat_k([0.2, 0.6], 3)) >= aev.pass_hat_k(0.4, 3)


def test_agenteval_longest_streak():
    assert aev.longest_streak([1, 1, 0, 1, 1, 1, 0]) == 3                                                                 # Hand-derived
    assert aev.longest_streak([0, 0]) == 0 and aev.longest_streak([]) == 0 and aev.longest_streak([True] * 4) == 4
    assert aev.longest_streak(np.array([False, True, True])) == 2


def test_agenteval_streak_end():
    f = [0, 1, 1, 0, 1, 1, 1]
    assert aev.streak_end(f, 2) == 2 and aev.streak_end(f, 3) == 6 and aev.streak_end(f, 4) is None                       # Hand-derived
    assert aev.streak_end([1], 1) == 0
    with pytest.raises(ValueError):
        aev.streak_end(f, 0)


def test_agenteval_streak_probability():
    assert aev.streak_probability(0.5, 2, 3) == approx([0, 0, 0.25, 0.375])                                               # Hand-derived
    assert aev.streak_probability(0.95, 59, 59)[-1] == approx(0.95 ** 59) and 0.95 ** 59 == approx(0.0484945, abs=1e-7)
    assert aev.streak_probability(1, 2, 2) == approx([0, 0, 1])
    seqs = list(itertools.product([0, 1], repeat=6))                 # brute force: P(a run of 3 heads within 6 tosses at p = 0.3)
    brute = sum(0.3 ** sum(s) * 0.7 ** (6 - sum(s)) for s in seqs if aev.longest_streak(s) >= 3)
    assert aev.streak_probability(0.3, 3, 6)[-1] == approx(brute)
    assert np.all(np.diff(aev.streak_probability(0.4, 3, 50)) >= -1e-15)


def test_agenteval_expected_wait():
    assert aev.expected_wait(0.5, 2) == approx(6) and aev.expected_wait(0.5, 1) == approx(2)                               # Hand-derived
    assert aev.expected_wait(1, 5) == 5 and aev.expected_wait(0, 3) == math.inf
    probs = aev.streak_probability(0.5, 2, 400)                       # E[T] = Σ_t P(T > t)
    assert np.sum(1 - probs) == approx(6, abs=1e-9)


def test_agenteval_stop_rule_replay():
    r = aev.stop_rule_replay([1, 0, 1, 1, 0, 1, 0], 2)
    assert (r["stop"], r["checked"], r["unchecked"], r["missed"], r["removed"], r["break_even"]) == (3, 4, 3, 2, 2, 1.5)  # Hand-derived
    r = aev.stop_rule_replay([1, 0, 1, 1, 0, 1, 0], 2, fixed=[1, 1, 1, 1, 1, 1, 0])     # the fault at 4 was put right, the one at 6 not
    assert (r["missed"], r["removed"], r["break_even"]) == (2, 1, 3.0)
    assert aev.stop_rule_replay([1, 0, 1, 1, 0, 1, 0], 2, fixed=[0] * 7)["break_even"] == math.inf   # checking removes nothing
    r = aev.stop_rule_replay([1, 0, 1], 2)
    assert (r["stop"], r["checked"], r["unchecked"], r["missed"], r["removed"]) == (None, 3, 0, 0, 0) and math.isnan(r["break_even"])
    assert aev.stop_rule_replay([1, 1, 1], 1)["break_even"] == math.inf
    with pytest.raises(ValueError):
        aev.stop_rule_replay([1, 0], 1, fixed=[1])


def test_agenteval_segment_probability():
    assert aev.segment_probability(4, 2, 2) == approx(1 / 6)                                                               # Hand-derived
    assert aev.segment_probability(205, 8, 135) == approx(0.0328778, abs=1e-7)
    assert aev.segment_probability(5, 0, 1) == 1 and aev.segment_probability(5, 3, 2) == 0
    with pytest.raises(ValueError):
        aev.segment_probability(3, 4, 2)


def test_agenteval_span_probability():
    assert aev.span_probability(3, 2, 2) == approx(2 / 3) and aev.span_probability(10, 3, 3) == approx(8 / 120)            # Hand-derived
    assert aev.span_probability(205, 5, 27) == approx(0.0009545, abs=1e-7)
    assert aev.span_probability(7, 1, 1) == 1 and aev.span_probability(5, 5, 5) == 1
    subsets = list(itertools.combinations(range(12), 3))              # brute force over every 3-subset of 12 positions
    assert aev.span_probability(12, 3, 4) == approx(sum(max(c) - min(c) <= 3 for c in subsets) / len(subsets))


# ── learnedsim (33.02.01) ───────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import learnedsim as lsm  # noqa: E402
from shared.methods import td as _td  # noqa: E402

_STRIP = {"threat": np.array([[0, 1, 0]]), "terrain": np.zeros((1, 3), int), "threat_risk": 0.1, "step_cost": -0.04,
          "terrain_cost": -0.08, "role1": None, "role1_reward": 0.3, "goal_reward": 1.0, "start": (0, 0), "goal": (0, 2),
          "size": 3, "clock_limit": 4}
_EPS = [{"states": [0, 1, 2], "actions": [3, 3], "end": "arrived"}, {"states": [0, 1], "actions": [3], "end": "hit"}]


def test_learnedsim_rules():
    r = lsm.rules(_STRIP)                                                                                                # Hand-derived
    assert r["next"][0, 3] == 1 and r["T"][0, 3, 1] == 1 and r["h"][0, 3] == approx(0.1)
    assert r["next"][0, 2] == 0 and r["h"][0, 2] == 0 and r["next"][1, 3] == 2 and r["h"][1, 3] == 0
    assert lsm.rules(_STRIP, risk=0.4)["h"][0, 3] == approx(0.4)
    assert np.allclose(r["T"].sum(2), 1)
    from datasets import load_evac                                     # the generator's own kernel, as mdp.evac_model types it
    spec = load_evac()
    m, g = M.mdp.evac_model({**spec, "role1": None}, stabilised=False), lsm.rules(spec)
    live = ~m["terminal"]
    assert (g["next"][live] == m["next"][live]).all() and np.allclose(g["h"][live], m["hit"][live])


def test_learnedsim_event_counts():
    c = lsm.event_counts(_EPS, 3)                                                                                        # Hand-derived
    assert c["N"][0, 3, 1] == 2 and c["N"][1, 3, 2] == 1 and c["n"][0, 3] == 2 and c["H"][0, 3] == 1
    assert c["N"].sum() == 3 and c["H"].sum() == 1
    eps = _td.play(_STRIP, np.tile([0, 0, 0, 1.0], (3, 1)), 50, seed=3, flag=False)      # always right: every move logged once
    c = lsm.event_counts(eps, 3)
    assert c["n"].sum() == sum(len(e["actions"]) for e in eps) and c["H"].sum() == sum(e["end"] == "hit" for e in eps)


def test_learnedsim_count_simulator():
    c = lsm.event_counts(_EPS, 3)
    s = lsm.count_simulator(c["N"], c["H"])                                                                              # Hand-derived
    assert s["T"][0, 3, 1] == 1 and s["h"][0, 3] == approx(0.5) and s["known"][1, 3] and not s["known"][1, 2]
    assert s["T"][1, 2].sum() == 0 and s["known"].sum() == 2


def test_learnedsim_pooled_risk():
    c = lsm.event_counts(_EPS, 3)
    p = lsm.pooled_risk(c["N"], c["H"], _STRIP)                                                                          # Hand-derived
    assert (p["q"], p["entries"], p["hits"]) == (approx(0.5), 2, 1)
    assert lsm.pooled_risk(np.zeros((3, 4, 3)), np.zeros((3, 4)), _STRIP)["q"] == 0


def test_learnedsim_net_features():
    X = lsm.net_features(2, 2)                                                                                           # Hand-derived
    assert X.shape == (16, 8) and X[7].tolist() == [1, 0, 0, 1, 0, 0, 0, 1]
    assert (X.sum(1) == 3).all()


def test_learnedsim_net_loss_grad():
    X = lsm.net_features(1, 3)
    Y, H = np.zeros((12, 3)), np.zeros(12)
    Y[3, 1], Y[7, 2], H[3] = 5, 2, 1
    zero = [np.zeros((8, 4)), np.zeros(4), np.zeros((4, 3)), np.zeros(3), np.zeros(4), np.zeros(1)]
    assert lsm.net_loss_grad(zero, X, Y, H)["loss"] == approx(math.log(6))                                               # Hand-derived
    rng = np.random.default_rng(0)                                     # finite differences on a random network, penalty on
    params = [rng.normal(0, 0.5, p.shape) for p in zero]
    g = lsm.net_loss_grad(params, X, Y, H, l2=0.01)["grads"]
    for i, p in enumerate(params):
        for idx in [tuple(rng.integers(0, s) for s in p.shape) for _ in range(3)]:
            old = p[idx]
            p[idx] = old + 1e-6
            up = lsm.net_loss_grad(params, X, Y, H, l2=0.01)["loss"]
            p[idx] = old - 1e-6
            down = lsm.net_loss_grad(params, X, Y, H, l2=0.01)["loss"]
            p[idx] = old
            assert g[i][idx] == approx((up - down) / 2e-6, rel=1e-4, abs=1e-8)


def test_learnedsim_net_fit():
    N, H = np.zeros((3, 4, 3)), np.zeros((3, 4))
    N[0, 3, 1], H[0, 3] = 40, 4
    f = lsm.net_fit(N, H, 1, 3)                                                                                          # Hand-derived
    assert f["T"][0, 3, 1] > 0.95 and abs(f["h"][0, 3] - 0.1) < 0.02 and f["loss"][-1] < f["loss"][0]
    assert np.allclose(f["T"].sum(2), 1) and f["loss"].shape == (6001,)
    assert np.allclose(lsm.net_fit(N, H, 1, 3, steps=50, seed=1)["T"], lsm.net_fit(N, H, 1, 3, steps=50, seed=1)["T"])


def test_learnedsim_journey():
    r = lsm.rules(_STRIP)
    right = np.tile([0, 0, 0, 1.0], (3, 1))
    j = lsm.journey(r, right, 0, 2, 4)                                                                                   # Hand-derived
    assert j["hit"][0] == approx(0.1) and j["arrive"][1] == approx(0.9) and j["arrive"].sum() + j["hit"].sum() == approx(1)
    assert j["visits"][0, 3] == approx(1) and j["visits"][1, 3] == approx(0.9)
    soft = np.tile([0, 0, 0.3, 0.7], (3, 1))
    j = lsm.journey(r, soft, 0, 2, 2)
    assert j["hit"][0] == approx(0.07) and j["out"][0].tolist() == approx([0.3, 0.63, 0])
    assert j["arrive"][1] == approx(0.441) and j["hit"][1] == approx(0.021)
    c = lsm.count_simulator(*[lsm.event_counts(_EPS, 3)[k] for k in ("N", "H")])
    j = lsm.journey(c, soft, 0, 2, 2)                                  # left from cell 0 was never logged: 0.3 set aside
    assert j["unknown"][0] == approx(0.3) and j["hit"][0] == approx(0.35)


def test_learnedsim_relay():
    r = lsm.rules(_STRIP)
    left, right = np.tile([0, 0, 1.0, 0], (3, 1)), np.tile([0, 0, 0, 1.0], (3, 1))
    a = lsm.relay(r, left, right, 2, 0, 2, 4)                                                                            # Hand-derived
    assert (a["in_time"], a["crew_hit"], a["late"], a["unknown"]) == (approx(0.81), approx(0.19), approx(0, abs=1e-12), 0)
    b = lsm.relay(r, left, right, 2, 0, 2, 3)
    assert (b["in_time"], b["crew_hit"], b["late"]) == (approx(0), approx(0.19), approx(0.81))


def test_learnedsim_step_tv():
    r = lsm.rules(_STRIP)
    assert lsm.step_tv(lsm.rules(_STRIP, risk=0.3), r)[0, 3] == approx(0.2)                                              # Hand-derived
    half = {"T": r["T"].copy(), "h": r["h"]}
    half["T"][0, 3] = [0.5, 0.5, 0]
    assert lsm.step_tv(half, r)[0, 3] == approx(0.5) and lsm.step_tv(r, r).max() == 0
    c = lsm.count_simulator(*[lsm.event_counts(_EPS, 3)[k] for k in ("N", "H")])
    tv = lsm.step_tv(c, r)
    assert tv[0, 2] == 1 and tv[0, 3] == approx(0.4) and tv[1, 3] == approx(0)


def test_learnedsim_state_tv():
    a = {"out": np.array([[0, 0.9, 0]]), "arrive": np.zeros(1), "hit": np.array([0.1]), "unknown": np.zeros(1)}
    b = {"out": np.array([[0, 0.7, 0]]), "arrive": np.zeros(1), "hit": np.array([0.3]), "unknown": np.zeros(1)}
    assert lsm.state_tv(a, b)[0] == approx(0.2)                                                                          # Hand-derived
    b["out"] = np.array([[0, 0, 0.7]])
    assert lsm.state_tv(a, b)[0] == approx(0.9)
    r = lsm.rules(_STRIP)                                              # the simulation lemma on a slipping rule, risk off by 0.2
    soft = np.tile([0.1, 0.1, 0.1, 0.7], (3, 1))
    high = lsm.rules(_STRIP, risk=0.3)
    j0, j1 = lsm.journey(r, soft, 0, 2, 6), lsm.journey(high, soft, 0, 2, 6)
    tv = lsm.state_tv(j1, j0)
    assert tv[0] == approx(0.7 * 0.2) and tv[-1] <= (j0["visits"] * lsm.step_tv(high, r)).sum() + 1e-12


# ── tabularfm ───────────────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import tabularfm as tabfm  # noqa: E402


def _tfm_small(seed=0):
    net = tabfm.pfn_init(4, 8, 2, 2, seed=seed, dtype=np.float64)
    t = tabfm.prior_tables(3, 12, 4, seed=1)
    Zc, Zq = tabfm.scale_columns(t["X"][:, :8], t["X"][:, 8:])
    return net, t, Zc, Zq


def test_tabularfm_prior_tables():
    t = tabfm.prior_tables(40, 60, 6, seed=1)                                                                              # Hand-derived
    assert t["X"].shape == (40, 60, 6) and t["y"].shape == t["p"].shape == (40, 60)
    for b in range(40):
        assert np.all(t["X"][b, :, t["d"][b]:] == 0)
    assert np.abs(t["p"].mean(1) - t["prevalence"]).max() < 1e-6 and set(np.unique(t["y"])) <= {0.0, 1.0}
    s = tabfm.prior_tables(20, 80, 5, seed=2, kinds=(1, 0, 0))
    for b in range(20):
        A = np.c_[np.ones(80), s["X"][b, :, :s["d"][b]]]
        lo = np.log(s["p"][b] / (1 - s["p"][b]))
        res = lo - A @ np.linalg.lstsq(A, lo, rcond=None)[0]
        assert np.abs(res).max() < 1e-8


def test_tabularfm_scale_columns():
    Zc, Zq = tabfm.scale_columns([[1, 7], [2, 7], [3, 7]], [[5, 9], [10, 1]])                                               # Hand-derived
    assert Zc[:, 0] == approx([-1.224745, 0, 1.224745], abs=1e-6) and np.all(Zc[:, 1] == 0) and np.all(Zq[:, 1] == 0)
    assert Zq[0, 0] == approx(3.674235, abs=1e-6) and Zq[1, 0] == 4.0
    assert tabfm.scale_columns([[1], [2], [3]], [[5]], clip=3.0)[1][0, 0] == 3.0


def test_tabularfm_pfn_init():
    count = lambda net: sum(v.size for v in net["p"].values())
    assert count(tabfm.pfn_init(2, 4, 1, 1)) == 265 and count(tabfm.pfn_init(16, 64, 2, 2)) == 100_929                        # Hand-derived
    with pytest.raises(ValueError):
        tabfm.pfn_init(2, 6, 4, 1)


def test_tabularfm_pfn_forward():
    net, t, Zc, Zq = _tfm_small()
    out = tabfm.pfn_forward(net, Zc, t["y"][:, :8], Zq)
    for a in out["alpha"]:                                                                                                # Hand-derived
        assert a.sum(-1) == approx(np.ones(a.shape[:-1]))
    some = tabfm.pfn_forward(net, Zc, t["y"][:, :8], Zq[:, [3, 0]])["z"]                                                   # queries read alone
    assert some == approx(out["z"][:, [3, 0]], abs=1e-10)
    flat = dict(net, p=dict(net["p"], O=np.zeros_like(net["p"]["O"]), o=np.array([0.7])))
    assert tabfm.pfn_forward(flat, Zc, t["y"][:, :8], Zq)["z"] == approx(np.full((3, 4), 0.7))


def test_tabularfm_pfn_loss_grad():
    net, t, Zc, Zq = _tfm_small()
    yc, yq = t["y"][:, :8], t["y"][:, 8:]
    flat = dict(net, p=dict(net["p"], O=np.zeros_like(net["p"]["O"]), o=np.zeros(1)))
    g0 = tabfm.pfn_loss_grad(flat, Zc, yc, Zq, yq)                                                                         # Hand-derived
    assert g0["loss"] == approx(math.log(2)) and g0["grads"]["o"][0] == approx(0.5 - yq.mean())
    g = tabfm.pfn_loss_grad(net, Zc, yc, Zq, yq)
    for name, arr in net["p"].items():                                                                                    # central differences
        for j in range(0, arr.size, max(1, arr.size // 4)):
            i = np.unravel_index(j, arr.shape)
            old = arr[i]
            arr[i] = old + 1e-6
            up = tabfm.pfn_loss_grad(net, Zc, yc, Zq, yq)["loss"]
            arr[i] = old - 1e-6
            down = tabfm.pfn_loss_grad(net, Zc, yc, Zq, yq)["loss"]
            arr[i] = old
            assert (up - down) / 2e-6 == approx(g["grads"][name][i], abs=1e-7)


def test_tabularfm_pfn_fit():
    net = tabfm.pfn_init(1, 8, 1, 1, seed=0)
    assert all(np.array_equal(v, net["p"][k]) for k, v in tabfm.pfn_fit(net, steps=0)["net"]["p"].items())                # Hand-derived
    a, b = (tabfm.pfn_fit(net, steps=3, batch=4, n_context=(8, 16), n_query=8, seed=5)["net"]["p"] for _ in range(2))
    assert all(np.array_equal(a[k], b[k]) for k in a)
    prior = dict(kinds=(1, 0, 0), signal=(3.0, 3.0), prevalence=(0.5, 0.5))
    fit = tabfm.pfn_fit(net, steps=300, batch=8, lr=3e-3, n_context=(16, 48), n_query=16, seed=1, prior=prior)
    t = tabfm.prior_tables(64, 64, 1, seed=99, **prior)
    Zc, Zq = tabfm.scale_columns(t["X"][:, :48], t["X"][:, 48:])
    assert tabfm.pfn_loss_grad(fit["net"], Zc, t["y"][:, :48], Zq, t["y"][:, 48:])["loss"] < 0.65                        # a coin: 0.693


def test_tabularfm_pfn_predict():
    net = tabfm.pfn_init(4, 8, 2, 1, seed=3)
    rng = np.random.default_rng(0)
    X, y, Xt = rng.normal(size=(20, 3)), (rng.random(20) < 0.4).astype(float), rng.normal(size=(5, 3))
    whole = tabfm.pfn_predict(net, X, y, Xt)                                                                               # Hand-derived
    assert np.concatenate([tabfm.pfn_predict(net, X, y, Xt[:2]), tabfm.pfn_predict(net, X, y, Xt[2:])]) == approx(whole, abs=1e-6)
    Zc, Zq = tabfm.scale_columns(X, Xt)
    pad = lambda A: np.c_[A, np.zeros((len(A), 1))]
    z = tabfm.pfn_forward(net, pad(Zc)[None], y[None], pad(Zq)[None])["z"][0]
    assert whole == approx(1 / (1 + np.exp(-z.astype(float))), abs=1e-6)
    assert tabfm.pfn_predict(net, X, y, Xt, orders=3).shape == (5,)
    with pytest.raises(ValueError):
        tabfm.pfn_predict(net, rng.normal(size=(20, 5)), y, rng.normal(size=(5, 5)))


def test_tabularfm_xgb_tune():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = (rng.random(60) < 1 / (1 + np.exp(-2 * X[:, 0]))).astype(float)
    s = {"max_depth": 1, "lr": 0.3}
    t = tabfm.xgb_tune(X, y, [s], k=3, rounds=20, seed=1)                                                                 # Hand-derived
    assert t["rounds"] == int(np.argmin(t["cv"][0])) and t["best"] == approx(t["cv"][0].min())
    ref = en.xgb_fit(X, y, n_rounds=t["rounds"], **s)
    assert en.xgb_predict(t["model"], X) == approx(en.xgb_predict(ref, X))
    none = tabfm.xgb_tune(X, y, [s], k=3, rounds=0)
    assert en.xgb_predict(none["model"], X[:3]) == approx(np.full(3, y.mean()))


def test_tabularfm_logistic_tune():
    X, y = np.array([[-1.0], [1.0], [-1.0], [1.0]]), np.array([0.0, 1.0, 0.0, 1.0])
    lams = [1 / (2 * math.log(3)), 2 / (3 * math.log(2))]
    t = tabfm.logistic_tune(X, y, lams, k=2, seed=None)                                                                  # Hand-derived
    assert t["cv"] == approx([math.log(4 / 3), math.log(3 / 2)]) and t["best"] == approx(math.log(4 / 3))
    assert t["penalty"] == approx(lams[0])
    rng = np.random.default_rng(0)
    Xr, yr = rng.normal(3.0, 2.0, size=(40, 3)), (rng.random(40) < 0.4).astype(float)
    one = tabfm.logistic_tune(Xr, yr, [2.0], Xr[:5])
    mu, sd = Xr.mean(0), Xr.std(0)
    b = ssl.ridge_logistic((Xr - mu) / sd, yr, 2.0)
    assert one["cv"] is None and one["beta"] == approx(b)
    assert one["risk"] == approx(1 / (1 + np.exp(-(b[0] + ((Xr[:5] - mu) / sd) @ b[1:]))))
    five = tabfm.logistic_tune(Xr, yr, [0.5, 2.0, 8.0])                                                                  # boosting's folds
    folds = ev.stratified_kfold_indices(yr, 5, seed=42)
    loss = 0.0
    for tr, va in folds:
        m, s = Xr[tr].mean(0), Xr[tr].std(0)
        bb = ssl.ridge_logistic((Xr[tr] - m) / s, yr[tr], 2.0)
        q = 1 / (1 + np.exp(-(bb[0] + ((Xr[va] - m) / s) @ bb[1:])))
        loss -= np.sum(yr[va] * np.log(q) + (1 - yr[va]) * np.log(1 - q))
    assert five["cv"][1] == approx(loss / 40) and five["penalty"] == [0.5, 2.0, 8.0][int(np.argmin(five["cv"]))]
    with pytest.raises(ValueError):
        tabfm.logistic_tune(Xr, np.r_[1.0, np.zeros(39)], [1.0, 2.0])


# ── seriesfm (33.04.01) ─────────────────────────────────────────────────────────────────────────────────────────────
from shared.methods import seriesfm as sfm  # noqa: E402


def test_seriesfm_prior_series():
    P = sfm.prior_series(500, 72, seed=1)                                                                                 # Hand-derived
    assert P["y"].shape == (500, 72) and P["y"].dtype == np.float32
    assert np.abs(P["y"] - (P["season"] + P["trend"] + P["step"] + P["noise"] + P["spike"])).max() < 1e-4
    on = np.flatnonzero(P["period"] > 0)
    assert 0 < len(on) < 500 and np.all(np.abs(P["season"][P["period"] == 0]) == 0)
    for i in on:
        k = P["period"][i]
        assert 3 <= k <= 48 and P["season"][i, k:] == approx(P["season"][i, :72 - k], abs=1e-9)
        assert 0.2 <= P["season"][i].std() <= 5.0
    bent = np.abs(np.diff(P["trend"], 2)) > 1e-9
    assert all(bent[i].sum() <= 2 * P["bends"][i] for i in range(500))
    assert not bent[P["bends"] == 0].any()
    W = sfm.prior_series(1000, 1000, seed=3, season=0, trend=0, step=0, spikes=0, ar=(0, 0))
    assert abs(float(W["y"].std()) - 1) < 0.01 and all(np.all(W[k] == 0) for k in ("season", "trend", "step", "spike"))
    assert np.all(W["phi"] == 0) and np.array_equal(sfm.prior_series(5, 9, seed=4)["y"], sfm.prior_series(5, 9, seed=4)["y"])


def test_seriesfm_seasonal_naive():
    Q = sfm.seasonal_naive([[1, 2, 3, 1, 2, 5]], 3, 4, (0.1, 0.5, 0.9))[0]                                               # Hand-derived
    assert Q[:, 1] == approx([1, 2, 5, 1]) and Q[0, 2] == approx(1 + 1.2815516 * math.sqrt(4 / 3))
    assert Q[0, 2] == approx(2.4798, abs=1e-4) and Q[3, 2] == approx(3.0928, abs=1e-4) and Q[3, 0] == approx(2 - Q[3, 2])
    with pytest.raises(ValueError):
        sfm.seasonal_naive([[1, 2, 3]], 3, 1, (0.5,))


def test_seriesfm_linear_init():
    net = sfm.linear_init(48, 24, 3)                                                                                      # Hand-derived
    assert sum(v.size for v in net["p"].values()) == 3528 and all(np.all(v == 0) for v in net["p"].values())


def test_seriesfm_forecast():
    net = sfm.linear_init(2, 1, 3, dtype=float)                                                                          # Hand-derived
    assert sfm.forecast(net, np.array([[2.0, 4]])) == approx(np.full((1, 1, 3), 3.0))
    net["p"]["b"] = np.array([-1.0, 0, 1])
    assert sfm.forecast(net, np.array([[2.0, 4]])) == approx(np.array([[[2.0, 3, 4]]]))
    r = np.random.default_rng(0)
    lin = sfm.linear_init(6, 2, 3, dtype=float)
    lin["p"] = {k: r.normal(size=v.shape) for k, v in lin["p"].items()}
    X = r.normal(size=(4, 6))
    assert sfm.forecast(lin, 3 * X + 7) == approx(3 * sfm.forecast(lin, X) + 7)                                          # rescaling passes through
    assert (np.diff(sfm.forecast(lin, X), axis=-1) >= 0).all()
    tf = dfc.patch_init(6, 3, 2, 3, 4, 2, 1, dtype=float)
    assert np.array_equal(sfm.forecast(tf, X), dfc.direct_forward(tf, X))


def test_seriesfm_loss_grad():
    net = sfm.linear_init(2, 1, 1, dtype=float)                                                                          # Hand-derived
    out = sfm.loss_grad(net, np.array([[2.0, 4]]), np.array([[5.0]]), [0.9])
    assert out["loss"] == approx(1.8) and out["grads"]["b"] == approx([-0.9]) and out["grads"]["W"][:, 0] == approx([0.9, -0.9])
    r = np.random.default_rng(1)
    X, Y, taus = r.normal(size=(5, 6)), r.normal(size=(5, 2)), (0.1, 0.5, 0.9)
    lin = sfm.linear_init(6, 2, 3, dtype=float)
    lin["p"] = {k: 0.3 * r.normal(size=v.shape) for k, v in lin["p"].items()}
    names, got = list(lin["p"]), sfm.loss_grad(lin, X, Y, taus)["grads"]
    num = _numeric_grad(lambda: sfm.loss_grad(lin, X, Y, taus)["loss"], [lin["p"][k] for k in names])
    assert all(np.allclose(got[k], b, atol=1e-6) for k, b in zip(names, num))
    tf = dfc.patch_init(6, 3, 2, 3, 4, 2, 1, dtype=float)
    assert sfm.loss_grad(tf, X, Y, taus)["loss"] == approx(dfc.direct_loss_grad(tf, X, Y, taus)["loss"])
    walk = np.cumsum(r.normal(size=(600, 9)), 1)                                                                          # next value = last value: exact on the window's scale
    step = lambda n, a, b: sfm.loss_grad(n, a, b, (0.5,))
    fit = dfc.fan_fit(sfm.linear_init(8, 1, 1), step, (walk[:500, :8], walk[:500, 8:]), (walk[500:, :8], walk[500:, 8:]), steps=600, lr=0.01)
    assert fit["held"].min() < 0.6 * fit["held"][0]


def test_seriesfm_cluster_mean():
    m, se = sfm.cluster_mean([1, 3, 5, 7], ["a", "a", "b", "b"])                                                           # Hand-derived
    assert m == approx(4) and se == approx(2) and se == approx(np.std([2, 6], ddof=1) / math.sqrt(2))
    m2, se2 = sfm.cluster_mean([1, 3, np.nan, 5, 7], [0, 0, 0, 1, 1])
    assert (m2, se2) == approx((m, se))
    r = np.random.default_rng(0)
    g = np.repeat(np.arange(30), 4)
    v = r.normal(size=30)[g] + 0.1 * r.normal(size=120)
    means = np.bincount(g, weights=v) / 4
    assert sfm.cluster_mean(v, g)[1] == approx(means.std(ddof=1) / math.sqrt(30))


def test_metascience_agreement():
    r = msc.agreement([1, 1, 0, 0], [1, 0, 0, 0])
    assert r["table"].tolist() == [[2, 0], [1, 1]] and r["p_o"] == approx(0.75) and r["p_e"] == approx(0.5)
    assert r["kappa"] == approx(0.5) and r["kappa_max"] == approx(0.5) and r["p_pos"] == approx(2 / 3) and r["p_neg"] == approx(0.8)
    assert r["kappa"] == approx(M.evaluation.cohens_kappa([1, 1, 0, 0], [1, 0, 0, 0]))
    r = msc.agreement([1] + [0] * 9, [0, 1] + [0] * 8)
    assert r["p_o"] == approx(0.8) and r["p_e"] == approx(0.82) and r["kappa"] == approx(-1 / 9)
    assert r["p_pos"] == 0 and r["p_neg"] == approx(16 / 18)
    r = msc.agreement([0, 0, 0], [0, 0, 0])
    assert r["p_o"] == 1 and r["p_e"] == 1 and math.isnan(r["kappa"])
    with pytest.raises(ValueError):
        msc.agreement([0, 1], [0])


def test_metascience_kappa_bootstrap():
    A = [[1, 0], [1, 0], [1, 0], [0, 0]]
    B = [[1, 0], [1, 0], [0, 0], [1, 0]]
    assert msc.kappa_bootstrap([a[0] for a in A], [b[0] for b in B], n_boot=50)["est"] == approx(-1 / 3)
    assert msc.kappa_bootstrap(A, B, "within", n_boot=50)["est"] == approx(-1 / 3)
    assert msc.kappa_bootstrap(A, B, "pooled", n_boot=50)["est"] == approx(7 / 15)
    assert msc.kappa_bootstrap(A, B, n_boot=50)["est"] == approx(M.evaluation.cohens_kappa(np.ravel(A), np.ravel(B)))
    r = msc.kappa_bootstrap([[1, 0]] * 3, [[1, 0]] * 3)
    assert r["est"] == 1 and r["se"] == 0 and (r["lo"], r["hi"]) == (1, 1) and r["undefined"] == 0
    r = msc.kappa_bootstrap([[1], [0, 0, 1]], [[1], [0, 1, 1]], n_boot=200)   # ragged units, pooled
    assert r["est"] == approx(M.evaluation.cohens_kappa([1, 0, 0, 1], [1, 0, 1, 1]))
    r = msc.kappa_bootstrap([1, 0], [1, 0], n_boot=400)    # a resample of one unit twice has p_e = 1: dropped and counted
    assert 0 < r["undefined"] < 400 and np.nanmax(r["reps"]) == 1
    nan = float("nan")                                     # an item a unit does not have counts nowhere
    A3, B3 = [[1, 0], [1, nan], [0, 1]], [[1, 1], [0, nan], [0, 1]]
    assert msc.kappa_bootstrap(A3, B3, "within", n_boot=50)["est"] == approx(1 / 4)
    assert msc.kappa_bootstrap([a + [0] for a in A3], [b + [0] for b in B3], "within", n_boot=50)["est"] == approx(1 / 4)
    assert msc.kappa_bootstrap(A3, B3, "pooled", n_boot=50)["est"] == approx(1 / 6)
    assert msc.kappa_bootstrap([[1, 0], [1], [0, 1]], [[1, 1], [0], [0, 1]], n_boot=50)["est"] == approx(1 / 6)
    with pytest.raises(ValueError):
        msc.kappa_bootstrap(A, B, "other")


def test_metascience_matched():
    assert msc.matched([("🔬", [2]), ("DOMINGOS", [7, 16]), ("LEVEL", [16])],
                       [("DOMINGOS", [16]), ("🔬", [3]), ("GOAL", [])]) == ([False, True, False], [True, False, False])
    assert msc.matched([("GOAL", [])], [("GOAL", [])]) == ([False], [False])


def test_metascience_round1_named():
    assert msc.round1_named("round-1 F2 is fixed for log loss but not for AUC") == [2]
    assert msc.round1_named("Round-1 F1, F2 and F3 are fixed: cell 6") == [1, 2, 3]
    assert msc.round1_named("Round-1 F1 to F4 are fixed") == [1, 2, 3, 4]
    assert msc.round1_named("the sentence that replaced round 1's F4") == [4]
    assert msc.round1_named("round-1 F1–F5") == [1, 2, 3, 4, 5]
    assert msc.round1_named("both round-1 findings are fixed, but") == [1, 2]
    assert msc.round1_named("Round-1 findings citing the Clinical Reading: 0.56") == []
    assert msc.round1_named("round-1 F1 is fixed in cells 6 and 7") == [1]


def test_metascience_label_permutation_chi2():
    r = msc.label_permutation_chi2(["a", "a", "b", "b"], [[2, 0], [2, 0], [0, 2], [0, 2]], n_perm=3000)
    assert r["stat"] == approx(8) and r["table"].tolist() == [[4, 0], [0, 4]] and r["groups"] == ["a", "b"]
    assert r["resid"] == approx(np.array([[1, -1], [-1, 1]]) * math.sqrt(2))
    assert r["p"] == approx(1 / 3, abs=0.03) and r["expected"] == approx(8 / 3, abs=0.2)
    r = msc.label_permutation_chi2(["a", "b"], [[1, 0, 0], [0, 1, 0]], n_perm=10)   # an empty kind is dropped
    assert r["table"].shape == (2, 2) and r["stat"] == approx(2)


def test_metascience_share_bootstrap():
    r = msc.share_bootstrap([1, 0], [2, 2], n_boot=40_000)
    assert r["est"] == approx(0.25) and r["se"] == approx(math.sqrt(0.0625 / 2), abs=0.01)
    assert np.mean(r["reps"]) == approx(0.25, abs=0.01) and set(np.unique(r["reps"])) <= {0, 0.25, 0.5}
    r = msc.share_bootstrap([[1, 0]] * 3, [[2, 2]] * 3)
    assert r["diff_est"] == approx(0.5) and r["diff_se"] == 0 and (r["diff_lo"], r["diff_hi"]) == (0.5, 0.5)
    assert r["est"].tolist() == [0.5, 0]
