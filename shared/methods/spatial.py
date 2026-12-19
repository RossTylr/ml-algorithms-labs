"""shared.methods.spatial — who can reach care, and where should the next site go? Travel times on a grid, the two-step
floating catchment score, the effect of one more site, and an evacuation clock (module 28, Spatial Access, 28.03.01).

Conventions: `minutes` is an (areas, places) table of one-way travel times; in this module every area is also a possible
place for a site, so it is square. `people` is residents per area, `supply` is clinicians per area (0 where there is no
site), `reach` is the longest time that still counts, in the units of `minutes`; a time equal to it counts. Scores are
clinicians per person.

The second half is disease mapping (module 23, 23.03.03): which areas carry more illness than their people's ages predict?
There `observed` and `expected` are counts per area, a relative risk is true cases per expected case, and `W` is a symmetric
0/1 table with a 1 where two areas are neighbours. Logs are natural."""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.special import gammaln
from scipy.stats import beta, norm

__all__ = ["travel_minutes", "evacuation_minutes", "floating_catchment", "place_site", "expected_left_out",
           "icar_network", "bym2_grid", "bym2_fit", "bym2_above", "bym2_draws"]

_TOL = 1e-9     # a time that equals the reach, give or take rounding, is within it


def travel_minutes(rows, cols, per_cell: float = 9.0, floor: float = 2.0, slow=None) -> np.ndarray:
    """Minutes from every area to every other, over open ground or with some areas slower to cross.

    🗣️ Plain: lay a ruler between two places on the map and turn the distance into minutes. Where the ground is slow, the
    part of the line that crosses it takes longer, and the driver may go round if that is quicker.
    💻 Developer: straight-line distance × per_cell × the average of `slow` (1 = normal, 2 = half speed) over 40 points on the
    line; then scipy's shortest_path lets a journey break at any area's centre; then nothing is quicker than `floor`.
    O(40·n²) time for the lines and O(n³) for the routes; O(n²) memory kept.
    🔬 Technical: t_ik = max(floor, min over routes of Σ c·‖x_u − x_v‖·s̄_uv), with s̄_uv the mean slowness on segment uv,
    approximated at 40 midpoints. With s ≡ 1 the triangle inequality makes the straight line the best route, so `slow=None`
    skips the search. Routes bend only at area centres, so slow-ground times are upper bounds on the true quickest time.

    Hand-derived: three areas in a row, the middle one at half speed: the two-cell trip spends half its length there, so it
    takes 9·(1 + 1·2) = 27 minutes, not 18.
    """
    r, c = np.asarray(rows, float), np.asarray(cols, float)
    line = np.hypot(r[:, None] - r, c[:, None] - c) * per_cell
    if slow is not None:
        ri, ci, slow = r.astype(int), c.astype(int), np.asarray(slow, float)
        if slow.shape != r.shape or slow.min() <= 0:
            raise ValueError("slow needs one positive factor for each area")
        ground = np.ones((ri.max() + 1, ci.max() + 1))
        ground[ri, ci] = slow
        s = ((np.arange(40) + 0.5) / 40)[:, None, None]
        at = ground[np.rint(r[:, None] + s * (r - r[:, None])).astype(int), np.rint(c[:, None] + s * (c - c[:, None])).astype(int)]
        line = shortest_path(line * at.mean(0))
    return np.maximum(line, floor)


def evacuation_minutes(one_way, launch: float = 10.0, load: float = 10.0, earlier=()) -> np.ndarray:
    """Minutes from the call to arrival at the site, for a casualty fetched by a vehicle that may have other runs to do first.

    🗣️ Plain: the clock does not start when the ambulance reaches you. It runs while the crew gets moving, drives out, loads
    you and drives back. If the vehicle is fetching someone else first, it runs for the whole of that trip too, so how long
    you wait depends on how far away they were.
    💻 Developer: launch + Σ over earlier runs of (2·drive + load) + 2·one_way + load, elementwise in one_way; `earlier` lists
    the one-way drives already made, () for a first run.
    🔬 Technical: run r arrives at ℓ + Σ_{s≤r}(2t_s + q), for one vehicle kept at the site, one casualty a run, the same launch
    time ℓ and loading time q everywhere and no time spent unloading. On a first run {clock ≤ C} = {t ≤ (C − ℓ − q)/2}: a
    shorter reach and nothing more. On run r it is {t_r ≤ (C − ℓ − rq)/2 − Σ_{s<r} t_s}, a reach only once the earlier drives
    are fixed. Delays that differ by place change the geometry as well.

    Hand-derived: 15 minutes away, 10 to launch and 10 to load: 10 + 15 + 10 + 15 = 50. After an earlier casualty 5 minutes
    away, that trip's 5 + 10 + 5 = 20 comes first: 70.
    """
    earlier = np.atleast_1d(np.asarray(earlier, float))
    if earlier.size and earlier.min() < 0:
        raise ValueError("earlier drives cannot be negative")
    return launch + float((2 * earlier + load).sum()) + 2 * np.asarray(one_way, float) + load


def floating_catchment(minutes, supply, people, reach: float) -> dict:
    """The two-step floating catchment score: clinicians per person, counting only what is within reach.

    🗣️ Plain: step one, at each site: share its clinicians among everyone who lives within reach. Step two, at each home: add
    up the shares from every site within reach. A home with no site in reach scores nothing.
    💻 Developer: w = minutes ≤ reach; ratio = supply / (people @ w); score = w @ ratio. O(n·m) time and memory. A site with
    nobody in reach gets ratio 0. Returns access (per area), ratio and in_reach (per place), left_out (people scoring 0).
    🔬 Technical: A_i = Σ_j w_ij S_j / Σ_k P_k w_kj with w_ij = 1[t_ij ≤ d0] (Luo and Wang 2003, eq. 4), the gravity model of
    access with travel time recoded as in or out. Σ_i P_i A_i = Σ_j S_j over sites with anyone in reach, so the
    population-weighted mean is the overall clinician-to-person ratio at every d0.

    Hand-derived: Luo and Wang's Figure 3, one person a tract: 8 tracts reach physician a, 4 reach b and one of them reaches
    both: 1/8 for a alone, 1/4 for b alone and 3/8 for both.
    """
    w = np.asarray(minutes, float) <= reach + _TOL
    people, supply = np.asarray(people, float), np.asarray(supply, float)
    near = people @ w
    ratio = np.divide(supply, near, out=np.zeros_like(near), where=near > 0)
    access = w @ ratio
    return {"access": access, "ratio": ratio, "in_reach": near, "left_out": float(people[~w[:, supply > 0].any(1)].sum())}


def place_site(minutes, supply, people, reach: float, staff: float) -> dict:
    """Try one new site in every area that has none, and score the map each time.

    🗣️ Plain: put the new site on each empty square in turn and look at the whole map again. Nobody's score ever falls, since
    the new clinicians are extra; the question is whose rises, and who is still left with nothing.
    💻 Developer: score_after[:, c] = score + w[:, c]·staff/(people @ w)[c]; one matrix operation, O(n²) time and memory.
    Returns sites (area numbers), access (areas × sites), lowest (the worst area's score), left_out (people) and in_reach.
    🔬 Technical: adding supply s at c adds s·w_ic/Σ_k P_k w_kc to A_i and changes no other ratio. So among the sites that
    reach area i, the one that raises A_i most is the one with the fewest people in its catchment.

    Hand-derived: ten people at 0, 10 and 20 minutes along a road, reach 10, one clinician at 0: scores 1/20, 1/20 and 0.
    A second clinician in the middle (30 in reach) gives 1/20 + 1/30, 1/20 + 1/30, 1/30; at the far end (20 in reach) 1/20, 1/10, 1/20.
    """
    supply, people = np.asarray(supply, float), np.asarray(people, float)
    now = floating_catchment(minutes, supply, people, reach)
    sites = np.flatnonzero(supply == 0)
    w = np.asarray(minutes, float)[:, sites] <= reach + _TOL
    near = people @ w
    after = now["access"][:, None] + w * np.divide(staff, near, out=np.zeros_like(near), where=near > 0)
    covered = (np.asarray(minutes, float)[:, supply > 0] <= reach + _TOL).any(1)
    left = (people[:, None] * ~(covered[:, None] | w)).sum(0)
    return {"sites": sites, "access": after, "lowest": after.min(0), "left_out": left, "in_reach": near}


def expected_left_out(minutes, supply, people, reach: float, error: float) -> np.ndarray:
    """People left out of reach on average, for each possible new site, when every travel time is only roughly known.

    🗣️ Plain: a home 29 minutes away counts as inside a 30-minute line, but on a slow day it is not. Give each home the chance
    that at least one site really is within the line, and add up the people by the chance that none is.
    💻 Developer: miss = Φ((minutes − reach)/error); (people × the product of miss over today's sites) @ miss for each place
    without one. Same order as place_site's `sites`. O(n²) time and memory.
    🔬 Technical: with t_ij = t̂_ij + ε_ij and ε_ij independent N(0, σ²), E[left out | site c] = Σ_i P_i Π_{j ∈ J ∪ {c}} Φ((t̂_ij − d0)/σ).
    Independence is the strong assumption: one blocked road or one bad night moves many times together. No floor on times is
    applied, which matters only if d0 is within a few σ of it.

    Hand-derived: 100 people exactly on the line from today's site and from the new one: each is missed with chance 1/2, so 25
    are left out on average, though the map, which counts a time equal to the reach, says 0.
    """
    supply = np.asarray(supply, float)
    if error <= 0:
        raise ValueError("error must be above 0 minutes")
    miss = norm.cdf((np.asarray(minutes, float) - reach) / error)
    return (np.asarray(people, float) * miss[:, supply > 0].prod(1)) @ miss[:, supply == 0]


# ── disease mapping: the Besag–York–Mollié model ─────────────────────────────────────────────────────────────────────
def icar_network(W) -> dict:
    """The smooth half of the model: how a map with these neighbours varies when each area sits near its neighbours' average.

    🗣️ Plain: hang a net with a knot for each area and a string between neighbours, and shake it. Knots with many strings
    move less than a corner knot with few. The shaking is then turned up or down until a typical knot moves by one unit, so
    that "how much the risk varies" means the same thing on every map.
    💻 Developer: L = diag(W.sum(1)) − W; eigh; variance 1/λ along each eigenvector, 0 along the flat one; divide by the
    geometric mean of the areas' variances. O(n³) time, O(n²) memory. Returns vectors (columns), variance, scale, per_area.
    🔬 Technical: the intrinsic CAR has precision L/σ² of rank n − 1 (one connected map), E(s_i | rest) the mean of i's
    neighbours and Var(s_i | rest) = σ²/(number of neighbours). On the space where the s sum to 0 its covariance is
    σ²·L⁺. Dividing by the geometric mean of diag(L⁺) makes the marginal variances average 1 on the log scale (BYM2).

    Hand-derived: two areas joined: L = [[1, −1], [−1, 1]] has λ = 2 along (1, −1)/√2, so each area's variance is 1/4; scaled
    by 1/4, the variance along (1, −1)/√2 is 2 and each area's is 1.
    """
    W = np.asarray(W, float)
    if W.ndim != 2 or W.shape[0] != W.shape[1] or (W != W.T).any() or np.diag(W).any():
        raise ValueError("W must be square and symmetric, with no area its own neighbour")
    lam, V = np.linalg.eigh(np.diag(W.sum(1)) - W)
    if (lam < 1e-9).sum() != 1:
        raise ValueError("every area must be reachable from every other through neighbours")
    variance = np.r_[0.0, 1 / lam[1:]]
    per_area = V ** 2 @ variance
    scale = float(np.exp(np.log(per_area).mean()))
    return {"vectors": V, "variance": variance / scale, "scale": scale, "per_area": per_area / scale}


def bym2_grid(spread: float = 0.5, share=(1.0, 1.0), sigmas: int = 20, shares: int = 24) -> dict:
    """The prior for the model's two dials, laid out as a grid of settings, each with its weight.

    🗣️ Plain: two dials set the model: how much risk varies over the map, and how much of that is shared with neighbours.
    Nobody knows either, so try a few hundred pairs of settings, and say beforehand how believable each pair is.
    💻 Developer: σ on `sigmas` points evenly spaced in log σ from 0.02 to 4·spread, weight ∝ HalfNormal(spread) density × σ;
    φ at the mid-quantiles of Beta(*share), equal weights; `share` may be one number, which fixes φ. O(sigmas·shares).
    🔬 Technical: p(σ, φ) = 2·N(σ; 0, spread²)·Beta(φ; a, b) as a product rule: equal steps in log σ (the factor σ is the
    Jacobian) and equal-probability nodes in φ. With many nodes it tends to that prior with σ cut off below 0.02, where a map
    is flat to within 2%, and above 4·spread.

    Hand-derived: share (1, 1) and 2 nodes put φ at 1/4 and 3/4, half the weight each.
    """
    s = np.geomspace(0.02, 4 * spread, sigmas)
    w = np.exp(-0.5 * (s / spread) ** 2) * s
    f = np.atleast_1d(float(share)) if np.ndim(share) == 0 else beta.ppf((np.arange(shares) + 0.5) / shares, *share)
    return {"sigma": np.repeat(s, len(f)), "phi": np.tile(f, sigmas), "weight": np.repeat(w / w.sum(), len(f)) / len(f)}


def bym2_fit(observed, expected, net: dict, grid: dict, level: float = 1.0, tol: float = 1e-9) -> dict:
    """The smoothed map: every area's relative risk, given its own count, its neighbours' and the doubt about the two dials.

    🗣️ Plain: at each setting of the dials, find the map of risks that best balances two wishes: to match the counts, and to
    look like the maps that setting calls likely. Score each setting by how well it foretold the counts, then average the
    maps by score.
    💻 Developer: Newton on all grid settings at once, then weights = prior × Laplace evidence. O(G·n³) time per step, O(G·n²)
    memory. `net` from icar_network, `grid` from bym2_grid. Returns weight, mode, mean, sd and cov of the log risks per
    setting, and over all settings rr (posterior mean relative risk), sigma and phi.
    🔬 Technical: O_i ~ Poisson(E_i e^{η_i}), η = β₀ + σ(√φ·u + √(1−φ)·v), u the scaled intrinsic CAR, v ~ N(0, I),
    β₀ ~ N(0, level²). In u's eigenbasis the prior of η is diagonal with variances σ²(1 − φ + φ·d_k), plus n·level² along the
    flat vector. p(η | O, θ) is log-concave, so Newton finds its one mode m_θ. With μ = E e^{m_θ} and C_θ = (Q_θ + diag μ)⁻¹,
    p(O | θ) ≈ p(O | m_θ)·N(m_θ; 0, Q_θ⁻¹)·(2π)^{n/2}|C_θ|^{1/2} and p(η | O, θ) ≈ N(a_θ, C_θ), where
    a_θ = m_θ − ½C_θ(μ ∘ diag C_θ) is the first-order step from the mode to the mean of a skewed posterior. Then
    E(e^{η_i} | O) = Σ_θ w_θ exp(a_θi + C_θii/2).

    Hand-derived: two joined areas, 4 observed and 4 expected in each, σ = 1, φ = 1/2, level = 1: the mode is 0 by symmetry.
    The variances are 0.5 + 2 = 2.5 for the level and 0.5 + 0.5·2 = 1.5 for the difference, so with 4 cases each 1/(1/2.5 + 4)
    = 5/22 and 1/(1/1.5 + 4) = 3/14, and each area's variance is their mean, 17/77. The mean is ½·(5/22)·4·(17/77) = 0.10035419
    below the mode, so rr = exp(−0.10035419 + 0.11038961) = 1.01008594 (1.0101 by brute force).
    """
    O, E = np.asarray(observed, float), np.asarray(expected, float)
    V, d, n = net["vectors"], net["variance"], len(O)
    if E.min() <= 0 or O.min() < 0:
        raise ValueError("expected counts must be above 0 and observed counts not below it")
    s2, phi = np.asarray(grid["sigma"], float) ** 2, np.asarray(grid["phi"], float)
    lam = s2[:, None] * (1 - phi[:, None] + phi[:, None] * d)
    lam[:, 0] += n * level ** 2
    Q = (V / lam[:, None, :]) @ V.T
    eta, eye = np.tile(np.log((O + 0.5) / (E + 0.5)), (len(lam), 1)), np.eye(n)
    for _ in range(100):
        mu = E * np.exp(eta)
        step = np.linalg.solve(Q + mu[:, :, None] * eye, (O - mu - np.einsum("gij,gj->gi", Q, eta))[:, :, None])[:, :, 0]
        eta = eta + np.clip(step, -2, 2)
        if np.abs(step).max() < tol:
            break
    else:
        raise RuntimeError("Newton did not settle")
    mu = E * np.exp(eta)
    H = Q + mu[:, :, None] * eye
    cov = np.linalg.inv(H)
    var = np.einsum("gii->gi", cov)
    mean = eta - 0.5 * np.einsum("gij,gj->gi", cov, mu * var)
    quad = np.einsum("gi,gij,gj->g", eta, Q, eta)
    evidence = ((O * (np.log(E) + eta) - mu - gammaln(O + 1)).sum(1) - 0.5 * quad
                - 0.5 * np.log(lam).sum(1) - np.log(np.einsum("gii->gi", np.linalg.cholesky(H))).sum(1))
    w = np.log(grid["weight"]) + evidence
    w = np.exp(w - w.max())
    w /= w.sum()
    return {"weight": w, "evidence": evidence, "mode": eta, "mean": mean, "sd": np.sqrt(var), "cov": cov, "grid": grid,
            "net": net, "rr": w @ np.exp(mean + var / 2), "sigma": float(w @ grid["sigma"]), "phi": float(w @ phi)}


def bym2_above(fit: dict, cut: float) -> np.ndarray:
    """For each area, the chance that its true relative risk is above a line.

    🗣️ Plain: "risk 1.3" from 4 cases and "risk 1.3" from 400 look alike on a map. This says how sure the model is that the
    real figure is past the line you care about.
    💻 Developer: Σ_θ weight_θ·Φ((mean_θi − log cut)/sd_θi). O(G·n) time.
    🔬 Technical: Pr(e^{η_i} > c | O) under the mixture of Gaussians from bym2_fit: the average of the tail areas over the
    posterior of θ, not the tail area at the average θ.

    Hand-derived: a log risk with mean 0 is above a line at 1 with chance 1/2, whatever its doubt.
    """
    return fit["weight"] @ norm.cdf((fit["mean"] - np.log(cut)) / fit["sd"])


def bym2_draws(fit: dict, n: int = 2000, seed: int = 42) -> dict:
    """Whole maps drawn from the posterior, each split into its smooth half and its area-by-area half.

    🗣️ Plain: deal out a few thousand complete maps, each one a map the counts allow. Any question about the map (how much of
    it is shared with neighbours, which area is highest) is answered on each, and the spread of the answers is the doubt.
    💻 Developer: pick a setting by weight, draw η from its Gaussian, then split η in the eigenbasis; O(n·areas²) time. Returns
    log_rr, spatial, unstructured (draws × areas; both halves centred on 0 in every draw), level, sigma, phi, and share =
    var(spatial)/(var(spatial) + var(unstructured)) over the areas.
    🔬 Technical: with c = Vᵀη and κ_k = φd_k/(1 − φ + φd_k), the spatial coefficient given η and θ is
    N(κ_k c_k, σ²(1 − φ)κ_k), independently over k ≥ 1, and the unstructured one is the rest. The flat direction cannot be split
    between β₀ and the mean of v, so it is reported as `level` and left out of both. `share` is for this set of areas; φ is
    the model's setting for maps of this kind. The two need not agree.

    Hand-derived: φ = 1 leaves nothing to the unstructured half, so every share is 1; φ = 0 gives 0.
    """
    rng = np.random.default_rng(seed)
    g = np.sort(rng.choice(len(fit["weight"]), n, p=fit["weight"]))
    z = rng.standard_normal((n, fit["mean"].shape[1]))
    eta = np.empty_like(z)
    for j in np.unique(g):
        eta[g == j] = fit["mean"][j] + z[g == j] @ np.linalg.cholesky(fit["cov"][j]).T
    V, d = fit["net"]["vectors"], fit["net"]["variance"]
    sigma, phi = fit["grid"]["sigma"][g], fit["grid"]["phi"][g]
    total = 1 - phi[:, None] + phi[:, None] * d
    kappa = phi[:, None] * d / np.where(total > 0, total, 1.0)
    c = eta @ V
    s = kappa * c + sigma[:, None] * np.sqrt((1 - phi[:, None]) * kappa) * rng.standard_normal(c.shape)
    s[:, 0] = 0.0
    h = c - s
    h[:, 0] = 0.0
    spatial, own = s @ V.T, h @ V.T
    vs, vo = spatial.var(1), own.var(1)
    return {"log_rr": eta, "spatial": spatial, "unstructured": own, "level": eta.mean(1), "sigma": sigma, "phi": phi,
            "share": vs / (vs + vo)}
