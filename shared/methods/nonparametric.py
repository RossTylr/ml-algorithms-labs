"""shared.methods.nonparametric — mixtures in which the number of groups is learnt (23.03.02, Bayesian nonparametrics).

A *partition* puts every patient in exactly one group. The Dirichlet process prior scores a partition by its group sizes
alone (crp_log_prior); a group's readings are scored with its centre and spread averaged out (group_log_evidence); the
posterior is the product of the two. dp_exact lists every partition of ten patients or fewer; dp_sample walks over
partitions of more; dp_assign places a patient not yet seen.

Conventions. X is patients × readings. Labels are integers; their numbering means nothing. The base measure (what a group
may look like before any patient is seen) is a dict(m0, k0, a0, b0), numbers or one value per reading, independent across
readings: spread² ~ InverseGamma(a0, b0) and centre ~ Normal(m0, spread²/k0). So b0 sets how wide a group is expected to
be (b0/(a0 − 1) is the prior mean of spread²) and a small k0 lets centres lie far from m0. Logs are natural. Finite
mixtures fitted by EM are in mixtures; split R-hat, for checking separate walks against one another, is in bayes.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from scipy.special import gammaln, logsumexp

__all__ = ["crp_log_prior", "crp_groups", "group_log_evidence", "dp_exact", "dp_sample", "dp_assign"]


def _base(base: dict, d: int) -> tuple[np.ndarray, float, float, np.ndarray]:
    return (np.broadcast_to(np.asarray(base["m0"], float), (d,)).copy(), float(base["k0"]), float(base["a0"]),
            np.broadcast_to(np.asarray(base["b0"], float), (d,)).copy())


def crp_log_prior(sizes, alpha: float) -> float:
    """log prior probability of one partition of n patients, given its group sizes, under a Dirichlet process.

    🗣️ Plain: patients walk into a waiting room one at a time. Each sits with a group with a chance in proportion to how
    many already sit there, or starts a new group with a chance in proportion to a fixed number, the *concentration*.
    This is the chance of ending with exactly these people sitting together, before anything about them is known.
    💻 Developer: K·log α + Σ log Γ(sizeₖ) + log Γ(α) − log Γ(α + n). O(K).
    🔬 Technical: the Chinese restaurant process, the partition law of draws from G ~ DP(α, G₀):
    p(partition) = αᴷ Π (nₖ − 1)! Γ(α)/Γ(α + n). It depends on the sizes only, so the order of arrival does not matter.

    Hand-derived: α = 1, sizes (2, 1): the third of three patients starts a new group, 1/2 · 1/3 = 1/6; sizes (3,): 1/2 ·
    2/3 = 1/3. α = 2, sizes (1, 1): 2/3.
    """
    s = np.asarray(sizes, float)
    return float(len(s) * math.log(alpha) + gammaln(s).sum() + gammaln(alpha) - gammaln(alpha + s.sum()))


def crp_groups(n: int, alpha: float) -> np.ndarray:
    """The prior chance of 1, 2, …, n groups among n patients (entry k − 1 is the chance of k groups).

    🗣️ Plain: how many groups the waiting-room rule expects before a single reading is looked at. It is never "no
    opinion": with a concentration of 1 and 1,000 patients it already leans to about 7.
    💻 Developer: patient i starts a group with chance α/(α + i − 1), independently of the others; convolve those n coin
    tosses. O(n²).
    🔬 Technical: P(K = k) = |s(n, k)| αᵏ Γ(α)/Γ(α + n), |s| the unsigned Stirling numbers of the first kind; mean
    Σᵢ α/(α + i − 1) ≈ α log(1 + n/α), which grows without limit in n.

    Hand-derived: n = 3, α = 1: 1/3, 1/2, 1/6.
    """
    p = np.zeros(n + 1)
    p[0] = 1.0
    for i in range(n):
        new = alpha / (alpha + i)
        p[1:] = p[1:] * (1 - new) + p[:-1] * new
        p[0] *= 1 - new
    return p[1:]


def group_log_evidence(X, base: dict) -> float:
    """log chance of one group's readings with the group's centre and spread averaged out over the base measure.

    🗣️ Plain: how well do these patients hang together as one group, whatever its centre and width turn out to be?
    Patients close together score higher as one group than as two; patients far apart score higher as two.
    💻 Developer: per reading, κ = k0 + n, a = a0 + n/2, b = b0 + ½(Σx² + k0·m0² − κ·m²), m = (k0·m0 + Σx)/κ; add
    log Γ(a) − log Γ(a0) + a0·log b0 − a·log b + ½·log(k0/κ) − (n/2)·log 2π; sum over readings. O(n·d).
    🔬 Technical: the marginal likelihood of the conjugate normal–inverse-gamma model, independent across readings (a
    diagonal covariance per group). The ratio p(x, group)/p(group) is a product of Student-t densities with 2a degrees of
    freedom, the predictive that dp_sample and dp_assign use.

    Hand-derived: x = [0], m0 = 0, k0 = 1, a0 = 1, b0 = 1: a Student-t with 2 degrees of freedom and scale² 2 at its
    centre, 1/(2√2·√2) = 1/4, log −1.38629436.
    """
    X = np.asarray(X, float)
    X = X.reshape(len(X), -1)
    n, d = X.shape
    m0, k0, a0, b0 = _base(base, d)
    k, a = k0 + n, a0 + n / 2
    m = (k0 * m0 + X.sum(0)) / k
    b = b0 + 0.5 * np.maximum((X ** 2).sum(0) + k0 * m0 ** 2 - k * m ** 2, 0)
    return float((gammaln(a) - gammaln(a0) + a0 * np.log(b0) - a * np.log(b) + 0.5 * math.log(k0 / k)
                  - n / 2 * math.log(2 * math.pi)).sum())


def dp_exact(X, alpha: float, base: dict) -> dict:
    """The exact posterior over every partition of at most ten patients → dict(labels, prob, groups, together).

    🗣️ Plain: with a handful of patients, write down every way of sorting them into groups, score each one, and share out
    100% belief in proportion. Nothing is chosen: the chance of two groups is the total over all the ways to make two.
    💻 Developer: recurse over restricted growth strings (Bell(n) rows: 4,140 for 8 patients); evidence is computed once
    per subset of patients (2ⁿ − 1). labels (rows, n), prob (rows,), groups (n,) with groups[k − 1] = P(k groups),
    together (n, n) = P(i and j share a group).
    🔬 Technical: p(partition | X) ∝ αᴷ Π (nₖ − 1)! Π p(X_k), normalised by enumeration. The truth a sampler is checked
    against; Bell(n) growth rules it out beyond about ten patients.

    Hand-derived: x = [0], [0], m0 = 0, k0 = a0 = b0 = 1, α = 1: together the evidence is (1/4)·p(0 | 0), a Student-t with 3
    degrees of freedom and scale² 1 at its centre, 2/(π√3) = 0.36755260; apart (1/4)². The prior is 1/2 each way, so
    P(together) = 0.36755260/(0.36755260 + 0.25) = 0.59517618.
    """
    X = np.asarray(X, float)
    X = X.reshape(len(X), -1)
    n = len(X)
    if n > 10:
        raise ValueError("dp_exact lists every partition: ten patients at most")
    ev = {m: group_log_evidence(X[[i for i in range(n) if m >> i & 1]], base) for m in range(1, 2 ** n)}
    rows, logp = [], []

    def grow(i, lab, masks):
        if i == n:
            rows.append(lab)
            logp.append(crp_log_prior([m.bit_count() for m in masks], alpha) + sum(ev[m] for m in masks))
            return
        for k in range(len(masks)):
            grow(i + 1, lab + [k], masks[:k] + [masks[k] | 1 << i] + masks[k + 1:])
        grow(i + 1, lab + [len(masks)], masks + [1 << i])

    grow(0, [], [])
    labels, logp = np.array(rows), np.array(logp)
    prob = np.exp(logp - logsumexp(logp))
    groups = np.bincount(labels.max(1), weights=prob, minlength=n)
    return {"labels": labels, "prob": prob, "groups": groups,
            "together": np.einsum("r,rij->ij", prob, labels[:, :, None] == labels[:, None, :])}


def _walk(X, z, alpha, learn, ga, gb, m0, k0, a0, b0, const, burn, draws, thin, jumps, rng, out, conc):
    """One walk, in place: out (draws, n) labels, conc (draws,) concentrations; returns the share of jumps taken."""
    n, d = X.shape
    size = np.zeros(n + 2, np.int64)
    s, q = np.zeros((n + 2, d)), np.zeros((n + 2, d))             # per group: sums and sums of squares
    mean, scale, head = np.zeros((n + 2, d)), np.zeros((n + 2, d)), np.zeros(n + 2)
    logw, lab, live, where = np.zeros(n + 2), np.zeros(n, np.int64), 0, np.zeros(n, np.int64)

    def refresh(c):                                               # the predictive's centre, scale and leading constant
        m = size[c]
        k, det = k0 + m, 1.0
        for j in range(d):
            mu = (k0 * m0[j] + s[c, j]) / k
            b = b0[j] + 0.5 * max(q[c, j] + k0 * m0[j] * m0[j] - k * mu * mu, 0.0)
            mean[c, j], scale[c, j] = mu, k / (2 * b * (k + 1))
            det *= b
        head[c] = const[m] - 0.5 * math.log(det)

    def add(c, i, sign):
        size[c] += sign
        if size[c] == 0:                                          # an emptied group starts clean: no rounding left behind
            for j in range(d):
                s[c, j] = q[c, j] = 0.0
        else:
            for j in range(d):
                s[c, j] += sign * X[i, j]
                q[c, j] += sign * X[i, j] * X[i, j]
        refresh(c)

    def density(c, i):                                            # log predictive density of patient i in group c
        t = 1.0
        for j in range(d):
            e = X[i, j] - mean[c, j]
            t *= 1 + e * e * scale[c, j]
        return head[c] - (a0 + 0.5 * size[c] + 0.5) * math.log(t)

    for i in range(n):
        live = max(live, z[i] + 1)
        add(z[i], i, 1)
    refresh(live)                                                 # group `live` is always the empty one
    taken = 0
    for sweep in range(burn + draws * thin):
        for i in range(n):                                        # one patient at a time: leave, then rejoin or start anew
            c = z[i]
            add(c, i, -1)
            if size[c] == 0:
                live -= 1
                if c != live:                                     # move the last group into the gap
                    size[c], s[c], q[c], mean[c], scale[c], head[c] = size[live], s[live], q[live], mean[live], scale[live], head[live]
                    for h in range(n):
                        if z[h] == live:
                            z[h] = c
                    size[live], s[live], q[live] = 0, 0.0, 0.0
                refresh(live)
            top = -np.inf
            for c in range(live + 1):
                logw[c] = math.log(size[c] if c < live else alpha) + density(c, i)
                top = max(top, logw[c])
            total = 0.0
            for c in range(live + 1):
                logw[c] = math.exp(logw[c] - top)
                total += logw[c]
            u, c = rng.random() * total, 0
            while c < live and u > logw[c]:
                u -= logw[c]
                c += 1
            z[i] = c
            add(c, i, 1)
            if c == live:
                live += 1
                refresh(live)
        for _ in range(jumps):                                    # whole groups at a time: sequentially allocated merge–split
            i = int(rng.random() * n)
            h = int(rng.random() * (n - 1))
            h += h >= i
            A, B, split = z[i], z[h], z[i] == z[h]
            # two scratch groups, n and n + 1, are grown from i and h; a merge asks how likely this pair was to be grown
            m = 0
            for p in range(n):
                if p != i and p != h and (z[p] == A or z[p] == B):
                    where[m] = p
                    m += 1
            for p in range(m - 1, 0, -1):
                r = int(rng.random() * (p + 1))
                where[p], where[r] = where[r], where[p]
            for c in (n, n + 1):
                size[c], s[c], q[c] = 0, 0.0, 0.0
                refresh(c)
            la = density(n, i) + density(n + 1, h)                # evidence of the two halves, patient by patient
            add(n, i, 1)
            add(n + 1, h, 1)
            lq = 0.0
            for r in range(m):
                p = where[r]
                f0, f1 = density(n, p), density(n + 1, p)
                g = 1 / (1 + math.exp(min(max(math.log(size[n + 1]) + f1 - math.log(size[n]) - f0, -700), 700)))
                left = rng.random() < g if split else z[p] == A
                lq += math.log(max(g if left else 1 - g, 1e-300))
                la += f0 if left else f1
                lab[r] = 0 if left else 1
                add(n if left else n + 1, p, 1)
            na, nb = size[n], size[n + 1]
            prior = math.log(alpha) + math.lgamma(na) + math.lgamma(nb) - math.lgamma(na + nb)
            size[n], s[n], q[n] = 0, 0.0, 0.0                     # the evidence of both halves as one group
            refresh(n)
            lt = density(n, i)
            add(n, i, 1)
            lt += density(n, h)
            add(n, h, 1)
            for r in range(m):
                lt += density(n, where[r])
                add(n, where[r], 1)
            gain = prior + la - lt - lq                           # log odds of split over merged, less the proposal
            if math.log(max(rng.random(), 1e-300)) < (gain if split else -gain):
                taken += 1
                if split:
                    z[h] = live
                    for r in range(m):
                        if lab[r]:
                            z[where[r]] = live
                    live += 1
                else:
                    for p in range(n):
                        if z[p] == B:
                            z[p] = A
                    live -= 1
                    for p in range(n):
                        if z[p] == live:
                            z[p] = B
                for c in range(live + 1):
                    size[c], s[c], q[c] = 0, 0.0, 0.0
                for p in range(n):
                    size[z[p]] += 1
                    s[z[p]] += X[p]
                    q[z[p]] += X[p] * X[p]
                for c in range(live + 1):
                    refresh(c)
        if learn:                                                 # Escobar and West 1995: alpha given the number of groups
            eta = rng.beta(alpha + 1, n)
            odds = (ga + live - 1) / (n * (gb - math.log(eta)))
            alpha = rng.gamma(ga + live - (rng.random() * (1 + odds) >= odds), 1 / (gb - math.log(eta)))
        t = sweep - burn
        if t >= 0 and t % thin == 0:
            out[t // thin] = z
            conc[t // thin] = alpha
    return taken


@lru_cache(maxsize=1)
def _compiled():
    """_walk as machine code if numba is installed (it comes with PyMC); otherwise the same Python, hundreds of times slower."""
    try:
        from numba import njit
    except ImportError:
        return _walk
    return njit(nogil=True)(_walk)


def dp_sample(X, alpha, base: dict, chains: int = 4, draws: int = 500, burn: int = 500, thin: int = 2, jumps: int = 5,
              starts=None, seed: int = 42) -> dict:
    """Walk over partitions under a Dirichlet process mixture → dict(labels (chains, draws, n), alpha (chains, draws), taken).

    🗣️ Plain: start from some sorting of the patients. Take one patient out; put them back with a group they resemble,
    favouring large groups, or on their own. Do that for everyone, again and again, now and then trying to split a whole
    group or to join two. The sortings visited, after a warm-up, turn up as often as they are believable.
    💻 Developer: collapsed Gibbs, O(n·K·d) a sweep, plus `jumps` merge–split proposals a sweep, O(n·d) each; memory is the
    stored labels. alpha is a number, or a pair (shape, rate) to learn it under a Gamma prior. starts is one entry a chain: a
    number of groups dealt at random, or a label vector; by default 1, 30, 1, 30, …. Chains run side by side in threads.
    🔬 Technical: Neal (2000), Algorithm 3: P(zᵢ = k | rest) ∝ n₋ᵢₖ·p(xᵢ | x₋ᵢ in k), ∝ α·p(xᵢ) for a new group;
    Metropolis–Hastings merge–split by sequential allocation (Dahl 2005); α by Escobar and West (1995). Each step leaves
    the exact posterior invariant, with no truncation. Numbering is arbitrary: compare chains on quantities that ignore it.

    Hand-derived: the two patients of dp_exact: together in 0.59517618 of draws, to sampling error; with one patient, one
    group always.
    """
    X = np.ascontiguousarray(np.asarray(X, float).reshape(len(X), -1))
    n, d = X.shape
    m0, k0, a0, b0 = _base(base, d)
    learn = np.ndim(alpha) > 0
    ga, gb = (float(alpha[0]), float(alpha[1])) if learn else (1.0, 1.0)
    m = np.arange(n + 1)
    const = d * (gammaln(a0 + m / 2 + 0.5) - gammaln(a0 + m / 2) - 0.5 * np.log(2 * np.pi * (k0 + m + 1) / (k0 + m)))
    starts = [1 if c % 2 == 0 else 30 for c in range(chains)] if starts is None else starts
    seeds = np.random.SeedSequence(seed).spawn(chains)
    walk = _compiled()

    def one(c):
        rng = np.random.default_rng(seeds[c])
        z = rng.integers(0, min(starts[c], n), n) if np.ndim(starts[c]) == 0 else np.asarray(starts[c])
        z = np.unique(z, return_inverse=True)[1].astype(np.int64)
        out, conc = np.zeros((draws, n), np.int64), np.zeros(draws)
        taken = walk(X, z, ga / gb if learn else float(alpha), learn, ga, gb, m0, k0, a0, b0, const, burn, draws, thin,
                     jumps if n > 1 else 0, rng, out, conc)
        return out.astype(np.int16), conc, taken / max((burn + draws * thin) * jumps, 1)

    with ThreadPoolExecutor(min(chains, 4)) as pool:
        got = list(pool.map(one, range(chains)))
    return {"labels": np.stack([g[0] for g in got]), "alpha": np.stack([g[1] for g in got]), "taken": np.array([g[2] for g in got])}


def dp_assign(X, labels, new, alpha: float, base: dict) -> tuple[np.ndarray, np.ndarray]:
    """→ (prob, log_density): where a patient not yet seen would go, given one sorting of the patients already seen.

    🗣️ Plain: for a new patient, weigh each group by how many patients it holds and by how typical the new readings are of
    it, and weigh one more choice, "none of these", by the concentration and by how ordinary the readings are for a group
    nobody has seen. Share out 100% between them. Average over many sortings to carry the doubt about the sorting too.
    💻 Developer: prob is (m, K + 1); columns 0…K − 1 are labels 0…K − 1, the last is a new group. log_density is the
    patient's log density under this partition. O(m·K·d). For the posterior, average prob (by a name that does not depend
    on the numbering) or exp(log_density) over draws.
    🔬 Technical: p(z* = k | z, X) ∝ nₖ Π_j t_{2aₖ}(x*ⱼ), ∝ α Π_j t_{2a₀}(x*ⱼ) for a new group, normalised by α + n.

    Hand-derived: one patient at 0, a new one at 0, α = 1, m0 = 0, k0 = a0 = b0 = 1: P(same group) = 0.59517618, as in
    dp_exact; density ½(0.36755260 + 0.25) = 0.30877630.
    """
    X, new = np.asarray(X, float), np.asarray(new, float)
    X, new = X.reshape(len(X), -1), new.reshape(len(new), -1)
    labels = np.asarray(labels)
    n, d = X.shape
    m0, k0, a0, b0 = _base(base, d)
    K = int(labels.max()) + 1
    H = np.zeros((K + 1, n))
    H[labels, np.arange(n)] = 1
    size = H.sum(1)
    k, a = k0 + size, a0 + size / 2
    mu = (k0 * m0 + H @ X) / k[:, None]
    b = b0 + 0.5 * np.maximum(H @ X ** 2 + k0 * m0 ** 2 - k[:, None] * mu ** 2, 0)
    w = k[:, None] / (2 * b * (k[:, None] + 1))
    lead = d * (gammaln(a + 0.5) - gammaln(a)) + 0.5 * np.log(w / math.pi).sum(1)
    with np.errstate(divide="ignore"):
        lw = np.log(np.append(size[:-1], alpha)) + lead - (a + 0.5) * np.log1p((new[:, None, :] - mu) ** 2 * w).sum(2)
    total = logsumexp(lw, axis=1)
    return np.exp(lw - total[:, None]), total - math.log(alpha + n)
