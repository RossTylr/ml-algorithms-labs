"""shared.methods.boltzmann — restricted Boltzmann machines and deep belief networks from scratch in NumPy (module 19,
Generative Models, 19.04.02): the energy of a picture of on/off tiles, the free energy once the hidden units are summed
out, the exact partition function when one side is small enough to list, contrastive divergence (CD-k), persistent CD and
the exact gradient, exact held-out log-likelihood, exact draws, the chance of a label unit, and greedy stacking.

Conventions. V is patients × visible units and H patients × hidden units, both 0/1. A machine is {'W' (visible × hidden),
'b' (visible), 'c' (hidden)} with energy E(v, h) = −b·v − c·h − vᵀWh and p(v, h) = e^(−E)/Z. A machine that also learns the
diagnosis holds it as its LAST visible unit. A stack (deep belief network) is a list of machines, bottom first: the hidden
units of one are the visible units of the next.

Cost: one CD-k step on a batch of n is O((k + 1)·n·V·H). Everything marked "exact" lists all 2^min(V, H) settings of the
smaller side, so it is for small machines only (LIMIT units). Everything is float64."""
from __future__ import annotations

import numpy as np

from .autoencoders import adam_step
from .networks import mlp_loss_grad

__all__ = ["binary_states", "rbm_init", "rbm_energy", "rbm_free_energy", "rbm_hidden", "rbm_visible", "rbm_log_z",
           "rbm_loglik", "rbm_moments", "rbm_gibbs", "rbm_kernel", "rbm_cd_grad", "rbm_fit", "rbm_label_prob",
           "rbm_sample", "rbm_aggregate", "dbn_fit", "dbn_loglik", "dbn_label_prob", "dbn_network", "network_tune"]

SEED = 42
LIMIT = 20


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def _lse(A, axis=None):
    m = A.max(axis=axis, keepdims=True)
    out = m + np.log(np.exp(A - m).sum(axis=axis, keepdims=True))
    return float(out.squeeze()) if axis is None else np.squeeze(out, axis)


def _V(V) -> np.ndarray:
    return np.atleast_2d(np.asarray(V, float))


def _bern(A, X) -> np.ndarray:
    """The chance of each row of X (0/1) under each row of independent units with log-odds A: (len(A), len(X))."""
    return np.exp(A @ X.T - np.logaddexp(0, A).sum(1, keepdims=True))


def binary_states(d: int) -> np.ndarray:
    """Every setting of d on/off units, one per row, in counting order (the last unit changes fastest).

    🗣️ Plain: a list of every pattern that d switches can show.
    💻 Developer: the bits of 0 … 2^d − 1, as a (2^d, d) float array. O(2^d·d); refuses d > LIMIT (20).
    🔬 Technical: the support {0, 1}^d over which a partition function or an expectation is summed.

    Hand-derived: d = 2 → [[0, 0], [0, 1], [1, 0], [1, 1]].
    """
    if d > LIMIT:
        raise ValueError(f"{d} units have 2^{d} settings, too many to list (limit {LIMIT})")
    return ((np.arange(2 ** d)[:, None] >> np.arange(d)[::-1]) & 1).astype(float)


def rbm_init(V, hidden: int, seed: int = SEED, spread: float = 0.01) -> dict:
    """A fresh machine: tiny random links, and each tile's own bias set to how often that tile is lit.

    🗣️ Plain: before any learning the machine knows only how often each tile is lit, and treats the tiles as unrelated.
    💻 Developer: W ~ N(0, spread²) from default_rng(seed); b = log(q/(1 − q)) with q = (lit count + 0.5)/(n + 1), so no
    bias is infinite; c = 0. O(n·V).
    🔬 Technical: at W = 0 the model is the product of independent Bernoullis with (smoothed) data means, the start Hinton
    (2012, A practical guide to training restricted Boltzmann machines) recommends.

    Hand-derived: one tile lit in 3 of 3 patients: q = 3.5/4 = 0.875, b = ln 7 = 1.94591015.
    """
    V = _V(V)
    q = (V.sum(0) + 0.5) / (len(V) + 1)
    return {"W": np.random.default_rng(seed).normal(0, spread, (V.shape[1], hidden)), "b": np.log(q / (1 - q)), "c": np.zeros(hidden)}


def rbm_energy(m: dict, V, H) -> np.ndarray:
    """The energy of each row's joint setting of tiles and hidden units: low = plausible.

    🗣️ Plain: a height on the landscape. Lit tiles and hidden units that like each other lower it.
    💻 Developer: −V@b − H@c − ((V@W)*H).sum(1). O(n·V·H).
    🔬 Technical: E(v, h) = −bᵀv − cᵀh − vᵀWh; no visible–visible or hidden–hidden term, which is what "restricted" removes
    from the general Boltzmann machine.

    Hand-derived: W = [[ln 3]], b = c = 0: E(1, 1) = −ln 3 = −1.09861229, and E = 0 at the other three settings.
    """
    V, H = _V(V), _V(H)
    return -V @ m["b"] - H @ m["c"] - ((V @ m["W"]) * H).sum(1)


def rbm_free_energy(m: dict, V) -> np.ndarray:
    """The free energy of each picture: one height per picture, with every setting of the hidden units added in.

    🗣️ Plain: how surprising the machine finds the picture, up to one constant that is the same for every picture.
    💻 Developer: −V@b − log(1 + exp(c + V@W)).sum(1). O(n·V·H).
    🔬 Technical: F(v) = −log Σ_h e^(−E(v,h)) = −bᵀv − Σ_j log(1 + e^(c_j + W_jᵀv)), so p(v) = e^(−F(v))/Z.

    Hand-derived: W = [[ln 3]], b = c = 0: F(0) = −ln 2 = −0.69314718, F(1) = −ln(1 + 3) = −1.38629436.
    """
    V = _V(V)
    return -V @ m["b"] - np.logaddexp(0, m["c"] + V @ m["W"]).sum(1)


def rbm_hidden(m: dict, V) -> np.ndarray:
    """The chance that each hidden unit is on, given the tiles.

    🗣️ Plain: each hidden unit adds up its votes for the lit tiles and turns the total into a chance.
    💻 Developer: σ(c + V@W), (n, hidden). O(n·V·H).
    🔬 Technical: p(h_j = 1 | v) = σ(c_j + W_jᵀv); given v the hidden units are independent because no link joins them.

    Hand-derived: W = [[ln 3]], c = 0: p(h = 1 | v = 1) = 3/4, p(h = 1 | v = 0) = 1/2.
    """
    return _sigmoid(m["c"] + _V(V) @ m["W"])


def rbm_visible(m: dict, H) -> np.ndarray:
    """The chance that each tile is lit, given the hidden units.

    🗣️ Plain: the same links read downwards: the hidden units that are on redraw the picture.
    💻 Developer: σ(b + H@W.T), (n, visible). O(n·V·H).
    🔬 Technical: p(v_i = 1 | h) = σ(b_i + W_i h), the mirror image of rbm_hidden with the same W.

    Hand-derived: W = [[ln 3]], b = 0: p(v = 1 | h = 1) = 3/4, p(v = 1 | h = 0) = 1/2.
    """
    return _sigmoid(m["b"] + _V(H) @ m["W"].T)


def _flip(m: dict) -> dict:
    return {"W": m["W"].T, "b": m["c"], "c": m["b"]}


def rbm_log_z(m: dict) -> float:
    """The exact log of the partition function Z: the total weight e^(−E) of every possible setting.

    🗣️ Plain: the grand total that turns heights into chances. It needs every pattern the machine could show, which is why
    training usually goes round it.
    💻 Developer: list the smaller side with binary_states and log-sum-exp its negative free energies.
    O(2^min(V, H)·V·H) time.
    🔬 Technical: Z = Σ_v e^(−F(v)) = Σ_h e^(−F'(h)) with F' the free energy of the machine turned upside down.

    Hand-derived: W = [[ln 3]], b = c = 0: Z = 1 + 1 + 1 + 3 = 6, log Z = 1.79175947.
    """
    small = m if m["W"].shape[0] <= m["W"].shape[1] else _flip(m)
    return _lse(-rbm_free_energy(small, binary_states(small["W"].shape[0])))


def rbm_loglik(m: dict, V) -> np.ndarray:
    """The exact log-likelihood of each picture, in nats: log of the chance the machine gives to exactly that picture.

    🗣️ Plain: the machine's own verdict on a real picture it has not seen: higher means less surprised.
    💻 Developer: −rbm_free_energy(m, V) − rbm_log_z(m). Small machines only.
    🔬 Technical: log p(v) = −F(v) − log Z.

    Hand-derived: W = [[ln 3]], b = c = 0: log p(1) = ln(4/6) = −0.40546511, log p(0) = ln(2/6) = −1.09861229.
    """
    return -rbm_free_energy(m, V) - rbm_log_z(m)


def rbm_moments(m: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the machine itself expects: (E[v hᵀ], E[v], E[h]) under its own distribution, exactly.

    🗣️ Plain: if the machine drew pictures for ever, how often each tile, each hidden unit, and each pair would be on.
    💻 Developer: list the smaller side, weight each setting by its exact chance, average the other side's conditional
    chances. O(2^min(V, H)·V·H).
    🔬 Technical: the negative phase of the likelihood gradient, ∂log Z/∂W = E[v hᵀ], ∂log Z/∂b = E[v], ∂log Z/∂c = E[h].

    Hand-derived: W = [[ln 3]], b = c = 0: E[vh] = 3/6 = 0.5, E[v] = E[h] = 4/6 = 0.66666667.
    """
    up = m["W"].shape[0] <= m["W"].shape[1]
    s = m if up else _flip(m)
    S = binary_states(s["W"].shape[0])
    f = -rbm_free_energy(s, S)
    p = np.exp(f - _lse(f))
    O = rbm_hidden(s, S)
    vh = (S * p[:, None]).T @ O
    return (vh, p @ S, p @ O) if up else (vh.T, p @ O, p @ S)


def rbm_gibbs(m: dict, V, k: int, rng) -> np.ndarray:
    """k rounds of block Gibbs sampling from the given pictures: flip the hidden units, redraw the tiles, repeat.

    🗣️ Plain: let each picture wander the landscape: ask the hidden units what they see, let them redraw it, k times.
    💻 Developer: for k rounds: H = rng < rbm_hidden(V); V = rng < rbm_visible(H). Returns the 0/1 pictures. O(k·n·V·H).
    🔬 Technical: a Markov chain that leaves p(v) unchanged and, all weights being finite, converges to it from any start;
    the number of rounds needed can be very large when low-energy regions are far apart.

    Hand-derived: with W = 0, b = 50 and any start, one round lights every tile (σ(50) = 1 to 21 decimal places).
    """
    V = _V(V)
    for _ in range(k):
        H = (rng.random((len(V), len(m["c"]))) < rbm_hidden(m, V)).astype(float)
        V = (rng.random(V.shape) < rbm_visible(m, H)).astype(float)
    return V


def rbm_kernel(m: dict) -> np.ndarray:
    """The exact chance of moving from any picture to any other in one Gibbs round (tiny machines).

    🗣️ Plain: a table: starting from this picture, where will one round of redrawing leave you, and how often?
    💻 Developer: S = binary_states(V), G = binary_states(H); T = p(h | v) @ p(v' | h), rows in binary_states order,
    (2^V, 2^V). O(4^V·2^H).
    🔬 Technical: T(v' | v) = Σ_h p(h | v) p(v' | h); rows sum to 1 and p(v) is its stationary distribution.

    Hand-derived: W = [[ln 3]], b = c = 0: from v = 0, p(v' = 1) = ½·½ + ½·¾ = 0.625; from v = 1, ¼·½ + ¾·¾ = 0.6875.
    """
    S, G = binary_states(len(m["b"])), binary_states(len(m["c"]))
    return _bern(m["c"] + S @ m["W"], G) @ _bern(m["b"] + G @ m["W"].T, S)


def rbm_cd_grad(m: dict, V, V_neg=None) -> dict:
    """The direction training moves each link: what the patients show, less what the machine shows.

    🗣️ Plain: count how often each tile and hidden unit are on together in real patients, count the same in the machine's
    own pictures, and strengthen the link by the difference. Real pictures are pulled down the landscape, the machine's own
    pushed up. V_neg are the machine's pictures; left out, the exact average over every picture is used.
    💻 Developer: positive = VᵀP/n with P = rbm_hidden(V); negative the same for V_neg, or rbm_moments(m). Returns
    {'W', 'b', 'c'}: positive − negative (an uphill step). O(n·V·H), plus O(2^min(V, H)·V·H) for the exact one.
    🔬 Technical: with V_neg omitted it is ∂/∂θ of the mean log-likelihood; with V_neg after k Gibbs rounds from the data
    it is CD-k (Hinton 2002), a biased estimate that is not the gradient of any fixed function in general; with V_neg from
    chains kept running between updates it is persistent CD (Tieleman 2008).

    Hand-derived: W = [[ln 3]], b = c = 0, one patient v = 1: exact W gradient ¾ − ½ = 0.25, b: 1 − ⅔ = 0.33333333,
    c: ¾ − ⅔ = 0.08333333. With V_neg = [[1]] every gradient is 0.
    """
    V = _V(V)
    P = rbm_hidden(m, V)
    if V_neg is None:
        vh, v, h = rbm_moments(m)
    else:
        V_neg = _V(V_neg)
        Q = rbm_hidden(m, V_neg)
        vh, v, h = V_neg.T @ Q / len(V_neg), V_neg.mean(0), Q.mean(0)
    return {"W": V.T @ P / len(V) - vh, "b": V.mean(0) - v, "c": P.mean(0) - h}


def rbm_fit(V, hidden: int, how: str = "cd", k: int = 1, lr: float = 0.1, n_epochs: int = 50, batch_size: int = 50,
            anneal: bool = True, start: dict | None = None, V_val=None, every: int = 0, seed: int = SEED) -> dict:
    """Train one machine by small batches: contrastive divergence, persistent chains, or the exact gradient.

    🗣️ Plain: take 50 patients at a time; let the machine redraw them; nudge each link towards what the patients showed and
    away from what the machine drew. "cd" starts its redrawing at the patients each time and stops after k rounds; "pcd"
    keeps its own pictures wandering from one nudge to the next; "exact" uses every possible picture.
    💻 Developer: m = start or rbm_init(V, hidden, seed); per batch B: neg = rbm_gibbs(m, B, k) ("cd"), chains =
    rbm_gibbs(m, chains, k) ("pcd", batch_size chains begun at random patients), None ("exact"); θ += lr·rbm_cd_grad.
    lr falls linearly to 0 if anneal. every > 0 stores (epoch, mean exact log-likelihood of V, of V_val, mean share of
    tiles CD's one-round redrawing gets wrong) in m['history'] at epoch 0 and each `every` epochs: the exact entries need a
    small machine. O(n_epochs·n·(k + 1)·V·H).
    🔬 Technical: stochastic ascent on the mean log-likelihood with the negative phase estimated as in rbm_cd_grad. "exact"
    is maximum likelihood by stochastic gradient; the likelihood is not concave in W, so no global maximum is promised. CD-k
    need not raise the likelihood, and its fixed point need not be the maximum-likelihood one.

    Hand-derived: lr = 0 returns the start unchanged; how = "exact" on one tile lit in 3 of 4 patients, with W held at 0 by
    hidden = 1 and spread 0, drives σ(b) to 3/4 from any b.
    """
    V, rng = _V(V), np.random.default_rng(seed)
    m = {q: v.copy() for q, v in (start or rbm_init(V, hidden, seed)).items() if q in "Wbc"}
    chains = V[rng.integers(0, len(V), batch_size)] if how == "pcd" else None
    n_steps, t, hist = n_epochs * int(np.ceil(len(V) / batch_size)), 0, []
    look = np.random.default_rng(seed + 1)

    def note(e):
        R = rbm_gibbs(m, V, 1, look)
        z = rbm_log_z(m)
        hist.append((e, float(-rbm_free_energy(m, V).mean() - z),
                     float(-rbm_free_energy(m, V_val).mean() - z) if V_val is not None else np.nan, float(np.abs(R - V).mean())))
    if every:
        note(0)
    for e in range(n_epochs):
        idx = rng.permutation(len(V))
        for i in range(0, len(V), batch_size):
            B = V[idx[i:i + batch_size]]
            if how == "cd":
                neg = rbm_gibbs(m, B, k, rng)
            elif how == "pcd":
                neg = chains = rbm_gibbs(m, chains, k, rng)
            elif how == "exact":
                neg = None
            else:
                raise ValueError(f"how must be 'cd', 'pcd' or 'exact', not {how!r}")
            g, step = rbm_cd_grad(m, B, neg), lr * (1 - t / n_steps if anneal else 1.0)
            for q in "Wbc":
                m[q] += step * g[q]
            t += 1
        if every and (e + 1) % every == 0:
            note(e + 1)
    if every:
        m["history"] = np.array(hist)
    return m


def _with_label(X) -> tuple[np.ndarray, np.ndarray]:
    X = _V(X)
    return np.c_[X, np.zeros(len(X))], np.c_[X, np.ones(len(X))]


def rbm_label_prob(m: dict, X) -> np.ndarray:
    """The machine's chance that the label unit (its last visible unit) is on, given the tiles.

    🗣️ Plain: put the picture in twice, once marked clear and once marked lesion, and compare the two heights. The lower one
    is the likelier, and the drop between them gives the chance.
    💻 Developer: σ(F(x, 0) − F(x, 1)). No partition function needed. O(n·V·H).
    🔬 Technical: p(y = 1 | x) = e^(−F(x,1))/(e^(−F(x,0)) + e^(−F(x,1))); Z cancels (Larochelle and Bengio 2008).

    Hand-derived: one tile, one hidden unit, W = (ln 3, ln 3), b = c = 0: x = 1: F(1, 0) = −ln 4, F(1, 1) = −ln 10, so
    p = 10/14 = 0.71428571; x = 0: 4/(2 + 4) = 0.66666667.
    """
    off, on = _with_label(X)
    return _sigmoid(rbm_free_energy(m, off) - rbm_free_energy(m, on))


def rbm_sample(m: dict, n: int, seed: int = SEED) -> np.ndarray:
    """n independent pictures drawn exactly from the machine, with no wandering chain.

    🗣️ Plain: ask the machine for pictures it really believes in, not ones that are still near where they started.
    💻 Developer: list the smaller side, pick settings by their exact chance, then draw the other side given them.
    O(2^min(V, H)·V·H + n·V·H). Returns (n, visible).
    🔬 Technical: ancestral sampling, h ~ p(h) (or v ~ p(v)) by enumeration, then the conditional.

    Hand-derived: W = 0, b = (50, −50): every draw is (1, 0).
    """
    rng = np.random.default_rng(seed)
    up = m["W"].shape[0] <= m["W"].shape[1]
    s = m if up else _flip(m)
    S = binary_states(s["W"].shape[0])
    f = -rbm_free_energy(s, S)
    p = np.exp(f - _lse(f))
    D = S[rng.choice(len(S), n, p=p / p.sum())]
    return D if up else (rng.random((n, len(m["b"]))) < rbm_visible(m, D)).astype(float)


def rbm_aggregate(m: dict, V) -> np.ndarray:
    """How often each whole pattern of the hidden units comes up across these patients, exactly.

    🗣️ Plain: ask the first floor for its opinion of every patient, and tally the opinions. This tally is what a second
    floor is taught to copy, so it stands for a second floor that learnt its lesson perfectly.
    💻 Developer: mean over the rows of V of p(h | v), for each h in binary_states(H) order, (2^H,), summing to 1.
    O(n·2^H·H). Its log is the `prior` of dbn_loglik.
    🔬 Technical: the aggregated posterior q(h) = (1/n) Σ_i p(h | v_i), the unrestricted maximiser of the term greedy
    training gives the second layer, Σ_i E_{p(h|v_i)}[log p(h)]. It is the ceiling of that bound, not of the likelihood.

    Hand-derived: W = [[ln 3]], c = 0, patients v = 1 and v = 0: q = (¼ + ½)/2 = 0.375 for h = 0 and 0.625 for h = 1.
    """
    V, G = _V(V), binary_states(len(m["c"]))
    return sum(_bern(m["c"] + V[i:i + 500] @ m["W"], G).sum(0) for i in range(0, len(V), 500)) / len(V)


def dbn_fit(V, sizes, fits=None, seed: int = SEED, **kw) -> list:
    """Greedy stacking: train a machine on the pictures, then another on the first one's hidden units, and so on.

    🗣️ Plain: the first machine learns which tiles go together; its hidden units become the "tiles" of a second machine,
    which learns which of those go together. Each floor is finished before the next is started.
    💻 Developer: A = V; for each size: m = rbm_fit(A, size, **kw, **fits[l]); A = a 0/1 draw from rbm_hidden(m, A).
    Returns [m1, m2, …]. The sum of the machines' training costs.
    🔬 Technical: Hinton, Osindero and Teh (2006). With the lower floors fixed, training the next one raises a lower bound on
    log p(v); the bound starts tight only if the new machine begins as the mirror of the one below (W₂ = W₁ᵀ), and a rise
    in the bound is not a rise in the likelihood.

    Hand-derived: sizes = [3, 2] on 4-tile pictures gives W of shapes 4 × 3 and 3 × 2; one size is rbm_fit itself.
    """
    A, stack, rng = _V(V), [], np.random.default_rng(seed + 7)
    for l, size in enumerate(sizes):
        m = rbm_fit(A, size, seed=seed + l, **{**kw, **(fits[l] if fits else {})})
        stack.append(m)
        P = rbm_hidden(m, A)
        A = (rng.random(P.shape) < P).astype(float)
    return stack


def dbn_loglik(stack: list, V, prior=None, chunk: int = 500) -> np.ndarray:
    """The exact log-likelihood of each picture under a stack (small hidden layers only).

    🗣️ Plain: the stack's own verdict on a picture: add up, over every setting of the floors above, the chance that they
    would have drawn it.
    💻 Developer: lp = −free energy of the top machine over all settings of its visible side, less log Z; then for each
    machine below, log p(v) = logsumexp_h[log p(v | h) + lp(h)]. O(n·2^H1·V + 2^(H1 + H2)·…). One machine: rbm_loglik. `prior`: log chances
    of every setting of the last machine's hidden units (binary_states order), used in place of a further floor.
    🔬 Technical: p(v) = Σ_{h¹…} p(v | h¹) … p(h^{L−1}), the top two layers an RBM and the lower ones directed downwards; the
    lower machines' own priors are replaced.

    Hand-derived: a stack whose second machine is the first turned upside down has the first machine's likelihood: with
    W = [[ln 3]], b = c = 0 twice, log p(1) = ln(4/6) = −0.40546511.
    """
    if prior is None and len(stack) == 1:
        return rbm_loglik(stack[0], V)
    lower = stack[:-1] if prior is None else stack
    lp = rbm_loglik(stack[-1], binary_states(len(stack[-1]["b"]))) if prior is None else np.asarray(prior, float)
    for m in reversed(lower):
        G = binary_states(len(m["c"]))
        A = m["b"] + G @ m["W"].T                                  # settings × visible: the log-odds of each tile
        base = lp - np.logaddexp(0, A).sum(1)
        T = _V(V) if m is stack[0] else binary_states(len(m["b"]))
        lp = np.concatenate([_lse(T[i:i + chunk] @ A.T + base, axis=1) for i in range(0, len(T), chunk)])
    return lp


def dbn_label_prob(stack: list, X) -> np.ndarray:
    """The stack's chance that the label unit (last visible unit) is on, given the tiles, exactly.

    🗣️ Plain: as for one machine: enter the picture once as clear and once as lesion, and compare how likely each is.
    💻 Developer: σ(dbn_loglik(x, 1) − dbn_loglik(x, 0)). Twice the cost of dbn_loglik.
    🔬 Technical: p(y = 1 | x) = p(x, 1)/(p(x, 0) + p(x, 1)); the top partition function cancels, but the sum over the first
    hidden layer does not factorise, so it needs the enumeration.

    Hand-derived: one machine: equals rbm_label_prob, 0.71428571 for x = 1 with W = (ln 3, ln 3), b = c = 0.
    """
    off, on = _with_label(X)
    return _sigmoid(dbn_loglik(stack, on) - dbn_loglik(stack, off))


def dbn_network(stack: list) -> list:
    """Turn a stack into an ordinary network: each machine's upward links become a layer, with a blank output neuron on top.

    🗣️ Plain: keep what the machines taught themselves from unlabelled pictures as the network's first opinions, and add one
    fresh neuron to give the diagnosis.
    💻 Developer: layers [[W, c] per machine] + [zeros (H, 1), zero], in shared.methods.networks' format with starts = 1.
    🔬 Technical: the recognition weights p(h | v) used as the initial weights of a sigmoid network (Hinton and
    Salakhutdinov 2006); an empty stack is refused, since it does not say how many tiles there are.

    Hand-derived: W = [[ln 3]], c = 0 → layers [[[[ln 3]]], [[[0]]]] and [[[[0]]], [[[0]]]]: every chance is 0.5.
    """
    if not stack:
        raise ValueError("an empty stack has no layers")
    return [[m["W"][None].copy(), m["c"][None, None].copy()] for m in stack] + [[np.zeros((1, len(stack[-1]["c"]), 1)), np.zeros((1, 1, 1))]]


def network_tune(layers: list, X, y, lr: float = 0.01, n_sweeps: int = 300, decay: float = 0.0, top_only: bool = False,
                 X_val=None, y_val=None) -> dict:
    """Fine-tune a network from given first weights with labelled patients, by full sweeps of Adam.

    🗣️ Plain: show the labelled patients again and again and correct every link a little each time, or, with top_only,
    correct only the output neuron and leave the lower floors as they were.
    💻 Developer: per sweep: mlp_loss_grad, plus decay·W on the weights (not the biases); adam_step at rate lr. With X_val it
    keeps the sweep with the lowest validation log loss. Returns {'layers', 'loss' (sweeps + 1,), 'val', 'best'}; the input
    layers are not changed. O(n_sweeps·n·Σ in·out).
    🔬 Technical: minimises the mean log loss + (decay/2)‖W‖²; non-convex unless top_only, when it is logistic regression on
    the top features. Early stopping makes the start matter for where it ends.

    Hand-derived: lr = 0 changes nothing, and a blank output neuron gives loss ln 2 = 0.69314718.
    """
    layers = [[W.copy(), b.copy()] for W, b in layers]
    tuned = layers[-1:] if top_only else layers
    params, state, hist, val = [a for layer in tuned for a in layer], {}, [], []
    best, kept = np.inf, None
    for t in range(n_sweeps + 1):
        out = mlp_loss_grad(layers, X, y)
        hist.append(float(out["loss"][0]))
        if X_val is not None:
            val.append(float(mlp_loss_grad(layers, X_val, y_val)["loss"][0]))
            if val[-1] < best:
                best, kept = val[-1], (t, [[W.copy(), b.copy()] for W, b in layers])
        if t == n_sweeps:
            break
        grads = out["grads"][-1:] if top_only else out["grads"]
        adam_step(params, [g for (W, _), (dW, db) in zip(tuned, grads) for g in (dW + decay * W, db)], state, lr)
    return {"layers": kept[1] if kept else layers, "loss": np.array(hist), "val": np.array(val), "best": kept[0] if kept else n_sweeps}
