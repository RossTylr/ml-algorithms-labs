"""shared.methods.evolution — search by a population of candidates: a genetic algorithm, CMA-ES and NEAT (28.07.01).

All three repeat one loop: score every candidate, let the better ones shape the next batch, vary, score again. They
need scores only, never a slope. They differ in what a candidate is: a string of bits (genetic algorithm), a point drawn
from a bell-shaped cloud whose centre, size and shape are updated (CMA-ES), or a small network whose wiring can grow (NEAT).

genetic_algorithm and neat_evolve take a score to make LARGE (a fitness); cma_es takes a loss to make SMALL. None of
them is guaranteed to reach the best possible answer in a finite number of tries.
"""
from __future__ import annotations

import numpy as np

__all__ = ["tournament", "crossover", "flip", "diversity", "genetic_algorithm", "hill_climb",
           "cma_settings", "cma_es", "neat_genome", "neat_forward", "neat_add_node", "neat_add_connection", "neat_distance", "neat_crossover",
           "neat_evolve"]


# ── genetic algorithm ──────────────────────────────────────────────────────────────────────────────────────────────
def tournament(fitness, entrants) -> np.ndarray:
    """The winner of each small contest: the entrant with the highest fitness.

    🗣️ Plain: pick a few plans out of a hat and keep the best of those few. Good plans win often, but a middling plan
    still wins when it meets weaker ones, so variety is not lost at once.
    💻 Developer: entrants is (m, k) of candidate indices; returns the m winning indices, the first listed on a tie. O(mk).
    🔬 Technical: with k entrants drawn uniformly with replacement from N distinct fitnesses, the candidate of rank r
    from the bottom wins with probability (r/N)^k − ((r−1)/N)^k; only ranks matter, so the choice is unchanged by any
    increasing transformation of the fitness.
    Hand-derived: fitness (−4, −2, −8, −6), entrants (0, 1) and (2, 3) → winners 1 and 3.
    """
    fitness, entrants = np.asarray(fitness, float), np.asarray(entrants, int)
    return entrants[np.arange(len(entrants)), fitness[entrants].argmax(1)]


def crossover(a, b, from_b) -> np.ndarray:
    """A child that copies parent b where from_b is true and parent a elsewhere.

    🗣️ Plain: a new rota that takes some nurses' lines from one rota and the rest from another.
    💻 Developer: np.where on arrays of one shape; from_b may be one flag per gene or broadcast per block of genes. O(size).
    🔬 Technical: every gene of the child is held by one of its parents, so crossover alone never creates a value that
    is absent from the population at that position.
    Hand-derived: a = 1100, b = 0110, from_b = 0011 → 1110.
    """
    return np.where(np.asarray(from_b, bool), b, a)


def flip(bits, where) -> np.ndarray:
    """Mutation of a bit string: turn 0 to 1 and 1 to 0 at the marked places.

    🗣️ Plain: a slip of the pen that swaps a day on for a day off.
    💻 Developer: exclusive-or of two arrays. O(size).
    🔬 Technical: with independent marks of probability p > 0 (and < 1) every string has a positive chance of being
    produced from any other in one step.
    Hand-derived: 1110 with the last place marked → 1111.
    """
    return np.asarray(bits, int) ^ np.asarray(where, int)


def diversity(pop) -> float:
    """The mean share of places at which two different candidates, drawn at random from the population, disagree.

    🗣️ Plain: how different the plans in the pool still are from one another: 0 means every plan is the same.
    💻 Developer: from column means q, 2·q(1−q)·N/(N−1), averaged over places. O(N · size).
    🔬 Technical: the average pairwise Hamming distance divided by the string length; 0.5 in expectation for fair random bits.
    Hand-derived: strings 11, 10, 00 → pair distances 1, 2, 1 of 2 places → mean 2/3.
    """
    P = np.asarray(pop, float).reshape(len(pop), -1)
    q, N = P.mean(0), len(P)
    return float((2 * q * (1 - q)).mean() * N / (N - 1)) if N > 1 else 0.0


def genetic_algorithm(fitness, init, generations, rate, k=3, cross=True, seed=42) -> dict:
    """Evolve bit-string candidates by tournament, crossover and mutation, always keeping the best one found.

    🗣️ Plain: start with a pool of random rotas. Each round, hold small contests to pick parents, mix pairs of parents
    nurse by nurse, make a few random slips, and carry the best rota over untouched. Repeat.
    💻 Developer: init is (N, blocks, genes) of 0/1; fitness maps such an array to N scores (higher is better); rate is
    the chance that a gene flips; crossover swaps whole blocks, each from parent b with probability ½. Uses
    N + generations·(N − 1) evaluations: the carried-over best is not scored again. Memory O(N · blocks · genes).
    Returns best, best_fitness, evals and the per-generation histories best_h, mean_h, diversity_h.
    🔬 Technical: elitism makes best_h non-decreasing. With 0 < rate < 1 the chance of having visited an optimum tends to
    1 as generations grow (every string is reachable in one step), but the time this takes has no useful general bound.
    Hand-derived: rate 0 and no crossover only copies: from strings 00 and 11 scored by their number of ones, best stays 2.
    """
    g = np.random.default_rng(seed)
    P = np.asarray(init, int)
    N, B, G = P.shape
    F = np.asarray(fitness(P), float)
    hist = [(F.max(), F.mean(), diversity(P))]
    for _ in range(generations):
        elite = P[F.argmax()].copy(), F.max()
        a = P[tournament(F, g.integers(0, N, (N - 1, k)))]
        if cross:
            b = P[tournament(F, g.integers(0, N, (N - 1, k)))]
            a = crossover(a, b, g.random((N - 1, B, 1)) < 0.5)
        kids = flip(a, g.random(a.shape) < rate)
        P = np.concatenate([elite[0][None], kids])
        F = np.concatenate([[elite[1]], np.asarray(fitness(kids), float)])
        hist.append((F.max(), F.mean(), diversity(P)))
    h = np.array(hist)
    return dict(best=P[F.argmax()], best_fitness=float(F.max()), evals=N + generations * (N - 1),
                best_h=h[:, 0], mean_h=h[:, 1], diversity_h=h[:, 2])


def hill_climb(fitness, init, steps, rate, seed=42) -> dict:
    """The no-population yardstick: one candidate per run, changed at random and kept unless it gets worse.

    🗣️ Plain: one planner with one rota and a rubber: make a small random change, keep it unless the rota is worse.
    💻 Developer: init is (R, …) for R separate runs advanced side by side; each uses 1 + steps evaluations. Returns best
    (R, …), best_fitness (R,), evals per run and best_h (steps + 1, R). O(steps · R · size).
    🔬 Technical: the (1+1) evolutionary algorithm with standard bit mutation, accepting ties.
    Hand-derived: one bit, start 0, rate 1, fitness = the bit → 1 after one step, and it stays 1.
    """
    g = np.random.default_rng(seed)
    P = np.asarray(init, int).copy()
    F = np.asarray(fitness(P), float)
    hist = [F.copy()]
    for _ in range(steps):
        kids = flip(P, g.random(P.shape) < rate)
        f = np.asarray(fitness(kids), float)
        ok = f >= F
        P[ok], F[ok] = kids[ok], f[ok]
        hist.append(F.copy())
    return dict(best=P, best_fitness=F, evals=1 + steps, best_h=np.array(hist))


# ── CMA-ES ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def cma_settings(n, popsize=None) -> dict:
    """The default CMA-ES constants for n settings (Hansen's tutorial values, positive weights only).

    🗣️ Plain: how many tries to make per round, how much say each of the better half gets, and how fast to change the cloud.
    💻 Developer: popsize λ = 4 + ⌊3 ln n⌋ by default; the best μ = ⌊λ/2⌋ get weights ∝ ln((λ+1)/2) − ln(rank). O(λ).
    🔬 Technical: μ_eff = 1/Σw², c_σ, d_σ (step size), c_c, c_1 (rank-one), c_μ (rank-μ), χ_n ≈ E‖N(0, I)‖.
    Hand-derived: n = 2, λ = 6 → μ = 3, raw weights ln 3.5 − ln(1, 2, 3) = 1.252763, 0.559616, 0.154151 → 0.637043,
    0.284570, 0.078387; μ_eff = 2.028611.
    """
    lam = int(popsize or 4 + np.floor(3 * np.log(n)))
    mu = lam // 2
    w = np.log((lam + 1) / 2) - np.log(np.arange(1, mu + 1))
    w = w / w.sum()
    me = 1 / (w ** 2).sum()
    cs = (me + 2) / (n + me + 5)
    c1 = 2 / ((n + 1.3) ** 2 + me)
    return dict(lam=lam, mu=mu, w=w, mueff=me, cs=cs, ds=1 + 2 * max(0, np.sqrt((me - 1) / (n + 1)) - 1) + cs,
                cc=(4 + me / n) / (n + 4 + 2 * me / n), c1=c1,
                cmu=min(1 - c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me)),
                chi=np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2)))


def cma_es(loss, x0, sigma, max_evals, target=-np.inf, popsize=None, adapt=True, seed=42) -> dict:
    """Minimise a loss by sampling from a Normal cloud and updating its centre, its size and (if adapt) its shape.

    🗣️ Plain: throw a handful of darts around your best guess. Move the guess towards the better darts, throw wider if
    the guess keeps moving the same way and tighter if it dithers, and stretch the throw along directions that paid off.
    💻 Developer: loss maps (λ, n) to λ values. Per generation O(λn²) to sample and update C, plus an O(n³) symmetric
    eigendecomposition each time (no lazy update); memory O(n² + λn). adapt=False keeps C = I and so changes step
    size only. Stops at the first generation holding a value ≤ target, or when another would pass max_evals.
    Returns x and fun (best point seen), mean, sigma, C, evals, hit, hist (evals, best loss so far) and clouds
    (mean, sigma, C before each generation).
    🔬 Technical: x_k = m + σ B D z_k, z_k ~ N(0, I), C = B D² Bᵀ; m ← m + σ Σ w_i y_(i); cumulative step-size control on
    p_σ; C ← (1 − c_1 − c_μ) C + c_1 p_c p_cᵀ + c_μ Σ w_i y_(i) y_(i)ᵀ, with the usual stall flag h_σ. Uses ranks of the loss
    only. On a convex quadratic, C is observed to approach a multiple of the inverse Hessian; no general
    global-convergence guarantee.
    Hand-derived: n = 2, one generation from (0, 0), adapt either way: the new mean is σ times the weighted mean of the
    three best of six draws, with weights 0.637043, 0.284570, 0.078387.
    """
    g = np.random.default_rng(seed)
    m = np.asarray(x0, float).copy()
    n = len(m)
    s = cma_settings(n, popsize)
    C, ps, pc = np.eye(n), np.zeros(n), np.zeros(n)
    best, bx, evals, hist, clouds, t = np.inf, m.copy(), 0, [], [], 0
    while evals + s["lam"] <= max_evals and best > target:
        clouds.append((m.copy(), sigma, C.copy()))
        d2, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(d2, 1e-300))
        Y = (g.normal(size=(s["lam"], n)) * D) @ B.T
        X = m + sigma * Y
        F = np.asarray(loss(X), float)
        evals, t = evals + s["lam"], t + 1
        o = np.argsort(F, kind="stable")
        if F[o[0]] < best:
            best, bx = float(F[o[0]]), X[o[0]].copy()
        hist.append((evals, best))
        Ys = Y[o[:s["mu"]]]
        yw = s["w"] @ Ys
        m = m + sigma * yw
        ps = (1 - s["cs"]) * ps + np.sqrt(s["cs"] * (2 - s["cs"]) * s["mueff"]) * (B @ ((B.T @ yw) / D))
        norm = np.linalg.norm(ps)
        if adapt:
            h = float(norm / np.sqrt(1 - (1 - s["cs"]) ** (2 * t)) < (1.4 + 2 / (n + 1)) * s["chi"])
            pc = (1 - s["cc"]) * pc + h * np.sqrt(s["cc"] * (2 - s["cc"]) * s["mueff"]) * yw
            C = ((1 - s["c1"] - s["cmu"] + (1 - h) * s["c1"] * s["cc"] * (2 - s["cc"])) * C
                 + s["c1"] * np.outer(pc, pc) + s["cmu"] * (Ys * s["w"][:, None]).T @ Ys)
            C = (C + C.T) / 2
        sigma = sigma * np.exp(s["cs"] / s["ds"] * (norm / s["chi"] - 1))
    return dict(x=bx, fun=best, mean=m, sigma=sigma, C=C, evals=evals, hit=best <= target, hist=np.array(hist), clouds=clouds)


# ── NEAT ───────────────────────────────────────────────────────────────────────────────────────────────────────────
# Node numbers: 0 … n_in − 1 inputs, n_in the constant input (always 1), n_in + 1 the output, above that hidden nodes.
def neat_genome(n_in, hidden=0, weights=None) -> dict:
    """A starting network: every input and the constant wired to the output, and, if hidden > 0, a hidden layer as well.

    🗣️ Plain: the simplest wiring: each vital sign has one wire to the alarm.
    💻 Developer: dict(n_in, conns) where conns maps an innovation number to [source, target, weight, on]. Weights are
    zero unless given in innovation order. O(connections).
    🔬 Technical: with hidden = 0 the network is a logistic unit, whose alarm region is a half-plane.
    Hand-derived: n_in = 2, hidden = 0 → 3 connections (0→3, 1→3, 2→3); hidden = 1 adds 0→4, 1→4, 2→4, 4→3, making 7.
    """
    out = n_in + 1
    pairs = [(i, out) for i in range(n_in + 1)]
    for h in range(out + 1, out + 1 + hidden):
        pairs += [(i, h) for i in range(n_in + 1)] + [(h, out)]
    w = np.zeros(len(pairs)) if weights is None else np.asarray(weights, float)
    return dict(n_in=n_in, conns={j: [a, b, float(w[j]), True] for j, (a, b) in enumerate(pairs)})


def _hidden(genome) -> list:
    return sorted({v for a, b, _, _ in genome["conns"].values() for v in (a, b) if v > genome["n_in"] + 1})


def _order(genome) -> list:
    """Hidden nodes, then the output, each after everything that feeds it (switched-off wires count too)."""
    left, done, out = _hidden(genome), set(range(genome["n_in"] + 1)), []
    into = {v: {a for a, b, _, _ in genome["conns"].values() if b == v} for v in left}
    while left:
        ready = [v for v in left if into[v] <= done]
        if not ready:
            raise ValueError("the wiring has a loop")
        out += ready
        done |= set(ready)
        left = [v for v in left if v not in done]
    return out + [genome["n_in"] + 1]


def neat_forward(genome, X) -> np.ndarray:
    """The network's output, between 0 and 1, for every row of X.

    🗣️ Plain: each node adds up what its wires bring, weighted, and squashes the total to between 0 and 1; the last one is the alarm.
    💻 Developer: visits nodes in feed order; O(rows × connections) time, O(rows × nodes) memory.
    🔬 Technical: node value 1/(1 + exp(−4.9 Σ w·input)), the steep logistic of Stanley & Miikkulainen (2002), hidden and output alike.
    Hand-derived: weights (1, −1, 0) on inputs (0.2, 0.2) → total 0 → 0.5; on (1, 0) → 1/(1 + e^−4.9) = 0.992608.
    """
    X = np.atleast_2d(np.asarray(X, float))
    val = {i: X[:, i] for i in range(genome["n_in"])}
    val[genome["n_in"]] = np.ones(len(X))
    into: dict = {}
    for a, b, w, on in genome["conns"].values():
        if on:
            into.setdefault(b, []).append((a, w))
    for v in _order(genome):
        tot = np.zeros(len(X))
        for a, w in into.get(v, ()):
            tot = tot + w * val[a]
        val[v] = 1 / (1 + np.exp(-np.clip(4.9 * tot, -60, 60)))
    return val[genome["n_in"] + 1]


def _copy(genome) -> dict:
    return dict(n_in=genome["n_in"], conns={j: list(c) for j, c in genome["conns"].items()})


def _number(book, a, b) -> int:
    """The innovation number of wire a→b: the same wire always gets the same number within one run."""
    return book["wires"].setdefault((a, b), len(book["wires"]))


def neat_add_node(genome, innovation, book) -> dict:
    """Split a wire: switch it off and put a hidden node in its place, joined by two new wires.

    🗣️ Plain: a junction box is fitted in the middle of an existing wire; what flows through starts out similar, and can then change.
    💻 Developer: book = dict(wires, splits) hands the same numbers to the same split within a run. The wire in has weight
    1, the wire out keeps the old weight. Returns a new genome, or the same one if it already holds that node. O(connections).
    🔬 Technical: the output does change, since the new node passes its input through a logistic; NEAT makes the change
    small rather than zero.
    Hand-derived: splitting 0→3 (weight 0.7) gives 0→4 with weight 1, 4→3 with weight 0.7, and 0→3 switched off.
    """
    a, b, w, _ = genome["conns"][innovation]
    v = book["splits"].setdefault(innovation, genome["n_in"] + 2 + book["given"] + len(book["splits"]))
    if v in _hidden(genome):
        return genome
    g = _copy(genome)
    g["conns"][innovation][3] = False
    g["conns"][_number(book, a, v)] = [a, v, 1.0, True]
    g["conns"][_number(book, v, b)] = [v, b, w, True]
    return g


def neat_add_connection(genome, a, b, weight, book) -> dict:
    """Add a wire from node a to node b, unless it exists or would close a loop.

    🗣️ Plain: join two points that had no wire between them.
    💻 Developer: returns the same genome when the wire is not allowed. O(nodes × connections).
    🔬 Technical: keeps the graph acyclic, so one forward pass gives the output.
    Hand-derived: after splitting 0→3 into node 4, adding 1→4 is allowed; adding 4→0 (into an input) is not.
    """
    if a == b or b <= genome["n_in"] or a == genome["n_in"] + 1 or any((c[0], c[1]) == (a, b) for c in genome["conns"].values()):
        return genome
    reach, stack = set(), [b]
    while stack:
        v = stack.pop()
        reach.add(v)
        stack += [c[1] for c in genome["conns"].values() if c[0] == v and c[1] not in reach]
    if a in reach:
        return genome
    g = _copy(genome)
    g["conns"][_number(book, a, b)] = [a, b, float(weight), True]
    return g


def neat_distance(g1, g2, c_wire=1.0, c_weight=0.4) -> float:
    """How unlike two networks are: wires only one of them has, plus the mean weight gap on the wires they share.

    🗣️ Plain: count the wires one diagram has and the other lacks, then add how differently the shared wires are set.
    💻 Developer: set operations on innovation numbers; O(connections).
    🔬 Technical: δ = c_wire · (disjoint + excess) + c_weight · W̄, the 2002 distance with its size divisor N set to 1,
    as that paper allows for small genomes, and one coefficient for disjoint and excess genes.
    Hand-derived: 3 shared wires with weight gaps 0, 1, 2 and 2 unshared wires → 2 + 0.4 × 1 = 2.4.
    """
    a, b = g1["conns"], g2["conns"]
    both = a.keys() & b.keys()
    gap = np.mean([abs(a[j][2] - b[j][2]) for j in both]) if both else 0.0
    return float(c_wire * len(a.keys() ^ b.keys()) + c_weight * gap)


def neat_crossover(fitter, other, rng) -> dict:
    """A child with the fitter parent's wiring; each shared wire takes its setting from either parent.

    🗣️ Plain: line two wiring diagrams up by wire number. Shared wires are taken from either; the rest come from the better one.
    💻 Developer: O(connections); a wire switched off in either parent is switched off in the child with probability ¾.
    🔬 Technical: aligning by innovation number avoids comparing unrelated structure. The child's graph is the fitter
    parent's, so it stays acyclic.
    Hand-derived: fitter has wires 0, 1, 2, 5 and other has 0, 1, 2, 7 → the child has 0, 1, 2, 5.
    """
    child = _copy(fitter)
    for j, c in child["conns"].items():
        if j in other["conns"]:
            o = other["conns"][j]
            if rng.random() < 0.5:
                c[2] = o[2]
            c[3] = not ((not c[3] or not o[3]) and rng.random() < 0.75)
    return child


def _mutate(genome, g, book, grow, p_node, p_wire) -> dict:
    out = _copy(genome)
    if g.random() < 0.8:
        for c in out["conns"].values():
            c[2] = float(np.clip(c[2] + g.normal(0, 0.5) if g.random() < 0.9 else g.normal(0, 1), -8, 8))
    if grow and g.random() < p_node:
        live = [j for j, c in out["conns"].items() if c[3]]
        if live:
            out = neat_add_node(out, live[g.integers(len(live))], book)
    if grow and g.random() < p_wire:
        nodes = list(range(genome["n_in"] + 2)) + _hidden(out)
        out = neat_add_connection(out, *(nodes[i] for i in g.integers(len(nodes), size=2)), g.normal(0, 1), book)
    return out


def neat_evolve(fitness, n_in, pop=100, generations=60, hidden=0, grow=True, share=True, threshold=3.0,
                p_node=0.03, p_wire=0.05, seed=42) -> dict:
    """Evolve networks: weights always, wiring too when grow is true, with similar networks competing among themselves.

    🗣️ Plain: start from the simplest wiring. Each round, adjust the settings and now and then add a wire or a junction.
    New wirings compete first against ones like themselves, so an idea is not thrown out before it has been tuned.
    💻 Developer: fitness maps one genome to a number (higher is better). Uses pop·(generations + 1) calls. Each
    generation also compares every genome with each species' representative: O(pop × species × connections).
    grow=False with hidden = h evolves the weights of a fixed network. Such networks differ only in weights, so at the
    default threshold they stay in one species: lower it (say 0.5) to group them. share=False puts every genome in one
    species. Returns best, best_fitness, evals and best_h, mean_h, species_h, hidden_h (hidden nodes of the best).
    🔬 Technical: a species' share of the next generation is proportional to its members' mean fitness above the
    population minimum (explicit fitness sharing); the best third of a species breed; the best genome overall is
    carried over, so best_h is non-decreasing for a deterministic fitness. Simplified from the 2002 paper: no
    stagnation rule, no mating between species, numbers kept for the whole run.
    Hand-derived: generations = 0 returns the best of pop random starts, with pop evaluations.
    """
    g = np.random.default_rng(seed)
    start = neat_genome(n_in, hidden)
    book = dict(wires={(c[0], c[1]): j for j, c in start["conns"].items()}, splits={}, given=hidden)
    P = [neat_genome(n_in, hidden, g.normal(0, 1, len(start["conns"]))) for _ in range(pop)]
    F = np.array([fitness(q) for q in P], float)
    hist, reps = [], []
    for t in range(generations + 1):
        kinds: list = [[] for _ in reps]
        for i, q in enumerate(P):
            s = next((s for s, r in enumerate(reps) if not share or neat_distance(q, r) < threshold), None)
            if s is None:
                reps.append(q)
                kinds.append([])
                s = len(reps) - 1
            kinds[s].append(i)
        kinds = [k for k in kinds if k]
        top = int(F.argmax())
        hist.append((F[top], F.mean(), len(kinds), len(_hidden(P[top]))))
        if t == generations:
            break
        reps = [P[k[g.integers(len(k))]] for k in kinds]
        worth = np.array([(F[k] - F.min()).mean() for k in kinds]) + 1e-12
        homes = g.choice(len(kinds), size=pop - 1, p=worth / worth.sum())
        kids = [P[top]]
        for s in homes:
            k = sorted(kinds[s], key=lambda i: -F[i])[:max(1, int(np.ceil(len(kinds[s]) / 3)))]
            i, j = k[g.integers(len(k))], k[g.integers(len(k))]
            i, j = (i, j) if F[i] >= F[j] else (j, i)
            kids.append(_mutate(neat_crossover(P[i], P[j], g) if g.random() < 0.75 else P[i], g, book, grow, p_node, p_wire))
        P = kids
        F = np.array([fitness(q) for q in P], float)
    h = np.array(hist)
    return dict(best=P[int(F.argmax())], best_fitness=float(F.max()), evals=pop * (generations + 1),
                best_h=h[:, 0], mean_h=h[:, 1], species_h=h[:, 2].astype(int), hidden_h=h[:, 3].astype(int))
