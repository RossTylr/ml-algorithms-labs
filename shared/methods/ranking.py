"""shared.methods.ranking — link-analysis ranking from scratch (module 13, Graph & Network, 01 Node Ranking, 13.01.01):
the referral matrix from an edge list, the random walker's step matrix with the dangling fix, PageRank by power
iteration (Page, Brin, Motwani and Winograd 1998) and HITS hubs and authorities by alternating power iteration
(Kleinberg 1999).

Conventions. A is n × n with A[u, v] > 0 when u refers to (links to) v: rows send, columns receive, so a column sum is a
unit's in-degree and a row sum its out-degree. A unit with no out-links is "dangling". Every score vector is returned as
a probability vector (non-negative, summing to 1), so scores from different methods can be summed over groups of units.
Changes between iterations are measured in the L1 norm, the sum of absolute differences.
"""
from __future__ import annotations

import numpy as np

__all__ = ["adjacency", "walk_matrix", "pagerank", "hits"]


def _prob(x, n: int, name: str) -> np.ndarray:
    """x as a length-n probability vector (uniform when None)."""
    if x is None:
        return np.full(n, 1.0 / n)
    x = np.asarray(x, float)
    if x.shape != (n,) or (x < 0).any() or x.sum() <= 0:
        raise ValueError(f"{name} must be {n} non-negative numbers with a positive sum")
    return x / x.sum()


def adjacency(source, target, n: int, weight=None) -> np.ndarray:
    """The n × n referral matrix: A[u, v] is the weight of the edges from u to v (1 each when unweighted).

    🗣️ Plain: a grid with one row and one column per clinician; a 1 in row u, column v records that u refers patients to
    v. Reading down a column counts who refers to v; reading along a row counts whom u refers to.
    💻 Developer: A = zeros((n, n)); np.add.at(A, (source, target), weight or 1), so a repeated edge adds. O(m) time for
    m edges, O(n²) memory (dense; a sparse matrix would take O(n + m)).
    🔬 Technical: A_uv = Σ_{edges e: u → v} w_e, w_e = 1 when unweighted; in-degree = Aᵀ1, out-degree = A1. Self-loops
    are kept as given.

    Hand-derived: Page et al.'s Figure 3 (A → B, A → C, B → C, C → A) as edges 0 → 1, 0 → 2, 1 → 2, 2 → 0, n = 3 →
    [[0, 1, 1], [0, 0, 1], [1, 0, 0]]; in-degrees [1, 1, 2], out-degrees [2, 1, 1].
    """
    s, t = np.asarray(source, int), np.asarray(target, int)
    if s.shape != t.shape or (s.size and (min(s.min(), t.min()) < 0 or max(s.max(), t.max()) >= n)):
        raise ValueError("source and target must be equal-length arrays of unit indices in 0..n-1")
    A = np.zeros((n, n))
    np.add.at(A, (s, t), 1.0 if weight is None else np.asarray(weight, float))
    return A


def walk_matrix(A, teleport=None) -> np.ndarray:
    """The random walker's step matrix S: from unit u, each of u's referrals in proportion to its weight; from a unit
    that refers no one (dangling), a unit drawn from the restart distribution.

    🗣️ Plain: where a patient goes next if they leave a unit along one of its referrals, each referral equally likely.
    A unit that refers no one would trap the patient, so from there the patient starts again at a unit picked from the
    restart list (by default, any unit equally likely).
    💻 Developer: out = A.sum(1); S[u] = A[u] / out[u] when out[u] > 0, else S[u] = v (uniform unless `teleport` is given).
    O(n²) time and memory.
    🔬 Technical: S_uv = A_uv / Σ_w A_uw when u has out-links, else S_uv = v_v (the dangling fix: S = D⁻¹A + a vᵀ with a
    the dangling indicator; Langville and Meyer 2006). S is row-stochastic, S1 = 1, so its eigenvalue of largest modulus
    is 1, and every eigenvalue satisfies |λ| ≤ 1.

    Hand-derived: Figure 3's matrix [[0, 1, 1], [0, 0, 1], [1, 0, 0]] → [[0, 0.5, 0.5], [0, 0, 1], [1, 0, 0]]; add a
    fourth unit that B also refers to and that refers no one → B's row [0, 0, 0.5, 0.5], the fourth row [0.25] × 4.
    """
    A = np.asarray(A, float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or (A < 0).any():
        raise ValueError("A must be a square matrix of non-negative weights")
    n = len(A)
    v, out = _prob(teleport, n, "teleport"), A.sum(1)
    return np.where(out[:, None] > 0, A / np.where(out > 0, out, 1.0)[:, None], v[None, :])


def pagerank(A, d: float = 0.85, teleport=None, tol: float = 1e-10, max_iter: int = 1000, start=None) -> dict:
    """PageRank by power iteration: the share of steps a random walker spends at each unit when, at every step, it
    follows a referral with chance d and otherwise restarts at a unit drawn from the restart distribution.

    🗣️ Plain: follow one patient from unit to unit. At each step, with chance d (the damping factor, 0.85 by default)
    they are referred on along one of the current unit's referrals, picked at random; otherwise their journey ends and a
    new patient starts at a unit picked at random. Over a very long run, a unit's PageRank is the share of all steps spent
    there. A unit ranks high when many units refer to it, or when a few high-ranked units do; a referral from a unit
    that refers to many others passes on less than one from a unit that refers to few.
    💻 Developer: v = teleport (uniform by default); S = walk_matrix(A, v); r = start (v by default);
    repeat: r_new = d·(r @ S) + (1 − d)·v; δ = |r_new − r|.sum(); r = r_new; until δ < tol or max_iter.
    Returns {"scores": r, "iterations": k, "deltas": δ per iteration, "converged": bool}. O(k·n²) time dense (O(k·m)
    with a sparse A), O(n²) memory.
    🔬 Technical: r = d Sᵀr + (1 − d)v with ‖r‖₁ = 1. Page et al. (1998, eq. 1) write R′ = c(SᵀR′ + E), ‖R′‖₁ = 1;
    summing over units (dangling units removed, as the paper does) gives c = 1/(1 + ‖E‖₁), so d = c and v = E/‖E‖₁:
    their ‖E‖₁ = 0.15 is d = 1/1.15 ≈ 0.870, not 0.85 (0.85, the default here, is networkx's). For 0 ≤ d < 1 the map
    is an L1 contraction with constant d, since ‖Sᵀx‖₁ ≤ ‖x‖₁ for row-stochastic S: the fixed point is unique, the
    iteration reaches it from any probability start, ‖r_k − r‖₁ ≤ dᵏ‖r_0 − r‖₁, and δ_{k+1} ≤ d·δ_k. The eigenvalues
    of G = dS + (1 − d)1vᵀ are 1, dλ₂(S), …, dλ_n(S) (Haveliwala and Kamvar 2003), so once the other terms have died
    away δ_k shrinks by d|λ₂(S)| per step (on average over steps when λ₂ is complex), where λ₂ is S's eigenvalue second
    in modulus, repeats counted, and the start has a component along its eigenvector. With d = 1 there is no
    contraction: the iteration converges from every start if and only if every closed class of S (units that all reach
    one another and that the walk never leaves) is aperiodic, and to a limit that does not depend on the start if and
    only if there is just one closed class; S irreducible and aperiodic is the case where that class holds every unit.

    Hand-derived: Figure 3 (A → B, A → C, B → C, C → A), d = 1, start (1/3, 1/3, 1/3): one step gives (1/3, 1/6, 1/2);
    the limit is (0.4, 0.2, 0.4), Page et al.'s figure. d = 0.85 solves r_A = 0.05 + 0.85 r_C, r_B = 0.05 + 0.425 r_A,
    r_C = 0.05 + 0.85(0.5 r_A + r_B) → (0.3878, 0.2148, 0.3974).
    """
    A = np.asarray(A, float)
    if not 0 <= d <= 1:
        raise ValueError("the damping factor d must lie in [0, 1]")
    v = _prob(teleport, len(A), "teleport")
    S = walk_matrix(A, v)
    r = v.copy() if start is None else _prob(start, len(A), "start")
    deltas = []
    for _ in range(max_iter):
        new = d * (r @ S) + (1 - d) * v
        deltas.append(float(np.abs(new - r).sum()))
        r = new
        if deltas[-1] < tol:
            break
    return {"scores": r, "iterations": len(deltas), "deltas": np.array(deltas), "converged": bool(deltas[-1] < tol)}


def hits(A, tol: float = 1e-10, max_iter: int = 1000, start=None) -> dict:
    """HITS hubs and authorities by alternating power iteration: a unit's authority is the hub score of the units that
    refer to it, and its hub score is the authority of the units it refers to, each rescaled to sum to 1 at every step.

    🗣️ Plain: two scores for every unit. Authority: how much a unit is referred to by good referrers. Hub: how much a unit
    refers to good receivers. Each is defined by the other, so start with every hub score equal, work out the
    authorities, then the hubs from those, and go back and forth until neither changes.
    💻 Developer: h = start (uniform by default); a = norm(Aᵀh); repeat: h_new = norm(A @ a); a_new = norm(Aᵀ @ h_new);
    δ = |a_new − a|.sum() + |h_new − h|.sum(); until δ < tol or max_iter (norm divides by the sum). Returns {"hub",
    "authority", "iterations", "deltas", "converged"}. O(k·n²) time dense (O(k·m) sparse), O(n²) memory.
    🔬 Technical: a ∝ AᵀA a and h ∝ AAᵀh (Kleinberg 1999): the leading eigenvectors of the co-citation matrix AᵀA and
    the coupling matrix AAᵀ, which share their non-zero eigenvalues. The iteration converges to them when
    λ₁(AᵀA) > λ₂(AᵀA) and the start has a component along the leading eigenvector, which any positive start has (that
    eigenvector can be taken non-negative), at rate λ₂/λ₁ per round. When λ₁ is repeated the limit depends on the
    start (Farahat et al. 2006). AᵀA is block-diagonal over the connected pieces of the co-citation graph, so when one
    block holds the largest eigenvalue, the authority of every unit outside it tends to 0, whatever its in-degree: it
    shrinks each round by the ratio of its own block's largest eigenvalue to λ₁.

    Hand-derived: Figure 3 (A → B, A → C, B → C, C → A), start h = (1/3, 1/3, 1/3): a = (0.25, 0.25, 0.5), then
    h = (0.5, 0.3333, 0.1667). AᵀA = [[1, 0, 0], [0, 1, 1], [0, 1, 2]]: blocks {A} (eigenvalue 1) and {B, C}
    (eigenvalues 2.618 and 0.382), so authority → (0, 0.382, 0.618) and hub → (0.618, 0.382, 0), the golden-ratio split
    1 : 1.618: A gets no authority although C refers to it.
    """
    A = np.asarray(A, float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or (A < 0).any() or A.sum() <= 0:
        raise ValueError("A must be a square matrix of non-negative weights with at least one edge")

    def norm(x):
        if x.sum() <= 0:
            raise ValueError("the start reaches no edge: give every unit with out-links a positive hub score")
        return x / x.sum()

    h = _prob(start, len(A), "start")
    a = norm(A.T @ h)
    deltas = []
    for _ in range(max_iter):
        h_new = norm(A @ a)
        a_new = norm(A.T @ h_new)
        deltas.append(float(np.abs(a_new - a).sum() + np.abs(h_new - h).sum()))
        a, h = a_new, h_new
        if deltas[-1] < tol:
            break
    return {"hub": h, "authority": a, "iterations": len(deltas), "deltas": np.array(deltas),
            "converged": bool(deltas[-1] < tol)}
