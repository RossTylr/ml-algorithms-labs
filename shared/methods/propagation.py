"""shared.methods.propagation — graph-based semi-supervised learning (module 14, Graph-Based): labels flow from the few
adjudicated patients to the rest along a similarity graph. The harmonic function (Zhu, Ghahramani and Lafferty 2003)
holds each adjudicated patient at their label (hard clamping); label spreading (Zhou et al. 2004) lets the graph move
them too (soft clamping). Around them: the iteration that reaches the harmonic function, the labelled-only vote it is
compared with, class mass normalisation, the average label entropy used to choose the graph, and a doubt score for
adjudications.

A graph is a symmetric n × n weight table W with a zero diagonal (build it with shared.methods.spectral:
gaussian_affinity, knn_graph). Labels y are 0/1 for adjudicated patients and −1 for the rest. Every function holds
dense n × n tables: O(n²) memory, and a dense solve, O(n³) time.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components

__all__ = ["harmonic", "propagate", "spread", "labelled_vote", "class_mass_normalise", "label_entropy", "label_doubt"]


def _split(W, y):
    W, y = np.asarray(W, float), np.asarray(y).astype(int)
    return W, y, np.flatnonzero(y >= 0), np.flatnonzero(y < 0)


def _reached(W, y) -> np.ndarray:
    """True for every patient in a connected piece of the graph that holds at least one adjudicated patient."""
    _, comp = connected_components(W > 0, directed=False)
    return np.isin(comp, np.unique(comp[y >= 0]))


def harmonic(W, y, epsilon: float = 0.0) -> np.ndarray:
    """The harmonic function: each unadjudicated patient's value is the weighted average of their neighbours' values,
    and each adjudicated patient is held at their label. Returns f for every patient (NaN where unreachable).

    🗣️ Plain: picture a walker who starts at a patient with no diagnosis and steps to a neighbour at random, more often
    to a closer one, until they reach a patient a consultant has diagnosed. f is the chance that the first diagnosed
    patient they reach has the condition. A patient with no chain of links to any diagnosed patient gets no value.
    💻 Developer: P = W / W.sum(1); P̃ = ε/n + (1 − ε)·P; f_l = y_l; f_u = solve(I − P̃_uu, P̃_ul @ f_l). With ε = 0
    this is solve(D_uu − W_uu, W_ul @ f_l), the combinatorial Laplacian's form. One dense solve, O(u³) time, O(n²)
    memory. Patients in a piece of the graph with no adjudicated patient get NaN (ε = 0 only).
    🔬 Technical: f minimises E(f) = ½ Σ_ij w_ij (f_i − f_j)² subject to f_L = y_L (Zhu, Ghahramani and Lafferty 2003,
    eqs 2–5): Δf = 0 on U, so f_u = (D_uu − W_uu)⁻¹W_ul f_l = (I − P_uu)⁻¹P_ul f_l, unique when every connected piece
    holds a labelled node (then I − P_uu is invertible). By the maximum principle 0 ≤ f ≤ 1 on U. f_i is the
    probability that the random walk with transitions P, started at i and absorbed at L, is absorbed at a node labelled 1.
    ε > 0 is the paper's smoothing (§6): P̃ = εU + (1 − ε)P, U_ij = 1/n, a jump to any patient at each step.

    Hand-derived: path 0–1–2–3 with weights 2, 1, 1, y = [1, −1, −1, 0]: f₁ = (2·1 + f₂)/3, f₂ = (f₁ + 0)/2, so
    f = [1, 0.8, 0.4, 0]. Triangle w₀₂ = 3, w₁₂ = 1, w₀₁ = 1, y = [1, 0, −1]: f₂ = 3/4; with ε = 0.3, P̃₂₀ = 0.1 +
    0.7·3/4 = 0.625 and P̃₂₂ = 0.1, so f₂ = 0.625/0.9 = 0.694444.
    """
    W, y, L, U = _split(W, y)
    n, f = len(y), y.astype(float)
    if epsilon == 0:
        ok = _reached(W, y)
        f[U[~ok[U]]] = np.nan
        U = U[ok[U]]
        d = W.sum(1)
        f[U] = np.linalg.solve(np.diag(d[U]) - W[np.ix_(U, U)], W[np.ix_(U, L)] @ y[L])
        return f
    d = W.sum(1)
    P = np.where(d[:, None] > 0, W / np.where(d > 0, d, 1)[:, None], 1.0 / n)   # an isolated row jumps anywhere
    Pt = epsilon / n + (1 - epsilon) * P
    f[U] = np.linalg.solve(np.eye(len(U)) - Pt[np.ix_(U, U)], Pt[np.ix_(U, L)] @ y[L])
    return f


def propagate(W, y, tol: float = 1e-10, max_iter: int = 100_000) -> dict:
    """Label propagation as an iteration (Zhu and Ghahramani 2002): every unadjudicated patient takes the weighted
    average of their neighbours' current values, the adjudicated are reset to their labels, and this repeats.

    🗣️ Plain: start everyone without a diagnosis at 0. In each round, every one of them looks at their neighbours and
    takes the average of the neighbours' numbers, closer neighbours counting more; the diagnosed keep their 1 or 0.
    The numbers settle, and where they settle is the harmonic function.
    💻 Developer: f = y with 0 on U; repeat: f_new = P @ f (P = W / W.sum(1)); f_new[L] = y[L]; stop when
    max|f_new − f| < tol. O(n²) per sweep with dense W (O(edges) if sparse). Returns {"f", "iterations",
    "changes" (the largest change at each sweep)}. Unreachable patients stay at 0, unlike harmonic's NaN.
    🔬 Technical: Jacobi iteration f_u ← P_uu f_u + P_ul f_l, which converges to (I − P_uu)⁻¹P_ul f_l from any start
    when the spectral radius ρ(P_uu) < 1 (every connected piece holds a labelled node); the error shrinks by about
    ρ(P_uu) per sweep.

    Hand-derived: path 0–1–2–3 with weights 2, 1, 1, y = [1, −1, −1, 0], start f_u = 0: sweep 1 gives f = [1, 2/3, 0,
    0], sweep 2 [1, 2/3, 1/3, 0]; the limit is [1, 0.8, 0.4, 0].
    """
    W, y, L, U = _split(W, y)
    d = W.sum(1)
    P = W / np.where(d > 0, d, 1)[:, None]
    f, changes = np.where(y >= 0, y, 0).astype(float), []
    for _ in range(max_iter):
        new = P @ f
        new[L] = y[L]
        changes.append(float(np.abs(new - f).max()))
        f = new
        if changes[-1] < tol:
            break
    return {"f": f, "iterations": len(changes), "changes": np.array(changes)}


def spread(W, y, alpha: float, kind: str = "symmetric") -> dict:
    """Label spreading (Zhou et al. 2004): every patient, adjudicated or not, mixes what their neighbours say (weight α)
    with their own starting label (weight 1 − α), so the graph can move an adjudicated patient's value too.

    🗣️ Plain: the same averaging as label propagation, but the diagnosed patients are no longer held fixed: each is
    pulled back towards their own diagnosis with a strength set by α (alpha). At α near 1 the neighbours nearly
    decide; at a small α a patient's own label dominates. *Hard clamping* holds the diagnosed at their label;
    this is *soft clamping*.
    💻 Developer: Y = one-hot(y) with zero rows for unadjudicated (n × 2); S = D^(−1/2) W D^(−1/2) ("symmetric",
    Zhou's) or D⁻¹W ("random_walk", propagation's own normalisation); F = (1 − α)·solve(I − αS, Y); score =
    F[:, 1] / F.sum(1). One dense n × n solve, O(n³). Returns {"F", "score"}; score is NaN where F's row is 0.
    🔬 Technical: F* = (1 − α)(I − αS)⁻¹Y is the limit of F ← αSF + (1 − α)Y for 0 < α < 1 (ρ(αS) < 1), and with S
    symmetric the minimiser of ½Σ_ij w_ij‖F_i/√d_i − F_j/√d_j‖² + μΣ_i‖F_i − Y_i‖², α = 1/(1 + μ). Zhou's rule
    labels argmax_c F_ic, which is score > ½. As α → 0, F/(1 − α) → Y; as α → 1, every row's score tends to one common
    value, and patients are separated only by the next term. The random-walk form changes clamping alone, keeping propagation's P.

    Hand-derived: path 0–1–2 with weights 1, 1, y = [1, −1, 0], α = 0.5, symmetric: with a = α/√2, the class-1
    column solves F₀ = 0.5 + aF₁, F₁ = a(F₀ + F₂), F₂ = aF₁, so F₀ = 0.583333, F₁ = 0.235702, F₂ = 0.083333; by
    symmetry the class-0 column is reversed, and score = [0.875, 0.5, 0.125]. Random walk: F₁ = 0.166667.
    """
    W, y, L, U = _split(W, y)
    d = W.sum(1)
    if kind == "symmetric":
        r = np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1)), 0.0)
        S = r[:, None] * W * r[None, :]
    elif kind == "random_walk":
        S = W / np.where(d > 0, d, 1)[:, None]
    else:
        raise ValueError("kind must be 'symmetric' or 'random_walk'")
    Y = np.zeros((len(y), 2))
    Y[L, y[L]] = 1.0
    F = (1 - alpha) * np.linalg.solve(np.eye(len(y)) - alpha * S, Y)
    tot = F.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where(tot > 0, F[:, 1] / tot, np.nan)
    return {"F": F, "score": score}


def labelled_vote(W, y) -> np.ndarray:
    """The labelled-only vote (the paper's 'RBF' baseline): each patient's weighted share with the condition among the
    adjudicated patients alone, with the same weights; the unadjudicated play no part.

    🗣️ Plain: ask only the diagnosed patients, each with a say that grows with closeness, and take the share who have
    the condition. Nothing flows through the undiagnosed, so it is the yardstick for what they add.
    💻 Developer: (W[:, L] @ y[L]) / W[:, L].sum(1); NaN where a patient has no weight to any adjudicated patient.
    O(n·l) time.
    🔬 Technical: the Nadaraya–Watson estimate of P(y = 1 | x) from L alone with kernel w; Zhu et al. classify 1 iff
    W_ul f_l > W_ul(1 − f_l), i.e. vote > ½. It is one step of propagation from L with no passage through U.

    Hand-derived: path 0–1–2–3 with weights 2, 1, 1, y = [1, −1, −1, 0]: patient 1's only adjudicated neighbour is 0
    (label 1), so 1; patient 2's is 3 (label 0), so 0; patients 0 and 3 have no adjudicated neighbour, so NaN:
    [NaN, 1, 0, NaN].
    """
    W, y, L, _ = _split(W, y)
    tot = W[:, L].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, (W[:, L] @ y[L]) / tot, np.nan)


def class_mass_normalise(f, q: float) -> dict:
    """Class mass normalisation (Zhu et al. 2003, §4): scale the two classes' total mass to the expected share q with
    the condition, then label each patient by the larger scaled mass. Returns {"label", "cut"}.

    🗣️ Plain: the harmonic values are added up for the condition and, separately, one minus them for no condition;
    each patient's two numbers are divided by those totals and weighted by how common the condition is expected to
    be (q), and the bigger one wins. It works out as a single cut-off on f, moved from ½.
    💻 Developer: a = q / Σf; b = (1 − q) / Σ(1 − f); label = a·f > b·(1 − f), the same as f > cut = b / (a + b).
    O(n).
    🔬 Technical: eq. 9: q·f_i / Σ_j f_j > (1 − q)(1 − f_i) / Σ_j (1 − f_j). Monotone in f_i, so it leaves every ranking
    (AUC) unchanged and moves only the cut. cut = (1 − q)S₁ / (qS₀ + (1 − q)S₁), S₁ = Σf, S₀ = Σ(1 − f): when the
    mean of f equals q, the cut is exactly ½. It matches masses, not counts: the share labelled 1 need not be q.

    Hand-derived: f = [0.1, 0.2, 0.3, 0.6], q = 0.4: S₁ = 1.2, S₀ = 2.8, cut = 0.72/(1.12 + 0.72) = 0.391304, label
    [0, 0, 0, 1]. With q = mean f = 0.3: cut = 0.5.
    """
    f = np.asarray(f, float)
    s1, s0 = f.sum(), (1 - f).sum()
    a, b = q / s1, (1 - q) / s0
    return {"label": (a * f > b * (1 - f)).astype(int), "cut": float(b / (a + b))}


def label_entropy(f) -> float:
    """Average label entropy, in bits (Zhu et al. 2003, eq. 11): how unsure the values are, on average; 0 when every
    value is 0 or 1, 1 when every value is ½.

    🗣️ Plain: a score of how undecided the method is across the undiagnosed patients. The paper chooses the graph's
    width by making this as small as possible, on the idea that a good graph gives confident answers.
    💻 Developer: mean(−f·log₂f − (1 − f)·log₂(1 − f)), with 0·log 0 = 0. O(n).
    🔬 Technical: H(f) = (1/u) Σ_{i∈U} H_i(f_i), H_i the binary entropy. It is minimised (0) by any hard labelling;
    as σ → 0 the harmonic f tends to the nearest labelled patient's label, so H → 0 there whatever the classes
    (the paper's 'nuisance minimum', which its smoothing ε is meant to remove).

    Hand-derived: f = [0.5, 0.5] gives 1; f = [0, 1, 0.5] gives 1/3; f = [0.25] gives 0.5 + 0.75·log₂(4/3) =
    0.811278.
    """
    f = np.asarray(f, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(np.where(f > 0, f * np.log2(f), 0.0) + np.where(f < 1, (1 - f) * np.log2(1 - f), 0.0))
    return float(h.mean())


def label_doubt(score, given) -> np.ndarray:
    """How far each adjudicated patient's own score goes against their given label, as a rank among the patients
    given the same label: 1 is the most doubtful, 0 the least.

    🗣️ Plain: among the patients a consultant called positive, line them up by score; the lowest scored is the one the
    graph most disagrees with. Among those called negative, the highest scored is. Each gets a place from 0 to 1.
    💻 Developer: for each given label c: r = midranks of score within the group, scaled to 0–1 by (r − 1)/(m − 1)
    (½ for a group of one); doubt = r for c = 0 and 1 − r for c = 1. O(n log n).
    🔬 Technical: a within-label percentile rank, so the two groups' different score levels cannot make one whole
    group look doubtful. Ties share their midrank, so a hard-clamped score (equal within each group) gives every
    patient ½: hard clamping can doubt no adjudication.

    Hand-derived: score = [0.9, 0.2, 0.6, 0.1, 0.4], given = [1, 1, 1, 0, 0]: given 1 ranks 0.9, 0.2, 0.6 as 1, 0,
    ½, so doubt 0, 1, ½; given 0 ranks 0.1, 0.4 as 0, 1, so doubt 0, 1: [0, 1, 0.5, 0, 1].
    """
    s, g = np.asarray(score, float), np.asarray(given).astype(int)
    out = np.empty(len(s))
    for c in (0, 1):
        m = np.flatnonzero(g == c)
        if not len(m):
            continue
        _, inv, cnt = np.unique(s[m], return_inverse=True, return_counts=True)
        r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
        p = (r - 1) / (len(m) - 1) if len(m) > 1 else np.full(len(m), 0.5)
        out[m] = p if c == 0 else 1 - p
    return out
