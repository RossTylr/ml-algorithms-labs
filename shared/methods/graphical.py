"""shared.methods.graphical — networks of variables that influence one another, and the messages that work out the chance of
each (module 24, Probabilistic Graphical Models, 24.01.01): which pairs a drawing says are unrelated, which variables must
share a table, tables learnt by counting, and sum-product (belief propagation) beside the brute-force answer.

Conventions. A directed network is `parents`, a dict from each variable to a tuple of its parents. A factor is (scope, table):
a tuple of variable names and an array with one axis per name, in that order; states are 0, 1, 2 … A network's factors are its
conditional probability tables, with scope (*parents, child). An undirected model (Markov random field) is any list of
factors with no negative entry. A grid is a (patches, rows, columns) array of log-odds for label 1, judged pixel by pixel, plus
one `coupling` J: neighbours above, below, left and right that carry the same label multiply the score by e^J. Logs are natural."""
from __future__ import annotations

from itertools import combinations

import numpy as np

__all__ = ["d_separated", "cliques", "fit_tables", "joint_table", "sum_product", "gaussian_log_odds",
           "grid_sum_product", "grid_exact"]


# ── reading a drawing ───────────────────────────────────────────────────────────────────────────────────────────────
def _link(scopes) -> dict:
    """Who is joined to whom, when every pair of variables sharing a scope is joined."""
    near = {}
    for s in scopes:
        for v in s:
            near.setdefault(v, set()).update(set(s) - {v})
    return near


def d_separated(parents: dict, a, b, given=()) -> bool:
    """Does the drawing say that, once `given` is known, a tells us nothing more about b?

    🗣️ Plain: treat the arrows as pipes and ask whether news can flow from a to b. Knowing a variable in the middle of a chain, or
    a shared cause, shuts the pipe. Knowing a shared result does the opposite: it opens a pipe between its two causes.
    💻 Developer: keep a, b, given and all their ancestors; join parents that share a child; drop the arrowheads; delete `given`;
    True if no path is left from a to b. O(V + Σ parents²) time. `a`, `b` are names, `given` a tuple of names.
    🔬 Technical: a ⟂_G b | Z iff Z separates a from b in the moral graph of the smallest ancestral set containing {a, b} ∪ Z
    (Lauritzen et al. 1990), which is equivalent to Pearl's path rule. If the joint distribution factorises over G then d-separation
    implies conditional independence. The converse needs faithfulness; without it an open path may carry no dependence.

    Hand-derived: age → test ← disease: separated with nothing known, not separated once the test is known.
    """
    keep, todo = set(), [a, b, *given]
    if a in given or b in given or a == b:
        raise ValueError("a and b must differ, and neither may be in given")
    while todo:
        v = todo.pop()
        if v not in keep:
            keep.add(v)
            todo += list(parents.get(v, ()))
    near, known = _link([(*parents.get(v, ()), v) for v in keep]), set(given)
    seen, todo = {a}, [a]
    while todo:
        for w in near[todo.pop()] - seen - known:
            seen.add(w)
            todo.append(w)
    return b not in seen


def cliques(scopes, order=None) -> list[tuple]:
    """The groups of variables that must share one table if the answer is to be exact.

    🗣️ Plain: remove the variables one at a time. Whoever is still joined to the one leaving must agree among themselves from
    then on, so they are joined too. Each leaver with its neighbours is a group; the biggest group sets the size of the work.
    💻 Developer: pass the factor scopes ((*parents, child) for a directed network, so parents of one child are joined). Eliminates in
    `order`, or greedily by fewest new links (min-fill, ties by first seen); returns the maximal cliques, each in first-seen order.
    Greedy order costs O(V²·w²), w the largest neighbourhood. A table over c two-state variables has 2^c entries.
    🔬 Technical: the cliques of the chordal graph made by elimination from the moral graph; they can be joined into a junction
    tree on which sum-product is exact at cost O(V·k^ω), ω the largest clique and k the states. The smallest ω over all orders is the
    treewidth plus one and is NP-hard to find; min-fill gives an upper bound. An L × L grid has treewidth L, reached row by row.

    Hand-derived: a square of four pixels, joined in a ring: one diagonal is added, giving two cliques of three.
    """
    near = _link(scopes)
    rank = {v: i for i, v in enumerate(near)}
    todo, left, found = list(order) if order is not None else None, dict.fromkeys(near), []
    if todo is not None and sorted(map(rank.get, todo)) != list(range(len(near))):
        raise ValueError("order must name every variable once")
    missing = lambda v: sum(q not in near[p] for p, q in combinations(near[v], 2))
    for step in range(len(near)):
        v = todo[step] if todo is not None else min(left, key=missing)
        group = near[v] | {v}
        if not any(group <= g for g in found):
            found.append(group)
        for p in near[v]:
            near[p] |= near[v]
            near[p] -= {p, v}
        near[v] = set()
        del left[v]
    return [tuple(sorted(g, key=rank.get)) for g in found]


# ── tables ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def fit_tables(data, parents: dict, levels=2, pseudo: float = 1.0) -> list:
    """One probability table per variable, learnt by counting past patients.

    🗣️ Plain: to fill in "how often is this test high in people with the disease?", find the people with the disease and count.
    Add a few imaginary patients to every box first, so that a box nobody has fallen into yet does not say "never".
    💻 Developer: data[v] is an integer array per variable; levels is one number or a dict per variable. Returns [(scope, table)] with
    scope (*parents, child) and table rows summing to 1 over the last axis. O(n·V) time; a table has Π levels entries.
    🔬 Technical: θ_{x|u} = (n_{ux} + α)/(n_u + αk), the posterior mean under independent symmetric Dirichlet(α) priors, one for
    each parent state u; k is the child's number of states. Given complete data the likelihood splits by variable and parent state.

    Hand-derived: 3 of 4 ill patients test high and 1 of 8 well ones; one imaginary patient in each box gives 4/6 and 2/10.
    """
    size, out = (lambda v: levels[v] if isinstance(levels, dict) else levels), []
    for v, up in parents.items():
        scope = (*up, v)
        shape = tuple(size(s) for s in scope)
        cell = np.ravel_multi_index([np.asarray(data[s], int) for s in scope], shape)
        n = np.bincount(cell, minlength=int(np.prod(shape))).reshape(shape) + float(pseudo)
        out.append((scope, n / n.sum(-1, keepdims=True)))
    return out


def joint_table(factors, names) -> np.ndarray:
    """The chance of every combination of everything: the brute-force answer that messages are checked against.

    🗣️ Plain: list every possible patient, work out how likely each is, and look up whatever you want to know.
    💻 Developer: multiplies all tables, broadcast to one axis per name in `names`, and divides by the total. O(F·k^V) time and
    O(k^V) memory, so it stops being possible at about 25 two-state variables. Condition by indexing, then renormalise.
    🔬 Technical: p(x) = Z^{-1} Π_a ψ_a(x_a) with Z = Σ_x Π_a ψ_a(x_a); Z = 1 when the factors are a directed network's tables.

    Hand-derived: two pixels that agree with weight 3 and differ with weight 1: 3/8, 1/8, 1/8, 3/8.
    """
    at, out = {v: i for i, v in enumerate(names)}, 1.0
    for scope, table in factors:
        table = np.asarray(table, float)
        turn = np.argsort([at[v] for v in scope])
        shape = [1] * len(at)
        for v, k in zip(scope, table.shape):
            shape[at[v]] = k
        out = out * table.transpose(turn).reshape(shape)
    return out / out.sum()


# ── messages ────────────────────────────────────────────────────────────────────────────────────────────────────────
def sum_product(factors, evidence=None, sweeps: int = 100, tol: float = 1e-10, damping: float = 0.0) -> dict:
    """The chance of every state of every variable, worked out by passing messages between neighbours (belief propagation).

    🗣️ Plain: nobody sees the whole picture. Each table tells each of its variables "from what I have heard from the others, here
    is how likely each of your states is", and each variable passes on the product of what its other tables said. When nothing
    new is being said, each variable multiplies all it has heard.
    💻 Developer: slices the tables at `evidence` {name: state}, then updates every message at once until the largest change is under
    `tol` or `sweeps` run out. Returns marginals {name: array}, messages {(factor number, name): array, adding to 1}, sweeps and
    settled. One sweep costs O(Σ_a |a|·k^|a|) over tables a; memory O(Σ_a |a|·k). `damping` keeps that share of the old message.
    🔬 Technical: m_{v→a}(x_v) ∝ Π_{c∋v, c≠a} m_{c→v}(x_v) and m_{a→v}(x_v) ∝ Σ_{x_a∖v} ψ_a(x_a) Π_{w∈a, w≠v} m_{w→a}(x_w);
    b_v ∝ Π_{a∋v} m_{a→v}. On a tree-shaped factor graph, without damping, this is exact after as many sweeps as the longest path has
    tables. With loops, fixed points are stationary points of the Bethe free energy (Yedidia et al. 2005); they need not be unique, exact or reached.

    Hand-derived: disease in 1 of 10, test high in 8 of 10 ill and 2 of 10 well: after a high result, 0.08/(0.08 + 0.18) = 4/13.
    """
    evidence, cut = dict(evidence or {}), []
    sizes = {v: k for s, t in factors for v, k in zip(s, np.shape(t))}
    for scope, table in factors:
        cut.append((tuple(v for v in scope if v not in evidence),
                    np.asarray(table, float)[tuple(evidence.get(v, slice(None)) for v in scope)]))
    up = {(a, v): np.full(sizes[v], 1 / sizes[v]) for a, (s, _) in enumerate(cut) for v in s}      # table → variable
    at = {v: [a for a, (s, _) in enumerate(cut) if v in s] for v in sizes if v not in evidence}

    def norm(m):
        if not m.sum() > 0:
            raise ValueError("these observations are impossible under the tables")
        return m / m.sum()

    def heard(v, but=None):
        m = np.ones(sizes[v])
        for a in at[v]:
            if a != but:
                m = m * up[a, v]
        return norm(m)

    done, settled = 0, not up
    while done < sweeps and not settled:
        down = {(v, a): heard(v, a) for a, v in up}
        new = {}
        for a, (scope, table) in enumerate(cut):
            for i, v in enumerate(scope):
                m = table
                for j, w in enumerate(scope):
                    if w != v:
                        m = m * down[w, a].reshape([-1 if k == j else 1 for k in range(len(scope))])
                m = norm(m.sum(tuple(k for k in range(len(scope)) if k != i)))
                new[a, v] = (1 - damping) * m + damping * up[a, v]
        settled = max(np.abs(new[k] - up[k]).max() for k in up) < tol
        up, done = new, done + 1
    out = {v: np.eye(k)[evidence[v]] if v in evidence else heard(v) for v, k in sizes.items()}
    return {"marginals": out, "messages": up, "sweeps": done, "settled": bool(settled)}


def gaussian_log_odds(past, new, parents: dict, cause) -> dict:
    """What each exact reading says about one yes/no cause, when readings are bell-shaped around what their parents predict.

    🗣️ Plain: instead of asking "is the test high?", ask "how much better does this exact reading fit an ill person than a well one?"
    A test that only repeats another one is judged by how far it strays from that other one, which is the same for both.
    💻 Developer: least squares of each reading on its parents, one SD per reading; returns {reading: log-odds message into `cause`
    for each new patient} plus "prior". Add them up for the total log-odds. Every parent must be observed. O(n·p²) for each reading.
    🔬 Technical: linear Gaussian network given a binary cause D: x_v | u ~ N(β_vᵀu, σ_v²), σ² by maximum likelihood. The
    message is [(x − μ_0)² − (x − μ_1)²]/(2σ²), zero for any v without D among its parents, so d-separated readings drop out.
    Parents without D need no term, for their density does not depend on D.

    Hand-derived: well patients at −1 and 1, ill ones at 1 and 3 (SD 1 each): a new reading of 2 gives ((2 − 0)² − (2 − 2)²)/2 = 2.
    """
    d = np.asarray(past[cause], float)
    out = {"prior": np.full(len(new[next(iter(parents))]), np.log(d.mean() / (1 - d.mean())))}
    for v, up in parents.items():
        if cause not in up:
            continue
        rest, y = [u for u in up if u != cause], np.asarray(past[v], float)
        A = np.column_stack([np.ones(len(d)), d, *(np.asarray(past[u], float) for u in rest)])
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
        low = beta[0] + sum(b * np.asarray(new[u], float) for b, u in zip(beta[2:], rest))
        x = np.asarray(new[v], float)
        out[v] = ((x - low) ** 2 - (x - low - beta[1]) ** 2) / (2 * np.mean((y - A @ beta) ** 2))
    return out


# ── pixels on a grid ────────────────────────────────────────────────────────────────────────────────────────────────
def grid_sum_product(logodds, coupling: float, sweeps: int = 1000, tol: float = 1e-6, damping: float = 0.5) -> dict:
    """sum_product for two-state pixels on a grid, many patches at once.

    🗣️ Plain: every pixel starts with its own opinion and keeps telling its four neighbours what it thinks, leaving out what that
    neighbour told it. On a grid, though, news can travel round a square and come back, sounding like a second opinion.
    💻 Developer: logodds is (patches, rows, cols) or one (rows, cols) patch; messages are kept as log-odds in four arrays. Returns p
    (chance of label 1), sweeps (per patch) and settled (per patch: largest change in a message, as a log-odds, under tol).
    O(sweeps·patches·pixels) time, O(patches·pixels) memory. A patch that has settled is left alone.
    🔬 Technical: with pair potential e^{J·1[x_i = x_j]} the message from i to j is the log-odds
    log((e^{J+h} + 1)/(e^{J} + e^{h})) = 2·atanh(tanh(J/2)·tanh(h/2)), h = θ_i + Σ_{k∈N(i)∖j} m_{k→i}, and p_i = σ(θ_i + Σ_k m_{k→i}).
    The start is m = 0. With loops, several fixed points can exist when J is large; the start and the damping then pick one.

    Hand-derived: two pixels with log-odds ln 3 and 0, e^J = 3: the second hears log((9 + 1)/(3 + 3)) = ln(5/3), so its chance is 5/8.
    """
    h0 = np.asarray(logodds, float)
    one, h0 = h0.ndim == 2, h0[None] if h0.ndim == 2 else h0
    t, n = np.tanh(coupling / 2), len(h0)
    msg = np.zeros((n, 4, *h0.shape[1:]))                       # heard from above, below, left, right
    steps, settled, live = np.zeros(n, int), np.zeros(n, bool), np.arange(n)
    push = lambda h: 2 * np.arctanh(np.clip(t * np.tanh(h / 2), -1 + 1e-15, 1 - 1e-15))
    for _ in range(sweeps):
        m = msg[live]
        total, new = h0[live] + m.sum(1), np.zeros_like(m)
        new[:, 0, 1:] = push(total - m[:, 1])[:, :-1]           # from above: that pixel leaves out what it heard from below
        new[:, 1, :-1] = push(total - m[:, 0])[:, 1:]
        new[:, 2, :, 1:] = push(total - m[:, 3])[:, :, :-1]
        new[:, 3, :, :-1] = push(total - m[:, 2])[:, :, 1:]
        new = (1 - damping) * new + damping * m
        stop = np.abs(new - m).reshape(len(live), -1).max(1) < tol
        msg[live] = new
        steps[live] += 1
        settled[live[stop]] = True
        live = live[~stop]
        if not len(live):
            break
    p = 1 / (1 + np.exp(-np.clip(h0 + msg.sum(1), -700, 700)))
    return {"p": p[0] if one else p, "sweeps": steps, "settled": settled}


def grid_exact(logodds, coupling: float) -> np.ndarray:
    """The exact chance of label 1 for every pixel on a grid, by carrying a table over one whole row at a time.

    🗣️ Plain: to be exact, keep a list of every way a whole row could be labelled, and carry it down the patch and back up. The list
    doubles with each extra column.
    💻 Developer: one (rows, cols) patch, or (patches, rows, cols). Forward and backward over rows with a 2^cols table, the vertical
    links applied one column at a time. O(rows·cols·2^cols) time and O(rows·2^cols) memory for each patch: fine up to about 16 columns.
    🔬 Technical: the forward–backward recursion with a row as the state; the 2^C × 2^C row-to-row matrix is the Kronecker power of
    [[e^J, 1], [1, e^J]], so no table larger than 2^{C+1} is needed: the clique size of `cliques` in row order.

    Hand-derived: two pixels with log-odds ln 3 and 0, e^J = 3: chances 3/4 and 5/8.
    """
    H = np.asarray(logodds, float)
    if H.ndim == 3:
        return np.stack([grid_exact(h, coupling) for h in H])
    R, C = H.shape
    S = (np.arange(2 ** C)[:, None] >> np.arange(C)[::-1]) & 1
    same = np.exp(coupling * ((S[:, 1:] == S[:, :-1]).sum(1) - (C - 1)))
    row = [w / w.max() for w in (same * np.exp(e - e.max()) for e in (S @ h for h in H))]
    e = np.exp(-coupling)

    def across(w):                                              # from one row to the next, a column at a time
        w = w.reshape((2,) * C)
        for c in range(C):
            w = w + e * np.flip(w, c)
        return w.ravel() / w.max()

    fwd, bwd = [row[0]], [np.ones(2 ** C)]
    for r in range(1, R):
        fwd.append(row[r] * across(fwd[-1]))
        bwd.append(across(row[R - r] * bwd[-1]))
    out = np.empty((R, C))
    for r in range(R):
        w = fwd[r] * bwd[R - 1 - r]
        out[r] = w @ S / w.sum()
    return out
