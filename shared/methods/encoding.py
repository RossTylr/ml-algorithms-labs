"""shared.methods.encoding — categorical encoding from scratch (module 03, Categorical Encoding, 01): one-hot indicator
columns, integer (ordinal) codes, frequency encoding (each level's share of the patients), and target encoding (each
level's outcome rate, optionally shrunk towards the overall rate), fitted on one set of patients and applied to another,
in-sample, leave-one-out, out-of-fold or ordered (CatBoost's ordered target statistic: each patient encoded from
the patients before them in a random order).

A categorical column is any 1-D array of labels (strings or integers). A level is one distinct label. Every encoder is
fitted on the labels (and, for target encoding, the 0/1 outcomes) of the patients passed to it, and returns a NumPy
array; a level unseen at fitting gets the encoder's stated fallback, never an error.
"""
from __future__ import annotations

import numpy as np

__all__ = ["levels", "one_hot", "ordinal_codes", "frequency_encode", "target_map", "target_encode", "loo_target_encode",
           "oof_target_encode", "ordered_target_encode", "encode_table", "level_uplift"]

RULES = ("onehot", "code", "frequency", "target", "target-insample", "target-loo")


def _lab(x) -> np.ndarray:
    return np.asarray(x).astype(str)


def levels(x) -> list[str]:
    """The distinct labels of a categorical column, sorted as text.

    🗣️ Plain: the list of different answers a question can have, in alphabetical order: for "which ward?", each ward
    once.
    💻 Developer: sorted(set(map(str, x))); O(n log n). Every encoder below uses this order unless given its own.
    🔬 Technical: the support L = {x₁, …, x_n} of the observed labels, ordered lexicographically; |L| is the column's
    cardinality.

    Hand-derived: levels(['b', 'a', 'c', 'a']) = ['a', 'b', 'c']; levels([3, 1, 3]) = ['1', '3'].
    """
    return sorted(set(_lab(x).tolist()))


def one_hot(x, lev=None, drop_first: bool = True) -> np.ndarray:
    """One 0/1 column per level: 1 where the patient has that level; the first level dropped as the reference.

    🗣️ Plain: turn "which ward?" into a row of yes/no boxes, one box per ward, with exactly one ticked. Dropping the
    first box makes that ward the reference: a patient with no box ticked is in it.
    💻 Developer: lev = lev or levels(x); M[i, j] = (x_i == lev[j]); drop column 0 if drop_first. A label not in lev
    gets a row of zeros (read as the reference level). O(n) time to fill, O(n·L) memory, L = len(lev).
    🔬 Technical: the indicator map e: L → {0, 1}^L, e(ℓ)_j = 1[ℓ = ℓ_j]. With an intercept the L columns sum to 1, so
    one is dropped for identifiability; a linear model on the rest gives each level its own shift from the reference,
    with no order or spacing imposed.

    Hand-derived: one_hot(['a', 'b', 'a', 'c']) = [[0, 0], [1, 0], [0, 0], [0, 1]]; with drop_first=False,
    [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]; one_hot(['z'], ['a', 'b']) = [[0]].
    """
    lev = list(lev) if lev is not None else levels(x)
    c = ordinal_codes(x, lev).astype(int)
    M = np.zeros((len(c), len(lev)))
    M[np.flatnonzero(c >= 0), c[c >= 0]] = 1.0
    return M[:, 1:] if drop_first else M


def ordinal_codes(x, lev=None) -> np.ndarray:
    """Each label replaced by its position in the level list (0, 1, 2, …), one integer column.

    🗣️ Plain: number the wards 0, 1, 2, … in alphabetical order and write the number. The numbers carry an order and
    spacing the wards do not have: ward 4 is not "twice" ward 2.
    💻 Developer: {ℓ: j for j, ℓ in enumerate(lev)}; unseen label → −1. O(n) with a dict lookup.
    🔬 Technical: c(ℓ_j) = j. A linear model on c fits β·j, a straight line across an arbitrary order, so it can
    represent a level effect only if the effects happen to be linear in that order; a tree splits c at thresholds and
    can isolate any single level with at most two splits.

    Hand-derived: ordinal_codes(['b', 'a', 'c']) = [1, 0, 2]; ordinal_codes(['c', 'q'], ['a', 'b', 'c']) = [2, −1].
    """
    x, lev = _lab(x), list(lev) if lev is not None else levels(x)
    idx = {str(v): j for j, v in enumerate(lev)}
    return np.array([idx.get(v, -1) for v in x], float)


def frequency_encode(x_fit, x_apply=None) -> np.ndarray:
    """Each label replaced by the share of the fitting patients who had it; a label never seen gets 0.

    🗣️ Plain: replace "which GP practice?" by "how big a share of our patients come from that practice". Two practices
    of the same size get the same number, whatever their patients are like.
    💻 Developer: counts = Counter(x_fit) / len(x_fit); return counts.get(x, 0) for x in x_apply (default x_fit). Uses
    no outcome. O(n) time, O(L) memory.
    🔬 Technical: f(ℓ) = n_ℓ / n. The map is not injective: levels with equal counts collide, so any outcome difference
    between them is lost; a model on f can only learn a function of level size.

    Hand-derived: frequency_encode(['a', 'b', 'a', 'c']) = [0.5, 0.25, 0.5, 0.25];
    frequency_encode(['a', 'b', 'a', 'c'], ['c', 'z']) = [0.25, 0].
    """
    xf = _lab(x_fit)
    u, n = np.unique(xf, return_counts=True)
    share = dict(zip(u.tolist(), (n / len(xf)).tolist()))
    xa = xf if x_apply is None else _lab(x_apply)
    return np.array([share.get(v, 0.0) for v in xa], float)


def target_map(x, y, m: float = 0.0, prior: float | None = None) -> tuple[dict, float]:
    """Each level's outcome rate among the fitting patients, shrunk towards the overall rate by m pretend patients.

    🗣️ Plain: for each GP practice, the share of its patients who stayed long. A practice with few patients gets a
    share pulled towards the hospital-wide share, as if m average patients had been added to it.
    💻 Developer: prior = mean(y) unless given; for each level, (Σ y + m·prior) / (count + m). Returns (map, prior).
    O(n) time, O(L) memory.
    🔬 Technical: t(ℓ) = (S_ℓ + m·p̄)/(n_ℓ + m), S_ℓ = Σ_{i: x_i = ℓ} y_i. This is the posterior mean of the level's rate
    under a Beta(m·p̄, m·(1 − p̄)) prior; the weight on the level's own rate is n_ℓ/(n_ℓ + m). m = 0 gives the raw rate.

    Hand-derived: x = [a, a, b, b, b, c], y = [1, 0, 1, 1, 0, 1]: prior 4/6 = 0.6667; m = 0 → a 0.5, b 0.6667, c 1;
    m = 2 → a (1 + 1.3333)/4 = 0.5833, b (2 + 1.3333)/5 = 0.6667, c (1 + 1.3333)/3 = 0.7778.
    """
    x, y = _lab(x), np.asarray(y, float)
    p = float(y.mean()) if prior is None else float(prior)
    u, inv = np.unique(x, return_inverse=True)
    s, n = np.bincount(inv, weights=y, minlength=len(u)), np.bincount(inv, minlength=len(u))
    return dict(zip(u.tolist(), ((s + m * p) / (n + m)).tolist())), p


def target_encode(x_fit, y_fit, x_apply=None, m: float = 0.0) -> np.ndarray:
    """Target encoding: each label replaced by its (shrunk) outcome rate in the fitting patients; unseen → overall rate.

    🗣️ Plain: replace "which practice?" by "how often did that practice's patients stay long, in the patients we learn
    from". Applied to those same patients (x_apply omitted), each patient's own outcome is inside their own number:
    the encoding has seen the answer it is meant to help predict.
    💻 Developer: mp, p = target_map(x_fit, y_fit, m); return [mp.get(x, p) for x in x_apply or x_fit]. O(n).
    🔬 Technical: t̂(x_i) with t̂ fitted on (x_fit, y_fit). In-sample, t̂(x_i) = (y_i + Σ_{j ≠ i, x_j = x_i} y_j + m·p̄) /
    (n_ℓ + m) contains y_i with weight 1/(n_ℓ + m), so Cov(t̂(x_i), y_i) > 0 even when the level carries no
    information; over L levels with no effect the in-sample covariance is about (L − 1)·p̄(1 − p̄)/n.

    Hand-derived: as target_map: in-sample, m = 0, [a, a, b, b, b, c] → [0.5, 0.5, 0.6667, 0.6667, 0.6667, 1];
    applied to ['c', 'z'] → [1, 0.6667].
    """
    mp, p = target_map(x_fit, y_fit, m)
    xa = _lab(x_fit) if x_apply is None else _lab(x_apply)
    return np.array([mp.get(v, p) for v in xa], float)


def loo_target_encode(x, y, m: float = 0.0) -> np.ndarray:
    """Leave-one-out target encoding: each patient's level rate computed from the other patients only.

    🗣️ Plain: for each patient, the share of the *other* patients from the same practice who stayed long. A patient
    alone in their practice gets the overall share.
    💻 Developer: S, n per level; (S − y_i + m·p̄_{−i}) / (n − 1 + m), p̄_{−i} = (Σy − y_i)/(N − 1); a level of one
    patient with m = 0 gets p̄_{−i}. O(n).
    🔬 Technical: t_{−i} = (S_ℓ − y_i + m·p̄_{−i})/(n_ℓ − 1 + m) is independent of y_i for independent patients, but
    within a level it takes two values, one for y_i = 1 and one for y_i = 0, the lower for y_i = 1: a model that can
    also tell levels apart can read y_i back from it.

    Hand-derived: x = [a, a, b, b, b, c], y = [1, 0, 1, 1, 0, 1], m = 0 → [0, 1, 0.5, 0.5, 1, 0.6]
    (the lone c gets the others' rate 3/5).
    """
    x, y = _lab(x), np.asarray(y, float)
    u, inv = np.unique(x, return_inverse=True)
    s, n = np.bincount(inv, weights=y, minlength=len(u))[inv], np.bincount(inv, minlength=len(u))[inv]
    p = (y.sum() - y) / (len(y) - 1)
    num, den = s - y + m * p, n - 1 + m
    return np.where(den > 0, num / np.where(den > 0, den, 1), p)


def oof_target_encode(x, y, folds, m: float = 0.0) -> np.ndarray:
    """Out-of-fold target encoding: each patient encoded by a target map fitted on the other folds only.

    🗣️ Plain: split the patients into groups; for each group, work out each practice's long-stay share from the other
    groups and use it for this group's patients. No patient's own outcome is ever inside their own number.
    💻 Developer: for (fit, held) in folds: out[held] = target_encode(x[fit], y[fit], x[held], m). Every patient must
    be in exactly one held fold. O(K·n).
    🔬 Technical: t̂_{−k(i)}(x_i), with t̂_{−k} fitted on folds ≠ k; for independent patients it is independent of y_i,
    so a model fitted on it sees the same relation it will meet in new patients, at the cost of maps fitted on
    (K − 1)n/K patients. New patients are encoded with the map fitted on all n.

    Hand-derived: x = [a, a, b, b], y = [1, 0, 1, 1], folds ({0, 2} | {1, 3}) and ({1, 3} | {0, 2}), m = 0:
    patients 1 and 3 get a 1, b 1; patients 0 and 2 get a 0, b 1 → [0, 1, 1, 1].
    """
    x, y = _lab(x), np.asarray(y, float)
    out = np.full(len(y), np.nan)
    for fit, held in folds:
        out[held] = target_encode(x[fit], y[fit], x[held], m)
    if np.isnan(out).any():
        raise ValueError("every patient must be in exactly one held-out fold")
    return out


def ordered_target_encode(x, y, order=None, m: float = 1.0, prior: float | None = None, seed: int = 42) -> np.ndarray:
    """Ordered target statistic (CatBoost's idea, written from scratch): each patient's level rate from the patients
    before them in one random order only.

    🗣️ Plain: line the patients up in a random queue. For each patient, the postcode's rate is worked out from the
    patients ahead of them in the queue who share the postcode, never from the patient or anyone behind. The first
    patient from a postcode gets the overall rate. Nobody's own outcome is inside their own number, and every patient
    is used.
    💻 Developer: order[k] = the k-th patient in the queue (default: a permutation drawn with seed). Walking the queue,
    keep per level the count c and outcome sum s seen so far; patient i gets (s + m·p̄)/(c + m) before its own y is
    added; with c + m = 0 it gets p̄. p̄ = mean(y) unless given. Vectorised by a stable sort on level: O(n log n) time,
    O(n) memory. New patients are encoded with target_encode(x, y, x_new, m), i.e. from every training patient.
    🔬 Technical: x̂_σ(k) = (Σ_{j<k: x_σ(j) = x_σ(k)} y_σ(j) + a·p̄) / (Σ_{j<k} 1[x_σ(j) = x_σ(k)] + a), a = m
    (Prokhorenkova et al. 2018, §3.2, eq. 5). x̂_i depends only on patients before i, so for independent patients
    E[x̂_i | y_i] = E[x̂_i]: the statistic's distribution given the outcome is the same for training rows as for new
    rows (no conditional shift), unlike in-sample (greedy) encoding. Early patients get noisy rates built from few
    others; CatBoost averages over several orders, one per tree; this function uses one.

    Hand-derived: x = [a, b, a, a, b], y = [1, 0, 0, 1, 1], order 0 … 4, m = 1, p̄ = 0.6: patients 0 and 1 are first
    in their postcode → 0.6, 0.6; patient 2 (a; before it y = 1) → (1 + 0.6)/2 = 0.8; patient 3 (a; before it 1, 0)
    → 1.6/3 = 0.5333; patient 4 (b; before it 0) → 0.6/2 = 0.3. With order [4, 3, 2, 1, 0] (queue 4, 3, 2, 1, 0) the
    same patients get 1.6/3, 1.6/2, 1.6/2, 0.6, 0.6 = 0.5333, 0.8, 0.8, 0.6, 0.6.
    """
    x, y = _lab(x), np.asarray(y, float)
    n = len(y)
    p = float(y.mean()) if prior is None else float(prior)
    order = np.random.default_rng(seed).permutation(n) if order is None else np.asarray(order, int)
    _, lev = np.unique(x[order], return_inverse=True)
    srt = np.argsort(lev, kind="stable")                     # queue positions grouped by level, queue order kept
    lv, yv = lev[srt], y[order][srt]
    start = np.maximum.accumulate(np.where(np.r_[True, lv[1:] != lv[:-1]], np.arange(n), 0))
    cs = np.cumsum(yv)
    s, c = cs - yv - np.r_[0.0, cs][start], np.arange(n) - start   # sum and count of earlier patients in the level
    den = c + m
    ts = np.where(den > 0, (s + m * p) / np.where(den > 0, den, 1), p)
    out = np.empty(n)
    out[order[srt]] = ts
    return out


def encode_table(spec: dict, fit, y_fit, apply=None, folds=None, m: float = 0.0) -> np.ndarray:
    """Several categorical columns encoded at once, each by its own rule, every rule fitted on the training patients.

    🗣️ Plain: one recipe card for the whole admission record: department as tick-boxes, GP practice as its long-stay
    rate, and so on. The card is written from the patients the model learns from and then used, unchanged, for new
    patients. For the learning patients themselves, a rate can be taken from other patients only (target) or from all
    of them, their own outcome included (target-insample).
    💻 Developer: spec = {column: rule}, rule in RULES; fit and apply are tables indexable by column (a DataFrame).
    apply None encodes the training rows: 'target' → oof_target_encode(folds), 'target-loo' → loo_target_encode,
    'target-insample' → target_encode(fit, y, fit). apply given: every target rule → target_encode(fit, y, apply).
    'onehot' (first level dropped) and 'code' use levels(fit[col]); 'frequency' the training shares. Blocks are stacked
    in spec order. O(K·n) per target column, O(n·L) memory per one-hot column.
    🔬 Technical: the design φ(x) = [φ₁(x₁) | … | φ_J(x_J)], with each φ_j a function of (x_fit, y_fit) only, so a
    new patient's row does not depend on any other new patient; on training rows the target rules differ in whether
    y_i enters its own row (in-sample: yes; leave-one-out and out-of-fold: no).

    Hand-derived: fit d = [a, a, b, b], g = [x, y, x, y], y = [1, 0, 1, 1], spec {d: onehot, g: target}, folds
    ({0, 2} | {1, 3}) and ({1, 3} | {0, 2}), m = 0 → rows [0, 0.5], [0, 1], [1, 0.5], [1, 1]; applied to d = [b, c],
    g = [x, z] → [1, 1], [0, 0.75] (x's rate 2/2; z unseen gets the overall 3/4).
    """
    y_fit = np.asarray(y_fit, float)
    app, blocks = fit if apply is None else apply, []
    for col, rule in spec.items():
        xf, xa = fit[col], app[col]
        if rule == "onehot":
            b = one_hot(xa, levels(xf))
        elif rule == "code":
            b = ordinal_codes(xa, levels(xf))
        elif rule == "frequency":
            b = frequency_encode(xf, xa)
        elif rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        elif apply is not None or rule == "target-insample":
            b = target_encode(xf, y_fit, xa, m)
        elif rule == "target-loo":
            b = loo_target_encode(xf, y_fit, m)
        else:
            if folds is None:
                raise ValueError("out-of-fold target encoding of the training rows needs folds")
            b = oof_target_encode(xf, y_fit, folds, m)
        blocks.append(np.asarray(b, float).reshape(len(xa), -1))
    return np.column_stack(blocks)


def level_uplift(risk, table, column: str, level) -> float:
    """What a fitted model makes of one level: its mean risk with every patient given that level, minus the mean over
    the column's other levels, each given to every patient in turn.

    🗣️ Plain: ask the model "what if every one of these patients had been admitted under orthopaedics?", then the
    same for each other department, and compare the average answers. The gap is what the model learned orthopaedics
    adds, with the patients' other details held as they are.
    💻 Developer: r[ℓ] = mean(risk(table with column := ℓ)) for ℓ in levels(table[column]); r[level] − mean(r[ℓ ≠ level]).
    risk is any function of a table returning one number per row (it re-encodes the column itself). table needs
    .assign (a DataFrame). O(L) calls to risk.
    🔬 Technical: the partial dependence PD(ℓ) = (1/n) Σ_i f(x_i with x_ij := ℓ), and uplift = PD(level) −
    mean_{ℓ ≠ level} PD(ℓ). Applied to a generator's true risk function it gives the level's true contrast; applied
    to a fitted model it gives what the encoding let the model represent, not a mechanism.

    Hand-derived: risk = 0.2 + 0.1·[d = b], table d = [a, b, c] (any rows): PD = a 0.2, b 0.3, c 0.2 → uplift of b
    = 0.3 − 0.2 = 0.1; of a = 0.2 − (0.3 + 0.2)/2 = −0.05.
    """
    r = {lev: float(np.mean(risk(table.assign(**{column: lev})))) for lev in levels(table[column])}
    return r[str(level)] - float(np.mean([v for k, v in r.items() if k != str(level)]))
