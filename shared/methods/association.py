"""shared.methods.association — association rules (module 09, Apriori, 01): which items turn up together in patients'
medicine lists, how the Apriori search finds every common combination without counting them all, and the three numbers
that grade a rule "patients with A also have C": support, confidence and lift. prescribing_probability is the truth
they are checked against: the exact chance of any combination under datasets.load_prescribing's own mechanism.

X holds one row per patient and one True/False column per item; names[j] is column j's item.
"""
from __future__ import annotations

import math
from functools import lru_cache
from itertools import combinations, product

import numpy as np
import pandas as pd

from .queries import generator_risk

__all__ = ["basket_matrix", "rule_measures", "apriori", "association_rules", "lift_interval", "prescribing_probability"]

BANDS = {"18-39": (0.20, 1), "40-64": (0.35, 2), "65-79": (0.30, 3), "80+": (0.15, 4)}  # load_prescribing: share, Poisson mean
RISKY = ("pain", "anticoag", "mental_health")   # the classes whose drugs enter the generator's adverse-event rule


def basket_matrix(baskets, names=None) -> tuple[np.ndarray, list]:
    """Baskets (one collection of items per patient) → a True/False table, patients by items.

    🗣️ Plain: turn each patient's medicine list into a row of ticks, one column per medicine.
    💻 Developer: names = sorted union of the baskets unless given (items not in names are dropped); X[i, j] = names[j]
    in baskets[i]. O(total items); n·d bytes. Returns (X, names).
    🔬 Technical: the incidence matrix X ∈ {0, 1}^(n×d) of the transaction database; column sums are the singletons'
    support counts and (XᵀX)_ij is the pair {i, j}'s.

    Hand-derived: [{a, b}, {b}, {}] → names [a, b], X = [[1, 1], [0, 1], [0, 0]].
    """
    names = sorted(set().union(*baskets)) if names is None else list(names)
    at = {v: j for j, v in enumerate(names)}
    X = np.zeros((len(baskets), len(names)), bool)
    for i, b in enumerate(baskets):
        X[i, [at[v] for v in b if v in at]] = True
    return X, names


def rule_measures(n, n_a, n_c, n_ac) -> dict:
    """Support, confidence and lift of the rule A → C from four patient counts.

    🗣️ Plain: support is how many patients in all have both; confidence is how many of those with A also have C; lift
    is that share divided by the share of everybody who has C. A lift of 1 means A tells you nothing about C.
    💻 Developer: counts may be arrays. support = n_ac/n; confidence = n_ac/n_a; lift = confidence/(n_c/n). O(1) each.
    🔬 Technical: support P̂(A ∪ C ⊆ T), confidence P̂(C | A), lift P̂(A, C)/(P̂(A) P̂(C)), which is symmetric in A and C
    and equals 1 iff the two indicators are uncorrelated in the sample. Confidence is neither symmetric nor compared
    with P̂(C), so it is high for any common C. Bound: lift ≤ 1/max(P̂(A), P̂(C)).

    Hand-derived: n = 10, n_a = 4, n_c = 5, n_ac = 3 → support 0.3, confidence 0.75, lift 0.75/0.5 = 1.5. With
    n_c = 8, n_ac = 3: confidence 0.75, lift 0.9375.
    """
    n, n_a, n_c, n_ac = (np.asarray(v, float) for v in (n, n_a, n_c, n_ac))
    out = {"support": n_ac / n, "confidence": n_ac / n_a, "lift": n_ac * n / (n_a * n_c)}
    return {k: float(v) if v.ndim == 0 else v for k, v in out.items()}


def apriori(X, names, min_support: float, max_len: int | None = None) -> dict:
    """Every combination of items held by at least a min_support share of the patients (Agrawal and Srikant 1994).

    🗣️ Plain: count single medicines and drop the uncommon ones; pair up what is left, count, drop; build threes only
    from pairs that all survived; and so on until nothing survives. A combination can never be more common than any
    part of it, so nothing common is missed.
    💻 Developer: L1 = items with count ≥ ⌈min_support·n⌉; then for k = 2, 3, …: join two frequent (k−1)-sets sharing
    their first k−2 items, prune a candidate with any (k−1)-subset not frequent, count the rest (a logical AND of the
    prefix's patient column and the new item's). Returns {'n', 'min_count', 'count': {tuple of names, in names order:
    patients}, 'levels': one dict per k with 'joined', 'pruned', 'counted', 'frequent'}. O(n) per counted candidate;
    memory one n-byte column per frequent set of the current level.
    🔬 Technical: support is anti-monotone, S ⊆ S′ ⇒ supp(S) ≥ supp(S′), so the frequent family is downward closed and
    the level-wise search is complete and exact. The candidates counted are the frequent sets plus the negative border
    of those reached; a frequent set of length k forces 2^k − 1 frequent subsets, so the output, and hence any
    algorithm's time, is exponential in the longest one.

    Hand-derived: {a, b, c}, {a, b}, {a, c}, {b, c}, {a, b, c} at 0.6 (3 of 5): a 4, b 4, c 4, ab 3, ac 3, bc 3;
    abc is counted (2) and dropped. At 0.8: only a, b, c, with 3 pairs counted and no triple joined.
    """
    X = np.asarray(X, bool)
    n, d = X.shape
    need = max(1, math.ceil(min_support * n - 1e-9))
    c1 = X.sum(0)
    count = {(j,): int(c1[j]) for j in range(d) if c1[j] >= need}
    cols = {s: X[:, s[0]] for s in count}
    levels = [dict(k=1, joined=d, pruned=0, counted=d, frequent=len(count))]
    k = 2
    while cols and (max_len is None or k <= max_len):
        groups: dict = {}
        for s in sorted(cols):
            groups.setdefault(s[:-1], []).append(s[-1])
        joined = pruned = 0
        new = {}
        for prefix, last in groups.items():
            for i, j in combinations(last, 2):
                cand = prefix + (i, j)
                joined += 1
                if k > 2 and any(cand[:m] + cand[m + 1:] not in cols for m in range(k - 2)):
                    pruned += 1
                    continue
                t = cols[prefix + (i,)] & X[:, j]
                c = int(np.count_nonzero(t))
                if c >= need:
                    new[cand] = t
                    count[cand] = c
        if joined:
            levels.append(dict(k=k, joined=joined, pruned=pruned, counted=joined - pruned, frequent=len(new)))
        cols, k = new, k + 1
    return {"n": n, "min_count": need, "count": {tuple(names[j] for j in s): c for s, c in count.items()}, "levels": levels}


def association_rules(found: dict, min_confidence: float = 0.0, consequents=None) -> pd.DataFrame:
    """Every rule A → c with one item on the right, from apriori()'s frequent sets.

    🗣️ Plain: take each common combination, hold out one medicine at a time, and ask how often patients with the rest
    also have it.
    💻 Developer: for every frequent set of length ≥ 2 and each c in it (in consequents, if given): counts are already
    in found['count'], so no further pass over the patients. Rows: antecedent (tuple), consequent, n_a, n_c, n_ac,
    base (the share of everybody with c), support, confidence, lift; kept if confidence ≥ min_confidence; sorted by
    lift, then n_ac, both falling. O(Σ |S|).
    🔬 Technical: A and {c} are subsets of a frequent set, hence frequent, hence counted. With more than one item on the
    right confidence only falls, conf(A → C) ≤ conf(A → c) for c ∈ C, so single consequents lose no confident rule's parts.

    Hand-derived: the five baskets of apriori() at 0.6: six rules, each with confidence 3/4 and lift (3/4)/(4/5) = 0.9375.
    """
    n, count = found["n"], found["count"]
    want = None if consequents is None else set(consequents)
    rows = [(s[:m] + s[m + 1:], c, count[s[:m] + s[m + 1:]], count[(c,)], n_ac)
            for s, n_ac in count.items() if len(s) > 1 for m, c in enumerate(s) if want is None or c in want]
    R = pd.DataFrame(rows, columns=["antecedent", "consequent", "n_a", "n_c", "n_ac"])
    R["base"] = R.n_c / n
    for k, v in rule_measures(n, R.n_a, R.n_c, R.n_ac).items():
        R[k] = v
    return R[R.confidence >= min_confidence].sort_values(["lift", "n_ac"], ascending=False, kind="stable", ignore_index=True)


def lift_interval(n, n_a, n_c, n_ac, z: float = 1.959964) -> tuple:
    """An approximate 95% interval for a lift, from the four counts.

    🗣️ Plain: how far the lift could plausibly move if another group of the same size had been collected. The fewer
    patients share both items, the wider it is.
    💻 Developer: exp(log lift ± z·se), se² = (1/p_ac − 1/p_a − 1/p_c + 2·lift − 1)/n. Counts may be arrays; returns
    (low, high). O(1) each.
    🔬 Technical: the delta method on log p̂_ac − log p̂_a − log p̂_c under multinomial sampling; the influence function
    AC/p_ac − A/p_a − C/p_c + 1 has mean 0 and the variance above. At low support 1/p_ac dominates and se ≈ 1/√n_ac.
    It is for one rule named in advance, not for the largest of many.

    Hand-derived: n = 100, n_a = n_c = 50, n_ac = 25: lift 1, se² = (4 − 2 − 2 + 2 − 1)/100 = 0.01, interval
    exp(±0.196) = 0.8220 to 1.2165.
    """
    n, n_a, n_c, n_ac = (np.asarray(v, float) for v in (n, n_a, n_c, n_ac))
    lift = n_ac * n / (n_a * n_c)
    se = np.sqrt(np.maximum(n / n_ac - n / n_a - n / n_c + 2 * lift - 1, 0) / n)
    return lift * np.exp(-z * se), lift * np.exp(z * se)


def _poisson(lam: float, cap: int) -> list:
    """P(min(Poisson(lam) + 1, cap) = m) for m = 0 … cap."""
    p = [math.exp(-lam) * lam ** (m - 1) / math.factorial(m - 1) if m else 0.0 for m in range(cap + 1)]
    p[cap] += 1 - sum(p)
    return p


@lru_cache(maxsize=None)
def _class_lists(c: str) -> tuple:
    """Every non-empty set of class c's drugs with its probability, given that the patient has the class."""
    from datasets import DRUG_CLASSES
    drugs = DRUG_CLASSES[c]
    size = _poisson(1.5, len(drugs))
    return tuple((frozenset(s), size[m] / math.comb(len(drugs), m)) for m in range(1, len(drugs) + 1) for s in combinations(drugs, m))


@lru_cache(maxsize=None)
def _given_classes(have: frozenset, need: frozenset, event: bool) -> float:
    """P(need ⊆ drugs [and adverse event] | the patient's classes are `have`)."""
    p, risky = 1.0, [c for c in RISKY if c in have]
    for c in have - set(risky) if event else have:
        want = need & set().union(*(s for s, _ in _class_lists(c)))
        p *= sum(q for s, q in _class_lists(c) if want <= s)
    if not event:
        return p
    lists = [[(s, q) for s, q in _class_lists(c) if need & set().union(*(t for t, _ in _class_lists(c))) <= s] for c in risky]
    return p * sum(math.prod(q for _, q in combo) * generator_risk(set().union(*(s for s, _ in combo))) for combo in product(*lists))


def prescribing_probability(items, band: str | None = None, event: bool = False) -> float:
    """The exact chance that a load_prescribing patient holds every item (and, if asked, has an adverse event).

    🗣️ Plain: the made-up patients come from a known recipe, so the true share with any combination can be worked out
    instead of counted. Counted shares are checked against it.
    💻 Developer: items are drug names or 'cond:<class>'; band one of '18-39', '40-64', '65-79', '80+', or None for the
    mix of ages. Sums over the 2^7 possible sets of drug classes; with event=True also over the drug lists of the three
    classes in the adverse-event rule (queries.generator_risk). Cached; milliseconds. Truth for a lift:
    prescribing_probability((a, c)) / (prescribing_probability((a,)) * prescribing_probability((c,))).
    🔬 Technical: M = min(Poisson(κ_band) + 1, 7) classes drawn uniformly without replacement; in each, independently,
    S = min(Poisson(1.5) + 1, L_c) of its L_c drugs uniformly. So P(items) = Σ_band π Σ_m P(M = m) C(7 − r, m − r)/C(7, m)
    Π_c E[(S)_j]/(L_c)_j over the r classes involved, j items from class c. Any two drugs from different classes
    therefore share one lift per band, 7·E[M(M − 1)]/(6·E[M]²), whichever drugs they are.

    Hand-derived: P(cond:gi | 18-39) = E[min(Poisson(1) + 1, 7)]/7 = 2/7 to 4 decimals (0.2857; the cap takes off under
    0.0001). Given the gi class, 1, 2 or 3 of its 3 drugs with chance 0.2231, 0.3347, 0.4422, so P(ppi | gi) =
    (0.2231 + 2·0.3347 + 3·0.4422)/3 = 0.7397. Two classes at 18-39: lift ≈ 7·(1 + 2)/(6·2²) = 0.875.
    """
    from datasets import DRUG_CLASSES
    home = {d: c for c, ds in DRUG_CLASSES.items() for d in ds}
    conds = {i[5:] for i in items if i.startswith("cond:")}
    need = frozenset(i for i in items if not i.startswith("cond:"))
    must = conds | {home[d] for d in need}
    total = 0.0
    for share, kappa in ([(1.0, BANDS[band][1])] if band else BANDS.values()):
        size = _poisson(kappa, len(DRUG_CLASSES))
        for m in range(max(1, len(must)), len(DRUG_CLASSES) + 1):
            w = share * size[m] / math.comb(len(DRUG_CLASSES), m)
            total += w * sum(_given_classes(frozenset(have), need, event) for have in combinations(DRUG_CLASSES, m) if must <= set(have))
    return total
