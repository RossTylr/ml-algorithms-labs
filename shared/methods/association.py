"""shared.methods.association — association rules (module 09, Apriori, 01): which items turn up together in patients'
medicine lists, how the Apriori search finds every common combination without counting them all, and the three numbers
that grade a rule "patients with A also have C": support, confidence and lift. interest_measures (Conviction, Leverage
& Zhang, 01) adds three more grades of the same rule. prescribing_probability is the truth
they are checked against: the exact chance of any combination under datasets.load_prescribing's own mechanism.
fp_tree, fp_growth, eclat and apriori_scan (FP-Growth and Eclat, 01) find the same combinations as apriori by other
routes, and count the reads each route makes. gsp and prefixspan (GSP & PrefixSpan, 02) search what order things
happened in, not only which are held together. load_prescribing has no dates, so start_order gives its lists an ASSUMED
order and start_order_probability is the truth under that assumption.

X holds one row per patient and one True/False column per item; names[j] is column j's item.
"""
from __future__ import annotations

import math
from functools import lru_cache
from itertools import combinations, product

import numpy as np
import pandas as pd

from .queries import generator_risk

__all__ = ["basket_matrix", "rule_measures", "interest_measures", "apriori", "association_rules", "lift_interval", "prescribing_probability",
           "fp_tree", "fp_growth", "eclat", "apriori_scan", "gsp", "prefixspan", "project", "start_order", "start_order_probability"]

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


def interest_measures(n, n_a, n_c, n_ac) -> dict:
    """Leverage, conviction and Zhang's metric of the rule A → C from the same four patient counts as rule_measures.

    🗣️ Plain: three more ways to score "patients with A also have C". Leverage: how many more patients have both than
    chance would give, as a share of everybody. Conviction: how much rarer than usual it is to have A and escape C; if
    nobody with A escapes C it is infinite. Zhang: how far the share with C differs between patients with A and patients
    without A, from −1 (C never comes with A) through 0 (no difference) to 1 (C never comes without A).
    💻 Developer: counts may be arrays; probabilities work too, with n = 1. leverage = (n·n_ac − n_a·n_c)/n²;
    conviction = n_a(n − n_c)/(n(n_a − n_ac)), inf when n_ac = n_a (nan if everybody has C); zhang = (n·n_ac − n_a·n_c) /
    max(n_ac(n − n_a), n_a(n_c − n_ac)), 0 when that is 0/0. O(1) each. Whole-number counts are combined before the one
    division, so equal fractions compare as equal and ties stay ties.
    🔬 Technical: with a = P̂(A), p = P̂(C), c = P̂(C | A), q = P̂(C | ¬A): leverage = a(c − p) = Cov(1_A, 1_C) ∈ [−¼, ¼]
    (Piatetsky-Shapiro 1991); conviction = (1 − p)/(1 − c) (Brin et al. 1997), increasing in c, so for one fixed C it
    ranks as confidence and lift do; Zhang (2000) = (c − q)/max(c, q), which is 1 − 1/RR for RR = c/q ≥ 1 and RR − 1
    below. For lift > 1 it is also (1 − 1/lift)/(1 − a): at equal lift, the larger A scores higher, as with leverage.

    Hand-derived: n = 10, n_a = 4, n_c = 5, n_ac = 3 → leverage 0.3 − 0.2 = 0.1; conviction 0.5/0.25 = 2; Zhang
    0.1/max(0.3·0.6, 0.4·0.2) = 0.5556 = 1 − (2/6)/(3/4). With n_ac = 4: conviction inf, Zhang 0.2/0.24 = 0.8333. With
    n_ac = 1: leverage −0.1, conviction 2/3, Zhang −0.1/max(0.06, 0.16) = −0.625 = (1/4)/(4/6) − 1.
    """
    n, n_a, n_c, n_ac = np.broadcast_arrays(*(np.asarray(v, float) for v in (n, n_a, n_c, n_ac)))
    excess, escape = n * n_ac - n_a * n_c, n_a - n_ac
    none = escape <= 1e-12 * n_a                                         # nobody with A escapes C
    top = np.maximum(n_ac * (n - n_a), n_a * (n_c - n_ac))
    conviction = np.where(none, np.where(n_c < n, np.inf, np.nan), n_a * (n - n_c) / (n * np.where(none, 1, escape)))
    flat = top <= 1e-12 * n * n                                          # A is everybody, or C is nobody
    out = {"leverage": excess / n ** 2, "conviction": conviction, "zhang": np.where(flat, 0.0, excess / np.where(flat, 1, top))}
    return {k: float(v) if np.ndim(v) == 0 else v for k, v in out.items()}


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


def _rows(X) -> list:
    return [np.flatnonzero(x).tolist() for x in np.asarray(X, bool)]


def _need(min_support: float, n: int) -> int:
    return max(1, math.ceil(min_support * n - 1e-9))


def fp_tree(baskets, min_count: int, order=None, weights=None) -> dict:
    """The frequent-pattern tree: every basket written as a path from one root, shared openings stored once
    (Han, Pei and Yin 2000).

    🗣️ Plain: put each patient's medicines in one agreed order, commonest first, and file the lists like routes on a
    map. Two lists that open the same way share that stretch of road, with a tally of how many patients used it.
    💻 Developer: two passes. Pass 1 counts items, weighted; pass 2 inserts each basket's kept items in order, adding
    its weight to every node on its path. order: items in path order (default: count falling, then the item itself);
    items under min_count are dropped. Returns parallel lists item, parent, count (node 0 is the root), links {item:
    its nodes}, support {item: count}, counted (distinct items seen in pass 1). O(ticks·log) time, O(nodes) memory.
    🔬 Technical: the prefix tree of the baskets after projection on the frequent items and sorting by a fixed total
    order. Non-root nodes = distinct non-empty prefixes ≤ min(ticks, 2^d − 1) for d kept items. The counts over links[a]
    sum to a's support, and the paths above them hold everything needed to count any set whose last item is a. The
    order changes the size of the tree, never a count; commonest-first is a heuristic, not the minimum.

    Hand-derived: {a, b, c}, {a, b}, {a, c}, {b, c}, {a, b, c} at 3: order a, b, c (4 each); nodes a4, ab3, abc2, ac1,
    b1, bc1 = 6 for 12 ticks.
    """
    weights = [1] * len(baskets) if weights is None else weights
    seen: dict = {}
    for b, w in zip(baskets, weights):
        for i in b:
            seen[i] = seen.get(i, 0) + w
    kept = sorted(seen, key=lambda i: (-seen[i], i)) if order is None else [i for i in order if i in seen]
    kept = [i for i in kept if seen[i] >= min_count]
    rank = {i: r for r, i in enumerate(kept)}
    item, parent, count, kids, links = [None], [-1], [0], [{}], {i: [] for i in kept}
    for b, w in zip(baskets, weights):
        at = 0
        count[0] += w
        for i in sorted((i for i in b if i in rank), key=rank.__getitem__):
            if i not in kids[at]:
                kids[at][i] = len(item)
                links[i].append(len(item))
                item.append(i), parent.append(at), count.append(0), kids.append({})
            at = kids[at][i]
            count[at] += w
    return dict(item=item, parent=parent, count=count, links=links, support={i: seen[i] for i in kept}, counted=len(seen))


def fp_growth(X, names, min_support: float) -> dict:
    """Every combination held by at least a min_support share of the patients, read off FP-trees.

    🗣️ Plain: take the rarest medicine on the map, walk back from each place it appears to the start, and note what was
    passed on the way. Those notes are a smaller map of its patients; repeat on that. The baskets are never read again.
    💻 Developer: grow(tree, suffix): for each item a, least common first: record suffix + a; walk up from each node in
    links[a] (its conditional pattern base, weighted by the node's count); build fp_tree of those paths; recurse. No
    single-path short cut. Returns {'n', 'min_count', 'count': as apriori's, 'first': nodes in the first tree, 'trees',
    'nodes': over all trees, 'steps': parent moves in all walks, 'counted': combinations given a count}. Time O(steps)
    after the first tree; memory the first tree plus one smaller tree per level of recursion.
    🔬 Technical: divide and conquer on the last item: {S : max S = a} is mined from the baskets containing a, cut to the
    items before a, so every frequent set is produced once. No set is joined from two others, hence "without candidate
    generation", but each item of a pattern base is counted, frequent or not, and those counts are the same negative
    border Apriori tests, less the sets nobody holds, plus those Apriori's all-subsets rule would have pruned.

    Hand-derived: the five baskets of fp_tree at 0.6: a 4, b 4, c 4, ab 3, ac 3, bc 3. 3 trees of 6, 3 and 1 nodes; 6
    steps (c: 2 + 1 + 1, b: 1, b within c: 1); 7 counted (a, b, c; ac, bc; abc = 2, dropped; ab).
    """
    n = len(X)
    need = _need(min_support, n)
    found: dict = {}
    work = dict(trees=0, nodes=0, steps=0, counted=0)

    def grow(tree, suffix):
        work["trees"] += 1
        work["nodes"] += len(tree["item"]) - 1
        item, parent, count = tree["item"], tree["parent"], tree["count"]
        for a in reversed(tree["links"]):
            s = suffix + (a,)
            found[s] = tree["support"][a]
            paths, weights = [], []
            for v in tree["links"][a]:
                path, u = [], parent[v]
                while u:
                    path.append(item[u])
                    u = parent[u]
                if path:
                    work["steps"] += len(path)
                    paths.append(path), weights.append(count[v])
            if paths:
                sub = fp_tree(paths, need, weights=weights)
                work["counted"] += sub["counted"]
                if sub["links"]:
                    grow(sub, s)

    first = fp_tree(_rows(X), need)
    work["counted"] = first["counted"]
    grow(first, ())
    return {"n": n, "min_count": need, "count": {tuple(names[j] for j in sorted(s)): c for s, c in found.items()},
            "first": len(first["item"]) - 1, **work}


def eclat(X, names, min_support: float, form: str = "ids") -> dict:
    """Every combination held by at least a min_support share of the patients, by overlapping lists of patients
    (Zaki 2000).

    🗣️ Plain: for each medicine keep the list of patients on it. Who has both? Whoever is on both lists. Overlap that
    with a third list for three medicines, and so on.
    💻 Developer: depth-first over sets sharing a prefix, rarest item first. form 'ids': the patient numbers, t(Sxy) =
    t(Sx) ∩ t(Sy); 'diffs': what is lost, d(Sxy) = d(Sy) − d(Sx) and count(Sxy) = count(Sx) − |d(Sxy)|; 'bits': one bit
    per patient, AND and a population count. Returns {'n', 'min_count', 'count': as apriori's, 'levels': per size k
    'joined', 'frequent', 'reads' (entries in the two lists of each join) and 'stored' (entries kept for the frequent
    sets)}; an entry is a patient number, or a 64-bit word for 'bits'. Memory: the lists of one prefix class per level.
    🔬 Technical: supp(S) = |t(S)| with t(S) = ∩_{i ∈ S} t(i), so support is counted without the baskets. Sxy is joined
    only from frequent Sx and Sy; the other subsets are not checked, so it joins at least as many sets as Apriori counts
    in the same item order. Diffsets (Zaki and Gouda 2003): |d(Sxy)| = supp(Sx) − supp(Sxy) < |t(Sxy)| iff P̂(y | Sx) > 1/2.

    Hand-derived: the five baskets of fp_tree, patients 0–4, at 0.6: t(a) = {0, 1, 2, 4}, t(b) = {0, 1, 3, 4}, t(ab) =
    {0, 1, 4}, t(ac) = {0, 2, 4}; abc joined, {0, 4}, dropped. 3 + 1 joins, 3·8 + 6 = 30 ids read, 12 + 9 stored. As
    diffs d(ab) = {2}, d(ac) = {1}, d(abc) = {1}: 3 − 1 = 2.
    """
    X = np.asarray(X, bool)
    n, d = X.shape
    need, words, support = _need(min_support, n), -(-n // 64), X.sum(0).tolist()
    start = sorted((j for j in range(d) if support[j] >= need), key=lambda j: (support[j], j))
    if form == "bits":
        col = {j: int.from_bytes(np.packbits(X[:, j], bitorder="little").tobytes(), "little") for j in start}
    else:
        col = {j: frozenset(np.flatnonzero(X[:, j]).tolist()) for j in start}
    size = (lambda t: words) if form == "bits" else len
    found: dict = {}
    levels = [dict(k=1, joined=d, frequent=len(start), reads=0, stored=sum(size(col[j]) for j in start))]

    def grow(family, k):
        if len(levels) <= k and len(family) > 1:
            levels.append(dict(k=k + 1, joined=0, frequent=0, reads=0, stored=0))
        for at, (s, t, c) in enumerate(family):
            found[s] = c
            longer = []
            for s2, t2, _ in family[at + 1:]:
                if form == "diffs":
                    u = t - t2 if k == 1 else t2 - t
                    c2 = c - len(u)
                else:
                    u = t & t2
                    c2 = u.bit_count() if form == "bits" else len(u)
                levels[k]["joined"] += 1
                levels[k]["reads"] += size(t) + size(t2)
                if c2 >= need:
                    longer.append((s + s2[-1:], u, c2))
                    levels[k]["frequent"] += 1
                    levels[k]["stored"] += size(u)
            if longer:
                grow(longer, k + 1)

    grow([((j,), col[j], support[j]) for j in start], 1)
    return {"n": n, "min_count": need, "count": {tuple(names[j] for j in sorted(s)): c for s, c in found.items()}, "levels": levels}


def apriori_scan(X, names, min_support: float) -> dict:
    """apriori() with its 1994 way of counting: for each size, read every basket and tick off the candidates in it.

    🗣️ Plain: the same shortlist of combinations, but checked by going through all the patients' notes again for each
    size, where apriori() keeps a list of patients per combination.
    💻 Developer: candidates by the same join and prune as apriori(). For a basket with b items still in play, look up
    its C(b, k) combinations in a hash table or test every candidate, whichever is fewer. Returns {'n', 'min_count',
    'count', 'counted', 'looks': those lookups and tests, with one per tick for single items}. Plain Python; nothing is
    kept per patient between sizes.
    🔬 Technical: one database pass per level, so passes = the longest candidate's length. Same candidates, same counts as
    apriori(); only the representation, horizontal against vertical, differs, so a difference in time is the representation's.

    Hand-derived: the five baskets of fp_tree at 0.6: looks 12 (ticks) + 3 + 1 + 1 + 1 + 3 (pairs) + 2 (the triple, in
    the two baskets of three) = 23; 7 counted, as apriori().
    """
    rows, n = _rows(X), len(X)
    need = _need(min_support, n)
    now = {(j,): int(c) for j, c in enumerate(np.asarray(X, bool).sum(0)) if c >= need}
    count, looks, counted, k = dict(now), sum(map(len, rows)), np.shape(X)[1], 2
    while now:
        groups: dict = {}
        for s in sorted(now):
            groups.setdefault(s[:-1], []).append(s[-1])
        joined = (p + pair for p, last in groups.items() for pair in combinations(last, 2))
        tally = {c: 0 for c in joined if all(c[:m] + c[m + 1:] in now for m in range(k - 2))}
        sets, alive = [(c, frozenset(c)) for c in tally], {j for s in now for j in s}
        for row in rows if tally else ():
            row = [j for j in row if j in alive]
            mine = math.comb(len(row), k)
            looks += min(mine, len(tally))
            if mine <= len(tally):
                for c in combinations(row, k):
                    if c in tally:
                        tally[c] += 1
            else:
                held = set(row)
                for c, s in sets:
                    if s <= held:
                        tally[c] += 1
        counted += len(tally)
        now = {c: v for c, v in tally.items() if v >= need}
        count.update(now)
        k += 1
    return {"n": n, "min_count": need, "count": {tuple(names[j] for j in s): c for s, c in count.items()}, "counted": counted, "looks": looks}


def _entries(seq) -> list:
    return [(v, i) for v, visit in enumerate(seq) for i in sorted(set(visit))]


def _pattern(entries) -> tuple:
    """(visit, item) pairs in order → a pattern: items of one visit together, visits as steps."""
    out, at = [], None
    for v, i in entries:
        if v == at:
            out[-1] += (i,)
        else:
            out.append((i,))
        at = v
    return tuple(out)


def _drop(pattern, step, item) -> tuple:
    e = pattern[step][:item] + pattern[step][item + 1:]
    return pattern[:step] + ((e,) if e else ()) + pattern[step + 1:]


def project(seqs, pattern) -> dict:
    """The projected database of a pattern: for each patient who shows it, the visit where its earliest match ends.

    🗣️ Plain: go down the patients, keep those whose history contains these steps in this order, and put a bookmark
    where the last step happened. What lies after the bookmark is "what came next".
    💻 Developer: seqs[i] is patient i's list of visits, each a collection of items; pattern is a tuple of steps, each a
    tuple of items that share a visit. Returns {i: visit index}; len() is the pattern's support count and
    seqs[i][visit + 1:] the later visits. Greedy, left to right; O(total items).
    🔬 Technical: ⟨a1 … ak⟩ is contained in ⟨e1 … em⟩ iff there are i1 < … < ik with a_j ⊆ e_(i_j). Taking the earliest
    visit for each step in turn finds a match whenever there is one and leaves the longest remainder, so no later step
    is lost. An item that widens the last step can need a later visit: ⟨a (a b)⟩ shows ⟨a⟩ at visit 0 but ⟨(a b)⟩ at 1.
    These are PrefixSpan's pointers (pseudo-projection).

    Hand-derived: ⟨a b c⟩, ⟨a (b c)⟩, ⟨b a⟩, ⟨a c⟩; pattern ⟨a⟩ → {0: 0, 1: 0, 2: 1, 3: 0}; ⟨a b⟩ → {0: 1, 1: 1}.
    """
    out, steps = {}, [set(a) for a in pattern]
    for i, seq in enumerate(seqs):
        k = 0
        for v, visit in enumerate(seq):
            if steps[k] <= set(visit):
                k += 1
                if k == len(steps):
                    out[i] = v
                    break
    return out


def gsp(seqs, min_support: float, max_len: int | None = None) -> dict:
    """Every sequence of steps shown by at least a min_support share of the patients, by generating candidates and
    re-reading every history for each length (Srikant and Agrawal 1996).

    🗣️ Plain: list the common single starts; write down every order they could come in; read all the histories and tick
    off which orders occur often enough; chain those into longer ones; read all the histories again.
    💻 Developer: seqs as in project(). Length 2 candidates: ⟨x y⟩ for every ordered pair (x = y allowed) and ⟨(x y)⟩ for
    x < y. Longer: join s1, s2 when s1 without its first item equals s2 without its last; prune a candidate if any
    part one item shorter is not frequent; count the rest. For a history with b items in play look up its C(b, k) parts
    in a hash table or test every candidate, whichever is fewer. Returns {'n', 'min_count', 'count': {pattern:
    patients}, 'levels': per length k 'joined', 'counted', 'frequent', 'looks'}. Memory: the candidates of one length.
    🔬 Technical: support is anti-monotone under dropping items, so the search is complete; passes = the longest length
    tried. F frequent items give F² + F(F − 1)/2 candidates of length 2, whether or not anybody shows them. The
    original's time limits (smallest and largest gap, sliding window) and item hierarchies are not implemented.

    Hand-derived: the four histories of project() at 0.5 (2 of 4): a 4, b 3, c 3, ⟨a b⟩ 2, ⟨a c⟩ 3. 3 + 12 counted, no
    triple joined; looks 10 + (3 + 3 + 1 + 1) = 18.
    """
    rows, n = [_entries(s) for s in seqs], len(seqs)
    need = _need(min_support, n)
    seen: dict = {}
    for row in rows:
        for i in {i for _, i in row}:
            seen[i] = seen.get(i, 0) + 1
    now = {((i,),): c for i, c in sorted(seen.items()) if c >= need}
    count = dict(now)
    levels = [dict(k=1, joined=len(seen), counted=len(seen), frequent=len(now), looks=sum(map(len, rows)))]
    k = 2
    while now and (max_len is None or k <= max_len):
        if k == 2:
            one = [p[0][0] for p in now]
            joined = [((x,), (y,)) for x in one for y in one] + [((x, y),) for x, y in combinations(one, 2)]
        else:
            tails: dict = {}
            for s in now:
                tails.setdefault(_drop(s, len(s) - 1, len(s[-1]) - 1), []).append((s[-1][-1], len(s[-1]) == 1))
            joined = [s + ((z,),) if new else s[:-1] + (s[-1] + (z,),) for s in now for z, new in tails.get(_drop(s, 0, 0), [])]
        tally = {c: 0 for c in joined if k == 2 or all(_drop(c, a, m) in now for a, e in enumerate(c) for m in range(len(e)))}
        alive, looks = {i for p in now for e in p for i in e}, 0
        for row, seq in zip(rows, seqs) if tally else ():
            row = [e for e in row if e[1] in alive]
            mine = math.comb(len(row), k)
            looks += min(mine, len(tally))
            for c in ({_pattern(e) for e in combinations(row, k)} if mine <= len(tally) else [c for c in tally if project([seq], c)]):
                if c in tally:
                    tally[c] += 1
        now = {c: v for c, v in tally.items() if v >= need}
        if joined:
            levels.append(dict(k=k, joined=len(joined), counted=len(tally), frequent=len(now), looks=looks))
        count.update(now)
        k += 1
    return {"n": n, "min_count": need, "count": count, "levels": levels}


def prefixspan(seqs, min_support: float, max_len: int | None = None) -> dict:
    """Every sequence of steps shown by at least a min_support share of the patients, by growing each prefix from what
    came after it (Pei et al. 2001).

    🗣️ Plain: take everybody who started paracetamol, cover up their history up to that point, and count what is left.
    Whatever is common there is a common next step. Cover up to that step and count again.
    💻 Developer: seqs as in project(). grow(prefix, pointers): read each patient's history from the pointer on, note
    the first visit of each item (a new step) or of the last step plus a later-named item (same step), keep those with
    enough patients, recurse on each with its own pointers. Returns {'n', 'min_count', 'count': as gsp's, 'levels': per
    prefix length k 'projections', 'pointers' (patients in them), 'reads' (items left to read), 'counted', 'frequent'
    (the extensions kept, of length k + 1)}. No candidate is made that nobody shows. Memory: one pointer per patient per
    level of recursion; copying the histories instead would store 'reads' items.
    🔬 Technical: divide and conquer on the first steps: every frequent pattern has one prefix path, so each is produced
    once. A new later step is counted after α's earliest match, which loses none. An item widening the last step is
    looked for in every visit from there on that holds the whole last step, since with repeats the earliest one may lack
    it. Worst-case output, and so time, is exponential in the longest pattern, as for gsp.

    Hand-derived: the four histories of project() at 0.5: same five patterns as gsp. Reads 10 whole, then after a 5,
    b 3, c 0, ⟨a b⟩ 2, ⟨a c⟩ 0 = 20; counted 3 + 2 + 3 + 0 + 2 + 0 = 10.
    """
    db, n = [[tuple(sorted(set(v))) for v in s] for s in seqs], len(seqs)
    need, found, levels = _need(min_support, n), {}, []

    def grow(prefix, at, k):
        if len(levels) <= k:
            levels.append(dict(k=k, projections=0, pointers=0, reads=0, counted=0, frequent=0))
        last, ends, reads = prefix[-1] if prefix else (), {}, 0
        for i, v in at:
            seq, seen = db[i], set()
            for j in range(max(v, 0), len(seq)):
                if last and (j == v or (len(seq[j]) > len(last) and set(last) <= set(seq[j]))):
                    more = [(True, z) for z in seq[j] if z > last[-1]]
                else:
                    more = []
                reads += len(more) if j == v else len(seq[j])
                for key in more + ([(False, z) for z in seq[j]] if j > v else []):
                    if key not in seen:
                        seen.add(key)
                        ends.setdefault(key, []).append((i, j))
        keep = [(key, pts) for key, pts in sorted(ends.items()) if len(pts) >= need]
        for name, add in zip(("projections", "pointers", "reads", "counted", "frequent"), (1, len(at), reads, len(ends), len(keep))):
            levels[k][name] += add
        for (same, z), pts in keep:
            new = prefix[:-1] + (last + (z,),) if same else prefix + ((z,),)
            found[new] = len(pts)
            if max_len is None or k + 1 < max_len:
                grow(new, pts, k + 1)

    grow((), [(i, -1) for i in range(n)], 0)
    return {"n": n, "min_count": need, "count": found, "levels": levels}


def start_order(baskets, ladders, follow: float, seed: int = 42) -> list:
    """Give each patient's medicines an ASSUMED order of starting. load_prescribing has no dates; this is not its output.

    🗣️ Plain: shuffle each patient's medicines into a random order. Then, for each treatment ladder, toss a weighted
    coin: if it comes up, put that patient's medicines from the ladder into ladder order, in the places they already hold.
    💻 Developer: one start per visit, so every step is a 1-tuple. Returns seqs for gsp/prefixspan/project. default_rng(seed):
    a permutation, then one uniform per ladder, per patient. O(total items).
    🔬 Technical: given the list and the ladders followed (each independently with probability `follow`), the order is
    uniform over the orders that respect those ladders. follow = 0 is the null: every order equally likely.

    Hand-derived: ladders [(a, b)] and follow 1: {b, a} → ⟨a b⟩ always; follow 0: ⟨a b⟩ half the time.
    """
    rng, out = np.random.default_rng(seed), []
    for b in baskets:
        seq = [b[j] for j in rng.permutation(len(b))]
        for ladder, u in zip(ladders, rng.random(len(ladders))):
            slots = [j for j, d in enumerate(seq) if d in ladder]
            if u < follow:
                for j, d in zip(slots, sorted((seq[j] for j in slots), key=ladder.index)):
                    seq[j] = d
        out.append([(d,) for d in seq])
    return out


def _orders(chains) -> int:
    """In how many orders can all the items be laid out so that every chain runs left to right?"""
    items = sorted({i for c in chains for i in c})
    before = {i: {c[m] for c in chains for m in range(len(c)) for later in c[m + 1:] if later == i} for i in items}

    @lru_cache(maxsize=None)
    def ways(left):
        return sum(ways(left - {i}) for i in left if not before[i] & left) if left else 1
    return ways(frozenset(items))


def start_order_probability(order, ladders, follow: float, band: str | None = None) -> float:
    """The exact chance that a load_prescribing patient, given start_order's assumed order, starts these drugs in this order.

    🗣️ Plain: both recipes are known, so the true share of patients with any sequence can be worked out and the counted
    share checked against it.
    💻 Developer: order is a tuple of different drugs; divide by prescribing_probability(order, band) for the share of their
    holders. Sums over which other drugs of the ladders touched are held and which ladders are followed; under a second.
    🔬 Technical: Σ_H P(held = H) Σ_F f^|F| (1 − f)^(r − |F|) · e(F-chains ∪ order)/e(F-chains), e = number of linear
    extensions, H by inclusion–exclusion. For x, y on one ladder: f + (1 − f)/2. A drug high on its ladder also tends to
    precede drugs it has no link with: first of m held on a followed ladder, it precedes an outsider with chance m/(m + 1).

    Hand-derived: ladder (a, b, c), f = 0.7: P(a then b | both) = 0.85; P(a then b then c | all) = 0.7 + 0.3/6 = 0.75.
    """
    touched = [lad for lad in ladders if set(lad) & set(order)]
    extra = [d for lad in touched for d in lad if d not in order]
    subsets = [s for m in range(len(extra) + 1) for s in combinations(extra, m)]
    p = {frozenset(s): prescribing_probability((*order, *s), band) for s in subsets}
    total = 0.0
    for s in subsets:
        rest = [d for d in extra if d not in s]
        exactly = sum((-1) ** m * p[frozenset(s + t)] for m in range(len(rest) + 1) for t in combinations(rest, m))
        for on in product((0, 1), repeat=len(touched)):
            chains = [tuple(d for d in lad if d in order or d in s) for lad, o in zip(touched, on) if o] + [(d,) for d in order]
            w = follow ** sum(on) * (1 - follow) ** (len(on) - sum(on))
            total += exactly * w * _orders(tuple(chains) + (tuple(order),)) / _orders(tuple(chains))
    return total
