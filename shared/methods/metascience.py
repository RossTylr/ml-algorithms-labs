"""shared.methods.metascience — this repository's own build record read as data (module 29, Science About This Repo, 01).

The reviewer's digest (learn/digest.md) is free text: one entry per review, newest first, headed `## NN.MM.KK` (or, in
the oldest entries, `## <notebook path> — <date>`), each round under `Round n:`, each finding a line `F1: CHECK — cell
ref — what is wrong — evidence`. These functions turn it into rows a table can count: which notebook, which round, which
named check (the names the reviewer used drifted, so they are mapped onto the checklist's), and which cells it cites. A
notebook file is read for the facts the ledger does not keep: its parts, its figures and its abstentions. The share
interval is the exact (Clopper–Pearson) one, for the shares near 0 or 1 a percentile bootstrap cannot bound."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

__all__ = ["check_name", "cells_cited", "parse_digest", "last_round", "notebook_facts", "clopper_pearson",
           "chance_in_order", "agreement", "kappa_bootstrap", "matched", "round1_named", "label_permutation_chi2", "share_bootstrap"]

# the reviewer's checklist, in its own order (.claude/agents/skeptic.md); the register checks are named by their markers
CHECKS = ("G-gate", "GOAL", "LEVEL", "FORMULA", "TRUTH", "PREREG", "ABSTAIN", "🔬", "🗣️", "FIGURES", "ASA", "AMRHEIN",
          "BOX", "RASHOMON", "DOMINGOS", "SHALIZI", "SHCHUR", "ZENG", "LOTTERY", "LLM", "PROSPECTIVE", "JAGGED")
_TOKENS = [(re.compile(rf"(?<![A-Za-z]){re.escape(c)}(?![A-Za-z])"), c) for c in CHECKS if c not in ("🔬", "🗣️")]
_TOKENS += [(re.compile("🔬"), "🔬"), (re.compile(r"\btechnical\b", re.I), "🔬"),
            (re.compile("🗣"), "🗣️"), (re.compile(r"\bplain\b", re.I), "🗣️")]
_F_LINE = re.compile(r"^\s*(?:[-*]\s+)?F(\d+):?\s+(.*)$")
_HEAD_ID = re.compile(r"^## (\d\d\.\d\d\.\d\d)\b")
_HEAD_PATH = re.compile(r"(\d\d)_[^/\s]+/(\d\d)_[^/\s]+/(\d\d)_")
_ROUND = re.compile(r"^Round (\d+):")
_CELLS = re.compile(r"(?:\bcells?|\bindex)\s*\[?(\d+)\]?((?:\s*(?:,|and|–|-|to)\s*(?:cells?\s*)?\[?\d+\]?)*)", re.I)
_ABSTAIN = re.compile(r"^⛔\s*Abstention\b.*$", re.M)
_IMAGES = ("image/png", "image/svg+xml", "image/jpeg")


def check_name(field: str):
    """The checklist name a finding's check field refers to, or None.

    🗣️ Plain: the reviewer labels every fault with the name of the check it broke, but wrote the same check several
    ways over two months ("TECHNICAL", "Technical register", "🔬"). This reads the label and gives back the one name
    from the checklist it means, so that faults of one kind are counted together.
    💻 Developer: scan the field for every checklist name (whole word, upper case as written), the 🔬 and 🗣 markers and
    the words "technical" and "plain" (any case, whole word); return the name of the match that starts earliest, with
    "technical" → "🔬" and "plain" → "🗣️". O(len(field)) per pattern, 26 patterns.
    🔬 Technical: a deterministic coding rule c: field → checklist ∪ {None}. Where a field names two checks
    ("DOMINGOS / FIGURES") the first is kept, so each finding has exactly one code; "REGISTERS" alone is not a check and
    is coded by the register it qualifies ("REGISTERS (Technical)" → 🔬). The rule is not validated against a second
    coder: its agreement with a human reading is unmeasured.

    Hand-derived: check_name("TECHNICAL (false mathematical claim)") = "🔬"; check_name("Registers/Plain (a nurse would
    not follow it)") = "🗣️"; check_name("DOMINGOS / FIGURES") = "DOMINGOS"; check_name("🗣️/🔬") = "🗣️";
    check_name("REGISTERS (Technical)") = "🔬"; check_name("GOAL (explain: a claim outside it)") = "GOAL" (the
    "plain" inside "explain" is not a word); check_name("G-gate") = "G-gate"; check_name("whole notebook") = None.
    """
    best = None
    for pattern, name in _TOKENS:
        m = pattern.search(field)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), name)
    return best[1] if best else None


def cells_cited(ref: str) -> list[int]:
    """The cell indices a finding's cell-reference field cites, in order, without repeats.

    🗣️ Plain: each fault the reviewer reports says where it is, as "cell 16" or "cells 7 and 13". This picks those cell
    numbers out, so that each fault can be placed in the part of the notebook it was found in.
    💻 Developer: regex for "cell"/"cells"/"index" followed by a number, optionally in [brackets], then any run of
    ", n", "and n", "–n" or "to n"; a dash or "to" between two numbers is a range, inclusive (at most 30 cells).
    Numbers not chained to the word "cell" ("panels 1 and 6") are not cells. O(len(ref)).
    🔬 Technical: a coding rule on the reference field only (the text before the finding's second " — "), so numbers
    quoted in the evidence are never read as cells. Indices are 0-based, as scripts/show.py prints them, and refer to the
    notebook as the reviewer saw it; mapping them onto the final notebook assumes the revision added or removed no cells.

    Hand-derived: cells_cited("cells 11–12 and cell 16 (Clinical Reading, bullet 2)") = [11, 12, 16];
    cells_cited("cell 9, first figure, panels 1 and 6") = [9]; cells_cited("cells [7], [13], [16] (Results)") =
    [7, 13, 16]; cells_cited("explainer cell (index 2; cells counted from 0)") = [2]; cells_cited("whole notebook") = [].
    """
    out = []
    for m in _CELLS.finditer(ref):
        nums = [int(m.group(1))] + [int(x) for x in re.findall(r"\d+", m.group(2))]
        seps = re.findall(r"(,|and|–|-|to)", m.group(2))
        cells = [nums[0]]
        for sep, n in zip(seps, nums[1:]):
            lo = cells[-1]
            cells += list(range(lo + 1, n + 1)) if sep in ("–", "-", "to") and 0 < n - lo <= 30 else [n]
        out += [c for c in cells if c not in out]
    return out


def parse_digest(text: str) -> list[dict]:
    """Every finding of the newest digest entry for each notebook, one row per F-line.

    🗣️ Plain: the review log holds every review ever written, newest at the top, so a notebook reviewed again after a
    rebuild appears twice. This keeps only each notebook's latest reviews and lists their faults one per row: which
    notebook, which round of review, which check it broke and which cells it points to. Open questions the reviewer
    could not decide (U-lines) are not faults and are left out.
    💻 Developer: split at "## " headings; the id is the heading's NN.MM.KK, or built from a notebook path in it; keep
    the first entry per id. Inside it, "Round n:" sets the round, and only F-lines under a round count (the summary
    above the rounds is prose); an entry with no "Round" heading at all is one review, round 1. Each F-line gives
    {"id", "round", "n", "check": check_name(field), "field", "ref", "cells": cells_cited(ref), "text"}, where field
    and ref are the first two " — " segments (an old "- F1 GOAL text" line: field = its first word, ref ""). O(lines).
    🔬 Technical: rows are findings, not notebooks: a notebook with no F-line (a round-1 PASS) has no row and is
    recovered by joining on the ledger. "Newest first" is the digest's own convention (scripts/ledger.py digest-add puts
    each entry at the top), and the first entry per id is taken on that convention, not on a date.

    Hand-derived: the digest "## 01.02.03 / Round 2: / F1: 🔬 — cell 2 — x — y / U1: TRUTH — Unknown — z / Round 1: /
    F1: DOMINGOS — cells 7 and 16 — x — y / F2: Technical register — cell 2 — x — y / ## 01.02.03 / Round 1: / F1: GOAL
    — cell 5 — x — y" (one line per "/") gives three rows: (round 2, F1, 🔬, cells [2]), (round 1, F1, DOMINGOS,
    cells [7, 16]), (round 1, F2, 🔬, cells [2]); the older entry's GOAL and the U-line are not counted.
    """
    entries, seen = [], set()
    for line in text.splitlines():
        if line.startswith("## "):
            m, p = _HEAD_ID.match(line), _HEAD_PATH.search(line)
            new = m.group(1) if m else (".".join(p.groups()) if p else None)
            entries.append((new, []) if new and new not in seen else (None, []))
            seen.add(new)
        elif entries:
            entries[-1][1].append(line)
    rows = []
    for nid, lines in entries:
        if nid is None:
            continue
        rounds = any(_ROUND.match(ln) for ln in lines)
        rnd = None if rounds else 1
        for line in lines:
            r, f = _ROUND.match(line), _F_LINE.match(line)
            if r:
                rnd = int(r.group(1))
            elif f and rnd is not None:
                parts = f.group(2).split(" — ")
                field, ref = (parts[0], parts[1]) if len(parts) > 1 else (f.group(2).split()[0], "")
                rows.append({"id": nid, "round": rnd, "n": int(f.group(1)), "check": check_name(field),
                             "field": field.strip(), "ref": ref.strip(), "cells": cells_cited(ref), "text": f.group(2).strip()})
    return rows


def last_round(text: str) -> dict:
    """The number of the last review round in each notebook's newest digest entry.

    🗣️ Plain: a notebook is reviewed once, revised, and reviewed again; the faults left after the last review are the
    ones that stand. A last review that passed lists no faults, so the list of faults alone cannot say which review was
    last. This reads the round headings instead.
    💻 Developer: the same split and first-entry rule as parse_digest; for each id, the largest n of its "Round n:"
    headings, 1 for an entry with F-lines and no heading, 0 for neither. Returns {id: n}. O(lines).
    🔬 Technical: with parse_digest's rows R, the digest's standing count for notebook i is #{r ∈ R : id = i, round =
    last_round[i]}; it can be compared with the ledger's findings_standing and the review cell's F-lines, three records
    of one quantity written by different steps of the loop.

    Hand-derived: last_round("## 01.02.03 / Round 2: / VERDICT: PASS / Round 1: / F1: GOAL — cell 5 — x — y / ## 04.05.06 /
    F1: BOX — cell 3 — x — y / ## 07.08.09 / BUILT") (one line per "/") = {"01.02.03": 2, "04.05.06": 1, "07.08.09": 0}.
    """
    out, cur = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            m, p = _HEAD_ID.match(line), _HEAD_PATH.search(line)
            new = m.group(1) if m else (".".join(p.groups()) if p else None)
            cur = new if new and new not in out else None
            if cur:
                out[cur] = 0
        elif cur:
            r = _ROUND.match(line)
            if r:
                out[cur] = max(out[cur], int(r.group(1)))
            elif _F_LINE.match(line) and out[cur] == 0:
                out[cur] = -1  # F-lines with no heading yet: one review, unless a heading follows
    return {k: (1 if v == -1 else v) for k, v in out.items()}


def notebook_facts(nb: dict) -> dict:
    """What a saved notebook holds that the ledger does not: its parts, figures, abstentions and standing findings.

    🗣️ Plain: the build ledger records each notebook's verdict but not what is in it. This opens a saved notebook and
    counts what the reader would see: which part each cell belongs to, how many figures each part drew, how many
    experiments were declined with a "⛔ Abstention" line, and how many reviewer's findings stand at its end.
    💻 Developer: nb is the notebook's JSON as a dict. parts[i] = the first tag of cell i; figures = image outputs (png,
    svg, jpeg) per part of the code cell that drew them; abstentions = lines starting "⛔ Abstention" in markdown cells
    other than the review cell (scripts/validate.py's rule); review = lines starting "F<n>:" in the review cell;
    figure_cells and abstention_cells give the same counts by cell index. Returns {"id", "status", "experiments",
    "visuals_min", "parts", "figures", "figure_cells", "abstentions", "abstention_cells", "review"}. O(cells + outputs).
    🔬 Technical: counts are of the saved outputs, so they describe the notebook as last executed, the same objects the
    gates G5 and G13 count; a figure is one image output, so a figure with three panels counts once and two plt.show()
    calls in one cell count twice.

    Hand-derived: a notebook with cells [hook markdown; experiment code with two image outputs; experiment markdown
    "⛔ Abstention — arm B — the generator has no arm B"; review markdown "F1: X — cell 1 — y\\nF2: Z — cell 2 — w"] gives
    parts ["hook", "experiment", "experiment", "review"], figures {"experiment": 2}, figure_cells {1: 2}, abstentions 1,
    abstention_cells {2: 1}, review 2.
    """
    meta = nb.get("metadata", {}).get("ml_mastery", {})
    parts = [(c.get("metadata", {}).get("tags") or [None])[0] for c in nb["cells"]]
    src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
    figures, fig_cells, abst_cells = {}, {}, {}
    for i, (c, p) in enumerate(zip(nb["cells"], parts)):
        if c["cell_type"] == "code":
            k = sum(1 for o in c.get("outputs", []) if any(t in o.get("data", {}) for t in _IMAGES))
            if k:
                figures[p], fig_cells[i] = figures.get(p, 0) + k, k
        elif c["cell_type"] == "markdown" and p != "review" and _ABSTAIN.search(src(c)):
            abst_cells[i] = len(_ABSTAIN.findall(src(c)))
    review = [src(c) for c, p in zip(nb["cells"], parts) if c["cell_type"] == "markdown" and p == "review"]
    return {"id": meta.get("id"), "status": meta.get("status"), "experiments": list(meta.get("experiments", [])),
            "visuals_min": int(meta.get("visuals_min", 5)), "parts": parts, "figures": figures, "figure_cells": fig_cells,
            "abstentions": sum(abst_cells.values()), "abstention_cells": abst_cells,
            "review": sum(len(re.findall(r"^\s*F\d+:", s, re.M)) for s in review)}


def clopper_pearson(x, n, level: float = 0.95):
    """Exact (Clopper–Pearson) interval for a share x of n.

    🗣️ Plain: if 0 of 36 notebooks passed review first time, the true pass rate is not known to be 0; it is only known
    to be small. This gives the range of pass rates that would make what was seen not too surprising, and it never
    shrinks to a single point the way re-drawing the 36 does when every one of them failed.
    💻 Developer: lo = Beta⁻¹((1 − level)/2; x, n − x + 1), 0 when x = 0; hi = Beta⁻¹((1 + level)/2; x + 1, n − x),
    1 when x = n (scipy.stats.beta.ppf). Vectorised over x and n. O(1) per share.
    🔬 Technical: Clopper and Pearson (1934): the interval inverts two one-sided exact binomial tests, so its coverage is
    at least `level` for every true share (conservative, the more so at small n). For x = 0 the upper end is
    1 − ((1 − level)/2)^{1/n}, near 3.7/n at 95%. The n units must be independent with one common share.

    Hand-derived: clopper_pearson(0, 36) = (0, 1 − 0.025^{1/36}) = (0, 0.09739); clopper_pearson(1, 2) =
    (1 − √0.975, √0.975) = (0.01257912, 0.98742088); clopper_pearson(5, 5) = (0.025^{1/5}, 1) = (0.47817625, 1).
    """
    from scipy.stats import beta
    x, n = np.asarray(x, float), np.asarray(n, float)
    a = (1 - level) / 2
    with np.errstate(invalid="ignore"):
        lo = np.where(x > 0, beta.ppf(a, np.maximum(x, 1e-12), n - x + 1), 0.0)
        hi = np.where(x < n, beta.ppf(1 - a, x + 1, np.maximum(n - x, 1e-12)), 1.0)
    return (float(lo), float(hi)) if lo.ndim == 0 else (lo, hi)


def chance_in_order(lists, observed: int | None = None) -> dict:
    """How many lists would be in checklist order by luck alone, if each list's items were put in a random order.

    🗣️ Plain: a reviewer lists the faults it found in a notebook. If it wrote them in no particular order, a list of two
    different faults would still follow the checklist's order half the time, a list of three one time in six and a list
    of four one time in 24. This works out how many of a set of lists would follow the checklist by luck, and how
    surprising the number actually seen is, so that "73 of 118 lists were in order" can be set against what chance gives.
    💻 Developer: each list holds the checklist positions of its items in the order written. For a list of n items whose
    distinct values occur m_1, m_2, … times, p = ∏ m_j! / n!; the count of lists in order is a sum of independent
    Bernoulli(p_i), whose exact law (Poisson-binomial) is built by convolving [1 − p_i, p_i] over the lists. Returns
    {"p": per-list chances, "expected": Σ p_i, "dist": P(K = k) for k = 0 … len(lists)}, and, when `observed` is given,
    "p_ge" = P(K ≥ observed) and "p_le" = P(K ≤ observed). O(L²) time for L lists, O(L) memory.
    🔬 Technical: "in order" is non-decreasing in checklist position, so tied items (two findings under one check) count
    as in order whichever is written first. Under H₀ that each list is a uniformly random arrangement of its own
    multiset, independently across lists, a list is non-decreasing with probability ∏ m_j!/n! (one of the n!/∏ m_j!
    distinct arrangements), and K = Σ 1[list i in order] is Poisson-binomial with E[K] = Σ p_i. The null keeps each
    list's length and items, so it separates order from length; it says nothing about why a list is in order.

    Hand-derived: chance_in_order([[1, 2], [3, 1, 2]], 1): p = [1/2, 1/6], expected 2/3, dist = [(1/2)(5/6),
    (1/2)(5/6) + (1/2)(1/6), (1/2)(1/6)] = [5/12, 1/2, 1/12], p_ge = 7/12, p_le = 11/12; chance_in_order([[4, 4, 7]]):
    p = [2!/3!] = [1/3] (of 447, 474 and 744 only 447 is in order).
    """
    p = np.array([math.prod(math.factorial(m) for m in Counter(lst).values()) / math.factorial(len(lst)) for lst in lists], float)
    dist = np.array([1.0])
    for q in p:
        dist = np.convolve(dist, [1 - q, q])
    out = {"p": p, "expected": float(p.sum()), "dist": dist}
    if observed is not None:
        out["p_ge"], out["p_le"] = float(dist[observed:].sum()), float(dist[: observed + 1].sum())
    return out


# ── two reviews of one notebook: agreement beyond chance, matched findings, and type by group (33.05.01) ──────────────
def agreement(a, b) -> dict:
    """How often two raters gave the same label to the same units, how often chance alone would make them agree, and
    Cohen's kappa, the agreement left over after chance.

    🗣️ Plain: two reviewers read the same 100 notebooks and each says, for every notebook, whether it has a fault of
    one kind. If each flags only 5, they will agree on about 90 notebooks by luck alone, because both say "no fault"
    most of the time. Kappa keeps only the agreement beyond that luck: 1 when they agree on every notebook, 0 when they
    agree exactly as often as luck predicts, below 0 when they agree less often.
    💻 Developer: labels c in the union of both arrays; table[i, j] = #units a calls c_i and b calls c_j; p_o = trace/n;
    p_e = Σ_c p_a(c)·p_b(c) from each rater's own label shares; kappa = (p_o − p_e)/(1 − p_e) (as
    evaluation.cohens_kappa), NaN when p_e = 1 (both raters gave one label throughout); kappa_max = (Σ_c min(p_a(c),
    p_b(c)) − p_e)/(1 − p_e), the largest kappa the two raters' shares allow. For 0/1 labels also p_pos =
    2n₁₁/(2n₁₁ + n₁₀ + n₀₁) and p_neg = 2n₀₀/(2n₀₀ + n₁₀ + n₀₁), the agreement on each label (NaN with no such unit).
    Returns {"n", "labels", "table", "p_o", "p_e", "kappa", "kappa_max"[, "p_pos", "p_neg"]}. O(n).
    🔬 Technical: Cohen (1960). κ = (p_o − p_e)/(1 − p_e), with p_e the agreement expected if the raters labelled
    independently, each keeping its own marginal shares. κ depends on those marginals: with one label rare, p_e is
    near 1, so a few disagreements move κ a long way, and high p_o can sit beside κ near 0 (Feinstein and Cicchetti
    1990, the first paradox); κ_max < 1 whenever the marginals differ. κ measures agreement, not accuracy: two raters
    can agree perfectly and both be wrong.

    Hand-derived: agreement([1, 1, 0, 0], [1, 0, 0, 0]): table [[2, 0], [1, 1]], p_o 3/4, p_e ½·¼ + ½·¾ = ½, kappa ½,
    kappa_max (min(½, ¾) + min(½, ¼) − ½)/½ = ½, p_pos 2/3, p_neg 4/5. agreement([1] + [0]*9, [0, 1] + [0]*8): p_o 0.8,
    p_e 0.1² + 0.9² = 0.82, kappa −0.02/0.18 = −1/9, p_pos 0, p_neg 16/18. agreement([0, 0, 0], [0, 0, 0]): p_o 1,
    p_e 1, kappa NaN.
    """
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if a.shape != b.shape:
        raise ValueError("a and b must label the same units")
    labels = np.union1d(a, b)
    table = np.array([[np.sum((a == r) & (b == c)) for c in labels] for r in labels])
    n = len(a)
    pa, pb = table.sum(1) / n, table.sum(0) / n
    p_o, p_e = float(np.trace(table) / n), float(pa @ pb)
    den = 1 - p_e
    out = {"n": n, "labels": labels.tolist(), "table": table, "p_o": p_o, "p_e": p_e,
           "kappa": (p_o - p_e) / den if den > 1e-12 else float("nan"),
           "kappa_max": (float(np.minimum(pa, pb).sum()) - p_e) / den if den > 1e-12 else float("nan")}
    if set(labels.tolist()) <= {0, 1}:
        n11, n10, n01, n00 = (int(np.sum((a == x) & (b == y))) for x, y in ((1, 1), (1, 0), (0, 1), (0, 0)))
        out["p_pos"] = 2 * n11 / (2 * n11 + n10 + n01) if n11 + n10 + n01 else float("nan")
        out["p_neg"] = 2 * n00 / (2 * n00 + n10 + n01) if n00 + n10 + n01 else float("nan")
    return out


def _kappa_cells(a, b) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    has = ~(np.isnan(a) | np.isnan(b))                                  # NaN: the unit has no such item
    a, b = (a != 0) & has, (b != 0) & has
    return np.stack([a & b, a & ~b, ~a & b & has, ~a & ~b & has], -1).astype(float)


def _kappa_from(c: np.ndarray, within: bool) -> np.ndarray:
    """kappa from summed cell counts [n11, n10, n01, n00]: c is (..., 4) pooled or (..., k, 4) within."""
    if within:
        N = c.sum(-1)                                                   # (..., k): units holding each item
        with np.errstate(invalid="ignore", divide="ignore"):
            pa, pb = (c[..., 0] + c[..., 1]) / N, (c[..., 0] + c[..., 2]) / N
        pe = np.where(N > 0, pa * pb + (1 - pa) * (1 - pb), 0.0)       # each item's own chance agreement
        p_o = (c[..., 0] + c[..., 3]).sum(-1) / N.sum(-1)
        p_e = (N * pe).sum(-1) / N.sum(-1)                              # weighted by the units holding each item
    else:
        N = c.sum(-1)
        pa, pb = (c[..., 0] + c[..., 1]) / N, (c[..., 0] + c[..., 2]) / N
        p_o, p_e = (c[..., 0] + c[..., 3]) / N, pa * pb + (1 - pa) * (1 - pb)
    den = 1 - p_e
    return np.where(den > 1e-12, (p_o - p_e) / np.where(den > 1e-12, den, 1), np.nan)


def kappa_bootstrap(A, B, chance: str = "pooled", n_boot: int = 2000, seed: int = 42, level: float = 0.95) -> dict:
    """Cohen's kappa for two raters' yes/no labels, with a bootstrap interval that re-draws whole units (notebooks),
    each with all of its items (checks), and a choice of how chance agreement is worked out when items differ.

    🗣️ Plain: each notebook is judged on many kinds of fault at once. Re-drawing notebooks at random, putting each back
    after it is picked, and working kappa out again a couple of thousand times shows how much kappa would wobble with
    another set of notebooks; the middle 95% of those answers is the interval. When kinds of fault are pooled, chance
    can be worked out for all kinds together or for each kind on its own. Pooled, two reviewers who both know a
    common kind is common and a rare kind is rare get credit for it, as if that were agreement about the notebooks.
    💻 Developer: A, B are 0/1 with one row per unit: shape (n,) (one item each), (n, k) (k items each), or, for
    chance="pooled" only, a list of per-unit arrays of any lengths. NaN marks an item a unit does not have (its
    notebook has no such cell): it counts nowhere. Each unit becomes its counts (n₁₁, n₁₀, n₀₁, n₀₀), per item when
    chance="within". A resample is a vector of how often each unit was drawn (rng.integers, then np.bincount), so all
    n_boot resamples are one matrix product W @ counts. pooled: kappa on all items together (Cohen's kappa on the
    flattened arrays). within: p_o over all items together, p_e each item's own chance agreement averaged over items,
    weighted by the units that hold the item (the plain mean when every unit holds every item). Resamples where
    p_e = 1 give no kappa: they are dropped and counted. Returns {"est", "se", "lo", "hi", "reps", "undefined"}.
    O(n_boot·n·k) time, O(n_boot·n) memory.
    🔬 Technical: units are resampled i.i.d. from the empirical distribution of units (a cluster bootstrap: items of
    one unit are not assumed independent), percentile interval [G*⁻¹((1 − level)/2), G*⁻¹((1 + level)/2)] over the
    defined replicates (Efron 1979). With items j = 1…k, pooled chance is p_e = p̄_a p̄_b + (1 − p̄_a)(1 − p̄_b) on the
    shares over all items; within-item chance is p_e^w = Σ_j n_j [p_aj p_bj + (1 − p_aj)(1 − p_bj)] / Σ_j n_j, with
    n_j the units holding item j. With every item rated on the same units, p_e^w − p_e = 2·Cov_j(p_aj, p_bj), the
    covariance over items of the two raters' shares, while p_o is the same under both; κ falls as p_e rises when
    p_o < 1, so the pooled κ exceeds the within-item κ exactly when that covariance is positive (both raters flag the
    same items more often than others). Within, κ = (S − E)/(N − E) with S agreements, E = Σ_j n_j p_e,j and N
    ratings, so an item neither rater ever flags (adding n_j to S, E and N) leaves κ unchanged; pooled, it raises κ.

    Hand-derived: four units, two items; item 1: a = [1, 1, 1, 0], b = [1, 1, 0, 1]; item 2: a = b = [0, 0, 0, 0].
    Item 1 alone: p_o ½, p_e 0.75² + 0.25² = 0.625, kappa −⅓. within: p_o 6/8 = 0.75, p_e (0.625 + 1)/2 = 0.8125,
    kappa −0.0625/0.1875 = −⅓. pooled: 3 of 8 flagged by each, p_e (3/8)² + (5/8)² = 34/64, kappa (0.75 −
    0.53125)/0.46875 = 7/15. kappa_bootstrap([[1, 0]] * 3, [[1, 0]] * 3): every resample has p_o 1 and p_e ½, so est 1,
    se 0, interval (1, 1), undefined 0. A missing item: A = [[1, 0], [1, NaN], [0, 1]], B = [[1, 1], [0, NaN], [0, 1]];
    item 1 on 3 units, p_e (2/3)(1/3) + (1/3)(2/3) = 4/9; item 2 on 2 units, p_e ½·1 + ½·0 = ½; within: p_o 3/5, p_e
    (3·4/9 + 2·½)/5 = 7/15, kappa (9/15 − 7/15)/(8/15) = ¼, and ¼ again with an all-zero third item; pooled: five
    ratings, 3 flagged by each, p_e 13/25, kappa (15/25 − 13/25)/(12/25) = 1/6.
    """
    if chance not in ("pooled", "within"):
        raise ValueError("chance is 'pooled' or 'within'")
    within = chance == "within"
    if within:
        X = _kappa_cells(np.asarray(A), np.asarray(B))
        if X.ndim == 2:
            X = X[:, None, :]
    else:
        X = np.array([_kappa_cells(a, b).reshape(-1, 4).sum(0) for a, b in zip(A, B)])
    n = X.shape[0]
    est = float(_kappa_from(X.sum(0), within))
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    W = np.array([np.bincount(r, minlength=n) for r in idx], float)
    C = (W @ X.reshape(n, -1)).reshape((n_boot,) + X.shape[1:])
    reps = _kappa_from(C, within)
    ok = reps[~np.isnan(reps)]
    lo, hi = np.quantile(ok, [(1 - level) / 2, (1 + level) / 2]) if len(ok) else (np.nan, np.nan)
    return {"est": est, "se": float(ok.std(ddof=1)) if len(ok) > 1 else float("nan"), "lo": float(lo), "hi": float(hi),
            "reps": reps, "undefined": int(np.isnan(reps).sum())}


def matched(r1, r2) -> tuple[list[bool], list[bool]]:
    """Which findings of one review have a counterpart in another: the same check, and at least one cell in common.

    🗣️ Plain: two reviews of one notebook each list faults, each with its kind and the cells it points to. A fault in
    the first review counts as found again when the second review names a fault of the same kind in at least one of
    the same cells. A fault that points to no cell is never matched.
    💻 Developer: r1, r2 are lists of (check, cells). m1[i] = any(check_j == check_i and set(cells_j) & set(cells_i))
    over r2, and m2[j] the same over r1. Returns (m1, m2). O(|r1|·|r2|·cells).
    🔬 Technical: a deterministic matching rule on (check, cell) pairs. It can match two different faults of one kind
    in one cell (a false match) and miss one fault the second review files under another check or other cells (a
    missed match); neither rate is known unless the rule is compared with a reference, such as a review's own naming
    of the earlier findings.

    Hand-derived: matched([("🔬", [2]), ("DOMINGOS", [7, 16]), ("LEVEL", [16])], [("DOMINGOS", [16]), ("🔬", [3]),
    ("GOAL", [])]) = ([False, True, False], [True, False, False]).
    """
    hit = lambda f, g: f[0] == g[0] and bool(set(f[1]) & set(g[1]))
    return [any(hit(f, g) for g in r2) for f in r1], [any(hit(g, f) for f in r1) for g in r2]


_NAMED = re.compile(r"round[- ]1(?:['’]s)?\s+F(\d+)((?:\s*(?:,|and)\s*F\d+|\s*(?:–|-|to)\s*F?\d+)*)", re.I)


def round1_named(text: str) -> list[int]:
    """The round-1 findings a round-2 finding names by number ("round-1 F2", "round 1's F1–F3", "both round-1 findings").

    🗣️ Plain: a second review that was shown the first review's list often says which earlier fault it is talking
    about, as "round-1 F2". This reads those numbers out, so that an earlier fault can be linked to a later one by the
    reviewer's own words rather than by a matching rule.
    💻 Developer: regex for "round-1" or "round 1" (optionally "'s") then "F<n>", continued by ", F<n>", "and F<n>"
    (a list) or "–<n>", "-<n>", "to <n>" (an inclusive range, "F" optional); "both round-1 findings" gives [1, 2].
    Returns the sorted numbers, no repeats. Numbers not written as F<n> after "round 1" ("round-1 findings citing")
    are not read. O(len(text)).
    🔬 Technical: a coding rule on the reviewer's words. Naming is not a verdict: a finding may name an earlier one
    to say it is still wrong, partly fixed, fixed with a new fault in the fix, or fixed outright, so a named finding is
    a link between two findings, not a judgement that the earlier one stands.

    Hand-derived: round1_named("round-1 F2 is fixed for log loss but not for AUC") = [2]; round1_named("Round-1 F1, F2
    and F3 are fixed: cell 6") = [1, 2, 3]; round1_named("Round-1 F1 to F4 are fixed") = [1, 2, 3, 4];
    round1_named("the sentence that replaced round 1's F4") = [4]; round1_named("round-1 F1–F5") = [1, 2, 3, 4, 5];
    round1_named("both round-1 findings are fixed, but") = [1, 2]; round1_named("Round-1 findings citing the Clinical
    Reading: 0.56") = [].
    """
    out = set()
    for m in _NAMED.finditer(text):
        nums, seps = [int(m.group(1))] + [int(x) for x in re.findall(r"\d+", m.group(2))], re.findall(r",|and|–|-|to", m.group(2))
        cur = [nums[0]]
        for sep, k in zip(seps, nums[1:]):
            cur += list(range(cur[-1] + 1, k + 1)) if sep in ("–", "-", "to") and 0 < k - cur[-1] <= 9 else [k]
        out |= set(cur)
    if re.search(r"\bboth round[- ]1 findings\b", text, re.I):
        out |= {1, 2}
    return sorted(out)


def label_permutation_chi2(groups, counts, n_perm: int = 10000, seed: int = 42) -> dict:
    """Does the mix of kinds depend on the group? Pearson's chi-square of the group × kind table, with its null law
    from shuffling the group labels across units, so that kinds counted on one unit stay together.

    🗣️ Plain: each notebook has some faults of each kind, and each notebook belongs to a module. If the module made no
    difference to which kinds of fault appear, dealing the module labels out again at random would give tables just
    as lopsided as the real one. The chi-square number measures how lopsided a table is; the p-value is the share of
    random deals at least as lopsided as the real table.
    💻 Developer: G = one-hot(groups) (n × g), T = Gᵀ·counts (g × k), rows and columns with no count dropped;
    E = row totals × column totals / total; stat = Σ (T − E)²/E; resid = (T − E)/√E. Null: n_perm permutations of
    groups (default_rng(seed)), the same statistic each time; p = (1 + #{null ≥ stat})/(1 + n_perm). Returns {"stat",
    "null", "p", "expected" (null mean), "groups" (sorted labels), "table", "resid"}. O(n_perm·n·k).
    🔬 Technical: H₀: group labels are exchangeable across units given each unit's count vector. The permutation law
    is then the exact null law of the statistic, so P(p ≤ α) ≤ α (Fisher 1935; Phipson and Smyth 2010), with no
    χ²_{(g−1)(k−1)} approximation: that approximation needs independent counts and expected counts of about 5, and
    findings on one unit are neither. The test says whether group and kind are associated, not why.

    Hand-derived: groups ["a", "a", "b", "b"], counts [[2, 0], [2, 0], [0, 2], [0, 2]]: T = [[4, 0], [0, 4]], E = 2
    everywhere, stat 4 × 2²/2 = 8, resid ±√2. Of the 6 ways to split four units into two pairs, 2 give 8 and 4 give
    0, so the null mean is 8/3 and P(null ≥ 8) = 1/3.
    """
    groups, X = np.asarray(groups), np.asarray(counts, float)
    labels = np.unique(groups)

    def stat(g):
        T = (g[:, None] == labels[None, :]).astype(float).T @ X
        T = T[T.sum(1) > 0][:, T.sum(0) > 0]
        E = T.sum(1, keepdims=True) * T.sum(0, keepdims=True) / T.sum()
        return float(((T - E) ** 2 / E).sum()), T, E

    obs, T, E = stat(groups)
    rng = np.random.default_rng(seed)
    null = np.array([stat(rng.permutation(groups))[0] for _ in range(n_perm)])
    return {"stat": obs, "null": null, "p": float((1 + np.sum(null >= obs - 1e-9)) / (1 + n_perm)),
            "expected": float(null.mean()), "groups": labels.tolist(), "table": T, "resid": (T - E) / np.sqrt(E)}


def share_bootstrap(hits, totals, n_boot: int = 2000, seed: int = 42, level: float = 0.95) -> dict:
    """A share pooled over units (all hits over all totals), with a bootstrap interval that re-draws whole units, so
    that items counted on one unit (findings of one notebook) are not treated as independent.

    🗣️ Plain: 30 of 69 findings of one kind stayed after revision, but those findings sit in a few dozen notebooks,
    and findings in one notebook tend to go together. Re-drawing whole notebooks at random, each put back after it is
    picked, and working the share out again a couple of thousand times shows how much it would wobble with another
    set of notebooks; the middle 95% of those answers is the interval. Given two columns (one kind against the
    rest), it does the same for the gap between their shares, from the same re-drawn notebooks.
    💻 Developer: hits, totals of shape (n,) or (n, g), one row per unit; est = Σhits/Σtotals per column. Resamples are
    frequency vectors (rng.integers, np.bincount), so reps = (W @ hits)/(W @ totals) for all n_boot at once; a
    resample with no total in a column gives NaN there and is left out of that column's interval. With g = 2 the
    result also holds "diff_est", "diff_se", "diff_lo", "diff_hi" for column 0 minus column 1. Returns {"est", "se",
    "lo", "hi", "reps"[, "diff_…"]}. O(n_boot·n·g) time, O(n_boot·n) memory.
    🔬 Technical: the ratio estimator R̂ = ΣH_i/ΣT_i over units i, with a cluster (unit-level) percentile bootstrap
    (Efron 1979; Davison and Hinkley 1997, §3.8): units are i.i.d. draws, items within a unit may be dependent. The
    interval is first-order accurate for a smooth function of means; with few units or a share near 0 or 1 it
    under-covers, and at a share of exactly 0 or 1 it has zero width (as any percentile bootstrap does).

    Hand-derived: share_bootstrap([1, 0], [2, 2]): est 1/4; a resample takes units (1, 1), (1, 2), (2, 1) or (2, 2),
    giving 2/4, 1/4, 1/4 or 0/4, so the replicates have mean 0.25 and SD √(0.0625/2) = 0.1767767 (within 0.01 over
    40,000). share_bootstrap([[1, 0]] * 3, [[2, 2]] * 3): every replicate is (0.5, 0), so diff_est 0.5, diff_se 0,
    diff interval (0.5, 0.5).
    """
    H, T = np.asarray(hits, float), np.asarray(totals, float)
    n = H.shape[0]
    est = H.sum(0) / T.sum(0)
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    W = np.array([np.bincount(r, minlength=n) for r in idx], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (W @ H) / (W @ T)
    q = [(1 - level) / 2, (1 + level) / 2]
    lo, hi = np.nanquantile(reps, q, axis=0)
    fl = lambda v: float(v) if np.ndim(v) == 0 else v
    out = {"est": fl(est), "se": fl(np.nanstd(reps, axis=0, ddof=1)), "lo": fl(lo), "hi": fl(hi), "reps": reps}
    if H.ndim == 2 and H.shape[1] == 2:
        d = reps[:, 0] - reps[:, 1]
        dlo, dhi = np.nanquantile(d, q)
        out.update({"diff_est": float(est[0] - est[1]), "diff_se": float(np.nanstd(d, ddof=1)), "diff_lo": float(dlo),
                    "diff_hi": float(dhi)})
    return out
