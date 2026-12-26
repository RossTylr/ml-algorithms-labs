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
           "chance_in_order"]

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
