"""shared.methods.frames — pandas patterns for an admissions extract (module 01, pandas, 01): the extract as a hospital
system might export it (blank cells, numbers stored as text, a code for "unknown", labels in several spellings,
repeated rows) together with the clean table it came from; a GP-practice lookup with its own faults; and plain-Python
split-apply-combine and left join, so pandas can be checked against code that shares nothing with it.

No generator in datasets/ emits a messy extract, so the faults here are made up from a seed and every rate is an
assumption (RATES, LOOKUP_RATES). The clean table is load_admissions() with an episode_id added; it is the truth every
pipeline is checked against."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = ["messy_extract", "practice_teams", "group_agg", "left_join"]

SEED = 42
# ASSUMED export faults: chance per admission (blank comorbidity count by admission type)
RATES = {"blank_comorbidity": {"emergency": 0.15, "urgent": 0.06, "elective": 0.03}, "age_999": 0.02,
         "type_variant": 0.10, "dept_variant": 0.10, "prior_none": 0.20, "los_unit": 0.05, "duplicate": 0.03}
# ASSUMED lookup faults: chance per practice, mutually exclusive
LOOKUP_RATES = {"lower": 0.08, "missing": 0.03, "duplicate": 0.02, "blank": 0.02}
TEAMS = ("North", "South", "East", "West", "Central")
_STYLES = (lambda s: s.replace("_", " ").title(), str.upper, lambda s: s + " ")


def _variant(values, mask, rng):
    out = values.astype(object).copy()
    pick = rng.integers(0, len(_STYLES), len(out))
    for i in np.flatnonzero(mask):
        out[i] = _STYLES[pick[i]](out[i])
    return out


def messy_extract(df, seed=SEED, rates=None):
    """An admissions table → (the CSV text a hospital system might export, the truth about every fault put in it).

    🗣️ Plain: the clean register is copied out by a hurried clerk. Some comorbidity boxes are left blank (more often for
    emergencies), an unknown age is written 999, some labels are spelt differently ("Emergency", "CARDIOLOGY", a
    trailing space), no previous admissions is written "none" and three or more "3+", some stays carry the word "days",
    and a few lines are copied twice. The answer key records which line got which fault.
    💻 Developer: copies df, adds episode_id 'E00000'…; draws each fault with numpy's default_rng(seed) at RATES; writes
    every column to text with DataFrame.to_csv(index=False), repeating each duplicated row on the next line. Returns
    (text, truth) with truth = {'clean': the typed table with episode_id, '<fault>': sorted episode_ids, 'rates': rates}.
    Read it back with pd.read_csv(io.StringIO(text)). O(n) time and memory.
    🔬 Technical: faults are independent Bernoulli draws per admission: blank comorbidity count with probability
    p(admission type), age → 999 with 0.02, a label restyled (title case with spaces, upper case, or a trailing space,
    chosen uniformly) with 0.10 per column, prior_admissions = 0 → "none" with 0.20, ≥ 3 → "3+" always, a " days"
    suffix on los_days with 0.05, a repeated line with 0.03. The blank is missing at random given admission type, and
    independent of the count itself.

    Hand-derived: on a one-row table with prior_admissions 3 and every rate 0, the text has two lines (header, row),
    the row's prior_admissions reads "3+", and truth['prior_3plus'] == ['E00000'].
    """
    rates = {**RATES, **(rates or {})}
    rng = np.random.default_rng(seed)
    clean = df.reset_index(drop=True).copy()
    n = len(clean)
    clean.insert(0, "episode_id", [f"E{i:05d}" for i in range(n)])
    ep = clean["episode_id"].to_numpy()
    p_blank = clean["admission_type"].map(rates["blank_comorbidity"]).fillna(0).to_numpy(float)
    m = {"blank_comorbidity": rng.random(n) < p_blank, "age_999": rng.random(n) < rates["age_999"],
         "type_variant": rng.random(n) < rates["type_variant"], "dept_variant": rng.random(n) < rates["dept_variant"],
         "prior_none": (clean["prior_admissions"].to_numpy() == 0) & (rng.random(n) < rates["prior_none"]),
         "prior_3plus": clean["prior_admissions"].to_numpy() >= 3, "los_unit": rng.random(n) < rates["los_unit"],
         "duplicate": rng.random(n) < rates["duplicate"]}
    out = clean.astype(object)
    out["admit_date"] = clean["admit_date"].dt.strftime("%Y-%m-%d")
    out.loc[m["blank_comorbidity"], "comorbidity_count"] = None
    out.loc[m["age_999"], "age"] = 999
    out["admission_type"] = _variant(clean["admission_type"].to_numpy(), m["type_variant"], rng)
    out["department"] = _variant(clean["department"].to_numpy(), m["dept_variant"], rng)
    out.loc[m["prior_none"], "prior_admissions"] = "none"
    out.loc[m["prior_3plus"], "prior_admissions"] = "3+"
    out.loc[m["los_unit"], "los_days"] = [f"{v} days" for v in clean.loc[m["los_unit"], "los_days"]]
    out = out.iloc[np.repeat(np.arange(n), 1 + m["duplicate"].astype(int))]
    truth = {"clean": clean, **{k: sorted(ep[v].tolist()) for k, v in m.items()}, "rates": rates}
    return out.to_csv(index=False), truth


def practice_teams(practices, seed=SEED, rates=None):
    """GP practice codes → (a practice-to-community-team lookup with faults, the truth about each practice).

    🗣️ Plain: the directory that says which community nursing team covers each GP practice. Some codes are typed in
    lower case, a few practices are missing, a few appear twice under two teams (an old boundary and a new one), and a
    few are listed with the team box blank. The answer key holds every practice's real team.
    💻 Developer: one true team per code from TEAMS (default_rng(seed)); each practice gets at most one fault, drawn
    with LOOKUP_RATES. Returns (lookup DataFrame with columns practice_code, team; one row per practice, two for a
    duplicate, none for a missing one) and truth = {'team': {code: true team}, 'lower' | 'missing' | 'duplicate' |
    'blank': sorted codes}. O(p).
    🔬 Technical: faults are a categorical draw per practice with probabilities (0.08, 0.03, 0.02, 0.02, rest none). A
    duplicate's second row names a different team chosen uniformly from the other four, so the key is not unique and a
    many-to-one join assumption fails for it.

    Hand-derived: practice_teams(['P001'], rates={'lower': 1, 'missing': 0, 'duplicate': 0, 'blank': 0}) gives one row,
    practice_code 'p001', and truth['lower'] == ['P001'].
    """
    rates = {**LOOKUP_RATES, **(rates or {})}
    rng = np.random.default_rng(seed)
    codes = sorted(dict.fromkeys(practices))
    team = rng.choice(TEAMS, len(codes))
    kinds = ("lower", "missing", "duplicate", "blank")
    p = np.array([rates[k] for k in kinds] + [max(0.0, 1 - sum(rates[k] for k in kinds))])
    fault = rng.choice(len(p), len(codes), p=p / p.sum())
    rows = []
    for c, t, f in zip(codes, team, fault):
        if f == 1:
            continue
        rows.append((c.lower() if f == 0 else c, None if f == 3 else str(t)))
        if f == 2:
            rows.append((c, str(rng.choice([x for x in TEAMS if x != t]))))
    truth = {"team": dict(zip(codes, map(str, team))), **{k: [c for c, f in zip(codes, fault) if f == i] for i, k in enumerate(kinds)}}
    return pd.DataFrame(rows, columns=["practice_code", "team"]), truth


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def group_agg(keys, values) -> dict:
    """Split-apply-combine written in plain Python: for each key, the rows (size), the non-missing values (count),
    their sum and their mean.

    🗣️ Plain: sort the admission cards into piles by department, then for each pile count the cards, count the ones
    with the box filled in, add up the filled boxes and divide by how many were filled. A card whose department box is
    blank makes its own pile here; pandas leaves that pile out unless asked to keep it.
    💻 Developer: one pass with a dict of key → [size, count, sum]; None or NaN values are skipped for count, sum and
    mean but counted in size. Returns {key: {'size', 'count', 'sum', 'mean'}} in sorted key order (missing keys, as
    None, last). O(n) time, O(groups) memory. pandas: df.groupby(key, dropna=False)[col].agg(['size', 'count', 'sum',
    'mean']).
    🔬 Technical: for the partition {i : k_i = g}, size_g = |{i}|, count_g = |{i : v_i observed}|, sum_g = Σ over
    observed v_i (0 if none), mean_g = sum_g / count_g (NaN when count_g = 0). The mean is of the observed values
    only, so it equals the group's true mean only if the missing values average the same as the observed ones.

    Hand-derived: keys ['a', 'a', 'b', None], values [1, NaN, 4, 2] → a: size 2, count 1, sum 1, mean 1; b: size 1,
    count 1, sum 4, mean 4; None: size 1, count 1, sum 2, mean 2.
    """
    acc = {}
    for k, v in zip(keys, values):
        k = None if _missing(k) else k
        a = acc.setdefault(k, [0, 0, 0.0])
        a[0] += 1
        if not _missing(v):
            a[1] += 1
            a[2] += float(v)
    order = sorted((k for k in acc if k is not None), key=str) + ([None] if None in acc else [])
    return {k: {"size": acc[k][0], "count": acc[k][1], "sum": acc[k][2], "mean": acc[k][2] / acc[k][1] if acc[k][1] else float("nan")}
            for k in order}


def left_join(left, right, on) -> list:
    """A left join written in plain Python: every left row once for each right row with the same key, or once with the
    right's columns blank when no right row matches; '_merge' says which.

    🗣️ Plain: for each admission card, look its practice up in the directory and copy the team across. If the practice
    is listed twice, the card is copied twice, once per listing; if it is not listed, the team box stays blank. The
    note on each card says "found" or "not found", which a blank box alone cannot tell you.
    💻 Developer: index right by key (dict of key → rows), then for each left row emit {**l, **r, '_merge': 'both'} per
    match or {**l, right columns: None, '_merge': 'left_only'}. left and right are lists of dicts. O(n + m + output)
    time; output length Σ max(1, matches). pandas: left.merge(right, how='left', on=on, indicator=True).
    🔬 Technical: L ⟕ R = {l ∪ r : l ∈ L, r ∈ R, l.k = r.k} ∪ {l ∪ null : no r with r.k = l.k}. |L ⟕ R| = Σ_l max(1,
    |R_l.k|), which equals |L| for every L if and only if the key is unique in R (a many-to-one join). A missing key
    matches nothing (null ≠ null).

    Hand-derived: left [{k: 1}, {k: 2}, {k: 3}], right [{k: 1, t: 'A'}, {k: 1, t: 'B'}, {k: 2, t: None}] → 4 rows:
    (1, 'A', both), (1, 'B', both), (2, None, both), (3, None, left_only).
    """
    cols = list(dict.fromkeys(c for r in right for c in r if c != on))
    index = {}
    for r in right:
        if not _missing(r[on]):
            index.setdefault(r[on], []).append(r)
    out = []
    for row in left:
        hits = [] if _missing(row[on]) else index.get(row[on], [])
        if hits:
            out += [{**row, **{c: r.get(c) for c in cols}, "_merge": "both"} for r in hits]
        else:
            out.append({**row, **{c: None for c in cols}, "_merge": "left_only"})
    return out
