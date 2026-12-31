"""shared.methods.queries — SQL for the prescribing records (module 01, SQL, 01): the generator's long list split into
three tables (patients, prescriptions, conditions); one query, written as a chain of common table expressions (CTEs),
that filters, joins, aggregates and windows them into an adverse-event rate per drug pair and a score per held-out
patient; the same pipeline in pandas; a plain-Python reference that shares no code with either; and the generator's
own risk, the truth the score is checked against.

The SQL is standard (CTEs, ROW_NUMBER, COALESCE), so the same text runs on two engines: SQLite, which ships with
Python, and DuckDB (requirements/dev.txt), imported only when connect is asked for it. load_prescribing has no
return_truth; generator_risk is its mechanism written down from datasets/__init__.py (load_prescribing, the `ae =` line):
nsaid+warfarin, nsaid+doac and opioid+benzodiazepine always give an event, ssri+mirtazapine gives one with chance 0.6."""
from __future__ import annotations

import sqlite3
from itertools import combinations

import numpy as np
import pandas as pd

__all__ = ["prescribing_tables", "connect", "run_query", "pipeline_sql", "stage_counts", "pipeline_pandas", "pair_rates_python",
           "pair_rates_without", "generator_risk"]

SEED = 42
CERTAIN = (("nsaid", "warfarin"), ("doac", "nsaid"), ("benzodiazepine", "opioid"))   # always an adverse event
CHANCE = {("mirtazapine", "ssri"): 0.6}                                            # an adverse event with this chance
KEYS = {"patients": "patient_id", "prescriptions": "patient_id, drug"}              # what names one row of each table
TIES = {"asc": ", h.drug_a ASC, h.drug_b ASC", "desc": ", h.drug_a DESC, h.drug_b DESC", "none": ""}
# name → (step, SELECT); each reads only the tables and the CTEs named before it. {min_n} and {ties} are filled in.
STAGES = {
    "drugs": ("filter", "SELECT p.patient_id, p.adverse_event, r.drug FROM patients AS p "
                        "JOIN prescriptions AS r ON r.patient_id = p.patient_id WHERE p.split = 'derivation'"),
    "pairs": ("join", "SELECT a.patient_id, a.adverse_event, a.drug AS drug_a, b.drug AS drug_b FROM drugs AS a "
                      "JOIN drugs AS b ON b.patient_id = a.patient_id AND a.drug < b.drug"),
    "rates": ("aggregate", "SELECT drug_a, drug_b, COUNT(*) AS n, SUM(adverse_event) AS n_ae, AVG(adverse_event) AS ae_rate "
                           "FROM pairs GROUP BY drug_a, drug_b HAVING COUNT(*) >= {min_n}"),
    "held": ("join", "SELECT a.patient_id, a.drug AS drug_a, b.drug AS drug_b FROM patients AS p "
                     "JOIN prescriptions AS a ON a.patient_id = p.patient_id "
                     "JOIN prescriptions AS b ON b.patient_id = p.patient_id AND a.drug < b.drug WHERE p.split = 'held_out'"),
    "ranked": ("window", "SELECT h.patient_id, h.drug_a, h.drug_b, r.ae_rate, ROW_NUMBER() OVER (PARTITION BY h.patient_id "
                         "ORDER BY r.ae_rate DESC{ties}) AS k FROM held AS h "
                         "JOIN rates AS r ON r.drug_a = h.drug_a AND r.drug_b = h.drug_b"),
    "scores": ("CTE", "SELECT p.patient_id, p.age_band, p.adverse_event, COALESCE(k.ae_rate, 0.0) AS score, k.drug_a, k.drug_b "
                      "FROM patients AS p LEFT JOIN ranked AS k ON k.patient_id = p.patient_id AND k.k = 1 "
                      "WHERE p.split = 'held_out'"),
}


def prescribing_tables(df, held_out: float = 0.3, seed: int = SEED) -> dict:
    """load_prescribing(as_frame=True)'s long list → three tables, the way a hospital database would hold them.

    🗣️ Plain: the generator writes one line per item on a patient's record: each drug and each condition, with the
    patient's age band and whether they had an adverse event repeated on every line. A database keeps one card per
    patient (age band, adverse event, and whether the patient is used to learn from or kept back to test on), one
    line per drug and one line per condition, so nothing is written twice.
    💻 Developer: patients = df.groupby('patient_id').agg(first age_band, first adverse_event) plus split, drawn with
    numpy default_rng(seed): 'held_out' with probability held_out, else 'derivation'; prescriptions = rows with
    kind == 'drug' (patient_id, drug); conditions = kind == 'condition' with the 'cond:' prefix cut. O(n) time and
    memory. Returns {'patients', 'prescriptions', 'conditions'}.
    🔬 Technical: a lossless decomposition into third normal form: age_band and adverse_event depend on patient_id
    alone, so they move to the patients relation; prescriptions and conditions are many-to-one on patient_id. The
    split is a Bernoulli(held_out) draw per patient, independent of every column.

    Hand-derived: a long list of patient 0 (age 18-39, no event: drug nsaid, condition cond:pain) and patient 1 (age
    80+, event: drugs doac and nsaid) gives 2 patients, 3 prescriptions and 1 condition, 'pain'.
    """
    df = df.reset_index(drop=True)
    pt = df.groupby("patient_id", as_index=False, sort=True).agg(age_band=("age_band", "first"),
                                                                 adverse_event=("adverse_event", "first"))
    pt["split"] = np.where(np.random.default_rng(seed).random(len(pt)) < 1 - held_out, "derivation", "held_out")
    rx = df.loc[df.kind == "drug", ["patient_id", "item"]].rename(columns={"item": "drug"}).reset_index(drop=True)
    cx = df.loc[df.kind == "condition", ["patient_id", "item"]].rename(columns={"item": "condition"}).reset_index(drop=True)
    cx["condition"] = cx["condition"].str.removeprefix("cond:")
    return {"patients": pt, "prescriptions": rx, "conditions": cx}


def connect(tables: dict, engine: str = "sqlite", keys: bool = False, threads: int | None = None):
    """Load the tables into a new in-memory database, SQLite or DuckDB, and return the connection.

    🗣️ Plain: copy the three sets of cards into a filing cabinet that answers questions written in SQL. There are two
    makes of cabinet, SQLite and DuckDB. With keys, the cabinet also gets an index: a sorted list of patient numbers
    that says where each patient's cards are.
    💻 Developer: engine 'sqlite': sqlite3.connect(':memory:'), then DataFrame.to_sql(name, con, index=False) for each
    table. Engine 'duckdb': duckdb.connect(':memory:'), then register the DataFrame and CREATE TABLE name AS SELECT *.
    keys=True adds CREATE UNIQUE INDEX on patients(patient_id) and prescriptions(patient_id, drug), so a repeated row
    raises. threads caps DuckDB's worker threads (None: one per core); SQLite runs a query on one thread and ignores
    it. Memory O(rows); nothing is written to disk; the database ends with con. Query either with run_query.
    🔬 Technical: pandas maps int64 → INTEGER / BIGINT, float64 → REAL / DOUBLE, str → TEXT / VARCHAR. SQLite types are
    per value (type affinity) and its rows sit in B-trees; DuckDB types are per column and its tables are stored by
    column. Without keys no index is built, and SQLite's planner may build automatic ones for the length of a query.

    Hand-derived: connect({'t': DataFrame({'a': [1, 2]})}) answers SELECT COUNT(*) FROM t with 2 on both engines; with
    keys=True, a prescriptions table listing (1, 'nsaid') twice is refused.
    """
    if engine == "sqlite":
        con = sqlite3.connect(":memory:")
        for name, t in tables.items():
            t.to_sql(name, con, index=False)
    elif engine == "duckdb":
        import duckdb  # only this engine needs it

        con = duckdb.connect(":memory:", config={"threads": threads} if threads else {})
        for name, t in tables.items():
            con.register("_frame", t)
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM _frame")
            con.unregister("_frame")
    else:
        raise ValueError(f"engine must be 'sqlite' or 'duckdb', not {engine!r}")
    for name, cols in KEYS.items():
        if keys and name in tables:
            con.execute(f"CREATE UNIQUE INDEX key_{name} ON {name} ({cols})")
    return con


def run_query(con, sql: str) -> pd.DataFrame:
    """Run one SQL query on a connection from connect, whichever engine it is, and return a DataFrame.

    🗣️ Plain: hand the same written request to either cabinet and get the answer back as a table.
    💻 Developer: pd.read_sql_query(sql, con) for SQLite; con.execute(sql).df() for DuckDB, which hands over whole
    columns. The rows come back in no promised order unless the query ends in ORDER BY: sort before comparing.
    🔬 Technical: NULL → NaN on both. DuckDB's SUM of BIGINT is HUGEINT, which reaches pandas as float64 where SQLite
    gives int64: compare values, not dtypes.

    Hand-derived: on t with a = 1, 2, SELECT COUNT(*), SUM(a), AVG(a), NULL gives 2, 3, 1.5 and a blank on both.
    """
    return pd.read_sql_query(sql, con) if isinstance(con, sqlite3.Connection) else con.execute(sql).df()


def pipeline_sql(upto: str = "scores", min_n: int = 20, tiebreak: str = "asc", stored_rates: bool = False) -> str:
    """The pipeline as one SQL query: WITH every stage up to `upto` as a CTE, then SELECT * FROM `upto`.

    🗣️ Plain: one written request, in steps that each build on the last: keep the drug lines of the patients we learn
    from (filter); list every pair of drugs each of them takes (join); for each pair, count the patients and the
    adverse events (aggregate); for each patient kept back, find their riskiest pair (window); and give every kept-back
    patient a score, 0 when they hold no pair seen in at least min_n patients (CTE). With stored_rates the first three
    steps are left out: the rates were worked out earlier and kept in a table, and the request only scores.
    💻 Developer: stages in STAGES order: drugs → pairs → rates → held → ranked → scores. min_n is the HAVING floor;
    tiebreak 'asc' or 'desc' orders tied pairs by name inside ROW_NUMBER, so the pair named is reproducible; 'none'
    leaves the choice among tied pairs to the engine. Run with run_query(con, pipeline_sql(...)). The self-join emits Σ k_i(k_i − 1)/2 rows for k_i drugs per patient.
    stored_rates=True starts the chain at held and reads `rates` from a table of that name, filled once by
    con.execute('CREATE TABLE rates AS ' + pipeline_sql('rates', min_n)): min_n acts there, not in the scoring query, and
    upto must be held, ranked or scores.
    🔬 Technical: rates = γ_{a,b; COUNT, SUM, AVG}(σ_{a<b}(D ⋈_{patient_id} D)) with D = σ_{split=derivation}(P ⋈ R);
    score_i = max over the pairs patient i holds of the derivation rate, 0 if none (LEFT JOIN and COALESCE); AVG of a
    0/1 column is the share with an event. Standard SQL; no engine-specific function. The scores depend on the
    derivation patients only through the rates relation, so storing it changes the plan and the time, not the answer.

    Hand-derived: on the eight patients of test_queries_pipeline_sql (derivation {nsaid, warfarin} event, {doac, nsaid,
    opioid} event, {nsaid, opioid}, {nsaid, opioid, paracetamol}, {paracetamol, warfarin}; held out {doac, nsaid,
    opioid}, {nsaid, opioid}, {doac, warfarin}) with min_n 1: 7 pairs, nsaid+opioid 1 event in 3 (0.333); scores 1.0
    (doac+nsaid; doac+opioid if tiebreak 'desc'; either if 'none'), 0.333 and 0.0 with no pair. With those 7 rates
    stored, stored_rates=True gives the same three scores and pairs; with the doac+nsaid row deleted from the table, the
    first patient still scores 1.0, now for doac+opioid.
    """
    names = list(STAGES)[: list(STAGES).index(upto) + 1]
    if stored_rates:
        names = [s for s in names if s in ("held", "ranked", "scores")]
        if not names:
            raise ValueError(f"stored_rates leaves only the scoring stages held, ranked and scores, not {upto!r}")
    ctes = ",\n".join(f"{k} AS (\n  {STAGES[k][1].format(min_n=int(min_n), ties=TIES[tiebreak])})" for k in names)
    return f"WITH {ctes}\nSELECT * FROM {upto}"


def stage_counts(con, min_n: int = 20) -> pd.DataFrame:
    """Rows, and distinct patients where the stage has a patient_id, after each stage of pipeline_sql.

    🗣️ Plain: after each step, count the lines on the table and the different patients they belong to. A step that
    copies a patient's lines makes more lines but not more patients; a step that loses patients shows it here.
    💻 Developer: for each stage s: SELECT COUNT(*), COUNT(DISTINCT patient_id) FROM (pipeline_sql(s)). One query per
    stage, each re-running the stages before it. Returns DataFrame(stage, step, rows, patients); patients is NaN for
    'rates', which has no patient_id. con is either engine's: execute(...).fetchone() works on both (in DuckDB it is the
    relation that con.sql(...) returns that has no fetchone).
    🔬 Technical: |σ(R)| ≤ |R|; |D ⋈ D| = Σ_i k_i² before the a < b filter; |γ(X)| = number of distinct keys; a LEFT
    JOIN keeps |left| rows when the right side has one row per key (k = 1).

    Hand-derived: on the eight patients of test_queries_pipeline_sql with min_n 1: drugs 12 rows, 5 patients; pairs 9,
    5; rates 7; held 5, 3; ranked 4, 2; scores 3, 3.
    """
    out = []
    for s, (step, _) in STAGES.items():
        who = "COUNT(DISTINCT patient_id)" if s != "rates" else "NULL"
        r, p = con.execute(f"SELECT COUNT(*), {who} FROM ({pipeline_sql(s, min_n)})").fetchone()
        out.append({"stage": s, "step": step, "rows": r, "patients": np.nan if p is None else p})
    return pd.DataFrame(out)


def pipeline_pandas(tables: dict, min_n: int = 20, tiebreak: str = "asc") -> dict:
    """The same pipeline in pandas: each SQL stage as merge, boolean filter, groupby or sort, kept by name.

    🗣️ Plain: the same steps as the SQL request, done with the table tools of pandas, so the two answers can be laid
    side by side.
    💻 Developer: drugs = patients[derivation].merge(prescriptions); pairs = drugs.merge(drugs, on='patient_id')
    filtered to drug_a < drug_b; rates = pairs.groupby([drug_a, drug_b]).agg(size, sum, mean) with n ≥ min_n; held
    likewise for held-out patients; ranked = held.merge(rates) sorted by (patient_id, ae_rate desc, drug_a, drug_b),
    k = cumcount() + 1; scores = held-out patients.merge(ranked[k == 1], how='left'), score = ae_rate.fillna(0).
    Returns {stage: DataFrame}. Memory is the pair table, Σ k_i(k_i − 1)/2 rows, held at once.
    🔬 Technical: merge is an inner equi-join unless how='left'; groupby drops no key here (no NaN keys); a stable sort
    with the drug names as last keys makes the row picked at k = 1 deterministic among tied rates.

    Hand-derived: on the eight patients of test_queries_pipeline_sql with min_n 1, the same 7 pairs, counts and scores
    as pipeline_sql.
    """
    pt, rx = tables["patients"], tables["prescriptions"]
    asc = tiebreak == "asc"

    def pairs_of(d):
        p = d.merge(d[["patient_id", "drug"]], on="patient_id", suffixes=("_a", "_b"))
        return p[p.drug_a < p.drug_b].reset_index(drop=True)

    drugs = pt.loc[pt.split == "derivation", ["patient_id", "adverse_event"]].merge(rx, on="patient_id")
    pairs = pairs_of(drugs)
    rates = pairs.groupby(["drug_a", "drug_b"], as_index=False).agg(n=("adverse_event", "size"), n_ae=("adverse_event", "sum"),
                                                                     ae_rate=("adverse_event", "mean"))
    rates = rates[rates.n >= min_n].reset_index(drop=True)
    held = pairs_of(pt.loc[pt.split == "held_out", ["patient_id"]].merge(rx, on="patient_id"))
    ranked = held.merge(rates[["drug_a", "drug_b", "ae_rate"]], on=["drug_a", "drug_b"])
    ranked = ranked.sort_values(["patient_id", "ae_rate", "drug_a", "drug_b"], ascending=[True, False, asc, asc], kind="stable")
    ranked["k"] = ranked.groupby("patient_id").cumcount() + 1
    scores = pt.loc[pt.split == "held_out", ["patient_id", "age_band", "adverse_event"]].merge(
        ranked.loc[ranked.k == 1, ["patient_id", "ae_rate", "drug_a", "drug_b"]], on="patient_id", how="left")
    scores.insert(3, "score", scores.pop("ae_rate").fillna(0.0))
    return {"drugs": drugs, "pairs": pairs, "rates": rates, "held": held, "ranked": ranked.reset_index(drop=True), "scores": scores}


def pair_rates_python(patient_rows, drug_rows, min_n: int = 20) -> dict:
    """The rates stage in plain Python, sharing no code with SQL or pandas: (drug_a, drug_b) → (n, n_ae).

    🗣️ Plain: sort the drug lines into one pile per patient we learn from, list each pile's pairs, and keep a tally
    for each pair: one mark per patient holding it, one more mark if that patient had an event.
    💻 Developer: patient_rows yields (patient_id, age_band, adverse_event, split) and drug_rows (patient_id, drug), as
    DataFrame.itertuples(index=False) does. Dict of patient → set of drugs; for each derivation patient,
    itertools.combinations(sorted(drugs), 2) adds 1 to n and adverse_event to n_ae. Keeps pairs with n ≥ min_n.
    O(Σ k_i²) time, O(pairs) memory.
    🔬 Technical: n_ab = |{i : {a, b} ⊆ D_i}|, n_ae_ab = Σ_{i : {a,b} ⊆ D_i} y_i; the rate n_ae/n is the empirical
    P(event | holds a and b). A drug listed twice for one patient counts once here (a set), but twice in a SQL join.

    Hand-derived: on the eight patients of test_queries_pipeline_sql with min_n 1, 7 pairs and ('nsaid', 'opioid') →
    (3, 1).
    """
    meta = {r[0]: (r[2], r[3]) for r in patient_rows}
    held = {}
    for pid, drug in drug_rows:
        if meta[pid][1] == "derivation":
            held.setdefault(pid, set()).add(drug)
    tally = {}
    for pid, drugs in held.items():
        for pair in combinations(sorted(drugs), 2):
            n, n_ae = tally.get(pair, (0, 0))
            tally[pair] = (n + 1, n_ae + int(meta[pid][0]))
    return {k: v for k, v in sorted(tally.items()) if v[0] >= min_n}


def pair_rates_without(tables: dict, exclude=CERTAIN) -> pd.DataFrame:
    """The rates stage again, over the derivation patients who hold none of the excluded pairs.

    🗣️ Plain: a pair with no effect of its own can look harmful when the people taking it often take a harmful pair as well. Set those
    people aside, count again, and see which pairs still come with adverse events.
    💻 Developer: drop every patient whose drug set contains a pair in exclude (default CERTAIN, the generator's three
    pairs that always give an event), then pipeline_pandas(...)['rates'] with min_n 1. Returns DataFrame(drug_a,
    drug_b, n, n_ae, ae_rate); a pair nobody is left holding has no row. O(Σ k_i²) time and memory.
    🔬 Technical: the empirical P(y = 1 | {a, b} ⊆ D, no c ∈ exclude with c ⊆ D): the pair's rate conditional on
    having none of the excluded causes. It removes confounding by those pairs only; a pair often held with ssri +
    mirtazapine keeps that pair's share of events.

    Hand-derived: on the eight patients of test_queries_pipeline_sql, derivation patients 1 and 2 hold a certain pair;
    without them nsaid+opioid goes from 1 event in 3 to 0 in 2, and doac+opioid has no holder left.
    """
    held = tables["prescriptions"].groupby("patient_id").drug.agg(set)
    out = [i for i, d in held.items() if any(set(c) <= d for c in exclude)]
    pt = tables["patients"]
    return pipeline_pandas({**tables, "patients": pt[~pt.patient_id.isin(out)]}, min_n=1)["rates"]


def generator_risk(drugs) -> float:
    """The generator's own chance of an adverse event for a patient holding these drugs: the truth a score aims at.

    🗣️ Plain: the rule the made-up data were built with: anyone taking an NSAID with warfarin, an NSAID with a DOAC, or
    an opioid with a benzodiazepine has an adverse event; anyone taking an SSRI with mirtazapine has one 6 times in 10;
    nobody else has one.
    💻 Developer: set(drugs); 1.0 if any CERTAIN pair is a subset; else 0.6 if ('mirtazapine', 'ssri') is; else 0.0.
    O(1) per patient.
    🔬 Technical: P(Y = 1 | D) = 1 if ∃ c ∈ CERTAIN, c ⊆ D; 0.6 if {ssri, mirtazapine} ⊆ D; 0 otherwise
    (datasets/__init__.py, load_prescribing). Any score of D alone has AUC at most that of this risk.

    Hand-derived: {nsaid, warfarin} → 1.0; {ssri, mirtazapine} → 0.6; {ssri, mirtazapine, opioid, benzodiazepine} →
    1.0; {nsaid, paracetamol} → 0.0.
    """
    d = set(drugs)
    if any(set(c) <= d for c in CERTAIN):
        return 1.0
    return max([p for c, p in CHANCE.items() if set(c) <= d], default=0.0)
