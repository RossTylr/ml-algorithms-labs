"""shared.methods.pipelines — extract, transform, load for a daily vitals feed (module 03, Pipelines, 01): a raw feed
rendered from datasets.load_vitals with the faults a ward feed carries; the three steps that turn it into an hourly
table (extract; transform: unit-convert, gap-fill; load: validate against a contract, then write keyed by patient and
hour); the partial NEWS2 flag that reads the table; and a digest that says whether two stores hold the same rows.

No generator in datasets/ emits a raw feed with units, lost messages or device error codes, so `raw_feed` renders the
vitals table as one, and every parameter of it is an assumption (MONITORS, FAULTS, LIMITS below). The vitals table's
own values, its sensor faults (spike, stuck, dropout) included, are the truth the pipeline should deliver: they are
what the monitors measured. Each raw line is one observation:

    patient_id  taken             code  value  unit
    P0007       2024-03-01 14:00  TEMP  98.24  [degF]
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from . import streams as sm

__all__ = ["raw_feed", "extract", "convert_units", "gap_fill", "contract", "validate", "etl", "etl_days", "load", "digest",
           "news2", "agreement"]

SEED = 42
START = pd.Timestamp("2024-03-01")          # load_vitals' first hour
VITALS = ("hr", "rr", "spo2", "sbp", "temp")  # streams.CODES order: HR, RR, SPO2, SBP, TEMP
KEY = ["patient_id", "hour"]
CANON = {"hr": "/min", "rr": "/min", "spo2": "%", "sbp": "mm[Hg]", "temp": "Cel"}
DIGITS = {"hr": 0, "rr": 0, "spo2": 1, "sbp": 0, "temp": 1}
# ASSUMED: the monitor model each patient is on. A sends every vital in the canonical unit; B sends temperature in
# degrees Fahrenheit ('[degF]', 2 dp); C sends SpO2 as a fraction ('ratio', 3 dp)
MONITORS = {"A": 0.60, "B": 0.25, "C": 0.15}
# ASSUMED: each message lost in transit with probability `lost`; each SpO2 reading replaced by the oximeter error code
# 127 (sent with unit '%') with probability `code_127`
FAULTS = {"lost": 0.05, "code_127": 0.01}
# ASSUMED: the contract's plausible range for each vital, closed at both ends, in canonical units
LIMITS = {"hr": (20, 250), "rr": (4, 60), "spo2": (50, 100), "sbp": (40, 300), "temp": (25.0, 45.0)}
TO_CANON = {"temp": {"Cel": None, "[degF]": lambda x: (x - 32) * 5 / 9},
            "spo2": {"%": None, "ratio": lambda x: x * 100}}


def raw_feed(vitals, day: int, seed: int = SEED, lost: float = FAULTS["lost"], code_127: float = FAULTS["code_127"],
             monitors=None, mislabel_from: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One day's raw feed, as text lines from the bedside monitors, and the values the monitors measured (the truth).

    🗣️ Plain: what the hospital's computer actually receives for one day: one line per reading, with the patient, the
    time, which vital sign, the number as text and its unit. Patients on monitor B send temperature in degrees
    Fahrenheit, those on monitor C send oxygen saturation (SpO2) as a fraction (0.965 for 96.5%). Some lines never
    arrive, and now and then the oximeter sends the number 127, an error code, in place of a reading. A reading the
    monitor itself missed arrives with an empty value. If `mislabel_from` is set, monitor C's fractions arrive labelled
    '%' from that day on, as after a firmware update.
    💻 Developer: monitor per patient ~ rng(seed).choice(MONITORS) (the same every day); rows of `vitals` with hour in
    [24·day, 24·day + 24) melted to one line per (patient, hour, vital); temperature → °F (2 dp) for B, SpO2 → /100 (3 dp)
    for C; then rng([seed, day]) draws, in this order, the 127 codes (SpO2 lines with a value) and the lost lines. Values
    are strings, '' for NaN. Returns (raw[patient_id 'P0007', taken 'YYYY-MM-DD HH:MM', code, value, unit],
    truth[patient_id, hour, hr, rr, spo2, sbp, temp, monitor], plus fault_type when `vitals` has it). O(24·P·5) for
    P patients.
    🔬 Technical: each line i carries the measured value xᵢ under a known affine map uᵢ (identity, °C → °F, or ×1/100),
    rounded so that the inverse map and rounding to the vital's recorded digits returns xᵢ exactly. Loss and the error
    code are independent Bernoulli draws per line, missing completely at random; a lost 127 is lost.

    Hand-derived: a vitals table with one patient on monitor B (monitors={'B': 1}) at hour 0, temp 37.0, gives a TEMP
    line '98.60' '[degF]' at '2024-03-01 00:00'; on monitor C, SpO2 96.5 gives '0.965' 'ratio', and with
    mislabel_from=0 '0.965' '%'; with code_127=1 every SpO2 line reads '127' '%'; with lost=1 the feed is empty.
    """
    monitors = MONITORS if monitors is None else monitors
    pids = np.sort(vitals["patient_id"].unique())
    model = dict(zip(pids, np.random.default_rng(seed).choice(list(monitors), len(pids), p=list(monitors.values()))))
    d = vitals[(vitals["hour"] >= 24 * day) & (vitals["hour"] < 24 * (day + 1))]
    truth = d[KEY + list(VITALS) + [c for c in ("fault_type",) if c in d]].sort_values(KEY).reset_index(drop=True)
    truth["monitor"] = truth["patient_id"].map(model)
    long = truth.melt(id_vars=KEY, value_vars=list(VITALS), var_name="vital", value_name="x")
    long["vital"] = pd.Categorical(long["vital"], VITALS)
    long = long.sort_values(KEY + ["vital"]).reset_index(drop=True)
    vital, x, mon = long["vital"].astype(str).to_numpy(), long["x"].to_numpy(float), long["patient_id"].map(model).to_numpy()
    unit = np.array([CANON[v] for v in vital], dtype=object)
    digits = np.array([DIGITS[v] for v in vital])
    fahr, frac = (mon == "B") & (vital == "temp"), (mon == "C") & (vital == "spo2")
    x = np.where(fahr, np.round(x * 9 / 5 + 32, 2), np.where(frac, np.round(x / 100, 3), x))
    unit[fahr], digits[fahr] = "[degF]", 2
    unit[frac], digits[frac] = ("%" if mislabel_from is not None and day >= mislabel_from else "ratio"), 3
    g = np.random.default_rng([seed, day])
    err = (vital == "spo2") & ~np.isnan(x) & (g.random(len(x)) < code_127)
    x, unit[err], digits[err] = np.where(err, 127.0, x), "%", 0
    keep = g.random(len(x)) >= lost
    text = np.array(["" if np.isnan(v) else f"{v:.{k}f}" for v, k in zip(x, digits)], dtype=object)
    taken = (START + pd.to_timedelta(long["hour"].to_numpy(), unit="h")).strftime("%Y-%m-%d %H:%M")
    raw = pd.DataFrame({"patient_id": [f"P{p:04d}" for p in long["patient_id"]], "taken": taken,
                        "code": [v.upper() for v in vital], "value": text, "unit": unit})
    return raw[keep].reset_index(drop=True), truth


def extract(raw: pd.DataFrame) -> pd.DataFrame:
    """Extract: parse the raw lines into one row per patient-hour, numbers as numbers, units kept alongside.

    🗣️ Plain: reads each line of text and files it in a table with one row per patient per hour and one column per
    vital sign. A blank value becomes a blank cell (not a zero). Temperature and SpO2 keep their unit next to them,
    because the next step needs it. Nothing is changed or judged yet.
    💻 Developer: patient 'P0007' → 7; taken → whole hours since START via pd.to_datetime(format='%Y-%m-%d %H:%M');
    value → pd.to_numeric(errors='coerce'); DataFrame.pivot(index=[patient_id, hour], columns=code) for values and for
    the temp and SpO2 units. Raises on two lines for the same patient, hour and vital. O(n log n) for the pivot.
    🔬 Technical: a bijection from the set of lines to cells (p, h, v) of a partial table; cells with no line are
    absent rows or NaN. Coercion maps '' and any non-numeric text to NaN, so a malformed value becomes a blank here and
    is not distinguished from a dropout.

    Hand-derived: lines ('P0003', '2024-03-02 05:00', 'TEMP', '98.60', '[degF]') and ('P0003', '2024-03-02 05:00',
    'SPO2', '', '%') give one row: patient_id 3, hour 29, temp 98.6, temp_unit '[degF]', spo2 NaN, the other vitals NaN.
    """
    t = pd.to_datetime(raw["taken"], format="%Y-%m-%d %H:%M")
    df = pd.DataFrame({"patient_id": raw["patient_id"].str[1:].astype(int),
                       "hour": ((t - START) // pd.Timedelta(hours=1)).astype(int),
                       "vital": raw["code"].str.lower(), "value": pd.to_numeric(raw["value"], errors="coerce"),
                       "unit": raw["unit"]})
    wide = df.pivot(index=KEY, columns="vital", values="value").reindex(columns=list(VITALS))
    units = df.pivot(index=KEY, columns="vital", values="unit").reindex(columns=list(TO_CANON))
    out = wide.join(units.add_suffix("_unit")).reset_index()
    out.columns.name = None
    return out


def convert_units(table: pd.DataFrame) -> pd.DataFrame:
    """Transform, step 1: every temperature to °C and every SpO2 to %, relabelling each converted cell's unit.

    🗣️ Plain: puts every reading on one scale. A temperature labelled Fahrenheit becomes Celsius (98.6 °F is 37.0 °C);
    an SpO2 labelled as a fraction becomes a percentage (0.965 is 96.5%). Each converted reading's label is changed to
    the new unit, so running the step a second time changes nothing. A unit the step does not know stops it with a
    message rather than being guessed. It trusts the label: a fraction labelled '%' stays a fraction.
    💻 Developer: for temp: rows with temp_unit '[degF]' → round((x − 32)·5/9, 1), label 'Cel'; for spo2: rows with
    spo2_unit 'ratio' → round(100x, 1), label '%'; any other non-blank label raises ValueError. Returns a copy. O(n).
    🔬 Technical: x ↦ a·x + b per (vital, unit), chosen by the label, then rounding to the vital's recorded digits. The
    step is idempotent, c(c(T)) = c(T), because its image holds only canonical labels, on which c is the identity.
    Without the relabelling it is not: a °F reading converted twice, 98.6 → 37.0 → 2.8.

    Hand-derived: temp 98.6 '[degF]' → 37.0 'Cel'; 98.24 '[degF]' → 36.8; spo2 0.965 'ratio' → 96.5 '%'; spo2 0.95
    labelled '%' stays 0.95; temp_unit 'K' raises ValueError; convert_units(convert_units(T)) equals convert_units(T).
    """
    out = table.copy()
    for v, rules in TO_CANON.items():
        u = out[f"{v}_unit"]
        bad = u.notna() & ~u.isin(list(rules))
        if bad.any():
            raise ValueError(f"{v}_unit: {int(bad.sum())} row(s) in unknown unit(s) {sorted(set(u[bad]))}")
        for label, f in rules.items():
            m = (u == label).to_numpy()
            if f is not None and m.any():
                out.loc[m, v] = np.round(f(out.loc[m, v].to_numpy(float)), DIGITS[v])
                out.loc[m, f"{v}_unit"] = CANON[v]
    return out


def gap_fill(table: pd.DataFrame, day: int, limit: int = 2) -> tuple[pd.DataFrame, np.ndarray]:
    """Transform, step 2: one row for every patient and every hour of the day; a blank carries the patient's last
    reading forward for at most `limit` hours.

    🗣️ Plain: makes sure every patient has a row for every hour of the day. Where a reading is blank (lost, or missed
    by the monitor), it copies that patient's last reading forward, as a nurse might write "as before", but only for up
    to two hours; a longer gap stays blank. It never looks back into the day before, so each day's run stands alone.
    💻 Developer: requires canonical units (raises otherwise) and drops the unit columns; reindex to
    MultiIndex.from_product([patients in the table, hours 24·day … 24·day + 23]); groupby(patient).ffill(limit=limit)
    per vital. Returns (table[patient_id, hour, hr, rr, spo2, sbp, temp], filled), filled an n × 5 boolean array of
    the cells it wrote. O(P·24·5).
    🔬 Technical: last observation carried forward with horizon L: x̂(p, h) = x(p, h − k) for the least k ≤ L with
    x(p, h − k) observed and h − k in the same day, else NaN. Unbiased only if the vital does not drift within L hours;
    it lags any trend by up to L hours. The output depends on the day's lines alone.

    Hand-derived: one patient, day 0, hr 80 at hour 0, blank at hours 1–3, 90 at hour 4: with limit 2, hr reads 80, 80,
    80, NaN, 90 for hours 0–4, filled at hours 1 and 2 only, and hours 5–23 read 90, 90, then NaN.
    """
    units = [f"{v}_unit" for v in TO_CANON if f"{v}_unit" in table]
    for c in units:
        bad = table[c].notna() & (table[c] != CANON[c[:-5]])
        if bad.any():
            raise ValueError(f"{c}: convert units before filling ({int(bad.sum())} row(s) not {CANON[c[:-5]]!r})")
    idx = pd.MultiIndex.from_product([np.sort(table["patient_id"].unique()), np.arange(24 * day, 24 * (day + 1))],
                                     names=KEY)
    vit = table.drop(columns=units).set_index(KEY).reindex(idx)[list(VITALS)].astype(float)
    out = vit.groupby(level="patient_id").ffill(limit=limit)
    filled = (vit.isna() & out.notna()).to_numpy()
    return out.reset_index(), filled


def contract(limits=None):
    """Load, step 1: the data contract, as a pandera schema: the columns, their types, each vital's plausible range,
    and one row per patient-hour.

    🗣️ Plain: a written promise about what the table must look like before it goes into the store the ward reads:
    exactly these columns; patient and hour are whole numbers; each vital, when present, lies in a range a living
    patient can have (SpO2, the share of the blood's oxygen carriers that are loaded, can never exceed 100%; here it
    must also be at least 50%); and no patient has two rows for the same hour. A blank is allowed: missing is not wrong.
    💻 Developer: pandera.pandas.DataFrameSchema({patient_id: Column(int, ge(0)), hour: Column(int, ge(0)), each vital:
    Column(float, in_range(lo, hi), nullable=True)}, unique=[patient_id, hour], strict=True). schema.validate(df,
    lazy=True) checks every rule and raises SchemaErrors listing every failing cell. O(n) per check.
    🔬 Technical: a predicate on tables, the conjunction of a type for each column, a closed interval Iᵥ = [lo, hi]
    for each vital's non-missing values (LIMITS, ASSUMED), and a key constraint on (patient_id, hour). It tests
    membership in a set of plausible values, not equality with the measured value: x ∈ Iᵥ for a wrong x passes.

    Hand-derived: a table with spo2 127.0 fails in_range(50, 100) at that row; spo2 0.95 fails; spo2 NaN and 96.5 pass;
    two rows for patient 0 at hour 0 fail the uniqueness rule at both rows.
    """
    import pandera.pandas as pa
    limits = LIMITS if limits is None else limits
    cols = {"patient_id": pa.Column(int, pa.Check.ge(0)), "hour": pa.Column(int, pa.Check.ge(0))}
    cols |= {v: pa.Column(float, pa.Check.in_range(lo, hi), nullable=True) for v, (lo, hi) in limits.items()}
    return pa.DataFrameSchema(cols, unique=KEY, strict=True)


def validate(table: pd.DataFrame, schema=None, policy: str = "quarantine") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, step 1 applied: check a table against the contract and act on what fails, by policy.

    🗣️ Plain: checks the table against the contract and writes down everything that breaks it (the failure log):
    each reading out of its range, each patient-hour with two rows, and any column of the wrong kind, missing or not
    in the contract. Then it does one of three things. 'off': lets everything through and only keeps the log.
    'quarantine': blanks each reading out of its range, so it cannot be scored, and lets the rest through; a table
    with any other failure (two rows for one hour, a wrong, missing or extra column) is refused whole. 'reject':
    refuses the whole day's table if anything fails, so nothing is loaded.
    💻 Developer: schema.validate(table, lazy=True); on SchemaErrors, log = failure_cases → [patient_id, hour, column,
    value, check], one row per failure: per failing cell, both rows of a duplicated key, and one row with patient_id
    and hour NaN for a failure of the whole table (wrong dtype, missing or extra column; pandera gives it no row
    index). quarantine: table.loc[row, column] = NaN for every in_range failure, or the empty table if any failure is
    not an in_range one. Returns (table to load, possibly empty; log). O(n).
    🔬 Technical: with A the set of failures, 'off' returns T, 'quarantine' returns T with A set to NaN if every
    failure in A is a range failure and ∅ otherwise (a duplicate key, a wrong type, a missing or extra column),
    'reject' returns T if A = ∅ else ∅. Only 'off' can load a value outside its range or a table of the wrong shape.

    Hand-derived: rows (patient 0, hour 0, spo2 96.0) and (0, 1, spo2 127.0): 'off' loads both rows and logs one
    failure, spo2 127.0 at hour 1; 'quarantine' loads both with spo2 [96.0, NaN]; 'reject' loads no row. The same two
    rows with hour stored as float (0.0, 1.0) log the dtype failure with patient_id and hour NaN, and 'quarantine' and
    'reject' both load no row; an extra column does the same.
    """
    import pandera.pandas as pa
    schema = contract() if schema is None else schema
    cols = ["patient_id", "hour", "column", "value", "check"]
    try:
        schema.validate(table, lazy=True)
        log = pd.DataFrame(columns=cols)
    except pa.errors.SchemaErrors as e:
        fc = e.failure_cases.reset_index(drop=True)
        at = fc["index"].dropna()                                   # failures tied to a row; the rest are table-wide
        rows = table.loc[at.to_numpy()]
        key = pd.DataFrame({k: rows[k].to_numpy() if k in rows else np.nan for k in KEY}, index=at.index).reindex(fc.index)
        log = pd.DataFrame({"patient_id": key["patient_id"].to_numpy(), "hour": key["hour"].to_numpy(),
                            "column": fc["column"].to_numpy(), "value": fc["failure_case"].to_numpy(),
                            "check": fc["check"].astype(str).to_numpy()})
    if policy == "off" or log.empty:
        return table, log
    if policy == "reject" or not log["check"].str.startswith("in_range").all():
        return table.iloc[:0], log
    out = table.copy()
    for c, g in log.groupby("column"):
        out.loc[out.set_index(KEY).index.isin(pd.MultiIndex.from_frame(g[KEY])), c] = np.nan
    return out, log


def etl(raw: pd.DataFrame, day: int, steps: int = 4, policy: str = "quarantine", schema=None,
        limit: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The day's pipeline up to `steps`: 1 extract · 2 + convert units · 3 + gap-fill · 4 + validate.

    🗣️ Plain: runs the steps in order and stops after the number asked for, so the table can be inspected after each
    step: extract only; extract and convert; extract, convert and fill; or all of them, ready to load.
    💻 Developer: T = extract(raw); if steps ≥ 2: T = convert_units(T); if ≥ 3: T = gap_fill(T, day, limit)[0]; if ≥ 4:
    T, log = validate(T, schema, policy). Returns (T, log), log empty when step 4 is not run. O(n log n).
    🔬 Technical: the composition v ∘ f ∘ c ∘ e truncated after `steps` maps. Each map reads only its input, so a day's
    output is a function of that day's lines alone.

    Hand-derived: for the two lines of `extract`, etl(raw, 1, steps=2) gives temp 37.0 'Cel'; etl(raw, 1, steps=3)
    gives 24 rows for patient 3, temp 37.0 at hours 29–31 and NaN from hour 32.
    """
    T, log = extract(raw), pd.DataFrame(columns=["patient_id", "hour", "column", "value", "check"])
    if steps >= 2:
        T = convert_units(T)
    if steps >= 3:
        T = gap_fill(T, day, limit)[0]
    if steps >= 4:
        T, log = validate(T, schema, policy)
    return T, log


def etl_days(feeds, steps: int = 4, policy: str = "quarantine", schema=None,
             limit: int = 2) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """`etl` run on each day's feed in turn, the days' tables, failure logs and truths stacked.

    🗣️ Plain: runs the same daily pipeline on each day of a run of days, one day at a time, and puts the days'
    results one under the other, with what the monitors measured alongside for checking.
    💻 Developer: feeds is the list [raw_feed(V, d) for d in range(D)]; for d, (raw, truth) in enumerate(feeds):
    T_d, log_d = etl(raw, d, steps, policy, schema, limit); returns (concat T_d, concat log_d, concat truth_d). O(D·n log n).
    🔬 Technical: the days are processed independently (no state passes between them), so the stack equals the
    pipeline run on any day alone, then concatenated: day d's rows depend on feed d only.

    Hand-derived: two days of one patient, nothing lost (raw_feed(V, d, lost=0, code_127=0)), give a table of 48 rows,
    hours 0–47, an empty log and a truth of 48 rows.
    """
    out = [etl(raw, d, steps, policy, schema, limit) for d, (raw, _) in enumerate(feeds)]
    cat = lambda xs: pd.concat(xs, ignore_index=True)
    return cat([t for t, _ in out]), cat([g for _, g in out]), cat([t for _, t in feeds])


def load(store: pd.DataFrame | None, batch: pd.DataFrame, mode: str = "upsert") -> pd.DataFrame:
    """Load, step 2: write a day's validated table into the store the ward reads, by one of three designs.

    🗣️ Plain: adds the day's rows to the store. 'append' adds them whatever is already there, so loading the same day
    twice stores it twice. 'insert' adds only rows whose patient-hour is not yet stored, so a second load changes
    nothing, including when the second load carries corrections. 'upsert' (update or insert) replaces any stored row
    for the same patient-hour with the new one, so a second load of the same day leaves the store as one load did, and
    a corrected load replaces the rows it sends again. A stored row that the corrected load leaves out stays.
    💻 Developer: append: concat([store, batch]); insert: concat([store, batch rows whose key is not in store]);
    upsert: concat([store rows whose key is not in batch, batch]); then a stable sort by (patient_id, hour). store None
    is the empty store. O((n + m) log(n + m)).
    🔬 Technical: with S the stored rows and B the batch, keyed by k = (patient_id, hour): append S ⊎ B (multiset);
    insert S ∪ {b ∈ B : k(b) ∉ k(S)}; upsert {s ∈ S : k(s) ∉ k(B)} ∪ B. insert and upsert are idempotent, L(L(S, B), B)
    = L(S, B); append is not (B ≠ ∅). For a corrected B′, upsert gives L(L(S, B), B′) = L(S, B′) for every S if and only
    if k(B) ⊆ k(B′): a row of B whose key B′ lacks stays. insert fails it once B′ changes a row that B added; append
    fails it for every B ≠ ∅.

    Hand-derived: store {(0, 0): hr 80}; batch {(0, 0): hr 82, (0, 1): hr 85}: append gives 3 rows, hr [80, 82, 85];
    insert gives 2 rows, hr [80, 85]; upsert gives 2 rows, hr [82, 85]; loading the batch again leaves insert and upsert
    unchanged and gives append 5 rows. Batch {(0, 0): hr 80, (1, 0): hr 70} loaded into an empty store, then a corrected
    batch {(0, 0): hr 82}: upsert leaves 2 rows, hr [82, 70], where the corrected batch alone gives 1.
    """
    if store is None or store.empty:
        return batch.sort_values(KEY, kind="stable").reset_index(drop=True)
    if mode == "append":
        out = pd.concat([store, batch], ignore_index=True)
    elif mode == "insert":
        new = ~pd.MultiIndex.from_frame(batch[KEY]).isin(pd.MultiIndex.from_frame(store[KEY]))
        out = pd.concat([store, batch[new]], ignore_index=True)
    elif mode == "upsert":
        old = ~pd.MultiIndex.from_frame(store[KEY]).isin(pd.MultiIndex.from_frame(batch[KEY]))
        out = pd.concat([store[old], batch], ignore_index=True)
    else:
        raise ValueError(f"mode {mode!r} is not append, insert or upsert")
    return out.sort_values(KEY, kind="stable").reset_index(drop=True)


def digest(store: pd.DataFrame) -> str:
    """A 12-character fingerprint of the store's rows: equal fingerprints, same rows and values.

    🗣️ Plain: a short code computed from every row and value in the store. Two stores with the same rows give the same
    code; change one reading, or store a row twice, and the code changes. It lets a run be compared with another run
    without comparing every cell by eye.
    💻 Developer: sha256 of store.sort_values([patient_id, hour], kind='stable').to_csv(index=False,
    float_format='%.6g'), first 12 hex characters. O(n log n).
    🔬 Technical: a hash of a canonical serialisation (row order fixed by key, floats at 6 significant digits). Equal
    stores give equal digests; unequal stores collide with probability about 2⁻⁴⁸ per pair.

    Hand-derived: a store and the same rows in another order give the same digest; changing one hr from 80 to 81, or
    appending a copy of a row, changes it.
    """
    s = store.sort_values(KEY, kind="stable").to_csv(index=False, float_format="%.6g")
    return hashlib.sha256(s.encode()).hexdigest()[:12]


def news2(table: pd.DataFrame) -> pd.DataFrame:
    """The partial NEWS2 warning score for each patient-hour, from the five vitals in the table, and its flag.

    🗣️ Plain: scores each hour on the National Early Warning Score chart (NEWS2) for the five vital signs the feed
    carries; the chart's other two items, oxygen given and alertness, are not in the feed. The hour is **flagged** for
    urgent review when the points add up to 5 or more, or when any one vital scores 3 (a red flag). A blank reading
    scores nothing: the score cannot see what was not measured.
    💻 Developer: for each vital k: points[:, k] = streams.news2_subscores(k, x) where x is present, 0 where NaN;
    score = row sum; red = any 3; flag = score ≥ 5 or red. Returns DataFrame[patient_id, hour, score, red, flag].
    O(5n).
    🔬 Technical: s(p, h) = Σᵥ 1[xᵥ observed]·πᵥ(xᵥ), πᵥ the RCP (2017) band points; flag = 1[s ≥ 5 ∨ maxᵥ πᵥ = 3].
    Missing vitals contribute 0, so s is monotone non-increasing in the set of blanks.

    Hand-derived: hr 131, rr 16, spo2 96, sbp 120, temp 37.0 → score 3, red, flagged; hr 112, rr 21, spo2 94,
    sbp 105, temp 38.5 → 2 + 2 + 1 + 1 + 1 = 7, not red, flagged; all blank → 0, not flagged; spo2 0.95 → 3, red.
    """
    pts = np.zeros((len(table), len(VITALS)), np.int64)
    for k, v in enumerate(VITALS):
        x = table[v].to_numpy(float)
        ok = ~np.isnan(x)
        pts[ok, k] = sm.news2_subscores(np.full(ok.sum(), k), x[ok])
    score, red = pts.sum(1), (pts == 3).any(1)
    return pd.DataFrame({"patient_id": table["patient_id"].to_numpy(), "hour": table["hour"].to_numpy(),
                         "score": score, "red": red, "flag": (score >= 5) | red})


def agreement(table: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """How far a delivered table is from the measured values, read on the truth's patient-hours: each vital's share
    right, wrong and blank, and the flag's sensitivity and specificity against the flag on the measured values.

    🗣️ Plain: lays the delivered table over what the monitors measured. For each vital it counts the readings that came
    through **right** (the same number), **wrong** (a different number) or **blank**, and how far the wrong ones were
    off (the middle of their misses, the median). Then it scores the warning flag:
    of the hours the flag raises when it reads the measured values, the share it still raises on the delivered table is
    the **sensitivity**; of the hours it leaves quiet on the measured values, the share still quiet is the
    **specificity**. A patient-hour missing from the delivered table counts as blank and not flagged.
    💻 Developer: left-join table onto truth by (patient_id, hour); per vital, over cells where truth is present:
    right = |x − x̂| < 1e-6, blank = x̂ NaN, wrong = the rest, miss = median |x − x̂| over wrong (NaN if none); flags f = news2(truth).flag, f̂ = news2(joined).flag;
    sensitivity = Σf·f̂/Σf, specificity = Σ(1 − f)(1 − f̂)/Σ(1 − f). Extra rows in the table (duplicates) are
    collapsed to the first. Returns {vital: (right, wrong, blank, miss)} plus 'sensitivity', 'specificity', 'n_flag'. O(n).
    🔬 Technical: agreement of a delivered map T̂ with the measured map T on the support of T, per coordinate; the flag
    is scored as a diagnostic test whose reference standard is f(T), so its errors here are the pipeline's alone.

    Hand-derived: truth hr [80, 90, 135] and delivered [80, NaN, 70] give hr right 1/3, wrong 1/3, blank 1/3, miss 65; the
    flag on the truth is [0, 0, 1] (hr 135 scores 3) and on the delivered [0, 0, 0]: sensitivity 0, specificity 1.
    """
    j = truth[KEY].merge(table.drop_duplicates(KEY)[KEY + list(VITALS)], on=KEY, how="left")
    out = {}
    for v in VITALS:
        t, x = truth[v].to_numpy(float), j[v].to_numpy(float)
        m = ~np.isnan(t)
        right, blank = np.abs(x - t) < 1e-6, np.isnan(x)
        wrong = ~right & ~blank & m
        miss = float(np.median(np.abs(x - t)[wrong])) if wrong.any() else float("nan")
        out[v] = (right[m].mean(), wrong[m].mean(), blank[m].mean(), miss)
    f, fh = news2(truth)["flag"].to_numpy(), news2(j)["flag"].to_numpy()
    out["sensitivity"] = (f & fh).sum() / f.sum() if f.sum() else float("nan")
    out["specificity"] = (~f & ~fh).sum() / (~f).sum() if (~f).sum() else float("nan")
    out["n_flag"] = int(f.sum())
    return out
