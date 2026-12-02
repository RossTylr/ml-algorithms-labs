"""shared.methods.streams — Python patterns for an HL7-style observation feed (module 01, Python patterns, 01): a lazy
feed and its truth, NEWS2 sub-scoring written as a loop, a comprehension and NumPy, a monolith and its dataclass
refactor, and two meters (peak memory, wall time).

No generator in datasets/ emits HL7, so the feed here is made up from a seed and every parameter of it is an assumption.
Each line is one OBX-style observation segment, fields split by '|':

    OBX|NM|8867-4^HR|P0000001|202403010000|84|/min
    0   1  2         3        4            5  6
    segment, value type, LOINC^code, patient, observation time (YYYYMMDDHHMM), value (empty on a dropout), unit

NEWS2 bands are the Royal College of Physicians (2017) chart for five of its seven parameters: pulse, respiration rate,
SpO2 scale 1, systolic blood pressure and temperature. Air or oxygen and consciousness are not in the feed, so a total
here is a partial NEWS2. A red flag is a single parameter scoring 3."""
from __future__ import annotations

import io
import math
import time
import tracemalloc
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

__all__ = ["feed_arrays", "vitals_feed", "feed_truth", "parse_obx", "read_columns", "news2_subscore", "news2_subscores",
           "summarise", "red_flags_loop", "red_flags_comprehension", "red_flags_numpy", "summarise_monolith",
           "Observation", "summarise_records", "peak_bytes", "time_call"]

SEED = 42
CODES = ("HR", "RR", "SPO2", "SBP", "TEMP")
LOINC = ("8867-4", "9279-1", "59408-5", "8480-6", "8310-5")
UNITS = ("/min", "/min", "%", "mm[Hg]", "Cel")
# NEWS2 (RCP 2017): upper-inclusive band edges and the points for each band, in CODES order
NEWS2_EDGES = ((40, 50, 90, 110, 130), (8, 11, 20, 24), (91, 93, 95), (90, 100, 110, 219), (35.0, 36.0, 38.0, 39.0))
NEWS2_POINTS = ((3, 1, 0, 1, 2, 3), (3, 1, 0, 2, 3), (3, 2, 1, 0), (3, 2, 1, 0, 3), (3, 1, 0, 1, 2))
# ASSUMED feed parameters: ward mean, between-patient SD, within-patient SD, in CODES order
MEAN = (84.0, 17.0, 96.0, 125.0, 36.9)
BETWEEN = (12.0, 2.5, 1.5, 14.0, 0.3)
WITHIN = (7.0, 1.5, 1.0, 8.0, 0.3)
START = datetime(2024, 3, 1)
_CODE_INDEX = {f"{lo}^{c}": k for k, (lo, c) in enumerate(zip(LOINC, CODES))}
_PREFIX = tuple(f"OBX|NM|{lo}^{c}|" for lo, c in zip(LOINC, CODES))
_KEYS = ("readings", "dropouts", "red_flags", "score_total")


def _rounds(n_events, seed, beds, stay_rounds, dropout):
    """One observation round at a time: (round, patient ids, codes, values), bed-major, five vitals per bed."""
    rng = np.random.default_rng(seed)
    pid, nxt = np.arange(beds), beds
    base = rng.normal(0, BETWEEN, (beds, 5))
    r, left = 0, int(n_events)
    while left > 0:
        if r:
            new = rng.random(beds) < 1 / stay_rounds
            k = int(new.sum())
            pid[new], nxt = nxt + np.arange(k), nxt + k
            base[new] = rng.normal(0, BETWEEN, (k, 5))
        val = np.asarray(MEAN) + base + rng.normal(0, WITHIN, (beds, 5))
        val[:, 2] = np.minimum(val[:, 2], 100)
        val[:, :4], val[:, 4] = np.round(val[:, :4]), np.round(val[:, 4], 1)
        val[rng.random((beds, 5)) < dropout] = np.nan
        m = min(left, 5 * beds)
        yield r, np.repeat(pid, 5)[:m], np.tile(np.arange(5), beds)[:m], val.ravel()[:m]
        r, left = r + 1, left - m


def feed_arrays(n_events, seed=SEED, beds=1000, stay_rounds=12, dropout=0.004) -> dict:
    """The feed's values as arrays — the generator's truth — for the first n_events readings.

    🗣️ Plain: the made-up ward's observations as a table rather than as messages: who, which round, which vital and
    what value, with a blank where the monitor dropped out. Every count the message pipelines produce is checked
    against this table.
    💻 Developer: runs the same seeded draws as vitals_feed, one round at a time, and concatenates them. Returns
    {'patient': int64, 'round': int64, 'code': int64 (index into CODES), 'value': float64, NaN on a dropout}. O(n) time
    and memory.
    🔬 Technical: beds b = 1..B, rounds r = 0, 1, … every 4 h. A bed's patient is replaced with probability 1/stay_rounds
    before each round after the first (stays ~ Geometric, mean stay_rounds rounds). Reading of vital j for patient i at
    round r: x = μ_j + u_ij + e_ijr, u ~ N(0, σ_between,j²) fixed per stay, e ~ N(0, σ_within,j²); SpO2 capped at 100;
    rounded to whole units (temperature to 0.1); each reading independently missing with probability `dropout`.

    Hand-derived: feed_arrays(7, beds=1) holds one bed: round [0, 0, 0, 0, 0, 1, 1], code [0, 1, 2, 3, 4, 0, 1].
    """
    parts = list(zip(*((np.full(len(p), r), p, c, v) for r, p, c, v in _rounds(n_events, seed, beds, stay_rounds, dropout))))
    rnd, pat, code, val = (np.concatenate(x) for x in parts)
    return {"patient": pat.astype(np.int64), "round": rnd.astype(np.int64), "code": code.astype(np.int64), "value": val}


def vitals_feed(n_events, seed=SEED, beds=1000, stay_rounds=12, dropout=0.004):
    """A generator of HL7-style OBX lines: the feed, made one line at a time and never held whole.

    🗣️ Plain: like a ward printer that types each observation as it is taken. Nothing is stored; whoever reads the feed
    sees one line, deals with it, and the next line is made only when asked for.
    💻 Developer: a generator function: per round, draw that round's arrays (5 × beds readings), then
    `yield f"{prefix}P{pid:07d}|{time}|{value}|{unit}"` for each reading. Memory O(beds) whatever n_events is; time O(n).
    `list(vitals_feed(n))` holds all n lines instead.
    🔬 Technical: the same draws as feed_arrays (same seed, same order), so parse(line_k) equals row k of the arrays.
    Values print as whole numbers (temperature to one decimal), so float(text) recovers the array value exactly; a
    dropout prints as an empty field 5.

    Hand-derived: the first line of vitals_feed(1, beds=1) is 'OBX|NM|8867-4^HR|P0000000|202403010000|<HR>|/min',
    and vitals_feed(12, beds=2) yields 12 lines, the first five for P0000000 and the next five for P0000001.
    """
    for r, pid, code, val in _rounds(n_events, seed, beds, stay_rounds, dropout):
        t = (START + timedelta(hours=4 * r)).strftime("%Y%m%d%H%M")
        for p, c, v in zip(pid.tolist(), code.tolist(), val.tolist()):
            yield f"{_PREFIX[c]}P{p:07d}|{t}|{'' if v != v else f'{v:.1f}' if c == 4 else f'{v:.0f}'}|{UNITS[c]}"


def feed_truth(n_events, seed=SEED, beds=1000, stay_rounds=12, dropout=0.004) -> dict:
    """The counts every pipeline should reach, computed from the generator's arrays rather than from the text.

    🗣️ Plain: the answer key. For each vital: how many readings, how many blanks, how many red flags (a single reading
    scoring 3 on the early-warning chart) and the total score; and for each patient, how many red flags they had.
    💻 Developer: a = feed_arrays(...); s = news2_subscores on the non-missing rows; np.bincount by code for each count;
    np.unique on red-flag patients. Returns the summarise() keys plus 'red_by_patient' {'P0000123': k} and 'patients'.
    O(n log n) for the unique.
    🔬 Technical: counts over the generating values x (not over parsed text), so agreement with a pipeline checks the
    format → parse round trip as well as the scoring.

    Hand-derived: feed_truth(n) and summarise(vitals_feed(n)) agree on every count for the same n and seed; the
    readings per vital sum to n.
    """
    a = feed_arrays(n_events, seed, beds, stay_rounds, dropout)
    ok = ~np.isnan(a["value"])
    code, s = a["code"][ok], news2_subscores(a["code"][ok], a["value"][ok])
    pids, k = np.unique(a["patient"][ok][s == 3], return_counts=True)
    return {"readings": np.bincount(a["code"], minlength=5).tolist(),
            "dropouts": np.bincount(a["code"][~ok], minlength=5).tolist(),
            "red_flags": np.bincount(code[s == 3], minlength=5).tolist(),
            "score_total": [int(x) for x in np.bincount(code, weights=s, minlength=5)],
            "red_by_patient": {f"P{p:07d}": int(c) for p, c in zip(pids.tolist(), k.tolist())},
            "patients": int(np.unique(a["patient"]).size)}


def parse_obx(line: str) -> tuple:
    """One OBX line → (patient, vital index, value or None).

    🗣️ Plain: read one printed observation: whose it is, which vital, and the number, or nothing if the box is blank.
    💻 Developer: f = line.split('|'); return f[3], index of f[2] in CODES, float(f[5]) if f[5] else None. O(len(line)).
    🔬 Technical: fields are positional (HL7 v2 style); the code is looked up by its full 'LOINC^name' string, so an
    unknown code raises KeyError rather than being guessed.

    Hand-derived: parse_obx('OBX|NM|8867-4^HR|P0000001|202403010000|84|/min') = ('P0000001', 0, 84.0); with field 5
    empty the value is None.
    """
    f = line.split("|")
    return f[3], _CODE_INDEX[f[2]], float(f[5]) if f[5] else None


def read_columns(lines, engine: str = "python", drop_missing: bool = True) -> tuple:
    """(vital codes, values) from OBX lines, parsed line by line in Python or all at once by pandas' C reader.

    🗣️ Plain: copy the vital and the number off every line into two columns. Python reads the lines one at a time;
    pandas reads the whole printout in one go. A blank box becomes None in Python and NaN ("not a number") in pandas.
    💻 Developer: 'python': rows = map(parse_obx, lines) → two lists (None for a blank). 'pandas':
    pd.read_csv(StringIO('\\n'.join(lines)), sep='|', header=None, usecols=[2, 5], dtype={2: 'category'}) → int64
    codes via the category table, float64 values (NaN for a blank). drop_missing removes blanks either way. O(n);
    pandas needs the whole text in memory at once.
    🔬 Technical: both engines map field 2 through the same 'LOINC^name' → index table and field 5 to IEEE doubles;
    for finite values the two outputs are equal element by element.

    Hand-derived: on ['…8867-4^HR|P1|t|131|/min', '…59408-5^SPO2|P1|t||%'] python gives ([0, 2], [131.0, None]) with
    drop_missing=False and ([0], [131.0]) with it; pandas gives codes [0, 2] and values [131.0, nan].
    """
    if engine == "python":
        rows = [parse_obx(line) for line in lines]
        if drop_missing:
            rows = [r for r in rows if r[2] is not None]
        return [r[1] for r in rows], [r[2] for r in rows]
    if engine != "pandas":
        raise ValueError(f"engine must be 'python' or 'pandas', not {engine!r}")
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep="|", header=None, usecols=[2, 5], dtype={2: "category"})
    lut = np.array([_CODE_INDEX[c] for c in df[2].cat.categories], dtype=np.int64)
    codes, values = lut[df[2].cat.codes.to_numpy()], df[5].to_numpy(dtype=float)
    if drop_missing:
        ok = ~np.isnan(values)
        codes, values = codes[ok], values[ok]
    return codes, values


def news2_subscore(code: int, value: float) -> int:
    """NEWS2 points for one reading of one vital (code indexes CODES), by bisecting the band edges.

    🗣️ Plain: look the reading up on the early-warning chart: which band it falls in, and how many points that band
    scores. Three points on a single vital is a red flag.
    💻 Developer: NEWS2_POINTS[code][bisect_left(NEWS2_EDGES[code], value)]. O(log bands) per reading, pure Python.
    🔬 Technical: edges are upper-inclusive band limits e₁ < … < e_m; bisect_left returns i with e_i < v ≤ e_{i+1},
    the band holding v. Assumes v is a number: every comparison with NaN is false, so NaN lands in band 0.

    Hand-derived: pulse 40 → 3, 41 → 1, 130 → 2, 131 → 3; SpO2 91 → 3, 96 → 0; temperature 35.0 → 3, 39.1 → 2;
    respiration 25 → 3; systolic 220 → 3.
    """
    return NEWS2_POINTS[code][bisect_left(NEWS2_EDGES[code], value)]


def news2_subscores(codes, values) -> np.ndarray:
    """NEWS2 points for arrays of readings at once — the vectorised news2_subscore.

    🗣️ Plain: the same chart lookup, done for every reading of one vital in a single step instead of one at a time.
    💻 Developer: for each of the 5 vitals: m = codes == k; out[m] = POINTS[k][np.searchsorted(EDGES[k], values[m],
    side='left')]. Five passes in compiled code, O(n) each; memory O(n) for the masks and the output.
    🔬 Technical: searchsorted(side='left') is bisect_left on a sorted array, so the result equals news2_subscore
    reading by reading for every finite value. NumPy sorts NaN after every number, so NaN lands in the last band.

    Hand-derived: news2_subscores([0, 2, 4], [131, 92, 38.1]) = [3, 2, 1].
    """
    codes, values = np.asarray(codes), np.asarray(values, float)
    out = np.empty(len(values), np.int64)
    for k in range(len(CODES)):
        m = codes == k
        out[m] = np.asarray(NEWS2_POINTS[k])[np.searchsorted(NEWS2_EDGES[k], values[m], side="left")]
    return out


def summarise(lines) -> dict:
    """Count, filter and transform a feed in one pass: readings, dropouts, red flags and total score per vital.

    🗣️ Plain: walk through the feed once with a tally sheet of five rows (one per vital); for each line add one to its
    row, note a blank, score it, and mark a red flag. Only the tally is kept.
    💻 Developer: for line in lines: p, c, v = parse_obx(line); n[c] += 1; if v is None: drop[c] += 1; else s =
    news2_subscore(c, v); total[c] += s; red[c] += s == 3. Works on a list or a generator alike; memory O(1) beyond
    `lines` itself; time O(n).
    🔬 Technical: every output is a sum over lines, so the result does not depend on the order the lines arrive in.

    Hand-derived: two lines, pulse 131 and an empty SpO2 → readings [1, 0, 1, 0, 0], dropouts [0, 0, 1, 0, 0],
    red_flags [1, 0, 0, 0, 0], score_total [3, 0, 0, 0, 0].
    """
    n, drop, red, total = [0] * 5, [0] * 5, [0] * 5, [0] * 5
    for line in lines:
        _, c, v = parse_obx(line)
        n[c] += 1
        if v is None:
            drop[c] += 1
            continue
        s = news2_subscore(c, v)
        total[c] += s
        red[c] += s == 3
    return dict(zip(_KEYS, (n, drop, red, total)))


def red_flags_loop(codes, values) -> tuple:
    """(red flags, total score) for parallel sequences of vital codes and values, written as a for-loop.

    🗣️ Plain: score each reading in turn, keeping a running total and a tally of threes.
    💻 Developer: n = t = 0; for c, v in zip(codes, values): s = news2_subscore(c, v); t += s; if s == 3: n += 1.
    O(n) interpreted steps; O(1) extra memory. Assumes no missing values.
    🔬 Technical: identical arithmetic to red_flags_comprehension and red_flags_numpy; only the iteration differs.

    Hand-derived: red_flags_loop([0, 1, 2, 3], [131, 16, 91, 120]) = (2, 6): pulse 131 scores 3, SpO2 91 scores 3.
    """
    n_red = total = 0
    for c, v in zip(codes, values):
        s = news2_subscore(c, v)
        total += s
        if s == 3:
            n_red += 1
    return n_red, total


def red_flags_comprehension(codes, values) -> tuple:
    """(red flags, total score), written as a list comprehension and a filtered comprehension.

    🗣️ Plain: score every reading into a list first, then pick out the threes and add the list up.
    💻 Developer: s = [news2_subscore(c, v) for c, v in zip(codes, values)]; return len([x for x in s if x == 3]),
    sum(s). O(n) time; O(n) memory for the score list. Assumes no missing values.
    🔬 Technical: same per-reading function as red_flags_loop; the comprehension avoids the explicit append and the
    running-total bookkeeping in the interpreter.

    Hand-derived: red_flags_comprehension([0, 1, 2, 3], [131, 16, 91, 120]) = (2, 6).
    """
    s = [news2_subscore(c, v) for c, v in zip(codes, values)]
    return len([x for x in s if x == 3]), sum(s)


def red_flags_numpy(codes, values) -> tuple:
    """(red flags, total score) with NumPy: lists are converted to arrays first, arrays are used as they are.

    🗣️ Plain: hand the whole column of readings to a routine that scores them all at once in compiled code.
    💻 Developer: s = news2_subscores(np.asarray(codes), np.asarray(values, float)); return int((s == 3).sum()),
    int(s.sum()). O(n) in compiled code; O(n) memory for the arrays, masks and scores. Passing Python lists includes
    the list → array conversion in the cost.
    🔬 Technical: equals red_flags_loop for every finite input (searchsorted 'left' ≡ bisect_left).

    Hand-derived: red_flags_numpy([0, 1, 2, 3], [131, 16, 91, 120]) = (2, 6).
    """
    s = news2_subscores(codes, values)
    return int((s == 3).sum()), int(s.sum())


def summarise_monolith(lines) -> dict:
    """The before-picture for the refactor: parse, check, score and count in one function, by field position.

    🗣️ Plain: one long set of instructions that does everything at once and remembers that "field 5 is the value"
    in several places. It works; changing it safely is the hard part.
    💻 Developer: for line: f = line.split('|'); code = f[2].split('^')[1]; blank f[5] → dropout; else an if/elif
    chain per vital with the NEWS2 limits typed inline; count per vital and red flags per patient (f[3]). O(n).
    🔬 Technical: must return exactly what summarise_records returns on the same lines; the inline limits are the
    NEWS2_EDGES written out, so any difference is a transcription error.

    Hand-derived: on pulse 131 for P1, an empty SpO2 for P1 and systolic 90 for P2: readings [1, 0, 1, 1, 0],
    dropouts [0, 0, 1, 0, 0], red_flags [1, 0, 0, 1, 0], score_total [3, 0, 0, 3, 0], red_by_patient {P1: 1, P2: 1}.
    """
    readings = {"HR": 0, "RR": 0, "SPO2": 0, "SBP": 0, "TEMP": 0}
    dropouts, red, total, by_patient = dict.fromkeys(readings, 0), dict.fromkeys(readings, 0), dict.fromkeys(readings, 0), {}
    for line in lines:
        f = line.split("|")
        code = f[2].split("^")[1]
        readings[code] += 1
        if f[5] == "":
            dropouts[code] += 1
            continue
        v = float(f[5])
        if code == "HR":
            s = 3 if v <= 40 else 1 if v <= 50 else 0 if v <= 90 else 1 if v <= 110 else 2 if v <= 130 else 3
        elif code == "RR":
            s = 3 if v <= 8 else 1 if v <= 11 else 0 if v <= 20 else 2 if v <= 24 else 3
        elif code == "SPO2":
            s = 3 if v <= 91 else 2 if v <= 93 else 1 if v <= 95 else 0
        elif code == "SBP":
            s = 3 if v <= 90 else 2 if v <= 100 else 1 if v <= 110 else 0 if v <= 219 else 3
        else:
            s = 3 if v <= 35.0 else 1 if v <= 36.0 else 0 if v <= 38.0 else 1 if v <= 39.0 else 2
        total[code] += s
        if s == 3:
            red[code] += 1
            by_patient[f[3]] = by_patient.get(f[3], 0) + 1
    out = {k: list(d.values()) for k, d in zip(_KEYS, (readings, dropouts, red, total))}
    return out | {"red_by_patient": by_patient}


@dataclass(frozen=True, slots=True)
class Observation:
    """One observation as a typed record: patient, time, vital (index into CODES), value (None on a dropout).

    🗣️ Plain: a pre-printed observation chart with labelled boxes, instead of a line where you must remember that the
    sixth item is the value. A box that is blank says so; a box holding nonsense is refused when the chart is filled.
    💻 Developer: @dataclass(frozen=True, slots=True). Observation.from_hl7(line) is the one place field positions are
    read; __post_init__ rejects an unknown vital and a NaN value (a missing reading is None); .subscore uses
    news2_subscore. slots=True stores the four fields without a per-record dict.
    🔬 Technical: an immutable product type (patient, time, code ∈ {0..4}, value ∈ ℝ ∪ {None}) with its invariant
    checked once at construction, so every function that receives one may assume it.

    Hand-derived: Observation.from_hl7('OBX|NM|8867-4^HR|P0000001|202403010000|131|/min').subscore = 3; an empty
    value gives value None and subscore None; Observation('P1', 't', 0, float('nan')) raises ValueError.
    """
    patient: str
    time: str
    code: int
    value: float | None

    def __post_init__(self):
        if not 0 <= self.code < len(CODES):
            raise ValueError(f"unknown vital index {self.code!r} for {self.patient}")
        if self.value is not None and not math.isfinite(self.value):
            raise ValueError(f"{CODES[self.code]} value {self.value!r} for {self.patient}: a missing reading is None, not NaN")

    @classmethod
    def from_hl7(cls, line: str) -> "Observation":
        f = line.split("|")
        return cls(f[3], f[4], _CODE_INDEX[f[2]], float(f[5]) if f[5] else None)

    @property
    def subscore(self) -> int | None:
        return None if self.value is None else news2_subscore(self.code, self.value)


def summarise_records(records) -> dict:
    """The refactor's counting step: the summarise() counts plus red flags per patient, from Observation records.

    🗣️ Plain: the same tally as the long version, but each step reads a labelled chart, so the counting code never
    needs to know where a field sat on the line.
    💻 Developer: for o in records: n[o.code] += 1; o.value is None → dropout; else s = o.subscore; count; red flags
    by o.patient. O(n); memory O(patients with a red flag).
    🔬 Technical: must equal summarise_monolith on the same lines (a behaviour-preserving refactor) and feed_truth on
    the feed.

    Hand-derived: on the three lines of the summarise_monolith example, the same dict.
    """
    n, drop, red, total, by_patient = [0] * 5, [0] * 5, [0] * 5, [0] * 5, {}
    for o in records:
        n[o.code] += 1
        if o.value is None:
            drop[o.code] += 1
            continue
        s = o.subscore
        total[o.code] += s
        if s == 3:
            red[o.code] += 1
            by_patient[o.patient] = by_patient.get(o.patient, 0) + 1
    return dict(zip(_KEYS, (n, drop, red, total))) | {"red_by_patient": by_patient}


def peak_bytes(fn, *args, **kwargs) -> tuple:
    """(fn's result, the most memory Python allocated while fn ran, in bytes, above what was held before it).

    🗣️ Plain: a meter on the memory: zero it, run the job, and read the highest it went.
    💻 Developer: tracemalloc.start(); reset_peak(); base = current; out = fn(*args); peak − base; stop. Counts every
    Python and NumPy allocation; slows allocation-heavy code several-fold, so time it separately.
    🔬 Technical: tracemalloc hooks the allocator, so the figure is bytes requested (after the allocator's own
    rounding), not the process's resident set; memory freed back to Python but not to the OS is not counted twice.

    Hand-derived: peak_bytes(bytearray, 10**6) returns a 1,000,000-byte bytearray and a peak of at least 10**6 bytes
    and under 1.1 × 10**6.
    """
    was = tracemalloc.is_tracing()
    if not was:
        tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    try:
        out = fn(*args, **kwargs)
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        if not was:
            tracemalloc.stop()
    return out, peak


def time_call(fn, *args, repeat=3, number=1, **kwargs) -> tuple:
    """(fn's last result, seconds per call for each of `repeat` runs of `number` calls).

    🗣️ Plain: a stopwatch run several times, so one slow run can be seen as one slow run.
    💻 Developer: for each repeat: t = perf_counter(); call fn `number` times; (perf_counter() − t) / number. Garbage
    collection stays on, as in a real pipeline. O(repeat × number) calls.
    🔬 Technical: wall-clock time on one machine; report the median and the range, not the best, when the spread
    matters.

    Hand-derived: time_call(sum, [1, 2, 3], repeat=2) returns 6 and two non-negative times.
    """
    times, out = [], None
    for _ in range(repeat):
        t = time.perf_counter()
        for _ in range(number):
            out = fn(*args, **kwargs)
        times.append((time.perf_counter() - t) / number)
    return out, times
