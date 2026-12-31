"""shared.methods.engineering — testing, modular code and packaging (module 01, Software Engineering, 01): a long-stay
risk score written twice, once as the old all-in-one script and once as a package of small functions, and the tools
that test it: deliberately broken copies of a function (mutants), pytest run for real in a fresh process on a package
written to a temporary folder, Hypothesis hunting for an input that breaks a stated property, a run-time check of
the extract against the package's type annotations, and a daily check of the arriving values' average.

No generator in datasets/ emits a raw hospital extract with units and recording faults, so `raw_extract` renders the
standard-normal features of datasets.synthetic.regression_variants as one, and every parameter of it is an assumption:
age = 65 + 12·x0 years, heart rate = 90 + 15·x1 bpm, albumin = 35 + 5·x2 g/L, so the generator's outcome
y = 5 + 3·x0 + 1.5·x1 − 2·x2 + ε reads y = 5 + 0.25·(age − 65) + 0.1·(hr − 90) − 0.4·(albumin − 35) + ε."""
from __future__ import annotations

import ast
import copy
import inspect
import os
import subprocess
import sys
import tempfile
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal, NamedTuple, get_args

import numpy as np
import pandas as pd

from . import regression as rg

__all__ = ["raw_extract", "clean", "fit_scaler", "fit_scaler_draft", "scale", "Model", "fit", "score", "ship", "legacy_risk_script",
           "validate", "average_alarms", "function_source", "mutants", "run_pytest", "hunt", "batches", "scaler_promises"]

SEED = 42
Unit = Literal["g/L", "g/dL"]
# ASSUMED: the clinical units the standard-normal features are rendered in, and the extract's recording faults
RENDER = {"age": (65, 12), "hr": (90, 15), "albumin": (35, 5)}
FAULTS = {"gdl": 0.2, "missing_hr": 0.1, "age_999": 0.03}


def raw_extract(X, seed: int = SEED, gdl: float = FAULTS["gdl"], missing_hr: float = FAULTS["missing_hr"],
                age_999: float = FAULTS["age_999"]) -> tuple[pd.DataFrame, np.ndarray]:
    """Render standard-normal features as the raw extract a hospital system would send, with its recording faults.

    🗣️ Plain: turns the made-up patients' three hidden numbers into what a ward computer actually records: an age in
    whole years, a heart rate in beats per minute, and an albumin (a blood protein; low means sicker) that some
    laboratories report in grams per litre and others in grams per decilitre, ten times smaller. Some heart rates are
    blank, and some ages are typed as 999, a code for "unknown". It also returns the true values, so cleaning can be
    checked against them.
    💻 Developer: truth = [65 + 12·x0, 90 + 15·x1, 35 + 5·x2]; age rounded to 0 dp, hr to 0 dp, albumin to 1 dp;
    np.random.default_rng(seed) draws, in this order, unit 'g/dL' with probability gdl (albumin then /10 to 2 dp), hr
    blank with probability missing_hr, age 999 with probability age_999. Returns (DataFrame[age, hr, albumin,
    albumin_unit], truth n×3). O(n).
    🔬 Technical: an affine rendering x ↦ μ + σx of each feature, then three independent recording faults, each missing
    completely at random: a unit switch (a known scale factor of 10), a blank, and a sentinel. The faults are the
    package's preprocessing spec; their rates are assumptions, not estimates.

    Hand-derived: raw_extract([[0, 0, 0]], gdl=0, missing_hr=0, age_999=0) gives age 65, hr 90, albumin 35.0 'g/L';
    with gdl=1 the albumin reads 3.5 'g/dL'; raw_extract([[1, -1, 0.5]], gdl=0, missing_hr=0, age_999=0) gives age 77,
    hr 75, albumin 37.5.
    """
    X = np.atleast_2d(np.asarray(X, float))
    n, g = len(X), np.random.default_rng(seed)
    truth = np.column_stack([m + s * X[:, j] for j, (m, s) in enumerate(RENDER.values())])
    unit = np.where(g.random(n) < gdl, "g/dL", "g/L")
    albumin = np.where(unit == "g/dL", np.round(truth[:, 2] / 10, 2), np.round(truth[:, 2], 1))
    hr = np.where(g.random(n) < missing_hr, np.nan, np.round(truth[:, 1]))
    age = np.where(g.random(n) < age_999, 999.0, np.round(truth[:, 0]))
    return pd.DataFrame({"age": age, "hr": hr, "albumin": albumin, "albumin_unit": unit}), truth


def clean(raw):
    """The package's preprocessor: albumin to g/L, then any value outside its plausible range set to missing.

    🗣️ Plain: puts every albumin into the same unit (grams per decilitre times ten is grams per litre), and blanks any
    value no living adult could have: an age outside 18 to 110 (which catches the 999 code), a heart rate outside 20 to
    250, an albumin outside 10 to 60 g/L. A blank is filled later, not guessed here.
    💻 Developer: three float arrays from the DataFrame; albumin ×10 where albumin_unit == 'g/dL'; column_stack; then
    np.where((X < low) | (X > high), nan, X) with low = [18, 20, 10], high = [110, 250, 60]. Returns n×3 float. O(n).
    🔬 Technical: x ↦ x·10^[unit = g/dL] on albumin, then the indicator of the box [low, high] (closed) applied per
    column: values outside become NaN. Blanks in the input stay NaN. Unknown unit strings are treated as g/L; `validate`
    is the check that rejects them.

    Hand-derived: a row age 999, hr 80, albumin 3.5 'g/dL' cleans to [nan, 80, 35]; age 70, hr nan, albumin 35 'g/L'
    to [70, nan, 35]; age 18, hr 250, albumin 61 'g/L' to [18, 250, nan].
    """
    age = raw['age'].to_numpy(float)
    hr = raw['hr'].to_numpy(float)
    alb = raw['albumin'].to_numpy(float)
    alb = np.where(raw['albumin_unit'].to_numpy() == 'g/dL', alb * 10, alb)
    X = np.column_stack([age, hr, alb])
    low, high = np.array([18, 20, 10]), np.array([110, 250, 60])
    return np.where((X < low) | (X > high), np.nan, X)


def fit_scaler(X):
    """Each column's mean and standard deviation, the numbers a z-score is made from; a column whose values are all
    identical gets an SD of 1.

    🗣️ Plain: for each measurement, the average over the patients the model learns from, and the typical distance
    from that average (the standard deviation, SD). If every patient has the same value there is no spread to divide
    by, so the SD is taken as 1, and every patient's z-score for that measurement is 0.
    💻 Developer: mean = X.mean(axis=0); sd = X.std(axis=0, ddof=1); sd = np.where(np.ptp(X, axis=0) > 0, sd, 1.0).
    O(n·d). The guard asks whether the values differ (their range, max − min, is above 0), not whether the computed
    SD is above 0: see fit_scaler_draft for why. A single row has range 0, so it gets 1 too.
    🔬 Technical: μ̂ⱼ = (1/n)Σxᵢⱼ, σ̂ⱼ = √(Σ(xᵢⱼ − μ̂ⱼ)²/(n − 1)), with σ̂ⱼ := 1 when maxᵢ xᵢⱼ = minᵢ xᵢⱼ. The range is
    computed exactly in floating point, so the test for a constant column is exact; σ̂ⱼ of a constant column is not.

    Hand-derived: fit_scaler([[1], [2], [3]]) = ([2], [1]); fit_scaler([[5, 1], [5, 3]]) = ([5, 2], [1, √2]);
    fit_scaler([[0.1], [0.1], [0.1]]) gives SD [1], so scale(...) gives z = 0 to within 1e-16.
    """
    mean = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    sd = np.where(np.ptp(X, axis=0) > 0, sd, 1.0)
    return mean, sd


def fit_scaler_draft(X):
    """The scaler as first written: it guards a zero SD by testing the computed SD, which rounding can leave a hair
    above zero for a column of identical values.

    🗣️ Plain: the first version checked "is the spread zero?" on the computer's answer for the spread. A computer
    stores 0.1 only approximately, so the average of three 0.1s comes out a hair above 0.1, the spread a hair above
    zero, and dividing by that hair turns three identical values into z-scores of about −0.82 instead of 0.
    💻 Developer: as fit_scaler, but sd = np.where(sd > 0, sd, 1.0). O(n·d).
    🔬 Technical: in IEEE-754 double precision, fl(fl(0.1 + 0.1) + 0.1)/3 = 0.10000000000000002 ≠ 0.1, so
    xᵢ − μ̂ = −1.39 × 10⁻¹⁷ for each i, σ̂ = 1.70 × 10⁻¹⁷ > 0 and zᵢ = −1/√1.5 = −0.8165: the guard σ̂ > 0 does not
    detect the constant column, and z is the ratio of two rounding errors.

    Hand-derived: fit_scaler_draft([[0.1], [0.1], [0.1]]) gives SD ≈ 1.7e-17, and scale(...) gives z = −0.8165 for
    each patient; fit_scaler_draft([[5], [5]]) gives SD [1] (the mean of two 5s is exact).
    """
    mean = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, 1.0)
    return mean, sd


def scale(X, mean, sd):
    """z-scores: each value minus its column's mean, divided by its column's SD.

    🗣️ Plain: re-expresses each measurement as "how many SDs above or below the average patient", so age in years and
    heart rate in beats per minute sit on one ruler.
    💻 Developer: (X - mean) / sd, broadcast over rows; O(n·d).
    🔬 Technical: zᵢⱼ = (xᵢⱼ − μⱼ)/σⱼ, an affine map; with (μ, σ) from fit_scaler on the same X, each column of Z has
    mean 0 and SD 1 (unless the column is constant, when it is all 0).

    Hand-derived: scale([[1], [3]], [2], [1]) = [[-1], [1]]; scale([[4]], [2], [2]) = [[1]].
    """
    return (X - mean) / sd


class Model(NamedTuple):
    """The fitted numbers a risk score carries from training to scoring.

    🗣️ Plain: everything the score learned from the training patients, kept together: the typical (median) value used
    to fill a blank, each measurement's average and SD, and the weights of the score.
    💻 Developer: a typed NamedTuple(median, mean, sd, beta), each a float ndarray; beta is intercept-first, on the
    z-score scale. Immutable, so scoring cannot change it.
    🔬 Technical: θ = (m, μ, σ, β) with m ∈ ℝ³ the column medians, μ, σ ∈ ℝ³ the scaler, β ∈ ℝ⁴ the least-squares
    coefficients on [1 | Z]. Per-unit slopes are βⱼ/σⱼ.

    Hand-derived: Model(np.zeros(3), np.zeros(3), np.ones(3), np.array([7, 1, 0, 0])).beta[0] = 7.
    """
    median: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    beta: np.ndarray


def fit(raw: pd.DataFrame, y: np.ndarray, clean=clean, fit_scaler=fit_scaler, scale=scale) -> Model:
    """Train the long-stay score on development patients: clean, fill blanks with medians, scale, least squares.

    🗣️ Plain: learns the score from patients whose outcome is known. Blanks are filled with the training patients'
    typical (median) value, every measurement is put on the z-score ruler, and the weights are the ones that make the
    squared misses smallest.
    💻 Developer: X = clean(raw); m = nanmedian(X, 0); X = where(isnan(X), m, X); μ, σ = fit_scaler(X);
    β = regression.ols_fit(scale(X, μ, σ), y). The three steps are keyword arguments so a broken copy can be swapped
    in. O(n·d² + d³).
    🔬 Technical: β̂ = argmin_β ‖y − [1 | Z]β‖² with Z the standardised, median-imputed features. Because Z is an
    affine, invertible map of X, the fitted values are the same for any (μ, σ) with σ ≠ 0 used in fitting and scoring
    alike: least squares with an intercept is equivariant under affine maps of its columns.

    Hand-derived: five patients with y = 5 + 0.25(age − 65) + 0.1(hr − 90) − 0.4(albumin − 35) exactly give per-unit
    slopes beta[1:]/sd = [0.25, 0.1, −0.4].
    """
    X = clean(raw)
    med = np.nanmedian(X, axis=0)
    X = np.where(np.isnan(X), med, X)
    mean, sd = fit_scaler(X)
    return Model(med, mean, sd, rg.ols_fit(scale(X, mean, sd), np.asarray(y, float)))


def score(raw: pd.DataFrame, model: Model, clean=clean, scale=scale) -> np.ndarray:
    """Score new patients with a fitted model: clean, fill blanks with the training medians, scale with the training
    mean and SD, apply the weights. Each patient's score uses only their own row and the model.

    🗣️ Plain: the predicted stay for each new patient, from their own measurements and the numbers learned in training,
    so the same patient gets the same score whoever else is scored with them.
    💻 Developer: X = clean(raw); X = where(isnan(X), model.median, X); regression.predict(scale(X, model.mean,
    model.sd), model.beta). O(n·d).
    🔬 Technical: ŷᵢ = β₀ + Σⱼ βⱼ(x̃ᵢⱼ − μⱼ)/σⱼ with x̃ the cleaned, imputed row; a function of row i and θ alone, so it
    is invariant to the batch the row arrives in.

    Hand-derived: a model fitted on the five exact patients of `fit` scores those patients at their own y.
    """
    X = clean(raw)
    X = np.where(np.isnan(X), model.median, X)
    return rg.predict(scale(X, model.mean, model.sd), model.beta)


def ship(raw_dev, y_dev, raw_new, clean=clean, fit_scaler=fit_scaler, scale=scale) -> np.ndarray:
    """A release of the package, end to end: refit on the development patients with these steps, then score new ones.

    🗣️ Plain: what the unseen patients' predicted stays would be if this version of the code were the one released:
    it retrains on the development patients and then scores the new ones, both with the same code.
    💻 Developer: score(raw_new, fit(raw_dev, y_dev, clean, fit_scaler, scale), clean, scale); raises whatever a broken
    step raises. O(fit + score).
    🔬 Technical: ŷ_new = s(raw_new; f(raw_dev, y_dev; c, φ, ς); c, ς) for steps (c, φ, ς) = (clean, fit_scaler, scale).

    Hand-derived: on the five exact patients of `fit`, ship(raw, y, raw) returns y.
    """
    return score(raw_new, fit(raw_dev, y_dev, clean, fit_scaler, scale), clean, scale)


def legacy_risk_script(raw_dev, y_dev, raw_new):
    """The old all-in-one script: the same cleaning and weights, but every median, mean and SD taken from whichever
    batch of patients it is given, as it was when it ran once a night on everyone.

    🗣️ Plain: the script the package replaced. It fills blanks and puts values on the z-score ruler using the patients
    in front of it at that moment. Overnight, with hundreds of patients, those numbers barely move. Scoring one patient
    on their own, there is no average to compare them with: the spread of one value is undefined, and the score comes
    out blank (NaN, "not a number"), which counts as "not flagged".
    💻 Developer: prep(df) = units ×10, out-of-range → NaN, fillna(column median of df), (df − df.mean()) / df.std()
    (pandas, ddof=1); β = lstsq([1 | prep(dev)], y); return β₀ + prep(new) @ β[1:]. O(n·d² + d³).
    🔬 Technical: ŷᵢ = β₀ + Σⱼ βⱼ(x̃ᵢⱼ − x̄ⱼ(B))/sⱼ(B), with x̄(B), s(B) and the fill medians computed on the batch B
    that contains i: the score of row i depends on the other rows of B, and for |B| = 1, s(B) is undefined.

    Hand-derived: on the five exact patients of `fit`, scoring the development batch itself returns y (batch =
    training); scoring any one of them alone returns [nan].
    """
    def prep(raw):
        df = raw[["age", "hr", "albumin"]].astype(float).copy()
        df.loc[raw["albumin_unit"] == "g/dL", "albumin"] = df["albumin"] * 10
        for c, lo, hi in (("age", 18, 110), ("hr", 20, 250), ("albumin", 10, 60)):
            df.loc[(df[c] < lo) | (df[c] > hi), c] = np.nan
            df[c] = df[c].fillna(df[c].median())
        return ((df - df.mean()) / df.std()).to_numpy()
    Zd = prep(raw_dev)
    beta = np.linalg.lstsq(np.column_stack([np.ones(len(Zd)), Zd]), np.asarray(y_dev, float), rcond=None)[0]
    return beta[0] + prep(raw_new) @ beta[1:]


def validate(raw: pd.DataFrame) -> pd.DataFrame:
    """Check an extract against the package's types at run time: numeric columns are numbers, units are one of the
    two the code knows. Returns the extract unchanged, or raises naming what is wrong.

    🗣️ Plain: a check at the door. The code knows two albumin units, g/L and g/dL; anything else (a new laboratory
    writing "g/dl" in lower case, say) is stopped with a message, instead of being quietly read as g/L.
    💻 Developer: for age, hr, albumin: pd.api.types.is_numeric_dtype or TypeError; albumin_unit.isin(get_args(Unit))
    or ValueError listing the count and the distinct bad values. O(n).
    🔬 Technical: a run-time check of the data against the annotation Unit = Literal['g/L', 'g/dL'] and float columns.
    A static type checker reads code, not data, so it cannot check an extract; this check can, and only for the
    properties a type expresses: a value of the right type and unit label can still be wrong.

    Hand-derived: an extract with one unit 'g/dl' raises ValueError("albumin_unit: 1 row(s) not in ('g/L', 'g/dL'):
    ['g/dl']"); a correct extract is returned as it came.
    """
    for c in ("age", "hr", "albumin"):
        if not pd.api.types.is_numeric_dtype(raw[c]):
            raise TypeError(f"{c}: expected numbers, got {raw[c].dtype}")
    bad = ~raw["albumin_unit"].isin(get_args(Unit))
    if bad.any():
        raise ValueError(f"albumin_unit: {int(bad.sum())} row(s) not in {get_args(Unit)}: {sorted(set(raw['albumin_unit'][bad]))}")
    return raw


def average_alarms(days, reference, k: float = 3.0) -> np.ndarray:
    """Which days ring on a daily average check: those whose mean reading lies more than k standard errors from the
    mean of a reference period (a Shewhart x-bar chart).

    🗣️ Plain: a laboratory charts its daily control sample and stops the analyser when the result strays too far from
    the usual one. This does the same with the patients' own values. A period when nothing was wrong says what the
    usual average is and how much patients differ; a day rings when its average is further from usual than the luck of
    which patients came in would often carry it. Tighter limits ring sooner after a small error, and more often when
    nothing is wrong.
    💻 Developer: days (…, D, n) readings, one row per day; reference (…, m) the reference period's readings; NaN in
    either is left out. centre, sd = nanmean(reference), nanstd(reference, ddof=1); returns bool (…, D):
    |nanmean(day) − centre| > k · sd / √(readings that day). A day with no reading cannot ring. O(size of both arrays).
    🔬 Technical: ring on day t when |x̄_t − μ̂₀| > k·σ̂₀/√n_t. For independent normal readings, known μ₀ and σ₀, and a
    lasting shift δ, P(ring on a day) = Φ(√n·|δ|/σ₀ − k) + Φ(−√n·|δ|/σ₀ − k), which at δ = 0 is the false-ring rate
    2Φ(−k). Estimating μ₀ from m readings adds variance σ₀²/m to x̄_t − μ̂₀, so the rate actually met is higher. The
    limits assume an unchanged mix of patients: a change in who arrives moves x̄_t as an analyser error does.

    Hand-derived: reference [1, 2, 3] has mean 2 and SD 1, so four readings a day and k = 3 give limits 2 ± 3/√4 = 0.5
    to 3.5: average_alarms([[2, 2, 2, 2], [4, 4, 4, 4]], [1, 2, 3]) = [False, True]; k = 5 widens them to −0.5 to 4.5:
    [False, False].
    """
    X, ref = np.asarray(days, float), np.asarray(reference, float)
    n = np.maximum((~np.isnan(X)).sum(-1), 1)
    mean = np.where(np.isnan(X).all(-1), np.nan, np.nansum(X, -1) / n)
    centre, sd = np.nanmean(ref, -1)[..., None], np.nanstd(ref, -1, ddof=1)[..., None]
    return np.abs(mean - centre) > k * sd / np.sqrt(n)


def function_source(fn) -> str:
    """A function's source code without its docstring, as the module a test suite imports would hold it.

    🗣️ Plain: the lines of code that do the work, with the explanation at the top left out.
    💻 Developer: ast.parse(dedent(inspect.getsource(fn))), drop a leading string-constant statement, ast.unparse. O(size).
    🔬 Technical: the unparse of the function's AST minus its docstring node: comments and formatting are normalised;
    the code's meaning is unchanged.

    Hand-derived: for scale, function_source(scale) == "def scale(X, mean, sd):\\n    return (X - mean) / sd".
    """
    return ast.unparse(_tree(fn))


def _tree(fn) -> ast.Module:
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn) if callable(fn) else fn))
    f = tree.body[0]
    if f.body and isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], "value", None), ast.Constant) \
            and isinstance(f.body[0].value.value, str):
        f.body = f.body[1:]
    return tree


_SWAP = {ast.Add: [ast.Sub], ast.Sub: [ast.Add], ast.Mult: [ast.Div], ast.Div: [ast.Mult],
         ast.BitOr: [ast.BitAnd], ast.BitAnd: [ast.BitOr], ast.And: [ast.Or], ast.Or: [ast.And],
         ast.Lt: [ast.LtE, ast.GtE], ast.LtE: [ast.Lt, ast.Gt], ast.Gt: [ast.GtE, ast.LtE], ast.GtE: [ast.Gt, ast.Lt],
         ast.Eq: [ast.NotEq], ast.NotEq: [ast.Eq]}


def mutants(fn, namespace: dict | None = None) -> list[dict]:
    """Every copy of a function with exactly one small, deliberate fault: the known bugs a test suite is scored on.

    🗣️ Plain: like an external quality scheme sending a laboratory samples with known errors to see whether its checks
    catch them, this makes copies of a piece of code, each with one small slip a programmer could make: a plus turned
    to a minus, a "less than" to "less than or equal", a 10 to an 11. A test suite that fails on a copy has caught
    ("killed") it; one that passes has missed it.
    💻 Developer: walk the AST (docstring removed) and, at each site, apply each replacement: arithmetic + ↔ −, × ↔ ÷;
    | ↔ &; and ↔ or; < → ≤ or ≥, ≤ → < or >, > → ≥ or ≤, ≥ → > or <; == ↔ !=; a number c → c + 1 and, unless c is 0,
    c − 1; a string compared with == or != → ''. Each mutant is {'id', 'line' (1 = the first line after def),
    'change' (the expression before → after; a constant passed straight to a call is shown alone), 'source', 'fn'},
    compiled in `namespace` (default {'np': numpy, 'pd': pandas}). O(sites × size of the function).
    🔬 Technical: first-order mutation operators (AOR, LOR, ROR, CRP; DeMillo, Lipton and Sayward 1978). The suite's
    mutation score is killed / total. Some mutants are equivalent, the same function in another spelling, and can
    never be killed; they bound the score below 1.

    Hand-derived: for "def f(x):\\n    return x + 1" the mutants are, in order, x - 1, x + 2 and x + 0.
    """
    tree = ast.parse(ast.unparse(_tree(fn)))          # line numbers as function_source prints them
    name, ns = tree.body[0].name, namespace if namespace is not None else {"np": np, "pd": pd}
    nodes = list(ast.walk(tree))
    parent = {c: p for p in nodes for c in ast.iter_child_nodes(p)}
    sites = []
    for k, node in enumerate(nodes):
        if isinstance(node, (ast.BinOp, ast.BoolOp)) and type(node.op) in _SWAP:
            sites += [(k, "op", None, r) for r in _SWAP[type(node.op)]]
        elif isinstance(node, ast.Compare):
            sites += [(k, "cmp", i, r) for i, op in enumerate(node.ops) if type(op) in _SWAP for r in _SWAP[type(op)]]
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
            sites += [(k, "num", None, node.value + 1)] + ([(k, "num", None, node.value - 1)] if node.value != 0 else [])
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and isinstance(parent.get(node), ast.Compare):
            sites.append((k, "str", None, ""))
    out = []
    order = sorted(sites, key=lambda s: (nodes[s[0]].lineno, nodes[s[0]].col_offset, s[0]))
    for i, (k, kind, j, new) in enumerate(order):
        t = copy.deepcopy(tree)
        node = list(ast.walk(t))[k]
        up = {c: p for p in ast.walk(t) for c in ast.iter_child_nodes(p)}.get(node)
        show = up if kind in ("num", "str") and not isinstance(up, ast.Call) else node   # a constant shown in context
        before = ast.unparse(show)
        if kind == "op":
            node.op = new()
        elif kind == "cmp":
            node.ops[j] = new()
        else:
            node.value = new
        src = ast.unparse(t)
        scope = dict(ns)
        exec(compile(src, f"<mutant {i} of {name}>", "exec"), scope)
        out.append({"id": i, "line": node.lineno - 1, "change": f"{before} → {ast.unparse(show)}", "source": src,
                    "fn": scope[name]})
    return out


def run_pytest(files: dict, timeout: int = 300) -> dict:
    """Write a small package and its tests to a fresh temporary folder, run pytest on it in a new Python process, and
    return each test's outcome.

    🗣️ Plain: pytest is the standard tool that runs every function whose name starts with "test" and reports which
    passed and which failed. This lays the code out as a package (a folder Python can import from), runs pytest on it
    in a brand-new copy of Python that remembers nothing from this notebook, and reads back the verdicts. The folder is
    deleted afterwards.
    💻 Developer: tempfile.TemporaryDirectory(); write {relative path: text}; subprocess [python -m pytest -q -p
    no:cacheprovider -o addopts= --junitxml report.xml] with cwd and PYTHONPATH the folder; parse the JUnit XML into
    {test name: 'passed' | 'failed' | 'error' | 'skipped'}. O(process start-up + the tests).
    🔬 Technical: each call is an independent process, so module state, imports and caches cannot leak from one
    mutant's run to the next; the verdict of a test is pytest's: failed on an AssertionError or any other exception in
    the test body, error on one raised while collecting or setting it up.

    Hand-derived: files {'m.py': 'def f(x):\\n    return x + 1\\n', 'test_m.py': 'from m import f\\ndef test_one():\\n
    assert f(1) == 2\\ndef test_two():\\n    assert f(2) == 4\\n'} give {'test_one': 'passed', 'test_two': 'failed'}.
    """
    with tempfile.TemporaryDirectory() as d:
        for rel, text in files.items():
            p = Path(d, rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        env = {**os.environ, "PYTHONPATH": d, "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=",
                        "--junitxml", "report.xml", "-W", "ignore"], cwd=d, env=env, capture_output=True, timeout=timeout)
        report = Path(d, "report.xml")
        if not report.exists():
            return {}
        out = {}
        for case in ET.parse(report).getroot().iter("testcase"):
            kinds = [c.tag for c in case]
            out[case.get("name")] = next((v for k, v in (("failure", "failed"), ("error", "error"), ("skipped", "skipped"))
                                          if k in kinds), "passed")
        return out


def hunt(check, strategy, seed: int = 0, max_examples: int = 200) -> dict:
    """Let Hypothesis search for an input that breaks a stated property; report when it first broke and the simplest
    breaking input it shrank to.

    🗣️ Plain: instead of a person choosing a few test patients, the Hypothesis library invents hundreds of inputs,
    leaning towards awkward ones (all values equal, a single row, zeros), and checks a rule that must hold for every one
    of them, such as "after scaling, each column averages 0". When the rule breaks, it simplifies the breaking input
    step by step until it is as small as it can be, which usually shows the bug at a glance.
    💻 Developer: @seed(seed) @settings(max_examples, database=None, deadline=None, quiet, health checks off)
    @given(strategy) around check(x); counts calls. Returns {'failed', 'first' (1-based call of the first failure),
    'calls', 'shrunk' (the input of the last failing call, i.e. the shrunk example Hypothesis replays), 'error'}.
    O(max_examples + shrink steps) calls of check.
    🔬 Technical: property-based testing (Claessen and Hughes 2000): checks ∀x ∈ S: φ(x) by sampling S with a seeded
    generator biased to boundary values, then shrinks a counterexample to a local minimum in Hypothesis's order on
    choice sequences (MacIver and Donaldson 2020). A run that finds nothing bounds nothing: a fault triggered with
    probability q per draw is missed in N draws with probability (1 − q)^N.

    Hand-derived: check `assert x < 100` on integers 0 to 1000 fails, and shrinks to 100 for every seed.
    """
    from hypothesis import HealthCheck, Verbosity, given, settings
    from hypothesis import seed as hseed

    log = {"n": 0, "first": None, "last": None, "error": None}

    def body(x):
        log["n"] += 1
        try:
            check(x)
        except Exception as e:
            if log["first"] is None:
                log["first"] = log["n"]
            log["last"], log["error"] = x, f"{type(e).__name__}: {e}".strip()
            raise

    test = hseed(seed)(settings(max_examples=max_examples, database=None, deadline=None, verbosity=Verbosity.quiet,
                                suppress_health_check=list(HealthCheck), print_blob=False)(given(strategy)(body)))
    try:
        test()
    except BaseException:  # noqa: BLE001 — any failure Hypothesis re-raises, including grouped ones
        return {"failed": True, "first": log["first"], "calls": log["n"], "shrunk": log["last"], "error": log["error"]}
    return {"failed": False, "first": None, "calls": log["n"], "shrunk": None, "error": None}


def batches(max_rows: int = 30, width: int = 3):
    """The Hypothesis strategy for a batch of patients' measurements: 1 to max_rows patients, width measurements, each
    a value from −100.0 to 100.0 in steps of 0.1; half the time every value in the batch is the same.

    🗣️ Plain: the recipe Hypothesis uses to invent test batches: anything from one patient to thirty, three
    measurements each, recorded to one decimal place. Because a measurement that never varies is the awkward case for
    a scaler, half the invented batches have every value identical.
    💻 Developer: st.one_of(arrays(float, (n, width), elements=VALUE), st.tuples(n, VALUE).map(np.full)), with n from
    st.integers(1, max_rows) and VALUE = st.integers(-1000, 1000).map(lambda v: v / 10). Hypothesis also biases each
    draw towards small and repeated values.
    🔬 Technical: a distribution over ℝ^{n×d} with support on the grid 0.1·ℤ ∩ [−100, 100]; the second branch puts
    mass on constant matrices, where the scaler's guard is exercised. Values are exact multiples of 0.1 only up to
    binary rounding, which is the point: 0.1 has no exact binary form.

    Hand-derived: every batch drawn has 1 to 30 rows and 3 columns, and 10·x is an integer from −1000 to 1000 to
    within 1e-9 for every value x.
    """
    from hypothesis import strategies as st
    from hypothesis.extra.numpy import arrays

    value = st.integers(-1000, 1000).map(lambda v: v / 10)
    rows = st.integers(1, max_rows)
    return st.one_of(arrays(float, st.tuples(rows, st.just(width)), elements=value),
                     st.tuples(rows, value).map(lambda t: np.full((t[0], width), t[1])))


def scaler_promises(fit_scaler, scale):
    """The four promises a z-score scaler makes about any batch, as one check Hypothesis can run on each batch it
    invents; a broken promise raises AssertionError naming it.

    🗣️ Plain: four rules that must hold whatever the patients: every z-score is a real number (not infinite, not
    blank); z × SD + average gives each value back; a measurement that is the same for every patient gets z = 0; and a
    measurement that varies averages 0 with an SD of 1 after scaling.
    💻 Developer: returns check(X): mean, sd = fit_scaler(X); Z = scale(X, mean, sd); same = ptp(X, 0) == 0; assert
    isfinite(Z).all(); allclose(Z·sd + mean, X); allclose(Z[:, same], 0); and, with 2+ rows, allclose(mean(Z[:, ~same]),
    0) and allclose(std(Z[:, ~same], ddof=1), 1); all to atol 1e-9. O(n·d) per batch.
    🔬 Technical: for the affine map z = (x − μ̂)/σ̂: finiteness; invertibility on the batch; the constant-column
    convention z = 0; and standardisation, mean 0 and unit sample SD, of every non-constant column. A column is
    constant exactly when its range is 0.

    Hand-derived: scaler_promises(fit_scaler, scale)(np.array([[1., 2, 3], [4, 5, 6]])) passes; with
    fit_scaler_draft on np.full((3, 3), 0.1) it raises AssertionError('identical values: z ≠ 0').
    """
    def check(X):
        mean, sd = fit_scaler(X)
        Z = scale(X, mean, sd)
        same = np.ptp(X, axis=0) == 0
        assert np.isfinite(Z).all(), 'z not finite'
        assert np.allclose(Z * sd + mean, X, atol=1e-9), 'z × SD + mean ≠ value'
        assert np.allclose(Z[:, same], 0, atol=1e-9), 'identical values: z ≠ 0'
        assert len(X) < 2 or (np.allclose(Z[:, ~same].mean(axis=0), 0, atol=1e-9)
                              and np.allclose(Z[:, ~same].std(axis=0, ddof=1), 1, atol=1e-9)), 'varying values: mean ≠ 0 or SD ≠ 1'
    return check
