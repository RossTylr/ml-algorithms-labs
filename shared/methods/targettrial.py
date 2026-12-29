"""shared.methods.targettrial — asking routine records the question a randomised trial would have asked (module 31,
Target Trial Emulation, 31.11.01): write the trial's protocol first, then make the record follow it, with eligibility,
assignment and the start of follow-up all at one time zero.

`align` turns each patient's months (time zero, treatment start, outcome) into a trial's rows: eligible or not, arm, and
the outcome within the horizon. An assignment window longer than one month assigns treatment by what happened after time
zero, which is how immortal time enters. `cumulative_risk` gives each arm's share, weighted or not, with the outcome by
each month of follow-up. `prescribing_world` is the world these are tried on: the prescribing generator's baskets and its
adverse-event rules, laid out over months under stated assumptions, with both of each patient's outcomes kept so that the
trial nobody ran can be run. Adjusting for confounding is `causal.propensity_scores` and `causal.weighted_effect`.

Conventions. Months are whole numbers counted from the record's opening, month 0. A month that never came (no treatment,
no outcome) is np.inf; a patient with no time zero has np.nan there. Outcomes and arms are 0/1. Risks are shares of
patients, between 0 and 1."""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["align", "cumulative_risk", "prescribing_world"]

ANTICOAG = ("warfarin", "doac")            # an NSAID with either meets the generator's first rule; lmwh meets none


def align(zero, start, event, horizon: int = 12, window: int = 1) -> dict:
    """A trial's rows from a record: who is eligible at time zero, which arm each is in, and whether the outcome came.

    🗣️ Plain: a trial starts everyone's clock at the moment they are randomised, and only patients well at that moment are
    let in. Do the same with the record: pick the moment the choice was made (time zero), keep the patients still free of
    the outcome then and not already on the treatment, sort them by what was done at that moment, and count outcomes from
    then on. If a patient is instead called "treated" because the treatment came some months later, those months count as
    theirs although they had to survive them to be treated at all: that is immortal time.
    💻 Developer: eligible = isfinite(zero) & event ≥ zero & start ≥ zero; arm = eligible & zero ≤ start < zero + window;
    outcome = eligible & event < zero + horizon; time = event − zero where outcome, else inf. window = 1 is "treated at time
    zero"; window = horizon is "treated at any time during follow-up". Vectorised, O(n). Returns {'eligible', 'arm',
    'outcome', 'time'}, each one entry per patient (arm and outcome 0 where not eligible).
    🔬 Technical: emulation of a target trial (Hernán and Robins 2016) needs eligibility E, assignment A and the start of
    follow-up all defined at t₀. With window w > 1, A depends on the history up to t₀ + w − 1, after follow-up began, so
    A = 1 requires the outcome to be absent until treatment starts: the outcome in [t₀, start) is counted only in the
    untreated arm (immortal time; Suissa 2008). Cloning each patient into every strategy, with censoring at deviation and
    weights, is the fix when strategies differ only after t₀; it is not implemented here.

    Hand-derived: (zero, start, event) = (2, 2, 5): eligible, arm 1, outcome 1, time 3. (2, inf, 1): not eligible (outcome
    before time zero). (1, 0, 9): not eligible (treated before time zero). (0, 4, inf): arm 0 with window 1, arm 1 with
    window 12, outcome 0. (0, inf, 3): arm 0, outcome 1, time 3. (nan, inf, inf): not eligible.
    """
    zero, start, event = (np.asarray(a, float) for a in (zero, start, event))
    if not (zero.shape == start.shape == event.shape) or zero.ndim != 1:
        raise ValueError("zero, start and event are one month per patient, of equal length")
    if horizon < 1 or window < 1:
        raise ValueError("horizon and window are whole months, at least 1")
    ok = np.isfinite(zero)
    z = np.where(ok, zero, 0.0)
    eligible = ok & (event >= z) & (start >= z)
    arm = eligible & (start >= z) & (start < z + window)
    outcome = eligible & (event < z + horizon)
    return {"eligible": eligible, "arm": arm.astype(int), "outcome": outcome.astype(int),
            "time": np.where(outcome, event - z, np.inf)}


def cumulative_risk(time, t, w=None, horizon: int = 12) -> dict:
    """Each arm's share with the outcome by the end of each month of follow-up, weighted or not.

    🗣️ Plain: line both arms up at time zero and, month by month, count how many in each have had the outcome so far, as a
    share of everyone who started in that arm. With weights, each patient counts for as many as they stand for. Nobody
    leaves follow-up early here, so a plain share is the risk; with losses it would not be.
    💻 Developer: for m in 0 … horizon − 1: Σ w·t·[time ≤ m] / Σ w·t, and the same with 1 − t. O(n·horizon). Returns
    {'month', 'treated', 'untreated', 'difference'}.
    🔬 Technical: F_a(m) = Σᵢ wᵢ 1[Aᵢ = a] 1[Tᵢ ≤ m] / Σᵢ wᵢ 1[Aᵢ = a], the Hájek estimate of P(Y^a(m) = 1) when wᵢ are
    inverse probability weights and there is no censoring (with censoring, a weighted Kaplan-Meier is needed instead).

    Hand-derived: treated times 0, 2, inf; untreated 1, inf; no weights. Treated 1/3, 1/3, 2/3 at months 0, 1, 2; untreated
    0, 1/2, 1/2. With weights 2, 1, 1 on the treated, month 0 reads 2/4 = 0.5.
    """
    time, t = np.asarray(time, float), np.asarray(t, int)
    w = np.ones(len(t)) if w is None else np.asarray(w, float)
    if not np.isin(t, (0, 1)).all() or t.min() == t.max():
        raise ValueError("t must be 0s and 1s holding both arms")
    month = np.arange(horizon)
    hit = time[None, :] <= month[:, None]
    a, b = w * (t == 1), w * (t == 0)
    tr, un = hit @ a / a.sum(), hit @ b / b.sum()
    return {"month": month, "treated": tr, "untreated": un, "difference": tr - un}


def _first(hit) -> np.ndarray:
    """The first month each row is True, inf where never."""
    return np.where(hit.any(1), hit.argmax(1), np.inf)


def prescribing_world(frame, gap: int = 11, hazard: float = 0.03, caution: float = 0.35, centre: float = 11.0,
                      lean: float = 0.0, months: int = 24, horizon: int = 12, seed: int = 0) -> pd.DataFrame:
    """The prescribing generator's patients laid out over months: a pain visit at which an NSAID is or is not started,
    and the adverse event arriving month by month while a harmful pair is held. ASSUMED, not in the generator, which has
    no dates.

    🗣️ Plain: the generator gives each patient a list of medicines and says which pairs cause an adverse event. This adds a
    calendar. Every medicine on the list is taken from the first month, except that NSAIDs are not on it. Patients with a
    pain condition come to a pain visit some months in, where the prescriber may start an NSAID: less often the more
    medicines the patient already takes. Each month a harmful pair is held, the event has a set chance of happening, and
    the record stops at the first one. Because the world is made, each patient's outcome with and without the NSAID is kept.
    💻 Developer: frame = datasets.load_prescribing(as_frame=True). Per patient: meds = drugs held other than an NSAID (the
    generator's NSAID draw is dropped; the visit decides); k0 = rules met without an NSAID (opioid + benzodiazepine;
    ssri + mirtazapine if a 0.6 coin makes the patient susceptible); adds = 1 if warfarin or a DOAC is held (an NSAID then
    meets a rule), 0 otherwise, LMWH included. visit ~ uniform on 0 … gap for patients with the pain condition. The
    prescriber starts an NSAID at the visit with p = σ(lean − caution·(meds − centre)), if the patient reaches it free of
    the event. Month m holds k(m) rules, k0 + adds·[NSAID started, m ≥ visit], and the event comes in month m with chance
    1 − (1 − hazard)^k(m). event_if_nsaid and event_if_not are each patient's event month under each strategy, whatever the
    prescriber chose; event is the one that happened. O(n·months) time and memory. Columns: patient_id, age_band, conditions, meds, mh_meds,
    anticoag, pain, opioid_benzo, ssri_mirtazapine, susceptible, k0, adds, visit, p_nsaid, decide, start, event,
    event_if_nsaid, event_if_not, risk_if_nsaid, risk_if_not.
    🔬 Technical: discrete-time hazard 1 − (1 − h)^k(m), so each rule acts independently and the 12-month risk from the
    visit, given no event before it, is 1 − (1 − h)^{12(k0 + a)} with an NSAID and 1 − (1 − h)^{12·k0} without
    (risk_if_nsaid, risk_if_not, with 12 = horizon). The two event months share one uniform per patient-month (common
    random numbers), so they agree before the visit. Treatment depends on meds alone; meds and the rules share drugs, which
    is the confounding. The generator's rules hold for an NSAID only with warfarin or a DOAC, so the effect is 0 for every
    patient whose anticoagulant is LMWH alone.

    Hand-derived: one patient holding warfarin, opioid, benzodiazepine and the pain condition: meds 3, k0 1, adds 1; with
    hazard 0.5 and horizon 1, risk_if_not 0.5 and risk_if_nsaid 1 − 0.5² = 0.75. With lean 50 the NSAID is started at the
    visit whenever the patient reaches it; with gap 0 the visit is month 0.
    """
    f = pd.DataFrame(frame)
    pid, row = np.unique(f.patient_id.to_numpy(), return_inverse=True)
    items, col = np.unique(f["item"].to_numpy(str), return_inverse=True)
    held = np.zeros((len(pid), len(items)), bool)
    held[row, col] = True
    where = {name: j for j, name in enumerate(items)}
    has = lambda name: held[:, where[name]] if name in where else np.zeros(len(pid), bool)   # noqa: E731
    age = f.groupby("patient_id").age_band.first().reindex(pid).to_numpy()
    cond = np.char.startswith(items.astype(str), "cond:")
    n, rng = len(pid), np.random.default_rng(seed)
    meds = held[:, ~cond & (items != "nsaid")].sum(1)
    mh = held[:, np.isin(items, ["ssri", "benzodiazepine", "antipsychotic", "mirtazapine"])].sum(1)
    susceptible = rng.random(n) < 0.6
    ob, sm = has("opioid") & has("benzodiazepine"), has("ssri") & has("mirtazapine")
    k0 = ob.astype(int) + (sm & susceptible).astype(int)
    warf_doac = has("warfarin") | has("doac")
    adds = warf_doac.astype(int)
    pain = has("cond:pain")
    visit = np.where(pain, rng.integers(0, gap + 1, n), np.nan)
    p = 1 / (1 + np.exp(-(lean - caution * (meds - centre))))
    decide = rng.random(n) < p
    U = rng.random((n, months))
    m = np.arange(months)[None, :]
    on = m >= np.where(pain, visit, np.inf)[:, None]                                  # an NSAID from the visit, if started
    event_not = _first(U < 1 - (1 - hazard) ** k0[:, None])
    event_nsaid = _first(U < 1 - (1 - hazard) ** (k0[:, None] + adds[:, None] * on))
    reached = pain & decide & (event_not >= np.where(pain, visit, np.inf))
    start = np.where(reached, visit, np.inf)
    anticoag = np.where(warf_doac, "warfarin/doac", np.where(has("lmwh"), "lmwh only", "none"))
    return pd.DataFrame({
        "patient_id": pid, "age_band": age, "conditions": held[:, cond].sum(1),
        "meds": meds, "mh_meds": mh, "anticoag": anticoag, "pain": pain, "opioid_benzo": ob, "ssri_mirtazapine": sm,
        "susceptible": susceptible, "k0": k0, "adds": adds, "visit": visit, "p_nsaid": p, "decide": decide & pain,
        "start": start, "event": np.where(reached, event_nsaid, event_not), "event_if_nsaid": event_nsaid,
        "event_if_not": event_not,
        "risk_if_nsaid": np.where(pain, 1 - (1 - hazard) ** (horizon * (k0 + adds)), np.nan),
        "risk_if_not": np.where(pain, 1 - (1 - hazard) ** (horizon * k0), np.nan)})
