"""shared.methods.anomaly — monitor faults and the items that show them (module 10, Isolation Forest, 01).

datasets.load_vitals holds spikes, stuck values and dropouts at a low rate and no drift. inject_monitor_faults adds spikes,
stuck values and drift at a chosen share of hours, and history_items sets each reading beside the same patient's own last
day. The detectors live elsewhere: ensembles.isolation_* for the forest, scaling.fit_scaler and transform for a Z-score.

d holds one row per patient-hour, whole stays of equal length, sorted by patient then hour, as load_vitals returns it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["inject_monitor_faults", "history_items"]

VITALS = ("hr", "rr", "spo2", "sbp", "temp")


def _stays(d, names) -> dict:
    """Each named column as a patients × hours array; raises unless the stays are whole, equal in length and in order."""
    hours = d.groupby("patient_id", sort=False).size().unique()
    H = int(hours[0])
    if len(hours) != 1 or not (d["hour"].to_numpy().reshape(-1, H) == np.arange(H)).all():
        raise ValueError("d must hold whole stays of equal length, sorted by patient and hour")
    return {v: d[v].to_numpy(float).reshape(-1, H).copy() for v in names}


def inject_monitor_faults(d, share: float = 0.05, seed: int = 42, start: int = 24, spike: float = 60, stuck_hours: int = 6,
                          drift_hours: int = 12, drift_per_hour: float = 3) -> pd.DataFrame:
    """Make a known share of hourly readings faulty: spikes, stuck values and drift, a third of the faulty hours each.

    🗣️ Plain: break the monitor on purpose, and keep a note of when. A spike throws one heart rate 60 beats up or down.
    A stuck sensor repeats one heart rate and one oxygen level for 6 hours. A drifting sensor adds 3 mmHg an hour to the
    blood pressure, or takes it off, for 12 hours.
    💻 Developer: share/3 of the hours from `start` on goes to each kind; events = round(that / event length), each at a
    random stay and hour, redrawn if it would overlap another fault. Returns a copy of d with the readings changed and two
    columns: fault ('none', 'spike', 'stuck', 'drift') and fault_hour (1, 2, … within the event, 0 if none). Raises
    ValueError if the faults do not fit. O(n) memory.
    🔬 Technical: x′ = x + s·A at one hour (spike); x′(t) = x(t₀) for t₀ ≤ t < t₀ + L on hr and spo2 (stuck, so the first
    frozen hour is a true reading); x′(t₀ + k − 1) = x + s·b·k, k = 1, …, L on sbp (drift), s = ±1 with equal chance.
    Spike and stuck are load_vitals' own mechanisms; the drift, and the share, are ASSUMED. Which
    hours are faulty is drawn without looking at the patient, so a fault is as likely in a sick patient as in a well one.

    Hand-derived: 10 stays of 60 hours from hour 24 give 360 hours; share 0.2 gives each kind 0.2/3 · 360 = 24 hours: 24
    spikes, 24/6 = 4 stuck events, 24/12 = 2 drifts, whose last hour is off by 3 · 12 = 36 mmHg.
    """
    A, d, rng = _stays(d, ("hr", "spo2", "sbp")), d.copy(), np.random.default_rng(seed)
    n, H = A["hr"].shape
    kind, step = np.full((n, H), "none", object), np.zeros((n, H), int)
    for name, L in (("drift", int(drift_hours)), ("stuck", int(stuck_hours)), ("spike", 1)):  # longest first, while there is room
        left = int(round(share / 3 * n * (H - start) / L))
        for _ in range(200 * left + 1):
            if not left:
                break
            p, h, s = int(rng.integers(n)), int(rng.integers(start, H - L + 1)), int(rng.choice([-1, 1]))
            at = slice(h, h + L)
            if (kind[p, at] != "none").any():
                continue
            kind[p, at], step[p, at], left = name, np.arange(1, L + 1), left - 1
            if name == "spike":
                A["hr"][p, h] += s * spike
            elif name == "stuck":
                A["hr"][p, at], A["spo2"][p, at] = A["hr"][p, h], A["spo2"][p, h]
            else:
                A["sbp"][p, at] += s * drift_per_hour * np.arange(1, L + 1)
        if left:
            raise ValueError(f"{left} {name} events did not fit: lower the share")
    for v, a in A.items():
        d[v] = a.ravel()
    d["fault"], d["fault_hour"] = kind.ravel(), step.ravel()
    return d


def history_items(d, window: int = 24, names=VITALS) -> pd.DataFrame:
    """Each reading set beside the same patient's own past: how far from usual, and for how many hours unchanged.

    🗣️ Plain: two questions per vital sign that a nurse would ask. How far is this from the patient's usual, the middle
    value of their last 24 hours? And for how many hours has the number on the screen not changed at all?
    💻 Developer: for each v in names, `v from usual` = x[t] − median(x[t − window : t]) (fewer hours near the start, NaN
    at hour 0) and `v unchanged` = the count of hours up to t with x equal to the hour before, 0 if it has just changed.
    Looks only backwards, so it can run live. O(n·window) per vital; returns one row per row of d, usual items first.
    🔬 Technical: u_t = x_t − med(x_{t−w}, …, x_{t−1}) and r_t = (r_{t−1} + 1)·1(x_t = x_{t−1}), r_0 = 0. The median ignores
    a single spike in the window. For continuous readings r_t = 0 almost surely; recording to whole units makes short
    runs ordinary.

    Hand-derived: hr 70, 72, 72, 72, 130 gives from usual NaN, 72 − 70 = 2, 72 − 71 = 1, 72 − 72 = 0, 130 − 72 = 58, and
    unchanged 0, 0, 1, 2, 0.
    """
    usual, same = {}, {}
    for v, a in _stays(d, names).items():
        u, r = np.full(a.shape, np.nan), np.zeros(a.shape)
        for t in range(1, a.shape[1]):
            u[:, t] = a[:, t] - np.median(a[:, max(0, t - window):t], axis=1)
            r[:, t] = np.where(a[:, t] == a[:, t - 1], r[:, t - 1] + 1, 0)
        usual[f"{v} from usual"], same[f"{v} unchanged"] = u.ravel(), r.ravel()
    return pd.DataFrame(usual | same, index=d.index)
