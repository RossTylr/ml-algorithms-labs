"""datasets.load_ed_queue — the queue's bookkeeping, its known mechanism, and the manifest rows that use it."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
import pytest

from datasets import load_ed_queue
from shared.methods.simulation import queue_balance


def test_ed_queue_columns_and_determinism():
    df = load_ed_queue(n=300)
    assert list(df.columns) == ["patient_id", "arrival_min", "arrival_hour", "wait_min", "treatment_min", "start_min", "departure_min", "clinician"]
    assert len(df) == 300 and df.notna().all().all() and df.arrival_min.is_monotonic_increasing
    pd.testing.assert_frame_equal(df, load_ed_queue(n=300))
    assert not df.equals(load_ed_queue(n=300, seed=7))


def test_ed_queue_conserves_patients():
    df, truth = load_ed_queue(n=2000, return_truth=True)
    assert (df.wait_min >= 0).all() and set(df.clinician) == set(range(truth["clinicians"]))
    assert np.allclose(df.start_min, df.arrival_min + df.wait_min) and np.allclose(df.departure_min, df.start_min + df.treatment_min)
    run = {"arrival": df.arrival_min, "start": df.start_min, "departure": df.departure_min}
    seen = queue_balance(df.arrival_min, run, np.linspace(0, df.departure_min.max(), 200))
    assert (seen["lost"] == 0).all() and seen["in_treatment"].max() == truth["clinicians"]


def test_ed_queue_recovers_its_mechanism():
    df, truth = load_ed_queue(n=40000, return_truth=True)
    assert df.treatment_min.mean() == pytest.approx(truth["treatment_mean_min"], rel=0.03)
    days = df.arrival_min.max() / 1440
    by_hour = df.groupby("arrival_hour").size().reindex(range(24)).to_numpy() / days
    assert np.allclose(by_hour, truth["arrivals_per_hour"], rtol=0.12)
    assert truth["utilisation"] == pytest.approx(truth["arrivals_per_hour"].mean() * truth["treatment_mean_min"] / 60 / truth["clinicians"])
    assert truth["utilisation"] < 1
