import numpy as np
import pandas as pd
import pytest

from fakeplays.detector import inject_monthly
from fakeplays.live import (ci95, experiment, fit, make_scorers, recall_under_load,
                            threshold_at_fpr)


@pytest.fixture(scope="module")
def served(real):
    two_months = pd.concat([real, real.assign(ts=real["ts"] + pd.Timedelta(days=31))], ignore_index=True)
    labeled = inject_monthly(two_months, "mixed", n_campaigns=4, streams_per_campaign=200, seed=0)
    return fit(labeled, seed=0, split_at="2008-02-01")


def test_live_scorers_reproduce_offline_scores(served):
    test, models, requests = served
    cheap, full = make_scorers(models)
    for i in range(0, len(test), max(1, len(test) // 10)):
        assert cheap(requests[i]) == pytest.approx(test.loc[i, "p_behavioral"])
        assert full(requests[i]) == pytest.approx(test.loc[i, "p_combined"])


def test_recall_follows_which_scorer_served():
    test = pd.DataFrame({"label": [True, True, False, False], "fake_streams": [10, 30, 0, 0],
                         "p_behavioral": [0.9, 0.1, 0.2, 0.1], "p_combined": [0.9, 0.9, 0.2, 0.1]})
    full = recall_under_load(test, np.ones(4, bool), thr_cheap=0.5, thr_full=0.5)
    cheap = recall_under_load(test, np.zeros(4, bool), thr_cheap=0.5, thr_full=0.5)
    assert full == {"recall": 1.0, "stream_recall": 1.0, "fpr": 0.0}
    assert cheap["recall"] == 0.5 and cheap["stream_recall"] == 0.25


def test_threshold_keeps_fpr_within_target():
    rng = np.random.default_rng(0)
    label = rng.random(2000) < 0.2
    score = rng.random(2000) + label
    thr = threshold_at_fpr(label, score, 0.01)
    assert (score[~label] >= thr).mean() <= 0.01
    assert np.isnan(ci95([1.0])) and ci95([1.0, 1.0, 1.0]) == 0.0


def test_experiment_rows(served):
    test, models, requests = served
    cheap, full = make_scorers(models)
    runs = experiment(test, requests, cheap, full, loads=(0.5,), repeats=2, duration_s=0.3)
    assert len(runs) == 4 and set(runs["policy"]) == {"static", "backpressure"}
    assert runs["recall"].between(0, 1).all() and (runs.loc[runs["policy"] == "static", "full_share"] == 1).all()
