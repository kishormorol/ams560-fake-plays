import numpy as np
import pandas as pd
import pytest

from fakeplays.d4final import bound_check, offline, one_run, pareto3, timeline
from fakeplays.detector import inject_monthly
from fakeplays.live import fit, make_scorers
from fakeplays.serving import spike_times


@pytest.fixture(scope="module")
def served(real):
    two_months = pd.concat([real, real.assign(ts=real["ts"] + pd.Timedelta(days=31))], ignore_index=True)
    labeled = inject_monthly(two_months, "mixed", n_campaigns=4, streams_per_campaign=200, seed=0)
    return fit(labeled, seed=0, split_at="2008-02-01")


@pytest.mark.parametrize("policy", ["static", "backpressure", "backpressure_review",
                                    "backpressure_priority", "backpressure_auto"])
def test_one_run_reports_all_three_axes(served, policy):
    test, models, requests = served
    cheap, full = make_scorers(models)
    off = offline(test)
    send = spike_times(20, 80, 1.0, 0.3, 0.3, seed=0)
    r, d = one_run(test, requests, cheap, full, policy, off, review_rate=5.0, send=send, drain_s=2.0)
    assert r["policy"] == policy and r["requests"] == len(send)
    for k in ("p99_ms", "recall", "actioned_recall", "review_wait_p95_s", "R_full_run"):
        assert k in r
    assert 0 <= r["actioned_recall"] <= r["recall_1000ms"] + 1e-12
    if policy != "backpressure_auto":
        assert r["auto_actioned"] == 0
    tl = timeline(d, horizon_s=3.0)
    assert tl["arrivals"].sum() == len(send) and (tl["review_backlog"] >= 0).all()
    runs = pd.DataFrame([{**r, "load": 1.0, "rep": 0, "high_ms": 50.0}])
    if policy != "static":
        assert bound_check(runs, off)["holds"].all()
    assert pareto3(runs)["pareto"].all()


def test_offline_recalls_are_consistent(served):
    test, _, _ = served
    off = offline(test)
    assert off["R_both"] <= min(off["R_full"], off["R_cheap"]) + 1e-12
    assert off["R_full"] - off["D_full_not_cheap"] == pytest.approx(off["R_both"])
