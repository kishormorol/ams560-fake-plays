import numpy as np
import pytest

from fakeplays.serving import ReviewQueue, make_scorer, run, spike_times


def test_fifo_review_queue_serves_at_its_rate():
    q = ReviewQueue(rate=2.0)  # one case every 0.5 s
    for i in range(4):
        q.add(i, 0.5, 0.0)
    q.advance(10.0)
    assert [q.reviewed[i] for i in range(4)] == [0.0, 0.5, 1.0, 1.5]
    assert q.backlog(10.0) == 0


def test_idle_reviewers_start_on_arrival_and_wait_reflects_backlog():
    q = ReviewQueue(rate=1.0)
    q.add(0, 0.9, 5.0)
    q.add(1, 0.9, 5.2)
    assert q.reviewed == {0: 5.0}
    assert q.wait_s(5.3) == pytest.approx(1.0)  # one case pending, 1 case/s
    q.advance(6.0)
    assert q.reviewed[1] == pytest.approx(6.0)


def test_priority_queue_reviews_highest_score_first_and_drops_lowest():
    q = ReviewQueue(rate=1.0, discipline="priority", max_pending=2)
    q.add(0, 0.5, 0.0)      # reviewed at once (reviewers idle)
    q.add(1, 0.2, 0.1)
    q.add(2, 0.9, 0.2)
    q.add(3, 0.6, 0.3)      # queue holds 3 > 2: the 0.2 case is dropped
    assert q.dropped == [1]
    q.advance(5.0)
    assert q.reviewed[2] < q.reviewed[3]
    assert 1 not in q.reviewed


def test_spike_schedule_has_more_arrivals_in_the_burst():
    t = spike_times(10, 100, duration_s=30, spike_start_s=10, spike_len_s=5, seed=0)
    assert np.all(np.diff(t) >= 0) and t.min() >= 0 and t.max() < 30
    burst = ((t >= 10) & (t < 15)).sum()
    calm = ((t >= 0) & (t < 10)).sum()
    assert burst > 3 * calm


def test_run_records_flags_and_review_waits():
    cheap, full = make_scorer(0.1), make_scorer(0.5)
    send = np.linspace(0, 0.5, 50)
    q = ReviewQueue(rate=20.0)
    r = run(0, 0.5, "backpressure_review", 2, cheap, full, send=send, detail=True,
            flag=lambda i, s, f: i % 2 == 0, review=q, review_high_s=0.5, drain_s=5.0)
    assert r["requests"] == 50 and r["flagged"] == 25
    assert r["reviewed"] == 25 and r["review_backlog_end"] == 0
    waits = r["review_start_s"] - r["flag_time_s"]
    assert np.nanmin(waits) >= 0
    assert np.isnan(r["review_start_s"][1])  # never flagged


def test_backpressure_review_requires_a_queue():
    with pytest.raises(ValueError):
        run(10, 0.1, "backpressure_review")
