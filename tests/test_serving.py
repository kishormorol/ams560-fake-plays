import functools
import threading
import time

import numpy as np
import pytest

from fakeplays.serving import (ProcessScorerPool, arrival_times, capacity, make_scorer, percentile,
                               run, standin_scorers, sweep)

# Small stand-in costs keep each run short; 2 workers at 2 ms is at most ~1,000 requests/s.
CHEAP, FULL = make_scorer(0.2), make_scorer(2.0)
OVERLOAD = 2500  # requests/s, well past what the pool can serve
LOW = 80


def counting(scorer):
    calls, lock = [], threading.Lock()

    def score(request):
        with lock:
            calls.append(request)
        return scorer(request)
    return score, calls


def test_percentile_is_nearest_rank():
    values = list(range(100, 0, -1))  # 1..100, unsorted
    assert (percentile(values, 50), percentile(values, 95), percentile(values, 99)) == (50, 95, 99)
    assert percentile(values, 100) == 100 and percentile([7], 99) == 7
    rng = np.random.default_rng(0).exponential(size=501)
    assert percentile(rng, 99) == np.percentile(rng, 99, method="inverted_cdf")
    assert np.isnan(percentile([], 50))


def test_arrivals_follow_the_rate():
    assert len(arrival_times(100, 1.0, "constant")) == 100
    t = arrival_times(1000, 2.0, seed=1)
    assert 1800 < len(t) < 2200 and np.all(np.diff(t) >= 0) and t.max() < 2.0


def test_latency_counts_from_intended_send_time():
    # One worker stalls 200 ms on the first request. Open-loop, the ~20 requests scheduled during
    # the stall all wait, so the tail shows it; a closed-loop client would record one slow sample.
    stalled = []

    def scorer(request):
        if not stalled:
            stalled.append(request)
            time.sleep(0.2)
    row = run(100, 0.5, workers=1, cheap=scorer, full=scorer, process="constant")
    assert row["requests"] == 50
    assert row["p95_ms"] > 150
    assert row["max_queue"] >= 15


def test_overload_tail_grows_with_queue_wait():
    low = run(LOW, 0.5, workers=2, cheap=CHEAP, full=FULL)
    high = run(OVERLOAD, 0.5, workers=2, cheap=CHEAP, full=FULL)
    # Margin kept at 5x so a busy laptop's low-load hiccups cannot fail it; typically it is >50x.
    assert high["p99_ms"] > 200 and high["p99_ms"] > 5 * low["p99_ms"]
    assert high["max_queue"] > 50 and high["achieved_rps"] < OVERLOAD


def test_backpressure_bounds_the_tail_under_overload():
    full, full_calls = counting(FULL)
    cheap, cheap_calls = counting(CHEAP)
    static = run(OVERLOAD, 0.3, "static", workers=2, cheap=cheap, full=full)
    assert len(full_calls) == static["requests"] and not cheap_calls
    full_calls.clear()
    bp = run(OVERLOAD, 0.3, "backpressure", workers=2, cheap=cheap, full=full, high_ms=20, low_ms=5)
    assert len(full_calls) + len(cheap_calls) == bp["requests"] and cheap_calls and full_calls
    assert bp["full_share"] < 0.8 and static["full_share"] == 1.0
    assert bp["p99_ms"] < static["p99_ms"] / 3


def test_backpressure_uses_full_scorer_at_low_load():
    row = run(LOW, 0.5, "backpressure", workers=2, cheap=CHEAP, full=FULL)
    assert row["full_share"] >= 0.9


def test_requests_reach_the_scorer_and_bad_policy_fails():
    full, calls = counting(lambda r: 0.0)
    run(50, 0.2, workers=1, full=full, cheap=full, requests=["acct_a", "acct_b"], process="constant")
    assert set(calls) == {"acct_a", "acct_b"}
    with pytest.raises(ValueError):
        run(10, 0.1, policy="fastest")


def test_sweep_has_both_policies_per_load():
    df = sweep(loads=(0.5,), duration_s=0.2, workers=2, cheap=CHEAP, full=FULL)
    assert sorted(df["policy"]) == ["backpressure", "static"]
    assert {"p50_ms", "p95_ms", "p99_ms", "full_share", "achieved_rps"} <= set(df.columns)


def test_detail_has_latency_per_request_and_nan_when_dropped():
    row = run(OVERLOAD, 0.2, workers=1, cheap=CHEAP, full=FULL, max_queue=5, detail=True)
    lat, used = row["latency_ms"], row["used_full"]
    assert len(lat) == len(used) == row["requests"] and row["dropped"] > 0
    assert np.isnan(lat).sum() == row["dropped"] and (lat[~np.isnan(lat)] > 0).all()
    assert not used[np.isnan(lat)].any()


def test_threads_per_worker_caps_native_threads_in_each_worker():
    import sklearn.ensemble  # noqa: F401  loads OpenMP, as the real scorers do
    from threadpoolctl import threadpool_info
    seen = []

    def scorer(request):
        seen.append([lib["num_threads"] for lib in threadpool_info()])
    run(50, 0.2, workers=2, cheap=scorer, full=scorer, process="constant", threads_per_worker=1)
    assert seen and all(counts for counts in seen)  # OpenMP is visible (8 threads by default)
    assert all(n == 1 for counts in seen for n in counts)
    assert capacity(2, scorer, seconds=0.1, threads_per_worker=1)["measured_rps"] > 0


STANDIN = functools.partial(standin_scorers, 0.2, 2.0, 7)  # picklable factory for child processes


@pytest.fixture(scope="module")
def process_pool():
    with ProcessScorerPool(STANDIN, workers=2) as pool:
        yield pool


def test_process_pool_serves_both_policies(process_pool):
    assert process_pool.n_requests == 7 and process_pool.workers == 2
    low = run(LOW, 0.5, "backpressure", pool=process_pool, detail=True)
    assert low["backend"] == "process" and low["workers"] == 2 and low["full_share"] >= 0.9
    assert not np.isnan(low["latency_ms"]).any()
    static = run(OVERLOAD, 0.3, "static", pool=process_pool)
    bp = run(OVERLOAD, 0.3, "backpressure", pool=process_pool, high_ms=20, low_ms=5)
    # Children run the cheap scorer without GIL contention, so the queue drains fast and the
    # cheap share is smaller than on threads; the fallback must still engage and bound the tail.
    assert static["full_share"] == 1.0 and bp["full_share"] < 0.95
    assert bp["p99_ms"] < static["p99_ms"] / 3


def test_process_pool_capacity_and_sweep(process_pool):
    cap = capacity(pool=process_pool, seconds=0.3)
    assert cap["measured_rps"] > 0 and cap["service_ms"] > 0
    df = sweep(loads=(0.5,), duration_s=0.2, pool=process_pool)
    assert set(df["backend"]) == {"process"} and len(df) == 2


def _broken_factory():
    raise RuntimeError("no models here")


def test_process_pool_reports_startup_failure():
    with pytest.raises(RuntimeError, match="no models here"):
        ProcessScorerPool(_broken_factory, workers=1)
