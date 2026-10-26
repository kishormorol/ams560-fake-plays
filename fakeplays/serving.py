"""D4 serving-cost benchmark: scorer latency under load, with a backpressure fallback.

Reduced scope from the midterm report: latency at three load levels, and a fallback to the
behavioral-only scorer above a latency bound. The service runs in-process (a FIFO queue and a
fixed pool of worker threads); each request is one account to score.

Measurement follows evaluation plan §3.6 (coordinated omission). The load generator is open-loop:
request ``i`` has a fixed intended send time drawn up front, independent of how fast the service
answers, and its latency is completion time minus that *intended* time. If the generator itself
falls behind, the delay counts against the service. Results are p50/p95/p99, never means.

Backpressure trigger: a worker looks at the queueing delay of the request it just took off the
queue (dequeue time minus intended send time, i.e. the age of the oldest waiting request). Above
``high_ms`` the service degrades to the cheap scorer; it returns to the full scorer only once the
delay falls below ``low_ms`` (hysteresis, so it does not flap on every request). Age is used
rather than queue length because it is in the same unit as the latency bound and does not depend
on the cheap/full mix currently being served.

The default scorers are stand-ins: they burn CPU (small matrix products) for a calibrated time,
about 0.5 ms for the behavioral scorer and 5 ms for behavioral + textual, until D2's models are
plugged in through the ``cheap`` / ``full`` arguments. CPU work rather than ``time.sleep`` so that
threads really contend for the CPU and the GIL, as real scorers would.
"""

import collections
import math
import os
import threading
import time

import numpy as np
import pandas as pd

CHEAP_MS = 0.5  # stand-in cost of the behavioral-only scorer
FULL_MS = 5.0   # stand-in cost of behavioral + textual

# 160x160: each product is long enough (~0.1 ms) that threads hand the GIL over rarely; with much
# smaller products the pool thrashed on the GIL and measured capacity swung by 3x between runs.
_A = np.random.default_rng(0).standard_normal((160, 160)) / 160 ** 0.5
_calibration = {}


def _burn(reps):
    x = _A
    for _ in range(reps):
        x = np.tanh(x @ _A)
    return float(x[0, 0])


def _reps_for(cost_ms):
    """Matrix products needed for ``cost_ms`` of work on this machine (measured once)."""
    if "per_rep_ms" not in _calibration:
        _burn(200)  # warm up
        trials = []
        for _ in range(5):
            t0 = time.perf_counter()
            _burn(100)
            trials.append((time.perf_counter() - t0) * 10)
        _calibration["per_rep_ms"] = float(np.median(trials))
    return max(1, round(cost_ms / _calibration["per_rep_ms"]))


def make_scorer(cost_ms):
    """A stand-in scorer that does ``cost_ms`` of CPU work per request and returns a score."""
    reps = _reps_for(cost_ms)

    def score(request):
        return _burn(reps)
    score.cost_ms = cost_ms
    return score


def percentile(values, p):
    """Nearest-rank percentile: the smallest value with at least ``p``% of values at or below it."""
    v = sorted(values)
    if not v:
        return float("nan")
    return v[max(0, math.ceil(p / 100 * len(v)) - 1)]


def arrival_times(rate, duration_s, process="poisson", seed=0):
    """Intended send times (s from start) for an open-loop schedule at ``rate`` requests/s."""
    if process == "constant":
        return np.arange(0, duration_s, 1 / rate)
    gaps = np.random.default_rng(seed).exponential(1 / rate, int(rate * duration_s * 1.5) + 10)
    t = np.cumsum(gaps)
    return t[t < duration_s]


def run(rate, duration_s, policy="static", workers=4, cheap=None, full=None, requests=None,
        high_ms=50.0, low_ms=10.0, max_queue=None, process="poisson", seed=0, detail=False):
    """Serve an open-loop stream at ``rate`` requests/s for ``duration_s`` and summarize it.

    ``policy`` is ``"static"`` (always the full scorer) or ``"backpressure"`` (cheap scorer while
    queueing delay is above ``high_ms``, back to full below ``low_ms``). ``requests`` is the list
    of items handed to the scorers (default: the request index). ``max_queue`` drops arrivals
    when the queue is that long (default: never drop). Every scheduled request is served before
    returning, so an overloaded run takes longer than ``duration_s``. With ``detail``, the result
    also holds ``used_full``: per request, whether the full scorer served it (False if dropped).
    """
    if policy not in ("static", "backpressure"):
        raise ValueError(f"unknown policy {policy!r}")
    cheap = cheap or make_scorer(CHEAP_MS)
    full = full or make_scorer(FULL_MS)
    send = arrival_times(rate, duration_s, process, seed)
    n = len(send)
    items = requests if requests is not None else range(n)

    queue, cond = collections.deque(), threading.Condition()
    state = {"degraded": False, "closed": False, "max_queue": 0, "dropped": 0}
    done = np.full(n, np.nan)
    used_full = np.zeros(n, dtype=bool)

    def worker():
        while True:
            with cond:
                while not queue and not state["closed"]:
                    cond.wait()
                if not queue:
                    return
                i, intended = queue.popleft()
                if policy == "backpressure":
                    wait_ms = (time.perf_counter() - intended) * 1000
                    if wait_ms > high_ms:
                        state["degraded"] = True
                    elif wait_ms < low_ms:
                        state["degraded"] = False
                use_full = policy == "static" or not state["degraded"]
            (full if use_full else cheap)(items[i % len(items)])
            done[i] = time.perf_counter()
            used_full[i] = use_full

    pool = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for t in pool:
        t.start()
    start = time.perf_counter() + 0.01
    intended = start + send
    for i in range(n):
        delay = intended[i] - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        with cond:
            if max_queue is not None and len(queue) >= max_queue:
                state["dropped"] += 1
                continue
            queue.append((i, intended[i]))
            state["max_queue"] = max(state["max_queue"], len(queue))
            cond.notify()
    with cond:
        state["closed"] = True
        cond.notify_all()
    for t in pool:
        t.join()

    served = ~np.isnan(done)
    lat_ms = (done[served] - intended[served]) * 1000
    elapsed = (done[served].max() - start) if served.any() else duration_s
    summary = {
        "policy": policy, "workers": workers, "offered_rps": rate, "requests": n,
        "sent_rps": n / duration_s,  # the Poisson draw's realized rate
        "achieved_rps": float(served.sum() / elapsed),
        "p50_ms": float(percentile(lat_ms, 50)), "p95_ms": float(percentile(lat_ms, 95)),
        "p99_ms": float(percentile(lat_ms, 99)),
        "full_share": float(used_full[served].mean()) if served.any() else float("nan"),
        "max_queue": state["max_queue"], "dropped": state["dropped"],
    }
    if detail:
        summary["used_full"] = used_full & served
    return summary


def capacity(workers=4, full=None, seconds=1.0):
    """Measured throughput (requests/s) of the pool running the full scorer flat out.

    Measured, not computed as ``workers / service time``: with Python threads the GIL and shared
    cores can make the pool scale worse than linearly, and the load levels must be relative to
    what the pool really sustains. Both numbers are returned.
    """
    full = full or make_scorer(FULL_MS)
    for i in range(20):  # warm up
        full(i)
    t0 = time.perf_counter()
    for i in range(20):
        full(i)
    service_s = (time.perf_counter() - t0) / 20
    count, stop = [0], time.perf_counter() + seconds
    lock = threading.Lock()

    def loop():
        while time.perf_counter() < stop:
            full(0)
            with lock:
                count[0] += 1
    pool = [threading.Thread(target=loop) for _ in range(workers)]
    t0 = time.perf_counter()
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    return {"measured_rps": count[0] / (time.perf_counter() - t0), "nominal_rps": workers / service_s,
            "service_ms": service_s * 1000}


def sweep(loads=(0.5, 0.9, 1.5), duration_s=3.0, workers=4, cheap=None, full=None, **kw):
    """Both policies at each load level, given as a fraction of the full scorer's capacity."""
    cheap = cheap or make_scorer(CHEAP_MS)
    full = full or make_scorer(FULL_MS)
    cap = capacity(workers, full)
    rows = []
    for load in loads:
        for policy in ("static", "backpressure"):
            row = run(load * cap["measured_rps"], duration_s, policy, workers, cheap, full, **kw)
            rows.append({"load": load, "capacity_rps": cap["measured_rps"], **row})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(f"cpu_count={os.cpu_count()}", capacity())
    with pd.option_context("display.width", 200, "display.precision", 1):
        print(sweep().to_string(index=False))
