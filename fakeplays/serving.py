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

**Process pool.** Python threads share one GIL, so a pool of 4 threads running Python-heavy
scorers serves little more than one core's worth. ``ProcessScorerPool`` keeps the same queue,
dispatcher and policy in the parent process but hands each request to one of ``workers`` child
processes, each of which loads the scorers and the request payloads once at start-up (from a
picklable ``factory``) and then receives only ``(request index, use_full)`` per request. A parent
thread per child blocks on its pipe, which releases the GIL. Pass ``pool=`` to ``run`` and
``capacity``; without it, the thread pool is used as before.
"""

import collections
import contextlib
import functools
import math
import multiprocessing as mp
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


def standin_scorers(cheap_ms=CHEAP_MS, full_ms=FULL_MS, n_requests=1):
    """``(cheap, full, requests)`` of stand-in scorers: a ``ProcessScorerPool`` factory."""
    return make_scorer(cheap_ms), make_scorer(full_ms), list(range(n_requests))


def native_threads(n):
    """Context capping BLAS/OpenMP threads in the *calling* thread at ``n`` (no-op for None).

    OpenMP's limit is per thread, so each worker thread must set its own: one set in the main
    thread does not reach threads started later. Without a cap, every sklearn predict call in
    every worker opens its own OpenMP team; on the M1 that made the behavioral model ~6x slower
    per request (9.3 vs 1.4 ms, measured 2026-10-26 on a loaded machine).
    """
    if n is None:
        return contextlib.nullcontext()
    from threadpoolctl import threadpool_limits
    return threadpool_limits(n)


def _process_worker(factory, conn, limit_threads):
    """Child process: build the scorers once, then serve ``(index, use_full)`` messages."""
    try:
        if limit_threads:  # 4 children x a BLAS/OpenMP pool each would oversubscribe the cores
            from threadpoolctl import threadpool_limits
            threadpool_limits(1)
        cheap, full, requests = factory()
        conn.send(("ready", len(requests)))
    except Exception as e:  # report start-up failures instead of hanging the parent
        conn.send(("error", repr(e)))
        return
    while True:
        msg = conn.recv()
        if msg is None:
            return
        i, use_full = msg
        conn.send(float((full if use_full else cheap)(requests[i])))


class ProcessScorerPool:
    """``workers`` child processes, each with its own copy of the scorers and request payloads.

    ``factory`` must be picklable (a module-level function or a ``functools.partial`` of one) and
    return ``(cheap, full, requests)``. ``call(k, i, use_full)`` scores request ``i`` on child
    ``k``; each child must be driven by one thread at a time.
    """

    def __init__(self, factory, workers=4, limit_threads=True):
        ctx = mp.get_context("spawn")  # fork is unsafe with threads and Accelerate on macOS
        self.workers, self._conns, self._procs = workers, [], []
        try:
            for _ in range(workers):
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=_process_worker, args=(factory, child, limit_threads),
                                   daemon=True)
                proc.start()
                child.close()
                self._conns.append(parent)
                self._procs.append(proc)
            sizes = []
            for conn in self._conns:
                status, value = conn.recv()
                if status != "ready":
                    raise RuntimeError(f"scorer process failed to start: {value}")
                sizes.append(value)
        except BaseException:
            self.close()
            raise
        self.n_requests = sizes[0]

    def call(self, k, i, use_full):
        conn = self._conns[k]
        conn.send((i, use_full))
        return conn.recv()

    def close(self):
        for conn in self._conns:
            try:
                conn.send(None)
            except OSError:
                pass
        for proc in self._procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
        self._conns, self._procs = [], []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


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


def spike_times(base_rate, spike_rate, duration_s, spike_start_s, spike_len_s, seed=0):
    """Intended send times of a Poisson stream at ``base_rate`` with a burst at ``spike_rate``
    during ``[spike_start_s, spike_start_s + spike_len_s)`` (a piecewise-constant rate)."""
    rng = np.random.default_rng(seed)
    pieces, edges = [], [0.0, spike_start_s, spike_start_s + spike_len_s, duration_s]
    for (a, b), r in zip(zip(edges[:-1], edges[1:]), (base_rate, spike_rate, base_rate)):
        if b > a and r > 0:
            k = rng.poisson(r * (b - a))
            pieces.append(np.sort(rng.uniform(a, b, k)))
    return np.concatenate(pieces) if pieces else np.zeros(0)


class ReviewQueue:
    """Human review downstream of the scorer, simulated online in the service's own clock.

    Flagged requests join the queue when their score returns. Reviewers take ``rate`` cases per
    second (a fixed team; one case every ``1/rate`` s), FIFO or highest score first
    (``discipline="priority"``, D3's ``top_combined`` order). ``max_pending`` bounds the queue:
    when it is full, the lowest-priority case (the newest, under FIFO) is dropped from review
    (admission control). Service is advanced lazily to the time of each call, so the state the
    backpressure trigger reads is the queue as it stands at that moment.
    """

    def __init__(self, rate, discipline="fifo", max_pending=None):
        if rate <= 0:
            raise ValueError("review rate must be positive")
        if discipline not in ("fifo", "priority"):
            raise ValueError(f"unknown discipline {discipline!r}")
        self.rate, self.discipline, self.max_pending = rate, discipline, max_pending
        self.pending = []          # (sort key, flag time, request index)
        self.next_free = None      # time the reviewers can take their next case
        self.reviewed = {}         # request index -> review start time
        self.dropped = []
        self.dropped_at = {}       # request index -> time it was dropped from the queue
        self._seq = 0

    def _key(self, score):
        self._seq += 1
        return (-score, self._seq) if self.discipline == "priority" else (self._seq,)

    def advance(self, t):
        import heapq
        if self.next_free is None:
            return
        while self.pending and self.next_free <= t:
            key, flagged_at, i = heapq.heappop(self.pending)
            start = max(self.next_free, flagged_at)
            if start > t:  # the case arrived after the reviewers freed up and t is earlier
                heapq.heappush(self.pending, (key, flagged_at, i))
                break
            self.reviewed[i] = start
            self.next_free = start + 1 / self.rate

    def add(self, i, score, t):
        import heapq
        self.advance(t)
        if self.next_free is None or (not self.pending and self.next_free < t):
            self.next_free = t
        heapq.heappush(self.pending, (self._key(score), t, i))
        if self.max_pending is not None and len(self.pending) > self.max_pending:
            worst = max(self.pending)  # FIFO: newest; priority: lowest score
            self.pending.remove(worst)
            heapq.heapify(self.pending)
            self.dropped.append(worst[2])
            self.dropped_at[worst[2]] = t

    def wait_s(self, t):
        """Expected wait of a case flagged now: backlog over the review rate."""
        self.advance(t)
        return len(self.pending) / self.rate

    def backlog(self, t):
        self.advance(t)
        return len(self.pending)


def run(rate, duration_s, policy="static", workers=4, cheap=None, full=None, requests=None,
        high_ms=50.0, low_ms=10.0, max_queue=None, process="poisson", seed=0, detail=False,
        pool=None, threads_per_worker=None, send=None, flag=None, review=None,
        review_high_s=None, drain_s=0.0):
    """Serve an open-loop stream at ``rate`` requests/s for ``duration_s`` and summarize it.

    ``policy`` is ``"static"`` (always the full scorer) or ``"backpressure"`` (cheap scorer while
    queueing delay is above ``high_ms``, back to full below ``low_ms``). ``requests`` is the list
    of items handed to the scorers (default: the request index). ``max_queue`` drops arrivals
    when the queue is that long (default: never drop). Every scheduled request is served before
    returning, so an overloaded run takes longer than ``duration_s``. With ``detail``, the result
    also holds ``used_full``: per request, whether the full scorer served it (False if dropped),
    and ``latency_ms``: per request, completion minus intended send time (NaN if dropped).

    With ``pool`` (a ``ProcessScorerPool``), requests are scored in its child processes:
    ``workers`` becomes the pool's size, ``cheap``/``full``/``requests`` are ignored and request
    ``i`` is the child's request ``i % pool.n_requests``. ``threads_per_worker`` caps the
    BLAS/OpenMP threads of each worker thread (see ``native_threads``; default: no cap).

    Reviewer coupling (D4 final). ``send`` replaces the Poisson schedule with explicit intended
    send times (e.g. ``spike_times``). ``flag(i, score, use_full)`` decides whether request ``i``
    goes to human review; flagged requests join ``review`` (a ``ReviewQueue``) when their score
    returns. Policy ``"backpressure_review"`` degrades to the cheap scorer when the queueing delay
    is above ``high_ms`` *or* the reviewers' expected wait is above ``review_high_s`` (and recovers
    when both are below their low marks: ``low_ms`` and half of ``review_high_s``). After the last
    request, reviewers keep working for ``drain_s`` more seconds of the service clock. With
    ``detail``, the result also holds ``score``, ``flagged``, ``flag_time_s`` and
    ``review_start_s`` (NaN if never reviewed).
    """
    if policy not in ("static", "backpressure", "backpressure_review"):
        raise ValueError(f"unknown policy {policy!r}")
    if policy == "backpressure_review" and (review is None or review_high_s is None):
        raise ValueError("backpressure_review needs review= and review_high_s=")
    if pool is not None:
        workers = pool.workers
    else:
        cheap = cheap or make_scorer(CHEAP_MS)
        full = full or make_scorer(FULL_MS)
    if send is None:
        send = arrival_times(rate, duration_s, process, seed)
    send = np.asarray(send, float)
    n = len(send)
    items = requests if requests is not None else range(n)

    queue, cond = collections.deque(), threading.Condition()
    state = {"degraded": False, "closed": False, "max_queue": 0, "dropped": 0}
    done = np.full(n, np.nan)
    used_full = np.zeros(n, dtype=bool)
    scores = np.full(n, np.nan)
    flagged = np.zeros(n, dtype=bool)
    flag_time = np.full(n, np.nan)
    start = time.perf_counter() + 0.01  # set before the workers start: the review clock reads it

    def worker(k):
        with native_threads(threads_per_worker):
            serve(k)

    def serve(k):
        while True:
            with cond:
                while not queue and not state["closed"]:
                    cond.wait()
                if not queue:
                    return
                i, intended = queue.popleft()
                if policy != "static":
                    now = time.perf_counter()
                    wait_ms = (now - intended) * 1000
                    over = wait_ms > high_ms
                    under = wait_ms < low_ms
                    if policy == "backpressure_review":
                        rw = review.wait_s(now - start)
                        over = over or rw > review_high_s
                        under = under and rw < review_high_s / 2
                    if over:
                        state["degraded"] = True
                    elif under:
                        state["degraded"] = False
                use_full = policy == "static" or not state["degraded"]
            if pool is not None:
                s = pool.call(k, i % pool.n_requests, use_full)
            else:
                s = (full if use_full else cheap)(items[i % len(items)])
            t_done = time.perf_counter()
            done[i] = t_done
            used_full[i] = use_full
            scores[i] = s
            if flag is not None and flag(i, s, use_full):
                flagged[i] = True
                flag_time[i] = t_done - start
                if review is not None:
                    with cond:
                        review.add(i, float(s), t_done - start)

    threads = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(workers)]
    for t in threads:
        t.start()
    start = max(start, time.perf_counter() + 0.01)  # never before the threads exist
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
    for t in threads:
        t.join()

    served = ~np.isnan(done)
    lat_ms = (done[served] - intended[served]) * 1000
    elapsed = (done[served].max() - start) if served.any() else duration_s
    summary = {
        "policy": policy, "backend": "thread" if pool is None else "process", "workers": workers,
        "offered_rps": rate, "requests": n,
        "sent_rps": n / duration_s,  # the Poisson draw's realized rate
        "achieved_rps": float(served.sum() / elapsed),
        "p50_ms": float(percentile(lat_ms, 50)), "p95_ms": float(percentile(lat_ms, 95)),
        "p99_ms": float(percentile(lat_ms, 99)),
        "full_share": float(used_full[served].mean()) if served.any() else float("nan"),
        "max_queue": state["max_queue"], "dropped": state["dropped"],
    }
    if flag is not None:
        summary["flagged"] = int(flagged.sum())
    if review is not None:
        end_s = (float(np.nanmax(done)) - start if served.any() else duration_s) + drain_s
        review.advance(end_s)
        reviewed = np.full(n, np.nan)
        for i, t in review.reviewed.items():
            reviewed[i] = t
        waits = reviewed - flag_time
        ok = ~np.isnan(waits)
        summary.update({
            "reviewed": int(ok.sum()), "review_backlog_end": len(review.pending),
            "review_dropped": len(review.dropped),
            "review_wait_p50_s": float(percentile(waits[ok], 50)),
            "review_wait_p95_s": float(percentile(waits[ok], 95)),
            "review_wait_max_s": float(waits[ok].max()) if ok.any() else float("nan"),
        })
    if detail:
        summary["used_full"] = used_full & served
        summary["latency_ms"] = (done - intended) * 1000
        summary["score"] = scores
        summary["flagged_mask"] = flagged
        summary["flag_time_s"] = flag_time
        summary["done_s"] = done - start
        summary["intended_s"] = send.copy()
        if review is not None:
            summary["review_start_s"] = reviewed
    return summary


def capacity(workers=4, full=None, seconds=1.0, pool=None, threads_per_worker=None):
    """Measured throughput (requests/s) of the pool running the full scorer flat out.

    Measured, not computed as ``workers / service time``: with Python threads the GIL and shared
    cores can make the pool scale worse than linearly, and the load levels must be relative to
    what the pool really sustains. Both numbers are returned. Each worker cycles through request
    indices, so a scorer whose cost varies by request is measured at its average cost. With
    ``pool``, the full scorer runs in the pool's child processes.
    """
    if pool is not None:
        workers = pool.workers
        full_on = [functools.partial(lambda k, i: pool.call(k, i % pool.n_requests, True), k)
                   for k in range(workers)]
    else:
        full = full or make_scorer(FULL_MS)
        full_on = [full] * workers
    with native_threads(threads_per_worker):
        for i in range(20):  # warm up
            full_on[0](i)
        t0 = time.perf_counter()
        for i in range(20):
            full_on[0](i)
        service_s = (time.perf_counter() - t0) / 20
    count, stop = [0], time.perf_counter() + seconds
    lock = threading.Lock()

    def loop(k):
        i = k
        with native_threads(threads_per_worker):
            while time.perf_counter() < stop:
                full_on[k](i)
                i += workers
                with lock:
                    count[0] += 1
    threads = [threading.Thread(target=loop, args=(k,)) for k in range(workers)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return {"measured_rps": count[0] / (time.perf_counter() - t0), "nominal_rps": workers / service_s,
            "service_ms": service_s * 1000}


def sweep(loads=(0.5, 0.9, 1.5), duration_s=3.0, workers=4, cheap=None, full=None, **kw):
    """Both policies at each load level, given as a fraction of the full scorer's capacity.
    A ``pool=`` keyword runs it on a ``ProcessScorerPool`` instead of threads."""
    cheap = cheap or make_scorer(CHEAP_MS)
    full = full or make_scorer(FULL_MS)
    cap = capacity(workers, full, pool=kw.get("pool"))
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
