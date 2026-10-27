"""D4 with D2's real models: serve the fitted detectors under load and measure what recall costs.

``serving`` measured the backpressure policy with stand-in scorers of fixed CPU cost. Here the
cheap scorer is D2's fitted behavioral model and the full scorer is the whole detector:
behavioral model, title model over the account's plays, and the stacker. One request is one
test account-month, with its behavior features and plays precomputed (feature extraction is
upstream of the scorer and not timed).

Every run records which scorer served each request, so recall under load can be computed: a
request counts as flagged if its score clears that scorer's own threshold at 1% false-positive
rate, fixed offline. Each (load, policy) cell is repeated with different arrival seeds and
reported as a mean with a 95% confidence interval.

**Deadline recall.** Plain recall counts a score however late it arrives; under overload the static
policy's scores arrive 10-20 s after the stream was sent, by which time a platform has already
counted (and may have paid for) it. ``recall_<d>ms`` counts a bot request as caught only if it is
flagged *and* its score came back within ``d`` ms of its intended send time; a dropped or late
request counts as missed.

**Backends.** ``--backends thread process`` runs every cell on the thread pool and on a
``serving.ProcessScorerPool`` whose child processes each load the fitted models and request
payloads once (``load_scorers``). Loads are fractions of the *thread* pool's measured capacity
for both, so the two are compared at the same offered requests/s.

**Pareto.** The trigger sweep runs backpressure at several triggers and loads on each backend;
``pareto`` marks, per load, the settings (backend x policy x trigger) that no other setting beats
on both p99 and recall.

    python -u -m fakeplays.live --real out/real.parquet --level mixed --out out/live
"""

import argparse
import functools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_curve

from .detector import BEHAVIOR_FEATURES, FPR, SPLIT_AT, _logit, _score, account_text_scores, inject_monthly
from .serving import ProcessScorerPool, capacity, native_threads, run

DEADLINES_MS = (100, 500, 1000, 5000)


def threshold_at_fpr(label, score, fpr_target=FPR):
    """The loosest score threshold whose false-positive rate stays within ``fpr_target``."""
    fpr, _, thr = roc_curve(np.asarray(label, bool), np.asarray(score, float))
    return float(thr[fpr <= fpr_target].min())


def fit(labeled, seed=0, split_at=SPLIT_AT):
    """Test account-months with offline scores, the fitted models, and one request per account."""
    test, models = _score(labeled, seed, split_at, keep_models=True)
    test = test.sample(frac=1, random_state=seed).reset_index(drop=True)  # mix bots into the stream
    plays = labeled[["user_id", "ts", "artist", "track"]]
    key = plays["user_id"] + "|" + plays["ts"].dt.strftime("%Y-%m")
    by_account = {k: g for k, g in plays.groupby(key)}
    requests = [{"x": test.loc[[i], BEHAVIOR_FEATURES], "plays": by_account[f"{u}|{m}"]}
                for i, (u, m) in enumerate(zip(test["user_id"], test["month"]))]
    return test, models, requests


def make_scorers(models):
    """``(cheap, full)``: behavioral-only and the full stacked detector, one request at a time."""
    behavioral, title, stack = models["behavioral"], models["title"], models["stack"]

    def cheap(request):
        return behavioral.predict_proba(request["x"])[0, 1]

    def full(request):
        pb = cheap(request)
        pt = account_text_scores(title, request["plays"]).iloc[0]
        return stack.predict_proba([[_logit(pb), _logit(pt)]])[0, 1]
    return cheap, full


def save_scorers(path, models, requests):
    """Write the fitted models and request payloads for ``load_scorers`` in child processes.
    cloudpickle, because the title model is a closure that plain pickle cannot store."""
    import cloudpickle
    with open(path, "wb") as f:
        cloudpickle.dump({"models": models, "requests": requests}, f)


def load_scorers(path):
    """``(cheap, full, requests)`` from a ``save_scorers`` file: a ``ProcessScorerPool`` factory."""
    import cloudpickle
    with open(path, "rb") as f:
        saved = cloudpickle.load(f)
    return (*make_scorers(saved["models"]), saved["requests"])


def recall_under_load(test, used_full, thr_cheap, thr_full, latency_ms=None, deadlines=()):
    """Bot recall, fake-stream recall and false-positive rate over the requests of one run.

    With ``latency_ms`` (per request, NaN if dropped), also ``recall_<d>ms`` and
    ``stream_recall_<d>ms`` for each deadline ``d``: flagged and answered within ``d`` ms.
    """
    idx = np.arange(len(used_full)) % len(test)
    label = test["label"].to_numpy(bool)[idx]
    flagged = np.where(used_full, test["p_combined"].to_numpy()[idx] >= thr_full,
                       test["p_behavioral"].to_numpy()[idx] >= thr_cheap)
    streams = test["fake_streams"].to_numpy(float)[idx]
    out = {"recall": float(flagged[label].mean()),
           "stream_recall": float(streams[flagged].sum() / streams.sum()),
           "fpr": float(flagged[~label].mean())}
    if latency_ms is not None:
        lat = np.asarray(latency_ms, float)
        for d in deadlines:
            on_time = flagged & (lat <= d)  # NaN (dropped) compares False
            out[f"recall_{d}ms"] = float(on_time[label].mean())
            out[f"stream_recall_{d}ms"] = float(streams[on_time].sum() / streams.sum())
    return out


def ci95(values):
    v = np.asarray(values, float)
    if len(v) < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def experiment(test, requests, cheap, full, loads, repeats, duration_s, workers=4,
               high_ms=50.0, policies=("static", "backpressure"), pool=None, base_rps=None,
               deadlines=DEADLINES_MS, threads_per_worker=None):
    """One row per run: latency, full-scorer share, recall and deadline recall under load.

    Loads are fractions of ``base_rps`` (default: this pool's own measured capacity). With
    ``pool``, requests are scored in its child processes, which hold the same ``requests``.
    ``threads_per_worker`` caps BLAS/OpenMP threads per worker thread (``serving.native_threads``).
    """
    thr_cheap = threshold_at_fpr(test["label"], test["p_behavioral"])
    thr_full = threshold_at_fpr(test["label"], test["p_combined"])
    cap = capacity(workers, lambda i: full(requests[i % len(requests)]), pool=pool,
                   threads_per_worker=threads_per_worker)["measured_rps"]
    base = base_rps or cap
    rows = []
    for load in loads:
        for policy in policies:
            for rep in range(repeats):
                r = run(load * base, duration_s, policy, workers, cheap, full, requests=requests,
                        high_ms=high_ms, low_ms=high_ms / 5, seed=rep, detail=True, pool=pool,
                        threads_per_worker=threads_per_worker)
                used, lat = r.pop("used_full"), r.pop("latency_ms")
                rows.append({"load": load, "high_ms": high_ms, "rep": rep, "capacity_rps": cap,
                             "base_rps": base, **r,
                             **recall_under_load(test, used, thr_cheap, thr_full, lat, deadlines)})
    return pd.DataFrame(rows)


def summarize(runs, by=("load", "policy"), cols=None):
    cols = cols or ["p50_ms", "p99_ms", "full_share", "recall", "stream_recall", "fpr"]
    g = runs.groupby(list(by), sort=False)[cols]
    mean, half = g.mean().round(3), g.agg(ci95).round(3)
    # Built cell by cell: pandas' string dtype turns "x ± nan" (a single run) into a missing value.
    return pd.DataFrame({c: [f"{m} ± {h}" for m, h in zip(mean[c], half[c])] for c in cols},
                        index=mean.index)


def pareto(runs, x="p99_ms", y="recall", by=("load",)):
    """Mean of each (backend, policy, trigger) setting per ``by`` group, with ``pareto`` True for
    settings no other setting in the group matches or beats on both lower ``x`` and higher ``y``
    (strictly better on at least one)."""
    keys = ["backend", "policy", "high_ms"]
    m = runs.groupby(list(by) + keys, sort=False)[[x, y]].mean().reset_index()

    def front(g):
        xs, ys = g[x].to_numpy(), g[y].to_numpy()
        dominated = [bool(np.any((xs <= xs[i]) & (ys >= ys[i]) & ((xs < xs[i]) | (ys > ys[i]))))
                     for i in range(len(g))]
        return g.assign(pareto=~np.array(dominated, bool))
    return pd.concat([front(g) for _, g in m.groupby(list(by), sort=False)], ignore_index=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--real", default="out/real.parquet")
    p.add_argument("--level", default="mixed")
    p.add_argument("--out", default="out/live")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--duration", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--backends", nargs="+", default=["thread"], choices=["thread", "process"])
    p.add_argument("--loads", type=float, nargs="+", default=[0.5, 0.9, 1.2, 1.5, 2.0],
                   help="fractions of the thread pool's measured capacity")
    p.add_argument("--triggers", type=float, nargs="+", default=[10.0, 25.0, 50.0, 100.0, 200.0])
    p.add_argument("--trigger-loads", type=float, nargs="+", default=[1.5])
    p.add_argument("--trigger-repeats", type=int, default=None, help="default: --repeats")
    p.add_argument("--native-threads", type=int, default=1,
                   help="BLAS/OpenMP threads per thread-pool worker; 0 = library default "
                        "(process children always use 1)")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tpw = args.native_threads or None

    labeled = inject_monthly(pd.read_parquet(args.real), args.level, seed=args.seed)
    test, models, requests = fit(labeled, args.seed)
    del labeled
    cheap, full = make_scorers(models)
    with native_threads(tpw):
        for name, f in [("cheap", cheap), ("full", full)]:
            t0 = time.perf_counter()
            for r in requests[:200]:
                f(r)
            ms = (time.perf_counter() - t0) * 1000 / min(200, len(requests))
            print(f"{name} scorer: {ms:.2f} ms per request (single thread)", flush=True)

    trig_reps = args.trigger_repeats or args.repeats
    common = dict(test=test, requests=requests, cheap=cheap, full=full, workers=args.workers,
                  threads_per_worker=tpw)
    # Loads are relative to the thread pool's capacity for every backend.
    base = capacity(args.workers, lambda i: full(requests[i % len(requests)]),
                    threads_per_worker=tpw)["measured_rps"]
    print(f"thread capacity {base:.0f} rps: the reference for every load", flush=True)
    load_parts, trigger_parts = [], []

    def both(pool):
        runs = experiment(loads=tuple(args.loads), repeats=args.repeats, duration_s=args.duration,
                          pool=pool, base_rps=base, **common)
        backend = runs["backend"].iloc[0]
        print(f"{backend}: own capacity {runs['capacity_rps'].iloc[0]:.0f} rps", flush=True)
        load_parts.append(runs)
        for load in args.trigger_loads:
            for h in args.triggers:
                trigger_parts.append(experiment(loads=(load,), repeats=trig_reps,
                                                duration_s=args.duration, high_ms=h,
                                                policies=("backpressure",), pool=pool,
                                                base_rps=base, **common))
            print(f"{backend}: trigger sweep at {load}x done", flush=True)

    for backend in ["thread", "process"]:
        if backend not in args.backends:
            continue
        if backend == "thread":
            both(None)
            continue
        path = out / "scorers.pkl"
        save_scorers(path, models, requests)
        with ProcessScorerPool(functools.partial(load_scorers, str(path)), args.workers) as pool:
            both(pool)

    load_runs = pd.concat(load_parts, ignore_index=True)
    trigger_runs = pd.concat(trigger_parts, ignore_index=True)
    load_runs.to_csv(out / "load_runs.csv", index=False)
    trigger_runs.to_csv(out / "trigger_runs.csv", index=False)
    static = load_runs[(load_runs["policy"] == "static") & load_runs["load"].isin(args.trigger_loads)]
    candidates = pd.concat([static, trigger_runs], ignore_index=True)
    front = pareto(candidates).merge(
        pareto(candidates, y="recall_1000ms").rename(columns={"pareto": "pareto_1000ms"}),
        on=["load", "backend", "policy", "high_ms", "p99_ms"])
    front.to_csv(out / "pareto.csv", index=False)

    deadline_cols = [f"recall_{d}ms" for d in DEADLINES_MS]
    by = ("backend", "load", "policy")
    pd.set_option("display.width", 250)
    print(f"\n{args.level}: {len(args.loads)} loads x 2 policies x {args.repeats} runs of "
          f"{args.duration}s per backend; mean ± 95% CI")
    print(summarize(load_runs, by, ["achieved_rps", "p50_ms", "p99_ms", "full_share", "recall",
                                    "stream_recall", "fpr"]).to_string())
    print("\nbot recall within a deadline from intended send time (flagged and answered in time)")
    print(summarize(load_runs, by, deadline_cols).to_string())
    print("\nfake-stream recall within a deadline")
    print(summarize(load_runs, by, [f"stream_{c}" for c in deadline_cols]).to_string())
    print(f"\nbackpressure trigger sweep (low = high / 5), {trig_reps} runs per cell")
    print(summarize(trigger_runs, ("backend", "load", "high_ms"),
                    ["p99_ms", "full_share", "recall", "recall_1000ms"]).to_string())
    print("\nPareto per load: mean p99 vs mean recall (pareto) and recall within 1 s (pareto_1000ms)")
    print(front.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
