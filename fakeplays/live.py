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

**DistilBERT full scorer.** ``--bert`` fits D2 with the DistilBERT title model as well and serves
the stacked BERT detector (behavioral + DistilBERT + its stacker) as the full scorer; recall uses the
``p_combined_bert`` threshold. The model is fit on MPS when present and served on the CPU in every
backend (``--bert-device``), with one torch thread per worker, so the thread and process pools run
the same code. The single-request cost of cheap, full n-gram and full BERT scorers is printed and
written to ``costs.csv``.

**Title-score cache.** ``--title-cache`` turns on ``bert.BertTitleScorer``'s per-string cache: a
request's strings that were scored before come from a dict, only new strings reach the model. The
single-request cost is printed cold (empty cache) and warm (the same 200 requests again); the cache
is then warmed on every test request once (a platform's steady state, where the month's catalog has
been scored before) and the capacity and load runs are made warm. The warm-up pass's hit rate says
how much of a cold stream repeats. The cache travels in ``scorers.pkl``, so process children start
warm too. n-gram titles are not cached (13 ms a request does not need it).

**Other data.** ``--parts data/quarters --pair 2007-10`` serves a month pair (``pairs.inject_pair``)
instead of the Sep-Oct 2008 slice; ``--share-quantile 0.9`` uses the lighter mimic bots. An empty
``--trigger-loads`` skips the trigger sweep.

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
from .inject import SHARE_QUANTILE
from .serving import ProcessScorerPool, capacity, native_threads, run

DEADLINES_MS = (100, 500, 1000, 5000)


def threshold_at_fpr(label, score, fpr_target=FPR):
    """The loosest score threshold whose false-positive rate stays within ``fpr_target``."""
    fpr, _, thr = roc_curve(np.asarray(label, bool), np.asarray(score, float))
    return float(thr[fpr <= fpr_target].min())


# Full-scorer variants: title model -> (its key in D2's models, its stacker, its offline score column).
FULL_SCORERS = {"ngram": ("title", "stack", "p_combined"),
                "bert": ("title_bert", "stack_bert", "p_combined_bert")}


def fit(labeled, seed=0, split_at=SPLIT_AT, bert=False):
    """Test account-months with offline scores, the fitted models, and one request per account.
    With ``bert``, D2 also fits the DistilBERT variant, so both full scorers can be served."""
    test, models = _score(labeled, seed, split_at, keep_models=True, bert=bert)
    test = test.sample(frac=1, random_state=seed).reset_index(drop=True)  # mix bots into the stream
    plays = labeled[["user_id", "ts", "artist", "track"]]
    key = plays["user_id"] + "|" + plays["ts"].dt.strftime("%Y-%m")
    by_account = {k: g for k, g in plays.groupby(key)}
    requests = [{"x": test.loc[[i], BEHAVIOR_FEATURES], "plays": by_account[f"{u}|{m}"]}
                for i, (u, m) in enumerate(zip(test["user_id"], test["month"]))]
    return test, models, requests


def make_scorers(models, title_model="ngram"):
    """``(cheap, full)``: behavioral-only and the full stacked detector, one request at a time.
    ``title_model`` picks the full scorer's title model (``FULL_SCORERS``)."""
    title_key, stack_key, _ = FULL_SCORERS[title_model]
    behavioral, title, stack = models["behavioral"], models[title_key], models[stack_key]

    def cheap(request):
        return behavioral.predict_proba(request["x"])[0, 1]

    def full(request):
        pb = cheap(request)
        pt = account_text_scores(title, request["plays"]).iloc[0]
        return stack.predict_proba([[_logit(pb), _logit(pt)]])[0, 1]
    return cheap, full


def save_scorers(path, models, requests, title_model="ngram"):
    """Write the models one full scorer needs and the request payloads, for ``load_scorers`` in
    child processes. cloudpickle, because the n-gram title model is a closure that plain pickle
    cannot store. A DistilBERT title model is written as a CPU copy (``bert.BertTitleScorer``)."""
    import cloudpickle
    keep = ["behavioral", *FULL_SCORERS[title_model][:2]]
    with open(path, "wb") as f:
        cloudpickle.dump({"models": {k: models[k] for k in keep}, "requests": requests,
                          "title_model": title_model}, f)


def load_scorers(path):
    """``(cheap, full, requests)`` from a ``save_scorers`` file: a ``ProcessScorerPool`` factory.
    A DistilBERT scorer gets one torch thread, like the BLAS cap the pool sets for each child."""
    import cloudpickle
    with open(path, "rb") as f:
        saved = cloudpickle.load(f)
    title_model = saved.get("title_model", "ngram")
    if title_model == "bert":
        import torch
        torch.set_num_threads(1)
    return (*make_scorers(saved["models"], title_model), saved["requests"])


def scorer_cost_ms(scorer, requests, n=200):
    """Mean wall-clock ms per request over the first ``n`` requests, one at a time."""
    reqs = requests[:n]
    t0 = time.perf_counter()
    for r in reqs:
        scorer(r)
    return (time.perf_counter() - t0) * 1000 / len(reqs)


def recall_under_load(test, used_full, thr_cheap, thr_full, latency_ms=None, deadlines=(),
                      full_col="p_combined"):
    """Bot recall, fake-stream recall and false-positive rate over the requests of one run.
    ``full_col`` is the full scorer's offline score column (``p_combined_bert`` for BERT).

    With ``latency_ms`` (per request, NaN if dropped), also ``recall_<d>ms`` and
    ``stream_recall_<d>ms`` for each deadline ``d``: flagged and answered within ``d`` ms.
    """
    idx = np.arange(len(used_full)) % len(test)
    label = test["label"].to_numpy(bool)[idx]
    flagged = np.where(used_full, test[full_col].to_numpy()[idx] >= thr_full,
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
               deadlines=DEADLINES_MS, threads_per_worker=None, full_col="p_combined",
               capacity_s=1.0):
    """One row per run: latency, full-scorer share, recall and deadline recall under load.
    ``t_start``/``t_end`` (Unix time) let a run be matched against a log of other load on the machine.

    Loads are fractions of ``base_rps`` (default: this pool's own measured capacity). With
    ``pool``, requests are scored in its child processes, which hold the same ``requests``.
    ``threads_per_worker`` caps BLAS/OpenMP threads per worker thread (``serving.native_threads``).
    ``capacity_s`` is the capacity measurement window; it must be long against one request's cost.
    """
    thr_cheap = threshold_at_fpr(test["label"], test["p_behavioral"])
    thr_full = threshold_at_fpr(test["label"], test[full_col])
    cap = capacity(workers, lambda i: full(requests[i % len(requests)]), seconds=capacity_s,
                   pool=pool, threads_per_worker=threads_per_worker)["measured_rps"]
    base = base_rps or cap
    rows = []
    for load in loads:
        for policy in policies:
            for rep in range(repeats):
                t_start = time.time()
                r = run(load * base, duration_s, policy, workers, cheap, full, requests=requests,
                        high_ms=high_ms, low_ms=high_ms / 5, seed=rep, detail=True, pool=pool,
                        threads_per_worker=threads_per_worker)
                used, lat = r.pop("used_full"), r.pop("latency_ms")
                rows.append({"load": load, "high_ms": high_ms, "rep": rep, "capacity_rps": cap,
                             "base_rps": base, "t_start": t_start, "t_end": time.time(), **r,
                             **recall_under_load(test, used, thr_cheap, thr_full, lat, deadlines,
                                                 full_col)})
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


def child_rss_mb(pool):
    """Resident memory of each of the pool's child processes, in MB (via ``ps``)."""
    import subprocess
    out = []
    for proc in pool._procs:
        rss = subprocess.run(["ps", "-o", "rss=", "-p", str(proc.pid)], capture_output=True,
                             text=True).stdout.strip()
        out.append(round(int(rss) / 1024) if rss else None)
    return out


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
    p.add_argument("--trigger-loads", type=float, nargs="*", default=[1.5],
                   help="loads for the trigger sweep; none = skip it")
    p.add_argument("--trigger-repeats", type=int, default=None, help="default: --repeats")
    p.add_argument("--native-threads", type=int, default=1,
                   help="BLAS/OpenMP threads per thread-pool worker; 0 = library default "
                        "(process children always use 1)")
    p.add_argument("--bert", action="store_true",
                   help="fit the DistilBERT variant too and serve it as the full scorer")
    p.add_argument("--bert-device", default="cpu", help="device the served BERT model runs on")
    p.add_argument("--title-cache", action="store_true",
                   help="with --bert: cache DistilBERT scores per string (cold and warm costs printed)")
    p.add_argument("--share-quantile", type=float, default=SHARE_QUANTILE,
                   help="0.9 = lighter mimic bots (see inject._mimic_bots)")
    p.add_argument("--parts", help="per-quarter parts (fakeplays.full); with --pair, replaces --real")
    p.add_argument("--pair", help="train month of a month pair (YYYY-MM), as in fakeplays.pairs")
    p.add_argument("--capacity-seconds", type=float, default=1.0,
                   help="capacity measurement window; make it many times one request's cost")
    p.add_argument("--fit-cache", help="cloudpickle file of the fit (test, models, requests): "
                                       "read if it exists, else written after fitting")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tpw = args.native_threads or None

    t0 = time.time()
    cache = Path(args.fit_cache) if args.fit_cache else None
    if cache is not None and cache.exists():
        import cloudpickle
        with open(cache, "rb") as f:
            test, models, requests = cloudpickle.load(f)
        print(f"fit read from {cache} (a BERT title model in it is a CPU copy)", flush=True)
    elif args.pair:
        from .pairs import inject_pair, load_pair
        real = load_pair(args.parts or "data/quarters", args.pair)
        labeled, split_at = inject_pair(real, args.pair, args.level, args.seed,
                                        share_quantile=args.share_quantile)
        del real
    else:
        labeled = inject_monthly(pd.read_parquet(args.real), args.level, seed=args.seed,
                                 share_quantile=args.share_quantile)
        split_at = SPLIT_AT
    if cache is None or not cache.exists():
        test, models, requests = fit(labeled, args.seed, split_at, bert=args.bert)
        del labeled
        if cache is not None:
            import cloudpickle
            with open(cache, "wb") as f:
                cloudpickle.dump((test, models, requests), f)
    print(f"{args.level} (share quantile {args.share_quantile}, "
          f"{'pair ' + args.pair if args.pair else 'Sep-Oct 2008'}): {len(test)} test account-months, "
          f"{int(test['label'].sum())} bots; fit in {time.time() - t0:.0f}s", flush=True)
    title_model = "bert" if args.bert else "ngram"
    full_col = FULL_SCORERS[title_model][2]
    variants = [("cheap", make_scorers(models)[0], "-"), ("full_ngram", make_scorers(models)[1], "-")]
    if args.bert:
        import torch
        bert_fit_device = str(models["title_bert"].device)
        if bert_fit_device != args.bert_device:  # reference cost on the device it was fit on
            variants.append((f"full_bert_{bert_fit_device}", make_scorers(models, "bert")[1], bert_fit_device))
        models["title_bert"].to(args.bert_device)
        if args.bert_device == "cpu":
            torch.set_num_threads(1)  # one intra-op thread per worker thread, as in the children
        variants.append((f"full_bert_{args.bert_device}", make_scorers(models, "bert")[1], args.bert_device))
        if args.title_cache:
            full_bert = make_scorers(models, "bert")[1]
            variants.append((f"full_bert_{args.bert_device}_cache_cold", full_bert, args.bert_device))
            variants.append((f"full_bert_{args.bert_device}_cache_warm", full_bert, args.bert_device))
    costs = []
    with native_threads(tpw):
        for name, f, device in variants:
            if device != "-" and device != str(models["title_bert"].device):
                models["title_bert"].to(device)
            if name.endswith("_cache_cold"):
                models["title_bert"].enable_cache()
            ms = scorer_cost_ms(f, requests)
            costs.append({"scorer": name, "ms_per_request": ms, "requests": min(200, len(requests))})
            print(f"{name} scorer: {ms:.2f} ms per request (single thread)", flush=True)
    if args.bert:
        models["title_bert"].to(args.bert_device)
        if args.title_cache:  # warm the cache on every test request once, then count a cold pass
            title = models["title_bert"].enable_cache()
            t1 = time.time()
            with native_threads(tpw):
                for r in requests:
                    account_text_scores(title, r["plays"])
            st = title.cache_stats()
            print(f"title cache warmed on {len(requests)} requests in {time.time() - t1:.0f}s: "
                  f"{st['cached_strings']} strings, cold-stream hit rate {st['hit_rate']:.3f} "
                  f"({st['hits']} hits, {st['misses']} misses)", flush=True)
            pd.DataFrame([{"requests": len(requests), **st}]).to_csv(out / "title_cache.csv", index=False)
    pd.DataFrame(costs).to_csv(out / "costs.csv", index=False)
    cheap, full = make_scorers(models, title_model)

    trig_reps = args.trigger_repeats or args.repeats
    common = dict(test=test, requests=requests, cheap=cheap, full=full, workers=args.workers,
                  threads_per_worker=tpw, full_col=full_col, capacity_s=args.capacity_seconds)
    # Loads are relative to the thread pool's capacity for every backend.
    base = capacity(args.workers, lambda i: full(requests[i % len(requests)]),
                    seconds=args.capacity_seconds, threads_per_worker=tpw)["measured_rps"]
    print(f"thread capacity {base:.3g} rps: the reference for every load", flush=True)
    load_parts, trigger_parts = [], []

    def both(pool):
        runs = experiment(loads=tuple(args.loads), repeats=args.repeats, duration_s=args.duration,
                          pool=pool, base_rps=base, **common)
        backend = runs["backend"].iloc[0]
        print(f"{backend}: own capacity {runs['capacity_rps'].iloc[0]:.3g} rps", flush=True)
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
        save_scorers(path, models, requests, title_model)
        with ProcessScorerPool(functools.partial(load_scorers, str(path)), args.workers) as pool:
            print(f"process: {args.workers} children, RSS {child_rss_mb(pool)} MB", flush=True)
            both(pool)

    load_runs = pd.concat(load_parts, ignore_index=True)
    load_runs.to_csv(out / "load_runs.csv", index=False)
    if trigger_parts:
        trigger_runs = pd.concat(trigger_parts, ignore_index=True)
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
    if trigger_parts:
        print(f"\nbackpressure trigger sweep (low = high / 5), {trig_reps} runs per cell")
        print(summarize(trigger_runs, ("backend", "load", "high_ms"),
                        ["p99_ms", "full_share", "recall", "recall_1000ms"]).to_string())
        print("\nPareto per load: mean p99 vs mean recall (pareto) and recall within 1 s (pareto_1000ms)")
        print(front.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
