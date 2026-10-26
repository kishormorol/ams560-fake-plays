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

    python -m fakeplays.live --real out/real.parquet --level mixed --out out/live
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_curve

from .detector import BEHAVIOR_FEATURES, FPR, SPLIT_AT, _logit, _score, account_text_scores, inject_monthly
from .serving import capacity, run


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


def recall_under_load(test, used_full, thr_cheap, thr_full):
    """Bot recall, fake-stream recall and false-positive rate over the requests of one run."""
    idx = np.arange(len(used_full)) % len(test)
    label = test["label"].to_numpy(bool)[idx]
    flagged = np.where(used_full, test["p_combined"].to_numpy()[idx] >= thr_full,
                       test["p_behavioral"].to_numpy()[idx] >= thr_cheap)
    streams = test["fake_streams"].to_numpy(float)[idx]
    return {"recall": float(flagged[label].mean()),
            "stream_recall": float(streams[flagged].sum() / streams.sum()),
            "fpr": float(flagged[~label].mean())}


def ci95(values):
    v = np.asarray(values, float)
    if len(v) < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def experiment(test, requests, cheap, full, loads, repeats, duration_s, workers=4,
               high_ms=50.0, policies=("static", "backpressure")):
    """One row per run: latency, full-scorer share and recall under load."""
    thr_cheap = threshold_at_fpr(test["label"], test["p_behavioral"])
    thr_full = threshold_at_fpr(test["label"], test["p_combined"])
    cap = capacity(workers, lambda i: full(requests[i % len(requests)]))["measured_rps"]
    rows = []
    for load in loads:
        for policy in policies:
            for rep in range(repeats):
                r = run(load * cap, duration_s, policy, workers, cheap, full, requests=requests,
                        high_ms=high_ms, low_ms=high_ms / 5, seed=rep, detail=True)
                used = r.pop("used_full")
                rows.append({"load": load, "high_ms": high_ms, "rep": rep, "capacity_rps": cap, **r,
                             **recall_under_load(test, used, thr_cheap, thr_full)})
    return pd.DataFrame(rows)


def summarize(runs, by=("load", "policy")):
    cols = ["p50_ms", "p99_ms", "full_share", "recall", "stream_recall", "fpr"]
    g = runs.groupby(list(by), sort=False)[cols]
    mean, half = g.mean(), g.agg(ci95)
    return mean.round(3).astype(str) + " ± " + half.round(3).astype(str)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--real", default="out/real.parquet")
    p.add_argument("--level", default="mixed")
    p.add_argument("--out", default="out/live")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--duration", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    labeled = inject_monthly(pd.read_parquet(args.real), args.level, seed=args.seed)
    test, models, requests = fit(labeled, args.seed)
    cheap, full = make_scorers(models)
    for name, f in [("cheap", cheap), ("full", full)]:
        t0 = time.perf_counter()
        for r in requests[:200]:
            f(r)
        ms = (time.perf_counter() - t0) * 1000 / min(200, len(requests))
        print(f"{name} scorer: {ms:.2f} ms per request (single thread)")

    loads = (0.5, 0.9, 1.2, 1.5, 2.0)
    load_runs = experiment(test, requests, cheap, full, loads, args.repeats, args.duration)
    trigger_runs = pd.concat([experiment(test, requests, cheap, full, (1.5,), args.repeats,
                                         args.duration, high_ms=h, policies=("backpressure",))
                              for h in (10.0, 25.0, 50.0, 100.0, 200.0)], ignore_index=True)
    load_runs.to_csv(out / "load_runs.csv", index=False)
    trigger_runs.to_csv(out / "trigger_runs.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"\n{args.level}: capacity {load_runs['capacity_rps'].iloc[0]:.0f} rps; "
          f"{len(loads)} loads x 2 policies x {args.repeats} runs of {args.duration}s")
    print(summarize(load_runs).to_string())
    print("\nbackpressure trigger sweep at 1.5x load (low = high / 5)")
    print(summarize(trigger_runs, by=("high_ms",)).to_string())


if __name__ == "__main__":
    main()
