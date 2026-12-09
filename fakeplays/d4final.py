"""D4 final: the recall-latency-reviewer-wait frontier, a load spike, and a recall bound.

``live`` measured latency and recall under load but stopped at the scorer: a flagged account
still has to be looked at by a person, and the proposal's frontier has a third axis, the
reviewer's wait. Here every run feeds its flags into a ``serving.ReviewQueue`` working in the
service's own clock, so each run reports scorer latency, recall and reviewer wait together.

**Review team.** One flag is one case. The team is sized to keep up at exactly 1x load: its
rate is ``REVIEW_FACTOR`` x (share of test requests the full detector flags) x (thread
capacity). Time is compressed (a run lasts seconds), so wait is reported in the same seconds
as the run; what matters is how it scales with load and policy, not its absolute size.

**Policies.**

- ``static``: full detector on every request; FIFO review.
- ``backpressure``: cheap (behavioral) scorer while the scorer queue's oldest request is older
  than ``high_ms``; FIFO review. This is ``live``'s policy.
- ``backpressure_review``: the proposal's rule: fall back when the scorer queue *or* the
  reviewers' expected wait crosses its bound (``REVIEW_HIGH_S``).
- ``backpressure_priority``: latency backpressure, and the review queue is ordered by score
  (D3's ``top_combined``) with at most ``MAX_PENDING`` cases; when it is full, the lowest-scored
  case is dropped from review (admission control) instead of the scorer being degraded.
- ``backpressure_auto``: latency backpressure, FIFO review, and D3's untuned auto-action rule:
  a full-scorer flag whose behavioral *and* textual scores are both >= 0.9 (``review.AUTO_FLAG``)
  is actioned without review. The two scores are the ones the full scorer computed for that
  request (they equal D2's offline columns, which ``tests/test_live.py`` checks), read from
  the test frame so the scorer's interface does not change. No test label sets this rule.

**Metrics** per run (mean ± 95% CI over repeats): p99 scorer latency; full-scorer share; bot
recall, and recall within 1 s (``live``); reviewer wait p50/p95/max and backlog at the end;
**actioned recall**: a bot request counts only if it was flagged, its score came back within
1 s, and a reviewer reached it within ``REVIEW_DEADLINE_S`` of the flag.

**Spike.** ``SPIKE``: a Poisson stream at ``base`` x thread capacity, with a burst at ``peak`` x
for ``length`` seconds. Per-second timelines (p99 latency of requests sent in the bin, full
share, review backlog) go to ``spike_timeline.csv``.

**Recall bound.** If which scorer serves a request does not depend on whether it is a bot
(routing is driven by queue age, and the stream is shuffled), then with ``f`` the full share,
``R_full`` / ``R_cheap`` the offline recalls at 1% FPR and ``D = P(full flags, cheap misses |
bot)``: E[recall] = f R_full + (1 - f) R_cheap, and in the worst case over routing, recall >=
R_full - min(1 - f_bot, D). ``bound.csv`` checks both against every backpressure run.

    python -u -m fakeplays.d4final --fit-cache out/d4final_fit.pkl --out out/d4final
"""

import argparse
import functools
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .detector import inject_monthly, SPLIT_AT
from .live import DEADLINES_MS, ci95, fit, load_scorers, make_scorers, recall_under_load, \
    save_scorers, threshold_at_fpr
from .review import AUTO_FLAG
from .serving import ProcessScorerPool, ReviewQueue, capacity, run, spike_times

REVIEW_FACTOR = 1.0       # reviewers keep up with the flags of exactly 1x thread capacity
REVIEW_HIGH_S = 2.0       # reviewer wait that trips backpressure_review
REVIEW_DEADLINE_S = 5.0   # actioned recall: reviewed within this long of the flag
MAX_PENDING_S = 2.0       # priority queue holds at most this many seconds of review work
DEADLINE_MS = 1000
POLICIES = ("static", "backpressure", "backpressure_review", "backpressure_priority",
            "backpressure_auto")
SPIKE = {"base": 0.5, "peak": 4.0, "start_s": 10.0, "length_s": 5.0, "duration_s": 30.0}


def full_col_of(off):
    return off.get("full_col", "p_combined")


def offline(test, full_col="p_combined"):
    """Thresholds at 1% FPR and the offline quantities the recall bound needs."""
    label = test["label"].to_numpy(bool)
    thr_cheap = threshold_at_fpr(label, test["p_behavioral"])
    thr_full = threshold_at_fpr(label, test[full_col])
    a = test[full_col].to_numpy() >= thr_full
    b = test["p_behavioral"].to_numpy() >= thr_cheap
    return {"full_col": full_col, "thr_cheap": thr_cheap, "thr_full": thr_full, "flag_frac_full": float(a.mean()),
            "R_full": float(a[label].mean()), "R_cheap": float(b[label].mean()),
            "D_full_not_cheap": float((a & ~b)[label].mean()),
            "R_both": float((a & b)[label].mean())}


def one_run(test, requests, cheap, full, policy, off, review_rate, send, pool=None, workers=4,
            high_ms=50.0, drain_s=None, threads_per_worker=1, seed=0):
    """One served stream with its review queue. Returns (summary row, per-request detail)."""
    discipline, max_pending, pol = "fifo", None, policy
    if policy == "backpressure_priority":
        discipline, max_pending, pol = "priority", max(1, int(MAX_PENDING_S * review_rate)), "backpressure"
    if policy == "backpressure_auto":
        pol = "backpressure"
    q = ReviewQueue(review_rate, discipline, max_pending)
    n_test = len(test)
    thr = (off["thr_cheap"], off["thr_full"])
    sure = ((test["p_behavioral"] >= AUTO_FLAG) & (test["p_textual"] >= AUTO_FLAG)).to_numpy()
    auto = set()

    def flag(i, s, use_full):
        if s < thr[bool(use_full)]:
            return False
        if policy == "backpressure_auto" and use_full and sure[i % n_test]:
            auto.add(i)  # actioned now; never reaches a reviewer
            return False
        return True

    duration = float(send.max()) if len(send) else 0.0
    r = run(0, max(duration, 1e-3), pol, workers, cheap, full, requests=requests, high_ms=high_ms,
            low_ms=high_ms / 5, detail=True, pool=pool, threads_per_worker=threads_per_worker,
            send=send, flag=flag, review=q, review_high_s=REVIEW_HIGH_S,
            drain_s=duration if drain_s is None else drain_s, seed=seed)
    r["policy"] = policy
    used, lat = r.pop("used_full"), r.pop("latency_ms")
    detail = {k: r.pop(k) for k in ("score", "flagged_mask", "flag_time_s", "done_s",
                                    "intended_s", "review_start_s")}
    idx = np.arange(len(used)) % n_test
    label = test["label"].to_numpy(bool)[idx]
    rec = recall_under_load(test, used, *thr, lat, (DEADLINE_MS,))
    is_auto = np.zeros(len(used), bool)
    is_auto[list(auto)] = True
    wait = detail["review_start_s"] - detail["flag_time_s"]
    reviewed_in_time = detail["flagged_mask"] & (wait <= REVIEW_DEADLINE_S)  # NaN compares False
    actioned = (lat <= DEADLINE_MS) & (reviewed_in_time | is_auto)
    streams = test["fake_streams"].to_numpy(float)[idx]
    bots = label.sum()
    f_bot = float(used[label].mean()) if bots else np.nan
    a = (test[full_col_of(off)].to_numpy() >= off["thr_full"])[idx][label]
    b = (test["p_behavioral"].to_numpy() >= off["thr_cheap"])[idx][label]
    r.update(rec)
    r.update({"actioned_recall": float(actioned[label].mean()) if bots else np.nan,
              "actioned_stream_recall": float(streams[actioned].sum() / streams.sum()),
              "review_rate": review_rate, "full_share_bots": f_bot,
              "false_flags": int(((detail["flagged_mask"] | is_auto) & ~label).sum()),
              "auto_actioned": int(is_auto.sum()), "auto_false": int((is_auto & ~label).sum()),
              # this run's own bot requests, for the recall bound
              "R_full_run": float(a.mean()) if bots else np.nan,
              "R_cheap_run": float(b.mean()) if bots else np.nan,
              "D_run": float((a & ~b).mean()) if bots else np.nan})
    detail.update({"used_full": used, "latency_ms": lat, "label": label,
                   "dropped_at": dict(q.dropped_at)})
    return r, detail


def timeline(detail, bin_s=1.0, horizon_s=None):
    """Per-second view of one run: arrivals, p99 latency of requests sent in the bin, full
    share, and the review backlog (flagged, not yet reviewed or dropped) at the bin's end."""
    sent = detail["intended_s"]
    horizon_s = horizon_s or float(np.ceil(sent.max() + 1))
    edges = np.arange(0, horizon_s + bin_s, bin_s)
    ft, rs = detail["flag_time_s"], detail["review_start_s"]
    drop_t = np.array(list(detail["dropped_at"].values()), float)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (sent >= a) & (sent < b)
        lat = detail["latency_ms"][m]
        rows.append({"t": a, "arrivals": int(m.sum()),
                     "p99_ms": float(np.percentile(lat, 99)) if m.any() else np.nan,
                     "full_share": float(detail["used_full"][m].mean()) if m.any() else np.nan,
                     "review_backlog": int((ft < b).sum() - (rs < b).sum() - (drop_t < b).sum())})
    return pd.DataFrame(rows)


def steady(test, requests, cheap, full, off, base, loads, repeats, duration, review_rate,
           pool=None, policies=POLICIES, high_ms=50.0):
    rows = []
    for load in loads:
        for policy in policies:
            for rep in range(repeats):
                rng = np.random.default_rng(rep)
                gaps = rng.exponential(1 / (load * base), int(load * base * duration * 1.5) + 10)
                send = np.cumsum(gaps)
                send = send[send < duration]
                t0 = time.time()
                r, _ = one_run(test, requests, cheap, full, policy, off, review_rate, send,
                               pool=pool, high_ms=high_ms, seed=rep)
                rows.append({"load": load, "rep": rep, "high_ms": high_ms, "base_rps": base,
                             "t_start": t0, "t_end": time.time(), **r})
        print(f"  load {load}x done", flush=True)
    return pd.DataFrame(rows)


def spike(test, requests, cheap, full, off, base, repeats, review_rate, pool=None,
          policies=POLICIES, spec=SPIKE):
    rows, lines = [], []
    for policy in policies:
        for rep in range(repeats):
            send = spike_times(spec["base"] * base, spec["peak"] * base, spec["duration_s"],
                               spec["start_s"], spec["length_s"], seed=100 + rep)
            r, d = one_run(test, requests, cheap, full, policy, off, review_rate, send,
                           pool=pool, drain_s=spec["duration_s"], seed=rep)
            backend = r["backend"]
            rows.append({"rep": rep, **r})
            tl = timeline(d, horizon_s=2 * spec["duration_s"])
            lines.append(tl.assign(policy=policy, rep=rep, backend=backend))
        print(f"  spike {policy} done", flush=True)
    return pd.DataFrame(rows), pd.concat(lines, ignore_index=True)


def bound_check(runs, off):
    """Measured recall of each degraded run against the expectation and the worst-case bound."""
    bp = runs[runs["policy"] != "static"].copy()
    f = bp["full_share_bots"]
    # On the run's own bot requests: the worst case is an identity-level guarantee; the
    # expectation is what independence of routing and label predicts. Population versions use
    # the offline recalls (what an operator knows before the run).
    bp["expected_recall"] = f * bp["R_full_run"] + (1 - f) * bp["R_cheap_run"]
    bp["worst_case_bound"] = bp["R_full_run"] - np.minimum(1 - f, bp["D_run"])
    bp["expected_recall_offline"] = f * off["R_full"] + (1 - f) * off["R_cheap"]
    bp["holds"] = bp["recall"] >= bp["worst_case_bound"] - 1e-9
    return bp[["backend", "load", "policy", "high_ms", "rep", "full_share_bots", "recall",
               "expected_recall", "expected_recall_offline", "worst_case_bound", "holds"]]


def summarize(runs, by, cols):
    g = runs.groupby(list(by), sort=False)[cols]
    mean, half = g.mean(), g.agg(ci95)
    out = pd.DataFrame(index=mean.index)
    for c in cols:
        out[c] = [f"{m:.3g}" + ("" if not np.isfinite(h) or h < 5e-4 else f" ± {h:.2g}")
                  for m, h in zip(mean[c], half[c])]
    return out


def pareto3(runs, by=("load",), keys=("backend", "policy", "high_ms"),
            axes=(("p99_ms", "min"), ("actioned_recall", "max"), ("review_wait_p95_s", "min"))):
    """Settings no other setting matches or beats on all three axes (strictly on one)."""
    cols = [a for a, _ in axes]
    m = runs.groupby(list(by) + list(keys), sort=False)[cols].mean().reset_index()
    sign = np.array([1 if d == "min" else -1 for _, d in axes])

    def front(g):
        v = g[cols].to_numpy() * sign
        dom = [bool(np.any(np.all(v <= v[i], 1) & np.any(v < v[i], 1))) for i in range(len(v))]
        return g.assign(pareto=~np.array(dom))
    return pd.concat([front(g) for _, g in m.groupby(list(by), sort=False)], ignore_index=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--real", default="out/real.parquet")
    p.add_argument("--level", default="mixed")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="out/d4final")
    p.add_argument("--fit-cache", default="out/d4final_fit.pkl")
    p.add_argument("--backends", nargs="+", default=["thread", "process"])
    p.add_argument("--loads", type=float, nargs="+", default=[0.5, 1.0, 1.5, 3.0, 6.0])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--duration", type=float, default=5.0)
    p.add_argument("--spike-repeats", type=int, default=5)
    p.add_argument("--triggers", type=float, nargs="*", default=[10.0, 25.0, 50.0, 100.0, 200.0])
    p.add_argument("--trigger-loads", type=float, nargs="*", default=[1.5, 3.0])
    p.add_argument("--trigger-repeats", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import cloudpickle
    from .serving import native_threads

    t0 = time.time()
    cache = Path(args.fit_cache)
    if cache.exists():
        with open(cache, "rb") as f:
            test, models, requests = cloudpickle.load(f)
    else:
        labeled = inject_monthly(pd.read_parquet(args.real), args.level, seed=args.seed)
        test, models, requests = fit(labeled, args.seed, SPLIT_AT)
        del labeled
        with open(cache, "wb") as f:
            cloudpickle.dump((test, models, requests), f)
    off = offline(test)
    print(f"{args.level}: {len(test)} test account-months, {int(test['label'].sum())} bots; "
          f"fit {time.time() - t0:.0f}s; offline {off}", flush=True)
    cheap, full = make_scorers(models)
    with native_threads(1):
        base = capacity(args.workers, lambda i: full(requests[i % len(requests)]),
                        seconds=2.0, threads_per_worker=1)["measured_rps"]
    review_rate = REVIEW_FACTOR * off["flag_frac_full"] * base
    meta = {**off, "thread_capacity_rps": base, "review_rate_per_s": review_rate,
            "level": args.level, "test_accounts": len(test), "bots": int(test["label"].sum()),
            **{f"spike_{k}": v for k, v in SPIKE.items()}, "review_high_s": REVIEW_HIGH_S,
            "review_deadline_s": REVIEW_DEADLINE_S, "max_pending_s": MAX_PENDING_S}
    print(f"thread capacity {base:.1f} rps; review team {review_rate:.2f} cases/s", flush=True)

    steady_parts, spike_parts, line_parts, trig_parts = [], [], [], []

    def all_for(pool):
        name = "thread" if pool is None else "process"
        if pool is not None:
            meta["process_capacity_rps"] = capacity(pool=pool, seconds=2.0)["measured_rps"]
            print(f"process capacity {meta['process_capacity_rps']:.1f} rps", flush=True)
        print(f"[{name}] steady sweep", flush=True)
        steady_parts.append(steady(test, requests, cheap, full, off, base, args.loads,
                                   args.repeats, args.duration, review_rate, pool=pool))
        print(f"[{name}] trigger sweep", flush=True)
        for h in args.triggers:
            trig_parts.append(steady(test, requests, cheap, full, off, base, args.trigger_loads,
                                     args.trigger_repeats, args.duration, review_rate, pool=pool,
                                     policies=("backpressure",), high_ms=h))
        print(f"[{name}] spike", flush=True)
        s, tl = spike(test, requests, cheap, full, off, base, args.spike_repeats, review_rate,
                      pool=pool)
        spike_parts.append(s)
        line_parts.append(tl)

    for backend in args.backends:
        if backend == "thread":
            all_for(None)
        else:
            path = out / "scorers.pkl"
            save_scorers(path, models, requests)
            with ProcessScorerPool(functools.partial(load_scorers, str(path)), args.workers) as pool:
                all_for(pool)
            path.unlink()  # derived from Last.fm data; not kept

    steady_runs = pd.concat(steady_parts, ignore_index=True)
    trig_runs = pd.concat(trig_parts, ignore_index=True) if trig_parts else pd.DataFrame()
    spike_runs = pd.concat(spike_parts, ignore_index=True)
    lines = pd.concat(line_parts, ignore_index=True)
    steady_runs.to_csv(out / "steady_runs.csv", index=False)
    trig_runs.to_csv(out / "trigger_runs.csv", index=False)
    spike_runs.to_csv(out / "spike_runs.csv", index=False)
    lines.to_csv(out / "spike_timeline.csv", index=False)
    bound = bound_check(pd.concat([steady_runs, trig_runs], ignore_index=True), off)
    bound.to_csv(out / "bound.csv", index=False)
    front = pareto3(pd.concat([steady_runs, trig_runs], ignore_index=True))
    front.to_csv(out / "pareto3.csv", index=False)
    pd.Series(meta).to_json(out / "meta.json", indent=1)

    cols = ["achieved_rps", "p99_ms", "full_share", "recall", f"recall_{DEADLINE_MS}ms",
            "actioned_recall", "review_wait_p95_s", "review_backlog_end", "review_dropped",
            "auto_actioned", "false_flags"]
    pd.set_option("display.width", 250)
    print("\nSteady load, mean ± 95% CI")
    print(summarize(steady_runs, ("backend", "load", "policy"), cols).to_string())
    print("\nSpike, mean ± 95% CI")
    print(summarize(spike_runs, ("backend", "policy"),
                    cols + ["review_wait_max_s"]).to_string())
    print("\nRecall bound: share of degraded runs where the worst-case bound holds:",
          f"{bound['holds'].mean():.3f};", "mean |measured - expected| recall:",
          f"{(bound['recall'] - bound['expected_recall']).abs().mean():.4f} (run's own bots), "
          f"{(bound['recall'] - bound['expected_recall_offline']).abs().mean():.4f} (offline recalls)")
    print("\n3-axis Pareto (p99, actioned recall, reviewer wait p95), Pareto settings:")
    print(front[front["pareto"]].round(3).to_string(index=False))
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
