"""D3: day-by-day capacity wrapper around fakeplays.review policies.

``with_daily_context(scored, labeled)`` adds the two observable columns the simulator needs to
D2's ``score_accounts`` output: ``plays`` (the account-month's play count, what
``review.top_expected_value`` reads) and ``arrival_day`` (0-based day of the month of the
account's first play: the day it first exists to be reviewed. This is an assumption: a real
platform would queue an account when it first looks suspicious, which is later).


Works with any policy of the project's shape: policy(scored, budget) -> (reviewed, auto),
two lists of row labels of `scored` (disjoint, len(reviewed) <= budget), reading only
observable columns (see test_review.py). Policies are called on the *pending* accounts each
day with that day's review capacity, so a queue, waiting time and backlog appear.

Required columns: whatever the policy reads, plus arrival_day (int), label, fake_streams.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .review import default_policies


def simulate_daily(scored: pd.DataFrame, policy, per_day: int, days: int = 30,
                   reviewer_accuracy: float = 1.0, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    d = scored.reset_index(drop=True)
    label, fake = d["label"].to_numpy(bool), d["fake_streams"].to_numpy()
    arrive = d["arrival_day"].to_numpy()
    pending = np.zeros(len(d), bool)
    flagged = np.zeros(len(d), bool)
    auto = np.zeros(len(d), bool)
    waits = []
    for day in range(days):
        pending |= arrive == day
        idx = np.flatnonzero(pending)
        if not len(idx):
            continue
        reviewed, auto_now = policy(d.loc[idx], per_day)
        reviewed, auto_now = np.asarray(list(reviewed), int), np.asarray(list(auto_now), int)
        auto[auto_now] = flagged[auto_now] = True
        pending[auto_now] = False
        right = rng.random(len(reviewed)) < reviewer_accuracy
        flagged[reviewed] = np.where(right, label[reviewed], ~label[reviewed])
        waits += list(day - arrive[reviewed])
        pending[reviewed] = False
    return dict(
        per_day=per_day, budget=per_day * days,
        recall=flagged[label].sum() / max(label.sum(), 1),
        stream_recall=fake[flagged].sum() / max(fake.sum(), 1),
        auto_flagged=int(auto.sum()), auto_false_actions=int((auto & ~label).sum()),
        review_false_actions=int((flagged & ~auto & ~label).sum()),
        reviewed=len(waits), mean_wait_days=float(np.mean(waits)) if waits else 0.0,
        backlog_end=int(pending.sum()),
    )


def sweep_daily(scored, policies: dict, per_days=(1, 2, 4), **kw) -> pd.DataFrame:
    return pd.DataFrame([{"policy": n, **simulate_daily(scored, p, r, **kw)}
                         for n, p in policies.items() for r in per_days])


def with_daily_context(scored: pd.DataFrame, labeled: pd.DataFrame) -> pd.DataFrame:
    """Add ``plays`` and ``arrival_day`` to scored account-months from the play-level frame."""
    month = labeled["ts"].dt.strftime("%Y-%m")
    g = labeled.assign(month=month).groupby(["user_id", "month"])["ts"]
    ctx = pd.DataFrame({"plays": g.size(), "first": g.min()}).reset_index()
    ctx["arrival_day"] = ctx["first"].dt.day - 1
    out = scored.drop(columns=["plays"], errors="ignore").merge(ctx[["user_id", "month", "plays", "arrival_day"]], on=["user_id", "month"], how="left")
    if out[["plays", "arrival_day"]].isna().any().any():
        raise ValueError("some scored account-months have no plays in the labeled frame")
    return out


def compare_daily(scored: pd.DataFrame, per_days=(1, 2, 4), policies=None, **kw) -> pd.DataFrame:
    """The review policies (those ``review.default_policies`` offers for this frame) swept over daily
    review capacity. ``scored`` needs ``arrival_day`` (see ``with_daily_context``)."""
    return sweep_daily(scored, policies or default_policies(scored), per_days, **kw)


def main(argv=None):
    """Fit D2's test scores in-process (as ``review_tune --fit``) and sweep daily review capacity.

        python -u -m fakeplays.review_daily --real out/real.parquet --level mixed --seeds 3 \\
            --per-day 1 2 4 --out out/review_daily
    """
    import argparse
    from pathlib import Path

    from .detector import SPLIT_AT, inject_monthly, score_accounts
    from .inject import SHARE_QUANTILE

    p = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    p.add_argument("--real", required=True, help="slice saved by fakeplays.run (two calendar months)")
    p.add_argument("--level", default="mixed")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--per-day", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--split-at", default=SPLIT_AT)
    p.add_argument("--reviewer-accuracy", type=float, default=1.0)
    p.add_argument("--share-quantile", type=float, default=SHARE_QUANTILE)
    p.add_argument("--out", default="out/review_daily")
    a = p.parse_args(argv)
    real = pd.read_parquet(a.real)
    days = int(pd.Timestamp(a.split_at).days_in_month)
    rows = []
    for seed in range(a.seeds):
        labeled = inject_monthly(real, a.level, seed=seed, share_quantile=a.share_quantile)
        test = with_daily_context(score_accounts(labeled, seed, a.split_at), labeled)
        table = compare_daily(test, a.per_day, days=days, reviewer_accuracy=a.reviewer_accuracy, seed=seed)
        rows.append(table.assign(seed=seed, level=a.level, test_accounts=len(test)))
        print(f"seed {seed}: {int(test['label'].sum())} bots of {len(test)} test accounts", flush=True)
    res = pd.concat(rows, ignore_index=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "daily_results.csv", index=False)
    cols = ["recall", "stream_recall", "auto_flagged", "auto_false_actions", "review_false_actions",
            "mean_wait_days", "backlog_end"]
    summary = res.groupby(["policy", "per_day"], sort=False)[cols].mean()
    summary.to_csv(out / "daily_summary.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
