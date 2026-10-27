"""D2 beyond the dev slice: train on one month, test on the next, for several month pairs.

The detector's protocol is unchanged (``detector._score``: account-months, chronological split,
user-disjoint test half, campaigns injected per month). Only the data moves: each pair is read
from the per-quarter parquet parts that ``fakeplays.full`` writes, so at most two quarters are in
memory at once. Campaign size scales with the pair: ``stream_share`` of a month's real plays per
campaign per month (default 0.47%, as in the dev slice and ``fakeplays.full``).

    python -m fakeplays.pairs --parts data/quarters --levels mixed --seeds 3 --out out/pairs
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from .detector import _score, _table, inject_monthly
from .inject import SHARE_QUANTILE
from .full import load_quarter

# One pair per half-year across the file, train month first. 2005 is too thin (113-218 users per
# quarter) and 2009Q2 is cut short in May, so they are left out.
PAIRS = ("2006-04", "2006-10", "2007-04", "2007-10", "2008-04", "2009-01")
STREAM_SHARE = 0.0047


def next_month(month):
    return (pd.Period(month, "M") + 1).strftime("%Y-%m")


def load_pair(parts_dir, train_month):
    """Real plays of ``train_month`` and the month after, read from the per-quarter parts."""
    months = [train_month, next_month(train_month)]
    quarters = sorted({str(pd.Period(m, "M").asfreq("Q")) for m in months})
    df = pd.concat([load_quarter(parts_dir, q) for q in quarters], ignore_index=True)
    df = df[df["ts"].dt.strftime("%Y-%m").isin(months)]
    if df.empty:
        raise ValueError(f"no plays in {months}")
    return df.sort_values(["ts", "user_id"], kind="stable").reset_index(drop=True)


def campaign_streams(real, stream_share=STREAM_SHARE):
    """Campaign plays per campaign per month for a two-month pair of ``real`` plays."""
    return max(int(round(stream_share * len(real) / 2)), 50)


def inject_pair(real, train_month, level, seed=0, n_campaigns=10, stream_share=STREAM_SHARE,
                share_quantile=SHARE_QUANTILE):
    """``(labeled, split_at)`` for one pair: campaigns injected per month, split at the test month.
    D3 (``review_tune``) and D4 (``live``) read pairs through this, so they see D2's injection."""
    labeled = inject_monthly(real, level, n_campaigns, campaign_streams(real, stream_share), seed=seed,
                             share_quantile=share_quantile)
    return labeled, f"{next_month(train_month)}-01"


def run_pair(real, train_month, level, seed=0, n_campaigns=10, stream_share=STREAM_SHARE, bert=False,
             share_quantile=SHARE_QUANTILE):
    """D2 metrics for one pair: one row per scorer, plus the pair, level, seed and sizes."""
    test_month = next_month(train_month)
    streams = campaign_streams(real, stream_share)
    labeled, split_at = inject_pair(real, train_month, level, seed, n_campaigns, stream_share,
                                    share_quantile)
    test = _score(labeled, seed, split_at=split_at, bert=bert)
    return _table(test).assign(train_month=train_month, test_month=test_month, level=level,
                               seed=seed, real_plays=len(real), streams_per_campaign=streams,
                               train_accounts=test.attrs["train_accounts"],
                               train_bots=test.attrs["train_bots"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--parts", default="data/quarters")
    p.add_argument("--pairs", nargs="+", default=list(PAIRS), help="train months (YYYY-MM)")
    p.add_argument("--levels", nargs="+", default=["mixed"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--out", default="out/pairs")
    p.add_argument("--share-quantile", type=float, default=SHARE_QUANTILE,
                   help="0.9 = lighter mimic bots (see inject._mimic_bots)")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables = []
    for month in args.pairs:
        real = load_pair(args.parts, month)
        print(f"\n== {month} -> {next_month(month)}: {len(real):,} plays, "
              f"{real['user_id'].nunique()} users", flush=True)
        for level in args.levels:
            for seed in range(args.seeds):
                t0 = time.time()
                t = run_pair(real, month, level, seed, share_quantile=args.share_quantile)
                tables.append(t)
                pd.concat(tables).to_csv(out / "pairs.csv", index=False)  # keep partial results
                main_rows = t[~t["ablation"]].set_index("scorer")
                print(f"{level} seed {seed} ({time.time() - t0:.0f}s, {int(t['test_bots'].iat[0])} of "
                      f"{int(t['test_accounts'].iat[0])} test accounts are bots): " + ", ".join(
                          f"{s} AP {r['average_precision']:.3f} R@1% {r['recall_at_1pct_fpr']:.3f}"
                          for s, r in main_rows.iterrows()), flush=True)
        del real

    table = pd.concat(tables)
    table = table[~table["ablation"]]
    cols = ["average_precision", "roc_auc", "recall_at_1pct_fpr", "dollar_recall_at_1pct_fpr"]
    per_pair = table.groupby(["level", "scorer", "train_month"], sort=False)[cols].mean()
    per_pair.to_csv(out / "pairs_by_month.csv")
    summary = per_pair.groupby(level=[0, 1], sort=False).agg(["mean", "min", "max"])
    summary.to_csv(out / "pairs_summary.csv")
    print("\n== per pair (mean over seeds)\n" + per_pair.round(3).to_string())
    print("\n== across pairs: mean, min, max of the per-pair means\n" + summary.round(3).to_string())


if __name__ == "__main__":
    main()
