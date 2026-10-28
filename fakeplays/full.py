"""D1 at full scale: every play in Last.fm-1K, run one calendar quarter at a time.

The whole file (19.15M plays) does not fit in 8 GB of memory as a DataFrame, so this makes one
chunked pass that writes each quarter's plays to its own parquet parts, then runs D1 on each
quarter: inject every level, price the campaigns, run the discriminator.

Campaign size scales with the quarter: ``stream_share`` of its real plays per campaign (default
0.47%, the share in the Sep-Oct 2008 dev slice: 5,000 of 1.06M). Quarters with fewer than
``min_plays`` plays are skipped and listed.

    python -m fakeplays.full --tsv data/lastfm-1k/userid-timestamp-artid-artname-traid-traname.tsv \
        --parts data/quarters --out out/full

``--levels``, ``--spread-tracks`` (the track-count leak fix) and ``--share-quantile`` (lighter
bots) are passed to the injector, so the table can be rerun per variant.
"""

import argparse
import csv
import time
from pathlib import Path

import pandas as pd

from .data import COLUMNS
from .dilution import dilution_report
from .discriminator import discriminate
from .inject import LEVELS, SHARE_QUANTILE, inject


def partition(tsv, parts_dir, chunksize=1_000_000):
    """Split the TSV into ``parts_dir/<quarter>/part-<n>.parquet``; return rows dropped."""
    parts_dir = Path(parts_dir)
    dropped = 0
    reader = pd.read_csv(tsv, sep="\t", header=None, names=COLUMNS, dtype=str,
                         quoting=csv.QUOTE_NONE, on_bad_lines="skip", chunksize=chunksize,
                         keep_default_na=False, na_values=[""])
    for n, chunk in enumerate(reader):
        chunk["ts"] = pd.to_datetime(chunk["ts"], utc=True, errors="coerce", format="%Y-%m-%dT%H:%M:%SZ")
        bad = chunk["ts"].isna() | chunk["artist"].isna() | chunk["track"].isna()
        dropped += int(bad.sum())
        chunk = chunk[~bad]
        quarter = chunk["ts"].dt.tz_localize(None).dt.to_period("Q").astype(str)
        for q, part in chunk.groupby(quarter):
            (parts_dir / q).mkdir(parents=True, exist_ok=True)
            part.to_parquet(parts_dir / q / f"part-{n:03d}.parquet", index=False)
    return dropped


def load_quarter(parts_dir, quarter):
    df = pd.concat([pd.read_parquet(p) for p in sorted((Path(parts_dir) / quarter).glob("*.parquet"))],
                   ignore_index=True)
    return df.sort_values(["ts", "user_id"], kind="stable").reset_index(drop=True)


def run_quarter(real, quarter, stream_share=0.0047, n_campaigns=10, seed=0, levels=LEVELS,
                **inject_kwargs):
    """One row per level: dilution per campaign and discriminator separability.
    ``inject_kwargs`` go to ``inject`` (``spread_tracks``, ``share_quantile``)."""
    streams = max(int(round(stream_share * len(real))), 100)
    rows = []
    for level in levels:
        labeled = inject(real, level, n_campaigns, streams, seed=seed, **inject_kwargs)
        dil = dilution_report(labeled)
        disc = discriminate(labeled, seed=seed)
        rows.append({"quarter": quarter, "level": level, "real_plays": len(real),
                     "real_users": real["user_id"].nunique(), "streams_per_campaign": streams,
                     "pool_usd": dil["pool_usd"].iloc[0], "dilution_usd": dil["dilution_usd"].mean(),
                     "dilution_share": dil["dilution_usd"].mean() / dil["pool_usd"].iloc[0],
                     "max_check_error": (dil["dilution_usd"] - dil["check_usd"]).abs().max(),
                     "base_rate": labeled["is_injected"].mean(),
                     **{k: disc[k] for k in ["average_precision", "roc_auc", "recall_at_1pct_fpr"]}})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tsv", required=True)
    p.add_argument("--parts", default="data/quarters")
    p.add_argument("--out", default="out/full")
    p.add_argument("--min-plays", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--levels", nargs="+", default=list(LEVELS))
    p.add_argument("--spread-tracks", action="store_true",
                   help="spread each campaign over tracks with real per-track play counts (inject.spread_tracks)")
    p.add_argument("--share-quantile", type=float, default=SHARE_QUANTILE,
                   help="0.9 = lighter mimic bots (see inject._mimic_bots)")
    args = p.parse_args(argv)
    parts, out = Path(args.parts), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not parts.exists():
        t0 = time.time()
        dropped = partition(args.tsv, parts)
        print(f"partitioned in {time.time() - t0:.0f}s; {dropped} malformed rows dropped", flush=True)

    rows, skipped = [], []
    for q in sorted(d.name for d in parts.iterdir() if d.is_dir()):
        real = load_quarter(parts, q)
        if len(real) < args.min_plays:
            skipped.append((q, len(real)))
            continue
        t0 = time.time()
        rows += run_quarter(real, q, seed=args.seed, levels=args.levels,
                            spread_tracks=args.spread_tracks, share_quantile=args.share_quantile)
        pd.DataFrame(rows).to_csv(out / "quarters.csv", index=False)  # keep partial results
        print(f"{q}: {len(real):,} plays, {time.time() - t0:.0f}s", flush=True)

    table = pd.DataFrame(rows)
    covered = table.drop_duplicates("quarter")["real_plays"].sum()
    print(f"\ncovered {covered:,} plays in {table['quarter'].nunique()} quarters; "
          f"skipped {skipped}")
    print(table.groupby("level", sort=False)[["dilution_share", "base_rate", "average_precision",
                                              "roc_auc", "recall_at_1pct_fpr"]]
          .agg(["mean", "min", "max"]).round(4).to_string())


if __name__ == "__main__":
    main()
