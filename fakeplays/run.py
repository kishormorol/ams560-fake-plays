"""D1 end to end: slice -> inject at each level -> dollar dilution -> discriminator test.

    python -m fakeplays.run --tsv data/lastfm-1k/userid-timestamp-artid-artname-traid-traname.tsv \
        --start 2008-01-01 --end 2008-04-01 --out out/
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import load_events
from .dilution import dilution_report
from .discriminator import FEATURES, discriminate, features
from .inject import LEVELS, REPLAY_FRACTION, SHARE_QUANTILE, inject


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tsv")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--out", default="out")
    p.add_argument("--campaigns", type=int, default=10)
    p.add_argument("--streams", type=int, default=5000, help="campaign-track plays per campaign")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--levels", nargs="+", default=list(LEVELS))
    p.add_argument("--real", help="reuse a slice saved by an earlier run instead of reading --tsv")
    p.add_argument("--share-quantile", type=float, default=SHARE_QUANTILE,
                   help="mimic bots' campaign share quantile (0 with --replay-fraction 1: pre-2026-10-27)")
    p.add_argument("--replay-fraction", type=float, default=REPLAY_FRACTION)
    p.add_argument("--spread-tracks", action="store_true",
                   help="spread each campaign over tracks with real per-track play counts (no count leak)")
    p.add_argument("--feature-ap", nargs="*", default=[], choices=FEATURES, metavar="FEATURE",
                   help="also report the discriminator's AP on each of these features alone "
                        "(column ap_only_<feature>)")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.real:
        real = pd.read_parquet(args.real)
        real.attrs["dropped"] = None
    elif args.tsv and args.start and args.end:
        real = load_events(args.tsv, args.start, args.end)
        real.to_parquet(out / "real.parquet")
    else:
        p.error("give --real, or --tsv with --start and --end")
    summary = {"window": [args.start, args.end] if not args.real else args.real, "real_plays": len(real),
               "real_users": real["user_id"].nunique(), "dropped_rows": real.attrs["dropped"],
               "share_quantile": args.share_quantile, "replay_fraction": args.replay_fraction,
               "spread_tracks": args.spread_tracks}
    dropped = "" if args.real else f" ({summary['dropped_rows']} malformed rows dropped from the full file)"
    print(f"slice: {len(real):,} plays, {summary['real_users']} users{dropped}")

    dilutions, checks = [], []
    for level in args.levels:
        labeled = inject(real, level, args.campaigns, args.streams, seed=args.seed,
                         share_quantile=args.share_quantile, replay_fraction=args.replay_fraction,
                         spread_tracks=args.spread_tracks)
        labeled[labeled["is_injected"]].to_parquet(out / f"injected_{level}.parquet")
        dilutions.append(dilution_report(labeled))
        # One user split is noisy when a level has only a few dozen bots, so report three.
        X = features(labeled)
        splits = [discriminate(labeled, seed=args.seed + k, X=X) for k in range(3)]
        for f in args.feature_ap:
            for k, r in enumerate(splits):
                r[f"ap_only_{f}"] = discriminate(labeled, seed=args.seed + k, columns=[f],
                                                 X=X)["average_precision"]
        checks += [{"level": level, "split": k, "base_rate": labeled["is_injected"].mean(), **r}
                   for k, r in enumerate(splits)]
        aps = [r["average_precision"] for r in splits]
        print(f"{level}: injected {int(labeled['is_injected'].sum()):,} plays; discriminator AP "
              f"{sum(aps) / 3:.3f} (range {min(aps):.3f}-{max(aps):.3f}, "
              f"base rate {labeled['is_injected'].mean():.3f})" + "".join(
                  f"; {f} alone {sum(r[f'ap_only_{f}'] for r in splits) / 3:.3f}"
                  for f in args.feature_ap), flush=True)

    pd.concat(dilutions).to_csv(out / "dilution.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "discriminator.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
