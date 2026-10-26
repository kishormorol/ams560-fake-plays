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
from .discriminator import discriminate
from .inject import LEVELS, inject


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tsv", required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--out", default="out")
    p.add_argument("--campaigns", type=int, default=10)
    p.add_argument("--streams", type=int, default=5000, help="campaign-track plays per campaign")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    real = load_events(args.tsv, args.start, args.end)
    real.to_parquet(out / "real.parquet")
    summary = {"window": [args.start, args.end], "real_plays": len(real),
               "real_users": real["user_id"].nunique(), "dropped_rows": real.attrs["dropped"]}
    print(f"slice: {len(real):,} plays, {summary['real_users']} users "
          f"({summary['dropped_rows']} malformed rows dropped from the full file)")

    dilutions, checks = [], []
    for level in LEVELS:
        labeled = inject(real, level, args.campaigns, args.streams, seed=args.seed)
        labeled[labeled["is_injected"]].to_parquet(out / f"injected_{level}.parquet")
        dilutions.append(dilution_report(labeled))
        # One user split is noisy when a level has only a few dozen bots, so report three.
        splits = [discriminate(labeled, seed=args.seed + k) for k in range(3)]
        checks += [{"level": level, "split": k, "base_rate": labeled["is_injected"].mean(), **r}
                   for k, r in enumerate(splits)]
        aps = [r["average_precision"] for r in splits]
        print(f"{level}: injected {int(labeled['is_injected'].sum()):,} plays; discriminator AP "
              f"{sum(aps) / 3:.3f} (range {min(aps):.3f}-{max(aps):.3f}, "
              f"base rate {labeled['is_injected'].mean():.3f})")

    pd.concat(dilutions).to_csv(out / "dilution.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "discriminator.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
