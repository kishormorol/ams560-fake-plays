# Fake Plays, Real Losses — D1 benchmark

AMS 560 / CSE 542, Group 16. D1 is the synthetic royalty-fraud benchmark the other deliverables
build on (owner: Md Kishor Morol). It takes a time slice of real listening data, injects labeled
bot campaigns at three subtlety levels, prices each campaign in dollars of pro-rata dilution, and
checks whether the injections are too easy to spot.

| Module | What it does |
|---|---|
| `fakeplays/data.py` | Loads a time window of Last.fm-1K, dropping (and counting) malformed rows |
| `fakeplays/inject.py` | Adds bot campaigns at `crude` / `medium` / `subtle`, plus generated track and artist titles |
| `fakeplays/dilution.py` | Dollars each campaign diverts under pro-rata payout, checked against direct payouts |
| `fakeplays/discriminator.py` | Benchmark-validity test: can a classifier tell injected plays from real ones? |
| `fakeplays/run.py` | Runs all of the above and writes `out/` |

## Data

Last.fm-1K (Celma, 2010; 19,150,868 plays, 992 users, up to May 2009), non-commercial use. The
official host `mtg.upf.edu` was unreachable on 2026-10-25, so the file came from the Kaggle mirror
`japarra27/lastfm-dataset`; its MD5 matches the README's `64747b21563e3d2aa95751e0ddc46b68`. It goes in
`data/lastfm-1k/` (git-ignored).

## Run

```
python3.12 -m venv .venv && .venv/bin/pip install numpy pandas pyarrow scikit-learn pytest
.venv/bin/python -m pytest
.venv/bin/python -m fakeplays.run --tsv data/lastfm-1k/userid-timestamp-artid-artname-traid-traname.tsv \
    --start 2008-01-01 --end 2008-04-01 --out out/
```

Outputs: `real.parquet` (the slice), `injected_<level>.parquet` (injected plays only, labeled),
`dilution.csv`, `discriminator.csv` and `summary.json`.

## Output schema for D2–D4

Every play has `user_id, ts (UTC), artist_id, artist, track_id, track`. Injected plays add
`is_injected` (True), `campaign_id`, `campaign_track` (False for cover plays of real tracks) and
`level`. Bot users are named `bot_<campaign>_<n>`; fake artists `fake_artist_<campaign>`.
**Do not use those id prefixes as features**: they are labels in disguise.

## Results: Sep–Oct 2008 slice

`--start 2008-09-01 --end 2008-11-01`: 1,056,586 plays from 659 users; 10 campaigns per level
of 5,000 campaign-track plays each; pool = $0.004 × real plays = $4,226. The discriminator is
scored on 3 user splits (mean, range); "base rate" is the share of injected plays, which is what
average precision (AP) scores by guessing.

| Level | Bots per campaign | Cover plays per campaign | Dilution per campaign | Base rate | Discriminator AP | ROC-AUC | Recall at 1% FPR |
|---|---|---|---|---|---|---|---|
| crude | 5 | 0 | $19.9 | 0.045 | 1.000 | 1.000 | 1.000 |
| medium | 20 | 2,137 | $20.0 | 0.063 | 0.995 (0.984–1.000) | 1.000 | 1.000 |
| subtle | 23.5 | 30,758 | $19.3 | 0.253 | 0.299 (0.282–0.317) | 0.553 | 0.035 |

`dilution_usd` equals the fake artist's direct pro-rata payout to within 4e-15 on every campaign.

**How `subtle` got there.** The first version resampled real gaps and session lengths but gave
each bot a fixed 30% campaign share and its own volume. It scored AP 0.998: timing alone was at
chance, but artist concentration alone reached AP 0.959 and plays per day 0.826. Bots now replay
a real user's own listening, shifted by whole weeks, with a campaign share drawn from real users'
top-artist share. Every single feature then scores near the base rate. Track play count is the
strongest remaining signal (0.44 alone): a campaign's tracks are played only by its bots.

**Caveat.** A subtle bot carries a real user's full volume, so its cover plays are about 6× its
campaign plays and injected plays are 25% of the subtle slice. Dilution is still computed against
real plays only, but a detector trained here sees far more bots than a platform would.

## Not in D1 yet

- LLM-generated titles (the strongest textual adversary, evaluation plan §3.7). The three title
  generators are template, word shuffle and word-level Markov chain.
- Bots hijacking real accounts. Subtle bots copy a real user's behavior but are new accounts.
- The full-scale run on all 19M plays.
- A chronological train/test split for D2. The discriminator splits by user, which is the right
  check for fingerprinting, not for detector evaluation.
