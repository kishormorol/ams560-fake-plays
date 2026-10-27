# Fake Plays benchmark (D1): data card

A synthetic benchmark for streaming-royalty fraud. It takes a time slice of real listening history
(Last.fm-1K), injects labeled bot campaigns at several levels of subtlety, prices each campaign in
dollars of pro-rata royalty dilution, and checks with a discriminator how easy the injected plays
are to tell apart from real ones. AMS 560 / CSE 542, Group 16 ("Fake Plays, Real Losses"); D1 owner
Md Kishor Morol.

**What is released:** the generator code (`fakeplays/`), its tests, the generation recipe
(`scripts/reproduce_d1.sh`) and the results tables. **What is not:** the Last.fm-1K plays or any
file derived from them (slices, injected parquet files). Last.fm-1K is licensed for non-commercial
research only, so users fetch it themselves and regenerate the benchmark bit for bit (see
[Regenerating](#regenerating)).

## Intended use

- Comparing fraud detectors (play-level, account-level, behavioral, textual) on labeled
  campaigns whose realism is controlled.
- Studying how detection quality maps to dollars of diverted royalties.

It is not an estimate of any platform's real fraud volume or losses, and the injected campaigns
are models of fraud, not observed fraud. Detector scores on it say how a method does against
*these* campaign models; see [Known leaks and limitations](#known-leaks-and-limitations).

## Source data

Last.fm-1K (Celma, 2010): 19,150,868 plays by 992 users, Feb 2005 to May 2009, one row per play:
`user_id, timestamp (UTC), artist MBID, artist name, track MBID, track name`. File
`userid-timestamp-artid-artname-traid-traname.tsv`, MD5 `64747b21563e3d2aa95751e0ddc46b68`.

Loading (`fakeplays/data.py`) keeps plays in `[start, end)`, drops rows with an unparseable timestamp
or no artist or track name (the count is reported), and keeps rows without MBIDs. The dev slice is
**2008-09-01 to 2008-11-01**: 1,056,586 plays, 659 users, 300,531 distinct (artist, track) names,
0 rows dropped.

## Campaigns and levels

A campaign is one fake artist (`artist_id = fake_artist_<campaign>`) whose own tracks get a fixed
number of plays (default 10 campaigns of 5,000 plays per slice, 0.47% of the dev slice each).
Bots may add **cover plays** of real tracks to look like listeners. Levels (`fakeplays/inject.py`):

| Level | Accounts | Timing | Cover plays | Titles |
|---|---|---|---|---|
| `crude` | 5 new bots | one synchronized burst, a play every 30-35 s | none | templated ("Lofi Chill Beats 37") |
| `medium` | 20 new bots | staggered sessions at song pace (150-260 s), 4-12 h breaks | 30% of plays, real tracks by popularity | real title words in random order |
| `subtle` | new bots, each a copy of a real user | the user's own plays shifted by whole weeks | the user's other plays | word-level Markov chain over real titles |
| `mixed` | alternating `subtle` behavior + `crude` titles and `medium` behavior + `subtle` titles | | | |
| `llm` | as `subtle` | as `subtle` | as `subtle` | from a pool an LLM wrote (`fakeplays/resources/llm_titles.txt`) |
| `takeover` | real accounts, hijacked (each at most once) | the owner's rhythm, shifted, only while the owner is idle (30 min) | none; the owner's own plays | as `subtle` |

A `subtle` bot's campaign share (the share of its plays switched to campaign tracks) is drawn from
real users' top-artist shares, so its concentration looks like a real listener's.

**Variants** (all off by default, so the default reproduces the published tables draw for draw):

- `--share-quantile 0.9` (*lighter*): mimic bots draw their campaign share from the top decile of
  real users, so a campaign needs about half the bots and a sixth of the cover plays.
- `--replay-fraction f`: mimic bots replay only a fraction of their template's other plays.
- `--spread-tracks` (*spread*): removes the track-play-count leak (below) by spreading each
  campaign over many tracks whose play counts follow the real per-track distribution.

`takeover` always draws its share from the top decile (`TAKEOVER_SHARE_QUANTILE = 0.9`).

## Labels and schema

Every play has `user_id, ts, artist_id, artist, track_id, track`. Injected plays add
`is_injected = True`, `campaign_id`, `campaign_track` (False for a cover play of a real track) and
`level`; real plays have `is_injected = False`, `campaign_track = False`.

- **Play label:** `is_injected`. Cover plays are injected plays (a bot made them), even though the
  track is real.
- **Account label** (D2): an account-month is positive if it has any injected play. Under
  `takeover` such an account mixes the owner's real plays with injected ones.
- **Campaign:** `campaign_id`; its dollars are on the fake artist's plays only.

New bots are named `bot_<campaign>_<n>`, fake artists `fake_artist_<campaign>` and fake tracks
`fake_track_<campaign>_<k>`. These prefixes are labels in disguise: **never use ids as features.**
Hijacked accounts (`takeover`) keep their real `user_id`.

## Dilution

Under pro-rata payout a pool `P` is split by each artist's share of all plays. Fake plays do not
grow the pool, they move money. A campaign whose tracks get `f` plays, added to a period of `S`
real plays together with `c` cover plays, diverts

    D = P * f / (S + c + f)

from real artists (`fakeplays/dilution.py`). With no cover plays this is `P f / (S + f)`. The pool
is `P = $0.004 * S` (an illustrative per-stream rate; figures scale linearly with it). Each campaign
is priced on its own (real plays plus that campaign), the harm a detector averts by catching it.
The code checks `D` against the fake artist's direct pro-rata payout; they agree to within 4e-15.
On the dev slice a campaign diverts about $19-20 of a $4,226 pool. `--spread-tracks` changes no
campaign's play count, so it changes no dilution figure.

## Splits

- **D1 discriminator** (`fakeplays/discriminator.py`): plays are split *by user* (70/30,
  `GroupShuffleSplit`), so all plays of an account are on one side. Results are the mean (and range)
  over 3 splits, seeds 0, 1, 2. Metrics: average precision (AP), ROC-AUC, recall at 1% FPR, and the
  base rate (share of injected plays, what AP scores by guessing).
- **D2 detector** (`fakeplays/detector.py`): account-months, train on September, test on October
  2008, test users disjoint from training users; campaigns are injected separately per month
  (`inject_monthly`, 2,500 campaign plays per campaign per month), so test campaigns and titles are
  unseen. `llm` titles come from disjoint halves of the pool per month.
- **Full scale** (`fakeplays/full.py`): D1 per calendar quarter over the whole file, campaigns at
  0.47% of the quarter's plays, 2005Q2 to 2009Q2.

## Regenerating

1. Get Last.fm-1K under its license from the official page (Celma's MTG-UPF Last.fm dataset page).
   If it is unreachable, a mirror is fine as long as the MD5 of the TSV is
   `64747b21563e3d2aa95751e0ddc46b68`; ours came from the Kaggle mirror `japarra27/lastfm-dataset`.
2. Put the TSV at `data/lastfm-1k/userid-timestamp-artid-artname-traid-traname.tsv`.
3. Set up Python 3.12 and run the script:

```
python3.12 -m venv .venv && .venv/bin/pip install numpy pandas pyarrow scikit-learn pytest cloudpickle
.venv/bin/python -m pytest
scripts/reproduce_d1.sh                      # dev slice, variants default, lighter and spread
FULL=1 scripts/reproduce_d1.sh               # also the per-quarter full-scale table
```

The script checks the MD5, cuts the dev slice once, runs `python -m fakeplays.run` per variant
(all six levels, seed 0, 3 user splits, plus the AP of `log_track_count` alone), and writes
`out/reproduce_d1/<variant>/` and `out/reproduce_d1/d1_table.csv`. Everything is seeded: the same
file, seed and package versions give the same campaigns and the same tables. It takes about 5
minutes of CPU per variant on an 8-core M1. The full-scale run takes much longer and needs the
quarter parts on disk (about 1 GB).

## Results (dev slice)

Mean over 3 user splits. The full tables, with ranges, bots and cover plays, are in the README.

Default injector, then `--spread-tracks` (`out/reproduce_d1/d1_table.csv`):

| Level | Base rate | Discriminator AP | ROC-AUC | Recall at 1% FPR | AP of track play count alone |
|---|---|---|---|---|---|
| crude | 0.045 → 0.045 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 0.047 |
| medium | 0.063 → 0.063 | 0.995 → 0.943 | 1.000 → 0.998 | 1.000 → 1.000 | 0.749 → 0.068 |
| subtle | 0.253 → 0.265 | 0.299 → 0.237 | 0.553 → 0.458 | 0.035 → 0.004 | 0.444 → 0.294 |
| mixed | 0.170 → 0.157 | 0.420 → 0.352 | 0.630 → 0.623 | 0.248 → 0.177 | 0.442 → 0.199 |
| llm | 0.275 → 0.250 | 0.310 → 0.206 | 0.503 → 0.490 | 0.081 → 0.001 | 0.456 → 0.242 |
| takeover | 0.045 → 0.045 | 1.000 → 0.821 | 1.000 → 0.992 | 1.000 → 0.882 | 1.000 → 0.029 |

With `--spread-tracks`, `subtle` and `llm` are at chance for this discriminator: AP is below the
base rate and ROC-AUC below 0.5, so what the model learns on training users does not carry to
held-out users. `crude`, `medium` and `takeover` stay easy to spot through timing and
concentration, as they are meant to be.

## Known leaks and limitations

- **Track play count (default injector).** A campaign puts 5,000 plays on 8 tracks, so its
  tracks are among the most played in the slice: under `takeover` a campaign track gets a median of
  625 plays, while 1 of 300,531 real tracks has 500 or more. Track play count alone scores AP 1.000
  on `takeover`, and it is the strongest single feature on `subtle` (AP 0.44 alone against a base
  rate of 0.25). **Fix:** `--spread-tracks`. See [The spread-tracks option](#the-spread-tracks-option).
- **Cover-play volume.** A default `subtle` bot carries a real user's full volume, so its cover
  plays are about 6x its campaign plays and injected plays are 25% of the slice, far more than a
  platform would see. `--share-quantile 0.9` cuts this to 9%, but lighter bots are more concentrated
  and so easier to spot.
- **Copied listening.** Mimic bots replay a real user's plays shifted by whole weeks, so a bot and
  its template share their (shifted) sessions and their cover tracks. A detector that compares
  accounts with each other could match a bot to its template.
- **No catalog or social side.** Fake artists have no metadata, release dates, follower graph or
  payment details; only plays and titles are modeled.
- **`llm` titles** come from one LLM and a pool of 299 titles. With `--spread-tracks`, past the
  pool size titles repeat with real version tags ("Remix", "Live", ...), so most `llm` campaign
  titles carry a tag, while about 15% of real titles do. A text model can learn that.
- **Takeover** is only the overlay of an idle owner's account; no change of device, location or
  credentials is modeled (the data has none).
- **One dataset, 2005-2009 desktop scrobbles** from 992 heavy users. Listening on a modern
  streaming service (playlists, autoplay, mobile) differs.
- **Dollar figures** use one illustrative rate and pro-rata payout; user-centric payout would
  change them.

## The spread-tracks option

`inject(..., spread_tracks=True)` (CLI `--spread-tracks` on `fakeplays.run` and
`fakeplays.detector`). After a campaign's bots are generated as before, its own plays are
reassigned to tracks:

1. Track sizes are drawn i.i.d. from the real slice's per-track play counts (a track being an
   (artist, track) name pair, as the features count them) until they cover the campaign's plays;
   the last is cut to fit. Drawing per *track* makes the count seen by a campaign *play* follow
   the same play-weighted distribution as a real play's, which is what a play-level feature sees.
   Sampling from the upper tail instead would need fewer tracks but would leave the campaign
   plays' counts heavier than real plays', a smaller version of the same leak.
2. Each track gets a distinct title in the campaign's style. On the dev slice the mean real count is
   3.5, so a 5,000-play campaign gets about 1,400 tracks. That matches what fraud cases look like:
   large catalogs of cheap tracks, each streamed a little.
3. Plays are dealt to tracks bot by bot, then shuffled within each bot, so a track's plays come
   from one or two accounts, as a niche real track's do.

Rows, times, accounts, the fake artist and the number of campaign plays are unchanged, so
dilution is unchanged. Off (the default), the injector's output is identical to before.

## License and citation

- **Code** (`fakeplays/`, `scripts/`, `tests/`): released with the course project; the group
  intends a permissive license (for example MIT), to be confirmed before public release.
- **Last.fm-1K**: © Òscar Celma; non-commercial research use only, under the terms on the
  dataset's page. We do not redistribute it or anything derived from it. Anyone regenerating the
  benchmark agrees to those terms when downloading it. Cite: Ò. Celma, *Music Recommendation and
  Discovery in the Long Tail*, Springer, 2010.
- **`llm_titles.txt`**: written by Claude for this project (provenance in the file header); no
  third-party text.
