# Fake Plays, Real Losses — D1 benchmark

AMS 560 / CSE 542, Group 16. D1 is the synthetic royalty-fraud benchmark the other deliverables
build on (owner: Md Kishor Morol). It takes a time slice of real listening data, injects labeled
bot campaigns at three subtlety levels, prices each campaign in dollars of pro-rata dilution, and
checks whether the injections are too easy to spot.

| Module | What it does |
|---|---|
| `fakeplays/data.py` | Loads a time window of Last.fm-1K, dropping (and counting) malformed rows |
| `fakeplays/inject.py` | Adds bot campaigns at `crude` / `medium` / `subtle` / `mixed` / `llm` / `takeover`, plus generated track and artist titles |
| `fakeplays/dilution.py` | Dollars each campaign diverts under pro-rata payout, checked against direct payouts |
| `fakeplays/discriminator.py` | Benchmark-validity test: can a classifier tell injected plays from real ones? |
| `fakeplays/run.py` | Runs all of the above and writes `out/` |
| `fakeplays/detector.py` | D2: behavioral, textual and combined account-month scorers; Sep train, Oct test (`python -m fakeplays.detector --seeds 3`) |
| `fakeplays/review.py` | D3: reviewer-budget policies (`top_combined` baseline vs `joint_uncertainty`) over D2's scores |
| `fakeplays/review_tune.py` | D3: tunes the joint policy's thresholds on out-of-fold September scores, tests on October (`python -m fakeplays.review_tune`) |
| `fakeplays/full.py` | D1 over the whole file, one quarter at a time (`python -m fakeplays.full`) |
| `fakeplays/pairs.py` | D2 on train/test month pairs across 2006–2009, read from the per-quarter parts (`python -m fakeplays.pairs`) |
| `fakeplays/bert.py` | DistilBERT title model, the transformer textual variant of D2 (`--bert`) |
| `fakeplays/live.py` | D4 with D2's fitted models: latency, recall under load, CIs, trigger sweep (`python -m fakeplays.live`) |
| `fakeplays/serving.py` | D4 (reduced): open-loop load test of a threaded scorer pool with latency backpressure (`python -m fakeplays.serving`) |

**Benchmark release:** [BENCHMARK.md](BENCHMARK.md) is the data card (levels, labels, dilution,
splits, regeneration with the MD5 check, known leaks, license). `scripts/reproduce_d1.sh`
regenerates the D1 tables from the raw file; see [the release section](#track-count-leak-fix-and-benchmark-release-2026-10-27).

## Data

Last.fm-1K (Celma, 2010; 19,150,868 plays, 992 users, up to May 2009), non-commercial use. The
official host `mtg.upf.edu` was unreachable on 2026-10-25, so the file came from the Kaggle mirror
`japarra27/lastfm-dataset`; its MD5 matches the README's `64747b21563e3d2aa95751e0ddc46b68`. It goes in
`data/lastfm-1k/` (git-ignored).

## Run

```
python3.12 -m venv .venv && .venv/bin/pip install numpy pandas pyarrow scikit-learn pytest cloudpickle
.venv/bin/pip install torch transformers   # only for the DistilBERT variant (--bert)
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
**Do not use those id prefixes as features**: they are labels in disguise. Exception: `takeover`
plays carry the hijacked real account's own `user_id`, so the account mixes real and injected plays.

## Results: Sep–Oct 2008 slice

These use the default (full-volume) subtle bots. A lighter-bot variant (`--share-quantile 0.9`) is
reported separately below.

`--start 2008-09-01 --end 2008-11-01`: 1,056,586 plays from 659 users; 10 campaigns per level
of 5,000 campaign-track plays each; pool = $0.004 × real plays = $4,226. The discriminator is
scored on 3 user splits (mean, range); "base rate" is the share of injected plays, which is what
average precision (AP) scores by guessing.

| Level | Bots per campaign | Cover plays per campaign | Dilution per campaign | Base rate | Discriminator AP | ROC-AUC | Recall at 1% FPR |
|---|---|---|---|---|---|---|---|
| crude | 5 | 0 | $19.9 | 0.045 | 1.000 | 1.000 | 1.000 |
| medium | 20 | 2,137 | $20.0 | 0.063 | 0.995 (0.984–1.000) | 1.000 | 1.000 |
| subtle | 23.5 | 30,758 | $19.3 | 0.253 | 0.299 (0.282–0.317) | 0.553 | 0.035 |
| mixed | 21.9 | 16,622 | $19.6 | 0.170 | 0.420 (0.404–0.435) | 0.630 | 0.248 |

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

## D2–D4 baselines (2026-10-26)

First versions of D2–D4, built as baselines for the owners of T2–T5 to take over. 52 tests pass.

**D2 detector** (account-months; train September, test October on a disjoint half of users; campaigns
injected per month with `inject_monthly`, so test campaigns and titles are unseen). Mean of 3 seeds:

| Level | Behavioral AP | Textual AP | Combined AP | Combined recall at 1% FPR | Base rate |
|---|---|---|---|---|---|
| crude | 1.000 | 1.000 | 1.000 | 1.000 | 0.07 |
| medium | 0.996 | 0.832 | 0.998 | 0.996 | 0.23 |
| subtle | 0.536 | 0.219 | 0.535 | 0.114 | 0.21 |
| mixed | 0.838 | 0.578 | 0.974 | 0.916 | 0.22 |

The textual scorer is at chance on `subtle` (ROC-AUC 0.50), so stacking adds no recall. Behavioral
and textual catch different bots (never the same one on subtle), but textual catches 2 of 256. **The
project's central claim, that the two signals complement each other, is not supported by this
benchmark yet.**

**`mixed` level (2026-10-26): the complementarity test.** Campaigns alternate between `subtle` behavior
with `crude` titles and `medium` behavior with `subtle` titles (`inject.MIXED`). Behavioral and textual
recall at 1% FPR are 0.54 and 0.46; combined is 0.92, recovering 96.5% of fake streams vs 60% for
behavioral alone. In the per-campaign overlap, each scorer catches its own kind of campaign and almost
never the other. So the signals do complement each other when campaigns differ in what they leak. The
`mixed` level is built that way, though, and whether real campaigns differ like this is untested.

**D3 review policy** on D2's October scores (seed 0). Recall of bots / of fake streams at each budget:

| Level | Policy | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|
| medium | top_combined | 0.05 / 0.05 | 0.11 / 0.11 | 0.21 / 0.21 | 0.42 / 0.42 |
| medium | joint_uncertainty | 0.05 / 0.05 | 0.10 / 0.10 | 0.20 / 0.20 | 0.41 / 0.41 |
| subtle | top_combined | 0.06 / 0.19 | 0.10 / 0.32 | 0.16 / 0.38 | 0.26 / 0.49 |
| subtle | joint_uncertainty | 0.03 / 0.14 | 0.08 / 0.22 | 0.16 / 0.31 | 0.25 / 0.35 |

The joint policy does not beat the baseline at equal load. It promotes accounts where the two signals
disagree, and with a textual signal at chance that disagreement is noise. Auto-flag never fired.

On `mixed` (seed 0, 103 test bots), every reviewed account is a bot under both policies, so the budget
binds. At 40 reviews: `top_combined` 0.39 / 0.45, `joint_uncertainty` 0.39 / 0.40, and
`joint_uncertainty_auto` 0.50 / 0.54. The auto variant acted on 11 accounts both scorers rated at or
above 0.9, all of them bots.

**D3 thresholds tuned on held-out September scores** (`python -u -m fakeplays.review_tune`,
`fakeplays/review_tune.py`). The joint policy's auto-flag threshold, auto-clear threshold and
disagreement weight are picked on a calibration frame: September training account-months with
out-of-fold behavioral, textual and stacked scores (the stacker is fit out of fold too), rebuilt
with D2's own split and campaign-grouped folds. No October account or test user is in it (checked
in code). Budgets are scaled to the calibration frame's size (40 → 48–55). The grid keeps the setting
with the best mean bot recall over the four budgets whose auto-flags are at least 99% precise on the
calibration frame. Then it is scored once on D2's October test scores
(`out/scores_mixed_seed{0,1,2}.parquet`). Mixed level, mean of 3 seeds, bot / fake-stream recall:

| Policy | 5 | 10 | 20 | 40 | Auto-flagged |
|---|---|---|---|---|---|
| top_combined | 0.054 / 0.104 | 0.108 / 0.178 | 0.216 / 0.288 | 0.432 / 0.507 | 0 |
| joint_uncertainty (0.5 weight) | 0.054 / 0.055 | 0.108 / 0.109 | 0.216 / 0.221 | 0.432 / 0.432 | 0 |
| joint_uncertainty_auto (0.9 / 0.1 / 0.5) | 0.163 / 0.267 | 0.217 / 0.322 | 0.325 / 0.433 | 0.541 / 0.645 | 10.3 |
| joint_tuned | 0.322 / 0.403 | 0.376 / 0.457 | 0.485 / 0.566 | 0.692 / 0.760 | 25.3 |

No policy took a false action on October in any seed (auto-flag included). The chosen settings were
auto-flag 0.3 / 0.4 / 0.5, auto-clear 0.1 and weight 4 / 4 / 0 for seeds 0 / 1 / 2. The precision floor
binds inside the grid: one step lower (0.25 / 0.3 / 0.4), auto-flag catches 2 / 6 / 1 real accounts on
calibration. All of the gain comes from auto-flagging more accounts that both scorers agree on (25 vs 10
per month, beyond the review budget). The auto-clear threshold changes nothing at these budgets. The
disagreement weight moves calibration stream recall by at most 0.09, and not always upward.
With the review budget fixed, the queue order still loses fake streams to `top_combined`. So the tuned
policy wins by acting without review where both views agree, not by putting disagreement first. The
lower thresholds leave less margin, and on another month their auto-flags may catch real accounts.
Outputs: `out/review_tune/test_results.csv`, `grid.csv`, `chosen.csv`, log `out/review_tune.log`.

**D4 serving** (Apple M1, 8 cores, 4 worker threads, stand-in scorers of 0.5 ms and 5 ms of CPU work;
measured capacity 574 requests/s; latency from intended send time, so the load generator's lag counts):

| Load | Policy | p99 (ms) | Full-scorer share |
|---|---|---|---|
| 0.5× | static / backpressure | 14 / 16 | 1.00 / 1.00 |
| 0.9× | static / backpressure | 49 / 28 | 1.00 / 1.00 |
| 1.5× | static / backpressure | 1,507 / 56 | 1.00 / 0.60 |

Backpressure bounds p99 near its 50 ms trigger by serving 40% of requests with the behavioral-only
scorer. Given D2, that costs almost no recall today (behavioral-only AP 0.536 vs combined 0.535 on
subtle); it will cost more once the textual signal carries information.

**D4 with the real models** (`python -m fakeplays.live`, mixed level, 5 runs of 5 s per cell, mean ± 95% CI).
The cheap scorer is D2's behavioral model (3.5 ms per request), the full scorer the whole stacked
detector (17.2 ms). Capacity is 77 requests/s. Recall uses each scorer's own 1%-FPR threshold.

| Load | Policy | p99 (ms) | Full share | Bot recall | Stream recall |
|---|---|---|---|---|---|
| 0.5× | static / backpressure | 163 ± 32 / 140 ± 25 | 1.00 / 0.95 | 0.95 / 0.92 | 0.99 / 0.96 |
| 0.9× | static / backpressure | 1,773 ± 818 / 173 ± 14 | 1.00 / 0.55 | 0.96 / 0.78 | 0.98 / 0.81 |
| 1.2× | static / backpressure | 7,662 ± 3,443 / 286 ± 100 | 1.00 / 0.23 | 0.96 / 0.65 | 0.99 / 0.69 |
| 1.5× | static / backpressure | 9,570 ± 1,992 / 1,099 ± 2,130 | 1.00 / 0.10 | 0.96 / 0.58 | 0.99 / 0.62 |
| 2.0× | static / backpressure | 19,675 ± 3,407 / 1,326 ± 1,474 | 1.00 / 0.01 | 0.96 / 0.55 | 0.98 / 0.57 |

On `mixed` the fallback drops the textual half of the detector, so backpressure now costs real
recall. Python threads contend for the GIL, so p99 is already 163 ms at half load and even the cheap
path falls behind at 1.5×. The trigger sweep (10–200 ms at 1.5×) changed nothing outside the CIs.
Static recall counts scores that arrive 10–20 s late; recall within a deadline is not measured yet.

**D4 rerun: recall within a deadline, a process pool, and two measurement fixes** (2026-10-26;
`python -u -m fakeplays.live --backends thread process --loads 0.5 0.9 1.2 1.5 2.0 3.0 4.5 6.0
--trigger-loads 1.5 3.0 6.0 --trigger-repeats 3`; mixed, seed 0, 5 runs of 5 s per cell, mean ± 95% CI).
The numbers are not comparable with the table above, for three reasons:

- *Capacity now cycles through all accounts.* It used to time request 0 only, which costs about
  half the average (29 vs 59 ms in one check), so the old 77 rps overstated what the pool sustains.
- *BLAS/OpenMP threads are capped at 1 per worker* (`--native-threads 1`, `serving.native_threads`).
  Uncapped, every sklearn predict call opened its own 8-thread OpenMP team: the behavioral scorer
  took 9.3 ms instead of 1.4 ms per request, and the 4-thread pool ran at over 600% CPU.
- *The machine was shared.* Another agent's job held one core, and swap was 2.2 GB used.
  Single-thread costs were 1.42 ms (cheap) and 24.3 ms (full).

The thread pool's capacity is 41 rps. The process pool (`serving.ProcessScorerPool`: 4 spawned
children, each loading the models and request payloads once) reaches 139 rps, 3.4× more. Loads are
fractions of the *thread* capacity for both backends. "Recall ≤ d" counts a bot as caught only if it
is flagged **and** its score returns within d of the intended send time.

| Backend | Load | Policy | p99 (ms) | Full share | Recall | Recall ≤ 100 ms | ≤ 500 ms | ≤ 1 s | ≤ 5 s |
|---|---|---|---|---|---|---|---|---|---|
| thread | 0.9× | static | 988 ± 741 | 1.00 | 0.95 | 0.33 ± 0.31 | 0.73 ± 0.43 | 0.88 ± 0.13 | 0.95 |
| thread | 0.9× | backpressure | 285 ± 108 | 0.79 | 0.86 | 0.63 ± 0.11 | 0.86 ± 0.06 | 0.86 ± 0.06 | 0.86 |
| thread | 1.5× | static | 2,768 ± 1,088 | 1.00 | 0.96 | 0.02 ± 0.03 | 0.20 ± 0.06 | 0.48 ± 0.16 | 0.96 |
| thread | 1.5× | backpressure | 240 ± 64 | 0.55 | 0.74 ± 0.10 | 0.51 ± 0.15 | 0.74 ± 0.10 | 0.74 ± 0.10 | 0.74 |
| thread | 3.0× | static | 10,845 ± 1,691 | 1.00 | 0.96 | 0.01 | 0.04 | 0.10 ± 0.04 | 0.41 ± 0.09 |
| thread | 3.0× | backpressure | 225 ± 43 | 0.28 | 0.65 ± 0.01 | 0.51 ± 0.03 | 0.65 ± 0.01 | 0.65 ± 0.01 | 0.65 |
| thread | 6.0× | static | 32,722 ± 7,620 | 1.00 | 0.96 | 0.00 | 0.02 | 0.03 ± 0.01 | 0.16 ± 0.05 |
| thread | 6.0× | backpressure | 186 ± 13 | 0.13 | 0.61 ± 0.02 | 0.49 ± 0.05 | 0.61 ± 0.02 | 0.61 ± 0.02 | 0.61 |
| process | 0.9× | static / bp | 127 / 92 | 1.00 / 1.00 | 0.95 | 0.93 | 0.95 | 0.95 | 0.95 |
| process | 2.0× | static / bp | 109 / 108 | 1.00 / 1.00 | 0.97 | 0.95 | 0.97 | 0.97 | 0.97 |
| process | 3.0× | static | 619 ± 376 | 1.00 | 0.96 | 0.33 ± 0.27 | 0.80 ± 0.30 | 0.95 ± 0.03 | 0.96 |
| process | 3.0× | backpressure | 146 ± 11 | 0.86 | 0.92 ± 0.02 | 0.89 ± 0.03 | 0.92 ± 0.02 | 0.92 ± 0.02 | 0.92 |
| process | 4.5× | static | 3,339 ± 670 | 1.00 | 0.96 | 0.05 ± 0.02 | 0.18 ± 0.02 | 0.30 ± 0.05 | 0.96 |
| process | 4.5× | backpressure | 148 ± 15 | 0.58 | 0.80 ± 0.03 | 0.78 ± 0.03 | 0.80 ± 0.03 | 0.80 ± 0.03 | 0.80 |
| process | 6.0× | static | 5,842 ± 217 | 1.00 | 0.96 | 0.02 | 0.11 ± 0.01 | 0.17 ± 0.02 | 0.81 ± 0.04 |
| process | 6.0× | backpressure | 132 ± 7 | 0.46 | 0.75 ± 0.02 | 0.74 ± 0.02 | 0.75 ± 0.02 | 0.75 ± 0.02 | 0.75 |

CIs below 0.01 are left out. All cells, plus fake-stream recall and the 0.5×/1.2× loads, are in
`out/live.log` and `out/live/load_runs.csv`.

- **Static recall overstates what is kept.** Above capacity, static still reports 0.96 recall, but
  within 1 s it keeps 0.48 (thread, 1.5×), 0.10 (3×) and 0.03 (6×). Backpressure keeps 0.74 / 0.65 / 0.61,
  since nearly all of its answers return within 500 ms. Once load passes capacity, backpressure beats
  static on recall within 1 s on both backends. At 0.9× on threads, static's queue spikes, so its
  ≤ 100 ms recall is 0.33 against 0.63 for backpressure.
- **The process pool removes most of the cost.** At the same offered load, the process pool serves
  every request with the full scorer up to 2× (p99 about 110 ms, recall within 100 ms 0.95). It first
  degrades at 3×, where backpressure keeps 0.92 within 1 s. On threads, 1.5× already costs a fifth of
  recall.
- **Trigger × load Pareto table** (`out/live/pareto.csv`; trigger runs have 3 repeats). On threads,
  the trigger (10–200 ms) still moves recall only within a 0.07 range at each load. On the process pool at 3×,
  triggers 10 / 25 / 50 / 200 ms trade p99 108 / 126 / 150 / 253 ms against recall 0.87 / 0.91 / 0.91 / 0.92.
  At 6×, 25 ms gives the best recall (0.75). The frontier at every load is all process-pool points.
  Thread-pool backpressure is dominated, at 1.5× by process-pool backpressure and at 3×/6× by
  process-pool static or backpressure. No PNG: matplotlib is not installed in the venv.

## Full scale (2026-10-26)

`python -m fakeplays.full` splits the file by quarter in one chunked pass, then runs D1 per quarter
(campaigns sized at 0.47% of the quarter's plays, one seed and split). It covered 19,076,903 of
19,150,868 plays in 17 quarters (2005Q2–2009Q2); 2005Q1 (73,963 plays) and two stray timestamps were
skipped. Results are in `out/full/quarters.csv`.

| Level | Dilution share | Base rate | Discriminator AP mean (min–max) | ROC-AUC |
|---|---|---|---|---|
| crude | 0.47% | 0.045 | 1.000 (0.992–1.000) | 1.000 |
| medium | 0.47% | 0.063 | 0.982 (0.753–1.000) | 0.999 |
| subtle | 0.45% | 0.266 | 0.333 (0.145–0.426) | 0.508 |
| mixed | 0.46% | 0.180 | 0.370 (0.112–0.701) | 0.576 |

## LLM-generated titles (2026-10-26)

`llm` = `subtle` behavior with titles from `fakeplays/resources/llm_titles.txt`, a pool Claude wrote
for this purpose (provenance in the file header). Each month draws from its own half of the pool,
so test titles never appear in training. D2, mean of 3 seeds (base rate about 0.19):

| Scorer | AP | ROC-AUC | Recall at 1% FPR | Stream recall at 1% FPR |
|---|---|---|---|---|
| behavioral | 0.513 | 0.832 | 0.112 | 0.198 |
| textual | 0.269 | 0.635 | 0.004 | 0.017 |
| combined | 0.502 | 0.798 | 0.109 | 0.309 |

The text model finds a weak style signal in LLM titles (ROC-AUC 0.64; 0.60 without stylometry).
That is too weak for recall at 1% FPR, but stacking it lifts the share of fake streams caught.

## DistilBERT title model (2026-10-26)

`--bert` adds a fine-tuned DistilBERT title model (`fakeplays/bert.py`; 2 epochs, at most 4,000
real negatives, MPS) next to the character n-gram one, stacked with the same behavioral model.
D2, mean of 3 seeds:

| Level | Text AP: n-gram → BERT | Combined AP: n-gram → BERT | Combined recall at 1% FPR | Combined stream recall |
|---|---|---|---|---|
| medium | 0.832 → 0.963 | 0.998 → 1.000 | 0.996 → 1.000 | 0.997 → 1.000 |
| subtle | 0.219 → 0.381 | 0.535 → 0.577 | 0.114 → 0.106 | 0.244 → 0.218 |
| mixed | 0.578 → 0.648 | 0.974 → 0.977 | 0.916 → 0.952 | 0.965 → 0.991 |
| llm | 0.269 → 0.574 | 0.502 → 0.682 | 0.109 → 0.269 | 0.309 → 0.521 |

The transformer helps most where the n-gram model is weakest. On LLM-written titles it doubles text
AP and lifts recall at 1% FPR from 0.11 to 0.27. Subtle (Markov titles built from real ones) stays
hard for both. MPS kernels are not bit-for-bit deterministic, so BERT numbers can shift slightly
between runs. Full log: `out/detector_bert.txt`.

## Lighter subtle bots, LLM and takeover in D1, D2 across months (2026-10-27)

Outputs for this section are in `out/d1d2_v3/` (paths below are relative to it). "Lighter" rows,
`takeover` and the month pairs use `--share-quantile 0.9`; every other table in this README uses the
default `SHARE_QUANTILE = 0` (full-volume subtle bots).

**Lighter subtle bots (`--share-quantile 0.9`).** With it, a mimic bot (`subtle`, `llm`, half of
`mixed`) draws its campaign share from the top decile of real users' top-artist shares instead of from
all users. It still replays one real user's full volume and timing, and its concentration is a real
user's, but a campaign needs half the bots and a sixth of the cover plays for the same dilution.
`REPLAY_FRACTION` can also thin replayed plays; it is 1 by default because a thinned bot is more
concentrated than any user it copies. The default (`--share-quantile 0 --replay-fraction 1`, on `run`,
`detector` and `pairs`) is the original injector, draw for draw. We kept it as the default so every
earlier table stays comparable. Grid on subtle, split 0: `out/subtle_grid.txt`.
A few percent injected share is not reachable at fixed dilution: campaign plays alone are 4.5% of
the slice, and real-looking concentration keeps cover plays at least about equal to campaign plays.

D1, dev slice, 3 user splits (mean, range); `out/d1_v3/discriminator.csv`, `out/d1_v3/dilution.csv`:

| Level | Bots per campaign | Cover plays per campaign | Dilution per campaign | Base rate | Discriminator AP | ROC-AUC | Recall at 1% FPR |
|---|---|---|---|---|---|---|---|
| subtle, default | 23.5 | 30,758 | $19.3 | 0.253 | 0.299 (0.282–0.317) | 0.553 | 0.035 |
| subtle, lighter | 11.1 | 5,514 | $19.8 | 0.091 | 0.559 (0.529–0.577) | 0.808 | 0.436 |
| mixed, default | 21.9 | 16,622 | $19.6 | 0.170 | 0.420 (0.404–0.435) | 0.630 | 0.248 |
| mixed, lighter | 13.6 | 3,733 | $19.9 | 0.076 | 0.738 (0.708–0.789) | 0.895 | 0.645 |
| llm, default | 22.3 | 35,023 | $19.3 | 0.275 | 0.310 (0.250–0.359) | 0.503 | 0.081 |
| llm, lighter | 7.1 | 5,821 | $19.8 | 0.093 | 0.581 (0.485–0.700) | 0.708 | 0.489 |
| takeover | 6.2 accounts | 0 | $19.9 | 0.045 | 1.000 (1.000–1.000) | 1.000 | 1.000 |

(`llm, default`: `out/d1_old_llm/`.) Lighter bots are easier to tell apart: AP rises well above the
lower base rate. Concentration is now the bots' tell, the price of fewer cover plays.

D2, Sep train / Oct test, mean of 3 seeds (`out/detector_v3.txt`, `out/detector_v3.csv`):

| Level | Behavioral AP | Textual AP | Combined AP | Combined recall at 1% FPR | Combined stream recall | Base rate |
|---|---|---|---|---|---|---|
| subtle, default → lighter | 0.536 → 0.777 | 0.219 → 0.064 | 0.535 → 0.769 | 0.114 → 0.317 | 0.244 → 0.443 | 0.21 → 0.087 |
| mixed, default → lighter | 0.838 → 0.969 | 0.578 → 0.335 | 0.974 → 0.977 | 0.916 → 0.906 | 0.965 → 0.939 | 0.22 → 0.160 |
| llm, default → lighter | 0.513 → 0.806 | 0.269 → 0.286 | 0.502 → 0.920 | 0.109 → 0.785 | 0.309 → 0.769 | 0.19 → 0.085 |
| takeover | 0.659 | 0.100 | 0.688 | 0.336 | 0.383 | 0.092 |

With lighter bots on `llm` the text model adds real recall (combined 0.785 vs behavioral 0.530 at 1% FPR).

**Account takeover (`takeover`).** No new accounts: each campaign hijacks real users (each at most
once) and streams its tracks while the owner is idle (at least 30 minutes from any of the owner's
plays), at the owner's own rhythm shifted by whole weeks. The campaign becomes a top-decile share of
the account's plays (`TAKEOVER_SHARE_QUANTILE = 0.9`, fixed). There are no cover plays; the owner's real listening plays that part. At the
play level it is trivial to spot (AP 1.000), and the leak is the campaign tracks' play counts: each
campaign track gets about 625 plays (median) from a handful of accounts, and only 1 of 300,531 real
tracks has 500+ plays in the slice. `log_track_count` alone scores AP 1.000; the other features
without it 0.900 (`user_artist_share` alone 0.759), split 0 (`out/takeover_features.txt`). The same
count leak exists for every level; takeover just has no cover plays to hide it. At the account level
(D2) the hijacked account-months are harder, AP 0.688, since most of their plays are the owner's.

**D2 across months.** `python -m fakeplays.pairs` trains on one month and tests on the next, one pair
per half-year, `mixed` level with lighter bots (`--share-quantile 0.9`), 3 seeds each, campaigns sized at 0.47% of a month's plays (1,604–2,705
campaign plays per campaign per month). Account base rate 0.147–0.263 by pair (more bots per user in
the thinner 2006 months). Mean, min and max of the six per-pair means (`out/pairs/pairs_summary.csv`,
per pair `out/pairs/pairs_by_month.csv`, per seed `out/pairs/pairs.csv`, log `out/pairs.txt`):

| Scorer | AP mean (range) | ROC-AUC mean | Recall at 1% FPR mean (range) | Stream recall mean (range) |
|---|---|---|---|---|
| behavioral | 0.980 (0.973–0.989) | 0.994 | 0.877 (0.821–0.928) | 0.698 (0.579–0.768) |
| textual | 0.320 (0.267–0.368) | 0.339 | 0.204 (0.159–0.263) | 0.515 (0.457–0.574) |
| combined | 0.985 (0.967–0.999) | 0.997 | 0.928 (0.756–1.000) | 0.955 (0.848–1.000) |

Pairs: 2006-04/05, 2006-10/11, 2007-04/05, 2007-10/11, 2008-04/05, 2009-01/02. The Sep–Oct 2008
result holds across the file. Single seeds vary more: combined recall at 1% FPR fell to 0.404 once
(2006-10, seed 1), so one seed per pair is not enough.

## D4 on a quiet machine; month pairs with default bots (2026-10-27)

**D4 rerun alone on the machine** (same command as above with `--out out/live_quiet`; log
`out/live_quiet.log`). The earlier D4 rerun shared the machine with another long job, so these
numbers supersede it. Capacity: thread pool 43 rps, process pool 132 rps (3.1×). Mixed level, seed 0,
5 runs of 5 s per cell, mean ± 95% CI; recall within 1 s counts a bot only if it is flagged and answered
within 1 s of its intended send time:

| Backend | Load | Policy | p99 (ms) | Full-scorer share | Bot recall | Recall within 1 s |
|---|---|---|---|---|---|---|
| thread | 1.5× | static | 2,358 ± 956 | 1.00 | 0.959 | 0.539 ± 0.108 |
| thread | 1.5× | backpressure | 197 ± 23 | 0.61 | 0.794 | 0.794 ± 0.043 |
| thread | 3× | static | 10,704 ± 1,586 | 1.00 | 0.956 | 0.112 ± 0.022 |
| thread | 3× | backpressure | 218 ± 17 | 0.27 | 0.650 | 0.650 ± 0.032 |
| thread | 6× | static | 24,660 ± 1,028 | 1.00 | 0.962 | 0.043 ± 0.003 |
| thread | 6× | backpressure | 188 ± 30 | 0.12 | 0.604 | 0.604 ± 0.023 |
| process | 1.5× | static | 118 ± 8 | 1.00 | 0.959 | 0.959 ± 0.006 |
| process | 3× | static | 763 ± 432 | 1.00 | 0.956 | 0.950 ± 0.010 |
| process | 3× | backpressure | 157 ± 23 | 0.80 | 0.885 | 0.885 ± 0.034 |
| process | 6× | static | 6,933 ± 871 | 1.00 | 0.962 | 0.152 ± 0.027 |
| process | 6× | backpressure | 135 ± 13 | 0.37 | 0.708 | 0.708 ± 0.040 |

Static serving keeps recall 0.96 only because every request is eventually scored. Within 1 s, the
thread pool keeps 0.54 at 1.5× and 0.04 at 6×; backpressure keeps 0.79 and 0.60. The process pool
serves the full detector at every request up to 2× load. Every Pareto-optimal setting (p99 against
recall within 1 s, `out/live_quiet/pareto.csv`) is a process-pool one; on threads the trigger moves
recall by at most about 0.18 at 1.5× and 0.02 at 3× and 6×.

**Month pairs with the default injector** (`python -m fakeplays.pairs --out out/pairs_default`, log
`out/pairs_default.log`; same 6 pairs, mixed, 3 seeds). Mean, min and max of the per-pair means:

| Scorer | AP mean (range) | Recall at 1% FPR mean (range) | Stream recall mean (range) |
|---|---|---|---|
| behavioral | 0.854 (0.817–0.872) | 0.590 (0.549–0.659) | 0.566 (0.496–0.675) |
| textual | 0.544 (0.525–0.575) | 0.405 (0.371–0.435) | 0.483 (0.447–0.518) |
| combined | 0.977 (0.968–0.988) | 0.907 (0.869–0.947) | 0.948 (0.903–0.980) |

This reproduces the Sep–Oct 2008 complementarity result across 2006–2009 (dev slice: behavioral
0.838 / 0.544, combined 0.974 / 0.916). All 18 single runs gave combined recall 0.81 or higher.

## Follow-ups (2026-10-27)

Three follow-ups to D3/D4: D4 with the DistilBERT title model, D3/D4 on month pairs outside Sep–Oct
2008, and D3/D4 with lighter bots and account takeover. 93 tests pass. Runs were made one at a time,
but the machine was not always quiet: other projects' jobs (pytest runs, a 7-process job from
another repository) and macOS daemons (`mediaanalysisd`, `ANECompilerService`, one core each) ran
during some D4 runs. A sampler wrote every process above 30% CPU, with its working directory, to
`out/loadavg.log` every 10–30 s. D4 runs that overlapped another project's job were rerun or are
marked below. Runs that overlapped only the daemons are kept. Contaminated first attempts are kept
for reference in `out/*_try*`, `out/live_bert_loaded*` and `out/live_bert_cap1s*`.

New options: `live --bert` (serve the stacked DistilBERT detector as the full scorer),
`--bert-device` (default `cpu`), `--parts/--pair` (a month pair via `pairs.inject_pair`),
`--share-quantile`, an empty `--trigger-loads` (no trigger sweep), `--capacity-seconds` and
`--fit-cache`. `load_runs.csv` rows now carry `t_start`/`t_end`. `review_tune --fit` fits D2's test
scores in-process instead of reading them from files. `--pairs` runs on month pairs and implies
`--fit`. `--share-quantile` and `--level takeover` select the variants. `bert.BertTitleScorer` makes the
BERT title model picklable; a pickled copy is always moved to the CPU.

### 1. D4 with the DistilBERT title model

```
python -u -m fakeplays.live --level mixed --bert --backends thread process --loads 0.5 1.5 3 \
    --trigger-loads --capacity-seconds 30 --fit-cache out/live_bert_fit.pkl --out out/live_bert
# same with --duration 30 --out out/live_bert_30s (reads the cached fit)
```

D2 with `bert=True` was fit once (mixed, seed 0; 420 test account-months, 103 bots). The BERT model
was fine-tuned on MPS. **It is served on the CPU in both backends, with one torch thread per worker.**
The CPU copy is the same model as the MPS one, and serving on the CPU lets the thread pool and the
process children run the same code. MPS was not faster per request in the two runs where we measured
it (1.85 s and 2.08 s). Both of those runs shared the machine (`out/live_bert_cap1s/costs.csv`,
`out/live_bert_loaded/costs.csv`).

Single-request cost (one thread, first 200 test requests; `out/live_bert/costs.csv`):

| Scorer | ms per request |
|---|---|
| cheap (behavioral) | 0.73 |
| full, n-gram title model | 13.7 |
| full, DistilBERT title model (CPU) | 1,772 |

A request scores every distinct track and artist string of the account-month, and DistilBERT costs
about 130× the n-gram model per request. The n-gram cost moved between runs in this session
(12.0–28.7 ms; 22.4 ms in the quiet run above), so compare ratios, not absolute times across sections.

**Capacity.** The thread pool reaches 0.64 rps and the process pool 0.62 rps (4 workers; children
used 272–314 MB RSS each, so 4 copies fit in 8 GB). With n-gram titles, the numbers were 43 and
132 rps. The process pool brings no gain with BERT: torch releases the GIL, so threads already run
the model in parallel. Four concurrent workers reach only about 1.1× the single-thread rate
(4 / 1.77 s would be 2.3 rps). The 1-s capacity window used so far is shorter than one BERT request,
so `--capacity-seconds 30` was used. With a 1 s window, the process pool measured 0.74 rps
(`out/live_bert_cap1s/`).

**Load × policy, 5 runs of 5 s** (`out/live_bert/load_runs.csv`, log `out/live_bert.log`). Loads are
fractions of the BERT thread capacity (0.64 rps), so a 5 s run holds only 1.8 / 5.0 / 9.2 requests
on average at 0.5× / 1.5× / 3×. 4 of 5 runs at 0.5× and 2 of 5 at 1.5× held no bot, so recall averages
over fewer runs and has no CI there. Only `mediaanalysisd` overlapped this run.

| Backend | Load | Policy | p99 (ms) | Full share | Bot recall | Recall within 1 s |
|---|---|---|---|---|---|---|
| thread | 0.5× | static / bp | 344 / 342 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| thread | 1.5× | static / bp | 4,812 ± 5,401 / 4,811 ± 5,361 | 1.00 / 1.00 | 1.00 / 1.00 | 0.89 / 0.89 |
| thread | 3× | static | 10,407 ± 3,769 | 1.00 | 1.00 | 0.65 ± 0.41 |
| thread | 3× | backpressure | 8,912 ± 2,634 | 0.88 | 1.00 | 0.74 ± 0.35 |
| process | 0.5× | static / bp | 720 / 427 | 1.00 / 1.00 | 1.00 / 1.00 | 0.50 / 1.00 |
| process | 1.5× | static / bp | 7,248 ± 8,292 / 6,394 ± 7,368 | 1.00 / 1.00 | 1.00 / 1.00 | 0.61 ± 0.24 / 0.39 ± 0.86 |
| process | 3× | static | 12,115 ± 4,220 | 1.00 | 1.00 | 0.58 ± 0.33 |
| process | 3× | backpressure | 10,818 ± 2,773 | 0.87 | 1.00 | 0.39 ± 0.29 |

**Same with 30 s runs** (`out/live_bert_30s/load_runs.csv`, log `out/live_bert_30s.log`; 9.2 / 26.8 / 52.4
requests per run). Capacity was 0.64 rps for the thread reference and 0.57 rps for the process pool.
*Contaminated in part.* During the thread-pool runs, another project's pytest (02:50–02:52) and a
7-process job from `facct2027-rights-bench` (03:07–03:09, 03:12–03:13) used 1–5 cores
(`out/loadavg.log`). The run predates the `t_start` column, so the affected cells cannot be named.

| Backend | Load | Policy | p99 (ms) | Full share | Bot recall | Recall within 1 s |
|---|---|---|---|---|---|---|
| thread | 0.5× | static | 6,907 ± 2,594 | 1.00 | 1.00 | 0.86 ± 0.27 |
| thread | 0.5× | backpressure | 6,363 ± 2,916 | 0.98 | 1.00 | 0.95 ± 0.14 |
| thread | 1.5× | static | 31,969 ± 20,922 | 1.00 | 1.00 | 0.40 ± 0.29 |
| thread | 1.5× | backpressure | 18,032 ± 7,091 | 0.71 | 1.00 | 0.72 ± 0.25 |
| thread | 3× | static | 74,134 ± 7,192 | 1.00 | 1.00 | 0.17 ± 0.07 |
| thread | 3× | backpressure | 23,105 ± 12,508 | 0.41 | 0.83 ± 0.08 | 0.52 ± 0.17 |
| process | 0.5× | static | 7,205 ± 3,041 | 1.00 | 1.00 | 0.73 ± 0.37 |
| process | 0.5× | backpressure | 7,134 ± 3,260 | 0.96 | 1.00 | 0.91 ± 0.16 |
| process | 1.5× | static | 37,142 ± 25,066 | 1.00 | 1.00 | 0.38 ± 0.33 |
| process | 1.5× | backpressure | 18,878 ± 5,492 | 0.70 | 0.93 ± 0.08 | 0.48 ± 0.12 |
| process | 3× | static | 97,877 ± 21,156 | 1.00 | 1.00 | 0.07 ± 0.08 |
| process | 3× | backpressure | 19,722 ± 5,686 | 0.41 | 0.83 ± 0.08 | 0.38 ± 0.22 |

Compared with the n-gram detector (quiet run above, the same loads relative to its own capacity):

- **Serving is the bottleneck.** BERT has 1/67 of the n-gram thread capacity and 1/210 of the n-gram
  process capacity. Recall with every request scored is 1.00 (n-gram 0.96),
  but at 1.5× static BERT keeps 0.40 within 1 s on threads (n-gram 0.54) and 0.38 on processes
  (n-gram 0.96).
- **The 50 ms trigger does not fit a scorer whose single requests take seconds.** p99 stays in the
  seconds at every load, including 0.5×, because one heavy account-month occupies a worker for several
  seconds. In the 30 s runs, backpressure still lifts recall within 1 s over static at 1.5× and 3× on
  both backends (in the thin 5 s runs not always), but by far less than
  with n-gram titles: a fallback request still waits behind BERT requests already in service.
- **The process pool does not help BERT** (0.57–0.62 vs 0.64–0.69 rps). With n-gram titles it gave
  3.1×. Making BERT servable needs per-string score caching (catalog titles repeat across accounts)
  or a GPU batcher, not more processes. Neither is implemented.

### 2. D3 and D4 on month pairs

**D3** (`python -u -m fakeplays.review_tune --pairs 2006-04 2006-10 2007-04 2007-10 2008-04 2009-01
--level mixed --seeds 3 --out out/review_pairs`, log `out/review_pairs.log`). All six pairs of
`fakeplays.pairs`, default injector, mixed, 3 seeds = 18 runs. Each run fits D2's test scores and the
out-of-fold calibration frame, tunes on calibration, and tests once on the test month. Outputs are
`test_results.csv`, `summary.csv`, `by_pair.csv`, `chosen.csv`, `grid.csv` and `scores_<pair>_seed<k>.parquet`.
Mean over the 18 runs, bot / fake-stream recall:

| Policy | 5 | 10 | 20 | 40 | Auto-flagged per run | False actions (18 runs) |
|---|---|---|---|---|---|---|
| top_combined | 0.058 / 0.115 | 0.117 / 0.200 | 0.234 / 0.333 | 0.468 / 0.559 | 0 | 0 |
| joint_uncertainty | 0.058 / 0.051 | 0.117 / 0.103 | 0.234 / 0.208 | 0.467 / 0.416 | 0 | 0 |
| joint_uncertainty_auto (0.9 / 0.1 / 0.5) | 0.130 / 0.182 | 0.188 / 0.235 | 0.305 / 0.339 | 0.538 / 0.547 | 6.1 | 0 |
| joint_tuned | 0.277 / 0.390 | 0.335 / 0.442 | 0.452 / 0.544 | 0.684 / 0.745 | 19.4 | 10 |

At budget 40, the tuned policy beats `top_combined` in every pair (pair means 0.656–0.716 vs
0.444–0.499). This reproduces the Sep–Oct 2008 result (0.692 / 0.760 at 40). Chosen auto-flag
thresholds were 0.3–0.55, with auto-clear always 0.1 and the weight anywhere from 0 to 8.
**The cost the earlier section warned about appears here:** 10 of 349 tuned auto-flags (2.9%) hit
real accounts, in 4 of 18 runs (2007-04 s2: 1, 2007-10 s2: 6, 2008-04 s1: 1, 2009-01 s1: 2). The
calibration floor is 99% auto-flag precision, and October 2008 had none. The untuned 0.9 auto-flag
made no false action. The review queue made none under any policy.

**D4 on one other pair** (`python -u -m fakeplays.live --parts data/quarters --pair 2007-10
--level mixed --backends thread process --loads 1.5 3 --trigger-loads --out out/live_pair_2007-10`;
seed 0; 382 test account-months, 93 bots; log `out/live_pair_2007-10.log`). The run waited for a quiet machine
(no other Python above 30% CPU for 60 s). Only macOS daemons overlapped it. Two earlier attempts
overlapped other projects' jobs (`out/live_pair_2007-10_try1`, `_try2`). Costs: cheap 0.59 ms, full
12.0 ms. Capacity: thread 74 rps, process 258 rps (3.5×). Loads are relative to 74 rps. 5 runs of 5 s:

| Backend | Load | Policy | p99 (ms) | Full share | Bot recall | Recall within 1 s |
|---|---|---|---|---|---|---|
| thread | 1.5× | static | 2,086 ± 532 | 1.00 | 0.907 | 0.505 ± 0.113 |
| thread | 1.5× | backpressure | 124 ± 7 | 0.62 | 0.772 ± 0.044 | 0.772 ± 0.044 |
| thread | 3× | static | 9,131 ± 612 | 1.00 | 0.911 | 0.111 ± 0.004 |
| thread | 3× | backpressure | 117 ± 9 | 0.30 | 0.681 ± 0.017 | 0.681 ± 0.017 |
| process | 1.5× | static / bp | 48 ± 4 / 51 ± 7 | 1.00 / 1.00 | 0.907 | 0.907 |
| process | 3× | static | 213 ± 126 | 1.00 | 0.911 | 0.911 |
| process | 3× | backpressure | 77 ± 5 | 0.92 | 0.886 ± 0.010 | 0.886 ± 0.010 |

The picture from Sep–Oct 2008 holds: on threads, static keeps half of recall within 1 s at 1.5×
and a tenth at 3×, while backpressure keeps 0.77 and 0.68. The process pool serves the full detector
to 3× with recall within 1 s at 0.91. Recall CIs below 0.01 are left out.

### 3. Lighter bots and takeover on Sep–Oct 2008

**D3** (`python -u -m fakeplays.review_tune --fit --level mixed --share-quantile 0.9 --seeds 3 --out
out/review_lighter` and `--fit --level takeover --seeds 3 --out out/review_takeover`; logs
`out/review_lighter.log`, `out/review_takeover.log`). Mean of 3 seeds, bot / fake-stream recall:

| Variant | Policy | 5 | 10 | 20 | 40 | Auto-flagged | False actions (3 seeds) |
|---|---|---|---|---|---|---|---|
| mixed, lighter | top_combined | 0.084 / 0.278 | 0.168 / 0.471 | 0.330 / 0.585 | 0.660 / 0.802 | 0 | 0 |
| mixed, lighter | joint_uncertainty | 0.084 / 0.117 | 0.168 / 0.180 | 0.330 / 0.278 | 0.654 / 0.473 | 0 | 0 |
| mixed, lighter | joint_uncertainty_auto | 0.227 / 0.513 | 0.311 / 0.576 | 0.473 / 0.674 | 0.797 / 0.869 | 8.7 | 0 |
| mixed, lighter | joint_tuned | 0.260 / 0.550 | 0.344 / 0.602 | 0.512 / 0.701 | 0.814 / 0.879 | 10.7 | 0 |
| takeover | top_combined | 0.141 / 0.184 | 0.296 / 0.352 | 0.494 / 0.563 | 0.807 / 0.823 | 0 | 0 |
| takeover | joint_uncertainty | 0.106 / 0.078 | 0.232 / 0.171 | 0.456 / 0.476 | 0.807 / 0.830 | 0 | 0 |
| takeover | joint_uncertainty_auto | 0.106 / 0.078 | 0.232 / 0.171 | 0.456 / 0.476 | 0.807 / 0.830 | 0 | 0 |
| takeover | joint_tuned | 0.170 / 0.212 | 0.301 / 0.367 | 0.533 / 0.587 | 0.807 / 0.830 | 2.3 | 2 |

Test months hold 56–63 bots (lighter) and 25–33 hijacked accounts (takeover) in 371–373 and 311
account-months. With lighter bots, the untuned auto-flag already captures most of the tuned policy's gain
(0.797 vs 0.814 at 40), and tuning took no false action. On takeover the textual score is weak (D2
text AP 0.100), so both scorers never reach 0.9 together and the untuned auto-flag never fires. The
tuned thresholds (auto-flag 0.4 / 0.3 / 0.9 by seed) auto-flagged 7 accounts, 2 of them real
(precision 5/7). At 40 the budget covers almost every takeover account, so all policies tie at
0.807. The disagreement-first queue loses to `top_combined` at small budgets in both variants.

**D4** (`python -u -m fakeplays.live --level mixed --share-quantile 0.9 --backends thread process
--loads 1.5 3 --trigger-loads --out out/live_lighter` and `--level takeover ... --out
out/live_takeover`; seed 0, 5 runs of 5 s). Only macOS daemons (one core at a time) and Chrome
overlapped these runs (`out/loadavg.log`, 02:16–02:26).

| Variant | Costs cheap / full (ms) | Capacity thread / process (rps) |
|---|---|---|
| mixed, lighter (373 test, 63 bots) | 0.72 / 12.4 | 76 (74 own) / 230 |
| takeover (311 test, 25 bots) | 0.61 / 14.2 | 59 (62 own) / 212 |

| Variant | Backend | Load | Policy | p99 (ms) | Full share | Bot recall | Recall within 1 s |
|---|---|---|---|---|---|---|---|
| lighter | thread | 1.5× | static | 2,731 ± 546 | 1.00 | 0.989 | 0.439 ± 0.113 |
| lighter | thread | 1.5× | backpressure | 140 ± 14 | 0.58 | 0.957 ± 0.021 | 0.957 ± 0.021 |
| lighter | thread | 3× | static | 10,577 ± 571 | 1.00 | 0.984 | 0.111 ± 0.010 |
| lighter | thread | 3× | backpressure | 122 ± 8 | 0.29 | 0.906 ± 0.012 | 0.906 ± 0.012 |
| lighter | process | 1.5× | static / bp | 66 ± 3 / 67 ± 7 | 1.00 / 1.00 | 0.989 | 0.989 |
| lighter | process | 3× | static | 610 ± 374 | 1.00 | 0.984 | 0.983 |
| lighter | process | 3× | backpressure | 101 ± 6 | 0.82 | 0.949 ± 0.014 | 0.949 ± 0.014 |
| takeover | thread | 1.5× | static | 1,389 ± 616 | 1.00 | 0.471 ± 0.017 | 0.382 ± 0.150 |
| takeover | thread | 1.5× | backpressure | 141 ± 7 | 0.66 | 0.448 ± 0.030 | 0.448 ± 0.030 |
| takeover | thread | 3× | static | 7,903 ± 660 | 1.00 | 0.480 | 0.082 ± 0.009 |
| takeover | thread | 3× | backpressure | 139 ± 12 | 0.34 | 0.436 ± 0.021 | 0.436 ± 0.021 |
| takeover | process | 1.5× | static / bp | 70 ± 4 / 71 ± 2 | 1.00 / 1.00 | 0.471 ± 0.017 | 0.471 ± 0.017 |
| takeover | process | 3× | static | 109 ± 29 | 1.00 | 0.480 | 0.480 |
| takeover | process | 3× | backpressure | 95 ± 3 | 0.95 | 0.472 ± 0.008 | 0.472 ± 0.008 |

The serving pattern holds for both variants: backpressure keeps p99 near 100–140 ms, and on threads
it beats static on recall within 1 s at 1.5× and 3×. The cost of the fallback depends on the
variant. With lighter bots, the behavioral model alone catches most bots (D2 behavioral AP 0.969),
so backpressure loses little: 0.906 at 3× on threads. On takeover, recall is low under any policy
(about 0.47 at 1% FPR), and the cheap scorer loses almost nothing because the textual half adds little.

## Not in D1 yet

- D3–D4 at full scale (month pairs and the lighter/takeover variants are covered in Follow-ups).
- DistilBERT serving with per-string score caching or GPU batching.
- The full-scale D1 table (`fakeplays.full`) has not been re-run with lighter bots or `takeover`.

## Track-count leak fix and benchmark release (2026-10-27)

**The leak.** Every level put a campaign's 5,000 plays on 8 tracks, so campaign tracks were among
the most played in the slice (takeover: median 625 plays per track; 1 of 300,531 real tracks has
500+). `log_track_count` alone separated them.

**The fix: `--spread-tracks`** (`inject(spread_tracks=True)`, on `fakeplays.run` and
`fakeplays.detector`; off by default, and with it off the injector's output is identical to
before). After a campaign's bots are generated, its own plays are reassigned to tracks whose sizes
are drawn i.i.d. from the real slice's per-(artist, track) play counts until they cover the
campaign; the last is cut to fit. Drawing per track makes a campaign play's track count follow the
same play-weighted distribution as a real play's, the quantity a play-level feature sees. Drawing
from the upper tail would need fewer tracks but leave campaign plays' counts heavier than real
ones. On the dev slice a campaign gets about 1,400-1,600 tracks (real mean 3.5 plays per track), each
with one or two listeners, since plays are dealt to tracks bot by bot. Campaign play counts, the
fake artist and so dilution are unchanged. LLM titles run out at 299, so past the pool they repeat
with real version tags ("Remix", "Live", ...; `inject.VERSION_TAGS`).

**D1 with the fix** (dev slice, 10 campaigns of 5,000 plays, 3 user splits, mean; old → new;
`scripts/reproduce_d1.sh`, outputs `out/reproduce_d1/{default,spread}/discriminator.csv`, table
`out/reproduce_d1/d1_table.csv`, log `out/reproduce_d1/*.log`). The `default` rerun matches the
tables above to the third decimal at every level.

| Level | Base rate | Discriminator AP (range) | ROC-AUC | Recall at 1% FPR | `log_track_count` alone AP |
|---|---|---|---|---|---|
| crude | 0.045 → 0.045 | 1.000 → 1.000 (1.000–1.000) | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 0.047 |
| medium | 0.063 → 0.063 | 0.995 → 0.943 (0.845–1.000) | 1.000 → 0.998 | 1.000 → 1.000 | 0.749 → 0.068 |
| subtle | 0.253 → 0.265 | 0.299 → 0.237 (0.217–0.253) | 0.553 → 0.458 | 0.035 → 0.004 | 0.444 → 0.294 |
| mixed | 0.170 → 0.157 | 0.420 → 0.352 (0.347–0.361) | 0.630 → 0.623 | 0.248 → 0.177 | 0.442 → 0.199 |
| llm | 0.275 → 0.250 | 0.310 → 0.206 (0.150–0.248) | 0.503 → 0.490 | 0.081 → 0.001 | 0.456 → 0.242 |
| takeover | 0.045 → 0.045 | 1.000 → 0.821 (0.733–0.867) | 1.000 → 0.992 | 1.000 → 0.882 | 1.000 → 0.029 |

Dilution per campaign is unchanged ($19.3–19.9). Base rates move a little on the mimic levels
because the extra draws change which real users later bots copy.

- **Track count no longer gives campaigns away.** Alone it is at the base rate on crude, medium
  and takeover, and on llm (0.242 vs 0.250). On subtle it is still a little above (0.294 vs 0.265).
  A likely source, not checked: cover plays copy real users' plays and so raise the counts of the
  real tracks they copy.
- **Subtle and llm are now at chance for the play-level discriminator**: AP below the base rate,
  ROC-AUC below 0.5 (0.458 and 0.490), recall at 1% FPR near 0. A below-0.5 AUC means what the
  model fits on training users does not carry to held-out users. The play-level D1 check no
  longer separates these levels at all; the account-level D2 detector still does (below).
- **Takeover is no longer trivial** (AP 0.821, from 1.000), but still easy: the hijacked account's
  concentration on one artist gives it away (`user_artist_share` alone was 0.759 before the fix).
  Crude and medium stay easy, as they are meant to.

**D2 with the fix** (`python -m fakeplays.detector --levels mixed subtle --seeds 3 --spread-tracks`;
`out/detector_spread.txt`, `out/detector_spread.csv`), Sep train / Oct test, mean of 3 seeds, old → new:

| Level | Behavioral AP | Textual AP | Combined AP | Combined recall at 1% FPR | Combined stream recall | Base rate |
|---|---|---|---|---|---|---|
| subtle | 0.536 → 0.451 | 0.219 → 0.318 | 0.535 → 0.527 | 0.114 → 0.107 | 0.244 → 0.286 | 0.21 → 0.19 |
| mixed | 0.838 → 0.794 | 0.578 → 0.610 | 0.974 → 0.980 | 0.916 → 0.957 | 0.965 → 0.996 | 0.22 → 0.23 |

The D2 conclusions survive. On `mixed`, behavioral and textual still complement each other
(recall at 1% FPR 0.557 and 0.443 alone, 0.957 combined). On `subtle` the detector is still weak
(combined recall 0.107). Behavioral AP drops by 0.04–0.09 without the count leak. Textual AP
rises: a campaign now has about 700 titles a month instead of 8, so the title model sees far more
positives, and on subtle the text model now does better than chance (ROC-AUC 0.68, was 0.50).
DistilBERT was not rerun.

**Release.** [BENCHMARK.md](BENCHMARK.md) is the data card. `scripts/reproduce_d1.sh [TSV] [OUT]`
checks the file's MD5, cuts the dev slice once and runs `fakeplays.run` for the `default`,
`lighter` (`--share-quantile 0.9`) and `spread` variants, each with the AP of `log_track_count`
alone (`--feature-ap`), then prints and saves the summary table. `FULL=1` adds the per-quarter
full-scale run (not tested here). Tested on the dev slice: 14 minutes on the M1 for all three
variants. The raw data and anything derived from it are not redistributed (non-commercial license).

## Finishing pass (2026-10-27, evening)

Four items the midterm report listed as plans. Code: `fakeplays.full` gained `--levels`,
`--spread-tracks` and `--share-quantile`; `fakeplays.review_tune` gained `--min-auto-precision`,
`--hi-margin`, `pooled_evaluation` and `--pooled-only`; `bert.BertTitleScorer` gained a per-string
score cache, switched on in `fakeplays.live` with `--title-cache`. Drivers: `scripts/finish_2026-10-27_a.sh` (two
pipelines with 4 native threads each: D3 strict then the first DistilBERT runs; D1 full scale with the fix
then llm/takeover) and `scripts/finish_2026-10-27_b.sh` (the remaining DistilBERT runs one at a time with
the MPS memory settings, then D4 alone). The machine slept 14:14–15:34 with the lid
closed, which froze the runs but did not affect any number (D4 ran afterwards, alone).

### 1. D3: a threshold rule that holds the false-action rate across months

The month-pair run above tuned the auto-flag threshold per run with a 99% precision floor on the
training month and let 10 of 349 auto-flags hit real accounts. Two stricter rules, same six pairs,
3 seeds, 18 runs, mixed level:

- **Strict tuning** (`--min-auto-precision 1.0 --hi-margin 0.1`, `out/review_pairs_strict/`, log
  `out/review_pairs_strict.log`): only settings with *no* false auto-flag on the training month are
  admitted, and the chosen threshold is raised by 0.1. Chosen thresholds 0.4–0.65 (was 0.3–0.55).
- **Pooled threshold** (`pooled_evaluation`; `--pooled-only out/review_pairs` re-tests the original
  run from its saved scores, `out/review_pairs/pooled_*.csv`): each run keeps its own tuned queue
  settings (`lo`, `weight`) but takes its auto-flag threshold from the *other* pairs' runs,
  leave-one-pair-out, either their maximum or their median. No pair's own calibration sets its
  threshold.

Mean over the 18 runs, bot recall / fake-stream recall at each review budget; auto-flags and false
actions summed over the runs:

| Rule | 5 | 10 | 20 | 40 | Auto-flags | False actions |
|---|---|---|---|---|---|---|
| top_combined (baseline) | 0.058 / 0.115 | 0.117 / 0.200 | 0.234 / 0.333 | 0.468 / 0.559 | 0 | 0 |
| joint, tuned per run, 0.99 floor (above) | 0.277 / 0.390 | 0.335 / 0.442 | 0.452 / 0.544 | 0.684 / 0.745 | 349 | 10 |
| joint, strict tuning (1.0 floor + 0.1 margin) | 0.246 / 0.347 | 0.304 / 0.404 | 0.421 / 0.512 | 0.654 / 0.713 | 292 | 1 |
| pooled max of the other pairs' thresholds (0.99-floor runs) | 0.242 / 0.343 | 0.301 / 0.401 | 0.418 / 0.509 | 0.650 / 0.709 | 285 | 0 |
| pooled max (strict runs) | 0.216 / 0.311 | 0.275 / 0.369 | 0.391 / 0.478 | 0.624 / 0.676 | 244 | 0 |
| pooled median (0.99-floor runs) | 0.273 / 0.384 | 0.332 / 0.440 | 0.449 / 0.545 | 0.681 / 0.748 | 345 | 12 |

- **The pooled maximum removes every false action** on both sets of runs, at a cost of 0.03 of
  recall at 40 reviews against per-run tuning (0.650 vs 0.684), and still 0.18 above the baseline.
  It is the rule to deploy: the most conservative threshold any month's calibration asked for.
- **Strict tuning nearly does** (1 false action, in one 2007-10 seed) at the same recall (0.654).
- **The pooled median does not** (12 false actions): a central threshold inherits the optimistic
  months.
- The untuned 0.9 rule stays at 0.538 with none; its margin is bought with recall.

### 2. D1 at full scale with the leak fix

`python -u -m fakeplays.full --tsv ... --parts data/quarters --out out/full_spread --spread-tracks`
(all six levels; log `out/full_spread.log`, table `out/full_spread/quarters.csv`). Same 17 quarters,
19,076,903 plays, campaigns at 0.47% of each quarter, one seed and user split per quarter. About
5× the default injector's run time (105–782 s per quarter with 4 threads), since a campaign now
has about 1,400 tracks. Mean over quarters (min–max), default → spread where the default was run:

| Level | Base rate | Discriminator AP | ROC-AUC | Recall at 1% FPR |
|---|---|---|---|---|
| crude | 0.045 | 1.000 → 1.000 (0.992–1.000) | 1.000 → 1.000 | 1.000 → 1.000 |
| medium | 0.063 | 0.982 → 0.956 (0.466–1.000) | 0.999 → 0.997 | 0.940 → 0.939 |
| subtle | 0.266 → 0.259 | 0.333 → 0.230 (0.154–0.372) | 0.508 → 0.457 | 0.090 → 0.022 |
| mixed | 0.180 → 0.176 | 0.370 → 0.342 (0.206–0.581) | 0.576 → 0.612 | 0.198 → 0.155 |
| llm | 0.268 → 0.264 | 0.339 → 0.230 (0.142–0.323) | 0.529 → 0.446 | 0.086 → 0.012 |
| takeover | 0.045 | 0.991 → 0.742 (0.428–0.945) | 0.997 → 0.977 | 0.997 → 0.506 |

The llm and takeover default rows come from a second pass, `--levels llm takeover --out
out/full_llm_takeover` (log `out/full_llm_takeover.log`), since the original full-scale table
predates both levels. Default llm at full scale: AP 0.339 (0.19–0.49) against base rate 0.268,
where subtle had 0.333; takeover 0.991 (0.94–1.00), trivial through the track-count leak as on the
dev slice.

- **The dev-slice picture holds across the whole file.** With the fix, subtle and llm sit below
  their base rates in every summary (AP 0.23 vs 0.26, ROC-AUC under 0.5): a play-level classifier
  on these features no longer separates them in any period. Mixed keeps a behavioral tell from its
  medium-behavior half (0.34 vs 0.18). Crude stays trivial; medium stays easy on average but has one
  hard quarter (AP 0.47).
- **Takeover is not trivial at full scale** (AP 0.74, range 0.43–0.95; 0.99 with the default
  injector, and 1.000 → 0.821 on the dev slice). The spread between quarters comes from how many idle hijacked
  accounts a quarter offers; artist concentration remains its tell.
- Dilution shares are unchanged (0.45–0.47% of the pool per campaign), as the fix moves plays
  between tracks and not between artists.

### 3. D2 with DistilBERT and the leak fix

`python -u -m fakeplays.detector --levels <level> --seeds 1 --seed-start <k> --bert --spread-tracks`
per (level, seed), one process at a time (`out/detector_bert_spread_{mixed,llm}_s{0,1,2}.{txt,csv}`,
combined in `out/detector_bert_spread.csv`; mixed seeds 0-1 come from the first serial run,
`out/detector_bert_spread_mixed_s0s1.txt`). Sep train / Oct test, mean of 3 seeds. `subtle` was not
run (text is at chance there with or without the fix; the n-gram result with the fix is above).

Three changes were needed to run this at all on 8 GB: `fit_title_model` caps positives at 4,000
(`max_positive`; a spread campaign has about 1,400 titles a month, so the fit saw 14,000 positives
and took 50 minutes), each out-of-fold model is released from the GPU after scoring
(`bert.release`; six fits per run otherwise exceeded 4 GB and the machine swapped), and the MPS
allocator cache is emptied after each fit and scoring pass. Earlier BERT runs are unaffected: they
never had more than a few hundred positives. Four runs in parallel on the shared GPU deadlocked
(10.6 GB allocated); one at a time takes 34-42 minutes per run.

| Level | Scorer | AP | ROC-AUC | Recall at 1% FPR | Stream recall at 1% FPR |
|---|---|---|---|---|---|
| mixed | behavioral | 0.794 | 0.872 | 0.557 | 0.595 |
| mixed | textual (n-gram) | 0.610 | 0.697 | 0.442 | 0.488 |
| mixed | combined (n-gram) | 0.980 | 0.983 | 0.957 | 0.997 |
| mixed | textual_bert | 0.841 | 0.884 | 0.660 | 0.704 |
| mixed | combined_bert | 0.978 | 0.981 | 0.961 | 1.000 |
| llm | behavioral | 0.392 | 0.749 | 0.044 | 0.095 |
| llm | textual (n-gram) | 0.816 | 0.909 | 0.461 | 0.390 |
| llm | combined (n-gram) | 0.845 | 0.918 | 0.460 | 0.439 |
| llm | textual_bert | 0.795 | 0.891 | 0.556 | 0.586 |
| llm | combined_bert | 0.826 | 0.908 | 0.568 | 0.628 |

- **Mixed: the D2 conclusion survives with DistilBERT too.** The n-gram rows reproduce the
  `--spread-tracks` run above to the third decimal. DistilBERT lifts the text scorer alone (AP
  0.61 → 0.84, where it was 0.58 → 0.65 with the default injector: a campaign now gives it about
  1,400 titles a month to learn from), but the combined detector is saturated either way (recall
  at 1% FPR 0.957 vs 0.961).
- **llm with the fix is not a fair text test, and the table says so.** `spread_tracks` needs
  about 1,400 distinct titles per campaign and the LLM pool has 299 (150 per month half), so
  `inject.unique_titles` reuses each title with a version tag ("(Live)", "(Remix)", ...). About
  nine in ten llm campaign titles then carry such a tag, far above the real rate, and a character
  n-gram model reads the tag: text AP 0.27 → 0.82 and the n-gram now matches DistilBERT (0.80).
  Behavioral AP falls to 0.39 (the fix removes the count leak, as on subtle). The honest llm
  comparison stays the default-injector one in the section above (n-gram 0.27, DistilBERT 0.57);
  a fair llm-with-fix run needs a title pool of a few thousand LLM-written names.

### 4. D4: DistilBERT serving with a per-string score cache

```
python -u -m fakeplays.live --level mixed --bert --title-cache --backends thread process --loads 0.5 1.5 3 \
    --capacity-seconds 5 --fit-cache out/live_bert_fit.pkl --out out/live_bert_cache
```

Same fit as the BERT serving section above (`out/live_bert_fit.pkl`: mixed, seed 0, 420 test
account-months, 103 bots), served on the CPU with one torch thread per worker. Alone on the machine
(`out/loadavg_finish.log`: 1-minute load never above 3.9, i.e. our own four workers). Log
`out/live_bert_cache.log`, runs `out/live_bert_cache/load_runs.csv`, costs `costs.csv`, cache
`title_cache.csv`.

**Single-request cost** (one thread, first 200 test requests):

| Scorer | ms per request |
|---|---|
| cheap (behavioral) | 1.1 |
| full, n-gram title model | 22.2 |
| full, DistilBERT, no cache | 2,180 |
| full, DistilBERT, cache cold (filling over the 200 requests) | 1,492 |
| full, DistilBERT, cache warm (same 200 again) | 6.6 |

**Warm-up.** Scoring every test request once puts 120,857 distinct strings in the cache (507 s); on
that cold stream, 49.6% of string lookups were hits (118,935 hits, 120,857 misses), so half of what a
new account-month plays has already been scored for someone else. The load runs below are warm: the
platform's steady state, where the month's catalog has been seen. The cache travels in
`scorers.pkl` (286 MB), so process children start warm (RSS 341-349 MB each).

**Capacity.** Thread pool 127-132 rps, process pool 362 rps (no cache: 0.64 and 0.62; n-gram: 43 and
132). The warm BERT full scorer is cheaper than the n-gram one (6.6 vs 22 ms: a dict lookup per
string against hashing character n-grams), so the whole detector runs faster with the cache than it
did with n-gram titles.

**Load × policy, 5 runs of 5 s** (loads relative to the thread capacity, 127 rps):

| Backend | Load | Policy | p99 (ms) | Full share | Bot recall | Recall within 1 s |
|---|---|---|---|---|---|---|
| thread | 0.5× | static / bp | 59 / 78 | 1.00 / 1.00 | 0.96 / 0.96 | 0.96 / 0.96 |
| thread | 1.5× | static | 2,107 ± 432 | 1.00 | 0.97 | 0.48 ± 0.11 |
| thread | 1.5× | backpressure | 108 ± 42 | 0.63 | 0.81 | 0.81 ± 0.02 |
| thread | 3× | static | 9,116 ± 376 | 1.00 | 0.96 | 0.10 ± 0.01 |
| thread | 3× | backpressure | 137 ± 58 | 0.23 | 0.63 | 0.63 ± 0.02 |
| process | 0.5× | static / bp | 29 / 30 | 1.00 / 1.00 | 0.96 / 0.96 | 0.96 / 0.96 |
| process | 1.5× | static / bp | 22 / 22 | 1.00 / 1.00 | 0.97 / 0.97 | 0.97 / 0.97 |
| process | 3× | static | 98 ± 50 | 1.00 | 0.96 | 0.96 |
| process | 3× | backpressure | 55 ± 1 | 0.97 | 0.95 | 0.95 |

- **The cache turns BERT serving into the n-gram picture.** Without it, p99 sat in the seconds at
  every load and recall within 1 s was 0.07-0.65. With it, the thread pool behaves as the n-gram
  thread pool did (static collapses past capacity: 0.10 within 1 s at 3×; backpressure keeps p99 near
  100 ms and 0.63), and the process pool serves 3× the thread capacity with every request within
  1 s (0.96 static, 0.95 backpressure).
- **Backpressure trigger sweep at 1.5×** (`trigger_runs.csv`, `pareto.csv`): on threads, recall rises
  with the trigger (10 ms: 0.75, 100 ms: 0.82) as p99 does (49 → 152 ms); on the process pool every
  trigger gives 0.95-0.97 at p99 21-23 ms, and 10 ms and 50 ms are the Pareto settings.
- **What the cache cannot do.** A cold miss still costs a model call: in the cold pass the first 200
  requests averaged 1.5 s. A platform warms the catalog once and pays the model only for new
  uploads, which is also where the campaign titles are; with GPU batching for the miss stream not
  implemented, the warm numbers are the steady state and the cold ones the worst case.

## Co-listening graph signal and published baselines (2026-11-25)

`fakeplays/graph.py` (`python -m fakeplays.graph`), tests in `tests/test_graph.py`. Environment rebuilt
on 2026-11-25 (`uv venv`, Python 3.12, scikit-learn 1.9.1, pandas 3.1.1; `out/real.parquet` rebuilt
from `data/quarters` by `pairs.load_pair(..., "2008-09")`: 1,056,586 plays, 659 users, same as
before). D2 mixed seed 0 reproduces exactly (`out/graph/repro_mixed_s0.txt`).

**What it adds.** A third signal from the month's account x track graph, using every play and no
labels: IDF-weighted cosine similarity to the nearest accounts (`max_sim`, `top5_sim`,
`log_neighbors`) and track listener cohesion (`cohesive_share`, `rare_cohesion`). Gradient-boosted
trees on these give the `graph` score, stacked with D2's out-of-fold behavioral and textual scores
on D2's own campaign-grouped folds (`combined_graph`). Two published, unsupervised baselines:
FRAUDAR (Hooi et al., KDD 2016; greedy peeling, 1/log(listeners + 5) column weights, 15 blocks,
account score = block density) and Isolation Forest (Liu et al., ICDM 2008) on the 11 behavioral
features. A new injection level, `all`, puts two campaigns of each of crude, medium, subtle, llm and
takeover in every month, so nothing in it is built to favor combining signals. `--disjoint-tracks`
is a graph-aware adversary: each campaign's tracks are dealt out so no two of its accounts share one.

**Results, leak fixed (`--spread-tracks`), level `all`, recall at 1% FPR (AP), mean of 3 seeds:**

| Setting | Isolation Forest | FRAUDAR | Behavioral | Behavior + text (D2) | + graph |
|---|---|---|---|---|---|
| Sep–Oct 2008 (`graph_spread.csv`) | 0.000 (0.192) | 0.000 (0.150) | 0.395 (0.679) | 0.454 (0.730) | **0.551 (0.849)** |
| Six month pairs, 2006–09 (`graph_pairs.csv`) | 0.003 (0.201) | 0.000 (0.159) | 0.464 (0.710) | 0.479 (0.761) | **0.557 (0.866)** |
| Graph-aware adversary, Sep–Oct (`graph_adversary.csv`) | 0.014 (0.199) | 0.000 (0.150) | 0.384 (0.659) | 0.434 (0.735) | **0.577 (0.850)** |

- `combined_graph` beats `combined` on `all` in every seed on Sep–Oct, with and without the
  adversary (6/6 on both recall and AP). On the six pairs, AP is higher in 18/18 runs and recall in
  15/18 (2 ties, 1 loss); every pair's mean recall is higher (0.433–0.528 → 0.451–0.671). Dollar
  recall at 1% FPR on the pairs: 0.545 → 0.628.
- Other levels, leak fixed, recall (AP): mixed 0.957 → 0.964 (0.980 → 0.987); llm 0.460 → 0.530
  (0.845 → 0.877); subtle 0.107 → 0.132 (0.527 → 0.681); takeover 0.638 → 0.626 (0.801 → 0.803, no
  gain); crude and medium saturated.
- Why it survives the adversary: subtle and llm bots replay a real user's listening, so each is a
  near-twin of that user. Mean `max_sim` in October (`all`, seed 0): subtle 0.80, llm 0.83, real 0.15,
  takeover 0.12; nearly the same under `--disjoint-tracks` (0.79, 0.82, 0.14). The graph signal
  catches copying, not only a shared fake catalog. Not tested: bots blending several users' histories.
- FRAUDAR: its densest block is always a core of about 370 heavy real listeners (13% bots). With
  the original injector its second block is 40 bots and nothing else; with the leak fixed no block
  is purely bots, so at 1% FPR it catches nothing.
- **Without the leak fix the graph numbers are much higher** (`graph_default.csv`; e.g. subtle
  0.114 → 0.471, takeover 0.336 → 0.951, all 0.463 → 0.794): eight campaign tracks with thousands of
  plays each are trivial for a graph. Only the leak-fixed numbers should be quoted.
- D3 reviewer queue (top-k by score, `*_review.csv`), recall at 40 reviews on `all`: by `combined`
  0.501 vs `combined_graph` 0.570 (Sep–Oct); 0.551 vs 0.612 (six pairs). Equal at 5–20 reviews, where
  both queues are all bots. Mixed: equal (0.431).
- The graph needs the month's whole graph, so it is a batch check before payout, not a D4
  per-request scorer.

## Not in D1 yet

- D3–D4 at full scale and with lighter bots.
- The full-scale D1 table has not been re-run with lighter bots; `fakeplays.pairs` has no
  `--spread-tracks` flag.
- D2 with `--spread-tracks` and DistilBERT: `mixed` and `llm` only (no `subtle`), and the llm text
  result is confounded by the version-tag reuse (section 3 above); a fair test needs a title pool
  of a few thousand LLM-written names.
- DistilBERT serving: GPU batching for the cache-miss stream.
