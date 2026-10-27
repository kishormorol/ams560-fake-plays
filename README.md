# Fake Plays, Real Losses — D1 benchmark

AMS 560 / CSE 542, Group 16. D1 is the synthetic royalty-fraud benchmark the other deliverables
build on (owner: Md Kishor Morol). It takes a time slice of real listening data, injects labeled
bot campaigns at three subtlety levels, prices each campaign in dollars of pro-rata dilution, and
checks whether the injections are too easy to spot.

| Module | What it does |
|---|---|
| `fakeplays/data.py` | Loads a time window of Last.fm-1K, dropping (and counting) malformed rows |
| `fakeplays/inject.py` | Adds bot campaigns at `crude` / `medium` / `subtle` / `mixed` / `llm`, plus generated track and artist titles |
| `fakeplays/dilution.py` | Dollars each campaign diverts under pro-rata payout, checked against direct payouts |
| `fakeplays/discriminator.py` | Benchmark-validity test: can a classifier tell injected plays from real ones? |
| `fakeplays/run.py` | Runs all of the above and writes `out/` |
| `fakeplays/detector.py` | D2: behavioral, textual and combined account-month scorers; Sep train, Oct test (`python -m fakeplays.detector --seeds 3`) |
| `fakeplays/review.py` | D3: reviewer-budget policies (`top_combined` baseline vs `joint_uncertainty`) over D2's scores |
| `fakeplays/review_tune.py` | D3: tunes the joint policy's thresholds on out-of-fold September scores, tests on October (`python -m fakeplays.review_tune`) |
| `fakeplays/full.py` | D1 over the whole file, one quarter at a time (`python -m fakeplays.full`) |
| `fakeplays/bert.py` | DistilBERT title model, the transformer textual variant of D2 (`--bert`) |
| `fakeplays/live.py` | D4 with D2's fitted models: latency, recall under load, CIs, trigger sweep (`python -m fakeplays.live`) |
| `fakeplays/serving.py` | D4 (reduced): open-loop load test of a threaded scorer pool with latency backpressure (`python -m fakeplays.serving`) |

## Data

Last.fm-1K (Celma, 2010; 19,150,868 plays, 992 users, up to May 2009), non-commercial use. The
official host `mtg.upf.edu` was unreachable on 2026-10-25, so the file came from the Kaggle mirror
`japarra27/lastfm-dataset`; its MD5 matches the README's `64747b21563e3d2aa95751e0ddc46b68`. It goes in
`data/lastfm-1k/` (git-ignored).

## Run

```
python3.12 -m venv .venv && .venv/bin/pip install numpy pandas pyarrow scikit-learn pytest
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

## Not in D1 yet

- Bots hijacking real accounts. Subtle bots copy a real user's behavior but are new accounts.
- D2–D4 at full scale (D1 runs on the whole file; the detector runs on Sep–Oct 2008).
