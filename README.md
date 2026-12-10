# Fake Plays, Real Losses

Detecting bot-inflated music streams that dilute pro-rata royalties. AMS 560 / CSE 542, Fall 2026,
Group 16: Md Kishor Morol, Vrisha Sujal Khandwala, Neha Waghchoure, Sakshi Upadhyay, Taseen
Mubassira.

The project has four parts:

- **D1, benchmark:** injects labelled bot campaigns into real Last.fm listening and prices each one
  in dollars of royalty dilution.
- **D2, detector:** behavioral, title-text and co-listening-graph scores per account-month.
- **D3, review policy:** spends a fixed reviewer budget.
- **D4, serving benchmark:** backpressure, with a reviewer queue in the loop.

The final report explains the results. This file explains how the code works and how to
reproduce every table.

Full results log (every run, with dates and outputs): [RESULTS.md](RESULTS.md). Data card:
[BENCHMARK.md](BENCHMARK.md).

---

## 1. Repository and frozen version

- **Repository:** https://github.com/kishormorol/ams560-fake-plays
- **Frozen version for the final report:** the git tag `final-report`. The report gives its commit
  hash; `git rev-parse final-report` prints the same hash. Check out exactly this version with:

  ```
  git clone https://github.com/kishormorol/ams560-fake-plays
  cd ams560-fake-plays
  git checkout final-report
  ```

- **What is in the repo:** the package `fakeplays/`, tests in `tests/`, scripts in `scripts/`, the
  data card and this README.
- **What is not:** the Last.fm-1K data and anything derived from it (slices, injected plays,
  scores). The dataset is licensed for non-commercial research only, so you download it yourself
  (section 4). All outputs go to `out/`, which git ignores.

## 2. Architecture and execution path

One Python package. Each stage is a module with a command-line entry point:
`python -m fakeplays.<module>`.

```
Last.fm-1K TSV (19.15M plays)
  └─ data.py / full.py ........ load a time window / split the whole file into quarters (parquet)
      └─ inject.py ............ add labelled bot campaigns: crude, medium, subtle, mixed, llm, takeover
          ├─ dilution.py ...... dollars each campaign diverts under pro-rata payout       } D1
          ├─ discriminator.py . can injected plays be told from real ones? (validity)     } (run.py)
          └─ detector.py ...... D2: behavioral + text (+ bert.py) scores, stacked, per account-month
              ├─ pairs.py ............ D2 on train/test month pairs across 2006–2009
              ├─ graph.py ............ D2: co-listening graph signal, FRAUDAR and Isolation Forest baselines
              ├─ d2_similarity.py .... D2 extension: account-similarity features
              ├─ review.py / review_tune.py / review_daily.py ... D3: who reviewers look at
              └─ serving.py / live.py / d4final.py .............. D4: serving under load + reviewer queue
```

| Module | What it does |
|---|---|
| `data.py` | `load_events`: scans the 19M-row TSV in chunks for a time window; drops and counts malformed rows. |
| `inject.py` | `inject`: six fraud levels, fake titles, the `--spread-tracks` leak fix and `--share-quantile` lighter bots. |
| `dilution.py` | `D = P·f / (S + c + f)` per campaign, checked against the fake artist's direct payout. |
| `discriminator.py` | Play-level classifier, split by user: is a level too easy to spot? |
| `run.py` | D1 end to end on one slice; writes `out/real.parquet` (the slice the other stages read). |
| `full.py` | One chunked pass that writes per-quarter parquet parts (`data/quarters/`), then D1 per quarter. |
| `detector.py` | D2: `inject_monthly` → `split` → `behavior_features` + `account_text_scores` → `_score` → `metrics`. |
| `bert.py` | DistilBERT title model (`--bert`), with a per-string score cache for serving. |
| `pairs.py` | D2 on month pairs, reading only two quarters at a time. |
| `graph.py` | Co-listening features, FRAUDAR, Isolation Forest, the `all` level, the `--disjoint-tracks` adversary. |
| `d2_similarity.py` | Max Jaccard, containment and top-artist-share gap to the most similar account. |
| `review.py`, `review_tune.py` | D3 policies at a review budget; thresholds tuned on held-out September scores. |
| `review_daily.py` | D3 daily-capacity review simulator (1, 2, 4 reviews/day over 30 days). |
| `serving.py`, `live.py` | D4: open-loop load generator, thread and process pools, backpressure, deadline recall. |
| `d4final.py` | D4 final: steady sweep, trigger sweep, 4× spike with a reviewer queue, Pareto table, recall bound. |

**Execution path of the main D2 run**
(`python -m fakeplays.detector --levels mixed --seeds 3`):

1. `main` reads `out/real.parquet`.
2. For each level and seed, `inject_monthly` adds new campaigns to September and October
   separately, and renames bot and catalog ids per month.
3. `_accounts` makes one row per account-month, with its label and its count of fake streams.
4. `split` puts September in training and half of October's users in the test set.
5. `behavior_features` computes 11 timing and play-count features.
6. The title model is fit on campaign vs real strings from training months only, then aggregated
   per account.
7. `_score` builds campaign-grouped folds, makes out-of-fold behavioral and text scores, fits a
   logistic-regression stacker on them, and scores October.
8. `metrics` sets each scorer's threshold at 1% false-positive rate and reports AP, ROC-AUC,
   recall and dollar recall.
9. `--csv` writes one row per level, seed and scorer.

`graph.py`, `pairs.py` and `review_tune.py` call the same `_score`, so every experiment uses the
same protocol. Ids are never used as features, because bot ids carry their label.

## 3. Environment and dependencies

- **Python 3.12.** The runs used 3.12.9.
- **Packages:** numpy, pandas, pyarrow, scikit-learn, scipy (installed with scikit-learn), pytest,
  cloudpickle.
- **Optional:** torch and transformers, only for the DistilBERT variant (`--bert`). They use
  Apple's MPS GPU when present.
- **Versions used for the reported runs:** numpy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1,
  torch 2.14.1, transformers 5.21.0. The graph runs used pandas 3.1.1.
- **Hardware:** Apple-silicon Macs.
  - D1 and early D2–D4: M1, 8 GB.
  - D2 reproduction: 24 GB.
  - D4 final: M4, 16 GB.
  - 8 GB is enough for everything except four parallel DistilBERT runs.

```
python3.12 -m venv .venv
.venv/bin/pip install numpy pandas pyarrow scikit-learn pytest cloudpickle
.venv/bin/pip install torch transformers        # only for --bert
.venv/bin/python -m pytest                      # should pass; BERT tests skip without torch
```

**Data:** Last.fm-1K (Celma, 2010), file `userid-timestamp-artid-artname-traid-traname.tsv`,
MD5 `64747b21563e3d2aa95751e0ddc46b68`. Get it from the official MTG-UPF page or a mirror with the
same MD5 (ours: Kaggle `japarra27/lastfm-dataset`). Put it in `data/lastfm-1k/`.

## 4. Reproduction procedure

Run everything from the repo root with `.venv/bin/python`. Every run is seeded, so the same data,
seed and package versions give the same tables. The exception is DistilBERT on MPS, which can
shift slightly between runs.

**Step 1, data.** Cut the dev slice once (Sep–Oct 2008: 1,056,586 plays, 659 users):

```
python -m fakeplays.run --tsv data/lastfm-1k/userid-timestamp-artid-artname-traid-traname.tsv \
    --start 2008-09-01 --end 2008-11-01 --out out/
python -m fakeplays.full --tsv data/lastfm-1k/userid-timestamp-artid-artname-traid-traname.tsv \
    --parts data/quarters --out out/full      # quarter parts, needed for month pairs (~1 GB)
```

**Step 2, one command per report table:**

| Report table | Command | Output | Time |
|---|---|---|---|
| 2 (D1 validity) | `scripts/reproduce_d1.sh` | `out/reproduce_d1/d1_table.csv` | ~14 min (M1) |
| 3 (D2 main) | `python -m fakeplays.detector --levels mixed llm subtle --seeds 3 --csv out/vrisha_d2.csv` | csv + printed means | minutes |
| 3 (leak fixed) | same with `--spread-tracks` | | |
| 3 (39 month pairs) | `python -m fakeplays.pairs --pairs <every month 2006-01..2009-03> --levels mixed --seeds 3 --out out/vrisha_pairs_all` | `pairs_summary.csv` | ~30 s per seed and pair |
| 4 (ablation) | `python -m fakeplays.detector --levels mixed llm --seeds 3 --bert --csv out/vrisha_d2_bert.csv` | csv | ~57 min (MPS) |
| 5 (graph) | `python -m fakeplays.graph --levels all --seeds 3 --spread-tracks --csv out/graph/graph_spread.csv`; add `--disjoint-tracks` for the adversary, or `--pairs ...` for month pairs | `out/graph/*.csv` | |
| 6 (similarity) | `python -m fakeplays.d2_similarity --levels subtle llm mixed --seeds 3 --csv out/vrisha_d2_sim.csv` (add `--share-quantile 0.9` for lighter bots) | csv | |
| 7 (D3 budget) | `python -m fakeplays.review_tune --fit --level mixed --seeds 3`; month pairs: `--pairs 2006-04 2006-10 2007-04 2007-10 2008-04 2009-01 --out out/review_pairs`; pooled threshold: `--pooled-only out/review_pairs` | `out/review_tune/`, `out/review_pairs/` | |
| D3 daily simulator | `scripts/run_d3_daily.sh` | `out/review_daily/` | |
| 8 (D4) | `python -m fakeplays.d4final --out out/d4final`, then `python scripts/d4_plots.py out/d4final` | `out/d4final/`, `out/figures/` | ~55 min (M4) |

To build the 39 training months in zsh or bash:

```
MONTHS=($(.venv/bin/python -c "import pandas as pd; print(' '.join(str(p) for p in pd.period_range('2006-01','2009-03',freq='M')))"))
.venv/bin/python -u -m fakeplays.pairs --pairs "${MONTHS[@]}" --levels mixed --seeds 3 --out out/vrisha_pairs_all
```

Run D4 alone on the machine. Its latencies depend on load, and absolute numbers differ between
machines, so compare ratios and trends.

## 5. Verification and ownership

**How to check a reproduction:**

1. `python -m pytest` passes (135 tests). The DistilBERT tests skip without torch.
2. `scripts/reproduce_d1.sh` stops if the data's MD5 differs.
3. Key numbers to compare against (recall at 1% FPR, mean of 3 seeds):

| Check | Expected |
|---|---|
| D1 discriminator AP, subtle (default injector) | 0.299 |
| D2 mixed: behavioral / text / combined | 0.544 / 0.459 / 0.916 |
| D2 mixed, 39 month pairs, combined | 0.917 (range 0.737–0.982) |
| Graph, level `all`, leak fixed: behavior+text → +graph | 0.454 → 0.551 |
| D3 recall at 40 reviews: `top_combined` → tuned | 0.432 → 0.692 |
| D4 4× spike, process pool: actioned recall static → priority queue | 0.357 → 0.577 |

`RESULTS.md` records every run with its command, log and output file. Runs that shared the
machine with other jobs are marked there.

**Ownership:**

| Part | Owner | Files |
|---|---|---|
| D1 benchmark, data card, leak fix, graph signal | Md Kishor Morol | `data.py`, `inject.py`, `dilution.py`, `discriminator.py`, `run.py`, `full.py`, `graph.py`, `BENCHMARK.md`, `scripts/reproduce_d1.sh` |
| D2 reproduction, ablations, month pairs, similarity extension | Vrisha Sujal Khandwala | `d2_similarity.py`, `tests/test_d2_similarity.py`; runs of `detector.py`, `bert.py`, `pairs.py` |
| Draft of the D2 report section | Neha Waghchoure | |
| D3 daily review simulator | Sakshi Upadhyay | `review_daily.py`, `tests/test_review_daily.py`, `scripts/run_d3_daily.sh` |
| D4 final serving benchmark: reviewer queue in the serving loop, 4× spike, reviewer-aware backpressure and priority queue, actioned recall, 3-axis Pareto, recall bound (260 runs), tests and figures | Taseen Mubassira | `d4final.py`, `serving.py` (ReviewQueue), `tests/test_review_queue.py`, `tests/test_d4final.py`, `scripts/d4_plots.py` |
| Presentation slides | Md Kishor Morol, Vrisha Sujal Khandwala | |
| Final report | Vrisha Sujal Khandwala | |

**License:** code to be released under a permissive license (to be confirmed by the group).
Last.fm-1K © Òscar Celma, non-commercial research use only; not redistributed.
