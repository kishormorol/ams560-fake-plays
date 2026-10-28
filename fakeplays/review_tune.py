"""D3: tune the joint policy's thresholds on held-out training scores, then test on October.

``review.joint_uncertainty`` has three knobs: the auto-flag threshold ``hi`` (both scorers at or
above it: actioned without review), the auto-clear threshold ``lo`` (both at or below it: back of
the queue) and the disagreement ``weight``. Their defaults (0.9 / 0.1 / 0.5) were fixed by hand.
Here they are picked on a calibration frame that never touches the test month or the test users.

**Calibration frame.** D2 trains on September account-months of users outside the test half and
stacks out-of-fold scores (campaign-grouped folds). ``calibration_scores`` rebuilds exactly those
out-of-fold scores: behavioral and textual from models fit on the other folds, and the combined
score from a stacker that is itself fit out of fold. Every calibration account is scored by models
that never saw it, as test accounts are, but the models are fit on 4/5 of September rather than all
of it, so the score distributions differ somewhat from October's.

**Budgets.** Calibration and test frames differ in size, so a test budget ``b`` is tuned at the
same share of accounts: ``round(b * n_calibration / n_test)``.

**Objective.** Mean bot recall over the budgets (ties: mean fake-stream recall, then the setting
closest to the defaults), subject to auto-flag precision at least ``MIN_AUTO_PRECISION`` on the
calibration frame: an auto-flag acts on an account with no human check, so its false positives are
the costly kind.

    python -u -m fakeplays.review_tune --real out/real.parquet --scores out/scores_mixed_seed{seed}.parquet

**Holding the false-action rate across months.** On six month pairs the per-run tuning (precision
floor 0.99 on calibration) let 10 of 349 auto-flags land on real accounts. Two stricter rules:
``--min-auto-precision 1.0`` admits only settings with no false auto-flag on calibration, and
``--hi-margin m`` raises the chosen auto-flag threshold by ``m`` after tuning. ``pooled_evaluation``
then applies a *pooled* threshold to each pair: the max (or median) of the thresholds the other
pairs chose, leave-one-pair-out, so no pair's own calibration sets its threshold. It runs at the end
of a multi-pair run and on a finished output directory with ``--pooled-only DIR``.

**Other data.** ``--fit`` fits D2's test scores in-process (``detector.score_accounts``) instead of
reading them; ``--pairs 2006-10 2007-10 ...`` runs on month pairs (``pairs.inject_pair``, implies
``--fit``); ``--share-quantile 0.9`` and ``--level takeover`` give the lighter-bot and takeover
variants. Results gain a ``pair`` column (the train month; ``2008-09`` for the dev slice).
"""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

from .detector import BEHAVIOR_FEATURES, SPLIT_AT, _logit, _textual, behavior_features, split
from .inject import SHARE_QUANTILE
from .review import (AUTO_CLEAR, AUTO_FLAG, DISAGREE_WEIGHT, joint_uncertainty,
                     joint_uncertainty_auto, simulate, top_combined)

BUDGETS = (5, 10, 20, 40)
MIN_AUTO_PRECISION = 0.99
GRID = {"hi": (0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99),
        "lo": (0.01, 0.05, 0.1),
        "weight": (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)}
DEFAULTS = {"hi": AUTO_FLAG, "lo": AUTO_CLEAR, "weight": DISAGREE_WEIGHT}


def calibration_scores(labeled, seed=0, split_at=SPLIT_AT):
    """Training account-months with out-of-fold behavioral, textual and combined scores.

    Mirrors ``detector._score``: same split, features, campaign-grouped folds and models. The
    stacker is fit out of fold too, so no calibration account's combined score saw its own label.
    """
    acc = split(labeled, seed, split_at)
    key = ["user_id", "month"]
    train = acc[acc["part"] == "train"].join(behavior_features(labeled), on=key).reset_index(drop=True)
    y = train["label"].to_numpy()
    groups = train["campaign_id"].fillna(train["user_id"]).to_numpy()
    folds = list(GroupKFold(n_splits=min(5, len(set(groups[y])))).split(train, y, groups))

    plays = labeled.assign(month=labeled["ts"].dt.strftime("%Y-%m"))
    play_key = plays["user_id"] + "|" + plays["month"]

    def plays_of(accounts):
        return plays[play_key.isin(accounts["user_id"] + "|" + accounts["month"])]

    hgb = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)
    p_beh = cross_val_predict(hgb, train[BEHAVIOR_FEATURES], y, cv=folds, method="predict_proba")[:, 1]
    p_text = np.zeros(len(train))
    for fit_idx, held in folds:
        held_acc = train.loc[held, key]
        s = _textual(plays_of(train.loc[fit_idx]), plays_of(held_acc), "ngram", seed)
        p_text[held] = s.reindex(pd.MultiIndex.from_frame(held_acc)).to_numpy()
    stack = LogisticRegression(class_weight="balanced")
    p_comb = cross_val_predict(stack, np.c_[_logit(p_beh), _logit(p_text)], y, cv=folds,
                               method="predict_proba")[:, 1]
    out = train[["user_id", "month", "label", "fake_streams"]].assign(
        p_behavioral=p_beh, p_textual=p_text, p_combined=p_comb)
    out.attrs["test_users"] = sorted(acc.loc[acc["part"] == "test", "user_id"].unique())
    return out


def tuned_policy(hi, lo, weight):
    """``joint_uncertainty`` with auto-flag on and the given thresholds and weight."""
    def policy(scored, budget):
        return joint_uncertainty(scored, budget, auto_flag=True, hi=hi, lo=lo, weight=weight)
    return policy


def scale_budgets(budgets, n_calibration, n_test):
    """Test budgets mapped to the same share of a calibration frame of another size."""
    return [max(1, round(b * n_calibration / n_test)) for b in budgets]


def grid_search(calibration, budgets, grid=GRID, min_auto_precision=MIN_AUTO_PRECISION):
    """One row per grid setting with mean recall over ``budgets`` on the calibration frame."""
    rows = []
    for hi, lo, w in itertools.product(grid["hi"], grid["lo"], grid["weight"]):
        if lo >= hi:
            continue
        pol = tuned_policy(hi, lo, w)
        res = [simulate(calibration, pol, b) for b in budgets]
        auto = res[0]["auto_flagged"]  # the auto-flag set does not depend on the budget
        auto_fp = res[0]["auto_false_actions"]
        rows.append({"hi": hi, "lo": lo, "weight": w,
                     "recall": float(np.mean([r["recall"] for r in res])),
                     "stream_recall": float(np.mean([r["stream_recall"] for r in res])),
                     "auto_flagged": auto, "auto_false_actions": auto_fp,
                     "auto_precision": (auto - auto_fp) / auto if auto else 1.0})
    table = pd.DataFrame(rows)
    table["feasible"] = table["auto_precision"] >= min_auto_precision
    return table


def pick(table, hi_margin=0.0):
    """Best feasible row: recall, then stream recall, then closest to the defaults.
    ``hi_margin`` is added to the chosen auto-flag threshold afterwards (capped at 1.0): a
    safety margin, since the calibration frame is small and its scores come from 4/5-fit models."""
    if hi_margin < 0:
        raise ValueError("hi_margin must be non-negative")
    t = table[table["feasible"]].copy()
    if t.empty:
        raise ValueError("no grid setting meets the auto-flag precision floor")
    t["distance"] = sum((t[k] - v).abs() for k, v in DEFAULTS.items())
    best = t.sort_values(["recall", "stream_recall", "distance"], ascending=[False, False, True],
                         kind="stable").iloc[0]
    return {"hi": min(round(float(best["hi"]) + hi_margin, 6), 1.0), "lo": float(best["lo"]),
            "weight": float(best["weight"])}


def evaluate(test, calibration, budgets=BUDGETS, grid=GRID, min_auto_precision=MIN_AUTO_PRECISION,
             hi_margin=0.0):
    """Tune on ``calibration``, then score baseline, untuned and tuned policies on ``test``."""
    overlap = set(zip(test["user_id"], test["month"])) & set(zip(calibration["user_id"], calibration["month"]))
    if overlap or set(test["user_id"]) & set(calibration["user_id"]):
        raise ValueError("calibration and test frames share accounts or users")
    cal_budgets = scale_budgets(budgets, len(calibration), len(test))
    table = grid_search(calibration, cal_budgets, grid, min_auto_precision)
    params = pick(table, hi_margin)
    policies = {"top_combined": top_combined, "joint_uncertainty": joint_uncertainty,
                "joint_uncertainty_auto": joint_uncertainty_auto,
                "joint_tuned": tuned_policy(**params)}
    rows = [{"policy": name, "budget": b, **simulate(test, pol, b)}
            for name, pol in policies.items() for b in budgets]
    return pd.DataFrame(rows), params, table, cal_budgets


def run_seed(labeled, seed, split_at=SPLIT_AT, test=None, min_auto_precision=MIN_AUTO_PRECISION,
             hi_margin=0.0):
    """Tune and test on one injected slice: ``evaluate`` plus the calibration frame's size.

    ``test`` is D2's test scores for this seed; without it they are fit here with
    ``detector.score_accounts`` (the same split, so the test users match the calibration's)."""
    from .detector import score_accounts
    cal = calibration_scores(labeled, seed, split_at)
    if test is None:
        test = score_accounts(labeled, seed, split_at)
    if sorted(test["user_id"].unique()) != cal.attrs["test_users"]:
        raise ValueError(f"seed {seed}: score file's users are not this seed's test split")
    res, params, table, cal_budgets = evaluate(test, cal, min_auto_precision=min_auto_precision,
                                               hi_margin=hi_margin)
    info = {"seed": seed, **params, "min_auto_precision": min_auto_precision, "hi_margin": hi_margin,
            "calibration_accounts": len(cal),
            "calibration_bots": int(cal["label"].sum()), "test_accounts": len(test),
            "test_bots": int(test["label"].sum()),
            "calibration_budgets": " ".join(map(str, cal_budgets))}
    return res, params, table, info, test


def summarize(results):
    """Mean over seeds (and pairs) per policy and budget; false actions summed."""
    g = results.groupby(["policy", "budget"], sort=False)
    return g[["recall", "stream_recall", "auto_flagged"]].mean().round(3).join(
        g[["false_actions", "auto_false_actions"]].sum())


POOLED = {"pooled_max": "max", "pooled_median": "median"}


def pooled_thresholds(chosen, agg="max"):
    """Per run, the ``agg`` of the auto-flag thresholds chosen by runs on *other* pairs
    (leave-one-pair-out). ``chosen`` needs ``pair``, ``seed`` and ``hi`` columns."""
    if chosen["pair"].nunique() < 2:
        raise ValueError("pooled thresholds need runs on at least two pairs")
    out = []
    for _, row in chosen.iterrows():
        others = chosen.loc[chosen["pair"] != row["pair"], "hi"]
        out.append(float(others.agg(agg)))
    return pd.Series(out, index=chosen.index, name=f"hi_{agg}")


def pooled_evaluation(out_dir, budgets=BUDGETS, aggs=POOLED):
    """Re-test every run in ``out_dir`` with pooled auto-flag thresholds.

    Reads ``chosen.csv`` and the saved test scores ``scores_<pair>_seed<k>.parquet``. Each run keeps
    its own tuned ``lo`` and ``weight`` (they order the review queue, not the auto-flag set) and
    gets ``hi`` from the other pairs' runs. Writes ``pooled_results.csv`` and ``pooled_summary.csv``
    and returns ``(results, summary)``. Only test labels are read, to score the selection."""
    out_dir = Path(out_dir)
    chosen = pd.read_csv(out_dir / "chosen.csv", dtype={"pair": str})
    rows = []
    for name, agg in aggs.items():
        chosen[name] = pooled_thresholds(chosen, agg)
    for _, run in chosen.iterrows():
        test = pd.read_parquet(out_dir / f"scores_{run['pair']}_seed{int(run['seed'])}.parquet")
        for name in aggs:
            pol = tuned_policy(run[name], run["lo"], run["weight"])
            rows += [{"policy": name, "budget": b, "hi": run[name], "pair": run["pair"],
                      "seed": int(run["seed"]), **simulate(test, pol, b)} for b in budgets]
    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "pooled_results.csv", index=False)
    summary = summarize(results)
    summary.to_csv(out_dir / "pooled_summary.csv")
    chosen.to_csv(out_dir / "chosen.csv", index=False)  # now with the pooled thresholds per run
    return results, summary


def main(argv=None):
    from .detector import inject_monthly
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--real", default="out/real.parquet")
    p.add_argument("--scores", default="out/scores_mixed_seed{seed}.parquet",
                   help="D2 October test scores per seed ({seed} is filled in)")
    p.add_argument("--fit", action="store_true",
                   help="fit D2's test scores here instead of reading --scores (written to --out)")
    p.add_argument("--parts", default="data/quarters", help="per-quarter parts, for --pairs")
    p.add_argument("--pairs", nargs="*", default=[],
                   help="train months of month pairs (fakeplays.pairs) instead of Sep-Oct 2008; implies --fit")
    p.add_argument("--level", default="mixed")
    p.add_argument("--share-quantile", type=float, default=SHARE_QUANTILE,
                   help="0.9 = lighter mimic bots (see inject._mimic_bots)")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--out", default="out/review_tune")
    p.add_argument("--min-auto-precision", type=float, default=MIN_AUTO_PRECISION,
                   help="auto-flag precision floor on the calibration frame (1.0 = no false auto-flag)")
    p.add_argument("--hi-margin", type=float, default=0.0,
                   help="added to the tuned auto-flag threshold (safety margin)")
    p.add_argument("--pooled-only", metavar="DIR",
                   help="skip the runs; evaluate pooled thresholds on this finished output directory")
    args = p.parse_args(argv)
    pd.set_option("display.width", 200)
    if args.pooled_only:
        results, summary = pooled_evaluation(args.pooled_only)
        print(f"== pooled thresholds (leave-one-pair-out) over {len(results) // (len(BUDGETS) * len(POOLED))} "
              "runs: bot recall / stream recall (false actions summed)")
        print(summary.to_string())
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fit_here = args.fit or bool(args.pairs)
    results, grids, chosen = [], [], []

    def slices():
        """(pair label, seed, labeled, split_at) per run; one month pair in memory at a time."""
        if not args.pairs:
            real = pd.read_parquet(args.real)
            for seed in range(args.seeds):
                yield "2008-09", seed, inject_monthly(real, args.level, seed=seed,
                                                      share_quantile=args.share_quantile), SPLIT_AT
            return
        from .pairs import inject_pair, load_pair
        for month in args.pairs:
            real = load_pair(args.parts, month)
            for seed in range(args.seeds):
                yield (month, seed, *inject_pair(real, month, args.level, seed,
                                                 share_quantile=args.share_quantile))
            del real

    for pair, seed, labeled, split_at in slices():
        t0 = time.time()
        test = None if fit_here else pd.read_parquet(args.scores.format(seed=seed))
        res, params, table, info, test = run_seed(labeled, seed, split_at, test,
                                                  args.min_auto_precision, args.hi_margin)
        del labeled
        if fit_here:
            test.to_parquet(out / f"scores_{pair}_seed{seed}.parquet")
        results.append(res.assign(pair=pair, seed=seed))
        grids.append(table.assign(pair=pair, seed=seed))
        chosen.append({"pair": pair, **info})
        pd.concat(results).to_csv(out / "test_results.csv", index=False)  # keep partial results
        print(f"\n== {args.level} (share quantile {args.share_quantile}), train month {pair}, seed {seed}: "
              f"{info['calibration_accounts']} calibration account-months ({info['calibration_bots']} bots), "
              f"{info['test_accounts']} test ({info['test_bots']} bots); calibration budgets "
              f"[{info['calibration_budgets']}]; chosen {params}; {time.time() - t0:.0f}s", flush=True)
        print(res[["policy", "budget", "reviewed", "auto_flagged", "bots_caught", "false_actions",
                   "recall", "stream_recall"]].round(3).to_string(index=False), flush=True)
    results, grids, chosen = pd.concat(results), pd.concat(grids), pd.DataFrame(chosen)
    results.to_csv(out / "test_results.csv", index=False)
    grids.to_csv(out / "grid.csv", index=False)
    chosen.to_csv(out / "chosen.csv", index=False)
    print("\n== chosen settings")
    print(chosen.to_string(index=False))
    if results["pair"].nunique() > 1:
        per_pair = results.groupby(["pair", "policy", "budget"], sort=False)[
            ["recall", "stream_recall", "auto_flagged", "false_actions"]].mean()
        per_pair.to_csv(out / "by_pair.csv")
        print("\n== per pair, mean over seeds\n" + per_pair.round(3).to_string())
    summary = summarize(results)
    summary.to_csv(out / "summary.csv")
    print(f"\n== mean over {len(chosen)} runs ({results['pair'].nunique()} pair(s) x {args.seeds} seeds), "
          "test month: bot recall / stream recall (false actions summed)")
    print(summary.to_string())
    if results["pair"].nunique() > 1 and fit_here:
        _, pooled = pooled_evaluation(out)
        print("\n== pooled auto-flag thresholds (leave-one-pair-out max / median of the other pairs' "
              "choices), same runs")
        print(pooled.to_string())


if __name__ == "__main__":
    main()
