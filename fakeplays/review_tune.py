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


def pick(table):
    """Best feasible row: recall, then stream recall, then closest to the defaults."""
    t = table[table["feasible"]].copy()
    if t.empty:
        raise ValueError("no grid setting meets the auto-flag precision floor")
    t["distance"] = sum((t[k] - v).abs() for k, v in DEFAULTS.items())
    best = t.sort_values(["recall", "stream_recall", "distance"], ascending=[False, False, True],
                         kind="stable").iloc[0]
    return {"hi": float(best["hi"]), "lo": float(best["lo"]), "weight": float(best["weight"])}


def evaluate(test, calibration, budgets=BUDGETS, grid=GRID):
    """Tune on ``calibration``, then score baseline, untuned and tuned policies on ``test``."""
    overlap = set(zip(test["user_id"], test["month"])) & set(zip(calibration["user_id"], calibration["month"]))
    if overlap or set(test["user_id"]) & set(calibration["user_id"]):
        raise ValueError("calibration and test frames share accounts or users")
    cal_budgets = scale_budgets(budgets, len(calibration), len(test))
    table = grid_search(calibration, cal_budgets, grid)
    params = pick(table)
    policies = {"top_combined": top_combined, "joint_uncertainty": joint_uncertainty,
                "joint_uncertainty_auto": joint_uncertainty_auto,
                "joint_tuned": tuned_policy(**params)}
    rows = [{"policy": name, "budget": b, **simulate(test, pol, b)}
            for name, pol in policies.items() for b in budgets]
    return pd.DataFrame(rows), params, table, cal_budgets


def main(argv=None):
    from .detector import inject_monthly
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--real", default="out/real.parquet")
    p.add_argument("--scores", default="out/scores_mixed_seed{seed}.parquet",
                   help="D2 October test scores per seed ({seed} is filled in)")
    p.add_argument("--level", default="mixed")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--out", default="out/review_tune")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    real = pd.read_parquet(args.real)
    results, grids, chosen = [], [], []
    pd.set_option("display.width", 200)
    for seed in range(args.seeds):
        t0 = time.time()
        labeled = inject_monthly(real, args.level, seed=seed)
        cal = calibration_scores(labeled, seed)
        test = pd.read_parquet(args.scores.format(seed=seed))
        if sorted(test["user_id"].unique()) != cal.attrs["test_users"]:
            raise ValueError(f"seed {seed}: score file's users are not this seed's test split")
        res, params, table, cal_budgets = evaluate(test, cal)
        results.append(res.assign(seed=seed))
        grids.append(table.assign(seed=seed))
        chosen.append({"seed": seed, **params, "calibration_accounts": len(cal),
                       "calibration_bots": int(cal["label"].sum()), "test_accounts": len(test),
                       "test_bots": int(test["label"].sum()),
                       "calibration_budgets": " ".join(map(str, cal_budgets))})
        print(f"\n== {args.level}, seed {seed}: {len(cal)} calibration account-months "
              f"({int(cal['label'].sum())} bots), {len(test)} test ({int(test['label'].sum())} bots); "
              f"calibration budgets {cal_budgets}; chosen {params}; {time.time() - t0:.0f}s")
        print(res[["policy", "budget", "reviewed", "auto_flagged", "bots_caught", "false_actions",
                   "recall", "stream_recall"]].round(3).to_string(index=False))
    results, grids, chosen = pd.concat(results), pd.concat(grids), pd.DataFrame(chosen)
    results.to_csv(out / "test_results.csv", index=False)
    grids.to_csv(out / "grid.csv", index=False)
    chosen.to_csv(out / "chosen.csv", index=False)
    print("\n== chosen settings")
    print(chosen.to_string(index=False))
    print(f"\n== mean over {args.seeds} seeds, October test: bot recall / stream recall "
          "(false actions summed)")
    g = results.groupby(["policy", "budget"], sort=False)
    summary = g[["recall", "stream_recall", "auto_flagged"]].mean().round(3).join(
        g[["false_actions", "auto_false_actions"]].sum())
    print(summary.to_string())


if __name__ == "__main__":
    main()
