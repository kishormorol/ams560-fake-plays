import numpy as np
import pandas as pd
import pytest

from fakeplays.detector import inject_monthly, split
from fakeplays.review_tune import (BUDGETS, DEFAULTS, calibration_scores, evaluate, grid_search, main,
                                   pick, pooled_evaluation, pooled_thresholds, run_seed, scale_budgets,
                                   summarize, tuned_policy)


def frame(pb, pt, label, prefix="u", seed=0):
    rng = np.random.default_rng(seed)
    pb, pt, label = np.asarray(pb, float), np.asarray(pt, float), np.asarray(label, bool)
    return pd.DataFrame({"user_id": [f"{prefix}{i}" for i in range(len(label))], "month": "2008-10",
                         "label": label, "fake_streams": np.where(label, rng.integers(100, 1000, len(label)), 0),
                         "p_behavioral": pb, "p_textual": pt, "p_combined": (pb + pt) / 2})


def confident(prefix, seed, n_bot=30, n_real=150):
    """Bots where both scorers are fairly sure (0.65-0.99); a few real accounts score 0.55-0.65
    on both, so auto-flagging below 0.65 starts acting on real users."""
    rng = np.random.default_rng(seed)
    pb = np.r_[rng.uniform(0.65, 0.99, n_bot), rng.uniform(0.55, 0.65, 5), rng.uniform(0, 0.5, n_real)]
    pt = np.r_[rng.uniform(0.65, 0.99, n_bot), rng.uniform(0.55, 0.65, 5), rng.uniform(0, 0.5, n_real)]
    return frame(pb, pt, np.r_[np.ones(n_bot), np.zeros(5 + n_real)], prefix, seed)


def test_scale_budgets_keeps_the_share():
    assert scale_budgets([5, 10, 20, 40], 537, 420) == [6, 13, 26, 51]
    assert scale_budgets([1], 10, 1000) == [1]


def test_pick_respects_auto_flag_precision_floor():
    table = grid_search(confident("c", 1), [5, 10])
    best = pick(table)
    # Below 0.65 auto-flag also acts on the real accounts at 0.55-0.65: infeasible. 0.65 and 0.7
    # both reach recall 1 (0.7 auto-flags 25 bots, the budget catches the rest); ties go to the
    # setting closer to the defaults.
    assert not table.loc[table["hi"] < 0.65, "feasible"].any()
    assert table.loc[table["hi"] >= 0.65, "feasible"].all()
    assert best["hi"] == 0.7


def test_pick_prefers_defaults_on_ties():
    flat = pd.DataFrame({"hi": [0.5, 0.9], "lo": [0.1, 0.1], "weight": [0.5, 0.5], "recall": [0.4, 0.4],
                         "stream_recall": [0.5, 0.5], "feasible": [True, True]})
    assert pick(flat) == DEFAULTS
    with pytest.raises(ValueError):
        pick(flat.assign(feasible=False))


def test_tuned_policy_respects_budget_and_auto_flags():
    scored = confident("t", 2)
    reviewed, auto = tuned_policy(0.65, 0.1, 0.5)(scored, 10)
    assert len(reviewed) == 10 and len(auto) == 30 and not set(reviewed) & set(auto)


def test_evaluate_tunes_on_calibration_only():
    cal, test = confident("cal", 3), confident("test", 4)
    res, params, table, budgets = evaluate(test, cal, budgets=(5, 10))
    assert set(res["policy"]) == {"top_combined", "joint_uncertainty", "joint_uncertainty_auto",
                                  "joint_tuned"}
    assert len(res) == 8 and (res["reviewed"] <= res["budget"]).all()
    # Scrambling the test labels changes the scores of every policy but never the chosen setting.
    rng = np.random.default_rng(0)
    scrambled = test.assign(label=rng.permutation(test["label"].to_numpy()))
    assert evaluate(scrambled, cal, budgets=(5, 10))[1] == params
    with pytest.raises(ValueError):
        evaluate(cal, cal)


def test_calibration_scores_are_out_of_fold_training_accounts(real):
    two_months = pd.concat([real, real.assign(ts=real["ts"] + pd.Timedelta(days=31))], ignore_index=True)
    labeled = inject_monthly(two_months, "mixed", n_campaigns=4, streams_per_campaign=200, seed=0)
    cal = calibration_scores(labeled, seed=0, split_at="2008-02-01")
    acc = split(labeled, 0, "2008-02-01")
    train = acc[acc["part"] == "train"]
    assert len(cal) == len(train) and (cal["month"] < "2008-02").all()
    assert not set(cal["user_id"]) & set(cal.attrs["test_users"])
    for col in ["p_behavioral", "p_textual", "p_combined"]:
        assert cal[col].between(0, 1).all()
    assert cal["label"].any() and not cal["label"].all()


def test_run_seed_fits_test_scores_on_the_same_split(real):
    two_months = pd.concat([real, real.assign(ts=real["ts"] + pd.Timedelta(days=31))], ignore_index=True)
    labeled = inject_monthly(two_months, "mixed", n_campaigns=4, streams_per_campaign=200, seed=0)
    res, params, table, info, test = run_seed(labeled, 0, "2008-02-01")
    assert (test["month"] == "2008-02").all() and info["test_accounts"] == len(test)
    assert set(params) == {"hi", "lo", "weight"} and len(res) == 16
    with pytest.raises(ValueError):  # another seed's test users do not match this split
        run_seed(labeled, 0, "2008-02-01", test=test.iloc[1:])
    s = summarize(res.assign(seed=0))
    assert list(s.columns) == ["recall", "stream_recall", "auto_flagged", "false_actions",
                               "auto_false_actions"]


def test_main_on_month_pairs_writes_scores_and_summaries(parts, tmp_path):
    main(["--parts", str(parts), "--pairs", "2008-01", "--seeds", "1", "--out", str(tmp_path)])
    res = pd.read_csv(tmp_path / "test_results.csv")
    assert set(res["pair"]) == {"2008-01"} and set(res["seed"]) == {0}
    assert (tmp_path / "scores_2008-01_seed0.parquet").exists()
    assert (tmp_path / "summary.csv").exists() and (tmp_path / "chosen.csv").exists()


def test_pick_margin_and_precision_floor():
    table = grid_search(confident("m", 5), [5, 10])
    base = pick(table)
    assert pick(table, hi_margin=0.1)["hi"] == pytest.approx(base["hi"] + 0.1)
    assert pick(table, hi_margin=1.0)["hi"] == 1.0
    with pytest.raises(ValueError):
        pick(table, hi_margin=-0.1)
    # A floor of 1.0 admits only settings with no false auto-flag on the calibration frame.
    strict = grid_search(confident("m", 5), [5, 10], min_auto_precision=1.0)
    assert (strict.loc[strict["feasible"], "auto_false_actions"] == 0).all()
    assert strict["feasible"].sum() <= table["feasible"].sum()
    res, params, _, _ = evaluate(confident("t", 6), confident("c", 7), budgets=(5,), hi_margin=0.1)
    assert params["hi"] >= 0.75  # 0.65 is the lowest feasible threshold in this frame


def test_pooled_thresholds_leave_one_pair_out():
    chosen = pd.DataFrame({"pair": ["a", "a", "b", "c"], "seed": [0, 1, 0, 0],
                           "hi": [0.3, 0.5, 0.9, 0.4]})
    assert pooled_thresholds(chosen, "max").tolist() == [0.9, 0.9, 0.5, 0.9]
    assert pooled_thresholds(chosen, "median").tolist() == [0.65, 0.65, 0.4, 0.5]
    with pytest.raises(ValueError):
        pooled_thresholds(chosen[chosen["pair"] == "a"])


def test_pooled_evaluation_reads_saved_scores(tmp_path):
    chosen = []
    for k, pair in enumerate(["2007-04", "2007-10"]):
        confident(pair, 10 + k).to_parquet(tmp_path / f"scores_{pair}_seed0.parquet")
        chosen.append({"pair": pair, "seed": 0, "hi": 0.65 + 0.2 * k, "lo": 0.1, "weight": 0.5})
    pd.DataFrame(chosen).to_csv(tmp_path / "chosen.csv", index=False)
    results, summary = pooled_evaluation(tmp_path)
    assert set(results["policy"]) == {"pooled_max", "pooled_median"}
    assert len(results) == 2 * 2 * len(BUDGETS)
    # Each pair gets the other pair's threshold, not its own.
    assert np.allclose(results.loc[results["pair"] == "2007-04", "hi"], 0.85)
    assert np.allclose(results.loc[results["pair"] == "2007-10", "hi"], 0.65)
    assert (tmp_path / "pooled_summary.csv").exists()
    assert "pooled_max" in pd.read_csv(tmp_path / "chosen.csv").columns
    assert list(summary.index.names) == ["policy", "budget"]
