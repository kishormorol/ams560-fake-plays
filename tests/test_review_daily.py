import numpy as np
import pandas as pd
import pytest

from fakeplays.review_daily import simulate_daily, sweep_daily


def top(df, b):  # same contract as fakeplays.review.top_combined
    return list(df["p_combined"].sort_values(ascending=False, kind="stable").index[:b]), []


def auto_top(df, b):  # auto-flags p >= .9 outside the budget, reviews the rest by score
    hi = df.index[df["p_combined"] >= 0.9]
    rest = df.drop(hi)
    return list(rest["p_combined"].sort_values(ascending=False, kind="stable").index[:b]), list(hi)


@pytest.fixture
def scored():
    rng = np.random.default_rng(0)
    label = rng.random(300) < 0.2
    p = (0.3 + 0.5 * label + rng.normal(0, 0.15, 300)).clip(0, 1)
    return pd.DataFrame({"label": label, "fake_streams": np.where(label, rng.integers(100, 900, 300), 0),
                         "p_combined": p, "arrival_day": rng.integers(0, 30, 300)})


def test_capacity_binds_and_no_one_is_reviewed_twice(scored):
    out = simulate_daily(scored, top, per_day=2)
    assert out["reviewed"] <= 60 and out["reviewed"] + out["backlog_end"] == len(scored)
    assert out["auto_flagged"] == 0


def test_more_capacity_never_lowers_recall_and_cuts_backlog(scored):
    rows = sweep_daily(scored, {"top": top}, per_days=(1, 2, 4, 20)).set_index("per_day")
    assert rows["recall"].is_monotonic_increasing and rows["backlog_end"].is_monotonic_decreasing
    assert rows.loc[20, "recall"] == 1.0 and rows.loc[20, "review_false_actions"] == 0


def test_auto_flags_do_not_use_review_slots_and_are_counted(scored):
    out = simulate_daily(scored, auto_top, per_day=1)
    assert out["auto_flagged"] > 0 and out["reviewed"] <= 30
    assert out["auto_false_actions"] == int(out["auto_false_actions"])


def test_imperfect_reviewer_misflags_real_accounts(scored):
    out = simulate_daily(scored, top, per_day=20, reviewer_accuracy=0.7, seed=1)
    assert out["review_false_actions"] > 0 and out["recall"] < 1


def test_deterministic_and_zero_capacity(scored):
    assert simulate_daily(scored, top, 3, seed=2) == simulate_daily(scored, top, 3, seed=2)
    z = simulate_daily(scored, top, 0)
    assert z["reviewed"] == 0 and z["recall"] == 0 and z["backlog_end"] == len(scored)


def test_real_policies_on_real_d2_scores(real):
    """End to end on the conftest stand-in slice: injector -> D2 scores -> context -> daily sweep."""
    from fakeplays.detector import inject_monthly, score_accounts
    from fakeplays.review import default_policies
    from fakeplays.review_daily import compare_daily, with_daily_context
    two = pd.concat([real, real.assign(ts=real["ts"] + pd.Timedelta(days=31))], ignore_index=True)
    labeled = inject_monthly(two, "mixed", n_campaigns=4, streams_per_campaign=200, seed=0)
    scored = with_daily_context(score_accounts(labeled, seed=0, split_at="2008-02-01"), labeled)
    assert scored["arrival_day"].between(0, 30).all() and (scored["plays"] > 0).all()
    assert set(default_policies(scored)) == {"top_combined", "joint_uncertainty",
                                             "joint_uncertainty_auto", "top_expected_value"}
    out = compare_daily(scored, per_days=(1, 3, 30))
    assert len(out) == 4 * 3 and out["recall"].between(0, 1).all()
    assert (out["reviewed"] <= out["per_day"] * 31).all()
    unlimited = out[out["per_day"] == 30]
    assert (unlimited["backlog_end"] == 0).all()


def test_main_writes_tables(real, tmp_path):
    from fakeplays.review_daily import main
    two = pd.concat([real, real.assign(ts=real["ts"] + pd.Timedelta(days=31))], ignore_index=True)
    two.to_parquet(tmp_path / "real.parquet")
    main(["--real", str(tmp_path / "real.parquet"), "--seeds", "1", "--per-day", "1", "3",
          "--split-at", "2008-02-01", "--out", str(tmp_path / "o")])
    res = pd.read_csv(tmp_path / "o" / "daily_results.csv")
    assert set(res["per_day"]) == {1, 3} and (tmp_path / "o" / "daily_summary.csv").exists()
