import numpy as np
import pandas as pd
import pytest

from fakeplays.detector import (BEHAVIOR_FEATURES, behavior_features, evaluate, inject_monthly,
                                score_accounts, split)

SPLIT_AT = "2008-02-01"


@pytest.fixture(scope="module")
def two_months(real):
    """The two-week ``real`` fixture plus the same listening a month later (Jan and Feb 2008)."""
    return pd.concat([real, real.assign(ts=real["ts"] + pd.Timedelta(days=31))], ignore_index=True)


@pytest.fixture(scope="module")
def crude(two_months):
    return inject_monthly(two_months, "crude", n_campaigns=4, streams_per_campaign=200, seed=0)


def test_monthly_injection_gives_each_month_its_own_campaigns(crude):
    bots = crude[crude["is_injected"]]
    month = bots["ts"].dt.strftime("%Y-%m")
    assert set(month) == {"2008-01", "2008-02"}
    # No bot account or campaign spans both months.
    assert (bots.groupby("user_id")["ts"].agg(lambda t: t.dt.month.nunique()) == 1).all()
    assert (bots.groupby("campaign_id")["ts"].agg(lambda t: t.dt.month.nunique()) == 1).all()


def test_split_is_chronological_and_user_disjoint(crude):
    acc = split(crude, seed=0, split_at=SPLIT_AT)
    train, test = acc[acc["part"] == "train"], acc[acc["part"] == "test"]
    assert (train["month"] == "2008-01").all()
    assert (test["month"] == "2008-02").all()
    assert not set(train["user_id"]) & set(test["user_id"])
    assert train["label"].any() and test["label"].any()


def test_behavior_features_ignore_ids(crude):
    X = behavior_features(crude)
    assert list(X.columns) == BEHAVIOR_FEATURES
    assert not any("id" in c.split("_") for c in X.columns)
    assert not X.isna().any().any()
    # Blank the catalog ids and rename every account: the features must not move.
    codes = {u: f"acct{k}" for k, u in enumerate(np.random.default_rng(0).permutation(
        crude["user_id"].unique()))}
    blind = crude.assign(artist_id=None, track_id=None, user_id=crude["user_id"].map(codes))
    Xb = behavior_features(blind).rename(index={v: k for k, v in codes.items()}, level=0)
    pd.testing.assert_frame_equal(X.sort_index(), Xb.sort_index())


def test_score_accounts_interface(crude):
    scored = score_accounts(crude, seed=0, split_at=SPLIT_AT)
    assert list(scored.columns) == ["user_id", "month", "label", "fake_streams", "p_behavioral",
                                    "p_textual", "p_combined"]
    p = scored[["p_behavioral", "p_textual", "p_combined"]]
    assert not p.isna().any().any()
    assert ((p >= 0) & (p <= 1)).all().all()
    assert (scored.loc[~scored["label"], "fake_streams"] == 0).all()
    assert (scored.loc[scored["label"], "fake_streams"] > 0).all()


def test_combined_beats_chance_on_crude(crude):
    table = evaluate(crude, seed=0, split_at=SPLIT_AT).set_index("scorer")
    base_rate = table.loc["combined", "test_bots"] / table.loc["combined", "test_accounts"]
    assert table.loc["combined", "average_precision"] > max(0.9, 2 * base_rate)
    assert table.loc["combined", "roc_auc"] > 0.9
    assert {"textual_char_only", "combined_no_stylometric"} <= set(table.index)


def test_one_class_test_period_is_rejected(two_months):
    # Injecting once into both months puts every crude campaign in January only.
    from fakeplays.inject import inject
    jan_only = inject(two_months[two_months["ts"] < SPLIT_AT], "crude", 3, 200, seed=0)
    labeled = pd.concat([jan_only, two_months[two_months["ts"] >= SPLIT_AT].assign(
        is_injected=False, campaign_id=None, campaign_track=False, level=None)])
    with pytest.raises(ValueError):
        split(labeled, split_at=SPLIT_AT)


def test_bert_variant_adds_rows(two_months):
    pytest.importorskip("torch")
    labeled = inject_monthly(two_months, "crude", n_campaigns=3, streams_per_campaign=150, seed=1)
    table = evaluate(labeled, seed=0, split_at=SPLIT_AT, bert=True).set_index("scorer")
    assert {"textual_bert", "combined_bert"} <= set(table.index)
    assert table.loc["textual_bert", "ablation"]
    assert table.loc["textual_bert", "average_precision"] > table["test_bots"].iloc[0] / table["test_accounts"].iloc[0]
