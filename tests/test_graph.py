import numpy as np
import pandas as pd
import pytest

from fakeplays.graph import (ALL_LEVELS, GRAPH_FEATURES, GRAPH_SCORERS, colisten_features,
                             fraudar_scores, inject_monthly_all, score_graph, table)
from fakeplays.detector import inject_monthly


@pytest.fixture(scope="module")
def two_months(real):
    return pd.concat([real, real.assign(ts=real["ts"] + pd.Timedelta(days=31))], ignore_index=True)


@pytest.fixture(scope="module")
def crude(two_months):
    return inject_monthly(two_months, "crude", n_campaigns=4, streams_per_campaign=200, seed=0)


def _labels(labeled):
    m = labeled.assign(month=labeled["ts"].dt.strftime("%Y-%m"))
    return m.groupby(["user_id", "month"])["is_injected"].any()


def test_colisten_features_one_row_per_account_month_and_bots_cohere(crude):
    G = colisten_features(crude)
    y = _labels(crude)
    assert list(G.columns) == GRAPH_FEATURES
    assert G.index.equals(G.index.unique()) and set(G.index) == set(y.index)
    assert G.notna().all().all()
    assert (G[["max_sim", "top5_sim"]] <= 1 + 1e-9).all().all()
    means = G.join(y).groupby("is_injected")[["max_sim", "cohesive_share"]].mean()
    assert (means.loc[True] > means.loc[False]).all()


def test_colisten_features_ignore_ids(crude):
    renamed = crude.assign(user_id="x" + crude["user_id"], artist_id="", track_id="")
    a = colisten_features(crude).to_numpy()
    b = colisten_features(renamed).to_numpy()
    np.testing.assert_allclose(np.sort(a, axis=0), np.sort(b, axis=0))


def test_fraudar_finds_a_planted_dense_block():
    rng = np.random.default_rng(0)
    t0 = pd.Timestamp("2008-01-05", tz="UTC")
    rows = [(f"u{u}", t0, "A", f"real{rng.integers(0, 2000)}") for u in range(50) for _ in range(30)]
    rows += [(f"bot{b}", t0, "Fake", f"fake{k}") for b in range(8) for k in range(20)]
    df = pd.DataFrame(rows, columns=["user_id", "ts", "artist", "track"])
    F = fraudar_scores(df, n_blocks=1)
    top = F[F > 0].index.get_level_values("user_id")
    assert set(top) == {f"bot{b}" for b in range(8)}


def test_all_level_has_every_type(two_months):
    lab = inject_monthly_all(two_months, seed=0, per_level=1, streams_per_campaign=150)
    levels = set(lab.loc[lab["is_injected"], "level"])
    assert levels == set(ALL_LEVELS)
    assert lab.loc[~lab["is_injected"]].shape[0] == len(two_months)


def test_score_graph_adds_every_scorer(crude):
    test = score_graph(crude, seed=0, split_at="2008-02-01", n_blocks=3)
    for name in GRAPH_SCORERS:
        assert test["p_" + name].notna().all(), name
    t = table(test)
    assert list(t["scorer"]) == GRAPH_SCORERS
    assert t.set_index("scorer").loc["combined_graph", "roc_auc"] > 0.5


def test_disjoint_tracks_leaves_no_shared_campaign_track():
    from fakeplays.graph import disjoint_tracks
    t0 = pd.Timestamp("2008-01-05", tz="UTC")
    rows = [(f"bot{b}", t0 + pd.Timedelta(minutes=10 * k), "aF", "Fake", f"t{k % 6}", f"Song {k % 6}",
             True, "c0", True) for b in range(3) for k in range(30)]
    rows += [("user1", t0, "a1", "Real", "r1", "Real Song", False, None, False)] * 5
    lab = pd.DataFrame(rows, columns=["user_id", "ts", "artist_id", "artist", "track_id", "track",
                                      "is_injected", "campaign_id", "campaign_track"])
    assert (lab[lab["campaign_track"]].groupby("track")["user_id"].nunique() == 3).all()
    out = disjoint_tracks(lab, seed=0)
    camp = out[out["campaign_track"]]
    assert (camp.groupby("track")["user_id"].nunique() == 1).all()
    assert camp["track"].nunique() == 6
    assert (out.groupby("user_id").size() == lab.groupby("user_id").size()).all()
    assert out.loc[~lab["campaign_track"], "track"].equals(lab.loc[~lab["campaign_track"], "track"])


def test_review_rows_cover_every_queue_and_budget(crude):
    from fakeplays.graph import REVIEW_BUDGETS, REVIEW_SCORES, review_rows
    test = score_graph(crude, seed=0, split_at="2008-02-01", n_blocks=2)
    r = review_rows(test)
    assert len(r) == len(REVIEW_SCORES) * len(REVIEW_BUDGETS)
    assert r["recall"].between(0, 1).all()
    big = r[r["budget"] == max(REVIEW_BUDGETS)].set_index("queue_by")["recall"]
    assert (big >= r[r["budget"] == min(REVIEW_BUDGETS)].set_index("queue_by")["recall"]).all()
