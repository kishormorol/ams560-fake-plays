import numpy as np
import pytest

from fakeplays.inject import LEVELS, generate_titles, inject


@pytest.mark.parametrize("level", LEVELS)
def test_labels_ids_and_window(real, level):
    out = inject(real, level, n_campaigns=3, streams_per_campaign=300, seed=0)
    fake = out[out["is_injected"]]
    assert len(out) - len(fake) == len(real)
    assert fake["campaign_id"].nunique() == 3 and (fake["level"] == level).all()
    assert not set(fake["user_id"]) & set(real["user_id"])
    assert fake["ts"].between(real["ts"].min(), real["ts"].max() + np.timedelta64(1, "s")).all()
    assert out["ts"].is_monotonic_increasing
    camp = fake[fake["campaign_track"]]
    assert camp["artist_id"].str.startswith("fake_artist_").all()
    assert not fake.loc[~fake["campaign_track"], "artist_id"].str.startswith("fake_").any()


def test_campaign_streams_near_target(real):
    out = inject(real, "medium", n_campaigns=4, streams_per_campaign=400, seed=3)
    per_campaign = out[out["campaign_track"]].groupby("campaign_id").size()
    assert ((per_campaign > 300) & (per_campaign < 500)).all()


def test_subtlety_gradient(real):
    def gaps(level):
        f = inject(real, level, n_campaigns=3, streams_per_campaign=300, seed=0)
        f = f[f["is_injected"]].sort_values(["user_id", "ts"])
        return f.groupby("user_id")["ts"].diff().dt.total_seconds().median()

    def cover_share(level):
        f = inject(real, level, n_campaigns=3, streams_per_campaign=300, seed=0)
        return 1 - f.loc[f["is_injected"], "campaign_track"].mean()

    assert gaps("crude") < 40 < gaps("medium")
    assert cover_share("crude") == 0
    assert 0.2 < cover_share("medium") < 0.4 < cover_share("subtle")


def test_subtle_bots_look_like_real_users(real):
    out = inject(real, "subtle", n_campaigns=2, streams_per_campaign=200, seed=0)
    bots = out[out["is_injected"]]
    real_plays = real.groupby("user_id").size()
    bot_plays = bots.groupby("user_id").size()
    assert bot_plays.max() <= real_plays.max()  # no bot plays more than the busiest real user
    real_top = (real.groupby(["user_id", "artist"]).size().groupby(level=0).max() / real_plays)
    bot_share = bots.groupby("user_id")["campaign_track"].mean()
    full_bots = bot_share[bot_plays >= 20]  # the last bot of a campaign is cut short
    assert full_bots.between(0, real_top.max() + 0.15).all()
    per_campaign = bots[bots["campaign_track"]].groupby("campaign_id").size()
    assert (per_campaign == 200).all()  # mimic bots hit the target exactly
    # A shifted copy keeps the template's spread over the window, not a compressed burst.
    span = lambda t: (t.max() - t.min()).total_seconds() / 86400
    assert bots.groupby("user_id")["ts"].agg(span).median() > 0.5 * real.groupby("user_id")["ts"].agg(span).median()
    bot_gaps = bots.sort_values(["user_id", "ts"]).groupby("user_id")["ts"].diff().dt.total_seconds()
    real_gaps = real.sort_values(["user_id", "ts"]).groupby("user_id")["ts"].diff().dt.total_seconds()
    assert 0.5 < bot_gaps.median() / real_gaps.median() < 2


def test_deterministic_and_rejects_bad_input(real):
    a = inject(real, "subtle", n_campaigns=2, streams_per_campaign=100, seed=7)
    b = inject(real, "subtle", n_campaigns=2, streams_per_campaign=100, seed=7)
    assert a.equals(b)
    with pytest.raises(ValueError):
        inject(real, "extreme")
    with pytest.raises(ValueError):
        inject(real.iloc[:0], "crude")


def test_titles_by_level(real):
    rng = np.random.default_rng(0)
    titles = real["track"].unique().tolist()
    crude = generate_titles("crude", 20, titles, rng)
    subtle = generate_titles("subtle", 20, titles, rng)
    assert all(t.split()[-1].isdigit() for t in crude)
    assert not set(subtle) & set(titles)
    vocab = {w for t in titles for w in t.split()}
    assert all(set(t.split()) <= vocab for t in subtle)


def test_mixed_crosses_behavior_and_titles(real):
    out = inject(real, "mixed", n_campaigns=4, streams_per_campaign=200, seed=0)
    camp = out[out["campaign_track"]]
    templated = camp.groupby("campaign_id")["track"].apply(lambda t: t.str.split().str[-1].str.isdigit().all())
    assert templated.tolist() == [True, False, True, False]  # even campaigns: crude titles
    fake = out[out["is_injected"]].sort_values(["user_id", "ts"])
    gap = fake.groupby("user_id")["ts"].diff().dt.total_seconds().groupby(fake["campaign_id"]).median()
    real_gap = real.sort_values(["user_id", "ts"]).groupby("user_id")["ts"].diff().dt.total_seconds().median()
    assert (gap.iloc[0::2] / real_gap).between(0.5, 2).all()  # even: replayed real behavior
    assert (gap.iloc[1::2] >= 150).all() and (gap.iloc[1::2] <= 260).all()  # odd: medium pace


def test_llm_titles_come_from_disjoint_pool_halves(real):
    from fakeplays.inject import _llm_pool
    rng = np.random.default_rng(0)
    a = generate_titles("llm", 50, [], rng, part=0)
    b = generate_titles("llm", 50, [], rng, part=1)
    assert len(set(a)) == 50 and set(a) <= set(_llm_pool()) and not set(a) & set(b)
    out = inject(real, "llm", n_campaigns=2, streams_per_campaign=200, seed=0, title_part=0)
    camp = out[out["campaign_track"]]
    assert set(camp["track"]) | set(camp["artist"]) <= set(_llm_pool()[0::2])
    with pytest.raises(ValueError):
        generate_titles("llm", 10_000, [], rng)
