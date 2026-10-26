import numpy as np
import pytest

from fakeplays.inject import LEVELS, generate_titles, inject


@pytest.mark.parametrize("level", LEVELS)
def test_labels_ids_and_window(real, level):
    out = inject(real, level, n_campaigns=3, streams_per_campaign=300, seed=0)
    fake = out[out["is_injected"]]
    assert len(out) - len(fake) == len(real)
    assert fake["campaign_id"].nunique() == 3 and (fake["level"] == level).all()
    hijacked = set(fake["user_id"]) & set(real["user_id"])
    assert hijacked == (set(fake["user_id"]) if level == "takeover" else set())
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
    # The original full-volume copy: every bot's campaign share is a real user's top-artist share.
    out = inject(real, "subtle", n_campaigns=2, streams_per_campaign=200, seed=0,
                 share_quantile=0, replay_fraction=1)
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


def test_lighter_subtle_bots_keep_dilution(real):
    old = inject(real, "subtle", n_campaigns=2, streams_per_campaign=200, seed=0,
                 share_quantile=0, replay_fraction=1)
    new = inject(real, "subtle", n_campaigns=2, streams_per_campaign=200, seed=0,
                 share_quantile=0.75, replay_fraction=0.5)
    for out in (old, new):  # same campaign plays, so the same dilution per campaign
        assert (out[out["campaign_track"]].groupby("campaign_id").size() == 200).all()
    old_fake, new_fake = old[old["is_injected"]], new[new["is_injected"]]
    assert new_fake["user_id"].nunique() < old_fake["user_id"].nunique()
    assert len(new_fake) < 0.7 * len(old_fake)  # far fewer cover plays
    default = inject(real, "subtle", n_campaigns=2, streams_per_campaign=200, seed=0)
    assert default["is_injected"].sum() < 0.8 * len(old_fake)  # the default is lighter too
    with pytest.raises(ValueError):
        inject(real, "subtle", n_campaigns=1, streams_per_campaign=50, replay_fraction=0)


def test_share_pool_quantile(real):
    from fakeplays.inject import _share_pool
    pool_all, pool_top = _share_pool(real, 0), _share_pool(real, 0.75)
    assert len(pool_all) == real["user_id"].nunique()
    assert pool_top.min() >= np.quantile(pool_all, 0.75) and set(pool_top) <= set(pool_all)


def test_takeover_hijacks_real_accounts_while_idle(real):
    from fakeplays.inject import TAKEOVER_IDLE
    out = inject(real, "takeover", n_campaigns=3, streams_per_campaign=150, seed=0)
    fake = out[out["is_injected"]]
    assert set(fake["user_id"]) <= set(real["user_id"])  # no new accounts
    assert fake["campaign_track"].all()  # the owner's own plays are the cover
    assert (fake.groupby("campaign_id").size() == 150).all()
    assert (fake.groupby("user_id")["campaign_id"].nunique() == 1).all()  # one campaign per account
    assert fake["artist_id"].str.startswith("fake_artist_").all()
    for user, plays in fake.groupby("user_id"):
        own = real.loc[real["user_id"] == user, "ts"].sort_values().to_numpy()
        t = plays["ts"].to_numpy()
        pos = np.searchsorted(own, t)
        nearest = np.minimum(np.abs(own[np.minimum(pos, len(own) - 1)] - t),
                             np.abs(t - own[np.maximum(pos - 1, 0)]))
        assert (nearest / np.timedelta64(1, "s") >= TAKEOVER_IDLE).all()  # owner idle
    # The campaign artist ends up about as dominant as a real listener's favorite artist.
    real_plays = real.groupby("user_id").size()
    real_top = real.groupby(["user_id", "artist"]).size().groupby(level=0).max() / real_plays
    hijacked = fake.groupby("user_id").size()
    share = hijacked / (hijacked + real_plays.reindex(hijacked.index))
    assert share.max() <= real_top.max() + 0.05


def test_takeover_runs_out_of_accounts(real):
    with pytest.raises(ValueError, match="ran out"):
        inject(real, "takeover", n_campaigns=5, streams_per_campaign=5000, seed=0)
