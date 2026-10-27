import numpy as np
import pandas as pd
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
    assert default.equals(old)  # the default is still the original injector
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


# --- spread_tracks: campaign tracks with real per-track play counts --------------------------

def _track_counts(out):
    camp = out[out["campaign_track"]]
    return camp.groupby(["campaign_id", "artist", "track"]).size()


@pytest.mark.parametrize("level", LEVELS)
def test_spread_tracks_keeps_dilution_and_real_count_range(real, level):
    from fakeplays.dilution import dilution_report
    from fakeplays.inject import real_track_counts
    target = 150 if level == "takeover" else 300
    out = inject(real, level, n_campaigns=3, streams_per_campaign=target, seed=0, spread_tracks=True)
    assert len(out) - out["is_injected"].sum() == len(real)
    report = dilution_report(out)
    assert report["dilution_usd"].to_numpy() == pytest.approx(report["check_usd"].to_numpy())
    if level in ("subtle", "llm", "takeover", "mixed"):  # mimic and hijacked campaigns hit the target
        hit = report if level != "mixed" else report.iloc[0::2]
        assert (hit["fake_streams"] == target).all()
    counts = real_track_counts(real)
    per_track = _track_counts(out)
    assert per_track.min() >= 1 and per_track.max() <= counts.max()
    camp = out[out["campaign_track"]]
    # One name per track id and one track id per name: the counts are not merged or split.
    assert (camp.groupby(["campaign_id", "track_id"])["track"].nunique() == 1).all()
    assert (camp.groupby(["campaign_id", "track"])["track_id"].nunique() == 1).all()
    assert camp["artist_id"].str.startswith("fake_artist_").all()


def test_spread_tracks_changes_only_campaign_track_names(real):
    from fakeplays.dilution import dilution_report
    from fakeplays.inject import _spread_tracks, real_track_counts
    base = inject(real, "medium", n_campaigns=2, streams_per_campaign=300, seed=0)
    fake = base[base["is_injected"]]
    camp = fake[fake["campaign_id"] == "medium_00"]
    rng = np.random.default_rng(0)
    spread = _spread_tracks(camp, "medium_00", "medium", real["track"].unique().tolist(),
                            real_track_counts(real), rng)
    changed = ["track_id", "track"]
    keep = [c for c in camp.columns if c not in changed]
    assert spread[keep].equals(camp[keep])
    assert spread.loc[~camp["campaign_track"], changed].equals(camp.loc[~camp["campaign_track"], changed])
    before = dilution_report(pd.concat([base[~base["is_injected"]], camp]))
    after = dilution_report(pd.concat([base[~base["is_injected"]], spread]))
    assert after["dilution_usd"].to_numpy() == pytest.approx(before["dilution_usd"].to_numpy())
    sizes = spread[spread["campaign_track"]].groupby("track").size()
    assert sizes.sum() == camp["campaign_track"].sum() and sizes.max() <= real_track_counts(real).max()


def test_spread_tracks_follows_the_count_distribution(real):
    # A big campaign over a heavy-tailed count distribution: the per-track counts it gets should
    # match the distribution's quantiles, and a campaign play's count the play-weighted one.
    from fakeplays.inject import _spread_tracks
    rng = np.random.default_rng(0)
    counts = np.minimum(rng.zipf(2.0, 20_000), 2_000)
    n = 40_000
    camp = pd.DataFrame({"user_id": [f"bot_x_{k % 30:03d}" for k in range(n)],
                         "ts": pd.Timestamp("2008-01-01", tz="UTC") + pd.to_timedelta(np.arange(n), unit="min"),
                         "artist_id": "fake_artist_x", "artist": "X", "track_id": "t", "track": "t",
                         "campaign_id": "x", "campaign_track": True})
    out = _spread_tracks(camp, "x", "crude", [], counts,
                         np.random.default_rng(1))
    per_track = out.groupby("track").size().to_numpy()
    assert per_track.sum() == n and per_track.max() <= counts.max()
    for q in (0.5, 0.75, 0.9):
        assert abs(np.quantile(per_track, q) - np.quantile(counts, q)) <= 1
    # Each track's plays sit with one or two bots, as a niche real track's do.
    listeners = out.groupby("track")["user_id"].nunique()
    assert (listeners[per_track < 50] <= 2).all()


def test_spread_tracks_is_deterministic_and_off_by_default(real):
    for level in ("crude", "subtle", "takeover"):
        a = inject(real, level, n_campaigns=2, streams_per_campaign=150, seed=5, spread_tracks=True)
        b = inject(real, level, n_campaigns=2, streams_per_campaign=150, seed=5, spread_tracks=True)
        c = inject(real, level, n_campaigns=2, streams_per_campaign=150, seed=6, spread_tracks=True)
        assert a.equals(b)
        assert not a.equals(c)
        default = inject(real, level, n_campaigns=2, streams_per_campaign=150, seed=5)
        assert default.equals(inject(real, level, n_campaigns=2, streams_per_campaign=150, seed=5,
                                     spread_tracks=False))
        assert (_track_counts(default).groupby(level=0).size() <= 8).all()  # the original 8 tracks


def test_unique_titles_and_llm_version_tags(real):
    from fakeplays.inject import VERSION_TAGS, _llm_pool, unique_titles
    rng = np.random.default_rng(0)
    words = real["track"].unique().tolist()
    for style in ("crude", "medium", "subtle"):
        t = unique_titles(style, 40, words, rng)
        assert len(t) == len(set(t)) == 40
    half = _llm_pool()[0::2]
    t = unique_titles("llm", 1000, [], rng, part=0)
    assert len(set(t)) == 1000 and set(t[:len(half)]) == set(half)
    tags = {x[x.rindex("(") + 1:-1] for x in t[len(half):]}
    assert tags <= set(VERSION_TAGS)
    with pytest.raises(ValueError):
        unique_titles("llm", len(half) * (len(VERSION_TAGS) + 1) + 1, [], rng, part=0)
