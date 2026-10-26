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
    assert 0.2 < cover_share("medium") < 0.4 and 0.6 < cover_share("subtle") < 0.8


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
