import numpy as np
import pandas as pd
import pytest

WORDS = ["love", "night", "blue", "river", "heart", "dance", "fire", "dream", "home", "light"]


@pytest.fixture(scope="session")
def real():
    """A small stand-in for a real slice: 40 users, two weeks, human-ish sessions."""
    rng = np.random.default_rng(1)
    t0 = pd.Timestamp("2008-01-01", tz="UTC")
    tracks = [(f"a{a}", f"Artist {a}", f"t{a}_{k}", " ".join(rng.choice(WORDS, 3)).title())
              for a in range(30) for k in range(5)]
    rows = []
    for u in range(40):
        for _ in range(rng.integers(5, 15)):  # sessions
            ts = t0 + pd.Timedelta(days=rng.uniform(0, 14))
            for _ in range(rng.integers(3, 25)):
                ts += pd.Timedelta(seconds=rng.uniform(120, 400))
                a_id, art, t_id, tr = tracks[min(int(rng.exponential(25)), len(tracks) - 1)]
                rows.append((f"user_{u:06d}", ts, a_id, art, t_id, tr))
    df = pd.DataFrame(rows, columns=["user_id", "ts", "artist_id", "artist", "track_id", "track"])
    # Round-trip through the loader's parsing so the fixture has the same datetime resolution
    # as real slices (a resolution mismatch once hid a unit bug in the injector).
    df["ts"] = pd.to_datetime(df["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"), utc=True, format="%Y-%m-%dT%H:%M:%SZ")
    return df.sort_values(["ts", "user_id"]).reset_index(drop=True)
