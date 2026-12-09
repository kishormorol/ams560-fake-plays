import numpy as np
import pandas as pd

import fakeplays.detector as D
from fakeplays import d2_similarity as S


def _plays(rows):
    return pd.DataFrame(rows, columns=["user_id", "ts", "artist", "track"]).assign(
        ts=lambda d: pd.to_datetime(d["ts"], utc=True))


def test_import_leaves_detector_unchanged():
    assert D.behavior_features is not S.behavior_features
    assert "max_jaccard" not in D.BEHAVIOR_FEATURES


def test_copy_of_a_user_is_its_most_similar_account():
    tracks = [f"t{i}" for i in range(10)]
    rows = []
    for t in tracks:
        rows.append(("real", "2008-10-02", "a", t))
        rows.append(("copy", "2008-10-09", "a", t))
    for t in tracks[:3] + [f"u{i}" for i in range(7)]:  # shares 3 of its 10 tracks
        rows.append(("other", "2008-10-03", "a", t))
    rows.append(("tiny", "2008-10-04", "a", "t0"))  # fewer than MIN_TRACKS distinct tracks
    plays = _plays(rows)
    idx = pd.MultiIndex.from_product([["real", "copy", "other", "tiny"], ["2008-10"]],
                                     names=["user_id", "month"])
    base = pd.DataFrame({"top_artist_share": [1.0, 1.0, 1.0, 1.0]}, index=idx)
    sim = S.similarity_features(plays, base)
    assert sim.loc[("copy", "2008-10"), "max_jaccard"] == 1.0
    assert sim.loc[("copy", "2008-10"), "max_containment"] == 1.0
    assert np.isclose(sim.loc[("other", "2008-10"), "max_jaccard"], 3 / 17)
    assert sim.loc[("tiny", "2008-10"), "max_jaccard"] == 0.0
